//! CLI entry point, image/DTB/ELF loader, raw terminal management, and execution loop.

use std::env;
use std::fs;
use std::io::{self, IsTerminal};
use std::process::ExitCode;
use std::thread;
use std::time::Duration;

use rv32ima_rs::bus::{Bus, RAM_BASE, RAM_SIZE};
use rv32ima_rs::cpu::Cpu;
use rv32ima_rs::elf;
use rv32ima_rs::uart::Uart8250;

struct Config {
    image_path: String,
    dtb_path: Option<String>,
    ram_size: usize,
    use_tohost: bool,
    max_steps: Option<u64>,
    no_raw: bool,
}

fn print_usage(bin: &str) {
    eprintln!(
        "Usage: {bin} <image_or_elf> [dtb_file] [OPTIONS]\n\
         \n\
         Options:\n\
         \x20 --dtb <path>        Device Tree Blob path\n\
         \x20 --ram-mb <N>        RAM size in MiB (default: 64)\n\
         \x20 --tohost            Enable HTIF tohost termination for riscv-tests ELFs\n\
         \x20 --max-steps <N>     Stop after executing at most N instructions\n\
         \x20 --no-raw            Disable raw terminal mode on interactive stdin\n\
         \x20 -h, --help          Show this help message"
    );
}

fn parse_args() -> Result<Config, i32> {
    let args: Vec<String> = env::args().collect();
    let bin = args.first().map(String::as_str).unwrap_or("rv32ima-rs");

    let mut image_path: Option<String> = None;
    let mut dtb_path: Option<String> = None;
    let mut ram_size = RAM_SIZE;
    let mut use_tohost = false;
    let mut max_steps = None;
    let mut no_raw = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_usage(bin);
                return Err(0);
            }
            "--dtb" => {
                i += 1;
                let path = args.get(i).ok_or_else(|| {
                    eprintln!("Error: --dtb requires a file path");
                    1
                })?;
                dtb_path = Some(path.clone());
            }
            "--ram-mb" => {
                i += 1;
                let val = args.get(i).ok_or_else(|| {
                    eprintln!("Error: --ram-mb requires a number");
                    1
                })?;
                let mb: usize = val.parse().map_err(|_| {
                    eprintln!("Error: invalid --ram-mb value '{val}'");
                    1
                })?;
                if mb == 0 {
                    eprintln!("Error: --ram-mb must be >= 1");
                    return Err(1);
                }
                ram_size = mb * 1024 * 1024;
            }
            "--tohost" => {
                use_tohost = true;
            }
            "--max-steps" => {
                i += 1;
                let val = args.get(i).ok_or_else(|| {
                    eprintln!("Error: --max-steps requires a number");
                    1
                })?;
                let steps: u64 = val.parse().map_err(|_| {
                    eprintln!("Error: invalid --max-steps value '{val}'");
                    1
                })?;
                max_steps = Some(steps);
            }
            "--no-raw" => {
                no_raw = true;
            }
            arg if arg.starts_with('-') => {
                eprintln!("Error: unknown option '{arg}'");
                print_usage(bin);
                return Err(1);
            }
            pos => {
                if image_path.is_none() {
                    image_path = Some(pos.to_string());
                } else if dtb_path.is_none() {
                    dtb_path = Some(pos.to_string());
                } else {
                    eprintln!("Error: unexpected argument '{pos}'");
                    print_usage(bin);
                    return Err(1);
                }
            }
        }
        i += 1;
    }

    let Some(image_path) = image_path else {
        print_usage(bin);
        return Err(1);
    };

    Ok(Config {
        image_path,
        dtb_path,
        ram_size,
        use_tohost,
        max_steps,
        no_raw,
    })
}

fn load_machine(cfg: &Config, image_bytes: &[u8], dtb_bytes: Option<&[u8]>) -> Result<Cpu, String> {
    let bus = Bus::with_ram_size(cfg.ram_size, Uart8250::new());
    let mut cpu = Cpu::new(bus);

    if elf::is_elf(image_bytes) {
        let info = elf::load_elf(&mut cpu.bus, image_bytes)?;
        cpu.pc = info.entry;
        if cfg.use_tohost {
            cpu.bus.tohost_addr = info.tohost_addr;
        }
    } else {
        cpu.bus.load_bytes(RAM_BASE, image_bytes)?;
        cpu.pc = RAM_BASE;
    }

    if let Some(dtb) = dtb_bytes {
        if dtb.len() > cfg.ram_size {
            return Err("DTB exceeds RAM size".to_string());
        }
        let dtb_off = (cfg.ram_size - dtb.len()) & !0x7;
        let dtb_addr = RAM_BASE + dtb_off as u32;
        if !elf::is_elf(image_bytes) && dtb_off < image_bytes.len() {
            return Err("DTB placement overlaps kernel image in RAM".to_string());
        }
        cpu.bus.load_bytes(dtb_addr, dtb)?;
        cpu.regs[10] = 0; // a0 = mhartid
        cpu.regs[11] = dtb_addr; // a1 = DTB physical address
    }

    Ok(cpu)
}

/// Restores terminal line/echo state automatically when dropped.
struct RawTerminalGuard {
    #[cfg(unix)]
    saved_stty: Option<String>,
    #[cfg(windows)]
    saved_in_mode: Option<(isize, u32)>,
}

impl RawTerminalGuard {
    fn enter(disabled: bool) -> Self {
        if disabled || !io::stdin().is_terminal() {
            return Self {
                #[cfg(unix)]
                saved_stty: None,
                #[cfg(windows)]
                saved_in_mode: None,
            };
        }

        #[cfg(unix)]
        {
            use std::process::Command;
            let saved = Command::new("stty")
                .arg("-g")
                .output()
                .ok()
                .filter(|o| o.status.success())
                .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string());
            let _ = Command::new("stty").args(["raw", "-echo"]).status();
            Self { saved_stty: saved }
        }

        #[cfg(windows)]
        {
            const STD_INPUT_HANDLE: u32 = -10i32 as u32;
            const ENABLE_PROCESSED_INPUT: u32 = 0x0001;
            const ENABLE_LINE_INPUT: u32 = 0x0002;
            const ENABLE_ECHO_INPUT: u32 = 0x0004;

            extern "system" {
                fn GetStdHandle(nStdHandle: u32) -> isize;
                fn GetConsoleMode(hConsoleHandle: isize, lpMode: *mut u32) -> i32;
                fn SetConsoleMode(hConsoleHandle: isize, dwMode: u32) -> i32;
            }

            let mut saved_in_mode = None;
            unsafe {
                let handle = GetStdHandle(STD_INPUT_HANDLE);
                let mut mode = 0u32;
                if handle != 0 && handle != -1 && GetConsoleMode(handle, &mut mode) != 0 {
                    let raw = mode & !(ENABLE_LINE_INPUT | ENABLE_ECHO_INPUT | ENABLE_PROCESSED_INPUT);
                    if SetConsoleMode(handle, raw) != 0 {
                        saved_in_mode = Some((handle, mode));
                    }
                }
            }
            Self { saved_in_mode }
        }

        #[cfg(not(any(unix, windows)))]
        {
            Self {}
        }
    }
}

impl Drop for RawTerminalGuard {
    fn drop(&mut self) {
        #[cfg(unix)]
        if let Some(saved) = &self.saved_stty {
            let _ = std::process::Command::new("stty").arg(saved).status();
        }

        #[cfg(windows)]
        if let Some((handle, mode)) = self.saved_in_mode {
            extern "system" {
                fn SetConsoleMode(hConsoleHandle: isize, dwMode: u32) -> i32;
            }
            unsafe {
                let _ = SetConsoleMode(handle, mode);
            }
        }
    }
}

fn main() -> ExitCode {
    let cfg = match parse_args() {
        Ok(c) => c,
        Err(code) => return ExitCode::from(code as u8),
    };

    let image_bytes = match fs::read(&cfg.image_path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("Failed to read image '{}': {e}", cfg.image_path);
            return ExitCode::from(1);
        }
    };

    let dtb_bytes = match &cfg.dtb_path {
        Some(path) => match fs::read(path) {
            Ok(b) => Some(b),
            Err(e) => {
                eprintln!("Failed to read DTB '{path}': {e}");
                return ExitCode::from(1);
            }
        },
        None => None,
    };

    let _raw_guard = RawTerminalGuard::enter(cfg.no_raw || cfg.use_tohost);

    loop {
        let mut cpu = match load_machine(&cfg, &image_bytes, dtb_bytes.as_deref()) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("Initialization error: {e}");
                return ExitCode::from(1);
            }
        };

        let mut total_steps = 0u64;
        loop {
            if cpu.halted || cpu.bus.tohost_value.is_some() {
                break;
            }
            if let Some(limit) = cfg.max_steps {
                if total_steps >= limit {
                    break;
                }
            }

            if cpu.wfi {
                // Fast-forward timer slightly during idle WFI while polling UART gently.
                cpu.bus.clint.tick(64);
                cpu.step();
                if cpu.wfi {
                    thread::sleep(Duration::from_micros(200));
                }
                continue;
            }

            // Execute in tight batches of 256 instructions for throughput.
            let batch = match cfg.max_steps {
                Some(limit) => (limit - total_steps).min(256),
                None => 256,
            };
            let ran = cpu.run_steps(batch);
            total_steps += ran;
        }

        if let Some(tohost) = cpu.bus.tohost_value {
            if tohost == 1 {
                return ExitCode::SUCCESS;
            }
            eprintln!("Test failed with tohost = {tohost:#010x} (code {})", tohost >> 1);
            return ExitCode::from(1);
        }

        if cpu.reboot_requested {
            continue;
        }

        break;
    }

    ExitCode::SUCCESS
}
