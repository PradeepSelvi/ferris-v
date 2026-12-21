//! CLI entry point, image/DTB/ELF loader, raw terminal management, and execution loop.

use std::env;
use std::fs;
use std::io::{self, IsTerminal};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use ferris_v::bus::{Bus, MachineKind, RAM_BASE, RAM_SIZE};
use ferris_v::clint::MAX_HARTS;
use ferris_v::cpu::{Machine, LOG_IRQ, LOG_MMIO, LOG_MMU, LOG_TRAP};
use ferris_v::cpu64::Machine64;
use ferris_v::csr::MENVCFGH_STCE;
use ferris_v::csr64::MENVCFG_STCE;
use ferris_v::elf;
use ferris_v::ext::{CoverageMap, CustomDemoExt};
use ferris_v::fdt::{self, FdtConfig};
use ferris_v::fuzz::{FuzzConfig, FuzzStats, FuzzerEngine, FuzzerEngine64};
use ferris_v::gdb;
use ferris_v::gpu::{DEFAULT_FB_HEIGHT, DEFAULT_FB_WIDTH};
use ferris_v::profile::CallProfiler;
use ferris_v::replay::ReplayTape;
use ferris_v::slirp::{self, NetMode};
use ferris_v::snapshot;
use ferris_v::uart::{Uart8250, MONITOR_HELP, MONITOR_INFO, MONITOR_TRACE};
use ferris_v::ui;
use ferris_v::virtio::VirtioBlk;
use ferris_v::virtio_9p::Virtio9p;
use ferris_v::virtio_net::VirtioNet;
use ferris_v::virtio_rng::VirtioRng;

const DEFAULT_VIRT_KERNEL_ADDR: u32 = 0x8040_0000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArchMode {
    Auto,
    Rv32,
    Rv64,
}

struct Config {
    arch: ArchMode,
    mmu_sv48: bool,
    enable_gpu: bool,
    fb_size: (u32, u32),
    image_path: Option<String>,
    dtb_path: Option<String>,
    kernel_path: Option<String>,
    kernel_addr: u32,
    initrd_path: Option<String>,
    bootargs: Option<String>,
    disk_path: Option<String>,
    disk_rw: bool,
    share_spec: Option<(String, String)>,
    net_mode: NetMode,
    save_path: Option<String>,
    load_path: Option<String>,
    machine: MachineKind,
    smp_cpus: usize,
    smp_mt: bool,
    ram_size: usize,
    use_tohost: bool,
    max_steps: Option<u64>,
    no_raw: bool,
    strict_align: bool,
    strict_pmp: bool,
    no_cache: bool,
    enable_c: bool,
    enable_f: bool,
    enable_d: bool,
    enable_b: bool,
    enable_zicond: bool,
    trace: bool,
    stats: bool,
    log_flags: u8,
    gdb_addr: Option<String>,
    ui_addr: Option<String>,
    ui_paused: bool,
    ui_quiet: bool,
    ext_custom: bool,
    coverage_path: Option<String>,
    syms_path: Option<String>,
    profile_path: Option<String>,
    profile_stride: u64,
    time_travel: bool,
    record_path: Option<String>,
    replay_path: Option<String>,
    fuzz_mode: bool,
    fuzz_corpus_dir: Option<PathBuf>,
    fuzz_cfg: FuzzConfig,
    demo_mode: bool,
}

fn print_usage(bin: &str) {
    eprintln!(
        "Usage: {bin} <image_or_elf> [dtb_file] [OPTIONS]\n\
         \x20      {bin} --demo [--ui 127.0.0.1:8080]\n\
         \x20      {bin} --load <snapshot> [OPTIONS]\n\
         \x20      {bin} fuzz <image_or_elf|--load snap> [FUZZ OPTIONS]\n\
         \n\
         Options:\n\
         \x20 --demo                Boot built-in interactive RV32IMAC shell + SimpleFB demo\n\
         \x20 --machine <kind>      Board profile: mini (default) or virt (OpenSBI/QEMU map)\n\
         \x20 --arch <rv32|rv64>    Select architecture width (auto-detected for ELFs)\n\
         \x20 --sv48                Advertise Sv48 MMU in auto-generated RV64 DTB\n\
         \x20 --gpu                 Enable SimpleFB + VirtIO-GPU + VirtIO-Input (640x480)\n\
         \x20 --fb <WxH>            Enable display with custom WxH pixel dimensions\n\
         \x20 --smp <N>             Number of hardware harts (1..=8, default: 1)\n\
         \x20 --smp-mt              Execute multi-hart rounds on scoped host OS threads\n\
         \x20 --dtb <path>          Override auto-generated Device Tree Blob with file path\n\
         \x20 --append <cmdline>    Kernel bootargs string for auto-generated DTB\n\
         \x20 --initrd <path>       Load initramfs/initrd near top of RAM for auto-DTB\n\
         \x20 --kernel <path>       Secondary S-mode kernel Image loaded at --kernel-addr\n\
         \x20 --kernel-addr <hex>   Load address for --kernel (default: 0x80400000)\n\
         \x20 --disk <path>         Attach raw disk image via VirtIO-blk (0x1000_1000)\n\
         \x20 --disk-rw             Stream VirtIO-blk writes directly to --disk file\n\
         \x20 --share <dir>[:tag]   Expose host dir via VirtIO-9p (0x1000_3000, tag 'host')\n\
         \x20 --net <spec>          Attach VirtIO-net (0x1000_4000): user[,hostfwd=...] | loopback | none\n\
         \x20 --save <path>         Save deterministic VM snapshot when execution stops\n\
         \x20 --load <path>         Restore VM state from a saved snapshot\n\
         \x20 --ram-mb <N>          RAM size in MiB (default: 64)\n\
         \x20 --tohost              Enable HTIF tohost termination for riscv-tests ELFs\n\
         \x20 --max-steps <N>       Stop after executing at most N instructions\n\
         \x20 --ext-c               Enable RV32C 16-bit compressed instructions (RV32IMAC)\n\
         \x20 --ext-f               Enable RV32F single-precision floating-point\n\
         \x20 --ext-d               Enable RV32D double-precision floating-point (implies --ext-f)\n\
         \x20 --ext-b               Enable Zba/Zbb/Zbs bit-manipulation extensions\n\
         \x20 --ext-zicond          Enable Zicond integer conditional operations\n\
         \x20 --ext-custom          Enable pluggable custom-0 demo ISA extension (mac4/crc32c/mix)\n\
         \x20 --coverage <path>     Record 64 KiB edge-coverage map and save to file on exit\n\
         \x20 --syms <path>         Load nm/System.map symbol table for profiler and UI\n\
         \x20 --profile <path>      Record call-stack Flamegraph folded stacks to file on exit\n\
         \x20 --profile-stride <N>  Sample profiler every N instructions (default: 1)\n\
         \x20 --strict-align        Trap on unaligned RAM loads/stores\n\
         \x20 --strict-pmp          Enforce default-deny PMP even before software configures regions\n\
         \x20 --no-cache            Disable decoded instruction & block caches\n\
         \x20 --trace               Print disassembled instruction trace to stderr\n\
         \x20 --log <cats>          Comma-separated diagnostics: trap,irq,mmio,mmu\n\
         \x20 --stats               Print instruction count and MIPS summary on exit\n\
         \x20 --gdb <host:port>     Wait for GDB RSP client before running\n\
         \x20 --ui <host:port>      Launch Live Visual Inspector Web UI (e.g., 127.0.0.1:8080)\n\
         \x20 --ui-paused           Start Web Inspector UI paused at entry PC before executing\n\
         \x20 --ui-quiet            Keep host terminal quiet while mirroring UART0 to Web UI\n\
         \x20 --time-travel         Enable CoW reverse debugging (bs/bc) for GDB sessions\n\
         \x20 --record <path>       Record non-deterministic host events to replay log on exit\n\
         \x20 --replay <path>       Replay execution deterministically from a recorded event log\n\
         \x20 --no-raw              Disable raw terminal mode on interactive stdin\n\
         \n\
         Fuzzer Options (`ferris-v fuzz ...`):\n\
         \x20 --fuzz-out <dir>      Output dir for baseline, corpus, and crash bundles (also usable with --ui)\n\
         \x20 --fuzz-corpus <dir>   Optional initial seed corpus directory\n\
         \x20 --fuzz-ram <hex>      Inject mutated bytes into guest RAM/VA address\n\
         \x20 --fuzz-addr-reg <reg> Write --fuzz-ram pointer into GPR (e.g. a0 or x10)\n\
         \x20 --fuzz-len-reg <reg>  Write payload length into GPR (e.g. a1 or x11)\n\
         \x20 --fuzz-uart           Inject mutated bytes into UART0 RX FIFO\n\
         \x20 --fuzz-max-input <N>  Max mutated payload bytes (default: 4096)\n\
         \x20 --fuzz-init-pc <hex>  Warm up until PC before capturing CoW baseline\n\
         \x20 --fuzz-stop-pc <hex>  Clean iteration stop PC\n\
         \x20 --fuzz-crash-pc <hex> Treat hitting PC as crash\n\
         \x20 --fuzz-max-steps <N>  Per-iteration step budget (default: 50000)\n\
         \x20 --fuzz-iters <N>      Stop after N fuzz iterations\n\
         \x20 -j, --fuzz-jobs <N>   Parallel fuzzer worker threads (0 = auto host cores)\n\
         \x20 --fuzz-seed <u64>     Deterministic PRNG seed\n\
         \x20 --fuzz-timeout-crash  Save timeouts as findings\n\
         \x20 --no-trap-crash       Do not treat synchronous CPU faults as crashes\n\
         \x20 -V, --version         Print version and exit\n\
         \x20 -h, --help            Show this help message"
    );
}

fn parse_u64_cli(val: &str, opt: &str) -> Result<u64, i32> {
    let parsed = if let Some(hex) = val.strip_prefix("0x").or_else(|| val.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16)
    } else {
        val.parse::<u64>()
    };
    parsed.map_err(|_| {
        eprintln!("Error: invalid {opt} value '{val}'");
        1
    })
}

fn parse_gpr_cli(val: &str, opt: &str) -> Result<u8, i32> {
    let s = val.trim().to_ascii_lowercase();
    let idx = match s.as_str() {
        "zero" => 0,
        "ra" => 1,
        "sp" => 2,
        "gp" => 3,
        "tp" => 4,
        "t0" => 5,
        "t1" => 6,
        "t2" => 7,
        "s0" | "fp" => 8,
        "s1" => 9,
        "a0" => 10,
        "a1" => 11,
        "a2" => 12,
        "a3" => 13,
        "a4" => 14,
        "a5" => 15,
        "a6" => 16,
        "a7" => 17,
        "s2" => 18,
        "s3" => 19,
        "s4" => 20,
        "s5" => 21,
        "s6" => 22,
        "s7" => 23,
        "s8" => 24,
        "s9" => 25,
        "s10" => 26,
        "s11" => 27,
        "t3" => 28,
        "t4" => 29,
        "t5" => 30,
        "t6" => 31,
        _ => {
            let num_s = s.strip_prefix('x').unwrap_or(&s);
            let n: u8 = num_s.parse().map_err(|_| {
                eprintln!("Error: invalid {opt} register '{val}'");
                1
            })?;
            if n >= 32 {
                eprintln!("Error: register {opt} '{val}' out of range 0..31");
                return Err(1);
            }
            n
        }
    };
    Ok(idx)
}

fn normalize_bind_addr(addr: &str) -> String {
    if addr.contains(':') {
        addr.to_string()
    } else {
        format!("127.0.0.1:{addr}")
    }
}

fn parse_log_flags(spec: &str) -> Result<u8, i32> {
    let mut flags = 0u8;
    for part in spec.split(',').filter(|s| !s.is_empty()) {
        match part.trim() {
            "trap" => flags |= LOG_TRAP,
            "irq" => flags |= LOG_IRQ,
            "mmio" => flags |= LOG_MMIO,
            "mmu" => flags |= LOG_MMU,
            "all" => flags |= LOG_TRAP | LOG_IRQ | LOG_MMIO | LOG_MMU,
            other => {
                eprintln!(
                    "Error: unknown --log category '{other}' (expected trap,irq,mmio,mmu,all)"
                );
                return Err(1);
            }
        }
    }
    Ok(flags)
}

fn parse_args() -> Result<Config, i32> {
    let args: Vec<String> = env::args().collect();
    let bin = args.first().map(String::as_str).unwrap_or("ferris-v");

    let mut image_path: Option<String> = None;
    let mut dtb_path: Option<String> = None;
    let mut kernel_path: Option<String> = None;
    let mut kernel_addr = DEFAULT_VIRT_KERNEL_ADDR;
    let mut initrd_path: Option<String> = None;
    let mut bootargs: Option<String> = None;
    let mut disk_path: Option<String> = None;
    let mut arch = ArchMode::Auto;
    let mut mmu_sv48 = false;
    let mut enable_gpu = false;
    let mut fb_size = (DEFAULT_FB_WIDTH, DEFAULT_FB_HEIGHT);
    let mut disk_rw = false;
    let mut share_spec: Option<(String, String)> = None;
    let mut net_mode = NetMode::None;
    let mut save_path: Option<String> = None;
    let mut load_path: Option<String> = None;
    let mut machine = MachineKind::Mini;
    let mut smp_cpus: usize = 1;
    let mut smp_mt = false;
    let mut ram_size = RAM_SIZE;
    let mut use_tohost = false;
    let mut max_steps = None;
    let mut no_raw = false;
    let mut strict_align = false;
    let mut strict_pmp = false;
    let mut no_cache = false;
    let mut enable_c = false;
    let mut enable_f = false;
    let mut enable_d = false;
    let mut enable_b = false;
    let mut enable_zicond = false;
    let mut trace = false;
    let mut stats = false;
    let mut log_flags = 0u8;
    let mut gdb_addr: Option<String> = None;
    let mut ui_addr: Option<String> = None;
    let mut ui_paused = false;
    let mut ui_quiet = false;
    let mut ext_custom = false;
    let mut coverage_path: Option<String> = None;
    let mut syms_path: Option<String> = None;
    let mut profile_path: Option<String> = None;
    let mut profile_stride: u64 = 1;
    let mut time_travel = false;
    let mut record_path: Option<String> = None;
    let mut replay_path: Option<String> = None;
    let mut fuzz_mode = false;
    let mut fuzz_corpus_dir: Option<PathBuf> = None;
    let mut fuzz_cfg = FuzzConfig::default();
    let mut demo_mode = false;

    let mut i = 1;
    if args.get(1).map(String::as_str) == Some("fuzz") {
        fuzz_mode = true;
        i = 2;
    }
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_usage(bin);
                return Err(0);
            }
            "-V" | "--version" => {
                println!("{} {}", env!("CARGO_PKG_NAME"), env!("CARGO_PKG_VERSION"));
                return Err(0);
            }
            "--demo" => {
                demo_mode = true;
                enable_c = true;
                enable_b = true;
                enable_gpu = true;
                machine = MachineKind::Virt;
                time_travel = true;
            }
            "--machine" => {
                i += 1;
                let kind = args.get(i).ok_or_else(|| {
                    eprintln!("Error: --machine requires 'mini' or 'virt'");
                    1
                })?;
                machine = match kind.as_str() {
                    "mini" => MachineKind::Mini,
                    "virt" => MachineKind::Virt,
                    other => {
                        eprintln!("Error: unknown machine '{other}' (expected 'mini' or 'virt')");
                        return Err(1);
                    }
                };
            }
            "--arch" => {
                i += 1;
                let val = args.get(i).ok_or_else(|| {
                    eprintln!("Error: --arch requires 'rv32' or 'rv64'");
                    1
                })?;
                arch = match val.as_str() {
                    "rv32" => ArchMode::Rv32,
                    "rv64" => ArchMode::Rv64,
                    other => {
                        eprintln!("Error: unknown arch '{other}' (expected 'rv32' or 'rv64')");
                        return Err(1);
                    }
                };
            }
            "--sv48" => {
                mmu_sv48 = true;
            }
            "--gpu" => {
                enable_gpu = true;
            }
            "--fb" => {
                i += 1;
                let spec = args.get(i).ok_or_else(|| {
                    eprintln!("Error: --fb requires WxH (e.g. 640x480)");
                    1
                })?;
                let Some((ws, hs)) = spec.split_once('x').or_else(|| spec.split_once('X')) else {
                    eprintln!("Error: invalid --fb format '{spec}' (expected WxH)");
                    return Err(1);
                };
                let w: u32 = ws.parse().map_err(|_| 1i32)?;
                let h: u32 = hs.parse().map_err(|_| 1i32)?;
                enable_gpu = true;
                fb_size = (w.clamp(64, 1920), h.clamp(64, 1080));
            }
            "--smp" => {
                i += 1;
                let val = args.get(i).ok_or_else(|| {
                    eprintln!("Error: --smp requires a hart count (1..={MAX_HARTS})");
                    1
                })?;
                let n: usize = val.parse().map_err(|_| {
                    eprintln!("Error: invalid --smp value '{val}'");
                    1
                })?;
                if n == 0 || n > MAX_HARTS {
                    eprintln!("Error: --smp must be between 1 and {MAX_HARTS}");
                    return Err(1);
                }
                smp_cpus = n;
            }
            "--dtb" => {
                i += 1;
                let path = args.get(i).ok_or_else(|| {
                    eprintln!("Error: --dtb requires a file path");
                    1
                })?;
                dtb_path = Some(path.clone());
            }
            "--append" => {
                i += 1;
                let cmdline = args.get(i).ok_or_else(|| {
                    eprintln!("Error: --append requires a command line string");
                    1
                })?;
                bootargs = Some(cmdline.clone());
            }
            "--initrd" => {
                i += 1;
                let path = args.get(i).ok_or_else(|| {
                    eprintln!("Error: --initrd requires a file path");
                    1
                })?;
                initrd_path = Some(path.clone());
            }
            "--kernel" => {
                i += 1;
                let path = args.get(i).ok_or_else(|| {
                    eprintln!("Error: --kernel requires a file path");
                    1
                })?;
                kernel_path = Some(path.clone());
            }
            "--kernel-addr" => {
                i += 1;
                let val = args.get(i).ok_or_else(|| {
                    eprintln!("Error: --kernel-addr requires a hex or decimal address");
                    1
                })?;
                let parsed =
                    if let Some(hex) = val.strip_prefix("0x").or_else(|| val.strip_prefix("0X")) {
                        u32::from_str_radix(hex, 16)
                    } else {
                        val.parse::<u32>()
                    };
                kernel_addr = parsed.map_err(|_| {
                    eprintln!("Error: invalid --kernel-addr '{val}'");
                    1
                })?;
            }
            "--disk" => {
                i += 1;
                let path = args.get(i).ok_or_else(|| {
                    eprintln!("Error: --disk requires a file path");
                    1
                })?;
                disk_path = Some(path.clone());
            }
            "--disk-rw" => {
                disk_rw = true;
            }
            "--share" => {
                i += 1;
                let spec = args.get(i).ok_or_else(|| {
                    eprintln!("Error: --share requires <dir>[:tag]");
                    1
                })?;
                let (dir, tag) = match spec.rsplit_once(':') {
                    // Preserve Windows drive prefixes like `C:\path` cleanly.
                    Some((d, t))
                        if !d.is_empty()
                            && !t.is_empty()
                            && !t.contains('\\')
                            && !t.contains('/') =>
                    {
                        (d.to_string(), t.to_string())
                    }
                    _ => (spec.clone(), "host".to_string()),
                };
                share_spec = Some((dir, tag));
            }
            "--net" => {
                i += 1;
                let spec = args.get(i).ok_or_else(|| {
                    eprintln!("Error: --net requires <user[,hostfwd=...]|loopback|none>");
                    1
                })?;
                net_mode = slirp::parse_net_spec(spec).map_err(|e| {
                    eprintln!("Error: {e}");
                    1
                })?;
            }
            "--save" => {
                i += 1;
                let path = args.get(i).ok_or_else(|| {
                    eprintln!("Error: --save requires a snapshot file path");
                    1
                })?;
                save_path = Some(path.clone());
            }
            "--load" => {
                i += 1;
                let path = args.get(i).ok_or_else(|| {
                    eprintln!("Error: --load requires a snapshot file path");
                    1
                })?;
                load_path = Some(path.clone());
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
            "--smp-mt" => {
                smp_mt = true;
            }
            "--strict-align" => {
                strict_align = true;
            }
            "--strict-pmp" => {
                strict_pmp = true;
            }
            "--no-cache" => {
                no_cache = true;
            }
            "--ext-c" => {
                enable_c = true;
            }
            "--ext-f" => {
                enable_f = true;
            }
            "--ext-d" => {
                enable_d = true;
                enable_f = true;
            }
            "--ext-b" => {
                enable_b = true;
            }
            "--ext-zicond" => {
                enable_zicond = true;
            }
            "--ext-custom" => {
                ext_custom = true;
            }
            "--coverage" => {
                i += 1;
                let path = args.get(i).ok_or_else(|| {
                    eprintln!("Error: --coverage requires a file path");
                    1
                })?;
                coverage_path = Some(path.clone());
            }
            "--trace" => {
                trace = true;
            }
            "--log" => {
                i += 1;
                let cats = args.get(i).ok_or_else(|| {
                    eprintln!("Error: --log requires categories (trap,irq,mmio,mmu,all)");
                    1
                })?;
                log_flags |= parse_log_flags(cats)?;
            }
            "--stats" => {
                stats = true;
            }
            "--gdb" => {
                i += 1;
                let addr = args.get(i).ok_or_else(|| {
                    eprintln!("Error: --gdb requires <host:port> or <port>");
                    1
                })?;
                gdb_addr = Some(normalize_bind_addr(addr));
            }
            "--ui" => {
                i += 1;
                let addr = args.get(i).ok_or_else(|| {
                    eprintln!("Error: --ui requires <host:port> or <port>");
                    1
                })?;
                ui_addr = Some(normalize_bind_addr(addr));
            }
            "--ui-paused" => {
                ui_paused = true;
            }
            "--ui-quiet" => {
                ui_quiet = true;
            }
            "--time-travel" => {
                time_travel = true;
            }
            "--record" => {
                i += 1;
                let path = args.get(i).ok_or_else(|| {
                    eprintln!("Error: --record requires a file path");
                    1
                })?;
                record_path = Some(path.clone());
            }
            "--replay" => {
                i += 1;
                let path = args.get(i).ok_or_else(|| {
                    eprintln!("Error: --replay requires a file path");
                    1
                })?;
                replay_path = Some(path.clone());
            }
            "--syms" => {
                i += 1;
                let path = args.get(i).ok_or_else(|| {
                    eprintln!("Error: --syms requires a System.map or nm symbol file path");
                    1
                })?;
                syms_path = Some(path.clone());
            }
            "--profile" => {
                i += 1;
                let path = args.get(i).ok_or_else(|| {
                    eprintln!("Error: --profile requires an output file path (.folded)");
                    1
                })?;
                profile_path = Some(path.clone());
            }
            "--profile-stride" => {
                i += 1;
                let val = args.get(i).ok_or_else(|| {
                    eprintln!("Error: --profile-stride requires an integer >= 1");
                    1
                })?;
                profile_stride = val
                    .parse::<u64>()
                    .map_err(|_| {
                        eprintln!("Error: invalid --profile-stride value '{val}'");
                        1
                    })?
                    .max(1);
            }
            "--fuzz-out" => {
                i += 1;
                let path = args.get(i).ok_or_else(|| {
                    eprintln!("Error: --fuzz-out requires a directory path");
                    1
                })?;
                fuzz_cfg.out_dir = Some(PathBuf::from(path));
            }
            "--fuzz-corpus" => {
                i += 1;
                let path = args.get(i).ok_or_else(|| {
                    eprintln!("Error: --fuzz-corpus requires a directory path");
                    1
                })?;
                fuzz_corpus_dir = Some(PathBuf::from(path));
            }
            "--fuzz-ram" => {
                i += 1;
                let val = args.get(i).ok_or_else(|| {
                    eprintln!("Error: --fuzz-ram requires a hex or decimal address");
                    1
                })?;
                let v = parse_u64_cli(val, "--fuzz-ram")?;
                fuzz_cfg.ram_addr64 = Some(v);
                if v <= u32::MAX as u64 {
                    fuzz_cfg.ram_addr = Some(v as u32);
                }
            }
            "--fuzz-addr-reg" => {
                i += 1;
                let val = args.get(i).ok_or_else(|| {
                    eprintln!("Error: --fuzz-addr-reg requires a GPR name or index");
                    1
                })?;
                fuzz_cfg.addr_reg = Some(parse_gpr_cli(val, "--fuzz-addr-reg")?);
            }
            "--fuzz-len-reg" => {
                i += 1;
                let val = args.get(i).ok_or_else(|| {
                    eprintln!("Error: --fuzz-len-reg requires a GPR name or index");
                    1
                })?;
                fuzz_cfg.len_reg = Some(parse_gpr_cli(val, "--fuzz-len-reg")?);
            }
            "--fuzz-uart" => {
                fuzz_cfg.inject_uart = true;
            }
            "--fuzz-max-input" => {
                i += 1;
                let val = args.get(i).ok_or_else(|| {
                    eprintln!("Error: --fuzz-max-input requires a byte size");
                    1
                })?;
                fuzz_cfg.max_input_len = val
                    .parse::<usize>()
                    .map_err(|_| {
                        eprintln!("Error: invalid --fuzz-max-input value '{val}'");
                        1
                    })?
                    .max(1);
            }
            "--fuzz-init-pc" => {
                i += 1;
                let val = args.get(i).ok_or_else(|| {
                    eprintln!("Error: --fuzz-init-pc requires a hex/dec PC");
                    1
                })?;
                let v = parse_u64_cli(val, "--fuzz-init-pc")?;
                fuzz_cfg.init_pc64 = Some(v);
                if v <= u32::MAX as u64 {
                    fuzz_cfg.init_pc = Some(v as u32);
                }
            }
            "--fuzz-stop-pc" => {
                i += 1;
                let val = args.get(i).ok_or_else(|| {
                    eprintln!("Error: --fuzz-stop-pc requires a hex/dec PC");
                    1
                })?;
                let v = parse_u64_cli(val, "--fuzz-stop-pc")?;
                fuzz_cfg.stop_pc64 = Some(v);
                if v <= u32::MAX as u64 {
                    fuzz_cfg.stop_pc = Some(v as u32);
                }
            }
            "--fuzz-crash-pc" => {
                i += 1;
                let val = args.get(i).ok_or_else(|| {
                    eprintln!("Error: --fuzz-crash-pc requires a hex/dec PC");
                    1
                })?;
                let v = parse_u64_cli(val, "--fuzz-crash-pc")?;
                fuzz_cfg.crash_pc64 = Some(v);
                if v <= u32::MAX as u64 {
                    fuzz_cfg.crash_pc = Some(v as u32);
                }
            }
            "--fuzz-max-steps" => {
                i += 1;
                let val = args.get(i).ok_or_else(|| {
                    eprintln!("Error: --fuzz-max-steps requires a step count");
                    1
                })?;
                fuzz_cfg.max_steps = val
                    .parse::<u64>()
                    .map_err(|_| {
                        eprintln!("Error: invalid --fuzz-max-steps value '{val}'");
                        1
                    })?
                    .max(1);
            }
            "--fuzz-iters" => {
                i += 1;
                let val = args.get(i).ok_or_else(|| {
                    eprintln!("Error: --fuzz-iters requires an iteration count");
                    1
                })?;
                fuzz_cfg.iterations = Some(val.parse::<u64>().map_err(|_| {
                    eprintln!("Error: invalid --fuzz-iters value '{val}'");
                    1
                })?);
            }
            "-j" | "--fuzz-jobs" => {
                i += 1;
                let val = args.get(i).ok_or_else(|| {
                    eprintln!("Error: --fuzz-jobs requires a worker thread count (0 = auto)");
                    1
                })?;
                fuzz_cfg.jobs = val.parse::<usize>().map_err(|_| {
                    eprintln!("Error: invalid --fuzz-jobs value '{val}'");
                    1
                })?;
            }
            "--fuzz-seed" => {
                i += 1;
                let val = args.get(i).ok_or_else(|| {
                    eprintln!("Error: --fuzz-seed requires a u64 seed");
                    1
                })?;
                fuzz_cfg.seed = val.parse::<u64>().map_err(|_| {
                    eprintln!("Error: invalid --fuzz-seed value '{val}'");
                    1
                })?;
            }
            "--fuzz-timeout-crash" => {
                fuzz_cfg.timeout_as_crash = true;
            }
            "--no-trap-crash" => {
                fuzz_cfg.trap_crash = false;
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

    if image_path.is_none() && load_path.is_none() && !demo_mode {
        print_usage(bin);
        return Err(1);
    }

    Ok(Config {
        arch,
        mmu_sv48,
        enable_gpu,
        fb_size,
        image_path,
        dtb_path,
        kernel_path,
        kernel_addr,
        initrd_path,
        bootargs,
        disk_path,
        disk_rw,
        share_spec,
        net_mode,
        save_path,
        load_path,
        machine,
        smp_cpus,
        smp_mt,
        ram_size,
        use_tohost,
        max_steps,
        no_raw,
        strict_align,
        strict_pmp,
        no_cache,
        enable_c,
        enable_f,
        enable_d,
        enable_b,
        enable_zicond,
        trace,
        stats,
        log_flags,
        gdb_addr,
        ui_addr,
        ui_paused,
        ui_quiet,
        ext_custom,
        coverage_path,
        syms_path,
        profile_path,
        profile_stride,
        time_travel,
        record_path,
        replay_path,
        fuzz_mode,
        fuzz_corpus_dir,
        fuzz_cfg,
        demo_mode,
    })
}

fn build_configured_bus(cfg: &Config, disk_bytes: Option<&[u8]>) -> Result<Bus, String> {
    let mut bus = Bus::with_ram_size(cfg.ram_size, Uart8250::new());
    bus.uart.ui_quiet = cfg.ui_quiet;
    bus.machine = cfg.machine;
    bus.strict_align = cfg.strict_align;

    if cfg.machine == MachineKind::Virt {
        bus.virtio_rng = VirtioRng::new();
    }
    if cfg.enable_gpu {
        bus.enable_gpu(cfg.fb_size.0, cfg.fb_size.1);
    }

    if let Some((dir, tag)) = &cfg.share_spec {
        bus.virtio_9p = Virtio9p::with_root(dir, tag)
            .map_err(|e| format!("failed to attach --share '{dir}:{tag}': {e}"))?;
    }

    if !matches!(cfg.net_mode, NetMode::None) {
        bus.virtio_net = VirtioNet::with_mode(cfg.net_mode.clone())
            .map_err(|e| format!("failed to attach --net: {e}"))?;
    }

    if cfg.disk_rw {
        if let Some(path) = &cfg.disk_path {
            bus.virtio = VirtioBlk::open_rw(path)
                .map_err(|e| format!("failed to open disk '{path}': {e}"))?;
        }
    } else if let Some(disk) = disk_bytes {
        bus.virtio = VirtioBlk::with_disk(disk.to_vec());
    }

    if let Some(ref rec_load) = cfg.replay_path {
        bus.recorder = ReplayTape::load_file(rec_load)
            .map_err(|e| format!("failed to load replay log '{rec_load}': {e}"))?;
    } else if cfg.record_path.is_some() || cfg.time_travel {
        bus.recorder = ReplayTape::record();
    }
    Ok(bus)
}

fn load_machine(
    cfg: &Config,
    image_bytes: Option<&[u8]>,
    kernel_bytes: Option<&[u8]>,
    initrd_bytes: Option<&[u8]>,
    dtb_bytes: Option<&[u8]>,
    disk_bytes: Option<&[u8]>,
) -> Result<Machine, String> {
    let bus = build_configured_bus(cfg, disk_bytes)?;
    let has_disk = cfg.disk_path.is_some();

    let mut machine = Machine::new(bus, cfg.smp_cpus);
    machine.set_enable_c(cfg.enable_c);
    machine.set_enable_f(cfg.enable_f);
    machine.set_enable_d(cfg.enable_d);
    machine.set_enable_b(cfg.enable_b);
    machine.set_enable_zicond(cfg.enable_zicond);
    for hart in &mut machine.harts {
        hart.cache_enabled = !cfg.no_cache;
        hart.trace = cfg.trace;
        hart.log_flags = cfg.log_flags;
        hart.csr.pmp.strict_unconfigured = cfg.strict_pmp;
        if cfg.ext_custom {
            hart.extension = Some(Box::new(CustomDemoExt::new()));
        }
        if cfg.coverage_path.is_some() || cfg.demo_mode {
            hart.coverage = Some(Box::new(CoverageMap::new()));
        }
        if cfg.profile_path.is_some() || cfg.demo_mode {
            hart.profiler = Some(Box::new(CallProfiler::new(cfg.profile_stride)));
        }
    }

    if cfg.demo_mode {
        let (_, demo_syms) = ferris_v::demo::build_demo_with_symbols();
        machine.bus.symbols = demo_syms;
    }

    if let Some(ref sym_file) = cfg.syms_path {
        let sym_txt = fs::read_to_string(sym_file)
            .map_err(|e| format!("failed to read symbol map '{sym_file}': {e}"))?;
        machine.bus.symbols = elf::parse_symbol_map(&sym_txt);
    }

    if let Some(snap_path) = &cfg.load_path {
        snapshot::load_machine_snapshot(&mut machine, snap_path)
            .map_err(|e| format!("failed to load snapshot '{snap_path}': {e}"))?;
        if machine.bus.machine == MachineKind::Virt && !machine.bus.virtio_rng.mmio.attached {
            machine.bus.virtio_rng = VirtioRng::new();
        }
        for hart in &mut machine.harts {
            if cfg.ext_custom {
                hart.extension = Some(Box::new(CustomDemoExt::new()));
            }
            if cfg.coverage_path.is_some() {
                hart.coverage = Some(Box::new(CoverageMap::new()));
            }
            if cfg.profile_path.is_some() {
                hart.profiler = Some(Box::new(CallProfiler::new(cfg.profile_stride)));
            }
        }
        return Ok(machine);
    }

    let image_bytes = image_bytes.ok_or_else(|| "missing image file".to_string())?;
    let mut low_used = 0usize;
    if elf::is_elf(image_bytes) {
        let info = elf::load_elf(&mut machine.bus, image_bytes)?;
        for hart in &mut machine.harts {
            hart.pc = info.entry;
        }
        if cfg.use_tohost {
            machine.bus.tohost_addr = info.tohost_addr;
        }
    } else {
        machine.bus.load_bytes(RAM_BASE, image_bytes)?;
        for hart in &mut machine.harts {
            hart.pc = RAM_BASE;
        }
        low_used = image_bytes.len();
    }

    if let Some(kernel) = kernel_bytes {
        if elf::is_elf(kernel) {
            elf::load_elf(&mut machine.bus, kernel)?;
        } else {
            machine.bus.load_bytes(cfg.kernel_addr, kernel)?;
            if let Some(koff) = cfg.kernel_addr.checked_sub(RAM_BASE) {
                low_used = low_used.max(koff as usize + kernel.len());
            }
        }
    }

    let need_auto_dtb = dtb_bytes.is_none()
        && (!elf::is_elf64(image_bytes)
            || (!cfg.use_tohost && cfg.machine == MachineKind::Virt)
            || kernel_bytes.is_some()
            || initrd_bytes.is_some()
            || cfg.bootargs.is_some());

    let dtb_owned;
    let (final_dtb, initrd_placement): (Option<&[u8]>, Option<(usize, u32)>) =
        if let Some(explicit) = dtb_bytes {
            let dtb_off = cfg
                .ram_size
                .checked_sub(explicit.len())
                .ok_or_else(|| "DTB exceeds RAM size".to_string())?
                & !0x7;
            let initrd_pos = if let Some(initrd) = initrd_bytes {
                let off = dtb_off
                    .checked_sub(initrd.len())
                    .ok_or_else(|| "initrd + DTB exceed RAM size".to_string())?
                    & !0xFFF;
                Some((off, RAM_BASE + off as u32))
            } else {
                None
            };
            (Some(explicit), initrd_pos)
        } else if need_auto_dtb {
            let probe = fdt::generate_dtb(&FdtConfig {
                machine: cfg.machine,
                ram_size: cfg.ram_size as u64,
                smp_cpus: cfg.smp_cpus,
                enable_c: cfg.enable_c,
                enable_f: cfg.enable_f,
                enable_d: cfg.enable_d,
                enable_b: cfg.enable_b,
                enable_zicond: cfg.enable_zicond,
                has_disk,
                has_rng: cfg.machine == MachineKind::Virt,
                has_9p: cfg.share_spec.is_some(),
                has_net: !matches!(cfg.net_mode, NetMode::None),
                has_gpu: cfg.enable_gpu,
                fb_width: cfg.fb_size.0,
                fb_height: cfg.fb_size.1,
                bootargs: cfg.bootargs.as_deref(),
                initrd: initrd_bytes.map(|_| (0, 0)),
                ..Default::default()
            });
            let dtb_off = cfg
                .ram_size
                .checked_sub(probe.len())
                .ok_or_else(|| "auto-DTB exceeds RAM size".to_string())?
                & !0x7;
            let initrd_pos = if let Some(initrd) = initrd_bytes {
                let off = dtb_off
                    .checked_sub(initrd.len())
                    .ok_or_else(|| "initrd + auto-DTB exceed RAM size".to_string())?
                    & !0xFFF;
                Some((off, RAM_BASE + off as u32))
            } else {
                None
            };
            dtb_owned = fdt::generate_dtb(&FdtConfig {
                machine: cfg.machine,
                ram_size: cfg.ram_size as u64,
                smp_cpus: cfg.smp_cpus,
                enable_c: cfg.enable_c,
                enable_f: cfg.enable_f,
                enable_d: cfg.enable_d,
                enable_b: cfg.enable_b,
                enable_zicond: cfg.enable_zicond,
                has_disk,
                has_rng: cfg.machine == MachineKind::Virt,
                has_9p: cfg.share_spec.is_some(),
                has_net: !matches!(cfg.net_mode, NetMode::None),
                has_gpu: cfg.enable_gpu,
                fb_width: cfg.fb_size.0,
                fb_height: cfg.fb_size.1,
                bootargs: cfg.bootargs.as_deref(),
                initrd: initrd_pos.map(|(_, s)| (s, s + initrd_bytes.unwrap().len() as u32)),
                ..Default::default()
            });
            (Some(dtb_owned.as_slice()), initrd_pos)
        } else {
            (None, None)
        };

    if let (Some(initrd), Some((off, addr))) = (initrd_bytes, initrd_placement) {
        if off < low_used {
            return Err("initrd placement overlaps image/kernel in RAM".to_string());
        }
        machine.bus.load_bytes(addr, initrd)?;
    }

    if let Some(dtb) = final_dtb {
        let dtb_off = cfg
            .ram_size
            .checked_sub(dtb.len())
            .ok_or_else(|| "DTB exceeds RAM size".to_string())?
            & !0x7;
        let dtb_addr = RAM_BASE + dtb_off as u32;
        if dtb_off < low_used {
            return Err("DTB placement overlaps image/kernel in RAM".to_string());
        }
        machine.bus.load_bytes(dtb_addr, dtb)?;
        for hart in &mut machine.harts {
            hart.regs[10] = hart.hart_id as u32; // a0 = mhartid
            hart.regs[11] = dtb_addr; // a1 = DTB physical address
        }
    }

    Ok(machine)
}

/// Restores terminal line/echo state automatically when dropped.
struct RawTerminalGuard {
    #[cfg(unix)]
    saved_stty: Option<String>,
    #[cfg(windows)]
    saved_in_mode: Option<(isize, u32)>,
    #[cfg(windows)]
    saved_out_mode: Option<(isize, u32)>,
}

impl RawTerminalGuard {
    fn enter(disabled: bool) -> Self {
        if disabled || !io::stdin().is_terminal() {
            return Self {
                #[cfg(unix)]
                saved_stty: None,
                #[cfg(windows)]
                saved_in_mode: None,
                #[cfg(windows)]
                saved_out_mode: None,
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
            const STD_OUTPUT_HANDLE: u32 = -11i32 as u32;
            const ENABLE_PROCESSED_INPUT: u32 = 0x0001;
            const ENABLE_LINE_INPUT: u32 = 0x0002;
            const ENABLE_ECHO_INPUT: u32 = 0x0004;
            const ENABLE_VIRTUAL_TERMINAL_PROCESSING: u32 = 0x0004;

            extern "system" {
                fn GetStdHandle(nStdHandle: u32) -> isize;
                fn GetConsoleMode(hConsoleHandle: isize, lpMode: *mut u32) -> i32;
                fn SetConsoleMode(hConsoleHandle: isize, dwMode: u32) -> i32;
            }

            let mut saved_in_mode = None;
            let mut saved_out_mode = None;
            unsafe {
                let in_handle = GetStdHandle(STD_INPUT_HANDLE);
                let mut mode = 0u32;
                if in_handle != 0 && in_handle != -1 && GetConsoleMode(in_handle, &mut mode) != 0 {
                    let raw =
                        mode & !(ENABLE_LINE_INPUT | ENABLE_ECHO_INPUT | ENABLE_PROCESSED_INPUT);
                    if SetConsoleMode(in_handle, raw) != 0 {
                        saved_in_mode = Some((in_handle, mode));
                    }
                }
                let out_handle = GetStdHandle(STD_OUTPUT_HANDLE);
                let mut out_mode = 0u32;
                if out_handle != 0
                    && out_handle != -1
                    && GetConsoleMode(out_handle, &mut out_mode) != 0
                {
                    let vt = out_mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING;
                    if SetConsoleMode(out_handle, vt) != 0 {
                        saved_out_mode = Some((out_handle, out_mode));
                    }
                }
            }
            Self {
                saved_in_mode,
                saved_out_mode,
            }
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
        {
            extern "system" {
                fn SetConsoleMode(hConsoleHandle: isize, dwMode: u32) -> i32;
            }
            if let Some((handle, mode)) = self.saved_in_mode {
                unsafe {
                    let _ = SetConsoleMode(handle, mode);
                }
            }
            if let Some((handle, mode)) = self.saved_out_mode {
                unsafe {
                    let _ = SetConsoleMode(handle, mode);
                }
            }
        }
    }
}

pub fn main() -> ExitCode {
    let cfg = match parse_args() {
        Ok(c) => c,
        Err(code) => return ExitCode::from(code as u8),
    };

    let demo_bytes = if cfg.demo_mode && cfg.image_path.is_none() {
        Some(ferris_v::demo::build_demo_firmware())
    } else {
        None
    };

    let image_bytes = match &cfg.image_path {
        Some(path) => match fs::read(path) {
            Ok(b) => Some(b),
            Err(e) => {
                eprintln!("Failed to read image '{path}': {e}");
                return ExitCode::from(1);
            }
        },
        None => demo_bytes,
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

    let kernel_bytes = match &cfg.kernel_path {
        Some(path) => match fs::read(path) {
            Ok(b) => Some(b),
            Err(e) => {
                eprintln!("Failed to read kernel '{path}': {e}");
                return ExitCode::from(1);
            }
        },
        None => None,
    };

    let initrd_bytes = match &cfg.initrd_path {
        Some(path) => match fs::read(path) {
            Ok(b) => Some(b),
            Err(e) => {
                eprintln!("Failed to read initrd '{path}': {e}");
                return ExitCode::from(1);
            }
        },
        None => None,
    };

    let disk_bytes = match (&cfg.disk_path, cfg.disk_rw) {
        (Some(path), false) => match fs::read(path) {
            Ok(b) => Some(b),
            Err(e) => {
                eprintln!("Failed to read disk '{path}': {e}");
                return ExitCode::from(1);
            }
        },
        _ => None,
    };

    let _raw_guard = RawTerminalGuard::enter(
        cfg.no_raw || cfg.use_tohost || cfg.gdb_addr.is_some() || cfg.ui_addr.is_some(),
    );
    let run_start = Instant::now();

    let use_rv64 = match cfg.arch {
        ArchMode::Rv64 => true,
        ArchMode::Rv32 => false,
        ArchMode::Auto => {
            cfg.load_path
                .as_deref()
                .is_some_and(snapshot::is_rv64_snapshot)
                || image_bytes.as_deref().is_some_and(elf::is_elf64)
                || kernel_bytes.as_deref().is_some_and(elf::is_elf64)
        }
    };

    if use_rv64 {
        return run_rv64(
            &cfg,
            image_bytes.as_deref(),
            kernel_bytes.as_deref(),
            initrd_bytes.as_deref(),
            dtb_bytes.as_deref(),
            disk_bytes.as_deref(),
            run_start,
        );
    }

    loop {
        let mut machine = match load_machine(
            &cfg,
            image_bytes.as_deref(),
            kernel_bytes.as_deref(),
            initrd_bytes.as_deref(),
            dtb_bytes.as_deref(),
            disk_bytes.as_deref(),
        ) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("Initialization error: {e}");
                return ExitCode::from(1);
            }
        };

        if let Some(addr) = &cfg.ui_addr {
            let fuzz_dir = cfg.fuzz_cfg.out_dir.as_deref().filter(|p| p.exists());
            let live_fuzz = if cfg.fuzz_cfg.ram_addr.is_some() || cfg.fuzz_cfg.inject_uart {
                let seeds = cfg
                    .fuzz_corpus_dir
                    .as_deref()
                    .map(load_fuzz_seeds)
                    .unwrap_or_default();
                Some((cfg.fuzz_cfg.clone(), seeds))
            } else {
                None
            };
            if let Err(e) = ui::serve_machine_ui_with_fuzz_cfg(
                &mut machine,
                addr,
                cfg.ui_paused,
                fuzz_dir,
                live_fuzz,
            ) {
                eprintln!("Web UI server error: {e}");
                return ExitCode::from(1);
            }
            if let Err(e) = finish_server_exit(&machine, &cfg, run_start) {
                eprintln!("{e}");
                return ExitCode::from(1);
            }
            break;
        }

        if cfg.fuzz_mode {
            let seeds = cfg
                .fuzz_corpus_dir
                .as_deref()
                .map(load_fuzz_seeds)
                .unwrap_or_default();
            let mut engine = match FuzzerEngine::new(&mut machine, cfg.fuzz_cfg.clone(), seeds) {
                Ok(e) => e,
                Err(e) => {
                    eprintln!("Fuzzer initialization error: {e}");
                    return ExitCode::from(1);
                }
            };
            let stats = if cfg.fuzz_cfg.jobs != 1 {
                engine.run_parallel(&mut machine, cfg.fuzz_cfg.jobs, None)
            } else {
                engine.run_campaign(&mut machine, None)
            };
            print_fuzz_summary(&stats);
            if let Err(e) = save_runtime_outputs(&machine, &cfg) {
                eprintln!("{e}");
                return ExitCode::from(1);
            }
            break;
        }

        if let Some(addr) = &cfg.gdb_addr {
            let res = if cfg.time_travel {
                gdb::serve_machine_time_travel(&mut machine, addr)
            } else {
                gdb::serve_machine(&mut machine, addr)
            };
            if let Err(e) = res {
                eprintln!("GDB server error: {e}");
                return ExitCode::from(1);
            }
            if let Err(e) = finish_server_exit(&machine, &cfg, run_start) {
                eprintln!("{e}");
                return ExitCode::from(1);
            }
            break;
        }

        let mut total_steps = 0u64;
        let smp = machine.harts.len();
        let ticks_per_us = if machine.bus.machine == MachineKind::Virt {
            10
        } else {
            1
        };

        loop {
            match machine.bus.uart.take_monitor_request() {
                MONITOR_HELP => {
                    eprintln!("[monitor] Ctrl+A shortcuts: x/q=exit | h/?=help | i=cpu-info | t=toggle-trace");
                }
                MONITOR_INFO => {
                    let h0 = &machine.harts[0];
                    eprintln!(
                        "[monitor] smp={} h0: pc={:#010x} priv={} instret={} wfi={} mtime={} satp={:#010x} mstatus={:#010x}",
                        smp,
                        h0.pc,
                        h0.priv_mode,
                        h0.instret,
                        h0.wfi,
                        machine.bus.clint.mtime,
                        h0.csr.satp,
                        h0.csr.mstatus
                    );
                }
                MONITOR_TRACE => {
                    let new_state = !machine.harts[0].trace;
                    for hart in &mut machine.harts {
                        hart.trace = new_state;
                    }
                    eprintln!("[monitor] instruction trace = {new_state}");
                }
                _ => {}
            }

            if machine.should_stop() || machine.bus.uart.host_exit_requested() {
                break;
            }
            if let Some(limit) = cfg.max_steps {
                if total_steps >= limit {
                    break;
                }
            }

            if machine.all_wfi() {
                let before = Instant::now();
                let mut next_dl = machine.bus.clint.next_deadline(smp);
                for hart in &machine.harts {
                    if (hart.csr.menvcfgh & MENVCFGH_STCE) != 0 {
                        next_dl = next_dl.min(hart.csr.stimecmp);
                    }
                }
                let ticks_left = next_dl.saturating_sub(machine.bus.clint.mtime);
                let us_left = ticks_left.div_ceil(ticks_per_us);
                let cap_us = us_left.clamp(50, 1000);
                machine
                    .bus
                    .wait_uart_rx_timeout(Duration::from_micros(cap_us));
                let elapsed_us = before.elapsed().as_micros().max(1) as u64;
                machine
                    .bus
                    .clint
                    .tick(elapsed_us.saturating_mul(ticks_per_us));
                machine.bus.sync_irqs(true);
                let before_i: u64 = machine.harts.iter().map(|h| h.instret).sum();
                machine.run_round(1);
                let after_i: u64 = machine.harts.iter().map(|h| h.instret).sum();
                total_steps += after_i.saturating_sub(before_i).max(1);
                continue;
            }

            // Execute in tight batches for throughput while keeping SMP quantum fine-grained.
            if smp == 1 {
                let batch = match cfg.max_steps {
                    Some(limit) => (limit - total_steps).min(8192) as usize,
                    None => 8192,
                };
                let before_i = machine.harts[0].instret;
                machine.run_round(batch);
                let ran = machine.harts[0].instret.saturating_sub(before_i).max(1);
                total_steps += ran;
            } else {
                let mut rounds = 0usize;
                while rounds < 32 && !machine.should_stop() && !machine.all_wfi() {
                    let rem = cfg
                        .max_steps
                        .map(|limit| limit.saturating_sub(total_steps))
                        .unwrap_or(64);
                    if rem == 0 {
                        break;
                    }
                    let quantum = (rem as usize).min(64);
                    let before_i: u64 = machine.harts.iter().map(|h| h.instret).sum();
                    if cfg.smp_mt {
                        machine.run_round_parallel(quantum);
                    } else {
                        machine.run_round(quantum);
                    }
                    let after_i: u64 = machine.harts.iter().map(|h| h.instret).sum();
                    total_steps += after_i.saturating_sub(before_i).max(1);
                    rounds += 1;
                }
            }
        }

        let total_instret: u64 = machine.harts.iter().map(|h| h.instret).sum();
        if cfg.stats {
            let secs = run_start.elapsed().as_secs_f64().max(1e-9);
            eprintln!(
                "Stats: {} instructions in {:.3}s ({:.2} MIPS)",
                total_instret,
                secs,
                (total_instret as f64 / 1e6) / secs
            );
            #[cfg(all(feature = "jit", any(target_arch = "x86_64", target_arch = "aarch64")))]
            eprintln!(
                "JIT: compiled={} execs={} bailouts={}",
                machine.bus.jit_cache.compiled_blocks,
                machine.bus.jit_cache.jit_execs,
                machine.bus.jit_cache.jit_bailouts
            );
        }

        if let Some(tohost) = machine.bus.tohost_value {
            if cfg.disk_rw && machine.bus.virtio.dirty {
                let _ = machine.bus.virtio.sync();
            }
            if let Err(e) = save_runtime_outputs(&machine, &cfg) {
                eprintln!("{e}");
                return ExitCode::from(1);
            }
            if let Some(save_path) = &cfg.save_path {
                if let Err(e) = snapshot::save_machine_snapshot(&machine, save_path) {
                    eprintln!("Failed to save snapshot '{save_path}': {e}");
                    return ExitCode::from(1);
                }
            }
            if tohost == 1 {
                return ExitCode::SUCCESS;
            }
            eprintln!(
                "Test failed with tohost = {tohost:#010x} (code {})",
                tohost >> 1
            );
            return ExitCode::from(1);
        }

        if cfg.disk_rw && machine.bus.virtio.dirty {
            let _ = machine.bus.virtio.sync();
        }

        if let Err(e) = save_runtime_outputs(&machine, &cfg) {
            eprintln!("{e}");
            return ExitCode::from(1);
        }

        if let Some(save_path) = &cfg.save_path {
            if let Err(e) = snapshot::save_machine_snapshot(&machine, save_path) {
                eprintln!("Failed to save snapshot '{save_path}': {e}");
                return ExitCode::from(1);
            }
        }

        if machine.any_reboot_requested() {
            continue;
        }

        break;
    }

    ExitCode::SUCCESS
}

fn finish_server_exit(machine: &Machine, cfg: &Config, run_start: Instant) -> Result<(), String> {
    save_runtime_outputs(machine, cfg)?;
    if cfg.stats {
        let total_instret: u64 = machine.harts.iter().map(|h| h.instret).sum();
        let secs = run_start.elapsed().as_secs_f64().max(1e-9);
        eprintln!(
            "Stats: {} instructions in {:.3}s ({:.2} MIPS)",
            total_instret,
            secs,
            (total_instret as f64 / 1e6) / secs
        );
    }
    Ok(())
}

fn print_fuzz_summary(stats: &FuzzStats) {
    eprintln!(
        "Fuzz done: {} iters in {:.3}s ({:.1} exec/s) | edges={} | corpus={} | cmplog={} hits ({} cmp) | crashes={} (unique={}) | timeouts={} | CoW pages={}",
        stats.iterations,
        stats.elapsed_secs,
        stats.execs_per_sec,
        stats.unique_edges,
        stats.corpus_len,
        stats.cmplog_hits,
        stats.cmplog_entries,
        stats.total_crashes,
        stats.unique_crashes,
        stats.timeouts,
        stats.total_dirty_pages_restored,
    );
    for c in &stats.crashes {
        eprintln!(
            "  crash #{}: {} (cause={}, pc={:#010x}, tval={:#010x}, iter={})",
            c.id, c.dir_name, c.cause, c.pc, c.tval, c.iter
        );
    }
}

fn write_runtime_outputs<'a>(
    bus: &Bus,
    cfg: &Config,
    covs: impl Iterator<Item = &'a CoverageMap>,
    profs: impl Iterator<Item = &'a CallProfiler>,
) -> Result<(), String> {
    if let Some(cov_path) = &cfg.coverage_path {
        let mut combined = [0u8; ferris_v::ext::COVERAGE_MAP_SIZE];
        let mut total_hits = 0u64;
        for cov in covs {
            total_hits += cov.total_edges;
            for (dst, &src) in combined.iter_mut().zip(cov.bitmap.iter()) {
                *dst = dst.saturating_add(src);
            }
        }
        let unique = combined.iter().filter(|&&b| b > 0).count();
        fs::write(cov_path, combined)
            .map_err(|e| format!("Failed to save coverage map '{cov_path}': {e}"))?;
        eprintln!(
            "Coverage: {} unique edges ({:.2}% of 64 KiB map), {} total transitions -> {}",
            unique,
            (unique as f64 * 100.0) / (ferris_v::ext::COVERAGE_MAP_SIZE as f64),
            total_hits,
            cov_path
        );
    }
    if let Some(prof_path) = &cfg.profile_path {
        let mut combined = String::new();
        let mut total_samples = 0u64;
        for prof in profs {
            total_samples += prof.total_samples;
            combined.push_str(&prof.export_folded(&bus.symbols));
        }
        fs::write(prof_path, combined)
            .map_err(|e| format!("Failed to save profile '{prof_path}': {e}"))?;
        eprintln!("Profile: {total_samples} samples -> {prof_path}");
    }
    if let Some(rec_path) = &cfg.record_path {
        bus.recorder
            .save_file(rec_path)
            .map_err(|e| format!("Failed to save replay log '{rec_path}': {e}"))?;
        eprintln!(
            "Replay log: {} non-deterministic events -> {}",
            bus.recorder.events.len(),
            rec_path
        );
    }
    Ok(())
}

fn save_runtime_outputs(machine: &Machine, cfg: &Config) -> Result<(), String> {
    write_runtime_outputs(
        &machine.bus,
        cfg,
        machine.harts.iter().filter_map(|h| h.coverage.as_deref()),
        machine.harts.iter().filter_map(|h| h.profiler.as_deref()),
    )
}

fn save_runtime_outputs64(machine: &Machine64, cfg: &Config) -> Result<(), String> {
    write_runtime_outputs(
        &machine.bus,
        cfg,
        machine.harts.iter().filter_map(|h| h.coverage.as_ref()),
        machine.harts.iter().filter_map(|h| h.profiler.as_ref()),
    )
}

fn load_fuzz_seeds(dir: &Path) -> Vec<Vec<u8>> {
    let mut seeds = Vec::new();
    let Ok(entries) = fs::read_dir(dir) else {
        return seeds;
    };
    let mut paths: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .collect();
    paths.sort();
    for p in paths {
        if let Ok(bytes) = fs::read(p) {
            seeds.push(bytes);
        }
    }
    seeds
}

fn load_machine64(
    cfg: &Config,
    image_bytes: Option<&[u8]>,
    kernel_bytes: Option<&[u8]>,
    initrd_bytes: Option<&[u8]>,
    dtb_bytes: Option<&[u8]>,
    disk_bytes: Option<&[u8]>,
) -> Result<Machine64, String> {
    let bus = build_configured_bus(cfg, disk_bytes)?;
    let has_disk = cfg.disk_path.is_some();

    let mut machine = Machine64::new(bus, cfg.smp_cpus);
    machine.set_enable_c(cfg.enable_c);
    machine.set_enable_f(cfg.enable_f);
    machine.set_enable_d(cfg.enable_d);
    machine.set_enable_b(cfg.enable_b);
    machine.set_enable_zicond(cfg.enable_zicond);
    for hart in &mut machine.harts {
        hart.no_cache = cfg.no_cache;
        hart.trace = cfg.trace;
        hart.log_flags = cfg.log_flags;
        hart.csr.pmp.strict_unconfigured = cfg.strict_pmp;
        if cfg.coverage_path.is_some() {
            hart.coverage = Some(CoverageMap::new());
        }
        if cfg.profile_path.is_some() {
            hart.profiler = Some(CallProfiler::new(cfg.profile_stride));
        }
    }

    if let Some(ref sym_file) = cfg.syms_path {
        let sym_txt = fs::read_to_string(sym_file)
            .map_err(|e| format!("failed to read symbol map '{sym_file}': {e}"))?;
        machine.bus.symbols = elf::parse_symbol_map(&sym_txt);
    }

    if let Some(snap_path) = &cfg.load_path {
        snapshot::load_machine64_snapshot(&mut machine, snap_path)
            .map_err(|e| format!("failed to load RV64 snapshot '{snap_path}': {e}"))?;
        if machine.bus.machine == MachineKind::Virt && !machine.bus.virtio_rng.mmio.attached {
            machine.bus.virtio_rng = VirtioRng::new();
        }
        for hart in &mut machine.harts {
            if cfg.coverage_path.is_some() {
                hart.coverage = Some(CoverageMap::new());
            }
            if cfg.profile_path.is_some() {
                hart.profiler = Some(CallProfiler::new(cfg.profile_stride));
            }
        }
        return Ok(machine);
    }

    let image_bytes = image_bytes.ok_or_else(|| "missing image file".to_string())?;
    let mut low_used = 0usize;
    if elf::is_elf64(image_bytes) {
        let info = elf::load_elf64(&mut machine.bus, image_bytes)?;
        for hart in &mut machine.harts {
            hart.pc = info.entry;
        }
        if cfg.use_tohost {
            machine.bus.tohost_addr64 = info.tohost_addr;
        }
    } else if elf::is_elf(image_bytes) {
        return Err("ELF32 binary passed with --arch rv64".to_string());
    } else {
        machine.bus.load_bytes_u64(RAM_BASE as u64, image_bytes)?;
        for hart in &mut machine.harts {
            hart.pc = RAM_BASE as u64;
        }
        low_used = image_bytes.len();
    }

    if let Some(kernel) = kernel_bytes {
        if elf::is_elf64(kernel) {
            elf::load_elf64(&mut machine.bus, kernel)?;
        } else {
            machine.bus.load_bytes_u64(cfg.kernel_addr as u64, kernel)?;
            if let Some(koff) = cfg.kernel_addr.checked_sub(RAM_BASE) {
                low_used = low_used.max(koff as usize + kernel.len());
            }
        }
    }

    let need_auto_dtb = dtb_bytes.is_none()
        && (!elf::is_elf64(image_bytes)
            || (!cfg.use_tohost && cfg.machine == MachineKind::Virt)
            || kernel_bytes.is_some()
            || initrd_bytes.is_some()
            || cfg.bootargs.is_some());

    let dtb_owned;
    let (final_dtb, initrd_placement): (Option<&[u8]>, Option<(usize, u32)>) =
        if let Some(explicit) = dtb_bytes {
            let dtb_off = cfg
                .ram_size
                .checked_sub(explicit.len())
                .ok_or_else(|| "DTB exceeds RAM size".to_string())?
                & !0x7;
            let initrd_pos = if let Some(initrd) = initrd_bytes {
                let off = dtb_off
                    .checked_sub(initrd.len())
                    .ok_or_else(|| "initrd + DTB exceed RAM size".to_string())?
                    & !0xFFF;
                Some((off, RAM_BASE + off as u32))
            } else {
                None
            };
            (Some(explicit), initrd_pos)
        } else if need_auto_dtb {
            let probe = fdt::generate_dtb(&FdtConfig {
                machine: cfg.machine,
                ram_size: cfg.ram_size as u64,
                smp_cpus: cfg.smp_cpus,
                enable_c: cfg.enable_c,
                enable_f: cfg.enable_f,
                enable_d: cfg.enable_d,
                enable_b: cfg.enable_b,
                enable_zicond: cfg.enable_zicond,
                is_rv64: true,
                mmu_sv48: cfg.mmu_sv48,
                has_disk,
                has_rng: cfg.machine == MachineKind::Virt,
                has_9p: cfg.share_spec.is_some(),
                has_net: !matches!(cfg.net_mode, NetMode::None),
                has_gpu: cfg.enable_gpu,
                fb_width: cfg.fb_size.0,
                fb_height: cfg.fb_size.1,
                bootargs: cfg.bootargs.as_deref(),
                initrd: initrd_bytes.map(|_| (0, 0)),
            });
            let dtb_off = cfg
                .ram_size
                .checked_sub(probe.len())
                .ok_or_else(|| "auto-DTB exceeds RAM size".to_string())?
                & !0x7;
            let initrd_pos = if let Some(initrd) = initrd_bytes {
                let off = dtb_off
                    .checked_sub(initrd.len())
                    .ok_or_else(|| "initrd + auto-DTB exceed RAM size".to_string())?
                    & !0xFFF;
                Some((off, RAM_BASE + off as u32))
            } else {
                None
            };
            dtb_owned = fdt::generate_dtb(&FdtConfig {
                machine: cfg.machine,
                ram_size: cfg.ram_size as u64,
                smp_cpus: cfg.smp_cpus,
                enable_c: cfg.enable_c,
                enable_f: cfg.enable_f,
                enable_d: cfg.enable_d,
                enable_b: cfg.enable_b,
                enable_zicond: cfg.enable_zicond,
                is_rv64: true,
                mmu_sv48: cfg.mmu_sv48,
                has_disk,
                has_rng: cfg.machine == MachineKind::Virt,
                has_9p: cfg.share_spec.is_some(),
                has_net: !matches!(cfg.net_mode, NetMode::None),
                has_gpu: cfg.enable_gpu,
                fb_width: cfg.fb_size.0,
                fb_height: cfg.fb_size.1,
                bootargs: cfg.bootargs.as_deref(),
                initrd: initrd_pos.map(|(_, s)| (s, s + initrd_bytes.unwrap().len() as u32)),
            });
            (Some(dtb_owned.as_slice()), initrd_pos)
        } else {
            (None, None)
        };

    if let (Some(initrd), Some((off, addr))) = (initrd_bytes, initrd_placement) {
        if off < low_used {
            return Err("initrd placement overlaps image/kernel in RAM".to_string());
        }
        machine.bus.load_bytes_u64(addr as u64, initrd)?;
    }
    if let Some(dtb) = final_dtb {
        let dtb_off = cfg
            .ram_size
            .checked_sub(dtb.len())
            .ok_or_else(|| "DTB exceeds RAM size".to_string())?
            & !0x7;
        let dtb_addr = RAM_BASE as u64 + dtb_off as u64;
        if dtb_off < low_used {
            return Err("DTB placement overlaps image/kernel in RAM".to_string());
        }
        machine.bus.load_bytes_u64(dtb_addr, dtb)?;
        for hart in &mut machine.harts {
            hart.regs[10] = hart.hart_id as u64;
            hart.regs[11] = dtb_addr;
        }
    }

    Ok(machine)
}

fn run_rv64(
    cfg: &Config,
    image_bytes: Option<&[u8]>,
    kernel_bytes: Option<&[u8]>,
    initrd_bytes: Option<&[u8]>,
    dtb_bytes: Option<&[u8]>,
    disk_bytes: Option<&[u8]>,
    run_start: Instant,
) -> ExitCode {
    loop {
        let mut machine = match load_machine64(
            cfg,
            image_bytes,
            kernel_bytes,
            initrd_bytes,
            dtb_bytes,
            disk_bytes,
        ) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("Initialization error: {e}");
                return ExitCode::from(1);
            }
        };

        if let Some(addr) = &cfg.ui_addr {
            let fuzz_dir = cfg.fuzz_cfg.out_dir.as_deref().filter(|p| p.exists());
            let live_fuzz = if cfg.fuzz_cfg.ram_addr_u64().is_some() || cfg.fuzz_cfg.inject_uart {
                let seeds = cfg
                    .fuzz_corpus_dir
                    .as_deref()
                    .map(load_fuzz_seeds)
                    .unwrap_or_default();
                Some((cfg.fuzz_cfg.clone(), seeds))
            } else {
                None
            };
            if let Err(e) = ui::serve_machine64_ui_with_fuzz_cfg(
                &mut machine,
                addr,
                cfg.ui_paused,
                fuzz_dir,
                live_fuzz,
            ) {
                eprintln!("Web UI server error: {e}");
                return ExitCode::from(1);
            }
            if let Err(e) = save_runtime_outputs64(&machine, cfg) {
                eprintln!("{e}");
                return ExitCode::from(1);
            }
            break;
        }

        if cfg.fuzz_mode {
            let seeds = cfg
                .fuzz_corpus_dir
                .as_deref()
                .map(load_fuzz_seeds)
                .unwrap_or_default();
            let mut engine = match FuzzerEngine64::new(&mut machine, cfg.fuzz_cfg.clone(), seeds) {
                Ok(e) => e,
                Err(e) => {
                    eprintln!("RV64 fuzzer initialization error: {e}");
                    return ExitCode::from(1);
                }
            };
            let stats = if cfg.fuzz_cfg.jobs != 1 {
                engine.run_parallel(&mut machine, cfg.fuzz_cfg.jobs, None)
            } else {
                engine.run_campaign(&mut machine, None)
            };
            print_fuzz_summary(&stats);
            if let Err(e) = save_runtime_outputs64(&machine, cfg) {
                eprintln!("{e}");
                return ExitCode::from(1);
            }
            break;
        }

        if let Some(addr) = &cfg.gdb_addr {
            let res = if cfg.time_travel {
                gdb::serve_machine64_time_travel(&mut machine, addr)
            } else {
                gdb::serve_machine64(&mut machine, addr)
            };
            if let Err(e) = res {
                eprintln!("GDB server error: {e}");
                return ExitCode::from(1);
            }
            if let Err(e) = save_runtime_outputs64(&machine, cfg) {
                eprintln!("{e}");
                return ExitCode::from(1);
            }
            break;
        }

        let mut total_steps = 0u64;
        let smp = machine.harts.len();
        let ticks_per_us = if machine.bus.machine == MachineKind::Virt {
            10
        } else {
            1
        };
        let should_stop = |m: &Machine64| {
            m.harts.iter().all(|h| h.halted)
                || m.bus.tohost_value64.is_some()
                || m.bus.syscon_action.is_some()
        };

        loop {
            if should_stop(&machine) || machine.bus.uart.host_exit_requested() {
                break;
            }
            if let Some(limit) = cfg.max_steps {
                if total_steps >= limit {
                    break;
                }
            }
            if machine.harts.iter().all(|h| h.wfi || h.halted) {
                let before = Instant::now();
                let mut next_dl = machine.bus.clint.next_deadline(smp);
                for h in &machine.harts {
                    if (h.csr.menvcfg & MENVCFG_STCE) != 0 {
                        next_dl = next_dl.min(h.csr.stimecmp);
                    }
                }
                let ticks_left = next_dl.saturating_sub(machine.bus.clint.mtime);
                let cap_us = ticks_left.div_ceil(ticks_per_us).clamp(50, 1000);
                machine
                    .bus
                    .wait_uart_rx_timeout(Duration::from_micros(cap_us));
                let elapsed_us = before.elapsed().as_micros().max(1) as u64;
                machine
                    .bus
                    .clint
                    .tick(elapsed_us.saturating_mul(ticks_per_us));
                machine.bus.sync_irqs(true);
                let before_i: u64 = machine.harts.iter().map(|h| h.csr.minstret).sum();
                machine.run_round(1);
                let after_i: u64 = machine.harts.iter().map(|h| h.csr.minstret).sum();
                total_steps += after_i.saturating_sub(before_i).max(1);
                continue;
            }
            let rem = cfg
                .max_steps
                .map(|limit| limit.saturating_sub(total_steps))
                .unwrap_or(8192);
            let batch = if smp == 1 {
                (rem as usize).min(8192)
            } else {
                (rem as usize).min(64)
            };
            let before_i: u64 = machine.harts.iter().map(|h| h.csr.minstret).sum();
            if cfg.smp_mt && smp > 1 {
                machine.run_round_parallel(batch.max(1));
            } else {
                machine.run_round(batch.max(1));
            }
            let after_i: u64 = machine.harts.iter().map(|h| h.csr.minstret).sum();
            total_steps += after_i.saturating_sub(before_i).max(1);
        }

        if cfg.stats {
            let total_instret: u64 = machine.harts.iter().map(|h| h.csr.minstret).sum();
            let secs = run_start.elapsed().as_secs_f64().max(1e-9);
            eprintln!(
                "Stats (rv64): {} instructions in {:.3}s ({:.2} MIPS)",
                total_instret,
                secs,
                (total_instret as f64 / 1e6) / secs
            );
            #[cfg(all(feature = "jit", target_arch = "x86_64"))]
            for h in &machine.harts {
                eprintln!(
                    "JIT64[h{}]: compiled={} execs={} bailouts={}",
                    h.hart_id, h.jit64.compiled_blocks, h.jit64.jit_execs, h.jit64.jit_bailouts
                );
            }
        }

        if let Some(tohost) = machine.bus.tohost_value64 {
            if cfg.disk_rw && machine.bus.virtio.dirty {
                let _ = machine.bus.virtio.sync();
            }
            if let Err(e) = save_runtime_outputs64(&machine, cfg) {
                eprintln!("{e}");
                return ExitCode::from(1);
            }
            if let Some(save_path) = &cfg.save_path {
                if let Err(e) = snapshot::save_machine64_snapshot(&machine, save_path) {
                    eprintln!("Failed to save RV64 snapshot '{save_path}': {e}");
                    return ExitCode::from(1);
                }
            }
            if tohost == 1 {
                return ExitCode::SUCCESS;
            }
            eprintln!(
                "Test failed with tohost = {tohost:#018x} (code {})",
                tohost >> 1
            );
            return ExitCode::from(1);
        }

        if cfg.disk_rw && machine.bus.virtio.dirty {
            let _ = machine.bus.virtio.sync();
        }
        if let Err(e) = save_runtime_outputs64(&machine, cfg) {
            eprintln!("{e}");
            return ExitCode::from(1);
        }
        if let Some(save_path) = &cfg.save_path {
            if let Err(e) = snapshot::save_machine64_snapshot(&machine, save_path) {
                eprintln!("Failed to save RV64 snapshot '{save_path}': {e}");
                return ExitCode::from(1);
            }
        }
        if matches!(
            machine.bus.syscon_action,
            Some(ferris_v::bus::SysconAction::Reboot)
        ) {
            continue;
        }
        break;
    }

    ExitCode::SUCCESS
}
