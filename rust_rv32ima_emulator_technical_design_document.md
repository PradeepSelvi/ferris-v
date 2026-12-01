# Technical Design Document (TDD): `RV32IMA` RISC-V Emulator in Rust

This document specifies the exact Rust architecture, data structures, edge-case handling, and module layout required to build the `RV32IMA` emulator defined in the PRD.

---

## 1. Crate Structure & Cargo Configuration

### 1.1 Recommended Module Layout

Keep the codebase modular so each hardware component can be unit-tested independently:

```text
rv32ima-rs/
├── Cargo.toml
└── src/
    ├── main.rs        # CLI args, binary/DTB loader, raw terminal setup, main loop
    ├── cpu.rs         # Cpu struct, fetch-decode-execute loop, RV32I/M/A execution
    ├── decode.rs      # Bit-field extractors and I/S/B/U/J immediate sign-extenders
    ├── csr.rs         # Control & Status Registers (mstatus, mtvec, mepc, mcause, etc.)
    ├── trap.rs        # Trap enum (exceptions + interrupts) and mcause encoding
    ├── bus.rs         # Physical memory map router (RAM, UART, CLINT, SYSCON)
    ├── uart.rs        # 8250 UART MMIO device + non-blocking stdin/stdout bridge
    └── clint.rs       # CLINT timer (mtime, mtimecmp)
```

### 1.2 `Cargo.toml`

The core emulator requires **zero external crates**. If you want native POSIX raw terminal mode without shelling out to `stty`, `libc` is the only optional dependency.

```toml
[package]
name = "rv32ima-rs"
version = "0.1.0"
edition = "2021"

[dependencies]
# Optional: only needed if you configure raw terminal mode via termios in Rust.
# libc = "0.2"

[profile.release]
opt-level = 3
lto = true
codegen-units = 1
panic = "abort"
```

---

## 2. Core Data Structures

### 2.1 Trap Representation (`src/trap.rs`)

Using Rust's `Result<T, Trap>` for every memory access and instruction execution allows you to propagate hardware faults cleanly using the `?` operator.

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Trap {
    // Synchronous Exceptions (mcause MSB = 0)
    InstructionAddressMisaligned(u32), // cause 0, mtval = bad pc
    InstructionAccessFault(u32),       // cause 1, mtval = bad pc
    IllegalInstruction(u32),           // cause 2, mtval = raw instruction
    Breakpoint(u32),                   // cause 3, mtval = pc
    LoadAddressMisaligned(u32),        // cause 4, mtval = bad addr
    LoadAccessFault(u32),              // cause 5, mtval = bad addr
    StoreAddressMisaligned(u32),       // cause 6, mtval = bad addr
    StoreAccessFault(u32),             // cause 7, mtval = bad addr
    EnvironmentCallFromMMode,          // cause 11, mtval = 0

    // Asynchronous Interrupts (mcause MSB = 1)
    MachineTimerInterrupt,             // cause 0x8000_0007
}

impl Trap {
    pub fn mcause(self) -> u32 {
        match self {
            Trap::InstructionAddressMisaligned(_) => 0,
            Trap::InstructionAccessFault(_) => 1,
            Trap::IllegalInstruction(_) => 2,
            Trap::Breakpoint(_) => 3,
            Trap::LoadAddressMisaligned(_) => 4,
            Trap::LoadAccessFault(_) => 5,
            Trap::StoreAddressMisaligned(_) => 6,
            Trap::StoreAccessFault(_) => 7,
            Trap::EnvironmentCallFromMMode => 11,
            Trap::MachineTimerInterrupt => 0x8000_0007,
        }
    }

    pub fn mtval(self) -> u32 {
        match self {
            Trap::InstructionAddressMisaligned(v)
            | Trap::InstructionAccessFault(v)
            | Trap::IllegalInstruction(v)
            | Trap::Breakpoint(v)
            | Trap::LoadAddressMisaligned(v)
            | Trap::LoadAccessFault(v)
            | Trap::StoreAddressMisaligned(v)
            | Trap::StoreAccessFault(v) => v,
            Trap::EnvironmentCallFromMMode | Trap::MachineTimerInterrupt => 0,
        }
    }
}
```

### 2.2 CPU State (`src/cpu.rs`)

```rust
pub struct Cpu {
    pub regs: [u32; 32],
    pub pc: u32,
    pub csr: CsrFile,
    pub bus: Bus,
    pub reservation: Option<u32>, // Active LR.W address for SC.W
    pub wfi: bool,                // Halted until interrupt
    pub halted: bool,             // Set true on SYSCON poweroff
}

impl Cpu {
    #[inline(always)]
    pub fn reg(&self, idx: u32) -> u32 {
        self.regs[idx as usize]
    }

    #[inline(always)]
    pub fn set_reg(&mut self, idx: u32, val: u32) {
        if idx != 0 {
            self.regs[idx as usize] = val;
        }
    }
}
```

---

## 3. Instruction Decoding & Sign Extension (`src/decode.rs`)

All RISC-V base instructions are 32-bit little-endian words. Immediate values are scrambled across the instruction word to simplify hardware wiring; decode them with pure bit operations:

```rust
#[inline(always)]
pub fn opcode(ir: u32) -> u32 { ir & 0x7F }
#[inline(always)]
pub fn rd(ir: u32) -> u32     { (ir >> 7) & 0x1F }
#[inline(always)]
pub fn funct3(ir: u32) -> u32 { (ir >> 12) & 0x07 }
#[inline(always)]
pub fn rs1(ir: u32) -> u32    { (ir >> 15) & 0x1F }
#[inline(always)]
pub fn rs2(ir: u32) -> u32    { (ir >> 20) & 0x1F }
#[inline(always)]
pub fn funct7(ir: u32) -> u32 { (ir >> 25) & 0x7F }

/// Sign-extends `val` from `bits` width to 32 bits.
#[inline(always)]
pub fn sign_extend(val: u32, bits: u32) -> u32 {
    let shift = 32 - bits;
    (((val << shift) as i32) >> shift) as u32
}

/// I-type immediate: inst[31:20]
#[inline(always)]
pub fn imm_i(ir: u32) -> u32 {
    ((ir as i32) >> 20) as u32
}

/// S-type immediate: inst[31:25] | inst[11:7]
#[inline(always)]
pub fn imm_s(ir: u32) -> u32 {
    let raw = ((ir >> 25) << 5) | ((ir >> 7) & 0x1F);
    sign_extend(raw, 12)
}

/// B-type immediate: inst[31] | inst[7] | inst[30:25] | inst[11:8] | 0
#[inline(always)]
pub fn imm_b(ir: u32) -> u32 {
    let raw = ((ir >> 31) << 12)
        | (((ir >> 7) & 0x1) << 11)
        | (((ir >> 25) & 0x3F) << 5)
        | (((ir >> 8) & 0xF) << 1);
    sign_extend(raw, 13)
}

/// U-type immediate: inst[31:12] << 12
#[inline(always)]
pub fn imm_u(ir: u32) -> u32 {
    ir & 0xFFFF_F000
}

/// J-type immediate: inst[31] | inst[19:12] | inst[20] | inst[30:21] | 0
#[inline(always)]
pub fn imm_j(ir: u32) -> u32 {
    let raw = ((ir >> 31) << 20)
        | (((ir >> 12) & 0xFF) << 12)
        | (((ir >> 20) & 0x1) << 11)
        | (((ir >> 21) & 0x3FF) << 1);
    sign_extend(raw, 21)
}
```

---

## 4. Rust-Specific Arithmetic & Edge-Case Rules

Rust's strict integer safety checks will **panic** on standard hardware wrap-around if you use plain `+`, `-`, `*`, or `/`. Follow these rules everywhere in `cpu.rs`:

1. **Always use wrapping arithmetic:**
   * `ADD` / `ADDI`: `a.wrapping_add(b)`
   * `SUB`: `a.wrapping_sub(b)`
   * `PC` updates: `self.pc.wrapping_add(offset)`
2. **Shift amounts must be masked to 5 bits:**
   * `SLL` / `SRL`: `a.wrapping_shl(b & 0x1F)` and `a.wrapping_shr(b & 0x1F)`
   * `SRA` (arithmetic right shift): `((a as i32).wrapping_shr(b & 0x1F)) as u32`
3. **Signed vs. Unsigned Comparisons:**
   * `SLT` / `BLT`: `(a as i32) < (b as i32)`
   * `SLTU` / `BLTU`: `a < b`
4. **`M` Extension (`MULH*`, `DIV*`, `REM*`) Edge Cases:**
   RISC-V **never traps** on division by zero or signed overflow. You must handle them explicitly:
   * `MULH` (signed $\times$ signed upper 32 bits): `(((a as i32 as i64) * (b as i32 as i64)) >> 32) as u32`
   * `MULHSU` (signed $\times$ unsigned upper 32 bits): `(((a as i32 as i64) * (b as u64 as i64)) >> 32) as u32`
   * `MULHU` (unsigned $\times$ unsigned upper 32 bits): `(((a as u64) * (b as u64)) >> 32) as u32`
   * `DIV` (signed):
     * If `b == 0` $\rightarrow$ `0xFFFF_FFFF` (`-1`)
     * If `a == 0x8000_0000 && b == 0xFFFF_FFFF` (`i32::MIN / -1`) $\rightarrow$ `0x8000_0000` (`i32::MIN`)
     * Else $\rightarrow$ `((a as i32) / (b as i32)) as u32`
   * `DIVU` (unsigned):
     * If `b == 0` $\rightarrow$ `0xFFFF_FFFF`
     * Else $\rightarrow$ `a / b`
   * `REM` (signed):
     * If `b == 0` $\rightarrow$ `a`
     * If `a == 0x8000_0000 && b == 0xFFFF_FFFF` $\rightarrow$ `0`
     * Else $\rightarrow$ `((a as i32) % (b as i32)) as u32`
   * `REMU` (unsigned):
     * If `b == 0` $\rightarrow$ `a`
     * Else $\rightarrow$ `a % b`

---

## 5. Memory & MMIO Bus (`src/bus.rs`)

### 5.1 Safe, Fast Little-Endian RAM Access

Store RAM as `Vec<u8>` (64 MB = `64 * 1024 * 1024` bytes) mapped at `RAM_BASE = 0x8000_0000`. Use standard slice conversions—LLVM compiles these into single native `mov` instructions with zero `unsafe` code:

```rust
pub const RAM_BASE: u32 = 0x8000_0000;
pub const RAM_SIZE: usize = 64 * 1024 * 1024;

pub const UART_BASE: u32 = 0x1000_0000;
pub const CLINT_BASE: u32 = 0x1100_0000;
pub const SYSCON_BASE: u32 = 0x1110_0000;

impl Bus {
    pub fn read32(&mut self, addr: u32) -> Result<u32, Trap> {
        if addr & 0x3 != 0 {
            return Err(Trap::LoadAddressMisaligned(addr));
        }
        if addr >= RAM_BASE && ((addr - RAM_BASE) as usize) + 4 <= self.ram.len() {
            let off = (addr - RAM_BASE) as usize;
            return Ok(u32::from_le_bytes(self.ram[off..off + 4].try_into().unwrap()));
        }
        match addr {
            0x1000_0000..=0x1000_00FF => Ok(self.uart.read8(addr - UART_BASE) as u32),
            0x1100_0000..=0x1100_FFFF => Ok(self.clint.read32(addr - CLINT_BASE)),
            0x1110_0000..=0x1110_0FFF => Ok(0),
            _ => Err(Trap::LoadAccessFault(addr)),
        }
    }
}
```

Implement `read8`, `read16`, `write8`, `write16`, and `write32` with the same pattern. Remember:
* `LB` and `LH` sign-extend the loaded byte/halfword to 32 bits (`val as i8 as i32 as u32` and `val as i16 as i32 as u32`).
* `LBU` and `LHU` zero-extend (`val as u32`).

---

## 6. CSRs & Trap Handling (`src/csr.rs`)

### 6.1 Required CSR Addresses

| Address | Name | Purpose |
| :--- | :--- | :--- |
| `0x300` | `mstatus` | Global interrupt enable (`MIE` = bit 3, `MPIE` = bit 7, `MPP` = bits 12:11) |
| `0x301` | `misa` | Reports `RV32IMA`: `0x4000_1101` (MXL=1 for 32-bit, bits I=8, M=12, A=0) |
| `0x304` | `mie` | Interrupt enable mask (`MTIE` = bit 7) |
| `0x305` | `mtvec` | Trap handler base address |
| `0x340` | `mscratch` | Scratch register for kernel trap entry |
| `0x341` | `mepc` | Saved PC on trap |
| `0x342` | `mcause` | Cause of trap |
| `0x343` | `mtval` | Faulting address or instruction |
| `0x344` | `mip` | Pending interrupts (`MTIP` = bit 7, driven by CLINT) |
| `0xF14` | `mhartid` | Always `0` (single core) |

### 6.2 Entering and Returning from a Trap

```rust
pub fn take_trap(&mut self, trap: Trap, current_pc: u32) {
    self.csr.mepc = current_pc;
    self.csr.mcause = trap.mcause();
    self.csr.mtval = trap.mtval();

    // Save MIE (bit 3) into MPIE (bit 7), clear MIE, set MPP (bits 12:11) to M-mode (3)
    let mie = (self.csr.mstatus >> 3) & 1;
    self.csr.mstatus = (self.csr.mstatus & !(1 << 7)) | (mie << 7);
    self.csr.mstatus &= !(1 << 3);
    self.csr.mstatus |= 3 << 11;

    // Direct mode (mtvec & 3 == 0): jump straight to mtvec & !3
    self.pc = self.csr.mtvec & !3;
    self.wfi = false;
}

pub fn mret(&mut self) {
    // Restore MIE from MPIE, set MPIE to 1
    let mpie = (self.csr.mstatus >> 7) & 1;
    self.csr.mstatus = (self.csr.mstatus & !(1 << 3)) | (mpie << 3);
    self.csr.mstatus |= 1 << 7;
    self.pc = self.csr.mepc;
}
```

---

## 7. Non-Blocking UART I/O in Rust (`src/uart.rs`)

Reading `std::io::stdin()` directly in the CPU loop will freeze the emulator. The cleanest zero-dependency Rust pattern is a background reader thread pushing bytes into a `std::sync::mpsc::Receiver<u8>`:

```rust
use std::io::{self, Read, Write};
use std::sync::mpsc::{self, Receiver};
use std::thread;

pub struct Uart8250 {
    rx: Receiver<u8>,
    pending: Option<u8>,
}

impl Uart8250 {
    pub fn new() -> Self {
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let mut stdin = io::stdin();
            let mut buf = [0u8; 1];
            while stdin.read_exact(&mut buf).is_ok() {
                if tx.send(buf[0]).is_err() {
                    break;
                }
            }
        });
        Self { rx, pending: None }
    }

    fn poll_rx(&mut self) {
        if self.pending.is_none() {
            if let Ok(byte) = self.rx.try_recv() {
                self.pending = Some(byte);
            }
        }
    }

    pub fn read8(&mut self, offset: u32) -> u8 {
        match offset {
            0x00 => {
                self.poll_rx();
                self.pending.take().unwrap_or(0)
            }
            0x05 => {
                self.poll_rx();
                let dr = if self.pending.is_some() { 0x01 } else { 0x00 };
                0x60 | dr // THRE (0x20) | TEMT (0x40) | Data Ready
            }
            _ => 0,
        }
    }

    pub fn write8(&mut self, offset: u32, val: u8) {
        if offset == 0x00 {
            let mut out = io::stdout();
            let _ = out.write_all(&[val]);
            let _ = out.flush();
        }
    }
}
```

*(Note: Before launching the emulator on Linux/macOS, run `stty raw -echo`—or configure `termios` via `libc`—so keystrokes like Enter, Backspace, and Ctrl+C are sent immediately to the guest Linux shell rather than buffered by the host terminal.)*

---

## 8. Execution Loop & Performance Tips

1. **Batch Timer Checks:** Checking `mtime` and `mpsc::try_recv()` every single instruction slows down the interpreter. Increment `mtime` by `1` every instruction, but only poll the UART/interrupts or update host wall-clock sync every 256–1024 instructions.
2. **Always Benchmark in `--release`:** Debug builds in Rust are 20–50x slower due to bounds checks and unoptimized `match` arms. Always boot Linux with `cargo run --release -- Image minimal.dtb`.
3. **Verification Order:**
   * Step 1: Write `cargo test` unit tests for `decode.rs` and `M`-extension division edge cases.
   * Step 2: Run the official `riscv-tests` binaries (`rv32ui-p-*`, `rv32um-p-*`, `rv32ua-p-*`).
   * Step 3: Boot a pre-built `nommu` Linux `Image` + `minimal.dtb` and watch the kernel logs stream out of `Uart8250`.