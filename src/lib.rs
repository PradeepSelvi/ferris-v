//! Zero-dependency RV32IMAFDC & RV64IMAFDC (B/Zicond, Sv32/Sv39/Sv48 MMU, PMP, Sdtrig, Sstc, W^X JIT, CoW Time-Travel & Fuzzer) RISC-V system emulator.
//!
//! # Library Example
//!
//! ```rust
//! use ferris_v::bus::{Bus, RAM_BASE};
//! use ferris_v::cpu::Cpu;
//! use ferris_v::uart::Uart8250;
//!
//! let mut bus = Bus::with_ram_size(64 * 1024, Uart8250::new_headless(None, None));
//! // ADDI x10, x0, 42
//! bus.write32(RAM_BASE, 0x02A0_0513).unwrap();
//! let mut cpu = Cpu::new(bus);
//! cpu.run_steps(1);
//! assert_eq!(cpu.reg(10), 42);
//! ```

pub mod block;
pub mod bus;
pub mod clint;
pub mod cow_snap;
pub mod cpu;
pub mod cpu64;
pub mod csr;
pub mod csr64;
pub mod decode;
pub mod demo;
pub mod disasm;
pub mod elf;
pub mod ext;
pub mod fdt;
pub mod fpu;
pub mod fuzz;
pub mod gdb;
pub mod gpu;
pub mod jit;
pub mod jit64;
pub mod jit_aarch64;
pub mod mmu;
pub mod mmu64;
pub mod plic;
pub mod pmp;
pub mod profile;
pub mod replay;
pub mod rtc;
pub mod rvc;
pub mod slirp;
pub mod snapshot;
pub mod trap;
pub mod uart;
pub mod ui;
pub mod virtio;
pub mod virtio_9p;
pub mod virtio_net;
pub mod virtio_rng;
pub mod virtq;
