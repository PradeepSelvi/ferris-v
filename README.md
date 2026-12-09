<div align="center">

# 🦀 ferris-v

**Zero-dependency pure-Rust `RV32/RV64` RISC-V full-system emulator with time-travel debugging, microsecond CoW fuzzing, and a live browser cockpit.**

<img src="assets/demo.gif" alt="ferris-v Live Cockpit Demo" width="880" />

```sh
cargo run --release --features jit -- --demo --ui 127.0.0.1:8080
```

[![CI](https://github.com/PradeepSelvi/ferris-v/actions/workflows/ci.yml/badge.svg)](https://github.com/PradeepSelvi/ferris-v/actions/workflows/ci.yml)
[![Crates.io](https://img.shields.io/crates/v/ferris-v.svg)](https://crates.io/crates/ferris-v)
[![docs.rs](https://docs.rs/ferris-v/badge.svg)](https://docs.rs/ferris-v)
[![Rust](https://img.shields.io/badge/rust-1.75%2B-orange.svg?logo=rust)](https://www.rust-lang.org/)
[![Dependencies](https://img.shields.io/badge/dependencies-0-brightgreen.svg)](#why-ferris-v)
[![riscv-tests](https://img.shields.io/badge/riscv--tests-180%2F180%20passing-brightgreen.svg)](#verification--benchmarks)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](Cargo.toml)

[Cockpit Tour](#-live-browser-cockpit) ·
[Why `ferris-v`](#-why-ferris-v) ·
[Quick Start](#-quick-start) ·
[Time-Travel & Fuzzing](#-developer--security-workflows) ·
[Rust Library API](#-rust-library-api) ·
[Design Doc](docs/technical-design.md) ·
[Verification](#-verification--benchmarks)

</div>

---

## 🖥️ Live Browser Cockpit

Launch `--ui 127.0.0.1:8080` to boot firmware interactively, inspect live register diffs, toggle breakpoints in symbol-aware disassembly, view the 64 KiB edge coverage heat map and flamegraph profiler, and scrub backward in time with `bs` / `bc`:

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/ui-cockpit.png" alt="Register Diff & Time-Travel Scrubber" />
      <br /><sub><b>Time-Travel Scrubbing & Register Diffs</b> (<code>t0</code>/<code>s1</code> highlighted, 58 CoW checkpoints)</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/ui-disasm.png" alt="Symbol-Aware Disassembly Browser & Breakpoints" />
      <br /><sub><b>Symbol-Aware VA/PA Disassembly Browser</b> (clickable breakpoints + live hex patch)</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/ui-coverage.png" alt="64 KiB Edge Coverage Heat Map & Trap Log" />
      <br /><sub><b>64 KiB Edge Coverage Heat Map</b> (live edge transitions, watchpoints, VM events)</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/ui-terminal.png" alt="Interactive UART0 Shell" />
      <br /><sub><b>Interactive Serial Terminal (UART0)</b> (ANSI console + VirtIO-GPU Display tab)</sub>
    </td>
  </tr>
</table>

---

## ✨ Why `ferris-v`?

Most RISC-V emulators force a tradeoff: minimal single-file interpreters cannot boot full `Sv32` SMP Linux or attach GDB, while heavyweight C/JIT VMs are hard to embed as a Rust library, reset per fuzz case in microseconds, or rewind deterministically.

| Capability | `mini-rv32ima` | `rv32ima` (minimal) | `Spike` | `QEMU` | **`ferris-v`** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Zero external dependencies** | ✓ (C header) | Usually | C++ toolchain | ✗ (glib, meson, ...) | **✓ (`Cargo.toml` has 0 crates)** |
| **RV32 & RV64 (`IMAFDC` + `B` + `Zicond`)** | RV32IMA only | RV32IMA | Full | Full | **✓ RV32 & RV64 + `--ext-b` + `--ext-zicond`** |
| **Full MMU (`Sv32`/`Sv39`/`Sv48`) + OpenSBI + Linux + SMP** | ✗ (`nommu` only) | Partial | ✓ (single-step/slow) | ✓ | **✓ `1–8` harts, `Sstc`, `PMP`, `Sdtrig`** |
| **NAT Networking (`SLIRP`) + `9P2000.L` + Display** | ✗ | ✗ | ✗ | ✓ (external deps) | **✓ Pure-Rust SLIRP + `virtio-{blk,net,9p,gpu,input}`** |
| **Basic-Block Cache + Opt-In Native JIT** | ✗ | ✗ | ✗ | ✓ (TCG) | **✓ Safe `86.45 MIPS` & `--features jit` `142.94 MIPS`** (`x86_64` & `AArch64`) |
| **Safe Custom ISA (`custom-0..3`) + Edge Coverage** | Edit C core | Edit core | Edit C++ core | Edit C TCG | **✓ Safe `IsaExtension` Rust trait + `64 KiB` edge map** |
| **Microsecond CoW Fuzzing + Reverse GDB (`bs`/`bc`)** | ✗ | ✗ | ✗ | Limited / plugins | **✓ Built-in `ferris-v fuzz` (CmpLog) + `FVREC01` + Web UI** |

---

## 🚀 Quick Start

### Option A: One-Command Instant Demo (No External Images Needed)

Run `ferris-v` right now with its built-in RV32IMAC OpenMonitor firmware (`UART0` interactive shell, `fib(12)`, `SimpleFB` 640×480 display, Flamegraph symbols, and Time-Travel):

```sh
git clone https://github.com/PradeepSelvi/ferris-v.git
cd ferris-v
make demo
# or without make:
cargo run --release --features jit -- --demo --ui 127.0.0.1:8080
```

Or install directly from crates.io or grab a prebuilt binary (`linux-x86_64`, `linux-aarch64`, `macos-aarch64`, `windows-x86_64`) from [GitHub Releases](https://github.com/PradeepSelvi/ferris-v/releases):

```sh
cargo install ferris-v
ferris-v --demo --ui 127.0.0.1:8080
```

### Option B: Boot OpenSBI + Linux `Sv32` (SMP + Streaming Disk + 9P Host Share + SLIRP NAT)

```sh
ferris-v fw_jump.bin --machine virt --ext-c --ext-d \
  --smp 2 \
  --kernel Image-sv32 \
  --disk rootfs-sv32.ext2 --disk-rw \
  --share ./shared:host \
  --net user,hostfwd=tcp::2222-:22 \
  --ui 127.0.0.1:8080 --stats
```

Inside the booted Linux guest:

```sh
mount -t 9p -o trans=virtio,version=9p2000.L host /mnt
udhcpc -i eth0   # acquires 10.0.2.15/24, gateway 10.0.2.2, DNS 10.0.2.3
```

---

## 🎯 Highlights

- **Full-System ISA & Execution (`src/cpu.rs`, `src/cpu64.rs`, `src/block.rs`, `src/fpu.rs`, `src/rvc.rs`)**: `RV32IMAFDC` + `RV64IMAFDC`, `Zba`/`Zbb`/`Zbs` (`--ext-b`), `Zicond` (`--ext-zicond`), `32,768`-slot cached basic blocks, and opt-in `--features jit` W^X compilers for **`x86_64` (RV32 & RV64)** and **`AArch64` / Apple Silicon (`MAP_JIT`)** with in-JIT `CoverageMap` edge instrumentation and `Sv32`/`Sv39`/`Sv48` TLB refill trampolines.
- **Privileged Architecture, MMU & Debug (`src/csr.rs`, `src/csr64.rs`, `src/mmu.rs`, `src/mmu64.rs`, `src/pmp.rs`)**: `M`/`S`/`U` privilege modes, `Sv32` / `Sv39` / `Sv48` page-table walkers with micro-TLBs and `ASID`s, 16-region `PMP`, `Sstc` (`stimecmp`), and `Sdtrig` (`tselect`/`tdata1..3`).
- **Complete VirtIO, Display & Pure-Rust NAT (`src/bus.rs`, `src/gpu.rs`, `src/slirp.rs`, `src/virtio*.rs`)**: `8250/16550` UART, multi-hart `CLINT`/`ACLINT`, 16-context `PLIC`, `SiFive Test`/`SYSCON`, `Goldfish RTC`, **`SimpleFB` + `VirtIO-GPU` 2D + `VirtIO-Input`**, `virtio-blk`, `virtio-rng`, `virtio-9p`, and `virtio-net` with built-in **SLIRP NAT**.
- **Fuzzing, Profiling & Time-Travel (`src/ext.rs`, `src/cow_snap.rs`, `src/fuzz.rs`, `src/profile.rs`, `src/replay.rs`, `src/gdb.rs`)**: Pluggable `IsaExtension` trait (`custom-0..3`), `64 KiB` edge coverage, microsecond `CowSnapshot` / `CowTimeline` 4 KiB dirty-page resets, built-in parallel **`ferris-v fuzz`** w/ CmpLog solver, symbol-aware Flamegraph call-stack profiler, `FVREC01` deterministic I/O recording/replay, and multi-hart GDB RSP (`bs`/`bc`, `Z1–Z4`, `fpu.xml`, `csr.xml`).

---

## 🛠️ Developer & Security Workflows

### Time-Travel GDB Reverse Debugging (`bs` / `bc`)

```sh
ferris-v kernel.elf --ext-c --ext-d --smp 2 --time-travel --gdb 127.0.0.1:1234
```

```gdb
target remote 127.0.0.1:1234
break panic
continue
reverse-continue   # (bc) rewinds via CoW deltas to prior breakpoint/watchpoint/ebreak
reverse-stepi      # (bs) steps backward 1 exact instruction
monitor stats      # also: monitor regs | csr | pmp | mmu
```

### Coverage-Guided CoW Micro-Fuzzer (`ferris-v fuzz`)

```sh
ferris-v fuzz target.elf --fuzz-ram 0x80020000 --fuzz-stop 0x80000100 -j 4 --fuzz-out crashes/
# Inspect saved .snap + .rec crash bundles interactively in the Web UI:
ferris-v target.elf --fuzz-out crashes/ --ui 127.0.0.1:8080 --ui-paused
```

### Deterministic Record/Replay (`FVREC01`) & Portable Snapshots (`FVSNAP01–04`)

```sh
ferris-v fw_jump.bin --machine virt --kernel Image-sv32 --record session.rec
ferris-v fw_jump.bin --machine virt --kernel Image-sv32 --replay session.rec

ferris-v fw_jump.bin --machine virt --ext-c --kernel Image-sv32 --max-steps 220000000 --save booted.snap
ferris-v --load booted.snap --disk rootfs-sv32.ext2 --disk-rw
```

---

## 📚 Rust Library API

Add `ferris-v` to your project (`cargo add ferris-v`) and embed custom RISC-V instructions, edge coverage, or microsecond CoW fuzzing directly:

```rust
use ferris_v::bus::{Bus, RAM_BASE};
use ferris_v::cow_snap::CowSnapshot;
use ferris_v::cpu::Cpu;
use ferris_v::decode;
use ferris_v::ext::{CoverageMap, HartStateView, IsaExtension, OPCODE_CUSTOM0};
use ferris_v::trap::Trap;
use ferris_v::uart::Uart8250;

struct PopcntExt;

impl IsaExtension for PopcntExt {
    fn name(&self) -> &'static str {
        "xpopcnt"
    }

    fn execute(
        &mut self,
        ir: u32,
        _inst_len: u32,
        hart: &mut HartStateView<'_>,
        _bus: &mut Bus,
    ) -> Result<Option<u32>, Trap> {
        if decode::opcode(ir) != OPCODE_CUSTOM0 {
            return Err(Trap::IllegalInstruction(ir));
        }
        let val = hart.reg(decode::rs1(ir)).count_ones();
        hart.set_reg(decode::rd(ir), val);
        Ok(None)
    }
}

let mut bus = Bus::with_ram_size(1024 * 1024, Uart8250::new_headless(None, None));
let mut cpu = Cpu::new(bus);
cpu.extension = Some(Box::new(PopcntExt));
cpu.coverage = Some(Box::new(CoverageMap::new()));

let baseline = CowSnapshot::capture(&mut cpu);
for seed in 0..1000u32 {
    cpu.bus.write32(RAM_BASE + 0x2000, seed).unwrap();
    cpu.run_steps(500);
    let _restored_pages = baseline.restore(&mut cpu);
}
```

---

## 🏗️ Architecture & Memory Map

Deep dive into internals, ISA compliance, MMU design, and JIT codegen: **[Technical Design Document](docs/technical-design.md)**.

```mermaid
flowchart LR
    CLI["ferris-v CLI / Library API"] --> CORE["Machine / Machine64 (1..8 Harts)"]
    CORE --> BLOCK["DecodedBlock Cache (32K slots) + Opt-in JIT"]
    CORE --> MMU["Sv32 / Sv39 / Sv48 MMU + Micro-TLB + 16-Region PMP"]
    CORE --> EXT["IsaExtension (custom-0..3) + CoverageMap + Flamegraph"]
    CORE --> BUS["System Bus + 4 KiB Dirty-Page Tracker"]
    BUS --> RAM["Guest RAM (0x8000_0000+)"]
    BUS --> SYS["CLINT / ACLINT · PLIC (16 ctx) · SYSCON / SiFive Test"]
    BUS --> IO["8250 UART · Goldfish RTC · SimpleFB · VirtIO (blk/rng/9p/net+SLIRP/gpu/input)"]
    BUS --> REPLAY["CowSnapshot / CowTimeline + FVREC01 ReplayTape"]
    REPLAY --> GDB["GDB RSP Stub (s / c / bs / bc / Z0-Z4 / XML)"]
    REPLAY --> WEBUI["Zero-Dep HTTP/1.1 Delta SSE Cockpit (--ui)"]
```

<details>
<summary><b>Physical Address Map & Module Overview</b></summary>

| Address Range | Size | Device | Notes |
| :--- | ---: | :--- | :--- |
| `0x0010_0000 – 0x0010_0FFF` | 4 KiB | SiFive Test (`virt`) | Clean poweroff / reboot (`0x5555` / `0x7777` / `0x3333`) |
| `0x0010_1000 – 0x0010_1FFF` | 4 KiB | Goldfish RTC | Nanosecond wall-clock & alarm IRQ (`IRQ 11`) |
| `0x0200_0000 – 0x0200_FFFF` | 64 KiB | ACLINT / CLINT (`virt`) | `msip`, `mtime`, `mtimecmp` (OpenSBI / QEMU `virt`) |
| `0x0C00_0000 – 0x0FFF_FFFF` | 64 MiB | PLIC | 32 IRQ sources, up to 16 contexts (SMP M/S) |
| `0x1000_0000 – 0x1000_00FF` | 256 B | 8250 / 16550 UART | `TTY`, RX `Condvar` wakeup, `IRQ 10` |
| `0x1000_1000 – 0x1000_1FFF` | 4 KiB | `virtio-blk` | Streaming `File` or RAM disk (`INDIRECT` + `FLUSH`, `IRQ 1`) |
| `0x1000_2000 – 0x1000_2FFF` | 4 KiB | `virtio-rng` | OS CSPRNG / deterministic PRNG entropy (`IRQ 2`) |
| `0x1000_3000 – 0x1000_3FFF` | 4 KiB | `virtio-9p` | Host directory mount via `9P2000.L` (`IRQ 3`) |
| `0x1000_4000 – 0x1000_4FFF` | 4 KiB | `virtio-net` | Pure-Rust SLIRP NAT (`--net user`) or `loopback` (`IRQ 4`) |
| `0x1000_5000 – 0x1000_6FFF` | 8 KiB | `virtio-gpu` / `virtio-input` | 2D scanout & evdev keyboard/mouse (`IRQ 5`, `IRQ 6`) |
| `0x1100_0000 – 0x1110_0FFF` | 128 KiB | CLINT / SYSCON (`mini`) | `mini-rv32ima` compatible timer & shutdown base |
| `0x5000_0000 – 0x50FF_FFFF` | 16 MiB | `SimpleFB` | Linear RGBA framebuffer (`--gpu` / `--fb`) |
| `0x8000_0000+` | 64 MiB+ | Guest RAM | Configurable via `--ram-mb <N>` |

</details>

---

## ⚙️ CLI Reference

<details>
<summary><b>Click to expand all CLI flags (matches <code>ferris-v --help</code>)</b></summary>

| Flag | Description |
| :--- | :--- |
| `--demo` | Boot built-in OpenMonitor RV32IMAC shell + `SimpleFB` demo with no external files |
| `--machine <mini\|virt>` | Board memory-map profile (`mini` default, or `virt` for OpenSBI / QEMU `virt`) |
| `--arch <rv32\|rv64>` | Select architecture width (auto-detected from ELF32/ELF64 headers) |
| `--sv48` | Advertise `Sv48` MMU in auto-generated RV64 DTB (`Sv39` default) |
| `--gpu` / `--fb <WxH>` | Enable `SimpleFB` + `VirtIO-GPU` + `VirtIO-Input` rendered in the Web UI `<canvas>` |
| `--smp <N>` | Number of hardware harts (`1..=8`, default `1`; `--smp-mt` for scoped OS threads) |
| `--dtb <path>` / `--append <s\>` / `--initrd <path>` | Override auto-DTB, append kernel cmdline, or attach initrd |
| `--kernel <path>` / `--kernel-addr <hex>` | Secondary S-mode kernel Image loaded at `--kernel-addr` (default `0x80400000`) |
| `--disk <path>` / `--disk-rw` | Attach disk image via `virtio-blk` (read-write streaming with `--disk-rw`) |
| `--share <dir>[:tag]` | Expose host directory via `virtio-9p` (default mount tag `host`) |
| `--net <spec>` | Attach `virtio-net`: `user[,hostfwd=...]`, `loopback`, or `none` |
| `--save <path>` / `--load <path>` | Save/restore deterministic full-VM snapshot (`FVSNAP01–04`) |
| `--ram-mb <N>` | Guest RAM size in MiB (default `64`) |
| `--tohost` / `--max-steps <N>` | HTIF `tohost` termination / stop after at most `N` cycles |
| `--ext-c` / `--ext-f` / `--ext-d` | Enable compressed (`C`), float (`F`), and double (`D`, implies `F`) |
| `--ext-b` / `--ext-zicond` / `--ext-custom` | Enable `Zba`/`Zbb`/`Zbs`, `Zicond`, and built-in `CustomDemoExt` (`custom-0`) |
| `--coverage <path>` | Record 64 KiB edge-coverage bitmap (`CoverageMap`) and save raw map on exit |
| `--syms <path>` / `--profile <path>` | Load `nm`/`System.map` symbols & export folded Flamegraph stack trace |
| `fuzz ... --fuzz-out <dir>` | Run CoW snapshot-reset micro-fuzzer w/ CmpLog (`-j <N>`, `--fuzz-ram`, `--fuzz-uart`) |
| `--strict-align` / `--strict-pmp` / `--no-cache` | Alignment traps, default-deny PMP enforcement, or uncached execution |
| `--trace` / `--log <cats>` / `--stats` | Instruction trace, diagnostics (`trap,irq,mmio,mmu`), and MIPS summary |
| `--gdb <host:port>` / `--time-travel` | Listen for GDB RSP client with CoW reverse debugging (`bs` / `bc`) |
| `--ui <host:port>` / `--ui-paused` / `--ui-quiet` | Launch Live Visual Inspector Web UI (`--ui-paused` starts paused) |
| `--record <path>` / `--replay <path>` | Deterministic host I/O recording / replay (`FVREC01`) |
| `--no-raw` | Keep host terminal in cooked mode instead of raw TTY mode |

</details>

---

## 🧪 Verification & Benchmarks

| Check / Workload | Scope & Platform | Result |
| :--- | :--- | :--- |
| **`cargo test`** (default & `--features jit`) | `ubuntu-latest`, `macos-latest` (ARM64), `windows-latest`, WSL `rustc 1.75.0` | **72 / 72** passed + **1 / 1** doc-test passed |
| **`cargo clippy --all-targets -- -D warnings`** | Strict linting (default & `--features jit`, Linux / macOS / Windows) | **0 warnings** |
| **`cargo fmt --all -- --check`** | Workspace formatting check | **Passed** |
| **Official `riscv-tests` ISA Suite** | `rv32{ui,um,ua,uc,uf,ud,mi,si}-(p\|v)-*` (`--tohost --ext-c --ext-d`) | **180 / 180** ELFs passed |
| **Linux (`WSL2 x86_64`) `examples/bench.rs`** | `cargo run --release [--features jit] --example bench` (`100M` inst loop) | **250.37 MIPS** safe / **1,991.82 MIPS** JIT (`RV32I`), **154.44** / **1,951.32 MIPS** (`RV64I`), **0.20 µs** CoW reset |
| **Windows (`x86_64`) `examples/bench.rs`** | `cargo run --release [--features jit] --example bench` (`100M` inst loop) | **214.57 MIPS** safe / **1,902.54 MIPS** JIT (`RV32I`), **131.52** / **1,794.87 MIPS** (`RV64I`), **0.27 µs** CoW reset |
| **macOS (`macos-latest` ARM64)** | Verified in CI (`cargo test --features jit` + `cargo run --release [--features jit] --example bench`) | **72 / 72** passing + live CI benchmark output in Actions logs |
| **Built-in `--demo` Interactive Shell** | `ferris-v --demo --max-steps 50000000 --stats` (`TimeTravel` + MMIO poll loop) | **30.69 MIPS** (Linux WSL2) / **37.09 MIPS** (Windows) |
| **OpenSBI v1.9 + Linux 6.6.163 (`Sv32`)** | `--machine virt --ext-c --max-steps 220000000 --stats` (Windows `x86_64` release) | **86.45 MIPS** safe (`2.545s`) / **142.94 MIPS** JIT (`1.539s`; `133.91 MIPS` w/ disk+SLIRP) |

Reproduce cross-platform numbers locally in seconds:

```sh
cargo run --release --example bench
cargo run --release --features jit --example bench
```

## 📄 License

MIT — see [Cargo.toml](Cargo.toml).

---

*If this is useful, a star helps.*
