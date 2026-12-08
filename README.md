<div align="center">

# 🦀 `ferris-v` (`rv32ima-rs`)

**Zero-dependency, pure-Rust RISC-V full-system emulator (`RV32IMAFDC` + `RV64IMAFDC` + `Zba`/`Zbb`/`Zbs` + `Zicond` · `M`/`S`/`U` · `Sv32`/`Sv39`/`Sv48` · `PMP` · `VirtIO-GPU` · `1–8 Hart SMP`)**

Boot **OpenSBI + Linux 6.6** interactively at **83+ MIPS**, prototype **custom ISA instructions**, fuzz with **microsecond CoW dirty-page snapshots**, and debug backward in time with **deterministic replay + GDB `reverse-step` / `reverse-continue`**.

[![CI](https://github.com/PradeepSelvi/ferris-v/actions/workflows/ci.yml/badge.svg)](https://github.com/PradeepSelvi/ferris-v/actions/workflows/ci.yml)
[![Rust](https://img.shields.io/badge/rust-1.75%2B-orange.svg?logo=rust)](https://www.rust-lang.org/)
[![Dependencies](https://img.shields.io/badge/dependencies-0-brightgreen.svg)](#highlights)
[![riscv-tests](https://img.shields.io/badge/riscv--tests-180%2F180%20passing-brightgreen.svg)](#verification--benchmarks)
[![Linux Sv32](https://img.shields.io/badge/OpenSBI%20%2B%20Linux%206.6-83.21%20MIPS-blue.svg)](#verification--benchmarks)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](Cargo.toml)

[Why `ferris-v`](#-why-ferris-v) ·
[Quick Start](#-quick-start) ·
[Time-Travel & Fuzzing](#-developer--security-workflows) ·
[Rust Library API](#-rust-library-api) ·
[Architecture](#-architecture--memory-map) ·
[CLI Reference](#-cli-reference) ·
[Verification](#-verification--benchmarks)

</div>

---

## ✨ Why `ferris-v`?

Most RISC-V emulators force a tradeoff: toy single-file interpreters cannot boot a real MMU Linux stack or attach GDB, while heavyweight C/JIT hypervisors are difficult to embed, instrument, snapshot per fuzz iteration, or rewind deterministically.

**`ferris-v` fills that gap in pure, zero-dependency Rust (`rustc 1.75+`):**

| Capability | Ultra-Minimal Interpreters | Educational Rust Emulators | Large C/JIT VMs | **`ferris-v` (`rv32ima-rs`)** |
| :--- | :---: | :---: | :---: | :---: |
| **Zero external dependencies** | ✓ | Usually | ✗ | **✓** (`Cargo.toml` has 0 crates) |
| **Full `Sv32` MMU + OpenSBI + Linux 6.6 + SMP** | ✗ | Partial | ✓ | **✓** (`1–8` harts, `Sstc`, `PMP`, `Sdtrig`) |
| **User-mode TCP/UDP/ICMP/DHCP NAT + 9P2000.L** | ✗ | ✗ | External libs | **✓** Built-in pure-Rust SLIRP + VirtIO |
| **Cached Basic-Block + Opt-in JIT** | ✗ | ✗ | TCG / JIT | **✓** `DecodedBlock` (**86.45 MIPS**) & `--features jit` (**142.94 MIPS**) |
| **Pluggable Custom ISA (`custom-0..3`) + Coverage** | Hack core | Hack core | Complex | **✓** Safe `IsaExtension` trait + `64 KiB` edge map |
| **Microsecond CoW Dirty-Page Snapshots** | ✗ | ✗ | Heavy migration | **✓** `CowSnapshot` + `CowTimeline` + built-in **`ferris-v fuzz`** |
| **Deterministic Record/Replay + Time-Travel + Flamegraph** | ✗ | ✗ | Separate plugins | **✓** `FVREC01` tape, GDB `bs`/`bc`, SSE UI, Flamegraph profiler |

---

## 🎯 Highlights

- **Full-System ISA & Execution (`src/cpu.rs`, `src/block.rs`, `src/fpu.rs`, `src/rvc.rs`)**:
  - **Base & Extensions (`src/cpu.rs`, `src/cpu64.rs`)**: `RV32I` & `RV64I`, `M` (mul/div/rem + `*W`), `A` (SMP-coherent `LR.{W,D}`/`SC.{W,D}` + AMOs), `F`/`D` (IEEE-754 hard float, single-rounding FMA, NaN-boxing, `fcsr`/`frm`/`fflags`, `mstatus.FS`), `C` (16-bit compressed including `RV64C`), plus optional `Zba`/`Zbb`/`Zbs` (`--ext-b`) and `Zicond` (`--ext-zicond`).
  - **Fast Basic-Block Cache & Opt-In Native JIT (`src/block.rs`, `src/jit.rs`, `src/jit64.rs`, `src/jit_aarch64.rs`)**: 32,768-slot `DecodedBlock`/`DecodedBlock64` caches grouping up to 16 intra-page instructions with `code_page_bitmap` O(1) coherence and adaptive polling strides, plus optional `--features jit` (`x86_64` RV32/RV64 & `AArch64` W^X native block JITs with pinned registers, `div`/`rem`/`*W`/`Zba`/`Zbb`/`Zbs`/`Zicond` codegen, in-JIT `CoverageMap` edge recording, in-JIT `Sv32`/`Sv39`/`Sv48` TLB refill trampolines, and cross-page tail-chaining).
- **Privileged Architecture, MMU & Debug (`src/csr.rs`, `src/csr64.rs`, `src/mmu.rs`, `src/mmu64.rs`, `src/pmp.rs`)**:
  - Machine (`M`), Supervisor (`S`), and User (`U`) modes with full trap delegation, **`Sv32` / `Sv39` / `Sv48`** page tables (4 KiB pages + superpages + `ASID` + `G` bit + inline micro-TLB), precomputed 16-entry `PMP` (`TOR`/`NA4`/`NAPOT`/`L`), `Sstc` (`stimecmp`), and `Sdtrig` (`tselect`/`tdata1..3`).
- **Complete VirtIO, Display & System Peripherals (`src/bus.rs`, `src/gpu.rs`, `src/slirp.rs`, `src/virtio*.rs`)**:
  - `8250/16550` UART (with `Condvar` low-CPU `WFI` sleep and `Ctrl+A` monitor shortcuts), multi-hart `CLINT`, 16-context `PLIC`, `SiFive Test`/`SYSCON`, `Goldfish RTC`, **`SimpleFB`** (`0x5000_0000`) + **`VirtIO-GPU` 2D** + **`VirtIO-Input`** (rendered in the `--ui` HTML5 `<canvas>` Display tab), streaming file-backed `virtio-blk` (`INDIRECT` + `FLUSH`), `virtio-rng`, `virtio-9p` (`9P2000.L` host folder sharing), and `virtio-net` with built-in pure-Rust **SLIRP NAT** (Ethernet, ARP, DHCP, ICMP, UDP, TCP + `--net user,hostfwd=...`) and `loopback`.
- **Research, Fuzzing & Time-Travel Tooling (`src/ext.rs`, `src/cow_snap.rs`, `src/fuzz.rs`, `src/profile.rs`, `src/replay.rs`, `src/gdb.rs`)**:
  - Pluggable `IsaExtension` trait (`custom-0..3` & custom CSRs) + `CustomDemoExt`, `64 KiB` edge-coverage bitmap (`CoverageMap`), `FVSNAP01–04` portable binary snapshots (`RV32` & `RV64`), `CowSnapshot` / `CowSnapshot64` / `CowTimeline` / `CowTimeline64` 4 KiB dirty-page resets with selective code-page invalidation, built-in coverage-guided **`ferris-v fuzz`** micro-fuzzer (`RV32` & `RV64` w/ CmpLog + `-j` parallel workers saving `.snap` + `.rec` crash triage bundles), symbol-aware **Flamegraph call-stack profiler** (`--profile` / Web UI), **client-isolated Delta SSE** browser cockpit (`--ui`), `FVREC01` deterministic I/O recording/replay, and multi-hart GDB RSP (`fpu.xml`, `csr.xml`, `Z1–Z4` watchpoints, `bs`/`bc` reverse debugging for both `RV32` and `RV64`).

---

## 🚀 Quick Start

### 1. Build Release Binaries

```sh
git clone https://github.com/PradeepSelvi/ferris-v.git
cd ferris-v
cargo build --release
# Or enable opt-in x86_64 W^X basic-block JIT:
cargo build --release --features jit
# Binaries built at target/release/ferris-v (and target/release/rv32ima-rs)
```

### 2. Boot OpenSBI + Linux `Sv32` (SMP + Streaming Disk + Host Share + NAT Networking)

```sh
ferris-v fw_jump.bin --machine virt --ext-c --ext-d \
  --smp 2 \
  --kernel Image-sv32 \
  --disk rootfs-sv32.ext2 --disk-rw \
  --share ./shared:host \
  --net user,hostfwd=tcp::2222-:22 \
  --stats
```

Inside the booted Linux guest:

```sh
mount -t 9p -o trans=virtio,version=9p2000.L host /mnt
udhcpc -i eth0   # acquires 10.0.2.15/24, gateway 10.0.2.2, DNS 10.0.2.3
```

### 3. Boot `nommu` Linux (`mini` profile, auto-generated DTB)

```sh
ferris-v Image --stats
```

### 4. Interactive Console Monitor & Live Web Inspector UI

Launch the zero-dependency Live Visual Web Dashboard (`--ui`) alongside OpenSBI / Linux or ELF firmware:

```sh
# Open http://127.0.0.1:8080 in your browser (add --ui-paused to pause at PC, --ui-quiet to mute host stdout)
ferris-v fw_jump.bin --machine virt --ext-c --kernel Image-sv32 --ui 127.0.0.1:8080 --stats
```

Features in the browser cockpit: **Run / Pause / Step / `bs` / `bc` / Time-Travel Scrubber**, **CoW Baseline Capture & ⚡ Microsecond Reset**, **One-Click `⬇ .snap` Export (`/api/snapshot`)**, **Live `x0–x31` / `f0–f31` registers (with diff highlights & inline edits)**, **`mstatus` / `satp` / `Sv32` / 16-region `PMP` / `PLIC` status**, **VirtIO & Peripheral Devices Telemetry**, **Free VA/PA Disassembly Browser (`Follow PC` / `pc`/`ra`/`mepc`/`stvec`, clickable BPs & `custom-0`/`Zba`/`Zbb`/`Zbs`/`Zicond`/FPU mnemonics)**, **Physical/Virtual Hex Memory Viewer**, **64 KiB Coverage Heat Map**, and an **Interactive UART0 Serial Terminal**.

When running in terminal mode without `--ui`, press `Ctrl+A` followed by `h` (help), `i` (CPU info), `t` (toggle disassembly trace), or `x`/`q` (quit), or pass `--log trap,irq,mmio,mmu` (or `--log all`).

---

## 🛠️ Developer & Security Workflows

### Time-Travel GDB Reverse Debugging (`bs` / `bc`)

```sh
ferris-v kernel.elf --ext-c --ext-d --smp 2 --time-travel --gdb 127.0.0.1:1234
```

Connect from `riscv32-unknown-elf-gdb`:

```gdb
target remote 127.0.0.1:1234
break panic
continue
reverse-continue   # (bc) rewinds via CoW deltas to prior breakpoint/watchpoint/ebreak
reverse-stepi      # (bs) steps backward 1 exact instruction
monitor stats      # also: monitor regs | csr | pmp | mmu
```

### Deterministic Record & Replay (`FVREC01`)

Eliminate host timing, entropy, keyboard, and network non-determinism across runs:

```sh
# Record UART RX, Goldfish RTC wall-clock reads, virtio-rng entropy, and virtio-net RX frames
ferris-v fw_jump.bin --machine virt --kernel Image-sv32 --record session.rec

# Replay the exact run identically
ferris-v fw_jump.bin --machine virt --kernel Image-sv32 --replay session.rec
```

### Custom ISA Prototyping & Edge Coverage

Experiment with `custom-0..3` instructions and gather 64 KiB fuzzing coverage out of the box:

```sh
# Enables CustomDemoExt on custom-0 (mac4, crc32c, mix + CSR 0x800) and saves raw edge bitmap
ferris-v firmware.elf --ext-custom --coverage edges.raw --stats
```

### Portable Disk Snapshots (`FVSNAP01–03`)

```sh
# Save full CPU, FPU, CSR, PMP, peripheral, and RAM state
ferris-v fw_jump.bin --machine virt --ext-c --kernel Image-sv32 --max-steps 220000000 --save booted.snap

# Resume instantly
ferris-v --load booted.snap --disk rootfs-sv32.ext2 --disk-rw
```

---

## 📚 Rust Library API

Embed `rv32ima-rs` in fuzzers, hardware co-simulators, or ISA design harnesses directly:

```rust
use rv32ima_rs::bus::{Bus, RAM_BASE};
use rv32ima_rs::cow_snap::CowSnapshot;
use rv32ima_rs::cpu::Cpu;
use rv32ima_rs::decode;
use rv32ima_rs::ext::{CoverageMap, HartStateView, IsaExtension, OPCODE_CUSTOM0};
use rv32ima_rs::trap::Trap;
use rv32ima_rs::uart::Uart8250;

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

// Take one CoW baseline, then reset dirty 4 KiB pages in microseconds per fuzz case
let baseline = CowSnapshot::capture(&mut cpu);
for seed in 0..1000u32 {
    cpu.bus.write32(RAM_BASE + 0x2000, seed).unwrap();
    cpu.run_steps(500);
    let _restored_pages = baseline.restore(&mut cpu);
}
```

---

## 🏗️ Architecture & Memory Map

```mermaid
flowchart LR
    CLI["ferris-v CLI / Library API"] --> CORE["Machine (1..8 Harts)"]
    CORE --> BLOCK["DecodedBlock Cache (4096 blocks) + 32K I-Cache"]
    CORE --> MMU["Sv32 MMU + 3-Slot Micro-TLB + 16-Region PMP"]
    CORE --> EXT["IsaExtension (custom-0..3) + CoverageMap"]
    CORE --> BUS["System Bus + 4 KiB Dirty-Page Tracker"]
    BUS --> RAM["Guest RAM (0x8000_0000+)"]
    BUS --> SYS["CLINT / ACLINT · PLIC (16 ctx) · SYSCON / SiFive Test"]
    BUS --> IO["8250 UART · Goldfish RTC · VirtIO (blk / rng / 9p / net+SLIRP)"]
    BUS --> REPLAY["CowSnapshot / CowTimeline + FVREC01 ReplayTape"]
    REPLAY --> GDB["GDB RSP Stub (s / c / bs / bc / Z0-Z4 / XML)"]
    REPLAY --> WEBUI["Zero-Dep HTTP/1.1 Live Web UI (--ui)"]
```

### Physical Address Map (`Mini` & `Virt` Profiles)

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
| `0x1100_0000 – 0x1100_FFFF` | 64 KiB | CLINT (`mini`) | `mini-rv32ima` compatible timer/IPI base |
| `0x1110_0000 – 0x1110_0FFF` | 4 KiB | SYSCON (`mini`) | Legacy shutdown / reboot register |
| `0x8000_0000+` | 64 MiB default | Guest RAM | Configurable via `--ram-mb <N>` (OpenSBI at `0x8000_0000`, kernel at `--kernel-addr`) |

### Codebase Layout

| Module(s) | Responsibility |
| :--- | :--- |
| `src/cpu.rs`, `src/decode.rs`, `src/rvc.rs`, `src/fpu.rs`, `src/disasm.rs` | Hart core, `RV32I/M/A/F/D/C` + `Zba/Zbb/Zbs/Zicond` decoder/executor, IEEE-754 FPU, disassembler |
| `src/block.rs` | Intra-page `DecodedBlock` basic-block builder & cache (`BLOCK_MAX_LEN = 16`, `4096` slots) |
| `src/csr.rs`, `src/mmu.rs`, `src/pmp.rs`, `src/trap.rs` | Privileged CSRs, `Sv32` walker & micro-TLB, `PMP`, `Sstc`, `Sdtrig`, trap encoding |
| `src/ext.rs` | `IsaExtension` trait (`custom-0..3` + custom CSRs), `CustomDemoExt`, `CoverageMap` (`64 KiB`) |
| `src/cow_snap.rs`, `src/snapshot.rs` | Microsecond `CowSnapshot` / `CowTimeline` dirty-page state & `FVSNAP01–03` serialization |
| `src/replay.rs`, `src/gdb.rs`, `src/ui.rs`, `src/ui.html` | `ReplayTape` (`FVREC01`), `TimeTravelEngine`, TCP GDB RSP stub, and zero-dep Live Web UI server/SPA |
| `src/bus.rs`, `src/clint.rs`, `src/plic.rs`, `src/uart.rs`, `src/rtc.rs` | Memory bus routing, multi-hart CLINT, PLIC, 8250 UART, Goldfish RTC |
| `src/virtq.rs`, `src/virtio*.rs`, `src/slirp.rs` | Split virtqueues + `virtio-blk`, `virtio-rng`, `virtio-9p`, `virtio-net`, and pure-Rust SLIRP NAT |
| `src/jit.rs`, `src/jit64.rs`, `src/jit_aarch64.rs` | Optional `--features jit` W^X block compilers (`x86_64` RV32/RV64 w/ TLB refill + `AArch64` / Apple Silicon `MAP_JIT`) |
| `src/elf.rs`, `src/fdt.rs`, `src/main.rs` | ELF32/ELF64 loader + `tohost`, automatic DTB generator, CLI runner |

---

## ⚙️ CLI Reference

<details>
<summary><b>Click to expand all CLI flags (matches <code>ferris-v --help</code>)</b></summary>

| Flag | Description |
| :--- | :--- |
| `--machine <mini\|virt>` | Board memory-map profile (`mini` default, or `virt` for OpenSBI / QEMU `virt` layout) |
| `--arch <rv32\|rv64>` | Select architecture width (auto-detected from ELF32/ELF64 headers) |
| `--sv48` | Advertise `Sv48` MMU in auto-generated RV64 DTB (`Sv39` default) |
| `--gpu` / `--fb <WxH>` | Enable `SimpleFB` + `VirtIO-GPU` + `VirtIO-Input` rendered onto the Web UI `<canvas>` |
| `--smp <N>` | Number of hardware harts (`1..=8`, default `1`; use `--smp-mt` for scoped OS threads) |
| `--dtb <path>` | Override auto-generated Device Tree Blob with a custom file |
| `--append <cmdline>` | Kernel bootargs string embedded into the auto-generated DTB |
| `--initrd <path>` | Load initramfs/initrd near top of RAM for auto-DTB |
| `--kernel <path>` | Secondary S-mode kernel Image loaded at `--kernel-addr` |
| `--kernel-addr <hex>` | Physical load address for `--kernel` (default `0x80400000`) |
| `--disk <path>` / `--disk-rw` | Attach disk image via `virtio-blk` (read-write streaming with `--disk-rw`) |
| `--share <dir>[:tag]` | Expose host directory via `virtio-9p` (default mount tag `host`) |
| `--net <spec>` | Attach `virtio-net`: `user[,hostfwd=...]`, `loopback`, or `none` |
| `--save <path>` / `--load <path>` | Save/restore deterministic full-VM snapshot (`FVSNAP01–03`) |
| `--ram-mb <N>` | Guest RAM size in MiB (default `64`) |
| `--tohost` | Enable HTIF `tohost` termination for `riscv-tests` ELFs |
| `--max-steps <N>` | Stop execution after at most `N` cycles |
| `--ext-c` / `--ext-f` / `--ext-d` | Enable `RV32C` compressed, `RV32F` float, `RV32D` double-float (`--ext-d` implies `--ext-f`) |
| `--ext-b` / `--ext-zicond` | Enable `Zba`/`Zbb`/`Zbs` bit-manipulation and `Zicond` conditional instructions |
| `--ext-custom` | Enable built-in `CustomDemoExt` on `custom-0` (`mac4`/`crc32c`/`mix` + CSR `0x800`) |
| `--coverage <path>` | Record 64 KiB edge-coverage bitmap (`CoverageMap`) and write raw map on exit |
| `--syms <path>` / `--profile <path>` | Load `nm`/`System.map` symbols & export folded Flamegraph stack trace (`--profile-stride N`) |
| `fuzz ... --fuzz-out <dir>` | Run CoW snapshot-reset micro-fuzzer w/ CmpLog solver (`-j <N>` parallel, `--fuzz-ram`, `--fuzz-uart`, `--fuzz-iters`, `--fuzz-seed`) |
| `--fuzz-out <dir> --ui <addr>` | Inspect saved fuzz crash bundles (`.snap` + `.rec`) directly in the Web UI |
| `--strict-align` / `--strict-pmp` | Trap on unaligned RAM accesses / enforce default-deny PMP before software config |
| `--no-cache` | Disable decoded instruction cache and basic-block cache |
| `--trace` / `--log <cats>` | Print disassembled instruction trace / category diagnostics (`trap,irq,mmio,mmu`) |
| `--stats` | Print executed instruction count and throughput (MIPS) on exit |
| `--gdb <host:port>` | Listen for a GDB RSP client before starting execution |
| `--ui <host:port>` | Launch Live Visual Inspector Web UI over HTTP/1.1 (e.g., `127.0.0.1:8080`) |
| `--ui-paused` | Start Web Inspector UI paused at entry PC before executing |
| `--ui-quiet` | Suppress mirrored host stdout while keeping full UART0 output in the Web UI |
| `--time-travel` | Enable CoW reverse debugging (`bs` / `bc`) for `--gdb` sessions |
| `--record <path>` / `--replay <path>` | Record or deterministically replay non-deterministic host I/O events (`FVREC01`) |
| `--no-raw` | Keep host terminal in cooked mode instead of raw TTY mode |

</details>

---

## 🧪 Verification & Benchmarks

| Check | Scope | Result |
| :--- | :--- | :--- |
| **`cargo test`** (default & `--features jit`, Windows & WSL `rustc 1.75.0`) | Integration suite (`tests/isa_tests.rs`) + library doc-test (`src/lib.rs`) | **71 / 71** passed + **1 / 1** doc-test passed |
| **`cargo clippy --all-targets -- -D warnings`** | Strict linting (`default` & `--features jit`, Windows `1.99.1` & Linux `1.75.0`) | **0 warnings** |
| **`cargo fmt --all -- --check`** | Workspace formatting check | **Passed** |
| **Official `riscv-tests` ISA Suite** | `rv32{ui,um,ua,uc,uf,ud,mi,si}-(p\|v)-*` (`--tohost --ext-c --ext-d`) | **180 / 180** ELFs passed |
| **OpenSBI v1.9 + Linux 6.6.163 (`Sv32`, safe Rust)** | `--machine virt --ext-c --disk ... --net user --max-steps 220000000 --stats` | **86.45 MIPS** (`220,000,000` insts in `2.545s`, Windows release) |
| **OpenSBI v1.9 + Linux 6.6.163 (`Sv32`, `--features jit`)** | `--machine virt --ext-c --max-steps 220000000 --stats` (`x86_64` W^X JIT) | **142.94 MIPS** (`220,000,000` insts in `1.539s`; `133.91 MIPS` w/ disk+SLIRP) |

Run the full test suite locally:

```sh
cargo test
```

## 📄 License

MIT — see [Cargo.toml](Cargo.toml).
