# ferris-v (`rv32ima-rs`)

Zero-dependency **RV32IMAFDC / Zba / Zbb / Zbs / Zicond** (M/S/U privilege modes, `Sv32` MMU + micro-TLB, 16-region `PMP`, `Sstc`, `Sdtrig`, and 1–8 hart SMP) RISC-V full-system emulator written in pure Rust (`rustc 1.75+`). Boots **OpenSBI v1.9 + Linux 6.6 (`Sv32`)** and **Linux 6.1 (`nommu`)** interactively with auto-generated Device Trees, streaming `virtio-blk`, `virtio-rng`, `virtio-9p`, `virtio-net` (pure-Rust SLIRP NAT + loopback), Goldfish RTC, and a multi-thread GDB RSP debug stub.

## Quick Start

### 1. Build Release Binary
```sh
cargo build --release
# Binaries built at target/release/ferris-v (and target/release/rv32ima-rs)
```

### 2. Boot OpenSBI + Linux `Sv32` (Auto-DTB + Streaming Disk + Host Share + Networking + SMP)
```sh
ferris-v fw_jump.bin --machine virt --ext-c --ext-d \
  --smp 2 \
  --kernel Image-sv32 \
  --disk rootfs-sv32.ext2 --disk-rw \
  --share ./shared:host \
  --net user,hostfwd=tcp::2222-:22 \
  --stats
```
Inside Linux (`virt` profile exposes `goldfish-rtc`, `virtio-rng`, `virtio-blk`, `virtio-9p`, and `virtio-net`):
```sh
mount -t 9p -o trans=virtio,version=9p2000.L host /mnt
udhcpc -i eth0 # obtains 10.0.2.15/24, gateway 10.0.2.2, DNS 10.0.2.3
```

### 3. Boot `nommu` Linux (`mini` profile, auto-DTB)
```sh
ferris-v Image --stats
```

### 4. Snapshot / Fast Resume (`FVSNAP01` / `FVSNAP02` / `FVSNAP03`) & In-Memory CoW
```sh
# Save state when exiting or reaching --max-steps
ferris-v fw_jump.bin --machine virt --ext-c --kernel Image-sv32 --max-steps 300000000 --save booted.snap

# Resume from snapshot
ferris-v --load booted.snap --disk rootfs-sv32.ext2 --disk-rw
```

### 5. Attach `riscv32-unknown-elf-gdb` (Including Reverse Debugging)
```sh
ferris-v kernel.elf --ext-c --ext-d --smp 2 --time-travel --gdb 127.0.0.1:1234
# In GDB: target remote 127.0.0.1:1234
# Supports fpu.xml (F/D registers), csr.xml, SMP threads (qfThreadInfo/Hg/Hc/vCont),
# binary X writes, Z1-Z4 watchpoints, `bs`/`bc` (`reverse-step`/`reverse-continue`),
# and `monitor regs|csr|pmp|mmu|stats`
```

### 6. Custom ISA Prototyping, Coverage & Deterministic Replay
```sh
# Run with pluggable custom-0 extension (`mac4`/`crc32c`/`mix` + CSR 0x800) & 64 KiB edge coverage
ferris-v firmware.elf --ext-custom --coverage cov.raw --stats

# Record non-deterministic host I/O (UART RX, Goldfish RTC, virtio-rng/net) & replay deterministically
ferris-v fw_jump.bin --machine virt --kernel Image-sv32 --record session.rec
ferris-v fw_jump.bin --machine virt --kernel Image-sv32 --replay session.rec
```

## Features & Architecture

- **CPU & FPU (`src/cpu.rs`, `src/block.rs`, `src/fpu.rs`, `src/rvc.rs`)**: `Hart` + `Machine` (`--smp 1..=8`) with backward-compatible `Cpu` wrapper, RV32I base, M multiply/divide, A atomics (cross-hart coherent `LR.W`/`SC.W`/AMOs), F/D IEEE-754 hard-float (`--ext-f`/`--ext-d`, single-rounding FMA, NaN-boxing, `fcsr`/`frm`/`fflags`, `mstatus.FS`), C compressed (`C.FLW`/`C.FSW`/`C.FLD`/`C.FSD`), optional `Zba`/`Zbb`/`Zbs` (`--ext-b`) and `Zicond` (`--ext-zicond`), shared 32K-slot decode cache, basic-block cache (`DecodedBlock`, page-coherent fast execution), and disassembler (`--trace`).
- **Custom ISA & Coverage (`src/ext.rs`)**: `IsaExtension` trait (`custom-0..3` opcodes `0x0B/0x2B/0x5B/0x7B` and custom CSR hooks), `CustomDemoExt` (`--ext-custom`), and 64 KiB AFL-style edge-coverage map (`--coverage`).
- **Privileged, MMU & PMP (`src/csr.rs`, `src/mmu.rs`, `src/pmp.rs`)**: M/S/U traps & delegation, `Sv32` 4 KiB + 4 MiB superpages + `ASID` + `G` bit + inline 3-slot micro-TLB (`fast_fetch`/`fast_load`/`fast_store`), precomputed 16-region PMP (`TOR`/`NA4`/`NAPOT`/`L`), `Sstc` (`stimecmp`/`stimecmph`), and `Sdtrig` (`tselect`/`tdata1..3` triggers).
- **CoW Snapshots & Time-Travel Replay (`src/cow_snap.rs`, `src/replay.rs`)**: 4 KiB dirty-page tracking (`CowSnapshot` microsecond fuzzing resets + `CowTimeline` incremental undo deltas), `FVREC01` non-deterministic I/O tape (`ReplayTape`), and CoW-backed GDB reverse debugging (`bs` / `bc`).
- **Peripherals & Networking (`src/bus.rs`, `src/rtc.rs`, `src/virtio*.rs`, `src/slirp.rs`, `src/uart.rs`, `src/plic.rs`, `src/clint.rs`)**: 8250 UART (`Condvar` wakeup on `WFI` + `Ctrl+A` monitor), multi-hart CLINT (8 harts), 16-context PLIC (32 sources), SiFive Test / SYSCON, Goldfish RTC, streaming `File`-backed `virtio-blk` (`INDIRECT` + `FLUSH`), `virtio-rng`, `virtio-9p` (`9P2000.L`), and dual-queue `virtio-net` with pure-Rust user-mode SLIRP (Ethernet/ARP/DHCP/ICMP/UDP/TCP + `hostfwd`) and `loopback`.
- **Diagnostics & Interactive Controls**:
  - `--log trap,irq,mmio,mmu` (or `all`) structured telemetry
  - `Ctrl+A` escape shortcuts in console: `h`/`?` help, `i` CPU state, `t` toggle trace, `x`/`q` exit

## Verification & Performance

- `cargo test`: `36` integration tests + `1` doc-test
- Official `riscv-tests` (`rv32{ui,um,ua,uc,uf,ud,mi,si}-(p|v)-*` with `--ext-c --ext-d`): `180 / 180` passing
- OpenSBI v1.9 + Linux 6.6.163 `Sv32` boot (`--machine virt --ext-c --stats`): `220,000,000` instructions in `2.644s` (**83.21 MIPS** on Windows release build)

```sh
cargo test
```
