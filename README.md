# ferris-v (`rv32ima-rs`)

Zero-dependency **RV32IMAC** (M/S/U privilege modes, `Sv32` MMU, 16-region `PMP`, `Sstc`, `Sdtrig`, and optional `Zba`/`Zbb`/`Zbs` + `Zicond`) RISC-V full-system emulator written in pure Rust (`rustc 1.75+`). Boots **OpenSBI v1.9 + Linux 6.6 (`Sv32`)** and **Linux 6.1 (`nommu`)** interactively with auto-generated Device Trees, streaming `virtio-blk`, `virtio-rng`, `virtio-9p`, Goldfish RTC, and a GDB RSP debug stub.

## Quick Start

### 1. Build Release Binary
```sh
cargo build --release
# Binaries built at target/release/ferris-v (and target/release/rv32ima-rs)
```

### 2. Boot OpenSBI + Linux `Sv32` (Auto-DTB + Streaming Disk + Host Share)
```sh
ferris-v fw_jump.bin --machine virt --ext-c \
  --kernel Image-sv32 \
  --disk rootfs-sv32.ext2 --disk-rw \
  --share ./shared:host \
  --stats
```
Inside Linux (`virt` profile exposes `goldfish-rtc`, `virtio-rng`, `virtio-blk`, and `virtio-9p`):
```sh
mount -t 9p -o trans=virtio,version=9p2000.L host /mnt
```

### 3. Boot `nommu` Linux (`mini` profile, auto-DTB)
```sh
ferris-v Image --stats
```

### 4. Snapshot / Fast Resume
```sh
# Save state when exiting or reaching --max-steps
ferris-v fw_jump.bin --machine virt --ext-c --kernel Image-sv32 --max-steps 300000000 --save booted.snap

# Resume from snapshot
ferris-v --load booted.snap --disk rootfs-sv32.ext2 --disk-rw
```

### 5. Attach `riscv32-unknown-elf-gdb`
```sh
ferris-v kernel.elf --ext-c --gdb 127.0.0.1:1234
# In GDB: target remote 127.0.0.1:1234
# Supports XML CSRs, vCont, binary X writes, Z1-Z4 watchpoints, and `monitor regs|csr|pmp|mmu|stats`
```

## Features & Architecture

- **CPU (`src/cpu.rs`, `src/rvc.rs`)**: RV32I base + M multiply/divide + A atomics (`LR.W`/`SC.W`/AMOs) + C compressed + optional `Zba`/`Zbb`/`Zbs` (`--ext-b`) and `Zicond` (`--ext-zicond`) + 32K-slot decode cache + disassembler (`--trace`).
- **Privileged & MMU (`src/csr.rs`, `src/mmu.rs`, `src/pmp.rs`)**: M/S/U traps & delegation, `Sv32` 4 KiB + 4 MiB superpages + `ASID` + `G` bit + granular `SFENCE.VMA`, 16-region PMP (`TOR`/`NA4`/`NAPOT`/`L`), `Sstc` (`stimecmp`/`stimecmph`), and `Sdtrig` (`tselect`/`tdata1..3` hardware triggers).
- **Peripherals (`src/bus.rs`, `src/rtc.rs`, `src/virtio*.rs`, `src/uart.rs`, `src/plic.rs`, `src/clint.rs`)**: 8250 UART (`Condvar` wakeup on `WFI` + `Ctrl+A` monitor), CLINT, PLIC (32 sources), SiFive Test / SYSCON, Goldfish RTC, streaming `File`-backed `virtio-blk` (`INDIRECT` + `FLUSH`), `virtio-rng`, and `virtio-9p` (`9P2000.L`).
- **Diagnostics & Interactive Controls**:
  - `--log trap,irq,mmio,mmu` (or `all`) structured telemetry
  - `Ctrl+A` escape shortcuts in console: `h`/`?` help, `i` CPU state, `t` toggle trace, `x`/`q` exit

## Testing

```sh
cargo test
```
