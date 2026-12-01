# `rv32ima-rs`

A zero-dependency RISC-V `RV32IMA/IMAC` (`M`/`S`/`U`-mode + `Sv32` MMU) emulator written in Rust, passing the physical and virtual-memory `riscv-tests` suites, booting OpenSBI v1.9, and booting `nommu` Linux interactively.

## Features

- **ISA & Privilege Support:** `RV32I`, `M` (multiply/divide/remainder), `A` (`LR.W`/`SC.W`/`AMO*.W`), `Zicsr`, `Zifencei`, optional `C` compressed 16-bit instructions (`--ext-c`), Machine/Supervisor/User privilege modes, `medeleg`/`mideleg`, `mstatus.TVM`/`TW`/`TSR`, `SRET`/`MRET`/`WFI`/`SFENCE.VMA`, and `Sv32` virtual memory with a 1,024-entry TLB.
- **Machine Profiles (`--machine mini|virt`):**
  - `mini` (`mini-rv32ima` layout): `CLINT` at `0x1100_0000`, `SYSCON` at `0x1110_0000`
  - `virt` (QEMU-virt / OpenSBI layout): `SiFive Test` at `0x0010_0000`, `CLINT` at `0x0200_0000`
  - Shared peripherals: `RAM` at `0x8000_0000` (64 MiB default), `PLIC` at `0x0C00_0000` (VirtIO IRQ 1, UART IRQ 10), `UART` at `0x1000_0000` (`Ctrl+A x` host exit chord), `VirtIO-blk` at `0x1000_1000` (`--disk <path>`, `--disk-rw`).
- **Performance & Tooling:**
  - Direct-mapped `DecodedOp` instruction cache (`32768` physical-address-tagged slots) with automatic invalidation on RAM writes, VirtIO DMA, and `FENCE.I`.
  - ELF32 little-endian loader with `tohost` symbol detection (`--tohost`).
  - RV32IMAC disassembler (`--trace`), execution stats (`--stats`), and zero-dependency TCP GDB RSP stub (`--gdb <host:port>`, including `target.xml`).

## Build & Run

```bash
cargo build --release
```

Boot a `nommu` Linux `Image` + `minimal.dtb`:

```bash
cargo run --release -- Image minimal.dtb
```

Boot OpenSBI on the `virt` profile with an S-mode kernel payload:

```bash
cargo run --release -- fw_jump.bin --machine virt --ext-c --dtb virt.dtb --kernel Image
```

Run `riscv-tests` ELF binaries (physical `-p-` and virtual-memory `-v-`):

```bash
cargo run --release -- rv32ui-p-add --tohost
cargo run --release -- rv32ui-v-add --tohost
cargo run --release -- rv32uc-v-rvc --tohost --ext-c
```

Attach GDB over TCP:

```bash
cargo run --release -- program.elf --gdb 127.0.0.1:1234
```

## CLI Options

| Flag | Description |
| :--- | :--- |
| `--machine <kind>` | Board profile: `mini` (default) or `virt` (OpenSBI/QEMU layout) |
| `--dtb <path>` | Load a Device Tree Blob near top of RAM (`a0 = 0`, `a1 = dtb_addr`) |
| `--kernel <path>` | Secondary S-mode kernel `Image` loaded at `--kernel-addr` |
| `--kernel-addr <hex>` | Load address for `--kernel` (default: `0x80400000`) |
| `--disk <path>` | Attach raw disk image via VirtIO-blk (`0x1000_1000`) |
| `--disk-rw` | Persist VirtIO-blk writes back to `--disk` file on exit |
| `--ram-mb <N>` | RAM size in MiB (default: `64`) |
| `--tohost` | Watch ELF `tohost` symbol and exit `0` on `1` |
| `--max-steps <N>` | Stop after executing at most `N` instructions |
| `--ext-c` | Enable RV32C 16-bit compressed instructions (`RV32IMAC`) |
| `--strict-align` | Trap on unaligned RAM loads/stores |
| `--no-cache` | Disable decoded instruction cache |
| `--trace` | Print disassembled instructions to `stderr` |
| `--stats` | Print instruction count and effective MIPS on exit |
| `--gdb <host:port>` | Start GDB Remote Serial Protocol server |
| `--no-raw` | Disable raw terminal mode on interactive `stdin` |

## Testing

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test
```
