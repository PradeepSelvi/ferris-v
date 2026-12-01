# `rv32ima-rs`

A zero-dependency RISC-V `RV32IMA/IMAC` (`M`/`S`/`U`-mode + `Sv32` MMU) emulator written in Rust, passing the physical and virtual-memory `riscv-tests` suites and booting `nommu` Linux interactively.

## Features

- **ISA & Privilege Support:** `RV32I`, `M` (multiply/divide/remainder), `A` (`LR.W`/`SC.W`/`AMO*.W`), `Zicsr`, `Zifencei`, optional `C` compressed 16-bit instructions (`--ext-c`), Machine/Supervisor/User privilege modes, `medeleg`/`mideleg`, `SRET`/`MRET`/`WFI`/`SFENCE.VMA`, and `Sv32` virtual memory with a 1,024-entry TLB.
- **Peripherals & Bus:**
  - `0x8000_0000` — 64 MiB RAM (configurable via `--ram-mb`)
  - `0x0C00_0000` — PLIC (32 sources, M-mode & S-mode contexts)
  - `0x1000_0000` — 8250/16550 UART (`LCR.DLAB`, `IIR`, `LSR`, non-blocking `stdin` thread, `Ctrl+A x` host exit chord)
  - `0x1000_1000` — VirtIO-MMIO v2 block device (`--disk <path>`, wired to PLIC IRQ 1)
  - `0x1100_0000` — CLINT (`msip`, `mtime`, `mtimecmp`)
  - `0x1110_0000` — SYSCON (`0x5555` poweroff, `0x7777` reboot)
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
| `--dtb <path>` | Load a Device Tree Blob near top of RAM (`a0 = 0`, `a1 = dtb_addr`) |
| `--disk <path>` | Attach raw disk image via VirtIO-blk (`0x1000_1000`) |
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
