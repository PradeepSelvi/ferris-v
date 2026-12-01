# `rv32ima-rs`

A zero-dependency RISC-V `RV32IMA+U` (and optional `RV32IMAC`) emulator written in Rust, capable of passing the `riscv-tests` compliance suites and booting `nommu` Linux interactively.

## Features

- **ISA Support:** `RV32I`, `M` (multiply/divide/remainder), `A` (`LR.W`/`SC.W`/`AMO*.W`), `Zicsr`, `Zifencei`, Machine + User privilege modes (`ECALL`/`EBREAK`/`MRET`/`WFI`), and optional `C` compressed 16-bit instructions (`--ext-c`).
- **Peripherals & Bus:**
  - `0x8000_0000` — 64 MiB RAM (configurable via `--ram-mb`)
  - `0x1000_0000` — 8250/16550 UART (`LCR.DLAB`, `IIR`, `LSR`, non-blocking `stdin` thread)
  - `0x1100_0000` — CLINT (`msip`, `mtime`, `mtimecmp`)
  - `0x1110_0000` — SYSCON (`0x5555` poweroff, `0x7777` reboot)
- **Performance & Tooling:**
  - Direct-mapped `DecodedOp` instruction cache (`32768` slots) with automatic invalidation on RAM writes and `FENCE.I`.
  - ELF32 little-endian loader with `tohost` symbol detection (`--tohost`).
  - RV32IMA disassembler (`--trace`), execution stats (`--stats`), and zero-dependency TCP GDB RSP stub (`--gdb <host:port>`).

## Build & Run

```bash
cargo build --release
```

Boot a `nommu` Linux `Image` + `minimal.dtb`:

```bash
cargo run --release -- Image minimal.dtb
```

Run a `riscv-tests` ELF binary:

```bash
cargo run --release -- rv32ui-p-add --tohost
cargo run --release -- rv32uc-p-rvc --tohost --ext-c
```

Attach GDB over TCP:

```bash
cargo run --release -- program.elf --gdb 127.0.0.1:1234
```

## CLI Options

| Flag | Description |
| :--- | :--- |
| `--dtb <path>` | Load a Device Tree Blob near top of RAM (`a0 = 0`, `a1 = dtb_addr`) |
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
cargo test
cargo clippy --all-targets -- -D warnings
```
