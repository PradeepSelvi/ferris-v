# `ferris-v` (`rv32ima-rs`)

A zero-dependency RISC-V `RV32IMA/IMAC` (`M`/`S`/`U`-mode + `Sv32` MMU + 16-region `PMP`) emulator written in Rust, passing the physical and virtual-memory `riscv-tests` suites (`118/118`), booting OpenSBI v1.9, and booting both `nommu` Linux and `Sv32` Linux 6.6 with `VirtIO-blk` `ext4/ext2` persistence.

## Features

- **ISA, MMU & Security:** `RV32I`, `M` (multiply/divide/remainder), `A` (`LR.W`/`SC.W`/`AMO*.W`), `Zicsr`, `Zifencei`, `Zicntr` (`MCOUNTEREN`/`SCOUNTEREN`), optional `C` compressed 16-bit instructions (`--ext-c`), `M`/`S`/`U` privilege modes, `medeleg`/`mideleg`, `mstatus.TVM`/`TW`/`TSR`, `SRET`/`MRET`/`WFI`/`SFENCE.VMA` (selective ASID/vaddr flush + `PTE_G`), `Sv32` virtual memory (`1024`-entry TLB), and `16`-region `PMP` (`TOR`/`NA4`/`NAPOT`/`L`).
- **Machine Profiles (`--machine mini|virt`) & Auto-DTB:**
  - `mini` (`mini-rv32ima` layout): `CLINT` at `0x1100_0000`, `SYSCON` at `0x1110_0000`
  - `virt` (QEMU-virt / OpenSBI layout): `SiFive Test` at `0x0010_0000`, `CLINT` at `0x0200_0000`
  - Shared peripherals: `RAM` at `0x8000_0000` (`64 MiB` default), `PLIC` at `0x0C00_0000` (VirtIO IRQ `1`, UART IRQ `10`), NS16550A `UART` at `0x1000_0000` (`Condvar` `WFI` wakeup, `Ctrl+A x` host exit chord), `VirtIO-blk` at `0x1000_1000` (in-memory or streaming `--disk-rw` `File` backend + `FLUSH`/`INDIRECT` descriptors).
  - Built-in Flattened Device Tree (DTB v17) generator: no external `dtc` step required; supports `--append`, `--initrd`, and `--dtb` override.
- **Performance & Debugging:**
  - Direct-mapped `DecodedOp` instruction cache (`32768` PA-tagged slots) with automatic invalidation on RAM writes, VirtIO DMA, and `FENCE.I`.
  - ELF32 little-endian loader with `tohost` symbol detection (`--tohost`).
  - RV32IMAC disassembler (`--trace`), category logging (`--log trap,irq,mmio,mmu`), execution stats (`--stats`), and zero-dependency TCP GDB RSP stub (`--gdb <host:port>`) with `target.xml`/`csr.xml`, `Sv32` virtual memory inspection, `X` binary load, `vCont`, and `Z1`–`Z4` breakpoints/watchpoints.

## Build & Run

```bash
cargo build --release
```

Boot a `nommu` Linux `Image` (auto-DTB, no `.dtb` file needed):

```bash
cargo run --release --bin ferris-v -- Image
```

Boot OpenSBI v1.9 + an `Sv32` Linux `Image` + persistent `ext2`/`ext4` `VirtIO-blk` rootfs on `--machine virt`:

```bash
cargo run --release --bin ferris-v -- fw_jump.bin --machine virt --ext-c --kernel Image-sv32 --disk rootfs.ext2 --disk-rw
```

Run `riscv-tests` ELF binaries (physical `-p-` and virtual-memory `-v-`):

```bash
cargo run --release --bin ferris-v -- rv32ui-p-add --tohost
cargo run --release --bin ferris-v -- rv32ui-v-add --tohost
cargo run --release --bin ferris-v -- rv32uc-v-rvc --tohost --ext-c
```

Attach GDB over TCP:

```bash
cargo run --release --bin ferris-v -- program.elf --gdb 127.0.0.1:1234
```

## CLI Options

| Flag | Description |
| :--- | :--- |
| `--machine <kind>` | Board profile: `mini` (default) or `virt` (OpenSBI/QEMU layout) |
| `--dtb <path>` | Override built-in auto-DTB with an explicit Device Tree Blob |
| `--append <cmdline>` | Kernel `bootargs` string for auto-generated DTB |
| `--initrd <path>` | Load an initrd/initramfs near top of RAM for auto-DTB |
| `--kernel <path>` | Secondary S-mode kernel `Image` loaded at `--kernel-addr` |
| `--kernel-addr <hex>` | Load address for `--kernel` (default: `0x80400000`) |
| `--disk <path>` | Attach raw disk image via VirtIO-blk (`0x1000_1000`) |
| `--disk-rw` | Stream VirtIO-blk writes directly to `--disk` host file |
| `--ram-mb <N>` | RAM size in MiB (default: `64`) |
| `--tohost` | Watch ELF `tohost` symbol and exit `0` on `1` |
| `--max-steps <N>` | Stop after executing at most `N` instructions |
| `--ext-c` | Enable RV32C 16-bit compressed instructions (`RV32IMAC`) |
| `--strict-align` | Trap on unaligned RAM loads/stores |
| `--strict-pmp` | Enforce default-deny PMP even before software configures regions |
| `--no-cache` | Disable decoded instruction cache |
| `--trace` | Print disassembled instructions to `stderr` |
| `--log <cats>` | Comma-separated diagnostic logs: `trap,irq,mmio,mmu,all` |
| `--stats` | Print instruction count and effective MIPS on exit |
| `--gdb <host:port>` | Start GDB Remote Serial Protocol server |
| `--no-raw` | Disable raw terminal mode on interactive `stdin` |
| `-V, --version` | Print version and exit |

## Testing

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test
```
