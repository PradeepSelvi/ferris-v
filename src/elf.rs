//! Minimal zero-dependency ELF32 little-endian RISC-V loader with `tohost` symbol lookup.

use crate::bus::Bus;

const ELF_MAGIC: [u8; 4] = [0x7F, b'E', b'L', b'F'];
const ELFCLASS32: u8 = 1;
const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
const EM_RISCV: u16 = 0xF3;
const PT_LOAD: u32 = 1;
const SHT_SYMTAB: u32 = 2;

/// Function or object symbol extracted from an ELF32/ELF64 symbol table or `System.map`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ElfSymbol {
    pub addr: u64,
    pub size: u64,
    pub name: String,
}

/// Metadata extracted from loading an ELF32 binary into physical memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoadedElf {
    pub entry: u32,
    pub tohost_addr: Option<u32>,
}

/// Metadata extracted from loading an ELF64 binary into physical memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoadedElf64 {
    pub entry: u64,
    pub tohost_addr: Option<u64>,
}

#[inline]
fn read_u16(bytes: &[u8], off: usize) -> Result<u16, String> {
    let end = off
        .checked_add(2)
        .ok_or_else(|| format!("ELF offset overflow at {off}"))?;
    let slice = bytes
        .get(off..end)
        .ok_or_else(|| format!("ELF truncated reading u16 at offset {off}"))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

#[inline]
fn read_u32(bytes: &[u8], off: usize) -> Result<u32, String> {
    let end = off
        .checked_add(4)
        .ok_or_else(|| format!("ELF offset overflow at {off}"))?;
    let slice = bytes
        .get(off..end)
        .ok_or_else(|| format!("ELF truncated reading u32 at offset {off}"))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

#[inline]
fn read_u64(bytes: &[u8], off: usize) -> Result<u64, String> {
    let end = off
        .checked_add(8)
        .ok_or_else(|| format!("ELF offset overflow at {off}"))?;
    let slice = bytes
        .get(off..end)
        .ok_or_else(|| format!("ELF truncated reading u64 at offset {off}"))?;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

/// Returns `true` if `data` begins with the 4-byte ELF magic header.
pub fn is_elf(data: &[u8]) -> bool {
    data.len() >= 4 && data[..4] == ELF_MAGIC
}

/// Returns `true` if `data` is an ELF64 (`EI_CLASS == 2`) binary.
pub fn is_elf64(data: &[u8]) -> bool {
    is_elf(data) && data.len() >= 5 && data[4] == ELFCLASS64
}

/// Loads an ELF32 little-endian RISC-V executable into `bus` and returns entry/symbol info.
pub fn load_elf(bus: &mut Bus, data: &[u8]) -> Result<LoadedElf, String> {
    if !is_elf(data) {
        return Err("not an ELF file".to_string());
    }
    if data.len() < 52 {
        return Err("ELF32 header too small".to_string());
    }
    if data[4] != ELFCLASS32 {
        return Err(format!(
            "unsupported ELF class {} (expected ELF32)",
            data[4]
        ));
    }
    if data[5] != ELFDATA2LSB {
        return Err(format!(
            "unsupported ELF endianness {} (expected little-endian)",
            data[5]
        ));
    }
    let machine = read_u16(data, 18)?;
    if machine != EM_RISCV {
        return Err(format!(
            "unexpected e_machine {machine:#06x} (expected EM_RISCV 0x00f3)"
        ));
    }

    let entry = read_u32(data, 24)?;
    let phoff = read_u32(data, 28)? as usize;
    let shoff = read_u32(data, 32)? as usize;
    let phentsize = read_u16(data, 42)? as usize;
    let phnum = read_u16(data, 44)? as usize;
    let shentsize = read_u16(data, 46)? as usize;
    let shnum = read_u16(data, 48)? as usize;

    if phnum > 0 && phentsize < 32 {
        return Err(format!(
            "invalid ELF32 phentsize {phentsize} (expected >= 32)"
        ));
    }
    for i in 0..phnum {
        let off = i
            .checked_mul(phentsize)
            .and_then(|o| phoff.checked_add(o))
            .ok_or_else(|| format!("ELF segment {i} header offset overflow"))?;
        let p_type = read_u32(data, off)?;
        if p_type != PT_LOAD {
            continue;
        }
        let p_offset = read_u32(data, off + 4)? as usize;
        let p_vaddr = read_u32(data, off + 8)?;
        let p_paddr = read_u32(data, off + 12)?;
        let p_filesz = read_u32(data, off + 16)? as usize;
        let p_memsz = read_u32(data, off + 20)? as usize;

        let dest_addr = if p_paddr != 0 { p_paddr } else { p_vaddr };
        if p_filesz > 0 {
            let end = p_offset
                .checked_add(p_filesz)
                .ok_or_else(|| format!("ELF segment {i} file offset overflow"))?;
            let seg = data
                .get(p_offset..end)
                .ok_or_else(|| format!("ELF segment {i} out of file bounds"))?;
            bus.load_bytes(dest_addr, seg)?;
        }
        if p_memsz > p_filesz {
            let zero_len = p_memsz - p_filesz;
            let bss_start = dest_addr
                .checked_add(p_filesz as u32)
                .ok_or_else(|| format!("ELF segment {i} BSS address overflow"))?;
            let zero_buf = [0u8; 65536];
            let mut rem = zero_len;
            let mut cur = bss_start;
            while rem > 0 {
                let chunk = rem.min(zero_buf.len());
                bus.load_bytes(cur, &zero_buf[..chunk])?;
                cur = cur
                    .checked_add(chunk as u32)
                    .ok_or_else(|| format!("ELF segment {i} BSS span overflow"))?;
                rem -= chunk;
            }
        }
    }

    let tohost_addr = find_symbol(data, shoff, shentsize, shnum, "tohost");
    let extracted = extract_symbols(data);
    if !extracted.is_empty() {
        bus.symbols.extend(extracted);
        bus.symbols
            .sort_by(|a, b| a.addr.cmp(&b.addr).then_with(|| b.size.cmp(&a.size)));
        bus.symbols.dedup_by(|a, b| a.addr == b.addr);
    }

    Ok(LoadedElf { entry, tohost_addr })
}

/// Loads an ELF64 little-endian RISC-V executable into `bus` and returns entry/symbol info.
pub fn load_elf64(bus: &mut Bus, data: &[u8]) -> Result<LoadedElf64, String> {
    if !is_elf(data) {
        return Err("not an ELF file".to_string());
    }
    if data.len() < 64 {
        return Err("ELF64 header too small".to_string());
    }
    if data[4] != ELFCLASS64 {
        return Err(format!(
            "unsupported ELF class {} (expected ELF64)",
            data[4]
        ));
    }
    if data[5] != ELFDATA2LSB {
        return Err(format!(
            "unsupported ELF endianness {} (expected little-endian)",
            data[5]
        ));
    }
    let machine = read_u16(data, 18)?;
    if machine != EM_RISCV {
        return Err(format!(
            "unexpected e_machine {machine:#06x} (expected EM_RISCV 0x00f3)"
        ));
    }

    let entry = read_u64(data, 24)?;
    let phoff = read_u64(data, 32)? as usize;
    let shoff = read_u64(data, 40)? as usize;
    let phentsize = read_u16(data, 54)? as usize;
    let phnum = read_u16(data, 56)? as usize;
    let shentsize = read_u16(data, 58)? as usize;
    let shnum = read_u16(data, 60)? as usize;

    if phnum > 0 && phentsize < 56 {
        return Err(format!(
            "invalid ELF64 phentsize {phentsize} (expected >= 56)"
        ));
    }
    for i in 0..phnum {
        let off = i
            .checked_mul(phentsize)
            .and_then(|o| phoff.checked_add(o))
            .ok_or_else(|| format!("ELF64 segment {i} header offset overflow"))?;
        let p_type = read_u32(data, off)?;
        if p_type != PT_LOAD {
            continue;
        }
        let p_offset_u64 = read_u64(data, off + 8)?;
        let p_offset = usize::try_from(p_offset_u64)
            .map_err(|_| format!("ELF64 segment {i} offset overflow"))?;
        let p_vaddr = read_u64(data, off + 16)?;
        let p_paddr = read_u64(data, off + 24)?;
        let p_filesz_u64 = read_u64(data, off + 32)?;
        let p_memsz_u64 = read_u64(data, off + 40)?;
        let p_filesz = usize::try_from(p_filesz_u64)
            .map_err(|_| format!("ELF64 segment {i} filesz overflow"))?;

        let dest_addr = if p_paddr != 0 { p_paddr } else { p_vaddr };
        if p_filesz > 0 {
            let end = p_offset
                .checked_add(p_filesz)
                .ok_or_else(|| format!("ELF64 segment {i} file offset overflow"))?;
            let seg = data
                .get(p_offset..end)
                .ok_or_else(|| format!("ELF64 segment {i} out of file bounds"))?;
            bus.load_bytes_u64(dest_addr, seg)?;
        }
        if p_memsz_u64 > p_filesz_u64 {
            let mut rem = p_memsz_u64 - p_filesz_u64;
            let mut cur = dest_addr
                .checked_add(p_filesz_u64)
                .ok_or_else(|| format!("ELF64 segment {i} BSS address overflow"))?;
            let zero_buf = [0u8; 65536];
            while rem > 0 {
                let chunk = rem.min(zero_buf.len() as u64) as usize;
                bus.load_bytes_u64(cur, &zero_buf[..chunk])?;
                cur = cur
                    .checked_add(chunk as u64)
                    .ok_or_else(|| format!("ELF64 segment {i} BSS span overflow"))?;
                rem -= chunk as u64;
            }
        }
    }

    let tohost_addr = find_symbol64(data, shoff, shentsize, shnum, "tohost");
    let extracted = extract_symbols64(data);
    if !extracted.is_empty() {
        bus.symbols.extend(extracted);
        bus.symbols
            .sort_by(|a, b| a.addr.cmp(&b.addr).then_with(|| b.size.cmp(&a.size)));
        bus.symbols.dedup_by(|a, b| a.addr == b.addr);
    }

    Ok(LoadedElf64 { entry, tohost_addr })
}

fn find_symbol64(
    data: &[u8],
    shoff: usize,
    shentsize: usize,
    shnum: usize,
    target: &str,
) -> Option<u64> {
    if shoff == 0 || shentsize < 64 || shnum == 0 {
        return None;
    }

    for i in 0..shnum {
        let sh = i
            .checked_mul(shentsize)
            .and_then(|o| shoff.checked_add(o))?;
        let sh_type = read_u32(data, sh + 4).ok()?;
        if sh_type != SHT_SYMTAB {
            continue;
        }
        let sym_off = usize::try_from(read_u64(data, sh + 24).ok()?).ok()?;
        let sym_size = usize::try_from(read_u64(data, sh + 32).ok()?).ok()?;
        let strtab_idx = read_u32(data, sh + 40).ok()? as usize;
        let entsize = usize::try_from(read_u64(data, sh + 56).ok()?).ok()?.max(24);
        if strtab_idx >= shnum || sym_off >= data.len() {
            continue;
        }
        let str_sh = strtab_idx
            .checked_mul(shentsize)
            .and_then(|o| shoff.checked_add(o))?;
        let str_off = usize::try_from(read_u64(data, str_sh + 24).ok()?).ok()?;
        let str_size = usize::try_from(read_u64(data, str_sh + 32).ok()?).ok()?;
        let str_end = str_off.checked_add(str_size)?;
        let strtab = data.get(str_off..str_end)?;

        let avail = (data.len() - sym_off).min(sym_size);
        let count = avail / entsize;
        for s in 0..count {
            let entry = s
                .checked_mul(entsize)
                .and_then(|o| sym_off.checked_add(o))?;
            let st_name = read_u32(data, entry).ok()? as usize;
            let st_value = read_u64(data, entry + 8).ok()?;
            if st_name < strtab.len() {
                let tail = &strtab[st_name..];
                let end = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
                if tail[..end] == *target.as_bytes() {
                    return Some(st_value);
                }
            }
        }
    }
    None
}

/// Extracts sorted function/code symbols whose low 32-bit address fits in profiler tables.
pub fn extract_symbols64(data: &[u8]) -> Vec<ElfSymbol> {
    if !is_elf64(data) || data.len() < 64 || data[5] != ELFDATA2LSB {
        return Vec::new();
    }
    let Ok(shoff) = read_u64(data, 40).map(|v| v as usize) else {
        return Vec::new();
    };
    let Ok(shentsize) = read_u16(data, 58).map(|v| v as usize) else {
        return Vec::new();
    };
    let Ok(shnum) = read_u16(data, 60).map(|v| v as usize) else {
        return Vec::new();
    };
    if shoff == 0 || shentsize < 64 || shnum == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    for i in 0..shnum {
        let Some(sh) = i.checked_mul(shentsize).and_then(|o| shoff.checked_add(o)) else {
            break;
        };
        let Ok(sh_type) = read_u32(data, sh + 4) else {
            continue;
        };
        if sh_type != SHT_SYMTAB {
            continue;
        }
        let Ok(sym_off) =
            read_u64(data, sh + 24).and_then(|v| usize::try_from(v).map_err(|_| String::new()))
        else {
            continue;
        };
        let Ok(sym_size) =
            read_u64(data, sh + 32).and_then(|v| usize::try_from(v).map_err(|_| String::new()))
        else {
            continue;
        };
        let Ok(strtab_idx) = read_u32(data, sh + 40).map(|v| v as usize) else {
            continue;
        };
        let Ok(entsize) = read_u64(data, sh + 56)
            .and_then(|v| usize::try_from(v).map_err(|_| String::new()))
            .map(|v| v.max(24))
        else {
            continue;
        };
        if strtab_idx >= shnum || sym_off >= data.len() {
            continue;
        }
        let Some(str_sh) = strtab_idx
            .checked_mul(shentsize)
            .and_then(|o| shoff.checked_add(o))
        else {
            continue;
        };
        let Ok(str_off) =
            read_u64(data, str_sh + 24).and_then(|v| usize::try_from(v).map_err(|_| String::new()))
        else {
            continue;
        };
        let Ok(str_size) =
            read_u64(data, str_sh + 32).and_then(|v| usize::try_from(v).map_err(|_| String::new()))
        else {
            continue;
        };
        let Some(strtab) = str_off
            .checked_add(str_size)
            .and_then(|end| data.get(str_off..end))
        else {
            continue;
        };
        let avail = (data.len() - sym_off).min(sym_size);
        let count = avail / entsize;
        for s in 0..count {
            let Some(entry) = s.checked_mul(entsize).and_then(|o| sym_off.checked_add(o)) else {
                break;
            };
            let Ok(st_name) = read_u32(data, entry).map(|v| v as usize) else {
                break;
            };
            let Some(&st_info) = data.get(entry + 4) else {
                break;
            };
            let Ok(st_value) = read_u64(data, entry + 8) else {
                break;
            };
            let Ok(st_size) = read_u64(data, entry + 16) else {
                break;
            };
            let stt = st_info & 0xF;
            if (stt == 2 || (stt == 0 && st_value != 0)) && st_name < strtab.len() {
                let tail = &strtab[st_name..];
                let end = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
                if end > 0 {
                    let name = String::from_utf8_lossy(&tail[..end]).into_owned();
                    if !name.starts_with('$') {
                        out.push(ElfSymbol {
                            addr: st_value,
                            size: st_size,
                            name,
                        });
                    }
                }
            }
        }
    }
    out.sort_by(|a, b| a.addr.cmp(&b.addr).then_with(|| b.size.cmp(&a.size)));
    out.dedup_by(|a, b| a.addr == b.addr);
    out
}

fn find_symbol(
    data: &[u8],
    shoff: usize,
    shentsize: usize,
    shnum: usize,
    target: &str,
) -> Option<u32> {
    if shoff == 0 || shentsize < 40 || shnum == 0 {
        return None;
    }

    for i in 0..shnum {
        let sh = i
            .checked_mul(shentsize)
            .and_then(|o| shoff.checked_add(o))?;
        let sh_type = read_u32(data, sh + 4).ok()?;
        if sh_type != SHT_SYMTAB {
            continue;
        }
        let sym_off = read_u32(data, sh + 16).ok()? as usize;
        let sym_size = read_u32(data, sh + 20).ok()? as usize;
        let strtab_idx = read_u32(data, sh + 24).ok()? as usize;
        let entsize = (read_u32(data, sh + 36).ok()? as usize).max(16);

        if strtab_idx >= shnum || sym_off >= data.len() {
            continue;
        }
        let str_sh = strtab_idx
            .checked_mul(shentsize)
            .and_then(|o| shoff.checked_add(o))?;
        let str_off = read_u32(data, str_sh + 16).ok()? as usize;
        let str_size = read_u32(data, str_sh + 20).ok()? as usize;
        let str_end = str_off.checked_add(str_size)?;
        let strtab = data.get(str_off..str_end)?;

        let avail = (data.len() - sym_off).min(sym_size);
        let count = avail / entsize;
        for s in 0..count {
            let entry = s
                .checked_mul(entsize)
                .and_then(|o| sym_off.checked_add(o))?;
            let st_name = read_u32(data, entry).ok()? as usize;
            let st_value = read_u32(data, entry + 4).ok()?;
            if st_name < strtab.len() {
                let tail = &strtab[st_name..];
                let end = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
                if tail[..end] == *target.as_bytes() {
                    return Some(st_value);
                }
            }
        }
    }
    None
}

/// Extracts sorted function/code symbols from an ELF32 binary's `SHT_SYMTAB`.
pub fn extract_symbols(data: &[u8]) -> Vec<ElfSymbol> {
    if !is_elf(data) || data.len() < 52 || data[4] != ELFCLASS32 || data[5] != ELFDATA2LSB {
        return Vec::new();
    }
    let Ok(shoff) = read_u32(data, 32).map(|v| v as usize) else {
        return Vec::new();
    };
    let Ok(shentsize) = read_u16(data, 46).map(|v| v as usize) else {
        return Vec::new();
    };
    let Ok(shnum) = read_u16(data, 48).map(|v| v as usize) else {
        return Vec::new();
    };
    if shoff == 0 || shentsize < 40 || shnum == 0 {
        return Vec::new();
    }

    let mut out = Vec::new();
    for i in 0..shnum {
        let Some(sh) = i.checked_mul(shentsize).and_then(|o| shoff.checked_add(o)) else {
            break;
        };
        let Ok(sh_type) = read_u32(data, sh + 4) else {
            continue;
        };
        if sh_type != SHT_SYMTAB {
            continue;
        }
        let Ok(sym_off) = read_u32(data, sh + 16).map(|v| v as usize) else {
            continue;
        };
        let Ok(sym_size) = read_u32(data, sh + 20).map(|v| v as usize) else {
            continue;
        };
        let Ok(strtab_idx) = read_u32(data, sh + 24).map(|v| v as usize) else {
            continue;
        };
        let Ok(entsize) = read_u32(data, sh + 36).map(|v| (v as usize).max(16)) else {
            continue;
        };
        if strtab_idx >= shnum || sym_off >= data.len() {
            continue;
        }
        let Some(str_sh) = strtab_idx
            .checked_mul(shentsize)
            .and_then(|o| shoff.checked_add(o))
        else {
            continue;
        };
        let Ok(str_off) = read_u32(data, str_sh + 16).map(|v| v as usize) else {
            continue;
        };
        let Ok(str_size) = read_u32(data, str_sh + 20).map(|v| v as usize) else {
            continue;
        };
        let Some(strtab) = str_off
            .checked_add(str_size)
            .and_then(|end| data.get(str_off..end))
        else {
            continue;
        };

        let avail = (data.len() - sym_off).min(sym_size);
        let count = avail / entsize;
        for s in 0..count {
            let Some(entry) = s.checked_mul(entsize).and_then(|o| sym_off.checked_add(o)) else {
                break;
            };
            let Ok(st_name) = read_u32(data, entry).map(|v| v as usize) else {
                break;
            };
            let Ok(st_value) = read_u32(data, entry + 4) else {
                break;
            };
            let Ok(st_size) = read_u32(data, entry + 8) else {
                break;
            };
            let Some(&st_info) = data.get(entry + 12) else {
                break;
            };
            let stt = st_info & 0xF;
            // Include STT_FUNC (2) and non-zero-address STT_NOTYPE (0) labels for bare-metal asm.
            if (stt == 2 || (stt == 0 && st_value != 0)) && st_name < strtab.len() {
                let tail = &strtab[st_name..];
                let end = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
                if end > 0 {
                    let name = String::from_utf8_lossy(&tail[..end]).into_owned();
                    if !name.starts_with('$') {
                        out.push(ElfSymbol {
                            addr: st_value as u64,
                            size: st_size as u64,
                            name,
                        });
                    }
                }
            }
        }
    }
    out.sort_by(|a, b| a.addr.cmp(&b.addr).then_with(|| b.size.cmp(&a.size)));
    out.dedup_by(|a, b| a.addr == b.addr);
    out
}

/// Parses an `nm` or Linux `System.map` symbol table (`<hex_addr> [type] <name>`).
pub fn parse_symbol_map(text: &str) -> Vec<ElfSymbol> {
    let mut out = Vec::new();
    for line in text.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() < 2 {
            continue;
        }
        let hex = parts[0].trim_start_matches("0x").trim_start_matches("0X");
        let Ok(addr) = u64::from_str_radix(hex, 16) else {
            continue;
        };
        let name = parts[parts.len() - 1];
        if name.starts_with('$') {
            continue;
        }
        if parts.len() >= 3 {
            let sym_type = parts[1];
            if !matches!(sym_type, "t" | "T" | "w" | "W" | "A") {
                continue;
            }
        }
        out.push(ElfSymbol {
            addr,
            size: 0,
            name: name.to_string(),
        });
    }
    out.sort_by_key(|s| s.addr);
    out.dedup_by(|a, b| a.addr == b.addr);
    out
}

/// Resolves guest PC `addr` against a sorted `ElfSymbol` slice, returning `(name, offset, entry_addr)`.
pub fn resolve_symbol(syms: &[ElfSymbol], addr: u64) -> Option<(&str, u64, u64)> {
    if syms.is_empty() {
        return None;
    }
    let idx = match syms.binary_search_by_key(&addr, |s| s.addr) {
        Ok(i) => i,
        Err(0) => return None,
        Err(i) => i - 1,
    };
    let sym = &syms[idx];
    let off = addr.saturating_sub(sym.addr);
    if sym.size > 0 && off >= sym.size {
        return None;
    }
    // Cap synthetic unsized matches to 64 KiB so unrelated addresses stay unattributed.
    if sym.size == 0 && off >= 0x10000 {
        return None;
    }
    Some((sym.name.as_str(), off, sym.addr))
}
