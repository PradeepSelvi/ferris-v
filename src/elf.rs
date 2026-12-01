//! Minimal zero-dependency ELF32 little-endian RISC-V loader with `tohost` symbol lookup.

use crate::bus::Bus;

const ELF_MAGIC: [u8; 4] = [0x7F, b'E', b'L', b'F'];
const ELFCLASS32: u8 = 1;
const ELFDATA2LSB: u8 = 1;
const EM_RISCV: u16 = 0xF3;
const PT_LOAD: u32 = 1;
const SHT_SYMTAB: u32 = 2;

/// Metadata extracted from loading an ELF32 binary into physical memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoadedElf {
    pub entry: u32,
    pub tohost_addr: Option<u32>,
}

#[inline]
fn read_u16(bytes: &[u8], off: usize) -> Result<u16, String> {
    let slice = bytes
        .get(off..off + 2)
        .ok_or_else(|| format!("ELF truncated reading u16 at offset {off}"))?;
    Ok(u16::from_le_bytes(slice.try_into().unwrap()))
}

#[inline]
fn read_u32(bytes: &[u8], off: usize) -> Result<u32, String> {
    let slice = bytes
        .get(off..off + 4)
        .ok_or_else(|| format!("ELF truncated reading u32 at offset {off}"))?;
    Ok(u32::from_le_bytes(slice.try_into().unwrap()))
}

/// Returns `true` if `data` begins with the 4-byte ELF magic header.
pub fn is_elf(data: &[u8]) -> bool {
    data.len() >= 4 && data[..4] == ELF_MAGIC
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

    for i in 0..phnum {
        let off = phoff + i * phentsize;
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
            let seg = data
                .get(p_offset..p_offset + p_filesz)
                .ok_or_else(|| format!("ELF segment {i} out of file bounds"))?;
            bus.load_bytes(dest_addr, seg)?;
        }
        if p_memsz > p_filesz {
            let zeros = vec![0u8; p_memsz - p_filesz];
            bus.load_bytes(dest_addr.wrapping_add(p_filesz as u32), &zeros)?;
        }
    }

    let tohost_addr = find_symbol(data, shoff, shentsize, shnum, "tohost");

    Ok(LoadedElf { entry, tohost_addr })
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
        let sh = shoff + i * shentsize;
        let sh_type = read_u32(data, sh + 4).ok()?;
        if sh_type != SHT_SYMTAB {
            continue;
        }
        let sym_off = read_u32(data, sh + 16).ok()? as usize;
        let sym_size = read_u32(data, sh + 20).ok()? as usize;
        let strtab_idx = read_u32(data, sh + 24).ok()? as usize;
        let entsize = (read_u32(data, sh + 36).ok()? as usize).max(16);

        if strtab_idx >= shnum {
            continue;
        }
        let str_sh = shoff + strtab_idx * shentsize;
        let str_off = read_u32(data, str_sh + 16).ok()? as usize;
        let str_size = read_u32(data, str_sh + 20).ok()? as usize;
        let strtab = data.get(str_off..str_off + str_size)?;

        let count = sym_size / entsize;
        for s in 0..count {
            let entry = sym_off + s * entsize;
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
