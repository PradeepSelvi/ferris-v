//! Physical memory bus routing RAM, 8250 UART, CLINT, SYSCON, and optional HTIF `tohost`.

use crate::clint::Clint;
use crate::trap::Trap;
use crate::uart::Uart8250;

pub const RAM_BASE: u32 = 0x8000_0000;
pub const RAM_SIZE: usize = 64 * 1024 * 1024;

pub const UART_BASE: u32 = 0x1000_0000;
pub const UART_END: u32 = 0x1000_00FF;

pub const CLINT_BASE: u32 = 0x1100_0000;
pub const CLINT_END: u32 = 0x1100_FFFF;

pub const SYSCON_BASE: u32 = 0x1110_0000;
pub const SYSCON_END: u32 = 0x1110_0FFF;

pub const SYSCON_POWEROFF: u32 = 0x5555;
pub const SYSCON_REBOOT: u32 = 0x7777;

/// System controller power/reset action triggered via `SYSCON_BASE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SysconAction {
    PowerOff,
    Reboot,
}

/// Physical address router connecting the CPU to RAM and MMIO peripherals.
pub struct Bus {
    pub ram: Vec<u8>,
    pub uart: Uart8250,
    pub clint: Clint,
    pub syscon_action: Option<SysconAction>,
    pub tohost_addr: Option<u32>,
    pub tohost_value: Option<u32>,
}

impl Default for Bus {
    fn default() -> Self {
        Self::new()
    }
}

impl Bus {
    /// Creates a bus with 64 MiB RAM and an interactive `Uart8250`.
    pub fn new() -> Self {
        Self::with_ram_size(RAM_SIZE, Uart8250::new())
    }

    /// Creates a bus with a custom RAM size (in bytes) and UART instance.
    pub fn with_ram_size(ram_size: usize, uart: Uart8250) -> Self {
        Self {
            ram: vec![0u8; ram_size],
            uart,
            clint: Clint::new(),
            syscon_action: None,
            tohost_addr: None,
            tohost_value: None,
        }
    }

    /// Loads a raw byte slice into RAM starting at physical address `addr`.
    pub fn load_bytes(&mut self, addr: u32, data: &[u8]) -> Result<(), String> {
        let start = addr
            .checked_sub(RAM_BASE)
            .ok_or_else(|| format!("load address {addr:#010x} is below RAM_BASE"))?
            as usize;
        let end = start
            .checked_add(data.len())
            .ok_or_else(|| "load size overflow".to_string())?;
        if end > self.ram.len() {
            return Err(format!(
                "image ({} bytes at {addr:#010x}) exceeds RAM size ({} bytes)",
                data.len(),
                self.ram.len()
            ));
        }
        self.ram[start..end].copy_from_slice(data);
        Ok(())
    }

    /// Computes the byte offset in `self.ram` if `[addr, addr + size)` lies completely inside RAM.
    #[inline(always)]
    fn ram_offset(&self, addr: u32, size: usize) -> Option<usize> {
        if addr < RAM_BASE {
            return None;
        }
        let off = (addr - RAM_BASE) as usize;
        let end = off.checked_add(size)?;
        if end <= self.ram.len() {
            Some(off)
        } else {
            None
        }
    }

    /// Fetches a 32-bit aligned instruction from physical memory.
    #[inline(always)]
    pub fn fetch32(&self, addr: u32) -> Result<u32, Trap> {
        if addr & 0x3 != 0 {
            return Err(Trap::InstructionAddressMisaligned(addr));
        }
        if let Some(off) = self.ram_offset(addr, 4) {
            return Ok(u32::from_le_bytes(
                self.ram[off..off + 4].try_into().unwrap(),
            ));
        }
        Err(Trap::InstructionAccessFault(addr))
    }

    /// Reads an unsigned 8-bit value from RAM or MMIO.
    pub fn read8(&mut self, addr: u32) -> Result<u8, Trap> {
        if let Some(off) = self.ram_offset(addr, 1) {
            return Ok(self.ram[off]);
        }
        match addr {
            UART_BASE..=UART_END => Ok(self.uart.read8(addr - UART_BASE)),
            CLINT_BASE..=CLINT_END => Ok(self.clint.read8(addr - CLINT_BASE)),
            SYSCON_BASE..=SYSCON_END => Ok(0),
            _ => Err(Trap::LoadAccessFault(addr)),
        }
    }

    /// Reads a little-endian 16-bit value from RAM or MMIO.
    pub fn read16(&mut self, addr: u32) -> Result<u16, Trap> {
        if addr & 0x1 != 0 {
            return Err(Trap::LoadAddressMisaligned(addr));
        }
        if let Some(off) = self.ram_offset(addr, 2) {
            return Ok(u16::from_le_bytes(
                self.ram[off..off + 2].try_into().unwrap(),
            ));
        }
        match addr {
            UART_BASE..=UART_END => Ok(self.uart.read8(addr - UART_BASE) as u16),
            CLINT_BASE..=CLINT_END => {
                let lo = self.clint.read8(addr - CLINT_BASE) as u16;
                let hi = self.clint.read8(addr - CLINT_BASE + 1) as u16;
                Ok(lo | (hi << 8))
            }
            SYSCON_BASE..=SYSCON_END => Ok(0),
            _ => Err(Trap::LoadAccessFault(addr)),
        }
    }

    /// Reads a little-endian 32-bit value from RAM or MMIO.
    #[inline(always)]
    pub fn read32(&mut self, addr: u32) -> Result<u32, Trap> {
        if addr & 0x3 != 0 {
            return Err(Trap::LoadAddressMisaligned(addr));
        }
        if let Some(off) = self.ram_offset(addr, 4) {
            return Ok(u32::from_le_bytes(
                self.ram[off..off + 4].try_into().unwrap(),
            ));
        }
        match addr {
            UART_BASE..=UART_END => Ok(self.uart.read8(addr - UART_BASE) as u32),
            CLINT_BASE..=CLINT_END => Ok(self.clint.read32(addr - CLINT_BASE)),
            SYSCON_BASE..=SYSCON_END => Ok(0),
            _ => Err(Trap::LoadAccessFault(addr)),
        }
    }

    /// Writes an 8-bit value to RAM or MMIO.
    pub fn write8(&mut self, addr: u32, val: u8) -> Result<(), Trap> {
        if let Some(off) = self.ram_offset(addr, 1) {
            self.ram[off] = val;
            return Ok(());
        }
        match addr {
            UART_BASE..=UART_END => {
                self.uart.write8(addr - UART_BASE, val);
                Ok(())
            }
            CLINT_BASE..=CLINT_END => {
                self.clint.write8(addr - CLINT_BASE, val);
                Ok(())
            }
            SYSCON_BASE..=SYSCON_END => Ok(()),
            _ => Err(Trap::StoreAccessFault(addr)),
        }
    }

    /// Writes a little-endian 16-bit value to RAM or MMIO.
    pub fn write16(&mut self, addr: u32, val: u16) -> Result<(), Trap> {
        if addr & 0x1 != 0 {
            return Err(Trap::StoreAddressMisaligned(addr));
        }
        if let Some(off) = self.ram_offset(addr, 2) {
            self.ram[off..off + 2].copy_from_slice(&val.to_le_bytes());
            return Ok(());
        }
        match addr {
            UART_BASE..=UART_END => {
                self.uart.write8(addr - UART_BASE, val as u8);
                Ok(())
            }
            CLINT_BASE..=CLINT_END => {
                self.clint.write8(addr - CLINT_BASE, val as u8);
                self.clint.write8(addr - CLINT_BASE + 1, (val >> 8) as u8);
                Ok(())
            }
            SYSCON_BASE..=SYSCON_END => {
                self.handle_syscon(addr - SYSCON_BASE, val as u32);
                Ok(())
            }
            _ => Err(Trap::StoreAccessFault(addr)),
        }
    }

    /// Writes a little-endian 32-bit value to RAM or MMIO.
    #[inline(always)]
    pub fn write32(&mut self, addr: u32, val: u32) -> Result<(), Trap> {
        if addr & 0x3 != 0 {
            return Err(Trap::StoreAddressMisaligned(addr));
        }
        if let Some(off) = self.ram_offset(addr, 4) {
            self.ram[off..off + 4].copy_from_slice(&val.to_le_bytes());
            if self.tohost_addr == Some(addr) && val != 0 {
                self.tohost_value = Some(val);
            }
            return Ok(());
        }
        match addr {
            UART_BASE..=UART_END => {
                self.uart.write8(addr - UART_BASE, val as u8);
                Ok(())
            }
            CLINT_BASE..=CLINT_END => {
                self.clint.write32(addr - CLINT_BASE, val);
                Ok(())
            }
            SYSCON_BASE..=SYSCON_END => {
                self.handle_syscon(addr - SYSCON_BASE, val);
                Ok(())
            }
            _ => Err(Trap::StoreAccessFault(addr)),
        }
    }

    fn handle_syscon(&mut self, offset: u32, val: u32) {
        if offset == 0 {
            match val {
                SYSCON_POWEROFF => self.syscon_action = Some(SysconAction::PowerOff),
                SYSCON_REBOOT => self.syscon_action = Some(SysconAction::Reboot),
                _ => {}
            }
        }
    }
}
