//! Physical memory bus routing RAM, PLIC, 8250 UART, VirtIO-blk, CLINT, SYSCON/SiFive-test, and `tohost`.

use crate::clint::{Clint, MAX_HARTS};
use crate::cpu::DecodedOp;
use crate::plic::Plic;
use crate::rtc::GoldfishRtc;
use crate::trap::Trap;
use crate::uart::Uart8250;
use crate::virtio::VirtioBlk;
use crate::virtio_9p::Virtio9p;
use crate::virtio_net::VirtioNet;
use crate::virtio_rng::VirtioRng;

pub const RAM_BASE: u32 = 0x8000_0000;
pub const RAM_SIZE: usize = 64 * 1024 * 1024;

pub const SIFIVE_TEST_BASE: u32 = 0x0010_0000;
pub const SIFIVE_TEST_END: u32 = 0x0010_0FFF;

pub const RTC_BASE: u32 = 0x0010_1000;
pub const RTC_END: u32 = 0x0010_1FFF;

pub const VIRT_CLINT_BASE: u32 = 0x0200_0000;
pub const VIRT_CLINT_END: u32 = 0x0200_FFFF;

pub const PLIC_BASE: u32 = 0x0C00_0000;
pub const PLIC_END: u32 = 0x0FFF_FFFF;

pub const UART_BASE: u32 = 0x1000_0000;
pub const UART_END: u32 = 0x1000_00FF;

pub const VIRTIO_BASE: u32 = 0x1000_1000;
pub const VIRTIO_END: u32 = 0x1000_1FFF;

pub const VIRTIO_RNG_BASE: u32 = 0x1000_2000;
pub const VIRTIO_RNG_END: u32 = 0x1000_2FFF;

pub const VIRTIO_9P_BASE: u32 = 0x1000_3000;
pub const VIRTIO_9P_END: u32 = 0x1000_3FFF;

pub const VIRTIO_NET_BASE: u32 = 0x1000_4000;
pub const VIRTIO_NET_END: u32 = 0x1000_4FFF;

pub const CLINT_BASE: u32 = 0x1100_0000;
pub const CLINT_END: u32 = 0x1100_FFFF;

pub const SYSCON_BASE: u32 = 0x1110_0000;
pub const SYSCON_END: u32 = 0x1110_0FFF;

pub const SYSCON_POWEROFF: u32 = 0x5555;
pub const SYSCON_REBOOT: u32 = 0x7777;
pub const SIFIVE_TEST_FAIL: u32 = 0x3333;

pub const ICACHE_SIZE: usize = 32768;
pub const ICACHE_MASK: usize = ICACHE_SIZE - 1;

/// Pre-decoded instruction entry stored in the shared coherent instruction decode cache.
#[derive(Clone, Copy)]
pub struct CachedInst {
    pub ir: u32,
    pub len: u8,
    pub op: DecodedOp,
}

/// Board memory-map profile (`Mini` = `mini-rv32ima`, `Virt` = QEMU-virt layout for OpenSBI).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MachineKind {
    #[default]
    Mini,
    Virt,
}

/// System controller power/reset action triggered via `SYSCON_BASE` or `SIFIVE_TEST_BASE`.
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
    pub plic: Plic,
    pub rtc: GoldfishRtc,
    pub virtio: VirtioBlk,
    pub virtio_rng: VirtioRng,
    pub virtio_9p: Virtio9p,
    pub virtio_net: VirtioNet,
    pub machine: MachineKind,
    pub syscon_action: Option<SysconAction>,
    pub tohost_addr: Option<u32>,
    pub tohost_value: Option<u32>,
    pub strict_align: bool,
    pub dma_touched: bool,
    pub active_hart: usize,
    pub smp_reservations: [Option<u32>; MAX_HARTS],
    pub smp_res_mask: u8,
    pub icache_tags: Vec<u32>,
    pub decode_cache: Vec<CachedInst>,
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
            plic: Plic::new(),
            rtc: GoldfishRtc::new(),
            virtio: VirtioBlk::empty(),
            virtio_rng: VirtioRng::empty(),
            virtio_9p: Virtio9p::empty(),
            virtio_net: VirtioNet::empty(),
            machine: MachineKind::Mini,
            syscon_action: None,
            tohost_addr: None,
            tohost_value: None,
            strict_align: false,
            dma_touched: false,
            active_hart: 0,
            smp_reservations: [None; MAX_HARTS],
            smp_res_mask: 0,
            icache_tags: vec![u32::MAX; ICACHE_SIZE],
            decode_cache: vec![
                CachedInst {
                    ir: 0,
                    len: 4,
                    op: DecodedOp::Illegal,
                };
                ICACHE_SIZE
            ],
        }
    }

    /// Registers an `LR.W` reservation on physical word `pa` for `hart_id`.
    #[inline(always)]
    pub fn set_hart_reservation(&mut self, hart_id: usize, pa: u32) {
        if hart_id < MAX_HARTS {
            self.smp_reservations[hart_id] = Some(pa);
            self.smp_res_mask |= 1u8 << hart_id;
        }
    }

    /// Clears `hart_id`'s reservation after `SC.W`.
    #[inline(always)]
    pub fn clear_hart_reservation(&mut self, hart_id: usize) {
        if hart_id < MAX_HARTS {
            self.smp_reservations[hart_id] = None;
            self.smp_res_mask &= !(1u8 << hart_id);
        }
    }

    /// Clears all other harts' `LR.W` reservations matching word `addr & !3`.
    #[inline(always)]
    fn invalidate_competing_reservations(&mut self, addr: u32) {
        if self.smp_res_mask == 0 {
            return;
        }
        let word = addr & !3;
        let active = self.active_hart;
        for h in 0..MAX_HARTS {
            if h != active && self.smp_reservations[h] == Some(word) {
                self.smp_reservations[h] = None;
                self.smp_res_mask &= !(1u8 << h);
            }
        }
    }

    /// Synchronizes external device interrupt lines into the PLIC.
    #[inline]
    pub fn sync_irqs(&mut self, poll_uart: bool) {
        if poll_uart {
            self.uart.poll_rx();
            if self.virtio_net.poll(&mut self.ram) {
                self.invalidate_icache_all();
                self.dma_touched = true;
                self.smp_reservations = [None; MAX_HARTS];
                self.smp_res_mask = 0;
            }
        }
        self.plic.set_source(1, self.virtio.irq_pending());
        self.plic.set_source(2, self.virtio_rng.irq_pending());
        self.plic.set_source(3, self.virtio_9p.irq_pending());
        self.plic.set_source(4, self.virtio_net.irq_pending());
        self.plic.set_source(10, self.uart.irq_pending());
        self.plic.set_source(11, self.rtc.irq_pending());
    }

    /// Invalidates all decoded instruction cache entries.
    #[inline]
    pub fn invalidate_icache_all(&mut self) {
        self.icache_tags.fill(u32::MAX);
    }

    /// Invalidates decoded instruction cache slot(s) overlapping `[addr, addr + size)`
    /// as well as a preceding halfword slot for 32-bit instructions aligned at `addr - 2`.
    #[inline(always)]
    fn invalidate_icache_addr(&mut self, addr: u32, size: u32) {
        self.icache_tags[((addr.wrapping_sub(2) >> 1) as usize) & ICACHE_MASK] = u32::MAX;
        self.icache_tags[((addr >> 1) as usize) & ICACHE_MASK] = u32::MAX;
        if size > 1 {
            if size >= 3 {
                self.icache_tags[((addr.wrapping_add(2) >> 1) as usize) & ICACHE_MASK] = u32::MAX;
            }
            self.icache_tags[((addr.wrapping_add(size - 1) >> 1) as usize) & ICACHE_MASK] =
                u32::MAX;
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
        self.invalidate_icache_all();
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

    #[inline(always)]
    fn clint_offset(&self, addr: u32) -> Option<u32> {
        match self.machine {
            MachineKind::Mini if (CLINT_BASE..=CLINT_END).contains(&addr) => {
                Some(addr - CLINT_BASE)
            }
            MachineKind::Virt if (VIRT_CLINT_BASE..=VIRT_CLINT_END).contains(&addr) => {
                Some(addr - VIRT_CLINT_BASE)
            }
            _ => None,
        }
    }

    #[inline(always)]
    fn syscon_offset(&self, addr: u32) -> Option<u32> {
        match self.machine {
            MachineKind::Mini if (SYSCON_BASE..=SYSCON_END).contains(&addr) => {
                Some(addr - SYSCON_BASE)
            }
            MachineKind::Virt if (SIFIVE_TEST_BASE..=SIFIVE_TEST_END).contains(&addr) => {
                Some(addr - SIFIVE_TEST_BASE)
            }
            _ => None,
        }
    }

    /// Fetches a 16-bit halfword instruction parcel from physical memory (for RV32C).
    #[inline(always)]
    pub fn fetch16(&self, addr: u32) -> Result<u16, Trap> {
        if addr & 0x1 != 0 {
            return Err(Trap::InstructionAddressMisaligned(addr));
        }
        if let Some(off) = self.ram_offset(addr, 2) {
            return Ok(u16::from_le_bytes(
                self.ram[off..off + 2].try_into().unwrap(),
            ));
        }
        Err(Trap::InstructionAccessFault(addr))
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
        if let Some(off) = self.clint_offset(addr) {
            return Ok(self.clint.read8(off));
        }
        if self.syscon_offset(addr).is_some() {
            return Ok(0);
        }
        match addr {
            RTC_BASE..=RTC_END => Ok(self.rtc.read8(addr - RTC_BASE)),
            PLIC_BASE..=PLIC_END => {
                let off = addr - PLIC_BASE;
                let word = self.plic.read32(off & !3);
                Ok(((word >> ((off & 3) * 8)) & 0xFF) as u8)
            }
            UART_BASE..=UART_END => {
                let val = self.uart.read8(addr - UART_BASE);
                self.sync_irqs(false);
                Ok(val)
            }
            VIRTIO_BASE..=VIRTIO_END => Ok(self.virtio.read8(addr - VIRTIO_BASE)),
            VIRTIO_RNG_BASE..=VIRTIO_RNG_END => Ok(self.virtio_rng.read8(addr - VIRTIO_RNG_BASE)),
            VIRTIO_9P_BASE..=VIRTIO_9P_END => Ok(self.virtio_9p.read8(addr - VIRTIO_9P_BASE)),
            VIRTIO_NET_BASE..=VIRTIO_NET_END => Ok(self.virtio_net.read8(addr - VIRTIO_NET_BASE)),
            _ => Err(Trap::LoadAccessFault(addr)),
        }
    }

    /// Reads a little-endian 16-bit value from RAM or MMIO.
    pub fn read16(&mut self, addr: u32) -> Result<u16, Trap> {
        if self.strict_align && (addr & 0x1 != 0) {
            return Err(Trap::LoadAddressMisaligned(addr));
        }
        if let Some(off) = self.ram_offset(addr, 2) {
            return Ok(u16::from_le_bytes(
                self.ram[off..off + 2].try_into().unwrap(),
            ));
        }
        if addr & 0x1 != 0 {
            return Err(Trap::LoadAddressMisaligned(addr));
        }
        if let Some(off) = self.clint_offset(addr) {
            let lo = self.clint.read8(off) as u16;
            let hi = self.clint.read8(off + 1) as u16;
            return Ok(lo | (hi << 8));
        }
        if self.syscon_offset(addr).is_some() {
            return Ok(0);
        }
        match addr {
            RTC_BASE..=RTC_END => Ok(self.rtc.read16(addr - RTC_BASE)),
            PLIC_BASE..=PLIC_END => {
                let off = addr - PLIC_BASE;
                let word = self.plic.read32(off & !3);
                Ok(((word >> ((off & 2) * 8)) & 0xFFFF) as u16)
            }
            UART_BASE..=UART_END => {
                let val = self.uart.read8(addr - UART_BASE) as u16;
                self.sync_irqs(false);
                Ok(val)
            }
            VIRTIO_BASE..=VIRTIO_END => Ok(self.virtio.read16(addr - VIRTIO_BASE)),
            VIRTIO_RNG_BASE..=VIRTIO_RNG_END => Ok(self.virtio_rng.read16(addr - VIRTIO_RNG_BASE)),
            VIRTIO_9P_BASE..=VIRTIO_9P_END => Ok(self.virtio_9p.read16(addr - VIRTIO_9P_BASE)),
            VIRTIO_NET_BASE..=VIRTIO_NET_END => Ok(self.virtio_net.read16(addr - VIRTIO_NET_BASE)),
            _ => Err(Trap::LoadAccessFault(addr)),
        }
    }

    /// Reads a little-endian 32-bit value from RAM or MMIO.
    #[inline(always)]
    pub fn read32(&mut self, addr: u32) -> Result<u32, Trap> {
        if self.strict_align && (addr & 0x3 != 0) {
            return Err(Trap::LoadAddressMisaligned(addr));
        }
        if let Some(off) = self.ram_offset(addr, 4) {
            return Ok(u32::from_le_bytes(
                self.ram[off..off + 4].try_into().unwrap(),
            ));
        }
        if addr & 0x3 != 0 {
            return Err(Trap::LoadAddressMisaligned(addr));
        }
        if let Some(off) = self.clint_offset(addr) {
            return Ok(self.clint.read32(off));
        }
        if self.syscon_offset(addr).is_some() {
            return Ok(0);
        }
        match addr {
            RTC_BASE..=RTC_END => Ok(self.rtc.read32(addr - RTC_BASE)),
            PLIC_BASE..=PLIC_END => {
                let val = self.plic.read32(addr - PLIC_BASE);
                self.sync_irqs(false);
                Ok(val)
            }
            UART_BASE..=UART_END => {
                let val = self.uart.read8(addr - UART_BASE) as u32;
                self.sync_irqs(false);
                Ok(val)
            }
            VIRTIO_BASE..=VIRTIO_END => Ok(self.virtio.read32(addr - VIRTIO_BASE)),
            VIRTIO_RNG_BASE..=VIRTIO_RNG_END => Ok(self.virtio_rng.read32(addr - VIRTIO_RNG_BASE)),
            VIRTIO_9P_BASE..=VIRTIO_9P_END => Ok(self.virtio_9p.read32(addr - VIRTIO_9P_BASE)),
            VIRTIO_NET_BASE..=VIRTIO_NET_END => Ok(self.virtio_net.read32(addr - VIRTIO_NET_BASE)),
            _ => Err(Trap::LoadAccessFault(addr)),
        }
    }

    /// Writes an 8-bit value to RAM or MMIO.
    pub fn write8(&mut self, addr: u32, val: u8) -> Result<(), Trap> {
        if let Some(off) = self.ram_offset(addr, 1) {
            self.ram[off] = val;
            self.invalidate_icache_addr(addr, 1);
            self.invalidate_competing_reservations(addr);
            return Ok(());
        }
        if let Some(off) = self.clint_offset(addr) {
            self.clint.write8(off, val);
            return Ok(());
        }
        if self.syscon_offset(addr).is_some() {
            return Ok(());
        }
        match addr {
            RTC_BASE..=RTC_END => {
                self.rtc.write8(addr - RTC_BASE, val);
                self.sync_irqs(false);
                Ok(())
            }
            PLIC_BASE..=PLIC_END => {
                self.plic.write8(addr - PLIC_BASE, val);
                self.sync_irqs(false);
                Ok(())
            }
            UART_BASE..=UART_END => {
                self.uart.write8(addr - UART_BASE, val);
                self.sync_irqs(false);
                Ok(())
            }
            VIRTIO_BASE..=VIRTIO_END => {
                let dma = self.virtio.write8(addr - VIRTIO_BASE, val, &mut self.ram);
                self.finish_virtio_write(dma);
                Ok(())
            }
            VIRTIO_RNG_BASE..=VIRTIO_RNG_END => {
                let dma = self
                    .virtio_rng
                    .write8(addr - VIRTIO_RNG_BASE, val, &mut self.ram);
                self.finish_virtio_write(dma);
                Ok(())
            }
            VIRTIO_9P_BASE..=VIRTIO_9P_END => {
                let dma = self
                    .virtio_9p
                    .write8(addr - VIRTIO_9P_BASE, val, &mut self.ram);
                self.finish_virtio_write(dma);
                Ok(())
            }
            VIRTIO_NET_BASE..=VIRTIO_NET_END => {
                let dma = self
                    .virtio_net
                    .write8(addr - VIRTIO_NET_BASE, val, &mut self.ram);
                self.finish_virtio_write(dma);
                Ok(())
            }
            _ => Err(Trap::StoreAccessFault(addr)),
        }
    }

    /// Writes a little-endian 16-bit value to RAM or MMIO.
    pub fn write16(&mut self, addr: u32, val: u16) -> Result<(), Trap> {
        if self.strict_align && (addr & 0x1 != 0) {
            return Err(Trap::StoreAddressMisaligned(addr));
        }
        if let Some(off) = self.ram_offset(addr, 2) {
            self.ram[off..off + 2].copy_from_slice(&val.to_le_bytes());
            self.invalidate_icache_addr(addr, 2);
            self.invalidate_competing_reservations(addr);
            return Ok(());
        }
        if addr & 0x1 != 0 {
            return Err(Trap::StoreAddressMisaligned(addr));
        }
        if let Some(off) = self.clint_offset(addr) {
            self.clint.write8(off, val as u8);
            self.clint.write8(off + 1, (val >> 8) as u8);
            return Ok(());
        }
        if let Some(off) = self.syscon_offset(addr) {
            self.handle_syscon(off, val as u32);
            return Ok(());
        }
        match addr {
            RTC_BASE..=RTC_END => {
                self.rtc.write16(addr - RTC_BASE, val);
                self.sync_irqs(false);
                Ok(())
            }
            PLIC_BASE..=PLIC_END => {
                self.plic.write16(addr - PLIC_BASE, val);
                self.sync_irqs(false);
                Ok(())
            }
            UART_BASE..=UART_END => {
                self.uart.write8(addr - UART_BASE, val as u8);
                self.sync_irqs(false);
                Ok(())
            }
            VIRTIO_BASE..=VIRTIO_END => {
                let dma = self.virtio.write16(addr - VIRTIO_BASE, val, &mut self.ram);
                self.finish_virtio_write(dma);
                Ok(())
            }
            VIRTIO_RNG_BASE..=VIRTIO_RNG_END => {
                let dma = self
                    .virtio_rng
                    .write16(addr - VIRTIO_RNG_BASE, val, &mut self.ram);
                self.finish_virtio_write(dma);
                Ok(())
            }
            VIRTIO_9P_BASE..=VIRTIO_9P_END => {
                let dma = self
                    .virtio_9p
                    .write16(addr - VIRTIO_9P_BASE, val, &mut self.ram);
                self.finish_virtio_write(dma);
                Ok(())
            }
            VIRTIO_NET_BASE..=VIRTIO_NET_END => {
                let dma = self
                    .virtio_net
                    .write16(addr - VIRTIO_NET_BASE, val, &mut self.ram);
                self.finish_virtio_write(dma);
                Ok(())
            }
            _ => Err(Trap::StoreAccessFault(addr)),
        }
    }

    /// Writes a little-endian 32-bit value to RAM or MMIO.
    #[inline(always)]
    pub fn write32(&mut self, addr: u32, val: u32) -> Result<(), Trap> {
        if self.strict_align && (addr & 0x3 != 0) {
            return Err(Trap::StoreAddressMisaligned(addr));
        }
        if let Some(off) = self.ram_offset(addr, 4) {
            self.ram[off..off + 4].copy_from_slice(&val.to_le_bytes());
            self.invalidate_icache_addr(addr, 4);
            self.invalidate_competing_reservations(addr);
            if self.tohost_addr == Some(addr) && val != 0 {
                self.tohost_value = Some(val);
            }
            return Ok(());
        }
        if addr & 0x3 != 0 {
            return Err(Trap::StoreAddressMisaligned(addr));
        }
        if let Some(off) = self.clint_offset(addr) {
            self.clint.write32(off, val);
            return Ok(());
        }
        if let Some(off) = self.syscon_offset(addr) {
            self.handle_syscon(off, val);
            return Ok(());
        }
        match addr {
            RTC_BASE..=RTC_END => {
                self.rtc.write32(addr - RTC_BASE, val);
                self.sync_irqs(false);
                Ok(())
            }
            PLIC_BASE..=PLIC_END => {
                self.plic.write32(addr - PLIC_BASE, val);
                self.sync_irqs(false);
                Ok(())
            }
            UART_BASE..=UART_END => {
                self.uart.write8(addr - UART_BASE, val as u8);
                self.sync_irqs(false);
                Ok(())
            }
            VIRTIO_BASE..=VIRTIO_END => {
                let dma = self.virtio.write32(addr - VIRTIO_BASE, val, &mut self.ram);
                self.finish_virtio_write(dma);
                Ok(())
            }
            VIRTIO_RNG_BASE..=VIRTIO_RNG_END => {
                let dma = self
                    .virtio_rng
                    .write32(addr - VIRTIO_RNG_BASE, val, &mut self.ram);
                self.finish_virtio_write(dma);
                Ok(())
            }
            VIRTIO_9P_BASE..=VIRTIO_9P_END => {
                let dma = self
                    .virtio_9p
                    .write32(addr - VIRTIO_9P_BASE, val, &mut self.ram);
                self.finish_virtio_write(dma);
                Ok(())
            }
            VIRTIO_NET_BASE..=VIRTIO_NET_END => {
                let dma = self
                    .virtio_net
                    .write32(addr - VIRTIO_NET_BASE, val, &mut self.ram);
                self.finish_virtio_write(dma);
                Ok(())
            }
            _ => Err(Trap::StoreAccessFault(addr)),
        }
    }

    #[inline]
    fn finish_virtio_write(&mut self, dma_wrote_ram: bool) {
        if dma_wrote_ram {
            self.invalidate_icache_all();
            self.dma_touched = true;
            self.smp_reservations = [None; MAX_HARTS];
            self.smp_res_mask = 0;
        }
        self.sync_irqs(false);
    }

    fn handle_syscon(&mut self, offset: u32, val: u32) {
        if offset == 0 {
            let code = val & 0xFFFF;
            match code {
                SYSCON_POWEROFF | SIFIVE_TEST_FAIL => {
                    self.syscon_action = Some(SysconAction::PowerOff);
                }
                SYSCON_REBOOT => self.syscon_action = Some(SysconAction::Reboot),
                _ => {}
            }
        }
    }
}
