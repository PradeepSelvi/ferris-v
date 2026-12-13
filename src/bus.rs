//! Physical memory bus routing RAM, PLIC, 8250 UART, VirtIO-blk, CLINT, SYSCON/SiFive-test, and `tohost`.

use crate::block::{DecodedBlock, BLOCK_CACHE_SIZE};
use crate::clint::{Clint, MAX_HARTS};
use crate::cpu::DecodedOp;
use crate::elf::ElfSymbol;
use crate::gpu::{DisplayState, VirtioGpu, VirtioInput};
use crate::jit::JitCache;
use crate::plic::Plic;
use crate::replay::ReplayTape;
use crate::rtc::GoldfishRtc;
use crate::trap::{Trap, Trap64};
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

pub const VIRTIO_GPU_BASE: u32 = 0x1000_5000;
pub const VIRTIO_GPU_END: u32 = 0x1000_5FFF;

pub const VIRTIO_INPUT_BASE: u32 = 0x1000_6000;
pub const VIRTIO_INPUT_END: u32 = 0x1000_6FFF;

pub const SIMPLEFB_BASE: u32 = 0x5000_0000;
pub const SIMPLEFB_END: u32 = 0x50FF_FFFF;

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
    pub virtio_gpu: VirtioGpu,
    pub virtio_input: VirtioInput,
    pub display: DisplayState,
    pub machine: MachineKind,
    pub syscon_action: Option<SysconAction>,
    pub tohost_addr: Option<u32>,
    pub tohost_value: Option<u32>,
    pub tohost_addr64: Option<u64>,
    pub tohost_value64: Option<u64>,
    pub strict_align: bool,
    pub dma_touched: bool,
    pub active_hart: usize,
    pub smp_reservations: [Option<u32>; MAX_HARTS],
    pub smp_res_mask: u8,
    pub smp_reservations64: [Option<u64>; MAX_HARTS],
    pub smp_res64_mask: u8,
    pub icache_tags: Vec<u32>,
    pub decode_cache: Vec<CachedInst>,
    pub block_cache: Vec<DecodedBlock>,
    pub jit_cache: JitCache,
    pub block_page_gen: Vec<u32>,
    pub code_page_bitmap: Vec<u64>,
    pub block_global_gen: u32,
    pub dirty_tracking: bool,
    pub dirty_bitmap: Vec<u64>,
    pub recorder: ReplayTape,
    pub symbols: Vec<ElfSymbol>,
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
            virtio_gpu: VirtioGpu::empty(),
            virtio_input: VirtioInput::empty(),
            display: DisplayState::default(),
            machine: MachineKind::Mini,
            syscon_action: None,
            tohost_addr: None,
            tohost_value: None,
            tohost_addr64: None,
            tohost_value64: None,
            strict_align: false,
            dma_touched: false,
            active_hart: 0,
            smp_reservations: [None; MAX_HARTS],
            smp_res_mask: 0,
            smp_reservations64: [None; MAX_HARTS],
            smp_res64_mask: 0,
            icache_tags: vec![u32::MAX; ICACHE_SIZE],
            decode_cache: vec![
                CachedInst {
                    ir: 0,
                    len: 4,
                    op: DecodedOp::Illegal,
                };
                ICACHE_SIZE
            ],
            block_cache: vec![DecodedBlock::empty(); BLOCK_CACHE_SIZE],
            jit_cache: JitCache::new(BLOCK_CACHE_SIZE),
            block_page_gen: vec![0u32; ram_size.div_ceil(4096)],
            code_page_bitmap: vec![0u64; ram_size.div_ceil(4096).div_ceil(64)],
            block_global_gen: 1,
            dirty_tracking: false,
            dirty_bitmap: vec![0u64; ram_size.div_ceil(4096).div_ceil(64)],
            recorder: ReplayTape::off(),
            symbols: Vec::new(),
        }
    }

    /// Enables `SimpleFB`, `VirtIO-GPU`, and `VirtIO-Input` with the given resolution.
    pub fn enable_gpu(&mut self, width: u32, height: u32) {
        self.display.enable(width, height);
        self.virtio_gpu = VirtioGpu::attached();
        self.virtio_input = VirtioInput::attached();
        if self.dirty_tracking {
            self.virtio_gpu.mmio.record_dirty = true;
            self.virtio_input.mmio.record_dirty = true;
        }
    }

    /// Resizes guest RAM and keeps per-page metadata bitmaps/generations consistent.
    pub fn resize_ram_metadata(&mut self, ram_len: usize) {
        self.ram.resize(ram_len, 0);
        self.block_page_gen.resize(ram_len.div_ceil(4096), 0);
        self.code_page_bitmap
            .resize(ram_len.div_ceil(4096).div_ceil(64), 0);
        self.dirty_bitmap
            .resize(ram_len.div_ceil(4096).div_ceil(64), 0);
    }

    /// Enables page-granular dirty-page tracking for microsecond CoW snapshots and time-travel.
    pub fn enable_dirty_tracking(&mut self) {
        let needed = self.ram.len().div_ceil(4096).div_ceil(64);
        if self.dirty_bitmap.len() != needed {
            self.dirty_bitmap.resize(needed, 0);
        } else {
            self.dirty_bitmap.fill(0);
        }
        self.dirty_tracking = true;
        self.virtio.mmio.record_dirty = true;
        self.virtio_rng.mmio.record_dirty = true;
        self.virtio_9p.mmio.record_dirty = true;
        self.virtio_net.mmio.record_dirty = true;
        self.virtio_gpu.mmio.record_dirty = true;
        self.virtio_input.mmio.record_dirty = true;
    }

    #[inline(always)]
    pub fn mark_dirty_off(&mut self, off: usize, size: usize) {
        if !self.dirty_tracking || size == 0 {
            return;
        }
        let first = off >> 12;
        let last = (off + size - 1) >> 12;
        if let Some(slot) = self.dirty_bitmap.get_mut(first >> 6) {
            let mask = 1u64 << (first & 63);
            if (*slot & mask) == 0 {
                *slot |= mask;
            }
        }
        if last != first {
            for p in (first + 1)..=last {
                if let Some(slot) = self.dirty_bitmap.get_mut(p >> 6) {
                    let mask = 1u64 << (p & 63);
                    if (*slot & mask) == 0 {
                        *slot |= mask;
                    }
                }
            }
        }
    }

    #[inline(always)]
    pub fn mark_dirty_pa(&mut self, pa: u32, size: usize) {
        if !self.dirty_tracking || size == 0 {
            return;
        }
        if let Some(off) = pa.checked_sub(RAM_BASE).map(|v| v as usize) {
            if off < self.ram.len() {
                let bounded = size.min(self.ram.len() - off);
                self.mark_dirty_off(off, bounded);
            }
        }
    }

    fn finish_dma_buffers(&mut self) {
        #[cfg(feature = "jit")]
        {
            let d0 = std::mem::take(&mut self.virtio.mmio.dirty_dma);
            let d1 = std::mem::take(&mut self.virtio_rng.mmio.dirty_dma);
            let d2 = std::mem::take(&mut self.virtio_9p.mmio.dirty_dma);
            let d3 = std::mem::take(&mut self.virtio_net.mmio.dirty_dma);
            let d4 = std::mem::take(&mut self.virtio_gpu.mmio.dirty_dma);
            let d5 = std::mem::take(&mut self.virtio_input.mmio.dirty_dma);
            let mark_dirty = self.dirty_tracking;
            for (pa, len) in d0
                .into_iter()
                .chain(d1)
                .chain(d2)
                .chain(d3)
                .chain(d4)
                .chain(d5)
            {
                if mark_dirty {
                    self.mark_dirty_pa(pa, len);
                }
                self.invalidate_icache_addr_u64(pa as u64, len);
            }
        }
        #[cfg(not(feature = "jit"))]
        {
            self.invalidate_icache_all();
            self.drain_virtio_dirty();
        }
    }

    #[cfg(not(feature = "jit"))]
    fn drain_virtio_dirty(&mut self) {
        if !self.dirty_tracking {
            return;
        }
        let d0 = std::mem::take(&mut self.virtio.mmio.dirty_dma);
        let d1 = std::mem::take(&mut self.virtio_rng.mmio.dirty_dma);
        let d2 = std::mem::take(&mut self.virtio_9p.mmio.dirty_dma);
        let d3 = std::mem::take(&mut self.virtio_net.mmio.dirty_dma);
        let d4 = std::mem::take(&mut self.virtio_gpu.mmio.dirty_dma);
        let d5 = std::mem::take(&mut self.virtio_input.mmio.dirty_dma);
        for (pa, len) in d0
            .into_iter()
            .chain(d1)
            .chain(d2)
            .chain(d3)
            .chain(d4)
            .chain(d5)
        {
            self.mark_dirty_pa(pa, len);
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

    #[inline(always)]
    fn poll_uart_rx(&mut self) {
        if !self.uart.has_rx_buffered() {
            let uart = &mut self.uart;
            if let Some(b) = self.recorder.on_uart_poll(|| uart.try_recv_live()) {
                self.uart.push_rx_byte(b);
            }
        }
    }

    /// Waits for UART/timer idle without consuming RX bytes outside `ReplayTape`.
    pub fn wait_uart_rx_timeout(&mut self, timeout: std::time::Duration) {
        self.uart.wait_rx_idle_only(timeout);
        self.poll_uart_rx();
    }

    #[inline]
    fn uart_read8_recorded(&mut self, offset: u32) -> u8 {
        if self.uart.needs_rx_poll(offset) {
            self.poll_uart_rx();
        }
        self.uart.read8_no_poll(offset)
    }

    #[inline]
    fn rtc_host_ns_if_needed(&mut self, offset: u32) -> u64 {
        if self.rtc.offset_needs_host_ns(offset) {
            self.recorder.on_rtc_host_ns(GoldfishRtc::host_ns)
        } else {
            0
        }
    }

    #[inline]
    fn write_virtio_rng(&mut self, size: u8, offset: u32, val: u32) -> bool {
        let rec = &mut self.recorder;
        let rng = &mut self.virtio_rng;
        let ram = &mut self.ram;
        let fill = |dst: &mut [u8], prng: &mut u64, det: bool| {
            let bytes = rec.on_virtio_rng(dst.len(), |buf| {
                crate::virtio_rng::fill_entropy(buf, prng, det);
            });
            dst.copy_from_slice(&bytes);
        };
        match size {
            1 => rng.write8_with(offset, val as u8, ram, fill),
            2 => rng.write16_with(offset, val as u16, ram, fill),
            _ => rng.write32_with(offset, val, ram, fill),
        }
    }

    /// Synchronizes external device interrupt lines into the PLIC.
    #[inline]
    pub fn sync_irqs(&mut self, poll_uart: bool) {
        if poll_uart {
            self.poll_uart_rx();
            if self
                .virtio_net
                .poll_with_tape(&mut self.ram, &mut self.recorder)
            {
                self.dma_touched = true;
                self.smp_reservations = [None; MAX_HARTS];
                self.smp_res_mask = 0;
                self.smp_reservations64 = [None; MAX_HARTS];
                self.smp_res64_mask = 0;
                self.finish_dma_buffers();
            }
            if self.virtio_input.service(&mut self.ram) {
                self.dma_touched = true;
                self.smp_reservations = [None; MAX_HARTS];
                self.smp_res_mask = 0;
                self.smp_reservations64 = [None; MAX_HARTS];
                self.smp_res64_mask = 0;
                self.finish_dma_buffers();
            }
        }
        self.plic.set_source(1, self.virtio.irq_pending());
        self.plic.set_source(2, self.virtio_rng.irq_pending());
        self.plic.set_source(3, self.virtio_9p.irq_pending());
        self.plic.set_source(4, self.virtio_net.irq_pending());
        self.plic.set_source(5, self.virtio_gpu.irq_pending());
        self.plic.set_source(6, self.virtio_input.irq_pending());
        self.plic.set_source(10, self.uart.irq_pending());
        if self.rtc.alarm_armed {
            let ns = self.recorder.on_rtc_host_ns(GoldfishRtc::host_ns);
            self.plic.set_source(11, self.rtc.irq_pending_at(ns));
        } else {
            self.plic
                .set_source(11, self.rtc.irq_enabled && self.rtc.irq_status);
        }
    }

    /// Invalidates all decoded instruction and basic-block cache entries.
    #[inline]
    pub fn invalidate_icache_all(&mut self) {
        self.icache_tags.fill(u32::MAX);
        self.code_page_bitmap.fill(0);
        self.block_global_gen = self.block_global_gen.wrapping_add(1);
        if self.block_global_gen == 0 {
            self.block_global_gen = 1;
            for b in &mut self.block_cache {
                b.tag_pa = u32::MAX;
            }
            self.jit_cache.clear();
        }
    }

    /// Marks the 4 KiB physical RAM page containing `pa` as holding cached instructions.
    #[inline(always)]
    pub fn mark_code_page(&mut self, pa: u32) {
        self.mark_code_page_u64(pa as u64);
    }

    /// Marks the 4 KiB physical RAM page containing 64-bit `pa` as holding cached instructions.
    #[inline(always)]
    pub fn mark_code_page_u64(&mut self, pa: u64) {
        if let Some(off) = pa.checked_sub(RAM_BASE as u64) {
            let page = (off >> 12) as usize;
            if let Some(slot) = self.code_page_bitmap.get_mut(page >> 6) {
                *slot |= 1u64 << (page & 63);
            }
        }
    }

    #[inline(always)]
    pub fn is_code_page(&self, page: usize) -> bool {
        self.code_page_bitmap
            .get(page >> 6)
            .is_some_and(|word| (word & (1u64 << (page & 63))) != 0)
    }

    /// Selectively invalidates all cached decoded/JIT blocks belonging to physical page `page_idx`
    /// if that page was ever executed as code (no-op for pure data/stack/fuzz-input pages).
    #[inline]
    pub fn invalidate_code_page(&mut self, page_idx: usize) {
        if !self.is_code_page(page_idx) {
            return;
        }
        if let Some(g) = self.block_page_gen.get_mut(page_idx) {
            *g = g.wrapping_add(1);
        }
        let page_pa = RAM_BASE.wrapping_add((page_idx as u32) << 12);
        let base_slot = (page_pa >> 1) as usize;
        for half in 0..2048usize {
            let slot = (base_slot + half) & ICACHE_MASK;
            if (self.icache_tags[slot] & !0xFFF) == page_pa {
                self.icache_tags[slot] = u32::MAX;
            }
        }
        if page_idx > 0 {
            let prev_edge = ((page_pa - 2) >> 1) as usize & ICACHE_MASK;
            self.icache_tags[prev_edge] = u32::MAX;
        }
    }

    /// Invalidates decoded instruction cache slot(s) overlapping `[addr, addr + size)`
    /// as well as a preceding halfword slot for 32-bit instructions aligned at `addr - 2`,
    /// and bumps the 4 KiB page generation counter for `block_cache` coherence.
    #[inline(always)]
    fn invalidate_icache_addr(&mut self, addr: u32, size: u32) {
        self.invalidate_icache_addr_u64(addr as u64, size as usize);
    }

    #[inline(always)]
    fn invalidate_icache_addr_u64(&mut self, addr: u64, size: usize) {
        let Some(off_u64) = addr.checked_sub(RAM_BASE as u64) else {
            return;
        };
        if off_u64 >= self.ram.len() as u64 || size == 0 {
            return;
        }
        let off = off_u64 as usize;
        let bounded = size.min(self.ram.len() - off);
        let first = off >> 12;
        let last = (off + bounded - 1) >> 12;
        let prev = if (off & 0xFFF) < 2 && first > 0 {
            first - 1
        } else {
            first
        };
        let mut any_code = self.is_code_page(prev);
        if !any_code {
            for p in first..=last {
                if self.is_code_page(p) {
                    any_code = true;
                    break;
                }
            }
        }
        if !any_code {
            return;
        }
        self.invalidate_code_addr_slow_u64(addr, bounded, prev, last);
    }

    #[cold]
    #[inline(never)]
    fn invalidate_code_addr_slow_u64(
        &mut self,
        addr: u64,
        bounded: usize,
        prev: usize,
        last: usize,
    ) {
        if bounded >= ICACHE_SIZE * 2 {
            self.icache_tags.fill(u32::MAX);
        } else {
            let start_hw = addr.wrapping_sub(2) >> 1;
            let end_hw = (addr + (bounded as u64) - 1) >> 1;
            let mut hw = start_hw;
            while hw <= end_hw {
                self.icache_tags[(hw as usize) & ICACHE_MASK] = u32::MAX;
                hw += 1;
            }
        }
        for p in prev..=last {
            if let Some(g) = self.block_page_gen.get_mut(p) {
                *g = g.wrapping_add(1);
            }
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
        self.mark_dirty_off(start, data.len());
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
            RTC_BASE..=RTC_END => {
                let off = addr - RTC_BASE;
                let ns = self.rtc_host_ns_if_needed(off);
                Ok(self.rtc.read8_at(off, ns))
            }
            PLIC_BASE..=PLIC_END => Ok(self.plic.read8(addr - PLIC_BASE)),
            UART_BASE..=UART_END => {
                let val = self.uart_read8_recorded(addr - UART_BASE);
                self.sync_irqs(false);
                Ok(val)
            }
            VIRTIO_BASE..=VIRTIO_END => Ok(self.virtio.read8(addr - VIRTIO_BASE)),
            VIRTIO_RNG_BASE..=VIRTIO_RNG_END => Ok(self.virtio_rng.read8(addr - VIRTIO_RNG_BASE)),
            VIRTIO_9P_BASE..=VIRTIO_9P_END => Ok(self.virtio_9p.read8(addr - VIRTIO_9P_BASE)),
            VIRTIO_NET_BASE..=VIRTIO_NET_END => Ok(self.virtio_net.read8(addr - VIRTIO_NET_BASE)),
            VIRTIO_GPU_BASE..=VIRTIO_GPU_END => Ok(self.virtio_gpu.read8(addr - VIRTIO_GPU_BASE)),
            VIRTIO_INPUT_BASE..=VIRTIO_INPUT_END => {
                Ok(self.virtio_input.read8(addr - VIRTIO_INPUT_BASE))
            }
            SIMPLEFB_BASE..=SIMPLEFB_END if self.display.enabled => {
                Ok(self.display.simplefb_read8(addr - SIMPLEFB_BASE))
            }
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
            RTC_BASE..=RTC_END => {
                let off = addr - RTC_BASE;
                let ns = self.rtc_host_ns_if_needed(off);
                Ok(self.rtc.read16_at(off, ns))
            }
            PLIC_BASE..=PLIC_END => Ok(self.plic.read16(addr - PLIC_BASE)),
            UART_BASE..=UART_END => {
                let val = self.uart_read8_recorded(addr - UART_BASE) as u16;
                self.sync_irqs(false);
                Ok(val)
            }
            VIRTIO_BASE..=VIRTIO_END => Ok(self.virtio.read16(addr - VIRTIO_BASE)),
            VIRTIO_RNG_BASE..=VIRTIO_RNG_END => Ok(self.virtio_rng.read16(addr - VIRTIO_RNG_BASE)),
            VIRTIO_9P_BASE..=VIRTIO_9P_END => Ok(self.virtio_9p.read16(addr - VIRTIO_9P_BASE)),
            VIRTIO_NET_BASE..=VIRTIO_NET_END => Ok(self.virtio_net.read16(addr - VIRTIO_NET_BASE)),
            VIRTIO_GPU_BASE..=VIRTIO_GPU_END => Ok(self.virtio_gpu.read16(addr - VIRTIO_GPU_BASE)),
            VIRTIO_INPUT_BASE..=VIRTIO_INPUT_END => {
                Ok(self.virtio_input.read16(addr - VIRTIO_INPUT_BASE))
            }
            SIMPLEFB_BASE..=SIMPLEFB_END if self.display.enabled => {
                Ok(self.display.simplefb_read16(addr - SIMPLEFB_BASE))
            }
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
        self.read32_mmio(addr)
    }

    #[cold]
    #[inline(never)]
    fn read32_mmio(&mut self, addr: u32) -> Result<u32, Trap> {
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
            RTC_BASE..=RTC_END => {
                let off = addr - RTC_BASE;
                let ns = self.rtc_host_ns_if_needed(off);
                Ok(self.rtc.read32_at(off, ns))
            }
            PLIC_BASE..=PLIC_END => {
                let val = self.plic.read32(addr - PLIC_BASE);
                self.sync_irqs(false);
                Ok(val)
            }
            UART_BASE..=UART_END => {
                let val = self.uart_read8_recorded(addr - UART_BASE) as u32;
                self.sync_irqs(false);
                Ok(val)
            }
            VIRTIO_BASE..=VIRTIO_END => Ok(self.virtio.read32(addr - VIRTIO_BASE)),
            VIRTIO_RNG_BASE..=VIRTIO_RNG_END => Ok(self.virtio_rng.read32(addr - VIRTIO_RNG_BASE)),
            VIRTIO_9P_BASE..=VIRTIO_9P_END => Ok(self.virtio_9p.read32(addr - VIRTIO_9P_BASE)),
            VIRTIO_NET_BASE..=VIRTIO_NET_END => Ok(self.virtio_net.read32(addr - VIRTIO_NET_BASE)),
            VIRTIO_GPU_BASE..=VIRTIO_GPU_END => Ok(self.virtio_gpu.read32(addr - VIRTIO_GPU_BASE)),
            VIRTIO_INPUT_BASE..=VIRTIO_INPUT_END => {
                Ok(self.virtio_input.read32(addr - VIRTIO_INPUT_BASE))
            }
            SIMPLEFB_BASE..=SIMPLEFB_END if self.display.enabled => {
                Ok(self.display.simplefb_read32(addr - SIMPLEFB_BASE))
            }
            _ => Err(Trap::LoadAccessFault(addr)),
        }
    }

    /// Writes an 8-bit value to RAM or MMIO.
    pub fn write8(&mut self, addr: u32, val: u8) -> Result<(), Trap> {
        if let Some(off) = self.ram_offset(addr, 1) {
            self.ram[off] = val;
            self.mark_dirty_off(off, 1);
            self.invalidate_icache_addr(addr, 1);
            self.invalidate_competing_reservations(addr);
            self.invalidate_competing_reservations64(addr as u64);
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
                let off = addr - RTC_BASE;
                let ns = self.rtc_host_ns_if_needed(off);
                self.rtc.write8_at(off, val, ns);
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
                let dma = self.write_virtio_rng(1, addr - VIRTIO_RNG_BASE, val as u32);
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
                let dma = self.virtio_net.write8_with_tape(
                    addr - VIRTIO_NET_BASE,
                    val,
                    &mut self.ram,
                    &mut self.recorder,
                );
                self.finish_virtio_write(dma);
                Ok(())
            }
            VIRTIO_GPU_BASE..=VIRTIO_GPU_END => {
                let dma = self.virtio_gpu.write8(
                    addr - VIRTIO_GPU_BASE,
                    val,
                    &mut self.ram,
                    &mut self.display,
                );
                self.finish_virtio_write(dma);
                Ok(())
            }
            VIRTIO_INPUT_BASE..=VIRTIO_INPUT_END => {
                let dma = self
                    .virtio_input
                    .write8(addr - VIRTIO_INPUT_BASE, val, &mut self.ram);
                self.finish_virtio_write(dma);
                Ok(())
            }
            SIMPLEFB_BASE..=SIMPLEFB_END if self.display.enabled => {
                self.display.simplefb_write8(addr - SIMPLEFB_BASE, val);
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
            self.mark_dirty_off(off, 2);
            self.invalidate_icache_addr(addr, 2);
            self.invalidate_competing_reservations(addr);
            self.invalidate_competing_reservations64(addr as u64);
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
                let off = addr - RTC_BASE;
                let ns = self.rtc_host_ns_if_needed(off);
                self.rtc.write16_at(off, val, ns);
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
                let dma = self.write_virtio_rng(2, addr - VIRTIO_RNG_BASE, val as u32);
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
                let dma = self.virtio_net.write16_with_tape(
                    addr - VIRTIO_NET_BASE,
                    val,
                    &mut self.ram,
                    &mut self.recorder,
                );
                self.finish_virtio_write(dma);
                Ok(())
            }
            VIRTIO_GPU_BASE..=VIRTIO_GPU_END => {
                let dma = self.virtio_gpu.write16(
                    addr - VIRTIO_GPU_BASE,
                    val,
                    &mut self.ram,
                    &mut self.display,
                );
                self.finish_virtio_write(dma);
                Ok(())
            }
            VIRTIO_INPUT_BASE..=VIRTIO_INPUT_END => {
                let dma = self
                    .virtio_input
                    .write16(addr - VIRTIO_INPUT_BASE, val, &mut self.ram);
                self.finish_virtio_write(dma);
                Ok(())
            }
            SIMPLEFB_BASE..=SIMPLEFB_END if self.display.enabled => {
                self.display.simplefb_write16(addr - SIMPLEFB_BASE, val);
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
            self.mark_dirty_off(off, 4);
            self.invalidate_icache_addr(addr, 4);
            self.invalidate_competing_reservations(addr);
            self.invalidate_competing_reservations64(addr as u64);
            if self.tohost_addr == Some(addr) && val != 0 {
                self.tohost_value = Some(val);
            }
            return Ok(());
        }
        self.write32_mmio(addr, val)
    }

    #[cold]
    #[inline(never)]
    fn write32_mmio(&mut self, addr: u32, val: u32) -> Result<(), Trap> {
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
                let off = addr - RTC_BASE;
                let ns = if off == 0x00 {
                    self.recorder.on_rtc_host_ns(GoldfishRtc::host_ns)
                } else {
                    0
                };
                self.rtc.write32_at(off, val, ns);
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
                let dma = self.write_virtio_rng(4, addr - VIRTIO_RNG_BASE, val);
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
                let dma = self.virtio_net.write32_with_tape(
                    addr - VIRTIO_NET_BASE,
                    val,
                    &mut self.ram,
                    &mut self.recorder,
                );
                self.finish_virtio_write(dma);
                Ok(())
            }
            VIRTIO_GPU_BASE..=VIRTIO_GPU_END => {
                let dma = self.virtio_gpu.write32(
                    addr - VIRTIO_GPU_BASE,
                    val,
                    &mut self.ram,
                    &mut self.display,
                );
                self.finish_virtio_write(dma);
                Ok(())
            }
            VIRTIO_INPUT_BASE..=VIRTIO_INPUT_END => {
                let dma = self
                    .virtio_input
                    .write32(addr - VIRTIO_INPUT_BASE, val, &mut self.ram);
                self.finish_virtio_write(dma);
                Ok(())
            }
            SIMPLEFB_BASE..=SIMPLEFB_END if self.display.enabled => {
                self.display.simplefb_write32(addr - SIMPLEFB_BASE, val);
                Ok(())
            }
            _ => Err(Trap::StoreAccessFault(addr)),
        }
    }

    #[inline]
    fn finish_virtio_write(&mut self, dma_wrote_ram: bool) {
        if dma_wrote_ram {
            self.finish_dma_buffers();
            self.dma_touched = true;
            self.smp_reservations = [None; MAX_HARTS];
            self.smp_res_mask = 0;
            self.smp_reservations64 = [None; MAX_HARTS];
            self.smp_res64_mask = 0;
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

    #[inline(always)]
    pub fn ram_offset_u64(&self, addr: u64, size: usize) -> Option<usize> {
        let base = RAM_BASE as u64;
        if addr < base {
            return None;
        }
        let off = (addr - base) as usize;
        if (addr - base) > (self.ram.len() as u64) {
            return None;
        }
        let end = off.checked_add(size)?;
        if end <= self.ram.len() {
            Some(off)
        } else {
            None
        }
    }

    pub fn load_bytes_u64(&mut self, addr: u64, data: &[u8]) -> Result<(), String> {
        let start = addr
            .checked_sub(RAM_BASE as u64)
            .ok_or_else(|| format!("load address {addr:#018x} is below RAM_BASE"))?;
        let end = start
            .checked_add(data.len() as u64)
            .ok_or_else(|| "load size overflow".to_string())?;
        if end > self.ram.len() as u64 {
            return Err(format!(
                "image ({} bytes at {addr:#018x}) exceeds RAM size ({} bytes)",
                data.len(),
                self.ram.len()
            ));
        }
        let start = start as usize;
        self.ram[start..start + data.len()].copy_from_slice(data);
        self.mark_dirty_off(start, data.len());
        self.invalidate_icache_all();
        Ok(())
    }

    #[inline(always)]
    pub fn set_hart_reservation64(&mut self, hart_id: usize, pa: u64) {
        if hart_id < MAX_HARTS {
            self.smp_reservations64[hart_id] = Some(pa);
            self.smp_res64_mask |= 1u8 << hart_id;
        }
    }

    #[inline(always)]
    pub fn clear_hart_reservation64(&mut self, hart_id: usize) {
        if hart_id < MAX_HARTS {
            self.smp_reservations64[hart_id] = None;
            self.smp_res64_mask &= !(1u8 << hart_id);
        }
    }

    #[inline(always)]
    pub fn invalidate_competing_reservations64(&mut self, addr: u64) {
        if self.smp_res64_mask == 0 {
            return;
        }
        let gran = addr & !7;
        let active = self.active_hart;
        for h in 0..MAX_HARTS {
            if h != active {
                if let Some(res) = self.smp_reservations64[h] {
                    if (res & !7) == gran {
                        self.smp_reservations64[h] = None;
                        self.smp_res64_mask &= !(1u8 << h);
                    }
                }
            }
        }
    }

    #[inline(always)]
    pub fn fetch16_u64(&self, addr: u64) -> Result<u16, Trap64> {
        if (addr & 1) != 0 {
            return Err(Trap64::InstructionAddressMisaligned(addr));
        }
        if let Some(off) = self.ram_offset_u64(addr, 2) {
            return Ok(u16::from_le_bytes(
                self.ram[off..off + 2].try_into().unwrap(),
            ));
        }
        Err(Trap64::InstructionAccessFault(addr))
    }

    #[inline(always)]
    pub fn fetch32_u64(&self, addr: u64) -> Result<u32, Trap64> {
        if (addr & 3) != 0 {
            return Err(Trap64::InstructionAddressMisaligned(addr));
        }
        if let Some(off) = self.ram_offset_u64(addr, 4) {
            return Ok(u32::from_le_bytes(
                self.ram[off..off + 4].try_into().unwrap(),
            ));
        }
        Err(Trap64::InstructionAccessFault(addr))
    }

    #[inline(always)]
    pub fn read8_u64(&mut self, addr: u64) -> Result<u8, Trap64> {
        if let Some(off) = self.ram_offset_u64(addr, 1) {
            return Ok(self.ram[off]);
        }
        if addr > u32::MAX as u64 {
            return Err(Trap64::LoadAccessFault(addr));
        }
        self.read8(addr as u32)
            .map_err(|t| Trap64::from_trap(t, addr))
    }

    #[inline(always)]
    pub fn read16_u64(&mut self, addr: u64) -> Result<u16, Trap64> {
        if self.strict_align && (addr & 1) != 0 {
            return Err(Trap64::LoadAddressMisaligned(addr));
        }
        if let Some(off) = self.ram_offset_u64(addr, 2) {
            return Ok(u16::from_le_bytes(
                self.ram[off..off + 2].try_into().unwrap(),
            ));
        }
        if addr > u32::MAX as u64 {
            return Err(Trap64::LoadAccessFault(addr));
        }
        self.read16(addr as u32)
            .map_err(|t| Trap64::from_trap(t, addr))
    }

    #[inline(always)]
    pub fn read32_u64(&mut self, addr: u64) -> Result<u32, Trap64> {
        if self.strict_align && (addr & 3) != 0 {
            return Err(Trap64::LoadAddressMisaligned(addr));
        }
        if let Some(off) = self.ram_offset_u64(addr, 4) {
            return Ok(u32::from_le_bytes(
                self.ram[off..off + 4].try_into().unwrap(),
            ));
        }
        if addr > u32::MAX as u64 {
            return Err(Trap64::LoadAccessFault(addr));
        }
        self.read32(addr as u32)
            .map_err(|t| Trap64::from_trap(t, addr))
    }

    #[inline(always)]
    pub fn read64(&mut self, addr: u64) -> Result<u64, Trap64> {
        if self.strict_align && (addr & 7) != 0 {
            return Err(Trap64::LoadAddressMisaligned(addr));
        }
        if let Some(off) = self.ram_offset_u64(addr, 8) {
            return Ok(u64::from_le_bytes(
                self.ram[off..off + 8].try_into().unwrap(),
            ));
        }
        if addr > u32::MAX as u64 || (addr & 7) != 0 {
            return Err(if (addr & 7) != 0 {
                Trap64::LoadAddressMisaligned(addr)
            } else {
                Trap64::LoadAccessFault(addr)
            });
        }
        let a32 = addr as u32;
        if self.display.enabled && (SIMPLEFB_BASE..=SIMPLEFB_END).contains(&a32) {
            return Ok(self.display.simplefb_read64(a32 - SIMPLEFB_BASE));
        }
        let lo = self.read32(a32).map_err(|t| Trap64::from_trap(t, addr))? as u64;
        let hi = self
            .read32(a32.wrapping_add(4))
            .map_err(|t| Trap64::from_trap(t, addr))? as u64;
        Ok(lo | (hi << 32))
    }

    #[inline(always)]
    pub fn write8_u64(&mut self, addr: u64, val: u8) -> Result<(), Trap64> {
        if let Some(off) = self.ram_offset_u64(addr, 1) {
            self.ram[off] = val;
            self.mark_dirty_off(off, 1);
            self.invalidate_icache_addr_u64(addr, 1);
            if addr <= u32::MAX as u64 {
                self.invalidate_competing_reservations(addr as u32);
            }
            self.invalidate_competing_reservations64(addr);
            return Ok(());
        }
        if addr > u32::MAX as u64 {
            return Err(Trap64::StoreAccessFault(addr));
        }
        self.write8(addr as u32, val)
            .map_err(|t| Trap64::from_trap(t, addr))
    }

    #[inline(always)]
    pub fn write16_u64(&mut self, addr: u64, val: u16) -> Result<(), Trap64> {
        if self.strict_align && (addr & 1) != 0 {
            return Err(Trap64::StoreAddressMisaligned(addr));
        }
        if let Some(off) = self.ram_offset_u64(addr, 2) {
            self.ram[off..off + 2].copy_from_slice(&val.to_le_bytes());
            self.mark_dirty_off(off, 2);
            self.invalidate_icache_addr_u64(addr, 2);
            if addr <= u32::MAX as u64 {
                self.invalidate_competing_reservations(addr as u32);
            }
            self.invalidate_competing_reservations64(addr);
            return Ok(());
        }
        if addr > u32::MAX as u64 {
            return Err(Trap64::StoreAccessFault(addr));
        }
        self.write16(addr as u32, val)
            .map_err(|t| Trap64::from_trap(t, addr))
    }

    #[inline(always)]
    pub fn write32_u64(&mut self, addr: u64, val: u32) -> Result<(), Trap64> {
        if self.strict_align && (addr & 3) != 0 {
            return Err(Trap64::StoreAddressMisaligned(addr));
        }
        if let Some(off) = self.ram_offset_u64(addr, 4) {
            self.ram[off..off + 4].copy_from_slice(&val.to_le_bytes());
            self.mark_dirty_off(off, 4);
            self.invalidate_icache_addr_u64(addr, 4);
            if addr <= u32::MAX as u64 {
                self.invalidate_competing_reservations(addr as u32);
                if self.tohost_addr == Some(addr as u32) && val != 0 {
                    self.tohost_value = Some(val);
                }
            }
            self.invalidate_competing_reservations64(addr);
            if self.tohost_addr64 == Some(addr) && val != 0 {
                self.tohost_value64 = Some(val as u64);
            }
            return Ok(());
        }
        if addr > u32::MAX as u64 {
            return Err(Trap64::StoreAccessFault(addr));
        }
        self.write32(addr as u32, val)
            .map_err(|t| Trap64::from_trap(t, addr))
    }

    #[inline(always)]
    pub fn write64(&mut self, addr: u64, val: u64) -> Result<(), Trap64> {
        if self.strict_align && (addr & 7) != 0 {
            return Err(Trap64::StoreAddressMisaligned(addr));
        }
        if let Some(off) = self.ram_offset_u64(addr, 8) {
            self.ram[off..off + 8].copy_from_slice(&val.to_le_bytes());
            self.mark_dirty_off(off, 8);
            self.invalidate_icache_addr_u64(addr, 8);
            if addr <= u32::MAX as u64 {
                self.invalidate_competing_reservations(addr as u32);
                self.invalidate_competing_reservations((addr as u32).wrapping_add(4));
            }
            self.invalidate_competing_reservations64(addr);
            if self.tohost_addr64 == Some(addr) && val != 0 {
                self.tohost_value64 = Some(val);
            }
            return Ok(());
        }
        if addr > u32::MAX as u64 || (addr & 7) != 0 {
            return Err(if (addr & 7) != 0 {
                Trap64::StoreAddressMisaligned(addr)
            } else {
                Trap64::StoreAccessFault(addr)
            });
        }
        let a32 = addr as u32;
        if self.display.enabled && (SIMPLEFB_BASE..=SIMPLEFB_END).contains(&a32) {
            self.display.simplefb_write64(a32 - SIMPLEFB_BASE, val);
            return Ok(());
        }
        self.write32(a32, val as u32)
            .map_err(|t| Trap64::from_trap(t, addr))?;
        self.write32(a32.wrapping_add(4), (val >> 32) as u32)
            .map_err(|t| Trap64::from_trap(t, addr))
    }
}
