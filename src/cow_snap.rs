//! Microsecond Copy-on-Write / dirty-page in-memory VM snapshots (`CowSnapshot` & `CowTimeline`).
//!
//! Avoids copying full guest RAM on reset or reverse-debugging rollback by tracking 4 KiB
//! modified pages in `Bus::dirty_bitmap` and restoring only dirty pages.

use std::collections::VecDeque;
use std::sync::Arc;

use crate::bus::{Bus, MachineKind, RAM_BASE};
use crate::clint::{Clint, MAX_HARTS};
use crate::cpu::{Cpu, Hart, Machine};
use crate::cpu64::{Hart64, Machine64};
use crate::csr::CsrFile;
use crate::csr64::{Csr64File, MISA_BIT_C, MISA_BIT_D, MISA_BIT_F};
use crate::plic::Plic;
use crate::rtc::GoldfishRtc;
use crate::virtq::{VirtioMmio, VirtioMmioMulti};

pub const PAGE_SIZE: usize = 4096;

/// Captured architectural state of a single hart.
#[derive(Clone)]
pub struct HartSnap {
    pub regs: [u32; 32],
    pub fprs: [u64; 32],
    pub pc: u32,
    pub priv_mode: u8,
    pub instret: u64,
    pub csr: CsrFile,
    pub reservation: Option<u32>,
    pub wfi: bool,
    pub halted: bool,
    pub enable_c: bool,
    pub enable_f: bool,
    pub enable_d: bool,
    pub enable_b: bool,
    pub enable_zicond: bool,
    pub poll_tick: u8,
}

impl HartSnap {
    /// Captures all architectural state from `hart`.
    pub fn capture(hart: &Hart) -> Self {
        Self {
            regs: hart.regs,
            fprs: hart.fprs,
            pc: hart.pc,
            priv_mode: hart.priv_mode,
            instret: hart.instret,
            csr: hart.csr.clone(),
            reservation: hart.reservation,
            wfi: hart.wfi,
            halted: hart.halted,
            enable_c: hart.enable_c,
            enable_f: hart.enable_f,
            enable_d: hart.enable_d,
            enable_b: hart.enable_b,
            enable_zicond: hart.enable_zicond,
            poll_tick: hart.poll_tick_raw(),
        }
    }

    /// Restores captured architectural state back into `hart` and flushes its TLB.
    pub fn restore(&self, hart: &mut Hart) {
        hart.regs = self.regs;
        hart.fprs = self.fprs;
        hart.pc = self.pc;
        hart.priv_mode = self.priv_mode;
        hart.instret = self.instret;
        hart.csr = self.csr.clone();
        hart.reservation = self.reservation;
        hart.wfi = self.wfi;
        hart.halted = self.halted;
        hart.set_enable_c(self.enable_c);
        hart.set_enable_f(self.enable_f);
        hart.set_enable_d(self.enable_d);
        hart.set_enable_b(self.enable_b);
        hart.set_enable_zicond(self.enable_zicond);
        hart.set_poll_tick_raw(self.poll_tick);
        hart.mmu.flush_all();
        hart.mmu.last_ad_write_pa = 0;
    }
}

/// Captured state of bus-attached peripherals and reservations.
#[derive(Clone)]
pub struct DeviceSnap {
    pub clint: Clint,
    pub plic: Plic,
    pub rtc: GoldfishRtc,
    pub uart_raw: (u8, bool, u8, u8, u8, u8, u8, Option<u8>),
    pub virtio_blk: VirtioMmio,
    pub virtio_rng: VirtioMmio,
    pub virtio_9p: VirtioMmio,
    pub virtio_net: VirtioMmioMulti<2>,
    pub virtio_gpu: VirtioMmioMulti<2>,
    pub virtio_input: VirtioMmioMulti<2>,
    pub smp_reservations: [Option<u32>; MAX_HARTS],
    pub smp_res_mask: u8,
    pub smp_reservations64: [Option<u64>; MAX_HARTS],
    pub smp_res64_mask: u8,
    pub tohost_addr: Option<u32>,
    pub tohost_addr64: Option<u64>,
    pub tohost_value: Option<u32>,
    pub tohost_value64: Option<u64>,
    pub machine: MachineKind,
    pub strict_align: bool,
}

impl DeviceSnap {
    /// Captures device MMIO state from `bus`.
    pub fn capture(bus: &Bus) -> Self {
        let mut virtio_blk = bus.virtio.mmio.clone();
        let mut virtio_rng = bus.virtio_rng.mmio.clone();
        let mut virtio_9p = bus.virtio_9p.mmio.clone();
        let mut virtio_net = bus.virtio_net.mmio.clone();
        let mut virtio_gpu = bus.virtio_gpu.mmio.clone();
        let mut virtio_input = bus.virtio_input.mmio.clone();
        virtio_blk.dirty_dma.clear();
        virtio_rng.dirty_dma.clear();
        virtio_9p.dirty_dma.clear();
        virtio_net.dirty_dma.clear();
        virtio_gpu.dirty_dma.clear();
        virtio_input.dirty_dma.clear();
        Self {
            clint: bus.clint.clone(),
            plic: bus.plic.clone(),
            rtc: bus.rtc.clone(),
            uart_raw: bus.uart.snapshot_raw(),
            virtio_blk,
            virtio_rng,
            virtio_9p,
            virtio_net,
            virtio_gpu,
            virtio_input,
            smp_reservations: bus.smp_reservations,
            smp_res_mask: bus.smp_res_mask,
            smp_reservations64: bus.smp_reservations64,
            smp_res64_mask: bus.smp_res64_mask,
            tohost_addr: bus.tohost_addr,
            tohost_addr64: bus.tohost_addr64,
            tohost_value: bus.tohost_value,
            tohost_value64: bus.tohost_value64,
            machine: bus.machine,
            strict_align: bus.strict_align,
        }
    }

    /// Restores device MMIO state back into `bus`, preserving dirty tracking mode.
    pub fn restore(&self, bus: &mut Bus) {
        bus.clint = self.clint.clone();
        bus.plic = self.plic.clone();
        bus.rtc = self.rtc.clone();
        let (ier, thre, lcr, mcr, scr, dll, dlm, rx) = self.uart_raw;
        bus.uart.restore_raw(ier, thre, lcr, mcr, scr, dll, dlm, rx);

        let track = bus.dirty_tracking;
        bus.virtio.mmio = self.virtio_blk.clone();
        bus.virtio.mmio.record_dirty = track;
        bus.virtio.mmio.dirty_dma.clear();

        bus.virtio_rng.mmio = self.virtio_rng.clone();
        bus.virtio_rng.mmio.record_dirty = track;
        bus.virtio_rng.mmio.dirty_dma.clear();

        bus.virtio_9p.mmio = self.virtio_9p.clone();
        bus.virtio_9p.mmio.record_dirty = track;
        bus.virtio_9p.mmio.dirty_dma.clear();

        bus.virtio_net.mmio = self.virtio_net.clone();
        bus.virtio_net.mmio.record_dirty = track;
        bus.virtio_net.mmio.dirty_dma.clear();

        bus.virtio_gpu.mmio = self.virtio_gpu.clone();
        bus.virtio_gpu.mmio.record_dirty = track;
        bus.virtio_gpu.mmio.dirty_dma.clear();

        bus.virtio_input.mmio = self.virtio_input.clone();
        bus.virtio_input.mmio.record_dirty = track;
        bus.virtio_input.mmio.dirty_dma.clear();

        bus.smp_reservations = self.smp_reservations;
        bus.smp_res_mask = self.smp_res_mask;
        bus.smp_reservations64 = self.smp_reservations64;
        bus.smp_res64_mask = self.smp_res64_mask;
        bus.tohost_addr = self.tohost_addr;
        bus.tohost_addr64 = self.tohost_addr64;
        bus.syscon_action = None;
        bus.tohost_value = self.tohost_value;
        bus.tohost_value64 = self.tohost_value64;
        bus.machine = self.machine;
        bus.strict_align = self.strict_align;
    }
}

fn restore_dirty_pages(base_ram: &[u8], bus: &mut Bus) -> usize {
    let ram_len = bus.ram.len().min(base_ram.len());
    let mut restored_pages = 0usize;
    for word_idx in 0..bus.dirty_bitmap.len() {
        let mut w = bus.dirty_bitmap[word_idx];
        if w == 0 {
            continue;
        }
        bus.dirty_bitmap[word_idx] = 0;
        while w != 0 {
            let bit = w.trailing_zeros() as usize;
            w &= w - 1;
            let page_idx = (word_idx << 6) | bit;
            let start = page_idx << 12;
            if start < ram_len {
                let end = (start + PAGE_SIZE).min(ram_len);
                bus.ram[start..end].copy_from_slice(&base_ram[start..end]);
                bus.invalidate_code_page(page_idx);
                restored_pages += 1;
            }
        }
    }
    bus.enable_dirty_tracking();
    restored_pages
}

/// High-frequency Copy-on-Write baseline snapshot for microsecond VM resets.
///
/// Captures full RAM once and enables 4 KiB dirty-page tracking on `Bus`.
/// Subsequent calls to `restore*` only overwrite pages dirtied since capture or previous reset.
#[derive(Clone)]
pub struct CowSnapshot {
    base_ram: Arc<[u8]>,
    harts: Vec<HartSnap>,
    devices: DeviceSnap,
}

impl CowSnapshot {
    /// Captures a baseline snapshot from a single-hart `Cpu` and enables dirty-page tracking.
    pub fn capture(cpu: &mut Cpu) -> Self {
        Self::capture_harts(std::slice::from_ref(&cpu.hart), &mut cpu.bus)
    }

    /// Captures a baseline snapshot from an SMP `Machine` and enables dirty-page tracking.
    pub fn capture_machine(machine: &mut Machine) -> Self {
        Self::capture_harts(&machine.harts, &mut machine.bus)
    }

    /// Captures a baseline snapshot from `harts` + `bus` and enables dirty-page tracking.
    pub fn capture_harts(harts: &[Hart], bus: &mut Bus) -> Self {
        bus.enable_dirty_tracking();
        Self {
            base_ram: Arc::from(bus.ram.as_slice()),
            harts: harts.iter().map(HartSnap::capture).collect(),
            devices: DeviceSnap::capture(bus),
        }
    }

    /// Creates a worker-local snapshot sharing this snapshot's immutable `Arc<[u8]>` baseline RAM.
    pub fn capture_with_shared_base(&self, harts: &[Hart], bus: &mut Bus) -> Self {
        bus.enable_dirty_tracking();
        Self {
            base_ram: Arc::clone(&self.base_ram),
            harts: harts.iter().map(HartSnap::capture).collect(),
            devices: DeviceSnap::capture(bus),
        }
    }

    /// Returns the number of 4 KiB pages currently marked dirty on `bus`.
    pub fn dirty_page_count(bus: &Bus) -> usize {
        bus.dirty_bitmap
            .iter()
            .map(|w| w.count_ones() as usize)
            .sum()
    }

    /// Restores `cpu` back to this baseline snapshot in O(dirty pages) time.
    /// Returns the number of 4 KiB RAM pages restored.
    pub fn restore(&self, cpu: &mut Cpu) -> usize {
        self.restore_harts(std::slice::from_mut(&mut cpu.hart), &mut cpu.bus)
    }

    /// Restores `machine` back to this baseline snapshot in O(dirty pages) time.
    /// Returns the number of 4 KiB RAM pages restored.
    pub fn restore_machine(&self, machine: &mut Machine) -> usize {
        self.restore_harts(&mut machine.harts, &mut machine.bus)
    }

    /// Restores `harts` and `bus` back to this baseline snapshot in O(dirty pages) time.
    /// Returns the number of 4 KiB RAM pages restored.
    pub fn restore_harts(&self, harts: &mut [Hart], bus: &mut Bus) -> usize {
        for (snap, hart) in self.harts.iter().zip(harts.iter_mut()) {
            snap.restore(hart);
        }
        self.devices.restore(bus);
        restore_dirty_pages(&self.base_ram, bus)
    }

    /// Marks the entire `[addr, addr + len)` range as dirty if manually copied into RAM outside `Bus`.
    pub fn mark_external_dirty(bus: &mut Bus, addr: u32, len: usize) {
        if addr >= RAM_BASE {
            bus.mark_dirty_pa(addr, len);
        }
    }
}

/// Captured architectural state of a single RV64 hart.
#[derive(Clone)]
pub struct HartSnap64 {
    pub regs: [u64; 32],
    pub fprs: [u64; 32],
    pub pc: u64,
    pub priv_mode: u8,
    pub csr: Csr64File,
    pub reservation: Option<(u64, bool)>,
    pub wfi: bool,
    pub halted: bool,
    pub enable_b: bool,
    pub enable_zicond: bool,
    pub poll_tick: u8,
}

impl HartSnap64 {
    /// Captures all architectural state from `hart`.
    pub fn capture(hart: &Hart64) -> Self {
        Self {
            regs: hart.regs,
            fprs: hart.fprs,
            pc: hart.pc,
            priv_mode: hart.priv_mode,
            csr: hart.csr.clone(),
            reservation: hart.reservation,
            wfi: hart.wfi,
            halted: hart.halted,
            enable_b: hart.enable_b,
            enable_zicond: hart.enable_zicond,
            poll_tick: hart.poll_tick_raw(),
        }
    }

    /// Restores captured architectural state back into `hart` and flushes its TLB.
    pub fn restore(&self, hart: &mut Hart64) {
        hart.regs = self.regs;
        hart.fprs = self.fprs;
        hart.pc = self.pc;
        hart.priv_mode = self.priv_mode;
        hart.csr = self.csr.clone();
        hart.reservation = self.reservation;
        hart.wfi = self.wfi;
        hart.halted = self.halted;
        hart.set_enable_c((self.csr.misa & MISA_BIT_C) != 0);
        hart.set_enable_f((self.csr.misa & MISA_BIT_F) != 0);
        hart.set_enable_d((self.csr.misa & MISA_BIT_D) != 0);
        hart.set_enable_b(self.enable_b);
        hart.set_enable_zicond(self.enable_zicond);
        hart.set_poll_tick_raw(self.poll_tick);
        hart.mmu.flush_all();
        hart.mmu.last_ad_write_pa = 0;
    }
}

/// High-frequency Copy-on-Write baseline snapshot for microsecond RV64 VM resets.
#[derive(Clone)]
pub struct CowSnapshot64 {
    base_ram: Arc<[u8]>,
    harts: Vec<HartSnap64>,
    devices: DeviceSnap,
}

impl CowSnapshot64 {
    /// Captures a baseline snapshot from an RV64 `Machine64` and enables dirty-page tracking.
    pub fn capture_machine(machine: &mut Machine64) -> Self {
        Self::capture_harts(&machine.harts, &mut machine.bus)
    }

    /// Captures a baseline snapshot from RV64 `harts` + `bus` and enables dirty-page tracking.
    pub fn capture_harts(harts: &[Hart64], bus: &mut Bus) -> Self {
        bus.enable_dirty_tracking();
        Self {
            base_ram: Arc::from(bus.ram.as_slice()),
            harts: harts.iter().map(HartSnap64::capture).collect(),
            devices: DeviceSnap::capture(bus),
        }
    }

    /// Creates a worker-local RV64 snapshot sharing this snapshot's immutable `Arc<[u8]>` baseline RAM.
    pub fn capture_with_shared_base(&self, harts: &[Hart64], bus: &mut Bus) -> Self {
        bus.enable_dirty_tracking();
        Self {
            base_ram: Arc::clone(&self.base_ram),
            harts: harts.iter().map(HartSnap64::capture).collect(),
            devices: DeviceSnap::capture(bus),
        }
    }

    /// Returns the number of 4 KiB pages currently marked dirty on `bus`.
    pub fn dirty_page_count(bus: &Bus) -> usize {
        CowSnapshot::dirty_page_count(bus)
    }

    /// Restores `machine` back to this baseline snapshot in O(dirty pages) time.
    pub fn restore_machine(&self, machine: &mut Machine64) -> usize {
        self.restore_harts(&mut machine.harts, &mut machine.bus)
    }

    /// Restores RV64 `harts` and `bus` back to this baseline snapshot in O(dirty pages) time.
    pub fn restore_harts(&self, harts: &mut [Hart64], bus: &mut Bus) -> usize {
        for (snap, hart) in self.harts.iter().zip(harts.iter_mut()) {
            snap.restore(hart);
        }
        self.devices.restore(bus);
        restore_dirty_pages(&self.base_ram, bus)
    }

    /// Marks the entire `[addr, addr + len)` range as dirty if manually copied into RAM outside `Bus`.
    pub fn mark_external_dirty(bus: &mut Bus, addr: u64, len: usize) {
        if let Some(off) = addr.checked_sub(RAM_BASE as u64) {
            if off <= u32::MAX as u64 {
                bus.mark_dirty_pa(addr as u32, len);
            }
        }
    }
}

fn collect_dirty_undo_pages(
    shadow_ram: &mut Vec<u8>,
    bus: &mut Bus,
) -> Vec<(usize, Box<[u8; PAGE_SIZE]>)> {
    if shadow_ram.len() != bus.ram.len() {
        shadow_ram.resize(bus.ram.len(), 0);
    }
    let ram_len = bus.ram.len();
    let mut undo_pages = Vec::new();
    for (word_idx, word) in bus.dirty_bitmap.iter_mut().enumerate() {
        let mut w = *word;
        if w == 0 {
            continue;
        }
        *word = 0;
        while w != 0 {
            let bit = w.trailing_zeros() as usize;
            w &= w - 1;
            let page_idx = (word_idx << 6) | bit;
            let start = page_idx << 12;
            if start >= ram_len {
                continue;
            }
            let end = (start + PAGE_SIZE).min(ram_len);
            let mut prev = Box::new([0u8; PAGE_SIZE]);
            prev[..(end - start)].copy_from_slice(&shadow_ram[start..end]);
            shadow_ram[start..end].copy_from_slice(&bus.ram[start..end]);
            undo_pages.push((page_idx, prev));
        }
    }
    undo_pages
}

fn discard_dirty_from_shadow(shadow_ram: &[u8], bus: &mut Bus) {
    let ram_len = bus.ram.len().min(shadow_ram.len());
    for word_idx in 0..bus.dirty_bitmap.len() {
        let mut w = bus.dirty_bitmap[word_idx];
        if w == 0 {
            continue;
        }
        bus.dirty_bitmap[word_idx] = 0;
        while w != 0 {
            let bit = w.trailing_zeros() as usize;
            w &= w - 1;
            let page_idx = (word_idx << 6) | bit;
            let start = page_idx << 12;
            if start < ram_len {
                let end = (start + PAGE_SIZE).min(ram_len);
                bus.ram[start..end].copy_from_slice(&shadow_ram[start..end]);
                bus.invalidate_code_page(page_idx);
            }
        }
    }
}

fn apply_undo_pages(
    shadow_ram: &mut [u8],
    bus: &mut Bus,
    undo_pages: &[(usize, Box<[u8; PAGE_SIZE]>)],
) {
    let ram_len = bus.ram.len().min(shadow_ram.len());
    for (page_idx, old_page) in undo_pages {
        let start = page_idx << 12;
        if start < ram_len {
            let end = (start + PAGE_SIZE).min(ram_len);
            let slice = &old_page[..(end - start)];
            shadow_ram[start..end].copy_from_slice(slice);
            bus.ram[start..end].copy_from_slice(slice);
            bus.invalidate_code_page(*page_idx);
        }
    }
}

/// Incremental CoW checkpoint storing only the pre-modification 4 KiB pages for fast undo.
#[derive(Clone)]
pub struct CowDeltaCheckpoint {
    pub instret: u64,
    pub harts: Vec<HartSnap>,
    pub devices: DeviceSnap,
    /// Pages dirtied during the interval ending at this checkpoint, holding the
    /// *previous* page bytes before those writes occurred so rollback can undo them in O(pages).
    pub undo_pages: Vec<(usize, Box<[u8; PAGE_SIZE]>)>,
}

/// Rolling in-memory delta timeline backed by one `shadow_ram` mirror + incremental undo deltas.
///
/// Capturing a checkpoint copies ONLY pages dirtied since the previous checkpoint, and rewinding
/// to any checkpoint in the ring applies the reverse undo deltas in microseconds.
pub struct CowTimeline {
    shadow_ram: Vec<u8>,
    checkpoints: VecDeque<CowDeltaCheckpoint>,
    max_checkpoints: usize,
}

impl CowTimeline {
    /// Initializes a timeline from the starting VM state (`checkpoints[0]`), enabling dirty tracking.
    pub fn new(harts: &[Hart], bus: &mut Bus, max_checkpoints: usize) -> Self {
        let mut checkpoints = VecDeque::new();
        checkpoints.push_back(CowDeltaCheckpoint {
            instret: harts.first().map_or(0, |h| h.instret),
            harts: harts.iter().map(HartSnap::capture).collect(),
            devices: DeviceSnap::capture(bus),
            undo_pages: Vec::new(),
        });
        let shadow_ram = bus.ram.clone();
        bus.enable_dirty_tracking();
        Self {
            shadow_ram,
            checkpoints,
            max_checkpoints: max_checkpoints.max(2),
        }
    }

    /// Returns the number of checkpoints currently retained.
    pub fn len(&self) -> usize {
        self.checkpoints.len()
    }

    /// Returns `true` if no checkpoints exist.
    pub fn is_empty(&self) -> bool {
        self.checkpoints.is_empty()
    }

    /// Returns the instret of the earliest retained checkpoint.
    pub fn oldest_instret(&self) -> Option<u64> {
        self.checkpoints.front().map(|c| c.instret)
    }

    /// Returns the latest checkpoint without modifying state.
    pub fn latest(&self) -> Option<&CowDeltaCheckpoint> {
        self.checkpoints.back()
    }

    /// Returns all retained checkpoint instrets in chronological order.
    pub fn instrets(&self) -> Vec<u64> {
        self.checkpoints.iter().map(|c| c.instret).collect()
    }

    /// Captures a new incremental checkpoint at the current VM state.
    /// Returns the number of dirty 4 KiB pages recorded in this delta.
    pub fn capture(&mut self, harts: &[Hart], bus: &mut Bus) -> usize {
        let undo_pages = collect_dirty_undo_pages(&mut self.shadow_ram, bus);
        let recorded = undo_pages.len();
        let instret = harts.first().map_or(0, |h| h.instret);
        self.checkpoints.push_back(CowDeltaCheckpoint {
            instret,
            harts: harts.iter().map(HartSnap::capture).collect(),
            devices: DeviceSnap::capture(bus),
            undo_pages,
        });
        while self.checkpoints.len() > self.max_checkpoints {
            self.checkpoints.pop_front();
        }
        recorded
    }

    /// Rewinds `harts` and `bus` to the latest checkpoint at or before `target_instret`.
    /// Drops any checkpoints strictly after the restored checkpoint so forward re-execution
    /// stays consistent. Returns `Some(restored_instret)` or `None` if no checkpoint `<= target_instret`.
    pub fn rewind_to_at_or_before(
        &mut self,
        target_instret: u64,
        harts: &mut [Hart],
        bus: &mut Bus,
    ) -> Option<u64> {
        let keep_idx = self
            .checkpoints
            .iter()
            .rposition(|c| c.instret <= target_instret)?;

        discard_dirty_from_shadow(&self.shadow_ram, bus);

        while self.checkpoints.len() - 1 > keep_idx {
            if let Some(newer) = self.checkpoints.pop_back() {
                apply_undo_pages(&mut self.shadow_ram, bus, &newer.undo_pages);
            }
        }

        let ckpt = &self.checkpoints[keep_idx];
        for (snap, hart) in ckpt.harts.iter().zip(harts.iter_mut()) {
            snap.restore(hart);
        }
        ckpt.devices.restore(bus);
        bus.enable_dirty_tracking();
        Some(ckpt.instret)
    }
}

/// Incremental CoW checkpoint for RV64 harts storing pre-modification 4 KiB pages for fast undo.
#[derive(Clone)]
pub struct CowDeltaCheckpoint64 {
    pub instret: u64,
    pub harts: Vec<HartSnap64>,
    pub devices: DeviceSnap,
    pub undo_pages: Vec<(usize, Box<[u8; PAGE_SIZE]>)>,
}

/// Rolling in-memory delta timeline for RV64 `Hart64` instances.
pub struct CowTimeline64 {
    shadow_ram: Vec<u8>,
    checkpoints: VecDeque<CowDeltaCheckpoint64>,
    max_checkpoints: usize,
}

impl CowTimeline64 {
    /// Initializes an RV64 timeline from the current VM state and enables dirty tracking.
    pub fn new(harts: &[Hart64], bus: &mut Bus, max_checkpoints: usize) -> Self {
        let mut checkpoints = VecDeque::new();
        checkpoints.push_back(CowDeltaCheckpoint64 {
            instret: harts.first().map_or(0, |h| h.csr.minstret),
            harts: harts.iter().map(HartSnap64::capture).collect(),
            devices: DeviceSnap::capture(bus),
            undo_pages: Vec::new(),
        });
        let shadow_ram = bus.ram.clone();
        bus.enable_dirty_tracking();
        Self {
            shadow_ram,
            checkpoints,
            max_checkpoints: max_checkpoints.max(2),
        }
    }

    pub fn len(&self) -> usize {
        self.checkpoints.len()
    }

    pub fn is_empty(&self) -> bool {
        self.checkpoints.is_empty()
    }

    pub fn oldest_instret(&self) -> Option<u64> {
        self.checkpoints.front().map(|c| c.instret)
    }

    pub fn latest(&self) -> Option<&CowDeltaCheckpoint64> {
        self.checkpoints.back()
    }

    pub fn instrets(&self) -> Vec<u64> {
        self.checkpoints.iter().map(|c| c.instret).collect()
    }

    /// Captures a new incremental RV64 checkpoint, returning the dirty page count.
    pub fn capture(&mut self, harts: &[Hart64], bus: &mut Bus) -> usize {
        let undo_pages = collect_dirty_undo_pages(&mut self.shadow_ram, bus);
        let recorded = undo_pages.len();
        let instret = harts.first().map_or(0, |h| h.csr.minstret);
        self.checkpoints.push_back(CowDeltaCheckpoint64 {
            instret,
            harts: harts.iter().map(HartSnap64::capture).collect(),
            devices: DeviceSnap::capture(bus),
            undo_pages,
        });
        while self.checkpoints.len() > self.max_checkpoints {
            self.checkpoints.pop_front();
        }
        recorded
    }

    /// Rewinds RV64 `harts` and `bus` to the latest checkpoint at or before `target_instret`.
    pub fn rewind_to_at_or_before(
        &mut self,
        target_instret: u64,
        harts: &mut [Hart64],
        bus: &mut Bus,
    ) -> Option<u64> {
        let keep_idx = self
            .checkpoints
            .iter()
            .rposition(|c| c.instret <= target_instret)?;

        discard_dirty_from_shadow(&self.shadow_ram, bus);

        while self.checkpoints.len() - 1 > keep_idx {
            if let Some(newer) = self.checkpoints.pop_back() {
                apply_undo_pages(&mut self.shadow_ram, bus, &newer.undo_pages);
            }
        }

        let ckpt = &self.checkpoints[keep_idx];
        for (snap, hart) in ckpt.harts.iter().zip(harts.iter_mut()) {
            snap.restore(hart);
        }
        ckpt.devices.restore(bus);
        bus.enable_dirty_tracking();
        Some(ckpt.instret)
    }
}
