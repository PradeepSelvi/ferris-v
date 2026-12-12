//! Shared VirtIO-MMIO v2 transport state, descriptor-chain walker, and guest RAM helpers.

use crate::bus::RAM_BASE;

pub const VIRTIO_MAGIC: u32 = 0x7472_6976; // "virt"
pub const VIRTIO_VERSION: u32 = 2;
pub const VIRTIO_VENDOR_QEMU: u32 = 0x554D_4551; // "QEMU"
pub const VIRTIO_F_VERSION_1: u32 = 1; // bit 32 (feature word 1 bit 0)
pub const QUEUE_MAX: u32 = 128;

pub const VRING_DESC_F_NEXT: u16 = 1;
pub const VRING_DESC_F_WRITE: u16 = 2;
pub const VRING_DESC_F_INDIRECT: u16 = 4;

/// Collected descriptor segment `(guest_pa, len, device_writable)`.
pub type DescSeg = (u32, usize, bool);

/// Single-queue VirtIO-MMIO v2 transport state shared across block, RNG, and 9P devices.
#[derive(Debug, Clone)]
pub struct VirtioMmio {
    pub attached: bool,
    pub device_features_sel: u32,
    pub driver_features: [u32; 2],
    pub driver_features_sel: u32,
    pub queue_sel: u32,
    pub queue_num: u32,
    pub queue_ready: u32,
    pub queue_desc: u64,
    pub queue_avail: u64,
    pub queue_used: u64,
    pub last_avail_idx: u16,
    pub status: u32,
    pub interrupt_status: u32,
    pub record_dirty: bool,
    pub dirty_dma: Vec<(u32, usize)>,
}

impl VirtioMmio {
    pub fn new(attached: bool) -> Self {
        Self {
            attached,
            device_features_sel: 0,
            driver_features: [0; 2],
            driver_features_sel: 0,
            queue_sel: 0,
            queue_num: 0,
            queue_ready: 0,
            queue_desc: 0,
            queue_avail: 0,
            queue_used: 0,
            last_avail_idx: 0,
            status: 0,
            interrupt_status: 0,
            record_dirty: cfg!(feature = "jit"),
            dirty_dma: Vec::new(),
        }
    }

    pub fn reset(&mut self) {
        self.status = 0;
        self.interrupt_status = 0;
        self.queue_ready = 0;
        self.queue_num = 0;
        self.last_avail_idx = 0;
    }

    #[inline]
    pub fn irq_pending(&self) -> bool {
        self.attached && self.interrupt_status != 0
    }

    /// Reads standard VirtIO-MMIO v2 registers (`0x000..=0x0FC`).
    pub fn read_common(
        &self,
        device_id: u32,
        features_lo: u32,
        features_hi: u32,
        config_gen: u32,
        offset: u32,
    ) -> u32 {
        if !self.attached {
            return match offset {
                0x000 => VIRTIO_MAGIC,
                0x004 => VIRTIO_VERSION,
                0x00C => VIRTIO_VENDOR_QEMU,
                _ => 0,
            };
        }
        match offset {
            0x000 => VIRTIO_MAGIC,
            0x004 => VIRTIO_VERSION,
            0x008 => device_id,
            0x00C => VIRTIO_VENDOR_QEMU,
            0x010 => match self.device_features_sel {
                0 => features_lo,
                1 => features_hi,
                _ => 0,
            },
            0x034 => {
                if self.queue_sel == 0 {
                    QUEUE_MAX
                } else {
                    0
                }
            }
            0x044 => self.queue_ready,
            0x060 => self.interrupt_status,
            0x070 => self.status,
            0x0FC => config_gen,
            _ => 0,
        }
    }

    /// Writes standard VirtIO-MMIO v2 registers (`0x000..=0x0FC`).
    /// Returns `true` when queue 0 was kicked (`offset == 0x050`, `val == 0`) while ready.
    pub fn write_common(&mut self, offset: u32, val: u32) -> bool {
        if !self.attached {
            return false;
        }
        match offset {
            0x014 => self.device_features_sel = val,
            0x020 => {
                if self.driver_features_sel < 2 {
                    self.driver_features[self.driver_features_sel as usize] = val;
                }
            }
            0x024 => self.driver_features_sel = val,
            0x030 => self.queue_sel = val,
            0x038 => {
                if self.queue_sel == 0 {
                    self.queue_num = val.min(QUEUE_MAX);
                }
            }
            0x044 => {
                if self.queue_sel == 0 {
                    self.queue_ready = val & 1;
                }
            }
            0x050 => return val == 0 && self.queue_ready == 1,
            0x064 => self.interrupt_status &= !val,
            0x070 => {
                if val == 0 {
                    self.reset();
                } else {
                    self.status = val;
                }
            }
            0x080 => self.queue_desc = (self.queue_desc & 0xFFFF_FFFF_0000_0000) | (val as u64),
            0x084 => {
                self.queue_desc = (self.queue_desc & 0x0000_0000_FFFF_FFFF) | ((val as u64) << 32);
            }
            0x090 => self.queue_avail = (self.queue_avail & 0xFFFF_FFFF_0000_0000) | (val as u64),
            0x094 => {
                self.queue_avail =
                    (self.queue_avail & 0x0000_0000_FFFF_FFFF) | ((val as u64) << 32);
            }
            0x0A0 => self.queue_used = (self.queue_used & 0xFFFF_FFFF_0000_0000) | (val as u64),
            0x0A4 => {
                self.queue_used = (self.queue_used & 0x0000_0000_FFFF_FFFF) | ((val as u64) << 32);
            }
            _ => {}
        }
        false
    }

    /// Processes all newly available descriptor chains on queue 0 using `handler`.
    /// Sets `interrupt_status` bit 0 if at least one chain was completed and returns `true`
    /// when any chain was processed.
    pub fn process_avail<F>(&mut self, ram: &mut [u8], mut handler: F) -> bool
    where
        F: FnMut(&mut [u8], &[DescSeg]) -> u32,
    {
        let qsize = self.queue_num as u16;
        if qsize == 0 || !qsize.is_power_of_two() {
            return false;
        }
        let avail_base = self.queue_avail as u32;
        let used_base = self.queue_used as u32;
        let desc_base = self.queue_desc as u32;

        let Some(avail_idx) = read_u16(ram, avail_base.wrapping_add(2)) else {
            return false;
        };

        let mut processed = false;
        let mut budget = qsize as usize;
        while self.last_avail_idx != avail_idx && budget > 0 {
            budget -= 1;
            let ring_slot = (self.last_avail_idx % qsize) as u32;
            let Some(head) = read_u16(ram, avail_base.wrapping_add(4 + ring_slot * 2)) else {
                break;
            };
            let written = if let Some(segs) = collect_chain(ram, desc_base, qsize, head) {
                if self.record_dirty {
                    for &(pa, len, is_write) in &segs {
                        if is_write && len > 0 {
                            self.dirty_dma.push((pa, len));
                        }
                    }
                }
                handler(ram, &segs)
            } else {
                0
            };

            let used_idx = read_u16(ram, used_base.wrapping_add(2)).unwrap_or(0);
            let used_slot = (used_idx % qsize) as u32;
            let elem_addr = used_base.wrapping_add(4 + used_slot * 8);
            let _ = write_u32(ram, elem_addr, head as u32);
            let _ = write_u32(ram, elem_addr.wrapping_add(4), written);
            let _ = write_u16(ram, used_base.wrapping_add(2), used_idx.wrapping_add(1));
            if self.record_dirty {
                self.dirty_dma.push((elem_addr, 8));
                self.dirty_dma.push((used_base.wrapping_add(2), 2));
            }

            self.last_avail_idx = self.last_avail_idx.wrapping_add(1);
            processed = true;
        }

        if processed {
            self.interrupt_status |= 1;
        }
        processed
    }
}

/// Per-queue ring state for multi-queue VirtIO-MMIO v2 devices (e.g., `virtio-net`).
#[derive(Debug, Clone, Copy, Default)]
pub struct VirtioQueueState {
    pub queue_num: u32,
    pub queue_ready: u32,
    pub queue_desc: u64,
    pub queue_avail: u64,
    pub queue_used: u64,
    pub last_avail_idx: u16,
}

impl VirtioQueueState {
    pub fn reset(&mut self) {
        self.queue_num = 0;
        self.queue_ready = 0;
        self.last_avail_idx = 0;
    }

    #[inline]
    pub fn has_avail(&self, ram: &[u8]) -> bool {
        if self.queue_ready == 0 || self.queue_num == 0 {
            return false;
        }
        let avail_base = self.queue_avail as u32;
        read_u16(ram, avail_base.wrapping_add(2)).is_some_and(|idx| idx != self.last_avail_idx)
    }
}

/// Multi-queue VirtIO-MMIO v2 transport state (`N` queues, e.g. `N = 2` for net RX/TX).
#[derive(Debug, Clone)]
pub struct VirtioMmioMulti<const N: usize> {
    pub attached: bool,
    pub device_features_sel: u32,
    pub driver_features: [u32; 2],
    pub driver_features_sel: u32,
    pub queue_sel: u32,
    pub queues: [VirtioQueueState; N],
    pub status: u32,
    pub interrupt_status: u32,
    pub record_dirty: bool,
    pub dirty_dma: Vec<(u32, usize)>,
}

impl<const N: usize> VirtioMmioMulti<N> {
    pub fn new(attached: bool) -> Self {
        Self {
            attached,
            device_features_sel: 0,
            driver_features: [0; 2],
            driver_features_sel: 0,
            queue_sel: 0,
            queues: [VirtioQueueState::default(); N],
            status: 0,
            interrupt_status: 0,
            record_dirty: cfg!(feature = "jit"),
            dirty_dma: Vec::new(),
        }
    }

    pub fn reset(&mut self) {
        self.status = 0;
        self.interrupt_status = 0;
        for q in &mut self.queues {
            q.reset();
        }
    }

    #[inline]
    pub fn irq_pending(&self) -> bool {
        self.attached && self.interrupt_status != 0
    }

    /// Reads standard VirtIO-MMIO v2 registers (`0x000..=0x0FC`).
    pub fn read_common(
        &self,
        device_id: u32,
        features_lo: u32,
        features_hi: u32,
        config_gen: u32,
        offset: u32,
    ) -> u32 {
        if !self.attached {
            return match offset {
                0x000 => VIRTIO_MAGIC,
                0x004 => VIRTIO_VERSION,
                0x00C => VIRTIO_VENDOR_QEMU,
                _ => 0,
            };
        }
        let q_idx = self.queue_sel as usize;
        match offset {
            0x000 => VIRTIO_MAGIC,
            0x004 => VIRTIO_VERSION,
            0x008 => device_id,
            0x00C => VIRTIO_VENDOR_QEMU,
            0x010 => match self.device_features_sel {
                0 => features_lo,
                1 => features_hi,
                _ => 0,
            },
            0x034 => {
                if q_idx < N {
                    QUEUE_MAX
                } else {
                    0
                }
            }
            0x044 => self.queues.get(q_idx).map_or(0, |q| q.queue_ready),
            0x060 => self.interrupt_status,
            0x070 => self.status,
            0x0FC => config_gen,
            _ => 0,
        }
    }

    /// Writes standard VirtIO-MMIO v2 registers (`0x000..=0x0FC`).
    /// Returns `Some(queue_idx)` if queue `queue_idx` was notified (`offset == 0x050`) while ready.
    pub fn write_common(&mut self, offset: u32, val: u32) -> Option<usize> {
        if !self.attached {
            return None;
        }
        let q_idx = self.queue_sel as usize;
        match offset {
            0x014 => self.device_features_sel = val,
            0x020 => {
                if self.driver_features_sel < 2 {
                    self.driver_features[self.driver_features_sel as usize] = val;
                }
            }
            0x024 => self.driver_features_sel = val,
            0x030 => self.queue_sel = val,
            0x038 => {
                if let Some(q) = self.queues.get_mut(q_idx) {
                    q.queue_num = val.min(QUEUE_MAX);
                }
            }
            0x044 => {
                if let Some(q) = self.queues.get_mut(q_idx) {
                    q.queue_ready = val & 1;
                }
            }
            0x050 => {
                let kick = val as usize;
                if self.queues.get(kick).is_some_and(|q| q.queue_ready == 1) {
                    return Some(kick);
                }
            }
            0x064 => self.interrupt_status &= !val,
            0x070 => {
                if val == 0 {
                    self.reset();
                } else {
                    self.status = val;
                }
            }
            0x080 => {
                if let Some(q) = self.queues.get_mut(q_idx) {
                    q.queue_desc = (q.queue_desc & 0xFFFF_FFFF_0000_0000) | (val as u64);
                }
            }
            0x084 => {
                if let Some(q) = self.queues.get_mut(q_idx) {
                    q.queue_desc = (q.queue_desc & 0x0000_0000_FFFF_FFFF) | ((val as u64) << 32);
                }
            }
            0x090 => {
                if let Some(q) = self.queues.get_mut(q_idx) {
                    q.queue_avail = (q.queue_avail & 0xFFFF_FFFF_0000_0000) | (val as u64);
                }
            }
            0x094 => {
                if let Some(q) = self.queues.get_mut(q_idx) {
                    q.queue_avail = (q.queue_avail & 0x0000_0000_FFFF_FFFF) | ((val as u64) << 32);
                }
            }
            0x0A0 => {
                if let Some(q) = self.queues.get_mut(q_idx) {
                    q.queue_used = (q.queue_used & 0xFFFF_FFFF_0000_0000) | (val as u64);
                }
            }
            0x0A4 => {
                if let Some(q) = self.queues.get_mut(q_idx) {
                    q.queue_used = (q.queue_used & 0x0000_0000_FFFF_FFFF) | ((val as u64) << 32);
                }
            }
            _ => {}
        }
        None
    }

    /// Processes all newly available descriptor chains on queue `q_idx` using `handler`.
    pub fn process_avail<F>(&mut self, q_idx: usize, ram: &mut [u8], mut handler: F) -> bool
    where
        F: FnMut(&mut [u8], &[DescSeg]) -> u32,
    {
        let Some(q) = self.queues.get_mut(q_idx) else {
            return false;
        };
        let qsize = q.queue_num as u16;
        if q.queue_ready == 0 || qsize == 0 || !qsize.is_power_of_two() {
            return false;
        }
        let avail_base = q.queue_avail as u32;
        let used_base = q.queue_used as u32;
        let desc_base = q.queue_desc as u32;

        let Some(avail_idx) = read_u16(ram, avail_base.wrapping_add(2)) else {
            return false;
        };

        let mut processed = false;
        let mut budget = qsize as usize;
        while q.last_avail_idx != avail_idx && budget > 0 {
            budget -= 1;
            let ring_slot = (q.last_avail_idx % qsize) as u32;
            let Some(head) = read_u16(ram, avail_base.wrapping_add(4 + ring_slot * 2)) else {
                break;
            };
            let written = if let Some(segs) = collect_chain(ram, desc_base, qsize, head) {
                if self.record_dirty {
                    for &(pa, len, is_write) in &segs {
                        if is_write && len > 0 {
                            self.dirty_dma.push((pa, len));
                        }
                    }
                }
                handler(ram, &segs)
            } else {
                0
            };

            let used_idx = read_u16(ram, used_base.wrapping_add(2)).unwrap_or(0);
            let used_slot = (used_idx % qsize) as u32;
            let elem_addr = used_base.wrapping_add(4 + used_slot * 8);
            let _ = write_u32(ram, elem_addr, head as u32);
            let _ = write_u32(ram, elem_addr.wrapping_add(4), written);
            let _ = write_u16(ram, used_base.wrapping_add(2), used_idx.wrapping_add(1));
            if self.record_dirty {
                self.dirty_dma.push((elem_addr, 8));
                self.dirty_dma.push((used_base.wrapping_add(2), 2));
            }

            q.last_avail_idx = q.last_avail_idx.wrapping_add(1);
            processed = true;
        }

        if processed {
            self.interrupt_status |= 1;
        }
        processed
    }

    /// Consumes at most one available descriptor chain on `q_idx` and calls `handler`.
    /// If `handler` returns `Some(written)`, completes the used entry and sets interrupt bit 0.
    pub fn process_one<F>(&mut self, q_idx: usize, ram: &mut [u8], mut handler: F) -> bool
    where
        F: FnMut(&mut [u8], &[DescSeg]) -> Option<u32>,
    {
        let Some(q) = self.queues.get_mut(q_idx) else {
            return false;
        };
        let qsize = q.queue_num as u16;
        if q.queue_ready == 0 || qsize == 0 || !qsize.is_power_of_two() {
            return false;
        }
        let avail_base = q.queue_avail as u32;
        let used_base = q.queue_used as u32;
        let desc_base = q.queue_desc as u32;

        let Some(avail_idx) = read_u16(ram, avail_base.wrapping_add(2)) else {
            return false;
        };
        if q.last_avail_idx == avail_idx {
            return false;
        }

        let ring_slot = (q.last_avail_idx % qsize) as u32;
        let Some(head) = read_u16(ram, avail_base.wrapping_add(4 + ring_slot * 2)) else {
            return false;
        };
        let Some(segs) = collect_chain(ram, desc_base, qsize, head) else {
            let used_idx = read_u16(ram, used_base.wrapping_add(2)).unwrap_or(0);
            let used_slot = (used_idx % qsize) as u32;
            let elem_addr = used_base.wrapping_add(4 + used_slot * 8);
            let _ = write_u32(ram, elem_addr, head as u32);
            let _ = write_u32(ram, elem_addr.wrapping_add(4), 0);
            let _ = write_u16(ram, used_base.wrapping_add(2), used_idx.wrapping_add(1));
            q.last_avail_idx = q.last_avail_idx.wrapping_add(1);
            self.interrupt_status |= 1;
            return true;
        };
        let Some(written) = handler(ram, &segs) else {
            return false;
        };
        if self.record_dirty {
            for &(pa, len, is_write) in &segs {
                if is_write && len > 0 {
                    self.dirty_dma.push((pa, len));
                }
            }
        }

        let used_idx = read_u16(ram, used_base.wrapping_add(2)).unwrap_or(0);
        let used_slot = (used_idx % qsize) as u32;
        let elem_addr = used_base.wrapping_add(4 + used_slot * 8);
        let _ = write_u32(ram, elem_addr, head as u32);
        let _ = write_u32(ram, elem_addr.wrapping_add(4), written);
        let _ = write_u16(ram, used_base.wrapping_add(2), used_idx.wrapping_add(1));
        if self.record_dirty {
            self.dirty_dma.push((elem_addr, 8));
            self.dirty_dma.push((used_base.wrapping_add(2), 2));
        }

        q.last_avail_idx = q.last_avail_idx.wrapping_add(1);
        self.interrupt_status |= 1;
        true
    }
}

/// Collects every descriptor segment in `head` (following `NEXT` and `INDIRECT` tables).
pub fn collect_chain(ram: &[u8], desc_base: u32, qsize: u16, head: u16) -> Option<Vec<DescSeg>> {
    let (h_addr, h_len, h_flags, h_next) = read_desc(ram, desc_base, qsize, head)?;
    let (table_base, table_len, mut addr, mut len, mut flags, mut next) =
        if (h_flags & VRING_DESC_F_INDIRECT) != 0 {
            if (h_flags & VRING_DESC_F_NEXT) != 0 || (h_len % 16) != 0 {
                return None;
            }
            let count = (h_len / 16).min(QUEUE_MAX) as u16;
            if count == 0 {
                return None;
            }
            let sub = u32::try_from(h_addr).ok()?;
            let (a, l, f, n) = read_desc(ram, sub, count, 0)?;
            (sub, count, a, l, f, n)
        } else {
            (desc_base, qsize, h_addr, h_len, h_flags, h_next)
        };

    let mut segs = Vec::new();
    let mut guard = 0usize;
    loop {
        if (flags & VRING_DESC_F_INDIRECT) != 0 {
            return None;
        }
        let pa32 = u32::try_from(addr).ok()?;
        segs.push((pa32, len as usize, (flags & VRING_DESC_F_WRITE) != 0));
        if (flags & VRING_DESC_F_NEXT) == 0 {
            break;
        }
        guard += 1;
        if guard >= table_len as usize {
            return None;
        }
        (addr, len, flags, next) = read_desc(ram, table_base, table_len, next)?;
    }
    Some(segs)
}

pub fn read_desc(ram: &[u8], desc_base: u32, qsize: u16, idx: u16) -> Option<(u64, u32, u16, u16)> {
    if idx >= qsize {
        return None;
    }
    let pa = desc_base.wrapping_add((idx as u32) * 16);
    let addr = read_u64(ram, pa)?;
    let len = read_u32(ram, pa.wrapping_add(8))?;
    let flags = read_u16(ram, pa.wrapping_add(12))?;
    let next = read_u16(ram, pa.wrapping_add(14))?;
    Some((addr, len, flags, next))
}

pub fn ram_slice(ram: &[u8], pa: u32, len: usize) -> Option<usize> {
    let off = pa.checked_sub(RAM_BASE)? as usize;
    let end = off.checked_add(len)?;
    if end <= ram.len() {
        Some(off)
    } else {
        None
    }
}

pub fn read_slice(ram: &[u8], pa: u32, len: usize) -> Option<&[u8]> {
    let off = ram_slice(ram, pa, len)?;
    Some(&ram[off..off + len])
}

pub fn write_slice_mut(ram: &mut [u8], pa: u32, len: usize) -> Option<&mut [u8]> {
    let off = ram_slice(ram, pa, len)?;
    Some(&mut ram[off..off + len])
}

pub fn write_slice(ram: &mut [u8], pa: u32, data: &[u8]) -> bool {
    let Some(off) = ram_slice(ram, pa, data.len()) else {
        return false;
    };
    ram[off..off + data.len()].copy_from_slice(data);
    true
}

pub fn read_u16(ram: &[u8], pa: u32) -> Option<u16> {
    Some(u16::from_le_bytes(
        read_slice(ram, pa, 2)?.try_into().unwrap(),
    ))
}

pub fn read_u32(ram: &[u8], pa: u32) -> Option<u32> {
    Some(u32::from_le_bytes(
        read_slice(ram, pa, 4)?.try_into().unwrap(),
    ))
}

pub fn read_u64(ram: &[u8], pa: u32) -> Option<u64> {
    Some(u64::from_le_bytes(
        read_slice(ram, pa, 8)?.try_into().unwrap(),
    ))
}

pub fn write_u8(ram: &mut [u8], pa: u32, val: u8) -> Option<()> {
    let off = ram_slice(ram, pa, 1)?;
    ram[off] = val;
    Some(())
}

pub fn write_u16(ram: &mut [u8], pa: u32, val: u16) -> Option<()> {
    write_slice(ram, pa, &val.to_le_bytes()).then_some(())
}

pub fn write_u32(ram: &mut [u8], pa: u32, val: u32) -> Option<()> {
    write_slice(ram, pa, &val.to_le_bytes()).then_some(())
}
