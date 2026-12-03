//! VirtIO-MMIO v2 Block Device (`virtio-blk`) with in-memory or streaming `File` storage.

use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;

use crate::bus::RAM_BASE;

const VIRTIO_MAGIC: u32 = 0x7472_6976; // "virt"
const VIRTIO_VERSION: u32 = 2;
const VIRTIO_DEVICE_BLK: u32 = 2;
const VIRTIO_VENDOR_QEMU: u32 = 0x554D_4551; // "QEMU"

const VIRTIO_F_VERSION_1: u32 = 1; // bit 32 (word 1 bit 0)
const VIRTIO_BLK_F_BLK_SIZE: u32 = 1 << 6; // bit 6 (word 0 bit 6)
const VIRTIO_BLK_F_FLUSH: u32 = 1 << 9; // bit 9 (word 0 bit 9)
const QUEUE_MAX: u32 = 128;

const VRING_DESC_F_NEXT: u16 = 1;
const VRING_DESC_F_WRITE: u16 = 2;
const VRING_DESC_F_INDIRECT: u16 = 4;

const VIRTIO_BLK_T_IN: u32 = 0;
const VIRTIO_BLK_T_OUT: u32 = 1;
const VIRTIO_BLK_T_FLUSH: u32 = 4;
const VIRTIO_BLK_T_GET_ID: u32 = 8;

const VIRTIO_BLK_S_OK: u8 = 0;
const VIRTIO_BLK_S_IOERR: u8 = 1;
const VIRTIO_BLK_S_UNSUPP: u8 = 2;

enum DiskBackend {
    Empty,
    Memory(Vec<u8>),
    File { file: File, len: u64 },
}

impl DiskBackend {
    fn len(&self) -> u64 {
        match self {
            DiskBackend::Empty => 0,
            DiskBackend::Memory(v) => v.len() as u64,
            DiskBackend::File { len, .. } => *len,
        }
    }

    fn read_at(&mut self, offset: u64, dst: &mut [u8]) -> bool {
        let Some(end) = offset.checked_add(dst.len() as u64) else {
            return false;
        };
        if end > self.len() {
            return false;
        }
        match self {
            DiskBackend::Empty => false,
            DiskBackend::Memory(v) => {
                let s = offset as usize;
                dst.copy_from_slice(&v[s..s + dst.len()]);
                true
            }
            DiskBackend::File { file, .. } => {
                file.seek(SeekFrom::Start(offset)).is_ok() && file.read_exact(dst).is_ok()
            }
        }
    }

    fn write_at(&mut self, offset: u64, src: &[u8]) -> bool {
        let Some(end) = offset.checked_add(src.len() as u64) else {
            return false;
        };
        if end > self.len() {
            return false;
        }
        match self {
            DiskBackend::Empty => false,
            DiskBackend::Memory(v) => {
                let s = offset as usize;
                v[s..s + src.len()].copy_from_slice(src);
                true
            }
            DiskBackend::File { file, .. } => {
                file.seek(SeekFrom::Start(offset)).is_ok() && file.write_all(src).is_ok()
            }
        }
    }

    fn sync(&mut self) -> bool {
        match self {
            DiskBackend::Empty | DiskBackend::Memory(_) => true,
            DiskBackend::File { file, .. } => file.sync_data().is_ok(),
        }
    }
}

/// VirtIO-MMIO block device mapped at `0x1000_1000`.
pub struct VirtioBlk {
    disk: DiskBackend,
    attached: bool,
    pub dirty: bool,
    device_features_sel: u32,
    driver_features: [u32; 2],
    driver_features_sel: u32,
    queue_sel: u32,
    queue_num: u32,
    queue_ready: u32,
    queue_desc: u64,
    queue_avail: u64,
    queue_used: u64,
    last_avail_idx: u16,
    status: u32,
    interrupt_status: u32,
}

impl Default for VirtioBlk {
    fn default() -> Self {
        Self::empty()
    }
}

impl VirtioBlk {
    /// Creates an unattached VirtIO slot (`DeviceID = 0`) when no disk image is configured.
    pub fn empty() -> Self {
        Self {
            disk: DiskBackend::Empty,
            attached: false,
            dirty: false,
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
        }
    }

    /// Creates an attached VirtIO block device backed by an in-memory byte vector.
    pub fn with_disk(disk: Vec<u8>) -> Self {
        let mut dev = Self::empty();
        dev.disk = DiskBackend::Memory(disk);
        dev.attached = true;
        dev
    }

    /// Creates an attached VirtIO block device streaming directly against an open file.
    pub fn with_file(file: File) -> io::Result<Self> {
        let len = file.metadata()?.len();
        let mut dev = Self::empty();
        dev.disk = DiskBackend::File { file, len };
        dev.attached = true;
        Ok(dev)
    }

    /// Opens a host file read-write for streaming VirtIO-blk persistence.
    pub fn open_rw<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let file = OpenOptions::new().read(true).write(true).open(path)?;
        Self::with_file(file)
    }

    /// Returns `true` if this device is currently asserting its PLIC interrupt line.
    #[inline]
    pub fn irq_pending(&self) -> bool {
        self.attached && self.interrupt_status != 0
    }

    /// Returns a read-only slice of an in-memory disk backing store (empty for file-backed disks).
    pub fn disk_bytes(&self) -> &[u8] {
        match &self.disk {
            DiskBackend::Memory(v) => v,
            DiskBackend::Empty | DiskBackend::File { .. } => &[],
        }
    }

    /// Returns `true` if this device is backed by an in-memory vector (rather than a streaming file).
    pub fn is_memory_backed(&self) -> bool {
        matches!(self.disk, DiskBackend::Memory(_))
    }

    /// Flushes any buffered file-backed disk writes to host storage.
    pub fn sync(&mut self) -> bool {
        self.disk.sync()
    }

    /// Reads an 8-bit VirtIO-MMIO register/config byte at `offset`.
    pub fn read8(&self, offset: u32) -> u8 {
        let word = self.read32(offset & !3);
        ((word >> ((offset & 3) * 8)) & 0xFF) as u8
    }

    /// Reads a 16-bit VirtIO-MMIO register/config halfword at `offset`.
    pub fn read16(&self, offset: u32) -> u16 {
        let word = self.read32(offset & !3);
        ((word >> ((offset & 2) * 8)) & 0xFFFF) as u16
    }

    /// Writes an 8-bit VirtIO-MMIO register at `offset` via read-modify-write.
    pub fn write8(&mut self, offset: u32, val: u8, ram: &mut [u8]) -> bool {
        let aligned = offset & !3;
        let shift = (offset & 3) * 8;
        let updated = (self.read32(aligned) & !(0xFFu32 << shift)) | ((val as u32) << shift);
        self.write32(aligned, updated, ram)
    }

    /// Writes a 16-bit VirtIO-MMIO register at `offset` via read-modify-write.
    pub fn write16(&mut self, offset: u32, val: u16, ram: &mut [u8]) -> bool {
        let aligned = offset & !3;
        let shift = (offset & 2) * 8;
        let updated = (self.read32(aligned) & !(0xFFFFu32 << shift)) | ((val as u32) << shift);
        self.write32(aligned, updated, ram)
    }

    /// Reads a 32-bit VirtIO-MMIO register at `offset`.
    pub fn read32(&self, offset: u32) -> u32 {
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
            0x008 => VIRTIO_DEVICE_BLK,
            0x00C => VIRTIO_VENDOR_QEMU,
            0x010 => match self.device_features_sel {
                0 => VIRTIO_BLK_F_BLK_SIZE | VIRTIO_BLK_F_FLUSH,
                1 => VIRTIO_F_VERSION_1,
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
            0x0FC => 0,
            0x100 => (self.disk.len() / 512) as u32,
            0x104 => ((self.disk.len() / 512) >> 32) as u32,
            0x114 => 512,
            _ => 0,
        }
    }

    /// Writes a 32-bit VirtIO-MMIO register at `offset`. Returns `true` if DMA modified `ram`.
    pub fn write32(&mut self, offset: u32, val: u32, ram: &mut [u8]) -> bool {
        if !self.attached {
            return false;
        }
        let mut dma_wrote_ram = false;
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
            0x050 => {
                if val == 0 && self.queue_ready == 1 {
                    dma_wrote_ram = self.process_queue(ram);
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
        dma_wrote_ram
    }

    fn reset(&mut self) {
        self.status = 0;
        self.interrupt_status = 0;
        self.queue_ready = 0;
        self.queue_num = 0;
        self.last_avail_idx = 0;
    }

    fn process_queue(&mut self, ram: &mut [u8]) -> bool {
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
        while self.last_avail_idx != avail_idx {
            let ring_slot = (self.last_avail_idx % qsize) as u32;
            let Some(head) = read_u16(ram, avail_base.wrapping_add(4 + ring_slot * 2)) else {
                break;
            };
            let written = self.handle_chain(ram, desc_base, qsize, head);

            let used_idx = read_u16(ram, used_base.wrapping_add(2)).unwrap_or(0);
            let used_slot = (used_idx % qsize) as u32;
            let elem_addr = used_base.wrapping_add(4 + used_slot * 8);
            let _ = write_u32(ram, elem_addr, head as u32);
            let _ = write_u32(ram, elem_addr.wrapping_add(4), written);
            let _ = write_u16(ram, used_base.wrapping_add(2), used_idx.wrapping_add(1));

            self.last_avail_idx = self.last_avail_idx.wrapping_add(1);
            processed = true;
        }

        if processed {
            self.interrupt_status |= 1;
        }
        processed
    }

    fn handle_chain(&mut self, ram: &mut [u8], desc_base: u32, qsize: u16, head: u16) -> u32 {
        let Some((head_addr, head_len, head_flags, head_next)) =
            read_desc(ram, desc_base, qsize, head)
        else {
            return 0;
        };

        // Support VRING_DESC_F_INDIRECT chained sub-descriptor tables.
        let (table_base, table_len, hdr_addr, hdr_len, hdr_flags, mut idx) =
            if (head_flags & VRING_DESC_F_INDIRECT) != 0 {
                let count = (head_len / 16).min(QUEUE_MAX) as u16;
                if count < 2 {
                    return 0;
                }
                let sub_base = head_addr as u32;
                let Some((a, l, f, n)) = read_desc(ram, sub_base, count, 0) else {
                    return 0;
                };
                (sub_base, count, a, l, f, n)
            } else {
                (desc_base, qsize, head_addr, head_len, head_flags, head_next)
            };

        if hdr_len < 16 || (hdr_flags & VRING_DESC_F_NEXT) == 0 {
            return 0;
        }
        let req_type = read_u32(ram, hdr_addr as u32).unwrap_or(u32::MAX);
        let sector = read_u64(ram, (hdr_addr as u32).wrapping_add(8)).unwrap_or(0);

        let mut data_descs = Vec::new();
        let mut status_addr = None;
        let mut guard = 0usize;
        while guard < table_len as usize {
            guard += 1;
            let Some((addr, len, flags, next)) = read_desc(ram, table_base, table_len, idx) else {
                return 0;
            };
            if (flags & VRING_DESC_F_NEXT) == 0 {
                status_addr = Some(addr as u32);
                break;
            }
            data_descs.push((addr as u32, len as usize, (flags & VRING_DESC_F_WRITE) != 0));
            idx = next;
        }

        let Some(status_pa) = status_addr else {
            return 0;
        };

        let mut total_written = 0u32;
        let status = match req_type {
            VIRTIO_BLK_T_IN => {
                let mut offset = sector.saturating_mul(512);
                let mut ok = true;
                for (pa, len, is_write) in data_descs {
                    if !is_write {
                        ok = false;
                        break;
                    }
                    let Some(dst) = write_slice_mut(ram, pa, len) else {
                        ok = false;
                        break;
                    };
                    if !self.disk.read_at(offset, dst) {
                        ok = false;
                        break;
                    }
                    let Some(next_off) = offset.checked_add(len as u64) else {
                        ok = false;
                        break;
                    };
                    offset = next_off;
                    total_written += len as u32;
                }
                if ok {
                    VIRTIO_BLK_S_OK
                } else {
                    VIRTIO_BLK_S_IOERR
                }
            }
            VIRTIO_BLK_T_OUT => {
                let mut offset = sector.saturating_mul(512);
                let mut ok = true;
                for (pa, len, is_write) in data_descs {
                    if is_write {
                        ok = false;
                        break;
                    }
                    let Some(src) = read_slice(ram, pa, len) else {
                        ok = false;
                        break;
                    };
                    if !self.disk.write_at(offset, src) {
                        ok = false;
                        break;
                    }
                    let Some(next_off) = offset.checked_add(len as u64) else {
                        ok = false;
                        break;
                    };
                    offset = next_off;
                }
                if ok {
                    self.dirty = true;
                    VIRTIO_BLK_S_OK
                } else {
                    VIRTIO_BLK_S_IOERR
                }
            }
            VIRTIO_BLK_T_FLUSH => {
                if self.disk.sync() {
                    VIRTIO_BLK_S_OK
                } else {
                    VIRTIO_BLK_S_IOERR
                }
            }
            VIRTIO_BLK_T_GET_ID => {
                if let Some((pa, len, true)) = data_descs.first().copied() {
                    let id = b"rv32ima-virtblk\0";
                    let n = len.min(id.len());
                    if write_slice(ram, pa, &id[..n]) {
                        total_written = n as u32;
                        VIRTIO_BLK_S_OK
                    } else {
                        VIRTIO_BLK_S_IOERR
                    }
                } else {
                    VIRTIO_BLK_S_IOERR
                }
            }
            _ => VIRTIO_BLK_S_UNSUPP,
        };

        let _ = write_u8(ram, status_pa, status);
        total_written + 1
    }
}

fn read_desc(ram: &[u8], desc_base: u32, qsize: u16, idx: u16) -> Option<(u64, u32, u16, u16)> {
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

fn ram_slice(ram: &[u8], pa: u32, len: usize) -> Option<usize> {
    let off = pa.checked_sub(RAM_BASE)? as usize;
    let end = off.checked_add(len)?;
    if end <= ram.len() {
        Some(off)
    } else {
        None
    }
}

fn read_slice(ram: &[u8], pa: u32, len: usize) -> Option<&[u8]> {
    let off = ram_slice(ram, pa, len)?;
    Some(&ram[off..off + len])
}

fn write_slice_mut(ram: &mut [u8], pa: u32, len: usize) -> Option<&mut [u8]> {
    let off = ram_slice(ram, pa, len)?;
    Some(&mut ram[off..off + len])
}

fn write_slice(ram: &mut [u8], pa: u32, data: &[u8]) -> bool {
    let Some(off) = ram_slice(ram, pa, data.len()) else {
        return false;
    };
    ram[off..off + data.len()].copy_from_slice(data);
    true
}

fn read_u16(ram: &[u8], pa: u32) -> Option<u16> {
    Some(u16::from_le_bytes(
        read_slice(ram, pa, 2)?.try_into().unwrap(),
    ))
}

fn read_u32(ram: &[u8], pa: u32) -> Option<u32> {
    Some(u32::from_le_bytes(
        read_slice(ram, pa, 4)?.try_into().unwrap(),
    ))
}

fn read_u64(ram: &[u8], pa: u32) -> Option<u64> {
    Some(u64::from_le_bytes(
        read_slice(ram, pa, 8)?.try_into().unwrap(),
    ))
}

fn write_u8(ram: &mut [u8], pa: u32, val: u8) -> Option<()> {
    let off = ram_slice(ram, pa, 1)?;
    ram[off] = val;
    Some(())
}

fn write_u16(ram: &mut [u8], pa: u32, val: u16) -> Option<()> {
    write_slice(ram, pa, &val.to_le_bytes()).then_some(())
}

fn write_u32(ram: &mut [u8], pa: u32, val: u32) -> Option<()> {
    write_slice(ram, pa, &val.to_le_bytes()).then_some(())
}
