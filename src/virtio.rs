//! VirtIO-MMIO v2 Block Device (`virtio-blk`) with in-memory or streaming `File` storage.

use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;

use crate::virtq::{
    read_slice, read_u32, read_u64, write_slice, write_slice_mut, write_u8, DescSeg, VirtioMmio,
    VIRTIO_F_VERSION_1,
};

const VIRTIO_DEVICE_BLK: u32 = 2;
const VIRTIO_BLK_F_BLK_SIZE: u32 = 1 << 6;
const VIRTIO_BLK_F_FLUSH: u32 = 1 << 9;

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
    pub mmio: VirtioMmio,
    pub dirty: bool,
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
            mmio: VirtioMmio::new(false),
            dirty: false,
        }
    }

    /// Creates an attached VirtIO block device backed by an in-memory byte vector.
    pub fn with_disk(disk: Vec<u8>) -> Self {
        Self {
            disk: DiskBackend::Memory(disk),
            mmio: VirtioMmio::new(true),
            dirty: false,
        }
    }

    /// Creates an attached VirtIO block device streaming directly against an open file.
    pub fn with_file(file: File) -> io::Result<Self> {
        let len = file.metadata()?.len();
        Ok(Self {
            disk: DiskBackend::File { file, len },
            mmio: VirtioMmio::new(true),
            dirty: false,
        })
    }

    /// Opens a host file read-write for streaming VirtIO-blk persistence.
    pub fn open_rw<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let file = OpenOptions::new().read(true).write(true).open(path)?;
        Self::with_file(file)
    }

    /// Returns `true` if this device is attached.
    #[inline]
    pub fn is_attached(&self) -> bool {
        self.mmio.attached
    }

    /// Returns `true` if this device is currently asserting its PLIC interrupt line.
    #[inline]
    pub fn irq_pending(&self) -> bool {
        self.mmio.irq_pending()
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

    /// Returns disk capacity in bytes.
    pub fn capacity_bytes(&self) -> u64 {
        self.disk.len()
    }

    /// Returns a static label identifying the disk backing storage (`none`, `mem`, or `file`).
    pub fn backend_kind(&self) -> &'static str {
        match self.disk {
            DiskBackend::Empty => "none",
            DiskBackend::Memory(_) => "mem",
            DiskBackend::File { .. } => "file",
        }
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
        if self.mmio.attached {
            match offset {
                0x100 => return (self.disk.len() / 512) as u32,
                0x104 => return ((self.disk.len() / 512) >> 32) as u32,
                0x114 => return 512,
                _ => {}
            }
        }
        self.mmio.read_common(
            VIRTIO_DEVICE_BLK,
            VIRTIO_BLK_F_BLK_SIZE | VIRTIO_BLK_F_FLUSH,
            VIRTIO_F_VERSION_1,
            0,
            offset,
        )
    }

    /// Writes a 32-bit VirtIO-MMIO register at `offset`. Returns `true` if DMA modified `ram`.
    pub fn write32(&mut self, offset: u32, val: u32, ram: &mut [u8]) -> bool {
        if self.mmio.write_common(offset, val) {
            let disk = &mut self.disk;
            let dirty = &mut self.dirty;
            return self
                .mmio
                .process_avail(ram, |r, segs| handle_blk_chain(disk, dirty, r, segs));
        }
        false
    }
}

fn handle_blk_chain(
    disk: &mut DiskBackend,
    dirty: &mut bool,
    ram: &mut [u8],
    segs: &[DescSeg],
) -> u32 {
    if segs.len() < 2 {
        return 0;
    }
    let (hdr_pa, hdr_len, hdr_write) = segs[0];
    let (status_pa, status_len, status_write) = segs[segs.len() - 1];
    if hdr_write || hdr_len < 16 || !status_write || status_len == 0 {
        return 0;
    }
    let req_type = read_u32(ram, hdr_pa).unwrap_or(u32::MAX);
    let sector = read_u64(ram, hdr_pa.wrapping_add(8)).unwrap_or(0);
    let data_descs = &segs[1..segs.len() - 1];

    let mut total_written = 0u32;
    let status = match req_type {
        VIRTIO_BLK_T_IN => {
            let mut offset = sector.saturating_mul(512);
            let mut ok = true;
            for &(pa, len, is_write) in data_descs {
                if !is_write {
                    ok = false;
                    break;
                }
                let Some(dst) = write_slice_mut(ram, pa, len) else {
                    ok = false;
                    break;
                };
                if !disk.read_at(offset, dst) {
                    ok = false;
                    break;
                }
                let Some(next_off) = offset.checked_add(len as u64) else {
                    ok = false;
                    break;
                };
                offset = next_off;
                let Some(next_written) = total_written.checked_add(len as u32) else {
                    ok = false;
                    break;
                };
                total_written = next_written;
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
            for &(pa, len, is_write) in data_descs {
                if is_write {
                    ok = false;
                    break;
                }
                let Some(src) = read_slice(ram, pa, len) else {
                    ok = false;
                    break;
                };
                if !disk.write_at(offset, src) {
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
                *dirty = true;
                VIRTIO_BLK_S_OK
            } else {
                VIRTIO_BLK_S_IOERR
            }
        }
        VIRTIO_BLK_T_FLUSH => {
            if disk.sync() {
                VIRTIO_BLK_S_OK
            } else {
                VIRTIO_BLK_S_IOERR
            }
        }
        VIRTIO_BLK_T_GET_ID => {
            if let Some(&(pa, len, true)) = data_descs.first() {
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
    total_written.saturating_add(1)
}
