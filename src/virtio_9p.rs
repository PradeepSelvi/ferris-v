//! VirtIO-MMIO v2 9P Filesystem (`virtio-9p`, Device ID 9) speaking `9P2000.L` over a jailed host directory.

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use crate::virtq::{read_slice, write_slice, VirtioMmio, VIRTIO_F_VERSION_1};

const VIRTIO_DEVICE_9P: u32 = 9;
const VIRTIO_9P_F_MOUNT_TAG: u32 = 1 << 0;

// 9P2000.L message types
const P9_RLERROR: u8 = 7;
const P9_TSTATFS: u8 = 8;
const P9_TLOPEN: u8 = 12;
const P9_TLCREATE: u8 = 14;
const P9_TSYMLINK: u8 = 16;
const P9_TREADLINK: u8 = 22;
const P9_TGETATTR: u8 = 24;
const P9_TSETATTR: u8 = 26;
const P9_TREADDIR: u8 = 40;
const P9_TLINK: u8 = 70;
const P9_TMKDIR: u8 = 72;
const P9_TRENAMEAT: u8 = 74;
const P9_TUNLINKAT: u8 = 76;
const P9_TVERSION: u8 = 100;
const P9_TATTACH: u8 = 104;
const P9_TFLUSH: u8 = 108;
const P9_TWALK: u8 = 110;
const P9_TREAD: u8 = 116;
const P9_TWRITE: u8 = 118;
const P9_TCLUNK: u8 = 120;
const P9_TREMOVE: u8 = 122;

// Linux errno subset returned in Rlerror
const ENOENT: u32 = 2;
const EIO: u32 = 5;
const EBADF: u32 = 9;
const EACCES: u32 = 13;
const EEXIST: u32 = 17;
const ENOTDIR: u32 = 20;
const EISDIR: u32 = 21;
const EINVAL: u32 = 22;
const ENFILE: u32 = 23;
const ENOTEMPTY: u32 = 39;
const EOPNOTSUPP: u32 = 95;

const MAX_9P_FIDS: usize = 4096;
const MAX_9P_REQ_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug)]
struct FidState {
    path: PathBuf,
    open_flags: Option<u32>,
}

/// VirtIO-MMIO 9P host directory share device mapped at `0x1000_3000`.
pub struct Virtio9p {
    pub mmio: VirtioMmio,
    root: Option<PathBuf>,
    mount_tag: String,
    msize: u32,
    fids: HashMap<u32, FidState>,
    config_bytes: Vec<u8>,
}

impl Default for Virtio9p {
    fn default() -> Self {
        Self::empty()
    }
}

impl Virtio9p {
    /// Creates an unattached VirtIO-9p slot (`DeviceID = 0`).
    pub fn empty() -> Self {
        Self {
            mmio: VirtioMmio::new(false),
            root: None,
            mount_tag: String::new(),
            msize: 65536,
            fids: HashMap::new(),
            config_bytes: Vec::new(),
        }
    }

    /// Attaches a host directory under `mount_tag` (e.g., `"host"`).
    pub fn with_root<P: AsRef<Path>>(root: P, mount_tag: &str) -> io::Result<Self> {
        let canon = fs::canonicalize(root)?;
        if !canon.is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "VirtIO-9p share path must be a directory",
            ));
        }
        let tag_bytes = mount_tag.as_bytes();
        let mut cfg = Vec::with_capacity(2 + tag_bytes.len());
        cfg.extend_from_slice(&(tag_bytes.len() as u16).to_le_bytes());
        cfg.extend_from_slice(tag_bytes);
        Ok(Self {
            mmio: VirtioMmio::new(true),
            root: Some(canon),
            mount_tag: mount_tag.to_string(),
            msize: 65536,
            fids: HashMap::new(),
            config_bytes: cfg,
        })
    }

    #[inline]
    pub fn is_attached(&self) -> bool {
        self.mmio.attached
    }

    #[inline]
    pub fn irq_pending(&self) -> bool {
        self.mmio.irq_pending()
    }

    pub fn mount_tag(&self) -> &str {
        &self.mount_tag
    }

    /// Returns optional shared root path string and open fid count for diagnostics.
    pub fn telemetry(&self) -> (Option<String>, usize) {
        (
            self.root.as_ref().map(|p| p.to_string_lossy().into_owned()),
            self.fids.len(),
        )
    }

    pub fn read8(&self, offset: u32) -> u8 {
        if self.mmio.attached && offset >= 0x100 {
            let idx = (offset - 0x100) as usize;
            return self.config_bytes.get(idx).copied().unwrap_or(0);
        }
        let word = self.read32(offset & !3);
        ((word >> ((offset & 3) * 8)) & 0xFF) as u8
    }

    pub fn read16(&self, offset: u32) -> u16 {
        let lo = self.read8(offset) as u16;
        let hi = self.read8(offset + 1) as u16;
        lo | (hi << 8)
    }

    pub fn write8(&mut self, offset: u32, val: u8, ram: &mut [u8]) -> bool {
        let aligned = offset & !3;
        let shift = (offset & 3) * 8;
        let updated = (self.read32(aligned) & !(0xFFu32 << shift)) | ((val as u32) << shift);
        self.write32(aligned, updated, ram)
    }

    pub fn write16(&mut self, offset: u32, val: u16, ram: &mut [u8]) -> bool {
        let aligned = offset & !3;
        let shift = (offset & 2) * 8;
        let updated = (self.read32(aligned) & !(0xFFFFu32 << shift)) | ((val as u32) << shift);
        self.write32(aligned, updated, ram)
    }

    pub fn read32(&self, offset: u32) -> u32 {
        if self.mmio.attached && offset >= 0x100 {
            let idx = (offset - 0x100) as usize;
            let mut b = [0u8; 4];
            for (i, slot) in b.iter_mut().enumerate() {
                *slot = self.config_bytes.get(idx + i).copied().unwrap_or(0);
            }
            return u32::from_le_bytes(b);
        }
        self.mmio.read_common(
            VIRTIO_DEVICE_9P,
            VIRTIO_9P_F_MOUNT_TAG,
            VIRTIO_F_VERSION_1,
            0,
            offset,
        )
    }

    pub fn write32(&mut self, offset: u32, val: u32, ram: &mut [u8]) -> bool {
        let was_reset = offset == 0x070 && val == 0;
        let kicked = self.mmio.write_common(offset, val);
        if was_reset {
            self.fids.clear();
            self.msize = 65536;
        }
        if kicked {
            let root = self.root.clone();
            let fids = &mut self.fids;
            let msize = &mut self.msize;
            return self.mmio.process_avail(ram, |r, segs| {
                let mut req = Vec::new();
                for &(pa, len, is_write) in segs {
                    if !is_write {
                        if req.len().saturating_add(len) > MAX_9P_REQ_BYTES {
                            return 0;
                        }
                        if let Some(s) = read_slice(r, pa, len) {
                            req.extend_from_slice(s);
                        }
                    }
                }
                let resp = match root.as_deref() {
                    Some(root_dir) => handle_9p_request(root_dir, fids, msize, &req),
                    None => Vec::new(),
                };
                if resp.is_empty() {
                    return 0;
                }
                let mut written = 0usize;
                for &(pa, len, is_write) in segs {
                    if !is_write || written >= resp.len() {
                        continue;
                    }
                    let take = (resp.len() - written).min(len);
                    if write_slice(r, pa, &resp[written..written + take]) {
                        written += take;
                    } else {
                        break;
                    }
                }
                written as u32
            });
        }
        false
    }
}

fn handle_9p_request(
    root: &Path,
    fids: &mut HashMap<u32, FidState>,
    msize: &mut u32,
    req: &[u8],
) -> Vec<u8> {
    if req.len() < 7 {
        return Vec::new();
    }
    let msg_type = req[4];
    let tag = u16::from_le_bytes([req[5], req[6]]);
    let mut r = Reader::new(&req[7..]);

    let result = match msg_type {
        P9_TVERSION => handle_version(&mut r, msize),
        P9_TATTACH => handle_attach(root, fids, &mut r),
        P9_TWALK => handle_walk(root, fids, &mut r),
        P9_TGETATTR => handle_getattr(fids, &mut r),
        P9_TSETATTR => handle_setattr(root, fids, &mut r),
        P9_TLOPEN => handle_lopen(root, fids, &mut r),
        P9_TLCREATE => handle_lcreate(root, fids, &mut r),
        P9_TSYMLINK => handle_symlink(root, fids, &mut r),
        P9_TREADLINK => handle_readlink(fids, &mut r),
        P9_TREAD => handle_read(root, fids, *msize, &mut r),
        P9_TWRITE => handle_write(root, fids, &mut r),
        P9_TREADDIR => handle_readdir(root, fids, &mut r),
        P9_TLINK => handle_link(root, fids, &mut r),
        P9_TMKDIR => handle_mkdir(root, fids, &mut r),
        P9_TUNLINKAT => handle_unlinkat(root, fids, &mut r),
        P9_TRENAMEAT => handle_renameat(root, fids, &mut r),
        P9_TSTATFS => handle_statfs(fids, &mut r),
        P9_TFLUSH => Ok((msg_type + 1, Vec::new())),
        P9_TCLUNK => handle_clunk(fids, &mut r),
        P9_TREMOVE => handle_remove(root, fids, &mut r),
        _ => Err(EOPNOTSUPP),
    };

    let (resp_type, body) = match result {
        Ok(pair) => pair,
        Err(errno) => {
            let mut b = Vec::with_capacity(4);
            b.extend_from_slice(&errno.to_le_bytes());
            (P9_RLERROR, b)
        }
    };

    let total = (7 + body.len()) as u32;
    let mut out = Vec::with_capacity(total as usize);
    out.extend_from_slice(&total.to_le_bytes());
    out.push(resp_type);
    out.extend_from_slice(&tag.to_le_bytes());
    out.extend_from_slice(&body);
    out
}

fn handle_version(r: &mut Reader<'_>, msize: &mut u32) -> Result<(u8, Vec<u8>), u32> {
    let client_msize = r.u32().ok_or(EINVAL)?;
    let _ver = r.str().ok_or(EINVAL)?;
    *msize = client_msize.clamp(4096, 65536);
    let mut out = Vec::new();
    out.extend_from_slice(&msize.to_le_bytes());
    push_str(&mut out, "9P2000.L");
    Ok((P9_TVERSION + 1, out))
}

fn handle_attach(
    root: &Path,
    fids: &mut HashMap<u32, FidState>,
    r: &mut Reader<'_>,
) -> Result<(u8, Vec<u8>), u32> {
    let fid = r.u32().ok_or(EINVAL)?;
    let _afid = r.u32().ok_or(EINVAL)?;
    let _uname = r.str().ok_or(EINVAL)?;
    let _aname = r.str().ok_or(EINVAL)?;
    let qid = path_qid(root)?;
    if !fids.contains_key(&fid) && fids.len() >= MAX_9P_FIDS {
        return Err(ENFILE);
    }
    fids.insert(
        fid,
        FidState {
            path: root.to_path_buf(),
            open_flags: None,
        },
    );
    Ok((P9_TATTACH + 1, qid.to_vec()))
}

fn handle_walk(
    root: &Path,
    fids: &mut HashMap<u32, FidState>,
    r: &mut Reader<'_>,
) -> Result<(u8, Vec<u8>), u32> {
    let fid = r.u32().ok_or(EINVAL)?;
    let newfid = r.u32().ok_or(EINVAL)?;
    let nwname = r.u16().ok_or(EINVAL)?;
    let start_path = fids.get(&fid).ok_or(EBADF)?.path.clone();

    let mut cur = start_path;
    let mut wqids = Vec::with_capacity((nwname as usize).min(256));
    for _ in 0..nwname {
        let comp = r.str().ok_or(EINVAL)?;
        match safe_join_component(root, &cur, comp) {
            Ok(next_path) => match path_qid(&next_path) {
                Ok(q) => {
                    wqids.push(q);
                    cur = next_path;
                }
                Err(e) => {
                    if wqids.is_empty() {
                        return Err(e);
                    }
                    break;
                }
            },
            Err(e) => {
                if wqids.is_empty() {
                    return Err(e);
                }
                break;
            }
        }
    }

    if wqids.len() == nwname as usize {
        if !fids.contains_key(&newfid) && fids.len() >= MAX_9P_FIDS {
            return Err(ENFILE);
        }
        fids.insert(
            newfid,
            FidState {
                path: cur,
                open_flags: None,
            },
        );
    }

    let mut out = Vec::with_capacity(2 + wqids.len() * 13);
    out.extend_from_slice(&(wqids.len() as u16).to_le_bytes());
    for q in wqids {
        out.extend_from_slice(&q);
    }
    Ok((P9_TWALK + 1, out))
}

fn handle_getattr(fids: &HashMap<u32, FidState>, r: &mut Reader<'_>) -> Result<(u8, Vec<u8>), u32> {
    let fid = r.u32().ok_or(EINVAL)?;
    let mask = r.u64().ok_or(EINVAL)?;
    let path = &fids.get(&fid).ok_or(EBADF)?.path;
    let meta = fs::symlink_metadata(path).map_err(io_to_errno)?;
    let qid = meta_qid(path, &meta);
    let is_dir = meta.is_dir();
    let is_link = meta.file_type().is_symlink();
    let mode: u32 = if is_dir {
        0o040_755
    } else if is_link {
        0o120_777
    } else {
        0o100_644
    };
    let nlink: u64 = if is_dir { 2 } else { 1 };
    let size = if is_dir { 0 } else { meta.len() };
    let blocks = size.div_ceil(512);
    let mtime_sec = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let mut out = Vec::with_capacity(153);
    out.extend_from_slice(&(mask & 0x0FFF).to_le_bytes()); // valid
    out.extend_from_slice(&qid);
    out.extend_from_slice(&mode.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // uid
    out.extend_from_slice(&0u32.to_le_bytes()); // gid
    out.extend_from_slice(&nlink.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes()); // rdev
    out.extend_from_slice(&size.to_le_bytes());
    out.extend_from_slice(&4096u64.to_le_bytes()); // blksize
    out.extend_from_slice(&blocks.to_le_bytes());
    out.extend_from_slice(&mtime_sec.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&mtime_sec.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&mtime_sec.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes()); // btime_sec
    out.extend_from_slice(&0u64.to_le_bytes()); // btime_nsec
    out.extend_from_slice(&0u64.to_le_bytes()); // gen
    out.extend_from_slice(&0u64.to_le_bytes()); // data_version
    Ok((P9_TGETATTR + 1, out))
}

fn handle_setattr(
    root: &Path,
    fids: &HashMap<u32, FidState>,
    r: &mut Reader<'_>,
) -> Result<(u8, Vec<u8>), u32> {
    let fid = r.u32().ok_or(EINVAL)?;
    let valid = r.u32().ok_or(EINVAL)?;
    let _mode = r.u32().ok_or(EINVAL)?;
    let _uid = r.u32().ok_or(EINVAL)?;
    let _gid = r.u32().ok_or(EINVAL)?;
    let size = r.u64().ok_or(EINVAL)?;
    let path = &fids.get(&fid).ok_or(EBADF)?.path;
    if (valid & (1 << 3)) != 0 {
        ensure_confined_existing(root, path)?;
        let f = OpenOptions::new()
            .write(true)
            .open(path)
            .map_err(io_to_errno)?;
        f.set_len(size).map_err(io_to_errno)?;
    }
    Ok((P9_TSETATTR + 1, Vec::new()))
}

fn handle_lopen(
    root: &Path,
    fids: &mut HashMap<u32, FidState>,
    r: &mut Reader<'_>,
) -> Result<(u8, Vec<u8>), u32> {
    let fid = r.u32().ok_or(EINVAL)?;
    let flags = r.u32().ok_or(EINVAL)?;
    let state = fids.get_mut(&fid).ok_or(EBADF)?;
    let meta = ensure_confined_existing(root, &state.path)?;
    if !meta.is_dir() && (flags & 0o1000) != 0 {
        let f = OpenOptions::new()
            .write(true)
            .truncate(true)
            .open(&state.path)
            .map_err(io_to_errno)?;
        drop(f);
    }
    state.open_flags = Some(flags);
    let qid = meta_qid(&state.path, &meta);
    let mut out = Vec::with_capacity(17);
    out.extend_from_slice(&qid);
    out.extend_from_slice(&32768u32.to_le_bytes()); // iounit
    Ok((P9_TLOPEN + 1, out))
}

fn handle_lcreate(
    root: &Path,
    fids: &mut HashMap<u32, FidState>,
    r: &mut Reader<'_>,
) -> Result<(u8, Vec<u8>), u32> {
    let dfid = r.u32().ok_or(EINVAL)?;
    let name = r.str().ok_or(EINVAL)?;
    let flags = r.u32().ok_or(EINVAL)?;
    let _mode = r.u32().ok_or(EINVAL)?;
    let _gid = r.u32().ok_or(EINVAL)?;
    let parent = fids.get(&dfid).ok_or(EBADF)?.path.clone();
    let target = safe_join_component(root, &parent, name)?;
    if !is_valid_child_name(name) {
        return Err(EINVAL);
    }
    if target.exists() && (flags & 0o200) != 0 {
        return Err(EEXIST);
    }
    let _f = OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate((flags & 0o1000) != 0)
        .open(&target)
        .map_err(io_to_errno)?;
    let qid = path_qid(&target)?;
    fids.insert(
        dfid,
        FidState {
            path: target,
            open_flags: Some(flags),
        },
    );
    let mut out = Vec::with_capacity(17);
    out.extend_from_slice(&qid);
    out.extend_from_slice(&32768u32.to_le_bytes());
    Ok((P9_TLCREATE + 1, out))
}

fn handle_read(
    root: &Path,
    fids: &HashMap<u32, FidState>,
    msize: u32,
    r: &mut Reader<'_>,
) -> Result<(u8, Vec<u8>), u32> {
    let fid = r.u32().ok_or(EINVAL)?;
    let offset = r.u64().ok_or(EINVAL)?;
    let max_read = msize.saturating_sub(24).min(65536);
    let count = r.u32().ok_or(EINVAL)?.min(max_read) as usize;
    let state = fids.get(&fid).ok_or(EBADF)?;
    let open_flags = state.open_flags.ok_or(EBADF)?;
    if (open_flags & 3) == 1 {
        return Err(EBADF);
    }
    let meta = ensure_confined_existing(root, &state.path)?;
    if meta.is_dir() {
        return Err(EISDIR);
    }
    let mut f = File::open(&state.path).map_err(io_to_errno)?;
    f.seek(SeekFrom::Start(offset)).map_err(io_to_errno)?;
    let mut buf = vec![0u8; count];
    let n = f.read(&mut buf).map_err(io_to_errno)?;
    let mut out = Vec::with_capacity(4 + n);
    out.extend_from_slice(&(n as u32).to_le_bytes());
    out.extend_from_slice(&buf[..n]);
    Ok((P9_TREAD + 1, out))
}

fn handle_write(
    root: &Path,
    fids: &HashMap<u32, FidState>,
    r: &mut Reader<'_>,
) -> Result<(u8, Vec<u8>), u32> {
    let fid = r.u32().ok_or(EINVAL)?;
    let offset = r.u64().ok_or(EINVAL)?;
    let count = r.u32().ok_or(EINVAL)? as usize;
    let data = r.bytes(count).ok_or(EINVAL)?;
    let state = fids.get(&fid).ok_or(EBADF)?;
    let open_flags = state.open_flags.ok_or(EBADF)?;
    if (open_flags & 3) == 0 {
        return Err(EBADF);
    }
    let meta = ensure_confined_existing(root, &state.path)?;
    if meta.is_dir() {
        return Err(EISDIR);
    }
    let mut f = OpenOptions::new()
        .write(true)
        .open(&state.path)
        .map_err(io_to_errno)?;
    f.seek(SeekFrom::Start(offset)).map_err(io_to_errno)?;
    f.write_all(data).map_err(io_to_errno)?;
    Ok((P9_TWRITE + 1, (data.len() as u32).to_le_bytes().to_vec()))
}

fn handle_readdir(
    root: &Path,
    fids: &HashMap<u32, FidState>,
    r: &mut Reader<'_>,
) -> Result<(u8, Vec<u8>), u32> {
    let fid = r.u32().ok_or(EINVAL)?;
    let offset = r.u64().ok_or(EINVAL)?;
    let max_count = r.u32().ok_or(EINVAL)?.min(65536) as usize;
    let dir_path = &fids.get(&fid).ok_or(EBADF)?.path;
    ensure_confined_dir(root, dir_path)?;

    let mut entries: Vec<(String, [u8; 13], u8)> = Vec::new();
    let self_qid = path_qid(dir_path)?;
    entries.push((".".to_string(), self_qid, 4));
    entries.push(("..".to_string(), self_qid, 4));
    let mut host_entries: Vec<(String, PathBuf)> = Vec::new();
    for entry in fs::read_dir(dir_path).map_err(io_to_errno)? {
        let entry = entry.map_err(io_to_errno)?;
        let name = entry.file_name().to_string_lossy().into_owned();
        host_entries.push((name, entry.path()));
    }
    host_entries.sort_by(|a, b| a.0.cmp(&b.0));
    for (name, p) in host_entries {
        let Ok(meta) = fs::symlink_metadata(&p) else {
            continue;
        };
        let q = meta_qid(&p, &meta);
        let dtype = if meta.file_type().is_symlink() {
            10
        } else if meta.is_dir() {
            4
        } else {
            8
        };
        entries.push((name, q, dtype));
    }

    let mut body = Vec::new();
    for (idx, (name, qid, dtype)) in entries.into_iter().enumerate() {
        if (idx as u64) < offset {
            continue;
        }
        let rec_len = 13 + 8 + 1 + 2 + name.len();
        if body.len() + rec_len > max_count {
            if body.is_empty() {
                continue;
            }
            break;
        }
        body.extend_from_slice(&qid);
        body.extend_from_slice(&((idx as u64) + 1).to_le_bytes());
        body.push(dtype);
        push_str(&mut body, &name);
    }

    let mut out = Vec::with_capacity(4 + body.len());
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    Ok((P9_TREADDIR + 1, out))
}

fn handle_mkdir(
    root: &Path,
    fids: &HashMap<u32, FidState>,
    r: &mut Reader<'_>,
) -> Result<(u8, Vec<u8>), u32> {
    let dfid = r.u32().ok_or(EINVAL)?;
    let name = r.str().ok_or(EINVAL)?;
    let parent = &fids.get(&dfid).ok_or(EBADF)?.path;
    let target = safe_join_component(root, parent, name)?;
    fs::create_dir(&target).map_err(io_to_errno)?;
    Ok((P9_TMKDIR + 1, path_qid(&target)?.to_vec()))
}

fn handle_symlink(
    root: &Path,
    fids: &HashMap<u32, FidState>,
    r: &mut Reader<'_>,
) -> Result<(u8, Vec<u8>), u32> {
    let dfid = r.u32().ok_or(EINVAL)?;
    let name = r.str().ok_or(EINVAL)?;
    let symtgt = r.str().ok_or(EINVAL)?;
    let _gid = r.u32().ok_or(EINVAL)?;
    let parent = &fids.get(&dfid).ok_or(EBADF)?.path;
    let target = safe_join_component(root, parent, name)?;
    if !is_valid_child_name(name)
        || symtgt.is_empty()
        || symtgt.contains('\0')
        || !is_confined_symlink_target(root, parent, symtgt)
    {
        return Err(EACCES);
    }
    #[cfg(unix)]
    std::os::unix::fs::symlink(symtgt, &target).map_err(io_to_errno)?;
    #[cfg(windows)]
    {
        let resolved = parent.join(symtgt);
        let res = if resolved.is_dir() {
            std::os::windows::fs::symlink_dir(symtgt, &target)
        } else {
            std::os::windows::fs::symlink_file(symtgt, &target)
        };
        res.map_err(io_to_errno)?;
    }
    Ok((P9_TSYMLINK + 1, path_qid(&target)?.to_vec()))
}

fn handle_readlink(
    fids: &HashMap<u32, FidState>,
    r: &mut Reader<'_>,
) -> Result<(u8, Vec<u8>), u32> {
    let fid = r.u32().ok_or(EINVAL)?;
    let path = &fids.get(&fid).ok_or(EBADF)?.path;
    let link_tgt = fs::read_link(path).map_err(io_to_errno)?;
    let s = link_tgt.to_string_lossy();
    let mut out = Vec::with_capacity(2 + s.len());
    push_str(&mut out, &s);
    Ok((P9_TREADLINK + 1, out))
}

fn handle_link(
    root: &Path,
    fids: &HashMap<u32, FidState>,
    r: &mut Reader<'_>,
) -> Result<(u8, Vec<u8>), u32> {
    let dfid = r.u32().ok_or(EINVAL)?;
    let fid = r.u32().ok_or(EINVAL)?;
    let name = r.str().ok_or(EINVAL)?;
    let parent = &fids.get(&dfid).ok_or(EBADF)?.path;
    let src = &fids.get(&fid).ok_or(EBADF)?.path;
    ensure_confined_existing(root, src)?;
    let dst = safe_join_component(root, parent, name)?;
    if !is_valid_child_name(name) {
        return Err(EINVAL);
    }
    fs::hard_link(src, &dst).map_err(io_to_errno)?;
    Ok((P9_TLINK + 1, Vec::new()))
}

fn handle_unlinkat(
    root: &Path,
    fids: &HashMap<u32, FidState>,
    r: &mut Reader<'_>,
) -> Result<(u8, Vec<u8>), u32> {
    let dfid = r.u32().ok_or(EINVAL)?;
    let name = r.str().ok_or(EINVAL)?;
    let flags = r.u32().ok_or(EINVAL)?;
    let parent = &fids.get(&dfid).ok_or(EBADF)?.path;
    if !is_valid_child_name(name) {
        return Err(EINVAL);
    }
    let target = safe_join_component(root, parent, name)?;
    if (flags & 0x200) != 0 {
        fs::remove_dir(&target).map_err(io_to_errno)?;
    } else {
        fs::remove_file(&target).map_err(io_to_errno)?;
    }
    Ok((P9_TUNLINKAT + 1, Vec::new()))
}

fn handle_renameat(
    root: &Path,
    fids: &HashMap<u32, FidState>,
    r: &mut Reader<'_>,
) -> Result<(u8, Vec<u8>), u32> {
    let old_dfid = r.u32().ok_or(EINVAL)?;
    let old_name = r.str().ok_or(EINVAL)?;
    let new_dfid = r.u32().ok_or(EINVAL)?;
    let new_name = r.str().ok_or(EINVAL)?;
    if !is_valid_child_name(old_name) || !is_valid_child_name(new_name) {
        return Err(EINVAL);
    }
    let old_dir = &fids.get(&old_dfid).ok_or(EBADF)?.path;
    let new_dir = &fids.get(&new_dfid).ok_or(EBADF)?.path;
    let old_target = safe_join_component(root, old_dir, old_name)?;
    let new_target = safe_join_component(root, new_dir, new_name)?;
    fs::rename(old_target, new_target).map_err(io_to_errno)?;
    Ok((P9_TRENAMEAT + 1, Vec::new()))
}

fn handle_statfs(fids: &HashMap<u32, FidState>, r: &mut Reader<'_>) -> Result<(u8, Vec<u8>), u32> {
    let fid = r.u32().ok_or(EINVAL)?;
    if !fids.contains_key(&fid) {
        return Err(EBADF);
    }
    let mut out = Vec::with_capacity(64);
    out.extend_from_slice(&0x0102_1997u32.to_le_bytes()); // V9FS_MAGIC
    out.extend_from_slice(&4096u32.to_le_bytes()); // bsize
    out.extend_from_slice(&1_048_576u64.to_le_bytes()); // blocks
    out.extend_from_slice(&524_288u64.to_le_bytes()); // bfree
    out.extend_from_slice(&524_288u64.to_le_bytes()); // bavail
    out.extend_from_slice(&65536u64.to_le_bytes()); // files
    out.extend_from_slice(&32768u64.to_le_bytes()); // ffree
    out.extend_from_slice(&1u64.to_le_bytes()); // fsid
    out.extend_from_slice(&255u32.to_le_bytes()); // namelen
    Ok((P9_TSTATFS + 1, out))
}

fn handle_clunk(
    fids: &mut HashMap<u32, FidState>,
    r: &mut Reader<'_>,
) -> Result<(u8, Vec<u8>), u32> {
    let fid = r.u32().ok_or(EINVAL)?;
    fids.remove(&fid);
    Ok((P9_TCLUNK + 1, Vec::new()))
}

fn handle_remove(
    root: &Path,
    fids: &mut HashMap<u32, FidState>,
    r: &mut Reader<'_>,
) -> Result<(u8, Vec<u8>), u32> {
    let fid = r.u32().ok_or(EINVAL)?;
    let state = fids.remove(&fid).ok_or(EBADF)?;
    if state.path == root {
        return Err(EACCES);
    }
    if let Some(parent) = state.path.parent() {
        ensure_confined_dir(root, parent)?;
    } else {
        return Err(EACCES);
    }
    let meta = fs::symlink_metadata(&state.path).map_err(io_to_errno)?;
    if meta.is_dir() {
        fs::remove_dir(&state.path).map_err(io_to_errno)?;
    } else {
        fs::remove_file(&state.path).map_err(io_to_errno)?;
    }
    Ok((P9_TREMOVE + 1, Vec::new()))
}

fn ensure_confined_dir(root: &Path, dir: &Path) -> Result<PathBuf, u32> {
    let meta = fs::symlink_metadata(dir).map_err(io_to_errno)?;
    if meta.file_type().is_symlink() {
        return Err(EACCES);
    }
    if !meta.is_dir() {
        return Err(ENOTDIR);
    }
    let canon = fs::canonicalize(dir).map_err(io_to_errno)?;
    if !canon.starts_with(root) {
        return Err(EACCES);
    }
    Ok(canon)
}

fn ensure_confined_existing(root: &Path, path: &Path) -> Result<fs::Metadata, u32> {
    let meta = fs::symlink_metadata(path).map_err(io_to_errno)?;
    if let Some(parent) = path.parent() {
        if path != root {
            ensure_confined_dir(root, parent)?;
        }
    }
    if meta.file_type().is_symlink() {
        let canon = fs::canonicalize(path).map_err(io_to_errno)?;
        if !canon.starts_with(root) {
            return Err(EACCES);
        }
        return fs::metadata(canon).map_err(io_to_errno);
    }
    Ok(meta)
}

fn is_confined_symlink_target(root: &Path, parent: &Path, symtgt: &str) -> bool {
    use std::path::Component;
    if Path::new(symtgt).is_absolute()
        || symtgt.starts_with('/')
        || symtgt.starts_with('\\')
        || symtgt.as_bytes().get(1) == Some(&b':')
    {
        return false;
    }
    let Ok(canon_parent) = fs::canonicalize(parent) else {
        return false;
    };
    let Ok(rel_parent) = canon_parent.strip_prefix(root) else {
        return false;
    };
    let mut depth = rel_parent.components().count() as isize;
    for comp in Path::new(symtgt).components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(_) => depth += 1,
            Component::ParentDir => {
                depth -= 1;
                if depth < 0 {
                    return false;
                }
            }
            Component::RootDir | Component::Prefix(_) => return false,
        }
    }
    true
}

fn is_valid_child_name(name: &str) -> bool {
    !name.is_empty()
        && name != "."
        && name != ".."
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains('\0')
}

fn safe_join_component(root: &Path, base: &Path, comp: &str) -> Result<PathBuf, u32> {
    let canon_base = ensure_confined_dir(root, base)?;
    if comp == "." || comp.is_empty() {
        return Ok(canon_base);
    }
    if comp == ".." {
        if canon_base == root {
            return Ok(root.to_path_buf());
        }
        let parent = canon_base.parent().unwrap_or(root);
        return ensure_confined_dir(root, parent);
    }
    if !is_valid_child_name(comp) {
        return Err(EINVAL);
    }
    Ok(canon_base.join(comp))
}

fn path_qid(path: &Path) -> Result<[u8; 13], u32> {
    let meta = fs::symlink_metadata(path).map_err(io_to_errno)?;
    Ok(meta_qid(path, &meta))
}

fn meta_qid(path: &Path, meta: &fs::Metadata) -> [u8; 13] {
    let qtype = if meta.is_dir() {
        0x80u8
    } else if meta.file_type().is_symlink() {
        0x02u8
    } else {
        0x00u8
    };
    // FNV-1a 64-bit hash of path for stable inode-like QID path across platforms.
    let mut hash = 0xCBF2_9CE4_8422_2325u64;
    for &b in path.to_string_lossy().as_bytes() {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0100_0000_01B3);
    }
    let mut q = [0u8; 13];
    q[0] = qtype;
    q[1..5].copy_from_slice(&0u32.to_le_bytes());
    q[5..13].copy_from_slice(&hash.to_le_bytes());
    q
}

fn io_to_errno(err: io::Error) -> u32 {
    match err.kind() {
        io::ErrorKind::NotFound => ENOENT,
        io::ErrorKind::PermissionDenied => EACCES,
        io::ErrorKind::AlreadyExists => EEXIST,
        io::ErrorKind::InvalidInput => EINVAL,
        _ => {
            let msg = err.to_string().to_lowercase();
            if msg.contains("not empty") || msg.contains("directory not empty") {
                ENOTEMPTY
            } else {
                EIO
            }
        }
    }
}

fn push_str(out: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    out.extend_from_slice(&(b.len() as u16).to_le_bytes());
    out.extend_from_slice(b);
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn u16(&mut self) -> Option<u16> {
        let s = self.bytes(2)?;
        Some(u16::from_le_bytes([s[0], s[1]]))
    }
    fn u32(&mut self) -> Option<u32> {
        let s = self.bytes(4)?;
        Some(u32::from_le_bytes(s.try_into().unwrap()))
    }
    fn u64(&mut self) -> Option<u64> {
        let s = self.bytes(8)?;
        Some(u64::from_le_bytes(s.try_into().unwrap()))
    }
    fn bytes(&mut self, len: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(len)?;
        let s = self.buf.get(self.pos..end)?;
        self.pos = end;
        Some(s)
    }
    fn str(&mut self) -> Option<&'a str> {
        let len = self.u16()? as usize;
        let b = self.bytes(len)?;
        std::str::from_utf8(b).ok()
    }
}
