//! Virtual Display (`SimpleFB` + `VirtIO-GPU` 2D) and `VirtIO-Input` (keyboard/mouse) devices.

use std::collections::{HashMap, VecDeque};

use crate::virtq::{read_slice, write_slice, DescSeg, VirtioMmioMulti, VIRTIO_F_VERSION_1};

pub const DEFAULT_FB_WIDTH: u32 = 640;
pub const DEFAULT_FB_HEIGHT: u32 = 480;

pub const VIRTIO_GPU_DEVICE_ID: u32 = 16;
pub const VIRTIO_INPUT_DEVICE_ID: u32 = 18;

// VirtIO-GPU 2D commands & responses
const VIRTIO_GPU_CMD_GET_DISPLAY_INFO: u32 = 0x0100;
const VIRTIO_GPU_CMD_RESOURCE_CREATE_2D: u32 = 0x0101;
const VIRTIO_GPU_CMD_RESOURCE_UNREF: u32 = 0x0102;
const VIRTIO_GPU_CMD_SET_SCANOUT: u32 = 0x0103;
const VIRTIO_GPU_CMD_RESOURCE_FLUSH: u32 = 0x0104;
const VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D: u32 = 0x0105;
const VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING: u32 = 0x0106;
const VIRTIO_GPU_CMD_RESOURCE_DETACH_BACKING: u32 = 0x0107;
const VIRTIO_GPU_CMD_UPDATE_CURSOR: u32 = 0x0300;
const VIRTIO_GPU_CMD_MOVE_CURSOR: u32 = 0x0301;

const VIRTIO_GPU_RESP_OK_NODATA: u32 = 0x1100;
const VIRTIO_GPU_RESP_OK_DISPLAY_INFO: u32 = 0x1101;
const VIRTIO_GPU_RESP_ERR_UNSPEC: u32 = 0x1200;
const VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID: u32 = 0x1202;
const VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER: u32 = 0x1203;

// VirtIO-GPU formats
pub const VIRTIO_GPU_FORMAT_B8G8R8A8_UNORM: u32 = 1;
pub const VIRTIO_GPU_FORMAT_B8G8R8X8_UNORM: u32 = 2;
pub const VIRTIO_GPU_FORMAT_A8R8G8B8_UNORM: u32 = 3;
pub const VIRTIO_GPU_FORMAT_X8R8G8B8_UNORM: u32 = 4;
pub const VIRTIO_GPU_FORMAT_R8G8B8A8_UNORM: u32 = 67;
pub const VIRTIO_GPU_FORMAT_X8B8G8R8_UNORM: u32 = 68;
pub const VIRTIO_GPU_FORMAT_A8B8G8R8_UNORM: u32 = 121;
pub const VIRTIO_GPU_FORMAT_R8G8B8X8_UNORM: u32 = 134;

// VirtIO-Input config selectors & evdev constants
const VIRTIO_INPUT_CFG_UNSET: u8 = 0x00;
const VIRTIO_INPUT_CFG_ID_NAME: u8 = 0x01;
const VIRTIO_INPUT_CFG_ID_SERIAL: u8 = 0x02;
const VIRTIO_INPUT_CFG_ID_DEVIDS: u8 = 0x03;
const VIRTIO_INPUT_CFG_PROP_BITS: u8 = 0x10;
const VIRTIO_INPUT_CFG_EV_BITS: u8 = 0x11;
const VIRTIO_INPUT_CFG_ABS_INFO: u8 = 0x12;

pub const EV_SYN: u16 = 0x00;
pub const EV_KEY: u16 = 0x01;
pub const EV_REL: u16 = 0x02;
pub const SYN_REPORT: u16 = 0x00;
pub const REL_X: u16 = 0x00;
pub const REL_Y: u16 = 0x01;
pub const BTN_LEFT: u16 = 0x110;
pub const BTN_RIGHT: u16 = 0x111;

#[inline]
fn fmt_pixel_to_rgba(raw: [u8; 4], format: u32) -> [u8; 4] {
    match format {
        // Little-endian u32 0xAARRGGBB = bytes [B, G, R, A]
        VIRTIO_GPU_FORMAT_B8G8R8A8_UNORM => [raw[2], raw[1], raw[0], raw[3]],
        VIRTIO_GPU_FORMAT_B8G8R8X8_UNORM | VIRTIO_GPU_FORMAT_X8R8G8B8_UNORM => {
            [raw[2], raw[1], raw[0], 0xFF]
        }
        // ARGB bytes [A, R, G, B]
        VIRTIO_GPU_FORMAT_A8R8G8B8_UNORM => [raw[1], raw[2], raw[3], raw[0]],
        // RGBA bytes [R, G, B, A]
        VIRTIO_GPU_FORMAT_R8G8B8A8_UNORM | VIRTIO_GPU_FORMAT_A8B8G8R8_UNORM => raw,
        VIRTIO_GPU_FORMAT_R8G8B8X8_UNORM | VIRTIO_GPU_FORMAT_X8B8G8R8_UNORM => {
            [raw[0], raw[1], raw[2], 0xFF]
        }
        _ => [raw[2], raw[1], raw[0], 0xFF],
    }
}

/// Shared host-visible RGBA8888 display framebuffer fed by `SimpleFB` and `VirtIO-GPU`.
#[derive(Clone)]
pub struct DisplayState {
    pub enabled: bool,
    pub width: u32,
    pub height: u32,
    /// Host RGBA8888 pixel buffer (`[R, G, B, A]`) ready for `<canvas>` `ImageData`.
    pub fb: Vec<u8>,
    /// Guest little-endian `XRGB8888` backing bytes for `SimpleFB` read/write coherence.
    pub raw_fb: Vec<u8>,
    pub dirty_seq: u64,
    pub frames_flushed: u64,
}

impl Default for DisplayState {
    fn default() -> Self {
        Self::new(false, DEFAULT_FB_WIDTH, DEFAULT_FB_HEIGHT)
    }
}

impl DisplayState {
    pub fn new(enabled: bool, width: u32, height: u32) -> Self {
        let w = width.clamp(64, 1920);
        let h = height.clamp(64, 1080);
        let byte_len = if enabled {
            (w as usize) * (h as usize) * 4
        } else {
            0
        };
        let mut fb = vec![0u8; byte_len];
        for i in 0..(byte_len / 4) {
            let off = i * 4;
            fb[off] = 0x10;
            fb[off + 1] = 0x14;
            fb[off + 2] = 0x1C;
            fb[off + 3] = 0xFF;
        }
        Self {
            enabled,
            width: w,
            height: h,
            fb,
            raw_fb: vec![0u8; byte_len],
            dirty_seq: if enabled { 1 } else { 0 },
            frames_flushed: 0,
        }
    }

    pub fn enable(&mut self, width: u32, height: u32) {
        let w = width.clamp(64, 1920);
        let h = height.clamp(64, 1080);
        if self.enabled && self.width == w && self.height == h {
            return;
        }
        *self = Self::new(true, w, h);
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        self.raw_fb.len()
    }

    #[inline]
    fn sync_pixel(&mut self, px_idx: usize) {
        let off = px_idx * 4;
        if off + 4 <= self.raw_fb.len() {
            // SimpleFB standard `a8r8g8b8` / `x8r8g8b8` on little-endian: [B, G, R, A]
            let b = self.raw_fb[off];
            let g = self.raw_fb[off + 1];
            let r = self.raw_fb[off + 2];
            self.fb[off] = r;
            self.fb[off + 1] = g;
            self.fb[off + 2] = b;
            self.fb[off + 3] = 0xFF;
        }
    }

    pub fn simplefb_read8(&self, offset: u32) -> u8 {
        self.raw_fb.get(offset as usize).copied().unwrap_or(0)
    }

    pub fn simplefb_read16(&self, offset: u32) -> u16 {
        let idx = offset as usize;
        if idx + 2 <= self.raw_fb.len() {
            u16::from_le_bytes([self.raw_fb[idx], self.raw_fb[idx + 1]])
        } else {
            0
        }
    }

    pub fn simplefb_read32(&self, offset: u32) -> u32 {
        let idx = offset as usize;
        if idx + 4 <= self.raw_fb.len() {
            u32::from_le_bytes(self.raw_fb[idx..idx + 4].try_into().unwrap())
        } else {
            0
        }
    }

    pub fn simplefb_read64(&self, offset: u32) -> u64 {
        let idx = offset as usize;
        if idx + 8 <= self.raw_fb.len() {
            u64::from_le_bytes(self.raw_fb[idx..idx + 8].try_into().unwrap())
        } else {
            0
        }
    }

    pub fn simplefb_write8(&mut self, offset: u32, val: u8) {
        let idx = offset as usize;
        if idx < self.raw_fb.len() {
            self.raw_fb[idx] = val;
            self.sync_pixel(idx / 4);
            self.dirty_seq = self.dirty_seq.wrapping_add(1);
        }
    }

    pub fn simplefb_write16(&mut self, offset: u32, val: u16) {
        let idx = offset as usize;
        if idx + 2 <= self.raw_fb.len() {
            self.raw_fb[idx..idx + 2].copy_from_slice(&val.to_le_bytes());
            self.sync_pixel(idx / 4);
            self.sync_pixel((idx + 1) / 4);
            self.dirty_seq = self.dirty_seq.wrapping_add(1);
        }
    }

    pub fn simplefb_write32(&mut self, offset: u32, val: u32) {
        let idx = offset as usize;
        if idx + 4 <= self.raw_fb.len() {
            self.raw_fb[idx..idx + 4].copy_from_slice(&val.to_le_bytes());
            self.sync_pixel(idx / 4);
            if (idx & 3) != 0 {
                self.sync_pixel(idx.div_ceil(4));
            }
            self.dirty_seq = self.dirty_seq.wrapping_add(1);
        }
    }

    pub fn simplefb_write64(&mut self, offset: u32, val: u64) {
        self.simplefb_write32(offset, val as u32);
        self.simplefb_write32(offset.wrapping_add(4), (val >> 32) as u32);
    }
}

#[derive(Clone)]
struct GpuResource {
    format: u32,
    width: u32,
    height: u32,
    pixels: Vec<u8>,
    backing: Vec<(u64, u32)>,
}

/// VirtIO-MMIO v2 2D GPU (`0x1000_5000`, `DeviceID = 16`, PLIC IRQ 5).
pub struct VirtioGpu {
    pub mmio: VirtioMmioMulti<2>,
    resources: HashMap<u32, GpuResource>,
    scanout_res: u32,
    scanout_rect: (u32, u32, u32, u32),
    pub events_read: u32,
    pub cursor_x: u32,
    pub cursor_y: u32,
    pub cursor_res: u32,
}

impl Default for VirtioGpu {
    fn default() -> Self {
        Self::empty()
    }
}

const MAX_GPU_REQ_BYTES: usize = 16 * 1024 * 1024;
const MAX_GPU_RESOURCES: usize = 128;
const MAX_GPU_BACKING_BYTES: usize = 64 * 1024 * 1024;

impl VirtioGpu {
    pub fn empty() -> Self {
        Self {
            mmio: VirtioMmioMulti::new(false),
            resources: HashMap::new(),
            scanout_res: 0,
            scanout_rect: (0, 0, DEFAULT_FB_WIDTH, DEFAULT_FB_HEIGHT),
            events_read: 0,
            cursor_x: 0,
            cursor_y: 0,
            cursor_res: 0,
        }
    }

    pub fn attached() -> Self {
        Self {
            mmio: VirtioMmioMulti::new(true),
            resources: HashMap::new(),
            scanout_res: 0,
            scanout_rect: (0, 0, DEFAULT_FB_WIDTH, DEFAULT_FB_HEIGHT),
            events_read: 0,
            cursor_x: 0,
            cursor_y: 0,
            cursor_res: 0,
        }
    }

    #[inline]
    pub fn irq_pending(&self) -> bool {
        self.mmio.irq_pending()
    }

    pub fn read8(&self, offset: u32) -> u8 {
        let aligned = offset & !0x3;
        let shift = (offset & 0x3) * 8;
        ((self.read32(aligned) >> shift) & 0xFF) as u8
    }

    pub fn read16(&self, offset: u32) -> u16 {
        let b0 = self.read8(offset) as u16;
        let b1 = self.read8(offset + 1) as u16;
        b0 | (b1 << 8)
    }

    pub fn read32(&self, offset: u32) -> u32 {
        if !self.mmio.attached {
            return self.mmio.read_common(0, 0, 0, 0, offset);
        }
        match offset {
            0x100 => self.events_read,
            0x104 => 0,
            0x108 => 1, // num_scanouts
            0x10C => 0, // num_capsets
            _ => self
                .mmio
                .read_common(VIRTIO_GPU_DEVICE_ID, 0, VIRTIO_F_VERSION_1, 0, offset),
        }
    }

    pub fn write8(
        &mut self,
        offset: u32,
        val: u8,
        ram: &mut [u8],
        display: &mut DisplayState,
    ) -> bool {
        if (offset & 0x3) == 0 {
            self.write32(offset, val as u32, ram, display)
        } else {
            false
        }
    }

    pub fn write16(
        &mut self,
        offset: u32,
        val: u16,
        ram: &mut [u8],
        display: &mut DisplayState,
    ) -> bool {
        if (offset & 0x3) == 0 {
            self.write32(offset, val as u32, ram, display)
        } else {
            false
        }
    }

    pub fn write32(
        &mut self,
        offset: u32,
        val: u32,
        ram: &mut [u8],
        display: &mut DisplayState,
    ) -> bool {
        if !self.mmio.attached {
            return false;
        }
        if offset == 0x104 {
            self.events_read &= !val;
            return false;
        }
        let was_reset = offset == 0x070 && val == 0;
        let Some(kicked) = self.mmio.write_common(offset, val) else {
            if was_reset {
                self.resources.clear();
                self.scanout_res = 0;
                self.scanout_rect = (0, 0, 0, 0);
                self.cursor_x = 0;
                self.cursor_y = 0;
                self.cursor_res = 0;
                self.events_read = 0;
            }
            return false;
        };
        if kicked == 0 || kicked == 1 {
            let resources = &mut self.resources;
            let scanout_res = &mut self.scanout_res;
            let scanout_rect = &mut self.scanout_rect;
            let cursor_x = &mut self.cursor_x;
            let cursor_y = &mut self.cursor_y;
            let cursor_res = &mut self.cursor_res;
            return self.mmio.process_avail(kicked, ram, |ram, segs| {
                handle_gpu_cmd(
                    ram,
                    segs,
                    display,
                    resources,
                    scanout_res,
                    scanout_rect,
                    cursor_x,
                    cursor_y,
                    cursor_res,
                )
            });
        }
        false
    }
}

fn concat_segs(ram: &[u8], segs: &[DescSeg], writable: bool) -> Vec<u8> {
    let mut out = Vec::new();
    for &(pa, len, is_w) in segs {
        if is_w == writable {
            if out.len().saturating_add(len) > MAX_GPU_REQ_BYTES {
                break;
            }
            if let Some(s) = read_slice(ram, pa, len) {
                out.extend_from_slice(s);
            }
        }
    }
    out
}

fn write_resp_segs(ram: &mut [u8], segs: &[DescSeg], data: &[u8]) -> u32 {
    let mut off = 0usize;
    for &(pa, len, is_w) in segs {
        if is_w && off < data.len() {
            let chunk = len.min(data.len() - off);
            if write_slice(ram, pa, &data[off..off + chunk]) {
                off += chunk;
            }
        }
    }
    off as u32
}

#[inline]
fn le_u32(buf: &[u8], off: usize) -> u32 {
    off.checked_add(4)
        .and_then(|end| buf.get(off..end))
        .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        .unwrap_or(0)
}

#[inline]
fn le_u64(buf: &[u8], off: usize) -> u64 {
    off.checked_add(8)
        .and_then(|end| buf.get(off..end))
        .map(|s| u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
        .unwrap_or(0)
}

#[allow(clippy::too_many_arguments)]
fn handle_gpu_cmd(
    ram: &mut [u8],
    segs: &[DescSeg],
    display: &mut DisplayState,
    resources: &mut HashMap<u32, GpuResource>,
    scanout_res: &mut u32,
    scanout_rect: &mut (u32, u32, u32, u32),
    cursor_x: &mut u32,
    cursor_y: &mut u32,
    cursor_res: &mut u32,
) -> u32 {
    let req = concat_segs(ram, segs, false);
    if req.len() < 24 {
        return 0;
    }
    let cmd_type = le_u32(&req, 0);
    let mut resp = [0u8; 24];
    let mut resp_len = 24usize;
    let mut full_resp = Vec::new();
    let mut resp_type = VIRTIO_GPU_RESP_OK_NODATA;

    match cmd_type {
        VIRTIO_GPU_CMD_GET_DISPLAY_INFO => {
            resp_type = VIRTIO_GPU_RESP_OK_DISPLAY_INFO;
            resp_len = 24 + 16 * 24;
            full_resp.resize(resp_len, 0);
            full_resp[0..4].copy_from_slice(&resp_type.to_le_bytes());
            full_resp[4..24].copy_from_slice(&req[4..24]);
            // pmodes[0]: rect = (0, 0, width, height), enabled = 1
            full_resp[32..36].copy_from_slice(&display.width.to_le_bytes());
            full_resp[36..40].copy_from_slice(&display.height.to_le_bytes());
            full_resp[40..44].copy_from_slice(&1u32.to_le_bytes());
            return write_resp_segs(ram, segs, &full_resp);
        }
        VIRTIO_GPU_CMD_RESOURCE_CREATE_2D if req.len() >= 40 => {
            let resource_id = le_u32(&req, 24);
            let format = le_u32(&req, 28);
            let width = le_u32(&req, 32);
            let height = le_u32(&req, 36);
            if resource_id == 0
                || width == 0
                || height == 0
                || width > 4096
                || height > 4096
                || (!resources.contains_key(&resource_id) && resources.len() >= MAX_GPU_RESOURCES)
            {
                resp_type = VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER;
            } else {
                let bytes = (width as usize) * (height as usize) * 4;
                resources.insert(
                    resource_id,
                    GpuResource {
                        format,
                        width,
                        height,
                        pixels: vec![0u8; bytes],
                        backing: Vec::new(),
                    },
                );
            }
        }
        VIRTIO_GPU_CMD_RESOURCE_UNREF if req.len() >= 32 => {
            let resource_id = le_u32(&req, 24);
            resources.remove(&resource_id);
            if *scanout_res == resource_id {
                *scanout_res = 0;
            }
        }
        VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING if req.len() >= 32 => {
            let resource_id = le_u32(&req, 24);
            let max_in_req = (req.len() - 32) / 16;
            let nr_entries = (le_u32(&req, 28) as usize).min(max_in_req).min(1024);
            if let Some(res) = resources.get_mut(&resource_id) {
                res.backing.clear();
                for i in 0..nr_entries {
                    let eoff = 32 + i * 16;
                    res.backing
                        .push((le_u64(&req, eoff), le_u32(&req, eoff + 8)));
                }
            } else {
                resp_type = VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID;
            }
        }
        VIRTIO_GPU_CMD_RESOURCE_DETACH_BACKING if req.len() >= 28 => {
            let resource_id = le_u32(&req, 24);
            if let Some(res) = resources.get_mut(&resource_id) {
                res.backing.clear();
            } else {
                resp_type = VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID;
            }
        }
        VIRTIO_GPU_CMD_SET_SCANOUT if req.len() >= 48 => {
            let rx = le_u32(&req, 24);
            let ry = le_u32(&req, 28);
            let rw = le_u32(&req, 32);
            let rh = le_u32(&req, 36);
            let _scanout_id = le_u32(&req, 40);
            let resource_id = le_u32(&req, 44);
            if resource_id == 0 || resources.contains_key(&resource_id) {
                *scanout_res = resource_id;
                *scanout_rect = (rx, ry, rw, rh);
            } else {
                resp_type = VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID;
            }
        }
        VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D if req.len() >= 56 => {
            let rx = le_u32(&req, 24);
            let ry = le_u32(&req, 28);
            let rw = le_u32(&req, 32);
            let rh = le_u32(&req, 36);
            let offset = le_u64(&req, 40);
            let resource_id = le_u32(&req, 48);
            if let Some(res) = resources.get_mut(&resource_id) {
                // Flatten backing guest slices into resource buffer row by row with overflow/OOM guards.
                let stride = (res.width as usize).saturating_mul(4);
                let mut flat_backing = Vec::new();
                for &(pa, len) in &res.backing {
                    if let Ok(pa32) = u32::try_from(pa) {
                        if flat_backing.len().saturating_add(len as usize) > MAX_GPU_BACKING_BYTES {
                            break;
                        }
                        if let Some(s) = read_slice(ram, pa32, len as usize) {
                            flat_backing.extend_from_slice(s);
                        }
                    }
                }
                if let Ok(base_off) = usize::try_from(offset) {
                    let rx_off = (rx as usize).saturating_mul(4);
                    let cols = rw.min(res.width.saturating_sub(rx)) as usize;
                    let nbytes = cols.saturating_mul(4);
                    for row in 0..rh {
                        let dst_y = ry.saturating_add(row) as usize;
                        if dst_y >= res.height as usize {
                            break;
                        }
                        let Some(src_start) = (row as usize)
                            .checked_mul(stride)
                            .and_then(|r| base_off.checked_add(r))
                        else {
                            break;
                        };
                        let Some(src_end) = src_start.checked_add(nbytes) else {
                            break;
                        };
                        let Some(dst_start) = dst_y
                            .checked_mul(stride)
                            .and_then(|r| r.checked_add(rx_off))
                        else {
                            break;
                        };
                        let Some(dst_end) = dst_start.checked_add(nbytes) else {
                            break;
                        };
                        if src_end <= flat_backing.len() && dst_end <= res.pixels.len() {
                            res.pixels[dst_start..dst_end]
                                .copy_from_slice(&flat_backing[src_start..src_end]);
                        }
                    }
                }
            } else {
                resp_type = VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID;
            }
        }
        VIRTIO_GPU_CMD_RESOURCE_FLUSH if req.len() >= 44 => {
            let resource_id = le_u32(&req, 40);
            if *scanout_res == resource_id && resource_id != 0 {
                if let Some(res) = resources.get(&resource_id) {
                    if !display.enabled {
                        display.enable(res.width, res.height);
                    }
                    let copy_w = res.width.min(display.width) as usize;
                    let copy_h = res.height.min(display.height) as usize;
                    for y in 0..copy_h {
                        let srow = y * (res.width as usize) * 4;
                        let drow = y * (display.width as usize) * 4;
                        for x in 0..copy_w {
                            let s = srow + x * 4;
                            let d = drow + x * 4;
                            let px: [u8; 4] = res.pixels[s..s + 4].try_into().unwrap();
                            let rgba = fmt_pixel_to_rgba(px, res.format);
                            display.fb[d..d + 4].copy_from_slice(&rgba);
                        }
                    }
                    display.dirty_seq = display.dirty_seq.wrapping_add(1);
                    display.frames_flushed = display.frames_flushed.wrapping_add(1);
                }
            } else if !resources.contains_key(&resource_id) && resource_id != 0 {
                resp_type = VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID;
            }
        }
        VIRTIO_GPU_CMD_UPDATE_CURSOR | VIRTIO_GPU_CMD_MOVE_CURSOR if req.len() >= 56 => {
            *cursor_x = le_u32(&req, 28);
            *cursor_y = le_u32(&req, 32);
            *cursor_res = le_u32(&req, 48);
        }
        _ => {
            resp_type = VIRTIO_GPU_RESP_ERR_UNSPEC;
        }
    }

    resp[0..4].copy_from_slice(&resp_type.to_le_bytes());
    resp[4..24].copy_from_slice(&req[4..24]);
    write_resp_segs(ram, segs, &resp[..resp_len])
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VirtioInputEvent {
    pub type_: u16,
    pub code: u16,
    pub value: i32,
}

/// VirtIO-MMIO v2 Input device (`0x1000_6000`, `DeviceID = 18`, PLIC IRQ 6).
pub struct VirtioInput {
    pub mmio: VirtioMmioMulti<2>,
    pub select: u8,
    pub subsel: u8,
    pub pending: VecDeque<VirtioInputEvent>,
    pub total_events: u64,
}

impl Default for VirtioInput {
    fn default() -> Self {
        Self::empty()
    }
}

impl VirtioInput {
    pub fn empty() -> Self {
        Self {
            mmio: VirtioMmioMulti::new(false),
            select: 0,
            subsel: 0,
            pending: VecDeque::new(),
            total_events: 0,
        }
    }

    pub fn attached() -> Self {
        Self {
            mmio: VirtioMmioMulti::new(true),
            select: 0,
            subsel: 0,
            pending: VecDeque::new(),
            total_events: 0,
        }
    }

    #[inline]
    pub fn irq_pending(&self) -> bool {
        self.mmio.irq_pending()
    }

    pub fn push_key(&mut self, code: u16, down: bool) {
        if !self.mmio.attached {
            return;
        }
        self.pending.push_back(VirtioInputEvent {
            type_: EV_KEY,
            code,
            value: if down { 1 } else { 0 },
        });
        self.pending.push_back(VirtioInputEvent {
            type_: EV_SYN,
            code: SYN_REPORT,
            value: 0,
        });
        self.total_events += 1;
    }

    pub fn push_rel_mouse(&mut self, dx: i32, dy: i32, button: Option<(u16, bool)>) {
        if !self.mmio.attached {
            return;
        }
        if dx != 0 {
            self.pending.push_back(VirtioInputEvent {
                type_: EV_REL,
                code: REL_X,
                value: dx,
            });
        }
        if dy != 0 {
            self.pending.push_back(VirtioInputEvent {
                type_: EV_REL,
                code: REL_Y,
                value: dy,
            });
        }
        if let Some((btn, down)) = button {
            self.pending.push_back(VirtioInputEvent {
                type_: EV_KEY,
                code: btn,
                value: if down { 1 } else { 0 },
            });
        }
        self.pending.push_back(VirtioInputEvent {
            type_: EV_SYN,
            code: SYN_REPORT,
            value: 0,
        });
        self.total_events += 1;
    }

    fn config_bytes(&self) -> [u8; 136] {
        let mut buf = [0u8; 136];
        buf[0] = self.select;
        buf[1] = self.subsel;
        match self.select {
            VIRTIO_INPUT_CFG_UNSET => {}
            VIRTIO_INPUT_CFG_ID_NAME => {
                let s = b"ferris-v VirtIO Input";
                buf[2] = s.len() as u8;
                buf[8..8 + s.len()].copy_from_slice(s);
            }
            VIRTIO_INPUT_CFG_ID_SERIAL => {
                let s = b"ferrisv-0";
                buf[2] = s.len() as u8;
                buf[8..8 + s.len()].copy_from_slice(s);
            }
            VIRTIO_INPUT_CFG_ID_DEVIDS => {
                buf[2] = 8;
                buf[8..10].copy_from_slice(&0x06u16.to_le_bytes()); // BUS_VIRTUAL
                buf[10..12].copy_from_slice(&0x1AF4u16.to_le_bytes());
                buf[12..14].copy_from_slice(&0x0012u16.to_le_bytes());
                buf[14..16].copy_from_slice(&0x0001u16.to_le_bytes());
            }
            VIRTIO_INPUT_CFG_PROP_BITS => {
                buf[2] = 0;
            }
            VIRTIO_INPUT_CFG_EV_BITS => match self.subsel {
                0x00 => {
                    buf[2] = 1;
                    buf[8] = (1 << EV_SYN) | (1 << EV_KEY) | (1 << EV_REL);
                }
                0x01 => {
                    buf[2] = 40;
                    for b in &mut buf[8..48] {
                        *b = 0xFF;
                    }
                }
                0x02 => {
                    buf[2] = 1;
                    buf[8] = (1 << REL_X) | (1 << REL_Y);
                }
                _ => buf[2] = 0,
            },
            VIRTIO_INPUT_CFG_ABS_INFO => buf[2] = 0,
            _ => {}
        }
        buf
    }

    pub fn read8(&self, offset: u32) -> u8 {
        if self.mmio.attached && (0x100..0x188).contains(&offset) {
            return self.config_bytes()[(offset - 0x100) as usize];
        }
        let aligned = offset & !0x3;
        let shift = (offset & 0x3) * 8;
        ((self.read32(aligned) >> shift) & 0xFF) as u8
    }

    pub fn read16(&self, offset: u32) -> u16 {
        let b0 = self.read8(offset) as u16;
        let b1 = self.read8(offset + 1) as u16;
        b0 | (b1 << 8)
    }

    pub fn read32(&self, offset: u32) -> u32 {
        if !self.mmio.attached {
            return self.mmio.read_common(0, 0, 0, 0, offset);
        }
        if (0x100..0x188).contains(&offset) {
            let cfg = self.config_bytes();
            let base = (offset - 0x100) as usize;
            let mut bytes = [0u8; 4];
            for (i, b) in bytes.iter_mut().enumerate() {
                if base + i < cfg.len() {
                    *b = cfg[base + i];
                }
            }
            return u32::from_le_bytes(bytes);
        }
        self.mmio
            .read_common(VIRTIO_INPUT_DEVICE_ID, 0, VIRTIO_F_VERSION_1, 0, offset)
    }

    pub fn write8(&mut self, offset: u32, val: u8, ram: &mut [u8]) -> bool {
        if !self.mmio.attached {
            return false;
        }
        if offset == 0x100 {
            self.select = val;
            return false;
        }
        if offset == 0x101 {
            self.subsel = val;
            return false;
        }
        if (offset & 0x3) == 0 {
            return self.write32(offset, val as u32, ram);
        }
        false
    }

    pub fn write16(&mut self, offset: u32, val: u16, ram: &mut [u8]) -> bool {
        if !self.mmio.attached {
            return false;
        }
        if offset == 0x100 {
            self.select = (val & 0xFF) as u8;
            self.subsel = (val >> 8) as u8;
            return false;
        }
        if (offset & 0x3) == 0 {
            return self.write32(offset, val as u32, ram);
        }
        false
    }

    pub fn write32(&mut self, offset: u32, val: u32, ram: &mut [u8]) -> bool {
        if !self.mmio.attached {
            return false;
        }
        if offset == 0x100 {
            self.select = (val & 0xFF) as u8;
            self.subsel = ((val >> 8) & 0xFF) as u8;
            return false;
        }
        let Some(kicked) = self.mmio.write_common(offset, val) else {
            return false;
        };
        if kicked == 0 {
            return self.service(ram);
        } else if kicked == 1 {
            // Drain statusq notifications cleanly
            return self.mmio.process_avail(1, ram, |_ram, _segs| 0);
        }
        false
    }

    /// Delivers queued input events into available `eventq` descriptors.
    /// Returns `true` if DMA modified guest RAM.
    pub fn service(&mut self, ram: &mut [u8]) -> bool {
        if !self.mmio.attached || self.pending.is_empty() {
            return false;
        }
        let mut wrote = false;
        while !self.pending.is_empty() {
            let ev = *self.pending.front().unwrap();
            let mut pushed = false;
            let did = self.mmio.process_one(0, ram, |ram, segs| {
                let mut pkt = [0u8; 8];
                pkt[0..2].copy_from_slice(&ev.type_.to_le_bytes());
                pkt[2..4].copy_from_slice(&ev.code.to_le_bytes());
                pkt[4..8].copy_from_slice(&ev.value.to_le_bytes());
                for &(pa, len, is_w) in segs {
                    if is_w && len >= 8 && write_slice(ram, pa, &pkt) {
                        pushed = true;
                        return Some(8);
                    }
                }
                None
            });
            if did && pushed {
                self.pending.pop_front();
                wrote = true;
            } else {
                break;
            }
        }
        wrote
    }
}
