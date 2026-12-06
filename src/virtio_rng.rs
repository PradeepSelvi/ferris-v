//! VirtIO-MMIO v2 Entropy Source (`virtio-rng`, Device ID 4) mapped at `0x1000_2000`.

use std::time::{SystemTime, UNIX_EPOCH};

use crate::virtq::{write_slice_mut, VirtioMmio, VIRTIO_F_VERSION_1};

const VIRTIO_DEVICE_RNG: u32 = 4;

/// VirtIO-MMIO entropy device providing non-blocking randomness to the guest kernel.
#[derive(Debug, Clone)]
pub struct VirtioRng {
    pub mmio: VirtioMmio,
    prng_state: u64,
    deterministic: bool,
}

impl Default for VirtioRng {
    fn default() -> Self {
        Self::new()
    }
}

impl VirtioRng {
    /// Creates an attached `virtio-rng` backed by host OS CSPRNG (with monotonic fallback).
    pub fn new() -> Self {
        Self {
            mmio: VirtioMmio::new(true),
            prng_state: seed_from_time(),
            deterministic: false,
        }
    }

    /// Creates an unattached RNG slot (`DeviceID = 0`, e.g., for `Mini` machine profile).
    pub fn empty() -> Self {
        Self {
            mmio: VirtioMmio::new(false),
            prng_state: 0,
            deterministic: false,
        }
    }

    /// Creates an attached `virtio-rng` using a reproducible SplitMix64 seed (for tests).
    pub fn with_seed(seed: u64) -> Self {
        Self {
            mmio: VirtioMmio::new(true),
            prng_state: seed ^ 0x9E37_79B9_7F4A_7C15,
            deterministic: true,
        }
    }

    #[inline]
    pub fn irq_pending(&self) -> bool {
        self.mmio.irq_pending()
    }

    pub fn read8(&self, offset: u32) -> u8 {
        let word = self.read32(offset & !3);
        ((word >> ((offset & 3) * 8)) & 0xFF) as u8
    }

    pub fn read16(&self, offset: u32) -> u16 {
        let word = self.read32(offset & !3);
        ((word >> ((offset & 2) * 8)) & 0xFFFF) as u16
    }

    pub fn write8(&mut self, offset: u32, val: u8, ram: &mut [u8]) -> bool {
        self.write8_with(offset, val, ram, |dst, prng, det| {
            fill_entropy(dst, prng, det)
        })
    }

    pub fn write8_with<F>(&mut self, offset: u32, val: u8, ram: &mut [u8], fill_fn: F) -> bool
    where
        F: FnMut(&mut [u8], &mut u64, bool),
    {
        let aligned = offset & !3;
        let shift = (offset & 3) * 8;
        let updated = (self.read32(aligned) & !(0xFFu32 << shift)) | ((val as u32) << shift);
        self.write32_with(aligned, updated, ram, fill_fn)
    }

    pub fn write16(&mut self, offset: u32, val: u16, ram: &mut [u8]) -> bool {
        self.write16_with(offset, val, ram, |dst, prng, det| {
            fill_entropy(dst, prng, det)
        })
    }

    pub fn write16_with<F>(&mut self, offset: u32, val: u16, ram: &mut [u8], fill_fn: F) -> bool
    where
        F: FnMut(&mut [u8], &mut u64, bool),
    {
        let aligned = offset & !3;
        let shift = (offset & 2) * 8;
        let updated = (self.read32(aligned) & !(0xFFFFu32 << shift)) | ((val as u32) << shift);
        self.write32_with(aligned, updated, ram, fill_fn)
    }

    pub fn read32(&self, offset: u32) -> u32 {
        self.mmio
            .read_common(VIRTIO_DEVICE_RNG, 0, VIRTIO_F_VERSION_1, 0, offset)
    }

    pub fn write32(&mut self, offset: u32, val: u32, ram: &mut [u8]) -> bool {
        self.write32_with(offset, val, ram, |dst, prng, det| {
            fill_entropy(dst, prng, det)
        })
    }

    /// Writes a 32-bit `virtio-rng` MMIO register using custom entropy source `fill_fn` (for record/replay).
    pub fn write32_with<F>(&mut self, offset: u32, val: u32, ram: &mut [u8], mut fill_fn: F) -> bool
    where
        F: FnMut(&mut [u8], &mut u64, bool),
    {
        if self.mmio.write_common(offset, val) {
            let prng = &mut self.prng_state;
            let deterministic = self.deterministic;
            return self.mmio.process_avail(ram, |r, segs| {
                let mut total = 0u32;
                for &(pa, len, is_write) in segs {
                    if !is_write || len == 0 {
                        continue;
                    }
                    if let Some(dst) = write_slice_mut(r, pa, len) {
                        fill_fn(dst, prng, deterministic);
                        total = total.saturating_add(len as u32);
                    }
                }
                total
            });
        }
        false
    }
}

/// Fills `dst` with host OS entropy (or deterministic PRNG when configured).
pub fn fill_entropy(dst: &mut [u8], prng_state: &mut u64, deterministic: bool) {
    if !deterministic && fill_os_random(dst) {
        return;
    }
    for chunk in dst.chunks_mut(8) {
        *prng_state = prng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *prng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let bytes = z.to_le_bytes();
        chunk.copy_from_slice(&bytes[..chunk.len()]);
    }
}

fn fill_os_random(dst: &mut [u8]) -> bool {
    #[cfg(windows)]
    {
        #[link(name = "bcrypt")]
        extern "system" {
            fn BCryptGenRandom(
                hAlgorithm: usize,
                pbBuffer: *mut u8,
                cbBuffer: u32,
                dwFlags: u32,
            ) -> i32;
        }
        const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;
        if let Ok(len) = u32::try_from(dst.len()) {
            let status = unsafe {
                BCryptGenRandom(0, dst.as_mut_ptr(), len, BCRYPT_USE_SYSTEM_PREFERRED_RNG)
            };
            if status == 0 {
                return true;
            }
        }
        false
    }
    #[cfg(unix)]
    {
        use std::io::Read;
        if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
            return f.read_exact(dst).is_ok();
        }
        false
    }
    #[cfg(not(any(windows, unix)))]
    {
        let _ = dst;
        false
    }
}

fn seed_from_time() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0xCAFE_BABE_1234_5678)
}
