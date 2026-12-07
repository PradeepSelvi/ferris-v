//! RISC-V Physical Memory Protection (PMP) with 16 configurable regions.

use crate::mmu::AccessType;

pub const NUM_PMP: usize = 16;

const PMP_R: u8 = 1 << 0;
const PMP_W: u8 = 1 << 1;
const PMP_X: u8 = 1 << 2;
const PMP_A_MASK: u8 = 3 << 3;
const PMP_A_OFF: u8 = 0 << 3;
const PMP_A_TOR: u8 = 1 << 3;
const PMP_A_NA4: u8 = 2 << 3;
const PMP_A_NAPOT: u8 = 3 << 3;
const PMP_L: u8 = 1 << 7;

/// 16-region Physical Memory Protection unit (`pmpcfg0..3`, `pmpaddr0..15`).
#[derive(Debug, Clone)]
pub struct Pmp {
    pub cfg: [u8; NUM_PMP],
    pub addr: [u32; NUM_PMP],
    pub addr64: [u64; NUM_PMP],
    pub strict_unconfigured: bool,
    configured: bool,
    ranges: [(u64, u64); NUM_PMP],
}

impl Default for Pmp {
    fn default() -> Self {
        Self::new()
    }
}

impl Pmp {
    /// Creates a reset PMP unit with all 16 entries set to `OFF`.
    pub fn new() -> Self {
        Self {
            cfg: [0; NUM_PMP],
            addr: [0; NUM_PMP],
            addr64: [0; NUM_PMP],
            strict_unconfigured: false,
            configured: false,
            ranges: [(0, 0); NUM_PMP],
        }
    }

    /// Reads `pmpcfg[reg]` (`reg` in `0..4`).
    pub fn read_cfg(&self, reg: usize) -> u32 {
        let base = reg * 4;
        (self.cfg[base] as u32)
            | ((self.cfg[base + 1] as u32) << 8)
            | ((self.cfg[base + 2] as u32) << 16)
            | ((self.cfg[base + 3] as u32) << 24)
    }

    /// Writes `pmpcfg[reg]` (`reg` in `0..4`), honoring `L` lock bits and WARL masks.
    pub fn write_cfg(&mut self, reg: usize, val: u32) {
        let base = reg * 4;
        for i in 0..4 {
            let idx = base + i;
            if (self.cfg[idx] & PMP_L) != 0 {
                continue;
            }
            let mut byte = ((val >> (i * 8)) & 0x9F) as u8;
            // RISC-V spec: W=1, R=0 is reserved; clear R/W/X if W=1 & R=0 (WARL).
            if (byte & (PMP_R | PMP_W)) == PMP_W {
                byte &= !(PMP_R | PMP_W | PMP_X);
            }
            self.cfg[idx] = byte;
        }
        self.refresh_configured();
    }

    /// Recomputes cached `configured` flag and decoded `[lo, hi)` bounds after PMP CSR updates.
    pub fn refresh_configured(&mut self) {
        self.configured = false;
        for i in 0..NUM_PMP {
            let mode = self.cfg[i] & PMP_A_MASK;
            if mode == PMP_A_OFF {
                self.ranges[i] = (0, 0);
            } else {
                self.configured = true;
                self.ranges[i] = self.entry_range(i, mode);
            }
        }
    }

    /// Reads `pmpaddr[idx]` (`idx` in `0..16`).
    pub fn read_addr(&self, idx: usize) -> u32 {
        self.addr[idx]
    }

    /// Writes `pmpaddr[idx]` (`idx` in `0..16`), ignoring locked entries (or `i+1` locked `TOR`).
    pub fn write_addr(&mut self, idx: usize, val: u32) {
        if (self.cfg[idx] & PMP_L) != 0 {
            return;
        }
        if idx + 1 < NUM_PMP && (self.cfg[idx + 1] & (PMP_L | PMP_A_MASK)) == (PMP_L | PMP_A_TOR) {
            return;
        }
        self.addr[idx] = val;
        self.addr64[idx] = val as u64;
        self.refresh_configured();
    }

    /// Reads 64-bit `pmpcfg[reg]` (`reg` in `[0, 2]` on RV64).
    pub fn read_cfg64(&self, reg: usize) -> u64 {
        let base = if reg == 0 { 0 } else { 8 };
        let mut out = 0u64;
        for i in 0..8 {
            out |= (self.cfg[base + i] as u64) << (i * 8);
        }
        out
    }

    /// Writes 64-bit `pmpcfg[reg]` (`reg` in `[0, 2]` on RV64).
    pub fn write_cfg64(&mut self, reg: usize, val: u64) {
        let base = if reg == 0 { 0 } else { 8 };
        for i in 0..8 {
            let idx = base + i;
            if (self.cfg[idx] & PMP_L) != 0 {
                continue;
            }
            let mut byte = ((val >> (i * 8)) & 0x9F) as u8;
            if (byte & (PMP_R | PMP_W)) == PMP_W {
                byte &= !(PMP_R | PMP_W | PMP_X);
            }
            self.cfg[idx] = byte;
        }
        self.refresh_configured();
    }

    /// Reads RV64 `pmpaddr[idx]` (`idx` in `0..16`).
    pub fn read_addr64(&self, idx: usize) -> u64 {
        self.addr64[idx]
    }

    /// Writes RV64 `pmpaddr[idx]` (`idx` in `0..16`).
    pub fn write_addr64(&mut self, idx: usize, val: u64) {
        if (self.cfg[idx] & PMP_L) != 0 {
            return;
        }
        if idx + 1 < NUM_PMP && (self.cfg[idx + 1] & (PMP_L | PMP_A_MASK)) == (PMP_L | PMP_A_TOR) {
            return;
        }
        let masked = val & ((1u64 << 54) - 1);
        self.addr64[idx] = masked;
        self.addr[idx] = masked as u32;
        self.refresh_configured();
    }

    /// Returns `true` if any PMP region is enabled or strict unconfigured denial is active.
    #[inline(always)]
    pub fn is_active(&self) -> bool {
        self.configured || self.strict_unconfigured
    }

    /// Returns decoded `(cfg, lo, hi)` tuples for all 16 PMP entries (for debugger/UI inspection).
    pub fn decoded_entries(&self) -> [(u8, u64, u64); NUM_PMP] {
        let mut out = [(0u8, 0u64, 0u64); NUM_PMP];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = (self.cfg[i], self.ranges[i].0, self.ranges[i].1);
        }
        out
    }

    /// Checks whether a 32-bit physical access `[pa, pa + size)` is permitted in `priv_mode`.
    #[inline(always)]
    pub fn check(&self, pa: u32, size: u32, access: AccessType, priv_mode: u8) -> bool {
        if !self.is_active() {
            return true;
        }
        self.check_slow_u64(pa as u64, size as u64, access, priv_mode)
    }

    /// Checks whether a 64-bit physical access `[pa, pa + size)` is permitted in `priv_mode`.
    #[inline(always)]
    pub fn check_u64(&self, pa: u64, size: u64, access: AccessType, priv_mode: u8) -> bool {
        if !self.is_active() {
            return true;
        }
        self.check_slow_u64(pa, size, access, priv_mode)
    }

    #[inline]
    fn check_slow_u64(&self, start: u64, size: u64, access: AccessType, priv_mode: u8) -> bool {
        let end = start.saturating_add(size.max(1));

        for i in 0..NUM_PMP {
            let c = self.cfg[i];
            let mode = c & PMP_A_MASK;
            if mode == PMP_A_OFF {
                continue;
            }
            let (lo, hi) = self.ranges[i];
            if lo >= hi {
                continue;
            }
            // Any overlap selects this entry (lowest-numbered entry wins).
            let overlaps = start < hi && end > lo;
            if !overlaps {
                continue;
            }
            // Must be completely covered by the matching entry.
            if start < lo || end > hi {
                return false;
            }
            if priv_mode >= 3 && (c & PMP_L) == 0 {
                return true;
            }
            return match access {
                AccessType::Fetch => (c & PMP_X) != 0,
                AccessType::Load => (c & PMP_R) != 0,
                AccessType::Store => (c & PMP_W) != 0 && (c & PMP_R) != 0,
            };
        }

        // No entry matched: M-mode passes by default, S/U-mode fails.
        priv_mode >= 3
    }

    fn entry_range(&self, idx: usize, mode: u8) -> (u64, u64) {
        match mode {
            PMP_A_TOR => {
                let lo = if idx == 0 {
                    0
                } else {
                    self.addr64[idx - 1] << 2
                };
                let hi = self.addr64[idx] << 2;
                (lo, hi)
            }
            PMP_A_NA4 => {
                let lo = self.addr64[idx] << 2;
                (lo, lo + 4)
            }
            PMP_A_NAPOT => {
                let a = self.addr64[idx];
                if a == u32::MAX as u64 && self.addr[idx] as u64 == a {
                    return (0, u64::MAX);
                }
                if a >= ((1u64 << 54) - 1) {
                    return (0, u64::MAX);
                }
                let k = (!a).trailing_zeros();
                let grain = 1u64.checked_shl(k + 3).unwrap_or(u64::MAX);
                let mask = !((1u64 << (k + 1)) - 1);
                let lo = (a & mask) << 2;
                (lo, lo.saturating_add(grain))
            }
            _ => (0, 0),
        }
    }
}
