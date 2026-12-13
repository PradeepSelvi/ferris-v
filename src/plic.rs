//! Platform-Level Interrupt Controller (PLIC) supporting up to 8 harts (16 M/S contexts).

use crate::clint::MAX_HARTS;

pub const MAX_PLIC_CONTEXTS: usize = MAX_HARTS * 2;

/// 32-source, multi-context RISC-V PLIC (`2 * hart` M-mode, `2 * hart + 1` S-mode).
#[derive(Debug, Clone)]
pub struct Plic {
    priorities: [u32; 32],
    pending: u32,
    claimed: u32,
    enable: [u32; MAX_PLIC_CONTEXTS],
    threshold: [u32; MAX_PLIC_CONTEXTS],
    eip_cached: [bool; MAX_PLIC_CONTEXTS],
}

impl Default for Plic {
    fn default() -> Self {
        Self::new()
    }
}

impl Plic {
    /// Creates a reset PLIC with all interrupt sources disabled and priorities at 0.
    pub fn new() -> Self {
        Self {
            priorities: [0; 32],
            pending: 0,
            claimed: 0,
            enable: [0; MAX_PLIC_CONTEXTS],
            threshold: [0; MAX_PLIC_CONTEXTS],
            eip_cached: [false; MAX_PLIC_CONTEXTS],
        }
    }

    #[inline]
    fn refresh_cache(&mut self) {
        for ctx in 0..MAX_PLIC_CONTEXTS {
            self.eip_cached[ctx] = self.best_irq(ctx) != 0;
        }
    }

    /// Sets or clears a level-triggered interrupt source (`id` in `1..=31`).
    #[inline]
    pub fn set_source(&mut self, id: u32, asserted: bool) {
        if id == 0 || id >= 32 {
            return;
        }
        let bit = 1u32 << id;
        let old = (self.pending & bit) != 0;
        if asserted && (self.claimed & bit) == 0 {
            if !old {
                self.pending |= bit;
                self.refresh_cache();
            }
        } else if !asserted && old {
            self.pending &= !bit;
            self.refresh_cache();
        }
    }

    /// Returns `true` if context 0 (hart 0 M-mode) has an active pending external interrupt.
    #[inline(always)]
    pub fn meip(&self) -> bool {
        self.eip_cached[0]
    }

    /// Returns `true` if context 1 (hart 0 S-mode) has an active pending external interrupt.
    #[inline(always)]
    pub fn seip(&self) -> bool {
        self.eip_cached[1]
    }

    /// Returns `(meip, seip)` pending flags for `hart_id`.
    #[inline(always)]
    pub fn hart_eip(&self, hart_id: usize) -> (bool, bool) {
        let base = hart_id * 2;
        if base + 1 < MAX_PLIC_CONTEXTS {
            (self.eip_cached[base], self.eip_cached[base + 1])
        } else {
            (false, false)
        }
    }

    pub fn snapshot_raw(
        &self,
    ) -> (
        [u32; 32],
        u32,
        u32,
        [u32; MAX_PLIC_CONTEXTS],
        [u32; MAX_PLIC_CONTEXTS],
    ) {
        (
            self.priorities,
            self.pending,
            self.claimed,
            self.enable,
            self.threshold,
        )
    }

    pub fn restore_raw(
        &mut self,
        priorities: [u32; 32],
        pending: u32,
        claimed: u32,
        enable: [u32; MAX_PLIC_CONTEXTS],
        threshold: [u32; MAX_PLIC_CONTEXTS],
    ) {
        self.priorities = priorities;
        self.pending = pending;
        self.claimed = claimed;
        self.enable = enable;
        self.threshold = threshold;
        self.refresh_cache();
    }

    fn best_irq(&self, ctx: usize) -> u32 {
        let candidates = self.pending & !self.claimed & self.enable[ctx];
        if candidates == 0 {
            return 0;
        }
        let mut best_id = 0u32;
        let mut best_prio = self.threshold[ctx];
        for id in 1..32u32 {
            if (candidates & (1 << id)) != 0 && self.priorities[id as usize] > best_prio {
                best_prio = self.priorities[id as usize];
                best_id = id;
            }
        }
        best_id
    }

    /// Side-effect-free register read used for sub-word read-modify-write writes (no claim).
    fn peek32(&self, offset: u32) -> u32 {
        match offset {
            0x0004..=0x007C => {
                let id = (offset / 4) as usize;
                self.priorities[id]
            }
            0x1000 => self.pending,
            0x2000..=0x2FFF => {
                let rel = offset - 0x2000;
                if (rel & 0x7F) == 0 {
                    let ctx = (rel / 0x80) as usize;
                    self.enable.get(ctx).copied().unwrap_or(0)
                } else {
                    0
                }
            }
            0x20_0000..=0x2F_FFFF => {
                let rel = offset - 0x20_0000;
                let ctx = (rel / 0x1000) as usize;
                let reg = rel & 0xFFF;
                if reg == 0 && ctx < MAX_PLIC_CONTEXTS {
                    self.threshold[ctx]
                } else {
                    0
                }
            }
            _ => 0,
        }
    }

    /// Reads an aligned 32-bit PLIC register at `offset` relative to `PLIC_BASE`.
    pub fn read32(&mut self, offset: u32) -> u32 {
        if (0x20_0000..=0x2F_FFFF).contains(&offset) {
            let rel = offset - 0x20_0000;
            let ctx = (rel / 0x1000) as usize;
            let reg = rel & 0xFFF;
            if reg == 4 && ctx < MAX_PLIC_CONTEXTS {
                let id = self.best_irq(ctx);
                if id != 0 {
                    let bit = 1u32 << id;
                    self.pending &= !bit;
                    self.claimed |= bit;
                    self.refresh_cache();
                }
                return id;
            }
        }
        self.peek32(offset)
    }

    /// Writes an aligned 32-bit PLIC register at `offset` relative to `PLIC_BASE`.
    pub fn write32(&mut self, offset: u32, val: u32) {
        match offset {
            0x0004..=0x007C => {
                let id = (offset / 4) as usize;
                self.priorities[id] = val & 0x7;
            }
            0x2000..=0x2FFF => {
                let rel = offset - 0x2000;
                if (rel & 0x7F) == 0 {
                    let ctx = (rel / 0x80) as usize;
                    if let Some(slot) = self.enable.get_mut(ctx) {
                        *slot = val & !1;
                    }
                }
            }
            0x20_0000..=0x2F_FFFF => {
                let rel = offset - 0x20_0000;
                let ctx = (rel / 0x1000) as usize;
                let reg = rel & 0xFFF;
                if ctx < MAX_PLIC_CONTEXTS {
                    if reg == 0 {
                        self.threshold[ctx] = val & 0x7;
                    } else if reg == 4
                        && val > 0
                        && val < 32
                        && (self.enable[ctx] & (1u32 << val)) != 0
                    {
                        self.claimed &= !(1u32 << val);
                    }
                }
            }
            _ => return,
        }
        self.refresh_cache();
    }

    pub fn read8(&self, offset: u32) -> u8 {
        let word = self.peek32(offset & !3);
        ((word >> ((offset & 3) * 8)) & 0xFF) as u8
    }

    pub fn read16(&self, offset: u32) -> u16 {
        let word = self.peek32(offset & !3);
        ((word >> ((offset & 2) * 8)) & 0xFFFF) as u16
    }

    pub fn write8(&mut self, offset: u32, val: u8) {
        let aligned = offset & !3;
        let shift = (offset & 3) * 8;
        let updated = (self.peek32(aligned) & !(0xFFu32 << shift)) | ((val as u32) << shift);
        self.write32(aligned, updated);
    }

    pub fn write16(&mut self, offset: u32, val: u16) {
        let aligned = offset & !3;
        let shift = (offset & 2) * 8;
        let updated = (self.peek32(aligned) & !(0xFFFFu32 << shift)) | ((val as u32) << shift);
        self.write32(aligned, updated);
    }
}
