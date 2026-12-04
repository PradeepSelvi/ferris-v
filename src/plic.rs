//! Platform-Level Interrupt Controller (PLIC) supporting M-mode and S-mode contexts.

/// Minimal 32-source, 2-context (M-mode = 0, S-mode = 1) RISC-V PLIC.
#[derive(Debug, Clone)]
pub struct Plic {
    priorities: [u32; 32],
    pending: u32,
    claimed: u32,
    enable: [u32; 2],
    threshold: [u32; 2],
    meip_cached: bool,
    seip_cached: bool,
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
            enable: [0; 2],
            threshold: [0; 2],
            meip_cached: false,
            seip_cached: false,
        }
    }

    #[inline]
    fn refresh_cache(&mut self) {
        self.meip_cached = self.best_irq(0) != 0;
        self.seip_cached = self.best_irq(1) != 0;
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

    /// Returns `true` if context 0 (M-mode) has an active pending external interrupt.
    #[inline(always)]
    pub fn meip(&self) -> bool {
        self.meip_cached
    }

    /// Returns `true` if context 1 (S-mode) has an active pending external interrupt.
    #[inline(always)]
    pub fn seip(&self) -> bool {
        self.seip_cached
    }

    pub fn snapshot_raw(&self) -> ([u32; 32], u32, u32, [u32; 2], [u32; 2]) {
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
        enable: [u32; 2],
        threshold: [u32; 2],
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

    /// Reads an aligned 32-bit PLIC register at `offset` relative to `PLIC_BASE`.
    pub fn read32(&mut self, offset: u32) -> u32 {
        match offset {
            0x0000..=0x007C => {
                let id = (offset / 4) as usize;
                self.priorities[id]
            }
            0x1000 => self.pending,
            0x2000 => self.enable[0],
            0x2080 => self.enable[1],
            0x20_0000 => self.threshold[0],
            0x20_0004 => self.claim(0),
            0x20_1000 => self.threshold[1],
            0x20_1004 => self.claim(1),
            _ => 0,
        }
    }

    /// Writes an aligned 32-bit PLIC register at `offset` relative to `PLIC_BASE`.
    pub fn write32(&mut self, offset: u32, val: u32) {
        match offset {
            0x0004..=0x007C => {
                let id = (offset / 4) as usize;
                self.priorities[id] = val & 0x7;
            }
            0x2000 => self.enable[0] = val & !1,
            0x2080 => self.enable[1] = val & !1,
            0x20_0000 => self.threshold[0] = val & 0x7,
            0x20_0004 => self.complete(val),
            0x20_1000 => self.threshold[1] = val & 0x7,
            0x20_1004 => self.complete(val),
            _ => return,
        }
        self.refresh_cache();
    }

    /// Reads an 8-bit sub-word value from PLIC registers without side effects on non-claim reads.
    pub fn read8(&mut self, offset: u32) -> u8 {
        let word = self.read32(offset & !3);
        ((word >> ((offset & 3) * 8)) & 0xFF) as u8
    }

    /// Reads a 16-bit sub-word value from PLIC registers.
    pub fn read16(&mut self, offset: u32) -> u16 {
        let word = self.read32(offset & !3);
        ((word >> ((offset & 2) * 8)) & 0xFFFF) as u16
    }

    /// Writes an 8-bit sub-word value to PLIC registers without triggering phantom claims.
    pub fn write8(&mut self, offset: u32, val: u8) {
        let aligned = offset & !3;
        if aligned == 0x20_0004 || aligned == 0x20_1004 {
            self.write32(aligned, val as u32);
            return;
        }
        let shift = (offset & 3) * 8;
        let old = self.peek32(aligned);
        let updated = (old & !(0xFFu32 << shift)) | ((val as u32) << shift);
        self.write32(aligned, updated);
    }

    /// Writes a 16-bit sub-word value to PLIC registers without triggering phantom claims.
    pub fn write16(&mut self, offset: u32, val: u16) {
        let aligned = offset & !3;
        if aligned == 0x20_0004 || aligned == 0x20_1004 {
            self.write32(aligned, val as u32);
            return;
        }
        let shift = (offset & 2) * 8;
        let old = self.peek32(aligned);
        let updated = (old & !(0xFFFFu32 << shift)) | ((val as u32) << shift);
        self.write32(aligned, updated);
    }

    fn peek32(&self, offset: u32) -> u32 {
        match offset {
            0x0000..=0x007C => self.priorities[(offset / 4) as usize],
            0x1000 => self.pending,
            0x2000 => self.enable[0],
            0x2080 => self.enable[1],
            0x20_0000 => self.threshold[0],
            0x20_1000 => self.threshold[1],
            _ => 0,
        }
    }

    fn claim(&mut self, ctx: usize) -> u32 {
        let id = self.best_irq(ctx);
        if id != 0 {
            let bit = 1u32 << id;
            self.pending &= !bit;
            self.claimed |= bit;
            self.refresh_cache();
        }
        id
    }

    fn complete(&mut self, id: u32) {
        if id > 0 && id < 32 {
            self.claimed &= !(1u32 << id);
        }
    }
}
