//! Core Local Interruptor (CLINT) implementing per-hart `msip`, `mtimecmp`, and shared `mtime`.

pub const MAX_HARTS: usize = 8;

/// Memory-mapped Core Local Interruptor (SiFive / QEMU `virt` & `mini-rv32ima` layout).
#[derive(Debug, Clone)]
pub struct Clint {
    pub msips: [u32; MAX_HARTS],
    pub mtime: u64,
    pub mtimecmps: [u64; MAX_HARTS],
}

impl Default for Clint {
    fn default() -> Self {
        Self::new()
    }
}

impl Clint {
    /// Creates a new CLINT with `mtime = 0` and all `mtimecmps = u64::MAX` so timer
    /// interrupts remain deasserted until programmed by guest software.
    pub fn new() -> Self {
        Self {
            msips: [0; MAX_HARTS],
            mtime: 0,
            mtimecmps: [u64::MAX; MAX_HARTS],
        }
    }

    /// Advances the free-running timer counter by `ticks`.
    #[inline(always)]
    pub fn tick(&mut self, ticks: u64) {
        self.mtime = self.mtime.wrapping_add(ticks);
    }

    /// Returns `true` when hart 0's Machine Timer Interrupt (`MTIP`) line is asserted.
    #[inline(always)]
    pub fn timer_pending(&self) -> bool {
        self.timer_pending_hart(0)
    }

    /// Returns `true` when `hart_id`'s Machine Timer Interrupt (`MTIP`) line is asserted.
    #[inline(always)]
    pub fn timer_pending_hart(&self, hart_id: usize) -> bool {
        self.mtimecmps
            .get(hart_id)
            .is_some_and(|&cmp| self.mtime >= cmp)
    }

    /// Returns `true` when hart 0's Machine Software Interrupt (`MSIP`) line is asserted.
    #[inline(always)]
    pub fn software_pending(&self) -> bool {
        self.software_pending_hart(0)
    }

    /// Returns `true` when `hart_id`'s Machine Software Interrupt (`MSIP`) line is asserted.
    #[inline(always)]
    pub fn software_pending_hart(&self, hart_id: usize) -> bool {
        self.msips.get(hart_id).is_some_and(|&v| (v & 1) != 0)
    }

    /// Earliest upcoming `mtimecmp` across active `0..num_harts` (used for `WFI` wait cap).
    pub fn next_deadline(&self, num_harts: usize) -> u64 {
        let count = num_harts.clamp(1, MAX_HARTS);
        let mut best = u64::MAX;
        for &cmp in &self.mtimecmps[..count] {
            if cmp < best {
                best = cmp;
            }
        }
        best
    }

    /// Reads an aligned 32-bit CLINT register at `offset` relative to `CLINT_BASE`.
    pub fn read32(&self, offset: u32) -> u32 {
        match offset {
            0x0000..=0x3FFC => {
                let hart = (offset / 4) as usize;
                self.msips.get(hart).map_or(0, |&v| v & 1)
            }
            0x4000..=0xBFF0 => {
                let rel = offset - 0x4000;
                let hart = (rel / 8) as usize;
                if let Some(&cmp) = self.mtimecmps.get(hart) {
                    if (rel & 4) == 0 {
                        cmp as u32
                    } else {
                        (cmp >> 32) as u32
                    }
                } else {
                    0
                }
            }
            0xBFF8 => self.mtime as u32,
            0xBFFC => (self.mtime >> 32) as u32,
            _ => 0,
        }
    }

    /// Writes an aligned 32-bit CLINT register at `offset` relative to `CLINT_BASE`.
    pub fn write32(&mut self, offset: u32, val: u32) {
        match offset {
            0x0000..=0x3FFC => {
                let hart = (offset / 4) as usize;
                if let Some(slot) = self.msips.get_mut(hart) {
                    *slot = val & 1;
                }
            }
            0x4000..=0xBFF0 => {
                let rel = offset - 0x4000;
                let hart = (rel / 8) as usize;
                if let Some(slot) = self.mtimecmps.get_mut(hart) {
                    if (rel & 4) == 0 {
                        *slot = (*slot & 0xFFFF_FFFF_0000_0000) | (val as u64);
                    } else {
                        *slot = (*slot & 0x0000_0000_FFFF_FFFF) | ((val as u64) << 32);
                    }
                }
            }
            0xBFF8 => {
                self.mtime = (self.mtime & 0xFFFF_FFFF_0000_0000) | (val as u64);
            }
            0xBFFC => {
                self.mtime = (self.mtime & 0x0000_0000_FFFF_FFFF) | ((val as u64) << 32);
            }
            _ => {}
        }
    }

    /// Reads a single byte from a CLINT register (supports sub-word MMIO accesses).
    pub fn read8(&self, offset: u32) -> u8 {
        let word = self.read32(offset & !3);
        let shift = (offset & 3) * 8;
        ((word >> shift) & 0xFF) as u8
    }

    /// Writes a single byte into a CLINT register (supports sub-word MMIO accesses).
    pub fn write8(&mut self, offset: u32, val: u8) {
        let aligned = offset & !3;
        let shift = (offset & 3) * 8;
        let mask = !(0xFFu32 << shift);
        let old = self.read32(aligned);
        let updated = (old & mask) | ((val as u32) << shift);
        self.write32(aligned, updated);
    }
}
