//! Core Local Interruptor (CLINT) implementing `msip`, `mtime`, and `mtimecmp`.

/// Memory-mapped Core Local Interruptor (SiFive / `mini-rv32ima` layout).
#[derive(Debug, Clone)]
pub struct Clint {
    pub msip: u32,
    pub mtime: u64,
    pub mtimecmp: u64,
}

impl Default for Clint {
    fn default() -> Self {
        Self::new()
    }
}

impl Clint {
    /// Creates a new CLINT with `mtime = 0` and `mtimecmp = u64::MAX` so timer interrupts
    /// remain deasserted until programmed by guest software.
    pub fn new() -> Self {
        Self {
            msip: 0,
            mtime: 0,
            mtimecmp: u64::MAX,
        }
    }

    /// Advances the free-running timer counter by `ticks`.
    #[inline(always)]
    pub fn tick(&mut self, ticks: u64) {
        self.mtime = self.mtime.wrapping_add(ticks);
    }

    /// Returns `true` when the Machine Timer Interrupt (`MTIP`) line is asserted.
    #[inline(always)]
    pub fn timer_pending(&self) -> bool {
        self.mtime >= self.mtimecmp
    }

    /// Returns `true` when the Machine Software Interrupt (`MSIP`) line is asserted.
    #[inline(always)]
    pub fn software_pending(&self) -> bool {
        (self.msip & 1) != 0
    }

    /// Reads an aligned 32-bit CLINT register at `offset` relative to `CLINT_BASE`.
    pub fn read32(&self, offset: u32) -> u32 {
        match offset {
            0x0000 => self.msip & 1,
            0x4000 => self.mtimecmp as u32,
            0x4004 => (self.mtimecmp >> 32) as u32,
            0xBFF8 => self.mtime as u32,
            0xBFFC => (self.mtime >> 32) as u32,
            _ => 0,
        }
    }

    /// Writes an aligned 32-bit CLINT register at `offset` relative to `CLINT_BASE`.
    pub fn write32(&mut self, offset: u32, val: u32) {
        match offset {
            0x0000 => self.msip = val & 1,
            0x4000 => {
                self.mtimecmp = (self.mtimecmp & 0xFFFF_FFFF_0000_0000) | (val as u64);
            }
            0x4004 => {
                self.mtimecmp = (self.mtimecmp & 0x0000_0000_FFFF_FFFF) | ((val as u64) << 32);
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
