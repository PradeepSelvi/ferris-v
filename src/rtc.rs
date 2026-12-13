//! Google Goldfish Real-Time Clock (`google,goldfish-rtc`) mapped at `0x0010_1000`.

use std::time::{SystemTime, UNIX_EPOCH};

/// Emulates a Goldfish 64-bit nanosecond RTC with alarm interrupt support.
#[derive(Debug, Clone)]
pub struct GoldfishRtc {
    /// Offset applied on top of host `SystemTime` when guest writes `TIME_LOW`/`TIME_HIGH`.
    pub offset_ns: i64,
    pub alarm_ns: u64,
    pub alarm_armed: bool,
    pub irq_enabled: bool,
    pub irq_status: bool,
    latched_high: u32,
    pending_high: u32,
}

impl Default for GoldfishRtc {
    fn default() -> Self {
        Self::new()
    }
}

impl GoldfishRtc {
    pub fn new() -> Self {
        Self {
            offset_ns: 0,
            alarm_ns: 0,
            alarm_armed: false,
            irq_enabled: false,
            irq_status: false,
            latched_high: 0,
            pending_high: 0,
        }
    }

    /// Reads current host wall-clock nanoseconds since Unix epoch.
    pub fn host_ns() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos().min(u64::MAX as u128) as u64)
            .unwrap_or(0)
    }

    /// Current guest wall-clock time in nanoseconds since the Unix epoch.
    pub fn current_ns(&self) -> u64 {
        Self::host_ns().wrapping_add_signed(self.offset_ns)
    }

    /// Returns whether an aligned RTC register offset needs host wall-clock time.
    #[inline(always)]
    pub fn offset_needs_host_ns(&self, offset: u32) -> bool {
        let aligned = offset & !3;
        aligned == 0x00 || (aligned == 0x18 && self.alarm_armed)
    }

    /// Updates alarm status against supplied `host_ns` and returns IRQ assertion state.
    #[inline]
    pub fn irq_pending_at(&mut self, host_ns: u64) -> bool {
        if self.alarm_armed && host_ns.wrapping_add_signed(self.offset_ns) >= self.alarm_ns {
            self.irq_status = true;
            self.alarm_armed = false;
        }
        self.irq_enabled && self.irq_status
    }

    /// Updates alarm status against current wall-clock time and returns IRQ assertion state.
    #[inline]
    pub fn irq_pending(&mut self) -> bool {
        if self.alarm_armed {
            let now = Self::host_ns();
            return self.irq_pending_at(now);
        }
        self.irq_enabled && self.irq_status
    }

    pub fn read32(&mut self, offset: u32) -> u32 {
        let now = if self.offset_needs_host_ns(offset) {
            Self::host_ns()
        } else {
            0
        };
        self.read32_at(offset, now)
    }

    /// Reads an aligned 32-bit RTC register using deterministic `host_ns`.
    pub fn read32_at(&mut self, offset: u32, host_ns: u64) -> u32 {
        match offset {
            0x00 => {
                let ns = host_ns.wrapping_add_signed(self.offset_ns);
                self.latched_high = (ns >> 32) as u32;
                ns as u32
            }
            0x04 => self.latched_high,
            0x08 => self.alarm_ns as u32,
            0x0C => (self.alarm_ns >> 32) as u32,
            0x10 => self.irq_enabled as u32,
            0x18 => {
                let _ = self.irq_pending_at(host_ns);
                self.alarm_armed as u32
            }
            _ => 0,
        }
    }

    pub fn write32(&mut self, offset: u32, val: u32) {
        let now = if offset == 0x00 { Self::host_ns() } else { 0 };
        self.write32_at(offset, val, now);
    }

    /// Writes an aligned 32-bit RTC register using deterministic `host_ns`.
    pub fn write32_at(&mut self, offset: u32, val: u32, host_ns: u64) {
        match offset {
            0x00 => {
                let target = ((self.pending_high as u64) << 32) | (val as u64);
                let host = host_ns as i128;
                let diff = (target as i128 - host).clamp(i64::MIN as i128, i64::MAX as i128);
                self.offset_ns = diff as i64;
            }
            0x04 => self.pending_high = val,
            0x08 => {
                self.alarm_ns = (self.alarm_ns & 0xFFFF_FFFF_0000_0000) | (val as u64);
                self.alarm_armed = true;
            }
            0x0C => {
                self.alarm_ns = (self.alarm_ns & 0x0000_0000_FFFF_FFFF) | ((val as u64) << 32);
            }
            0x10 => self.irq_enabled = (val & 1) != 0,
            0x14 => {
                self.alarm_armed = false;
                self.irq_status = false;
            }
            0x1C => self.irq_status = false,
            _ => {}
        }
    }

    pub fn read8(&mut self, offset: u32) -> u8 {
        let word = self.read32(offset & !3);
        ((word >> ((offset & 3) * 8)) & 0xFF) as u8
    }

    pub fn read8_at(&mut self, offset: u32, host_ns: u64) -> u8 {
        let word = self.read32_at(offset & !3, host_ns);
        ((word >> ((offset & 3) * 8)) & 0xFF) as u8
    }

    pub fn read16(&mut self, offset: u32) -> u16 {
        let word = self.read32(offset & !3);
        ((word >> ((offset & 2) * 8)) & 0xFFFF) as u16
    }

    pub fn read16_at(&mut self, offset: u32, host_ns: u64) -> u16 {
        let word = self.read32_at(offset & !3, host_ns);
        ((word >> ((offset & 2) * 8)) & 0xFFFF) as u16
    }

    pub fn write8(&mut self, offset: u32, val: u8) {
        let now = if self.offset_needs_host_ns(offset) {
            Self::host_ns()
        } else {
            0
        };
        self.write8_at(offset, val, now);
    }

    fn peek_reg32_at(&self, aligned: u32, host_ns: u64) -> u32 {
        match aligned {
            0x00 => host_ns.wrapping_add_signed(self.offset_ns) as u32,
            0x04 => self.pending_high,
            0x08 => self.alarm_ns as u32,
            0x0C => (self.alarm_ns >> 32) as u32,
            0x10 => self.irq_enabled as u32,
            _ => 0,
        }
    }

    pub fn write8_at(&mut self, offset: u32, val: u8, host_ns: u64) {
        let aligned = offset & !3;
        let shift = (offset & 3) * 8;
        let updated =
            (self.peek_reg32_at(aligned, host_ns) & !(0xFFu32 << shift)) | ((val as u32) << shift);
        self.write32_at(aligned, updated, host_ns);
    }

    pub fn write16(&mut self, offset: u32, val: u16) {
        let now = if self.offset_needs_host_ns(offset) {
            Self::host_ns()
        } else {
            0
        };
        self.write16_at(offset, val, now);
    }

    pub fn write16_at(&mut self, offset: u32, val: u16, host_ns: u64) {
        let aligned = offset & !3;
        let shift = (offset & 2) * 8;
        let updated = (self.peek_reg32_at(aligned, host_ns) & !(0xFFFFu32 << shift))
            | ((val as u32) << shift);
        self.write32_at(aligned, updated, host_ns);
    }
}
