//! Machine and Supervisor Control & Status Registers (CSRs) for RV32IMA/IMAC.

use crate::pmp::Pmp;

pub const MSTATUS_SIE: u32 = 1 << 1;
pub const MSTATUS_MIE: u32 = 1 << 3;
pub const MSTATUS_SPIE: u32 = 1 << 5;
pub const MSTATUS_MPIE: u32 = 1 << 7;
pub const MSTATUS_SPP: u32 = 1 << 8;
pub const MSTATUS_MPP_MASK: u32 = 3 << 11;
pub const MSTATUS_MPP_M: u32 = 3 << 11;
pub const MSTATUS_FS_MASK: u32 = 3 << 13;
pub const MSTATUS_FS_DIRTY: u32 = 3 << 13;
pub const MSTATUS_MPRV: u32 = 1 << 17;
pub const MSTATUS_SUM: u32 = 1 << 18;
pub const MSTATUS_MXR: u32 = 1 << 19;
pub const MSTATUS_TVM: u32 = 1 << 20;
pub const MSTATUS_TW: u32 = 1 << 21;
pub const MSTATUS_TSR: u32 = 1 << 22;

/// `sstatus` exposes the supervisor-visible subset of `mstatus`.
pub const SSTATUS_MASK: u32 = MSTATUS_SIE
    | MSTATUS_SPIE
    | MSTATUS_SPP
    | (3 << 9)   // VS
    | (3 << 13)  // FS
    | (3 << 15)  // XS
    | MSTATUS_SUM
    | MSTATUS_MXR;

/// Writable `mstatus` bits across M/S/U modes.
pub const MSTATUS_WRITE_MASK: u32 = SSTATUS_MASK
    | MSTATUS_MIE
    | MSTATUS_MPIE
    | MSTATUS_MPP_MASK
    | MSTATUS_MPRV
    | MSTATUS_TVM
    | MSTATUS_TW
    | MSTATUS_TSR;

pub const MIE_SSIE: u32 = 1 << 1;
pub const MIE_MSIE: u32 = 1 << 3;
pub const MIE_STIE: u32 = 1 << 5;
pub const MIE_MTIE: u32 = 1 << 7;
pub const MIE_SEIE: u32 = 1 << 9;
pub const MIE_MEIE: u32 = 1 << 11;

pub const MIP_SSIP: u32 = 1 << 1;
pub const MIP_MSIP: u32 = 1 << 3;
pub const MIP_STIP: u32 = 1 << 5;
pub const MIP_MTIP: u32 = 1 << 7;
pub const MIP_SEIP: u32 = 1 << 9;
pub const MIP_MEIP: u32 = 1 << 11;

pub const MIP_SW_WRITABLE: u32 = MIP_SSIP | MIP_STIP | MIP_SEIP;

pub const MENVCFGH_STCE: u32 = 1 << 31;

/// Number of hardware debug triggers implemented (`Sdtrig`).
pub const NUM_TRIGGERS: usize = 4;

/// Initial `tdata1` value: `type = 2` (`mcontrol`), `dmode = 0`, disabled.
pub const MCONTROL_RESET: u32 = 2 << 28;
pub const MCONTROL_WRITABLE_MASK: u32 = 0x0010_005F;
pub const MCONTROL_LOAD: u32 = 1 << 0;
pub const MCONTROL_STORE: u32 = 1 << 1;
pub const MCONTROL_EXEC: u32 = 1 << 2;

/// Architectural `misa` for RV32IMA+S+U: MXL=1, A (0), I (8), M (12), S (18), U (20).
pub const MISA_RV32IMA: u32 = 0x4014_1101;
/// Architectural `misa` with `C` (bit 2) enabled: RV32IMAC+S+U.
pub const MISA_RV32IMAC: u32 = 0x4014_1105;
pub const MISA_BIT_C: u32 = 1 << 2;
pub const MISA_BIT_D: u32 = 1 << 3;
pub const MISA_BIT_F: u32 = 1 << 5;

pub mod addr {
    // User / Floating-Point CSRs
    pub const FFLAGS: u32 = 0x001;
    pub const FRM: u32 = 0x002;
    pub const FCSR: u32 = 0x003;
    // Supervisor CSRs
    pub const SSTATUS: u32 = 0x100;
    pub const SIE: u32 = 0x104;
    pub const STVEC: u32 = 0x105;
    pub const SCOUNTEREN: u32 = 0x106;
    pub const SSCRATCH: u32 = 0x140;
    pub const SEPC: u32 = 0x141;
    pub const SCAUSE: u32 = 0x142;
    pub const STVAL: u32 = 0x143;
    pub const SIP: u32 = 0x144;
    pub const STIMECMP: u32 = 0x14D;
    pub const STIMECMPH: u32 = 0x15D;
    pub const SATP: u32 = 0x180;

    // Machine CSRs
    pub const MSTATUS: u32 = 0x300;
    pub const MISA: u32 = 0x301;
    pub const MEDELEG: u32 = 0x302;
    pub const MIDELEG: u32 = 0x303;
    pub const MIE: u32 = 0x304;
    pub const MTVEC: u32 = 0x305;
    pub const MCOUNTEREN: u32 = 0x306;
    pub const MENVCFG: u32 = 0x30A;
    pub const MSTATUSH: u32 = 0x310;
    pub const MENVCFGH: u32 = 0x31A;
    pub const MCOUNTINHIBIT: u32 = 0x320;
    pub const MSCRATCH: u32 = 0x340;
    pub const MEPC: u32 = 0x341;
    pub const MCAUSE: u32 = 0x342;
    pub const MTVAL: u32 = 0x343;
    pub const MIP: u32 = 0x344;
    pub const PMPCFG0: u32 = 0x3A0;
    pub const PMPCFG3: u32 = 0x3A3;
    pub const PMPADDR0: u32 = 0x3B0;
    pub const PMPADDR15: u32 = 0x3BF;

    pub const TSELECT: u32 = 0x7A0;
    pub const TDATA1: u32 = 0x7A1;
    pub const TDATA2: u32 = 0x7A2;
    pub const TDATA3: u32 = 0x7A3;
    pub const TINFO: u32 = 0x7A4;

    pub const MCYCLE: u32 = 0xB00;
    pub const MINSTRET: u32 = 0xB02;
    pub const MCYCLEH: u32 = 0xB80;
    pub const MINSTRETH: u32 = 0xB82;

    pub const CYCLE: u32 = 0xC00;
    pub const TIME: u32 = 0xC01;
    pub const INSTRET: u32 = 0xC02;
    pub const CYCLEH: u32 = 0xC80;
    pub const TIMEH: u32 = 0xC81;
    pub const INSTRETH: u32 = 0xC82;

    pub const MVENDORID: u32 = 0xF11;
    pub const MARCHID: u32 = 0xF12;
    pub const MIMPID: u32 = 0xF13;
    pub const MHARTID: u32 = 0xF14;
    pub const MCONFIGPTR: u32 = 0xF15;
}

/// Error returned when writing to an unimplemented or read-only CSR.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CsrWriteError;

/// Machine & Supervisor CSR register file.
#[derive(Debug, Clone)]
pub struct CsrFile {
    pub mstatus: u32,
    pub misa: u32,
    pub medeleg: u32,
    pub mideleg: u32,
    pub mie: u32,
    pub mtvec: u32,
    pub mcounteren: u32,
    pub mcountinhibit: u32,
    pub mscratch: u32,
    pub mepc: u32,
    pub mcause: u32,
    pub mtval: u32,
    pub mip: u32,
    pub hw_mip: u32,
    pub sw_mip: u32,

    pub stvec: u32,
    pub scounteren: u32,
    pub sscratch: u32,
    pub sepc: u32,
    pub scause: u32,
    pub stval: u32,
    pub satp: u32,
    pub menvcfg: u32,
    pub menvcfgh: u32,
    pub stimecmp: u64,

    pub tselect: u32,
    pub tdata1: [u32; NUM_TRIGGERS],
    pub tdata2: [u32; NUM_TRIGGERS],
    pub tdata3: [u32; NUM_TRIGGERS],
    pub triggers_enabled: bool,

    pub pmp: Pmp,
    pub fcsr: u32,
    pub mhartid: u32,
    pub ialign_mask: u32,
}

impl Default for CsrFile {
    fn default() -> Self {
        Self::new()
    }
}

impl CsrFile {
    /// Initializes CSRs at reset (M-mode, interrupts disabled, `misa = RV32IMA+S+U`).
    pub fn new() -> Self {
        Self {
            mstatus: MSTATUS_MPP_M,
            misa: MISA_RV32IMA,
            medeleg: 0,
            mideleg: 0,
            mie: 0,
            mtvec: 0,
            mcounteren: 0,
            mcountinhibit: 0,
            mscratch: 0,
            mepc: 0,
            mcause: 0,
            mtval: 0,
            mip: 0,
            hw_mip: 0,
            sw_mip: 0,
            stvec: 0,
            scounteren: 0,
            sscratch: 0,
            sepc: 0,
            scause: 0,
            stval: 0,
            satp: 0,
            menvcfg: 0,
            menvcfgh: 0,
            stimecmp: u64::MAX,
            tselect: 0,
            tdata1: [MCONTROL_RESET; NUM_TRIGGERS],
            tdata2: [0; NUM_TRIGGERS],
            tdata3: [0; NUM_TRIGGERS],
            triggers_enabled: false,
            pmp: Pmp::new(),
            fcsr: 0,
            mhartid: 0,
            ialign_mask: !0x3,
        }
    }

    /// Returns `true` if any active `Sdtrig` `mcontrol` trigger matches `priv_mode`, access
    /// `kind_bit` (`MCONTROL_EXEC`/`LOAD`/`STORE`), and exact byte/region `addr..addr+size`.
    #[inline(always)]
    pub fn match_trigger(&self, priv_mode: u8, kind_bit: u32, addr: u32, size: u32) -> bool {
        if !self.triggers_enabled {
            return false;
        }
        self.match_trigger_slow(priv_mode, kind_bit, addr, size)
    }

    #[cold]
    #[inline(never)]
    fn match_trigger_slow(&self, priv_mode: u8, kind_bit: u32, addr: u32, size: u32) -> bool {
        let priv_bit = match priv_mode {
            3 => 1 << 6,
            1 => 1 << 4,
            _ => 1 << 3,
        };
        let end = (addr as u64).saturating_add(size.max(1) as u64);
        for i in 0..NUM_TRIGGERS {
            let t1 = self.tdata1[i];
            if (t1 & priv_bit) != 0 && (t1 & kind_bit) != 0 {
                let target = self.tdata2[i] as u64;
                if target >= addr as u64 && target < end {
                    return true;
                }
            }
        }
        false
    }

    #[inline]
    pub fn update_triggers_enabled(&mut self) {
        self.triggers_enabled = self
            .tdata1
            .iter()
            .any(|&t| (t & 0x58) != 0 && (t & 0x07) != 0);
    }

    #[inline(always)]
    fn sd_bit(&self) -> u32 {
        let fs_dirty = (self.mstatus & MSTATUS_FS_MASK) == MSTATUS_FS_DIRTY;
        let xs_dirty = ((self.mstatus >> 15) & 0x3) == 0x3;
        let vs_dirty = ((self.mstatus >> 9) & 0x3) == 0x3;
        if fs_dirty || xs_dirty || vs_dirty {
            1u32 << 31
        } else {
            0
        }
    }

    /// Reads a CSR by 12-bit address, returning `None` if unimplemented.
    pub fn read(&self, csr: u32, mtime: u64, instret: u64) -> Option<u32> {
        match csr {
            addr::FFLAGS => Some(self.fcsr & 0x1F),
            addr::FRM => Some((self.fcsr >> 5) & 0x7),
            addr::FCSR => Some(self.fcsr & 0xFF),

            addr::SSTATUS => Some((self.mstatus & SSTATUS_MASK) | self.sd_bit()),
            addr::SIE => Some(self.mie & self.mideleg),
            addr::STVEC => Some(self.stvec),
            addr::SCOUNTEREN => Some(self.scounteren),
            addr::SSCRATCH => Some(self.sscratch),
            addr::SEPC => Some(self.sepc),
            addr::SCAUSE => Some(self.scause),
            addr::STVAL => Some(self.stval),
            addr::SIP => Some(self.mip & self.mideleg),
            addr::STIMECMP => Some(self.stimecmp as u32),
            addr::STIMECMPH => Some((self.stimecmp >> 32) as u32),
            addr::SATP => Some(self.satp),

            addr::MSTATUS => Some(self.mstatus | self.sd_bit()),
            addr::MISA => Some(self.misa),
            addr::MEDELEG => Some(self.medeleg),
            addr::MIDELEG => Some(self.mideleg),
            addr::MIE => Some(self.mie),
            addr::MTVEC => Some(self.mtvec),
            addr::MCOUNTEREN => Some(self.mcounteren),
            addr::MENVCFG => Some(self.menvcfg),
            addr::MENVCFGH => Some(self.menvcfgh),
            addr::MCOUNTINHIBIT => Some(self.mcountinhibit),
            addr::MSCRATCH => Some(self.mscratch),
            addr::MEPC => Some(self.mepc),
            addr::MCAUSE => Some(self.mcause),
            addr::MTVAL => Some(self.mtval),
            addr::MIP => Some(self.mip),
            addr::PMPCFG0..=addr::PMPCFG3 => {
                Some(self.pmp.read_cfg((csr - addr::PMPCFG0) as usize))
            }
            addr::PMPADDR0..=addr::PMPADDR15 => {
                Some(self.pmp.read_addr((csr - addr::PMPADDR0) as usize))
            }
            addr::TSELECT => Some(self.tselect),
            addr::TDATA1 => Some(self.tdata1.get(self.tselect as usize).copied().unwrap_or(0)),
            addr::TDATA2 => Some(self.tdata2.get(self.tselect as usize).copied().unwrap_or(0)),
            addr::TDATA3 => Some(self.tdata3.get(self.tselect as usize).copied().unwrap_or(0)),
            addr::TINFO => Some(if (self.tselect as usize) < NUM_TRIGGERS {
                1 << 2 // mcontrol (type = 2)
            } else {
                1 << 0 // no trigger at this tselect index
            }),

            addr::MCYCLE | addr::CYCLE => Some(instret as u32),
            addr::MCYCLEH | addr::CYCLEH => Some((instret >> 32) as u32),
            addr::TIME => Some(mtime as u32),
            addr::TIMEH => Some((mtime >> 32) as u32),
            addr::MINSTRET | addr::INSTRET => Some(instret as u32),
            addr::MINSTRETH | addr::INSTRETH => Some((instret >> 32) as u32),

            addr::MHARTID => Some(self.mhartid),
            addr::MVENDORID | addr::MARCHID | addr::MIMPID | addr::MCONFIGPTR | addr::MSTATUSH => {
                Some(0)
            }
            _ => None,
        }
    }

    /// Reads `csr`, applies write/set/clear semantics, and updates `self`.
    /// For `MIP`/`SIP`, bit set/clear only modifies the bits named in `set_mask`/`clear_mask`
    /// so external `hw_mip` lines (e.g. PLIC `SEIP`) are never latched into `sw_mip`.
    pub fn write(&mut self, csr: u32, val: u32) -> Result<(), CsrWriteError> {
        self.write_masked(csr, val, u32::MAX)
    }

    /// Performs a masked CSR update (`new_sw = (old_sw & !write_mask) | (val & write_mask)`).
    pub fn write_masked(
        &mut self,
        csr: u32,
        val: u32,
        write_mask: u32,
    ) -> Result<(), CsrWriteError> {
        // RISC-V spec: CSR[11:10] == 2'b11 encodes read-only CSRs.
        if (csr & 0xC00) == 0xC00 {
            return Err(CsrWriteError);
        }

        match csr {
            addr::SIP => {
                let mask = self.mideleg & MIP_SSIP & write_mask;
                self.sw_mip = (self.sw_mip & !mask) | (val & mask);
                self.mip = self.hw_mip | self.sw_mip;
                Ok(())
            }
            addr::MIP => {
                let sw_bits = if (self.menvcfgh & MENVCFGH_STCE) != 0 {
                    MIP_SSIP | MIP_SEIP
                } else {
                    MIP_SW_WRITABLE
                };
                let mask = sw_bits & write_mask;
                self.sw_mip = (self.sw_mip & !mask) | (val & mask);
                self.mip = self.hw_mip | self.sw_mip;
                Ok(())
            }
            _ => self.write_unmasked(csr, val),
        }
    }

    fn write_unmasked(&mut self, csr: u32, val: u32) -> Result<(), CsrWriteError> {
        match csr {
            addr::FFLAGS => {
                self.fcsr = (self.fcsr & !0x1F) | (val & 0x1F);
                self.mstatus |= MSTATUS_FS_DIRTY;
                Ok(())
            }
            addr::FRM => {
                self.fcsr = (self.fcsr & !0xE0) | ((val & 0x7) << 5);
                self.mstatus |= MSTATUS_FS_DIRTY;
                Ok(())
            }
            addr::FCSR => {
                self.fcsr = val & 0xFF;
                self.mstatus |= MSTATUS_FS_DIRTY;
                Ok(())
            }
            addr::SSTATUS => {
                self.mstatus = (self.mstatus & !SSTATUS_MASK) | (val & SSTATUS_MASK);
                Ok(())
            }
            addr::SIE => {
                let mask = self.mideleg & (MIE_SSIE | MIE_STIE | MIE_SEIE);
                self.mie = (self.mie & !mask) | (val & mask);
                Ok(())
            }
            addr::STVEC => {
                let mode = val & 0x3;
                let clamped = if mode <= 1 { mode } else { 0 };
                self.stvec = (val & !0x3) | clamped;
                Ok(())
            }
            addr::SCOUNTEREN => {
                self.scounteren = val;
                Ok(())
            }
            addr::SSCRATCH => {
                self.sscratch = val;
                Ok(())
            }
            addr::SEPC => {
                self.sepc = val & self.ialign_mask;
                Ok(())
            }
            addr::SCAUSE => {
                self.scause = val;
                Ok(())
            }
            addr::STVAL => {
                self.stval = val;
                Ok(())
            }
            addr::STIMECMP => {
                self.stimecmp = (self.stimecmp & 0xFFFF_FFFF_0000_0000) | (val as u64);
                Ok(())
            }
            addr::STIMECMPH => {
                self.stimecmp = (self.stimecmp & 0x0000_0000_FFFF_FFFF) | ((val as u64) << 32);
                Ok(())
            }
            addr::SATP => {
                // Modes 0 (Bare) and 1 (Sv32) are valid; store full ASID + PPN + MODE.
                self.satp = val;
                Ok(())
            }

            addr::MSTATUS => {
                // Clamp MPP (bits 12:11) to valid modes: 0 (U), 1 (S), or 3 (M); 2 is reserved.
                let raw_mpp = (val >> 11) & 0x3;
                let mpp = if raw_mpp == 2 { 0 } else { raw_mpp << 11 };
                self.mstatus = (val & (MSTATUS_WRITE_MASK & !MSTATUS_MPP_MASK)) | mpp;
                Ok(())
            }
            addr::MISA => Ok(()),
            addr::MEDELEG => {
                // Bit 11 (M-mode ecall) is never delegatable per RISC-V spec.
                self.medeleg = val & !(1 << 11);
                Ok(())
            }
            addr::MIDELEG => {
                self.mideleg = val & (MIP_SSIP | MIP_STIP | MIP_SEIP);
                Ok(())
            }
            addr::MIE => {
                self.mie = val & (MIE_SSIE | MIE_MSIE | MIE_STIE | MIE_MTIE | MIE_SEIE | MIE_MEIE);
                Ok(())
            }
            addr::MTVEC => {
                let mode = val & 0x3;
                let clamped_mode = if mode <= 1 { mode } else { 0 };
                self.mtvec = (val & !0x3) | clamped_mode;
                Ok(())
            }
            addr::MCOUNTEREN => {
                self.mcounteren = val;
                Ok(())
            }
            addr::MSTATUSH => Ok(()),
            addr::MENVCFG => {
                self.menvcfg = val;
                Ok(())
            }
            addr::MENVCFGH => {
                self.menvcfgh = val & MENVCFGH_STCE;
                Ok(())
            }
            addr::TSELECT => {
                self.tselect = val.min(NUM_TRIGGERS as u32);
                Ok(())
            }
            addr::TDATA1 => {
                let idx = self.tselect as usize;
                if idx < NUM_TRIGGERS {
                    let t = (val >> 28) & 0xF;
                    if t == 0 || t == 2 {
                        self.tdata1[idx] = MCONTROL_RESET | (val & MCONTROL_WRITABLE_MASK);
                        self.update_triggers_enabled();
                    }
                }
                Ok(())
            }
            addr::TDATA2 => {
                let idx = self.tselect as usize;
                if idx < NUM_TRIGGERS {
                    self.tdata2[idx] = val;
                }
                Ok(())
            }
            addr::TDATA3 => {
                let idx = self.tselect as usize;
                if idx < NUM_TRIGGERS {
                    self.tdata3[idx] = val;
                }
                Ok(())
            }
            addr::TINFO => Ok(()),
            addr::MCOUNTINHIBIT => {
                self.mcountinhibit = val & 0x5;
                Ok(())
            }
            addr::MSCRATCH => {
                self.mscratch = val;
                Ok(())
            }
            addr::MEPC => {
                self.mepc = val & self.ialign_mask;
                Ok(())
            }
            addr::MCAUSE => {
                self.mcause = val;
                Ok(())
            }
            addr::MTVAL => {
                self.mtval = val;
                Ok(())
            }
            addr::PMPCFG0..=addr::PMPCFG3 => {
                self.pmp.write_cfg((csr - addr::PMPCFG0) as usize, val);
                Ok(())
            }
            addr::PMPADDR0..=addr::PMPADDR15 => {
                self.pmp.write_addr((csr - addr::PMPADDR0) as usize, val);
                Ok(())
            }
            addr::MCYCLE | addr::MINSTRET | addr::MCYCLEH | addr::MINSTRETH => Ok(()),
            _ => Err(CsrWriteError),
        }
    }
}
