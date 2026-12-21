//! Machine and Supervisor Control & Status Registers (CSRs) for RV64IMAFDC (`XLEN = 64`).

use crate::csr::{addr as csr_addr, CsrWriteError, MCONTROL_RESET, NUM_TRIGGERS};
use crate::pmp::Pmp;

pub const MSTATUS_SIE: u64 = 1 << 1;
pub const MSTATUS_MIE: u64 = 1 << 3;
pub const MSTATUS_SPIE: u64 = 1 << 5;
pub const MSTATUS_MPIE: u64 = 1 << 7;
pub const MSTATUS_SPP: u64 = 1 << 8;
pub const MSTATUS_MPP_MASK: u64 = 3 << 11;
pub const MSTATUS_MPP_M: u64 = 3 << 11;
pub const MSTATUS_FS_MASK: u64 = 3 << 13;
pub const MSTATUS_FS_DIRTY: u64 = 3 << 13;
pub const MSTATUS_MPRV: u64 = 1 << 17;
pub const MSTATUS_SUM: u64 = 1 << 18;
pub const MSTATUS_MXR: u64 = 1 << 19;
pub const MSTATUS_TVM: u64 = 1 << 20;
pub const MSTATUS_TW: u64 = 1 << 21;
pub const MSTATUS_TSR: u64 = 1 << 22;
pub const MSTATUS_UXL_MASK: u64 = 3u64 << 32;
pub const MSTATUS_UXL_64: u64 = 2u64 << 32;
pub const MSTATUS_SXL_MASK: u64 = 3u64 << 34;
pub const MSTATUS_SXL_64: u64 = 2u64 << 34;
pub const MSTATUS_SD: u64 = 1u64 << 63;

pub const SSTATUS_MASK: u64 = MSTATUS_SIE
    | MSTATUS_SPIE
    | MSTATUS_SPP
    | (3 << 9)   // VS
    | MSTATUS_FS_MASK
    | (3 << 15)  // XS
    | MSTATUS_SUM
    | MSTATUS_MXR
    | MSTATUS_UXL_MASK;

pub const MSTATUS_WRITE_MASK: u64 = (SSTATUS_MASK & !MSTATUS_UXL_MASK)
    | MSTATUS_MIE
    | MSTATUS_MPIE
    | MSTATUS_MPP_MASK
    | MSTATUS_MPRV
    | MSTATUS_TVM
    | MSTATUS_TW
    | MSTATUS_TSR;

pub const MENVCFG_STCE: u64 = 1u64 << 63;

/// `misa` for RV64IMA+S+U (`MXL = 2`).
pub const MISA_RV64IMA: u64 = (2u64 << 62) | 0x0014_1101;
pub const MISA_RV64IMAC: u64 = (2u64 << 62) | 0x0014_1105;
pub const MISA_BIT_C: u64 = 1 << 2;
pub const MISA_BIT_D: u64 = 1 << 3;
pub const MISA_BIT_F: u64 = 1 << 5;

pub const SATP64_MODE_SHIFT: u32 = 60;
pub const SATP64_MODE_BARE: u64 = 0;
pub const SATP64_MODE_SV39: u64 = 8;
pub const SATP64_MODE_SV48: u64 = 9;
pub const SATP64_ASID_SHIFT: u32 = 44;
pub const SATP64_PPN_MASK: u64 = (1u64 << 44) - 1;

pub const MCONTROL64_WRITABLE_MASK: u64 = 0x0010_005F;
pub const MCONTROL64_RESET: u64 = (2u64 << 60) | (MCONTROL_RESET as u64 & 0x0FFF_FFFF);

/// Full 64-bit Machine & Supervisor CSR file for `RV64IMAFDC`.
#[derive(Debug, Clone)]
pub struct Csr64File {
    pub mstatus: u64,
    pub misa: u64,
    pub medeleg: u64,
    pub mideleg: u64,
    pub mie: u64,
    pub mtvec: u64,
    pub mcounteren: u64,
    pub mcountinhibit: u64,
    pub mscratch: u64,
    pub mepc: u64,
    pub mcause: u64,
    pub mtval: u64,
    pub mip: u64,
    pub menvcfg: u64,
    pub hw_seip: bool,

    pub stvec: u64,
    pub scounteren: u64,
    pub sscratch: u64,
    pub sepc: u64,
    pub scause: u64,
    pub stval: u64,
    pub satp: u64,
    pub stimecmp: u64,

    pub fcsr: u32,
    pub pmp: Pmp,

    pub tselect: u32,
    pub tdata1: [u64; NUM_TRIGGERS],
    pub tdata2: [u64; NUM_TRIGGERS],
    pub tdata3: [u64; NUM_TRIGGERS],

    pub mhartid: u64,
    pub mcycle: u64,
    pub minstret: u64,
    pub clint_mtime: u64,
    pub custom_reg: u64,
}

impl Default for Csr64File {
    fn default() -> Self {
        Self::new()
    }
}

impl Csr64File {
    pub fn new() -> Self {
        Self {
            mstatus: MSTATUS_UXL_64 | MSTATUS_SXL_64,
            misa: MISA_RV64IMA,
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
            menvcfg: MENVCFG_STCE,
            hw_seip: false,
            stvec: 0,
            scounteren: 0,
            sscratch: 0,
            sepc: 0,
            scause: 0,
            stval: 0,
            satp: 0,
            stimecmp: u64::MAX,
            fcsr: 0,
            pmp: Pmp::new(),
            tselect: 0,
            tdata1: [MCONTROL64_RESET; NUM_TRIGGERS],
            tdata2: [0; NUM_TRIGGERS],
            tdata3: [0; NUM_TRIGGERS],
            mhartid: 0,
            mcycle: 0,
            minstret: 0,
            clint_mtime: 0,
            custom_reg: 0,
        }
    }

    #[inline(always)]
    fn sd_bit(&self) -> u64 {
        let fs_dirty = (self.mstatus & MSTATUS_FS_MASK) == MSTATUS_FS_DIRTY;
        let xs_dirty = ((self.mstatus >> 15) & 0x3) == 0x3;
        let vs_dirty = ((self.mstatus >> 9) & 0x3) == 0x3;
        if fs_dirty || xs_dirty || vs_dirty {
            MSTATUS_SD
        } else {
            0
        }
    }

    #[inline(always)]
    pub fn effective_mip(&self) -> u64 {
        self.mip | if self.hw_seip { 1 << 9 } else { 0 }
    }

    #[inline(always)]
    pub fn fpu_enabled(&self) -> bool {
        (self.misa & (MISA_BIT_F | MISA_BIT_D)) != 0
    }

    #[inline(always)]
    pub fn fs_active(&self) -> bool {
        (self.mstatus & MSTATUS_FS_MASK) != 0
    }

    #[inline(always)]
    pub fn mark_fs_dirty(&mut self) {
        self.mstatus = (self.mstatus & !MSTATUS_FS_MASK) | MSTATUS_FS_DIRTY;
    }

    #[inline(always)]
    pub fn frm(&self) -> u8 {
        ((self.fcsr >> 5) & 0x7) as u8
    }

    #[inline(always)]
    pub fn add_fflags(&mut self, flags: u32) {
        self.fcsr = (self.fcsr & !0x1F) | ((self.fcsr | flags) & 0x1F);
        self.mark_fs_dirty();
    }

    #[inline(always)]
    pub fn check_access(&self, addr: u32, priv_mode: u8, is_write: bool) -> bool {
        let csr_priv = ((addr >> 8) & 0x3) as u8;
        if priv_mode < csr_priv {
            return false;
        }
        if is_write && ((addr >> 10) & 0x3) == 0x3 {
            return false;
        }
        if !self.is_implemented(addr) {
            return false;
        }
        if priv_mode < 3 {
            match addr {
                csr_addr::CYCLE | csr_addr::TIME | csr_addr::INSTRET => {
                    let bit = 1u64 << (addr & 0x1F);
                    if (self.mcounteren & bit) == 0 {
                        return false;
                    }
                    if priv_mode == 0 && (self.scounteren & bit) == 0 {
                        return false;
                    }
                }
                csr_addr::STIMECMP => {
                    if (self.menvcfg & MENVCFG_STCE) == 0 || (self.mcounteren & (1 << 1)) == 0 {
                        return false;
                    }
                }
                csr_addr::FFLAGS | csr_addr::FRM | csr_addr::FCSR => {
                    if !self.fpu_enabled() || !self.fs_active() {
                        return false;
                    }
                }
                csr_addr::SATP if priv_mode == 1 && (self.mstatus & MSTATUS_TVM) != 0 => {
                    return false;
                }
                _ => {}
            }
        } else if matches!(addr, csr_addr::FFLAGS | csr_addr::FRM | csr_addr::FCSR)
            && (!self.fpu_enabled() || !self.fs_active())
        {
            return false;
        }
        true
    }

    pub fn is_implemented(&self, addr: u32) -> bool {
        matches!(
            addr,
            csr_addr::FFLAGS
                | csr_addr::FRM
                | csr_addr::FCSR
                | csr_addr::SSTATUS
                | csr_addr::SIE
                | csr_addr::STVEC
                | csr_addr::SCOUNTEREN
                | csr_addr::SSCRATCH
                | csr_addr::SEPC
                | csr_addr::SCAUSE
                | csr_addr::STVAL
                | csr_addr::SIP
                | csr_addr::STIMECMP
                | csr_addr::SATP
                | csr_addr::MSTATUS
                | csr_addr::MISA
                | csr_addr::MEDELEG
                | csr_addr::MIDELEG
                | csr_addr::MIE
                | csr_addr::MTVEC
                | csr_addr::MCOUNTEREN
                | csr_addr::MENVCFG
                | csr_addr::MCOUNTINHIBIT
                | csr_addr::MSCRATCH
                | csr_addr::MEPC
                | csr_addr::MCAUSE
                | csr_addr::MTVAL
                | csr_addr::MIP
                | csr_addr::PMPCFG0
                | 0x3A2 // PMPCFG2
                | csr_addr::PMPADDR0
                ..=csr_addr::PMPADDR15
                    | csr_addr::TSELECT
                    | csr_addr::TDATA1
                    | csr_addr::TDATA2
                    | csr_addr::TDATA3
                    | csr_addr::TINFO
                    | csr_addr::MCYCLE
                    | csr_addr::MINSTRET
                    | csr_addr::CYCLE
                    | csr_addr::TIME
                    | csr_addr::INSTRET
                    | csr_addr::MVENDORID
                    | csr_addr::MARCHID
                    | csr_addr::MIMPID
                    | csr_addr::MHARTID
                    | csr_addr::MCONFIGPTR
        )
    }

    pub fn read(&self, addr: u32) -> Option<u64> {
        match addr {
            csr_addr::FFLAGS => Some((self.fcsr & 0x1F) as u64),
            csr_addr::FRM => Some(((self.fcsr >> 5) & 0x7) as u64),
            csr_addr::FCSR => Some((self.fcsr & 0xFF) as u64),
            csr_addr::SSTATUS => Some((self.mstatus & SSTATUS_MASK) | self.sd_bit()),
            csr_addr::SIE => Some(self.mie & self.mideleg),
            csr_addr::STVEC => Some(self.stvec),
            csr_addr::SCOUNTEREN => Some(self.scounteren),
            csr_addr::SSCRATCH => Some(self.sscratch),
            csr_addr::SEPC => Some(self.sepc),
            csr_addr::SCAUSE => Some(self.scause),
            csr_addr::STVAL => Some(self.stval),
            csr_addr::SIP => Some(self.effective_mip() & self.mideleg),
            csr_addr::STIMECMP => Some(self.stimecmp),
            csr_addr::SATP => Some(self.satp),

            csr_addr::MSTATUS => Some(self.mstatus | self.sd_bit()),
            csr_addr::MISA => Some(self.misa),
            csr_addr::MEDELEG => Some(self.medeleg),
            csr_addr::MIDELEG => Some(self.mideleg),
            csr_addr::MIE => Some(self.mie),
            csr_addr::MTVEC => Some(self.mtvec),
            csr_addr::MCOUNTEREN => Some(self.mcounteren),
            csr_addr::MENVCFG => Some(self.menvcfg),
            csr_addr::MCOUNTINHIBIT => Some(self.mcountinhibit),
            csr_addr::MSCRATCH => Some(self.mscratch),
            csr_addr::MEPC => Some(self.mepc),
            csr_addr::MCAUSE => Some(self.mcause),
            csr_addr::MTVAL => Some(self.mtval),
            csr_addr::MIP => Some(self.effective_mip()),
            csr_addr::PMPCFG0 => Some(self.pmp.read_cfg64(0)),
            0x3A2 => Some(self.pmp.read_cfg64(2)),
            csr_addr::PMPADDR0..=csr_addr::PMPADDR15 => {
                Some(self.pmp.read_addr64((addr - csr_addr::PMPADDR0) as usize))
            }

            csr_addr::TSELECT => Some(self.tselect as u64),
            csr_addr::TDATA1 => Some(self.tdata1[self.tselect as usize]),
            csr_addr::TDATA2 => Some(self.tdata2[self.tselect as usize]),
            csr_addr::TDATA3 => Some(self.tdata3[self.tselect as usize]),
            csr_addr::TINFO => Some(1 << 2),

            csr_addr::MCYCLE | csr_addr::CYCLE => Some(self.mcycle),
            csr_addr::TIME => Some(self.clint_mtime),
            csr_addr::MINSTRET | csr_addr::INSTRET => Some(self.minstret),

            csr_addr::MVENDORID | csr_addr::MARCHID | csr_addr::MIMPID | csr_addr::MCONFIGPTR => {
                Some(0)
            }
            csr_addr::MHARTID => Some(self.mhartid),
            _ => None,
        }
    }

    pub fn write(&mut self, addr: u32, val: u64) -> Result<(), CsrWriteError> {
        self.write_masked(addr, val, !0u64)
    }

    pub fn write_masked(
        &mut self,
        addr: u32,
        val: u64,
        write_mask: u64,
    ) -> Result<(), CsrWriteError> {
        match addr {
            csr_addr::FFLAGS => {
                self.fcsr = (self.fcsr & !0x1F) | ((val as u32) & 0x1F);
                self.mark_fs_dirty();
            }
            csr_addr::FRM => {
                self.fcsr = (self.fcsr & !0xE0) | (((val as u32) & 0x7) << 5);
                self.mark_fs_dirty();
            }
            csr_addr::FCSR => {
                self.fcsr = (val as u32) & 0xFF;
                self.mark_fs_dirty();
            }
            csr_addr::SSTATUS => {
                let writable = SSTATUS_MASK & !MSTATUS_UXL_MASK;
                self.mstatus =
                    (self.mstatus & !writable) | (val & writable) | MSTATUS_UXL_64 | MSTATUS_SXL_64;
            }
            csr_addr::SIE => {
                let mask = self.mideleg;
                self.mie = (self.mie & !mask) | (val & mask);
            }
            csr_addr::STVEC => self.stvec = val & !0x2,
            csr_addr::SCOUNTEREN => self.scounteren = val & 0xFFFF_FFFF,
            csr_addr::SSCRATCH => self.sscratch = val,
            csr_addr::SEPC => {
                let ialign_mask = if (self.misa & MISA_BIT_C) != 0 {
                    !0x1u64
                } else {
                    !0x3u64
                };
                self.sepc = val & ialign_mask;
            }
            csr_addr::SCAUSE => self.scause = val,
            csr_addr::STVAL => self.stval = val,
            csr_addr::SIP => {
                let mask = (1u64 << 1) & self.mideleg & write_mask;
                self.mip = (self.mip & !mask) | (val & mask);
            }
            csr_addr::STIMECMP => self.stimecmp = val,
            csr_addr::SATP => {
                let mode = val >> SATP64_MODE_SHIFT;
                if matches!(mode, SATP64_MODE_BARE | SATP64_MODE_SV39 | SATP64_MODE_SV48) {
                    self.satp = val;
                }
            }

            csr_addr::MSTATUS => {
                let mut m = (self.mstatus & !MSTATUS_WRITE_MASK)
                    | (val & MSTATUS_WRITE_MASK)
                    | MSTATUS_UXL_64
                    | MSTATUS_SXL_64;
                if ((m & MSTATUS_MPP_MASK) >> 11) == 2 {
                    m &= !MSTATUS_MPP_MASK;
                }
                self.mstatus = m;
            }
            csr_addr::MISA => {}
            csr_addr::MEDELEG => self.medeleg = val & 0xB3FF,
            csr_addr::MIDELEG => self.mideleg = val & 0x0222,
            csr_addr::MIE => self.mie = val & 0x0AAA,
            csr_addr::MTVEC => self.mtvec = val & !0x2,
            csr_addr::MCOUNTEREN => self.mcounteren = val & 0xFFFF_FFFF,
            csr_addr::MENVCFG => self.menvcfg = val & MENVCFG_STCE,
            csr_addr::MCOUNTINHIBIT => self.mcountinhibit = val & 0x5,
            csr_addr::MSCRATCH => self.mscratch = val,
            csr_addr::MEPC => {
                let ialign_mask = if (self.misa & MISA_BIT_C) != 0 {
                    !0x1u64
                } else {
                    !0x3u64
                };
                self.mepc = val & ialign_mask;
            }
            csr_addr::MCAUSE => self.mcause = val,
            csr_addr::MTVAL => self.mtval = val,
            csr_addr::MIP => {
                let mut mask = (1u64 << 1) | (1u64 << 9);
                if (self.menvcfg & MENVCFG_STCE) == 0 {
                    mask |= 1u64 << 5;
                }
                mask &= write_mask;
                self.mip = (self.mip & !mask) | (val & mask);
            }
            csr_addr::PMPCFG0 => self.pmp.write_cfg64(0, val),
            0x3A2 => self.pmp.write_cfg64(2, val),
            csr_addr::PMPADDR0..=csr_addr::PMPADDR15 => {
                self.pmp
                    .write_addr64((addr - csr_addr::PMPADDR0) as usize, val);
            }

            csr_addr::TSELECT => {
                if (val as usize) < NUM_TRIGGERS {
                    self.tselect = val as u32;
                }
            }
            csr_addr::TDATA1 => {
                let idx = self.tselect as usize;
                let kept = self.tdata1[idx] & !MCONTROL64_WRITABLE_MASK;
                self.tdata1[idx] = kept | (val & MCONTROL64_WRITABLE_MASK);
            }
            csr_addr::TDATA2 => self.tdata2[self.tselect as usize] = val,
            csr_addr::TDATA3 => self.tdata3[self.tselect as usize] = val,

            csr_addr::MCYCLE => self.mcycle = val,
            csr_addr::MINSTRET => self.minstret = val,
            _ => return Err(CsrWriteError),
        }
        Ok(())
    }
}
