//! Machine-mode Control & Status Registers (CSRs) for RV32IMA.

pub const MSTATUS_MIE: u32 = 1 << 3;
pub const MSTATUS_MPIE: u32 = 1 << 7;
pub const MSTATUS_MPP_MASK: u32 = 3 << 11;
pub const MSTATUS_MPP_M: u32 = 3 << 11;

pub const MIE_MSIE: u32 = 1 << 3;
pub const MIE_MTIE: u32 = 1 << 7;
pub const MIP_MSIP: u32 = 1 << 3;
pub const MIP_MTIP: u32 = 1 << 7;

/// Architectural `misa` for RV32IMA+U: MXL=1 (32-bit), extensions A (0), I (8), M (12), U (20).
pub const MISA_RV32IMA: u32 = 0x4010_1101;
/// Architectural `misa` with `C` (bit 2) enabled: RV32IMAC+U.
pub const MISA_RV32IMAC: u32 = 0x4010_1105;

pub mod addr {
    pub const MSTATUS: u32 = 0x300;
    pub const MISA: u32 = 0x301;
    pub const MIE: u32 = 0x304;
    pub const MTVEC: u32 = 0x305;
    pub const MCOUNTINHIBIT: u32 = 0x320;
    pub const MSCRATCH: u32 = 0x340;
    pub const MEPC: u32 = 0x341;
    pub const MCAUSE: u32 = 0x342;
    pub const MTVAL: u32 = 0x343;
    pub const MIP: u32 = 0x344;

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
}

/// Error returned when writing to an unimplemented or read-only CSR.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CsrWriteError;

/// Machine-mode CSR register file.
#[derive(Debug, Clone)]
pub struct CsrFile {
    pub mstatus: u32,
    pub misa: u32,
    pub mie: u32,
    pub mtvec: u32,
    pub mcountinhibit: u32,
    pub mscratch: u32,
    pub mepc: u32,
    pub mcause: u32,
    pub mtval: u32,
    pub mip: u32,
    pub ialign_mask: u32,
}

impl Default for CsrFile {
    fn default() -> Self {
        Self::new()
    }
}

impl CsrFile {
    /// Initializes CSRs at reset (M-mode, interrupts disabled, `misa = RV32IMA`).
    pub fn new() -> Self {
        Self {
            mstatus: MSTATUS_MPP_M,
            misa: MISA_RV32IMA,
            mie: 0,
            mtvec: 0,
            mcountinhibit: 0,
            mscratch: 0,
            mepc: 0,
            mcause: 0,
            mtval: 0,
            mip: 0,
            ialign_mask: !0x3,
        }
    }

    /// Reads a CSR by 12-bit address, returning `None` if unimplemented.
    pub fn read(&self, csr: u32, mtime: u64, instret: u64) -> Option<u32> {
        match csr {
            addr::MSTATUS => Some(self.mstatus),
            addr::MISA => Some(self.misa),
            addr::MIE => Some(self.mie),
            addr::MTVEC => Some(self.mtvec),
            addr::MCOUNTINHIBIT => Some(self.mcountinhibit),
            addr::MSCRATCH => Some(self.mscratch),
            addr::MEPC => Some(self.mepc),
            addr::MCAUSE => Some(self.mcause),
            addr::MTVAL => Some(self.mtval),
            addr::MIP => Some(self.mip),

            addr::MCYCLE | addr::CYCLE => Some(instret as u32),
            addr::MCYCLEH | addr::CYCLEH => Some((instret >> 32) as u32),
            addr::TIME => Some(mtime as u32),
            addr::TIMEH => Some((mtime >> 32) as u32),
            addr::MINSTRET | addr::INSTRET => Some(instret as u32),
            addr::MINSTRETH | addr::INSTRETH => Some((instret >> 32) as u32),

            addr::MVENDORID | addr::MARCHID | addr::MIMPID | addr::MHARTID => Some(0),
            _ => None,
        }
    }

    /// Writes a CSR by 12-bit address, returning `Err(CsrWriteError)` for unimplemented or read-only CSRs.
    pub fn write(&mut self, csr: u32, val: u32) -> Result<(), CsrWriteError> {
        // RISC-V spec: CSR[11:10] == 2'b11 encodes read-only CSRs.
        if (csr & 0xC00) == 0xC00 {
            return Err(CsrWriteError);
        }

        match csr {
            addr::MSTATUS => {
                // Keep MIE (bit 3), MPIE (bit 7), and WARL MPP (bits 12:11: M=3 or U=0).
                let mpp = if ((val >> 11) & 0x3) == 3 { MSTATUS_MPP_M } else { 0 };
                self.mstatus = (val & (MSTATUS_MIE | MSTATUS_MPIE)) | mpp;
                Ok(())
            }
            addr::MISA => {
                // WARL: writes to misa are ignored on fixed-ISA implementations.
                Ok(())
            }
            addr::MIE => {
                self.mie = val & (MIE_MSIE | MIE_MTIE);
                Ok(())
            }
            addr::MTVEC => {
                // Modes 0 (Direct) and 1 (Vectored) are supported; mask bit 1 if >=2.
                let mode = val & 0x3;
                let clamped_mode = if mode <= 1 { mode } else { 0 };
                self.mtvec = (val & !0x3) | clamped_mode;
                Ok(())
            }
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
            addr::MIP => {
                // MSIP/MTIP are driven by CLINT; software writes to MIP are ignored here.
                Ok(())
            }
            addr::MCYCLE | addr::MINSTRET | addr::MCYCLEH | addr::MINSTRETH => {
                // Writable counter aliases accepted cleanly.
                Ok(())
            }
            _ => Err(CsrWriteError),
        }
    }
}
