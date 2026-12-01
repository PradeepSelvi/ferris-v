//! RV32IMA+U CPU core with direct-mapped decoded instruction cache, Zicsr, and RV32A atomics.

use crate::bus::{Bus, ICACHE_MASK, ICACHE_SIZE, RAM_BASE, SysconAction};
use crate::csr::{
    CsrFile, MIP_MSIP, MIP_MTIP, MISA_RV32IMA, MISA_RV32IMAC, MSTATUS_MIE, MSTATUS_MPIE,
    MSTATUS_MPP_MASK,
};
use crate::decode;
use crate::disasm;
use crate::rvc;
use crate::trap::Trap;

pub const PRIV_USER: u8 = 0;
pub const PRIV_MACHINE: u8 = 3;

/// Pre-decoded instruction representation stored in the direct-mapped decode cache.
#[derive(Debug, Clone, Copy)]
pub enum DecodedOp {
    Lui { rd: u8, imm: u32 },
    Auipc { rd: u8, imm: u32 },
    Jal { rd: u8, offset: u32 },
    Jalr { rd: u8, rs1: u8, offset: u32 },
    Branch { f3: u8, rs1: u8, rs2: u8, offset: u32 },
    Load { f3: u8, rd: u8, rs1: u8, offset: u32 },
    Store { f3: u8, rs1: u8, rs2: u8, offset: u32 },
    Addi { rd: u8, rs1: u8, imm: u32 },
    Slti { rd: u8, rs1: u8, imm: u32 },
    Sltiu { rd: u8, rs1: u8, imm: u32 },
    Xori { rd: u8, rs1: u8, imm: u32 },
    Ori { rd: u8, rs1: u8, imm: u32 },
    Andi { rd: u8, rs1: u8, imm: u32 },
    Slli { rd: u8, rs1: u8, shamt: u8 },
    Srli { rd: u8, rs1: u8, shamt: u8 },
    Srai { rd: u8, rs1: u8, shamt: u8 },
    Op { kind: u8, rd: u8, rs1: u8, rs2: u8 },
    Fence,
    FenceI,
    Amo { f5: u8, rd: u8, rs1: u8, rs2: u8 },
    Ecall,
    Ebreak,
    Mret,
    Wfi,
    Csr { op: u8, rd: u8, rs1: u8, csr: u16 },
    Illegal,
}

#[derive(Clone, Copy)]
struct CachedInst {
    ir: u32,
    len: u8,
    op: DecodedOp,
}

/// RV32IMA+U (optionally RV32IMAC) processor state.
pub struct Cpu {
    pub regs: [u32; 32],
    pub pc: u32,
    pub csr: CsrFile,
    pub bus: Bus,
    pub priv_mode: u8,
    pub reservation: Option<u32>,
    pub wfi: bool,
    pub halted: bool,
    pub reboot_requested: bool,
    pub instret: u64,
    pub cache_enabled: bool,
    pub enable_c: bool,
    pub trace: bool,
    decode_cache: Vec<CachedInst>,
}

impl Default for Cpu {
    fn default() -> Self {
        Self::new(Bus::new())
    }
}

impl Cpu {
    /// Creates a new CPU reset to `RAM_BASE` (`0x8000_0000`) in Machine mode.
    pub fn new(bus: Bus) -> Self {
        Self {
            regs: [0; 32],
            pc: RAM_BASE,
            csr: CsrFile::new(),
            bus,
            priv_mode: PRIV_MACHINE,
            reservation: None,
            wfi: false,
            halted: false,
            reboot_requested: false,
            instret: 0,
            cache_enabled: true,
            enable_c: false,
            trace: false,
            decode_cache: vec![
                CachedInst {
                    ir: 0,
                    len: 4,
                    op: DecodedOp::Illegal,
                };
                ICACHE_SIZE
            ],
        }
    }

    /// Enables or disables the RV32C (16-bit compressed instructions) extension.
    pub fn set_enable_c(&mut self, enable: bool) {
        self.enable_c = enable;
        self.csr.misa = if enable { MISA_RV32IMAC } else { MISA_RV32IMA };
        self.csr.ialign_mask = if enable { !0x1 } else { !0x3 };
        self.bus.invalidate_icache_all();
    }

    /// Reads general-purpose register `x[idx]`.
    #[inline(always)]
    pub fn reg(&self, idx: u32) -> u32 {
        self.regs[idx as usize]
    }

    /// Writes `val` to general-purpose register `x[idx]` (no-op for `x0`).
    #[inline(always)]
    pub fn set_reg(&mut self, idx: u32, val: u32) {
        if idx != 0 {
            self.regs[idx as usize] = val;
        }
    }

    /// Synchronizes CLINT interrupt lines into `csr.mip` and returns the highest-priority
    /// pending & enabled interrupt, if any.
    #[inline]
    fn check_pending_interrupt(&mut self) -> Option<Trap> {
        let mut mip = 0u32;
        if self.bus.clint.software_pending() {
            mip |= MIP_MSIP;
        }
        if self.bus.clint.timer_pending() {
            mip |= MIP_MTIP;
        }
        self.csr.mip = mip;

        let active = mip & self.csr.mie;
        if active == 0 {
            return None;
        }

        // Any enabled pending interrupt wakes the core from WFI, even when MIE == 0.
        self.wfi = false;

        // Per RISC-V Privileged Spec: interrupts are always globally enabled when executing in U-mode.
        let m_irqs_enabled =
            self.priv_mode < PRIV_MACHINE || (self.csr.mstatus & MSTATUS_MIE) != 0;
        if !m_irqs_enabled {
            return None;
        }

        if (active & MIP_MTIP) != 0 {
            Some(Trap::MachineTimerInterrupt)
        } else if (active & MIP_MSIP) != 0 {
            Some(Trap::MachineSoftwareInterrupt)
        } else {
            None
        }
    }

    /// Executes a single CPU cycle (interrupt check, fetch/cache lookup, decode, execute).
    #[inline]
    pub fn step(&mut self) {
        if self.halted {
            return;
        }

        if let Some(irq) = self.check_pending_interrupt() {
            self.take_trap(irq, self.pc);
            return;
        }

        if self.wfi {
            self.bus.clint.tick(1);
            return;
        }

        let slot = ((self.pc >> 1) as usize) & ICACHE_MASK;
        let (ir, inst_len, op) = if self.cache_enabled && self.bus.icache_tags[slot] == self.pc {
            let entry = self.decode_cache[slot];
            (entry.ir, entry.len, entry.op)
        } else {
            let (ir, inst_len, op) = match self.fetch_and_decode(self.pc) {
                Ok(decoded) => decoded,
                Err(trap) => {
                    self.take_trap(trap, self.pc);
                    self.bus.clint.tick(1);
                    return;
                }
            };
            if self.cache_enabled {
                self.decode_cache[slot] = CachedInst {
                    ir,
                    len: inst_len,
                    op,
                };
                self.bus.icache_tags[slot] = self.pc;
            }
            (ir, inst_len, op)
        };

        if self.trace {
            let dis = if inst_len == 2 {
                if let Some(exp) = rvc::expand(ir as u16) {
                    format!("c: {}", disasm::disassemble(exp, self.pc))
                } else {
                    format!(".half {ir:#06x}")
                }
            } else {
                disasm::disassemble(ir, self.pc)
            };
            eprintln!("{:#010x}: [{ir:#010x}] {dis}", self.pc);
        }

        match self.execute_op(op, ir, inst_len as u32) {
            Ok(next_pc) => {
                self.pc = next_pc;
            }
            Err(trap) => {
                self.take_trap(trap, self.pc);
            }
        }

        self.instret = self.instret.wrapping_add(1);
        self.bus.clint.tick(1);

        if let Some(action) = self.bus.syscon_action {
            match action {
                SysconAction::PowerOff => self.halted = true,
                SysconAction::Reboot => {
                    self.halted = true;
                    self.reboot_requested = true;
                }
            }
        }
    }

    #[inline]
    fn fetch_and_decode(&self, pc: u32) -> Result<(u32, u8, DecodedOp), Trap> {
        if !self.enable_c {
            let ir = self.bus.fetch32(pc)?;
            return Ok((ir, 4, decode_op(ir)));
        }
        let lo = self.bus.fetch16(pc)?;
        if (lo & 0x3) != 0x3 {
            let op = match rvc::expand(lo) {
                Some(expanded) => decode_op(expanded),
                None => DecodedOp::Illegal,
            };
            Ok((lo as u32, 2, op))
        } else {
            let hi = self.bus.fetch16(pc.wrapping_add(2))?;
            let ir = (lo as u32) | ((hi as u32) << 16);
            Ok((ir, 4, decode_op(ir)))
        }
    }

    /// Runs up to `max_steps` instructions (or until `halted` or `tohost` is written).
    pub fn run_steps(&mut self, max_steps: u64) -> u64 {
        let mut count = 0;
        while count < max_steps && !self.halted && self.bus.tohost_value.is_none() {
            self.step();
            count += 1;
        }
        count
    }

    /// Transitions into the M-mode trap handler for `trap` occurring at `current_pc`.
    pub fn take_trap(&mut self, trap: Trap, current_pc: u32) {
        self.csr.mepc = current_pc & self.csr.ialign_mask;
        let cause = trap.mcause();
        self.csr.mcause = cause;
        self.csr.mtval = trap.mtval();

        // Save MIE (bit 3) into MPIE (bit 7), clear MIE, save prior privilege into MPP (bits 12:11).
        let mie = (self.csr.mstatus & MSTATUS_MIE) >> 3;
        let mpp = (self.priv_mode as u32) & 0x3;
        self.csr.mstatus = (self.csr.mstatus & !(MSTATUS_MPIE | MSTATUS_MIE | MSTATUS_MPP_MASK))
            | (mie << 7)
            | (mpp << 11);
        self.priv_mode = PRIV_MACHINE;

        let base = self.csr.mtvec & !0x3;
        if (self.csr.mtvec & 0x3) == 1 && trap.is_interrupt() {
            let irq_num = cause & 0x7FFF_FFFF;
            self.pc = base.wrapping_add(irq_num.wrapping_mul(4));
        } else {
            self.pc = base;
        }

        self.reservation = None;
        self.wfi = false;
    }

    /// Returns from an M-mode trap handler via `MRET`.
    pub fn mret(&mut self) {
        let mpie = (self.csr.mstatus & MSTATUS_MPIE) >> 7;
        let mpp = ((self.csr.mstatus & MSTATUS_MPP_MASK) >> 11) as u8;
        self.priv_mode = if mpp == PRIV_MACHINE {
            PRIV_MACHINE
        } else {
            PRIV_USER
        };
        // Per RISC-V Privileged Spec: MRET sets MPP = U-mode (0) when U-mode is implemented.
        self.csr.mstatus = (self.csr.mstatus & !(MSTATUS_MIE | MSTATUS_MPP_MASK))
            | (mpie << 3)
            | MSTATUS_MPIE;
        self.pc = self.csr.mepc & self.csr.ialign_mask;
    }

    #[inline(always)]
    fn execute_op(&mut self, op: DecodedOp, raw_ir: u32, inst_len: u32) -> Result<u32, Trap> {
        let align_err_mask = if self.enable_c { 0x1 } else { 0x3 };
        match op {
            DecodedOp::Lui { rd, imm } => {
                self.set_reg(rd as u32, imm);
                Ok(self.pc.wrapping_add(inst_len))
            }
            DecodedOp::Auipc { rd, imm } => {
                self.set_reg(rd as u32, self.pc.wrapping_add(imm));
                Ok(self.pc.wrapping_add(inst_len))
            }
            DecodedOp::Jal { rd, offset } => {
                let target = self.pc.wrapping_add(offset);
                if target & align_err_mask != 0 {
                    return Err(Trap::InstructionAddressMisaligned(target));
                }
                self.set_reg(rd as u32, self.pc.wrapping_add(inst_len));
                Ok(target)
            }
            DecodedOp::Jalr { rd, rs1, offset } => {
                let target = self.reg(rs1 as u32).wrapping_add(offset) & !1;
                if target & align_err_mask != 0 {
                    return Err(Trap::InstructionAddressMisaligned(target));
                }
                self.set_reg(rd as u32, self.pc.wrapping_add(inst_len));
                Ok(target)
            }
            DecodedOp::Branch {
                f3,
                rs1,
                rs2,
                offset,
            } => {
                let a = self.reg(rs1 as u32);
                let b = self.reg(rs2 as u32);
                let take = match f3 {
                    0x0 => a == b,
                    0x1 => a != b,
                    0x4 => (a as i32) < (b as i32),
                    0x5 => (a as i32) >= (b as i32),
                    0x6 => a < b,
                    0x7 => a >= b,
                    _ => unreachable!(),
                };
                if take {
                    let target = self.pc.wrapping_add(offset);
                    if target & align_err_mask != 0 {
                        return Err(Trap::InstructionAddressMisaligned(target));
                    }
                    Ok(target)
                } else {
                    Ok(self.pc.wrapping_add(inst_len))
                }
            }
            DecodedOp::Load {
                f3,
                rd,
                rs1,
                offset,
            } => {
                let addr = self.reg(rs1 as u32).wrapping_add(offset);
                let val = match f3 {
                    0x0 => self.bus.read8(addr)? as i8 as i32 as u32,
                    0x1 => self.bus.read16(addr)? as i16 as i32 as u32,
                    0x2 => self.bus.read32(addr)?,
                    0x4 => self.bus.read8(addr)? as u32,
                    0x5 => self.bus.read16(addr)? as u32,
                    _ => unreachable!(),
                };
                self.set_reg(rd as u32, val);
                Ok(self.pc.wrapping_add(inst_len))
            }
            DecodedOp::Store {
                f3,
                rs1,
                rs2,
                offset,
            } => {
                let addr = self.reg(rs1 as u32).wrapping_add(offset);
                let val = self.reg(rs2 as u32);
                match f3 {
                    0x0 => self.bus.write8(addr, val as u8)?,
                    0x1 => self.bus.write16(addr, val as u16)?,
                    0x2 => self.bus.write32(addr, val)?,
                    _ => unreachable!(),
                }
                Ok(self.pc.wrapping_add(inst_len))
            }
            DecodedOp::Addi { rd, rs1, imm } => {
                self.set_reg(rd as u32, self.reg(rs1 as u32).wrapping_add(imm));
                Ok(self.pc.wrapping_add(inst_len))
            }
            DecodedOp::Slti { rd, rs1, imm } => {
                let val = ((self.reg(rs1 as u32) as i32) < (imm as i32)) as u32;
                self.set_reg(rd as u32, val);
                Ok(self.pc.wrapping_add(inst_len))
            }
            DecodedOp::Sltiu { rd, rs1, imm } => {
                let val = (self.reg(rs1 as u32) < imm) as u32;
                self.set_reg(rd as u32, val);
                Ok(self.pc.wrapping_add(inst_len))
            }
            DecodedOp::Xori { rd, rs1, imm } => {
                self.set_reg(rd as u32, self.reg(rs1 as u32) ^ imm);
                Ok(self.pc.wrapping_add(inst_len))
            }
            DecodedOp::Ori { rd, rs1, imm } => {
                self.set_reg(rd as u32, self.reg(rs1 as u32) | imm);
                Ok(self.pc.wrapping_add(inst_len))
            }
            DecodedOp::Andi { rd, rs1, imm } => {
                self.set_reg(rd as u32, self.reg(rs1 as u32) & imm);
                Ok(self.pc.wrapping_add(inst_len))
            }
            DecodedOp::Slli { rd, rs1, shamt } => {
                self.set_reg(rd as u32, self.reg(rs1 as u32).wrapping_shl(shamt as u32));
                Ok(self.pc.wrapping_add(inst_len))
            }
            DecodedOp::Srli { rd, rs1, shamt } => {
                self.set_reg(rd as u32, self.reg(rs1 as u32).wrapping_shr(shamt as u32));
                Ok(self.pc.wrapping_add(inst_len))
            }
            DecodedOp::Srai { rd, rs1, shamt } => {
                let val = ((self.reg(rs1 as u32) as i32).wrapping_shr(shamt as u32)) as u32;
                self.set_reg(rd as u32, val);
                Ok(self.pc.wrapping_add(inst_len))
            }
            DecodedOp::Op { kind, rd, rs1, rs2 } => {
                let a = self.reg(rs1 as u32);
                let b = self.reg(rs2 as u32);
                let val = match kind {
                    0 => a.wrapping_add(b),                                // ADD
                    1 => a.wrapping_sub(b),                                // SUB
                    2 => a.wrapping_shl(b & 0x1F),                         // SLL
                    3 => ((a as i32) < (b as i32)) as u32,                 // SLT
                    4 => (a < b) as u32,                                   // SLTU
                    5 => a ^ b,                                            // XOR
                    6 => a.wrapping_shr(b & 0x1F),                         // SRL
                    7 => ((a as i32).wrapping_shr(b & 0x1F)) as u32,       // SRA
                    8 => a | b,                                            // OR
                    9 => a & b,                                            // AND
                    10 => a.wrapping_mul(b),                               // MUL
                    11 => (((a as i32 as i64) * (b as i32 as i64)) >> 32) as u32, // MULH
                    12 => (((a as i32 as i64) * (b as u64 as i64)) >> 32) as u32, // MULHSU
                    13 => (((a as u64) * (b as u64)) >> 32) as u32,        // MULHU
                    14 => {                                                // DIV
                        if b == 0 {
                            0xFFFF_FFFF
                        } else if a == 0x8000_0000 && b == 0xFFFF_FFFF {
                            0x8000_0000
                        } else {
                            ((a as i32) / (b as i32)) as u32
                        }
                    }
                    15 => a.checked_div(b).unwrap_or(0xFFFF_FFFF),         // DIVU
                    16 => {                                                // REM
                        if b == 0 {
                            a
                        } else if a == 0x8000_0000 && b == 0xFFFF_FFFF {
                            0
                        } else {
                            ((a as i32) % (b as i32)) as u32
                        }
                    }
                    17 => a.checked_rem(b).unwrap_or(a),                   // REMU
                    _ => unreachable!(),
                };
                self.set_reg(rd as u32, val);
                Ok(self.pc.wrapping_add(inst_len))
            }
            DecodedOp::Fence => Ok(self.pc.wrapping_add(inst_len)),
            DecodedOp::FenceI => {
                self.bus.invalidate_icache_all();
                Ok(self.pc.wrapping_add(inst_len))
            }
            DecodedOp::Amo { f5, rd, rs1, rs2 } => {
                self.execute_amo(raw_ir, f5, rd as u32, rs1 as u32, rs2 as u32)
                    .map(|()| self.pc.wrapping_add(inst_len))
            }
            DecodedOp::Ecall => {
                if self.priv_mode == PRIV_MACHINE {
                    Err(Trap::EnvironmentCallFromMMode)
                } else {
                    Err(Trap::EnvironmentCallFromUMode)
                }
            }
            DecodedOp::Ebreak => Err(Trap::Breakpoint(self.pc)),
            DecodedOp::Mret => {
                if self.priv_mode != PRIV_MACHINE {
                    return Err(Trap::IllegalInstruction(raw_ir));
                }
                self.mret();
                Ok(self.pc)
            }
            DecodedOp::Wfi => {
                if self.priv_mode != PRIV_MACHINE {
                    return Err(Trap::IllegalInstruction(raw_ir));
                }
                self.wfi = true;
                Ok(self.pc.wrapping_add(inst_len))
            }
            DecodedOp::Csr { op, rd, rs1, csr } => {
                self.execute_csr(raw_ir, op, rd as u32, rs1 as u32, csr as u32)?;
                Ok(self.pc.wrapping_add(inst_len))
            }
            DecodedOp::Illegal => Err(Trap::IllegalInstruction(raw_ir)),
        }
    }

    fn execute_amo(
        &mut self,
        ir: u32,
        f5: u8,
        rd: u32,
        rs1: u32,
        rs2: u32,
    ) -> Result<(), Trap> {
        let addr = self.reg(rs1);

        if f5 == 0x02 {
            // LR.W requires rs2 == 0 and natural 4-byte alignment
            if rs2 != 0 {
                return Err(Trap::IllegalInstruction(ir));
            }
            if addr & 0x3 != 0 {
                return Err(Trap::LoadAddressMisaligned(addr));
            }
            let val = self.bus.read32(addr)?;
            self.reservation = Some(addr);
            self.set_reg(rd, val);
            return Ok(());
        }

        if addr & 0x3 != 0 {
            if f5 == 0x03 {
                self.reservation = None;
            }
            return Err(Trap::StoreAddressMisaligned(addr));
        }

        let store_fault = |trap: Trap| match trap {
            Trap::LoadAddressMisaligned(a) => Trap::StoreAddressMisaligned(a),
            Trap::LoadAccessFault(a) => Trap::StoreAccessFault(a),
            other => other,
        };

        if f5 == 0x03 {
            let reserved = self.reservation.take() == Some(addr);
            if reserved {
                let val2 = self.reg(rs2);
                self.bus.write32(addr, val2)?;
                self.set_reg(rd, 0);
            } else {
                self.set_reg(rd, 1);
            }
            return Ok(());
        }

        let val2 = self.reg(rs2);
        let old = self.bus.read32(addr).map_err(store_fault)?;
        let new = match f5 {
            0x01 => val2,                                                     // AMOSWAP.W
            0x00 => old.wrapping_add(val2),                                   // AMOADD.W
            0x04 => old ^ val2,                                               // AMOXOR.W
            0x0C => old & val2,                                               // AMOAND.W
            0x08 => old | val2,                                               // AMOOR.W
            0x10 => ((old as i32).min(val2 as i32)) as u32,                   // AMOMIN.W
            0x14 => ((old as i32).max(val2 as i32)) as u32,                   // AMOMAX.W
            0x18 => old.min(val2),                                            // AMOMINU.W
            0x1C => old.max(val2),                                            // AMOMAXU.W
            _ => return Err(Trap::IllegalInstruction(ir)),
        };
        self.bus.write32(addr, new)?;
        self.set_reg(rd, old);
        Ok(())
    }

    fn execute_csr(
        &mut self,
        ir: u32,
        f3: u8,
        rd: u32,
        rs1: u32,
        csr_id: u32,
    ) -> Result<(), Trap> {
        if ((csr_id >> 8) & 0x3) > (self.priv_mode as u32) {
            return Err(Trap::IllegalInstruction(ir));
        }

        let is_imm = (f3 & 0x4) != 0;
        let op = f3 & 0x3;

        let old = self
            .csr
            .read(csr_id, self.bus.clint.mtime, self.instret)
            .ok_or(Trap::IllegalInstruction(ir))?;

        let src = if is_imm { rs1 } else { self.reg(rs1) };

        match op {
            0x1 => {
                self.csr
                    .write(csr_id, src)
                    .map_err(|_| Trap::IllegalInstruction(ir))?;
                self.set_reg(rd, old);
            }
            0x2 => {
                if rs1 != 0 {
                    self.csr
                        .write(csr_id, old | src)
                        .map_err(|_| Trap::IllegalInstruction(ir))?;
                }
                self.set_reg(rd, old);
            }
            0x3 => {
                if rs1 != 0 {
                    self.csr
                        .write(csr_id, old & !src)
                        .map_err(|_| Trap::IllegalInstruction(ir))?;
                }
                self.set_reg(rd, old);
            }
            _ => unreachable!(),
        }

        Ok(())
    }
}

/// Decodes a 32-bit RV32IMA instruction word into a pre-decoded `DecodedOp`.
#[inline]
fn decode_op(ir: u32) -> DecodedOp {
    let op = decode::opcode(ir);
    let rd = decode::rd(ir) as u8;
    let f3 = decode::funct3(ir) as u8;
    let rs1 = decode::rs1(ir) as u8;
    let rs2 = decode::rs2(ir) as u8;
    let f7 = decode::funct7(ir);

    match op {
        0x37 => DecodedOp::Lui {
            rd,
            imm: decode::imm_u(ir),
        },
        0x17 => DecodedOp::Auipc {
            rd,
            imm: decode::imm_u(ir),
        },
        0x6F => DecodedOp::Jal {
            rd,
            offset: decode::imm_j(ir),
        },
        0x67 if f3 == 0 => DecodedOp::Jalr {
            rd,
            rs1,
            offset: decode::imm_i(ir),
        },
        0x63 => match f3 {
            0x0 | 0x1 | 0x4 | 0x5 | 0x6 | 0x7 => DecodedOp::Branch {
                f3,
                rs1,
                rs2,
                offset: decode::imm_b(ir),
            },
            _ => DecodedOp::Illegal,
        },
        0x03 => match f3 {
            0x0 | 0x1 | 0x2 | 0x4 | 0x5 => DecodedOp::Load {
                f3,
                rd,
                rs1,
                offset: decode::imm_i(ir),
            },
            _ => DecodedOp::Illegal,
        },
        0x23 => match f3 {
            0x0..=0x2 => DecodedOp::Store {
                f3,
                rs1,
                rs2,
                offset: decode::imm_s(ir),
            },
            _ => DecodedOp::Illegal,
        },
        0x13 => {
            let imm = decode::imm_i(ir);
            match f3 {
                0x0 => DecodedOp::Addi { rd, rs1, imm },
                0x2 => DecodedOp::Slti { rd, rs1, imm },
                0x3 => DecodedOp::Sltiu { rd, rs1, imm },
                0x4 => DecodedOp::Xori { rd, rs1, imm },
                0x6 => DecodedOp::Ori { rd, rs1, imm },
                0x7 => DecodedOp::Andi { rd, rs1, imm },
                0x1 if f7 == 0x00 => DecodedOp::Slli {
                    rd,
                    rs1,
                    shamt: rs2,
                },
                0x5 if f7 == 0x00 => DecodedOp::Srli {
                    rd,
                    rs1,
                    shamt: rs2,
                },
                0x5 if f7 == 0x20 => DecodedOp::Srai {
                    rd,
                    rs1,
                    shamt: rs2,
                },
                _ => DecodedOp::Illegal,
            }
        }
        0x33 => {
            let kind = match (f7, f3) {
                (0x00, 0x0) => 0,
                (0x20, 0x0) => 1,
                (0x00, 0x1) => 2,
                (0x00, 0x2) => 3,
                (0x00, 0x3) => 4,
                (0x00, 0x4) => 5,
                (0x00, 0x5) => 6,
                (0x20, 0x5) => 7,
                (0x00, 0x6) => 8,
                (0x00, 0x7) => 9,
                (0x01, 0x0) => 10,
                (0x01, 0x1) => 11,
                (0x01, 0x2) => 12,
                (0x01, 0x3) => 13,
                (0x01, 0x4) => 14,
                (0x01, 0x5) => 15,
                (0x01, 0x6) => 16,
                (0x01, 0x7) => 17,
                _ => return DecodedOp::Illegal,
            };
            DecodedOp::Op { kind, rd, rs1, rs2 }
        }
        0x0F => match f3 {
            0x0 => DecodedOp::Fence,
            0x1 => DecodedOp::FenceI,
            _ => DecodedOp::Illegal,
        },
        0x2F if f3 == 0x2 => {
            let f5 = decode::funct5(ir) as u8;
            match f5 {
                0x02 | 0x03 | 0x01 | 0x00 | 0x04 | 0x0C | 0x08 | 0x10 | 0x14 | 0x18 | 0x1C => {
                    DecodedOp::Amo { f5, rd, rs1, rs2 }
                }
                _ => DecodedOp::Illegal,
            }
        }
        0x73 => {
            if f3 == 0 {
                match ir {
                    0x0000_0073 => DecodedOp::Ecall,
                    0x0010_0073 => DecodedOp::Ebreak,
                    0x3020_0073 => DecodedOp::Mret,
                    0x1050_0073 => DecodedOp::Wfi,
                    _ => DecodedOp::Illegal,
                }
            } else if (f3 & 0x3) != 0 {
                DecodedOp::Csr {
                    op: f3,
                    rd,
                    rs1,
                    csr: decode::csr_addr(ir) as u16,
                }
            } else {
                DecodedOp::Illegal
            }
        }
        _ => DecodedOp::Illegal,
    }
}
