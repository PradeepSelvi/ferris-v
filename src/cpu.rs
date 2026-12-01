//! RV32IMA CPU core implementing fetch-decode-execute, traps, Zicsr, and RV32A atomics.

use crate::bus::{Bus, RAM_BASE, SysconAction};
use crate::csr::{CsrFile, MIP_MSIP, MIP_MTIP, MSTATUS_MIE, MSTATUS_MPIE, MSTATUS_MPP_M};
use crate::decode;
use crate::trap::Trap;

/// RV32IMA Machine-mode processor state.
pub struct Cpu {
    pub regs: [u32; 32],
    pub pc: u32,
    pub csr: CsrFile,
    pub bus: Bus,
    pub reservation: Option<u32>,
    pub wfi: bool,
    pub halted: bool,
    pub reboot_requested: bool,
    pub instret: u64,
}

impl Default for Cpu {
    fn default() -> Self {
        Self::new(Bus::new())
    }
}

impl Cpu {
    /// Creates a new CPU reset to `RAM_BASE` (`0x8000_0000`).
    pub fn new(bus: Bus) -> Self {
        Self {
            regs: [0; 32],
            pc: RAM_BASE,
            csr: CsrFile::new(),
            bus,
            reservation: None,
            wfi: false,
            halted: false,
            reboot_requested: false,
            instret: 0,
        }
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

        if (self.csr.mstatus & MSTATUS_MIE) == 0 {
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

    /// Executes a single CPU cycle (interrupt check, fetch, decode, execute).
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

        let ir = match self.bus.fetch32(self.pc) {
            Ok(word) => word,
            Err(trap) => {
                self.take_trap(trap, self.pc);
                self.bus.clint.tick(1);
                return;
            }
        };

        match self.execute(ir) {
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
        self.csr.mepc = current_pc & !0x3;
        let cause = trap.mcause();
        self.csr.mcause = cause;
        self.csr.mtval = trap.mtval();

        // Save MIE (bit 3) into MPIE (bit 7), clear MIE, set MPP (bits 12:11) to M-mode (3).
        let mie = (self.csr.mstatus & MSTATUS_MIE) >> 3;
        self.csr.mstatus = (self.csr.mstatus & !(MSTATUS_MPIE | MSTATUS_MIE))
            | (mie << 7)
            | MSTATUS_MPP_M;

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
        self.csr.mstatus = (self.csr.mstatus & !MSTATUS_MIE)
            | (mpie << 3)
            | MSTATUS_MPIE
            | MSTATUS_MPP_M;
        self.pc = self.csr.mepc & !0x3;
    }

    fn execute(&mut self, ir: u32) -> Result<u32, Trap> {
        let op = decode::opcode(ir);
        let rd = decode::rd(ir);
        let f3 = decode::funct3(ir);
        let rs1 = decode::rs1(ir);
        let rs2 = decode::rs2(ir);
        let f7 = decode::funct7(ir);

        match op {
            // LUI
            0x37 => {
                self.set_reg(rd, decode::imm_u(ir));
                Ok(self.pc.wrapping_add(4))
            }
            // AUIPC
            0x17 => {
                self.set_reg(rd, self.pc.wrapping_add(decode::imm_u(ir)));
                Ok(self.pc.wrapping_add(4))
            }
            // JAL
            0x6F => {
                let target = self.pc.wrapping_add(decode::imm_j(ir));
                if target & 0x3 != 0 {
                    return Err(Trap::InstructionAddressMisaligned(target));
                }
                self.set_reg(rd, self.pc.wrapping_add(4));
                Ok(target)
            }
            // JALR
            0x67 => {
                if f3 != 0 {
                    return Err(Trap::IllegalInstruction(ir));
                }
                let target = self.reg(rs1).wrapping_add(decode::imm_i(ir)) & !1;
                if target & 0x3 != 0 {
                    return Err(Trap::InstructionAddressMisaligned(target));
                }
                self.set_reg(rd, self.pc.wrapping_add(4));
                Ok(target)
            }
            // BRANCH
            0x63 => {
                let a = self.reg(rs1);
                let b = self.reg(rs2);
                let take = match f3 {
                    0x0 => a == b,                          // BEQ
                    0x1 => a != b,                          // BNE
                    0x4 => (a as i32) < (b as i32),         // BLT
                    0x5 => (a as i32) >= (b as i32),        // BGE
                    0x6 => a < b,                           // BLTU
                    0x7 => a >= b,                          // BGEU
                    _ => return Err(Trap::IllegalInstruction(ir)),
                };
                if take {
                    let target = self.pc.wrapping_add(decode::imm_b(ir));
                    if target & 0x3 != 0 {
                        return Err(Trap::InstructionAddressMisaligned(target));
                    }
                    Ok(target)
                } else {
                    Ok(self.pc.wrapping_add(4))
                }
            }
            // LOAD
            0x03 => {
                let addr = self.reg(rs1).wrapping_add(decode::imm_i(ir));
                let val = match f3 {
                    0x0 => self.bus.read8(addr)? as i8 as i32 as u32,   // LB
                    0x1 => self.bus.read16(addr)? as i16 as i32 as u32, // LH
                    0x2 => self.bus.read32(addr)?,                      // LW
                    0x4 => self.bus.read8(addr)? as u32,                // LBU
                    0x5 => self.bus.read16(addr)? as u32,               // LHU
                    _ => return Err(Trap::IllegalInstruction(ir)),
                };
                self.set_reg(rd, val);
                Ok(self.pc.wrapping_add(4))
            }
            // STORE
            0x23 => {
                let addr = self.reg(rs1).wrapping_add(decode::imm_s(ir));
                let val = self.reg(rs2);
                match f3 {
                    0x0 => self.bus.write8(addr, val as u8)?,   // SB
                    0x1 => self.bus.write16(addr, val as u16)?, // SH
                    0x2 => self.bus.write32(addr, val)?,        // SW
                    _ => return Err(Trap::IllegalInstruction(ir)),
                }
                Ok(self.pc.wrapping_add(4))
            }
            // OP-IMM
            0x13 => {
                let a = self.reg(rs1);
                let imm = decode::imm_i(ir);
                let val = match f3 {
                    0x0 => a.wrapping_add(imm),                         // ADDI
                    0x2 => ((a as i32) < (imm as i32)) as u32,          // SLTI
                    0x3 => (a < imm) as u32,                            // SLTIU
                    0x4 => a ^ imm,                                     // XORI
                    0x6 => a | imm,                                     // ORI
                    0x7 => a & imm,                                     // ANDI
                    0x1 => {
                        if f7 != 0x00 {
                            return Err(Trap::IllegalInstruction(ir));
                        }
                        a.wrapping_shl(rs2) // SLLI (shamt = rs2 in 0..=31)
                    }
                    0x5 => match f7 {
                        0x00 => a.wrapping_shr(rs2),                    // SRLI
                        0x20 => ((a as i32).wrapping_shr(rs2)) as u32,  // SRAI
                        _ => return Err(Trap::IllegalInstruction(ir)),
                    },
                    _ => return Err(Trap::IllegalInstruction(ir)),
                };
                self.set_reg(rd, val);
                Ok(self.pc.wrapping_add(4))
            }
            // OP (RV32I + RV32M)
            0x33 => {
                let a = self.reg(rs1);
                let b = self.reg(rs2);
                let val = match (f7, f3) {
                    (0x00, 0x0) => a.wrapping_add(b),                   // ADD
                    (0x20, 0x0) => a.wrapping_sub(b),                   // SUB
                    (0x00, 0x1) => a.wrapping_shl(b & 0x1F),            // SLL
                    (0x00, 0x2) => ((a as i32) < (b as i32)) as u32,    // SLT
                    (0x00, 0x3) => (a < b) as u32,                      // SLTU
                    (0x00, 0x4) => a ^ b,                               // XOR
                    (0x00, 0x5) => a.wrapping_shr(b & 0x1F),            // SRL
                    (0x20, 0x5) => ((a as i32).wrapping_shr(b & 0x1F)) as u32, // SRA
                    (0x00, 0x6) => a | b,                               // OR
                    (0x00, 0x7) => a & b,                               // AND

                    // RV32M
                    (0x01, 0x0) => a.wrapping_mul(b),                   // MUL
                    (0x01, 0x1) => (((a as i32 as i64) * (b as i32 as i64)) >> 32) as u32, // MULH
                    (0x01, 0x2) => (((a as i32 as i64) * (b as u64 as i64)) >> 32) as u32, // MULHSU
                    (0x01, 0x3) => (((a as u64) * (b as u64)) >> 32) as u32,               // MULHU
                    (0x01, 0x4) => {                                    // DIV
                        if b == 0 {
                            0xFFFF_FFFF
                        } else if a == 0x8000_0000 && b == 0xFFFF_FFFF {
                            0x8000_0000
                        } else {
                            ((a as i32) / (b as i32)) as u32
                        }
                    }
                    (0x01, 0x5) => a.checked_div(b).unwrap_or(0xFFFF_FFFF), // DIVU
                    (0x01, 0x6) => {                                    // REM
                        if b == 0 {
                            a
                        } else if a == 0x8000_0000 && b == 0xFFFF_FFFF {
                            0
                        } else {
                            ((a as i32) % (b as i32)) as u32
                        }
                    }
                    (0x01, 0x7) => a.checked_rem(b).unwrap_or(a),       // REMU
                    _ => return Err(Trap::IllegalInstruction(ir)),
                };
                self.set_reg(rd, val);
                Ok(self.pc.wrapping_add(4))
            }
            // MISC-MEM (FENCE / FENCE.I)
            0x0F => match f3 {
                0x0 | 0x1 => Ok(self.pc.wrapping_add(4)),
                _ => Err(Trap::IllegalInstruction(ir)),
            },
            // AMO (RV32A)
            0x2F => self.execute_amo(ir, rd, f3, rs1, rs2),
            // SYSTEM (ECALL, EBREAK, MRET, WFI, Zicsr)
            0x73 => self.execute_system(ir, rd, f3, rs1),
            _ => Err(Trap::IllegalInstruction(ir)),
        }
    }

    fn execute_amo(&mut self, ir: u32, rd: u32, f3: u32, rs1: u32, rs2: u32) -> Result<u32, Trap> {
        if f3 != 0x2 {
            return Err(Trap::IllegalInstruction(ir));
        }

        let addr = self.reg(rs1);
        let f5 = decode::funct5(ir);

        if f5 == 0x02 {
            // LR.W requires rs2 == 0
            if rs2 != 0 {
                return Err(Trap::IllegalInstruction(ir));
            }
            let val = self.bus.read32(addr)?;
            self.reservation = Some(addr);
            self.set_reg(rd, val);
            return Ok(self.pc.wrapping_add(4));
        }

        // SC.W and AMO*.W raise Store* faults on misalignment or unmapped addresses.
        let store_fault = |trap: Trap| match trap {
            Trap::LoadAddressMisaligned(a) => Trap::StoreAddressMisaligned(a),
            Trap::LoadAccessFault(a) => Trap::StoreAccessFault(a),
            other => other,
        };

        if f5 == 0x03 {
            // SC.W: always clears reservation, checks alignment before success/failure.
            if addr & 0x3 != 0 {
                self.reservation = None;
                return Err(Trap::StoreAddressMisaligned(addr));
            }
            let reserved = self.reservation.take() == Some(addr);
            if reserved {
                let val2 = self.reg(rs2);
                self.bus.write32(addr, val2)?;
                self.set_reg(rd, 0);
            } else {
                self.set_reg(rd, 1);
            }
            return Ok(self.pc.wrapping_add(4));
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
        Ok(self.pc.wrapping_add(4))
    }

    fn execute_system(&mut self, ir: u32, rd: u32, f3: u32, rs1: u32) -> Result<u32, Trap> {
        if f3 == 0x0 {
            return match ir {
                0x0000_0073 => Err(Trap::EnvironmentCallFromMMode), // ECALL
                0x0010_0073 => Err(Trap::Breakpoint(self.pc)),     // EBREAK
                0x3020_0073 => {
                    self.mret();
                    Ok(self.pc)
                }
                0x1050_0073 => {
                    self.wfi = true;
                    Ok(self.pc.wrapping_add(4))
                }
                _ => Err(Trap::IllegalInstruction(ir)),
            };
        }

        let csr_id = decode::csr_addr(ir);
        let is_imm = (f3 & 0x4) != 0;
        let op = f3 & 0x3;
        if op == 0 {
            return Err(Trap::IllegalInstruction(ir));
        }

        // Validate CSR existence before mutating anything.
        let old = self
            .csr
            .read(csr_id, self.bus.clint.mtime, self.instret)
            .ok_or(Trap::IllegalInstruction(ir))?;

        let src = if is_imm { rs1 } else { self.reg(rs1) };

        match op {
            // CSRRW / CSRRWI: always writes CSR
            0x1 => {
                self.csr
                    .write(csr_id, src)
                    .map_err(|_| Trap::IllegalInstruction(ir))?;
                self.set_reg(rd, old);
            }
            // CSRRS / CSRRSI: writes only if rs1/uimm != 0
            0x2 => {
                if rs1 != 0 {
                    self.csr
                        .write(csr_id, old | src)
                        .map_err(|_| Trap::IllegalInstruction(ir))?;
                }
                self.set_reg(rd, old);
            }
            // CSRRC / CSRRCI: writes only if rs1/uimm != 0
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

        Ok(self.pc.wrapping_add(4))
    }
}
