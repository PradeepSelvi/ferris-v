//! RV32C (Compressed 16-bit) instruction expander to canonical 32-bit RV32I words.

#[inline(always)]
fn creg(bits: u16) -> u32 {
    8 + ((bits & 0x7) as u32)
}

#[inline(always)]
fn sext(val: u32, bits: u32) -> u32 {
    let shift = 32 - bits;
    (((val << shift) as i32) >> shift) as u32
}

#[inline(always)]
fn enc_r(funct7: u32, rs2: u32, rs1: u32, funct3: u32, rd: u32, opcode: u32) -> u32 {
    ((funct7 & 0x7F) << 25)
        | ((rs2 & 0x1F) << 20)
        | ((rs1 & 0x1F) << 15)
        | ((funct3 & 0x7) << 12)
        | ((rd & 0x1F) << 7)
        | (opcode & 0x7F)
}

#[inline(always)]
fn enc_i(imm: u32, rs1: u32, funct3: u32, rd: u32, opcode: u32) -> u32 {
    ((imm & 0xFFF) << 20)
        | ((rs1 & 0x1F) << 15)
        | ((funct3 & 0x7) << 12)
        | ((rd & 0x1F) << 7)
        | (opcode & 0x7F)
}

#[inline(always)]
fn enc_s(imm: u32, rs2: u32, rs1: u32, funct3: u32) -> u32 {
    (((imm >> 5) & 0x7F) << 25)
        | ((rs2 & 0x1F) << 20)
        | ((rs1 & 0x1F) << 15)
        | ((funct3 & 0x7) << 12)
        | ((imm & 0x1F) << 7)
        | 0x23
}

#[inline(always)]
fn enc_b(imm: u32, rs2: u32, rs1: u32, funct3: u32) -> u32 {
    (((imm >> 12) & 1) << 31)
        | (((imm >> 5) & 0x3F) << 25)
        | ((rs2 & 0x1F) << 20)
        | ((rs1 & 0x1F) << 15)
        | ((funct3 & 0x7) << 12)
        | (((imm >> 1) & 0xF) << 8)
        | (((imm >> 11) & 1) << 7)
        | 0x63
}

#[inline(always)]
fn enc_u(imm32: u32, rd: u32) -> u32 {
    (imm32 & 0xFFFF_F000) | ((rd & 0x1F) << 7) | 0x37
}

#[inline(always)]
fn enc_j(imm: u32, rd: u32) -> u32 {
    (((imm >> 20) & 1) << 31)
        | (((imm >> 1) & 0x3FF) << 21)
        | (((imm >> 11) & 1) << 20)
        | (((imm >> 12) & 0xFF) << 12)
        | ((rd & 0x1F) << 7)
        | 0x6F
}

/// Expands a 16-bit RV32C instruction (`inst & 0x3 != 0x3`) into its equivalent 32-bit
/// RV32IMA instruction, or returns `None` for illegal/reserved encodings.
pub fn expand(inst: u16) -> Option<u32> {
    expand_fd(inst, false, false)
}

/// Expands a 16-bit RV32C instruction including optional compressed single- (`F`) and
/// double-precision (`D`) floating-point loads and stores.
pub fn expand_fd(inst: u16, enable_f: bool, enable_d: bool) -> Option<u32> {
    expand_impl(inst, enable_f, enable_d, false)
}

/// Expands a 16-bit RV64C instruction (`C.LD`, `C.SD`, `C.LDSP`, `C.SDSP`, `C.ADDIW`, `C.ADDW`, `C.SUBW`, 6-bit shifts).
pub fn expand64(inst: u16, enable_f: bool, enable_d: bool) -> Option<u32> {
    expand_impl(inst, enable_f, enable_d, true)
}

fn expand_impl(inst: u16, enable_f: bool, enable_d: bool, rv64: bool) -> Option<u32> {
    let op = inst & 0x3;
    let f3 = (inst >> 13) & 0x7;
    let u = inst as u32;

    match op {
        // Quadrant 0
        0b00 => match f3 {
            // C.ADDI4SPN: addi rd', x2, nzuimm
            0b000 => {
                let nzuimm = (((u >> 7) & 0xF) << 6)
                    | (((u >> 11) & 0x3) << 4)
                    | (((u >> 5) & 0x1) << 3)
                    | (((u >> 6) & 0x1) << 2);
                if nzuimm == 0 {
                    return None;
                }
                Some(enc_i(nzuimm, 2, 0x0, creg(inst >> 2), 0x13))
            }
            // C.LW: lw rd', offset(rs1')
            0b010 => {
                let imm =
                    (((u >> 5) & 0x1) << 6) | (((u >> 10) & 0x7) << 3) | (((u >> 6) & 0x1) << 2);
                Some(enc_i(imm, creg(inst >> 7), 0x2, creg(inst >> 2), 0x03))
            }
            // C.SW: sw rs2', offset(rs1')
            0b110 => {
                let imm =
                    (((u >> 5) & 0x1) << 6) | (((u >> 10) & 0x7) << 3) | (((u >> 6) & 0x1) << 2);
                Some(enc_s(imm, creg(inst >> 2), creg(inst >> 7), 0x2))
            }
            // C.FLD (D enabled)
            0b001 if enable_d => {
                let imm = (((u >> 5) & 0x3) << 6) | (((u >> 10) & 0x7) << 3);
                Some(enc_i(imm, creg(inst >> 7), 0x3, creg(inst >> 2), 0x07))
            }
            // C.LD (RV64) / C.FLW (RV32 F enabled)
            0b011 if rv64 => {
                let imm = (((u >> 5) & 0x3) << 6) | (((u >> 10) & 0x7) << 3);
                Some(enc_i(imm, creg(inst >> 7), 0x3, creg(inst >> 2), 0x03))
            }
            0b011 if enable_f => {
                let imm =
                    (((u >> 5) & 0x1) << 6) | (((u >> 10) & 0x7) << 3) | (((u >> 6) & 0x1) << 2);
                Some(enc_i(imm, creg(inst >> 7), 0x2, creg(inst >> 2), 0x07))
            }
            // C.FSD (D enabled)
            0b101 if enable_d => {
                let imm = (((u >> 5) & 0x3) << 6) | (((u >> 10) & 0x7) << 3);
                let rd = creg(inst >> 2);
                let rs1 = creg(inst >> 7);
                Some(
                    (((imm >> 5) & 0x7F) << 25)
                        | (rd << 20)
                        | (rs1 << 15)
                        | (0x3 << 12)
                        | ((imm & 0x1F) << 7)
                        | 0x27,
                )
            }
            // C.SD (RV64) / C.FSW (RV32 F enabled)
            0b111 if rv64 => {
                let imm = (((u >> 5) & 0x3) << 6) | (((u >> 10) & 0x7) << 3);
                Some(enc_s(imm, creg(inst >> 2), creg(inst >> 7), 0x3))
            }
            0b111 if enable_f => {
                let imm =
                    (((u >> 5) & 0x1) << 6) | (((u >> 10) & 0x7) << 3) | (((u >> 6) & 0x1) << 2);
                let rd = creg(inst >> 2);
                let rs1 = creg(inst >> 7);
                Some(
                    (((imm >> 5) & 0x7F) << 25)
                        | (rd << 20)
                        | (rs1 << 15)
                        | (0x2 << 12)
                        | ((imm & 0x1F) << 7)
                        | 0x27,
                )
            }
            _ => None,
        },

        // Quadrant 1
        0b01 => match f3 {
            // C.NOP / C.ADDI
            0b000 => {
                let rd = (u >> 7) & 0x1F;
                let imm = sext((((u >> 12) & 1) << 5) | ((u >> 2) & 0x1F), 6);
                Some(enc_i(imm, rd, 0x0, rd, 0x13))
            }
            // C.ADDIW (RV64) / C.JAL (RV32) / C.J
            0b001 if rv64 => {
                let rd = (u >> 7) & 0x1F;
                if rd == 0 {
                    return None;
                }
                let imm = sext((((u >> 12) & 1) << 5) | ((u >> 2) & 0x1F), 6);
                Some(enc_i(imm, rd, 0x0, rd, 0x1B))
            }
            0b001 | 0b101 => {
                let raw = (((u >> 12) & 1) << 11)
                    | (((u >> 8) & 1) << 10)
                    | (((u >> 9) & 0x3) << 8)
                    | (((u >> 6) & 1) << 7)
                    | (((u >> 7) & 1) << 6)
                    | (((u >> 2) & 1) << 5)
                    | (((u >> 11) & 1) << 4)
                    | (((u >> 3) & 0x7) << 1);
                let imm = sext(raw, 12);
                let rd = if f3 == 0b001 { 1 } else { 0 };
                Some(enc_j(imm, rd))
            }
            // C.LI: addi rd, x0, imm
            0b010 => {
                let rd = (u >> 7) & 0x1F;
                let imm = sext((((u >> 12) & 1) << 5) | ((u >> 2) & 0x1F), 6);
                Some(enc_i(imm, 0, 0x0, rd, 0x13))
            }
            // C.ADDI16SP (rd=2) / C.LUI (rd!=2)
            0b011 => {
                let rd = (u >> 7) & 0x1F;
                if rd == 2 {
                    let raw = (((u >> 12) & 1) << 9)
                        | (((u >> 3) & 0x3) << 7)
                        | (((u >> 5) & 1) << 6)
                        | (((u >> 2) & 1) << 5)
                        | (((u >> 6) & 1) << 4);
                    if raw == 0 {
                        return None;
                    }
                    let imm = sext(raw, 10);
                    Some(enc_i(imm, 2, 0x0, 2, 0x13))
                } else {
                    let raw = (((u >> 12) & 1) << 17) | (((u >> 2) & 0x1F) << 12);
                    if raw == 0 {
                        return None;
                    }
                    let imm32 = sext(raw, 18);
                    Some(enc_u(imm32, rd))
                }
            }
            // MISC-ALU: C.SRLI, C.SRAI, C.ANDI, C.SUB, C.XOR, C.OR, C.AND
            0b100 => {
                let sub = (u >> 10) & 0x3;
                let rdp = creg(inst >> 7);
                let bit12 = (u >> 12) & 1;
                match sub {
                    0b00 => {
                        if !rv64 && bit12 != 0 {
                            return None;
                        }
                        let shamt = (bit12 << 5) | ((u >> 2) & 0x1F);
                        Some(enc_i(shamt, rdp, 0x5, rdp, 0x13))
                    }
                    0b01 => {
                        if !rv64 && bit12 != 0 {
                            return None;
                        }
                        let shamt = (bit12 << 5) | ((u >> 2) & 0x1F);
                        Some(enc_i(0x400 | shamt, rdp, 0x5, rdp, 0x13))
                    }
                    0b10 => {
                        let imm = sext((bit12 << 5) | ((u >> 2) & 0x1F), 6);
                        Some(enc_i(imm, rdp, 0x7, rdp, 0x13))
                    }
                    0b11 => {
                        let rs2p = creg(inst >> 2);
                        if bit12 != 0 {
                            if !rv64 {
                                return None;
                            }
                            return match (u >> 5) & 0x3 {
                                0b00 => Some(enc_r(0x20, rs2p, rdp, 0x0, rdp, 0x3B)), // C.SUBW
                                0b01 => Some(enc_r(0x00, rs2p, rdp, 0x0, rdp, 0x3B)), // C.ADDW
                                _ => None,
                            };
                        }
                        match (u >> 5) & 0x3 {
                            0b00 => Some(enc_r(0x20, rs2p, rdp, 0x0, rdp, 0x33)), // SUB
                            0b01 => Some(enc_r(0x00, rs2p, rdp, 0x4, rdp, 0x33)), // XOR
                            0b10 => Some(enc_r(0x00, rs2p, rdp, 0x6, rdp, 0x33)), // OR
                            0b11 => Some(enc_r(0x00, rs2p, rdp, 0x7, rdp, 0x33)), // AND
                            _ => unreachable!(),
                        }
                    }
                    _ => unreachable!(),
                }
            }
            // C.BEQZ / C.BNEZ
            0b110 | 0b111 => {
                let raw = (((u >> 12) & 1) << 8)
                    | (((u >> 5) & 0x3) << 6)
                    | (((u >> 2) & 0x1) << 5)
                    | (((u >> 10) & 0x3) << 3)
                    | (((u >> 3) & 0x3) << 1);
                let imm = sext(raw, 9);
                let funct3 = if f3 == 0b110 { 0x0 } else { 0x1 };
                Some(enc_b(imm, 0, creg(inst >> 7), funct3))
            }
            _ => None,
        },

        // Quadrant 2
        0b10 => match f3 {
            // C.SLLI
            0b000 => {
                let bit12 = (u >> 12) & 1;
                if !rv64 && bit12 != 0 {
                    return None;
                }
                let rd = (u >> 7) & 0x1F;
                let shamt = (bit12 << 5) | ((u >> 2) & 0x1F);
                Some(enc_i(shamt, rd, 0x1, rd, 0x13))
            }
            // C.LWSP
            0b010 => {
                let rd = (u >> 7) & 0x1F;
                if rd == 0 {
                    return None;
                }
                let imm =
                    (((u >> 2) & 0x3) << 6) | (((u >> 12) & 1) << 5) | (((u >> 4) & 0x7) << 2);
                Some(enc_i(imm, 2, 0x2, rd, 0x03))
            }
            // C.JR, C.MV, C.EBREAK, C.JALR, C.ADD
            0b100 => {
                let bit12 = (u >> 12) & 1;
                let rs1 = (u >> 7) & 0x1F;
                let rs2 = (u >> 2) & 0x1F;
                if bit12 == 0 {
                    if rs2 == 0 {
                        if rs1 == 0 {
                            return None;
                        }
                        Some(enc_i(0, rs1, 0x0, 0, 0x67)) // C.JR
                    } else {
                        Some(enc_r(0x00, rs2, 0, 0x0, rs1, 0x33)) // C.MV
                    }
                } else if rs1 == 0 && rs2 == 0 {
                    Some(0x0010_0073) // C.EBREAK
                } else if rs2 == 0 {
                    Some(enc_i(0, rs1, 0x0, 1, 0x67)) // C.JALR
                } else {
                    Some(enc_r(0x00, rs2, rs1, 0x0, rs1, 0x33)) // C.ADD
                }
            }
            // C.SWSP
            0b110 => {
                let rs2 = (u >> 2) & 0x1F;
                let imm = (((u >> 7) & 0x3) << 6) | (((u >> 9) & 0xF) << 2);
                Some(enc_s(imm, rs2, 2, 0x2))
            }
            // C.FLDSP (D enabled)
            0b001 if enable_d => {
                let imm =
                    (((u >> 2) & 0x7) << 6) | (((u >> 12) & 1) << 5) | (((u >> 5) & 0x3) << 3);
                Some(enc_i(imm, 2, 0x3, (u >> 7) & 0x1F, 0x07))
            }
            // C.LDSP (RV64) / C.FLWSP (RV32 F enabled)
            0b011 if rv64 => {
                let rd = (u >> 7) & 0x1F;
                if rd == 0 {
                    return None;
                }
                let imm =
                    (((u >> 2) & 0x7) << 6) | (((u >> 12) & 1) << 5) | (((u >> 5) & 0x3) << 3);
                Some(enc_i(imm, 2, 0x3, rd, 0x03))
            }
            0b011 if enable_f => {
                let imm =
                    (((u >> 2) & 0x3) << 6) | (((u >> 12) & 1) << 5) | (((u >> 4) & 0x7) << 2);
                Some(enc_i(imm, 2, 0x2, (u >> 7) & 0x1F, 0x07))
            }
            // C.FSDSP (D enabled)
            0b101 if enable_d => {
                let rs2 = (u >> 2) & 0x1F;
                let imm = (((u >> 7) & 0x7) << 6) | (((u >> 10) & 0x7) << 3);
                Some(
                    (((imm >> 5) & 0x7F) << 25)
                        | (rs2 << 20)
                        | (2 << 15)
                        | (0x3 << 12)
                        | ((imm & 0x1F) << 7)
                        | 0x27,
                )
            }
            // C.SDSP (RV64) / C.FSWSP (RV32 F enabled)
            0b111 if rv64 => {
                let rs2 = (u >> 2) & 0x1F;
                let imm = (((u >> 7) & 0x7) << 6) | (((u >> 10) & 0x7) << 3);
                Some(enc_s(imm, rs2, 2, 0x3))
            }
            0b111 if enable_f => {
                let rs2 = (u >> 2) & 0x1F;
                let imm = (((u >> 7) & 0x3) << 6) | (((u >> 9) & 0xF) << 2);
                Some(
                    (((imm >> 5) & 0x7F) << 25)
                        | (rs2 << 20)
                        | (2 << 15)
                        | (0x2 << 12)
                        | ((imm & 0x1F) << 7)
                        | 0x27,
                )
            }
            _ => None,
        },

        _ => None,
    }
}
