//! RISC-V 32-bit instruction field extractors and immediate sign-extenders.

/// Extracts the 7-bit opcode (`inst[6:0]`).
#[inline(always)]
pub fn opcode(ir: u32) -> u32 {
    ir & 0x7F
}

/// Extracts the destination register index (`inst[11:7]`).
#[inline(always)]
pub fn rd(ir: u32) -> u32 {
    (ir >> 7) & 0x1F
}

/// Extracts the 3-bit funct3 field (`inst[14:12]`).
#[inline(always)]
pub fn funct3(ir: u32) -> u32 {
    (ir >> 12) & 0x07
}

/// Extracts source register 1 index (`inst[19:15]`).
#[inline(always)]
pub fn rs1(ir: u32) -> u32 {
    (ir >> 15) & 0x1F
}

/// Extracts source register 2 index / shift amount (`inst[24:20]`).
#[inline(always)]
pub fn rs2(ir: u32) -> u32 {
    (ir >> 20) & 0x1F
}

/// Extracts the 7-bit funct7 field (`inst[31:25]`).
#[inline(always)]
pub fn funct7(ir: u32) -> u32 {
    (ir >> 25) & 0x7F
}

/// Extracts the 5-bit atomic operation code (`inst[31:27]`) for RV32A.
#[inline(always)]
pub fn funct5(ir: u32) -> u32 {
    (ir >> 27) & 0x1F
}

/// Extracts the 12-bit CSR address (`inst[31:20]`) for Zicsr instructions.
#[inline(always)]
pub fn csr_addr(ir: u32) -> u32 {
    ir >> 20
}

/// Sign-extends `val` from `bits` width (1..=32) to 32 bits.
#[inline(always)]
pub fn sign_extend(val: u32, bits: u32) -> u32 {
    let shift = 32 - bits;
    (((val << shift) as i32) >> shift) as u32
}

/// Decodes the sign-extended I-type immediate (`inst[31:20]`).
#[inline(always)]
pub fn imm_i(ir: u32) -> u32 {
    ((ir as i32) >> 20) as u32
}

/// Decodes the sign-extended S-type immediate (`inst[31:25] | inst[11:7]`).
#[inline(always)]
pub fn imm_s(ir: u32) -> u32 {
    let raw = ((ir >> 25) << 5) | ((ir >> 7) & 0x1F);
    sign_extend(raw, 12)
}

/// Decodes the sign-extended B-type immediate (`inst[31] | inst[7] | inst[30:25] | inst[11:8] | 0`).
#[inline(always)]
pub fn imm_b(ir: u32) -> u32 {
    let raw = ((ir >> 31) << 12)
        | (((ir >> 7) & 0x1) << 11)
        | (((ir >> 25) & 0x3F) << 5)
        | (((ir >> 8) & 0xF) << 1);
    sign_extend(raw, 13)
}

/// Decodes the U-type upper immediate (`inst[31:12] << 12`).
#[inline(always)]
pub fn imm_u(ir: u32) -> u32 {
    ir & 0xFFFF_F000
}

/// Decodes the sign-extended J-type immediate (`inst[31] | inst[19:12] | inst[20] | inst[30:21] | 0`).
#[inline(always)]
pub fn imm_j(ir: u32) -> u32 {
    let raw = ((ir >> 31) << 20)
        | (((ir >> 12) & 0xFF) << 12)
        | (((ir >> 20) & 0x1) << 11)
        | (((ir >> 21) & 0x3FF) << 1);
    sign_extend(raw, 21)
}
