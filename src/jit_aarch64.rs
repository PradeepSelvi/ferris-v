//! Native `AArch64` (ARM64) basic-block JIT encoder & code generator (`--features jit` on ARM64,
//! and host-agnostic codegen testable on all architectures).
//!
//! Targets the shared `JitCtx` / `CompiledEntry` ABI (`extern "C" fn(*mut JitCtx) -> u32`) for both
//! Apple Silicon (`MAP_JIT`) and Linux ARM64 (`mprotect` W^X).

use crate::block::{DecodedBlock, BLOCK_CACHE_MASK};
use crate::bus::RAM_BASE;
use crate::cpu::DecodedOp;
use crate::ext::COVERAGE_MAP_SIZE;

const A64_JIT_TLB_SIZE: usize = 1024;

// AArch64 GP register indices (0..=30, 31 = SP or XZR/WZR depending on opcode)
const X0: u8 = 0;
const X1: u8 = 1;
const X2: u8 = 2;
const X3: u8 = 3;
const X4: u8 = 4;
const X5: u8 = 5;
const X6: u8 = 6;
const X7: u8 = 7;
const X8: u8 = 8;
const X9: u8 = 9;
const X10: u8 = 10;
const X11: u8 = 11;
const X12: u8 = 12;
const X19: u8 = 19; // Pinned *mut JitCtx
const X20: u8 = 20; // Pinned *mut u32 regs
const X21: u8 = 21; // Pinned *mut u8 ram_base
const X22: u8 = 22; // Pinned w22 ram_limit_u32
const X23: u8 = 23; // Pinned guest x1 (ra)
const X24: u8 = 24; // Pinned guest x2 (sp)
const X25: u8 = 25; // Pinned guest x10 (a0)
const X26: u8 = 26; // Pinned guest x11 (a1)
const X29: u8 = 29;
const X30: u8 = 30;
const SP: u8 = 31;
const XZR: u8 = 31;

// AArch64 Condition codes
const CC_EQ: u8 = 0x0;
const CC_NE: u8 = 0x1;
const CC_HS: u8 = 0x2; // unsigned >=
const CC_LO: u8 = 0x3; // unsigned <
const CC_HI: u8 = 0x8; // unsigned >
const CC_LS: u8 = 0x9; // unsigned <=
const CC_GE: u8 = 0xA; // signed >=
const CC_LT: u8 = 0xB; // signed <

const CC_GT: u8 = 0xC; // signed >

// Shared JitCtx byte offsets (identical to `src/jit.rs`)
const CTX_CODE_BITMAP: u16 = 16;
const CTX_DIRTY_BITMAP: u16 = 24;
const CTX_LOAD_TLB: u16 = 32;
const CTX_STORE_TLB: u16 = 40;
const CTX_FETCH_TLB: u16 = 48;
const CTX_ENTRIES: u16 = 56;
const CTX_PAGE_GEN_PTR: u16 = 64;
const CTX_PAGE_GEN_BASE: u16 = 72;
const CTX_COV_BITMAP: u16 = 80;
const CTX_COV_PREV: u16 = 88;
const CTX_COV_UNIQUE: u16 = 96;
const CTX_COV_TOTAL: u16 = 104;
const CTX_LOAD_PREFIX: u16 = 112;
const CTX_STORE_PREFIX: u16 = 120;
const CTX_FETCH_PREFIX: u16 = 128;
const CTX_RAM_LIMIT: u16 = 136;
const CTX_PC: u16 = 140;
const CTX_EXECUTED: u16 = 144;
const CTX_BUDGET: u16 = 148;
const CTX_PAGE_VA: u16 = 152;
const CTX_PAGE_PA: u16 = 156;
const CTX_EXPECTED_PAGE_GEN: u16 = 160;
const CTX_EXPECTED_EPOCH: u16 = 164;
const CTX_MMU_LOAD: u16 = 168;
const CTX_MMU_STORE: u16 = 169;
const CTX_MMU_FETCH: u16 = 170;
const CTX_STRICT_ALIGN: u16 = 171;
const CTX_DIRTY_TRACKING: u16 = 172;
const CTX_SLOW_STORE: u16 = 173;
const CTX_PMP_BARE: u16 = 174;
const CTX_ISA_FLAGS: u16 = 175;
const CTX_ENABLE_B: u16 = 176;
const CTX_ENABLE_ZICOND: u16 = 177;
const CTX_TLB_HOST: u16 = 184;
const CTX_TLB_REFILL: u16 = 192;

#[derive(Clone, Copy)]
enum BranchKind {
    Uncond,
    Cond(u8),
    Cbz32(u8),
    Cbnz32(u8),
    Cbz64(u8),
    Tbnz32(u8, u8),
    Tbnz64(u8, u8),
}

struct BranchPatch {
    pos: usize,
    kind: BranchKind,
}

/// Assembler buffer emitting little-endian 32-bit `AArch64` instructions with symbolic branch patching.
pub struct A64Buf {
    pub code: Vec<u8>,
    bail_sites: Vec<(BranchPatch, u32, u32)>,
}

impl Default for A64Buf {
    fn default() -> Self {
        Self::new()
    }
}

impl A64Buf {
    pub fn new() -> Self {
        Self {
            code: Vec::with_capacity(512),
            bail_sites: Vec::new(),
        }
    }

    #[inline(always)]
    pub fn pos(&self) -> usize {
        self.code.len()
    }

    #[inline(always)]
    pub fn emit(&mut self, insn: u32) {
        self.code.extend_from_slice(&insn.to_le_bytes());
    }

    fn patch_word(&mut self, pos: usize, insn: u32) {
        self.code[pos..pos + 4].copy_from_slice(&insn.to_le_bytes());
    }

    fn emit_b_placeholder(&mut self) -> BranchPatch {
        let pos = self.pos();
        self.emit(0x1400_0000);
        BranchPatch {
            pos,
            kind: BranchKind::Uncond,
        }
    }

    fn emit_bcc_placeholder(&mut self, cc: u8) -> BranchPatch {
        let pos = self.pos();
        self.emit(0x5400_0000 | ((cc & 0xF) as u32));
        BranchPatch {
            pos,
            kind: BranchKind::Cond(cc),
        }
    }

    fn emit_cbz32_placeholder(&mut self, rt: u8) -> BranchPatch {
        let pos = self.pos();
        self.emit(0x3400_0000 | ((rt & 31) as u32));
        BranchPatch {
            pos,
            kind: BranchKind::Cbz32(rt),
        }
    }

    fn emit_cbnz32_placeholder(&mut self, rt: u8) -> BranchPatch {
        let pos = self.pos();
        self.emit(0x3500_0000 | ((rt & 31) as u32));
        BranchPatch {
            pos,
            kind: BranchKind::Cbnz32(rt),
        }
    }

    fn emit_cbz64_placeholder(&mut self, rt: u8) -> BranchPatch {
        let pos = self.pos();
        self.emit(0xB400_0000 | ((rt & 31) as u32));
        BranchPatch {
            pos,
            kind: BranchKind::Cbz64(rt),
        }
    }

    fn emit_tbnz32_placeholder(&mut self, rt: u8, bit: u8) -> BranchPatch {
        let pos = self.pos();
        self.emit(0x3700_0000 | (((bit & 31) as u32) << 19) | ((rt & 31) as u32));
        BranchPatch {
            pos,
            kind: BranchKind::Tbnz32(rt, bit),
        }
    }

    fn emit_tbnz64_placeholder(&mut self, rt: u8, bit: u8) -> BranchPatch {
        let pos = self.pos();
        let b5 = ((bit >> 5) & 1) as u32;
        let b40 = (bit & 31) as u32;
        self.emit(0x3700_0000 | (b5 << 31) | (b40 << 19) | ((rt & 31) as u32));
        BranchPatch {
            pos,
            kind: BranchKind::Tbnz64(rt, bit),
        }
    }

    fn patch_branch(&mut self, patch: &BranchPatch, target: usize) {
        let rel_words = ((target as isize) - (patch.pos as isize)) >> 2;
        let insn = match patch.kind {
            BranchKind::Uncond => 0x1400_0000 | ((rel_words as u32) & 0x03FF_FFFF),
            BranchKind::Cond(cc) => {
                0x5400_0000 | (((rel_words as u32) & 0x0007_FFFF) << 5) | ((cc & 0xF) as u32)
            }
            BranchKind::Cbz32(rt) => {
                0x3400_0000 | (((rel_words as u32) & 0x0007_FFFF) << 5) | ((rt & 31) as u32)
            }
            BranchKind::Cbnz32(rt) => {
                0x3500_0000 | (((rel_words as u32) & 0x0007_FFFF) << 5) | ((rt & 31) as u32)
            }
            BranchKind::Cbz64(rt) => {
                0xB400_0000 | (((rel_words as u32) & 0x0007_FFFF) << 5) | ((rt & 31) as u32)
            }
            BranchKind::Tbnz32(rt, bit) => {
                0x3700_0000
                    | (((bit & 31) as u32) << 19)
                    | (((rel_words as u32) & 0x3FFF) << 5)
                    | ((rt & 31) as u32)
            }
            BranchKind::Tbnz64(rt, bit) => {
                let b5 = ((bit >> 5) & 1) as u32;
                let b40 = (bit & 31) as u32;
                0x3700_0000
                    | (b5 << 31)
                    | (b40 << 19)
                    | (((rel_words as u32) & 0x3FFF) << 5)
                    | ((rt & 31) as u32)
            }
        };
        self.patch_word(patch.pos, insn);
    }

    // ---- Instruction primitives ----

    #[inline(always)]
    pub fn ret(&mut self) {
        self.emit(0xD65F_03C0);
    }

    #[inline(always)]
    pub fn br(&mut self, rn: u8) {
        self.emit(0xD61F_0000 | (((rn & 31) as u32) << 5));
    }

    pub fn mov_u32(&mut self, rd: u8, val: u32) {
        if val == u32::MAX {
            self.emit(0x1280_0000 | ((rd & 31) as u32));
            return;
        }
        let lo = val & 0xFFFF;
        let hi = (val >> 16) & 0xFFFF;
        self.emit(0x5280_0000 | (lo << 5) | ((rd & 31) as u32));
        if hi != 0 {
            self.emit(0x72A0_0000 | (hi << 5) | ((rd & 31) as u32));
        }
    }

    pub fn mov_u64(&mut self, rd: u8, val: u64) {
        let lo = (val & 0xFFFF) as u32;
        self.emit(0xD280_0000 | (lo << 5) | ((rd & 31) as u32));
        for hw in 1..4u32 {
            let chunk = ((val >> (hw * 16)) & 0xFFFF) as u32;
            if chunk != 0 {
                self.emit(0xF280_0000 | (hw << 21) | (chunk << 5) | ((rd & 31) as u32));
            }
        }
    }

    #[inline(always)]
    pub fn mov32(&mut self, rd: u8, rm: u8) {
        self.emit(0x2A00_03E0 | (((rm & 31) as u32) << 16) | ((rd & 31) as u32));
    }

    #[inline(always)]
    pub fn mov64(&mut self, rd: u8, rm: u8) {
        self.emit(0xAA00_03E0 | (((rm & 31) as u32) << 16) | ((rd & 31) as u32));
    }

    #[inline(always)]
    pub fn ldr32_imm(&mut self, rt: u8, rn: u8, byte_off: u16) {
        debug_assert!((byte_off & 3) == 0);
        let imm12 = ((byte_off >> 2) & 0xFFF) as u32;
        self.emit(0xB940_0000 | (imm12 << 10) | (((rn & 31) as u32) << 5) | ((rt & 31) as u32));
    }

    #[inline(always)]
    pub fn str32_imm(&mut self, rt: u8, rn: u8, byte_off: u16) {
        debug_assert!((byte_off & 3) == 0);
        let imm12 = ((byte_off >> 2) & 0xFFF) as u32;
        self.emit(0xB900_0000 | (imm12 << 10) | (((rn & 31) as u32) << 5) | ((rt & 31) as u32));
    }

    #[inline(always)]
    pub fn ldr64_imm(&mut self, rt: u8, rn: u8, byte_off: u16) {
        debug_assert!((byte_off & 7) == 0);
        let imm12 = ((byte_off >> 3) & 0xFFF) as u32;
        self.emit(0xF940_0000 | (imm12 << 10) | (((rn & 31) as u32) << 5) | ((rt & 31) as u32));
    }

    #[inline(always)]
    pub fn str64_imm(&mut self, rt: u8, rn: u8, byte_off: u16) {
        debug_assert!((byte_off & 7) == 0);
        let imm12 = ((byte_off >> 3) & 0xFFF) as u32;
        self.emit(0xF900_0000 | (imm12 << 10) | (((rn & 31) as u32) << 5) | ((rt & 31) as u32));
    }

    #[inline(always)]
    pub fn ldrb_imm(&mut self, rt: u8, rn: u8, byte_off: u16) {
        let imm12 = (byte_off & 0xFFF) as u32;
        self.emit(0x3940_0000 | (imm12 << 10) | (((rn & 31) as u32) << 5) | ((rt & 31) as u32));
    }

    #[inline(always)]
    pub fn ldrb_reg(&mut self, rt: u8, rn: u8, rm: u8) {
        self.emit(
            0x3860_6800
                | (((rm & 31) as u32) << 16)
                | (((rn & 31) as u32) << 5)
                | ((rt & 31) as u32),
        );
    }

    #[inline(always)]
    pub fn ldr8s_reg(&mut self, rt: u8, rn: u8, rm: u8) {
        self.emit(
            0x38E0_6800
                | (((rm & 31) as u32) << 16)
                | (((rn & 31) as u32) << 5)
                | ((rt & 31) as u32),
        );
    }

    #[inline(always)]
    pub fn ldr16s_reg(&mut self, rt: u8, rn: u8, rm: u8) {
        self.emit(
            0x78E0_6800
                | (((rm & 31) as u32) << 16)
                | (((rn & 31) as u32) << 5)
                | ((rt & 31) as u32),
        );
    }

    #[inline(always)]
    pub fn ldr16u_reg(&mut self, rt: u8, rn: u8, rm: u8) {
        self.emit(
            0x7860_6800
                | (((rm & 31) as u32) << 16)
                | (((rn & 31) as u32) << 5)
                | ((rt & 31) as u32),
        );
    }

    #[inline(always)]
    pub fn ldr32_reg(&mut self, rt: u8, rn: u8, rm: u8) {
        self.emit(
            0xB860_6800
                | (((rm & 31) as u32) << 16)
                | (((rn & 31) as u32) << 5)
                | ((rt & 31) as u32),
        );
    }

    #[inline(always)]
    pub fn ldr64_reg_lsl3(&mut self, rt: u8, rn: u8, rm: u8) {
        self.emit(
            0xF860_7800
                | (((rm & 31) as u32) << 16)
                | (((rn & 31) as u32) << 5)
                | ((rt & 31) as u32),
        );
    }

    #[inline(always)]
    pub fn str64_reg_lsl3(&mut self, rt: u8, rn: u8, rm: u8) {
        self.emit(
            0xF820_7800
                | (((rm & 31) as u32) << 16)
                | (((rn & 31) as u32) << 5)
                | ((rt & 31) as u32),
        );
    }

    #[inline(always)]
    pub fn str8_reg(&mut self, rt: u8, rn: u8, rm: u8) {
        self.emit(
            0x3820_6800
                | (((rm & 31) as u32) << 16)
                | (((rn & 31) as u32) << 5)
                | ((rt & 31) as u32),
        );
    }

    #[inline(always)]
    pub fn str16_reg(&mut self, rt: u8, rn: u8, rm: u8) {
        self.emit(
            0x7820_6800
                | (((rm & 31) as u32) << 16)
                | (((rn & 31) as u32) << 5)
                | ((rt & 31) as u32),
        );
    }

    #[inline(always)]
    pub fn str32_reg(&mut self, rt: u8, rn: u8, rm: u8) {
        self.emit(
            0xB820_6800
                | (((rm & 31) as u32) << 16)
                | (((rn & 31) as u32) << 5)
                | ((rt & 31) as u32),
        );
    }

    #[inline(always)]
    pub fn add32(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(
            0x0B00_0000
                | (((rm & 31) as u32) << 16)
                | (((rn & 31) as u32) << 5)
                | ((rd & 31) as u32),
        );
    }

    #[inline(always)]
    pub fn sub32(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(
            0x4B00_0000
                | (((rm & 31) as u32) << 16)
                | (((rn & 31) as u32) << 5)
                | ((rd & 31) as u32),
        );
    }

    #[inline(always)]
    pub fn add64(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(
            0x8B00_0000
                | (((rm & 31) as u32) << 16)
                | (((rn & 31) as u32) << 5)
                | ((rd & 31) as u32),
        );
    }

    #[inline(always)]
    pub fn add32_imm(&mut self, rd: u8, rn: u8, imm12: u16) {
        self.emit(
            0x1100_0000
                | (((imm12 & 0xFFF) as u32) << 10)
                | (((rn & 31) as u32) << 5)
                | ((rd & 31) as u32),
        );
    }

    #[inline(always)]
    pub fn cmp32(&mut self, rn: u8, rm: u8) {
        self.emit(0x6B00_001F | (((rm & 31) as u32) << 16) | (((rn & 31) as u32) << 5));
    }

    #[inline(always)]
    pub fn cmp64(&mut self, rn: u8, rm: u8) {
        self.emit(0xEB00_001F | (((rm & 31) as u32) << 16) | (((rn & 31) as u32) << 5));
    }

    #[inline(always)]
    pub fn tst32(&mut self, rn: u8, rm: u8) {
        self.emit(0x6A00_001F | (((rm & 31) as u32) << 16) | (((rn & 31) as u32) << 5));
    }

    #[inline(always)]
    pub fn and32(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(
            0x0A00_0000
                | (((rm & 31) as u32) << 16)
                | (((rn & 31) as u32) << 5)
                | ((rd & 31) as u32),
        );
    }

    #[inline(always)]
    pub fn orr32(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(
            0x2A00_0000
                | (((rm & 31) as u32) << 16)
                | (((rn & 31) as u32) << 5)
                | ((rd & 31) as u32),
        );
    }

    #[inline(always)]
    pub fn orr64(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(
            0xAA00_0000
                | (((rm & 31) as u32) << 16)
                | (((rn & 31) as u32) << 5)
                | ((rd & 31) as u32),
        );
    }

    #[inline(always)]
    pub fn eor32(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(
            0x4A00_0000
                | (((rm & 31) as u32) << 16)
                | (((rn & 31) as u32) << 5)
                | ((rd & 31) as u32),
        );
    }

    #[inline(always)]
    pub fn lslv32(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(
            0x1AC0_2000
                | (((rm & 31) as u32) << 16)
                | (((rn & 31) as u32) << 5)
                | ((rd & 31) as u32),
        );
    }

    #[inline(always)]
    pub fn lsrv32(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(
            0x1AC0_2400
                | (((rm & 31) as u32) << 16)
                | (((rn & 31) as u32) << 5)
                | ((rd & 31) as u32),
        );
    }

    #[inline(always)]
    pub fn asrv32(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(
            0x1AC0_2800
                | (((rm & 31) as u32) << 16)
                | (((rn & 31) as u32) << 5)
                | ((rd & 31) as u32),
        );
    }

    #[inline(always)]
    pub fn lsl32_imm(&mut self, rd: u8, rn: u8, shift: u8) {
        let s = shift & 31;
        if s == 0 {
            self.mov32(rd, rn);
        } else {
            let immr = (32 - s) as u32;
            let imms = (31 - s) as u32;
            self.emit(
                0x5300_0000
                    | (immr << 16)
                    | (imms << 10)
                    | (((rn & 31) as u32) << 5)
                    | ((rd & 31) as u32),
            );
        }
    }

    #[inline(always)]
    pub fn lsr32_imm(&mut self, rd: u8, rn: u8, shift: u8) {
        let s = (shift & 31) as u32;
        self.emit(0x5300_7C00 | (s << 16) | (((rn & 31) as u32) << 5) | ((rd & 31) as u32));
    }

    #[inline(always)]
    pub fn asr32_imm(&mut self, rd: u8, rn: u8, shift: u8) {
        let s = (shift & 31) as u32;
        self.emit(0x1300_7C00 | (s << 16) | (((rn & 31) as u32) << 5) | ((rd & 31) as u32));
    }

    #[inline(always)]
    pub fn lsl64_imm(&mut self, rd: u8, rn: u8, shift: u8) {
        let s = shift & 63;
        if s == 0 {
            self.mov64(rd, rn);
        } else {
            let immr = (64 - s) as u32;
            let imms = (63 - s) as u32;
            self.emit(
                0xD340_0000
                    | (immr << 16)
                    | (imms << 10)
                    | (((rn & 31) as u32) << 5)
                    | ((rd & 31) as u32),
            );
        }
    }

    #[inline(always)]
    pub fn lsr64_imm(&mut self, rd: u8, rn: u8, shift: u8) {
        let s = (shift & 63) as u32;
        self.emit(0xD340_FC00 | (s << 16) | (((rn & 31) as u32) << 5) | ((rd & 31) as u32));
    }

    #[inline(always)]
    pub fn ubfx32_low(&mut self, rd: u8, rn: u8, width_bits: u8) {
        let imms = ((width_bits.saturating_sub(1)) & 31) as u32;
        self.emit(0x5300_0000 | (imms << 10) | (((rn & 31) as u32) << 5) | ((rd & 31) as u32));
    }

    #[inline(always)]
    pub fn mul32(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(
            0x1B00_7C00
                | (((rm & 31) as u32) << 16)
                | (((rn & 31) as u32) << 5)
                | ((rd & 31) as u32),
        );
    }

    #[inline(always)]
    pub fn smull(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(
            0x9B20_7C00
                | (((rm & 31) as u32) << 16)
                | (((rn & 31) as u32) << 5)
                | ((rd & 31) as u32),
        );
    }

    #[inline(always)]
    pub fn umull(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(
            0x9BA0_7C00
                | (((rm & 31) as u32) << 16)
                | (((rn & 31) as u32) << 5)
                | ((rd & 31) as u32),
        );
    }

    #[inline(always)]
    pub fn cset32(&mut self, rd: u8, cc: u8) {
        self.emit(0x1A9F_07E0 | ((((cc ^ 1) & 0xF) as u32) << 12) | ((rd & 31) as u32));
    }

    fn emit_prologue(&mut self) {
        // stp x29, x30, [sp, #-80]!  (imm7 = -10 = 0x76)
        self.emit(
            0xA980_0000
                | ((((-10i32) as u32) & 0x7F) << 15)
                | ((X30 as u32) << 10)
                | ((SP as u32) << 5)
                | (X29 as u32),
        );
        // stp x19, x20, [sp, #16]
        self.emit(
            0xA900_0000 | (2u32 << 15) | ((X20 as u32) << 10) | ((SP as u32) << 5) | (X19 as u32),
        );
        // stp x21, x22, [sp, #32]
        self.emit(
            0xA900_0000 | (4u32 << 15) | ((X22 as u32) << 10) | ((SP as u32) << 5) | (X21 as u32),
        );
        // stp x23, x24, [sp, #48]
        self.emit(
            0xA900_0000 | (6u32 << 15) | ((X24 as u32) << 10) | ((SP as u32) << 5) | (X23 as u32),
        );
        // stp x25, x26, [sp, #64]
        self.emit(
            0xA900_0000 | (8u32 << 15) | ((X26 as u32) << 10) | ((SP as u32) << 5) | (X25 as u32),
        );
        self.mov64(X19, X0);
        self.ldr64_imm(X20, X19, 0); // regs
        self.ldr64_imm(X21, X19, 8); // ram_base
        self.ldr32_imm(X22, X19, CTX_RAM_LIMIT);
        // Pin x1(ra), x2(sp), x10(a0), x11(a1) across chained blocks.
        self.ldr32_imm(X23, X20, 4);
        self.ldr32_imm(X24, X20, 8);
        self.ldr32_imm(X25, X20, 40);
        self.ldr32_imm(X26, X20, 44);
    }

    fn emit_epilogue(&mut self) {
        self.str32_imm(X23, X20, 4);
        self.str32_imm(X24, X20, 8);
        self.str32_imm(X25, X20, 40);
        self.str32_imm(X26, X20, 44);
        // ldp x25, x26, [sp, #64]
        self.emit(
            0xA940_0000 | (8u32 << 15) | ((X26 as u32) << 10) | ((SP as u32) << 5) | (X25 as u32),
        );
        // ldp x23, x24, [sp, #48]
        self.emit(
            0xA940_0000 | (6u32 << 15) | ((X24 as u32) << 10) | ((SP as u32) << 5) | (X23 as u32),
        );
        // ldp x21, x22, [sp, #32]
        self.emit(
            0xA940_0000 | (4u32 << 15) | ((X22 as u32) << 10) | ((SP as u32) << 5) | (X21 as u32),
        );
        // ldp x19, x20, [sp, #16]
        self.emit(
            0xA940_0000 | (2u32 << 15) | ((X20 as u32) << 10) | ((SP as u32) << 5) | (X19 as u32),
        );
        // ldp x29, x30, [sp], #80
        self.emit(
            0xA8C0_0000 | (10u32 << 15) | ((X30 as u32) << 10) | ((SP as u32) << 5) | (X29 as u32),
        );
        self.ret();
    }

    fn load_rv_reg(&mut self, dst: u8, rv: u8) {
        match rv {
            0 => self.mov32(dst, XZR),
            1 => self.mov32(dst, X23),
            2 => self.mov32(dst, X24),
            10 => self.mov32(dst, X25),
            11 => self.mov32(dst, X26),
            _ => self.ldr32_imm(dst, X20, (rv as u16) * 4),
        }
    }

    fn store_rv_reg(&mut self, rv: u8, src: u8) {
        match rv {
            0 => {}
            1 => self.mov32(X23, src),
            2 => self.mov32(X24, src),
            10 => self.mov32(X25, src),
            11 => self.mov32(X26, src),
            _ => self.str32_imm(src, X20, (rv as u16) * 4),
        }
    }

    fn add_ctx_u32(&mut self, off: u16, delta: u32) {
        if delta == 0 {
            return;
        }
        self.ldr32_imm(X9, X19, off);
        if delta < 4096 {
            self.add32_imm(X9, X9, delta as u16);
        } else {
            self.mov_u32(X10, delta);
            self.add32(X9, X9, X10);
        }
        self.str32_imm(X9, X19, off);
    }

    fn bail(&mut self, patch: BranchPatch, inst_idx: u32, rel_pc: u32) {
        self.bail_sites.push((patch, inst_idx, rel_pc));
    }

    fn emit_add_imm_32(&mut self, reg: u8, imm: u32) {
        if imm == 0 {
            return;
        }
        if imm < 4096 {
            self.add32_imm(reg, reg, imm as u16);
        } else {
            self.mov_u32(X10, imm);
            self.add32(reg, reg, X10);
        }
    }

    /// Emits guest VA (`X0`) -> host `ram_off` (`X0`, zero-extended in `X0`), bailing on miss/MMIO/strict-align/PMP.
    fn emit_translate_mem(&mut self, size: u8, is_store: bool, inst_idx: u32, rel_pc: u32) {
        if size > 1 {
            self.ldrb_imm(X1, X19, CTX_STRICT_ALIGN);
            let skip_align = self.emit_cbz32_placeholder(X1);
            self.mov_u32(X2, (size as u32) - 1);
            self.tst32(X0, X2);
            let align_ok = self.emit_bcc_placeholder(CC_EQ);
            let b_align = self.emit_b_placeholder();
            self.bail(b_align, inst_idx, rel_pc);
            let after_align = self.pos();
            self.patch_branch(&skip_align, after_align);
            self.patch_branch(&align_ok, after_align);
        }

        if size > 1 && is_store {
            // Bail on store page-straddling so SMC & dirty_bitmap cover both pages cleanly.
            self.ubfx32_low(X1, X0, 12);
            self.mov_u32(X2, 4096 - (size as u32));
            self.cmp32(X1, X2);
            let in_page = self.emit_bcc_placeholder(CC_LS);
            let b_cross = self.emit_b_placeholder();
            self.bail(b_cross, inst_idx, rel_pc);
            self.patch_branch(&in_page, self.pos());
        }
        let mmu_off = if is_store {
            CTX_MMU_STORE
        } else {
            CTX_MMU_LOAD
        };
        self.ldrb_imm(X1, X19, mmu_off);
        let mmu_branch = self.emit_cbnz32_placeholder(X1);

        // Bare path
        self.ldrb_imm(X1, X19, CTX_PMP_BARE);
        let b_pmp = self.emit_cbnz32_placeholder(X1);
        self.bail(b_pmp, inst_idx, rel_pc);
        self.mov_u32(X1, RAM_BASE);
        self.sub32(X0, X0, X1);
        self.mov_u64(X1, size as u64);
        self.add64(X1, X0, X1);
        self.cmp64(X1, X22);
        let bare_ok = self.emit_bcc_placeholder(CC_LS);
        let b_bare = self.emit_b_placeholder();
        self.bail(b_bare, inst_idx, rel_pc);
        let jmp_done = self.emit_b_placeholder();

        // MMU Sv32 fast-TLB path
        self.patch_branch(&mmu_branch, self.pos());
        if size > 1 && !is_store {
            // Never read/write past the translated 4 KiB page under Sv32; bail to interpreter on straddle.
            self.ubfx32_low(X1, X0, 12);
            self.mov_u32(X2, 4096 - (size as u32));
            self.cmp32(X1, X2);
            let in_page = self.emit_bcc_placeholder(CC_LS);
            let b_cross = self.emit_b_placeholder();
            self.bail(b_cross, inst_idx, rel_pc);
            self.patch_branch(&in_page, self.pos());
        }
        self.lsr32_imm(X3, X0, 12);
        self.mov32(X4, X3);
        let tlb_mask_bits = A64_JIT_TLB_SIZE.trailing_zeros() as u8;
        self.ubfx32_low(X3, X3, tlb_mask_bits);
        let tlb_off = if is_store {
            CTX_STORE_TLB
        } else {
            CTX_LOAD_TLB
        };
        self.ldr64_imm(X5, X19, tlb_off);
        self.lsl64_imm(X3, X3, 4);
        self.add64(X5, X5, X3);
        let prefix_off = if is_store {
            CTX_STORE_PREFIX
        } else {
            CTX_LOAD_PREFIX
        };
        self.ldr64_imm(X6, X19, prefix_off);
        self.orr64(X6, X6, X4);
        self.ldr64_imm(X7, X5, 0);
        self.cmp64(X6, X7);
        let tlb_hit = self.emit_bcc_placeholder(CC_EQ);
        // Miss: invoke in-JIT Sv32 TLB refill trampoline if present
        self.ldr64_imm(X9, X19, CTX_TLB_REFILL);
        let no_refill = self.emit_cbz64_placeholder(X9);
        self.bail(no_refill, inst_idx, rel_pc);
        self.emit(0xA9BF_7FE0); // stp x0, xzr, [sp, #-16]!
        self.mov32(X1, X0);
        self.ldr64_imm(X0, X19, CTX_TLB_HOST);
        self.mov_u32(X2, u32::from(is_store));
        self.emit(0xD63F_0000 | ((X9 as u32) << 5)); // blr x9
        self.emit(0xA8C1_7FE3); // ldp x3, xzr, [sp], #16
        let refill_fail = self.emit_tbnz64_placeholder(X0, 63);
        self.bail(refill_fail, inst_idx, rel_pc);
        self.mov32(X1, X0);
        self.mov32(X0, X3);
        let after_miss = self.emit_b_placeholder();

        self.patch_branch(&tlb_hit, self.pos());
        self.ldr32_imm(X1, X5, 8);
        self.patch_branch(&after_miss, self.pos());
        self.ubfx32_low(X0, X0, 12);
        self.add32(X0, X1, X0);

        let done_pos = self.pos();
        self.patch_branch(&bare_ok, done_pos);
        self.patch_branch(&jmp_done, done_pos);
    }

    fn emit_check_pc_align(&mut self, target_reg: u8, scratch: u8, inst_idx: u32, rel_pc: u32) {
        self.ldrb_imm(scratch, X19, CTX_ISA_FLAGS);
        let is_rvc = self.emit_tbnz32_placeholder(scratch, 0);
        self.mov_u32(scratch, 2);
        self.tst32(target_reg, scratch);
        let align_ok = self.emit_bcc_placeholder(CC_EQ);
        let b_align = self.emit_b_placeholder();
        self.bail(b_align, inst_idx, rel_pc);
        let ok_pos = self.pos();
        self.patch_branch(&is_rvc, ok_pos);
        self.patch_branch(&align_ok, ok_pos);
    }

    fn emit_inline_cov(&mut self, to_pc_reg: u8, from_rel_pc: u32) {
        self.ldr64_imm(X5, X19, CTX_COV_BITMAP);
        let skip = self.emit_cbz64_placeholder(X5);
        // Compute cur = (to_pc >> 1) ^ (from_pc >> 2) matching CoverageMap::record_edge.
        self.ldr32_imm(X6, X19, CTX_PC);
        self.emit_add_imm_32(X6, from_rel_pc);
        self.lsr32_imm(X7, to_pc_reg, 1);
        self.lsr32_imm(X6, X6, 2);
        self.eor32(X7, X7, X6);

        self.ldr64_imm(X8, X19, CTX_COV_PREV);
        self.ldr32_imm(X9, X8, 0);
        self.eor32(X10, X9, X7);
        self.ubfx32_low(X10, X10, COVERAGE_MAP_SIZE.trailing_zeros() as u8);

        self.lsr32_imm(X9, X7, 1);
        self.ubfx32_low(X9, X9, 16);
        self.str32_imm(X9, X8, 0);

        self.ldrb_reg(X11, X5, X10);
        let not_new = self.emit_cbnz32_placeholder(X11);
        self.ldr64_imm(X9, X19, CTX_COV_UNIQUE);
        self.ldr64_imm(X12, X9, 0);
        self.mov_u64(X6, 1);
        self.add64(X12, X12, X6);
        self.str64_imm(X12, X9, 0);
        self.patch_branch(&not_new, self.pos());

        self.mov_u32(X6, 255);
        self.cmp32(X11, X6);
        let sat_done = self.emit_bcc_placeholder(CC_EQ);
        self.add32_imm(X11, X11, 1);
        self.str8_reg(X11, X5, X10);
        self.patch_branch(&sat_done, self.pos());

        self.ldr64_imm(X9, X19, CTX_COV_TOTAL);
        self.ldr64_imm(X12, X9, 0);
        self.mov_u64(X6, 1);
        self.add64(X12, X12, X6);
        self.str64_imm(X12, X9, 0);

        self.patch_branch(&skip, self.pos());
    }
}

/// Compiles a decoded RV32 basic block into position-independent `AArch64` machine code.
/// Returns `(machine_code_bytes, loop_body_offset)` or `None` if any instruction in the block
/// requires interpreter/MMU fallback.
pub fn compile_block_aarch64(blk: &DecodedBlock) -> Option<(Vec<u8>, usize)> {
    let len = blk.len as usize;
    if len == 0 {
        return None;
    }

    for inst in &blk.insts[..len] {
        match inst.op {
            DecodedOp::Lui { .. }
            | DecodedOp::Auipc { .. }
            | DecodedOp::Addi { .. }
            | DecodedOp::Slti { .. }
            | DecodedOp::Sltiu { .. }
            | DecodedOp::Xori { .. }
            | DecodedOp::Ori { .. }
            | DecodedOp::Andi { .. }
            | DecodedOp::Slli { .. }
            | DecodedOp::Srli { .. }
            | DecodedOp::Srai { .. }
            | DecodedOp::Jal { .. }
            | DecodedOp::Jalr { .. }
            | DecodedOp::Branch { .. } => {}
            DecodedOp::Op { kind, .. } if kind <= 36 => {}
            DecodedOp::UnaryB {
                kind: 0 | 1 | 3 | 4 | 6,
                ..
            } => {}
            DecodedOp::ImmB { .. } => {}
            DecodedOp::Load {
                f3: 0 | 1 | 2 | 4 | 5,
                ..
            } => {}
            DecodedOp::Store { f3, .. } if f3 <= 2 => {}
            DecodedOp::Fence => {}
            _ => return None,
        }
    }

    let align_err_mask: u32 = if (blk.isa_flags & 1) != 0 { 0x1 } else { 0x3 };
    let mut cb = A64Buf::new();
    cb.emit_prologue();
    let loop_top = cb.pos();

    let mut to_dispatch_jmps: Vec<BranchPatch> = Vec::new();
    let mut rel_pc = 0u32;
    let mut ended_with_terminator = false;

    for (idx, inst) in blk.insts[..len].iter().enumerate() {
        let inst_idx = idx as u32;
        let inst_len = inst.len as u32;

        match inst.op {
            DecodedOp::Lui { rd, imm } => {
                if rd != 0 {
                    cb.mov_u32(X0, imm);
                    cb.store_rv_reg(rd, X0);
                }
            }
            DecodedOp::Auipc { rd, imm } => {
                if rd != 0 {
                    cb.ldr32_imm(X0, X19, CTX_PC);
                    cb.emit_add_imm_32(X0, rel_pc.wrapping_add(imm));
                    cb.store_rv_reg(rd, X0);
                }
            }
            DecodedOp::Addi { rd, rs1, imm } => {
                if rd != 0 {
                    cb.load_rv_reg(X0, rs1);
                    cb.emit_add_imm_32(X0, imm);
                    cb.store_rv_reg(rd, X0);
                }
            }
            DecodedOp::Slti { rd, rs1, imm } => {
                if rd != 0 {
                    cb.load_rv_reg(X0, rs1);
                    cb.mov_u32(X1, imm);
                    cb.cmp32(X0, X1);
                    cb.cset32(X0, CC_LT);
                    cb.store_rv_reg(rd, X0);
                }
            }
            DecodedOp::Sltiu { rd, rs1, imm } => {
                if rd != 0 {
                    cb.load_rv_reg(X0, rs1);
                    cb.mov_u32(X1, imm);
                    cb.cmp32(X0, X1);
                    cb.cset32(X0, CC_LO);
                    cb.store_rv_reg(rd, X0);
                }
            }
            DecodedOp::Xori { rd, rs1, imm } => {
                if rd != 0 {
                    cb.load_rv_reg(X0, rs1);
                    cb.mov_u32(X1, imm);
                    cb.eor32(X0, X0, X1);
                    cb.store_rv_reg(rd, X0);
                }
            }
            DecodedOp::Ori { rd, rs1, imm } => {
                if rd != 0 {
                    cb.load_rv_reg(X0, rs1);
                    cb.mov_u32(X1, imm);
                    cb.orr32(X0, X0, X1);
                    cb.store_rv_reg(rd, X0);
                }
            }
            DecodedOp::Andi { rd, rs1, imm } => {
                if rd != 0 {
                    cb.load_rv_reg(X0, rs1);
                    cb.mov_u32(X1, imm);
                    cb.and32(X0, X0, X1);
                    cb.store_rv_reg(rd, X0);
                }
            }
            DecodedOp::Slli { rd, rs1, shamt } => {
                if rd != 0 {
                    cb.load_rv_reg(X0, rs1);
                    cb.lsl32_imm(X0, X0, shamt & 31);
                    cb.store_rv_reg(rd, X0);
                }
            }
            DecodedOp::Srli { rd, rs1, shamt } => {
                if rd != 0 {
                    cb.load_rv_reg(X0, rs1);
                    cb.lsr32_imm(X0, X0, shamt & 31);
                    cb.store_rv_reg(rd, X0);
                }
            }
            DecodedOp::Srai { rd, rs1, shamt } => {
                if rd != 0 {
                    cb.load_rv_reg(X0, rs1);
                    cb.asr32_imm(X0, X0, shamt & 31);
                    cb.store_rv_reg(rd, X0);
                }
            }
            DecodedOp::Op { kind, rd, rs1, rs2 } => {
                if kind == 35 || kind == 36 {
                    cb.ldrb_imm(X2, X19, CTX_ENABLE_ZICOND);
                    let b_zic = cb.emit_cbz32_placeholder(X2);
                    cb.bail(b_zic, inst_idx, rel_pc);
                } else if kind >= 18 {
                    cb.ldrb_imm(X2, X19, CTX_ENABLE_B);
                    let b_b = cb.emit_cbz32_placeholder(X2);
                    cb.bail(b_b, inst_idx, rel_pc);
                }
                if rd != 0 {
                    cb.load_rv_reg(X0, rs1);
                    cb.load_rv_reg(X1, rs2);
                    match kind {
                        0 => cb.add32(X0, X0, X1),
                        1 => cb.sub32(X0, X0, X1),
                        2 => cb.lslv32(X0, X0, X1),
                        3 => {
                            cb.cmp32(X0, X1);
                            cb.cset32(X0, CC_LT);
                        }
                        4 => {
                            cb.cmp32(X0, X1);
                            cb.cset32(X0, CC_LO);
                        }
                        5 => cb.eor32(X0, X0, X1),
                        6 => cb.lsrv32(X0, X0, X1),
                        7 => cb.asrv32(X0, X0, X1),
                        8 => cb.orr32(X0, X0, X1),
                        9 => cb.and32(X0, X0, X1),
                        10 => cb.mul32(X0, X0, X1),
                        11 => {
                            cb.smull(X0, X0, X1);
                            cb.lsr64_imm(X0, X0, 32);
                        }
                        12 => {
                            cb.smull(X2, X0, X1);
                            let do_fix = cb.emit_tbnz32_placeholder(X1, 31);
                            let skip_fix = cb.emit_b_placeholder();
                            cb.patch_branch(&do_fix, cb.pos());
                            cb.emit(0x9340_7C00 | ((X0 as u32) << 5) | (X3 as u32));
                            cb.lsl64_imm(X3, X3, 32);
                            cb.add64(X2, X2, X3);
                            cb.patch_branch(&skip_fix, cb.pos());
                            cb.lsr64_imm(X0, X2, 32);
                        }
                        13 => {
                            cb.umull(X0, X0, X1);
                            cb.lsr64_imm(X0, X0, 32);
                        }
                        14 | 16 => {
                            // Signed RV32 div/rem (`w0 / w1` or `w0 % w1`) handling `/0` and `i32::MIN / -1`
                            let is_rem = kind == 16;
                            let dz = cb.emit_cbz32_placeholder(X1);
                            cb.mov_u32(X2, 0x8000_0000);
                            cb.cmp32(X0, X2);
                            let nmin = cb.emit_bcc_placeholder(CC_NE);
                            cb.mov_u32(X2, u32::MAX);
                            cb.cmp32(X1, X2);
                            let nov = cb.emit_bcc_placeholder(CC_NE);
                            if is_rem {
                                cb.mov_u32(X0, 0);
                            }
                            let ov_done = cb.emit_b_placeholder();

                            let norm = cb.pos();
                            cb.patch_branch(&nmin, norm);
                            cb.patch_branch(&nov, norm);
                            if is_rem {
                                cb.emit(
                                    0x1AC0_0C00
                                        | ((X1 as u32) << 16)
                                        | ((X0 as u32) << 5)
                                        | (X2 as u32),
                                ); // sdiv w2, w0, w1
                                cb.emit(
                                    0x1B00_8000
                                        | ((X1 as u32) << 16)
                                        | ((X0 as u32) << 10)
                                        | ((X2 as u32) << 5)
                                        | (X0 as u32),
                                ); // msub w0, w2, w1, w0
                            } else {
                                cb.emit(
                                    0x1AC0_0C00
                                        | ((X1 as u32) << 16)
                                        | ((X0 as u32) << 5)
                                        | (X0 as u32),
                                ); // sdiv w0, w0, w1
                            }
                            let norm_done = cb.emit_b_placeholder();

                            cb.patch_branch(&dz, cb.pos());
                            if !is_rem {
                                cb.mov_u32(X0, u32::MAX);
                            }
                            let end_p = cb.pos();
                            cb.patch_branch(&ov_done, end_p);
                            cb.patch_branch(&norm_done, end_p);
                        }
                        15 | 17 => {
                            let is_rem = kind == 17;
                            let dz = cb.emit_cbz32_placeholder(X1);
                            if is_rem {
                                cb.emit(
                                    0x1AC0_0800
                                        | ((X1 as u32) << 16)
                                        | ((X0 as u32) << 5)
                                        | (X2 as u32),
                                ); // udiv w2, w0, w1
                                cb.emit(
                                    0x1B00_8000
                                        | ((X1 as u32) << 16)
                                        | ((X0 as u32) << 10)
                                        | ((X2 as u32) << 5)
                                        | (X0 as u32),
                                ); // msub w0, w2, w1, w0
                            } else {
                                cb.emit(
                                    0x1AC0_0800
                                        | ((X1 as u32) << 16)
                                        | ((X0 as u32) << 5)
                                        | (X0 as u32),
                                ); // udiv w0, w0, w1
                            }
                            let ok_d = cb.emit_b_placeholder();
                            cb.patch_branch(&dz, cb.pos());
                            if !is_rem {
                                cb.mov_u32(X0, u32::MAX);
                            }
                            cb.patch_branch(&ok_d, cb.pos());
                        }
                        18..=20 => {
                            // add w0, w1, w0, lsl #(kind - 17)
                            let sh = (kind - 17) as u32;
                            cb.emit(
                                0x0B00_0000
                                    | (sh << 10)
                                    | ((X0 as u32) << 16)
                                    | ((X1 as u32) << 5)
                                    | (X0 as u32),
                            );
                        }
                        21 => {
                            // bic w0, w0, w1
                            cb.emit(
                                0x0A20_0000
                                    | ((X1 as u32) << 16)
                                    | ((X0 as u32) << 5)
                                    | (X0 as u32),
                            );
                        }
                        22 => {
                            // orn w0, w0, w1
                            cb.emit(
                                0x2A20_0000
                                    | ((X1 as u32) << 16)
                                    | ((X0 as u32) << 5)
                                    | (X0 as u32),
                            );
                        }
                        23 => {
                            // eon w0, w0, w1
                            cb.emit(
                                0x4A20_0000
                                    | ((X1 as u32) << 16)
                                    | ((X0 as u32) << 5)
                                    | (X0 as u32),
                            );
                        }
                        24 => {
                            cb.cmp32(X0, X1);
                            cb.emit(
                                0x1A80_0000
                                    | ((X1 as u32) << 16)
                                    | ((CC_LT as u32) << 12)
                                    | ((X0 as u32) << 5)
                                    | (X0 as u32),
                            );
                        }
                        25 => {
                            cb.cmp32(X0, X1);
                            cb.emit(
                                0x1A80_0000
                                    | ((X1 as u32) << 16)
                                    | ((CC_LO as u32) << 12)
                                    | ((X0 as u32) << 5)
                                    | (X0 as u32),
                            );
                        }
                        26 => {
                            cb.cmp32(X0, X1);
                            cb.emit(
                                0x1A80_0000
                                    | ((X1 as u32) << 16)
                                    | ((CC_GT as u32) << 12)
                                    | ((X0 as u32) << 5)
                                    | (X0 as u32),
                            );
                        }
                        27 => {
                            cb.cmp32(X0, X1);
                            cb.emit(
                                0x1A80_0000
                                    | ((X1 as u32) << 16)
                                    | ((CC_HI as u32) << 12)
                                    | ((X0 as u32) << 5)
                                    | (X0 as u32),
                            );
                        }
                        28 => {
                            // sub w1, wzr, w1; rorv w0, w0, w1
                            cb.emit(
                                0x4B00_0000
                                    | ((X1 as u32) << 16)
                                    | ((XZR as u32) << 5)
                                    | (X1 as u32),
                            );
                            cb.emit(
                                0x1AC0_2C00
                                    | ((X1 as u32) << 16)
                                    | ((X0 as u32) << 5)
                                    | (X0 as u32),
                            );
                        }
                        29 => {
                            cb.emit(
                                0x1AC0_2C00
                                    | ((X1 as u32) << 16)
                                    | ((X0 as u32) << 5)
                                    | (X0 as u32),
                            );
                        }
                        30..=33 => {
                            cb.ubfx32_low(X1, X1, 5);
                            cb.mov_u32(X2, 1);
                            cb.lslv32(X2, X2, X1);
                            match kind {
                                30 => cb.emit(
                                    0x0A20_0000
                                        | ((X2 as u32) << 16)
                                        | ((X0 as u32) << 5)
                                        | (X0 as u32),
                                ),
                                31 => {
                                    cb.tst32(X0, X2);
                                    cb.cset32(X0, CC_NE);
                                }
                                32 => cb.eor32(X0, X0, X2),
                                33 => cb.orr32(X0, X0, X2),
                                _ => unreachable!(),
                            }
                        }
                        34 => {
                            cb.ubfx32_low(X0, X0, 16);
                        }
                        35 => {
                            // cmp w1, wzr; csel w0, wzr, w0, eq
                            cb.cmp32(X1, XZR);
                            cb.emit(
                                0x1A80_0000
                                    | ((X0 as u32) << 16)
                                    | ((CC_EQ as u32) << 12)
                                    | ((XZR as u32) << 5)
                                    | (X0 as u32),
                            );
                        }
                        36 => {
                            // cmp w1, wzr; csel w0, wzr, w0, ne
                            cb.cmp32(X1, XZR);
                            cb.emit(
                                0x1A80_0000
                                    | ((X0 as u32) << 16)
                                    | ((CC_NE as u32) << 12)
                                    | ((XZR as u32) << 5)
                                    | (X0 as u32),
                            );
                        }
                        _ => return None,
                    }
                    cb.store_rv_reg(rd, X0);
                }
            }
            DecodedOp::UnaryB { kind, rd, rs1 } => {
                cb.ldrb_imm(X2, X19, CTX_ENABLE_B);
                let b_b = cb.emit_cbz32_placeholder(X2);
                cb.bail(b_b, inst_idx, rel_pc);
                if rd != 0 {
                    cb.load_rv_reg(X0, rs1);
                    match kind {
                        0 => cb.emit(0x5AC0_1000 | ((X0 as u32) << 5) | (X0 as u32)),
                        1 => {
                            cb.emit(0x5AC0_0000 | ((X0 as u32) << 5) | (X0 as u32));
                            cb.emit(0x5AC0_1000 | ((X0 as u32) << 5) | (X0 as u32));
                        }
                        3 => cb.emit(0x1300_1C00 | ((X0 as u32) << 5) | (X0 as u32)),
                        4 => cb.emit(0x1300_3C00 | ((X0 as u32) << 5) | (X0 as u32)),
                        6 => cb.emit(0x5AC0_0800 | ((X0 as u32) << 5) | (X0 as u32)),
                        _ => return None,
                    }
                    cb.store_rv_reg(rd, X0);
                }
            }
            DecodedOp::ImmB {
                kind,
                rd,
                rs1,
                shamt,
            } => {
                cb.ldrb_imm(X2, X19, CTX_ENABLE_B);
                let b_b = cb.emit_cbz32_placeholder(X2);
                cb.bail(b_b, inst_idx, rel_pc);
                if rd != 0 {
                    let s = shamt & 31;
                    cb.load_rv_reg(X0, rs1);
                    match kind {
                        0 => {
                            if s != 0 {
                                cb.emit(
                                    0x1380_0000
                                        | ((X0 as u32) << 16)
                                        | ((s as u32) << 10)
                                        | ((X0 as u32) << 5)
                                        | (X0 as u32),
                                );
                            }
                        }
                        1 => {
                            cb.mov_u32(X1, 1u32 << s);
                            cb.emit(
                                0x0A20_0000
                                    | ((X1 as u32) << 16)
                                    | ((X0 as u32) << 5)
                                    | (X0 as u32),
                            );
                        }
                        2 => {
                            cb.mov_u32(X1, 1u32 << s);
                            cb.tst32(X0, X1);
                            cb.cset32(X0, CC_NE);
                        }
                        3 => {
                            cb.mov_u32(X1, 1u32 << s);
                            cb.eor32(X0, X0, X1);
                        }
                        4 => {
                            cb.mov_u32(X1, 1u32 << s);
                            cb.orr32(X0, X0, X1);
                        }
                        _ => return None,
                    }
                    cb.store_rv_reg(rd, X0);
                }
            }
            DecodedOp::Load {
                f3,
                rd,
                rs1,
                offset,
            } => {
                let size = match f3 {
                    0 | 4 => 1u8,
                    1 | 5 => 2u8,
                    2 => 4u8,
                    _ => return None,
                };
                cb.load_rv_reg(X0, rs1);
                cb.emit_add_imm_32(X0, offset);
                cb.emit_translate_mem(size, false, inst_idx, rel_pc);
                if rd != 0 {
                    match f3 {
                        0 => cb.ldr8s_reg(X1, X21, X0),
                        1 => cb.ldr16s_reg(X1, X21, X0),
                        2 => cb.ldr32_reg(X1, X21, X0),
                        4 => cb.ldrb_reg(X1, X21, X0),
                        5 => cb.ldr16u_reg(X1, X21, X0),
                        _ => unreachable!(),
                    }
                    cb.store_rv_reg(rd, X1);
                }
            }
            DecodedOp::Store {
                f3,
                rs1,
                rs2,
                offset,
            } => {
                let size = match f3 {
                    0 => 1u8,
                    1 => 2u8,
                    2 => 4u8,
                    _ => return None,
                };
                cb.ldrb_imm(X1, X19, CTX_SLOW_STORE);
                let b_slow = cb.emit_cbnz32_placeholder(X1);
                cb.bail(b_slow, inst_idx, rel_pc);

                cb.load_rv_reg(X0, rs1);
                cb.emit_add_imm_32(X0, offset);
                cb.emit_translate_mem(size, true, inst_idx, rel_pc);

                cb.lsr32_imm(X1, X0, 15);
                cb.ldr64_imm(X2, X19, CTX_CODE_BITMAP);
                cb.ldr64_reg_lsl3(X3, X2, X1);
                cb.lsr32_imm(X4, X0, 12);
                cb.ubfx32_low(X4, X4, 6);
                cb.mov_u64(X5, 1);
                cb.emit(0x9AC0_2000 | ((X4 as u32) << 16) | ((X5 as u32) << 5) | (X5 as u32));
                cb.emit(0xEA00_001F | ((X5 as u32) << 16) | ((X3 as u32) << 5));
                let smc_ok = cb.emit_bcc_placeholder(CC_EQ);
                let b_smc = cb.emit_b_placeholder();
                cb.bail(b_smc, inst_idx, rel_pc);
                cb.patch_branch(&smc_ok, cb.pos());

                cb.load_rv_reg(X1, rs2);
                match f3 {
                    0 => cb.str8_reg(X1, X21, X0),
                    1 => cb.str16_reg(X1, X21, X0),
                    2 => cb.str32_reg(X1, X21, X0),
                    _ => unreachable!(),
                }

                cb.ldrb_imm(X6, X19, CTX_DIRTY_TRACKING);
                let skip_dirty = cb.emit_cbz32_placeholder(X6);
                cb.lsr32_imm(X1, X0, 18);
                cb.ldr64_imm(X2, X19, CTX_DIRTY_BITMAP);
                cb.ldr64_reg_lsl3(X3, X2, X1);
                cb.lsr32_imm(X4, X0, 12);
                cb.ubfx32_low(X4, X4, 6);
                cb.mov_u64(X5, 1);
                cb.emit(0x9AC0_2000 | ((X4 as u32) << 16) | ((X5 as u32) << 5) | (X5 as u32));
                cb.orr64(X3, X3, X5);
                cb.str64_reg_lsl3(X3, X2, X1);
                cb.patch_branch(&skip_dirty, cb.pos());
            }
            DecodedOp::Branch {
                f3,
                rs1,
                rs2,
                offset,
            } => {
                ended_with_terminator = true;
                let cc = match f3 {
                    0x0 => CC_EQ,
                    0x1 => CC_NE,
                    0x4 => CC_LT,
                    0x5 => CC_GE,
                    0x6 => CC_LO,
                    0x7 => CC_HS,
                    _ => return None,
                };
                cb.load_rv_reg(X0, rs1);
                cb.load_rv_reg(X1, rs2);
                cb.cmp32(X0, X1);
                let j_taken = cb.emit_bcc_placeholder(cc);

                let not_taken_delta = rel_pc.wrapping_add(inst_len);
                cb.ldr32_imm(X0, X19, CTX_PC);
                cb.emit_add_imm_32(X0, not_taken_delta);
                cb.emit_inline_cov(X0, rel_pc);
                cb.str32_imm(X0, X19, CTX_PC);
                cb.add_ctx_u32(CTX_EXECUTED, inst_idx + 1);
                to_dispatch_jmps.push(cb.emit_b_placeholder());

                cb.patch_branch(&j_taken, cb.pos());
                let taken_delta = rel_pc.wrapping_add(offset);
                cb.ldr32_imm(X0, X19, CTX_PC);
                cb.emit_add_imm_32(X0, taken_delta);
                cb.emit_check_pc_align(X0, X2, inst_idx, rel_pc);
                cb.emit_inline_cov(X0, rel_pc);
                if taken_delta != 0 {
                    cb.str32_imm(X0, X19, CTX_PC);
                }
                cb.add_ctx_u32(CTX_EXECUTED, inst_idx + 1);
                break;
            }
            DecodedOp::Fence => {}
            DecodedOp::Jal { rd, offset } => {
                ended_with_terminator = true;
                let target_delta = rel_pc.wrapping_add(offset);
                cb.ldr32_imm(X0, X19, CTX_PC);
                cb.emit_add_imm_32(X0, target_delta);
                cb.emit_check_pc_align(X0, X2, inst_idx, rel_pc);
                if rd != 0 {
                    cb.ldr32_imm(X1, X19, CTX_PC);
                    cb.emit_add_imm_32(X1, rel_pc.wrapping_add(inst_len));
                    cb.store_rv_reg(rd, X1);
                }
                cb.emit_inline_cov(X0, rel_pc);
                if target_delta != 0 {
                    cb.str32_imm(X0, X19, CTX_PC);
                }
                cb.add_ctx_u32(CTX_EXECUTED, inst_idx + 1);
                break;
            }
            DecodedOp::Jalr { rd, rs1, offset } => {
                ended_with_terminator = true;
                cb.load_rv_reg(X0, rs1);
                cb.emit_add_imm_32(X0, offset);
                cb.mov_u32(X2, !1u32);
                cb.and32(X0, X0, X2);
                cb.emit_check_pc_align(X0, X2, inst_idx, rel_pc);

                if rd != 0 {
                    cb.ldr32_imm(X1, X19, CTX_PC);
                    cb.emit_add_imm_32(X1, rel_pc.wrapping_add(inst_len));
                    cb.store_rv_reg(rd, X1);
                }
                cb.emit_inline_cov(X0, rel_pc);
                cb.str32_imm(X0, X19, CTX_PC);
                cb.add_ctx_u32(CTX_EXECUTED, inst_idx + 1);
                break;
            }
            _ => return None,
        }
        rel_pc = rel_pc.wrapping_add(inst_len);
    }

    if !ended_with_terminator {
        cb.add_ctx_u32(CTX_PC, rel_pc);
        cb.add_ctx_u32(CTX_EXECUTED, len as u32);
    }

    // Shared intra-page + cross-page tail-chaining dispatcher
    let dispatch_pos = cb.pos();
    for p in &to_dispatch_jmps {
        cb.patch_branch(p, dispatch_pos);
    }

    let mut exit_ok_sites = Vec::with_capacity(12);
    cb.ldr32_imm(X0, X19, CTX_EXECUTED);
    cb.ldr32_imm(X1, X19, CTX_BUDGET);
    cb.cmp32(X0, X1);
    exit_ok_sites.push(cb.emit_bcc_placeholder(CC_HS));

    cb.ldr32_imm(X2, X19, CTX_PC);
    cb.mov_u32(X3, align_err_mask);
    cb.tst32(X2, X3);
    exit_ok_sites.push(cb.emit_bcc_placeholder(CC_NE));

    // Check same-page VA first: new_page_va = w2 & ~0xFFF (`w0`)
    cb.lsr32_imm(X0, X2, 12);
    cb.lsl32_imm(X0, X0, 12);
    cb.ldr32_imm(X3, X19, CTX_PAGE_VA);
    cb.cmp32(X0, X3);
    let same_page_check = cb.emit_bcc_placeholder(CC_EQ);

    // Cross-page VA translation resolution (Bare RAM or Sv32 Fetch TLB, PMP off)
    cb.ldrb_imm(X3, X19, CTX_PMP_BARE);
    exit_ok_sites.push(cb.emit_cbnz32_placeholder(X3));
    cb.ldrb_imm(X3, X19, CTX_MMU_FETCH);
    let bare_cross = cb.emit_cbz32_placeholder(X3);

    // Sv32 cross-page fetch TLB lookup
    cb.lsr32_imm(X4, X2, 12);
    cb.ubfx32_low(X5, X4, A64_JIT_TLB_SIZE.trailing_zeros() as u8);
    cb.lsl64_imm(X5, X5, 4);
    cb.ldr64_imm(X6, X19, CTX_FETCH_TLB);
    cb.add64(X6, X6, X5);
    cb.ldr64_imm(X7, X19, CTX_FETCH_PREFIX);
    cb.orr64(X7, X7, X4);
    cb.ldr64_imm(X8, X6, 0);
    cb.cmp64(X7, X8);
    let f_hit = cb.emit_bcc_placeholder(CC_EQ);
    cb.ldr64_imm(X9, X19, CTX_TLB_REFILL);
    exit_ok_sites.push(cb.emit_cbz64_placeholder(X9));
    cb.emit(0xA9BF_0BE0); // stp x0, x2, [sp, #-16]!
    cb.mov32(X1, X2);
    cb.ldr64_imm(X0, X19, CTX_TLB_HOST);
    cb.mov_u32(X2, 2);
    cb.emit(0xD63F_0000 | ((X9 as u32) << 5)); // blr x9
    cb.emit(0xA8C1_0BE3); // ldp x3, x2, [sp], #16
    exit_ok_sites.push(cb.emit_tbnz64_placeholder(X0, 63));
    cb.mov32(X4, X0);
    cb.mov32(X0, X3);
    let f_after = cb.emit_b_placeholder();
    cb.patch_branch(&f_hit, cb.pos());
    cb.ldr32_imm(X4, X6, 8);
    cb.patch_branch(&f_after, cb.pos());
    cb.str32_imm(X0, X19, CTX_PAGE_VA);
    cb.mov_u32(X5, RAM_BASE);
    cb.add32(X5, X4, X5);
    cb.str32_imm(X5, X19, CTX_PAGE_PA);
    let sv32_done_cross = cb.emit_b_placeholder();

    // Bare cross-page check
    cb.patch_branch(&bare_cross, cb.pos());
    cb.mov_u32(X5, RAM_BASE);
    cb.sub32(X4, X0, X5);
    cb.cmp64(X4, X22);
    exit_ok_sites.push(cb.emit_bcc_placeholder(CC_HS));
    cb.mov_u64(X5, 4096);
    cb.add64(X5, X4, X5);
    cb.cmp64(X5, X22);
    exit_ok_sites.push(cb.emit_bcc_placeholder(CC_HI));
    cb.str32_imm(X0, X19, CTX_PAGE_VA);
    cb.str32_imm(X0, X19, CTX_PAGE_PA);

    cb.patch_branch(&sv32_done_cross, cb.pos());
    cb.lsr32_imm(X4, X4, 12);
    cb.ldr64_imm(X5, X19, CTX_PAGE_GEN_BASE);
    cb.lsl64_imm(X4, X4, 2);
    cb.add64(X5, X5, X4);
    cb.str64_imm(X5, X19, CTX_PAGE_GEN_PTR);
    cb.ldr32_imm(X0, X5, 0);
    cb.str32_imm(X0, X19, CTX_EXPECTED_PAGE_GEN);
    let after_cross_update = cb.emit_b_placeholder();

    // Same-page verification (`page_gen` unchanged)
    cb.patch_branch(&same_page_check, cb.pos());
    cb.ldr64_imm(X5, X19, CTX_PAGE_GEN_PTR);
    cb.ldr32_imm(X0, X5, 0);
    cb.ldr32_imm(X1, X19, CTX_EXPECTED_PAGE_GEN);
    cb.cmp32(X0, X1);
    exit_ok_sites.push(cb.emit_bcc_placeholder(CC_NE));

    cb.patch_branch(&after_cross_update, cb.pos());
    // Compute next_pa = CTX_PAGE_PA | (next_va & 0xFFF), slot_off = ((next_pa >> 1) & BLOCK_CACHE_MASK) << 5
    cb.ubfx32_low(X4, X2, 12);
    cb.ldr32_imm(X5, X19, CTX_PAGE_PA);
    cb.orr32(X4, X4, X5);
    cb.lsr32_imm(X5, X4, 1);
    cb.mov_u32(X6, BLOCK_CACHE_MASK as u32);
    cb.and32(X5, X5, X6);
    cb.lsl64_imm(X5, X5, 5);
    cb.ldr64_imm(X6, X19, CTX_ENTRIES);
    cb.add64(X6, X6, X5);

    cb.ldr32_imm(X7, X6, 0);
    cb.cmp32(X7, X4);
    exit_ok_sites.push(cb.emit_bcc_placeholder(CC_NE));
    cb.ldr32_imm(X7, X6, 4);
    cb.ldr32_imm(X8, X19, CTX_EXPECTED_PAGE_GEN);
    cb.cmp32(X7, X8);
    exit_ok_sites.push(cb.emit_bcc_placeholder(CC_NE));
    cb.ldr32_imm(X7, X6, 8);
    cb.ldr32_imm(X8, X19, CTX_EXPECTED_EPOCH);
    cb.cmp32(X7, X8);
    exit_ok_sites.push(cb.emit_bcc_placeholder(CC_NE));
    cb.ldrb_imm(X7, X6, 12);
    cb.ldrb_imm(X8, X19, CTX_ISA_FLAGS);
    cb.cmp32(X7, X8);
    exit_ok_sites.push(cb.emit_bcc_placeholder(CC_NE));

    cb.ldrb_imm(X7, X6, 13);
    cb.ldr32_imm(X8, X19, CTX_EXECUTED);
    cb.add32(X7, X7, X8);
    cb.ldr32_imm(X8, X19, CTX_BUDGET);
    cb.cmp32(X7, X8);
    exit_ok_sites.push(cb.emit_bcc_placeholder(CC_HI));

    cb.ldr64_imm(X9, X6, 16);
    exit_ok_sites.push(cb.emit_cbz64_placeholder(X9));
    cb.br(X9);

    let exit_ok_pos = cb.pos();
    for p in &exit_ok_sites {
        cb.patch_branch(p, exit_ok_pos);
    }
    cb.mov_u32(X0, u32::MAX);
    let to_epi = cb.emit_b_placeholder();

    let mut bail_epilogues = Vec::with_capacity(cb.bail_sites.len());
    let sites = std::mem::take(&mut cb.bail_sites);
    for (patch, b_idx, b_rel_pc) in sites {
        let handler_pos = cb.pos();
        cb.patch_branch(&patch, handler_pos);
        cb.add_ctx_u32(CTX_PC, b_rel_pc);
        cb.add_ctx_u32(CTX_EXECUTED, b_idx);
        cb.mov_u32(X0, b_idx);
        bail_epilogues.push(cb.emit_b_placeholder());
    }

    let epi_pos = cb.pos();
    cb.patch_branch(&to_epi, epi_pos);
    for p in &bail_epilogues {
        cb.patch_branch(p, epi_pos);
    }
    cb.emit_epilogue();

    Some((cb.code, loop_top))
}
