//! Basic-block decode cache (`DecodedBlock`) for high-throughput interpreter execution.

use crate::bus::{CachedInst, RAM_BASE};
use crate::cpu::DecodedOp;
use crate::rvc;

pub const BLOCK_MAX_LEN: usize = 16;
pub const BLOCK_CACHE_SIZE: usize = 4096;
pub const BLOCK_CACHE_MASK: usize = BLOCK_CACHE_SIZE - 1;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum BlockOpKind {
    Continue,
    Store,
    Terminator,
    StopBefore,
}

/// Returns how `op` participates in a straight-line basic block.
#[inline(always)]
pub fn op_block_kind(op: DecodedOp) -> BlockOpKind {
    match op {
        DecodedOp::Lui { .. }
        | DecodedOp::Auipc { .. }
        | DecodedOp::Load { .. }
        | DecodedOp::Addi { .. }
        | DecodedOp::Slti { .. }
        | DecodedOp::Sltiu { .. }
        | DecodedOp::Xori { .. }
        | DecodedOp::Ori { .. }
        | DecodedOp::Andi { .. }
        | DecodedOp::Slli { .. }
        | DecodedOp::Srli { .. }
        | DecodedOp::Srai { .. }
        | DecodedOp::Op { .. }
        | DecodedOp::UnaryB { .. }
        | DecodedOp::ImmB { .. }
        | DecodedOp::Fence
        | DecodedOp::LoadFp { .. }
        | DecodedOp::Fp => BlockOpKind::Continue,
        DecodedOp::Store { .. } | DecodedOp::StoreFp { .. } => BlockOpKind::Store,
        DecodedOp::Jal { .. } | DecodedOp::Jalr { .. } | DecodedOp::Branch { .. } => {
            BlockOpKind::Terminator
        }
        DecodedOp::FenceI
        | DecodedOp::SfenceVma { .. }
        | DecodedOp::Amo { .. }
        | DecodedOp::Ecall
        | DecodedOp::Ebreak
        | DecodedOp::Sret
        | DecodedOp::Mret
        | DecodedOp::Wfi
        | DecodedOp::Csr { .. }
        | DecodedOp::Custom
        | DecodedOp::Illegal => BlockOpKind::StopBefore,
    }
}

/// Pre-decoded basic block strictly within a single 4 KiB physical RAM page (up to 16 ops).
#[derive(Clone, Copy)]
pub struct DecodedBlock {
    pub tag_pa: u32,
    pub page_gen: u32,
    pub epoch: u32,
    pub isa_flags: u8,
    pub len: u8,
    pub has_store: bool,
    pub byte_len: u16,
    pub insts: [CachedInst; BLOCK_MAX_LEN],
}

impl DecodedBlock {
    /// Returns an empty sentinel block used to initialize `Bus::block_cache`.
    pub const fn empty() -> Self {
        Self {
            tag_pa: u32::MAX,
            page_gen: 0,
            epoch: 0,
            isa_flags: 0,
            len: 0,
            has_store: false,
            byte_len: 0,
            insts: [CachedInst {
                ir: 0,
                len: 4,
                op: DecodedOp::Illegal,
            }; BLOCK_MAX_LEN],
        }
    }
}

/// Builds a `DecodedBlock` starting at RAM physical address `start_pa` within one 4 KiB page.
#[allow(clippy::too_many_arguments)]
pub fn build_block<F>(
    ram: &[u8],
    start_pa: u32,
    page_gen: u32,
    epoch: u32,
    isa_flags: u8,
    enable_c: bool,
    enable_f: bool,
    enable_d: bool,
    decode_fn: F,
) -> DecodedBlock
where
    F: Fn(u32) -> DecodedOp,
{
    let mut blk = DecodedBlock::empty();
    let Some(start_off) = start_pa.checked_sub(RAM_BASE).map(|v| v as usize) else {
        return blk;
    };
    if start_off >= ram.len() {
        return blk;
    }

    let page_end = (((start_off >> 12) + 1) << 12).min(ram.len());
    let mut off = start_off;
    let mut len = 0usize;
    let mut byte_len = 0u16;
    let mut has_store = false;

    while len < BLOCK_MAX_LEN {
        let (ir, inst_len, op) = if !enable_c {
            if off + 4 > page_end {
                break;
            }
            let ir = u32::from_le_bytes([ram[off], ram[off + 1], ram[off + 2], ram[off + 3]]);
            (ir, 4u8, decode_fn(ir))
        } else {
            if off + 2 > page_end {
                break;
            }
            let lo = u16::from_le_bytes([ram[off], ram[off + 1]]);
            if (lo & 0x3) != 0x3 {
                let op = rvc::expand_fd(lo, enable_f, enable_d)
                    .map(&decode_fn)
                    .unwrap_or(DecodedOp::Illegal);
                (lo as u32, 2u8, op)
            } else {
                if off + 4 > page_end {
                    break;
                }
                let hi = u16::from_le_bytes([ram[off + 2], ram[off + 3]]);
                let ir = (lo as u32) | ((hi as u32) << 16);
                (ir, 4u8, decode_fn(ir))
            }
        };

        match op_block_kind(op) {
            BlockOpKind::StopBefore => break,
            BlockOpKind::Continue => {
                blk.insts[len] = CachedInst {
                    ir,
                    len: inst_len,
                    op,
                };
                len += 1;
                off += inst_len as usize;
                byte_len += inst_len as u16;
            }
            BlockOpKind::Store => {
                has_store = true;
                blk.insts[len] = CachedInst {
                    ir,
                    len: inst_len,
                    op,
                };
                len += 1;
                off += inst_len as usize;
                byte_len += inst_len as u16;
            }
            BlockOpKind::Terminator => {
                blk.insts[len] = CachedInst {
                    ir,
                    len: inst_len,
                    op,
                };
                len += 1;
                byte_len += inst_len as u16;
                break;
            }
        }
    }

    if len > 0 {
        blk.tag_pa = start_pa;
        blk.page_gen = page_gen;
        blk.epoch = epoch;
        blk.isa_flags = isa_flags;
        blk.len = len as u8;
        blk.has_store = has_store;
        blk.byte_len = byte_len;
    }
    blk
}

