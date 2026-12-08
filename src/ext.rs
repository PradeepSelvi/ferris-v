//! Pluggable custom ISA extension API, custom CSR hooks, and zero-overhead edge coverage map.

use crate::bus::Bus;
use crate::decode;
use crate::trap::Trap;

pub const OPCODE_CUSTOM0: u32 = 0x0B;
pub const OPCODE_CUSTOM1: u32 = 0x2B;
pub const OPCODE_CUSTOM2: u32 = 0x5B;
pub const OPCODE_CUSTOM3: u32 = 0x7B;

pub const COVERAGE_MAP_SIZE: usize = 65536;

/// Borrowed view of a hart's architectural registers passed to `IsaExtension::execute`.
pub struct HartStateView<'a> {
    pub regs: &'a mut [u32; 32],
    pub pc: u32,
    pub priv_mode: u8,
    pub instret: u64,
}

impl<'a> HartStateView<'a> {
    #[inline(always)]
    pub fn reg(&self, idx: u32) -> u32 {
        self.regs[(idx & 0x1F) as usize]
    }

    #[inline(always)]
    pub fn set_reg(&mut self, idx: u32, val: u32) {
        let idx = idx & 0x1F;
        if idx != 0 {
            self.regs[idx as usize] = val;
        }
    }
}

/// Trait allowing library users to prototype custom RISC-V instructions (`custom-0..3`)
/// and non-standard CSRs without modifying core emulator decode/execute logic.
pub trait IsaExtension: Send {
    /// Human-readable extension name (e.g., `"xcustom-demo"`).
    fn name(&self) -> &'static str;

    /// Executes custom instruction `ir` (`inst_len` is 2 or 4).
    /// Return `Ok(None)` to advance `pc + inst_len`, `Ok(Some(next_pc))` to jump,
    /// or `Err(Trap)` (e.g., `Trap::IllegalInstruction(ir)`) to trap.
    fn execute(
        &mut self,
        ir: u32,
        inst_len: u32,
        hart: &mut HartStateView<'_>,
        bus: &mut Bus,
    ) -> Result<Option<u32>, Trap>;

    /// Optional custom CSR read handler for unimplemented standard CSR addresses.
    fn read_csr(&self, _csr_id: u32) -> Option<u32> {
        None
    }

    /// Optional custom CSR write handler. Returns `Some(Ok(()))` if handled,
    /// `Some(Err(()))` if read-only/invalid, or `None` if unknown.
    fn write_csr(&mut self, _csr_id: u32, _val: u32) -> Option<Result<(), ()>> {
        None
    }
}

/// 64 KiB AFL-style edge-coverage bitmap (`(prev_pc >> 1) ^ next_pc`) for fuzzing & profiling.
#[derive(Clone)]
pub struct CoverageMap {
    pub bitmap: Vec<u8>,
    pub prev_loc: u32,
    pub unique_edges: usize,
    pub total_edges: u64,
}

impl Default for CoverageMap {
    fn default() -> Self {
        Self::new()
    }
}

impl CoverageMap {
    /// Allocates a zeroed 64 KiB coverage bitmap.
    pub fn new() -> Self {
        Self {
            bitmap: vec![0u8; COVERAGE_MAP_SIZE],
            prev_loc: 0,
            unique_edges: 0,
            total_edges: 0,
        }
    }

    /// Records a control-flow edge `(from_pc -> to_pc)` cleanly.
    #[inline(always)]
    pub fn record_edge(&mut self, from_pc: u32, to_pc: u32) {
        let cur = (to_pc >> 1) ^ (from_pc >> 2);
        let idx = ((cur ^ self.prev_loc) as usize) & (COVERAGE_MAP_SIZE - 1);
        let slot = &mut self.bitmap[idx];
        if *slot == 0 {
            self.unique_edges += 1;
        }
        *slot = slot.saturating_add(1);
        self.prev_loc = (cur >> 1) & 0xFFFF;
        self.total_edges += 1;
    }

    /// Resets hit counts between fuzzing runs without reallocating.
    pub fn clear(&mut self) {
        self.bitmap.fill(0);
        self.prev_loc = 0;
        self.unique_edges = 0;
        self.total_edges = 0;
    }
}

/// Built-in reference `IsaExtension` on `custom-0` (`0x0B`) + U/M custom CSR `0x800` (`cacc`).
///
/// - `funct3 = 0`: `mac4 rd, rs1, rs2` — signed 4x8-bit dot product added into `cacc` CSR and `rd`.
/// - `funct3 = 1`: `crc32c rd, rs1, rs2` — Castagnoli CRC32C step combining `rs1` with 32-bit `rs2`.
/// - `funct3 = 2`: `mix rd, rs1, rs2` — `(rs1.rotate_left(13) ^ rs2).wrapping_add(0x9E37_79B9)` -> `rd`.
#[derive(Debug, Default, Clone)]
pub struct CustomDemoExt {
    pub cacc: u32,
}

impl CustomDemoExt {
    pub fn new() -> Self {
        Self { cacc: 0 }
    }
}

impl IsaExtension for CustomDemoExt {
    fn name(&self) -> &'static str {
        "xcustom-demo"
    }

    fn execute(
        &mut self,
        ir: u32,
        _inst_len: u32,
        hart: &mut HartStateView<'_>,
        _bus: &mut Bus,
    ) -> Result<Option<u32>, Trap> {
        if decode::opcode(ir) != OPCODE_CUSTOM0 {
            return Err(Trap::IllegalInstruction(ir));
        }
        let rd = decode::rd(ir);
        let rs1 = decode::rs1(ir);
        let rs2 = decode::rs2(ir);
        let f3 = decode::funct3(ir);
        let a = hart.reg(rs1);
        let b = hart.reg(rs2);

        match f3 {
            0 => {
                // Signed 4x8-bit dot product + accumulate into `self.cacc`.
                let ab = a.to_le_bytes();
                let bb = b.to_le_bytes();
                let mut dot = 0i32;
                for i in 0..4 {
                    dot += (ab[i] as i8 as i32) * (bb[i] as i8 as i32);
                }
                self.cacc = self.cacc.wrapping_add(dot as u32);
                hart.set_reg(rd, self.cacc);
                Ok(None)
            }
            1 => {
                // Castagnoli CRC32C one 32-bit word step.
                let mut crc = a ^ b;
                for _ in 0..32 {
                    let mask = (crc & 1).wrapping_neg();
                    crc = (crc >> 1) ^ (0x82F6_3B78 & mask);
                }
                hart.set_reg(rd, crc);
                Ok(None)
            }
            2 => {
                let mixed = (a.rotate_left(13) ^ b).wrapping_add(0x9E37_79B9);
                hart.set_reg(rd, mixed);
                Ok(None)
            }
            _ => Err(Trap::IllegalInstruction(ir)),
        }
    }

    fn read_csr(&self, csr_id: u32) -> Option<u32> {
        if csr_id == 0x800 {
            Some(self.cacc)
        } else {
            None
        }
    }

    fn write_csr(&mut self, csr_id: u32, val: u32) -> Option<Result<(), ()>> {
        if csr_id == 0x800 {
            self.cacc = val;
            Some(Ok(()))
        } else {
            None
        }
    }
}

/// Comparison operator logged during CmpLog runtime execution tracing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmpOp {
    Eq,
    Ne,
    LtS,
    GeS,
    LtU,
    GeU,
}

/// Single dynamic integer comparison observed by `Hart` during a CmpLog trace pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CmpLogEntry {
    pub pc: u32,
    pub op: CmpOp,
    pub lhs: u32,
    pub rhs: u32,
    pub taken: bool,
}

/// Bounded ring/buffer of observed branch and `SLT*` comparison operands for input-to-state fuzzing.
#[derive(Clone, Debug)]
pub struct CmpLog {
    pub entries: Vec<CmpLogEntry>,
    pub max_entries: usize,
}

impl Default for CmpLog {
    fn default() -> Self {
        Self::new(512)
    }
}

impl CmpLog {
    pub fn new(max_entries: usize) -> Self {
        Self {
            entries: Vec::with_capacity(max_entries.min(1024)),
            max_entries: max_entries.max(16),
        }
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    #[inline]
    pub fn record(&mut self, pc: u32, op: CmpOp, lhs: u32, rhs: u32, taken: bool) {
        if self.entries.len() < self.max_entries {
            self.entries.push(CmpLogEntry {
                pc,
                op,
                lhs,
                rhs,
                taken,
            });
        }
    }
}
