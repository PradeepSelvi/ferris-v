//! Built-in Copy-on-Write Snapshot-Reset Micro-Fuzzer (`ferris-v fuzz`).
//!
//! Combines:
//! - Phase 14 `CowSnapshot` microsecond dirty-page RAM/device resets
//! - Phase 13 `CoverageMap` 64 KiB AFL-style branch-edge feedback
//! - Phase 16 `ReplayTape` deterministic crash reproduction (`repro.rec`) + `FVSNAP03` (`state.snap`)

use std::collections::{HashSet, VecDeque};
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::bus::{Bus, RAM_BASE};
use crate::cow_snap::{CowSnapshot, CowSnapshot64};
use crate::cpu::Machine;
use crate::cpu64::Machine64;
use crate::ext::{CmpLog, CmpLogEntry, CmpOp, CoverageMap, COVERAGE_MAP_SIZE};
use crate::replay::ReplayTape;
use crate::snapshot;
use crate::uart::Uart8250;

/// Deterministic PRNG (`SplitMix64` / `Xorshift64*`) for reproducible input mutations.
#[derive(Debug, Clone)]
pub struct Rng64 {
    state: u64,
}

impl Rng64 {
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
        }
    }

    #[inline(always)]
    pub fn next_u64(&mut self) -> u64 {
        let mut z = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        self.state = z;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline(always)]
    pub fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }
}

const INTERESTING_8: [u8; 9] = [0, 1, 16, 32, 64, 100, 127, 128, 255];
const INTERESTING_16: [u16; 9] = [0, 1, 128, 255, 256, 512, 1000, 32767, 65535];
const INTERESTING_32: [u32; 9] = [
    0,
    1,
    0x7FFF,
    0x8000,
    0xFFFF,
    0x7FFF_FFFF,
    0x8000_0000,
    0xFFFF_FFFF,
    0x4141_4141,
];

/// Applies coverage-guided AFL-style havoc mutations onto `buf` (clamped to `max_len`).
pub fn mutate_input(rng: &mut Rng64, base: &[u8], max_len: usize, buf: &mut Vec<u8>) {
    buf.clear();
    buf.extend_from_slice(base);
    let max_len = max_len.max(1);
    if buf.len() > max_len {
        buf.truncate(max_len);
    }
    if buf.is_empty() {
        let n = 1 + rng.next_usize(16.min(max_len));
        for _ in 0..n {
            buf.push(rng.next_u64() as u8);
        }
        return;
    }

    let stacks = 1 + rng.next_usize(5);
    for _ in 0..stacks {
        if buf.is_empty() {
            buf.push(rng.next_u64() as u8);
        }
        match rng.next_usize(9) {
            // Bit flip
            0 => {
                let idx = rng.next_usize(buf.len());
                buf[idx] ^= 1u8 << (rng.next_u64() & 7);
            }
            // Byte set
            1 => {
                let idx = rng.next_usize(buf.len());
                buf[idx] = rng.next_u64() as u8;
            }
            // Arithmetic +/- delta on byte
            2 => {
                let idx = rng.next_usize(buf.len());
                let delta = 1 + (rng.next_u64() as u8 % 35);
                if (rng.next_u64() & 1) == 0 {
                    buf[idx] = buf[idx].wrapping_add(delta);
                } else {
                    buf[idx] = buf[idx].wrapping_sub(delta);
                }
            }
            // Interesting 8-bit
            3 => {
                let idx = rng.next_usize(buf.len());
                let val = INTERESTING_8[rng.next_usize(INTERESTING_8.len())];
                buf[idx] = val;
            }
            // Interesting 16-bit LE
            4 if buf.len() >= 2 => {
                let idx = rng.next_usize(buf.len() - 1);
                let val = INTERESTING_16[rng.next_usize(INTERESTING_16.len())].to_le_bytes();
                buf[idx..idx + 2].copy_from_slice(&val);
            }
            // Interesting 32-bit LE
            5 if buf.len() >= 4 => {
                let idx = rng.next_usize(buf.len() - 3);
                let val = INTERESTING_32[rng.next_usize(INTERESTING_32.len())].to_le_bytes();
                buf[idx..idx + 4].copy_from_slice(&val);
            }
            // Insert random block
            6 if buf.len() < max_len => {
                let room = max_len - buf.len();
                let ins_len = 1 + rng.next_usize(room.min(16));
                let pos = rng.next_usize(buf.len() + 1);
                let fill = rng.next_u64() as u8;
                let random_bytes = (rng.next_u64() & 1) == 1;
                buf.reserve(ins_len);
                let mut tmp = Vec::with_capacity(ins_len);
                for _ in 0..ins_len {
                    tmp.push(if random_bytes {
                        rng.next_u64() as u8
                    } else {
                        fill
                    });
                }
                buf.splice(pos..pos, tmp);
            }
            // Delete slice
            7 if buf.len() > 1 => {
                let del_len = 1 + rng.next_usize((buf.len() - 1).min(8));
                let pos = rng.next_usize(buf.len() - del_len + 1);
                buf.drain(pos..pos + del_len);
            }
            // Overwrite contiguous run
            _ => {
                let run = 1 + rng.next_usize(buf.len().min(8));
                let pos = rng.next_usize(buf.len() - run + 1);
                for b in &mut buf[pos..pos + run] {
                    *b = rng.next_u64() as u8;
                }
            }
        }
    }
}

#[inline(always)]
fn afl_bucket(hits: u8) -> u8 {
    match hits {
        0 => 0,
        1 => 1,
        2 => 2,
        3 => 4,
        4..=7 => 8,
        8..=15 => 16,
        16..=31 => 32,
        32..=127 => 64,
        _ => 128,
    }
}

/// Configuration for `FuzzerEngine` and `FuzzerEngine64`.
#[derive(Debug, Clone)]
pub struct FuzzConfig {
    pub ram_addr: Option<u32>,
    pub ram_addr64: Option<u64>,
    pub addr_reg: Option<u8>,
    pub len_reg: Option<u8>,
    pub inject_uart: bool,
    pub max_input_len: usize,
    pub init_pc: Option<u32>,
    pub init_pc64: Option<u64>,
    pub stop_pc: Option<u32>,
    pub stop_pc64: Option<u64>,
    pub crash_pc: Option<u32>,
    pub crash_pc64: Option<u64>,
    pub trap_crash: bool,
    pub page_fault_crash: bool,
    pub timeout_as_crash: bool,
    pub max_steps: u64,
    pub iterations: Option<u64>,
    pub seed: u64,
    pub jobs: usize,
    pub out_dir: Option<PathBuf>,
}

impl FuzzConfig {
    /// Returns the effective RAM injection address as `u64` (preferring `ram_addr64` when set).
    pub fn ram_addr_u64(&self) -> Option<u64> {
        self.ram_addr64.or_else(|| self.ram_addr.map(u64::from))
    }

    /// Returns the effective warmup PC as `u64`.
    pub fn init_pc_u64(&self) -> Option<u64> {
        self.init_pc64.or_else(|| self.init_pc.map(u64::from))
    }

    /// Returns the effective clean-stop PC as `u64`.
    pub fn stop_pc_u64(&self) -> Option<u64> {
        self.stop_pc64.or_else(|| self.stop_pc.map(u64::from))
    }

    /// Returns the effective crash PC as `u64`.
    pub fn crash_pc_u64(&self) -> Option<u64> {
        self.crash_pc64.or_else(|| self.crash_pc.map(u64::from))
    }
}

impl Default for FuzzConfig {
    fn default() -> Self {
        Self {
            ram_addr: None,
            ram_addr64: None,
            addr_reg: None,
            len_reg: None,
            inject_uart: false,
            max_input_len: 4096,
            init_pc: None,
            init_pc64: None,
            stop_pc: None,
            stop_pc64: None,
            crash_pc: None,
            crash_pc64: None,
            trap_crash: true,
            page_fault_crash: false,
            timeout_as_crash: false,
            max_steps: 50_000,
            iterations: None,
            seed: 0x5EED_F00D_CAFE_BABEu64,
            jobs: 1,
            out_dir: Some(PathBuf::from("fuzz-out")),
        }
    }
}

/// Result of a single fuzzing iteration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FuzzOutcome {
    Ok {
        steps: u64,
    },
    Timeout {
        steps: u64,
    },
    Crash {
        reason: String,
        cause: u32,
        pc: u32,
        tval: u32,
        steps: u64,
    },
}

/// Metadata saved alongside each deduplicated crash bundle (`state.snap`, `repro.rec`, `input.bin`).
#[derive(Debug, Clone)]
pub struct FuzzCrashSummary {
    pub id: usize,
    pub dir_name: String,
    pub reason: String,
    pub cause: u32,
    pub pc: u32,
    pub tval: u32,
    pub iter: u64,
    pub instret: u64,
    pub input_hex: String,
}

/// Aggregate telemetry produced by a fuzzing run.
#[derive(Debug, Clone, Default)]
pub struct FuzzStats {
    pub iterations: u64,
    pub corpus_len: usize,
    pub unique_edges: usize,
    pub total_crashes: u64,
    pub unique_crashes: usize,
    pub timeouts: u64,
    pub total_dirty_pages_restored: u64,
    pub elapsed_secs: f64,
    pub execs_per_sec: f64,
    pub cmplog_hits: u64,
    pub cmplog_entries: usize,
    pub crashes: Vec<FuzzCrashSummary>,
}

#[derive(Clone)]
struct FuzzExecSpec {
    cfg: FuzzConfig,
    base_instret: u64,
    base_mtvec: u32,
    base_stvec: u32,
    base_mcause: u32,
    base_scause: u32,
}

impl FuzzExecSpec {
    fn inject_input(&self, machine: &mut Machine, input: &[u8]) {
        if let Some(target_addr) = self.cfg.ram_addr {
            let mmu_active = (machine.harts[0].csr.satp >> 31) != 0;
            let priv_mode = machine.harts[0].priv_mode;
            let satp = machine.harts[0].csr.satp;
            let mut off = 0usize;
            while off < input.len() {
                let va = target_addr.wrapping_add(off as u32);
                let page_rem = 4096 - ((va & 0xFFF) as usize);
                let chunk = page_rem.min(input.len() - off);
                let pa = if mmu_active {
                    machine.harts[0]
                        .mmu
                        .peek_translate(va, priv_mode, satp, &machine.bus.ram)
                        .unwrap_or(va)
                } else {
                    va
                };
                if let Some(ram_off) = pa.checked_sub(RAM_BASE).map(|v| v as usize) {
                    if ram_off < machine.bus.ram.len() {
                        let take = chunk.min(machine.bus.ram.len() - ram_off);
                        machine.bus.ram[ram_off..ram_off + take]
                            .copy_from_slice(&input[off..off + take]);
                        machine.bus.mark_dirty_off(ram_off, take);
                    }
                }
                off += chunk;
            }
            if let Some(r_addr) = self.cfg.addr_reg {
                machine.harts[0].set_reg(r_addr as u32, target_addr);
            }
        }
        if let Some(r_len) = self.cfg.len_reg {
            machine.harts[0].set_reg(r_len as u32, input.len() as u32);
        }
        if self.cfg.inject_uart {
            for &b in input {
                machine.bus.uart.push_rx_byte(b);
            }
        }
    }

    #[inline]
    fn is_crash_cause(&self, cause: u32) -> bool {
        match cause {
            0..=7 => true,
            12 | 13 | 15 => self.cfg.page_fault_crash || self.base_mtvec == 0,
            _ => false,
        }
    }

    fn classify_outcome(&self, machine: &Machine, steps: u64) -> FuzzOutcome {
        let h = &machine.harts[0];
        if let Some(tohost) = machine.bus.tohost_value {
            if tohost == 1 {
                return FuzzOutcome::Ok { steps };
            }
            return FuzzOutcome::Crash {
                reason: format!("tohost_fail({tohost:#x})"),
                cause: tohost,
                pc: h.pc,
                tval: 0,
                steps,
            };
        }
        if let Some(crash_pc) = self.cfg.crash_pc {
            if h.pc == crash_pc {
                return FuzzOutcome::Crash {
                    reason: "crash_pc".to_string(),
                    cause: h.csr.mcause,
                    pc: h.pc,
                    tval: h.csr.mtval,
                    steps,
                };
            }
        }
        if let Some((kind, addr)) = h.hit_watchpoint {
            return FuzzOutcome::Crash {
                reason: format!("watchpoint_k{kind}"),
                cause: kind as u32,
                pc: h.pc,
                tval: addr,
                steps,
            };
        }
        if self.cfg.trap_crash {
            let sync_mcause = h.csr.mcause != self.base_mcause && (h.csr.mcause >> 31) == 0;
            let at_mtvec = h.pc == (self.base_mtvec & !3);
            if sync_mcause && at_mtvec && self.is_crash_cause(h.csr.mcause) {
                return FuzzOutcome::Crash {
                    reason: format!("mtrap_{}", cause_name(h.csr.mcause)),
                    cause: h.csr.mcause,
                    pc: h.csr.mepc,
                    tval: h.csr.mtval,
                    steps,
                };
            }
            let sync_scause = h.csr.scause != self.base_scause && (h.csr.scause >> 31) == 0;
            let at_stvec = self.base_stvec != 0 && h.pc == (self.base_stvec & !3);
            if sync_scause && at_stvec && self.is_crash_cause(h.csr.scause) {
                return FuzzOutcome::Crash {
                    reason: format!("strap_{}", cause_name(h.csr.scause)),
                    cause: h.csr.scause,
                    pc: h.csr.sepc,
                    tval: h.csr.stval,
                    steps,
                };
            }
        }
        if let Some(stop_pc) = self.cfg.stop_pc {
            if h.pc == stop_pc {
                return FuzzOutcome::Ok { steps };
            }
        }
        if h.halted || h.wfi || machine.should_stop() {
            return FuzzOutcome::Ok { steps };
        }
        if steps >= self.cfg.max_steps {
            return FuzzOutcome::Timeout { steps };
        }
        FuzzOutcome::Ok { steps }
    }

    fn execute_iteration(
        &self,
        baseline: &CowSnapshot,
        machine: &mut Machine,
        input: &[u8],
    ) -> FuzzOutcome {
        let _ = baseline.restore_machine(machine);
        if let Some(cov) = &mut machine.harts[0].coverage {
            cov.clear();
        }
        machine.harts[0].hit_watchpoint = None;
        self.inject_input(machine, input);
        self.run_guest_only(machine)
    }

    fn run_guest_only(&self, machine: &mut Machine) -> FuzzOutcome {
        let mut steps = 0u64;
        let stop_pc = self.cfg.stop_pc;
        let crash_pc = self.cfg.crash_pc;
        let fine_pc = stop_pc.is_some() || crash_pc.is_some();

        while steps < self.cfg.max_steps && !machine.should_stop() {
            let h = &machine.harts[0];
            if h.halted || h.wfi || h.hit_watchpoint.is_some() {
                break;
            }
            if let Some(spc) = stop_pc {
                if steps > 0 && h.pc == spc {
                    break;
                }
            }
            if let Some(cpc) = crash_pc {
                if h.pc == cpc {
                    break;
                }
            }
            if self.cfg.trap_crash
                && ((h.csr.mcause != self.base_mcause
                    && (h.csr.mcause >> 31) == 0
                    && h.pc == (self.base_mtvec & !3)
                    && self.is_crash_cause(h.csr.mcause))
                    || (self.base_stvec != 0
                        && h.csr.scause != self.base_scause
                        && (h.csr.scause >> 31) == 0
                        && h.pc == (self.base_stvec & !3)
                        && self.is_crash_cause(h.csr.scause)))
            {
                break;
            }

            if fine_pc {
                machine.step_hart(0);
                machine.bus.clint.tick(1);
                steps += 1;
            } else {
                let rem = (self.cfg.max_steps - steps).min(1024) as usize;
                let ran = machine.harts[0].step_block_batch(&mut machine.bus, rem, true);
                if ran > 0 {
                    steps += ran as u64;
                } else {
                    machine.step_hart(0);
                    machine.bus.clint.tick(1);
                    steps += 1;
                }
            }
        }
        self.classify_outcome(machine, steps)
    }
}

fn push_cmplog_patch(
    out: &mut Vec<Vec<u8>>,
    seen: &mut HashSet<Vec<u8>>,
    max_candidates: usize,
    seed: &[u8],
    offset: usize,
    bytes: &[u8],
) {
    if out.len() >= max_candidates || offset + bytes.len() > seed.len() {
        return;
    }
    let mut cand = seed.to_vec();
    cand[offset..offset + bytes.len()].copy_from_slice(bytes);
    if cand != seed && seen.insert(cand.clone()) {
        out.push(cand);
    }
}

/// Derives input-to-state mutation candidates by matching observed runtime CmpLog operands
/// against LE/BE byte slices inside `seed` and substituting solved target values.
pub fn derive_cmplog_candidates(
    seed: &[u8],
    entries: &[CmpLogEntry],
    max_candidates: usize,
) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    if seed.is_empty() || max_candidates == 0 {
        return out;
    }
    let mut seen = HashSet::new();

    for &ent in entries {
        if out.len() >= max_candidates {
            break;
        }
        if ent.lhs == ent.rhs {
            continue;
        }
        let is_order = matches!(ent.op, CmpOp::LtS | CmpOp::GeS | CmpOp::LtU | CmpOp::GeU);

        let pairs = [(ent.lhs, ent.rhs), (ent.rhs, ent.lhs)];
        if seed.len() >= 4 {
            for &(needle, repl) in &pairs {
                for (pat, targets) in [
                    (
                        needle.to_le_bytes(),
                        [
                            Some(repl.to_le_bytes()),
                            is_order.then(|| repl.wrapping_sub(1).to_le_bytes()),
                            is_order.then(|| repl.wrapping_add(1).to_le_bytes()),
                        ],
                    ),
                    (
                        needle.to_be_bytes(),
                        [
                            Some(repl.to_be_bytes()),
                            is_order.then(|| repl.wrapping_sub(1).to_be_bytes()),
                            is_order.then(|| repl.wrapping_add(1).to_be_bytes()),
                        ],
                    ),
                ] {
                    for (off, w) in seed.windows(4).enumerate() {
                        if w == pat {
                            for target in targets.into_iter().flatten() {
                                push_cmplog_patch(
                                    &mut out,
                                    &mut seen,
                                    max_candidates,
                                    seed,
                                    off,
                                    &target,
                                );
                            }
                            if out.len() >= max_candidates {
                                return out;
                            }
                            break;
                        }
                    }
                }
            }
        }

        if seed.len() >= 2 && ent.lhs <= 0xFFFF && ent.rhs <= 0xFFFF {
            for &(needle, repl) in &pairs {
                let n16 = needle as u16;
                let r16 = repl as u16;
                for (pat, rep) in [
                    (n16.to_le_bytes(), r16.to_le_bytes()),
                    (n16.to_be_bytes(), r16.to_be_bytes()),
                ] {
                    if pat == [0, 0] && out.len() >= max_candidates / 2 {
                        continue;
                    }
                    for (off, w) in seed.windows(2).enumerate() {
                        if w == pat {
                            push_cmplog_patch(&mut out, &mut seen, max_candidates, seed, off, &rep);
                            break;
                        }
                    }
                }
            }
        }

        if ent.lhs <= 0xFF && ent.rhs <= 0xFF {
            for &(needle, repl) in &pairs {
                let nb = needle as u8;
                let rb = repl as u8;
                let mut hits = 0usize;
                for (off, &b) in seed.iter().enumerate() {
                    if b == nb {
                        push_cmplog_patch(&mut out, &mut seen, max_candidates, seed, off, &[rb]);
                        hits += 1;
                        if hits >= 2 || out.len() >= max_candidates {
                            break;
                        }
                    }
                }
            }
        }
    }
    out
}

fn absorb_bitmap(cov: &CoverageMap, global_cov: &mut [u8], unique_edges: &mut usize) -> bool {
    let mut improved = false;
    for chunk_idx in 0..(COVERAGE_MAP_SIZE / 8) {
        let base = chunk_idx * 8;
        let raw = u64::from_le_bytes(cov.bitmap[base..base + 8].try_into().unwrap());
        if raw == 0 {
            continue;
        }
        for k in 0..8 {
            let b = cov.bitmap[base + k];
            if b != 0 {
                let bucket = afl_bucket(b);
                let slot = &mut global_cov[base + k];
                if bucket > *slot {
                    if *slot == 0 {
                        *unique_edges += 1;
                    }
                    *slot = bucket;
                    improved = true;
                }
            }
        }
    }
    improved
}

/// Copy-on-Write snapshot-reset micro-fuzzer operating directly on a `Machine`.
pub struct FuzzerEngine {
    pub cfg: FuzzConfig,
    pub baseline: CowSnapshot,
    pub corpus: Vec<Vec<u8>>,
    pub global_cov: Vec<u8>,
    pub unique_edges: usize,
    pub stats: FuzzStats,
    seen_crashes: HashSet<(u8, u32, u32)>,
    rng: Rng64,
    exec: FuzzExecSpec,
    initial_seed_count: usize,
    initial_primed: usize,
    cmplog_queue: VecDeque<(Vec<u8>, bool)>,
    live_started: Option<Instant>,
}

impl FuzzerEngine {
    /// Warms up `machine` (if `cfg.init_pc` is configured), captures `CowSnapshot`,
    /// enables 64 KiB `CoverageMap` on hart 0, and initializes output directories.
    pub fn new(
        machine: &mut Machine,
        cfg: FuzzConfig,
        initial_seeds: Vec<Vec<u8>>,
    ) -> Result<Self, String> {
        if let Some(init_pc) = cfg.init_pc {
            let mut warmup = 0u64;
            while warmup < 20_000_000 && !machine.should_stop() && machine.harts[0].pc != init_pc {
                machine.step_hart(0);
                machine.bus.clint.tick(1);
                warmup += 1;
            }
            if machine.harts[0].pc != init_pc {
                return Err(format!(
                    "fuzzer --fuzz-init-pc {init_pc:#010x} not reached within {warmup} warmup steps (pc={:#010x})",
                    machine.harts[0].pc
                ));
            }
        }

        if cfg.ram_addr.is_none() && !cfg.inject_uart {
            return Err(
                "specify an input injection sink via --fuzz-ram <addr> and/or --fuzz-uart"
                    .to_string(),
            );
        }

        machine.bus.recorder = ReplayTape::off();
        for h in &mut machine.harts {
            h.coverage = Some(Box::new(CoverageMap::new()));
            h.halted = false;
            h.wfi = false;
        }
        machine.bus.tohost_value = None;
        machine.bus.syscon_action = None;

        let baseline = CowSnapshot::capture_machine(machine);
        let base_instret = machine.harts[0].instret;
        let base_mtvec = machine.harts[0].csr.mtvec;
        let base_stvec = machine.harts[0].csr.stvec;
        let base_mcause = machine.harts[0].csr.mcause;
        let base_scause = machine.harts[0].csr.scause;

        let mut corpus = Vec::new();
        for seed in initial_seeds {
            if !seed.is_empty() || corpus.is_empty() {
                let mut clipped = seed;
                clipped.truncate(cfg.max_input_len.max(1));
                corpus.push(clipped);
            }
        }
        if corpus.is_empty() {
            corpus.push(vec![0u8; 4]);
            corpus.push(b"FERRIS\n".to_vec());
        }

        if let Some(ref out_dir) = cfg.out_dir {
            fs::create_dir_all(out_dir.join("corpus"))
                .map_err(|e| format!("failed to create fuzz corpus dir: {e}"))?;
            fs::create_dir_all(out_dir.join("crashes"))
                .map_err(|e| format!("failed to create fuzz crashes dir: {e}"))?;
            snapshot::save_machine_snapshot(machine, out_dir.join("baseline.snap"))
                .map_err(|e| format!("failed to save baseline snapshot: {e}"))?;
            for (idx, seed) in corpus.iter().enumerate() {
                let _ = fs::write(
                    out_dir.join("corpus").join(format!("seed_{idx:04}.bin")),
                    seed,
                );
            }
        }

        let initial_seed_count = corpus.len();
        let corpus_len = corpus.len();
        let stats = FuzzStats {
            corpus_len,
            ..Default::default()
        };
        let rng = Rng64::new(cfg.seed);
        let exec = FuzzExecSpec {
            cfg: cfg.clone(),
            base_instret,
            base_mtvec,
            base_stvec,
            base_mcause,
            base_scause,
        };

        Ok(Self {
            cfg,
            baseline,
            corpus,
            global_cov: vec![0u8; COVERAGE_MAP_SIZE],
            unique_edges: 0,
            stats,
            seen_crashes: HashSet::new(),
            rng,
            exec,
            initial_seed_count,
            initial_primed: 0,
            cmplog_queue: VecDeque::new(),
            live_started: None,
        })
    }

    #[inline]
    fn execute_iteration(&self, machine: &mut Machine, input: &[u8]) -> FuzzOutcome {
        self.exec.execute_iteration(&self.baseline, machine, input)
    }

    fn absorb_coverage(&mut self, machine: &Machine) -> bool {
        let Some(cov) = &machine.harts[0].coverage else {
            return false;
        };
        absorb_bitmap(cov, &mut self.global_cov, &mut self.unique_edges)
    }

    fn trace_cmplog_on(
        exec: &FuzzExecSpec,
        baseline: &CowSnapshot,
        machine: &mut Machine,
        seed: &[u8],
    ) -> Vec<CmpLogEntry> {
        machine.harts[0].cmp_log = Some(Box::new(CmpLog::new(256)));
        let _ = exec.execute_iteration(baseline, machine, seed);
        machine.harts[0]
            .cmp_log
            .take()
            .map(|b| b.entries)
            .unwrap_or_default()
    }

    fn enqueue_cmplog_candidates(&mut self, machine: &mut Machine, seed: &[u8]) {
        if self.cmplog_queue.len() >= 512 {
            return;
        }
        let entries = Self::trace_cmplog_on(&self.exec, &self.baseline, machine, seed);
        self.stats.cmplog_entries += entries.len();
        let _ = self.absorb_coverage(machine);
        self.stats.unique_edges = self.unique_edges;
        for cand in derive_cmplog_candidates(seed, &entries, 48) {
            if self.cmplog_queue.len() >= 512 {
                break;
            }
            self.cmplog_queue.push_back((cand, true));
        }
    }

    fn register_crash_record(
        seen_crashes: &mut HashSet<(u8, u32, u32)>,
        stats: &mut FuzzStats,
        instret: u64,
        input: &[u8],
        info: CrashRecord<'_>,
    ) -> Option<CrashBundleMeta> {
        let CrashRecord {
            kind_tag,
            reason,
            cause,
            pc,
            tval,
            iter,
        } = info;
        stats.total_crashes += 1;
        if !seen_crashes.insert((kind_tag, cause, pc)) {
            return None;
        }
        let id = seen_crashes.len();
        stats.unique_crashes = id;
        let dir_name = format!("crash_{id:04}_{reason}_pc_{pc:08x}")
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                    c
                } else {
                    '_'
                }
            })
            .collect::<String>();
        let input_hex: String = input.iter().take(64).map(|b| format!("{b:02x}")).collect();
        stats.crashes.push(FuzzCrashSummary {
            id,
            dir_name: dir_name.clone(),
            reason: reason.to_string(),
            cause,
            pc,
            tval,
            iter,
            instret,
            input_hex: input_hex.clone(),
        });
        Some(CrashBundleMeta {
            id,
            dir_name,
            instret,
            input_hex,
        })
    }

    fn write_crash_bundle_files(
        exec: &FuzzExecSpec,
        baseline: &CowSnapshot,
        machine: &mut Machine,
        input: &[u8],
        info: CrashRecord<'_>,
        meta_info: &CrashBundleMeta,
    ) {
        let Some(ref out_dir) = exec.cfg.out_dir else {
            return;
        };
        let crash_dir = out_dir.join("crashes").join(&meta_info.dir_name);
        if fs::create_dir_all(&crash_dir).is_err() {
            return;
        }
        let _ = fs::write(crash_dir.join("input.bin"), input);
        let _ = snapshot::save_machine_snapshot(machine, crash_dir.join("state.snap"));

        // Capture `seed.snap` (baseline + injected input at step 0) and record `repro.rec`.
        let _ = baseline.restore_machine(machine);
        if let Some(cov) = &mut machine.harts[0].coverage {
            cov.clear();
        }
        machine.harts[0].hit_watchpoint = None;
        exec.inject_input(machine, input);
        let _ = snapshot::save_machine_snapshot(machine, crash_dir.join("seed.snap"));
        machine.bus.recorder = ReplayTape::record();
        let _ = exec.run_guest_only(machine);
        let _ = machine.bus.recorder.save_file(crash_dir.join("repro.rec"));
        machine.bus.recorder = ReplayTape::off();

        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let meta = format!(
            "{{\"id\":{},\"reason\":\"{}\",\"cause\":{},\"pc\":\"{:#010x}\",\"tval\":\"{:#010x}\",\"iter\":{},\"instret\":{},\"base_instret\":{},\"ts\":{ts},\"input_len\":{},\"input_hex\":\"{}\"}}\n",
            meta_info.id,
            info.reason,
            info.cause,
            info.pc,
            info.tval,
            info.iter,
            meta_info.instret,
            exec.base_instret,
            input.len(),
            meta_info.input_hex,
        );
        let _ = fs::write(crash_dir.join("meta.json"), meta);
    }

    fn save_crash_bundle_with(
        exec: &FuzzExecSpec,
        baseline: &CowSnapshot,
        seen_crashes: &mut HashSet<(u8, u32, u32)>,
        stats: &mut FuzzStats,
        machine: &mut Machine,
        input: &[u8],
        info: CrashRecord<'_>,
    ) {
        let instret = machine.harts[0].instret;
        if let Some(meta_info) =
            Self::register_crash_record(seen_crashes, stats, instret, input, info)
        {
            Self::write_crash_bundle_files(exec, baseline, machine, input, info, &meta_info);
        }
    }

    fn save_crash_bundle(&mut self, machine: &mut Machine, input: &[u8], info: CrashRecord<'_>) {
        Self::save_crash_bundle_with(
            &self.exec,
            &self.baseline,
            &mut self.seen_crashes,
            &mut self.stats,
            machine,
            input,
            info,
        );
    }

    /// Executes a single deterministic input (reusing `CowSnapshot`) without mutation.
    pub fn run_one(&mut self, machine: &mut Machine, input: &[u8]) -> FuzzOutcome {
        let dirty_before = CowSnapshot::dirty_page_count(&machine.bus) as u64;
        self.stats.total_dirty_pages_restored += dirty_before;
        let outcome = self.execute_iteration(machine, input);
        self.stats.iterations += 1;
        let new_cov = self.absorb_coverage(machine);
        if new_cov {
            self.record_corpus_entry(input);
        }
        self.handle_outcome(machine, input, &outcome, self.stats.iterations);
        outcome
    }

    fn record_corpus_entry(&mut self, input: &[u8]) {
        let idx = self.corpus.len();
        self.corpus.push(input.to_vec());
        self.stats.corpus_len = self.corpus.len();
        self.stats.unique_edges = self.unique_edges;
        if let Some(ref out_dir) = self.cfg.out_dir {
            let _ = fs::write(
                out_dir.join("corpus").join(format!("id_{idx:06}.bin")),
                input,
            );
        }
    }

    fn handle_outcome(
        &mut self,
        machine: &mut Machine,
        input: &[u8],
        outcome: &FuzzOutcome,
        iter: u64,
    ) {
        match outcome {
            FuzzOutcome::Crash {
                reason,
                cause,
                pc,
                tval,
                ..
            } => {
                self.save_crash_bundle(
                    machine,
                    input,
                    CrashRecord {
                        kind_tag: 1,
                        reason,
                        cause: *cause,
                        pc: *pc,
                        tval: *tval,
                        iter,
                    },
                );
            }
            FuzzOutcome::Timeout { .. } => {
                self.stats.timeouts += 1;
                if self.cfg.timeout_as_crash {
                    let pc = machine.harts[0].pc;
                    self.save_crash_bundle(
                        machine,
                        input,
                        CrashRecord {
                            kind_tag: 2,
                            reason: "timeout",
                            cause: 0,
                            pc,
                            tval: 0,
                            iter,
                        },
                    );
                }
            }
            FuzzOutcome::Ok { .. } => {}
        }
    }

    /// Executes up to `burst_iters` fuzzing iterations cleanly, priming initial seeds
    /// and running CmpLog input-to-state derivation on newly discovered corpus entries.
    pub fn step_burst(
        &mut self,
        machine: &mut Machine,
        burst_iters: usize,
        abort_flag: Option<&AtomicBool>,
    ) -> bool {
        if self.live_started.is_none() {
            self.live_started = Some(Instant::now());
        }
        let mut candidate = Vec::with_capacity(self.cfg.max_input_len.max(64));
        for _ in 0..burst_iters.max(1) {
            if abort_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
                return false;
            }
            if let Some(limit) = self.cfg.iterations {
                if self.stats.iterations >= limit {
                    return false;
                }
            }

            if self.initial_primed < self.initial_seed_count {
                let seed = self.corpus[self.initial_primed].clone();
                self.initial_primed += 1;
                let dirty_before = CowSnapshot::dirty_page_count(&machine.bus) as u64;
                self.stats.total_dirty_pages_restored += dirty_before;
                let outcome = self.execute_iteration(machine, &seed);
                self.stats.iterations += 1;
                let iter_no = self.stats.iterations;
                self.absorb_coverage(machine);
                self.stats.unique_edges = self.unique_edges;
                self.handle_outcome(machine, &seed, &outcome, iter_no);
                self.enqueue_cmplog_candidates(machine, &seed);
                continue;
            }

            let from_cmplog = if let Some((cand, is_cmp)) = self.cmplog_queue.pop_front() {
                candidate.clear();
                candidate.extend_from_slice(&cand);
                is_cmp
            } else {
                let parent_idx = self.rng.next_usize(self.corpus.len());
                mutate_input(
                    &mut self.rng,
                    &self.corpus[parent_idx],
                    self.cfg.max_input_len,
                    &mut candidate,
                );
                false
            };

            let dirty_before = CowSnapshot::dirty_page_count(&machine.bus) as u64;
            self.stats.total_dirty_pages_restored += dirty_before;
            let outcome = self.execute_iteration(machine, &candidate);
            self.stats.iterations += 1;
            let iter_no = self.stats.iterations;
            let new_cov = self.absorb_coverage(machine);
            let crashed = matches!(outcome, FuzzOutcome::Crash { .. });
            if from_cmplog && (new_cov || crashed) {
                self.stats.cmplog_hits += 1;
            }
            if new_cov {
                self.record_corpus_entry(&candidate);
                self.enqueue_cmplog_candidates(machine, &candidate);
            } else {
                self.stats.unique_edges = self.unique_edges;
            }
            self.handle_outcome(machine, &candidate, &outcome, iter_no);
        }
        true
    }

    /// Runs a live interactive UI fuzzing burst (`burst_iters` iterations) and updates telemetry.
    pub fn fuzz_once_live(&mut self, machine: &mut Machine, burst_iters: usize) -> FuzzStats {
        let _ = self.step_burst(machine, burst_iters, None);
        let secs = self
            .live_started
            .map(|t| t.elapsed().as_secs_f64().max(1e-6))
            .unwrap_or(1e-6);
        self.stats.elapsed_secs = secs;
        self.stats.execs_per_sec = self.stats.iterations as f64 / secs;
        self.stats.unique_edges = self.unique_edges;
        self.stats.clone()
    }

    /// Runs the full CoW coverage-guided fuzzing loop until `cfg.iterations` completes
    /// or `abort_flag` is signaled (e.g., Ctrl+C).
    pub fn run_campaign(
        &mut self,
        machine: &mut Machine,
        abort_flag: Option<&AtomicBool>,
    ) -> FuzzStats {
        let started = Instant::now();
        self.live_started = Some(started);
        while self.step_burst(machine, 64, abort_flag) {}
        let secs = started.elapsed().as_secs_f64().max(1e-6);
        self.stats.elapsed_secs = secs;
        self.stats.execs_per_sec = self.stats.iterations as f64 / secs;
        self.stats.unique_edges = self.unique_edges;
        self.stats.clone()
    }

    /// Runs multi-core parallel CoW fuzzing across `jobs` worker threads (`0` = auto core count).
    /// Each worker owns an isolated `Machine` + `CowSnapshot` + `CoverageMap` + `Rng64`,
    /// synchronizing global edges, corpus seeds, CmpLog candidates, and crashes via a shared state mutex.
    pub fn run_parallel(
        &mut self,
        machine: &mut Machine,
        jobs: usize,
        abort_flag: Option<&AtomicBool>,
    ) -> FuzzStats {
        let workers = if jobs == 0 {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
        } else {
            jobs
        };
        if workers <= 1 {
            return self.run_campaign(machine, abort_flag);
        }

        let started = Instant::now();
        self.live_started = Some(started);

        // Prime all initial seeds on the primary machine before spawning workers.
        while self.initial_primed < self.initial_seed_count {
            if !self.step_burst(machine, 1, abort_flag) {
                break;
            }
        }
        let _ = self.baseline.restore_machine(machine);
        let Ok(base_bytes) = snapshot::encode_machine_snapshot(machine) else {
            return self.run_campaign(machine, abort_flag);
        };
        let hart_cache_flags: Vec<(bool, bool)> = machine
            .harts
            .iter()
            .map(|h| (h.cache_enabled, h.block_cache_enabled))
            .collect();
        let ram_len = machine.bus.ram.len();
        let n_harts = machine.harts.len();
        let strict_align = machine.bus.strict_align;

        struct SharedParallelState {
            corpus: Vec<Vec<u8>>,
            global_cov: Vec<u8>,
            unique_edges: usize,
            seen_crashes: HashSet<(u8, u32, u32)>,
            stats: FuzzStats,
            cmplog_queue: VecDeque<(Vec<u8>, bool)>,
        }

        let shared = Mutex::new(SharedParallelState {
            corpus: std::mem::take(&mut self.corpus),
            global_cov: std::mem::take(&mut self.global_cov),
            unique_edges: self.unique_edges,
            seen_crashes: std::mem::take(&mut self.seen_crashes),
            stats: std::mem::take(&mut self.stats),
            cmplog_queue: std::mem::take(&mut self.cmplog_queue),
        });

        let exec_spec = &self.exec;
        let baseline_ref = &self.baseline;
        let base_bytes_ref = &base_bytes;
        let cache_flags_ref = &hart_cache_flags;
        let shared_ref = &shared;

        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for wid in 0..workers {
                handles.push(scope.spawn(move || {
                    let mut local_bus =
                        Bus::with_ram_size(ram_len, Uart8250::new_headless(None, None));
                    local_bus.strict_align = strict_align;
                    let mut local_machine = Machine::new(local_bus, n_harts);
                    if snapshot::load_machine_snapshot_from(
                        &mut local_machine,
                        Cursor::new(base_bytes_ref),
                    )
                    .is_err()
                    {
                        return;
                    }
                    for (idx, h) in local_machine.harts.iter_mut().enumerate() {
                        h.coverage = Some(Box::new(CoverageMap::new()));
                        let (c_on, bc_on) =
                            cache_flags_ref.get(idx).copied().unwrap_or((true, true));
                        h.cache_enabled = c_on;
                        h.block_cache_enabled = bc_on;
                        h.halted = false;
                        h.wfi = false;
                    }
                    let local_baseline = baseline_ref
                        .capture_with_shared_base(&local_machine.harts, &mut local_machine.bus);
                    let mut local_rng = Rng64::new(
                        exec_spec
                            .cfg
                            .seed
                            .wrapping_add((wid as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                    );
                    let mut local_cov = vec![0u8; COVERAGE_MAP_SIZE];
                    let mut local_edges = 0usize;
                    let mut candidate = Vec::with_capacity(exec_spec.cfg.max_input_len.max(64));

                    loop {
                        if abort_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
                            break;
                        }
                        let (seed_parent, queued_cand) = {
                            let Ok(mut st) = shared_ref.lock() else {
                                break;
                            };
                            if let Some(limit) = exec_spec.cfg.iterations {
                                if st.stats.iterations >= limit {
                                    break;
                                }
                            }
                            if st.unique_edges > local_edges {
                                local_cov.copy_from_slice(&st.global_cov);
                                local_edges = st.unique_edges;
                            }
                            let q = st.cmplog_queue.pop_front();
                            let p = if q.is_none() {
                                let idx = local_rng.next_usize(st.corpus.len());
                                st.corpus[idx].clone()
                            } else {
                                Vec::new()
                            };
                            (p, q)
                        };

                        let mut batch_dirty = 0u64;
                        let mut batch_iters = 0u64;
                        let mut batch_timeouts = 0u64;

                        for sub in 0..32usize {
                            if abort_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
                                break;
                            }
                            let (cand_slice, is_cmplog) = if sub == 0 {
                                if let Some((c, is_cmp)) = queued_cand.as_ref() {
                                    candidate.clear();
                                    candidate.extend_from_slice(c);
                                    (&candidate[..], *is_cmp)
                                } else {
                                    mutate_input(
                                        &mut local_rng,
                                        &seed_parent,
                                        exec_spec.cfg.max_input_len,
                                        &mut candidate,
                                    );
                                    (&candidate[..], false)
                                }
                            } else {
                                mutate_input(
                                    &mut local_rng,
                                    &seed_parent,
                                    exec_spec.cfg.max_input_len,
                                    &mut candidate,
                                );
                                (&candidate[..], false)
                            };

                            batch_dirty += CowSnapshot::dirty_page_count(&local_machine.bus) as u64;
                            let outcome = exec_spec.execute_iteration(
                                &local_baseline,
                                &mut local_machine,
                                cand_slice,
                            );
                            batch_iters += 1;

                            let local_new_cov = local_machine.harts[0]
                                .coverage
                                .as_deref()
                                .is_some_and(|cov| {
                                    absorb_bitmap(cov, &mut local_cov, &mut local_edges)
                                });
                            let is_crash = matches!(outcome, FuzzOutcome::Crash { .. });
                            if let FuzzOutcome::Timeout { .. } = outcome {
                                batch_timeouts += 1;
                            }

                            if local_new_cov
                                || is_crash
                                || (exec_spec.cfg.timeout_as_crash
                                    && matches!(outcome, FuzzOutcome::Timeout { .. }))
                            {
                                let mut traced_entries = Vec::new();
                                if local_new_cov {
                                    traced_entries = Self::trace_cmplog_on(
                                        exec_spec,
                                        &local_baseline,
                                        &mut local_machine,
                                        cand_slice,
                                    );
                                }
                                let Ok(mut st) = shared_ref.lock() else {
                                    break;
                                };
                                st.stats.iterations += batch_iters;
                                st.stats.total_dirty_pages_restored += batch_dirty;
                                st.stats.timeouts += batch_timeouts;
                                batch_iters = 0;
                                batch_dirty = 0;
                                batch_timeouts = 0;
                                let iter_no = st.stats.iterations;

                                let global_new = if let Some(cov) = &local_machine.harts[0].coverage
                                {
                                    let SharedParallelState {
                                        global_cov,
                                        unique_edges,
                                        ..
                                    } = &mut *st;
                                    absorb_bitmap(cov, global_cov, unique_edges)
                                } else {
                                    false
                                };
                                if is_cmplog && (global_new || is_crash) {
                                    st.stats.cmplog_hits += 1;
                                }
                                let mut corpus_idx = None;
                                if global_new {
                                    let idx = st.corpus.len();
                                    st.corpus.push(cand_slice.to_vec());
                                    st.stats.corpus_len = st.corpus.len();
                                    st.stats.unique_edges = st.unique_edges;
                                    corpus_idx = Some(idx);
                                    st.stats.cmplog_entries += traced_entries.len();
                                    for derived in
                                        derive_cmplog_candidates(cand_slice, &traced_entries, 48)
                                    {
                                        if st.cmplog_queue.len() >= 512 {
                                            break;
                                        }
                                        st.cmplog_queue.push_back((derived, true));
                                    }
                                }
                                let instret_now = local_machine.harts[0].instret;
                                let pending_crash = match &outcome {
                                    FuzzOutcome::Crash {
                                        reason,
                                        cause,
                                        pc,
                                        tval,
                                        ..
                                    } => {
                                        let SharedParallelState {
                                            seen_crashes,
                                            stats,
                                            ..
                                        } = &mut *st;
                                        Self::register_crash_record(
                                            seen_crashes,
                                            stats,
                                            instret_now,
                                            cand_slice,
                                            CrashRecord {
                                                kind_tag: 1,
                                                reason: reason.as_str(),
                                                cause: *cause,
                                                pc: *pc,
                                                tval: *tval,
                                                iter: iter_no,
                                            },
                                        )
                                        .map(|m| (m, 1u8, reason.clone(), *cause, *pc, *tval))
                                    }
                                    FuzzOutcome::Timeout { .. }
                                        if exec_spec.cfg.timeout_as_crash =>
                                    {
                                        let pc = local_machine.harts[0].pc;
                                        let SharedParallelState {
                                            seen_crashes,
                                            stats,
                                            ..
                                        } = &mut *st;
                                        Self::register_crash_record(
                                            seen_crashes,
                                            stats,
                                            instret_now,
                                            cand_slice,
                                            CrashRecord {
                                                kind_tag: 2,
                                                reason: "timeout",
                                                cause: 0,
                                                pc,
                                                tval: 0,
                                                iter: iter_no,
                                            },
                                        )
                                        .map(|m| (m, 2u8, "timeout".to_string(), 0, pc, 0))
                                    }
                                    _ => None,
                                };
                                let hit_limit = exec_spec
                                    .cfg
                                    .iterations
                                    .is_some_and(|l| st.stats.iterations >= l);
                                drop(st);

                                if let Some(idx) = corpus_idx {
                                    if let Some(ref out_dir) = exec_spec.cfg.out_dir {
                                        let _ = fs::write(
                                            out_dir.join("corpus").join(format!("id_{idx:06}.bin")),
                                            cand_slice,
                                        );
                                    }
                                }
                                if let Some((meta_info, kind_tag, reason, cause, pc, tval)) =
                                    pending_crash
                                {
                                    Self::write_crash_bundle_files(
                                        exec_spec,
                                        &local_baseline,
                                        &mut local_machine,
                                        cand_slice,
                                        CrashRecord {
                                            kind_tag,
                                            reason: &reason,
                                            cause,
                                            pc,
                                            tval,
                                            iter: iter_no,
                                        },
                                        &meta_info,
                                    );
                                }
                                if hit_limit {
                                    break;
                                }
                            }
                        }

                        if batch_iters > 0 || batch_dirty > 0 || batch_timeouts > 0 {
                            if let Ok(mut st) = shared_ref.lock() {
                                st.stats.iterations += batch_iters;
                                st.stats.total_dirty_pages_restored += batch_dirty;
                                st.stats.timeouts += batch_timeouts;
                            }
                        }
                    }
                }));
            }
            for h in handles {
                let _ = h.join();
            }
        });

        if let Ok(mut st) = shared.into_inner() {
            self.corpus = st.corpus;
            self.global_cov = st.global_cov;
            self.unique_edges = st.unique_edges;
            self.seen_crashes = st.seen_crashes;
            self.cmplog_queue = st.cmplog_queue;
            let secs = started.elapsed().as_secs_f64().max(1e-6);
            st.stats.elapsed_secs = secs;
            st.stats.execs_per_sec = st.stats.iterations as f64 / secs;
            st.stats.unique_edges = self.unique_edges;
            st.stats.corpus_len = self.corpus.len();
            self.stats = st.stats;
        }
        let _ = self.baseline.restore_machine(machine);
        self.stats.clone()
    }
}

fn prepare_fuzz_corpus(
    initial_seeds: Vec<Vec<u8>>,
    max_input_len: usize,
    out_dir: Option<&Path>,
) -> Result<Vec<Vec<u8>>, String> {
    let mut corpus = Vec::new();
    for seed in initial_seeds {
        if !seed.is_empty() || corpus.is_empty() {
            let mut clipped = seed;
            clipped.truncate(max_input_len.max(1));
            corpus.push(clipped);
        }
    }
    if corpus.is_empty() {
        corpus.push(vec![0u8; 4]);
        corpus.push(b"FERRIS\n".to_vec());
    }
    if let Some(dir) = out_dir {
        fs::create_dir_all(dir.join("corpus"))
            .map_err(|e| format!("failed to create fuzz corpus dir: {e}"))?;
        fs::create_dir_all(dir.join("crashes"))
            .map_err(|e| format!("failed to create fuzz crashes dir: {e}"))?;
        for (idx, seed) in corpus.iter().enumerate() {
            let _ = fs::write(dir.join("corpus").join(format!("seed_{idx:04}.bin")), seed);
        }
    }
    Ok(corpus)
}

#[derive(Clone)]
struct FuzzExecSpec64 {
    cfg: FuzzConfig,
    base_instret: u64,
    base_mtvec: u64,
    base_stvec: u64,
    base_mcause: u64,
    base_scause: u64,
}

impl FuzzExecSpec64 {
    fn inject_input(&self, machine: &mut Machine64, input: &[u8]) {
        if let Some(target_addr) = self.cfg.ram_addr_u64() {
            let mmu_active = (machine.harts[0].csr.satp >> 60) != 0;
            let priv_mode = machine.harts[0].priv_mode;
            let satp = machine.harts[0].csr.satp;
            let mut off = 0usize;
            while off < input.len() {
                let va = target_addr.wrapping_add(off as u64);
                let page_rem = 4096 - ((va & 0xFFF) as usize);
                let chunk = page_rem.min(input.len() - off);
                let pa = if mmu_active {
                    let Some(pa) =
                        machine.harts[0]
                            .mmu
                            .peek_translate(va, priv_mode, satp, &machine.bus.ram)
                    else {
                        break;
                    };
                    pa
                } else {
                    va
                };
                if let Some(ram_off) = pa.checked_sub(RAM_BASE as u64).map(|v| v as usize) {
                    if ram_off < machine.bus.ram.len() {
                        let take = chunk.min(machine.bus.ram.len() - ram_off);
                        machine.bus.ram[ram_off..ram_off + take]
                            .copy_from_slice(&input[off..off + take]);
                        machine.bus.mark_dirty_off(ram_off, take);
                    }
                }
                off += chunk;
            }
            if let Some(r_addr) = self.cfg.addr_reg {
                machine.harts[0].set_reg(r_addr as usize, target_addr);
            }
        }
        if let Some(r_len) = self.cfg.len_reg {
            machine.harts[0].set_reg(r_len as usize, input.len() as u64);
        }
        if self.cfg.inject_uart {
            for &b in input {
                machine.bus.uart.push_rx_byte(b);
            }
        }
    }

    #[inline]
    fn is_crash_cause(&self, cause: u64) -> bool {
        match cause {
            0..=7 => true,
            12 | 13 | 15 => self.cfg.page_fault_crash || self.base_mtvec == 0,
            _ => false,
        }
    }

    fn classify_outcome(&self, machine: &Machine64, steps: u64) -> FuzzOutcome {
        let h = &machine.harts[0];
        if let Some(tohost) = machine.bus.tohost_value64 {
            if tohost == 1 {
                return FuzzOutcome::Ok { steps };
            }
            return FuzzOutcome::Crash {
                reason: format!("tohost_fail({tohost:#x})"),
                cause: tohost as u32,
                pc: h.pc as u32,
                tval: 0,
                steps,
            };
        }
        if let Some(crash_pc) = self.cfg.crash_pc_u64() {
            if h.pc == crash_pc {
                return FuzzOutcome::Crash {
                    reason: "crash_pc".to_string(),
                    cause: h.csr.mcause as u32,
                    pc: h.pc as u32,
                    tval: h.csr.mtval as u32,
                    steps,
                };
            }
        }
        if let Some((kind, addr)) = h.hit_watchpoint {
            return FuzzOutcome::Crash {
                reason: format!("watchpoint_k{kind}"),
                cause: kind as u32,
                pc: h.pc as u32,
                tval: addr as u32,
                steps,
            };
        }
        if self.cfg.trap_crash {
            let mc_diff = h.csr.mcause != self.base_mcause && (h.csr.mcause >> 63) == 0;
            let at_mtvec = h.pc == (self.base_mtvec & !3);
            if mc_diff && at_mtvec && self.is_crash_cause(h.csr.mcause) {
                return FuzzOutcome::Crash {
                    reason: format!("mtrap_{}", cause_name(h.csr.mcause as u32)),
                    cause: h.csr.mcause as u32,
                    pc: h.csr.mepc as u32,
                    tval: h.csr.mtval as u32,
                    steps,
                };
            }
            let sc_diff = h.csr.scause != self.base_scause && (h.csr.scause >> 63) == 0;
            let at_stvec = self.base_stvec != 0 && h.pc == (self.base_stvec & !3);
            if sc_diff && at_stvec && self.is_crash_cause(h.csr.scause) {
                return FuzzOutcome::Crash {
                    reason: format!("strap_{}", cause_name(h.csr.scause as u32)),
                    cause: h.csr.scause as u32,
                    pc: h.csr.sepc as u32,
                    tval: h.csr.stval as u32,
                    steps,
                };
            }
        }
        if let Some(stop_pc) = self.cfg.stop_pc_u64() {
            if h.pc == stop_pc {
                return FuzzOutcome::Ok { steps };
            }
        }
        if h.halted || h.wfi || machine.should_stop() {
            return FuzzOutcome::Ok { steps };
        }
        if steps >= self.cfg.max_steps {
            return FuzzOutcome::Timeout { steps };
        }
        FuzzOutcome::Ok { steps }
    }

    fn execute_iteration(
        &self,
        baseline: &CowSnapshot64,
        machine: &mut Machine64,
        input: &[u8],
    ) -> FuzzOutcome {
        let _ = baseline.restore_machine(machine);
        if let Some(cov) = &mut machine.harts[0].coverage {
            cov.clear();
        }
        machine.harts[0].hit_watchpoint = None;
        self.inject_input(machine, input);
        self.run_guest_only(machine)
    }

    fn run_guest_only(&self, machine: &mut Machine64) -> FuzzOutcome {
        let mut steps = 0u64;
        let stop_pc = self.cfg.stop_pc_u64();
        let crash_pc = self.cfg.crash_pc_u64();
        let fine_pc = stop_pc.is_some() || crash_pc.is_some();

        while steps < self.cfg.max_steps && !machine.should_stop() {
            let h = &machine.harts[0];
            if h.halted || h.wfi || h.hit_watchpoint.is_some() {
                break;
            }
            if let Some(spc) = stop_pc {
                if steps > 0 && h.pc == spc {
                    break;
                }
            }
            if let Some(cpc) = crash_pc {
                if h.pc == cpc {
                    break;
                }
            }
            if self.cfg.trap_crash
                && ((h.csr.mcause != self.base_mcause
                    && (h.csr.mcause >> 63) == 0
                    && h.pc == (self.base_mtvec & !3)
                    && self.is_crash_cause(h.csr.mcause))
                    || (self.base_stvec != 0
                        && h.csr.scause != self.base_scause
                        && (h.csr.scause >> 63) == 0
                        && h.pc == (self.base_stvec & !3)
                        && self.is_crash_cause(h.csr.scause)))
            {
                break;
            }

            if fine_pc {
                machine.step_hart(0);
                machine.bus.clint.tick(1);
                steps += 1;
            } else {
                let rem = (self.cfg.max_steps - steps).min(1024) as usize;
                let ran = machine.harts[0].step_block_batch(&mut machine.bus, rem, true);
                if ran > 0 {
                    steps += ran as u64;
                } else {
                    machine.step_hart(0);
                    machine.bus.clint.tick(1);
                    steps += 1;
                }
            }
        }
        self.classify_outcome(machine, steps)
    }
}

/// Copy-on-Write snapshot-reset micro-fuzzer operating directly on an RV64 `Machine64`.
pub struct FuzzerEngine64 {
    pub cfg: FuzzConfig,
    pub baseline: CowSnapshot64,
    pub corpus: Vec<Vec<u8>>,
    pub global_cov: Vec<u8>,
    pub unique_edges: usize,
    pub stats: FuzzStats,
    seen_crashes: HashSet<(u8, u32, u32)>,
    rng: Rng64,
    exec: FuzzExecSpec64,
    initial_seed_count: usize,
    initial_primed: usize,
    cmplog_queue: VecDeque<(Vec<u8>, bool)>,
    live_started: Option<Instant>,
}

impl FuzzerEngine64 {
    /// Warms up `machine` (if `init_pc` is configured), captures `CowSnapshot64`,
    /// enables 64 KiB `CoverageMap` on hart 0, and initializes output directories.
    pub fn new(
        machine: &mut Machine64,
        cfg: FuzzConfig,
        initial_seeds: Vec<Vec<u8>>,
    ) -> Result<Self, String> {
        if let Some(init_pc) = cfg.init_pc_u64() {
            let mut warmup = 0u64;
            while warmup < 20_000_000 && !machine.should_stop() && machine.harts[0].pc != init_pc {
                machine.step_hart(0);
                machine.bus.clint.tick(1);
                warmup += 1;
            }
            if machine.harts[0].pc != init_pc {
                return Err(format!(
                    "fuzzer --fuzz-init-pc {init_pc:#018x} not reached within {warmup} warmup steps (pc={:#018x})",
                    machine.harts[0].pc
                ));
            }
        }

        if cfg.ram_addr_u64().is_none() && !cfg.inject_uart {
            return Err(
                "specify an input injection sink via --fuzz-ram <addr> and/or --fuzz-uart"
                    .to_string(),
            );
        }

        machine.bus.recorder = ReplayTape::off();
        for h in &mut machine.harts {
            h.coverage = Some(CoverageMap::new());
            h.halted = false;
            h.wfi = false;
        }
        machine.bus.tohost_value64 = None;
        machine.bus.syscon_action = None;

        let baseline = CowSnapshot64::capture_machine(machine);
        let base_instret = machine.harts[0].csr.minstret;
        let base_mtvec = machine.harts[0].csr.mtvec;
        let base_stvec = machine.harts[0].csr.stvec;
        let base_mcause = machine.harts[0].csr.mcause;
        let base_scause = machine.harts[0].csr.scause;

        let corpus = prepare_fuzz_corpus(initial_seeds, cfg.max_input_len, cfg.out_dir.as_deref())?;
        if let Some(ref out_dir) = cfg.out_dir {
            snapshot::save_machine64_snapshot(machine, out_dir.join("baseline.snap"))
                .map_err(|e| format!("failed to save RV64 baseline snapshot: {e}"))?;
        }

        let initial_seed_count = corpus.len();
        let stats = FuzzStats {
            corpus_len: initial_seed_count,
            ..Default::default()
        };
        let rng = Rng64::new(cfg.seed);
        let exec = FuzzExecSpec64 {
            cfg: cfg.clone(),
            base_instret,
            base_mtvec,
            base_stvec,
            base_mcause,
            base_scause,
        };

        Ok(Self {
            cfg,
            baseline,
            corpus,
            global_cov: vec![0u8; COVERAGE_MAP_SIZE],
            unique_edges: 0,
            stats,
            seen_crashes: HashSet::new(),
            rng,
            exec,
            initial_seed_count,
            initial_primed: 0,
            cmplog_queue: VecDeque::new(),
            live_started: None,
        })
    }

    fn absorb_coverage(&mut self, machine: &Machine64) -> bool {
        let Some(cov) = &machine.harts[0].coverage else {
            return false;
        };
        absorb_bitmap(cov, &mut self.global_cov, &mut self.unique_edges)
    }

    fn trace_cmplog_on(
        exec: &FuzzExecSpec64,
        baseline: &CowSnapshot64,
        machine: &mut Machine64,
        seed: &[u8],
    ) -> Vec<CmpLogEntry> {
        machine.harts[0].cmp_log = Some(Box::new(CmpLog::new(256)));
        let _ = exec.execute_iteration(baseline, machine, seed);
        machine.harts[0]
            .cmp_log
            .take()
            .map(|b| b.entries)
            .unwrap_or_default()
    }

    fn enqueue_cmplog_candidates(&mut self, machine: &mut Machine64, seed: &[u8]) {
        if self.cmplog_queue.len() >= 512 {
            return;
        }
        let entries = Self::trace_cmplog_on(&self.exec, &self.baseline, machine, seed);
        self.stats.cmplog_entries += entries.len();
        let _ = self.absorb_coverage(machine);
        self.stats.unique_edges = self.unique_edges;
        for cand in derive_cmplog_candidates(seed, &entries, 48) {
            if self.cmplog_queue.len() >= 512 {
                break;
            }
            self.cmplog_queue.push_back((cand, true));
        }
    }

    fn register_crash_record(
        seen_crashes: &mut HashSet<(u8, u32, u32)>,
        stats: &mut FuzzStats,
        instret: u64,
        input: &[u8],
        info: CrashRecord<'_>,
    ) -> Option<CrashBundleMeta> {
        let CrashRecord {
            kind_tag,
            reason,
            cause,
            pc,
            tval,
            iter,
        } = info;
        stats.total_crashes += 1;
        if !seen_crashes.insert((kind_tag, cause, pc)) {
            return None;
        }
        let id = seen_crashes.len();
        stats.unique_crashes = id;
        let dir_name = format!("crash_{id:04}_{reason}_pc_{pc:08x}")
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                    c
                } else {
                    '_'
                }
            })
            .collect::<String>();
        let input_hex: String = input.iter().take(64).map(|b| format!("{b:02x}")).collect();
        stats.crashes.push(FuzzCrashSummary {
            id,
            dir_name: dir_name.clone(),
            reason: reason.to_string(),
            cause,
            pc,
            tval,
            iter,
            instret,
            input_hex: input_hex.clone(),
        });
        Some(CrashBundleMeta {
            id,
            dir_name,
            instret,
            input_hex,
        })
    }

    fn write_crash_bundle_files(
        exec: &FuzzExecSpec64,
        baseline: &CowSnapshot64,
        machine: &mut Machine64,
        input: &[u8],
        info: CrashRecord<'_>,
        meta_info: &CrashBundleMeta,
    ) {
        let Some(ref out_dir) = exec.cfg.out_dir else {
            return;
        };
        let crash_dir = out_dir.join("crashes").join(&meta_info.dir_name);
        if fs::create_dir_all(&crash_dir).is_err() {
            return;
        }
        let _ = fs::write(crash_dir.join("input.bin"), input);
        let _ = snapshot::save_machine64_snapshot(machine, crash_dir.join("state.snap"));

        let _ = baseline.restore_machine(machine);
        if let Some(cov) = &mut machine.harts[0].coverage {
            cov.clear();
        }
        machine.harts[0].hit_watchpoint = None;
        exec.inject_input(machine, input);
        let _ = snapshot::save_machine64_snapshot(machine, crash_dir.join("seed.snap"));
        machine.bus.recorder = ReplayTape::record();
        let _ = exec.run_guest_only(machine);
        let _ = machine.bus.recorder.save_file(crash_dir.join("repro.rec"));
        machine.bus.recorder = ReplayTape::off();

        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let meta = format!(
            "{{\"id\":{},\"arch\":\"rv64\",\"reason\":\"{}\",\"cause\":{},\"pc\":\"{:#010x}\",\"tval\":\"{:#010x}\",\"iter\":{},\"instret\":{},\"base_instret\":{},\"ts\":{ts},\"input_len\":{},\"input_hex\":\"{}\"}}\n",
            meta_info.id,
            info.reason,
            info.cause,
            info.pc,
            info.tval,
            info.iter,
            meta_info.instret,
            exec.base_instret,
            input.len(),
            meta_info.input_hex,
        );
        let _ = fs::write(crash_dir.join("meta.json"), meta);
    }

    fn save_crash_bundle_with(
        exec: &FuzzExecSpec64,
        baseline: &CowSnapshot64,
        seen_crashes: &mut HashSet<(u8, u32, u32)>,
        stats: &mut FuzzStats,
        machine: &mut Machine64,
        input: &[u8],
        info: CrashRecord<'_>,
    ) {
        let instret = machine.harts[0].csr.minstret;
        if let Some(meta_info) =
            Self::register_crash_record(seen_crashes, stats, instret, input, info)
        {
            Self::write_crash_bundle_files(exec, baseline, machine, input, info, &meta_info);
        }
    }

    fn handle_outcome(
        &mut self,
        machine: &mut Machine64,
        input: &[u8],
        outcome: &FuzzOutcome,
        iter: u64,
    ) {
        match outcome {
            FuzzOutcome::Crash {
                reason,
                cause,
                pc,
                tval,
                ..
            } => {
                Self::save_crash_bundle_with(
                    &self.exec,
                    &self.baseline,
                    &mut self.seen_crashes,
                    &mut self.stats,
                    machine,
                    input,
                    CrashRecord {
                        kind_tag: 1,
                        reason,
                        cause: *cause,
                        pc: *pc,
                        tval: *tval,
                        iter,
                    },
                );
            }
            FuzzOutcome::Timeout { .. } => {
                self.stats.timeouts += 1;
                if self.cfg.timeout_as_crash {
                    let pc = machine.harts[0].pc as u32;
                    Self::save_crash_bundle_with(
                        &self.exec,
                        &self.baseline,
                        &mut self.seen_crashes,
                        &mut self.stats,
                        machine,
                        input,
                        CrashRecord {
                            kind_tag: 2,
                            reason: "timeout",
                            cause: 0,
                            pc,
                            tval: 0,
                            iter,
                        },
                    );
                }
            }
            FuzzOutcome::Ok { .. } => {}
        }
    }

    /// Executes a single deterministic RV64 input (reusing `CowSnapshot64`) without mutation.
    pub fn run_one(&mut self, machine: &mut Machine64, input: &[u8]) -> FuzzOutcome {
        self.stats.total_dirty_pages_restored +=
            CowSnapshot64::dirty_page_count(&machine.bus) as u64;
        let outcome = self.exec.execute_iteration(&self.baseline, machine, input);
        self.stats.iterations += 1;
        if self.absorb_coverage(machine) {
            let idx = self.corpus.len();
            self.corpus.push(input.to_vec());
            self.stats.corpus_len = self.corpus.len();
            self.stats.unique_edges = self.unique_edges;
            if let Some(ref out_dir) = self.cfg.out_dir {
                let _ = fs::write(
                    out_dir.join("corpus").join(format!("id_{idx:06}.bin")),
                    input,
                );
            }
        }
        self.handle_outcome(machine, input, &outcome, self.stats.iterations);
        outcome
    }

    /// Executes up to `burst_iters` RV64 fuzzing iterations with CmpLog & CoW resets.
    pub fn step_burst(
        &mut self,
        machine: &mut Machine64,
        burst_iters: usize,
        abort_flag: Option<&AtomicBool>,
    ) -> bool {
        if self.live_started.is_none() {
            self.live_started = Some(Instant::now());
        }
        let mut candidate = Vec::with_capacity(self.cfg.max_input_len.max(64));
        for _ in 0..burst_iters.max(1) {
            if abort_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
                return false;
            }
            if let Some(limit) = self.cfg.iterations {
                if self.stats.iterations >= limit {
                    return false;
                }
            }

            if self.initial_primed < self.initial_seed_count {
                let seed = self.corpus[self.initial_primed].clone();
                self.initial_primed += 1;
                self.stats.total_dirty_pages_restored +=
                    CowSnapshot64::dirty_page_count(&machine.bus) as u64;
                let outcome = self.exec.execute_iteration(&self.baseline, machine, &seed);
                self.stats.iterations += 1;
                let iter_no = self.stats.iterations;
                self.absorb_coverage(machine);
                self.stats.unique_edges = self.unique_edges;
                self.handle_outcome(machine, &seed, &outcome, iter_no);
                self.enqueue_cmplog_candidates(machine, &seed);
                continue;
            }

            let from_cmplog = if let Some((cand, is_cmp)) = self.cmplog_queue.pop_front() {
                candidate.clear();
                candidate.extend_from_slice(&cand);
                is_cmp
            } else {
                let parent_idx = self.rng.next_usize(self.corpus.len());
                mutate_input(
                    &mut self.rng,
                    &self.corpus[parent_idx],
                    self.cfg.max_input_len,
                    &mut candidate,
                );
                false
            };

            self.stats.total_dirty_pages_restored +=
                CowSnapshot64::dirty_page_count(&machine.bus) as u64;
            let outcome = self
                .exec
                .execute_iteration(&self.baseline, machine, &candidate);
            self.stats.iterations += 1;
            let iter_no = self.stats.iterations;
            let new_cov = self.absorb_coverage(machine);
            let crashed = matches!(outcome, FuzzOutcome::Crash { .. });
            if from_cmplog && (new_cov || crashed) {
                self.stats.cmplog_hits += 1;
            }
            if new_cov {
                let idx = self.corpus.len();
                self.corpus.push(candidate.clone());
                self.stats.corpus_len = self.corpus.len();
                self.stats.unique_edges = self.unique_edges;
                if let Some(ref out_dir) = self.cfg.out_dir {
                    let _ = fs::write(
                        out_dir.join("corpus").join(format!("id_{idx:06}.bin")),
                        &candidate,
                    );
                }
                self.enqueue_cmplog_candidates(machine, &candidate);
            } else {
                self.stats.unique_edges = self.unique_edges;
            }
            self.handle_outcome(machine, &candidate, &outcome, iter_no);
        }
        true
    }

    /// Runs the full RV64 CoW coverage-guided fuzzing loop.
    pub fn run_campaign(
        &mut self,
        machine: &mut Machine64,
        abort_flag: Option<&AtomicBool>,
    ) -> FuzzStats {
        let started = Instant::now();
        self.live_started = Some(started);
        while self.step_burst(machine, 64, abort_flag) {}
        let secs = started.elapsed().as_secs_f64().max(1e-6);
        self.stats.elapsed_secs = secs;
        self.stats.execs_per_sec = self.stats.iterations as f64 / secs;
        self.stats.unique_edges = self.unique_edges;
        self.stats.clone()
    }

    /// Runs multi-core parallel CoW fuzzing for RV64 targets across `jobs` threads (`0` = auto).
    pub fn run_parallel(
        &mut self,
        machine: &mut Machine64,
        jobs: usize,
        abort_flag: Option<&AtomicBool>,
    ) -> FuzzStats {
        let workers = if jobs == 0 {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
        } else {
            jobs
        };
        if workers <= 1 {
            return self.run_campaign(machine, abort_flag);
        }

        let started = Instant::now();
        self.live_started = Some(started);
        while self.initial_primed < self.initial_seed_count {
            if !self.step_burst(machine, 1, abort_flag) {
                break;
            }
        }
        let _ = self.baseline.restore_machine(machine);
        let Ok(base_bytes) = snapshot::encode_machine64_snapshot(machine) else {
            return self.run_campaign(machine, abort_flag);
        };
        let hart_cache_flags: Vec<bool> = machine.harts.iter().map(|h| h.no_cache).collect();
        let ram_len = machine.bus.ram.len();
        let n_harts = machine.harts.len();
        let strict_align = machine.bus.strict_align;

        struct SharedParallel64 {
            corpus: Vec<Vec<u8>>,
            global_cov: Vec<u8>,
            unique_edges: usize,
            seen_crashes: HashSet<(u8, u32, u32)>,
            stats: FuzzStats,
            cmplog_queue: VecDeque<(Vec<u8>, bool)>,
        }

        let shared = Mutex::new(SharedParallel64 {
            corpus: std::mem::take(&mut self.corpus),
            global_cov: std::mem::take(&mut self.global_cov),
            unique_edges: self.unique_edges,
            seen_crashes: std::mem::take(&mut self.seen_crashes),
            stats: std::mem::take(&mut self.stats),
            cmplog_queue: std::mem::take(&mut self.cmplog_queue),
        });

        let exec_spec = &self.exec;
        let baseline_ref = &self.baseline;
        let base_bytes_ref = &base_bytes;
        let cache_flags_ref = &hart_cache_flags;
        let shared_ref = &shared;

        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for wid in 0..workers {
                handles.push(scope.spawn(move || {
                    let mut local_bus =
                        Bus::with_ram_size(ram_len, Uart8250::new_headless(None, None));
                    local_bus.strict_align = strict_align;
                    let mut local_machine = Machine64::new(local_bus, n_harts);
                    if snapshot::load_machine64_snapshot_from(
                        &mut local_machine,
                        Cursor::new(base_bytes_ref),
                    )
                    .is_err()
                    {
                        return;
                    }
                    for (idx, h) in local_machine.harts.iter_mut().enumerate() {
                        h.coverage = Some(CoverageMap::new());
                        h.no_cache = cache_flags_ref.get(idx).copied().unwrap_or(false);
                        h.halted = false;
                        h.wfi = false;
                    }
                    let local_baseline = baseline_ref
                        .capture_with_shared_base(&local_machine.harts, &mut local_machine.bus);
                    let mut local_rng = Rng64::new(
                        exec_spec
                            .cfg
                            .seed
                            .wrapping_add((wid as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                    );
                    let mut local_cov = vec![0u8; COVERAGE_MAP_SIZE];
                    let mut local_edges = 0usize;
                    let mut candidate = Vec::with_capacity(exec_spec.cfg.max_input_len.max(64));

                    loop {
                        if abort_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
                            break;
                        }
                        let (seed_parent, queued_cand) = {
                            let Ok(mut st) = shared_ref.lock() else {
                                break;
                            };
                            if let Some(limit) = exec_spec.cfg.iterations {
                                if st.stats.iterations >= limit {
                                    break;
                                }
                            }
                            if st.unique_edges > local_edges {
                                local_cov.copy_from_slice(&st.global_cov);
                                local_edges = st.unique_edges;
                            }
                            let q = st.cmplog_queue.pop_front();
                            let p = if q.is_none() {
                                let idx = local_rng.next_usize(st.corpus.len());
                                st.corpus[idx].clone()
                            } else {
                                Vec::new()
                            };
                            (p, q)
                        };

                        let mut batch_dirty = 0u64;
                        let mut batch_iters = 0u64;
                        let mut batch_timeouts = 0u64;

                        for sub in 0..32usize {
                            if abort_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
                                break;
                            }
                            let (cand_slice, is_cmplog) = if sub == 0 {
                                if let Some((c, is_cmp)) = queued_cand.as_ref() {
                                    candidate.clear();
                                    candidate.extend_from_slice(c);
                                    (&candidate[..], *is_cmp)
                                } else {
                                    mutate_input(
                                        &mut local_rng,
                                        &seed_parent,
                                        exec_spec.cfg.max_input_len,
                                        &mut candidate,
                                    );
                                    (&candidate[..], false)
                                }
                            } else {
                                mutate_input(
                                    &mut local_rng,
                                    &seed_parent,
                                    exec_spec.cfg.max_input_len,
                                    &mut candidate,
                                );
                                (&candidate[..], false)
                            };

                            batch_dirty +=
                                CowSnapshot64::dirty_page_count(&local_machine.bus) as u64;
                            let outcome = exec_spec.execute_iteration(
                                &local_baseline,
                                &mut local_machine,
                                cand_slice,
                            );
                            batch_iters += 1;

                            let local_new_cov =
                                local_machine.harts[0].coverage.as_ref().is_some_and(|cov| {
                                    absorb_bitmap(cov, &mut local_cov, &mut local_edges)
                                });
                            let is_crash = matches!(outcome, FuzzOutcome::Crash { .. });
                            if let FuzzOutcome::Timeout { .. } = outcome {
                                batch_timeouts += 1;
                            }

                            if local_new_cov
                                || is_crash
                                || (exec_spec.cfg.timeout_as_crash
                                    && matches!(outcome, FuzzOutcome::Timeout { .. }))
                            {
                                let mut traced_entries = Vec::new();
                                if local_new_cov {
                                    traced_entries = Self::trace_cmplog_on(
                                        exec_spec,
                                        &local_baseline,
                                        &mut local_machine,
                                        cand_slice,
                                    );
                                }
                                let Ok(mut st) = shared_ref.lock() else {
                                    break;
                                };
                                st.stats.iterations += batch_iters;
                                st.stats.total_dirty_pages_restored += batch_dirty;
                                st.stats.timeouts += batch_timeouts;
                                batch_iters = 0;
                                batch_dirty = 0;
                                batch_timeouts = 0;
                                let iter_no = st.stats.iterations;

                                let global_new = if let Some(cov) = &local_machine.harts[0].coverage
                                {
                                    let SharedParallel64 {
                                        global_cov,
                                        unique_edges,
                                        ..
                                    } = &mut *st;
                                    absorb_bitmap(cov, global_cov, unique_edges)
                                } else {
                                    false
                                };
                                if is_cmplog && (global_new || is_crash) {
                                    st.stats.cmplog_hits += 1;
                                }
                                let mut corpus_idx = None;
                                if global_new {
                                    let idx = st.corpus.len();
                                    st.corpus.push(cand_slice.to_vec());
                                    st.stats.corpus_len = st.corpus.len();
                                    st.stats.unique_edges = st.unique_edges;
                                    corpus_idx = Some(idx);
                                    st.stats.cmplog_entries += traced_entries.len();
                                    for derived in
                                        derive_cmplog_candidates(cand_slice, &traced_entries, 48)
                                    {
                                        if st.cmplog_queue.len() >= 512 {
                                            break;
                                        }
                                        st.cmplog_queue.push_back((derived, true));
                                    }
                                }
                                let instret_now = local_machine.harts[0].csr.minstret;
                                let pending_crash = match &outcome {
                                    FuzzOutcome::Crash {
                                        reason,
                                        cause,
                                        pc,
                                        tval,
                                        ..
                                    } => {
                                        let SharedParallel64 {
                                            seen_crashes,
                                            stats,
                                            ..
                                        } = &mut *st;
                                        Self::register_crash_record(
                                            seen_crashes,
                                            stats,
                                            instret_now,
                                            cand_slice,
                                            CrashRecord {
                                                kind_tag: 1,
                                                reason: reason.as_str(),
                                                cause: *cause,
                                                pc: *pc,
                                                tval: *tval,
                                                iter: iter_no,
                                            },
                                        )
                                        .map(|m| (m, 1u8, reason.clone(), *cause, *pc, *tval))
                                    }
                                    FuzzOutcome::Timeout { .. }
                                        if exec_spec.cfg.timeout_as_crash =>
                                    {
                                        let pc = local_machine.harts[0].pc as u32;
                                        let SharedParallel64 {
                                            seen_crashes,
                                            stats,
                                            ..
                                        } = &mut *st;
                                        Self::register_crash_record(
                                            seen_crashes,
                                            stats,
                                            instret_now,
                                            cand_slice,
                                            CrashRecord {
                                                kind_tag: 2,
                                                reason: "timeout",
                                                cause: 0,
                                                pc,
                                                tval: 0,
                                                iter: iter_no,
                                            },
                                        )
                                        .map(|m| (m, 2u8, "timeout".to_string(), 0, pc, 0))
                                    }
                                    _ => None,
                                };
                                let hit_limit = exec_spec
                                    .cfg
                                    .iterations
                                    .is_some_and(|l| st.stats.iterations >= l);
                                drop(st);

                                if let Some(idx) = corpus_idx {
                                    if let Some(ref out_dir) = exec_spec.cfg.out_dir {
                                        let _ = fs::write(
                                            out_dir.join("corpus").join(format!("id_{idx:06}.bin")),
                                            cand_slice,
                                        );
                                    }
                                }
                                if let Some((meta_info, kind_tag, reason, cause, pc, tval)) =
                                    pending_crash
                                {
                                    Self::write_crash_bundle_files(
                                        exec_spec,
                                        &local_baseline,
                                        &mut local_machine,
                                        cand_slice,
                                        CrashRecord {
                                            kind_tag,
                                            reason: &reason,
                                            cause,
                                            pc,
                                            tval,
                                            iter: iter_no,
                                        },
                                        &meta_info,
                                    );
                                }
                                if hit_limit {
                                    break;
                                }
                            }
                        }

                        if batch_iters > 0 || batch_dirty > 0 || batch_timeouts > 0 {
                            if let Ok(mut st) = shared_ref.lock() {
                                st.stats.iterations += batch_iters;
                                st.stats.total_dirty_pages_restored += batch_dirty;
                                st.stats.timeouts += batch_timeouts;
                            }
                        }
                    }
                }));
            }
            for h in handles {
                let _ = h.join();
            }
        });

        if let Ok(mut st) = shared.into_inner() {
            self.corpus = st.corpus;
            self.global_cov = st.global_cov;
            self.unique_edges = st.unique_edges;
            self.seen_crashes = st.seen_crashes;
            self.cmplog_queue = st.cmplog_queue;
            let secs = started.elapsed().as_secs_f64().max(1e-6);
            st.stats.elapsed_secs = secs;
            st.stats.execs_per_sec = st.stats.iterations as f64 / secs;
            st.stats.unique_edges = self.unique_edges;
            st.stats.corpus_len = self.corpus.len();
            self.stats = st.stats;
        }
        let _ = self.baseline.restore_machine(machine);
        self.stats.clone()
    }
}

/// Scans a `fuzz-out` directory for saved crash triage bundles (`crashes/*/meta.json`).
pub fn list_crash_bundles(fuzz_dir: &Path) -> Vec<(String, String)> {
    let crashes_dir = if fuzz_dir.file_name().is_some_and(|n| n == "crashes") {
        fuzz_dir.to_path_buf()
    } else {
        fuzz_dir.join("crashes")
    };
    let Ok(entries) = fs::read_dir(&crashes_dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for ent in entries.flatten() {
        let p = ent.path();
        if !p.is_dir() {
            continue;
        }
        let name = ent.file_name().to_string_lossy().into_owned();
        if let Ok(meta) = fs::read_to_string(p.join("meta.json")) {
            out.push((name, meta.trim().to_string()));
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

struct CrashBundleMeta {
    id: usize,
    dir_name: String,
    instret: u64,
    input_hex: String,
}

#[derive(Clone, Copy)]
struct CrashRecord<'a> {
    kind_tag: u8,
    reason: &'a str,
    cause: u32,
    pc: u32,
    tval: u32,
    iter: u64,
}

fn cause_name(cause: u32) -> &'static str {
    match cause {
        0 => "imal",
        1 => "iacc",
        2 => "ill",
        3 => "ebreak",
        4 => "lmal",
        5 => "lacc",
        6 => "smal",
        7 => "sacc",
        12 => "ipf",
        13 => "lpf",
        15 => "spf",
        _ => "trap",
    }
}
