//! Built-in Copy-on-Write Snapshot-Reset Micro-Fuzzer (`ferris-v fuzz`).
//!
//! Combines:
//! - Phase 14 `CowSnapshot` microsecond dirty-page RAM/device resets
//! - Phase 13 `CoverageMap` 64 KiB AFL-style branch-edge feedback
//! - Phase 16 `ReplayTape` deterministic crash reproduction (`repro.rec`) + `FVSNAP03` (`state.snap`)

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::bus::RAM_BASE;
use crate::cow_snap::CowSnapshot;
use crate::cpu::Machine;
use crate::ext::{CoverageMap, COVERAGE_MAP_SIZE};
use crate::replay::ReplayTape;
use crate::snapshot;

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
                let pos = rng.next_usize(buf.len() - del_len);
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

/// Configuration for `FuzzerEngine`.
#[derive(Debug, Clone)]
pub struct FuzzConfig {
    pub ram_addr: Option<u32>,
    pub addr_reg: Option<u8>,
    pub len_reg: Option<u8>,
    pub inject_uart: bool,
    pub max_input_len: usize,
    pub init_pc: Option<u32>,
    pub stop_pc: Option<u32>,
    pub crash_pc: Option<u32>,
    pub trap_crash: bool,
    pub page_fault_crash: bool,
    pub timeout_as_crash: bool,
    pub max_steps: u64,
    pub iterations: Option<u64>,
    pub seed: u64,
    pub out_dir: Option<PathBuf>,
}

impl Default for FuzzConfig {
    fn default() -> Self {
        Self {
            ram_addr: None,
            addr_reg: None,
            len_reg: None,
            inject_uart: false,
            max_input_len: 4096,
            init_pc: None,
            stop_pc: None,
            crash_pc: None,
            trap_crash: true,
            page_fault_crash: false,
            timeout_as_crash: false,
            max_steps: 50_000,
            iterations: None,
            seed: 0x5EED_F00D_CAFE_BABEu64,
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
    pub crashes: Vec<FuzzCrashSummary>,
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
    base_instret: u64,
    base_mtvec: u32,
    base_stvec: u32,
    base_mcause: u32,
    base_scause: u32,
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

        let corpus_len = corpus.len();
        let stats = FuzzStats {
            corpus_len,
            ..Default::default()
        };
        let rng = Rng64::new(cfg.seed);

        Ok(Self {
            cfg,
            baseline,
            corpus,
            global_cov: vec![0u8; COVERAGE_MAP_SIZE],
            unique_edges: 0,
            stats,
            seen_crashes: HashSet::new(),
            rng,
            base_instret,
            base_mtvec,
            base_stvec,
            base_mcause,
            base_scause,
        })
    }

    fn inject_input(&self, machine: &mut Machine, input: &[u8]) {
        if let Some(target_addr) = self.cfg.ram_addr {
            let hart = &machine.harts[0];
            let mmu_active = (hart.csr.satp >> 31) != 0;
            for (off, &byte) in input.iter().enumerate() {
                let va = target_addr.wrapping_add(off as u32);
                let pa = if mmu_active {
                    hart.mmu
                        .peek_translate(va, hart.priv_mode, hart.csr.satp, &machine.bus.ram)
                        .unwrap_or(va)
                } else {
                    va
                };
                if let Some(ram_off) = pa.checked_sub(RAM_BASE).map(|v| v as usize) {
                    if ram_off < machine.bus.ram.len() {
                        machine.bus.ram[ram_off] = byte;
                        machine.bus.mark_dirty_off(ram_off, 1);
                    }
                }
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

    #[inline]
    fn is_crash_cause(&self, cause: u32) -> bool {
        match cause {
            0..=7 => true,
            12 | 13 | 15 => self.cfg.page_fault_crash || self.base_mtvec == 0,
            _ => false,
        }
    }

    fn execute_iteration(&self, machine: &mut Machine, input: &[u8]) -> FuzzOutcome {
        let _ = self.baseline.restore_machine(machine);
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
            if h.halted || h.wfi {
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

    fn absorb_coverage(&mut self, machine: &Machine) -> bool {
        let Some(cov) = &machine.harts[0].coverage else {
            return false;
        };
        let mut improved = false;
        // Scan 64 KiB coverage bitmap in 8-byte aligned chunks skipping untouched regions cleanly.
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
                    let slot = &mut self.global_cov[base + k];
                    if bucket > *slot {
                        if *slot == 0 {
                            self.unique_edges += 1;
                        }
                        *slot = bucket;
                        improved = true;
                    }
                }
            }
        }
        improved
    }

    fn save_crash_bundle(&mut self, machine: &mut Machine, input: &[u8], info: CrashRecord<'_>) {
        let CrashRecord {
            kind_tag,
            reason,
            cause,
            pc,
            tval,
            iter,
        } = info;
        self.stats.total_crashes += 1;
        if !self.seen_crashes.insert((kind_tag, cause, pc)) {
            return;
        }
        let id = self.seen_crashes.len();
        self.stats.unique_crashes = id;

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

        let instret = machine.harts[0].instret;
        let input_hex: String = input.iter().take(64).map(|b| format!("{b:02x}")).collect();
        self.stats.crashes.push(FuzzCrashSummary {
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

        let Some(ref out_dir) = self.cfg.out_dir else {
            return;
        };
        let crash_dir = out_dir.join("crashes").join(&dir_name);
        if fs::create_dir_all(&crash_dir).is_err() {
            return;
        }
        let _ = fs::write(crash_dir.join("input.bin"), input);
        let _ = snapshot::save_machine_snapshot(machine, crash_dir.join("state.snap"));

        // Capture `seed.snap` (baseline + injected input at step 0) and record `repro.rec`.
        let _ = self.baseline.restore_machine(machine);
        if let Some(cov) = &mut machine.harts[0].coverage {
            cov.clear();
        }
        machine.harts[0].hit_watchpoint = None;
        self.inject_input(machine, input);
        let _ = snapshot::save_machine_snapshot(machine, crash_dir.join("seed.snap"));
        machine.bus.recorder = ReplayTape::record();
        let _ = self.run_guest_only(machine);
        let _ = machine.bus.recorder.save_file(crash_dir.join("repro.rec"));
        machine.bus.recorder = ReplayTape::off();

        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let meta = format!(
            "{{\"id\":{id},\"reason\":\"{reason}\",\"cause\":{cause},\"pc\":\"{pc:#010x}\",\"tval\":\"{tval:#010x}\",\"iter\":{iter},\"instret\":{instret},\"base_instret\":{},\"ts\":{ts},\"input_len\":{},\"input_hex\":\"{input_hex}\"}}\n",
            self.base_instret,
            input.len(),
        );
        let _ = fs::write(crash_dir.join("meta.json"), meta);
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

    /// Runs the full CoW coverage-guided fuzzing loop until `cfg.iterations` completes
    /// or `abort_flag` is signaled (e.g., Ctrl+C).
    pub fn run_campaign(
        &mut self,
        machine: &mut Machine,
        abort_flag: Option<&std::sync::atomic::AtomicBool>,
    ) -> FuzzStats {
        let started = Instant::now();
        let mut candidate = Vec::with_capacity(self.cfg.max_input_len.max(64));

        // First run all initial seeds to establish baseline edge map.
        let seed_count = self.corpus.len();
        for s_idx in 0..seed_count {
            if abort_flag.is_some_and(|f| f.load(std::sync::atomic::Ordering::Relaxed)) {
                break;
            }
            if let Some(limit) = self.cfg.iterations {
                if self.stats.iterations >= limit {
                    break;
                }
            }
            let seed = self.corpus[s_idx].clone();
            let dirty_before = CowSnapshot::dirty_page_count(&machine.bus) as u64;
            self.stats.total_dirty_pages_restored += dirty_before;
            let outcome = self.execute_iteration(machine, &seed);
            self.stats.iterations += 1;
            self.absorb_coverage(machine);
            self.stats.unique_edges = self.unique_edges;
            self.handle_outcome(machine, &seed, &outcome, self.stats.iterations);
        }

        loop {
            if abort_flag.is_some_and(|f| f.load(std::sync::atomic::Ordering::Relaxed)) {
                break;
            }
            if let Some(limit) = self.cfg.iterations {
                if self.stats.iterations >= limit {
                    break;
                }
            }
            let parent_idx = self.rng.next_usize(self.corpus.len());
            mutate_input(
                &mut self.rng,
                &self.corpus[parent_idx],
                self.cfg.max_input_len,
                &mut candidate,
            );
            let dirty_before = CowSnapshot::dirty_page_count(&machine.bus) as u64;
            self.stats.total_dirty_pages_restored += dirty_before;
            let outcome = self.execute_iteration(machine, &candidate);
            self.stats.iterations += 1;
            let iter_no = self.stats.iterations;
            let new_cov = self.absorb_coverage(machine);
            if new_cov {
                self.record_corpus_entry(&candidate);
            } else {
                self.stats.unique_edges = self.unique_edges;
            }
            self.handle_outcome(machine, &candidate, &outcome, iter_no);
        }

        let secs = started.elapsed().as_secs_f64().max(1e-6);
        self.stats.elapsed_secs = secs;
        self.stats.execs_per_sec = self.stats.iterations as f64 / secs;
        self.stats.unique_edges = self.unique_edges;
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
