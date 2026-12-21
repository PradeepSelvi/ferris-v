//! Lightweight live call-stack and PC cycle/instruction profiler with Flamegraph export.
//!
//! Tracks shadow call frames on `JAL`/`JALR` link calls and aggregates folded stack samples
//! purely by integer `u64` addresses during execution, resolving ELF symbols lazily on export.

use std::collections::HashMap;

use crate::elf::{resolve_symbol, ElfSymbol};

const MAX_CALL_STACK_DEPTH: usize = 64;
const MAX_UNIQUE_PCS: usize = 32_768;
const MAX_UNIQUE_STACKS: usize = 16_384;

/// Control-flow transition kind reported by the hart to `CallProfiler`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProfFlow {
    Step,
    Call { callee: u64 },
    Ret,
}

/// Top self-time PC/function entry returned to CLI stats or Web UI.
#[derive(Debug, Clone)]
pub struct HotspotEntry {
    pub addr: u64,
    pub name: String,
    pub samples: u64,
    pub pct: f64,
}

/// Flattened rectangle node for rendering an interactive HTML/SVG Flamegraph.
#[derive(Debug, Clone)]
pub struct FlameNode {
    pub depth: usize,
    pub x0: f64,
    pub width: f64,
    pub addr: u64,
    pub name: String,
    pub samples: u64,
}

/// Per-hart call-stack & hotspot instruction profiler.
#[derive(Clone)]
pub struct CallProfiler {
    pub total_samples: u64,
    pub steps_seen: u64,
    pub sample_stride: u64,
    stride_rem: u64,
    call_stack: Vec<u64>,
    self_counts: HashMap<u64, u64>,
    stack_counts: HashMap<Vec<u64>, u64>,
    entry_pc: u64,
}

impl Default for CallProfiler {
    fn default() -> Self {
        Self::new(1)
    }
}

impl CallProfiler {
    /// Creates a new profiler sampling every `sample_stride.max(1)` executed instructions.
    pub fn new(sample_stride: u64) -> Self {
        Self {
            total_samples: 0,
            steps_seen: 0,
            sample_stride: sample_stride.max(1),
            stride_rem: 1,
            call_stack: Vec::with_capacity(MAX_CALL_STACK_DEPTH),
            self_counts: HashMap::with_capacity(1024),
            stack_counts: HashMap::with_capacity(1024),
            entry_pc: 0,
        }
    }

    /// Resets collected samples and call stack while preserving sample stride.
    pub fn clear(&mut self) {
        self.total_samples = 0;
        self.steps_seen = 0;
        self.stride_rem = 1;
        self.call_stack.clear();
        self.self_counts.clear();
        self.stack_counts.clear();
        self.entry_pc = 0;
    }

    /// Records an executed instruction at `pc` with control-flow hint `flow`.
    #[inline]
    pub fn record(&mut self, pc: u64, flow: ProfFlow) {
        if self.entry_pc == 0 {
            self.entry_pc = pc;
            self.call_stack.push(pc);
        }
        self.steps_seen = self.steps_seen.wrapping_add(1);
        if self.stride_rem <= 1 {
            self.stride_rem = self.sample_stride;
            self.total_samples = self.total_samples.saturating_add(1);
            if let Some(cnt) = self.self_counts.get_mut(&pc) {
                *cnt += 1;
            } else if self.self_counts.len() < MAX_UNIQUE_PCS {
                self.self_counts.insert(pc, 1);
            }

            if let Some(cnt) = self.stack_counts.get_mut(&self.call_stack) {
                *cnt += 1;
            } else if self.stack_counts.len() < MAX_UNIQUE_STACKS {
                let mut key = self.call_stack.clone();
                if key.is_empty() {
                    key.push(pc);
                }
                self.stack_counts.insert(key, 1);
            }
        } else {
            self.stride_rem -= 1;
        }

        match flow {
            ProfFlow::Step => {}
            ProfFlow::Call { callee } => {
                if self.call_stack.len() < MAX_CALL_STACK_DEPTH {
                    self.call_stack.push(callee);
                }
            }
            ProfFlow::Ret => {
                if self.call_stack.len() > 1 {
                    self.call_stack.pop();
                }
            }
        }
    }

    /// Resolves `addr` to a function label (ELF symbol name or hex PC).
    pub fn label_for_addr(syms: &[ElfSymbol], addr: u64) -> (String, u64) {
        if let Ok(addr32) = u32::try_from(addr) {
            if let Some((name, _off, base)) = resolve_symbol(syms, addr32) {
                return (name.to_string(), base as u64);
            }
            (format!("{addr32:#010x}"), addr)
        } else {
            (format!("{addr:#018x}"), addr)
        }
    }

    /// Returns top `limit` self-time hotspots sorted descending by sample count.
    /// When `syms` is non-empty, instructions sharing the same function symbol are merged.
    pub fn top_hotspots(&self, syms: &[ElfSymbol], limit: usize) -> Vec<HotspotEntry> {
        if self.total_samples == 0 || limit == 0 {
            return Vec::new();
        }
        let mut merged: HashMap<(u64, String), u64> = HashMap::new();
        for (&pc, &cnt) in &self.self_counts {
            let (name, base) = Self::label_for_addr(syms, pc);
            *merged.entry((base, name)).or_insert(0) += cnt;
        }
        let mut entries: Vec<HotspotEntry> = merged
            .into_iter()
            .map(|((addr, name), samples)| HotspotEntry {
                addr,
                name,
                samples,
                pct: (samples as f64 * 100.0) / (self.total_samples.max(1) as f64),
            })
            .collect();
        entries.sort_by(|a, b| b.samples.cmp(&a.samples).then_with(|| a.addr.cmp(&b.addr)));
        entries.truncate(limit);
        entries
    }

    /// Exports folded stack traces (`frame1;frame2;leaf count`) compatible with `flamegraph.pl` / `speedscope`.
    pub fn export_folded(&self, syms: &[ElfSymbol]) -> String {
        let mut agg: HashMap<String, u64> = HashMap::new();
        for (stack, &cnt) in &self.stack_counts {
            let mut key = String::with_capacity(stack.len() * 16);
            for (i, &addr) in stack.iter().enumerate() {
                if i > 0 {
                    key.push(';');
                }
                let (label, _) = Self::label_for_addr(syms, addr);
                key.push_str(&label);
            }
            *agg.entry(key).or_insert(0) += cnt;
        }
        let mut lines: Vec<(String, u64)> = agg.into_iter().collect();
        lines.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut out = String::new();
        for (stack, cnt) in lines {
            out.push_str(&format!("{stack} {cnt}\n"));
        }
        out
    }

    /// Builds normalized flamegraph rectangle rows grouped by resolved call-stack paths.
    pub fn build_flame_nodes(&self, syms: &[ElfSymbol], min_pct: f64) -> Vec<FlameNode> {
        if self.total_samples == 0 {
            return Vec::new();
        }
        #[derive(Default)]
        struct TrieNode {
            addr: u64,
            total: u64,
            children: HashMap<String, TrieNode>,
        }

        let mut root = TrieNode::default();
        for (stack, &cnt) in &self.stack_counts {
            root.total += cnt;
            let mut cur = &mut root;
            for &addr in stack {
                let (label, base) = Self::label_for_addr(syms, addr);
                let child = cur.children.entry(label).or_insert_with(|| TrieNode {
                    addr: base,
                    total: 0,
                    children: HashMap::new(),
                });
                child.total += cnt;
                cur = child;
            }
        }

        fn flatten(
            node: &TrieNode,
            depth: usize,
            x0: f64,
            total_root: f64,
            min_pct: f64,
            out: &mut Vec<FlameNode>,
        ) {
            let mut kids: Vec<(&String, &TrieNode)> = node.children.iter().collect();
            kids.sort_by(|a, b| a.0.cmp(b.0));
            let mut cursor = x0;
            for (name, child) in kids {
                let width = (child.total as f64 * 100.0) / total_root;
                if width >= min_pct {
                    out.push(FlameNode {
                        depth,
                        x0: cursor,
                        width,
                        addr: child.addr,
                        name: name.clone(),
                        samples: child.total,
                    });
                    flatten(child, depth + 1, cursor, total_root, min_pct, out);
                }
                cursor += width;
            }
        }

        let mut nodes = Vec::new();
        flatten(
            &root,
            0,
            0.0,
            self.total_samples.max(1) as f64,
            min_pct,
            &mut nodes,
        );
        nodes.truncate(256);
        nodes
    }
}
