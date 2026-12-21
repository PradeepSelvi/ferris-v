//! Deterministic record/replay tape (`ReplayTape`, `FVREC01`) and time-travel debugger engine.

use std::collections::VecDeque;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::bus::Bus;
use crate::cow_snap::{CowTimeline, CowTimeline64};
use crate::cpu::Hart;
use crate::cpu64::Hart64;

const REPLAY_MAGIC: &[u8; 8] = b"FVREC01\0";

/// Recording or replay operating mode for non-deterministic host I/O sources.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReplayMode {
    #[default]
    Off,
    Record,
    Replay,
}

/// Logical stream cursor saved at each time-travel checkpoint so replay rewinds cleanly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ReplayCursor {
    pub event_idx: usize,
    pub uart_seq: u64,
    pub rtc_seq: u64,
    pub rng_seq: u64,
    pub net_seq: u64,
}

/// Recorded non-deterministic host event injected during execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NonDetEvent {
    UartRx { seq: u64, byte: u8 },
    RtcHostNs { seq: u64, ns: u64 },
    VirtioRng { seq: u64, bytes: Vec<u8> },
    VirtioNetRx { seq: u64, frame: Vec<u8> },
}

/// In-memory deterministic event tape shared across host devices on `Bus`.
#[derive(Debug, Clone, Default)]
pub struct ReplayTape {
    pub mode: ReplayMode,
    pub events: Vec<NonDetEvent>,
    pub event_base_idx: usize,
    pub cursor: ReplayCursor,
}

impl ReplayTape {
    /// Creates an inactive replay tape.
    pub fn off() -> Self {
        Self::default()
    }

    /// Creates a recording tape starting at cursor 0.
    pub fn record() -> Self {
        Self {
            mode: ReplayMode::Record,
            events: Vec::new(),
            event_base_idx: 0,
            cursor: ReplayCursor::default(),
        }
    }

    /// Creates a replay tape preloaded with recorded `events`.
    pub fn replay(events: Vec<NonDetEvent>) -> Self {
        Self {
            mode: ReplayMode::Replay,
            events,
            event_base_idx: 0,
            cursor: ReplayCursor::default(),
        }
    }

    /// Total logical event count including any pruned prefix events.
    #[inline(always)]
    pub fn total_event_count(&self) -> usize {
        self.event_base_idx.saturating_add(self.events.len())
    }

    #[inline(always)]
    fn get_event(&self, abs_idx: usize) -> Option<&NonDetEvent> {
        abs_idx
            .checked_sub(self.event_base_idx)
            .and_then(|rel| self.events.get(rel))
    }

    /// Drops retained events strictly before absolute index `abs_idx` while keeping cursors valid.
    pub fn prune_before(&mut self, abs_idx: usize) {
        if let Some(rel) = abs_idx.checked_sub(self.event_base_idx) {
            let drop_n = rel.min(self.events.len());
            if drop_n > 0 {
                self.events.drain(..drop_n);
                self.event_base_idx += drop_n;
            }
        }
    }

    /// Rewinds read cursors to `cursor` (typically restored from a `TimeTravelEngine` checkpoint).
    #[inline]
    pub fn set_cursor(&mut self, cursor: ReplayCursor) {
        self.cursor = cursor;
    }

    /// Records or replays a non-blocking UART RX poll when the receiver buffer is empty.
    #[inline(always)]
    pub fn on_uart_poll<F>(&mut self, mut poll_live: F) -> Option<u8>
    where
        F: FnMut() -> Option<u8>,
    {
        match self.mode {
            ReplayMode::Off => poll_live(),
            ReplayMode::Record => {
                let seq = self.cursor.uart_seq;
                self.cursor.uart_seq = seq.wrapping_add(1);
                let byte = poll_live();
                if let Some(b) = byte {
                    self.events.push(NonDetEvent::UartRx { seq, byte: b });
                    self.cursor.event_idx = self.total_event_count();
                }
                byte
            }
            ReplayMode::Replay => {
                let seq = self.cursor.uart_seq;
                self.cursor.uart_seq = seq.wrapping_add(1);
                if let Some(NonDetEvent::UartRx { seq: ev_seq, byte }) =
                    self.get_event(self.cursor.event_idx)
                {
                    if *ev_seq == seq {
                        let out = *byte;
                        self.cursor.event_idx += 1;
                        return Some(out);
                    }
                }
                None
            }
        }
    }

    /// Records or replays host wall-clock nanoseconds read by Goldfish RTC.
    #[inline(always)]
    pub fn on_rtc_host_ns<F>(&mut self, mut read_live: F) -> u64
    where
        F: FnMut() -> u64,
    {
        match self.mode {
            ReplayMode::Off => read_live(),
            ReplayMode::Record => {
                let seq = self.cursor.rtc_seq;
                self.cursor.rtc_seq = seq.wrapping_add(1);
                let ns = read_live();
                self.events.push(NonDetEvent::RtcHostNs { seq, ns });
                self.cursor.event_idx = self.total_event_count();
                ns
            }
            ReplayMode::Replay => {
                let seq = self.cursor.rtc_seq;
                self.cursor.rtc_seq = seq.wrapping_add(1);
                if let Some(NonDetEvent::RtcHostNs { seq: ev_seq, ns }) =
                    self.get_event(self.cursor.event_idx)
                {
                    if *ev_seq == seq {
                        let out = *ns;
                        self.cursor.event_idx += 1;
                        return out;
                    }
                }
                for (idx, ev) in self.events.iter().enumerate() {
                    if let NonDetEvent::RtcHostNs { seq: ev_seq, ns } = ev {
                        if *ev_seq == seq {
                            self.cursor.event_idx = self.event_base_idx + idx + 1;
                            return *ns;
                        }
                    }
                }
                0
            }
        }
    }

    /// Records or replays entropy bytes filled for a `virtio-rng` descriptor chain.
    #[inline]
    pub fn on_virtio_rng<F>(&mut self, len: usize, mut fill_live: F) -> Vec<u8>
    where
        F: FnMut(&mut [u8]),
    {
        match self.mode {
            ReplayMode::Off => {
                let mut buf = vec![0u8; len];
                fill_live(&mut buf);
                buf
            }
            ReplayMode::Record => {
                let seq = self.cursor.rng_seq;
                self.cursor.rng_seq = seq.wrapping_add(1);
                let mut buf = vec![0u8; len];
                fill_live(&mut buf);
                self.events.push(NonDetEvent::VirtioRng {
                    seq,
                    bytes: buf.clone(),
                });
                self.cursor.event_idx = self.total_event_count();
                buf
            }
            ReplayMode::Replay => {
                let seq = self.cursor.rng_seq;
                self.cursor.rng_seq = seq.wrapping_add(1);
                if let Some(NonDetEvent::VirtioRng { seq: ev_seq, bytes }) =
                    self.get_event(self.cursor.event_idx)
                {
                    if *ev_seq == seq && bytes.len() == len {
                        let out = bytes.clone();
                        self.cursor.event_idx += 1;
                        return out;
                    }
                }
                vec![0u8; len]
            }
        }
    }

    /// Returns the current `virtio-net` poll sequence index for recording or replaying RX frames.
    #[inline]
    pub fn begin_net_poll(&mut self) -> u64 {
        let seq = self.cursor.net_seq;
        if self.mode != ReplayMode::Off {
            self.cursor.net_seq = seq.wrapping_add(1);
        }
        seq
    }

    /// Records a delivered `virtio-net` RX frame at `seq`.
    #[inline]
    pub fn record_net_rx(&mut self, seq: u64, frame: &[u8]) {
        if self.mode == ReplayMode::Record {
            self.events.push(NonDetEvent::VirtioNetRx {
                seq,
                frame: frame.to_vec(),
            });
            self.cursor.event_idx = self.total_event_count();
        }
    }

    /// Pops the next recorded `virtio-net` RX frame matching `seq`, if any.
    #[inline]
    pub fn next_replay_net_rx(&mut self, seq: u64) -> Option<Vec<u8>> {
        if self.mode != ReplayMode::Replay {
            return None;
        }
        if let Some(NonDetEvent::VirtioNetRx { seq: ev_seq, frame }) =
            self.get_event(self.cursor.event_idx)
        {
            if *ev_seq == seq {
                let out = frame.clone();
                self.cursor.event_idx += 1;
                return Some(out);
            }
        }
        None
    }

    /// Serializes recorded events to `path` (`FVREC01` binary format).
    pub fn save_file<P: AsRef<Path>>(&self, path: P) -> io::Result<()> {
        let file = File::create(path)?;
        let mut w = BufWriter::new(file);
        w.write_all(REPLAY_MAGIC)?;
        w.write_all(&(self.events.len() as u64).to_le_bytes())?;
        for ev in &self.events {
            match ev {
                NonDetEvent::UartRx { seq, byte } => {
                    w.write_all(&[1])?;
                    w.write_all(&seq.to_le_bytes())?;
                    w.write_all(&[*byte])?;
                }
                NonDetEvent::RtcHostNs { seq, ns } => {
                    w.write_all(&[2])?;
                    w.write_all(&seq.to_le_bytes())?;
                    w.write_all(&ns.to_le_bytes())?;
                }
                NonDetEvent::VirtioRng { seq, bytes } => {
                    w.write_all(&[3])?;
                    w.write_all(&seq.to_le_bytes())?;
                    w.write_all(&(bytes.len() as u32).to_le_bytes())?;
                    w.write_all(bytes)?;
                }
                NonDetEvent::VirtioNetRx { seq, frame } => {
                    w.write_all(&[4])?;
                    w.write_all(&seq.to_le_bytes())?;
                    w.write_all(&(frame.len() as u32).to_le_bytes())?;
                    w.write_all(frame)?;
                }
            }
        }
        w.flush()
    }

    /// Loads recorded events from `path` (`FVREC01`) in `ReplayMode::Replay`.
    pub fn load_file<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let file = File::open(path)?;
        let mut r = BufReader::new(file);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != REPLAY_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid replay log magic (expected FVREC01)",
            ));
        }
        let mut len_buf = [0u8; 8];
        r.read_exact(&mut len_buf)?;
        let count = u64::from_le_bytes(len_buf) as usize;
        let mut events = Vec::with_capacity(count.min(65536));
        for _ in 0..count {
            let mut tag = [0u8; 1];
            r.read_exact(&mut tag)?;
            let mut seq_buf = [0u8; 8];
            r.read_exact(&mut seq_buf)?;
            let seq = u64::from_le_bytes(seq_buf);
            let ev = match tag[0] {
                1 => {
                    let mut b = [0u8; 1];
                    r.read_exact(&mut b)?;
                    NonDetEvent::UartRx { seq, byte: b[0] }
                }
                2 => {
                    let mut ns_buf = [0u8; 8];
                    r.read_exact(&mut ns_buf)?;
                    NonDetEvent::RtcHostNs {
                        seq,
                        ns: u64::from_le_bytes(ns_buf),
                    }
                }
                3 => {
                    let mut n_buf = [0u8; 4];
                    r.read_exact(&mut n_buf)?;
                    let n = u32::from_le_bytes(n_buf) as usize;
                    let mut bytes = vec![0u8; n];
                    r.read_exact(&mut bytes)?;
                    NonDetEvent::VirtioRng { seq, bytes }
                }
                4 => {
                    let mut n_buf = [0u8; 4];
                    r.read_exact(&mut n_buf)?;
                    let n = u32::from_le_bytes(n_buf) as usize;
                    let mut frame = vec![0u8; n];
                    r.read_exact(&mut frame)?;
                    NonDetEvent::VirtioNetRx { seq, frame }
                }
                _ => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "Unknown replay event tag",
                    ));
                }
            };
            events.push(ev);
        }
        Ok(Self::replay(events))
    }
}

fn sync_tape_forward(bus: &mut Bus, recorded_max_instret: &mut u64, cur: u64) {
    if cur >= *recorded_max_instret {
        if bus.recorder.mode == ReplayMode::Replay {
            bus.recorder.mode = ReplayMode::Record;
            bus.recorder.cursor.event_idx = bus.recorder.total_event_count();
        }
        *recorded_max_instret = cur;
    } else {
        bus.recorder.mode = ReplayMode::Replay;
    }
}

fn push_cursor_ring(
    cursors: &mut VecDeque<(u64, ReplayCursor)>,
    bus: &mut Bus,
    cur: u64,
    max_checkpoints: usize,
    prune_old_events: bool,
) {
    cursors.push_back((cur, bus.recorder.cursor));
    let mut evicted = false;
    while cursors.len() > max_checkpoints {
        cursors.pop_front();
        evicted = true;
    }
    if evicted && prune_old_events {
        if let Some((_, oldest_cur)) = cursors.front() {
            bus.recorder.prune_before(oldest_cur.event_idx);
        }
    }
}

fn restore_tape_cursor(cursors: &mut VecDeque<(u64, ReplayCursor)>, bus: &mut Bus, restored: u64) {
    while cursors.back().is_some_and(|(ins, _)| *ins > restored) {
        cursors.pop_back();
    }
    if let Some((_, cur)) = cursors.back() {
        bus.recorder.set_cursor(*cur);
    }
    bus.recorder.mode = ReplayMode::Replay;
}

/// Time-travel coordinator pairing an incremental `CowTimeline` with `ReplayTape` cursors.
pub struct TimeTravelEngine {
    timeline: CowTimeline,
    cursors: VecDeque<(u64, ReplayCursor)>,
    max_checkpoints: usize,
    checkpoint_interval: u64,
    last_ckpt_instret: u64,
    pub recorded_max_instret: u64,
    pub prune_old_events: bool,
}

impl TimeTravelEngine {
    /// Initializes time-travel tracking from the current machine state and enables recording.
    pub fn new(
        harts: &[Hart],
        bus: &mut Bus,
        checkpoint_interval: u64,
        max_checkpoints: usize,
    ) -> Self {
        let start_instret = harts.first().map_or(0, |h| h.instret);
        let recorded_max_instret = if bus.recorder.mode == ReplayMode::Replay {
            u64::MAX
        } else {
            start_instret
        };
        if bus.recorder.mode == ReplayMode::Off {
            bus.recorder.mode = ReplayMode::Record;
        }
        let max_ckpts = max_checkpoints.max(2);
        let timeline = CowTimeline::new(harts, bus, max_ckpts);
        let mut cursors = VecDeque::new();
        cursors.push_back((start_instret, bus.recorder.cursor));
        Self {
            timeline,
            cursors,
            max_checkpoints: max_ckpts,
            checkpoint_interval: checkpoint_interval.max(1),
            last_ckpt_instret: start_instret,
            recorded_max_instret,
            prune_old_events: false,
        }
    }

    /// Returns the earliest instret still reachable via reverse execution.
    pub fn oldest_instret(&self) -> u64 {
        self.timeline.oldest_instret().unwrap_or(0)
    }

    /// Returns all checkpoint instrets currently in the rolling buffer.
    pub fn checkpoint_instrets(&self) -> Vec<u64> {
        self.timeline.instrets()
    }

    /// Returns the number of checkpoints currently retained.
    pub fn checkpoint_count(&self) -> usize {
        self.timeline.len()
    }

    /// Adjusts the periodic checkpoint capture interval (steps).
    pub fn set_checkpoint_interval(&mut self, interval: u64) {
        self.checkpoint_interval = interval.max(1);
    }

    /// Syncs `bus.recorder.mode` based on whether we are replaying history or extending the frontier.
    #[inline]
    pub fn sync_mode_for_forward(&mut self, harts: &[Hart], bus: &mut Bus) {
        let cur = harts.first().map_or(0, |h| h.instret);
        sync_tape_forward(bus, &mut self.recorded_max_instret, cur);
    }

    /// Periodically captures a lightweight CoW delta checkpoint during forward recording.
    #[inline]
    pub fn maybe_checkpoint(&mut self, harts: &[Hart], bus: &mut Bus) {
        let cur = harts.first().map_or(0, |h| h.instret);
        if cur > self.recorded_max_instret {
            self.recorded_max_instret = cur;
        }
        // Only capture new checkpoints when at or beyond the latest checkpoint in the ring
        // so forward replay over already-checkpointed history stays consistent.
        let latest = self.timeline.latest().map_or(0, |c| c.instret);
        if cur >= latest && cur.saturating_sub(self.last_ckpt_instret) >= self.checkpoint_interval {
            self.timeline.capture(harts, bus);
            push_cursor_ring(
                &mut self.cursors,
                bus,
                cur,
                self.max_checkpoints,
                self.prune_old_events,
            );
            self.last_ckpt_instret = cur;
        }
    }

    /// Rewinds VM + replay cursor to the latest checkpoint at or before `target_instret`.
    /// Note: any future checkpoints strictly after the restored checkpoint are trimmed from the
    /// CoW undo chain, while `bus.recorder.events` remain intact so deterministic replay works.
    pub fn rewind_to_checkpoint(
        &mut self,
        target_instret: u64,
        harts: &mut [Hart],
        bus: &mut Bus,
    ) -> Option<u64> {
        let restored = self
            .timeline
            .rewind_to_at_or_before(target_instret, harts, bus)?;
        restore_tape_cursor(&mut self.cursors, bus, restored);
        self.last_ckpt_instret = restored;
        Some(restored)
    }

    /// Rewinds the entire machine cleanly to exact instruction `target_instret` (`>= oldest_instret`).
    pub fn seek_exact(&mut self, target_instret: u64, harts: &mut [Hart], bus: &mut Bus) -> bool {
        let Some(ckpt_ins) = self.rewind_to_checkpoint(target_instret, harts, bus) else {
            return false;
        };
        if target_instret <= ckpt_ins {
            self.sync_mode_for_forward(harts, bus);
            return true;
        }
        let target_hart_id = 0usize;
        let smp = harts.len() > 1;
        let max_guard = target_instret
            .saturating_sub(ckpt_ins)
            .saturating_mul(4)
            .saturating_add(1024);
        let mut guard = 0u64;
        while harts[target_hart_id].instret < target_instret
            && !harts[target_hart_id].halted
            && !harts[target_hart_id].wfi
            && (harts[target_hart_id].csr.mcountinhibit & 0x4) == 0
            && bus.tohost_value.is_none()
            && guard < max_guard
        {
            guard += 1;
            if smp {
                for (h, hart) in harts.iter_mut().enumerate() {
                    hart.step_with(bus, false);
                    if bus.smp_reservations[h].is_none() {
                        hart.reservation = None;
                    }
                }
                bus.clint.tick(1);
            } else {
                let gap = target_instret - harts[0].instret;
                let max_b = gap.min(self.checkpoint_interval).min(4096) as usize;
                let ran = if max_b >= 2 {
                    harts[0].step_block_batch(bus, max_b, true)
                } else {
                    0
                };
                if ran == 0 {
                    harts[0].step_with(bus, true);
                }
            }
            self.maybe_checkpoint(harts, bus);
        }
        self.sync_mode_for_forward(harts, bus);
        harts[target_hart_id].instret == target_instret
    }
}

/// Time-travel coordinator for RV64 `Hart64` instances pairing `CowTimeline64` + `ReplayTape`.
pub struct TimeTravelEngine64 {
    timeline: CowTimeline64,
    cursors: VecDeque<(u64, ReplayCursor)>,
    max_checkpoints: usize,
    checkpoint_interval: u64,
    last_ckpt_instret: u64,
    pub recorded_max_instret: u64,
    pub prune_old_events: bool,
}

impl TimeTravelEngine64 {
    /// Initializes RV64 time-travel tracking from current state and enables recording.
    pub fn new(
        harts: &[Hart64],
        bus: &mut Bus,
        checkpoint_interval: u64,
        max_checkpoints: usize,
    ) -> Self {
        let start_instret = harts.first().map_or(0, |h| h.csr.minstret);
        let recorded_max_instret = if bus.recorder.mode == ReplayMode::Replay {
            u64::MAX
        } else {
            start_instret
        };
        if bus.recorder.mode == ReplayMode::Off {
            bus.recorder.mode = ReplayMode::Record;
        }
        let max_ckpts = max_checkpoints.max(2);
        let timeline = CowTimeline64::new(harts, bus, max_ckpts);
        let mut cursors = VecDeque::new();
        cursors.push_back((start_instret, bus.recorder.cursor));
        Self {
            timeline,
            cursors,
            max_checkpoints: max_ckpts,
            checkpoint_interval: checkpoint_interval.max(1),
            last_ckpt_instret: start_instret,
            recorded_max_instret,
            prune_old_events: false,
        }
    }

    pub fn oldest_instret(&self) -> u64 {
        self.timeline.oldest_instret().unwrap_or(0)
    }

    pub fn checkpoint_instrets(&self) -> Vec<u64> {
        self.timeline.instrets()
    }

    pub fn checkpoint_count(&self) -> usize {
        self.timeline.len()
    }

    pub fn set_checkpoint_interval(&mut self, interval: u64) {
        self.checkpoint_interval = interval.max(1);
    }

    #[inline]
    pub fn sync_mode_for_forward(&mut self, harts: &[Hart64], bus: &mut Bus) {
        let cur = harts.first().map_or(0, |h| h.csr.minstret);
        sync_tape_forward(bus, &mut self.recorded_max_instret, cur);
    }

    #[inline]
    pub fn maybe_checkpoint(&mut self, harts: &[Hart64], bus: &mut Bus) {
        let cur = harts.first().map_or(0, |h| h.csr.minstret);
        if cur > self.recorded_max_instret {
            self.recorded_max_instret = cur;
        }
        let latest = self.timeline.latest().map_or(0, |c| c.instret);
        if cur >= latest && cur.saturating_sub(self.last_ckpt_instret) >= self.checkpoint_interval {
            self.timeline.capture(harts, bus);
            push_cursor_ring(
                &mut self.cursors,
                bus,
                cur,
                self.max_checkpoints,
                self.prune_old_events,
            );
            self.last_ckpt_instret = cur;
        }
    }

    pub fn rewind_to_checkpoint(
        &mut self,
        target_instret: u64,
        harts: &mut [Hart64],
        bus: &mut Bus,
    ) -> Option<u64> {
        let restored = self
            .timeline
            .rewind_to_at_or_before(target_instret, harts, bus)?;
        restore_tape_cursor(&mut self.cursors, bus, restored);
        self.last_ckpt_instret = restored;
        Some(restored)
    }

    /// Rewinds an RV64 machine cleanly to exact instruction `target_instret`.
    pub fn seek_exact(&mut self, target_instret: u64, harts: &mut [Hart64], bus: &mut Bus) -> bool {
        let Some(ckpt_ins) = self.rewind_to_checkpoint(target_instret, harts, bus) else {
            return false;
        };
        if target_instret <= ckpt_ins {
            self.sync_mode_for_forward(harts, bus);
            return true;
        }
        let smp = harts.len() > 1;
        let max_guard = target_instret
            .saturating_sub(ckpt_ins)
            .saturating_mul(4)
            .saturating_add(1024);
        let mut guard = 0u64;
        while harts[0].csr.minstret < target_instret
            && !harts[0].halted
            && !harts[0].wfi
            && (harts[0].csr.mcountinhibit & 0x4) == 0
            && bus.tohost_value64.is_none()
            && guard < max_guard
        {
            guard += 1;
            if smp {
                for (h, hart) in harts.iter_mut().enumerate() {
                    hart.step_with(bus, false);
                    if bus.smp_reservations64[h].is_none() {
                        hart.reservation = None;
                    }
                }
                bus.clint.tick(1);
            } else {
                let gap = target_instret - harts[0].csr.minstret;
                let max_b = gap.min(self.checkpoint_interval).min(4096) as usize;
                let ran = if max_b >= 2 {
                    harts[0].step_block_batch(bus, max_b, true)
                } else {
                    0
                };
                if ran == 0 {
                    harts[0].step_with(bus, true);
                }
            }
            self.maybe_checkpoint(harts, bus);
        }
        self.sync_mode_for_forward(harts, bus);
        harts[0].csr.minstret == target_instret
    }
}
