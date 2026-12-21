//! Zero-dependency HTTP/1.1 Live Visual Inspector UI (`--ui <host:port>`).
//!
//! Serves a self-contained single-page application (`src/ui.html`) over TCP and exposes
//! low-overhead mailbox snapshots/commands across registers, CSRs, Sv32 PTE walks, PMP,
//! disassembly, memory patching, data watchpoints, CoW resets, coverage, serial UART console,
//! and time-travel (`bs` / `bc` / scrubber seek).

use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crate::bus::RAM_BASE;
use crate::cow_snap::{CowSnapshot, CowSnapshot64};
use crate::cpu::{Cpu, Hart, Machine, Watchpoint, PRIV_MACHINE, PRIV_SUPERVISOR};
use crate::cpu64::{Machine64, Watchpoint64};
use crate::csr64::{MISA_BIT_C, MISA_BIT_D, MISA_BIT_F, SATP64_ASID_SHIFT, SATP64_MODE_SHIFT};
use crate::disasm;
use crate::ext::{CoverageMap, COVERAGE_MAP_SIZE};
use crate::fuzz;
use crate::profile::CallProfiler;
use crate::replay::{ReplayMode, ReplayTape, TimeTravelEngine, TimeTravelEngine64};
use crate::rvc;
use crate::snapshot;
use crate::uart::UiUartTap;

const INDEX_HTML: &str = include_str!("ui.html");
const COARSE_TT_INTERVAL: u64 = 262_144;
const DENSE_TT_INTERVAL: u64 = 128;
const MAX_UI_CLIENTS: usize = 64;
const MAX_HTTP_LINE: usize = 8192;
const MAX_HTTP_HEADERS: usize = 64;

struct ClientSlot(Arc<AtomicUsize>);
impl Drop for ClientSlot {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

fn spawn_ui_client(
    active: &Arc<AtomicUsize>,
    stream: TcpStream,
    hub: Arc<UiMailbox>,
    tap: Arc<UiUartTap>,
    shut: Arc<AtomicBool>,
) {
    let cur = active.load(Ordering::Acquire);
    if cur >= MAX_UI_CLIENTS {
        return;
    }
    active.fetch_add(1, Ordering::AcqRel);
    let slot = ClientSlot(Arc::clone(active));
    thread::spawn(move || {
        let _guard = slot;
        let _ = handle_http_client(stream, &hub, &tap, &shut);
    });
}

fn is_safe_snap_path(path: &str) -> bool {
    !path.is_empty()
        && path.ends_with(".snap")
        && !Path::new(path)
            .components()
            .any(|c| matches!(c, std::path::Component::ParentDir))
}

/// Control commands dispatched from the browser UI to the emulator loop.
#[derive(Debug, Clone)]
pub enum UiCommand {
    Run,
    Pause,
    Step(usize),
    RunTo(u32),
    ReverseStep(usize),
    ReverseContinue,
    Seek(u64),
    CowCapture,
    CowRestore,
    BpToggle(u32),
    BpClear,
    AddWatchpoint {
        addr: u32,
        len: u32,
        kind: u8,
    },
    ClearWatchpoints,
    ToggleCoverage,
    ToggleProfiler,
    ClearProfiler,
    ToggleBlockCache,
    FuzzStart {
        ram_addr: Option<u32>,
        addr_reg: Option<u8>,
        len_reg: Option<u8>,
        inject_uart: Option<bool>,
        stop_pc: Option<u32>,
        crash_pc: Option<u32>,
        max_steps: Option<u64>,
        seed_hex: Option<String>,
    },
    FuzzStop,
    LoadCrash {
        dir: String,
        mode: String,
    },
    SelectHart(usize),
    SetReg {
        reg: u32,
        val: u32,
    },
    WriteMem {
        addr: u32,
        bytes: Vec<u8>,
        virt: bool,
    },
    InputKey {
        code: u16,
        down: bool,
    },
    InputMouse {
        dx: i32,
        dy: i32,
        btn: Option<(u16, bool)>,
    },
    SaveSnapshot(String),
    Quit,
}

#[derive(Debug, Clone)]
struct FrameReply {
    enabled: bool,
    width: u32,
    height: u32,
    seq: u64,
    frames: u64,
    rgba: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct StateQuery {
    uart_from: u64,
    client_ver: u64,
    cid: u64,
    delta: bool,
    mem_addr: u32,
    mem_len: usize,
    mem_virt: bool,
    disasm_addr: Option<u32>,
    disasm_virt: bool,
}

enum QueryPayload {
    State {
        query: StateQuery,
        reply: Sender<String>,
    },
    ProfileFolded {
        reply: Sender<String>,
    },
    Snapshot {
        reply: Sender<io::Result<Vec<u8>>>,
    },
    Framebuffer {
        last_seq: u64,
        reply: Sender<FrameReply>,
    },
}

struct CmdEnvelope {
    cmd: UiCommand,
    ack: Sender<()>,
}

#[derive(Default)]
struct MailboxInner {
    cmds: VecDeque<CmdEnvelope>,
    queries: VecDeque<QueryPayload>,
}

struct UiMailbox {
    has_work: AtomicBool,
    live_ver: AtomicU64,
    inner: Mutex<MailboxInner>,
    wake: Condvar,
}

impl UiMailbox {
    fn new() -> Self {
        Self {
            has_work: AtomicBool::new(false),
            live_ver: AtomicU64::new(1),
            inner: Mutex::new(MailboxInner::default()),
            wake: Condvar::new(),
        }
    }

    fn send_cmd(&self, cmd: UiCommand) {
        let (ack, rx) = mpsc::channel();
        if let Ok(mut g) = self.inner.lock() {
            g.cmds.push_back(CmdEnvelope { cmd, ack });
            self.has_work.store(true, Ordering::Release);
            self.wake.notify_all();
        }
        let _ = rx.recv_timeout(Duration::from_secs(2));
    }

    fn query_state(&self, query: StateQuery) -> String {
        let (reply, rx) = mpsc::channel();
        if let Ok(mut g) = self.inner.lock() {
            g.queries.push_back(QueryPayload::State { query, reply });
            self.has_work.store(true, Ordering::Release);
            self.wake.notify_all();
        }
        rx.recv_timeout(Duration::from_secs(2))
            .unwrap_or_else(|_| "{\"error\":\"timeout\"}".to_string())
    }

    fn query_profile_folded(&self) -> String {
        let (reply, rx) = mpsc::channel();
        if let Ok(mut g) = self.inner.lock() {
            g.queries.push_back(QueryPayload::ProfileFolded { reply });
            self.has_work.store(true, Ordering::Release);
            self.wake.notify_all();
        }
        rx.recv_timeout(Duration::from_secs(2)).unwrap_or_default()
    }

    fn query_snapshot(&self) -> io::Result<Vec<u8>> {
        let (reply, rx) = mpsc::channel();
        if let Ok(mut g) = self.inner.lock() {
            g.queries.push_back(QueryPayload::Snapshot { reply });
            self.has_work.store(true, Ordering::Release);
            self.wake.notify_all();
        }
        rx.recv_timeout(Duration::from_secs(10))
            .map_err(|e| io::Error::new(io::ErrorKind::TimedOut, e))?
    }

    fn query_fb(&self, last_seq: u64) -> FrameReply {
        let (reply, rx) = mpsc::channel();
        if let Ok(mut g) = self.inner.lock() {
            g.queries
                .push_back(QueryPayload::Framebuffer { last_seq, reply });
            self.has_work.store(true, Ordering::Release);
            self.wake.notify_all();
        }
        rx.recv_timeout(Duration::from_secs(2))
            .unwrap_or(FrameReply {
                enabled: false,
                width: 0,
                height: 0,
                seq: 0,
                frames: 0,
                rgba: Vec::new(),
            })
    }

    fn drain_if_pending(&self) -> (Vec<CmdEnvelope>, Vec<QueryPayload>) {
        let Ok(mut g) = self.inner.lock() else {
            return (Vec::new(), Vec::new());
        };
        self.has_work.store(false, Ordering::Release);
        (g.cmds.drain(..).collect(), g.queries.drain(..).collect())
    }

    fn wait_for_work(&self, timeout: Duration) -> (Vec<CmdEnvelope>, Vec<QueryPayload>) {
        let Ok(mut g) = self.inner.lock() else {
            return (Vec::new(), Vec::new());
        };
        if g.cmds.is_empty() && g.queries.is_empty() {
            let res = self.wake.wait_timeout(g, timeout);
            g = match res {
                Ok((guard, _)) => guard,
                Err(p) => p.into_inner().0,
            };
        }
        self.has_work.store(false, Ordering::Release);
        (g.cmds.drain(..).collect(), g.queries.drain(..).collect())
    }
}

#[derive(Default)]
struct DeltaHashes {
    last_key: (u32, usize, bool, Option<u32>, bool, usize),
    has_baseline: bool,
    csrs: u64,
    pmp: u64,
    peripherals: u64,
    disasm: u64,
    mem: u64,
    cov: u64,
    prof: u64,
    events: u64,
    crashes: u64,
    watchpoints: u64,
}

struct UiSession {
    running: bool,
    state_ver: u64,
    own_tape: bool,
    selected_hart: usize,
    breakpoints: HashSet<u32>,
    temp_bp: Option<u32>,
    prev_regs: Vec<[u32; 32]>,
    events: VecDeque<String>,
    cow_baseline: Option<CowSnapshot>,
    cow_last_restored_pages: usize,
    tt: TimeTravelEngine,
    uart_tap: Arc<UiUartTap>,
    mips: f64,
    mips_window_start: Instant,
    mips_window_instret: u64,
    round_tick: u32,
    last_privs: Vec<u8>,
    fuzz_dir: Option<PathBuf>,
    fuzz_engine: Option<fuzz::FuzzerEngine>,
    fuzz_running: bool,
    fuzz_cfg_default: Option<fuzz::FuzzConfig>,
    fuzz_initial_seeds: Vec<Vec<u8>>,
    deltas: HashMap<u64, DeltaHashes>,
}

impl UiSession {
    fn new(
        machine: &mut Machine,
        start_paused: bool,
        fuzz_dir: Option<PathBuf>,
        live_fuzz: Option<(fuzz::FuzzConfig, Vec<Vec<u8>>)>,
    ) -> Self {
        let uart_tap = machine.bus.uart.attach_ui_tap();
        let interval = if start_paused {
            DENSE_TT_INTERVAL
        } else {
            COARSE_TT_INTERVAL
        };
        let own_tape = machine.bus.recorder.mode == ReplayMode::Off;
        if own_tape {
            machine.bus.recorder.mode = ReplayMode::Record;
        }
        let cow_baseline = Some(CowSnapshot::capture_machine(machine));
        let mut tt = TimeTravelEngine::new(&machine.harts, &mut machine.bus, interval, 128);
        tt.prune_old_events = own_tape;
        let prev_regs = machine.harts.iter().map(|h| h.regs).collect();
        let last_privs = machine.harts.iter().map(|h| h.priv_mode).collect();
        let total_ins: u64 = machine.harts.iter().map(|h| h.instret).sum();
        let mut events = VecDeque::with_capacity(32);
        events.push_back(format!(
            "UI session initialized (pc={:#010x}, state={})",
            machine.harts[0].pc,
            if start_paused { "PAUSED" } else { "RUNNING" }
        ));
        Self {
            running: !start_paused,
            state_ver: 1,
            own_tape,
            selected_hart: 0,
            breakpoints: HashSet::new(),
            temp_bp: None,
            prev_regs,
            events,
            cow_baseline,
            cow_last_restored_pages: 0,
            tt,
            uart_tap,
            mips: 0.0,
            mips_window_start: Instant::now(),
            mips_window_instret: total_ins,
            round_tick: 0,
            last_privs,
            fuzz_dir,
            fuzz_engine: None,
            fuzz_running: false,
            fuzz_cfg_default: live_fuzz.as_ref().map(|(c, _)| c.clone()),
            fuzz_initial_seeds: live_fuzz.map(|(_, s)| s).unwrap_or_default(),
            deltas: HashMap::new(),
        }
    }

    fn bump_ver(&mut self) {
        self.state_ver = self.state_ver.wrapping_add(1).max(1);
    }

    fn push_event(&mut self, msg: String) {
        if self.events.len() >= 32 {
            self.events.pop_front();
        }
        self.events.push_back(msg);
        self.bump_ver();
    }

    fn snapshot_prev_regs(&mut self, machine: &Machine) {
        if self.prev_regs.len() != machine.harts.len() {
            self.prev_regs = machine.harts.iter().map(|h| h.regs).collect();
            return;
        }
        for (dst, hart) in self.prev_regs.iter_mut().zip(machine.harts.iter()) {
            *dst = hart.regs;
        }
    }

    fn update_mips(&mut self, machine: &Machine) {
        let now = Instant::now();
        let dt = now.duration_since(self.mips_window_start).as_secs_f64();
        if dt >= 0.25 {
            let total_ins: u64 = machine.harts.iter().map(|h| h.instret).sum();
            let d = total_ins.saturating_sub(self.mips_window_instret);
            self.mips = (d as f64 / 1e6) / dt.max(1e-6);
            self.mips_window_start = now;
            self.mips_window_instret = total_ins;
        }
    }

    fn observe_transitions(&mut self, machine: &Machine) {
        for (idx, hart) in machine.harts.iter().enumerate() {
            if let Some(prev) = self.last_privs.get_mut(idx) {
                if *prev != hart.priv_mode {
                    let msg = format!(
                        "[h{idx}] priv {} -> {} at pc={:#010x} (ins={})",
                        priv_label(*prev),
                        priv_label(hart.priv_mode),
                        hart.pc,
                        hart.instret
                    );
                    *prev = hart.priv_mode;
                    if self.events.len() >= 32 {
                        self.events.pop_front();
                    }
                    self.events.push_back(msg);
                    self.bump_ver();
                }
            }
        }
    }
}

/// Starts the live HTTP Visual UI server on `addr`, running until `Quit` command or process exit.
pub fn serve_machine_ui(machine: &mut Machine, addr: &str, start_paused: bool) -> io::Result<()> {
    serve_machine_ui_with_fuzz(machine, addr, start_paused, None)
}

/// Starts the live HTTP Visual UI server with an optional `--fuzz-out` crash triage directory attached.
pub fn serve_machine_ui_with_fuzz(
    machine: &mut Machine,
    addr: &str,
    start_paused: bool,
    fuzz_dir: Option<&Path>,
) -> io::Result<()> {
    serve_machine_ui_with_fuzz_cfg(machine, addr, start_paused, fuzz_dir, None)
}

/// Starts the live HTTP Visual UI server with optional `--fuzz-out` dir and interactive live fuzzer config.
pub fn serve_machine_ui_with_fuzz_cfg(
    machine: &mut Machine,
    addr: &str,
    start_paused: bool,
    fuzz_dir: Option<&Path>,
    live_fuzz: Option<(fuzz::FuzzConfig, Vec<Vec<u8>>)>,
) -> io::Result<()> {
    let listener = TcpListener::bind(addr)?;
    let bound = listener.local_addr()?;
    eprintln!("Web Inspector UI listening at http://{bound}");
    serve_machine_ui_listener_with_fuzz_cfg(listener, machine, start_paused, fuzz_dir, live_fuzz)
}

/// Convenience wrapper for single-hart `Cpu`.
pub fn serve_cpu_ui(cpu: &mut Cpu, addr: &str, start_paused: bool) -> io::Result<()> {
    let listener = TcpListener::bind(addr)?;
    let bound = listener.local_addr()?;
    eprintln!("Web Inspector UI listening at http://{bound}");
    let mut machine = Machine {
        harts: vec![std::mem::take(&mut cpu.hart)],
        bus: std::mem::take(&mut cpu.bus),
    };
    let res = serve_machine_ui_listener(listener, &mut machine, start_paused);
    if !machine.harts.is_empty() {
        cpu.hart = machine.harts.remove(0);
    }
    cpu.bus = machine.bus;
    res
}

/// Drives the live HTTP UI server over a pre-bound `TcpListener` (used by CLI and tests).
pub fn serve_machine_ui_listener(
    listener: TcpListener,
    machine: &mut Machine,
    start_paused: bool,
) -> io::Result<()> {
    serve_machine_ui_listener_with_fuzz(listener, machine, start_paused, None)
}

/// Drives the live HTTP UI server over a pre-bound `TcpListener` with an attached fuzz crash dir.
pub fn serve_machine_ui_listener_with_fuzz(
    listener: TcpListener,
    machine: &mut Machine,
    start_paused: bool,
    fuzz_dir: Option<&Path>,
) -> io::Result<()> {
    serve_machine_ui_listener_with_fuzz_cfg(listener, machine, start_paused, fuzz_dir, None)
}

/// Drives the live HTTP UI server with optional `--fuzz-out` dir and interactive live fuzzer config.
pub fn serve_machine_ui_listener_with_fuzz_cfg(
    listener: TcpListener,
    machine: &mut Machine,
    start_paused: bool,
    fuzz_dir: Option<&Path>,
    live_fuzz: Option<(fuzz::FuzzConfig, Vec<Vec<u8>>)>,
) -> io::Result<()> {
    let mut session = UiSession::new(
        machine,
        start_paused,
        fuzz_dir.map(Path::to_path_buf),
        live_fuzz,
    );
    let hub = Arc::new(UiMailbox::new());
    let tap = Arc::clone(&session.uart_tap);
    let shutdown = Arc::new(AtomicBool::new(false));

    let accept_hub = Arc::clone(&hub);
    let accept_tap = Arc::clone(&tap);
    let accept_shut = Arc::clone(&shutdown);
    let active_clients = Arc::new(AtomicUsize::new(0));
    let _ = listener.set_nonblocking(true);

    let accept_thread = thread::spawn(move || {
        while !accept_shut.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((stream, _)) => {
                    spawn_ui_client(
                        &active_clients,
                        stream,
                        Arc::clone(&accept_hub),
                        Arc::clone(&accept_tap),
                        Arc::clone(&accept_shut),
                    );
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(15));
                }
                Err(_) => break,
            }
        }
    });

    loop {
        if session.running && !machine.should_stop() && !machine.bus.uart.host_exit_requested() {
            let all_wfi = machine.harts.iter().all(|h| h.wfi || h.halted);
            let has_watch = machine.harts.iter().any(|h| !h.watchpoints.is_empty());
            let need_step_check =
                !session.breakpoints.is_empty() || session.temp_bp.is_some() || has_watch;

            if all_wfi {
                machine.bus.wait_uart_rx_timeout(Duration::from_millis(2));
                machine.bus.clint.tick(50);
                machine.run_round(1);
                session
                    .tt
                    .sync_mode_for_forward(&machine.harts, &mut machine.bus);
            } else if !need_step_check {
                session
                    .tt
                    .sync_mode_for_forward(&machine.harts, &mut machine.bus);
                machine.run_round(8192);
                session
                    .tt
                    .maybe_checkpoint(&machine.harts, &mut machine.bus);
                session.bump_ver();
            } else {
                let mut hit_bp = None;
                let mut hit_wp = None;
                session
                    .tt
                    .sync_mode_for_forward(&machine.harts, &mut machine.bus);
                for step_i in 0..2048usize {
                    if machine.should_stop() {
                        break;
                    }
                    if step_i != 0 && (step_i & 0x3F) == 0 {
                        session
                            .tt
                            .sync_mode_for_forward(&machine.harts, &mut machine.bus);
                    }
                    for h in 0..machine.harts.len() {
                        if !machine.harts[h].halted {
                            machine.harts[h].hit_watchpoint = None;
                            machine.step_hart(h);
                            if let Some((k, wa)) = machine.harts[h].hit_watchpoint.take() {
                                hit_wp = Some((h, k, wa, machine.harts[h].pc));
                            } else if session.breakpoints.contains(&machine.harts[h].pc)
                                || session.temp_bp == Some(machine.harts[h].pc)
                            {
                                hit_bp = Some((h, machine.harts[h].pc));
                            }
                        }
                    }
                    machine.bus.clint.tick(1);
                    if (step_i & 0x7F) == 0x7F {
                        session
                            .tt
                            .maybe_checkpoint(&machine.harts, &mut machine.bus);
                    }
                    if hit_bp.is_some() || hit_wp.is_some() {
                        break;
                    }
                }
                session
                    .tt
                    .maybe_checkpoint(&machine.harts, &mut machine.bus);
                session.bump_ver();
                if let Some((h, k, wa, pc)) = hit_wp {
                    session.running = false;
                    session.tt.set_checkpoint_interval(DENSE_TT_INTERVAL);
                    session.selected_hart = h;
                    let kind_str = match k {
                        1 => "WRITE",
                        2 => "READ",
                        _ => "ACCESS",
                    };
                    session.push_event(format!(
                        "[h{h}] Watchpoint {kind_str} @ {wa:#010x} (pc={pc:#010x})"
                    ));
                } else if let Some((h, pc)) = hit_bp {
                    session.running = false;
                    session.tt.set_checkpoint_interval(DENSE_TT_INTERVAL);
                    session.selected_hart = h;
                    if session.temp_bp == Some(pc) {
                        session.temp_bp = None;
                        session.push_event(format!("Run-to reached {pc:#010x} on hart {h}"));
                    } else {
                        session.push_event(format!("Breakpoint hit on hart {h} at {pc:#010x}"));
                    }
                }
            }

            session.round_tick = session.round_tick.wrapping_add(1);
            if (session.round_tick & 0xF) == 0 || !session.running {
                session.observe_transitions(machine);
                session.update_mips(machine);
            }

            if machine.should_stop() || machine.bus.uart.host_exit_requested() {
                session.running = false;
                session.tt.set_checkpoint_interval(DENSE_TT_INTERVAL);
                if let Some(th) = machine.bus.tohost_value {
                    session.push_event(format!("Stopped on tohost = {th:#010x}"));
                } else if let Some(act) = machine.bus.syscon_action {
                    session.push_event(format!("Stopped on syscon = {act:?}"));
                } else {
                    session.push_event("Hart(s) halted".to_string());
                }
            }

            hub.live_ver.store(session.state_ver, Ordering::Release);
            if hub.has_work.load(Ordering::Acquire) {
                let (cmds, queries) = hub.drain_if_pending();
                if process_batch(machine, &mut session, &hub, cmds, queries) {
                    break;
                }
            }
        } else if session.fuzz_running {
            let (has_engine, new_crash_msg, finished_iters) =
                if let Some(ref mut engine) = session.fuzz_engine {
                    let before_crashes = engine.stats.unique_crashes;
                    engine.fuzz_once_live(machine, 32);
                    let crash_msg = if engine.stats.unique_crashes > before_crashes {
                        engine.stats.crashes.last().map(|last| {
                            format!(
                                "Fuzzer found crash #{}: {} (pc={:#010x})",
                                last.id, last.reason, last.pc
                            )
                        })
                    } else {
                        None
                    };
                    let done_iters = engine
                        .cfg
                        .iterations
                        .is_some_and(|l| engine.stats.iterations >= l)
                        .then_some(engine.stats.iterations);
                    (true, crash_msg, done_iters)
                } else {
                    (false, None, None)
                };
            if !has_engine {
                session.fuzz_running = false;
            } else {
                session.bump_ver();
                session.observe_transitions(machine);
                if let Some(msg) = new_crash_msg {
                    session.push_event(msg);
                }
                if let Some(iters) = finished_iters {
                    session.fuzz_running = false;
                    session.push_event(format!("Live fuzzer finished {iters} iterations"));
                }
            }
            hub.live_ver.store(session.state_ver, Ordering::Release);
            if hub.has_work.load(Ordering::Acquire) {
                let (cmds, queries) = hub.drain_if_pending();
                if process_batch(machine, &mut session, &hub, cmds, queries) {
                    break;
                }
            }
        } else {
            let (cmds, queries) = hub.wait_for_work(Duration::from_millis(40));
            if machine.bus.uart.host_exit_requested() {
                for env in cmds {
                    let _ = env.ack.send(());
                }
                for q in queries {
                    match q {
                        QueryPayload::State { reply, .. } => {
                            let _ = reply.send("{}".to_string());
                        }
                        QueryPayload::ProfileFolded { reply } => {
                            let _ = reply.send(String::new());
                        }
                        QueryPayload::Snapshot { reply } => {
                            let _ = reply.send(Err(io::Error::new(
                                io::ErrorKind::Interrupted,
                                "emulator exiting",
                            )));
                        }
                        QueryPayload::Framebuffer { reply, .. } => {
                            let _ = reply.send(FrameReply {
                                enabled: false,
                                width: 0,
                                height: 0,
                                seq: 0,
                                frames: 0,
                                rgba: Vec::new(),
                            });
                        }
                    }
                }
                break;
            }
            if process_batch(machine, &mut session, &hub, cmds, queries) {
                break;
            }
        }
    }

    shutdown.store(true, Ordering::Release);
    let _ = accept_thread.join();
    Ok(())
}

fn process_batch(
    machine: &mut Machine,
    session: &mut UiSession,
    hub: &UiMailbox,
    cmds: Vec<CmdEnvelope>,
    queries: Vec<QueryPayload>,
) -> bool {
    let mut should_quit = false;
    for env in cmds {
        match env.cmd {
            UiCommand::Run => {
                session.fuzz_running = false;
                if !machine.should_stop() {
                    session.running = true;
                    session.tt.set_checkpoint_interval(COARSE_TT_INTERVAL);
                    session.mips_window_start = Instant::now();
                    session.mips_window_instret = machine.harts.iter().map(|h| h.instret).sum();
                    session.push_event("Execution resumed".to_string());
                }
            }
            UiCommand::Pause => {
                session.fuzz_running = false;
                if session.running {
                    session.running = false;
                    session.temp_bp = None;
                    session.tt.set_checkpoint_interval(DENSE_TT_INTERVAL);
                    session.observe_transitions(machine);
                    session.push_event(format!(
                        "Paused at pc={:#010x} (instret={})",
                        machine.harts[session.selected_hart].pc,
                        machine.harts[session.selected_hart].instret
                    ));
                }
            }
            UiCommand::Step(n) => {
                session.running = false;
                session.tt.set_checkpoint_interval(DENSE_TT_INTERVAL);
                session.snapshot_prev_regs(machine);
                let steps = n.clamp(1, 100_000);
                for _ in 0..steps {
                    if machine.should_stop() {
                        break;
                    }
                    session
                        .tt
                        .sync_mode_for_forward(&machine.harts, &mut machine.bus);
                    machine.run_round(1);
                    session
                        .tt
                        .maybe_checkpoint(&machine.harts, &mut machine.bus);
                }
                session.observe_transitions(machine);
                session.bump_ver();
            }
            UiCommand::RunTo(addr) => {
                if !machine.should_stop() {
                    session.temp_bp = Some(addr);
                    session.running = true;
                    session.tt.set_checkpoint_interval(DENSE_TT_INTERVAL);
                    session.mips_window_start = Instant::now();
                    session.mips_window_instret = machine.harts.iter().map(|h| h.instret).sum();
                    session.push_event(format!("Running to temporary bp {addr:#010x}"));
                }
            }
            UiCommand::ReverseStep(n) => {
                session.running = false;
                session.tt.set_checkpoint_interval(DENSE_TT_INTERVAL);
                session.snapshot_prev_regs(machine);
                let cur = machine.harts[0].instret;
                let oldest = session.tt.oldest_instret();
                let want = cur.saturating_sub(n.max(1) as u64).max(oldest);
                if cur > oldest
                    && session
                        .tt
                        .seek_exact(want, &mut machine.harts, &mut machine.bus)
                {
                    session.push_event(format!(
                        "Reverse-step to instret={want} (pc={:#010x})",
                        machine.harts[session.selected_hart].pc
                    ));
                } else {
                    session.push_event(format!("At oldest time-travel boundary ({oldest})"));
                }
            }
            UiCommand::ReverseContinue => {
                session.running = false;
                session.tt.set_checkpoint_interval(DENSE_TT_INTERVAL);
                session.snapshot_prev_regs(machine);
                let target = find_prev_breakpoint(machine, &mut session.tt, &session.breakpoints);
                match target {
                    Some((ins, h)) => {
                        let _ = session
                            .tt
                            .seek_exact(ins, &mut machine.harts, &mut machine.bus);
                        session.selected_hart = h;
                        session.push_event(format!(
                            "Reverse-continue stopped on bp at {:#010x} (ins={ins})",
                            machine.harts[h].pc
                        ));
                    }
                    None => {
                        let oldest = session.tt.oldest_instret();
                        let _ = session.tt.rewind_to_checkpoint(
                            oldest,
                            &mut machine.harts,
                            &mut machine.bus,
                        );
                        session
                            .tt
                            .sync_mode_for_forward(&machine.harts, &mut machine.bus);
                        session.push_event(format!(
                            "Reverse-continue reached history start ({oldest})"
                        ));
                    }
                }
            }
            UiCommand::Seek(target_ins) => {
                session.running = false;
                session.tt.set_checkpoint_interval(DENSE_TT_INTERVAL);
                session.snapshot_prev_regs(machine);
                let oldest = session.tt.oldest_instret();
                let clamped = target_ins.max(oldest);
                if clamped <= session.tt.recorded_max_instret
                    && session
                        .tt
                        .seek_exact(clamped, &mut machine.harts, &mut machine.bus)
                {
                    session.push_event(format!("Seeked timeline to instret={clamped}"));
                }
            }
            UiCommand::CowCapture => {
                let was_running = session.running;
                session.running = false;
                session.cow_baseline = Some(CowSnapshot::capture_machine(machine));
                session.cow_last_restored_pages = 0;
                session.push_event(format!(
                    "Captured CoW baseline at pc={:#010x} (ins={})",
                    machine.harts[0].pc, machine.harts[0].instret
                ));
                if was_running {
                    session.running = true;
                }
            }
            UiCommand::CowRestore => {
                session.running = false;
                session.tt.set_checkpoint_interval(DENSE_TT_INTERVAL);
                session.snapshot_prev_regs(machine);
                if let Some(ref cow) = session.cow_baseline {
                    let t0 = Instant::now();
                    let pages = cow.restore_machine(machine);
                    let us = t0.elapsed().as_micros();
                    session.cow_last_restored_pages = pages;
                    session.tt = TimeTravelEngine::new(
                        &machine.harts,
                        &mut machine.bus,
                        DENSE_TT_INTERVAL,
                        128,
                    );
                    session.tt.prune_old_events = session.own_tape;
                    session.push_event(format!(
                        "CoW reset restored {pages} dirty 4 KiB pages in {us} us"
                    ));
                }
            }
            UiCommand::BpToggle(addr) => {
                if !session.breakpoints.remove(&addr) {
                    session.breakpoints.insert(addr);
                    session.push_event(format!("Breakpoint added at {addr:#010x}"));
                } else {
                    session.push_event(format!("Breakpoint removed at {addr:#010x}"));
                }
            }
            UiCommand::BpClear => {
                session.breakpoints.clear();
                session.temp_bp = None;
                session.push_event("Cleared all breakpoints".to_string());
            }
            UiCommand::AddWatchpoint { addr, len, kind } => {
                let wp = Watchpoint {
                    addr,
                    len: len.max(1),
                    kind: kind & 0x3,
                };
                if wp.kind != 0 {
                    for h in &mut machine.harts {
                        if !h.watchpoints.contains(&wp) {
                            h.watchpoints.push(wp);
                        }
                    }
                    let ks = match wp.kind {
                        1 => "W",
                        2 => "R",
                        _ => "RW",
                    };
                    session.push_event(format!(
                        "Watchpoint {ks} added @ {addr:#010x} ({}B)",
                        wp.len
                    ));
                }
            }
            UiCommand::ClearWatchpoints => {
                for h in &mut machine.harts {
                    h.watchpoints.clear();
                    h.hit_watchpoint = None;
                }
                session.push_event("Cleared all watchpoints".to_string());
            }
            UiCommand::ToggleCoverage => {
                let turning_on = machine.harts[0].coverage.is_none();
                for h in &mut machine.harts {
                    h.coverage = if turning_on {
                        Some(Box::new(CoverageMap::new()))
                    } else {
                        None
                    };
                }
                session.push_event(format!(
                    "Edge coverage {}",
                    if turning_on { "ENABLED" } else { "DISABLED" }
                ));
            }
            UiCommand::ToggleProfiler => {
                let turning_on = machine.harts[0].profiler.is_none();
                for h in &mut machine.harts {
                    h.profiler = if turning_on {
                        Some(Box::new(CallProfiler::new(1)))
                    } else {
                        None
                    };
                }
                session.push_event(format!(
                    "Flamegraph profiler {}",
                    if turning_on { "ENABLED" } else { "DISABLED" }
                ));
            }
            UiCommand::ClearProfiler => {
                for h in &mut machine.harts {
                    if let Some(p) = &mut h.profiler {
                        p.clear();
                    }
                }
                session.push_event("Cleared profiler samples".to_string());
            }
            UiCommand::ToggleBlockCache => {
                let next = !machine.harts[0].block_cache_enabled;
                for h in &mut machine.harts {
                    h.block_cache_enabled = next;
                }
                session.push_event(format!(
                    "Basic-block cache {}",
                    if next { "ENABLED" } else { "DISABLED" }
                ));
            }
            UiCommand::FuzzStart {
                ram_addr,
                addr_reg,
                len_reg,
                inject_uart,
                stop_pc,
                crash_pc,
                max_steps,
                seed_hex,
            } => {
                session.running = false;
                let mut cfg = session.fuzz_cfg_default.clone().unwrap_or_default();
                if let Some(a) = ram_addr {
                    cfg.ram_addr = Some(a);
                }
                if let Some(r) = addr_reg {
                    cfg.addr_reg = Some(r);
                }
                if let Some(r) = len_reg {
                    cfg.len_reg = Some(r);
                }
                if let Some(u) = inject_uart {
                    cfg.inject_uart = u;
                }
                if let Some(s) = stop_pc {
                    cfg.stop_pc = Some(s);
                }
                if let Some(c) = crash_pc {
                    cfg.crash_pc = Some(c);
                }
                if let Some(ms) = max_steps {
                    cfg.max_steps = ms.max(1);
                }
                if let Some(ref d) = session.fuzz_dir {
                    cfg.out_dir = Some(d.clone());
                }
                let mut seeds = session.fuzz_initial_seeds.clone();
                if let Some(hex) = seed_hex {
                    if let Some(bytes) = decode_hex_loose(&hex) {
                        if !bytes.is_empty() {
                            seeds.insert(0, bytes);
                        }
                    }
                }
                let need_new = match session.fuzz_engine.as_ref() {
                    None => true,
                    Some(eng) => {
                        eng.cfg.ram_addr != cfg.ram_addr
                            || eng.cfg.addr_reg != cfg.addr_reg
                            || eng.cfg.len_reg != cfg.len_reg
                            || eng.cfg.inject_uart != cfg.inject_uart
                            || eng.cfg.stop_pc != cfg.stop_pc
                            || eng.cfg.crash_pc != cfg.crash_pc
                    }
                };
                if need_new {
                    match fuzz::FuzzerEngine::new(machine, cfg.clone(), seeds) {
                        Ok(eng) => {
                            if let Some(ref od) = eng.cfg.out_dir {
                                session.fuzz_dir = Some(od.clone());
                            }
                            session.fuzz_cfg_default = Some(cfg);
                            session.fuzz_engine = Some(eng);
                            session.fuzz_running = true;
                            session.push_event("Interactive live fuzzer STARTED".to_string());
                        }
                        Err(e) => {
                            session.fuzz_running = false;
                            session.push_event(format!("Fuzzer start failed: {e}"));
                        }
                    }
                } else {
                    session.fuzz_running = true;
                    session.push_event("Interactive live fuzzer RESUMED".to_string());
                }
            }
            UiCommand::FuzzStop => {
                session.fuzz_running = false;
                session.push_event("Interactive live fuzzer STOPPED".to_string());
            }
            UiCommand::LoadCrash { dir, mode } => {
                session.running = false;
                session.tt.set_checkpoint_interval(DENSE_TT_INTERVAL);
                session.snapshot_prev_regs(machine);
                let safe_dir = !dir.is_empty()
                    && !dir.contains("..")
                    && !dir.contains('/')
                    && !dir.contains('\\');
                if !safe_dir {
                    session.push_event("Rejected invalid crash bundle name".to_string());
                } else if let Some(ref fuzz_root) = session.fuzz_dir {
                    let crash_path = fuzz_root.join("crashes").join(&dir);
                    if mode == "replay" {
                        let seed_p = crash_path.join("seed.snap");
                        let rec_p = crash_path.join("repro.rec");
                        match snapshot::load_machine_snapshot(machine, &seed_p)
                            .map_err(|e| e.to_string())
                            .and_then(|_| ReplayTape::load_file(&rec_p).map_err(|e| e.to_string()))
                        {
                            Ok(tape) => {
                                machine.bus.recorder = tape;
                                session.own_tape = false;
                                session.tt = TimeTravelEngine::new(
                                    &machine.harts,
                                    &mut machine.bus,
                                    DENSE_TT_INTERVAL,
                                    128,
                                );
                                session.tt.prune_old_events = false;
                                session.deltas.clear();
                                session.push_event(format!(
                                    "Loaded crash replay '{dir}' (seed.snap + repro.rec)"
                                ));
                            }
                            Err(e) => {
                                session.push_event(format!("Failed crash replay load: {e}"));
                            }
                        }
                    } else {
                        let snap_p = crash_path.join("state.snap");
                        match snapshot::load_machine_snapshot(machine, &snap_p) {
                            Ok(()) => {
                                session.deltas.clear();
                                session.push_event(format!(
                                    "Loaded crash snapshot '{dir}' at pc={:#010x}",
                                    machine.harts[0].pc
                                ));
                            }
                            Err(e) => {
                                session.push_event(format!("Failed crash snapshot load: {e}"));
                            }
                        }
                    }
                } else {
                    session.push_event("No --fuzz-out directory attached".to_string());
                }
            }
            UiCommand::SelectHart(h) => {
                if h < machine.harts.len() {
                    session.selected_hart = h;
                    session.bump_ver();
                }
            }
            UiCommand::SetReg { reg, val } => {
                let target = session
                    .selected_hart
                    .min(machine.harts.len().saturating_sub(1));
                session.snapshot_prev_regs(machine);
                if let Some(h) = machine.harts.get_mut(target) {
                    h.set_reg(reg, val);
                    session.push_event(format!("Edited h{target}.x{reg} = {val:#010x}"));
                }
            }
            UiCommand::WriteMem { addr, bytes, virt } => {
                let sel = session
                    .selected_hart
                    .min(machine.harts.len().saturating_sub(1));
                let hart = &machine.harts[sel];
                let eff_priv = if virt && (hart.csr.satp >> 31) != 0 {
                    hart.priv_mode.min(PRIV_SUPERVISOR)
                } else {
                    PRIV_MACHINE
                };
                let mut ok_count = 0usize;
                for (off, &b) in bytes.iter().enumerate() {
                    let cur_va = addr.wrapping_add(off as u32);
                    let pa = if virt {
                        hart.mmu
                            .peek_translate(cur_va, eff_priv, hart.csr.satp, &machine.bus.ram)
                    } else {
                        Some(cur_va)
                    };
                    if let Some(p) = pa {
                        if machine.bus.write8(p, b).is_ok() {
                            ok_count += 1;
                        }
                    }
                }
                session.push_event(format!(
                    "Patched {ok_count}/{} bytes at {addr:#010x}{}",
                    bytes.len(),
                    if virt { " (VA)" } else { " (PA)" }
                ));
            }
            UiCommand::SaveSnapshot(path) => {
                let target = if path.trim().is_empty() {
                    "ferris-v.snap".to_string()
                } else {
                    path
                };
                if !is_safe_snap_path(&target) {
                    session.push_event(format!(
                        "Rejected unsafe snapshot path '{target}' (must end with .snap without '..')"
                    ));
                } else {
                    match crate::snapshot::save_machine_snapshot(machine, &target) {
                        Ok(()) => session.push_event(format!("Saved snapshot to {target}")),
                        Err(e) => {
                            session.push_event(format!("Snapshot save failed ({target}): {e}"))
                        }
                    }
                }
            }
            UiCommand::InputKey { code, down } => {
                machine.bus.virtio_input.push_key(code, down);
                machine.bus.sync_irqs(true);
                session.bump_ver();
            }
            UiCommand::InputMouse { dx, dy, btn } => {
                machine.bus.virtio_input.push_rel_mouse(dx, dy, btn);
                machine.bus.sync_irqs(true);
                session.bump_ver();
            }
            UiCommand::Quit => {
                should_quit = true;
            }
        }
        let _ = env.ack.send(());
        if should_quit {
            break;
        }
    }
    hub.live_ver.store(session.state_ver, Ordering::Release);

    for item in queries {
        match item {
            QueryPayload::State { query: q, reply } => {
                let json = if !session.running
                    && !session.fuzz_running
                    && q.client_ver == session.state_ver
                    && q.client_ver != 0
                {
                    build_unchanged_json(session, q.uart_from)
                } else {
                    build_state_json(machine, session, &q)
                };
                let _ = reply.send(json);
            }
            QueryPayload::ProfileFolded { reply } => {
                let mut folded = String::new();
                for h in &machine.harts {
                    if let Some(prof) = &h.profiler {
                        folded.push_str(&prof.export_folded(&machine.bus.symbols));
                    }
                }
                let _ = reply.send(folded);
            }
            QueryPayload::Snapshot { reply } => {
                let _ = reply.send(crate::snapshot::encode_machine_snapshot(machine));
            }
            QueryPayload::Framebuffer { last_seq, reply } => {
                let d = &machine.bus.display;
                let changed = d.enabled && d.dirty_seq != last_seq;
                let _ = reply.send(FrameReply {
                    enabled: d.enabled,
                    width: d.width,
                    height: d.height,
                    seq: d.dirty_seq,
                    frames: d.frames_flushed,
                    rgba: if changed { d.fb.clone() } else { Vec::new() },
                });
            }
        }
    }
    should_quit
}

fn build_unchanged_json(session: &UiSession, uart_from: u64) -> String {
    let (u_start, u_end, u_bytes) = session.uart_tap.read_tx_since(uart_from);
    let uart_text = String::from_utf8_lossy(&u_bytes);
    let mut out = String::with_capacity(128 + uart_text.len());
    out.push_str(&format!(
        "{{\"unchanged\":true,\"ver\":{},\"uart\":{{\"start\":{u_start},\"end\":{u_end},\"text\":\"",
        session.state_ver
    ));
    push_json_escaped(&mut out, &uart_text);
    out.push_str("\"}}");
    out
}

fn find_prev_breakpoint(
    machine: &mut Machine,
    tt: &mut TimeTravelEngine,
    breakpoints: &HashSet<u32>,
) -> Option<(u64, usize)> {
    let cur_ins = machine.harts[0].instret;
    let oldest = tt.oldest_instret();
    if cur_ins <= oldest {
        return None;
    }
    let ckpts = tt.checkpoint_instrets();
    for idx in (0..ckpts.len()).rev() {
        let seg_start = ckpts[idx];
        if seg_start >= cur_ins {
            continue;
        }
        let seg_end = if idx + 1 < ckpts.len() {
            ckpts[idx + 1].min(cur_ins)
        } else {
            cur_ins
        };
        if tt
            .rewind_to_checkpoint(seg_start, &mut machine.harts, &mut machine.bus)
            .is_none()
        {
            continue;
        }
        let mut last_hit: Option<(u64, usize)> = None;
        let mut guard = 0u64;
        let guard_limit = (seg_end - seg_start).saturating_add(4096);
        while machine.harts[0].instret < seg_end && guard < guard_limit {
            guard += 1;
            for h in 0..machine.harts.len() {
                if !machine.harts[h].halted {
                    machine.step_hart(h);
                }
            }
            machine.bus.clint.tick(1);
            let now_ins = machine.harts[0].instret;
            if now_ins < cur_ins {
                for (h, hart) in machine.harts.iter().enumerate() {
                    if breakpoints.contains(&hart.pc)
                        || (hart.csr.mcause == 3 && hart.csr.mtvec == 0 && hart.pc == 0)
                    {
                        last_hit = Some((now_ins, h));
                    }
                }
            }
            if machine.harts.iter().all(|h| h.wfi || h.halted) {
                break;
            }
        }
        if last_hit.is_some() {
            return last_hit;
        }
    }
    None
}

fn handle_http_client(
    mut stream: TcpStream,
    hub: &UiMailbox,
    uart_tap: &UiUartTap,
    shutdown: &AtomicBool,
) -> io::Result<()> {
    // BSD/macOS inherits O_NONBLOCK from the non-blocking accept listener.
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_millis(250)));
    let _ = stream.set_nodelay(true);

    let mut reader = BufReader::new(stream.try_clone()?);
    let read_capped_line =
        |rdr: &mut BufReader<TcpStream>, out: &mut String| -> io::Result<usize> {
            out.clear();
            let mut total = 0usize;
            loop {
                let chunk = rdr.fill_buf()?;
                if chunk.is_empty() {
                    return Ok(total);
                }
                if let Some(pos) = chunk.iter().position(|&b| b == b'\n') {
                    let take = pos + 1;
                    if total + take > MAX_HTTP_LINE {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "HTTP header line too long",
                        ));
                    }
                    out.push_str(&String::from_utf8_lossy(&chunk[..take]));
                    rdr.consume(take);
                    return Ok(total + take);
                }
                let take = chunk.len();
                if total + take > MAX_HTTP_LINE {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "HTTP header line too long",
                    ));
                }
                out.push_str(&String::from_utf8_lossy(chunk));
                rdr.consume(take);
                total += take;
            }
        };

    let mut last_activity = Instant::now();
    let idle_limit = Duration::from_secs(60);
    while !shutdown.load(Ordering::Relaxed) {
        let mut req_line = String::new();
        match read_capped_line(&mut reader, &mut req_line) {
            Ok(0) => break,
            Ok(_) => {
                last_activity = Instant::now();
            }
            Err(e)
                if e.kind() == io::ErrorKind::WouldBlock || e.kind() == io::ErrorKind::TimedOut =>
            {
                if last_activity.elapsed() >= idle_limit {
                    break;
                }
                continue;
            }
            Err(_) => break,
        }
        let req_line = req_line.trim_end_matches(&['\r', '\n'][..]).to_string();
        if req_line.is_empty() {
            continue;
        }

        let mut parts = req_line.split_whitespace();
        let method = parts.next().unwrap_or("");
        let target = parts.next().unwrap_or("/");

        let mut content_len = 0usize;
        let mut want_close = false;
        let mut hdr_count = 0usize;
        loop {
            let mut h = String::new();
            match read_capped_line(&mut reader, &mut h) {
                Ok(0) => return Ok(()),
                Ok(_) => {
                    last_activity = Instant::now();
                }
                Err(e)
                    if e.kind() == io::ErrorKind::WouldBlock
                        || e.kind() == io::ErrorKind::TimedOut =>
                {
                    if shutdown.load(Ordering::Relaxed) || last_activity.elapsed() >= idle_limit {
                        return Ok(());
                    }
                    continue;
                }
                Err(e) => return Err(e),
            }
            let h = h.trim_end_matches(&['\r', '\n'][..]);
            if h.is_empty() {
                break;
            }
            hdr_count += 1;
            if hdr_count > MAX_HTTP_HEADERS {
                return Ok(());
            }
            if let Some((k, v)) = h.split_once(':') {
                let kl = k.trim().to_ascii_lowercase();
                let vl = v.trim();
                if kl == "content-length" {
                    let parsed = match vl.parse::<usize>() {
                        Ok(n) if n <= 65536 => n,
                        _ => {
                            let body = b"payload too large";
                            let hdr = format!(
                                "HTTP/1.1 413 Payload Too Large\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                body.len()
                            );
                            let _ = stream.write_all(hdr.as_bytes());
                            let _ = stream.write_all(body);
                            let _ = stream.flush();
                            return Ok(());
                        }
                    };
                    content_len = parsed;
                } else if kl == "connection" && vl.eq_ignore_ascii_case("close") {
                    want_close = true;
                }
            }
        }

        let mut body = vec![0u8; content_len];
        if content_len > 0 {
            reader.read_exact(&mut body)?;
        }

        let (path, query) = match target.split_once('?') {
            Some((p, q)) => (p, q),
            None => (target, ""),
        };

        let (status, ctype, extra_hdr, payload): (&str, &str, String, Vec<u8>) = match (
            method, path,
        ) {
            ("GET", "/") | ("GET", "/index.html") => (
                "200 OK",
                "text/html; charset=utf-8",
                String::new(),
                INDEX_HTML.as_bytes().to_vec(),
            ),
            ("GET", "/api/state") => {
                let json = hub.query_state(parse_state_query(query));
                (
                    "200 OK",
                    "application/json; charset=utf-8",
                    String::new(),
                    json.into_bytes(),
                )
            }
            ("GET", "/api/stream") => {
                return stream_sse(stream, hub, uart_tap, shutdown, parse_state_query(query));
            }
            ("GET", "/api/profile.folded") => {
                let folded = hub.query_profile_folded();
                (
                    "200 OK",
                    "text/plain; charset=utf-8",
                    "Content-Disposition: attachment; filename=\"ferris-v.folded\"\r\n".to_string(),
                    folded.into_bytes(),
                )
            }
            ("GET", "/api/snapshot") => match hub.query_snapshot() {
                Ok(bytes) => (
                    "200 OK",
                    "application/octet-stream",
                    "Content-Disposition: attachment; filename=\"ferris-v.snap\"\r\n".to_string(),
                    bytes,
                ),
                Err(e) => (
                    "500 Internal Server Error",
                    "text/plain; charset=utf-8",
                    String::new(),
                    format!("Snapshot failed: {e}").into_bytes(),
                ),
            },
            ("GET", "/api/fb") => {
                let seq_arg = query_param(query, "seq")
                    .and_then(|s| s.parse::<u64>().ok())
                    .unwrap_or(0);
                let f = hub.query_fb(seq_arg);
                let hdr = format!(
                        "X-Fb-Enabled: {}\r\nX-Fb-Width: {}\r\nX-Fb-Height: {}\r\nX-Fb-Seq: {}\r\nX-Fb-Frames: {}\r\n",
                        f.enabled, f.width, f.height, f.seq, f.frames
                    );
                if !f.enabled || f.rgba.is_empty() {
                    (
                        "204 No Content",
                        "application/octet-stream",
                        hdr,
                        Vec::new(),
                    )
                } else {
                    ("200 OK", "application/octet-stream", hdr, f.rgba)
                }
            }
            ("POST", "/api/input") => {
                let body_str = String::from_utf8_lossy(&body);
                if let Some(cmd) = dispatch_input_json(&body_str) {
                    hub.send_cmd(cmd);
                }
                (
                    "200 OK",
                    "application/json; charset=utf-8",
                    String::new(),
                    b"{\"ok\":true}".to_vec(),
                )
            }
            ("POST", "/api/cmd") => {
                let body_str = String::from_utf8_lossy(&body);
                if let Some(cmd) = dispatch_cmd_json(&body_str, uart_tap) {
                    hub.send_cmd(cmd);
                }
                (
                    "200 OK",
                    "application/json; charset=utf-8",
                    String::new(),
                    b"{\"ok\":true}".to_vec(),
                )
            }
            _ => (
                "404 Not Found",
                "text/plain; charset=utf-8",
                String::new(),
                b"Not Found".to_vec(),
            ),
        };

        let conn_hdr = if want_close { "close" } else { "keep-alive" };
        let header = format!(
            "HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: {conn_hdr}\r\nCache-Control: no-store\r\n{extra_hdr}\r\n",
            payload.len()
        );
        stream.write_all(header.as_bytes())?;
        stream.write_all(&payload)?;
        stream.flush()?;
        if want_close {
            break;
        }
    }
    Ok(())
}

fn parse_state_query(query: &str) -> StateQuery {
    let uart_from = query_param(query, "uart_from")
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0);
    let client_ver = query_param(query, "ver")
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0);
    let cid = query_param(query, "cid")
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0);
    let delta = query_param(query, "delta").as_deref() == Some("1");
    let mem_addr = query_param(query, "mem_addr")
        .as_deref()
        .and_then(parse_u32_flex)
        .unwrap_or(RAM_BASE);
    let mem_len = query_param(query, "mem_len")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(256)
        .clamp(16, 512);
    let mem_virt = query_param(query, "mem_virt").as_deref() == Some("1");
    let disasm_addr = query_param(query, "disasm_addr").as_deref().and_then(|s| {
        let t = s.trim();
        if t.is_empty() || t.eq_ignore_ascii_case("follow") {
            None
        } else {
            parse_u32_flex(t)
        }
    });
    let disasm_virt = query_param(query, "disasm_virt").as_deref() != Some("0");
    StateQuery {
        uart_from,
        client_ver,
        cid,
        delta,
        mem_addr,
        mem_len,
        mem_virt,
        disasm_addr,
        disasm_virt,
    }
}

fn stream_sse(
    mut stream: TcpStream,
    hub: &UiMailbox,
    uart_tap: &UiUartTap,
    shutdown: &AtomicBool,
    mut base_q: StateQuery,
) -> io::Result<()> {
    static NEXT_SSE_CID: AtomicU64 = AtomicU64::new(0x1_0000_0000);
    if base_q.cid == 0 {
        base_q.cid = NEXT_SSE_CID.fetch_add(1, Ordering::Relaxed);
    }
    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
    stream.write_all(
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: keep-alive\r\n\r\n",
    )?;
    stream.flush()?;

    // Push initial full snapshot immediately.
    base_q.delta = false;
    base_q.client_ver = 0;
    let init_json = hub.query_state(base_q.clone());
    let mut last_ver = json_get_u64(&init_json, "ver").unwrap_or(1);
    let (_, mut uart_seq, _) = uart_tap.read_tx_since(base_q.uart_from);
    stream.write_all(b"event: state\ndata: ")?;
    stream.write_all(init_json.as_bytes())?;
    stream.write_all(b"\n\n")?;
    stream.flush()?;

    let mut idle_ticks = 0u32;
    while !shutdown.load(Ordering::Relaxed) {
        thread::sleep(Duration::from_millis(65));
        let cur_ver = hub.live_ver.load(Ordering::Acquire);
        let (_, cur_uart_end, _) = uart_tap.read_tx_since(uart_seq);
        if cur_ver != last_ver || cur_uart_end > uart_seq {
            idle_ticks = 0;
            let q = StateQuery {
                uart_from: uart_seq,
                client_ver: last_ver,
                cid: base_q.cid,
                delta: true,
                mem_addr: base_q.mem_addr,
                mem_len: base_q.mem_len,
                mem_virt: base_q.mem_virt,
                disasm_addr: base_q.disasm_addr,
                disasm_virt: base_q.disasm_virt,
            };
            let json = hub.query_state(q);
            last_ver = json_get_u64(&json, "ver").unwrap_or(cur_ver);
            uart_seq = cur_uart_end;
            stream.write_all(b"event: state\ndata: ")?;
            stream.write_all(json.as_bytes())?;
            stream.write_all(b"\n\n")?;
            stream.flush()?;
        } else {
            idle_ticks += 1;
            if idle_ticks >= 30 {
                idle_ticks = 0;
                stream.write_all(b": keepalive\n\n")?;
                stream.flush()?;
            }
        }
    }
    Ok(())
}

fn dispatch_cmd_json(body: &str, uart_tap: &UiUartTap) -> Option<UiCommand> {
    let cmd = json_get_str(body, "cmd")?;
    match cmd.as_str() {
        "run" => Some(UiCommand::Run),
        "pause" => Some(UiCommand::Pause),
        "step" => Some(UiCommand::Step(
            json_get_u64(body, "n").unwrap_or(1) as usize
        )),
        "run_to" => json_get_str(body, "addr")
            .and_then(|s| parse_u32_flex(&s))
            .map(UiCommand::RunTo),
        "bs" => Some(UiCommand::ReverseStep(
            json_get_u64(body, "n").unwrap_or(1) as usize
        )),
        "bc" => Some(UiCommand::ReverseContinue),
        "seek" => Some(UiCommand::Seek(json_get_u64(body, "instret").unwrap_or(0))),
        "cow_capture" => Some(UiCommand::CowCapture),
        "cow_restore" => Some(UiCommand::CowRestore),
        "bp_toggle" => json_get_str(body, "addr")
            .and_then(|s| parse_u32_flex(&s))
            .map(UiCommand::BpToggle),
        "bp_clear" => Some(UiCommand::BpClear),
        "add_watch" => {
            let addr = json_get_str(body, "addr").and_then(|s| parse_u32_flex(&s))?;
            let len = json_get_u64(body, "len").unwrap_or(4) as u32;
            let kind = json_get_u64(body, "kind").unwrap_or(1) as u8;
            Some(UiCommand::AddWatchpoint { addr, len, kind })
        }
        "clear_watch" => Some(UiCommand::ClearWatchpoints),
        "toggle_cov" => Some(UiCommand::ToggleCoverage),
        "toggle_prof" => Some(UiCommand::ToggleProfiler),
        "clear_prof" => Some(UiCommand::ClearProfiler),
        "toggle_block" => Some(UiCommand::ToggleBlockCache),
        "fuzz_start" => {
            let ram_addr = json_get_str(body, "ram_addr").and_then(|s| parse_u32_flex(&s));
            let addr_reg = json_get_str(body, "addr_reg").and_then(|s| parse_gpr_loose(&s));
            let len_reg = json_get_str(body, "len_reg").and_then(|s| parse_gpr_loose(&s));
            let inject_uart = json_get_bool(body, "uart");
            let stop_pc = json_get_str(body, "stop_pc").and_then(|s| parse_u32_flex(&s));
            let crash_pc = json_get_str(body, "crash_pc").and_then(|s| parse_u32_flex(&s));
            let max_steps = json_get_u64(body, "max_steps");
            let seed_hex = json_get_str(body, "seed_hex");
            Some(UiCommand::FuzzStart {
                ram_addr,
                addr_reg,
                len_reg,
                inject_uart,
                stop_pc,
                crash_pc,
                max_steps,
                seed_hex,
            })
        }
        "fuzz_stop" => Some(UiCommand::FuzzStop),
        "load_crash" => {
            let dir = json_get_str(body, "dir")?;
            let mode = json_get_str(body, "mode").unwrap_or_else(|| "state".to_string());
            Some(UiCommand::LoadCrash { dir, mode })
        }
        "select_hart" => Some(UiCommand::SelectHart(
            json_get_u64(body, "hart").unwrap_or(0) as usize,
        )),
        "set_reg" => {
            let reg = json_get_u64(body, "reg")? as u32;
            let val = json_get_str(body, "val").and_then(|s| parse_u32_flex(&s))?;
            Some(UiCommand::SetReg { reg, val })
        }
        "write_mem" => {
            let addr = json_get_str(body, "addr").and_then(|s| parse_u32_flex(&s))?;
            let hex = json_get_str(body, "hex")?;
            let virt = json_get_bool(body, "virt").unwrap_or(false);
            let bytes = decode_hex_loose(&hex)?;
            if bytes.is_empty() {
                return None;
            }
            Some(UiCommand::WriteMem { addr, bytes, virt })
        }
        "uart" => {
            if let Some(data) = json_get_str(body, "data") {
                uart_tap.push_rx_bytes(data.as_bytes());
            }
            None
        }
        "save_snap" => {
            let path = json_get_str(body, "path").unwrap_or_else(|| "ferris-v.snap".to_string());
            Some(UiCommand::SaveSnapshot(path))
        }
        "quit" => Some(UiCommand::Quit),
        _ => None,
    }
}

#[inline]
fn fnv1a64(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in s.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    h
}

#[inline]
fn emit_delta_section(out: &mut String, fragment: &str, cached_hash: &mut u64, allow_delta: bool) {
    let h = fnv1a64(fragment);
    if !allow_delta || h != *cached_hash {
        out.push(',');
        out.push_str(fragment);
        *cached_hash = h;
    }
}

fn build_state_json(machine: &Machine, session: &mut UiSession, q: &StateQuery) -> String {
    let sel = session
        .selected_hart
        .min(machine.harts.len().saturating_sub(1));
    let hart = &machine.harts[sel];
    let prev = session.prev_regs.get(sel).copied().unwrap_or(hart.regs);

    let cur_key = (
        q.mem_addr,
        q.mem_len,
        q.mem_virt,
        q.disasm_addr,
        q.disasm_virt,
        sel,
    );
    let mut delta_state = session.deltas.remove(&q.cid).unwrap_or_default();
    let allow_delta =
        q.delta && q.client_ver != 0 && delta_state.has_baseline && cur_key == delta_state.last_key;
    delta_state.last_key = cur_key;

    let total_instret: u64 = machine.harts.iter().map(|h| h.instret).sum();
    let wfi = machine.harts.iter().all(|h| h.wfi || h.halted) && !machine.should_stop();
    let prof_enabled = hart.profiler.is_some();

    let (u_start, u_end, u_bytes) = session.uart_tap.read_tx_since(q.uart_from);
    let uart_text = String::from_utf8_lossy(&u_bytes);

    let mut out = String::with_capacity(4096);
    out.push('{');
    out.push_str(&format!(
        "\"ver\":{},\"delta\":{},\"running\":{},\"halted\":{},\"wfi\":{},\"block_cache\":{},\"prof_enabled\":{},\"selected_hart\":{},\"instret\":{},\"total_instret\":{},\"mips\":{:.2},\"mtime\":{}",
        session.state_ver,
        allow_delta,
        session.running,
        machine.should_stop(),
        wfi,
        hart.block_cache_enabled,
        prof_enabled,
        sel,
        hart.instret,
        total_instret,
        session.mips,
        machine.bus.clint.mtime,
    ));
    if !allow_delta {
        out.push_str(&format!(
            ",\"smp\":{},\"machine\":\"{}\",\"ram_mb\":{},\"exts\":{{\"c\":{},\"f\":{},\"d\":{},\"b\":{},\"zicond\":{},\"custom\":{}}}",
            machine.harts.len(),
            if matches!(machine.bus.machine, crate::bus::MachineKind::Virt) {
                "virt"
            } else {
                "mini"
            },
            machine.bus.ram.len() / (1024 * 1024),
            hart.enable_c,
            hart.enable_f,
            hart.enable_d,
            hart.enable_b,
            hart.enable_zicond,
            hart.extension.is_some(),
        ));
    }
    out.push_str(&format!(
        ",\"tt\":{{\"oldest\":{},\"max\":{},\"checkpoints\":{}}},\"cow\":{{\"ready\":{},\"last_restored_pages\":{}}}",
        session.tt.oldest_instret(),
        session.tt.recorded_max_instret,
        session.tt.checkpoint_count(),
        session.cow_baseline.is_some(),
        session.cow_last_restored_pages,
    ));

    // Dynamic GPR + optional heavy CSR/PMP sub-objects
    let mut csrs_sec = String::with_capacity(512);
    let c = &hart.csr;
    let satp_mode = if (c.satp >> 31) != 0 { "Sv32" } else { "Bare" };
    let asid = (c.satp >> 22) & 0x1FF;
    let root_ppn = c.satp & 0x3F_FFFF;
    csrs_sec.push_str(&format!(
        "\"csrs\":{{\"mstatus\":{},\"misa\":{},\"mie\":{},\"mip\":{},\"mtvec\":{},\"mepc\":{},\"mcause\":{},\"mcause_str\":\"{}\",\"mtval\":{},\"satp\":{},\"satp_mode\":\"{}\",\"asid\":{},\"root_ppn\":{},\"stvec\":{},\"sepc\":{},\"scause\":{},\"scause_str\":\"{}\",\"stval\":{},\"stimecmp\":\"{:#018x}\",\"fcsr\":{}}}",
        c.mstatus, c.misa, c.mie, c.mip, c.mtvec, c.mepc, c.mcause,
        cause_desc(c.mcause), c.mtval, c.satp, satp_mode, asid, root_ppn,
        c.stvec, c.sepc, c.scause, cause_desc(c.scause), c.stval, c.stimecmp, c.fcsr,
    ));
    let mut pmp_sec = String::with_capacity(512);
    pmp_sec.push_str("\"pmp\":[");
    for (idx, (cfg, lo, hi)) in c.pmp.decoded_entries().iter().enumerate() {
        if idx > 0 {
            pmp_sec.push(',');
        }
        let mode = match cfg & (3 << 3) {
            8 => "TOR",
            16 => "NA4",
            24 => "NAPOT",
            _ => "OFF",
        };
        let perms = format!(
            "{}{}{}{}",
            if (cfg & 1) != 0 { 'R' } else { '-' },
            if (cfg & 2) != 0 { 'W' } else { '-' },
            if (cfg & 4) != 0 { 'X' } else { '-' },
            if (cfg & 0x80) != 0 { 'L' } else { '-' },
        );
        pmp_sec.push_str(&format!(
            "{{\"idx\":{idx},\"cfg\":{cfg},\"mode\":\"{mode}\",\"perms\":\"{perms}\",\"lo\":\"{lo:#010x}\",\"hi\":\"{hi:#010x}\"}}"
        ));
    }
    pmp_sec.push(']');

    out.push_str(&format!(
        ",\"hart\":{{\"id\":{},\"pc\":\"{:#010x}\",\"pc_u32\":{},\"priv\":\"{}\",\"regs\":[",
        hart.hart_id,
        hart.pc,
        hart.pc,
        priv_label(hart.priv_mode),
    ));
    for (i, &r) in hart.regs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&r.to_string());
    }
    out.push_str("],\"prev_regs\":[");
    for (i, &r) in prev.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&r.to_string());
    }
    out.push_str("],\"fprs\":[");
    if hart.enable_f || hart.enable_d {
        for (i, &f) in hart.fprs.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&format!("\"{f:#018x}\""));
        }
    }
    out.push(']');
    emit_delta_section(&mut out, &csrs_sec, &mut delta_state.csrs, allow_delta);
    emit_delta_section(&mut out, &pmp_sec, &mut delta_state.pmp, allow_delta);
    out.push('}');

    out.push_str(&format!(
        ",\"plic\":{{\"virtio_blk\":{},\"virtio_rng\":{},\"virtio_9p\":{},\"virtio_net\":{},\"virtio_gpu\":{},\"virtio_input\":{},\"uart\":{},\"rtc\":{}}}",
        machine.bus.virtio.irq_pending(),
        machine.bus.virtio_rng.irq_pending(),
        machine.bus.virtio_9p.irq_pending(),
        machine.bus.virtio_net.irq_pending(),
        machine.bus.virtio_gpu.irq_pending(),
        machine.bus.virtio_input.irq_pending(),
        machine.bus.uart.irq_pending(),
        machine.bus.rtc.irq_enabled && machine.bus.rtc.irq_status,
    ));
    out.push_str(&format!(
        ",\"display\":{{\"enabled\":{},\"width\":{},\"height\":{},\"seq\":{},\"frames\":{}}}",
        machine.bus.display.enabled,
        machine.bus.display.width,
        machine.bus.display.height,
        machine.bus.display.dirty_seq,
        machine.bus.display.frames_flushed,
    ));

    // Watchpoints section
    let mut wp_sec = String::with_capacity(128);
    wp_sec.push_str("\"watchpoints\":[");
    for (i, wp) in hart.watchpoints.iter().enumerate() {
        if i > 0 {
            wp_sec.push(',');
        }
        let ks = match wp.kind {
            1 => "W",
            2 => "R",
            _ => "RW",
        };
        wp_sec.push_str(&format!(
            "{{\"addr\":\"{:#010x}\",\"len\":{},\"kind\":\"{ks}\"}}",
            wp.addr, wp.len
        ));
    }
    wp_sec.push(']');
    emit_delta_section(&mut out, &wp_sec, &mut delta_state.watchpoints, allow_delta);

    // Coverage section
    let mut cov_sec = String::with_capacity(256);
    let cov_iter = machine.harts.iter().filter_map(|h| h.coverage.as_deref());
    append_cov_json_from(&mut cov_sec, cov_iter);
    emit_delta_section(&mut out, &cov_sec, &mut delta_state.cov, allow_delta);

    // Peripherals section
    let mut dev_sec = String::with_capacity(512);
    append_peripherals_json(&mut dev_sec, machine);
    emit_delta_section(
        &mut out,
        &dev_sec,
        &mut delta_state.peripherals,
        allow_delta,
    );

    // Disassembly section
    let mut dis_sec = String::with_capacity(1536);
    let disasm_base = q.disasm_addr.unwrap_or(hart.pc);
    dis_sec.push_str(&format!(
        "\"disasm_base\":\"{disasm_base:#010x}\",\"disasm_follow\":{},\"disasm_virt\":{},\"disasm\":[",
        q.disasm_addr.is_none(),
        q.disasm_virt
    ));
    append_disasm_json(
        &mut dis_sec,
        hart,
        &machine.bus.ram,
        &machine.bus.symbols,
        &session.breakpoints,
        q,
    );
    dis_sec.push(']');
    emit_delta_section(&mut out, &dis_sec, &mut delta_state.disasm, allow_delta);

    // Memory section
    let mut mem_sec = String::with_capacity(768);
    append_mem_json(&mut mem_sec, hart, &machine.bus.ram, q);
    emit_delta_section(&mut out, &mem_sec, &mut delta_state.mem, allow_delta);

    // Profiler + Flamegraph section
    let mut prof_sec = String::with_capacity(1024);
    append_prof_json(&mut prof_sec, hart, &machine.bus.symbols);
    emit_delta_section(&mut out, &prof_sec, &mut delta_state.prof, allow_delta);

    // Fuzz crash bundles section + Live Fuzzer studio state
    let mut crash_sec = String::with_capacity(512);
    append_crashes_json(&mut crash_sec, session.fuzz_dir.as_deref());
    emit_delta_section(&mut out, &crash_sec, &mut delta_state.crashes, allow_delta);
    append_live_fuzz_json(&mut out, session);

    // Events section
    let mut ev_sec = String::from("\"events\":[");
    for (i, ev) in session.events.iter().enumerate() {
        if i > 0 {
            ev_sec.push(',');
        }
        ev_sec.push('"');
        push_json_escaped(&mut ev_sec, ev);
        ev_sec.push('"');
    }
    ev_sec.push(']');
    emit_delta_section(&mut out, &ev_sec, &mut delta_state.events, allow_delta);

    delta_state.has_baseline = true;
    if session.deltas.len() >= 16 {
        session.deltas.clear();
    }
    session.deltas.insert(q.cid, delta_state);

    out.push_str(&format!(
        ",\"uart\":{{\"start\":{u_start},\"end\":{u_end},\"text\":\""
    ));
    push_json_escaped(&mut out, &uart_text);
    out.push_str("\"}}");
    out
}

fn append_cov_json_from<'a>(out: &mut String, covs: impl Iterator<Item = &'a CoverageMap>) {
    let mut cov_enabled = false;
    let mut cov_unique = 0usize;
    let mut cov_total = 0u64;
    let mut buckets = [0u8; 64];
    let step = COVERAGE_MAP_SIZE / 64;
    for cov in covs {
        cov_enabled = true;
        cov_unique = cov_unique.max(cov.unique_edges);
        cov_total = cov_total.saturating_add(cov.total_edges);
        for (bi, slot) in buckets.iter_mut().enumerate() {
            let start = bi * step;
            let max_val = cov.bitmap[start..start + step]
                .iter()
                .copied()
                .max()
                .unwrap_or(0);
            *slot = (*slot).max(max_val);
        }
    }
    out.push_str(&format!(
        "\"cov\":{{\"enabled\":{cov_enabled},\"unique\":{cov_unique},\"total\":{cov_total},\"buckets\":["
    ));
    for (i, b) in buckets.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&b.to_string());
    }
    out.push_str("]}");
}

fn append_prof_json(out: &mut String, hart: &Hart, syms: &[crate::elf::ElfSymbol]) {
    append_prof_json_opt(out, hart.profiler.as_deref(), syms);
}

fn append_prof_json_opt(
    out: &mut String,
    prof: Option<&CallProfiler>,
    syms: &[crate::elf::ElfSymbol],
) {
    let Some(prof) = prof else {
        out.push_str(
            "\"prof\":{\"enabled\":false,\"samples\":0,\"steps\":0,\"hotspots\":[],\"flame\":[]}",
        );
        return;
    };
    let hotspots = prof.top_hotspots(syms, 12);
    let flame = prof.build_flame_nodes(syms, 0.5);
    out.push_str(&format!(
        "\"prof\":{{\"enabled\":true,\"samples\":{},\"steps\":{},\"hotspots\":[",
        prof.total_samples, prof.steps_seen
    ));
    for (i, h) in hotspots.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        if h.addr > u32::MAX as u64 {
            out.push_str(&format!("{{\"addr\":\"{:#018x}\",\"name\":\"", h.addr));
        } else {
            out.push_str(&format!("{{\"addr\":\"{:#010x}\",\"name\":\"", h.addr));
        }
        push_json_escaped(out, &h.name);
        out.push_str(&format!(
            "\",\"samples\":{},\"pct\":{:.2}}}",
            h.samples, h.pct
        ));
    }
    out.push_str("],\"flame\":[");
    for (i, f) in flame.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        if f.addr > u32::MAX as u64 {
            out.push_str(&format!(
                "{{\"d\":{},\"x\":{:.2},\"w\":{:.2},\"addr\":\"{:#018x}\",\"name\":\"",
                f.depth, f.x0, f.width, f.addr
            ));
        } else {
            out.push_str(&format!(
                "{{\"d\":{},\"x\":{:.2},\"w\":{:.2},\"addr\":\"{:#010x}\",\"name\":\"",
                f.depth, f.x0, f.width, f.addr
            ));
        }
        push_json_escaped(out, &f.name);
        out.push_str(&format!("\",\"s\":{}}}", f.samples));
    }
    out.push_str("]}");
}

fn append_live_fuzz_values(
    out: &mut String,
    running: bool,
    stats: Option<&fuzz::FuzzStats>,
    ram_addr: Option<u64>,
    inject_uart: bool,
    seed_count: usize,
) {
    let ram_str = ram_addr
        .map(|a| format!("\"{a:#010x}\""))
        .unwrap_or_else(|| "null".to_string());
    if let Some(s) = stats {
        out.push_str(&format!(
            ",\"fuzz\":{{\"active\":{running},\"ready\":true,\"iterations\":{},\"eps\":{:.1},\"edges\":{},\"corpus\":{},\"cmplog_hits\":{},\"cmplog_entries\":{},\"total_crashes\":{},\"unique_crashes\":{},\"timeouts\":{},\"dirty_pages\":{},\"ram_addr\":{ram_str},\"uart\":{inject_uart}}}",
            s.iterations,
            s.execs_per_sec,
            s.unique_edges,
            s.corpus_len,
            s.cmplog_hits,
            s.cmplog_entries,
            s.total_crashes,
            s.unique_crashes,
            s.timeouts,
            s.total_dirty_pages_restored,
        ));
    } else if ram_addr.is_some() || inject_uart || seed_count > 0 {
        out.push_str(&format!(
            ",\"fuzz\":{{\"active\":false,\"ready\":false,\"iterations\":0,\"eps\":0.0,\"edges\":0,\"corpus\":{seed_count},\"cmplog_hits\":0,\"cmplog_entries\":0,\"total_crashes\":0,\"unique_crashes\":0,\"timeouts\":0,\"dirty_pages\":0,\"ram_addr\":{ram_str},\"uart\":{inject_uart}}}",
        ));
    } else {
        out.push_str(",\"fuzz\":{\"active\":false,\"ready\":false,\"iterations\":0,\"eps\":0.0,\"edges\":0,\"corpus\":0,\"cmplog_hits\":0,\"cmplog_entries\":0,\"total_crashes\":0,\"unique_crashes\":0,\"timeouts\":0,\"dirty_pages\":0,\"ram_addr\":null,\"uart\":false}");
    }
}

fn append_live_fuzz_json(out: &mut String, session: &UiSession) {
    if let Some(ref eng) = session.fuzz_engine {
        append_live_fuzz_values(
            out,
            session.fuzz_running,
            Some(&eng.stats),
            eng.cfg.ram_addr_u64(),
            eng.cfg.inject_uart,
            eng.corpus.len(),
        );
    } else if let Some(ref dcfg) = session.fuzz_cfg_default {
        append_live_fuzz_values(
            out,
            false,
            None,
            dcfg.ram_addr_u64(),
            dcfg.inject_uart,
            session.fuzz_initial_seeds.len(),
        );
    } else {
        append_live_fuzz_values(out, false, None, None, false, 0);
    }
}

fn append_crashes_json(out: &mut String, fuzz_dir: Option<&Path>) {
    let Some(dir) = fuzz_dir else {
        out.push_str("\"crashes\":[]");
        return;
    };
    let list = fuzz::list_crash_bundles(dir);
    out.push_str("\"crashes\":[");
    for (i, (dir_name, meta)) in list.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let has_replay = dir
            .join("crashes")
            .join(dir_name)
            .join("repro.rec")
            .exists()
            && dir
                .join("crashes")
                .join(dir_name)
                .join("seed.snap")
                .exists();
        out.push_str("{\"dir\":\"");
        push_json_escaped(out, dir_name);
        out.push_str(&format!("\",\"has_replay\":{has_replay},\"meta\":{meta}}}"));
    }
    out.push(']');
}

fn append_peripherals_json(out: &mut String, machine: &Machine) {
    let blk = &machine.bus.virtio;
    let rng = &machine.bus.virtio_rng;
    let p9 = &machine.bus.virtio_9p;
    let net = &machine.bus.virtio_net;
    let (p9_root, p9_fids) = p9.telemetry();
    let (net_mode, net_rx, net_udp, net_tcp) = net.backend.telemetry();
    let mac = &net.backend.guest_mac;
    let ip = &net.backend.guest_ip;
    let rtc = &machine.bus.rtc;
    let clint = &machine.bus.clint;

    out.push_str(&format!(
        "\"peripherals\":{{\"blk\":{{\"attached\":{},\"backend\":\"{}\",\"bytes\":{},\"dirty\":{},\"qnum\":{},\"qready\":{},\"irq\":{}}},",
        blk.is_attached(),
        blk.backend_kind(),
        blk.capacity_bytes(),
        blk.dirty,
        blk.mmio.queue_num,
        blk.mmio.queue_ready != 0,
        blk.irq_pending(),
    ));
    out.push_str(&format!(
        "\"rng\":{{\"attached\":{},\"qnum\":{},\"qready\":{},\"irq\":{}}},",
        rng.mmio.attached,
        rng.mmio.queue_num,
        rng.mmio.queue_ready != 0,
        rng.irq_pending(),
    ));
    out.push_str(&format!(
        "\"p9\":{{\"attached\":{},\"tag\":\"",
        p9.is_attached()
    ));
    push_json_escaped(out, p9.mount_tag());
    out.push_str("\",\"root\":\"");
    if let Some(root) = &p9_root {
        push_json_escaped(out, root);
    }
    out.push_str(&format!(
        "\",\"fids\":{p9_fids},\"qnum\":{},\"qready\":{},\"irq\":{}}},",
        p9.mmio.queue_num,
        p9.mmio.queue_ready != 0,
        p9.irq_pending(),
    ));
    out.push_str(&format!(
        "\"net\":{{\"attached\":{},\"mode\":\"{net_mode}\",\"mac\":\"{:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x}\",\"ip\":\"{}.{}.{}.{}\",\"rx_queued\":{net_rx},\"udp\":{net_udp},\"tcp\":{net_tcp},\"irq\":{}}},",
        net.mmio.attached,
        mac[0], mac[1], mac[2], mac[3], mac[4], mac[5],
        ip[0], ip[1], ip[2], ip[3],
        net.irq_pending(),
    ));
    out.push_str(&format!(
        "\"rtc\":{{\"offset_ns\":{},\"alarm_armed\":{},\"irq\":{}}},",
        rtc.offset_ns,
        rtc.alarm_armed,
        rtc.irq_enabled && rtc.irq_status,
    ));
    out.push_str(&format!(
        "\"gpu\":{{\"attached\":{},\"width\":{},\"height\":{},\"frames\":{},\"irq\":{}}},",
        machine.bus.virtio_gpu.mmio.attached,
        machine.bus.display.width,
        machine.bus.display.height,
        machine.bus.display.frames_flushed,
        machine.bus.virtio_gpu.irq_pending(),
    ));
    out.push_str(&format!(
        "\"input\":{{\"attached\":{},\"events\":{},\"pending\":{},\"irq\":{}}},",
        machine.bus.virtio_input.mmio.attached,
        machine.bus.virtio_input.total_events,
        machine.bus.virtio_input.pending.len(),
        machine.bus.virtio_input.irq_pending(),
    ));
    out.push_str(&format!(
        "\"clint\":{{\"mtime\":{},\"msip0\":{},\"mtimecmp0\":{}}}}}",
        clint.mtime, clint.msips[0], clint.mtimecmps[0],
    ));
}

fn append_disasm_json(
    out: &mut String,
    hart: &Hart,
    ram: &[u8],
    syms: &[crate::elf::ElfSymbol],
    breakpoints: &HashSet<u32>,
    q: &StateQuery,
) {
    let follow = q.disasm_addr.is_none();
    let use_virt = follow || q.disasm_virt;
    let eff_priv = if follow {
        hart.priv_mode
    } else if use_virt && (hart.csr.satp >> 31) != 0 {
        hart.priv_mode.min(PRIV_SUPERVISOR)
    } else {
        PRIV_MACHINE
    };
    let mut cur_addr = q.disasm_addr.unwrap_or(hart.pc);
    for i in 0..20 {
        let Some(pa) = (if use_virt {
            hart.mmu
                .peek_translate(cur_addr, eff_priv, hart.csr.satp, ram)
        } else {
            Some(cur_addr)
        }) else {
            break;
        };
        let Some(lo) = peek_ram_u16(ram, pa) else {
            break;
        };
        let (ir, len, text) = if hart.enable_c && (lo & 0x3) != 0x3 {
            let text = rvc::expand_fd(lo, hart.enable_f, hart.enable_d)
                .map(|exp| disasm::disassemble(exp, cur_addr))
                .unwrap_or_else(|| format!("c.illegal {lo:#06x}"));
            (lo as u32, 2u32, text)
        } else {
            let Some(hi_pa) = (if use_virt {
                hart.mmu
                    .peek_translate(cur_addr.wrapping_add(2), eff_priv, hart.csr.satp, ram)
            } else {
                Some(cur_addr.wrapping_add(2))
            }) else {
                break;
            };
            let Some(hi) = peek_ram_u16(ram, hi_pa) else {
                break;
            };
            let ir = (lo as u32) | ((hi as u32) << 16);
            (ir, 4u32, disasm::disassemble(ir, cur_addr))
        };
        if i > 0 {
            out.push(',');
        }
        let is_pc = use_virt && cur_addr == hart.pc;
        let has_bp = breakpoints.contains(&cur_addr);
        out.push_str(&format!(
            "{{\"va\":\"{cur_addr:#010x}\",\"pa\":\"{pa:#010x}\",\"raw\":\"{}\",\"len\":{len},\"text\":\"",
            if len == 2 {
                format!("{ir:#06x}")
            } else {
                format!("{ir:#010x}")
            }
        ));
        push_json_escaped(out, &text);
        out.push_str(&format!("\",\"is_pc\":{is_pc},\"bp\":{has_bp}"));
        if let Some((sym_name, off, _)) = crate::elf::resolve_symbol(syms, cur_addr as u64) {
            out.push_str(",\"sym\":\"");
            if off == 0 {
                push_json_escaped(out, sym_name);
            } else {
                push_json_escaped(out, &format!("{sym_name}+{off:#x}"));
            }
            out.push('"');
        }
        out.push('}');
        cur_addr = cur_addr.wrapping_add(len);
    }
}

fn append_mem_json(out: &mut String, hart: &Hart, ram: &[u8], q: &StateQuery) {
    let eff_priv = if q.mem_virt && (hart.csr.satp >> 31) != 0 {
        hart.priv_mode.min(PRIV_SUPERVISOR)
    } else {
        PRIV_MACHINE
    };
    let walk = if q.mem_virt {
        hart.mmu.peek_walk_details(q.mem_addr, hart.csr.satp, ram)
    } else {
        None
    };
    let pa = if q.mem_virt {
        hart.mmu
            .peek_translate(q.mem_addr, eff_priv, hart.csr.satp, ram)
    } else {
        Some(q.mem_addr)
    };
    let mut hex = String::with_capacity(q.mem_len * 2);
    let mut ok = false;
    if let Some(base_pa) = pa {
        for off in 0..q.mem_len {
            let byte_va = q.mem_addr.wrapping_add(off as u32);
            let cur_pa = if q.mem_virt && ((byte_va & 0xFFF) == 0 || off == 0) {
                match hart
                    .mmu
                    .peek_translate(byte_va, eff_priv, hart.csr.satp, ram)
                {
                    Some(p) => p,
                    None => break,
                }
            } else {
                base_pa.wrapping_add(off as u32)
            };
            let Some(b) = peek_ram_u8(ram, cur_pa) else {
                break;
            };
            hex.push_str(&format!("{b:02x}"));
            ok = true;
        }
    }
    let pa_disp = pa.unwrap_or(0);
    let pte_str = match walk {
        Some((_, pte_pa, pte, superp)) => format!(
            "{} PTE@{:#010x}={:#010x} [{}{}{}{}{}{}{}{}]",
            if superp { "4MiB" } else { "4KiB" },
            pte_pa,
            pte,
            if (pte & 1) != 0 { 'V' } else { '-' },
            if (pte & 2) != 0 { 'R' } else { '-' },
            if (pte & 4) != 0 { 'W' } else { '-' },
            if (pte & 8) != 0 { 'X' } else { '-' },
            if (pte & 16) != 0 { 'U' } else { '-' },
            if (pte & 32) != 0 { 'G' } else { '-' },
            if (pte & 64) != 0 { 'A' } else { '-' },
            if (pte & 128) != 0 { 'D' } else { '-' },
        ),
        None => String::new(),
    };
    out.push_str(&format!(
        "\"mem\":{{\"addr\":{},\"virt\":{},\"pa\":\"{pa_disp:#010x}\",\"pte\":\"{pte_str}\",\"ok\":{ok},\"hex\":\"{hex}\"}}",
        q.mem_addr, q.mem_virt
    ));
}

fn peek_ram_u8(ram: &[u8], pa: u32) -> Option<u8> {
    let off = pa.checked_sub(RAM_BASE)? as usize;
    ram.get(off).copied()
}

fn peek_ram_u16(ram: &[u8], pa: u32) -> Option<u16> {
    let off = pa.checked_sub(RAM_BASE)? as usize;
    let slice = ram.get(off..off + 2)?;
    Some(u16::from_le_bytes([slice[0], slice[1]]))
}

fn priv_label(mode: u8) -> &'static str {
    match mode {
        PRIV_MACHINE => "M",
        PRIV_SUPERVISOR => "S",
        _ => "U",
    }
}

fn cause_desc(cause: u32) -> &'static str {
    if cause == 0 {
        return "-";
    }
    if (cause >> 31) != 0 {
        return match cause & 0x7FFF_FFFF {
            1 => "SSoftwareIRQ",
            3 => "MSoftwareIRQ",
            5 => "STimerIRQ",
            7 => "MTimerIRQ",
            9 => "SExternalIRQ",
            11 => "MExternalIRQ",
            _ => "Interrupt",
        };
    }
    match cause {
        1 => "InstrAccessFault",
        2 => "IllegalInstr",
        3 => "Breakpoint",
        4 => "LoadMisaligned",
        5 => "LoadAccessFault",
        6 => "StoreMisaligned",
        7 => "StoreAccessFault",
        8 => "EcallU",
        9 => "EcallS",
        11 => "EcallM",
        12 => "InstrPageFault",
        13 => "LoadPageFault",
        15 => "StorePageFault",
        _ => "Exception",
    }
}

fn push_json_escaped(out: &mut String, s: &str) {
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
}

fn decode_hex_loose(s: &str) -> Option<Vec<u8>> {
    let cleaned: String = s.chars().filter(|c| c.is_ascii_hexdigit()).collect();
    if cleaned.is_empty() || (cleaned.len() & 1) != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(cleaned.len() / 2);
    for i in (0..cleaned.len()).step_by(2) {
        out.push(u8::from_str_radix(&cleaned[i..i + 2], 16).ok()?);
    }
    Some(out)
}

fn query_param(query: &str, key: &str) -> Option<String> {
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if k == key {
                return Some(url_decode(v));
            }
        }
    }
    None
}

fn url_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(b) = u8::from_str_radix(hex, 16) {
                    out.push(b);
                    i += 3;
                    continue;
                }
            }
        } else if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn parse_u32_flex(s: &str) -> Option<u32> {
    let s = s.trim();
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u32::from_str_radix(hex, 16).ok()
    } else {
        s.parse::<u32>().ok()
    }
}

fn parse_gpr_loose(s: &str) -> Option<u8> {
    let l = s.trim().to_ascii_lowercase();
    let idx = match l.as_str() {
        "zero" => 0,
        "ra" => 1,
        "sp" => 2,
        "gp" => 3,
        "tp" => 4,
        "t0" => 5,
        "t1" => 6,
        "t2" => 7,
        "s0" | "fp" => 8,
        "s1" => 9,
        "a0" => 10,
        "a1" => 11,
        "a2" => 12,
        "a3" => 13,
        "a4" => 14,
        "a5" => 15,
        "a6" => 16,
        "a7" => 17,
        _ => l.strip_prefix('x').unwrap_or(&l).parse::<u8>().ok()?,
    };
    (idx < 32).then_some(idx)
}

/// Finds top-level JSON object key `key` while skipping string literals and nested objects/arrays.
fn find_json_field_value<'a>(json: &'a str, key: &str) -> Option<&'a str> {
    let bytes = json.as_bytes();
    let mut i = 0usize;
    let mut depth = 0usize;

    while i < bytes.len() {
        match bytes[i] {
            b'{' | b'[' => {
                depth += 1;
                i += 1;
            }
            b'}' | b']' => {
                depth = depth.saturating_sub(1);
                i += 1;
            }
            b'"' => {
                let start = i + 1;
                i += 1;
                let mut esc = false;
                while i < bytes.len() {
                    let b = bytes[i];
                    if esc {
                        esc = false;
                    } else if b == b'\\' {
                        esc = true;
                    } else if b == b'"' {
                        break;
                    }
                    i += 1;
                }
                if i >= bytes.len() {
                    return None;
                }
                let raw_str = &json[start..i];
                i += 1;
                if depth == 1 && raw_str == key {
                    let mut j = i;
                    while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    if j < bytes.len() && bytes[j] == b':' {
                        return Some(json[j + 1..].trim_start());
                    }
                }
            }
            _ => i += 1,
        }
    }
    None
}

fn json_get_str(json: &str, key: &str) -> Option<String> {
    let rest = find_json_field_value(json, key)?;
    let rest = rest.strip_prefix('"')?;
    let mut out = String::new();
    let mut chars = rest.chars();
    while let Some(ch) = chars.next() {
        if ch == '"' {
            return Some(out);
        }
        if ch == '\\' {
            match chars.next()? {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                'b' => out.push('\x08'),
                'u' => {
                    let mut hex = String::with_capacity(4);
                    for _ in 0..4 {
                        hex.push(chars.next()?);
                    }
                    if let Ok(cp) = u32::from_str_radix(&hex, 16) {
                        if let Some(c) = char::from_u32(cp) {
                            out.push(c);
                        }
                    }
                }
                other => out.push(other),
            }
        } else {
            out.push(ch);
        }
    }
    None
}

fn json_get_u64(json: &str, key: &str) -> Option<u64> {
    let rest = find_json_field_value(json, key)?;
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    rest[..end].parse::<u64>().ok()
}

fn json_get_i64(json: &str, key: &str) -> Option<i64> {
    let rest = find_json_field_value(json, key)?;
    let mut chars = rest.char_indices();
    let mut end = 0usize;
    for (idx, ch) in &mut chars {
        if (idx == 0 && (ch == '-' || ch == '+')) || ch.is_ascii_digit() {
            end = idx + ch.len_utf8();
        } else {
            break;
        }
    }
    if end == 0 {
        None
    } else {
        rest[..end].parse::<i64>().ok()
    }
}

fn parse_u64_flex(s: &str) -> Option<u64> {
    let s = s.trim();
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).ok()
    } else {
        s.parse::<u64>().ok()
    }
}

fn dispatch_input_json(body: &str) -> Option<UiCommand> {
    let kind = json_get_str(body, "kind")?;
    match kind.as_str() {
        "key" => {
            let code = json_get_u64(body, "code")? as u16;
            let down = json_get_bool(body, "down").unwrap_or(true);
            Some(UiCommand::InputKey { code, down })
        }
        "mouse" => {
            let dx = json_get_i64(body, "dx").unwrap_or(0) as i32;
            let dy = json_get_i64(body, "dy").unwrap_or(0) as i32;
            let btn = json_get_u64(body, "btn").map(|b| {
                let code = match b {
                    0 => crate::gpu::BTN_LEFT,
                    2 => crate::gpu::BTN_RIGHT,
                    _ => crate::gpu::BTN_LEFT,
                };
                (code, json_get_bool(body, "down").unwrap_or(true))
            });
            Some(UiCommand::InputMouse { dx, dy, btn })
        }
        _ => None,
    }
}

/// Starts the live HTTP Visual UI server on `addr` for an RV64 `Machine64`.
pub fn serve_machine64_ui(
    machine: &mut Machine64,
    addr: &str,
    start_paused: bool,
) -> io::Result<()> {
    serve_machine64_ui_with_fuzz_cfg(machine, addr, start_paused, None, None)
}

/// Starts the live HTTP Visual UI server for RV64 with optional `--fuzz-out` crash triage and live fuzzer config.
pub fn serve_machine64_ui_with_fuzz_cfg(
    machine: &mut Machine64,
    addr: &str,
    start_paused: bool,
    fuzz_dir: Option<&Path>,
    live_fuzz: Option<(fuzz::FuzzConfig, Vec<Vec<u8>>)>,
) -> io::Result<()> {
    let listener = TcpListener::bind(addr)?;
    let bound = listener.local_addr()?;
    eprintln!("Web Inspector UI (rv64) listening at http://{bound}");
    serve_machine64_ui_listener_with_fuzz_cfg(listener, machine, start_paused, fuzz_dir, live_fuzz)
}

struct UiSession64 {
    running: bool,
    state_ver: u64,
    own_tape: bool,
    selected_hart: usize,
    breakpoints: HashSet<u64>,
    temp_bp: Option<u64>,
    prev_regs: Vec<[u64; 32]>,
    events: VecDeque<String>,
    cow_baseline: Option<CowSnapshot64>,
    cow_last_restored_pages: usize,
    tt: TimeTravelEngine64,
    uart_tap: Arc<UiUartTap>,
    mips: f64,
    mips_window_start: Instant,
    mips_window_instret: u64,
    fuzz_dir: Option<PathBuf>,
    fuzz_engine: Option<fuzz::FuzzerEngine64>,
    fuzz_running: bool,
    fuzz_cfg_default: Option<fuzz::FuzzConfig>,
    fuzz_initial_seeds: Vec<Vec<u8>>,
}

impl UiSession64 {
    fn new(
        machine: &mut Machine64,
        start_paused: bool,
        fuzz_dir: Option<PathBuf>,
        live_fuzz: Option<(fuzz::FuzzConfig, Vec<Vec<u8>>)>,
    ) -> Self {
        let uart_tap = machine.bus.uart.attach_ui_tap();
        let interval = if start_paused {
            DENSE_TT_INTERVAL
        } else {
            COARSE_TT_INTERVAL
        };
        let own_tape = machine.bus.recorder.mode == ReplayMode::Off;
        if own_tape {
            machine.bus.recorder.mode = ReplayMode::Record;
        }
        let cow_baseline = Some(CowSnapshot64::capture_machine(machine));
        let mut tt = TimeTravelEngine64::new(&machine.harts, &mut machine.bus, interval, 128);
        tt.prune_old_events = own_tape;
        let prev_regs = machine.harts.iter().map(|h| h.regs).collect();
        let total_ins: u64 = machine.harts.iter().map(|h| h.csr.minstret).sum();
        let mut events = VecDeque::with_capacity(32);
        events.push_back(format!(
            "RV64 UI session initialized (pc={:#018x}, state={})",
            machine.harts[0].pc,
            if start_paused { "PAUSED" } else { "RUNNING" }
        ));
        Self {
            running: !start_paused,
            state_ver: 1,
            own_tape,
            selected_hart: 0,
            breakpoints: HashSet::new(),
            temp_bp: None,
            prev_regs,
            events,
            cow_baseline,
            cow_last_restored_pages: 0,
            tt,
            uart_tap,
            mips: 0.0,
            mips_window_start: Instant::now(),
            mips_window_instret: total_ins,
            fuzz_dir,
            fuzz_engine: None,
            fuzz_running: false,
            fuzz_cfg_default: live_fuzz.as_ref().map(|(c, _)| c.clone()),
            fuzz_initial_seeds: live_fuzz.map(|(_, s)| s).unwrap_or_default(),
        }
    }

    fn push_event(&mut self, msg: String) {
        if self.events.len() >= 32 {
            self.events.pop_front();
        }
        self.events.push_back(msg);
        self.state_ver = self.state_ver.wrapping_add(1).max(1);
    }
}

/// Drives the live HTTP UI server over a pre-bound `TcpListener` for RV64 `Machine64`.
pub fn serve_machine64_ui_listener(
    listener: TcpListener,
    machine: &mut Machine64,
    start_paused: bool,
) -> io::Result<()> {
    serve_machine64_ui_listener_with_fuzz_cfg(listener, machine, start_paused, None, None)
}

/// Drives the live HTTP UI server over a pre-bound `TcpListener` for RV64 `Machine64` with optional fuzzing.
pub fn serve_machine64_ui_listener_with_fuzz_cfg(
    listener: TcpListener,
    machine: &mut Machine64,
    start_paused: bool,
    fuzz_dir: Option<&Path>,
    live_fuzz: Option<(fuzz::FuzzConfig, Vec<Vec<u8>>)>,
) -> io::Result<()> {
    let mut session = UiSession64::new(
        machine,
        start_paused,
        fuzz_dir.map(Path::to_path_buf),
        live_fuzz,
    );
    let hub = Arc::new(UiMailbox::new());
    let tap = Arc::clone(&session.uart_tap);
    let shutdown = Arc::new(AtomicBool::new(false));
    let _ = listener.set_nonblocking(true);

    let active_clients = Arc::new(AtomicUsize::new(0));
    let accept_hub = Arc::clone(&hub);
    let accept_tap = Arc::clone(&tap);
    let accept_shut = Arc::clone(&shutdown);
    let accept_clients = Arc::clone(&active_clients);
    let accept_thread = thread::spawn(move || {
        while !accept_shut.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((stream, _)) => {
                    spawn_ui_client(
                        &accept_clients,
                        stream,
                        Arc::clone(&accept_hub),
                        Arc::clone(&accept_tap),
                        Arc::clone(&accept_shut),
                    );
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(15));
                }
                Err(_) => break,
            }
        }
    });

    let should_stop = |m: &Machine64| {
        m.harts.iter().all(|h| h.halted)
            || m.bus.tohost_value64.is_some()
            || m.bus.syscon_action.is_some()
    };

    loop {
        if session.fuzz_running {
            if let Some(ref mut eng) = session.fuzz_engine {
                let keep_going = eng.step_burst(machine, 32, Some(&shutdown));
                session.state_ver = session.state_ver.wrapping_add(1).max(1);
                if !keep_going {
                    let msg = format!(
                        "RV64 fuzzer completed {} iterations ({} unique crashes)",
                        eng.stats.iterations, eng.stats.unique_crashes
                    );
                    session.fuzz_running = false;
                    session.push_event(msg);
                }
            } else {
                session.fuzz_running = false;
            }
            hub.live_ver.store(session.state_ver, Ordering::Release);
            if hub.has_work.load(Ordering::Acquire) {
                let (cmds, queries) = hub.drain_if_pending();
                if process_batch64(machine, &mut session, &hub, cmds, queries, &should_stop) {
                    break;
                }
            }
            continue;
        }
        if session.running && !should_stop(machine) && !machine.bus.uart.host_exit_requested() {
            session
                .tt
                .sync_mode_for_forward(&machine.harts, &mut machine.bus);
            let all_wfi = machine.harts.iter().all(|h| h.wfi || h.halted);
            if all_wfi {
                machine.bus.wait_uart_rx_timeout(Duration::from_millis(2));
                machine.bus.clint.tick(50);
                machine.run_round(1);
            } else if session.breakpoints.is_empty() && session.temp_bp.is_none() {
                machine.run_round(8192);
            } else {
                for _ in 0..256 {
                    if should_stop(machine) {
                        break;
                    }
                    machine.run_round(1);
                    if let Some((idx, hit_pc)) = machine
                        .harts
                        .iter()
                        .enumerate()
                        .find(|(_, h)| {
                            session.breakpoints.contains(&h.pc) || session.temp_bp == Some(h.pc)
                        })
                        .map(|(i, h)| (i, h.pc))
                    {
                        session.running = false;
                        session.selected_hart = idx;
                        if session.temp_bp == Some(hit_pc) {
                            session.temp_bp = None;
                        }
                        session.push_event(format!("Hit RV64 breakpoint at pc={hit_pc:#018x}"));
                        break;
                    }
                }
            }
            session
                .tt
                .maybe_checkpoint(&machine.harts, &mut machine.bus);
            session.state_ver = session.state_ver.wrapping_add(1).max(1);
            let now = Instant::now();
            let dt = now.duration_since(session.mips_window_start).as_secs_f64();
            if dt >= 0.25 {
                let total_ins: u64 = machine.harts.iter().map(|h| h.csr.minstret).sum();
                let d = total_ins.saturating_sub(session.mips_window_instret);
                session.mips = (d as f64 / 1e6) / dt.max(1e-6);
                session.mips_window_start = now;
                session.mips_window_instret = total_ins;
            }
            if should_stop(machine) {
                session.running = false;
                session.push_event("RV64 execution stopped".to_string());
            }
            hub.live_ver.store(session.state_ver, Ordering::Release);
            if hub.has_work.load(Ordering::Acquire) {
                let (cmds, queries) = hub.drain_if_pending();
                if process_batch64(machine, &mut session, &hub, cmds, queries, &should_stop) {
                    break;
                }
            }
        } else {
            let (cmds, queries) = hub.wait_for_work(Duration::from_millis(40));
            if machine.bus.uart.host_exit_requested() {
                for env in cmds {
                    let _ = env.ack.send(());
                }
                for q in queries {
                    match q {
                        QueryPayload::State { reply, .. } => {
                            let _ = reply.send("{}".to_string());
                        }
                        QueryPayload::ProfileFolded { reply } => {
                            let _ = reply.send(String::new());
                        }
                        QueryPayload::Snapshot { reply } => {
                            let _ = reply.send(Err(io::Error::new(
                                io::ErrorKind::Interrupted,
                                "emulator exiting",
                            )));
                        }
                        QueryPayload::Framebuffer { reply, .. } => {
                            let _ = reply.send(FrameReply {
                                enabled: false,
                                width: 0,
                                height: 0,
                                seq: 0,
                                frames: 0,
                                rgba: Vec::new(),
                            });
                        }
                    }
                }
                break;
            }
            if process_batch64(machine, &mut session, &hub, cmds, queries, &should_stop) {
                break;
            }
        }
    }

    shutdown.store(true, Ordering::Release);
    let _ = accept_thread.join();
    Ok(())
}

fn process_batch64(
    machine: &mut Machine64,
    session: &mut UiSession64,
    hub: &UiMailbox,
    cmds: Vec<CmdEnvelope>,
    queries: Vec<QueryPayload>,
    should_stop: &dyn Fn(&Machine64) -> bool,
) -> bool {
    let mut should_quit = false;
    for env in cmds {
        match env.cmd {
            UiCommand::Run => {
                if !should_stop(machine) {
                    session.running = true;
                    session.tt.set_checkpoint_interval(COARSE_TT_INTERVAL);
                    session.mips_window_start = Instant::now();
                    session.mips_window_instret =
                        machine.harts.iter().map(|h| h.csr.minstret).sum();
                    session.push_event("RV64 execution resumed".to_string());
                }
            }
            UiCommand::Pause => {
                session.running = false;
                session.tt.set_checkpoint_interval(DENSE_TT_INTERVAL);
                session.push_event(format!(
                    "Paused at pc={:#018x}",
                    machine.harts[session.selected_hart].pc
                ));
            }
            UiCommand::Step(n) => {
                session.running = false;
                session.tt.set_checkpoint_interval(DENSE_TT_INTERVAL);
                session.prev_regs = machine.harts.iter().map(|h| h.regs).collect();
                session
                    .tt
                    .sync_mode_for_forward(&machine.harts, &mut machine.bus);
                for _ in 0..n.clamp(1, 100_000) {
                    if should_stop(machine) {
                        break;
                    }
                    machine.run_round(1);
                    session
                        .tt
                        .maybe_checkpoint(&machine.harts, &mut machine.bus);
                }
                session.state_ver = session.state_ver.wrapping_add(1).max(1);
            }
            UiCommand::RunTo(addr) => {
                if !should_stop(machine) {
                    session.temp_bp = Some(addr as u64);
                    session.running = true;
                    session.tt.set_checkpoint_interval(DENSE_TT_INTERVAL);
                    session.mips_window_start = Instant::now();
                    session.mips_window_instret =
                        machine.harts.iter().map(|h| h.csr.minstret).sum();
                    session.push_event(format!("Running to RV64 temp bp {addr:#010x}"));
                }
            }
            UiCommand::ReverseStep(n) => {
                session.running = false;
                session.tt.set_checkpoint_interval(DENSE_TT_INTERVAL);
                session.prev_regs = machine.harts.iter().map(|h| h.regs).collect();
                let cur = machine.harts[0].csr.minstret;
                let oldest = session.tt.oldest_instret();
                let want = cur.saturating_sub(n.max(1) as u64).max(oldest);
                if cur > oldest
                    && session
                        .tt
                        .seek_exact(want, &mut machine.harts, &mut machine.bus)
                {
                    session.push_event(format!(
                        "RV64 reverse-step to instret={want} (pc={:#018x})",
                        machine.harts[session.selected_hart].pc
                    ));
                } else {
                    session.push_event(format!("At oldest RV64 time-travel boundary ({oldest})"));
                }
            }
            UiCommand::ReverseContinue => {
                session.running = false;
                session.tt.set_checkpoint_interval(DENSE_TT_INTERVAL);
                session.prev_regs = machine.harts.iter().map(|h| h.regs).collect();
                let oldest = session.tt.oldest_instret();
                let cur = machine.harts[0].csr.minstret;
                let mut found: Option<(u64, usize)> = None;
                let ckpts = session.tt.checkpoint_instrets();
                'scan: for idx in (0..ckpts.len()).rev() {
                    let s = ckpts[idx];
                    if s >= cur {
                        continue;
                    }
                    let e = if idx + 1 < ckpts.len() {
                        ckpts[idx + 1].min(cur)
                    } else {
                        cur
                    };
                    if session
                        .tt
                        .rewind_to_checkpoint(s, &mut machine.harts, &mut machine.bus)
                        .is_none()
                    {
                        continue;
                    }
                    let mut seg_hit = None;
                    let guard_limit = e.saturating_sub(s).saturating_mul(4).saturating_add(1024);
                    let mut guard = 0u64;
                    while machine.harts[0].csr.minstret < e && guard < guard_limit {
                        guard += 1;
                        if machine.harts[0].halted
                            || machine.harts[0].wfi
                            || (machine.harts[0].csr.mcountinhibit & 0x4) != 0
                        {
                            break;
                        }
                        machine.run_round(1);
                        let ins = machine.harts[0].csr.minstret;
                        if ins < cur {
                            for (hi, h) in machine.harts.iter().enumerate() {
                                if session.breakpoints.contains(&h.pc) {
                                    seg_hit = Some((ins, hi));
                                    break;
                                }
                            }
                        }
                    }
                    if let Some((ins, hi)) = seg_hit {
                        found = Some((ins, hi));
                        break 'scan;
                    }
                }
                if let Some((ins, hi)) = found {
                    let _ = session
                        .tt
                        .seek_exact(ins, &mut machine.harts, &mut machine.bus);
                    session.selected_hart = hi;
                    session.push_event(format!(
                        "RV64 reverse-continue hit bp at {:#018x} (ins={ins})",
                        machine.harts[hi].pc
                    ));
                } else {
                    let _ = session.tt.rewind_to_checkpoint(
                        oldest,
                        &mut machine.harts,
                        &mut machine.bus,
                    );
                    session
                        .tt
                        .sync_mode_for_forward(&machine.harts, &mut machine.bus);
                    session.push_event(format!(
                        "RV64 reverse-continue reached history start ({oldest})"
                    ));
                }
            }
            UiCommand::Seek(target_ins) => {
                session.running = false;
                session.tt.set_checkpoint_interval(DENSE_TT_INTERVAL);
                session.prev_regs = machine.harts.iter().map(|h| h.regs).collect();
                let oldest = session.tt.oldest_instret();
                let clamped = target_ins.max(oldest);
                if clamped <= session.tt.recorded_max_instret
                    && session
                        .tt
                        .seek_exact(clamped, &mut machine.harts, &mut machine.bus)
                {
                    session.push_event(format!("Seeked RV64 timeline to instret={clamped}"));
                }
            }
            UiCommand::SelectHart(h) if h < machine.harts.len() => {
                session.selected_hart = h;
                session.state_ver = session.state_ver.wrapping_add(1).max(1);
            }
            UiCommand::SetReg { reg, val } => {
                let target = session.selected_hart.min(machine.harts.len() - 1);
                session.prev_regs = machine.harts.iter().map(|h| h.regs).collect();
                machine.harts[target].set_reg(reg as usize, val as u64);
                session.push_event(format!("Edited h{target}.x{reg} = {val:#010x}"));
            }
            UiCommand::InputKey { code, down } => {
                machine.bus.virtio_input.push_key(code, down);
                machine.bus.sync_irqs(true);
                session.state_ver = session.state_ver.wrapping_add(1).max(1);
            }
            UiCommand::InputMouse { dx, dy, btn } => {
                machine.bus.virtio_input.push_rel_mouse(dx, dy, btn);
                machine.bus.sync_irqs(true);
                session.state_ver = session.state_ver.wrapping_add(1).max(1);
            }
            UiCommand::CowCapture => {
                let was_running = session.running;
                session.running = false;
                session.cow_baseline = Some(CowSnapshot64::capture_machine(machine));
                session.cow_last_restored_pages = 0;
                session.push_event(format!(
                    "Captured RV64 CoW baseline at pc={:#018x} (ins={})",
                    machine.harts[0].pc, machine.harts[0].csr.minstret
                ));
                session.running = was_running;
            }
            UiCommand::CowRestore => {
                session.running = false;
                session.tt.set_checkpoint_interval(DENSE_TT_INTERVAL);
                session.prev_regs = machine.harts.iter().map(|h| h.regs).collect();
                if let Some(ref cow) = session.cow_baseline {
                    let t0 = Instant::now();
                    let pages = cow.restore_machine(machine);
                    let us = t0.elapsed().as_micros();
                    session.cow_last_restored_pages = pages;
                    session.tt = TimeTravelEngine64::new(
                        &machine.harts,
                        &mut machine.bus,
                        DENSE_TT_INTERVAL,
                        128,
                    );
                    session.tt.prune_old_events = session.own_tape;
                    session.push_event(format!(
                        "RV64 CoW reset restored {pages} dirty 4 KiB pages in {us} us"
                    ));
                }
            }
            UiCommand::BpToggle(addr) => {
                let addr64 = addr as u64;
                if !session.breakpoints.remove(&addr64) {
                    session.breakpoints.insert(addr64);
                    session.push_event(format!("RV64 breakpoint added at {addr64:#018x}"));
                } else {
                    session.push_event(format!("RV64 breakpoint removed at {addr64:#018x}"));
                }
            }
            UiCommand::BpClear => {
                session.breakpoints.clear();
                session.push_event("Cleared all RV64 breakpoints".to_string());
            }
            UiCommand::AddWatchpoint { addr, len, kind } => {
                let wp = Watchpoint64 {
                    addr: addr as u64,
                    len: len.max(1) as u64,
                    kind: kind & 0x3,
                };
                if wp.kind != 0 {
                    for h in &mut machine.harts {
                        if !h.watchpoints.contains(&wp) {
                            h.watchpoints.push(wp);
                        }
                    }
                    session.push_event(format!("RV64 watchpoint added @ {addr:#010x}"));
                }
            }
            UiCommand::ClearWatchpoints => {
                for h in &mut machine.harts {
                    h.watchpoints.clear();
                    h.hit_watchpoint = None;
                }
                session.push_event("Cleared all RV64 watchpoints".to_string());
            }
            UiCommand::ToggleCoverage => {
                let turning_on = machine.harts[0].coverage.is_none();
                for h in &mut machine.harts {
                    h.coverage = if turning_on {
                        Some(CoverageMap::new())
                    } else {
                        None
                    };
                }
                session.push_event(format!(
                    "RV64 edge coverage {}",
                    if turning_on { "ENABLED" } else { "DISABLED" }
                ));
            }
            UiCommand::ToggleProfiler => {
                let turning_on = machine.harts[0].profiler.is_none();
                for h in &mut machine.harts {
                    h.profiler = if turning_on {
                        Some(CallProfiler::new(1))
                    } else {
                        None
                    };
                }
                session.push_event(format!(
                    "RV64 Flamegraph profiler {}",
                    if turning_on { "ENABLED" } else { "DISABLED" }
                ));
            }
            UiCommand::ClearProfiler => {
                for h in &mut machine.harts {
                    if let Some(p) = &mut h.profiler {
                        p.clear();
                    }
                }
                session.push_event("Cleared RV64 profiler samples".to_string());
            }
            UiCommand::ToggleBlockCache => {
                let next = !machine.harts[0].no_cache;
                for h in &mut machine.harts {
                    h.no_cache = next;
                }
                session.push_event(format!(
                    "RV64 decode/block cache {}",
                    if !next { "ENABLED" } else { "DISABLED" }
                ));
            }
            UiCommand::FuzzStart {
                ram_addr,
                addr_reg,
                len_reg,
                inject_uart,
                stop_pc,
                crash_pc,
                max_steps,
                seed_hex,
            } => {
                session.running = false;
                let mut cfg = session.fuzz_cfg_default.clone().unwrap_or_default();
                if let Some(a) = ram_addr {
                    cfg.ram_addr = Some(a);
                }
                if let Some(r) = addr_reg {
                    cfg.addr_reg = Some(r);
                }
                if let Some(r) = len_reg {
                    cfg.len_reg = Some(r);
                }
                if let Some(u) = inject_uart {
                    cfg.inject_uart = u;
                }
                if let Some(s) = stop_pc {
                    cfg.stop_pc = Some(s);
                }
                if let Some(c) = crash_pc {
                    cfg.crash_pc = Some(c);
                }
                if let Some(ms) = max_steps {
                    cfg.max_steps = ms.max(1);
                }
                if let Some(ref d) = session.fuzz_dir {
                    cfg.out_dir = Some(d.clone());
                }
                let mut seeds = session.fuzz_initial_seeds.clone();
                if let Some(hex) = seed_hex {
                    if let Some(bytes) = decode_hex_loose(&hex) {
                        if !bytes.is_empty() {
                            seeds.insert(0, bytes);
                        }
                    }
                }
                match fuzz::FuzzerEngine64::new(machine, cfg.clone(), seeds) {
                    Ok(eng) => {
                        if let Some(ref od) = eng.cfg.out_dir {
                            session.fuzz_dir = Some(od.clone());
                        }
                        session.fuzz_cfg_default = Some(cfg);
                        session.fuzz_engine = Some(eng);
                        session.fuzz_running = true;
                        session.push_event("Interactive RV64 live fuzzer STARTED".to_string());
                    }
                    Err(e) => {
                        session.fuzz_running = false;
                        session.push_event(format!("RV64 fuzzer start failed: {e}"));
                    }
                }
            }
            UiCommand::FuzzStop => {
                session.fuzz_running = false;
                session.push_event("Interactive RV64 live fuzzer STOPPED".to_string());
            }
            UiCommand::Quit => should_quit = true,
            _ => {}
        }
        let _ = env.ack.send(());
        if should_quit {
            break;
        }
    }
    hub.live_ver.store(session.state_ver, Ordering::Release);

    for item in queries {
        match item {
            QueryPayload::State { query: q, reply } => {
                let _ = reply.send(build_state_json64(machine, session, &q, should_stop));
            }
            QueryPayload::Framebuffer { last_seq, reply } => {
                let d = &machine.bus.display;
                let changed = d.enabled && d.dirty_seq != last_seq;
                let _ = reply.send(FrameReply {
                    enabled: d.enabled,
                    width: d.width,
                    height: d.height,
                    seq: d.dirty_seq,
                    frames: d.frames_flushed,
                    rgba: if changed { d.fb.clone() } else { Vec::new() },
                });
            }
            QueryPayload::ProfileFolded { reply } => {
                let sel = session
                    .selected_hart
                    .min(machine.harts.len().saturating_sub(1));
                let txt = machine.harts[sel]
                    .profiler
                    .as_ref()
                    .map(|p| p.export_folded(&machine.bus.symbols))
                    .unwrap_or_default();
                let _ = reply.send(txt);
            }
            QueryPayload::Snapshot { reply } => {
                let _ = reply.send(crate::snapshot::encode_machine64_snapshot(machine));
            }
        }
    }
    should_quit
}

fn build_state_json64(
    machine: &Machine64,
    session: &UiSession64,
    q: &StateQuery,
    should_stop: &dyn Fn(&Machine64) -> bool,
) -> String {
    let sel = session
        .selected_hart
        .min(machine.harts.len().saturating_sub(1));
    let hart = &machine.harts[sel];
    let prev = session.prev_regs.get(sel).copied().unwrap_or(hart.regs);
    let total_ins: u64 = machine.harts.iter().map(|h| h.csr.minstret).sum();
    let wfi = machine.harts.iter().all(|h| h.wfi || h.halted) && !should_stop(machine);
    let (u_start, u_end, u_bytes) = session.uart_tap.read_tx_since(q.uart_from);
    let uart_text = String::from_utf8_lossy(&u_bytes);

    let mut out = String::with_capacity(4096);
    out.push('{');
    out.push_str(&format!(
        "\"arch\":\"rv64\",\"ver\":{},\"delta\":false,\"running\":{},\"halted\":{},\"wfi\":{},\"block_cache\":{},\"prof_enabled\":{},\"selected_hart\":{},\"instret\":{},\"total_instret\":{},\"mips\":{:.2},\"mtime\":{}",
        session.state_ver,
        session.running,
        should_stop(machine),
        wfi,
        !hart.no_cache,
        hart.profiler.is_some(),
        sel,
        hart.csr.minstret,
        total_ins,
        session.mips,
        machine.bus.clint.mtime,
    ));
    out.push_str(&format!(
        ",\"smp\":{},\"machine\":\"{}\",\"ram_mb\":{},\"exts\":{{\"c\":{},\"f\":{},\"d\":{},\"b\":{},\"zicond\":{},\"custom\":false}}",
        machine.harts.len(),
        if matches!(machine.bus.machine, crate::bus::MachineKind::Virt) { "virt" } else { "mini" },
        machine.bus.ram.len() / (1024 * 1024),
        (hart.csr.misa & MISA_BIT_C) != 0,
        (hart.csr.misa & MISA_BIT_F) != 0,
        (hart.csr.misa & MISA_BIT_D) != 0,
        hart.enable_b,
        hart.enable_zicond,
    ));
    out.push_str(&format!(
        ",\"tt\":{{\"oldest\":{},\"max\":{},\"checkpoints\":{}}},\"cow\":{{\"ready\":{},\"last_restored_pages\":{}}}",
        session.tt.oldest_instret(),
        session.tt.recorded_max_instret,
        session.tt.checkpoint_count(),
        session.cow_baseline.is_some(),
        session.cow_last_restored_pages,
    ));

    let c = &hart.csr;
    let satp_mode = match c.satp >> SATP64_MODE_SHIFT {
        8 => "Sv39",
        9 => "Sv48",
        _ => "Bare",
    };
    let asid = (c.satp >> SATP64_ASID_SHIFT) & 0xFFFF;
    let root_ppn = c.satp & ((1u64 << 44) - 1);
    out.push_str(&format!(
        ",\"hart\":{{\"id\":{},\"pc\":\"{:#018x}\",\"pc_u32\":{},\"priv\":\"{}\",\"regs\":[{}],\"prev_regs\":[{}],\"regs_hex\":[{}],\"fprs\":[{}],",
        hart.hart_id,
        hart.pc,
        hart.pc as u32,
        priv_label(hart.priv_mode),
        hart.regs.iter().map(|r| r.to_string()).collect::<Vec<_>>().join(","),
        prev.iter().map(|r| r.to_string()).collect::<Vec<_>>().join(","),
        hart.regs.iter().map(|r| format!("\"{r:#018x}\"")).collect::<Vec<_>>().join(","),
        if (hart.csr.misa & (MISA_BIT_F | MISA_BIT_D)) != 0 {
            hart.fprs.iter().map(|f| format!("\"{f:#018x}\"")).collect::<Vec<_>>().join(",")
        } else {
            String::new()
        },
    ));
    out.push_str(&format!(
        "\"csrs\":{{\"mstatus\":{},\"mstatus_hex\":\"{:#018x}\",\"misa\":{},\"misa_hex\":\"{:#018x}\",\"mie\":{},\"mie_hex\":\"{:#018x}\",\"mip\":{},\"mip_hex\":\"{:#018x}\",\"mtvec\":{},\"mtvec_hex\":\"{:#018x}\",\"mepc\":{},\"mepc_hex\":\"{:#018x}\",\"mcause\":{},\"mcause_hex\":\"{:#018x}\",\"mcause_str\":\"{}\",\"mtval\":{},\"mtval_hex\":\"{:#018x}\",\"satp\":{},\"satp_hex\":\"{:#018x}\",\"satp_mode\":\"{}\",\"asid\":{},\"root_ppn\":{},\"stvec\":{},\"stvec_hex\":\"{:#018x}\",\"sepc\":{},\"sepc_hex\":\"{:#018x}\",\"scause\":{},\"scause_hex\":\"{:#018x}\",\"scause_str\":\"{}\",\"stval\":{},\"stval_hex\":\"{:#018x}\",\"stimecmp\":\"{:#018x}\",\"fcsr\":{}}},\"pmp\":[",
        c.mstatus as u32, c.mstatus, c.misa as u32, c.misa, c.mie as u32, c.mie,
        c.effective_mip() as u32, c.effective_mip(), c.mtvec as u32, c.mtvec,
        c.mepc as u32, c.mepc, c.mcause as u32, c.mcause, cause_desc(c.mcause as u32),
        c.mtval as u32, c.mtval, c.satp as u32, c.satp, satp_mode, asid, root_ppn as u32,
        c.stvec as u32, c.stvec, c.sepc as u32, c.sepc, c.scause as u32, c.scause,
        cause_desc(c.scause as u32), c.stval as u32, c.stval, c.stimecmp, c.fcsr,
    ));
    let mut pmp_written = false;
    for (idx, (&cfg_b, &addr_w)) in hart
        .csr
        .pmp
        .cfg
        .iter()
        .zip(hart.csr.pmp.addr.iter())
        .enumerate()
    {
        if cfg_b != 0 || addr_w != 0 {
            if pmp_written {
                out.push(',');
            }
            pmp_written = true;
            out.push_str(&format!(
                "{{\"idx\":{idx},\"cfg\":{cfg_b},\"addr\":\"{addr_w:#010x}\"}}"
            ));
        }
    }
    out.push_str("]}");

    out.push_str(&format!(
        ",\"plic\":{{\"virtio_blk\":{},\"virtio_rng\":{},\"virtio_9p\":{},\"virtio_net\":{},\"virtio_gpu\":{},\"virtio_input\":{},\"uart\":{},\"rtc\":{}}}",
        machine.bus.virtio.irq_pending(),
        machine.bus.virtio_rng.irq_pending(),
        machine.bus.virtio_9p.irq_pending(),
        machine.bus.virtio_net.irq_pending(),
        machine.bus.virtio_gpu.irq_pending(),
        machine.bus.virtio_input.irq_pending(),
        machine.bus.uart.irq_pending(),
        machine.bus.rtc.irq_enabled && machine.bus.rtc.irq_status,
    ));
    out.push_str(&format!(
        ",\"display\":{{\"enabled\":{},\"width\":{},\"height\":{},\"seq\":{},\"frames\":{}}}",
        machine.bus.display.enabled,
        machine.bus.display.width,
        machine.bus.display.height,
        machine.bus.display.dirty_seq,
        machine.bus.display.frames_flushed,
    ));
    out.push_str(",\"watchpoints\":[");
    for (i, wp) in hart.watchpoints.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let ks = match wp.kind {
            1 => "W",
            2 => "R",
            _ => "RW",
        };
        out.push_str(&format!(
            "{{\"addr\":\"{:#018x}\",\"len\":{},\"kind\":\"{ks}\"}}",
            wp.addr, wp.len
        ));
    }
    out.push_str("],");
    let cov_iter = machine.harts.iter().filter_map(|h| h.coverage.as_ref());
    append_cov_json_from(&mut out, cov_iter);
    out.push(',');
    append_prof_json_opt(&mut out, hart.profiler.as_ref(), &machine.bus.symbols);
    out.push(',');
    append_crashes_json(&mut out, session.fuzz_dir.as_deref());
    if let Some(ref eng) = session.fuzz_engine {
        append_live_fuzz_values(
            &mut out,
            session.fuzz_running,
            Some(&eng.stats),
            eng.cfg.ram_addr_u64(),
            eng.cfg.inject_uart,
            eng.corpus.len(),
        );
    } else if let Some(ref dcfg) = session.fuzz_cfg_default {
        append_live_fuzz_values(
            &mut out,
            false,
            None,
            dcfg.ram_addr_u64(),
            dcfg.inject_uart,
            session.fuzz_initial_seeds.len(),
        );
    } else {
        append_live_fuzz_values(&mut out, false, None, None, false, 0);
    }

    // Memory peek (RAM_BASE fallback + Sv39/Sv48 VA translation)
    let mem_va = parse_u64_flex(&format!("{:#x}", q.mem_addr)).unwrap_or(RAM_BASE as u64);
    let eff_priv = if q.mem_virt && (c.satp >> SATP64_MODE_SHIFT) != 0 {
        hart.priv_mode.min(PRIV_SUPERVISOR)
    } else {
        PRIV_MACHINE
    };
    let pa = if q.mem_virt {
        hart.mmu
            .peek_translate(mem_va, eff_priv, c.satp, &machine.bus.ram)
    } else {
        Some(mem_va)
    };
    let mut hex = String::new();
    let mut ok = false;
    if let Some(p) = pa {
        for off in 0..q.mem_len {
            if let Some(ram_off) = machine.bus.ram_offset_u64(p.wrapping_add(off as u64), 1) {
                hex.push_str(&format!("{:02x}", machine.bus.ram[ram_off]));
                ok = true;
            } else {
                break;
            }
        }
    }
    out.push_str(&format!(
        ",\"mem\":{{\"addr\":{mem_va},\"virt\":{},\"pa\":\"{:#018x}\",\"pte\":\"\",\"ok\":{ok},\"hex\":\"{hex}\"}}",
        q.mem_virt, pa.unwrap_or(0)
    ));

    // Disassembly preview
    out.push_str(&format!(
        ",\"disasm_base\":\"{:#018x}\",\"disasm_follow\":{},\"disasm_virt\":{},\"disasm\":[",
        q.disasm_addr.map_or(hart.pc, |v| v as u64),
        q.disasm_addr.is_none(),
        q.disasm_virt
    ));
    let mut d_pc = q.disasm_addr.map_or(hart.pc, |v| v as u64);
    for i in 0..20 {
        let Some(pa) = hart
            .mmu
            .peek_translate(d_pc, eff_priv, c.satp, &machine.bus.ram)
        else {
            break;
        };
        let Some(off0) = machine.bus.ram_offset_u64(pa, 2) else {
            break;
        };
        let lo = u16::from_le_bytes([machine.bus.ram[off0], machine.bus.ram[off0 + 1]]);
        let (ir, len, txt) = if (c.misa & MISA_BIT_C) != 0 && (lo & 3) != 3 {
            let txt = rvc::expand64(lo, (c.misa & MISA_BIT_F) != 0, (c.misa & MISA_BIT_D) != 0)
                .map(|w| disasm::disassemble64(w, d_pc))
                .unwrap_or_else(|| format!("c.illegal {lo:#06x}"));
            (lo as u32, 2u64, txt)
        } else {
            let Some(off4) = machine.bus.ram_offset_u64(pa, 4) else {
                break;
            };
            let ir = u32::from_le_bytes(machine.bus.ram[off4..off4 + 4].try_into().unwrap());
            (ir, 4u64, disasm::disassemble64(ir, d_pc))
        };
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "{{\"va\":\"{d_pc:#018x}\",\"pa\":\"{pa:#018x}\",\"raw\":\"{ir:#010x}\",\"len\":{len},\"text\":\"",
        ));
        push_json_escaped(&mut out, &txt);
        out.push_str(&format!(
            "\",\"is_pc\":{},\"bp\":{}}}",
            d_pc == hart.pc,
            session.breakpoints.contains(&d_pc)
        ));
        d_pc = d_pc.wrapping_add(len);
    }
    out.push(']');

    out.push_str(",\"events\":[");
    for (i, ev) in session.events.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('"');
        push_json_escaped(&mut out, ev);
        out.push('"');
    }
    out.push(']');

    out.push_str(&format!(
        ",\"uart\":{{\"start\":{u_start},\"end\":{u_end},\"text\":\""
    ));
    push_json_escaped(&mut out, &uart_text);
    out.push_str("\"}}");
    out
}

fn json_get_bool(json: &str, key: &str) -> Option<bool> {
    let rest = find_json_field_value(json, key)?;
    if rest.starts_with("true") {
        Some(true)
    } else if rest.starts_with("false") {
        Some(false)
    } else {
        None
    }
}
