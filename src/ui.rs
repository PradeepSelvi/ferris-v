//! Zero-dependency HTTP/1.1 Live Visual Inspector UI (`--ui <host:port>`).
//!
//! Serves a self-contained single-page application (`src/ui.html`) over TCP and exposes
//! lock-free mailbox snapshots/commands across registers, CSRs, Sv32 MMU, PMP, disassembly,
//! memory, CoW resets, coverage, serial UART console, and time-travel (`bs` / `bc` / scrub).

use std::collections::{HashSet, VecDeque};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crate::bus::RAM_BASE;
use crate::cow_snap::CowSnapshot;
use crate::cpu::{Cpu, Hart, Machine, PRIV_MACHINE, PRIV_SUPERVISOR};
use crate::disasm;
use crate::ext::{CoverageMap, COVERAGE_MAP_SIZE};
use crate::replay::{ReplayMode, TimeTravelEngine};
use crate::rvc;
use crate::uart::UiUartTap;

const INDEX_HTML: &str = include_str!("ui.html");
const COARSE_TT_INTERVAL: u64 = 131_072;
const DENSE_TT_INTERVAL: u64 = 128;

/// Control commands dispatched from the browser UI to the emulator loop.
#[derive(Debug, Clone)]
pub enum UiCommand {
    Run,
    Pause,
    Step(usize),
    ReverseStep(usize),
    ReverseContinue,
    Seek(u64),
    CowCapture,
    CowRestore,
    BpToggle(u32),
    BpClear,
    ToggleCoverage,
    SelectHart(usize),
    SetReg { reg: u32, val: u32 },
    Quit,
}

#[derive(Debug, Clone)]
struct StateQuery {
    uart_from: u64,
    mem_addr: u32,
    mem_len: usize,
    mem_virt: bool,
    reply: Sender<String>,
}

struct CmdEnvelope {
    cmd: UiCommand,
    ack: Sender<()>,
}

#[derive(Default)]
struct MailboxInner {
    cmds: VecDeque<CmdEnvelope>,
    queries: VecDeque<StateQuery>,
}

struct UiMailbox {
    has_work: AtomicBool,
    inner: Mutex<MailboxInner>,
    wake: Condvar,
}

impl UiMailbox {
    fn new() -> Self {
        Self {
            has_work: AtomicBool::new(false),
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

    fn query_state(&self, uart_from: u64, mem_addr: u32, mem_len: usize, mem_virt: bool) -> String {
        let (reply, rx) = mpsc::channel();
        if let Ok(mut g) = self.inner.lock() {
            g.queries.push_back(StateQuery {
                uart_from,
                mem_addr,
                mem_len,
                mem_virt,
                reply,
            });
            self.has_work.store(true, Ordering::Release);
            self.wake.notify_all();
        }
        rx.recv_timeout(Duration::from_secs(2))
            .unwrap_or_else(|_| "{\"error\":\"timeout\"}".to_string())
    }

    fn drain_if_pending(&self) -> (Vec<CmdEnvelope>, Vec<StateQuery>) {
        let Ok(mut g) = self.inner.lock() else {
            return (Vec::new(), Vec::new());
        };
        self.has_work.store(false, Ordering::Release);
        (g.cmds.drain(..).collect(), g.queries.drain(..).collect())
    }

    fn wait_for_work(&self, timeout: Duration) -> (Vec<CmdEnvelope>, Vec<StateQuery>) {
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

struct UiSession {
    running: bool,
    selected_hart: usize,
    breakpoints: HashSet<u32>,
    prev_regs: Vec<[u32; 32]>,
    events: VecDeque<String>,
    cow_baseline: Option<CowSnapshot>,
    cow_last_restored_pages: usize,
    tt: TimeTravelEngine,
    uart_tap: Arc<UiUartTap>,
    mips: f64,
    mips_window_start: Instant,
    mips_window_instret: u64,
    last_privs: Vec<u8>,
}

impl UiSession {
    fn new(machine: &mut Machine, start_paused: bool) -> Self {
        let uart_tap = machine.bus.uart.attach_ui_tap();
        let interval = if start_paused {
            DENSE_TT_INTERVAL
        } else {
            COARSE_TT_INTERVAL
        };
        if machine.bus.recorder.mode == ReplayMode::Off {
            machine.bus.recorder.mode = ReplayMode::Record;
        }
        let cow_baseline = Some(CowSnapshot::capture_machine(machine));
        let tt = TimeTravelEngine::new(&machine.harts, &mut machine.bus, interval, 128);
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
            selected_hart: 0,
            breakpoints: HashSet::new(),
            prev_regs,
            events,
            cow_baseline,
            cow_last_restored_pages: 0,
            tt,
            uart_tap,
            mips: 0.0,
            mips_window_start: Instant::now(),
            mips_window_instret: total_ins,
            last_privs,
        }
    }

    fn push_event(&mut self, msg: String) {
        if self.events.len() >= 32 {
            self.events.pop_front();
        }
        self.events.push_back(msg);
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
                }
            }
        }
    }
}

/// Starts the live HTTP Visual UI server on `addr`, running until `Quit` command or process exit.
pub fn serve_machine_ui(machine: &mut Machine, addr: &str, start_paused: bool) -> io::Result<()> {
    let listener = TcpListener::bind(addr)?;
    let bound = listener.local_addr()?;
    eprintln!("Web Inspector UI listening at http://{bound}");
    serve_machine_ui_listener(listener, machine, start_paused)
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
    let mut session = UiSession::new(machine, start_paused);
    let hub = Arc::new(UiMailbox::new());
    let tap = Arc::clone(&session.uart_tap);
    let shutdown = Arc::new(AtomicBool::new(false));

    let accept_hub = Arc::clone(&hub);
    let accept_tap = Arc::clone(&tap);
    let accept_shut = Arc::clone(&shutdown);
    let _ = listener.set_nonblocking(true);

    let accept_thread = thread::spawn(move || {
        while !accept_shut.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((stream, _)) => {
                    let c_hub = Arc::clone(&accept_hub);
                    let c_tap = Arc::clone(&accept_tap);
                    let c_shut = Arc::clone(&accept_shut);
                    thread::spawn(move || {
                        let _ = handle_http_client(stream, &c_hub, &c_tap, &c_shut);
                    });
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
            if all_wfi {
                machine.bus.uart.wait_rx_timeout(Duration::from_millis(2));
                machine.bus.clint.tick(50);
                machine.run_round(1);
                session
                    .tt
                    .sync_mode_for_forward(&machine.harts, &mut machine.bus);
            } else if session.breakpoints.is_empty() {
                session
                    .tt
                    .sync_mode_for_forward(&machine.harts, &mut machine.bus);
                machine.run_round(4096);
                session
                    .tt
                    .maybe_checkpoint(&machine.harts, &mut machine.bus);
            } else {
                // Check breakpoints precisely when user placed PC breakpoints.
                let mut hit_bp = None;
                for _ in 0..256 {
                    if machine.should_stop() {
                        break;
                    }
                    session
                        .tt
                        .sync_mode_for_forward(&machine.harts, &mut machine.bus);
                    for h in 0..machine.harts.len() {
                        if !machine.harts[h].halted {
                            machine.step_hart(h);
                            if session.breakpoints.contains(&machine.harts[h].pc) {
                                hit_bp = Some((h, machine.harts[h].pc));
                            }
                        }
                    }
                    machine.bus.clint.tick(1);
                    session
                        .tt
                        .maybe_checkpoint(&machine.harts, &mut machine.bus);
                    if hit_bp.is_some() {
                        break;
                    }
                }
                if let Some((h, pc)) = hit_bp {
                    session.running = false;
                    session.selected_hart = h;
                    session.tt.set_checkpoint_interval(DENSE_TT_INTERVAL);
                    session.push_event(format!("Breakpoint hit on hart {h} at {pc:#010x}"));
                }
            }

            session.observe_transitions(machine);
            session.update_mips(machine);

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

            if hub.has_work.load(Ordering::Acquire) {
                let (cmds, queries) = hub.drain_if_pending();
                if process_batch(machine, &mut session, cmds, queries) {
                    break;
                }
            }
        } else {
            let (cmds, queries) = hub.wait_for_work(Duration::from_millis(40));
            if machine.bus.uart.host_exit_requested() {
                break;
            }
            if process_batch(machine, &mut session, cmds, queries) {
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
    cmds: Vec<CmdEnvelope>,
    queries: Vec<StateQuery>,
) -> bool {
    let mut should_quit = false;
    for env in cmds {
        match env.cmd {
            UiCommand::Run => {
                if !machine.should_stop() {
                    session.running = true;
                    session.tt.set_checkpoint_interval(COARSE_TT_INTERVAL);
                    session.mips_window_start = Instant::now();
                    session.mips_window_instret = machine.harts.iter().map(|h| h.instret).sum();
                    session.push_event("Execution resumed".to_string());
                }
            }
            UiCommand::Pause => {
                if session.running {
                    session.running = false;
                    session.tt.set_checkpoint_interval(DENSE_TT_INTERVAL);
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
                session.push_event("Cleared all breakpoints".to_string());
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
            UiCommand::SelectHart(h) => {
                if h < machine.harts.len() {
                    session.selected_hart = h;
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
            UiCommand::Quit => {
                should_quit = true;
            }
        }
        let _ = env.ack.send(());
        if should_quit {
            break;
        }
    }

    for q in queries {
        let json = build_state_json(machine, session, &q);
        let _ = q.reply.send(json);
    }
    should_quit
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
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let _ = stream.set_nodelay(true);

    while !shutdown.load(Ordering::Relaxed) {
        let mut reader = BufReader::new(&stream);
        let mut req_line = String::new();
        match reader.read_line(&mut req_line) {
            Ok(0) => break,
            Ok(_) => {}
            Err(e)
                if e.kind() == io::ErrorKind::WouldBlock || e.kind() == io::ErrorKind::TimedOut =>
            {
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
        loop {
            let mut h = String::new();
            if reader.read_line(&mut h)? == 0 {
                return Ok(());
            }
            let h = h.trim_end_matches(&['\r', '\n'][..]);
            if h.is_empty() {
                break;
            }
            if let Some((k, v)) = h.split_once(':') {
                let kl = k.trim().to_ascii_lowercase();
                let vl = v.trim();
                if kl == "content-length" {
                    content_len = vl.parse::<usize>().unwrap_or(0).min(65536);
                } else if kl == "connection" && vl.eq_ignore_ascii_case("close") {
                    want_close = true;
                }
            }
        }

        let mut body = vec![0u8; content_len];
        if content_len > 0 {
            reader.read_exact(&mut body)?;
        }
        drop(reader);

        let (path, query) = match target.split_once('?') {
            Some((p, q)) => (p, q),
            None => (target, ""),
        };

        let (status, ctype, payload): (&str, &str, String) = match (method, path) {
            ("GET", "/") | ("GET", "/index.html") => {
                ("200 OK", "text/html; charset=utf-8", INDEX_HTML.to_string())
            }
            ("GET", "/api/state") => {
                let uart_from = query_param(query, "uart_from")
                    .and_then(|s| s.parse::<u64>().ok())
                    .unwrap_or(0);
                let mem_addr = query_param(query, "mem_addr")
                    .as_deref()
                    .and_then(parse_u32_flex)
                    .unwrap_or(RAM_BASE);
                let mem_len = query_param(query, "mem_len")
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(256)
                    .clamp(16, 512);
                let mem_virt = query_param(query, "mem_virt").as_deref() == Some("1");
                let json = hub.query_state(uart_from, mem_addr, mem_len, mem_virt);
                ("200 OK", "application/json; charset=utf-8", json)
            }
            ("POST", "/api/cmd") => {
                let body_str = String::from_utf8_lossy(&body);
                if let Some(cmd) = dispatch_cmd_json(&body_str, uart_tap) {
                    hub.send_cmd(cmd);
                }
                (
                    "200 OK",
                    "application/json; charset=utf-8",
                    "{\"ok\":true}".to_string(),
                )
            }
            _ => (
                "404 Not Found",
                "text/plain; charset=utf-8",
                "Not Found".to_string(),
            ),
        };

        let conn_hdr = if want_close { "close" } else { "keep-alive" };
        let header = format!(
            "HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: {conn_hdr}\r\nCache-Control: no-store\r\n\r\n",
            payload.len()
        );
        stream.write_all(header.as_bytes())?;
        stream.write_all(payload.as_bytes())?;
        stream.flush()?;
        if want_close {
            break;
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
        "toggle_cov" => Some(UiCommand::ToggleCoverage),
        "select_hart" => Some(UiCommand::SelectHart(
            json_get_u64(body, "hart").unwrap_or(0) as usize,
        )),
        "set_reg" => {
            let reg = json_get_u64(body, "reg")? as u32;
            let val = json_get_str(body, "val").and_then(|s| parse_u32_flex(&s))?;
            Some(UiCommand::SetReg { reg, val })
        }
        "uart" => {
            if let Some(data) = json_get_str(body, "data") {
                uart_tap.push_rx_bytes(data.as_bytes());
            }
            None
        }
        "quit" => Some(UiCommand::Quit),
        _ => None,
    }
}

fn build_state_json(machine: &Machine, session: &UiSession, q: &StateQuery) -> String {
    let sel = session
        .selected_hart
        .min(machine.harts.len().saturating_sub(1));
    let hart = &machine.harts[sel];
    let prev = session.prev_regs.get(sel).copied().unwrap_or(hart.regs);

    let total_instret: u64 = machine.harts.iter().map(|h| h.instret).sum();
    let wfi = machine.harts.iter().all(|h| h.wfi || h.halted) && !machine.should_stop();

    // Coverage aggregation
    let cov_enabled = machine.harts.iter().any(|h| h.coverage.is_some());
    let mut cov_unique = 0usize;
    let mut cov_total = 0u64;
    let mut buckets = [0u8; 64];
    if cov_enabled {
        let step = COVERAGE_MAP_SIZE / 64;
        for h in &machine.harts {
            if let Some(cov) = &h.coverage {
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
        }
    }

    // Read new UART TX bytes cleanly without allocating full terminal buffer.
    let (u_start, u_end, u_bytes) = session.uart_tap.read_tx_since(q.uart_from);
    let uart_text = String::from_utf8_lossy(&u_bytes);

    let mut out = String::with_capacity(8192);
    out.push('{');
    out.push_str(&format!(
        "\"running\":{},\"halted\":{},\"wfi\":{},\"selected_hart\":{},\"smp\":{},\"machine\":\"{}\",\"ram_mb\":{},\"instret\":{},\"total_instret\":{},\"mips\":{:.2},\"mtime\":{},",
        session.running,
        machine.should_stop(),
        wfi,
        sel,
        machine.harts.len(),
        if matches!(machine.bus.machine, crate::bus::MachineKind::Virt) { "virt" } else { "mini" },
        machine.bus.ram.len() / (1024 * 1024),
        hart.instret,
        total_instret,
        session.mips,
        machine.bus.clint.mtime,
    ));
    out.push_str(&format!(
        "\"exts\":{{\"c\":{},\"f\":{},\"d\":{},\"b\":{},\"zicond\":{},\"custom\":{}}},",
        hart.enable_c,
        hart.enable_f,
        hart.enable_d,
        hart.enable_b,
        hart.enable_zicond,
        hart.extension.is_some(),
    ));
    out.push_str(&format!(
        "\"tt\":{{\"oldest\":{},\"max\":{},\"checkpoints\":{}}},",
        session.tt.oldest_instret(),
        session.tt.recorded_max_instret,
        session.tt.checkpoint_count(),
    ));
    out.push_str(&format!(
        "\"cow\":{{\"ready\":{},\"last_restored_pages\":{}}},",
        session.cow_baseline.is_some(),
        session.cow_last_restored_pages,
    ));

    // Coverage JSON
    out.push_str(&format!(
        "\"cov\":{{\"enabled\":{},\"unique\":{},\"total\":{},\"buckets\":[",
        cov_enabled, cov_unique, cov_total
    ));
    for (i, b) in buckets.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&b.to_string());
    }
    out.push_str("]},");

    // Hart registers & CSRs
    out.push_str(&format!(
        "\"hart\":{{\"id\":{},\"pc\":\"{:#010x}\",\"pc_u32\":{},\"priv\":\"{}\",\"regs\":[",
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
    let c = &hart.csr;
    let satp_mode = if (c.satp >> 31) != 0 { "Sv32" } else { "Bare" };
    let asid = (c.satp >> 22) & 0x1FF;
    let root_ppn = c.satp & 0x3F_FFFF;
    out.push_str(&format!(
        "],\"csrs\":{{\"mstatus\":{},\"misa\":{},\"mie\":{},\"mip\":{},\"mtvec\":{},\"mepc\":{},\"mcause\":{},\"mcause_str\":\"{}\",\"mtval\":{},\"satp\":{},\"satp_mode\":\"{}\",\"asid\":{},\"root_ppn\":{},\"stvec\":{},\"sepc\":{},\"scause\":{},\"scause_str\":\"{}\",\"stval\":{},\"stimecmp\":\"{:#018x}\",\"fcsr\":{}}},\"pmp\":[",
        c.mstatus,
        c.misa,
        c.mie,
        c.mip,
        c.mtvec,
        c.mepc,
        c.mcause,
        cause_desc(c.mcause),
        c.mtval,
        c.satp,
        satp_mode,
        asid,
        root_ppn,
        c.stvec,
        c.sepc,
        c.scause,
        cause_desc(c.scause),
        c.stval,
        c.stimecmp,
        c.fcsr,
    ));
    for (idx, (cfg, lo, hi)) in c.pmp.decoded_entries().iter().enumerate() {
        if idx > 0 {
            out.push(',');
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
        out.push_str(&format!(
            "{{\"idx\":{idx},\"cfg\":{cfg},\"mode\":\"{mode}\",\"perms\":\"{perms}\",\"lo\":\"{lo:#010x}\",\"hi\":\"{hi:#010x}\"}}"
        ));
    }
    out.push_str("]},");

    // PLIC status flags (read-only checks without mutating alarms/queues)
    out.push_str(&format!(
        "\"plic\":{{\"virtio_blk\":{},\"virtio_rng\":{},\"virtio_9p\":{},\"virtio_net\":{},\"uart\":{},\"rtc\":{}}},",
        machine.bus.virtio.irq_pending(),
        machine.bus.virtio_rng.irq_pending(),
        machine.bus.virtio_9p.irq_pending(),
        machine.bus.virtio_net.irq_pending(),
        machine.bus.uart.irq_pending(),
        machine.bus.rtc.irq_enabled && machine.bus.rtc.irq_status,
    ));

    // Disassembly window starting at hart.pc
    out.push_str("\"disasm\":[");
    append_disasm_json(&mut out, hart, &machine.bus.ram, &session.breakpoints);
    out.push_str("],");

    // Memory hex dump
    append_mem_json(&mut out, hart, &machine.bus.ram, q);
    out.push(',');

    // Incremental UART text + events
    out.push_str(&format!(
        "\"uart\":{{\"start\":{u_start},\"end\":{u_end},\"text\":\""
    ));
    push_json_escaped(&mut out, &uart_text);
    out.push_str("\"},\"events\":[");
    for (i, ev) in session.events.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('"');
        push_json_escaped(&mut out, ev);
        out.push('"');
    }
    out.push_str("]}");
    out
}

fn append_disasm_json(out: &mut String, hart: &Hart, ram: &[u8], breakpoints: &HashSet<u32>) {
    let mut cur_va = hart.pc;
    for i in 0..18 {
        let Some(pa) = hart
            .mmu
            .peek_translate(cur_va, hart.priv_mode, hart.csr.satp, ram)
        else {
            break;
        };
        let Some(lo) = peek_ram_u16(ram, pa) else {
            break;
        };
        let (ir, len, text) = if hart.enable_c && (lo & 0x3) != 0x3 {
            let text = rvc::expand_fd(lo, hart.enable_f, hart.enable_d)
                .map(|exp| disasm::disassemble(exp, cur_va))
                .unwrap_or_else(|| format!("c.illegal {lo:#06x}"));
            (lo as u32, 2u32, text)
        } else {
            let Some(hi_pa) =
                hart.mmu
                    .peek_translate(cur_va.wrapping_add(2), hart.priv_mode, hart.csr.satp, ram)
            else {
                break;
            };
            let Some(hi) = peek_ram_u16(ram, hi_pa) else {
                break;
            };
            let ir = (lo as u32) | ((hi as u32) << 16);
            (ir, 4u32, disasm::disassemble(ir, cur_va))
        };
        if i > 0 {
            out.push(',');
        }
        let is_pc = cur_va == hart.pc;
        let has_bp = breakpoints.contains(&cur_va);
        out.push_str(&format!(
            "{{\"va\":\"{cur_va:#010x}\",\"pa\":\"{pa:#010x}\",\"raw\":\"{}\",\"len\":{len},\"text\":\"",
            if len == 2 {
                format!("{ir:#06x}")
            } else {
                format!("{ir:#010x}")
            }
        ));
        push_json_escaped(out, &text);
        out.push_str(&format!("\",\"is_pc\":{is_pc},\"bp\":{has_bp}}}"));
        cur_va = cur_va.wrapping_add(len);
    }
}

fn append_mem_json(out: &mut String, hart: &Hart, ram: &[u8], q: &StateQuery) {
    let eff_priv = if q.mem_virt && (hart.csr.satp >> 31) != 0 {
        hart.priv_mode.min(PRIV_SUPERVISOR)
    } else {
        PRIV_MACHINE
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
    out.push_str(&format!(
        "\"mem\":{{\"addr\":{},\"virt\":{},\"pa\":\"{pa_disp:#010x}\",\"ok\":{ok},\"hex\":\"{hex}\"}}",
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

fn json_get_str(json: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let pos = json.find(&needle)?;
    let rest = json[pos + needle.len()..].trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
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
    let needle = format!("\"{key}\"");
    let pos = json.find(&needle)?;
    let rest = json[pos + needle.len()..].trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    rest[..end].parse::<u64>().ok()
}
