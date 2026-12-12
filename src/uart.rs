//! 8250/16550-compatible UART MMIO device with non-blocking host I/O.

use std::collections::VecDeque;
use std::io::{self, Read, Write};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::Duration;

const UI_TX_CAP: usize = 256 * 1024;

#[derive(Default)]
struct UiTxRing {
    buf: VecDeque<u8>,
    total: u64,
}

/// Shared TX/RX bridge connecting `Uart8250` with the interactive browser UI console.
pub struct UiUartTap {
    tx: Mutex<UiTxRing>,
    rx: Mutex<VecDeque<u8>>,
    wake: Option<Arc<(Mutex<u64>, Condvar)>>,
}

impl UiUartTap {
    fn new(wake: Option<Arc<(Mutex<u64>, Condvar)>>) -> Self {
        Self {
            tx: Mutex::new(UiTxRing {
                buf: VecDeque::with_capacity(4096),
                total: 0,
            }),
            rx: Mutex::new(VecDeque::new()),
            wake,
        }
    }

    fn push_tx(&self, byte: u8) {
        if let Ok(mut ring) = self.tx.lock() {
            if ring.buf.len() >= UI_TX_CAP {
                ring.buf.pop_front();
            }
            ring.buf.push_back(byte);
            ring.total = ring.total.wrapping_add(1);
        }
    }

    fn has_rx(&self) -> bool {
        self.rx.lock().map(|q| !q.is_empty()).unwrap_or(false)
    }

    fn pop_rx(&self) -> Option<u8> {
        self.rx.lock().ok()?.pop_front()
    }

    /// Appends host browser keystrokes to the UART RX queue and wakes a waiting WFI hart.
    pub fn push_rx_bytes(&self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        if let Ok(mut q) = self.rx.lock() {
            q.extend(bytes);
        }
        if let Some(wake) = &self.wake {
            if let Ok(mut seq) = wake.0.lock() {
                *seq = seq.wrapping_add(1);
                wake.1.notify_one();
            }
        }
    }

    /// Reads newly transmitted UART bytes starting at logical stream offset `from_seq`.
    /// Returns `(actual_start_seq, end_seq, bytes)`.
    pub fn read_tx_since(&self, from_seq: u64) -> (u64, u64, Vec<u8>) {
        let Ok(ring) = self.tx.lock() else {
            return (from_seq, from_seq, Vec::new());
        };
        let end = ring.total;
        let avail_start = end.saturating_sub(ring.buf.len() as u64);
        let actual_start = from_seq.max(avail_start).min(end);
        let skip = (actual_start - avail_start) as usize;
        let out: Vec<u8> = ring.buf.iter().skip(skip).copied().collect();
        (actual_start, end, out)
    }
}

pub const MONITOR_NONE: u8 = 0;
pub const MONITOR_HELP: u8 = 1;
pub const MONITOR_INFO: u8 = 2;
pub const MONITOR_TRACE: u8 = 3;

/// Emulates a minimal 8250 UART console mapped at `0x1000_0000`.
pub struct Uart8250 {
    rx: Option<Receiver<u8>>,
    pending: Option<u8>,
    rx_fifo: VecDeque<u8>,
    tx_sink: Option<Arc<Mutex<Vec<u8>>>>,
    host_exit: Arc<AtomicBool>,
    monitor_req: Arc<AtomicU8>,
    rx_wake: Option<Arc<(Mutex<u64>, Condvar)>>,
    ui_tap: Option<Arc<UiUartTap>>,
    pub ui_quiet: bool,
    stdout_buf: Vec<u8>,
    ier: u8,
    thre_ipending: bool,
    lcr: u8,
    mcr: u8,
    scr: u8,
    dll: u8,
    dlm: u8,
}

impl Default for Uart8250 {
    fn default() -> Self {
        Self::new()
    }
}

impl Uart8250 {
    /// Creates an interactive UART backed by a background `stdin` reader thread and `stdout`.
    /// `Ctrl+A` escape shortcuts: `x`/`q` exit, `h`/`?` help, `i` CPU info, `t` toggle trace.
    pub fn new() -> Self {
        let (tx, rx) = mpsc::channel();
        let host_exit = Arc::new(AtomicBool::new(false));
        let exit_flag = Arc::clone(&host_exit);
        let monitor_req = Arc::new(AtomicU8::new(MONITOR_NONE));
        let mon_flag = Arc::clone(&monitor_req);
        let wake = Arc::new((Mutex::new(0u64), Condvar::new()));
        let wake_tx = Arc::clone(&wake);
        let notify = |w: &Arc<(Mutex<u64>, Condvar)>| {
            if let Ok(mut seq) = w.0.lock() {
                *seq = seq.wrapping_add(1);
                w.1.notify_one();
            }
        };
        thread::spawn(move || {
            let mut stdin = io::stdin();
            let mut buf = [0u8; 1];
            let mut saw_ctrl_a = false;
            while stdin.read_exact(&mut buf).is_ok() {
                let b = buf[0];
                if saw_ctrl_a {
                    saw_ctrl_a = false;
                    match b {
                        b'x' | b'X' | b'q' | b'Q' => {
                            exit_flag.store(true, Ordering::Relaxed);
                            notify(&wake_tx);
                            break;
                        }
                        b'h' | b'H' | b'?' => {
                            mon_flag.store(MONITOR_HELP, Ordering::Relaxed);
                            notify(&wake_tx);
                            continue;
                        }
                        b'i' | b'I' => {
                            mon_flag.store(MONITOR_INFO, Ordering::Relaxed);
                            notify(&wake_tx);
                            continue;
                        }
                        b't' | b'T' => {
                            mon_flag.store(MONITOR_TRACE, Ordering::Relaxed);
                            notify(&wake_tx);
                            continue;
                        }
                        _ => {}
                    }
                    if tx.send(0x01).is_err() || tx.send(b).is_err() {
                        break;
                    }
                    notify(&wake_tx);
                    continue;
                }
                if b == 0x01 {
                    saw_ctrl_a = true;
                    continue;
                }
                if tx.send(b).is_err() {
                    break;
                }
                notify(&wake_tx);
            }
            if saw_ctrl_a {
                let _ = tx.send(0x01);
                notify(&wake_tx);
            }
        });
        Self::with_channel_wake(Some(rx), None, host_exit, monitor_req, Some(wake))
    }

    /// Creates a headless UART for tests that captures transmitted bytes in memory and reads
    /// from an optional `mpsc::Receiver<u8>`.
    pub fn new_headless(rx: Option<Receiver<u8>>, tx_sink: Option<Arc<Mutex<Vec<u8>>>>) -> Self {
        Self::with_channel_wake(
            rx,
            tx_sink,
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicU8::new(MONITOR_NONE)),
            None,
        )
    }

    fn with_channel_wake(
        rx: Option<Receiver<u8>>,
        tx_sink: Option<Arc<Mutex<Vec<u8>>>>,
        host_exit: Arc<AtomicBool>,
        monitor_req: Arc<AtomicU8>,
        rx_wake: Option<Arc<(Mutex<u64>, Condvar)>>,
    ) -> Self {
        Self {
            rx,
            pending: None,
            rx_fifo: VecDeque::new(),
            tx_sink,
            host_exit,
            monitor_req,
            rx_wake,
            ui_tap: None,
            ui_quiet: false,
            stdout_buf: Vec::with_capacity(64),
            ier: 0,
            thre_ipending: false,
            lcr: 0,
            mcr: 0,
            scr: 0,
            dll: 0,
            dlm: 0,
        }
    }

    /// Attaches (or reuses) a browser-UI TX/RX tap for live serial mirroring & input injection.
    pub fn attach_ui_tap(&mut self) -> Arc<UiUartTap> {
        if let Some(existing) = &self.ui_tap {
            return Arc::clone(existing);
        }
        if self.rx_wake.is_none() {
            self.rx_wake = Some(Arc::new((Mutex::new(0u64), Condvar::new())));
        }
        let tap = Arc::new(UiUartTap::new(self.rx_wake.clone()));
        self.ui_tap = Some(Arc::clone(&tap));
        tap
    }

    /// Consumes and returns any pending `Ctrl+A` host monitor escape command (`MONITOR_*`).
    #[inline]
    pub fn take_monitor_request(&self) -> u8 {
        self.monitor_req.swap(MONITOR_NONE, Ordering::Relaxed)
    }

    /// Flushes any buffered host `stdout` characters immediately.
    #[inline]
    pub fn flush_stdout(&mut self) {
        if !self.stdout_buf.is_empty() {
            let mut out = io::stdout();
            let _ = out.write_all(&self.stdout_buf);
            let _ = out.flush();
            self.stdout_buf.clear();
        }
    }

    /// Waits up to `timeout` for incoming UART stdin bytes without missing concurrent notifications.
    pub fn wait_rx_timeout(&mut self, timeout: Duration) {
        self.wait_rx_inner(timeout, true);
    }

    /// Waits up to `timeout` during WFI without pulling RX bytes directly into `pending` (for replay fidelity).
    pub fn wait_rx_idle_only(&mut self, timeout: Duration) {
        self.wait_rx_inner(timeout, false);
    }

    fn wait_rx_inner(&mut self, timeout: Duration, poll_live: bool) {
        self.flush_stdout();
        if poll_live {
            self.poll_rx();
        }
        if self.pending.is_some()
            || self.host_exit_requested()
            || self.monitor_req.load(Ordering::Relaxed) != MONITOR_NONE
            || self.ui_tap.as_ref().is_some_and(|t| t.has_rx())
        {
            return;
        }
        if let Some(wake) = self.rx_wake.clone() {
            let seq_before = wake.0.lock().map(|g| *g).unwrap_or(0);
            if poll_live {
                self.poll_rx();
            }
            if self.pending.is_some()
                || self.host_exit_requested()
                || self.monitor_req.load(Ordering::Relaxed) != MONITOR_NONE
                || self.ui_tap.as_ref().is_some_and(|t| t.has_rx())
            {
                return;
            }
            if let Ok(guard) = wake.0.lock() {
                if *guard == seq_before {
                    let _ = wake.1.wait_timeout(guard, timeout);
                }
            }
            if poll_live {
                self.poll_rx();
            }
        } else {
            thread::sleep(timeout);
        }
    }

    /// Returns `true` if the user pressed `Ctrl+A` followed by `x` on the host console.
    #[inline]
    pub fn host_exit_requested(&self) -> bool {
        self.host_exit.load(Ordering::Relaxed)
    }

    /// Returns `true` when an enabled UART interrupt source (RX data ready or TX empty) is active.
    #[inline]
    pub fn irq_pending(&self) -> bool {
        ((self.ier & 0x01) != 0 && self.pending.is_some())
            || ((self.ier & 0x02) != 0 && self.thre_ipending)
    }

    pub fn snapshot_raw(&self) -> (u8, bool, u8, u8, u8, u8, u8, Option<u8>) {
        (
            self.ier,
            self.thre_ipending,
            self.lcr,
            self.mcr,
            self.scr,
            self.dll,
            self.dlm,
            self.pending,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn restore_raw(
        &mut self,
        ier: u8,
        thre_ipending: bool,
        lcr: u8,
        mcr: u8,
        scr: u8,
        dll: u8,
        dlm: u8,
        pending: Option<u8>,
    ) {
        self.ier = ier;
        self.thre_ipending = thre_ipending;
        self.lcr = lcr;
        self.mcr = mcr;
        self.scr = scr;
        self.dll = dll;
        self.dlm = dlm;
        self.pending = pending;
        self.rx_fifo.clear();
    }

    /// Returns `true` when an unread RX byte is already buffered in the UART.
    #[inline(always)]
    pub fn has_rx_buffered(&self) -> bool {
        self.pending.is_some()
    }

    /// Returns `true` if reading UART register `offset` should poll host RX.
    #[inline(always)]
    pub fn needs_rx_poll(&self, offset: u32) -> bool {
        (self.lcr & 0x80) == 0 && matches!(offset, 0x00 | 0x02 | 0x05)
    }

    /// Tries to receive one byte from the live host RX channel or attached UI tap.
    #[inline]
    pub fn try_recv_live(&mut self) -> Option<u8> {
        if self.pending.is_none() {
            if let Some(rx) = &self.rx {
                if let Ok(byte) = rx.try_recv() {
                    return Some(byte);
                }
            }
            if let Some(tap) = &self.ui_tap {
                if let Some(byte) = tap.pop_rx() {
                    return Some(byte);
                }
            }
        }
        None
    }

    /// Injects a received byte (live, fuzzed, or replayed) into the UART RX FIFO.
    #[inline]
    pub fn push_rx_byte(&mut self, byte: u8) {
        if self.pending.is_none() {
            self.pending = Some(byte);
        } else if self.rx_fifo.len() < 4096 {
            self.rx_fifo.push_back(byte);
        }
    }

    /// Polls the background receiver channel if no byte is currently buffered.
    pub fn poll_rx(&mut self) {
        if let Some(byte) = self.try_recv_live() {
            self.push_rx_byte(byte);
        }
    }

    /// Reads an 8-bit UART register at `offset` relative to `UART_BASE` without polling RX.
    pub fn read8_no_poll(&mut self, offset: u32) -> u8 {
        let dlab = (self.lcr & 0x80) != 0;
        match offset {
            0x00 => {
                if dlab {
                    self.dll
                } else {
                    let out = self.pending.take().unwrap_or(0);
                    if self.pending.is_none() {
                        self.pending = self.rx_fifo.pop_front();
                    }
                    out
                }
            }
            0x01 => {
                if dlab {
                    self.dlm
                } else {
                    self.ier
                }
            }
            0x02 => {
                // IIR: prioritize Received Data Available (0x04), then THRE (0x02).
                // Reading IIR when reporting THRE acknowledges and clears thre_ipending.
                if self.pending.is_some() {
                    0x04
                } else if (self.ier & 0x02) != 0 && self.thre_ipending {
                    self.thre_ipending = false;
                    0x02
                } else {
                    0x01
                }
            }
            0x03 => self.lcr,
            0x04 => self.mcr,
            0x05 => {
                let dr = if self.pending.is_some() { 0x01 } else { 0x00 };
                0x60 | dr // THRE (0x20) | TEMT (0x40) | Data Ready (0x01)
            }
            0x06 => 0xB0, // MSR: DCD | DSR | CTS asserted
            0x07 => self.scr,
            _ => 0,
        }
    }

    /// Reads an 8-bit UART register at `offset` relative to `UART_BASE`.
    pub fn read8(&mut self, offset: u32) -> u8 {
        if self.needs_rx_poll(offset) {
            self.poll_rx();
        }
        self.read8_no_poll(offset)
    }

    /// Writes an 8-bit UART register at `offset` relative to `UART_BASE`.
    pub fn write8(&mut self, offset: u32, val: u8) {
        let dlab = (self.lcr & 0x80) != 0;
        match offset {
            0x00 => {
                if dlab {
                    self.dll = val;
                } else {
                    if let Some(tap) = &self.ui_tap {
                        tap.push_tx(val);
                    }
                    if let Some(sink) = &self.tx_sink {
                        if let Ok(mut buf) = sink.lock() {
                            buf.push(val);
                        }
                    } else if !self.ui_quiet {
                        self.stdout_buf.push(val);
                        if val == b'\n'
                            || val < 0x20
                            || matches!(val, b':' | b'#' | b'$' | b'>')
                            || self.stdout_buf.len() >= 64
                        {
                            self.flush_stdout();
                        }
                    }
                    // Byte transmitted immediately; raise THRE interrupt if THRI is enabled.
                    self.thre_ipending = (self.ier & 0x02) != 0;
                }
            }
            0x01 => {
                if dlab {
                    self.dlm = val;
                } else {
                    if (val & 0x02) != 0 && (self.ier & 0x02) == 0 {
                        self.thre_ipending = true;
                    } else if (val & 0x02) == 0 {
                        self.thre_ipending = false;
                    }
                    self.ier = val;
                }
            }
            0x02 => {
                // FCR (FIFO Control Register) - accepted as no-op
            }
            0x03 => self.lcr = val,
            0x04 => self.mcr = val,
            0x07 => self.scr = val,
            _ => {}
        }
    }
}

impl Drop for Uart8250 {
    fn drop(&mut self) {
        self.flush_stdout();
    }
}
