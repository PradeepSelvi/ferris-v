//! 8250/16550-compatible UART MMIO device with non-blocking host I/O.

use std::io::{self, Read, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::thread;

/// Emulates a minimal 8250 UART console mapped at `0x1000_0000`.
pub struct Uart8250 {
    rx: Option<Receiver<u8>>,
    pending: Option<u8>,
    tx_sink: Option<Arc<Mutex<Vec<u8>>>>,
    host_exit: Arc<AtomicBool>,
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
    /// Pressing `Ctrl+A` followed by `x` sets `host_exit_requested()` so a hung guest can exit.
    pub fn new() -> Self {
        let (tx, rx) = mpsc::channel();
        let host_exit = Arc::new(AtomicBool::new(false));
        let exit_flag = Arc::clone(&host_exit);
        thread::spawn(move || {
            let mut stdin = io::stdin();
            let mut buf = [0u8; 1];
            let mut saw_ctrl_a = false;
            while stdin.read_exact(&mut buf).is_ok() {
                let b = buf[0];
                if saw_ctrl_a {
                    saw_ctrl_a = false;
                    if b == b'x' || b == b'X' {
                        exit_flag.store(true, Ordering::Relaxed);
                        break;
                    }
                    if tx.send(0x01).is_err() || tx.send(b).is_err() {
                        break;
                    }
                    continue;
                }
                if b == 0x01 {
                    saw_ctrl_a = true;
                    continue;
                }
                if tx.send(b).is_err() {
                    break;
                }
            }
            if saw_ctrl_a {
                let _ = tx.send(0x01);
            }
        });
        Self::with_channel(Some(rx), None, host_exit)
    }

    /// Creates a headless UART for tests that captures transmitted bytes in memory and reads
    /// from an optional `mpsc::Receiver<u8>`.
    pub fn new_headless(rx: Option<Receiver<u8>>, tx_sink: Option<Arc<Mutex<Vec<u8>>>>) -> Self {
        Self::with_channel(rx, tx_sink, Arc::new(AtomicBool::new(false)))
    }

    fn with_channel(
        rx: Option<Receiver<u8>>,
        tx_sink: Option<Arc<Mutex<Vec<u8>>>>,
        host_exit: Arc<AtomicBool>,
    ) -> Self {
        Self {
            rx,
            pending: None,
            tx_sink,
            host_exit,
            ier: 0,
            thre_ipending: false,
            lcr: 0,
            mcr: 0,
            scr: 0,
            dll: 0,
            dlm: 0,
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

    /// Polls the background receiver channel if no byte is currently buffered.
    pub fn poll_rx(&mut self) {
        if self.pending.is_none() {
            if let Some(rx) = &self.rx {
                if let Ok(byte) = rx.try_recv() {
                    self.pending = Some(byte);
                }
            }
        }
    }

    /// Reads an 8-bit UART register at `offset` relative to `UART_BASE`.
    pub fn read8(&mut self, offset: u32) -> u8 {
        let dlab = (self.lcr & 0x80) != 0;
        match offset {
            0x00 => {
                if dlab {
                    self.dll
                } else {
                    self.poll_rx();
                    self.pending.take().unwrap_or(0)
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
                self.poll_rx();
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
                self.poll_rx();
                let dr = if self.pending.is_some() { 0x01 } else { 0x00 };
                0x60 | dr // THRE (0x20) | TEMT (0x40) | Data Ready (0x01)
            }
            0x06 => 0xB0, // MSR: DCD | DSR | CTS asserted
            0x07 => self.scr,
            _ => 0,
        }
    }

    /// Writes an 8-bit UART register at `offset` relative to `UART_BASE`.
    pub fn write8(&mut self, offset: u32, val: u8) {
        let dlab = (self.lcr & 0x80) != 0;
        match offset {
            0x00 => {
                if dlab {
                    self.dll = val;
                } else {
                    if let Some(sink) = &self.tx_sink {
                        if let Ok(mut buf) = sink.lock() {
                            buf.push(val);
                        }
                    } else {
                        let mut out = io::stdout();
                        let _ = out.write_all(&[val]);
                        let _ = out.flush();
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
