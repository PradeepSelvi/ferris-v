//! 8250/16550-compatible UART MMIO device with non-blocking host I/O.

use std::io::{self, Read, Write};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::thread;

/// Emulates a minimal 8250 UART console mapped at `0x1000_0000`.
pub struct Uart8250 {
    rx: Option<Receiver<u8>>,
    pending: Option<u8>,
    tx_sink: Option<Arc<Mutex<Vec<u8>>>>,
    ier: u8,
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
    pub fn new() -> Self {
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let mut stdin = io::stdin();
            let mut buf = [0u8; 1];
            while stdin.read_exact(&mut buf).is_ok() {
                if tx.send(buf[0]).is_err() {
                    break;
                }
            }
        });
        Self::with_channel(Some(rx), None)
    }

    /// Creates a headless UART for tests that captures transmitted bytes in memory and reads
    /// from an optional `mpsc::Receiver<u8>`.
    pub fn new_headless(rx: Option<Receiver<u8>>, tx_sink: Option<Arc<Mutex<Vec<u8>>>>) -> Self {
        Self::with_channel(rx, tx_sink)
    }

    fn with_channel(rx: Option<Receiver<u8>>, tx_sink: Option<Arc<Mutex<Vec<u8>>>>) -> Self {
        Self {
            rx,
            pending: None,
            tx_sink,
            ier: 0,
            lcr: 0,
            mcr: 0,
            scr: 0,
            dll: 0,
            dlm: 0,
        }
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
                // IIR: report Received Data Available (0x04) when RX has data so
                // irq=0 polled 8250 drivers enter serial8250_rx_chars.
                self.poll_rx();
                if self.pending.is_some() {
                    0x04
                } else if (self.ier & 0x02) != 0 {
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
                } else if let Some(sink) = &self.tx_sink {
                    if let Ok(mut buf) = sink.lock() {
                        buf.push(val);
                    }
                } else {
                    let mut out = io::stdout();
                    let _ = out.write_all(&[val]);
                    let _ = out.flush();
                }
            }
            0x01 => {
                if dlab {
                    self.dlm = val;
                } else {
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
