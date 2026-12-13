//! VirtIO-Net MMIO v2 device (`0x1000_4000`, `DeviceID = 1`, PLIC IRQ 4) backed by `SlirpBackend`.

use crate::slirp::{NetMode, SlirpBackend, GUEST_MAC};
use crate::virtq::{write_slice, DescSeg, VirtioMmioMulti, VIRTIO_F_VERSION_1};

pub const VIRTIO_NET_DEVICE_ID: u32 = 1;
pub const VIRTIO_NET_F_MAC: u32 = 1 << 5;
pub const VIRTIO_NET_F_STATUS: u32 = 1 << 16;
pub const VIRTIO_NET_S_LINK_UP: u16 = 1;
pub const VIRTIO_NET_HDR_LEN: usize = 12;

/// VirtIO-Net MMIO device with RX (queue 0) and TX (queue 1).
pub struct VirtioNet {
    pub mmio: VirtioMmioMulti<2>,
    pub backend: SlirpBackend,
}

impl VirtioNet {
    /// Creates a detached `VirtioNet` placeholder (`--net none`).
    pub fn empty() -> Self {
        Self {
            mmio: VirtioMmioMulti::new(false),
            backend: SlirpBackend::new(NetMode::None).expect("NetMode::None never fails"),
        }
    }

    /// Creates an active `VirtioNet` device backed by `mode`.
    pub fn with_mode(mode: NetMode) -> Result<Self, String> {
        let attached = !matches!(mode, NetMode::None);
        let backend = SlirpBackend::new(mode)?;
        Ok(Self {
            mmio: VirtioMmioMulti::new(attached),
            backend,
        })
    }

    #[inline]
    pub fn irq_pending(&self) -> bool {
        self.mmio.irq_pending()
    }

    fn config_bytes(&self) -> [u8; 8] {
        let mut cfg = [0u8; 8];
        cfg[..6].copy_from_slice(&GUEST_MAC);
        cfg[6..8].copy_from_slice(&VIRTIO_NET_S_LINK_UP.to_le_bytes());
        cfg
    }

    pub fn read8(&self, offset: u32) -> u8 {
        if self.mmio.attached && (0x100..0x108).contains(&offset) {
            return self.config_bytes()[(offset - 0x100) as usize];
        }
        let aligned = offset & !0x3;
        let shift = (offset & 0x3) * 8;
        ((self.read32(aligned) >> shift) & 0xFF) as u8
    }

    pub fn read16(&self, offset: u32) -> u16 {
        if self.mmio.attached && offset == 0x106 {
            return VIRTIO_NET_S_LINK_UP;
        }
        let b0 = self.read8(offset) as u16;
        let b1 = self.read8(offset + 1) as u16;
        b0 | (b1 << 8)
    }

    pub fn read32(&self, offset: u32) -> u32 {
        if !self.mmio.attached {
            return self.mmio.read_common(0, 0, 0, 0, offset);
        }
        let cfg = self.config_bytes();
        match offset {
            0x100 => u32::from_le_bytes(cfg[0..4].try_into().unwrap()),
            0x104 => u32::from_le_bytes(cfg[4..8].try_into().unwrap()),
            _ => self.mmio.read_common(
                VIRTIO_NET_DEVICE_ID,
                VIRTIO_NET_F_MAC | VIRTIO_NET_F_STATUS,
                VIRTIO_F_VERSION_1,
                0,
                offset,
            ),
        }
    }

    pub fn write8(&mut self, offset: u32, val: u8, ram: &mut [u8]) -> bool {
        if (offset & 0x3) == 0 {
            self.write32(offset, val as u32, ram)
        } else {
            false
        }
    }

    pub fn write8_with_tape(
        &mut self,
        offset: u32,
        val: u8,
        ram: &mut [u8],
        tape: &mut crate::replay::ReplayTape,
    ) -> bool {
        if (offset & 0x3) == 0 {
            self.write32_with_tape(offset, val as u32, ram, tape)
        } else {
            false
        }
    }

    pub fn write16(&mut self, offset: u32, val: u16, ram: &mut [u8]) -> bool {
        if (offset & 0x3) == 0 {
            self.write32(offset, val as u32, ram)
        } else {
            false
        }
    }

    pub fn write16_with_tape(
        &mut self,
        offset: u32,
        val: u16,
        ram: &mut [u8],
        tape: &mut crate::replay::ReplayTape,
    ) -> bool {
        if (offset & 0x3) == 0 {
            self.write32_with_tape(offset, val as u32, ram, tape)
        } else {
            false
        }
    }

    /// Handles MMIO register writes and processes TX/RX queues when notified.
    /// Returns `true` if DMA modified guest RAM.
    pub fn write32(&mut self, offset: u32, val: u32, ram: &mut [u8]) -> bool {
        self.write32_inner(offset, val, ram, None)
    }

    /// Handles MMIO register writes with optional `ReplayTape` deterministic RX capture/replay.
    pub fn write32_with_tape(
        &mut self,
        offset: u32,
        val: u32,
        ram: &mut [u8],
        tape: &mut crate::replay::ReplayTape,
    ) -> bool {
        self.write32_inner(offset, val, ram, Some(tape))
    }

    fn write32_inner(
        &mut self,
        offset: u32,
        val: u32,
        ram: &mut [u8],
        tape: Option<&mut crate::replay::ReplayTape>,
    ) -> bool {
        if !self.mmio.attached {
            return false;
        }
        let Some(kicked_queue) = self.mmio.write_common(offset, val) else {
            return false;
        };

        let mut dma_wrote = false;
        if kicked_queue == 1 {
            let backend = &mut self.backend;
            dma_wrote |= self.mmio.process_avail(1, ram, |ram, segs| {
                handle_tx_chain(ram, segs, backend);
                0
            });
        }
        if kicked_queue == 0 || kicked_queue == 1 {
            match tape {
                Some(t) if t.mode != crate::replay::ReplayMode::Off => {
                    dma_wrote |= self.poll_with_tape(ram, t);
                }
                _ => dma_wrote |= self.poll_rx(ram),
            }
        }
        dma_wrote
    }

    /// Polls host sockets/timers and injects any pending inbound frames into the guest RX ring.
    pub fn poll(&mut self, ram: &mut [u8]) -> bool {
        if !self.mmio.attached {
            return false;
        }
        self.backend.poll();
        self.poll_rx(ram)
    }

    /// Polls inbound frames with optional deterministic replay/record hooks.
    pub fn poll_with_tape(&mut self, ram: &mut [u8], tape: &mut crate::replay::ReplayTape) -> bool {
        if !self.mmio.attached {
            return false;
        }
        let seq = tape.begin_net_poll();
        match tape.mode {
            crate::replay::ReplayMode::Off => self.poll(ram),
            crate::replay::ReplayMode::Record => {
                self.backend.poll();
                let mut any = false;
                while !self.backend.rx_queue.is_empty() && self.mmio.queues[0].has_avail(ram) {
                    let Some(frame) = self.backend.next_rx() else {
                        break;
                    };
                    if self.deliver_rx_frame(ram, &frame) {
                        tape.record_net_rx(seq, &frame);
                        any = true;
                    } else {
                        self.backend.rx_queue.push_front(frame);
                        break;
                    }
                }
                any
            }
            crate::replay::ReplayMode::Replay => {
                let mut any = false;
                while self.mmio.queues[0].has_avail(ram) {
                    let Some(frame) = tape.next_replay_net_rx(seq) else {
                        break;
                    };
                    if self.deliver_rx_frame(ram, &frame) {
                        any = true;
                    } else {
                        break;
                    }
                }
                any
            }
        }
    }

    fn deliver_rx_frame(&mut self, ram: &mut [u8], frame: &[u8]) -> bool {
        let hdr = [0u8; VIRTIO_NET_HDR_LEN];
        let needed = hdr.len() + frame.len();
        self.mmio.process_one(0, ram, |ram, segs| {
            let cap: usize = segs.iter().filter(|s| s.2).map(|s| s.1).sum();
            if cap < needed {
                return None;
            }
            let mut payload = Vec::with_capacity(needed);
            payload.extend_from_slice(&hdr);
            payload.extend_from_slice(frame);
            let mut off = 0usize;
            for &(pa, len, is_write) in segs {
                if !is_write || off >= payload.len() {
                    continue;
                }
                let take = len.min(payload.len() - off);
                if !write_slice(ram, pa, &payload[off..off + take]) {
                    return None;
                }
                off += take;
            }
            Some(off as u32)
        })
    }

    /// Drains queued backend RX frames into available guest RX descriptor chains.
    pub fn poll_rx(&mut self, ram: &mut [u8]) -> bool {
        let mut any = false;
        while !self.backend.rx_queue.is_empty() && self.mmio.queues[0].has_avail(ram) {
            let Some(frame) = self.backend.next_rx() else {
                break;
            };
            if self.deliver_rx_frame(ram, &frame) {
                any = true;
            } else {
                // Requeue if queue was temporarily full/unwritable
                self.backend.rx_queue.push_front(frame);
                break;
            }
        }
        any
    }
}

const MAX_NET_TX_FRAME: usize = 65536;

fn handle_tx_chain(ram: &[u8], segs: &[DescSeg], backend: &mut SlirpBackend) {
    let mut raw = Vec::new();
    for &(pa, len, is_write) in segs {
        if is_write || len == 0 {
            continue;
        }
        if raw.len().saturating_add(len) > MAX_NET_TX_FRAME {
            return;
        }
        if let Some(off) = crate::virtq::ram_slice(ram, pa, len) {
            raw.extend_from_slice(&ram[off..off + len]);
        }
    }
    if raw.len() > VIRTIO_NET_HDR_LEN {
        backend.tx_frame(&raw[VIRTIO_NET_HDR_LEN..]);
    }
}
