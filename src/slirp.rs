//! Pure-Rust zero-dependency user-space SLIRP IPv4/UDP/TCP/ICMP/ARP/DHCP stack + loopback.

use std::collections::VecDeque;
use std::io::{self, ErrorKind, Read, Write};
use std::net::{Ipv4Addr, Shutdown, SocketAddr, SocketAddrV4, TcpListener, TcpStream, UdpSocket};
use std::sync::mpsc;
use std::time::{Duration, Instant};

pub const GUEST_MAC: [u8; 6] = [0x52, 0x54, 0x00, 0x12, 0x34, 0x56];
pub const GATEWAY_MAC: [u8; 6] = [0x52, 0x55, 0x0A, 0x00, 0x02, 0x02];
pub const GATEWAY_IP: [u8; 4] = [10, 0, 2, 2];
pub const DNS_IP: [u8; 4] = [10, 0, 2, 3];
pub const GUEST_IP: [u8; 4] = [10, 0, 2, 15];
pub const NETMASK_IP: [u8; 4] = [255, 255, 255, 0];

const ETHERTYPE_ARP: u16 = 0x0806;
const ETHERTYPE_IPV4: u16 = 0x0800;
const IP_PROTO_ICMP: u8 = 1;
const IP_PROTO_TCP: u8 = 6;
const IP_PROTO_UDP: u8 = 17;

const TCP_FIN: u8 = 0x01;
const TCP_SYN: u8 = 0x02;
const TCP_RST: u8 = 0x04;
const TCP_PSH: u8 = 0x08;
const TCP_ACK: u8 = 0x10;

const MAX_UDP_SESSIONS: usize = 256;
const MAX_TCP_SESSIONS: usize = 256;
const MAX_TCP_CONNECTING: usize = 32;
const MAX_RX_QUEUE: usize = 1024;
const TCP_MSS: usize = 1460;
const UDP_IDLE_TIMEOUT: Duration = Duration::from_secs(60);
const TCP_IDLE_TIMEOUT: Duration = Duration::from_secs(300);
const TCP_CONNECT_TIMEOUT: Duration = Duration::from_secs(3);
const TCP_RTX_INTERVAL: Duration = Duration::from_millis(250);
const TCP_MAX_RETRIES: u8 = 4;
const MAX_PENDING_TCP_TX: usize = 256 * 1024;
const TCP_FIN_LINGER: Duration = Duration::from_secs(5);

/// Host-to-guest TCP port forward rule (`hostfwd=tcp:[addr:]host_port-[guest_addr:]guest_port`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostFwd {
    pub host_port: u16,
    pub guest_port: u16,
}

/// Network backend configuration (`--net`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum NetMode {
    #[default]
    None,
    Loopback,
    User {
        hostfwd: Vec<HostFwd>,
    },
}

struct UdpSession {
    guest_ip: [u8; 4],
    guest_port: u16,
    remote_ip: [u8; 4],
    remote_port: u16,
    socket: UdpSocket,
    last_active: Instant,
}

enum TcpState {
    Connecting {
        rx: mpsc::Receiver<io::Result<TcpStream>>,
        host_isn: u32,
        started: Instant,
    },
    SynSent(Option<TcpStream>),
    Established {
        stream: TcpStream,
        unacked_tx: VecDeque<(u32, Vec<u8>, Instant, u8)>,
        pending_tx: VecDeque<u8>,
        fin_from_guest: bool,
        fin_from_host: bool,
    },
}

struct TcpSession {
    guest_ip: [u8; 4],
    guest_port: u16,
    remote_ip: [u8; 4],
    remote_port: u16,
    guest_seq: u32,
    host_seq: u32,
    host_ack: u32,
    rx_window: u32,
    state: TcpState,
    ooo_buf: Vec<(u32, Vec<u8>)>,
    last_active: Instant,
}

fn flush_pending_tx(
    stream: &mut TcpStream,
    pending_tx: &mut VecDeque<u8>,
    fin_from_guest: bool,
) -> io::Result<()> {
    while !pending_tx.is_empty() {
        let (a, b) = pending_tx.as_slices();
        let slice = if !a.is_empty() { a } else { b };
        match stream.write(slice) {
            Ok(0) => {
                return Err(io::Error::new(
                    ErrorKind::WriteZero,
                    "host TCP stream closed on write",
                ));
            }
            Ok(n) => {
                pending_tx.drain(..n);
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock || e.kind() == ErrorKind::Interrupted => {
                break;
            }
            Err(e) => return Err(e),
        }
    }
    if pending_tx.is_empty() && fin_from_guest {
        let _ = stream.shutdown(Shutdown::Write);
    }
    Ok(())
}

/// User-space virtual Ethernet router (`Loopback` or `User` SLIRP with `std::net` sockets).
pub struct SlirpBackend {
    pub mode: NetMode,
    pub guest_mac: [u8; 6],
    pub guest_ip: [u8; 4],
    pub rx_queue: VecDeque<Vec<u8>>,
    udp_sessions: Vec<UdpSession>,
    tcp_sessions: Vec<TcpSession>,
    fwd_listeners: Vec<(u16, TcpListener)>,
    host_dns: Ipv4Addr,
    ip_id: u16,
    isn_counter: u32,
}

impl SlirpBackend {
    /// Creates a new SLIRP backend for `mode`.
    pub fn new(mode: NetMode) -> Result<Self, String> {
        let mut fwd_listeners = Vec::new();
        if let NetMode::User { hostfwd } = &mode {
            for rule in hostfwd {
                let listener = TcpListener::bind(("0.0.0.0", rule.host_port)).map_err(|e| {
                    format!(
                        "failed to bind hostfwd tcp port {}->{}: {e}",
                        rule.host_port, rule.guest_port
                    )
                })?;
                listener
                    .set_nonblocking(true)
                    .map_err(|e| format!("failed to set hostfwd nonblocking: {e}"))?;
                fwd_listeners.push((rule.guest_port, listener));
            }
        }
        Ok(Self {
            mode,
            guest_mac: GUEST_MAC,
            guest_ip: GUEST_IP,
            rx_queue: VecDeque::new(),
            udp_sessions: Vec::new(),
            tcp_sessions: Vec::new(),
            fwd_listeners,
            host_dns: detect_host_dns(),
            ip_id: 1,
            isn_counter: 0x1020_3040,
        })
    }

    pub fn is_attached(&self) -> bool {
        !matches!(self.mode, NetMode::None)
    }

    /// Returns backend mode label and `(rx_queued, udp_sessions, tcp_sessions)`.
    pub fn telemetry(&self) -> (&'static str, usize, usize, usize) {
        let label = match self.mode {
            NetMode::None => "none",
            NetMode::Loopback => "loopback",
            NetMode::User { .. } => "user",
        };
        (
            label,
            self.rx_queue.len(),
            self.udp_sessions.len(),
            self.tcp_sessions.len(),
        )
    }

    pub fn next_rx(&mut self) -> Option<Vec<u8>> {
        self.rx_queue.pop_front()
    }

    /// Processes an outbound Ethernet frame emitted by the guest OS.
    pub fn tx_frame(&mut self, frame: &[u8]) {
        match self.mode {
            NetMode::None => {}
            NetMode::Loopback => {
                if !frame.is_empty() && self.rx_queue.len() < MAX_RX_QUEUE {
                    self.rx_queue.push_back(frame.to_vec());
                }
            }
            NetMode::User { .. } => {
                self.handle_eth(frame);
            }
        }
    }

    /// Polls nonblocking host UDP/TCP sockets and hostfwd listeners for incoming data.
    pub fn poll(&mut self) {
        if !matches!(self.mode, NetMode::User { .. }) {
            return;
        }
        if !self.fwd_listeners.is_empty() {
            self.poll_hostfwd();
        }
        if !self.udp_sessions.is_empty() {
            self.poll_udp();
        }
        if !self.tcp_sessions.is_empty() {
            self.poll_tcp();
        }
    }

    fn next_ip_id(&mut self) -> u16 {
        let id = self.ip_id;
        self.ip_id = self.ip_id.wrapping_add(1);
        id
    }

    fn next_isn(&mut self) -> u32 {
        self.isn_counter = self.isn_counter.wrapping_add(0x0101_0007);
        self.isn_counter
    }

    fn real_target_ip(&self, dst: [u8; 4], dst_port: u16) -> Ipv4Addr {
        if dst == GATEWAY_IP {
            Ipv4Addr::LOCALHOST
        } else if dst == DNS_IP && dst_port == 53 {
            self.host_dns
        } else {
            Ipv4Addr::from(dst)
        }
    }

    fn handle_eth(&mut self, frame: &[u8]) {
        if frame.len() < 14 {
            return;
        }
        let mut src_mac = [0u8; 6];
        src_mac.copy_from_slice(&frame[6..12]);
        self.guest_mac = src_mac;

        let ethertype = u16::from_be_bytes([frame[12], frame[13]]);
        let payload = &frame[14..];
        match ethertype {
            ETHERTYPE_ARP => self.handle_arp(src_mac, payload),
            ETHERTYPE_IPV4 => self.handle_ipv4(payload),
            _ => {}
        }
    }

    fn handle_arp(&mut self, guest_mac: [u8; 6], pkt: &[u8]) {
        if pkt.len() < 28 {
            return;
        }
        let htype = u16::from_be_bytes([pkt[0], pkt[1]]);
        let ptype = u16::from_be_bytes([pkt[2], pkt[3]]);
        let oper = u16::from_be_bytes([pkt[6], pkt[7]]);
        if htype != 1 || ptype != ETHERTYPE_IPV4 || pkt[4] != 6 || pkt[5] != 4 || oper != 1 {
            return;
        }
        let mut spa = [0u8; 4];
        spa.copy_from_slice(&pkt[14..18]);
        let mut tpa = [0u8; 4];
        tpa.copy_from_slice(&pkt[24..28]);

        if spa != [0, 0, 0, 0] {
            self.guest_ip = spa;
        }
        if tpa != GATEWAY_IP && tpa != DNS_IP {
            return;
        }

        let mut reply = Vec::with_capacity(42);
        reply.extend_from_slice(&guest_mac);
        reply.extend_from_slice(&GATEWAY_MAC);
        reply.extend_from_slice(&ETHERTYPE_ARP.to_be_bytes());
        // ARP header + payload (28 bytes)
        reply.extend_from_slice(&1u16.to_be_bytes()); // HTYPE Ethernet
        reply.extend_from_slice(&ETHERTYPE_IPV4.to_be_bytes()); // PTYPE IPv4
        reply.push(6);
        reply.push(4);
        reply.extend_from_slice(&2u16.to_be_bytes()); // REPLY
        reply.extend_from_slice(&GATEWAY_MAC);
        reply.extend_from_slice(&tpa);
        reply.extend_from_slice(&guest_mac);
        reply.extend_from_slice(&spa);
        if self.rx_queue.len() < MAX_RX_QUEUE {
            self.rx_queue.push_back(reply);
        }
    }

    fn handle_ipv4(&mut self, pkt: &[u8]) {
        if pkt.len() < 20 || (pkt[0] >> 4) != 4 {
            return;
        }
        let ihl = ((pkt[0] & 0x0F) as usize) * 4;
        let total_len = u16::from_be_bytes([pkt[2], pkt[3]]) as usize;
        if ihl < 20 || pkt.len() < ihl || total_len < ihl || total_len > pkt.len() {
            return;
        }
        let proto = pkt[9];
        let src_ip = [pkt[12], pkt[13], pkt[14], pkt[15]];
        let dst_ip = [pkt[16], pkt[17], pkt[18], pkt[19]];
        if src_ip != [0, 0, 0, 0] && src_ip != [255, 255, 255, 255] {
            self.guest_ip = src_ip;
        }
        let payload = &pkt[ihl..total_len];
        match proto {
            IP_PROTO_ICMP => self.handle_icmp(src_ip, dst_ip, payload),
            IP_PROTO_UDP => self.handle_udp(src_ip, dst_ip, payload),
            IP_PROTO_TCP => self.handle_tcp(src_ip, dst_ip, payload),
            _ => {}
        }
    }

    fn push_ipv4_frame(&mut self, src_ip: [u8; 4], dst_ip: [u8; 4], proto: u8, payload: &[u8]) {
        let total_len = 20 + payload.len();
        if total_len > u16::MAX as usize {
            return;
        }
        let ip_id = self.next_ip_id();
        let mut frame = Vec::with_capacity(14 + total_len);
        frame.extend_from_slice(&self.guest_mac);
        frame.extend_from_slice(&GATEWAY_MAC);
        frame.extend_from_slice(&ETHERTYPE_IPV4.to_be_bytes());

        let ip_start = frame.len();
        frame.push(0x45); // v4, IHL=5
        frame.push(0x00);
        frame.extend_from_slice(&(total_len as u16).to_be_bytes());
        frame.extend_from_slice(&ip_id.to_be_bytes());
        frame.extend_from_slice(&0x4000u16.to_be_bytes()); // DF
        frame.push(64); // TTL
        frame.push(proto);
        frame.extend_from_slice(&[0, 0]); // checksum placeholder
        frame.extend_from_slice(&src_ip);
        frame.extend_from_slice(&dst_ip);
        let csum = internet_checksum(&frame[ip_start..ip_start + 20]);
        frame[ip_start + 10..ip_start + 12].copy_from_slice(&csum.to_be_bytes());

        frame.extend_from_slice(payload);
        if self.rx_queue.len() < MAX_RX_QUEUE {
            self.rx_queue.push_back(frame);
        }
    }

    fn handle_icmp(&mut self, src_ip: [u8; 4], dst_ip: [u8; 4], icmp: &[u8]) {
        if icmp.len() < 8 || icmp[0] != 8 || icmp[1] != 0 {
            return;
        }
        // Answer ICMP Echo Request (`ping`) targeting virtual gateway/DNS or subnet.
        let mut reply = icmp.to_vec();
        reply[0] = 0; // Echo Reply
        reply[1] = 0;
        reply[2] = 0;
        reply[3] = 0;
        let csum = internet_checksum(&reply);
        reply[2..4].copy_from_slice(&csum.to_be_bytes());
        self.push_ipv4_frame(dst_ip, src_ip, IP_PROTO_ICMP, &reply);
    }

    fn handle_udp(&mut self, src_ip: [u8; 4], dst_ip: [u8; 4], udp: &[u8]) {
        if udp.len() < 8 {
            return;
        }
        let src_port = u16::from_be_bytes([udp[0], udp[1]]);
        let dst_port = u16::from_be_bytes([udp[2], udp[3]]);
        let udp_len = u16::from_be_bytes([udp[4], udp[5]]) as usize;
        if udp_len < 8 || udp_len > udp.len() {
            return;
        }
        let data = &udp[8..udp_len];

        // Built-in DHCPv4 server (UDP 68 -> 67)
        if src_port == 68 && dst_port == 67 {
            self.handle_dhcp(data);
            return;
        }

        // Lookup or create NAT UdpSocket session
        let now = Instant::now();
        if let Some(pos) = self.udp_sessions.iter().position(|s| {
            s.guest_ip == src_ip
                && s.guest_port == src_port
                && s.remote_ip == dst_ip
                && s.remote_port == dst_port
        }) {
            let real_ip = self.real_target_ip(dst_ip, dst_port);
            self.udp_sessions[pos].last_active = now;
            let _ = self.udp_sessions[pos]
                .socket
                .send_to(data, SocketAddrV4::new(real_ip, dst_port));
            return;
        }

        if self.udp_sessions.len() >= MAX_UDP_SESSIONS {
            if let Some((oldest_idx, _)) = self
                .udp_sessions
                .iter()
                .enumerate()
                .min_by_key(|(_, s)| s.last_active)
            {
                self.udp_sessions.swap_remove(oldest_idx);
            }
        }
        let Ok(sock) = UdpSocket::bind("0.0.0.0:0") else {
            return;
        };
        if sock.set_nonblocking(true).is_err() {
            return;
        }
        let real_ip = self.real_target_ip(dst_ip, dst_port);
        let _ = sock.send_to(data, SocketAddrV4::new(real_ip, dst_port));
        self.udp_sessions.push(UdpSession {
            guest_ip: src_ip,
            guest_port: src_port,
            remote_ip: dst_ip,
            remote_port: dst_port,
            socket: sock,
            last_active: now,
        });
    }

    fn handle_dhcp(&mut self, bootp: &[u8]) {
        if bootp.len() < 240 || bootp[0] != 1 || &bootp[236..240] != b"\x63\x82\x53\x63" {
            return;
        }
        let mut msg_type = 0u8;
        let mut idx = 240usize;
        while idx < bootp.len() {
            let opt = bootp[idx];
            if opt == 255 {
                break;
            }
            if opt == 0 {
                idx += 1;
                continue;
            }
            if idx + 1 >= bootp.len() {
                break;
            }
            let olen = bootp[idx + 1] as usize;
            if idx + 2 + olen > bootp.len() {
                break;
            }
            if opt == 53 && olen >= 1 {
                msg_type = bootp[idx + 2];
            }
            idx += 2 + olen;
        }
        let reply_type = match msg_type {
            1 => 2u8, // DISCOVER -> OFFER
            3 => 5u8, // REQUEST -> ACK
            _ => return,
        };

        let mut dhcp = vec![0u8; 300];
        dhcp[0] = 2; // BOOTREPLY
        dhcp[1] = 1; // Ethernet
        dhcp[2] = 6; // MAC len
        dhcp[4..8].copy_from_slice(&bootp[4..8]); // XID
        dhcp[10..12].copy_from_slice(&bootp[10..12]); // flags
        dhcp[16..20].copy_from_slice(&GUEST_IP); // YIADDR
        dhcp[20..24].copy_from_slice(&GATEWAY_IP); // SIADDR
        dhcp[28..34].copy_from_slice(&self.guest_mac); // CHADDR
        dhcp[236..240].copy_from_slice(b"\x63\x82\x53\x63");

        let mut p = 240usize;
        let mut push_opt = |code: u8, val: &[u8]| {
            dhcp[p] = code;
            dhcp[p + 1] = val.len() as u8;
            dhcp[p + 2..p + 2 + val.len()].copy_from_slice(val);
            p += 2 + val.len();
        };
        push_opt(53, &[reply_type]);
        push_opt(54, &GATEWAY_IP); // Server ID
        push_opt(51, &86400u32.to_be_bytes()); // Lease time
        push_opt(1, &NETMASK_IP);
        push_opt(3, &GATEWAY_IP);
        push_opt(6, &DNS_IP);
        dhcp[p] = 255;
        self.guest_ip = GUEST_IP;

        self.push_udp_packet(GATEWAY_IP, 67, GUEST_IP, 68, &dhcp);
    }

    fn push_udp_packet(
        &mut self,
        src_ip: [u8; 4],
        src_port: u16,
        dst_ip: [u8; 4],
        dst_port: u16,
        payload: &[u8],
    ) {
        let udp_len = 8 + payload.len();
        if udp_len > u16::MAX as usize {
            return;
        }
        let mut udp = Vec::with_capacity(udp_len);
        udp.extend_from_slice(&src_port.to_be_bytes());
        udp.extend_from_slice(&dst_port.to_be_bytes());
        udp.extend_from_slice(&(udp_len as u16).to_be_bytes());
        udp.extend_from_slice(&[0, 0]);
        udp.extend_from_slice(payload);
        let csum = transport_checksum(src_ip, dst_ip, IP_PROTO_UDP, &udp);
        udp[6..8].copy_from_slice(&(if csum == 0 { 0xFFFF } else { csum }).to_be_bytes());
        self.push_ipv4_frame(src_ip, dst_ip, IP_PROTO_UDP, &udp);
    }

    fn push_tcp_segment(
        &mut self,
        src: ([u8; 4], u16),
        dst: ([u8; 4], u16),
        seq: u32,
        ack: u32,
        flags: u8,
        payload: &[u8],
    ) {
        let (src_ip, src_port) = src;
        let (dst_ip, dst_port) = dst;
        let mut seg = Vec::with_capacity(20 + payload.len());
        seg.extend_from_slice(&src_port.to_be_bytes());
        seg.extend_from_slice(&dst_port.to_be_bytes());
        seg.extend_from_slice(&seq.to_be_bytes());
        seg.extend_from_slice(&ack.to_be_bytes());
        seg.push(0x50); // data offset = 5 words (20 bytes)
        seg.push(flags);
        seg.extend_from_slice(&65535u16.to_be_bytes()); // window
        seg.extend_from_slice(&[0, 0]); // checksum placeholder
        seg.extend_from_slice(&[0, 0]); // urgent ptr
        seg.extend_from_slice(payload);
        let csum = transport_checksum(src_ip, dst_ip, IP_PROTO_TCP, &seg);
        seg[16..18].copy_from_slice(&csum.to_be_bytes());
        self.push_ipv4_frame(src_ip, dst_ip, IP_PROTO_TCP, &seg);
    }

    fn handle_tcp(&mut self, src_ip: [u8; 4], dst_ip: [u8; 4], tcp: &[u8]) {
        if tcp.len() < 20 {
            return;
        }
        let src_port = u16::from_be_bytes([tcp[0], tcp[1]]);
        let dst_port = u16::from_be_bytes([tcp[2], tcp[3]]);
        let seq = u32::from_be_bytes([tcp[4], tcp[5], tcp[6], tcp[7]]);
        let ack = u32::from_be_bytes([tcp[8], tcp[9], tcp[10], tcp[11]]);
        let doff = ((tcp[12] >> 4) as usize) * 4;
        if doff < 20 || tcp.len() < doff {
            return;
        }
        let flags = tcp[13];
        let win = u16::from_be_bytes([tcp[14], tcp[15]]) as u32;
        let data = &tcp[doff..];

        let existing = self.tcp_sessions.iter().position(|s| {
            s.guest_ip == src_ip
                && s.guest_port == src_port
                && s.remote_ip == dst_ip
                && s.remote_port == dst_port
        });

        if let Some(pos) = existing {
            if (flags & TCP_RST) != 0 {
                self.tcp_sessions.swap_remove(pos);
                return;
            }
            let syn_ack_promoted = match &mut self.tcp_sessions[pos].state {
                TcpState::SynSent(slot) if (flags & (TCP_SYN | TCP_ACK)) == (TCP_SYN | TCP_ACK) => {
                    slot.take()
                }
                TcpState::Connecting { .. } => return,
                _ => None,
            };
            if let Some(stream) = syn_ack_promoted {
                let s = &mut self.tcp_sessions[pos];
                s.guest_seq = seq.wrapping_add(1);
                s.host_seq = ack;
                s.host_ack = ack;
                s.rx_window = win;
                s.state = TcpState::Established {
                    stream,
                    unacked_tx: VecDeque::new(),
                    pending_tx: VecDeque::new(),
                    fin_from_guest: false,
                    fin_from_host: false,
                };
                s.last_active = Instant::now();
                let gseq = s.guest_seq;
                let hseq = s.host_seq;
                self.push_tcp_segment(
                    (dst_ip, dst_port),
                    (src_ip, src_port),
                    hseq,
                    gseq,
                    TCP_ACK,
                    &[],
                );
                return;
            }

            {
                let s = &mut self.tcp_sessions[pos];
                s.rx_window = win;
                if (flags & TCP_ACK) != 0 {
                    if (ack.wrapping_sub(s.host_ack) as i32) > 0
                        && (s.host_seq.wrapping_sub(ack) as i32) >= 0
                    {
                        s.host_ack = ack;
                    }
                    if let TcpState::Established { unacked_tx, .. } = &mut s.state {
                        while let Some((seg_seq, seg_data, _, _)) = unacked_tx.front() {
                            let end = seg_seq.wrapping_add(seg_data.len() as u32);
                            if (ack.wrapping_sub(end) as i32) >= 0 {
                                unacked_tx.pop_front();
                            } else {
                                break;
                            }
                        }
                    }
                }
            }

            if !data.is_empty() {
                let s = &mut self.tcp_sessions[pos];
                let expected = s.guest_seq;
                let TcpState::Established {
                    stream,
                    pending_tx,
                    fin_from_guest,
                    ..
                } = &mut s.state
                else {
                    return;
                };
                if seq == expected {
                    if pending_tx.len() + data.len() > MAX_PENDING_TCP_TX {
                        let gseq = s.guest_seq;
                        let hseq = s.host_seq;
                        self.push_tcp_segment(
                            (dst_ip, dst_port),
                            (src_ip, src_port),
                            hseq,
                            gseq,
                            TCP_ACK,
                            &[],
                        );
                        return;
                    }
                    pending_tx.extend(data);
                    s.guest_seq = expected.wrapping_add(data.len() as u32);
                    s.last_active = Instant::now();
                    // Flush any contiguous buffered out-of-order segments.
                    loop {
                        let cur = s.guest_seq;
                        let Some(ooo_pos) = s.ooo_buf.iter().position(|(sseq, _)| *sseq == cur)
                        else {
                            break;
                        };
                        let (_, seg_data) = s.ooo_buf.swap_remove(ooo_pos);
                        pending_tx.extend(&seg_data);
                        s.guest_seq = cur.wrapping_add(seg_data.len() as u32);
                    }
                    if flush_pending_tx(stream, pending_tx, *fin_from_guest).is_err() {
                        let gseq = s.guest_seq;
                        let hseq = s.host_seq;
                        self.tcp_sessions.swap_remove(pos);
                        self.push_tcp_segment(
                            (dst_ip, dst_port),
                            (src_ip, src_port),
                            hseq,
                            gseq,
                            TCP_RST | TCP_ACK,
                            &[],
                        );
                        return;
                    }
                    let gseq = s.guest_seq;
                    let hseq = s.host_seq;
                    self.push_tcp_segment(
                        (dst_ip, dst_port),
                        (src_ip, src_port),
                        hseq,
                        gseq,
                        TCP_ACK,
                        &[],
                    );
                } else {
                    if (seq.wrapping_sub(expected) as i32) > 0
                        && s.ooo_buf.len() < 16
                        && data.len() <= 2048
                        && !s.ooo_buf.iter().any(|(sseq, _)| *sseq == seq)
                    {
                        s.ooo_buf.push((seq, data.to_vec()));
                    }
                    let gseq = s.guest_seq;
                    let hseq = s.host_seq;
                    self.push_tcp_segment(
                        (dst_ip, dst_port),
                        (src_ip, src_port),
                        hseq,
                        gseq,
                        TCP_ACK,
                        &[],
                    );
                }
            }

            if (flags & TCP_FIN) != 0 {
                let fin_seq = seq.wrapping_add(data.len() as u32);
                let s = &mut self.tcp_sessions[pos];
                if fin_seq == s.guest_seq {
                    match &mut s.state {
                        TcpState::Established {
                            stream,
                            pending_tx,
                            fin_from_guest,
                            ..
                        } => {
                            if !*fin_from_guest {
                                *fin_from_guest = true;
                                s.guest_seq = s.guest_seq.wrapping_add(1);
                                s.last_active = Instant::now();
                                if pending_tx.is_empty() {
                                    let _ = stream.shutdown(Shutdown::Write);
                                }
                            }
                            let gseq = s.guest_seq;
                            let hseq = s.host_seq;
                            self.push_tcp_segment(
                                (dst_ip, dst_port),
                                (src_ip, src_port),
                                hseq,
                                gseq,
                                TCP_ACK,
                                &[],
                            );
                        }
                        _ => {
                            s.guest_seq = s.guest_seq.wrapping_add(1);
                            let gseq = s.guest_seq;
                            let hseq = s.host_seq;
                            self.tcp_sessions.swap_remove(pos);
                            self.push_tcp_segment(
                                (dst_ip, dst_port),
                                (src_ip, src_port),
                                hseq,
                                gseq,
                                TCP_FIN | TCP_ACK,
                                &[],
                            );
                            return;
                        }
                    }
                }
            }

            if let TcpState::Established {
                unacked_tx,
                pending_tx,
                fin_from_guest,
                fin_from_host,
                ..
            } = &self.tcp_sessions[pos].state
            {
                let s = &self.tcp_sessions[pos];
                if *fin_from_guest
                    && *fin_from_host
                    && pending_tx.is_empty()
                    && unacked_tx.is_empty()
                    && s.host_ack == s.host_seq
                {
                    self.tcp_sessions.swap_remove(pos);
                }
            }
            return;
        }

        // New outbound guest connection (SYN without ACK)
        if (flags & TCP_SYN) == 0 || (flags & TCP_ACK) != 0 {
            if (flags & TCP_RST) == 0 {
                self.push_tcp_segment(
                    (dst_ip, dst_port),
                    (src_ip, src_port),
                    ack,
                    seq.wrapping_add(data.len() as u32 + u32::from((flags & TCP_FIN) != 0)),
                    TCP_RST | TCP_ACK,
                    &[],
                );
            }
            return;
        }

        if self.tcp_sessions.len() >= MAX_TCP_SESSIONS {
            if let Some((oldest_idx, _)) = self
                .tcp_sessions
                .iter()
                .enumerate()
                .min_by_key(|(_, s)| s.last_active)
            {
                let evicted = self.tcp_sessions.swap_remove(oldest_idx);
                self.push_tcp_segment(
                    (evicted.remote_ip, evicted.remote_port),
                    (evicted.guest_ip, evicted.guest_port),
                    evicted.host_seq,
                    evicted.guest_seq,
                    TCP_RST | TCP_ACK,
                    &[],
                );
            }
        }

        let connecting_count = self
            .tcp_sessions
            .iter()
            .filter(|s| matches!(s.state, TcpState::Connecting { .. }))
            .count();
        if connecting_count >= MAX_TCP_CONNECTING {
            self.push_tcp_segment(
                (dst_ip, dst_port),
                (src_ip, src_port),
                0,
                seq.wrapping_add(1),
                TCP_RST | TCP_ACK,
                &[],
            );
            return;
        }

        let real_ip = self.real_target_ip(dst_ip, dst_port);
        let addr = SocketAddr::V4(SocketAddrV4::new(real_ip, dst_port));
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(TcpStream::connect_timeout(&addr, Duration::from_secs(2)));
        });

        let host_seq = self.next_isn();
        let guest_seq = seq.wrapping_add(1);
        self.tcp_sessions.push(TcpSession {
            guest_ip: src_ip,
            guest_port: src_port,
            remote_ip: dst_ip,
            remote_port: dst_port,
            guest_seq,
            host_seq,
            host_ack: host_seq,
            rx_window: win,
            state: TcpState::Connecting {
                rx,
                host_isn: host_seq,
                started: Instant::now(),
            },
            ooo_buf: Vec::new(),
            last_active: Instant::now(),
        });
    }

    fn poll_hostfwd(&mut self) {
        let mut accepted = Vec::new();
        for (guest_port, listener) in &self.fwd_listeners {
            while self.tcp_sessions.len() + accepted.len() < MAX_TCP_SESSIONS {
                match listener.accept() {
                    Ok((stream, peer)) => {
                        if stream.set_nonblocking(true).is_ok() {
                            let rport = peer.port();
                            accepted.push((*guest_port, rport, stream));
                        }
                    }
                    Err(_) => break,
                }
            }
            if self.tcp_sessions.len() + accepted.len() >= MAX_TCP_SESSIONS {
                break;
            }
        }
        for (guest_port, rport, stream) in accepted {
            let isn = self.next_isn();
            let gip = self.guest_ip;
            self.tcp_sessions.push(TcpSession {
                guest_ip: gip,
                guest_port,
                remote_ip: GATEWAY_IP,
                remote_port: rport,
                guest_seq: 0,
                host_seq: isn.wrapping_add(1),
                host_ack: isn,
                rx_window: 65535,
                state: TcpState::SynSent(Some(stream)),
                ooo_buf: Vec::new(),
                last_active: Instant::now(),
            });
            self.push_tcp_segment((GATEWAY_IP, rport), (gip, guest_port), isn, 0, TCP_SYN, &[]);
        }
    }

    fn poll_udp(&mut self) {
        self.udp_sessions
            .retain(|s| s.last_active.elapsed() < UDP_IDLE_TIMEOUT);
        let mut buf = [0u8; 2048];
        let mut incoming = Vec::new();
        for s in &mut self.udp_sessions {
            while let Ok((n, _)) = s.socket.recv_from(&mut buf) {
                s.last_active = Instant::now();
                incoming.push((
                    s.remote_ip,
                    s.remote_port,
                    s.guest_ip,
                    s.guest_port,
                    buf[..n].to_vec(),
                ));
            }
        }
        for (sip, sport, dip, dport, data) in incoming {
            self.push_udp_packet(sip, sport, dip, dport, &data);
        }
    }

    fn poll_tcp(&mut self) {
        let mut buf = [0u8; TCP_MSS];
        let mut to_send = Vec::new();
        let mut closed = Vec::new();

        for (idx, s) in self.tcp_sessions.iter_mut().enumerate() {
            let mut promoted = None;
            let mut reset_close = false;
            match &mut s.state {
                TcpState::Connecting {
                    rx,
                    host_isn,
                    started,
                } => match rx.try_recv() {
                    Ok(Ok(stream)) if stream.set_nonblocking(true).is_ok() => {
                        let isn = *host_isn;
                        s.host_seq = isn.wrapping_add(1);
                        s.last_active = Instant::now();
                        to_send.push((
                            s.remote_ip,
                            s.remote_port,
                            s.guest_ip,
                            s.guest_port,
                            isn,
                            s.guest_seq,
                            TCP_SYN | TCP_ACK,
                            Vec::new(),
                        ));
                        promoted = Some(stream);
                    }
                    Ok(Ok(_)) | Ok(Err(_)) => {
                        reset_close = true;
                    }
                    Err(mpsc::TryRecvError::Disconnected) => {
                        reset_close = true;
                    }
                    Err(mpsc::TryRecvError::Empty) => {
                        if started.elapsed() > TCP_CONNECT_TIMEOUT {
                            reset_close = true;
                        }
                    }
                },
                TcpState::SynSent(_) => {
                    if s.last_active.elapsed() > TCP_CONNECT_TIMEOUT {
                        reset_close = true;
                    }
                }
                TcpState::Established {
                    stream,
                    unacked_tx,
                    pending_tx,
                    fin_from_guest,
                    fin_from_host,
                } => {
                    if s.last_active.elapsed() >= TCP_IDLE_TIMEOUT
                        || flush_pending_tx(stream, pending_tx, *fin_from_guest).is_err()
                    {
                        reset_close = true;
                    }
                    if !reset_close {
                        if let Some((seg_seq, payload, last_sent, retries)) = unacked_tx.front_mut()
                        {
                            if last_sent.elapsed() >= TCP_RTX_INTERVAL {
                                if *retries >= TCP_MAX_RETRIES {
                                    reset_close = true;
                                } else {
                                    *retries += 1;
                                    *last_sent = Instant::now();
                                    to_send.push((
                                        s.remote_ip,
                                        s.remote_port,
                                        s.guest_ip,
                                        s.guest_port,
                                        *seg_seq,
                                        s.guest_seq,
                                        TCP_PSH | TCP_ACK,
                                        payload.clone(),
                                    ));
                                }
                            }
                        }
                    }
                    if !reset_close && !*fin_from_host {
                        loop {
                            let in_flight = s.host_seq.wrapping_sub(s.host_ack);
                            let avail_win = s.rx_window.saturating_sub(in_flight) as usize;
                            if avail_win == 0 {
                                break;
                            }
                            let to_read = buf.len().min(avail_win);
                            match stream.read(&mut buf[..to_read]) {
                                Ok(0) => {
                                    *fin_from_host = true;
                                    let seq = s.host_seq;
                                    s.host_seq = seq.wrapping_add(1);
                                    s.last_active = Instant::now();
                                    to_send.push((
                                        s.remote_ip,
                                        s.remote_port,
                                        s.guest_ip,
                                        s.guest_port,
                                        seq,
                                        s.guest_seq,
                                        TCP_FIN | TCP_ACK,
                                        Vec::new(),
                                    ));
                                    break;
                                }
                                Ok(n) => {
                                    let seq = s.host_seq;
                                    s.host_seq = seq.wrapping_add(n as u32);
                                    s.last_active = Instant::now();
                                    let data = buf[..n].to_vec();
                                    if unacked_tx.len() < 32 {
                                        unacked_tx.push_back((
                                            seq,
                                            data.clone(),
                                            Instant::now(),
                                            0,
                                        ));
                                    }
                                    to_send.push((
                                        s.remote_ip,
                                        s.remote_port,
                                        s.guest_ip,
                                        s.guest_port,
                                        seq,
                                        s.guest_seq,
                                        TCP_PSH | TCP_ACK,
                                        data,
                                    ));
                                }
                                Err(e)
                                    if e.kind() == ErrorKind::WouldBlock
                                        || e.kind() == ErrorKind::Interrupted =>
                                {
                                    break
                                }
                                Err(_) => {
                                    reset_close = true;
                                    break;
                                }
                            }
                        }
                    }
                    if !reset_close
                        && *fin_from_guest
                        && *fin_from_host
                        && pending_tx.is_empty()
                        && unacked_tx.is_empty()
                        && (s.host_ack == s.host_seq || s.last_active.elapsed() > TCP_FIN_LINGER)
                    {
                        closed.push(idx);
                    }
                }
            }

            if let Some(stream) = promoted {
                s.state = TcpState::Established {
                    stream,
                    unacked_tx: VecDeque::new(),
                    pending_tx: VecDeque::new(),
                    fin_from_guest: false,
                    fin_from_host: false,
                };
            } else if reset_close {
                to_send.push((
                    s.remote_ip,
                    s.remote_port,
                    s.guest_ip,
                    s.guest_port,
                    s.host_seq,
                    s.guest_seq,
                    TCP_RST | TCP_ACK,
                    Vec::new(),
                ));
                closed.push(idx);
            }
        }

        for idx in closed.into_iter().rev() {
            self.tcp_sessions.swap_remove(idx);
        }
        for (sip, sport, dip, dport, seq, ack, flags, data) in to_send {
            self.push_tcp_segment((sip, sport), (dip, dport), seq, ack, flags, &data);
        }
    }
}

/// Parses `--net` CLI specification (`none`, `loopback`, `user[,hostfwd=tcp::H-:G]...`).
pub fn parse_net_spec(spec: &str) -> Result<NetMode, String> {
    let mut parts = spec.split(',').filter(|s| !s.is_empty());
    let kind = parts.next().unwrap_or("");
    match kind {
        "none" => Ok(NetMode::None),
        "loopback" => Ok(NetMode::Loopback),
        "user" => {
            let mut hostfwd = Vec::new();
            for opt in parts {
                if let Some(rule) = opt.strip_prefix("hostfwd=") {
                    hostfwd.push(parse_hostfwd(rule)?);
                } else {
                    return Err(format!("unknown --net option '{opt}'"));
                }
            }
            Ok(NetMode::User { hostfwd })
        }
        other => Err(format!(
            "unknown --net backend '{other}' (expected 'user', 'loopback', or 'none')"
        )),
    }
}

fn parse_hostfwd(rule: &str) -> Result<HostFwd, String> {
    let body = rule
        .strip_prefix("tcp:")
        .ok_or_else(|| format!("hostfwd currently supports tcp: only ('{rule}')"))?;
    let (host_part, guest_part) = body
        .split_once('-')
        .ok_or_else(|| format!("invalid hostfwd '{rule}' (expected tcp::HPORT-:GPORT)"))?;
    let hp_str = host_part.rsplit_once(':').map_or(host_part, |(_, p)| p);
    let gp_str = guest_part.rsplit_once(':').map_or(guest_part, |(_, p)| p);
    let host_port = hp_str
        .parse::<u16>()
        .map_err(|_| format!("invalid hostfwd host port '{hp_str}'"))?;
    let guest_port = gp_str
        .parse::<u16>()
        .map_err(|_| format!("invalid hostfwd guest port '{gp_str}'"))?;
    Ok(HostFwd {
        host_port,
        guest_port,
    })
}

fn detect_host_dns() -> Ipv4Addr {
    if let Ok(text) = std::fs::read_to_string("/etc/resolv.conf") {
        for line in text.lines() {
            let line = line.trim();
            if let Some(rest) = line.strip_prefix("nameserver") {
                if let Ok(ip) = rest.trim().parse::<Ipv4Addr>() {
                    if !ip.is_loopback() && !ip.is_unspecified() {
                        return ip;
                    }
                }
            }
        }
    }
    Ipv4Addr::new(8, 8, 8, 8)
}

/// Computes RFC 1071 ones-complement Internet checksum.
pub fn internet_checksum(data: &[u8]) -> u16 {
    let mut sum: u32 = 0;
    let mut i = 0;
    while i + 1 < data.len() {
        sum += u16::from_be_bytes([data[i], data[i + 1]]) as u32;
        i += 2;
    }
    if i < data.len() {
        sum += (data[i] as u32) << 8;
    }
    while (sum >> 16) != 0 {
        sum = (sum & 0xFFFF) + (sum >> 16);
    }
    !(sum as u16)
}

/// Computes IPv4 pseudo-header + transport payload checksum.
pub fn transport_checksum(src_ip: [u8; 4], dst_ip: [u8; 4], proto: u8, payload: &[u8]) -> u16 {
    let mut sum: u32 = 0;
    sum += u16::from_be_bytes([src_ip[0], src_ip[1]]) as u32;
    sum += u16::from_be_bytes([src_ip[2], src_ip[3]]) as u32;
    sum += u16::from_be_bytes([dst_ip[0], dst_ip[1]]) as u32;
    sum += u16::from_be_bytes([dst_ip[2], dst_ip[3]]) as u32;
    sum += proto as u32;
    sum += payload.len() as u32;

    let mut i = 0;
    while i + 1 < payload.len() {
        sum += u16::from_be_bytes([payload[i], payload[i + 1]]) as u32;
        i += 2;
    }
    if i < payload.len() {
        sum += (payload[i] as u32) << 8;
    }
    while (sum >> 16) != 0 {
        sum = (sum & 0xFFFF) + (sum >> 16);
    }
    !(sum as u16)
}
