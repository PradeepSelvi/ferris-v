//! Zero-dependency GDB Remote Serial Protocol (RSP) TCP stub for `ferris-v`.

use std::collections::HashSet;
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::thread;
use std::time::Duration;

use crate::bus::Bus;
use crate::cpu::{Cpu, Hart, Machine, Watchpoint};
use crate::cpu64::{Hart64, Machine64, Watchpoint64};
use crate::csr::addr as csr_addr;
use crate::csr64::{MISA_BIT_D, MISA_BIT_F, SATP64_ASID_SHIFT, SATP64_MODE_SHIFT};
use crate::replay::{TimeTravelEngine, TimeTravelEngine64};

const TARGET_XML_BASE: &str = r#"<?xml version="1.0"?>
<!DOCTYPE target SYSTEM "gdb-target.dtd">
<target version="1.0">
  <architecture>riscv:rv32</architecture>
  <xi:include href="csr.xml"/>
</target>"#;

const TARGET_XML_FPU: &str = r#"<?xml version="1.0"?>
<!DOCTYPE target SYSTEM "gdb-target.dtd">
<target version="1.0">
  <architecture>riscv:rv32</architecture>
  <xi:include href="fpu.xml"/>
  <xi:include href="csr.xml"/>
</target>"#;

fn build_fpu_xml(enable_d: bool) -> String {
    let bits = if enable_d { 64 } else { 32 };
    let mut s = String::from(
        "<?xml version=\"1.0\"?>\n<!DOCTYPE feature SYSTEM \"gdb-target.dtd\">\n<feature name=\"org.gnu.gdb.riscv.fpu\">\n",
    );
    for i in 0..32u32 {
        s.push_str(&format!(
            "  <reg name=\"f{i}\" bitsize=\"{bits}\" regnum=\"{}\"/>\n",
            33 + i
        ));
    }
    s.push_str("</feature>");
    s
}

const CSR_XML: &str = r#"<?xml version="1.0"?>
<!DOCTYPE feature SYSTEM "gdb-target.dtd">
<feature name="org.gnu.gdb.riscv.csr">
  <reg name="fflags" bitsize="32" regnum="66"/>
  <reg name="frm" bitsize="32" regnum="67"/>
  <reg name="fcsr" bitsize="32" regnum="68"/>
  <reg name="sstatus" bitsize="32" regnum="321"/>
  <reg name="sie" bitsize="32" regnum="325"/>
  <reg name="stvec" bitsize="32" regnum="326"/>
  <reg name="scounteren" bitsize="32" regnum="327"/>
  <reg name="sscratch" bitsize="32" regnum="385"/>
  <reg name="sepc" bitsize="32" regnum="386"/>
  <reg name="scause" bitsize="32" regnum="387"/>
  <reg name="stval" bitsize="32" regnum="388"/>
  <reg name="sip" bitsize="32" regnum="389"/>
  <reg name="stimecmp" bitsize="32" regnum="398"/>
  <reg name="stimecmph" bitsize="32" regnum="414"/>
  <reg name="satp" bitsize="32" regnum="449"/>
  <reg name="mstatus" bitsize="32" regnum="833"/>
  <reg name="misa" bitsize="32" regnum="834"/>
  <reg name="medeleg" bitsize="32" regnum="835"/>
  <reg name="mideleg" bitsize="32" regnum="836"/>
  <reg name="mie" bitsize="32" regnum="837"/>
  <reg name="mtvec" bitsize="32" regnum="838"/>
  <reg name="mcounteren" bitsize="32" regnum="839"/>
  <reg name="menvcfg" bitsize="32" regnum="843"/>
  <reg name="menvcfgh" bitsize="32" regnum="859"/>
  <reg name="mscratch" bitsize="32" regnum="897"/>
  <reg name="mepc" bitsize="32" regnum="898"/>
  <reg name="mcause" bitsize="32" regnum="899"/>
  <reg name="mtval" bitsize="32" regnum="900"/>
  <reg name="mip" bitsize="32" regnum="901"/>
  <reg name="pmpcfg0" bitsize="32" regnum="993"/>
  <reg name="pmpaddr0" bitsize="32" regnum="1009"/>
  <reg name="tselect" bitsize="32" regnum="2017"/>
  <reg name="tdata1" bitsize="32" regnum="2018"/>
  <reg name="tdata2" bitsize="32" regnum="2019"/>
  <reg name="cycle" bitsize="32" regnum="3137"/>
  <reg name="time" bitsize="32" regnum="3138"/>
  <reg name="instret" bitsize="32" regnum="3139"/>
</feature>"#;

const CSR_REG_OFFSET: u32 = 65;

/// Listens on `addr` (e.g., `"127.0.0.1:1234"`), accepts one GDB client, and drives `cpu`.
pub fn serve(cpu: &mut Cpu, addr: &str) -> io::Result<()> {
    serve_harts_listen(
        std::slice::from_mut(&mut cpu.hart),
        &mut cpu.bus,
        addr,
        false,
    )
}

/// Listens on `addr`, accepts one GDB client, and drives `cpu` with reverse debugging (`bs`/`bc`).
pub fn serve_time_travel(cpu: &mut Cpu, addr: &str) -> io::Result<()> {
    serve_harts_listen(
        std::slice::from_mut(&mut cpu.hart),
        &mut cpu.bus,
        addr,
        true,
    )
}

/// Listens on `addr`, accepts one GDB client, and drives an SMP `Machine` (`1..=8` harts).
pub fn serve_machine(machine: &mut Machine, addr: &str) -> io::Result<()> {
    serve_harts_listen(&mut machine.harts, &mut machine.bus, addr, false)
}

/// Listens on `addr` and drives an SMP `Machine` with reverse debugging (`bs`/`bc`).
pub fn serve_machine_time_travel(machine: &mut Machine, addr: &str) -> io::Result<()> {
    serve_harts_listen(&mut machine.harts, &mut machine.bus, addr, true)
}

fn serve_harts_listen(
    harts: &mut [Hart],
    bus: &mut Bus,
    addr: &str,
    time_travel: bool,
) -> io::Result<()> {
    let listener = TcpListener::bind(addr)?;
    eprintln!("GDB RSP listening on {addr}...");
    let (stream, peer) = listener.accept()?;
    eprintln!("GDB client connected from {peer}");
    serve_harts_stream_opts(harts, bus, stream, time_travel)
}

/// Drives a single-hart `Cpu` over an established RSP `TcpStream` (exposed for integration testing).
pub fn serve_stream(cpu: &mut Cpu, stream: TcpStream) -> io::Result<()> {
    serve_harts_stream_opts(
        std::slice::from_mut(&mut cpu.hart),
        &mut cpu.bus,
        stream,
        false,
    )
}

/// Drives a single-hart `Cpu` over an RSP `TcpStream` with CoW time-travel (`bs`/`bc`).
pub fn serve_stream_time_travel(cpu: &mut Cpu, stream: TcpStream) -> io::Result<()> {
    serve_harts_stream_opts(
        std::slice::from_mut(&mut cpu.hart),
        &mut cpu.bus,
        stream,
        true,
    )
}

/// Drives an SMP `Machine` over an established RSP `TcpStream` (exposed for integration testing).
pub fn serve_machine_stream(machine: &mut Machine, stream: TcpStream) -> io::Result<()> {
    serve_harts_stream_opts(&mut machine.harts, &mut machine.bus, stream, false)
}

/// Drives an SMP `Machine` over an RSP `TcpStream` with CoW time-travel (`bs`/`bc`).
pub fn serve_machine_stream_time_travel(
    machine: &mut Machine,
    stream: TcpStream,
) -> io::Result<()> {
    serve_harts_stream_opts(&mut machine.harts, &mut machine.bus, stream, true)
}

const MAX_GDB_PACKET: usize = 65536;
const MAX_GDB_MEM_OP: usize = 16384;

fn parse_gdb_tid(s: &str) -> Option<isize> {
    if let Some(neg) = s.strip_prefix('-') {
        let v = isize::from_str_radix(neg, 16).ok()?;
        Some(-v)
    } else {
        isize::from_str_radix(s, 16).ok()
    }
}

fn parse_vcont_tid(packet: &str, harts_len: usize) -> Option<usize> {
    let body = packet.strip_prefix("vCont;")?;
    for act in body.split(';') {
        if let Some((_, tid_hex)) = act.split_once(':') {
            if let Some(tid) = parse_gdb_tid(tid_hex) {
                if tid >= 1 && (tid as usize) <= harts_len {
                    return Some((tid - 1) as usize);
                }
            }
        }
    }
    None
}

fn serve_harts_stream_opts(
    harts: &mut [Hart],
    bus: &mut Bus,
    mut stream: TcpStream,
    time_travel: bool,
) -> io::Result<()> {
    stream.set_nodelay(true)?;
    let mut breakpoints: HashSet<(u32, Option<u16>)> = HashSet::new();
    let mut g_hart: usize = 0;
    let mut c_hart: Option<usize> = None;
    let mut tt = if time_travel {
        Some(TimeTravelEngine::new(harts, bus, 2048, 256))
    } else {
        None
    };

    while let Some(raw_packet) = read_packet(&mut stream)? {
        if raw_packet.first() == Some(&b'X') {
            let reply = handle_binary_write(&harts[g_hart], bus, &raw_packet[1..]);
            send_packet(&mut stream, reply)?;
            continue;
        }

        let packet = String::from_utf8_lossy(&raw_packet);
        if packet == "?" {
            let reply = if harts.len() > 1 {
                format!("T05thread:{:x};", g_hart + 1)
            } else {
                "S05".to_string()
            };
            send_packet(&mut stream, &reply)?;
        } else if packet == "g" {
            let hart = &harts[g_hart];
            let mut out = String::with_capacity(33 * 8);
            for &reg in &hart.regs {
                push_le_u32(&mut out, reg);
            }
            push_le_u32(&mut out, hart.pc);
            send_packet(&mut stream, &out)?;
        } else if let Some(hex) = packet.strip_prefix('G') {
            if hex.len() < 33 * 8 {
                send_packet(&mut stream, "E01")?;
            } else {
                let mut ok = true;
                let mut vals = [0u32; 33];
                for (i, slot) in vals.iter_mut().enumerate() {
                    if let Some(v) = parse_le_u32(&hex[i * 8..(i + 1) * 8]) {
                        *slot = v;
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    let hart = &mut harts[g_hart];
                    for (i, &val) in vals.iter().take(32).enumerate() {
                        hart.set_reg(i as u32, val);
                    }
                    hart.pc = vals[32];
                    send_packet(&mut stream, "OK")?;
                } else {
                    send_packet(&mut stream, "E01")?;
                }
            }
        } else if let Some(reg_hex) = packet.strip_prefix('p') {
            let hart = &harts[g_hart];
            match u32::from_str_radix(reg_hex, 16) {
                Ok(idx) if idx < 32 => {
                    let mut out = String::with_capacity(8);
                    push_le_u32(&mut out, hart.regs[idx as usize]);
                    send_packet(&mut stream, &out)?;
                }
                Ok(32) => {
                    let mut out = String::with_capacity(8);
                    push_le_u32(&mut out, hart.pc);
                    send_packet(&mut stream, &out)?;
                }
                Ok(idx @ 33..=64) => {
                    let fval = hart.fprs[(idx - 33) as usize];
                    let out = if hart.enable_d {
                        encode_hex(&fval.to_le_bytes())
                    } else {
                        encode_hex(&(fval as u32).to_le_bytes())
                    };
                    send_packet(&mut stream, &out)?;
                }
                Ok(idx) if idx >= CSR_REG_OFFSET => {
                    let csr_id = idx - CSR_REG_OFFSET;
                    if let Some(val) = hart.csr.read(csr_id, bus.clint.mtime, hart.instret) {
                        let mut out = String::with_capacity(8);
                        push_le_u32(&mut out, val);
                        send_packet(&mut stream, &out)?;
                    } else {
                        send_packet(&mut stream, "E00")?;
                    }
                }
                _ => send_packet(&mut stream, "E00")?,
            }
        } else if let Some(rest) = packet.strip_prefix('P') {
            if let Some((reg_hex, val_hex)) = rest.split_once('=') {
                let hart = &mut harts[g_hart];
                match (u32::from_str_radix(reg_hex, 16), parse_le_u32(val_hex)) {
                    (Ok(idx), Some(val)) if idx < 32 => {
                        hart.set_reg(idx, val);
                        send_packet(&mut stream, "OK")?;
                    }
                    (Ok(32), Some(val)) => {
                        hart.pc = val;
                        send_packet(&mut stream, "OK")?;
                    }
                    _ if matches!(u32::from_str_radix(reg_hex, 16), Ok(33..=64)) => {
                        let idx = u32::from_str_radix(reg_hex, 16).unwrap();
                        if hart.enable_d {
                            if let Some(bytes) = decode_hex(val_hex) {
                                if bytes.len() == 8 {
                                    hart.fprs[(idx - 33) as usize] =
                                        u64::from_le_bytes(bytes.try_into().unwrap());
                                    send_packet(&mut stream, "OK")?;
                                } else {
                                    send_packet(&mut stream, "E01")?;
                                }
                            } else {
                                send_packet(&mut stream, "E01")?;
                            }
                        } else if let Some(val) = parse_le_u32(val_hex) {
                            hart.fprs[(idx - 33) as usize] = 0xFFFF_FFFF_0000_0000 | (val as u64);
                            send_packet(&mut stream, "OK")?;
                        } else {
                            send_packet(&mut stream, "E01")?;
                        }
                    }
                    (Ok(idx), Some(val)) if idx >= CSR_REG_OFFSET => {
                        let csr_id = idx - CSR_REG_OFFSET;
                        if hart.csr.write(csr_id, val).is_ok() {
                            if csr_id == csr_addr::SATP {
                                hart.mmu.flush_all();
                            }
                            send_packet(&mut stream, "OK")?;
                        } else {
                            send_packet(&mut stream, "E00")?;
                        }
                    }
                    _ => send_packet(&mut stream, "E00")?,
                }
            } else {
                send_packet(&mut stream, "E00")?;
            }
        } else if let Some(rest) = packet.strip_prefix('m') {
            if let Some((addr_hex, len_hex)) = rest.split_once(',') {
                if let (Ok(addr), Ok(len)) = (
                    u32::from_str_radix(addr_hex, 16),
                    usize::from_str_radix(len_hex, 16),
                ) {
                    if len > MAX_GDB_MEM_OP {
                        send_packet(&mut stream, "E01")?;
                        continue;
                    }
                    let hart = &harts[g_hart];
                    let mut out = String::with_capacity(len * 2);
                    let mut fault = false;
                    for i in 0..len {
                        let va = addr.wrapping_add(i as u32);
                        let Some(pa) =
                            hart.mmu
                                .peek_translate(va, hart.priv_mode, hart.csr.satp, &bus.ram)
                        else {
                            fault = true;
                            break;
                        };
                        match bus.read8(pa) {
                            Ok(b) => {
                                out.push_str(&format!("{b:02x}"));
                            }
                            Err(_) => {
                                fault = true;
                                break;
                            }
                        }
                    }
                    if fault {
                        send_packet(&mut stream, "E01")?;
                    } else {
                        send_packet(&mut stream, &out)?;
                    }
                } else {
                    send_packet(&mut stream, "E01")?;
                }
            } else {
                send_packet(&mut stream, "E01")?;
            }
        } else if let Some(rest) = packet.strip_prefix('M') {
            if let Some((header, data_hex)) = rest.split_once(':') {
                if let Some((addr_hex, len_hex)) = header.split_once(',') {
                    if let (Ok(addr), Ok(len)) = (
                        u32::from_str_radix(addr_hex, 16),
                        usize::from_str_radix(len_hex, 16),
                    ) {
                        if data_hex.len() < len * 2 {
                            send_packet(&mut stream, "E01")?;
                        } else {
                            let hart = &harts[g_hart];
                            let mut ok = true;
                            for i in 0..len {
                                let byte_str = &data_hex[i * 2..i * 2 + 2];
                                let va = addr.wrapping_add(i as u32);
                                let Some(pa) = hart.mmu.peek_translate(
                                    va,
                                    hart.priv_mode,
                                    hart.csr.satp,
                                    &bus.ram,
                                ) else {
                                    ok = false;
                                    break;
                                };
                                match u8::from_str_radix(byte_str, 16) {
                                    Ok(b) => {
                                        if bus.write8(pa, b).is_err() {
                                            ok = false;
                                            break;
                                        }
                                    }
                                    Err(_) => {
                                        ok = false;
                                        break;
                                    }
                                }
                            }
                            if ok {
                                send_packet(&mut stream, "OK")?;
                            } else {
                                send_packet(&mut stream, "E01")?;
                            }
                        }
                    } else {
                        send_packet(&mut stream, "E01")?;
                    }
                } else {
                    send_packet(&mut stream, "E01")?;
                }
            } else {
                send_packet(&mut stream, "E01")?;
            }
        } else if let Some(rest) = packet
            .strip_prefix("Z0,")
            .or_else(|| packet.strip_prefix("Z1,"))
        {
            if let Some((addr_hex, _)) = rest.split_once(',') {
                if let Ok(addr) = u32::from_str_radix(addr_hex, 16) {
                    let hart = &harts[g_hart];
                    let asid_scope = if hart.priv_mode == 0 && (hart.csr.satp >> 31) != 0 {
                        Some(((hart.csr.satp >> 22) & 0x1FF) as u16)
                    } else {
                        None
                    };
                    breakpoints.insert((addr, asid_scope));
                    send_packet(&mut stream, "OK")?;
                } else {
                    send_packet(&mut stream, "E01")?;
                }
            } else {
                send_packet(&mut stream, "E01")?;
            }
        } else if let Some(rest) = packet
            .strip_prefix("z0,")
            .or_else(|| packet.strip_prefix("z1,"))
        {
            if let Some((addr_hex, _)) = rest.split_once(',') {
                if let Ok(addr) = u32::from_str_radix(addr_hex, 16) {
                    breakpoints.retain(|&(bp_addr, _)| bp_addr != addr);
                    send_packet(&mut stream, "OK")?;
                } else {
                    send_packet(&mut stream, "E01")?;
                }
            } else {
                send_packet(&mut stream, "E01")?;
            }
        } else if let Some(reply) = handle_watchpoint(harts, &packet) {
            send_packet(&mut stream, reply)?;
        } else if packet == "vCont?" {
            send_packet(&mut stream, "vCont;c;C;s;S")?;
        } else if packet.starts_with("vCont;s") || packet.starts_with("vCont;S") {
            let target = parse_vcont_tid(&packet, harts.len())
                .or(c_hart)
                .unwrap_or(g_hart);
            g_hart = target;
            if let Some(ref mut engine) = tt {
                engine.sync_mode_for_forward(harts, bus);
            }
            let reply = step_once_harts(harts, bus, target);
            if let Some(ref mut engine) = tt {
                engine.maybe_checkpoint(harts, bus);
                engine.sync_mode_for_forward(harts, bus);
            }
            send_packet(&mut stream, &reply)?;
        } else if packet.starts_with("vCont;c") || packet.starts_with("vCont;C") {
            let target = parse_vcont_tid(&packet, harts.len()).or(c_hart);
            let reply = continue_harts(
                harts,
                bus,
                &mut stream,
                &breakpoints,
                &mut g_hart,
                target,
                tt.as_mut(),
            )?;
            send_packet(&mut stream, &reply)?;
        } else if packet == "bs" {
            if let Some(ref mut engine) = tt {
                let target = c_hart.unwrap_or(g_hart);
                g_hart = target;
                let cur_ins = harts[0].instret;
                let oldest = engine.oldest_instret();
                if cur_ins > oldest {
                    let _ = engine.seek_exact(cur_ins - 1, harts, bus);
                }
                let reply = if harts.len() > 1 {
                    format!("T05thread:{:x};", g_hart + 1)
                } else {
                    "S05".to_string()
                };
                send_packet(&mut stream, &reply)?;
            } else {
                send_packet(&mut stream, "")?;
            }
        } else if packet == "bc" {
            if let Some(ref mut engine) = tt {
                let target = c_hart;
                let reply =
                    reverse_continue_harts(harts, bus, &breakpoints, &mut g_hart, target, engine);
                send_packet(&mut stream, &reply)?;
            } else {
                send_packet(&mut stream, "")?;
            }
        } else if let Some(addr_hex) = packet.strip_prefix('s') {
            let target = c_hart.unwrap_or(g_hart);
            g_hart = target;
            if !addr_hex.is_empty() {
                if let Ok(addr) = u32::from_str_radix(addr_hex, 16) {
                    harts[target].pc = addr;
                }
            }
            if let Some(ref mut engine) = tt {
                engine.sync_mode_for_forward(harts, bus);
            }
            let reply = step_once_harts(harts, bus, target);
            if let Some(ref mut engine) = tt {
                engine.maybe_checkpoint(harts, bus);
                engine.sync_mode_for_forward(harts, bus);
            }
            send_packet(&mut stream, &reply)?;
        } else if let Some(addr_hex) = packet.strip_prefix('c') {
            let target = c_hart;
            if !addr_hex.is_empty() {
                if let Ok(addr) = u32::from_str_radix(addr_hex, 16) {
                    let h = target.unwrap_or(g_hart);
                    harts[h].pc = addr;
                }
            }
            let reply = continue_harts(
                harts,
                bus,
                &mut stream,
                &breakpoints,
                &mut g_hart,
                target,
                tt.as_mut(),
            )?;
            send_packet(&mut stream, &reply)?;
        } else if packet.starts_with("qSupported") {
            let reply = if tt.is_some() {
                "PacketSize=4096;swbreak+;hwbreak+;qXfer:features:read+;vContSupported+;ReverseStep+;ReverseContinue+"
            } else {
                "PacketSize=4096;swbreak+;hwbreak+;qXfer:features:read+;vContSupported+"
            };
            send_packet(&mut stream, reply)?;
        } else if let Some(rest) = packet.strip_prefix("qXfer:features:read:target.xml:") {
            let hart = &harts[g_hart];
            let xml = if hart.enable_f || hart.enable_d {
                TARGET_XML_FPU
            } else {
                TARGET_XML_BASE
            };
            let reply = serve_xfer(xml, rest);
            send_packet(&mut stream, &reply)?;
        } else if let Some(rest) = packet.strip_prefix("qXfer:features:read:fpu.xml:") {
            let fpu_xml = build_fpu_xml(harts[g_hart].enable_d);
            let reply = serve_xfer(&fpu_xml, rest);
            send_packet(&mut stream, &reply)?;
        } else if let Some(rest) = packet.strip_prefix("qXfer:features:read:csr.xml:") {
            let reply = serve_xfer(CSR_XML, rest);
            send_packet(&mut stream, &reply)?;
        } else if let Some(cmd_hex) = packet.strip_prefix("qRcmd,") {
            let reply = handle_rcmd(&harts[g_hart], bus, cmd_hex);
            send_packet(&mut stream, &reply)?;
        } else if packet == "qAttached" {
            send_packet(&mut stream, "1")?;
        } else if packet == "qC" {
            send_packet(&mut stream, &format!("QC{:x}", g_hart + 1))?;
        } else if packet == "qfThreadInfo" {
            let mut out = String::from("m");
            for h in 0..harts.len() {
                if h > 0 {
                    out.push(',');
                }
                out.push_str(&format!("{:x}", h + 1));
            }
            send_packet(&mut stream, &out)?;
        } else if packet == "qsThreadInfo" {
            send_packet(&mut stream, "l")?;
        } else if let Some(tid_hex) = packet.strip_prefix("Hg") {
            match parse_gdb_tid(tid_hex) {
                Some(0) | Some(-1) => {
                    g_hart = 0;
                    send_packet(&mut stream, "OK")?;
                }
                Some(t) if t >= 1 && (t as usize) <= harts.len() => {
                    g_hart = (t - 1) as usize;
                    send_packet(&mut stream, "OK")?;
                }
                _ => send_packet(&mut stream, "E01")?,
            }
        } else if let Some(tid_hex) = packet.strip_prefix("Hc") {
            match parse_gdb_tid(tid_hex) {
                Some(0) | Some(-1) => {
                    c_hart = None;
                    send_packet(&mut stream, "OK")?;
                }
                Some(t) if t >= 1 && (t as usize) <= harts.len() => {
                    c_hart = Some((t - 1) as usize);
                    send_packet(&mut stream, "OK")?;
                }
                _ => send_packet(&mut stream, "E01")?,
            }
        } else if packet == "D" {
            send_packet(&mut stream, "OK")?;
            break;
        } else if packet == "k" {
            for hart in harts.iter_mut() {
                hart.halted = true;
            }
            break;
        } else {
            send_packet(&mut stream, "")?;
        }
    }

    Ok(())
}

fn handle_rcmd(hart: &Hart, bus: &Bus, cmd_hex: &str) -> String {
    let Some(bytes) = decode_hex(cmd_hex) else {
        return "E01".to_string();
    };
    let cmd = String::from_utf8_lossy(&bytes);
    let trimmed = cmd.trim();
    let msg = match trimmed {
        "help" | "" => "monitor commands: stats | regs | csr | pmp | mmu\n".to_string(),
        "stats" => format!(
            "pc={:#010x} priv={} instret={} mtime={} mtimecmp={:#018x}\n",
            hart.pc, hart.priv_mode, hart.instret, bus.clint.mtime, bus.clint.mtimecmps[hart.hart_id]
        ),
        "regs" => {
            let mut s = format!("hart={} pc={:#010x} priv={}\n", hart.hart_id, hart.pc, hart.priv_mode);
            for row in 0..8 {
                let b = row * 4;
                s.push_str(&format!(
                    "x{:02}={:#010x} x{:02}={:#010x} x{:02}={:#010x} x{:02}={:#010x}\n",
                    b,
                    hart.regs[b],
                    b + 1,
                    hart.regs[b + 1],
                    b + 2,
                    hart.regs[b + 2],
                    b + 3,
                    hart.regs[b + 3]
                ));
            }
            s
        }
        "csr" => format!(
            "mstatus={:#010x} misa={:#010x} mie={:#010x} mip={:#010x}\nmtvec={:#010x} stvec={:#010x} satp={:#010x} stimecmp={:#018x}\n",
            hart.csr.mstatus,
            hart.csr.misa,
            hart.csr.mie,
            hart.csr.mip,
            hart.csr.mtvec,
            hart.csr.stvec,
            hart.csr.satp,
            hart.csr.stimecmp
        ),
        "pmp" => {
            let mut s = format!("pmp active={} strict={}\n", hart.csr.pmp.is_active(), hart.csr.pmp.strict_unconfigured);
            for i in 0..16 {
                let c = hart.csr.pmp.cfg[i];
                if (c & 0x18) != 0 {
                    s.push_str(&format!(
                        "  pmp[{i:02}] cfg={c:#04x} addr={:#010x}\n",
                        hart.csr.pmp.addr[i]
                    ));
                }
            }
            s
        }
        "mmu" => {
            let mode = if (hart.csr.satp >> 31) != 0 { "Sv32" } else { "Bare" };
            let asid = (hart.csr.satp >> 22) & 0x1FF;
            let ppn = hart.csr.satp & 0x3F_FFFF;
            format!("mode={mode} asid={asid} root_ppn={ppn:#08x}\n")
        }
        other => format!("unknown monitor command '{other}' (try 'help')\n"),
    };
    encode_hex(msg.as_bytes())
}

fn decode_hex(hex: &str) -> Option<Vec<u8>> {
    if (hex.len() & 1) != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(hex.len() / 2);
    for i in (0..hex.len()).step_by(2) {
        out.push(u8::from_str_radix(&hex[i..i + 2], 16).ok()?);
    }
    Some(out)
}

fn encode_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

fn step_once_harts(harts: &mut [Hart], bus: &mut Bus, target: usize) -> String {
    let smp = harts.len() > 1;
    let hart = &mut harts[target];
    hart.hit_watchpoint = None;
    hart.step_with(bus, true);
    if hart.csr.mcause == 3 && hart.csr.mtvec == 0 && hart.pc == 0 {
        hart.pc = hart.csr.mepc;
        hart.csr.mcause = 0;
    }
    if hart.halted || bus.tohost_value.is_some() {
        "W00".to_string()
    } else if let Some((kind, addr)) = hart.hit_watchpoint.take() {
        format_watch_reply(kind, addr, if smp { Some(target + 1) } else { None })
    } else if smp {
        format!("T05thread:{:x};", target + 1)
    } else {
        "S05".to_string()
    }
}

fn format_watch_reply(kind: u8, addr: u32, tid: Option<usize>) -> String {
    let tag = match kind {
        2 => "watch",
        3 => "rwatch",
        _ => "awatch",
    };
    match tid {
        Some(t) => format!("T05{tag}:{addr:x};thread:{t:x};"),
        None => format!("T05{tag}:{addr:x};"),
    }
}

fn handle_watchpoint(harts: &mut [Hart], packet: &str) -> Option<&'static str> {
    let (insert, kind, rest) = if let Some(r) = packet.strip_prefix("Z2,") {
        (true, 0x1u8, r)
    } else if let Some(r) = packet.strip_prefix("Z3,") {
        (true, 0x2u8, r)
    } else if let Some(r) = packet.strip_prefix("Z4,") {
        (true, 0x3u8, r)
    } else if let Some(r) = packet.strip_prefix("z2,") {
        (false, 0x1u8, r)
    } else if let Some(r) = packet.strip_prefix("z3,") {
        (false, 0x2u8, r)
    } else {
        let r = packet.strip_prefix("z4,")?;
        (false, 0x3u8, r)
    };

    let (addr_hex, len_hex) = rest.split_once(',')?;
    let Ok(addr) = u32::from_str_radix(addr_hex, 16) else {
        return Some("E01");
    };
    let Ok(len) = u32::from_str_radix(len_hex, 16) else {
        return Some("E01");
    };
    for hart in harts.iter_mut() {
        if insert {
            let wp = Watchpoint {
                addr,
                len: len.max(1),
                kind,
            };
            if !hart.watchpoints.contains(&wp) {
                hart.watchpoints.push(wp);
            }
        } else {
            hart.watchpoints
                .retain(|wp| !(wp.addr == addr && wp.len == len.max(1) && wp.kind == kind));
        }
    }
    Some("OK")
}

fn handle_binary_write(hart: &Hart, bus: &mut Bus, rest: &[u8]) -> &'static str {
    let Some(colon_pos) = rest.iter().position(|&b| b == b':') else {
        return "E01";
    };
    let Ok(header) = std::str::from_utf8(&rest[..colon_pos]) else {
        return "E01";
    };
    let Some((addr_hex, len_hex)) = header.split_once(',') else {
        return "E01";
    };
    let (Ok(addr), Ok(len)) = (
        u32::from_str_radix(addr_hex, 16),
        usize::from_str_radix(len_hex, 16),
    ) else {
        return "E01";
    };
    if len > MAX_GDB_MEM_OP {
        return "E01";
    }

    // Decode RSP binary escape sequences (`0x7d` followed by `byte ^ 0x20`).
    let raw = &rest[colon_pos + 1..];
    let mut data = Vec::with_capacity(len);
    let mut i = 0;
    while i < raw.len() {
        if raw[i] == 0x7D {
            i += 1;
            if i >= raw.len() {
                return "E01";
            }
            data.push(raw[i] ^ 0x20);
        } else {
            data.push(raw[i]);
        }
        i += 1;
    }
    if data.len() != len {
        return "E01";
    }

    for (off, &b) in data.iter().enumerate() {
        let va = addr.wrapping_add(off as u32);
        let Some(pa) = hart
            .mmu
            .peek_translate(va, hart.priv_mode, hart.csr.satp, &bus.ram)
        else {
            return "E01";
        };
        if bus.write8(pa, b).is_err() {
            return "E01";
        }
    }
    "OK"
}

fn serve_xfer(content: &str, rest: &str) -> String {
    let Some((off_hex, len_hex)) = rest.split_once(',') else {
        return "E01".to_string();
    };
    let (Ok(off), Ok(len)) = (
        usize::from_str_radix(off_hex, 16),
        usize::from_str_radix(len_hex, 16),
    ) else {
        return "E01".to_string();
    };
    let bytes = content.as_bytes();
    if off >= bytes.len() {
        return "l".to_string();
    }
    let end = (off + len).min(bytes.len());
    let prefix = if end == bytes.len() { 'l' } else { 'm' };
    let chunk = std::str::from_utf8(&bytes[off..end]).unwrap_or("");
    format!("{prefix}{chunk}")
}

fn breakpoint_matches(breakpoints: &HashSet<(u32, Option<u16>)>, hart: &Hart) -> bool {
    if breakpoints.is_empty() {
        return false;
    }
    if breakpoints.contains(&(hart.pc, None)) {
        return true;
    }
    if hart.priv_mode == 0 && (hart.csr.satp >> 31) != 0 {
        let asid = ((hart.csr.satp >> 22) & 0x1FF) as u16;
        return breakpoints.contains(&(hart.pc, Some(asid)));
    }
    false
}

enum ReverseHitKind {
    Breakpoint,
    Ebreak,
    Watchpoint(u8, u64),
}

fn reverse_continue_harts(
    harts: &mut [Hart],
    bus: &mut Bus,
    breakpoints: &HashSet<(u32, Option<u16>)>,
    g_hart: &mut usize,
    c_hart: Option<usize>,
    engine: &mut TimeTravelEngine,
) -> String {
    let smp = harts.len() > 1;
    let cur_ins = harts[0].instret;
    let oldest = engine.oldest_instret();
    if cur_ins <= oldest {
        return if smp {
            format!("T05thread:{:x};", *g_hart + 1)
        } else {
            "S05".to_string()
        };
    }

    let ckpts = engine.checkpoint_instrets();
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
        if engine.rewind_to_checkpoint(seg_start, harts, bus).is_none() {
            continue;
        }

        let mut last_hit: Option<(u64, usize, ReverseHitKind)> = None;
        let max_guard = seg_end
            .saturating_sub(seg_start)
            .saturating_mul(4)
            .saturating_add(1024);
        let mut guard = 0u64;
        while harts[0].instret < seg_end && guard < max_guard {
            guard += 1;
            if c_hart.is_some_and(|h| h != 0)
                || harts[0].halted
                || harts[0].wfi
                || (harts[0].csr.mcountinhibit & 0x4) != 0
            {
                break;
            }
            for hart in harts.iter_mut() {
                hart.hit_watchpoint = None;
            }
            let (start, end) = match c_hart {
                Some(h) => (h, h + 1),
                None => (0, harts.len()),
            };
            let mut step_hits: Vec<(usize, ReverseHitKind)> = Vec::new();
            for (h, hart) in harts.iter_mut().enumerate().take(end).skip(start) {
                if hart.halted {
                    continue;
                }
                hart.step_with(bus, false);
                if hart.csr.mcause == 3 && hart.csr.mtvec == 0 && hart.pc == 0 {
                    hart.pc = hart.csr.mepc;
                    hart.csr.mcause = 0;
                    step_hits.push((h, ReverseHitKind::Ebreak));
                } else if let Some((kind, addr)) = hart.hit_watchpoint.take() {
                    step_hits.push((h, ReverseHitKind::Watchpoint(kind, addr as u64)));
                } else if breakpoint_matches(breakpoints, hart) {
                    step_hits.push((h, ReverseHitKind::Breakpoint));
                }
            }
            let cur_h0_ins = harts[0].instret;
            if cur_h0_ins < cur_ins {
                if let Some((h, kind)) = step_hits.into_iter().next() {
                    last_hit = Some((cur_h0_ins, h, kind));
                }
            }
            bus.clint.tick(1);
        }

        if let Some((hit_ins, hit_h, hit_kind)) = last_hit {
            let _ = engine.seek_exact(hit_ins, harts, bus);
            if matches!(hit_kind, ReverseHitKind::Ebreak)
                && harts[hit_h].csr.mcause == 3
                && harts[hit_h].csr.mtvec == 0
                && harts[hit_h].pc == 0
            {
                harts[hit_h].pc = harts[hit_h].csr.mepc;
                harts[hit_h].csr.mcause = 0;
            }
            *g_hart = hit_h;
            return match hit_kind {
                ReverseHitKind::Watchpoint(kind, addr) => {
                    format_watch_reply(kind, addr as u32, if smp { Some(hit_h + 1) } else { None })
                }
                ReverseHitKind::Ebreak | ReverseHitKind::Breakpoint => {
                    if smp {
                        format!("T05thread:{:x};", hit_h + 1)
                    } else {
                        "S05".to_string()
                    }
                }
            };
        }
    }

    let _ = engine.rewind_to_checkpoint(oldest, harts, bus);
    engine.sync_mode_for_forward(harts, bus);
    if smp {
        format!("T05thread:{:x};", *g_hart + 1)
    } else {
        "S05".to_string()
    }
}

fn continue_harts(
    harts: &mut [Hart],
    bus: &mut Bus,
    stream: &mut TcpStream,
    breakpoints: &HashSet<(u32, Option<u16>)>,
    g_hart: &mut usize,
    c_hart: Option<usize>,
    mut tt: Option<&mut TimeTravelEngine>,
) -> io::Result<String> {
    stream.set_nonblocking(true)?;
    let smp = harts.len() > 1;
    for hart in harts.iter_mut() {
        hart.hit_watchpoint = None;
    }
    let mut hit_hart: usize = c_hart.unwrap_or(*g_hart);
    let mut hit_ebreak = false;
    let mut hit_bp = false;
    let mut watch_hit: Option<(u8, u32)> = None;
    let mut exited = false;

    let result = loop {
        let all_wfi = match c_hart {
            Some(h) => harts[h].wfi || harts[h].halted,
            None => harts.iter().all(|h| h.wfi || h.halted),
        };
        if all_wfi {
            thread::sleep(Duration::from_millis(1));
            bus.clint.tick(1000);
            if let Some(ref mut engine) = tt {
                engine.sync_mode_for_forward(harts, bus);
            }
            let (start, end) = match c_hart {
                Some(h) => (h, h + 1),
                None => (0, harts.len()),
            };
            for (h, hart) in harts.iter_mut().enumerate().take(end).skip(start) {
                if hart.halted {
                    continue;
                }
                hart.step_with(bus, false);
                if let Some(wp) = hart.hit_watchpoint.take() {
                    hit_hart = h;
                    watch_hit = Some(wp);
                    break;
                }
                if hart.halted || bus.tohost_value.is_some() {
                    hit_hart = h;
                    exited = true;
                    break;
                }
                if breakpoint_matches(breakpoints, hart) {
                    hit_hart = h;
                    hit_bp = true;
                    break;
                }
            }
        } else {
            'outer: for _ in 0..1024 {
                if let Some(ref mut engine) = tt {
                    engine.sync_mode_for_forward(harts, bus);
                }
                let (start, end) = match c_hart {
                    Some(h) => (h, h + 1),
                    None => (0, harts.len()),
                };
                for (h, hart) in harts.iter_mut().enumerate().take(end).skip(start) {
                    if hart.halted {
                        continue;
                    }
                    hart.step_with(bus, false);
                    if hart.csr.mcause == 3 && hart.csr.mtvec == 0 && hart.pc == 0 {
                        hart.pc = hart.csr.mepc;
                        hart.csr.mcause = 0;
                        hit_hart = h;
                        hit_ebreak = true;
                        break 'outer;
                    }
                    if let Some(wp) = hart.hit_watchpoint.take() {
                        hit_hart = h;
                        watch_hit = Some(wp);
                        break 'outer;
                    }
                    if hart.halted || bus.tohost_value.is_some() {
                        hit_hart = h;
                        exited = true;
                        break 'outer;
                    }
                    if breakpoint_matches(breakpoints, hart) {
                        hit_hart = h;
                        hit_bp = true;
                        break 'outer;
                    }
                }
                bus.clint.tick(1);
                if let Some(ref mut engine) = tt {
                    engine.maybe_checkpoint(harts, bus);
                }
                if harts.iter().all(|h| h.wfi || h.halted) {
                    break;
                }
            }
        }

        if exited || bus.tohost_value.is_some() || harts.iter().all(|h| h.halted) {
            break "W00".to_string();
        }
        if let Some((kind, addr)) = watch_hit.take() {
            *g_hart = hit_hart;
            break format_watch_reply(kind, addr, if smp { Some(hit_hart + 1) } else { None });
        }
        if hit_ebreak || hit_bp {
            *g_hart = hit_hart;
            break if smp {
                format!("T05thread:{:x};", hit_hart + 1)
            } else {
                "S05".to_string()
            };
        }

        let mut b = [0u8; 1];
        match stream.read(&mut b) {
            Ok(1) if b[0] == 0x03 => {
                break if smp {
                    format!("T02thread:{:x};", *g_hart + 1)
                } else {
                    "S02".to_string()
                };
            }
            Ok(0) => break "W00".to_string(),
            Ok(_) => {}
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {}
            Err(e) => {
                let _ = stream.set_nonblocking(false);
                return Err(e);
            }
        }
    };
    stream.set_nonblocking(false)?;
    if let Some(ref mut engine) = tt {
        engine.maybe_checkpoint(harts, bus);
        engine.sync_mode_for_forward(harts, bus);
    }
    Ok(result)
}

fn push_le_u32(out: &mut String, val: u32) {
    for b in val.to_le_bytes() {
        out.push_str(&format!("{b:02x}"));
    }
}

fn parse_le_u32(hex: &str) -> Option<u32> {
    if hex.len() != 8 {
        return None;
    }
    let mut bytes = [0u8; 4];
    for (i, slot) in bytes.iter_mut().enumerate() {
        *slot = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).ok()?;
    }
    Some(u32::from_le_bytes(bytes))
}

fn read_packet(stream: &mut TcpStream) -> io::Result<Option<Vec<u8>>> {
    let mut byte = [0u8; 1];
    loop {
        loop {
            match stream.read(&mut byte) {
                Ok(0) => return Ok(None),
                Ok(_) => {
                    if byte[0] == b'$' {
                        break;
                    }
                    if byte[0] == 0x03 {
                        return Ok(Some(b"?".to_vec()));
                    }
                }
                Err(e) => return Err(e),
            }
        }

        let mut payload = Vec::new();
        let mut sum: u8 = 0;
        let mut overflow = false;
        loop {
            if stream.read(&mut byte)? == 0 {
                return Ok(None);
            }
            if byte[0] == b'#' {
                break;
            }
            sum = sum.wrapping_add(byte[0]);
            if payload.len() < MAX_GDB_PACKET {
                payload.push(byte[0]);
            } else {
                overflow = true;
            }
        }

        let mut csum_buf = [0u8; 2];
        stream.read_exact(&mut csum_buf)?;
        let expected = std::str::from_utf8(&csum_buf)
            .ok()
            .and_then(|s| u8::from_str_radix(s, 16).ok());

        if !overflow && expected == Some(sum) {
            stream.write_all(b"+")?;
            stream.flush()?;
            return Ok(Some(payload));
        } else {
            stream.write_all(b"-")?;
            stream.flush()?;
        }
    }
}

fn send_packet(stream: &mut TcpStream, data: &str) -> io::Result<()> {
    let csum: u8 = data.bytes().fold(0u8, |acc, b| acc.wrapping_add(b));
    let framed = format!("${data}#{csum:02x}");
    stream.write_all(framed.as_bytes())?;
    stream.flush()
}

// --- RV64 GDB Remote Serial Protocol Support ---

const TARGET64_XML_BASE: &str = r#"<?xml version="1.0"?>
<!DOCTYPE target SYSTEM "gdb-target.dtd">
<target version="1.0">
  <architecture>riscv:rv64</architecture>
  <xi:include href="csr.xml"/>
</target>"#;

const TARGET64_XML_FPU: &str = r#"<?xml version="1.0"?>
<!DOCTYPE target SYSTEM "gdb-target.dtd">
<target version="1.0">
  <architecture>riscv:rv64</architecture>
  <xi:include href="fpu.xml"/>
  <xi:include href="csr.xml"/>
</target>"#;

const CSR64_XML: &str = r#"<?xml version="1.0"?>
<!DOCTYPE feature SYSTEM "gdb-target.dtd">
<feature name="org.gnu.gdb.riscv.csr">
  <reg name="fflags" bitsize="64" regnum="66"/>
  <reg name="frm" bitsize="64" regnum="67"/>
  <reg name="fcsr" bitsize="64" regnum="68"/>
  <reg name="sstatus" bitsize="64" regnum="321"/>
  <reg name="sie" bitsize="64" regnum="325"/>
  <reg name="stvec" bitsize="64" regnum="326"/>
  <reg name="scounteren" bitsize="64" regnum="327"/>
  <reg name="sscratch" bitsize="64" regnum="385"/>
  <reg name="sepc" bitsize="64" regnum="386"/>
  <reg name="scause" bitsize="64" regnum="387"/>
  <reg name="stval" bitsize="64" regnum="388"/>
  <reg name="sip" bitsize="64" regnum="389"/>
  <reg name="stimecmp" bitsize="64" regnum="398"/>
  <reg name="satp" bitsize="64" regnum="449"/>
  <reg name="mstatus" bitsize="64" regnum="833"/>
  <reg name="misa" bitsize="64" regnum="834"/>
  <reg name="medeleg" bitsize="64" regnum="835"/>
  <reg name="mideleg" bitsize="64" regnum="836"/>
  <reg name="mie" bitsize="64" regnum="837"/>
  <reg name="mtvec" bitsize="64" regnum="838"/>
  <reg name="mcounteren" bitsize="64" regnum="839"/>
  <reg name="menvcfg" bitsize="64" regnum="843"/>
  <reg name="mscratch" bitsize="64" regnum="897"/>
  <reg name="mepc" bitsize="64" regnum="898"/>
  <reg name="mcause" bitsize="64" regnum="899"/>
  <reg name="mtval" bitsize="64" regnum="900"/>
  <reg name="mip" bitsize="64" regnum="901"/>
  <reg name="pmpcfg0" bitsize="64" regnum="993"/>
  <reg name="pmpcfg2" bitsize="64" regnum="995"/>
  <reg name="pmpaddr0" bitsize="64" regnum="1009"/>
  <reg name="tselect" bitsize="64" regnum="2017"/>
  <reg name="tdata1" bitsize="64" regnum="2018"/>
  <reg name="tdata2" bitsize="64" regnum="2019"/>
  <reg name="cycle" bitsize="64" regnum="3137"/>
  <reg name="time" bitsize="64" regnum="3138"/>
  <reg name="instret" bitsize="64" regnum="3139"/>
</feature>"#;

/// Listens on `addr` and serves an RV64 `Machine64` over GDB RSP (`riscv:rv64`).
pub fn serve_machine64(machine: &mut Machine64, addr: &str) -> io::Result<()> {
    serve_machine64_listen(machine, addr, false)
}

/// Listens on `addr` and drives an RV64 `Machine64` with CoW reverse debugging (`bs`/`bc`).
pub fn serve_machine64_time_travel(machine: &mut Machine64, addr: &str) -> io::Result<()> {
    serve_machine64_listen(machine, addr, true)
}

fn serve_machine64_listen(
    machine: &mut Machine64,
    addr: &str,
    time_travel: bool,
) -> io::Result<()> {
    let listener = TcpListener::bind(addr)?;
    eprintln!(
        "GDB RSP (rv64{}) listening on {addr}...",
        if time_travel { ", time-travel" } else { "" }
    );
    let (stream, peer) = listener.accept()?;
    eprintln!("GDB client connected from {peer}");
    serve_machine64_stream_opts(machine, stream, time_travel)
}

/// Drives an RV64 `Machine64` over an established GDB RSP `TcpStream`.
pub fn serve_machine64_stream(machine: &mut Machine64, stream: TcpStream) -> io::Result<()> {
    serve_machine64_stream_opts(machine, stream, false)
}

/// Drives an RV64 `Machine64` over an established GDB RSP `TcpStream` with CoW reverse debugging (`bs`/`bc`).
pub fn serve_machine64_stream_time_travel(
    machine: &mut Machine64,
    stream: TcpStream,
) -> io::Result<()> {
    serve_machine64_stream_opts(machine, stream, true)
}

fn serve_machine64_stream_opts(
    machine: &mut Machine64,
    mut stream: TcpStream,
    time_travel: bool,
) -> io::Result<()> {
    stream.set_nodelay(true)?;
    let harts = &mut machine.harts;
    let bus = &mut machine.bus;
    let mut breakpoints: HashSet<(u64, Option<u16>)> = HashSet::new();
    let mut g_hart: usize = 0;
    let mut c_hart: Option<usize> = None;
    let smp = harts.len() > 1;
    let mut tt = if time_travel {
        Some(TimeTravelEngine64::new(harts, bus, 4096, 256))
    } else {
        None
    };

    while let Some(raw_packet) = read_packet(&mut stream)? {
        if raw_packet.starts_with(b"X") {
            let reply = handle_binary_write64(&harts[g_hart], bus, &raw_packet[1..]);
            send_packet(&mut stream, reply)?;
            continue;
        }
        let packet = String::from_utf8_lossy(&raw_packet).into_owned();

        if packet == "?" {
            let reply = if smp {
                format!("T05thread:{:x};", g_hart + 1)
            } else {
                "S05".to_string()
            };
            send_packet(&mut stream, &reply)?;
        } else if packet == "g" {
            let hart = &harts[g_hart];
            let mut out = String::with_capacity(33 * 16);
            for &r in &hart.regs {
                out.push_str(&encode_hex(&r.to_le_bytes()));
            }
            out.push_str(&encode_hex(&hart.pc.to_le_bytes()));
            send_packet(&mut stream, &out)?;
        } else if let Some(hex_data) = packet.strip_prefix('G') {
            if hex_data.len() < 33 * 16 {
                send_packet(&mut stream, "E01")?;
            } else {
                let hart = &mut harts[g_hart];
                let mut ok = true;
                for i in 0..33 {
                    let Some(v) = parse_le_u64(&hex_data[i * 16..(i + 1) * 16]) else {
                        ok = false;
                        break;
                    };
                    if i == 32 {
                        hart.pc = v;
                    } else {
                        hart.set_reg(i, v);
                    }
                }
                send_packet(&mut stream, if ok { "OK" } else { "E01" })?;
            }
        } else if let Some(reg_hex) = packet.strip_prefix('p') {
            let hart = &mut harts[g_hart];
            match u32::from_str_radix(reg_hex, 16) {
                Ok(idx) if idx < 32 => {
                    send_packet(
                        &mut stream,
                        &encode_hex(&hart.regs[idx as usize].to_le_bytes()),
                    )?;
                }
                Ok(32) => {
                    send_packet(&mut stream, &encode_hex(&hart.pc.to_le_bytes()))?;
                }
                Ok(idx @ 33..=64) => {
                    let fval = hart.fprs[(idx - 33) as usize];
                    let out = if (hart.csr.misa & MISA_BIT_D) != 0 {
                        encode_hex(&fval.to_le_bytes())
                    } else {
                        encode_hex(&(fval as u32).to_le_bytes())
                    };
                    send_packet(&mut stream, &out)?;
                }
                Ok(idx) if idx >= CSR_REG_OFFSET => {
                    let csr_id = idx - CSR_REG_OFFSET;
                    hart.csr.clint_mtime = bus.clint.mtime;
                    if let Some(val) = hart.csr.read(csr_id) {
                        send_packet(&mut stream, &encode_hex(&val.to_le_bytes()))?;
                    } else {
                        send_packet(&mut stream, "E00")?;
                    }
                }
                _ => send_packet(&mut stream, "E00")?,
            }
        } else if let Some(rest) = packet.strip_prefix('P') {
            if let Some((reg_hex, val_hex)) = rest.split_once('=') {
                let hart = &mut harts[g_hart];
                match (u32::from_str_radix(reg_hex, 16), parse_le_u64(val_hex)) {
                    (Ok(idx), Some(val)) if idx < 32 => {
                        hart.set_reg(idx as usize, val);
                        send_packet(&mut stream, "OK")?;
                    }
                    (Ok(32), Some(val)) => {
                        hart.pc = val;
                        send_packet(&mut stream, "OK")?;
                    }
                    _ if matches!(u32::from_str_radix(reg_hex, 16), Ok(33..=64)) => {
                        let idx = u32::from_str_radix(reg_hex, 16).unwrap();
                        if (hart.csr.misa & MISA_BIT_D) != 0 {
                            if let Some(val) = parse_le_u64(val_hex) {
                                hart.fprs[(idx - 33) as usize] = val;
                                send_packet(&mut stream, "OK")?;
                            } else {
                                send_packet(&mut stream, "E01")?;
                            }
                        } else if let Some(val) = parse_le_u32(val_hex) {
                            hart.fprs[(idx - 33) as usize] = 0xFFFF_FFFF_0000_0000 | (val as u64);
                            send_packet(&mut stream, "OK")?;
                        } else {
                            send_packet(&mut stream, "E01")?;
                        }
                    }
                    (Ok(idx), Some(val)) if idx >= CSR_REG_OFFSET => {
                        let csr_id = idx - CSR_REG_OFFSET;
                        if hart.csr.write(csr_id, val).is_ok() {
                            if csr_id == csr_addr::SATP {
                                hart.mmu.flush_all();
                            }
                            send_packet(&mut stream, "OK")?;
                        } else {
                            send_packet(&mut stream, "E00")?;
                        }
                    }
                    _ => send_packet(&mut stream, "E00")?,
                }
            } else {
                send_packet(&mut stream, "E00")?;
            }
        } else if let Some(rest) = packet.strip_prefix('m') {
            if let Some((addr_hex, len_hex)) = rest.split_once(',') {
                if let (Ok(addr), Ok(len)) = (
                    u64::from_str_radix(addr_hex, 16),
                    usize::from_str_radix(len_hex, 16),
                ) {
                    if len > MAX_GDB_MEM_OP {
                        send_packet(&mut stream, "E01")?;
                        continue;
                    }
                    let hart = &harts[g_hart];
                    let mut out = String::with_capacity(len * 2);
                    let mut fault = false;
                    for i in 0..len {
                        let va = addr.wrapping_add(i as u64);
                        let Some(pa) =
                            hart.mmu
                                .peek_translate(va, hart.priv_mode, hart.csr.satp, &bus.ram)
                        else {
                            fault = true;
                            break;
                        };
                        match bus.read8_u64(pa) {
                            Ok(b) => out.push_str(&format!("{b:02x}")),
                            Err(_) => {
                                fault = true;
                                break;
                            }
                        }
                    }
                    send_packet(&mut stream, if fault { "E01" } else { &out })?;
                } else {
                    send_packet(&mut stream, "E01")?;
                }
            } else {
                send_packet(&mut stream, "E01")?;
            }
        } else if let Some(rest) = packet.strip_prefix('M') {
            if let Some((header, data_hex)) = rest.split_once(':') {
                if let Some((addr_hex, len_hex)) = header.split_once(',') {
                    if let (Ok(addr), Ok(len)) = (
                        u64::from_str_radix(addr_hex, 16),
                        usize::from_str_radix(len_hex, 16),
                    ) {
                        if data_hex.len() < len * 2 {
                            send_packet(&mut stream, "E01")?;
                        } else {
                            let hart = &harts[g_hart];
                            let mut ok = true;
                            for i in 0..len {
                                let va = addr.wrapping_add(i as u64);
                                let Some(pa) = hart.mmu.peek_translate(
                                    va,
                                    hart.priv_mode,
                                    hart.csr.satp,
                                    &bus.ram,
                                ) else {
                                    ok = false;
                                    break;
                                };
                                match u8::from_str_radix(&data_hex[i * 2..i * 2 + 2], 16) {
                                    Ok(b) if bus.write8_u64(pa, b).is_ok() => {}
                                    _ => {
                                        ok = false;
                                        break;
                                    }
                                }
                            }
                            send_packet(&mut stream, if ok { "OK" } else { "E01" })?;
                        }
                    } else {
                        send_packet(&mut stream, "E01")?;
                    }
                } else {
                    send_packet(&mut stream, "E01")?;
                }
            } else {
                send_packet(&mut stream, "E01")?;
            }
        } else if let Some(rest) = packet
            .strip_prefix("Z0,")
            .or_else(|| packet.strip_prefix("Z1,"))
        {
            if let Some((addr_hex, _)) = rest.split_once(',') {
                if let Ok(addr) = u64::from_str_radix(addr_hex, 16) {
                    let hart = &harts[g_hart];
                    let asid = if hart.priv_mode == 0 && (hart.csr.satp >> SATP64_MODE_SHIFT) != 0 {
                        Some(((hart.csr.satp >> SATP64_ASID_SHIFT) & 0xFFFF) as u16)
                    } else {
                        None
                    };
                    breakpoints.insert((addr, asid));
                    send_packet(&mut stream, "OK")?;
                } else {
                    send_packet(&mut stream, "E01")?;
                }
            } else {
                send_packet(&mut stream, "E01")?;
            }
        } else if let Some(rest) = packet
            .strip_prefix("z0,")
            .or_else(|| packet.strip_prefix("z1,"))
        {
            if let Some((addr_hex, _)) = rest.split_once(',') {
                if let Ok(addr) = u64::from_str_radix(addr_hex, 16) {
                    breakpoints.retain(|&(bp, _)| bp != addr);
                    send_packet(&mut stream, "OK")?;
                } else {
                    send_packet(&mut stream, "E01")?;
                }
            } else {
                send_packet(&mut stream, "E01")?;
            }
        } else if let Some(reply) = handle_watchpoint64(harts, &packet) {
            send_packet(&mut stream, reply)?;
        } else if packet == "vCont?" {
            send_packet(&mut stream, "vCont;c;C;s;S")?;
        } else if packet.starts_with("vCont;s") || packet.starts_with("vCont;S") {
            let target = parse_vcont_tid(&packet, harts.len())
                .or(c_hart)
                .unwrap_or(g_hart);
            g_hart = target;
            if let Some(ref mut engine) = tt {
                engine.sync_mode_for_forward(harts, bus);
            }
            let reply = step_once_harts64(harts, bus, target);
            if let Some(ref mut engine) = tt {
                engine.maybe_checkpoint(harts, bus);
                engine.sync_mode_for_forward(harts, bus);
            }
            send_packet(&mut stream, &reply)?;
        } else if packet.starts_with("vCont;c") || packet.starts_with("vCont;C") {
            let target = parse_vcont_tid(&packet, harts.len()).or(c_hart);
            let reply = continue_harts64(
                harts,
                bus,
                &mut stream,
                &breakpoints,
                &mut g_hart,
                target,
                tt.as_mut(),
            )?;
            send_packet(&mut stream, &reply)?;
        } else if packet == "bs" {
            if let Some(ref mut engine) = tt {
                let target = c_hart.unwrap_or(g_hart);
                g_hart = target;
                let cur = harts[0].csr.minstret;
                let oldest = engine.oldest_instret();
                if cur > oldest {
                    let _ = engine.seek_exact(cur - 1, harts, bus);
                }
                let reply = if smp {
                    format!("T05thread:{:x};", g_hart + 1)
                } else {
                    "S05".to_string()
                };
                send_packet(&mut stream, &reply)?;
            } else {
                send_packet(&mut stream, "")?;
            }
        } else if packet == "bc" {
            if let Some(ref mut engine) = tt {
                let target = c_hart;
                let reply =
                    reverse_continue_harts64(harts, bus, &breakpoints, &mut g_hart, target, engine);
                send_packet(&mut stream, &reply)?;
            } else {
                send_packet(&mut stream, "")?;
            }
        } else if let Some(addr_hex) = packet.strip_prefix('s') {
            let target = c_hart.unwrap_or(g_hart);
            g_hart = target;
            if !addr_hex.is_empty() {
                if let Ok(addr) = u64::from_str_radix(addr_hex, 16) {
                    harts[target].pc = addr;
                }
            }
            if let Some(ref mut engine) = tt {
                engine.sync_mode_for_forward(harts, bus);
            }
            let reply = step_once_harts64(harts, bus, target);
            if let Some(ref mut engine) = tt {
                engine.maybe_checkpoint(harts, bus);
                engine.sync_mode_for_forward(harts, bus);
            }
            send_packet(&mut stream, &reply)?;
        } else if let Some(addr_hex) = packet.strip_prefix('c') {
            if !addr_hex.is_empty() {
                if let Ok(addr) = u64::from_str_radix(addr_hex, 16) {
                    let h = c_hart.unwrap_or(g_hart);
                    harts[h].pc = addr;
                }
            }
            let reply = continue_harts64(
                harts,
                bus,
                &mut stream,
                &breakpoints,
                &mut g_hart,
                c_hart,
                tt.as_mut(),
            )?;
            send_packet(&mut stream, &reply)?;
        } else if packet.starts_with("qSupported") {
            let reply = if tt.is_some() {
                "PacketSize=4096;swbreak+;hwbreak+;qXfer:features:read+;vContSupported+;ReverseStep+;ReverseContinue+"
            } else {
                "PacketSize=4096;swbreak+;hwbreak+;qXfer:features:read+;vContSupported+"
            };
            send_packet(&mut stream, reply)?;
        } else if let Some(rest) = packet.strip_prefix("qXfer:features:read:target.xml:") {
            let hart = &harts[g_hart];
            let xml = if (hart.csr.misa & (MISA_BIT_F | MISA_BIT_D)) != 0 {
                TARGET64_XML_FPU
            } else {
                TARGET64_XML_BASE
            };
            send_packet(&mut stream, &serve_xfer(xml, rest))?;
        } else if let Some(rest) = packet.strip_prefix("qXfer:features:read:fpu.xml:") {
            let fpu_xml = build_fpu_xml((harts[g_hart].csr.misa & MISA_BIT_D) != 0);
            send_packet(&mut stream, &serve_xfer(&fpu_xml, rest))?;
        } else if let Some(rest) = packet.strip_prefix("qXfer:features:read:csr.xml:") {
            send_packet(&mut stream, &serve_xfer(CSR64_XML, rest))?;
        } else if let Some(cmd_hex) = packet.strip_prefix("qRcmd,") {
            send_packet(&mut stream, &handle_rcmd64(&harts[g_hart], bus, cmd_hex))?;
        } else if packet == "qAttached" {
            send_packet(&mut stream, "1")?;
        } else if packet == "qC" {
            send_packet(&mut stream, &format!("QC{:x}", g_hart + 1))?;
        } else if packet == "qfThreadInfo" {
            let mut out = String::from("m");
            for h in 0..harts.len() {
                if h > 0 {
                    out.push(',');
                }
                out.push_str(&format!("{:x}", h + 1));
            }
            send_packet(&mut stream, &out)?;
        } else if packet == "qsThreadInfo" {
            send_packet(&mut stream, "l")?;
        } else if let Some(tid_hex) = packet.strip_prefix("Hg") {
            match parse_gdb_tid(tid_hex) {
                Some(0) | Some(-1) => {
                    g_hart = 0;
                    send_packet(&mut stream, "OK")?;
                }
                Some(t) if t >= 1 && (t as usize) <= harts.len() => {
                    g_hart = (t - 1) as usize;
                    send_packet(&mut stream, "OK")?;
                }
                _ => send_packet(&mut stream, "E01")?,
            }
        } else if let Some(tid_hex) = packet.strip_prefix("Hc") {
            match parse_gdb_tid(tid_hex) {
                Some(0) | Some(-1) => {
                    c_hart = None;
                    send_packet(&mut stream, "OK")?;
                }
                Some(t) if t >= 1 && (t as usize) <= harts.len() => {
                    c_hart = Some((t - 1) as usize);
                    send_packet(&mut stream, "OK")?;
                }
                _ => send_packet(&mut stream, "E01")?,
            }
        } else if packet == "D" {
            send_packet(&mut stream, "OK")?;
            break;
        } else if packet == "k" {
            for h in harts.iter_mut() {
                h.halted = true;
            }
            break;
        } else {
            send_packet(&mut stream, "")?;
        }
    }
    Ok(())
}

fn parse_le_u64(hex: &str) -> Option<u64> {
    if hex.len() != 16 {
        return None;
    }
    let mut bytes = [0u8; 8];
    for (i, slot) in bytes.iter_mut().enumerate() {
        *slot = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).ok()?;
    }
    Some(u64::from_le_bytes(bytes))
}

fn handle_binary_write64(hart: &Hart64, bus: &mut Bus, rest: &[u8]) -> &'static str {
    let Some(colon_pos) = rest.iter().position(|&b| b == b':') else {
        return "E01";
    };
    let Ok(header) = std::str::from_utf8(&rest[..colon_pos]) else {
        return "E01";
    };
    let Some((addr_hex, len_hex)) = header.split_once(',') else {
        return "E01";
    };
    let (Ok(addr), Ok(len)) = (
        u64::from_str_radix(addr_hex, 16),
        usize::from_str_radix(len_hex, 16),
    ) else {
        return "E01";
    };
    if len > MAX_GDB_MEM_OP {
        return "E01";
    }
    let raw = &rest[colon_pos + 1..];
    let mut data = Vec::with_capacity(len);
    let mut i = 0;
    while i < raw.len() {
        if raw[i] == 0x7D {
            i += 1;
            if i >= raw.len() {
                return "E01";
            }
            data.push(raw[i] ^ 0x20);
        } else {
            data.push(raw[i]);
        }
        i += 1;
    }
    if data.len() != len {
        return "E01";
    }
    for (off, &b) in data.iter().enumerate() {
        let va = addr.wrapping_add(off as u64);
        let Some(pa) = hart
            .mmu
            .peek_translate(va, hart.priv_mode, hart.csr.satp, &bus.ram)
        else {
            return "E01";
        };
        if bus.write8_u64(pa, b).is_err() {
            return "E01";
        }
    }
    "OK"
}

fn handle_watchpoint64(harts: &mut [Hart64], packet: &str) -> Option<&'static str> {
    let (insert, kind, rest) = if let Some(r) = packet.strip_prefix("Z2,") {
        (true, 0x1u8, r)
    } else if let Some(r) = packet.strip_prefix("Z3,") {
        (true, 0x2u8, r)
    } else if let Some(r) = packet.strip_prefix("Z4,") {
        (true, 0x3u8, r)
    } else if let Some(r) = packet.strip_prefix("z2,") {
        (false, 0x1u8, r)
    } else if let Some(r) = packet.strip_prefix("z3,") {
        (false, 0x2u8, r)
    } else {
        let r = packet.strip_prefix("z4,")?;
        (false, 0x3u8, r)
    };
    let (addr_hex, len_hex) = rest.split_once(',')?;
    let Ok(addr) = u64::from_str_radix(addr_hex, 16) else {
        return Some("E01");
    };
    let Ok(len) = u64::from_str_radix(len_hex, 16) else {
        return Some("E01");
    };
    for hart in harts.iter_mut() {
        if insert {
            let wp = Watchpoint64 {
                addr,
                len: len.max(1),
                kind,
            };
            if !hart.watchpoints.contains(&wp) {
                hart.watchpoints.push(wp);
            }
        } else {
            hart.watchpoints
                .retain(|wp| !(wp.addr == addr && wp.len == len.max(1) && wp.kind == kind));
        }
    }
    Some("OK")
}

fn format_watch_reply64(kind: u8, addr: u64, tid: Option<usize>) -> String {
    let tag = match kind {
        2 => "watch",
        3 => "rwatch",
        _ => "awatch",
    };
    match tid {
        Some(t) => format!("T05{tag}:{addr:x};thread:{t:x};"),
        None => format!("T05{tag}:{addr:x};"),
    }
}

fn step_once_harts64(harts: &mut [Hart64], bus: &mut Bus, target: usize) -> String {
    let smp = harts.len() > 1;
    let hart = &mut harts[target];
    hart.hit_watchpoint = None;
    hart.step_with(bus, true);
    if hart.csr.mcause == 3 && hart.csr.mtvec == 0 && hart.pc == 0 {
        hart.pc = hart.csr.mepc;
        hart.csr.mcause = 0;
    }
    if hart.halted || bus.tohost_value64.is_some() {
        "W00".to_string()
    } else if let Some((kind, addr)) = hart.hit_watchpoint.take() {
        format_watch_reply64(kind, addr, if smp { Some(target + 1) } else { None })
    } else if smp {
        format!("T05thread:{:x};", target + 1)
    } else {
        "S05".to_string()
    }
}

fn breakpoint_matches64(breakpoints: &HashSet<(u64, Option<u16>)>, hart: &Hart64) -> bool {
    let cur_asid = if (hart.csr.satp >> SATP64_MODE_SHIFT) != 0 {
        Some(((hart.csr.satp >> SATP64_ASID_SHIFT) & 0xFFFF) as u16)
    } else {
        None
    };
    breakpoints.contains(&(hart.pc, None))
        || (hart.priv_mode == 0
            && cur_asid.is_some_and(|a| breakpoints.contains(&(hart.pc, Some(a)))))
}

fn reverse_continue_harts64(
    harts: &mut [Hart64],
    bus: &mut Bus,
    breakpoints: &HashSet<(u64, Option<u16>)>,
    g_hart: &mut usize,
    c_hart: Option<usize>,
    engine: &mut TimeTravelEngine64,
) -> String {
    let smp = harts.len() > 1;
    let cur_ins = harts[0].csr.minstret;
    let oldest = engine.oldest_instret();
    if cur_ins <= oldest {
        return if smp {
            format!("T05thread:{:x};", *g_hart + 1)
        } else {
            "S05".to_string()
        };
    }

    let ckpts = engine.checkpoint_instrets();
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
        if engine.rewind_to_checkpoint(seg_start, harts, bus).is_none() {
            continue;
        }

        let mut last_hit: Option<(u64, usize, ReverseHitKind)> = None;
        let max_guard = seg_end
            .saturating_sub(seg_start)
            .saturating_mul(4)
            .saturating_add(1024);
        let mut guard = 0u64;
        while harts[0].csr.minstret < seg_end && guard < max_guard {
            guard += 1;
            if c_hart.is_some_and(|h| h != 0)
                || harts[0].halted
                || harts[0].wfi
                || (harts[0].csr.mcountinhibit & 0x4) != 0
            {
                break;
            }
            for hart in harts.iter_mut() {
                hart.hit_watchpoint = None;
            }
            let (start, end) = match c_hart {
                Some(h) => (h, h + 1),
                None => (0, harts.len()),
            };
            let mut step_hits: Vec<(usize, ReverseHitKind)> = Vec::new();
            for (h, hart) in harts.iter_mut().enumerate().take(end).skip(start) {
                if hart.halted {
                    continue;
                }
                hart.step_with(bus, false);
                if hart.csr.mcause == 3 && hart.csr.mtvec == 0 && hart.pc == 0 {
                    hart.pc = hart.csr.mepc;
                    hart.csr.mcause = 0;
                    step_hits.push((h, ReverseHitKind::Ebreak));
                } else if let Some((kind, addr)) = hart.hit_watchpoint.take() {
                    step_hits.push((h, ReverseHitKind::Watchpoint(kind, addr)));
                } else if breakpoint_matches64(breakpoints, hart) {
                    step_hits.push((h, ReverseHitKind::Breakpoint));
                }
            }
            let cur_h0_ins = harts[0].csr.minstret;
            if cur_h0_ins < cur_ins {
                if let Some((h, kind)) = step_hits.into_iter().next() {
                    last_hit = Some((cur_h0_ins, h, kind));
                }
            }
            bus.clint.tick(1);
        }

        if let Some((hit_ins, hit_h, hit_kind)) = last_hit {
            let _ = engine.seek_exact(hit_ins, harts, bus);
            if matches!(hit_kind, ReverseHitKind::Ebreak)
                && harts[hit_h].csr.mcause == 3
                && harts[hit_h].csr.mtvec == 0
                && harts[hit_h].pc == 0
            {
                harts[hit_h].pc = harts[hit_h].csr.mepc;
                harts[hit_h].csr.mcause = 0;
            }
            *g_hart = hit_h;
            return match hit_kind {
                ReverseHitKind::Watchpoint(kind, addr) => {
                    format_watch_reply64(kind, addr, if smp { Some(hit_h + 1) } else { None })
                }
                ReverseHitKind::Ebreak | ReverseHitKind::Breakpoint => {
                    if smp {
                        format!("T05thread:{:x};", hit_h + 1)
                    } else {
                        "S05".to_string()
                    }
                }
            };
        }
    }

    let _ = engine.rewind_to_checkpoint(oldest, harts, bus);
    engine.sync_mode_for_forward(harts, bus);
    if smp {
        format!("T05thread:{:x};", *g_hart + 1)
    } else {
        "S05".to_string()
    }
}

fn continue_harts64(
    harts: &mut [Hart64],
    bus: &mut Bus,
    stream: &mut TcpStream,
    breakpoints: &HashSet<(u64, Option<u16>)>,
    g_hart: &mut usize,
    c_hart: Option<usize>,
    mut tt: Option<&mut TimeTravelEngine64>,
) -> io::Result<String> {
    if let Some(ref mut engine) = tt {
        engine.sync_mode_for_forward(harts, bus);
    }
    stream.set_nonblocking(true)?;
    let smp = harts.len() > 1;
    for h in harts.iter_mut() {
        h.hit_watchpoint = None;
    }
    let mut hit_hart = c_hart.unwrap_or(*g_hart);
    let mut hit_ebreak = false;
    let mut hit_bp = false;
    let mut watch_hit: Option<(u8, u64)> = None;
    let mut exited = false;

    let result = loop {
        let all_wfi = match c_hart {
            Some(h) => harts[h].wfi || harts[h].halted,
            None => harts.iter().all(|h| h.wfi || h.halted),
        };
        if all_wfi {
            thread::sleep(Duration::from_millis(1));
            bus.clint.tick(1000);
            let (start, end) = match c_hart {
                Some(h) => (h, h + 1),
                None => (0, harts.len()),
            };
            for (h, hart) in harts.iter_mut().enumerate().take(end).skip(start) {
                if hart.halted {
                    continue;
                }
                hart.step_with(bus, false);
                if let Some(wp) = hart.hit_watchpoint.take() {
                    hit_hart = h;
                    watch_hit = Some(wp);
                    break;
                }
                if hart.halted || bus.tohost_value64.is_some() {
                    hit_hart = h;
                    exited = true;
                    break;
                }
                if breakpoint_matches64(breakpoints, hart) {
                    hit_hart = h;
                    hit_bp = true;
                    break;
                }
            }
        } else {
            'outer: for _ in 0..1024 {
                let (start, end) = match c_hart {
                    Some(h) => (h, h + 1),
                    None => (0, harts.len()),
                };
                for (h, hart) in harts.iter_mut().enumerate().take(end).skip(start) {
                    if hart.halted {
                        continue;
                    }
                    hart.step_with(bus, false);
                    if hart.csr.mcause == 3 && hart.csr.mtvec == 0 && hart.pc == 0 {
                        hart.pc = hart.csr.mepc;
                        hart.csr.mcause = 0;
                        hit_hart = h;
                        hit_ebreak = true;
                        break 'outer;
                    }
                    if let Some(wp) = hart.hit_watchpoint.take() {
                        hit_hart = h;
                        watch_hit = Some(wp);
                        break 'outer;
                    }
                    if hart.halted || bus.tohost_value64.is_some() {
                        hit_hart = h;
                        exited = true;
                        break 'outer;
                    }
                    if breakpoint_matches64(breakpoints, hart) {
                        hit_hart = h;
                        hit_bp = true;
                        break 'outer;
                    }
                }
                bus.clint.tick(1);
                if let Some(ref mut engine) = tt {
                    engine.maybe_checkpoint(harts, bus);
                }
                if harts.iter().all(|h| h.wfi || h.halted) {
                    break;
                }
            }
        }

        if exited || bus.tohost_value64.is_some() || harts.iter().all(|h| h.halted) {
            break "W00".to_string();
        }
        if let Some((kind, addr)) = watch_hit.take() {
            *g_hart = hit_hart;
            break format_watch_reply64(kind, addr, if smp { Some(hit_hart + 1) } else { None });
        }
        if hit_ebreak || hit_bp {
            *g_hart = hit_hart;
            break if smp {
                format!("T05thread:{:x};", hit_hart + 1)
            } else {
                "S05".to_string()
            };
        }

        let mut b = [0u8; 1];
        match stream.read(&mut b) {
            Ok(1) if b[0] == 0x03 => {
                break if smp {
                    format!("T02thread:{:x};", *g_hart + 1)
                } else {
                    "S02".to_string()
                };
            }
            Ok(0) => break "W00".to_string(),
            Ok(_) => {}
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {}
            Err(e) => {
                let _ = stream.set_nonblocking(false);
                return Err(e);
            }
        }
    };
    stream.set_nonblocking(false)?;
    if let Some(ref mut engine) = tt {
        engine.maybe_checkpoint(harts, bus);
        engine.sync_mode_for_forward(harts, bus);
    }
    Ok(result)
}

fn handle_rcmd64(hart: &Hart64, bus: &Bus, cmd_hex: &str) -> String {
    let Some(bytes) = decode_hex(cmd_hex) else {
        return "E01".to_string();
    };
    let cmd = String::from_utf8_lossy(&bytes);
    let msg = match cmd.trim() {
        "help" | "" => "monitor commands: stats | regs | csr | mmu\n".to_string(),
        "stats" => format!(
            "pc={:#018x} priv={} instret={} mtime={}\n",
            hart.pc, hart.priv_mode, hart.csr.minstret, bus.clint.mtime
        ),
        "regs" => {
            let mut s = format!("hart={} pc={:#018x} priv={}\n", hart.hart_id, hart.pc, hart.priv_mode);
            for row in 0..8 {
                let b = row * 4;
                s.push_str(&format!(
                    "x{:02}={:#018x} x{:02}={:#018x} x{:02}={:#018x} x{:02}={:#018x}\n",
                    b, hart.regs[b], b + 1, hart.regs[b + 1], b + 2, hart.regs[b + 2], b + 3, hart.regs[b + 3]
                ));
            }
            s
        }
        "csr" => format!(
            "mstatus={:#018x} misa={:#018x} mie={:#018x} mip={:#018x}\nmtvec={:#018x} stvec={:#018x} satp={:#018x} stimecmp={:#018x}\n",
            hart.csr.mstatus, hart.csr.misa, hart.csr.mie, hart.csr.effective_mip(),
            hart.csr.mtvec, hart.csr.stvec, hart.csr.satp, hart.csr.stimecmp
        ),
        "mmu" => {
            let mode = match hart.csr.satp >> SATP64_MODE_SHIFT {
                8 => "Sv39",
                9 => "Sv48",
                _ => "Bare",
            };
            let asid = (hart.csr.satp >> SATP64_ASID_SHIFT) & 0xFFFF;
            let ppn = hart.csr.satp & ((1u64 << 44) - 1);
            format!("mode={mode} asid={asid} root_ppn={ppn:#013x}\n")
        }
        other => format!("unknown monitor command '{other}' (try 'help')\n"),
    };
    encode_hex(msg.as_bytes())
}
