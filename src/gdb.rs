//! Zero-dependency GDB Remote Serial Protocol (RSP) TCP stub for `rv32ima-rs`.

use std::collections::HashSet;
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::thread;
use std::time::Duration;

use crate::cpu::{Cpu, Watchpoint};
use crate::csr::addr as csr_addr;

const TARGET_XML: &str = r#"<?xml version="1.0"?>
<!DOCTYPE target SYSTEM "gdb-target.dtd">
<target version="1.0">
  <architecture>riscv:rv32</architecture>
  <xi:include href="csr.xml"/>
</target>"#;

const CSR_XML: &str = r#"<?xml version="1.0"?>
<!DOCTYPE feature SYSTEM "gdb-target.dtd">
<feature name="org.gnu.gdb.riscv.csr">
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
    let listener = TcpListener::bind(addr)?;
    eprintln!("GDB RSP listening on {addr}...");
    let (stream, peer) = listener.accept()?;
    eprintln!("GDB client connected from {peer}");
    serve_stream(cpu, stream)
}

/// Drives `cpu` over an established RSP `TcpStream` (exposed for integration testing).
pub fn serve_stream(cpu: &mut Cpu, mut stream: TcpStream) -> io::Result<()> {
    stream.set_nodelay(true)?;
    let mut breakpoints: HashSet<u32> = HashSet::new();

    while let Some(raw_packet) = read_packet(&mut stream)? {
        if raw_packet.first() == Some(&b'X') {
            let reply = handle_binary_write(cpu, &raw_packet[1..]);
            send_packet(&mut stream, reply)?;
            continue;
        }

        let packet = String::from_utf8_lossy(&raw_packet);
        if packet == "?" {
            send_packet(&mut stream, "S05")?;
        } else if packet == "g" {
            let mut out = String::with_capacity(33 * 8);
            for &reg in &cpu.regs {
                push_le_u32(&mut out, reg);
            }
            push_le_u32(&mut out, cpu.pc);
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
                    for (i, &val) in vals.iter().take(32).enumerate() {
                        cpu.set_reg(i as u32, val);
                    }
                    cpu.pc = vals[32];
                    send_packet(&mut stream, "OK")?;
                } else {
                    send_packet(&mut stream, "E01")?;
                }
            }
        } else if let Some(reg_hex) = packet.strip_prefix('p') {
            match u32::from_str_radix(reg_hex, 16) {
                Ok(idx) if idx < 32 => {
                    let mut out = String::with_capacity(8);
                    push_le_u32(&mut out, cpu.regs[idx as usize]);
                    send_packet(&mut stream, &out)?;
                }
                Ok(32) => {
                    let mut out = String::with_capacity(8);
                    push_le_u32(&mut out, cpu.pc);
                    send_packet(&mut stream, &out)?;
                }
                Ok(idx) if idx >= CSR_REG_OFFSET => {
                    let csr_id = idx - CSR_REG_OFFSET;
                    if let Some(val) = cpu.csr.read(csr_id, cpu.bus.clint.mtime, cpu.instret) {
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
                match (u32::from_str_radix(reg_hex, 16), parse_le_u32(val_hex)) {
                    (Ok(idx), Some(val)) if idx < 32 => {
                        cpu.set_reg(idx, val);
                        send_packet(&mut stream, "OK")?;
                    }
                    (Ok(32), Some(val)) => {
                        cpu.pc = val;
                        send_packet(&mut stream, "OK")?;
                    }
                    (Ok(idx), Some(val)) if idx >= CSR_REG_OFFSET => {
                        let csr_id = idx - CSR_REG_OFFSET;
                        if cpu.csr.write(csr_id, val).is_ok() {
                            if csr_id == csr_addr::SATP {
                                cpu.mmu.flush_all();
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
                    let mut out = String::with_capacity(len * 2);
                    let mut fault = false;
                    for i in 0..len {
                        let va = addr.wrapping_add(i as u32);
                        let Some(pa) =
                            cpu.mmu
                                .peek_translate(va, cpu.priv_mode, cpu.csr.satp, &cpu.bus.ram)
                        else {
                            fault = true;
                            break;
                        };
                        match cpu.bus.read8(pa) {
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
                            let mut ok = true;
                            for i in 0..len {
                                let byte_str = &data_hex[i * 2..i * 2 + 2];
                                let va = addr.wrapping_add(i as u32);
                                let Some(pa) = cpu.mmu.peek_translate(
                                    va,
                                    cpu.priv_mode,
                                    cpu.csr.satp,
                                    &cpu.bus.ram,
                                ) else {
                                    ok = false;
                                    break;
                                };
                                match u8::from_str_radix(byte_str, 16) {
                                    Ok(b) => {
                                        if cpu.bus.write8(pa, b).is_err() {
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
                    breakpoints.insert(addr);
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
                    breakpoints.remove(&addr);
                    send_packet(&mut stream, "OK")?;
                } else {
                    send_packet(&mut stream, "E01")?;
                }
            } else {
                send_packet(&mut stream, "E01")?;
            }
        } else if let Some(reply) = handle_watchpoint(cpu, &packet) {
            send_packet(&mut stream, reply)?;
        } else if packet == "vCont?" {
            send_packet(&mut stream, "vCont;c;C;s;S")?;
        } else if packet.starts_with("vCont;s") || packet.starts_with("vCont;S") {
            let reply = step_once(cpu);
            send_packet(&mut stream, &reply)?;
        } else if packet.starts_with("vCont;c") || packet.starts_with("vCont;C") {
            let reply = continue_cpu(cpu, &mut stream, &breakpoints)?;
            send_packet(&mut stream, &reply)?;
        } else if let Some(addr_hex) = packet.strip_prefix('s') {
            if !addr_hex.is_empty() {
                if let Ok(addr) = u32::from_str_radix(addr_hex, 16) {
                    cpu.pc = addr;
                }
            }
            let reply = step_once(cpu);
            send_packet(&mut stream, &reply)?;
        } else if let Some(addr_hex) = packet.strip_prefix('c') {
            if !addr_hex.is_empty() {
                if let Ok(addr) = u32::from_str_radix(addr_hex, 16) {
                    cpu.pc = addr;
                }
            }
            let reply = continue_cpu(cpu, &mut stream, &breakpoints)?;
            send_packet(&mut stream, &reply)?;
        } else if packet.starts_with("qSupported") {
            send_packet(
                &mut stream,
                "PacketSize=4096;swbreak+;hwbreak+;qXfer:features:read+;vContSupported+",
            )?;
        } else if let Some(rest) = packet.strip_prefix("qXfer:features:read:target.xml:") {
            let reply = serve_xfer(TARGET_XML, rest);
            send_packet(&mut stream, &reply)?;
        } else if let Some(rest) = packet.strip_prefix("qXfer:features:read:csr.xml:") {
            let reply = serve_xfer(CSR_XML, rest);
            send_packet(&mut stream, &reply)?;
        } else if let Some(cmd_hex) = packet.strip_prefix("qRcmd,") {
            let reply = handle_rcmd(cpu, cmd_hex);
            send_packet(&mut stream, &reply)?;
        } else if packet == "qAttached" {
            send_packet(&mut stream, "1")?;
        } else if packet == "qC" {
            send_packet(&mut stream, "QC1")?;
        } else if packet == "qfThreadInfo" {
            send_packet(&mut stream, "m1")?;
        } else if packet == "qsThreadInfo" {
            send_packet(&mut stream, "l")?;
        } else if packet.starts_with("Hg") || packet.starts_with("Hc") {
            send_packet(&mut stream, "OK")?;
        } else if packet == "D" {
            send_packet(&mut stream, "OK")?;
            break;
        } else if packet == "k" {
            cpu.halted = true;
            break;
        } else {
            send_packet(&mut stream, "")?;
        }
    }

    Ok(())
}

fn handle_rcmd(cpu: &Cpu, cmd_hex: &str) -> String {
    let Some(bytes) = decode_hex(cmd_hex) else {
        return "E01".to_string();
    };
    let cmd = String::from_utf8_lossy(&bytes);
    let trimmed = cmd.trim();
    let msg = match trimmed {
        "help" | "" => "monitor commands: stats | regs | csr | pmp | mmu\n".to_string(),
        "stats" => format!(
            "pc={:#010x} priv={} instret={} mtime={} mtimecmp={:#018x}\n",
            cpu.pc, cpu.priv_mode, cpu.instret, cpu.bus.clint.mtime, cpu.bus.clint.mtimecmp
        ),
        "regs" => {
            let mut s = format!("pc={:#010x} priv={}\n", cpu.pc, cpu.priv_mode);
            for row in 0..8 {
                let b = row * 4;
                s.push_str(&format!(
                    "x{:02}={:#010x} x{:02}={:#010x} x{:02}={:#010x} x{:02}={:#010x}\n",
                    b,
                    cpu.regs[b],
                    b + 1,
                    cpu.regs[b + 1],
                    b + 2,
                    cpu.regs[b + 2],
                    b + 3,
                    cpu.regs[b + 3]
                ));
            }
            s
        }
        "csr" => format!(
            "mstatus={:#010x} misa={:#010x} mie={:#010x} mip={:#010x}\nmtvec={:#010x} stvec={:#010x} satp={:#010x} stimecmp={:#018x}\n",
            cpu.csr.mstatus,
            cpu.csr.misa,
            cpu.csr.mie,
            cpu.csr.mip,
            cpu.csr.mtvec,
            cpu.csr.stvec,
            cpu.csr.satp,
            cpu.csr.stimecmp
        ),
        "pmp" => {
            let mut s = format!("pmp active={} strict={}\n", cpu.csr.pmp.is_active(), cpu.csr.pmp.strict_unconfigured);
            for i in 0..16 {
                let c = cpu.csr.pmp.cfg[i];
                if (c & 0x18) != 0 {
                    s.push_str(&format!(
                        "  pmp[{i:02}] cfg={c:#04x} addr={:#010x}\n",
                        cpu.csr.pmp.addr[i]
                    ));
                }
            }
            s
        }
        "mmu" => {
            let mode = if (cpu.csr.satp >> 31) != 0 { "Sv32" } else { "Bare" };
            let asid = (cpu.csr.satp >> 22) & 0x1FF;
            let ppn = cpu.csr.satp & 0x3F_FFFF;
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

fn step_once(cpu: &mut Cpu) -> String {
    cpu.hit_watchpoint = None;
    cpu.step();
    if cpu.csr.mcause == 3 && cpu.csr.mtvec == 0 && cpu.pc == 0 {
        cpu.pc = cpu.csr.mepc;
        cpu.csr.mcause = 0;
    }
    if cpu.halted || cpu.bus.tohost_value.is_some() {
        "W00".to_string()
    } else if let Some((kind, addr)) = cpu.hit_watchpoint.take() {
        format_watch_reply(kind, addr)
    } else {
        "S05".to_string()
    }
}

fn format_watch_reply(kind: u8, addr: u32) -> String {
    let tag = match kind {
        2 => "watch",
        3 => "rwatch",
        _ => "awatch",
    };
    format!("T05{tag}:{addr:x};")
}

fn handle_watchpoint(cpu: &mut Cpu, packet: &str) -> Option<&'static str> {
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
    if insert {
        let wp = Watchpoint {
            addr,
            len: len.max(1),
            kind,
        };
        if !cpu.watchpoints.contains(&wp) {
            cpu.watchpoints.push(wp);
        }
    } else {
        cpu.watchpoints
            .retain(|wp| !(wp.addr == addr && wp.len == len.max(1) && wp.kind == kind));
    }
    Some("OK")
}

fn handle_binary_write(cpu: &mut Cpu, rest: &[u8]) -> &'static str {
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
        let Some(pa) = cpu
            .mmu
            .peek_translate(va, cpu.priv_mode, cpu.csr.satp, &cpu.bus.ram)
        else {
            return "E01";
        };
        if cpu.bus.write8(pa, b).is_err() {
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

fn continue_cpu(
    cpu: &mut Cpu,
    stream: &mut TcpStream,
    breakpoints: &HashSet<u32>,
) -> io::Result<String> {
    stream.set_nonblocking(true)?;
    cpu.hit_watchpoint = None;
    let mut hit_ebreak = false;
    let result = loop {
        // Step at least once before re-checking the current breakpoint PC so `c` moves past it.
        if cpu.wfi {
            thread::sleep(Duration::from_millis(1));
            cpu.bus.clint.tick(1000);
            cpu.step();
        } else {
            for _ in 0..1024 {
                cpu.step();
                if cpu.csr.mcause == 3 && cpu.csr.mtvec == 0 && cpu.pc == 0 {
                    cpu.pc = cpu.csr.mepc;
                    cpu.csr.mcause = 0;
                    hit_ebreak = true;
                    break;
                }
                if cpu.hit_watchpoint.is_some()
                    || cpu.halted
                    || cpu.bus.tohost_value.is_some()
                    || breakpoints.contains(&cpu.pc)
                    || cpu.wfi
                {
                    break;
                }
            }
        }

        if cpu.halted || cpu.bus.tohost_value.is_some() {
            break "W00".to_string();
        }
        if let Some((kind, addr)) = cpu.hit_watchpoint.take() {
            break format_watch_reply(kind, addr);
        }
        if hit_ebreak || breakpoints.contains(&cpu.pc) {
            break "S05".to_string();
        }

        let mut b = [0u8; 1];
        match stream.read(&mut b) {
            Ok(1) if b[0] == 0x03 => break "S02".to_string(), // Ctrl+C interrupt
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
    loop {
        if stream.read(&mut byte)? == 0 {
            return Ok(None);
        }
        if byte[0] == b'#' {
            break;
        }
        sum = sum.wrapping_add(byte[0]);
        payload.push(byte[0]);
    }

    let mut csum_buf = [0u8; 2];
    stream.read_exact(&mut csum_buf)?;
    let expected = std::str::from_utf8(&csum_buf)
        .ok()
        .and_then(|s| u8::from_str_radix(s, 16).ok());

    if expected == Some(sum) {
        stream.write_all(b"+")?;
        stream.flush()?;
        Ok(Some(payload))
    } else {
        stream.write_all(b"-")?;
        stream.flush()?;
        read_packet(stream)
    }
}

fn send_packet(stream: &mut TcpStream, data: &str) -> io::Result<()> {
    let csum: u8 = data.bytes().fold(0u8, |acc, b| acc.wrapping_add(b));
    let framed = format!("${data}#{csum:02x}");
    stream.write_all(framed.as_bytes())?;
    stream.flush()
}
