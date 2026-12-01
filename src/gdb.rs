//! Zero-dependency GDB Remote Serial Protocol (RSP) TCP stub for `rv32ima-rs`.

use std::collections::HashSet;
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::thread;
use std::time::Duration;

use crate::cpu::Cpu;

const TARGET_XML: &str = r#"<?xml version="1.0"?>
<!DOCTYPE target SYSTEM "gdb-target.dtd">
<target version="1.0">
  <architecture>riscv:rv32</architecture>
</target>"#;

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

    while let Some(packet) = read_packet(&mut stream)? {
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
        } else if let Some(rest) = packet.strip_prefix("Z0,") {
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
        } else if let Some(rest) = packet.strip_prefix("z0,") {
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
        } else if let Some(addr_hex) = packet.strip_prefix('s') {
            if !addr_hex.is_empty() {
                if let Ok(addr) = u32::from_str_radix(addr_hex, 16) {
                    cpu.pc = addr;
                }
            }
            cpu.step();
            // If guest hit an EBREAK with no trap handler installed (mtvec == 0), pause cleanly at mepc.
            if cpu.csr.mcause == 3 && cpu.csr.mtvec == 0 && cpu.pc == 0 {
                cpu.pc = cpu.csr.mepc;
                cpu.csr.mcause = 0;
            }
            if cpu.halted || cpu.bus.tohost_value.is_some() {
                send_packet(&mut stream, "W00")?;
            } else {
                send_packet(&mut stream, "S05")?;
            }
        } else if let Some(addr_hex) = packet.strip_prefix('c') {
            if !addr_hex.is_empty() {
                if let Ok(addr) = u32::from_str_radix(addr_hex, 16) {
                    cpu.pc = addr;
                }
            }
            let reply = continue_cpu(cpu, &mut stream, &breakpoints)?;
            send_packet(&mut stream, reply)?;
        } else if packet.starts_with("qSupported") {
            send_packet(
                &mut stream,
                "PacketSize=4096;swbreak+;hwbreak-;qXfer:features:read+",
            )?;
        } else if let Some(rest) = packet.strip_prefix("qXfer:features:read:target.xml:") {
            if let Some((off_hex, len_hex)) = rest.split_once(',') {
                if let (Ok(off), Ok(len)) = (
                    usize::from_str_radix(off_hex, 16),
                    usize::from_str_radix(len_hex, 16),
                ) {
                    let bytes = TARGET_XML.as_bytes();
                    if off >= bytes.len() {
                        send_packet(&mut stream, "l")?;
                    } else {
                        let end = (off + len).min(bytes.len());
                        let prefix = if end == bytes.len() { 'l' } else { 'm' };
                        let chunk = std::str::from_utf8(&bytes[off..end]).unwrap_or("");
                        send_packet(&mut stream, &format!("{prefix}{chunk}"))?;
                    }
                } else {
                    send_packet(&mut stream, "E01")?;
                }
            } else {
                send_packet(&mut stream, "E01")?;
            }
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

fn continue_cpu(
    cpu: &mut Cpu,
    stream: &mut TcpStream,
    breakpoints: &HashSet<u32>,
) -> io::Result<&'static str> {
    stream.set_nonblocking(true)?;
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
                if cpu.halted || cpu.bus.tohost_value.is_some() {
                    break;
                }
                if breakpoints.contains(&cpu.pc) {
                    break;
                }
                if cpu.wfi {
                    break;
                }
            }
        }

        if cpu.halted || cpu.bus.tohost_value.is_some() {
            break "W00";
        }
        if hit_ebreak || breakpoints.contains(&cpu.pc) {
            break "S05";
        }

        let mut b = [0u8; 1];
        match stream.read(&mut b) {
            Ok(1) if b[0] == 0x03 => break "S02", // Ctrl+C interrupt
            Ok(0) => break "W00",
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

fn read_packet(stream: &mut TcpStream) -> io::Result<Option<String>> {
    let mut byte = [0u8; 1];
    loop {
        match stream.read(&mut byte) {
            Ok(0) => return Ok(None),
            Ok(_) => {
                if byte[0] == b'$' {
                    break;
                }
                if byte[0] == 0x03 {
                    return Ok(Some("?".to_string()));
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
        Ok(Some(String::from_utf8_lossy(&payload).into_owned()))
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
