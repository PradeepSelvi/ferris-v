//! Deterministic binary VM snapshot save and restore (`FVSNAP01`).

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::bus::MachineKind;
use crate::cpu::Cpu;
use crate::csr::NUM_TRIGGERS;
use crate::pmp::NUM_PMP;
use crate::virtq::VirtioMmio;

const SNAPSHOT_MAGIC: &[u8; 8] = b"FVSNAP01";

/// Serializes the entire CPU, CSR, PMP, peripheral, and RAM state into `path`.
pub fn save_snapshot<P: AsRef<Path>>(cpu: &Cpu, path: P) -> io::Result<()> {
    let file = File::create(path)?;
    let mut w = BufWriter::new(file);

    w.write_all(SNAPSHOT_MAGIC)?;
    write_u8(&mut w, machine_to_u8(cpu.bus.machine))?;
    write_u8(&mut w, cpu.priv_mode)?;
    write_u8(&mut w, cpu.wfi as u8)?;
    write_u8(&mut w, cpu.halted as u8)?;
    write_u8(&mut w, cpu.enable_c as u8)?;
    write_u8(&mut w, cpu.enable_b as u8)?;
    write_u8(&mut w, cpu.enable_zicond as u8)?;
    write_u8(&mut w, cpu.bus.strict_align as u8)?;

    write_u32(&mut w, cpu.pc)?;
    write_u64(&mut w, cpu.instret)?;
    for &r in &cpu.regs {
        write_u32(&mut w, r)?;
    }
    match cpu.reservation {
        Some(res) => {
            write_u8(&mut w, 1)?;
            write_u32(&mut w, res)?;
        }
        None => {
            write_u8(&mut w, 0)?;
            write_u32(&mut w, 0)?;
        }
    }

    // CSRs
    let c = &cpu.csr;
    for &val in &[
        c.mstatus,
        c.misa,
        c.medeleg,
        c.mideleg,
        c.mie,
        c.mtvec,
        c.mcounteren,
        c.mcountinhibit,
        c.mscratch,
        c.mepc,
        c.mcause,
        c.mtval,
        c.mip,
        c.hw_mip,
        c.sw_mip,
        c.stvec,
        c.scounteren,
        c.sscratch,
        c.sepc,
        c.scause,
        c.stval,
        c.satp,
        c.menvcfg,
        c.menvcfgh,
        c.tselect,
    ] {
        write_u32(&mut w, val)?;
    }
    write_u64(&mut w, c.stimecmp)?;
    for i in 0..NUM_TRIGGERS {
        write_u32(&mut w, c.tdata1[i])?;
        write_u32(&mut w, c.tdata2[i])?;
        write_u32(&mut w, c.tdata3[i])?;
    }

    // PMP
    write_u8(&mut w, c.pmp.strict_unconfigured as u8)?;
    w.write_all(&c.pmp.cfg)?;
    for &addr in &c.pmp.addr {
        write_u32(&mut w, addr)?;
    }

    // CLINT
    write_u32(&mut w, cpu.bus.clint.msip)?;
    write_u64(&mut w, cpu.bus.clint.mtime)?;
    write_u64(&mut w, cpu.bus.clint.mtimecmp)?;

    // PLIC
    let (prios, pending, claimed, enable, threshold) = cpu.bus.plic.snapshot_raw();
    for p in prios {
        write_u32(&mut w, p)?;
    }
    write_u32(&mut w, pending)?;
    write_u32(&mut w, claimed)?;
    write_u32(&mut w, enable[0])?;
    write_u32(&mut w, enable[1])?;
    write_u32(&mut w, threshold[0])?;
    write_u32(&mut w, threshold[1])?;

    // Goldfish RTC
    write_i64(&mut w, cpu.bus.rtc.offset_ns)?;
    write_u64(&mut w, cpu.bus.rtc.alarm_ns)?;
    write_u8(&mut w, cpu.bus.rtc.alarm_armed as u8)?;
    write_u8(&mut w, cpu.bus.rtc.irq_enabled as u8)?;
    write_u8(&mut w, cpu.bus.rtc.irq_status as u8)?;

    // UART registers
    let (ier, thre, lcr, mcr, scr, dll, dlm, rx_byte) = cpu.bus.uart.snapshot_raw();
    w.write_all(&[ier, thre as u8, lcr, mcr, scr, dll, dlm])?;
    match rx_byte {
        Some(b) => w.write_all(&[1, b])?,
        None => w.write_all(&[0, 0])?,
    }

    // VirtIO MMIO queue/status states
    write_virtio_mmio(&mut w, &cpu.bus.virtio.mmio)?;
    write_virtio_mmio(&mut w, &cpu.bus.virtio_rng.mmio)?;
    write_virtio_mmio(&mut w, &cpu.bus.virtio_9p.mmio)?;

    // Full RAM payload
    write_u64(&mut w, cpu.bus.ram.len() as u64)?;
    w.write_all(&cpu.bus.ram)?;
    w.flush()
}

/// Restores CPU, CSR, PMP, peripheral, and RAM state from `path` into `cpu`.
pub fn load_snapshot<P: AsRef<Path>>(cpu: &mut Cpu, path: P) -> io::Result<()> {
    let file = File::open(path)?;
    let mut r = BufReader::new(file);

    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != SNAPSHOT_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Invalid snapshot magic (expected FVSNAP01)",
        ));
    }

    cpu.bus.machine = match read_u8(&mut r)? {
        1 => MachineKind::Virt,
        _ => MachineKind::Mini,
    };
    cpu.priv_mode = read_u8(&mut r)?;
    cpu.wfi = read_u8(&mut r)? != 0;
    cpu.halted = read_u8(&mut r)? != 0;
    let en_c = read_u8(&mut r)? != 0;
    let en_b = read_u8(&mut r)? != 0;
    let en_z = read_u8(&mut r)? != 0;
    cpu.set_enable_c(en_c);
    cpu.set_enable_b(en_b);
    cpu.set_enable_zicond(en_z);
    cpu.bus.strict_align = read_u8(&mut r)? != 0;

    cpu.pc = read_u32(&mut r)?;
    cpu.instret = read_u64(&mut r)?;
    for slot in &mut cpu.regs {
        *slot = read_u32(&mut r)?;
    }
    cpu.regs[0] = 0;
    let has_res = read_u8(&mut r)? != 0;
    let res_val = read_u32(&mut r)?;
    cpu.reservation = if has_res { Some(res_val) } else { None };

    // CSRs
    cpu.csr.mstatus = read_u32(&mut r)?;
    cpu.csr.misa = read_u32(&mut r)?;
    cpu.csr.medeleg = read_u32(&mut r)?;
    cpu.csr.mideleg = read_u32(&mut r)?;
    cpu.csr.mie = read_u32(&mut r)?;
    cpu.csr.mtvec = read_u32(&mut r)?;
    cpu.csr.mcounteren = read_u32(&mut r)?;
    cpu.csr.mcountinhibit = read_u32(&mut r)?;
    cpu.csr.mscratch = read_u32(&mut r)?;
    cpu.csr.mepc = read_u32(&mut r)?;
    cpu.csr.mcause = read_u32(&mut r)?;
    cpu.csr.mtval = read_u32(&mut r)?;
    cpu.csr.mip = read_u32(&mut r)?;
    cpu.csr.hw_mip = read_u32(&mut r)?;
    cpu.csr.sw_mip = read_u32(&mut r)?;
    cpu.csr.stvec = read_u32(&mut r)?;
    cpu.csr.scounteren = read_u32(&mut r)?;
    cpu.csr.sscratch = read_u32(&mut r)?;
    cpu.csr.sepc = read_u32(&mut r)?;
    cpu.csr.scause = read_u32(&mut r)?;
    cpu.csr.stval = read_u32(&mut r)?;
    cpu.csr.satp = read_u32(&mut r)?;
    cpu.csr.menvcfg = read_u32(&mut r)?;
    cpu.csr.menvcfgh = read_u32(&mut r)?;
    cpu.csr.tselect = read_u32(&mut r)?;
    cpu.csr.stimecmp = read_u64(&mut r)?;
    for i in 0..NUM_TRIGGERS {
        cpu.csr.tdata1[i] = read_u32(&mut r)?;
        cpu.csr.tdata2[i] = read_u32(&mut r)?;
        cpu.csr.tdata3[i] = read_u32(&mut r)?;
    }
    cpu.csr.update_triggers_enabled();

    // PMP
    cpu.csr.pmp.strict_unconfigured = read_u8(&mut r)? != 0;
    let mut cfg = [0u8; NUM_PMP];
    r.read_exact(&mut cfg)?;
    cpu.csr.pmp.cfg = cfg;
    for slot in &mut cpu.csr.pmp.addr {
        *slot = read_u32(&mut r)?;
    }
    cpu.csr.pmp.refresh_configured();

    // CLINT
    cpu.bus.clint.msip = read_u32(&mut r)?;
    cpu.bus.clint.mtime = read_u64(&mut r)?;
    cpu.bus.clint.mtimecmp = read_u64(&mut r)?;

    // PLIC
    let mut prios = [0u32; 32];
    for slot in &mut prios {
        *slot = read_u32(&mut r)?;
    }
    let pending = read_u32(&mut r)?;
    let claimed = read_u32(&mut r)?;
    let en0 = read_u32(&mut r)?;
    let en1 = read_u32(&mut r)?;
    let th0 = read_u32(&mut r)?;
    let th1 = read_u32(&mut r)?;
    cpu.bus
        .plic
        .restore_raw(prios, pending, claimed, [en0, en1], [th0, th1]);

    // Goldfish RTC
    cpu.bus.rtc.offset_ns = read_i64(&mut r)?;
    cpu.bus.rtc.alarm_ns = read_u64(&mut r)?;
    cpu.bus.rtc.alarm_armed = read_u8(&mut r)? != 0;
    cpu.bus.rtc.irq_enabled = read_u8(&mut r)? != 0;
    cpu.bus.rtc.irq_status = read_u8(&mut r)? != 0;

    // UART
    let mut ub = [0u8; 9];
    r.read_exact(&mut ub)?;
    let rx_opt = if ub[7] != 0 { Some(ub[8]) } else { None };
    cpu.bus
        .uart
        .restore_raw(ub[0], ub[1] != 0, ub[2], ub[3], ub[4], ub[5], ub[6], rx_opt);

    // VirtIO MMIO states
    read_virtio_mmio(&mut r, &mut cpu.bus.virtio.mmio)?;
    read_virtio_mmio(&mut r, &mut cpu.bus.virtio_rng.mmio)?;
    read_virtio_mmio(&mut r, &mut cpu.bus.virtio_9p.mmio)?;

    // RAM
    let ram_len = read_u64(&mut r)? as usize;
    cpu.bus.ram.resize(ram_len, 0);
    r.read_exact(&mut cpu.bus.ram)?;

    cpu.mmu.flush_all();
    cpu.bus.invalidate_icache_all();
    cpu.bus.sync_irqs(false);
    Ok(())
}

fn machine_to_u8(m: MachineKind) -> u8 {
    match m {
        MachineKind::Mini => 0,
        MachineKind::Virt => 1,
    }
}

fn write_virtio_mmio<W: Write>(w: &mut W, m: &VirtioMmio) -> io::Result<()> {
    write_u32(w, m.device_features_sel)?;
    write_u32(w, m.driver_features[0])?;
    write_u32(w, m.driver_features[1])?;
    write_u32(w, m.driver_features_sel)?;
    write_u32(w, m.queue_sel)?;
    write_u32(w, m.queue_num)?;
    write_u32(w, m.queue_ready)?;
    write_u64(w, m.queue_desc)?;
    write_u64(w, m.queue_avail)?;
    write_u64(w, m.queue_used)?;
    write_u16(w, m.last_avail_idx)?;
    write_u32(w, m.status)?;
    write_u32(w, m.interrupt_status)?;
    Ok(())
}

fn read_virtio_mmio<R: Read>(r: &mut R, m: &mut VirtioMmio) -> io::Result<()> {
    m.device_features_sel = read_u32(r)?;
    m.driver_features[0] = read_u32(r)?;
    m.driver_features[1] = read_u32(r)?;
    m.driver_features_sel = read_u32(r)?;
    m.queue_sel = read_u32(r)?;
    m.queue_num = read_u32(r)?;
    m.queue_ready = read_u32(r)?;
    m.queue_desc = read_u64(r)?;
    m.queue_avail = read_u64(r)?;
    m.queue_used = read_u64(r)?;
    m.last_avail_idx = read_u16(r)?;
    m.status = read_u32(r)?;
    m.interrupt_status = read_u32(r)?;
    Ok(())
}

fn write_u8<W: Write>(w: &mut W, v: u8) -> io::Result<()> {
    w.write_all(&[v])
}
fn write_u16<W: Write>(w: &mut W, v: u16) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}
fn write_u32<W: Write>(w: &mut W, v: u32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}
fn write_u64<W: Write>(w: &mut W, v: u64) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}
fn write_i64<W: Write>(w: &mut W, v: i64) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn read_u8<R: Read>(r: &mut R) -> io::Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}
fn read_u16<R: Read>(r: &mut R) -> io::Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}
fn read_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn read_u64<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
fn read_i64<R: Read>(r: &mut R) -> io::Result<i64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(i64::from_le_bytes(b))
}
