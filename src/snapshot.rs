//! Deterministic binary VM snapshot save and restore (`FVSNAP01`, `FVSNAP02`, `FVSNAP03`).

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::bus::{Bus, MachineKind};
use crate::clint::MAX_HARTS;
use crate::cpu::{Cpu, Hart, Machine};
use crate::cpu64::{Hart64, Machine64};
use crate::csr::NUM_TRIGGERS;
use crate::csr64::{MISA_BIT_C, MISA_BIT_D, MISA_BIT_F};
use crate::plic::MAX_PLIC_CONTEXTS;
use crate::pmp::NUM_PMP;
use crate::virtq::{VirtioMmio, VirtioMmioMulti};

const SNAPSHOT_MAGIC_V1: &[u8; 8] = b"FVSNAP01";
const SNAPSHOT_MAGIC_V2: &[u8; 8] = b"FVSNAP02";
const SNAPSHOT_MAGIC_V3: &[u8; 8] = b"FVSNAP03";
const SNAPSHOT_MAGIC_V4: &[u8; 8] = b"FVSNAP04";

/// Returns `true` if `path` begins with `FVSNAP04` (an RV64 `Machine64` snapshot).
pub fn is_rv64_snapshot<P: AsRef<Path>>(path: P) -> bool {
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic).is_ok() && &magic == SNAPSHOT_MAGIC_V4
}

/// Serializes a single-hart `Cpu` into `path` using `FVSNAP02`.
pub fn save_snapshot<P: AsRef<Path>>(cpu: &Cpu, path: P) -> io::Result<()> {
    save_harts_snapshot(std::slice::from_ref(&cpu.hart), &cpu.bus, path, false)
}

/// Serializes an SMP `Machine` (1..=8 harts + shared bus) into `path` using `FVSNAP03`.
pub fn save_machine_snapshot<P: AsRef<Path>>(machine: &Machine, path: P) -> io::Result<()> {
    save_harts_snapshot(&machine.harts, &machine.bus, path, true)
}

/// Serializes an SMP `Machine` into an in-memory `FVSNAP03` byte vector (used by Web UI download).
pub fn encode_machine_snapshot(machine: &Machine) -> io::Result<Vec<u8>> {
    let mut out = Vec::with_capacity(machine.bus.ram.len() + 4096);
    save_harts_snapshot_to(&machine.harts, &machine.bus, &mut out, true)?;
    Ok(out)
}

fn save_harts_snapshot<P: AsRef<Path>>(
    harts: &[Hart],
    bus: &Bus,
    path: P,
    force_v3: bool,
) -> io::Result<()> {
    let file = File::create(path)?;
    let w = BufWriter::new(file);
    save_harts_snapshot_to(harts, bus, w, force_v3)
}

fn save_harts_snapshot_to<W: Write>(
    harts: &[Hart],
    bus: &Bus,
    mut w: W,
    force_v3: bool,
) -> io::Result<()> {
    let is_v3 = force_v3 || harts.len() > 1;

    if is_v3 {
        w.write_all(SNAPSHOT_MAGIC_V3)?;
        write_u8(&mut w, machine_to_u8(bus.machine))?;
        write_u8(&mut w, bus.strict_align as u8)?;
        write_u8(&mut w, harts.len() as u8)?;
        for hart in harts {
            write_hart(&mut w, hart, true)?;
        }

        write_clint_plic_full(&mut w, bus)?;
    } else {
        let hart = &harts[0];
        w.write_all(SNAPSHOT_MAGIC_V2)?;
        write_u8(&mut w, machine_to_u8(bus.machine))?;
        write_hart_legacy_flags(&mut w, hart, bus)?;
        write_hart(&mut w, hart, false)?;

        // CLINT (single-hart legacy layout)
        write_u32(&mut w, bus.clint.msips[0])?;
        write_u64(&mut w, bus.clint.mtime)?;
        write_u64(&mut w, bus.clint.mtimecmps[0])?;

        // PLIC (2 contexts)
        let (prios, pending, claimed, enable, threshold) = bus.plic.snapshot_raw();
        for p in prios {
            write_u32(&mut w, p)?;
        }
        write_u32(&mut w, pending)?;
        write_u32(&mut w, claimed)?;
        write_u32(&mut w, enable[0])?;
        write_u32(&mut w, enable[1])?;
        write_u32(&mut w, threshold[0])?;
        write_u32(&mut w, threshold[1])?;
    }

    write_tail_devices_and_ram(w, bus, is_v3)
}

/// Serializes an RV64 `Machine64` (`1..=8` harts + shared bus) into `path` using `FVSNAP04`.
pub fn save_machine64_snapshot<P: AsRef<Path>>(machine: &Machine64, path: P) -> io::Result<()> {
    let file = File::create(path)?;
    save_harts64_snapshot_to(&machine.harts, &machine.bus, BufWriter::new(file))
}

/// Serializes an RV64 `Machine64` into an in-memory `FVSNAP04` byte vector.
pub fn encode_machine64_snapshot(machine: &Machine64) -> io::Result<Vec<u8>> {
    let mut out = Vec::with_capacity(machine.bus.ram.len() + 4096);
    save_harts64_snapshot_to(&machine.harts, &machine.bus, &mut out)?;
    Ok(out)
}

/// Restores an RV64 `Machine64` from `path` (`FVSNAP04`).
pub fn load_machine64_snapshot<P: AsRef<Path>>(machine: &mut Machine64, path: P) -> io::Result<()> {
    let file = File::open(path)?;
    load_machine64_snapshot_from(machine, BufReader::new(file))
}

/// Restores an RV64 `Machine64` from an in-memory `FVSNAP04` reader.
pub fn load_machine64_snapshot_from<R: Read>(machine: &mut Machine64, mut r: R) -> io::Result<()> {
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != SNAPSHOT_MAGIC_V4 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Invalid RV64 snapshot magic (expected FVSNAP04)",
        ));
    }
    machine.bus.machine = match read_u8(&mut r)? {
        1 => MachineKind::Virt,
        _ => MachineKind::Mini,
    };
    machine.bus.strict_align = read_u8(&mut r)? != 0;
    let smp_raw = read_u8(&mut r)? as usize;
    if smp_raw == 0 || smp_raw > MAX_HARTS {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Invalid RV64 snapshot smp_count: {smp_raw}"),
        ));
    }
    let smp_count = smp_raw;
    machine.bus.smp_reservations = [None; MAX_HARTS];
    machine.bus.smp_res_mask = 0;
    machine.bus.smp_reservations64 = [None; MAX_HARTS];
    machine.bus.smp_res64_mask = 0;
    machine.harts.clear();
    for id in 0..smp_count {
        let mut hart = Hart64::new(id);
        read_hart64(&mut r, &mut hart)?;
        if let Some(res) = hart.reservation {
            machine.bus.set_hart_reservation64(id, res.0);
        }
        machine.harts.push(hart);
    }
    read_clint_plic_full(&mut r, &mut machine.bus)?;
    read_tail_devices_and_ram(&mut r, &mut machine.bus, true)?;
    for hart in &mut machine.harts {
        hart.mmu.flush_all();
    }
    machine.bus.invalidate_icache_all();
    machine.bus.sync_irqs(false);
    Ok(())
}

fn save_harts64_snapshot_to<W: Write>(harts: &[Hart64], bus: &Bus, mut w: W) -> io::Result<()> {
    w.write_all(SNAPSHOT_MAGIC_V4)?;
    write_u8(&mut w, machine_to_u8(bus.machine))?;
    write_u8(&mut w, bus.strict_align as u8)?;
    write_u8(&mut w, harts.len() as u8)?;
    for hart in harts {
        write_hart64(&mut w, hart)?;
    }
    write_clint_plic_full(&mut w, bus)?;
    write_tail_devices_and_ram(&mut w, bus, true)
}

fn write_clint_plic_full<W: Write>(w: &mut W, bus: &Bus) -> io::Result<()> {
    for &msip in &bus.clint.msips {
        write_u32(w, msip)?;
    }
    write_u64(w, bus.clint.mtime)?;
    for &cmp in &bus.clint.mtimecmps {
        write_u64(w, cmp)?;
    }
    let (prios, pending, claimed, enable, threshold) = bus.plic.snapshot_raw();
    for p in prios {
        write_u32(w, p)?;
    }
    write_u32(w, pending)?;
    write_u32(w, claimed)?;
    for e in enable {
        write_u32(w, e)?;
    }
    for t in threshold {
        write_u32(w, t)?;
    }
    Ok(())
}

fn read_clint_plic_full<R: Read>(r: &mut R, bus: &mut Bus) -> io::Result<()> {
    for msip in &mut bus.clint.msips {
        *msip = read_u32(r)?;
    }
    bus.clint.mtime = read_u64(r)?;
    for cmp in &mut bus.clint.mtimecmps {
        *cmp = read_u64(r)?;
    }
    let mut prios = [0u32; 32];
    for slot in &mut prios {
        *slot = read_u32(r)?;
    }
    let pending = read_u32(r)?;
    let claimed = read_u32(r)?;
    let mut enable = [0u32; MAX_PLIC_CONTEXTS];
    for slot in &mut enable {
        *slot = read_u32(r)?;
    }
    let mut threshold = [0u32; MAX_PLIC_CONTEXTS];
    for slot in &mut threshold {
        *slot = read_u32(r)?;
    }
    bus.plic
        .restore_raw(prios, pending, claimed, enable, threshold);
    Ok(())
}

fn write_tail_devices_and_ram<W: Write>(mut w: W, bus: &Bus, include_net: bool) -> io::Result<()> {
    write_i64(&mut w, bus.rtc.offset_ns)?;
    write_u64(&mut w, bus.rtc.alarm_ns)?;
    write_u8(&mut w, bus.rtc.alarm_armed as u8)?;
    write_u8(&mut w, bus.rtc.irq_enabled as u8)?;
    write_u8(&mut w, bus.rtc.irq_status as u8)?;

    let (ier, thre, lcr, mcr, scr, dll, dlm, rx_byte) = bus.uart.snapshot_raw();
    w.write_all(&[ier, thre as u8, lcr, mcr, scr, dll, dlm])?;
    match rx_byte {
        Some(b) => w.write_all(&[1, b])?,
        None => w.write_all(&[0, 0])?,
    }

    write_virtio_mmio(&mut w, &bus.virtio.mmio)?;
    write_virtio_mmio(&mut w, &bus.virtio_rng.mmio)?;
    write_virtio_mmio(&mut w, &bus.virtio_9p.mmio)?;
    if include_net {
        write_virtio_multi(&mut w, &bus.virtio_net.mmio)?;
    }

    write_u64(&mut w, bus.ram.len() as u64)?;
    w.write_all(&bus.ram)?;
    w.flush()
}

fn read_tail_devices_and_ram<R: Read>(
    mut r: R,
    bus: &mut Bus,
    include_net: bool,
) -> io::Result<()> {
    bus.rtc.offset_ns = read_i64(&mut r)?;
    bus.rtc.alarm_ns = read_u64(&mut r)?;
    bus.rtc.alarm_armed = read_u8(&mut r)? != 0;
    bus.rtc.irq_enabled = read_u8(&mut r)? != 0;
    bus.rtc.irq_status = read_u8(&mut r)? != 0;

    let mut ub = [0u8; 9];
    r.read_exact(&mut ub)?;
    let rx_opt = if ub[7] != 0 { Some(ub[8]) } else { None };
    bus.uart
        .restore_raw(ub[0], ub[1] != 0, ub[2], ub[3], ub[4], ub[5], ub[6], rx_opt);

    read_virtio_mmio(&mut r, &mut bus.virtio.mmio)?;
    read_virtio_mmio(&mut r, &mut bus.virtio_rng.mmio)?;
    read_virtio_mmio(&mut r, &mut bus.virtio_9p.mmio)?;
    if include_net {
        read_virtio_multi(&mut r, &mut bus.virtio_net.mmio)?;
    }

    let ram_len_u64 = read_u64(&mut r)?;
    const MAX_SNAPSHOT_RAM: u64 = 2 * 1024 * 1024 * 1024;
    if ram_len_u64 > MAX_SNAPSHOT_RAM {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Snapshot RAM length exceeds 2 GiB limit: {ram_len_u64}"),
        ));
    }
    let ram_len = ram_len_u64 as usize;
    bus.resize_ram_metadata(ram_len);
    bus.dirty_bitmap.fill(0);
    r.read_exact(&mut bus.ram)
}

fn write_hart64<W: Write>(w: &mut W, hart: &Hart64) -> io::Result<()> {
    write_u8(w, hart.priv_mode)?;
    write_u8(w, hart.wfi as u8)?;
    write_u8(w, hart.halted as u8)?;
    write_u8(w, ((hart.csr.misa & MISA_BIT_C) != 0) as u8)?;
    write_u8(w, hart.enable_b as u8)?;
    write_u8(w, hart.enable_zicond as u8)?;
    write_u8(w, ((hart.csr.misa & MISA_BIT_F) != 0) as u8)?;
    write_u8(w, ((hart.csr.misa & MISA_BIT_D) != 0) as u8)?;

    write_u64(w, hart.pc)?;
    for &r in &hart.regs {
        write_u64(w, r)?;
    }
    for &f in &hart.fprs {
        write_u64(w, f)?;
    }
    write_u32(w, hart.csr.fcsr)?;

    match hart.reservation {
        Some((pa, dw)) => {
            write_u8(w, 1)?;
            write_u64(w, pa)?;
            write_u8(w, dw as u8)?;
        }
        None => {
            write_u8(w, 0)?;
            write_u64(w, 0)?;
            write_u8(w, 0)?;
        }
    }

    let c = &hart.csr;
    write_u64(w, c.mstatus)?;
    write_u64(w, c.misa)?;
    write_u64(w, c.medeleg)?;
    write_u64(w, c.mideleg)?;
    write_u64(w, c.mie)?;
    write_u64(w, c.mtvec)?;
    write_u64(w, c.mcounteren)?;
    write_u64(w, c.mcountinhibit)?;
    write_u64(w, c.mscratch)?;
    write_u64(w, c.mepc)?;
    write_u64(w, c.mcause)?;
    write_u64(w, c.mtval)?;
    write_u64(w, c.mip)?;
    write_u64(w, c.menvcfg)?;
    write_u8(w, c.hw_seip as u8)?;
    write_u64(w, c.stvec)?;
    write_u64(w, c.scounteren)?;
    write_u64(w, c.sscratch)?;
    write_u64(w, c.sepc)?;
    write_u64(w, c.scause)?;
    write_u64(w, c.stval)?;
    write_u64(w, c.satp)?;
    write_u64(w, c.stimecmp)?;
    write_u32(w, c.tselect)?;
    for idx in 0..NUM_TRIGGERS {
        write_u64(w, c.tdata1[idx])?;
        write_u64(w, c.tdata2[idx])?;
        write_u64(w, c.tdata3[idx])?;
    }
    write_u64(w, c.mhartid)?;
    write_u64(w, c.mcycle)?;
    write_u64(w, c.minstret)?;
    write_u64(w, c.clint_mtime)?;
    write_u64(w, c.custom_reg)?;
    write_u8(w, c.pmp.strict_unconfigured as u8)?;
    w.write_all(&c.pmp.cfg)?;
    for &addr in &c.pmp.addr {
        write_u32(w, addr)?;
    }
    Ok(())
}

fn read_hart64<R: Read>(r: &mut R, hart: &mut Hart64) -> io::Result<()> {
    hart.priv_mode = read_u8(r)?;
    hart.wfi = read_u8(r)? != 0;
    hart.halted = read_u8(r)? != 0;
    let en_c = read_u8(r)? != 0;
    let en_b = read_u8(r)? != 0;
    let en_z = read_u8(r)? != 0;
    let en_f = read_u8(r)? != 0;
    let en_d = read_u8(r)? != 0;
    hart.set_enable_c(en_c);
    hart.set_enable_f(en_f);
    hart.set_enable_d(en_d);
    hart.set_enable_b(en_b);
    hart.set_enable_zicond(en_z);

    hart.pc = read_u64(r)?;
    for slot in &mut hart.regs {
        *slot = read_u64(r)?;
    }
    hart.regs[0] = 0;
    for slot in &mut hart.fprs {
        *slot = read_u64(r)?;
    }
    hart.csr.fcsr = read_u32(r)?;

    let has_res = read_u8(r)? != 0;
    let res_pa = read_u64(r)?;
    let res_dw = read_u8(r)? != 0;
    hart.reservation = if has_res {
        Some((res_pa, res_dw))
    } else {
        None
    };

    let c = &mut hart.csr;
    c.mstatus = read_u64(r)?;
    c.misa = read_u64(r)?;
    c.medeleg = read_u64(r)?;
    c.mideleg = read_u64(r)?;
    c.mie = read_u64(r)?;
    c.mtvec = read_u64(r)?;
    c.mcounteren = read_u64(r)?;
    c.mcountinhibit = read_u64(r)?;
    c.mscratch = read_u64(r)?;
    c.mepc = read_u64(r)?;
    c.mcause = read_u64(r)?;
    c.mtval = read_u64(r)?;
    c.mip = read_u64(r)?;
    c.menvcfg = read_u64(r)?;
    c.hw_seip = read_u8(r)? != 0;
    c.stvec = read_u64(r)?;
    c.scounteren = read_u64(r)?;
    c.sscratch = read_u64(r)?;
    c.sepc = read_u64(r)?;
    c.scause = read_u64(r)?;
    c.stval = read_u64(r)?;
    c.satp = read_u64(r)?;
    c.stimecmp = read_u64(r)?;
    c.tselect = read_u32(r)?;
    for idx in 0..NUM_TRIGGERS {
        c.tdata1[idx] = read_u64(r)?;
        c.tdata2[idx] = read_u64(r)?;
        c.tdata3[idx] = read_u64(r)?;
    }
    c.mhartid = read_u64(r)?;
    c.mcycle = read_u64(r)?;
    c.minstret = read_u64(r)?;
    c.clint_mtime = read_u64(r)?;
    c.custom_reg = read_u64(r)?;
    c.pmp.strict_unconfigured = read_u8(r)? != 0;
    let mut pmpcfg = [0u8; NUM_PMP];
    r.read_exact(&mut pmpcfg)?;
    c.pmp.cfg = pmpcfg;
    for slot in &mut c.pmp.addr {
        *slot = read_u32(r)?;
    }
    c.pmp.refresh_configured();
    Ok(())
}

/// Restores CPU, FPU, CSR, PMP, peripheral, and RAM state from `path` into a single-hart `Cpu`.
pub fn load_snapshot<P: AsRef<Path>>(cpu: &mut Cpu, path: P) -> io::Result<()> {
    let mut harts = vec![std::mem::take(&mut cpu.hart)];
    let res = load_harts_snapshot(&mut harts, &mut cpu.bus, path);
    if !harts.is_empty() {
        cpu.hart = harts.remove(0);
    }
    res?;
    if !harts.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Snapshot contains multiple harts; load into Machine with --smp instead",
        ));
    }
    Ok(())
}

/// Restores VM state from `path` (`FVSNAP01`/`02`/`03`) into an SMP `Machine`.
pub fn load_machine_snapshot<P: AsRef<Path>>(machine: &mut Machine, path: P) -> io::Result<()> {
    load_harts_snapshot(&mut machine.harts, &mut machine.bus, path)
}

/// Restores VM state from an in-memory reader (`FVSNAP01`/`02`/`03`) into an SMP `Machine`.
pub fn load_machine_snapshot_from<R: Read>(machine: &mut Machine, r: R) -> io::Result<()> {
    load_harts_snapshot_from(&mut machine.harts, &mut machine.bus, r)
}

fn load_harts_snapshot<P: AsRef<Path>>(
    harts: &mut Vec<Hart>,
    bus: &mut Bus,
    path: P,
) -> io::Result<()> {
    let file = File::open(path)?;
    let r = BufReader::new(file);
    load_harts_snapshot_from(harts, bus, r)
}

fn load_harts_snapshot_from<R: Read>(
    harts: &mut Vec<Hart>,
    bus: &mut Bus,
    mut r: R,
) -> io::Result<()> {
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    let version = match &magic {
        m if m == SNAPSHOT_MAGIC_V3 => 3u8,
        m if m == SNAPSHOT_MAGIC_V2 => 2u8,
        m if m == SNAPSHOT_MAGIC_V1 => 1u8,
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid snapshot magic (expected FVSNAP01, FVSNAP02, or FVSNAP03)",
            ));
        }
    };

    bus.machine = match read_u8(&mut r)? {
        1 => MachineKind::Virt,
        _ => MachineKind::Mini,
    };

    if version == 3 {
        bus.strict_align = read_u8(&mut r)? != 0;
        let smp_raw = read_u8(&mut r)? as usize;
        if smp_raw == 0 || smp_raw > MAX_HARTS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Invalid snapshot smp_count: {smp_raw}"),
            ));
        }
        let smp_count = smp_raw;
        bus.smp_reservations = [None; MAX_HARTS];
        bus.smp_res_mask = 0;
        bus.smp_reservations64 = [None; MAX_HARTS];
        bus.smp_res64_mask = 0;
        harts.clear();
        for id in 0..smp_count {
            let mut hart = Hart::new(id);
            read_hart(&mut r, &mut hart, true, true)?;
            if let Some(res) = hart.reservation {
                bus.set_hart_reservation(id, res);
            }
            harts.push(hart);
        }

        read_clint_plic_full(&mut r, bus)?;
    } else {
        let is_v2 = version == 2;
        harts.truncate(1);
        if harts.is_empty() {
            harts.push(Hart::new(0));
        }
        let hart = &mut harts[0];
        hart.hart_id = 0;
        hart.csr.mhartid = 0;

        read_hart_legacy_flags(&mut r, hart, bus, is_v2)?;
        read_hart(&mut r, hart, false, is_v2)?;
        if let Some(res) = hart.reservation {
            bus.set_hart_reservation(0, res);
        } else {
            bus.clear_hart_reservation(0);
        }

        bus.clint.msips = [0; MAX_HARTS];
        bus.clint.mtimecmps = [u64::MAX; MAX_HARTS];
        bus.clint.msips[0] = read_u32(&mut r)?;
        bus.clint.mtime = read_u64(&mut r)?;
        bus.clint.mtimecmps[0] = read_u64(&mut r)?;

        let mut prios = [0u32; 32];
        for slot in &mut prios {
            *slot = read_u32(&mut r)?;
        }
        let pending = read_u32(&mut r)?;
        let claimed = read_u32(&mut r)?;
        let mut enable = [0u32; MAX_PLIC_CONTEXTS];
        let mut threshold = [0u32; MAX_PLIC_CONTEXTS];
        enable[0] = read_u32(&mut r)?;
        enable[1] = read_u32(&mut r)?;
        threshold[0] = read_u32(&mut r)?;
        threshold[1] = read_u32(&mut r)?;
        bus.plic
            .restore_raw(prios, pending, claimed, enable, threshold);
    }

    read_tail_devices_and_ram(&mut r, bus, version == 3)?;

    for hart in harts.iter_mut() {
        hart.mmu.flush_all();
    }
    bus.invalidate_icache_all();
    bus.sync_irqs(false);
    Ok(())
}

fn write_hart_legacy_flags<W: Write>(w: &mut W, hart: &Hart, bus: &Bus) -> io::Result<()> {
    write_u8(w, hart.priv_mode)?;
    write_u8(w, hart.wfi as u8)?;
    write_u8(w, hart.halted as u8)?;
    write_u8(w, hart.enable_c as u8)?;
    write_u8(w, hart.enable_b as u8)?;
    write_u8(w, hart.enable_zicond as u8)?;
    write_u8(w, bus.strict_align as u8)?;
    write_u8(w, hart.enable_f as u8)?;
    write_u8(w, hart.enable_d as u8)
}

fn read_hart_legacy_flags<R: Read>(
    r: &mut R,
    hart: &mut Hart,
    bus: &mut Bus,
    is_v2: bool,
) -> io::Result<()> {
    hart.priv_mode = read_u8(r)?;
    hart.wfi = read_u8(r)? != 0;
    hart.halted = read_u8(r)? != 0;
    let en_c = read_u8(r)? != 0;
    let en_b = read_u8(r)? != 0;
    let en_z = read_u8(r)? != 0;
    bus.strict_align = read_u8(r)? != 0;
    let (en_f, en_d) = if is_v2 {
        (read_u8(r)? != 0, read_u8(r)? != 0)
    } else {
        (false, false)
    };
    hart.set_enable_c(en_c);
    hart.set_enable_f(en_f);
    hart.set_enable_d(en_d);
    hart.set_enable_b(en_b);
    hart.set_enable_zicond(en_z);
    Ok(())
}

fn write_hart<W: Write>(w: &mut W, hart: &Hart, include_flags: bool) -> io::Result<()> {
    if include_flags {
        write_u8(w, hart.priv_mode)?;
        write_u8(w, hart.wfi as u8)?;
        write_u8(w, hart.halted as u8)?;
        write_u8(w, hart.enable_c as u8)?;
        write_u8(w, hart.enable_b as u8)?;
        write_u8(w, hart.enable_zicond as u8)?;
        write_u8(w, hart.enable_f as u8)?;
        write_u8(w, hart.enable_d as u8)?;
    }

    write_u32(w, hart.pc)?;
    write_u64(w, hart.instret)?;
    for &r in &hart.regs {
        write_u32(w, r)?;
    }
    for &f in &hart.fprs {
        write_u64(w, f)?;
    }
    write_u32(w, hart.csr.fcsr)?;
    match hart.reservation {
        Some(res) => {
            write_u8(w, 1)?;
            write_u32(w, res)?;
        }
        None => {
            write_u8(w, 0)?;
            write_u32(w, 0)?;
        }
    }

    let c = &hart.csr;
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
        write_u32(w, val)?;
    }
    write_u64(w, c.stimecmp)?;
    for i in 0..NUM_TRIGGERS {
        write_u32(w, c.tdata1[i])?;
        write_u32(w, c.tdata2[i])?;
        write_u32(w, c.tdata3[i])?;
    }

    write_u8(w, c.pmp.strict_unconfigured as u8)?;
    w.write_all(&c.pmp.cfg)?;
    for &addr in &c.pmp.addr {
        write_u32(w, addr)?;
    }
    Ok(())
}

fn read_hart<R: Read>(
    r: &mut R,
    hart: &mut Hart,
    include_flags: bool,
    is_v2_or_v3: bool,
) -> io::Result<()> {
    if include_flags {
        hart.priv_mode = read_u8(r)?;
        hart.wfi = read_u8(r)? != 0;
        hart.halted = read_u8(r)? != 0;
        let en_c = read_u8(r)? != 0;
        let en_b = read_u8(r)? != 0;
        let en_z = read_u8(r)? != 0;
        let en_f = read_u8(r)? != 0;
        let en_d = read_u8(r)? != 0;
        hart.set_enable_c(en_c);
        hart.set_enable_f(en_f);
        hart.set_enable_d(en_d);
        hart.set_enable_b(en_b);
        hart.set_enable_zicond(en_z);
    }

    hart.pc = read_u32(r)?;
    hart.instret = read_u64(r)?;
    for slot in &mut hart.regs {
        *slot = read_u32(r)?;
    }
    hart.regs[0] = 0;
    if is_v2_or_v3 {
        for slot in &mut hart.fprs {
            *slot = read_u64(r)?;
        }
        hart.csr.fcsr = read_u32(r)?;
    }
    let has_res = read_u8(r)? != 0;
    let res_val = read_u32(r)?;
    hart.reservation = if has_res { Some(res_val) } else { None };

    hart.csr.mstatus = read_u32(r)?;
    hart.csr.misa = read_u32(r)?;
    hart.csr.medeleg = read_u32(r)?;
    hart.csr.mideleg = read_u32(r)?;
    hart.csr.mie = read_u32(r)?;
    hart.csr.mtvec = read_u32(r)?;
    hart.csr.mcounteren = read_u32(r)?;
    hart.csr.mcountinhibit = read_u32(r)?;
    hart.csr.mscratch = read_u32(r)?;
    hart.csr.mepc = read_u32(r)?;
    hart.csr.mcause = read_u32(r)?;
    hart.csr.mtval = read_u32(r)?;
    hart.csr.mip = read_u32(r)?;
    hart.csr.hw_mip = read_u32(r)?;
    hart.csr.sw_mip = read_u32(r)?;
    hart.csr.stvec = read_u32(r)?;
    hart.csr.scounteren = read_u32(r)?;
    hart.csr.sscratch = read_u32(r)?;
    hart.csr.sepc = read_u32(r)?;
    hart.csr.scause = read_u32(r)?;
    hart.csr.stval = read_u32(r)?;
    hart.csr.satp = read_u32(r)?;
    hart.csr.menvcfg = read_u32(r)?;
    hart.csr.menvcfgh = read_u32(r)?;
    hart.csr.tselect = read_u32(r)?;
    hart.csr.stimecmp = read_u64(r)?;
    for i in 0..NUM_TRIGGERS {
        hart.csr.tdata1[i] = read_u32(r)?;
        hart.csr.tdata2[i] = read_u32(r)?;
        hart.csr.tdata3[i] = read_u32(r)?;
    }
    hart.csr.update_triggers_enabled();

    hart.csr.pmp.strict_unconfigured = read_u8(r)? != 0;
    let mut cfg = [0u8; NUM_PMP];
    r.read_exact(&mut cfg)?;
    hart.csr.pmp.cfg = cfg;
    for slot in &mut hart.csr.pmp.addr {
        *slot = read_u32(r)?;
    }
    hart.csr.pmp.refresh_configured();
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

fn write_virtio_multi<W: Write, const N: usize>(
    w: &mut W,
    m: &VirtioMmioMulti<N>,
) -> io::Result<()> {
    write_u32(w, m.device_features_sel)?;
    write_u32(w, m.driver_features[0])?;
    write_u32(w, m.driver_features[1])?;
    write_u32(w, m.driver_features_sel)?;
    write_u32(w, m.queue_sel)?;
    write_u32(w, m.status)?;
    write_u32(w, m.interrupt_status)?;
    for q in &m.queues {
        write_u32(w, q.queue_num)?;
        write_u32(w, q.queue_ready)?;
        write_u64(w, q.queue_desc)?;
        write_u64(w, q.queue_avail)?;
        write_u64(w, q.queue_used)?;
        write_u16(w, q.last_avail_idx)?;
    }
    Ok(())
}

fn read_virtio_multi<R: Read, const N: usize>(
    r: &mut R,
    m: &mut VirtioMmioMulti<N>,
) -> io::Result<()> {
    m.device_features_sel = read_u32(r)?;
    m.driver_features[0] = read_u32(r)?;
    m.driver_features[1] = read_u32(r)?;
    m.driver_features_sel = read_u32(r)?;
    m.queue_sel = read_u32(r)?;
    m.status = read_u32(r)?;
    m.interrupt_status = read_u32(r)?;
    for q in &mut m.queues {
        q.queue_num = read_u32(r)?;
        q.queue_ready = read_u32(r)?;
        q.queue_desc = read_u64(r)?;
        q.queue_avail = read_u64(r)?;
        q.queue_used = read_u64(r)?;
        q.last_avail_idx = read_u16(r)?;
    }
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
