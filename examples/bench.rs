//! Reproducible cross-platform throughput & CoW snapshot microbenchmark.
//!
//! Run:
//!   cargo run --release --example bench
//!   cargo run --release --features jit --example bench

use std::time::Instant;

use ferris_v::bus::{Bus, RAM_BASE};
use ferris_v::cow_snap::CowSnapshot;
use ferris_v::cpu::Cpu;
use ferris_v::cpu64::Cpu64;
use ferris_v::uart::Uart8250;

fn enc_i(imm: i32, rs1: u32, f3: u32, rd: u32, opcode: u32) -> u32 {
    (((imm as u32) & 0xFFF) << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | opcode
}

fn enc_b(imm: i32, rs2: u32, rs1: u32, f3: u32) -> u32 {
    let u = imm as u32;
    let b12 = (u >> 12) & 1;
    let b10_5 = (u >> 5) & 0x3F;
    let b4_1 = (u >> 1) & 0xF;
    let b11 = (u >> 11) & 1;
    (b12 << 31)
        | (b10_5 << 25)
        | (rs2 << 20)
        | (rs1 << 15)
        | (f3 << 12)
        | (b4_1 << 8)
        | (b11 << 7)
        | 0x63
}

fn write_loop_prog(bus: &mut Bus, count: i32) {
    // Tight register ALU + conditional branch loop matching hot basic-block execution.
    // 0x00: li x5, count (using lui/addi or loop counter)
    // 0x00: addi x10, x10, 1
    // 0x04: addi x11, x10, 3
    // 0x08: xor  x12, x10, x11  -> encoded via xori/add for pure RV32I+RV64I symmetry
    // Wait: use 4-inst loop:
    // 0x00: addi x10, x10, 1
    // 0x04: addi x11, x11, 3
    // 0x08: addi x5, x5, -1
    // 0x0c: bne x5, x0, -12
    // 0x10: jal x0, 0
    let _ = count;
    let prog = [
        enc_i(1, 10, 0, 10, 0x13),
        enc_i(3, 11, 0, 11, 0x13),
        enc_i(-1, 5, 0, 5, 0x13),
        enc_b(-12, 0, 5, 1),
        0x0000_006F,
    ];
    for (i, w) in prog.iter().enumerate() {
        bus.write32(RAM_BASE + (i as u32) * 4, *w).unwrap();
    }
}

fn main() {
    let iters: u32 = 25_000_000; // 4 insts/iter = 100,000,000 instructions
    let steps = (iters as u64) * 4;
    let mode = if cfg!(feature = "jit") { "jit" } else { "safe" };

    // 1. RV32I tight loop
    let mut bus32 = Bus::with_ram_size(1024 * 1024, Uart8250::new_headless(None, None));
    write_loop_prog(&mut bus32, iters as i32);
    let mut cpu32 = Cpu::new(bus32);
    cpu32.regs[5] = iters;
    let t0 = Instant::now();
    let ran32 = cpu32.run_steps(steps);
    let d32 = t0.elapsed().as_secs_f64();
    let mips32 = (ran32 as f64) / d32 / 1e6;

    // 2. RV64I tight loop
    let mut bus64 = Bus::with_ram_size(1024 * 1024, Uart8250::new_headless(None, None));
    write_loop_prog(&mut bus64, iters as i32);
    let mut cpu64 = Cpu64::new(bus64);
    cpu64.regs[5] = iters as u64;
    let t1 = Instant::now();
    let ran64 = cpu64.run_steps(steps);
    let d64 = t1.elapsed().as_secs_f64();
    let mips64 = (ran64 as f64) / d64 / 1e6;

    // 3. CoW 4 KiB dirty-page snapshot reset latency (10,000 iterations)
    let mut bus_cow = Bus::with_ram_size(1024 * 1024, Uart8250::new_headless(None, None));
    bus_cow
        .write32(RAM_BASE, enc_i(42, 0, 0, 10, 0x13))
        .unwrap();
    let mut cpu_cow = Cpu::new(bus_cow);
    let snap = CowSnapshot::capture(&mut cpu_cow);
    let cow_iters = 10_000u64;
    let t2 = Instant::now();
    for k in 0..cow_iters {
        cpu_cow.bus.write32(RAM_BASE + 0x2000, k as u32).unwrap();
        cpu_cow.run_steps(1);
        let _ = snap.restore(&mut cpu_cow);
    }
    let cow_us = (t2.elapsed().as_secs_f64() * 1e6) / (cow_iters as f64);

    println!(
        "platform={}/{} mode={} rv32_mips={:.2} rv64_mips={:.2} cow_us_per_reset={:.2}",
        std::env::consts::OS,
        std::env::consts::ARCH,
        mode,
        mips32,
        mips64,
        cow_us
    );
}
