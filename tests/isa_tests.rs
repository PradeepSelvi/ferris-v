use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread;

use ferris_v::bus::{
    Bus, MachineKind, CLINT_BASE, PLIC_BASE, RAM_BASE, RTC_BASE, SIFIVE_TEST_BASE, SIMPLEFB_BASE,
    SYSCON_BASE, SYSCON_POWEROFF, SYSCON_REBOOT, UART_BASE, VIRTIO_9P_BASE, VIRTIO_BASE,
    VIRTIO_GPU_BASE, VIRTIO_INPUT_BASE, VIRTIO_NET_BASE, VIRTIO_RNG_BASE, VIRT_CLINT_BASE,
};
use ferris_v::cow_snap::{CowSnapshot, CowTimeline};
use ferris_v::cpu::{Cpu, Machine, PRIV_MACHINE, PRIV_SUPERVISOR, PRIV_USER};
use ferris_v::cpu64::{Cpu64, Machine64};
use ferris_v::csr::{
    addr as csr_addr, MCONTROL_EXEC, MCONTROL_LOAD, MENVCFGH_STCE, MIP_SEIP, MIP_STIP,
    MSTATUS_FS_DIRTY, MSTATUS_FS_MASK, MSTATUS_TSR, MSTATUS_TVM, MSTATUS_TW,
};
use ferris_v::csr64::{SATP64_MODE_SHIFT, SATP64_MODE_SV39, SATP64_MODE_SV48};
use ferris_v::decode;
use ferris_v::disasm;
use ferris_v::elf;
use ferris_v::ext::{CoverageMap, CustomDemoExt, OPCODE_CUSTOM0};
use ferris_v::fdt::{self, FdtConfig};
use ferris_v::fpu;
use ferris_v::fuzz::{FuzzConfig, FuzzOutcome, FuzzerEngine};
use ferris_v::gdb;
use ferris_v::gpu::{EV_KEY, EV_SYN};
use ferris_v::mmu::{AccessType, Mmu};
use ferris_v::pmp::Pmp;
use ferris_v::profile::CallProfiler;
use ferris_v::replay::{ReplayTape, TimeTravelEngine};
use ferris_v::rvc;
use ferris_v::slirp::{self, NetMode, GATEWAY_IP, GATEWAY_MAC, GUEST_IP, GUEST_MAC};
use ferris_v::snapshot;
use ferris_v::uart::Uart8250;
use ferris_v::ui;
use ferris_v::virtio::VirtioBlk;
use ferris_v::virtio_9p::Virtio9p;
use ferris_v::virtio_net::VirtioNet;
use ferris_v::virtio_rng::VirtioRng;

// --- Minimal RV32IMA Instruction Encoders for Self-Contained Tests ---

fn enc_r(funct7: u32, rs2: u32, rs1: u32, funct3: u32, rd: u32, opcode: u32) -> u32 {
    ((funct7 & 0x7F) << 25)
        | ((rs2 & 0x1F) << 20)
        | ((rs1 & 0x1F) << 15)
        | ((funct3 & 0x7) << 12)
        | ((rd & 0x1F) << 7)
        | (opcode & 0x7F)
}

fn enc_i(imm: i32, rs1: u32, funct3: u32, rd: u32, opcode: u32) -> u32 {
    (((imm as u32) & 0xFFF) << 20)
        | ((rs1 & 0x1F) << 15)
        | ((funct3 & 0x7) << 12)
        | ((rd & 0x1F) << 7)
        | (opcode & 0x7F)
}

fn enc_s(imm: i32, rs2: u32, rs1: u32, funct3: u32, opcode: u32) -> u32 {
    let u = (imm as u32) & 0xFFF;
    ((u >> 5) << 25)
        | ((rs2 & 0x1F) << 20)
        | ((rs1 & 0x1F) << 15)
        | ((funct3 & 0x7) << 12)
        | ((u & 0x1F) << 7)
        | (opcode & 0x7F)
}

fn enc_b(imm: i32, rs2: u32, rs1: u32, funct3: u32) -> u32 {
    let u = (imm as u32) & 0x1FFF;
    (((u >> 12) & 1) << 31)
        | (((u >> 5) & 0x3F) << 25)
        | ((rs2 & 0x1F) << 20)
        | ((rs1 & 0x1F) << 15)
        | ((funct3 & 0x7) << 12)
        | (((u >> 1) & 0xF) << 8)
        | (((u >> 11) & 1) << 7)
        | 0x63
}

fn enc_u(imm20: u32, rd: u32, opcode: u32) -> u32 {
    (imm20 & 0xFFFF_F000) | ((rd & 0x1F) << 7) | (opcode & 0x7F)
}

fn enc_j(imm: i32, rd: u32) -> u32 {
    let u = (imm as u32) & 0x1F_FFFF;
    (((u >> 20) & 1) << 31)
        | (((u >> 1) & 0x3FF) << 21)
        | (((u >> 11) & 1) << 20)
        | (((u >> 12) & 0xFF) << 12)
        | ((rd & 0x1F) << 7)
        | 0x6F
}

fn enc_amo(funct5: u32, rs2: u32, rs1: u32, rd: u32) -> u32 {
    ((funct5 & 0x1F) << 27)
        | ((rs2 & 0x1F) << 20)
        | ((rs1 & 0x1F) << 15)
        | (0x2 << 12)
        | ((rd & 0x1F) << 7)
        | 0x2F
}

fn enc_csr(csr: u32, rs1_or_uimm: u32, funct3: u32, rd: u32) -> u32 {
    ((csr & 0xFFF) << 20)
        | ((rs1_or_uimm & 0x1F) << 15)
        | ((funct3 & 0x7) << 12)
        | ((rd & 0x1F) << 7)
        | 0x73
}

fn make_cpu(program: &[u32]) -> (Cpu, Arc<Mutex<Vec<u8>>>) {
    let tx_buf = Arc::new(Mutex::new(Vec::new()));
    let uart = Uart8250::new_headless(None, Some(Arc::clone(&tx_buf)));
    let mut bus = Bus::with_ram_size(1024 * 1024, uart);
    let mut bytes = Vec::with_capacity(program.len() * 4);
    for &inst in program {
        bytes.extend_from_slice(&inst.to_le_bytes());
    }
    bus.load_bytes(RAM_BASE, &bytes).unwrap();
    (Cpu::new(bus), tx_buf)
}

#[test]
fn decode_immediates_and_fields() {
    // ADDI x5, x6, -17
    let ir_i = enc_i(-17, 6, 0, 5, 0x13);
    assert_eq!(decode::opcode(ir_i), 0x13);
    assert_eq!(decode::rd(ir_i), 5);
    assert_eq!(decode::rs1(ir_i), 6);
    assert_eq!(decode::funct3(ir_i), 0);
    assert_eq!(decode::imm_i(ir_i) as i32, -17);

    // SW x7, -256(x8)
    let ir_s = enc_s(-256, 7, 8, 2, 0x23);
    assert_eq!(decode::rs2(ir_s), 7);
    assert_eq!(decode::imm_s(ir_s) as i32, -256);

    // BEQ x1, x2, -128
    let ir_b = enc_b(-128, 2, 1, 0);
    assert_eq!(decode::imm_b(ir_b) as i32, -128);

    // LUI x3, 0xDEAD_C000
    let ir_u = enc_u(0xDEAD_C000, 3, 0x37);
    assert_eq!(decode::imm_u(ir_u), 0xDEAD_C000);

    // JAL x1, -4096
    let ir_j = enc_j(-4096, 1);
    assert_eq!(decode::imm_j(ir_j) as i32, -4096);
}

#[test]
fn rv32i_x0_wrapping_and_shifts() {
    let prog = [
        enc_i(123, 0, 0, 0, 0x13),     // ADDI x0, x0, 123 (must stay 0)
        enc_u(0x8000_0000, 1, 0x37),   // LUI x1, 0x80000000 (i32::MIN)
        enc_i(-1, 0, 0, 2, 0x13),      // ADDI x2, x0, -1
        enc_r(0x20, 2, 1, 0, 3, 0x33), // SUB x3, x1, x2 => 0x8000_0001
        enc_r(0x00, 2, 1, 0, 4, 0x33), // ADD x4, x1, x2 => 0x7FFF_FFFF (wrap)
        enc_i(33, 0, 0, 5, 0x13),      // ADDI x5, x0, 33 (shamt & 0x1F == 1)
        enc_r(0x20, 5, 1, 5, 6, 0x33), // SRA x6, x1, x5 => 0xC000_0000
        enc_r(0x00, 5, 1, 5, 7, 0x33), // SRL x7, x1, x5 => 0x4000_0000
    ];
    let (mut cpu, _) = make_cpu(&prog);
    cpu.run_steps(prog.len() as u64);

    assert_eq!(cpu.reg(0), 0);
    assert_eq!(cpu.reg(3), 0x8000_0001);
    assert_eq!(cpu.reg(4), 0x7FFF_FFFF);
    assert_eq!(cpu.reg(6), 0xC000_0000);
    assert_eq!(cpu.reg(7), 0x4000_0000);
}

#[test]
fn rv32i_branches_jumps_and_alignment() {
    let prog = [
        enc_u(0x8000_0000, 1, 0x37), // 0x00: x1 = i32::MIN
        enc_i(1, 0, 0, 2, 0x13),     // 0x04: x2 = 1
        enc_b(8, 2, 1, 0x4),         // 0x08: BLT x1, x2 -> jump +8 (0x10)
        enc_i(99, 0, 0, 10, 0x13),   // 0x0C: skipped
        enc_b(8, 1, 2, 0x7),         // 0x10: BGEU x2, x1 -> NOT taken (1 < 0x8000_0000)
        enc_i(42, 0, 0, 10, 0x13),   // 0x14: executed -> x10 = 42
        enc_j(8, 11),                // 0x18: JAL x11, +8 (to 0x20), x11 = 0x8000_001C
        enc_i(77, 0, 0, 10, 0x13),   // 0x1C: skipped
        enc_i(1, 11, 0, 12, 0x13),   // 0x20: x12 = 0x8000_001D (odd bit 0)
        enc_i(4, 12, 0, 13, 0x67), // 0x24: JALR x13, x12, 4 => (0x8000_0021 & !1)=0x8000_0020 (Wait: let's jump forward!)
    ];
    let (mut cpu, _) = make_cpu(&prog);
    cpu.run_steps(6);
    assert_eq!(cpu.reg(10), 42);
    assert_eq!(cpu.reg(11), RAM_BASE + 0x1C);

    // Test JALR clearing LSB & !1 without faulting when aligned to 4
    let prog2 = [
        enc_u(RAM_BASE, 1, 0x37),   // 0x00: x1 = 0x8000_0000
        enc_i(0x11, 1, 0, 1, 0x13), // 0x04: x1 = 0x8000_0011
        enc_i(0, 1, 0, 2, 0x67),    // 0x08: JALR x2, x1, 0 => target 0x8000_0010, x2 = 0x8000_000C
        enc_i(0, 0, 0, 0, 0x13),    // 0x0C: NOP
        enc_i(55, 0, 0, 3, 0x13),   // 0x10: x3 = 55
    ];
    let (mut cpu2, _) = make_cpu(&prog2);
    cpu2.run_steps(4);
    assert_eq!(cpu2.reg(2), RAM_BASE + 0x0C);
    assert_eq!(cpu2.reg(3), 55);
}

#[test]
fn rv32i_misaligned_taken_jump_traps_without_clobbering_rd() {
    let prog = [
        enc_u(RAM_BASE, 1, 0x37),          // 0x00: x1 = RAM_BASE
        enc_i(0x20, 1, 0, 1, 0x13),        // 0x04: x1 = trap_handler (RAM_BASE + 0x20)
        enc_csr(csr_addr::MTVEC, 1, 1, 0), // 0x08: CSRRW x0, mtvec, x1
        enc_i(0x77, 0, 0, 5, 0x13),        // 0x0C: x5 = 0x77
        enc_j(2, 5),                       // 0x10: JAL x5, +2 (misaligned!)
        0,
        0,
        0,
        // 0x20: trap handler
        enc_csr(csr_addr::MCAUSE, 0, 2, 6), // 0x20: CSRRS x6, mcause, x0
        enc_csr(csr_addr::MTVAL, 0, 2, 7),  // 0x24: CSRRS x7, mtval, x0
    ];
    let (mut cpu, _) = make_cpu(&prog);
    cpu.run_steps(7);

    assert_eq!(cpu.reg(5), 0x77); // rd was NOT overwritten by failed JAL
    assert_eq!(cpu.reg(6), 0); // mcause = 0 (InstructionAddressMisaligned)
    assert_eq!(cpu.reg(7), RAM_BASE + 0x12); // mtval = bad target PC
}

#[test]
fn rv32m_mul_div_rem_edge_cases() {
    let prog = [
        enc_u(0x8000_0000, 1, 0x37),    // x1 = i32::MIN (0x8000_0000)
        enc_i(-1, 0, 0, 2, 0x13),       // x2 = -1 (0xFFFF_FFFF)
        enc_i(0, 0, 0, 3, 0x13),        // x3 = 0
        enc_i(7, 0, 0, 4, 0x13),        // x4 = 7
        enc_r(0x01, 2, 1, 4, 10, 0x33), // DIV x10, i32::MIN, -1 => 0x8000_0000
        enc_r(0x01, 2, 1, 6, 11, 0x33), // REM x11, i32::MIN, -1 => 0
        enc_r(0x01, 3, 4, 4, 12, 0x33), // DIV x12, 7, 0 => -1 (0xFFFF_FFFF)
        enc_r(0x01, 3, 4, 5, 13, 0x33), // DIVU x13, 7, 0 => 0xFFFF_FFFF
        enc_r(0x01, 3, 4, 6, 14, 0x33), // REM x14, 7, 0 => 7
        enc_r(0x01, 3, 4, 7, 15, 0x33), // REMU x15, 7, 0 => 7
        enc_r(0x01, 2, 1, 1, 16, 0x33), // MULH x16, -2^31, -1 => 0
        enc_r(0x01, 2, 1, 2, 17, 0x33), // MULHSU x17, -2^31, 0xFFFF_FFFF => 0x8000_0000_8000_0000 >> 32 = 0x8000_0000
        enc_r(0x01, 2, 2, 3, 18, 0x33), // MULHU x18, 0xFFFF_FFFF, 0xFFFF_FFFF => 0xFFFF_FFFE
        enc_r(0x01, 4, 2, 0, 19, 0x33), // MUL x19, -1, 7 => -7 (0xFFFF_FFF9)
    ];
    let (mut cpu, _) = make_cpu(&prog);
    cpu.run_steps(prog.len() as u64);

    assert_eq!(cpu.reg(10), 0x8000_0000);
    assert_eq!(cpu.reg(11), 0);
    assert_eq!(cpu.reg(12), 0xFFFF_FFFF);
    assert_eq!(cpu.reg(13), 0xFFFF_FFFF);
    assert_eq!(cpu.reg(14), 7);
    assert_eq!(cpu.reg(15), 7);
    assert_eq!(cpu.reg(16), 0);
    assert_eq!(cpu.reg(17), 0x8000_0000);
    assert_eq!(cpu.reg(18), 0xFFFF_FFFE);
    assert_eq!(cpu.reg(19), (-7i32) as u32);
}

#[test]
fn rv32a_lr_sc_and_amo() {
    let data_addr = RAM_BASE + 0x100;
    let prog = [
        enc_u(data_addr, 1, 0x37), // x1 = data_addr (0x8000_0100)
        enc_i(10, 0, 0, 2, 0x13),  // x2 = 10
        enc_s(0, 2, 1, 2, 0x23),   // SW x2, 0(x1)
        enc_amo(0x02, 0, 1, 3),    // LR.W x3, (x1) => x3 = 10
        enc_i(20, 0, 0, 4, 0x13),  // x4 = 20
        enc_amo(0x03, 4, 1, 5),    // SC.W x5, x4, (x1) => x5 = 0 (success), mem = 20
        enc_amo(0x03, 2, 1, 6),    // SC.W x6, x2, (x1) => x6 = 1 (fail, reservation cleared)
        enc_amo(0x00, 3, 1, 7),    // AMOADD.W x7, x3, (x1) => x7 = 20, mem = 30
        enc_i(-5, 0, 0, 8, 0x13),  // x8 = -5
        enc_amo(0x10, 8, 1, 9),    // AMOMIN.W x9, x8, (x1) => x9 = 30, mem = -5
        enc_amo(0x1C, 3, 1, 10), // AMOMAXU.W x10, x3, (x1) => x10 = -5, mem = -5 (since (-5 as u32) > 10)
        enc_i(0, 1, 2, 11, 0x03), // LW x11, 0(x1)
    ];
    let (mut cpu, _) = make_cpu(&prog);
    cpu.run_steps(prog.len() as u64);

    assert_eq!(cpu.reg(3), 10);
    assert_eq!(cpu.reg(5), 0);
    assert_eq!(cpu.reg(6), 1);
    assert_eq!(cpu.reg(7), 20);
    assert_eq!(cpu.reg(9), 30);
    assert_eq!(cpu.reg(10), (-5i32) as u32);
    assert_eq!(cpu.reg(11), (-5i32) as u32);
}

#[test]
fn csr_permissions_wfi_and_timer_interrupt() {
    let prog = [
        // 0x00: read mhartid via CSRRS x1, mhartid, x0 (must succeed)
        enc_csr(csr_addr::MHARTID, 0, 2, 1),
        // 0x04: set mtvec to 0x8000_0040 | 1 (vectored mode!)
        enc_u(RAM_BASE, 2, 0x37),
        enc_i(0x41, 2, 0, 2, 0x13),
        enc_csr(csr_addr::MTVEC, 2, 1, 0),
        // 0x10: program CLINT mtimecmp = 50 (fires while idling in WFI)
        enc_u(CLINT_BASE + 0x4000, 3, 0x37),
        enc_i(50, 0, 0, 4, 0x13),
        enc_s(0, 4, 3, 2, 0x23), // SW mtimecmp_lo = 10
        enc_s(4, 0, 3, 2, 0x23), // SW mtimecmp_hi = 0
        // 0x20: enable MTIE (bit 7 = 0x80) in mie & MIE (bit 3 = 0x08) in mstatus
        enc_i(0x80, 0, 0, 4, 0x13),
        enc_csr(csr_addr::MIE, 4, 1, 0),
        enc_i(0x08, 0, 0, 4, 0x13),
        enc_csr(csr_addr::MSTATUS, 4, 1, 0),
        // 0x30: WFI (halt until timer interrupt fires)
        0x1050_0073,
        // 0x34: after MRET, read mtime via TIME CSR (0xC01) into x12 and poweroff
        enc_csr(csr_addr::TIME, 0, 2, 12), // 0x34
        enc_u(SYSCON_BASE, 13, 0x37),      // 0x38
        enc_u(0x5000, 14, 0x37),           // 0x3C
        enc_i(0x555, 14, 0, 14, 0x13),     // 0x40: x14 = 0x5555
        enc_s(0, 14, 13, 2, 0x23),         // 0x44: SW 0x5555 -> SYSCON_BASE
        0,
        0,
        0,
        0,
        0, // 0x48..0x58 padding
        // 0x5C = base(0x40) + 7 * 4 = vector slot for MachineTimerInterrupt (cause 7)
        enc_csr(csr_addr::MCAUSE, 0, 2, 10), // 0x5C: x10 = mcause (0x8000_0007)
        // Clear timer interrupt by writing mtimecmp_hi = -1
        enc_i(-1, 0, 0, 4, 0x13),
        enc_s(4, 4, 3, 2, 0x23),
        0x3020_0073, // MRET back to 0x34
    ];

    let (mut cpu, _) = make_cpu(&prog);
    cpu.run_steps(200);

    assert!(cpu.halted);
    assert_eq!(cpu.reg(1), 0);
    assert_eq!(cpu.reg(10), 0x8000_0007);
    assert!(cpu.reg(12) >= 50);
}

#[test]
fn uart_dlab_and_nonblocking_rx_and_syscon_reboot() {
    let (tx, rx) = mpsc::channel();
    let tx_buf = Arc::new(Mutex::new(Vec::new()));
    let uart = Uart8250::new_headless(Some(rx), Some(Arc::clone(&tx_buf)));
    let mut bus = Bus::with_ram_size(64 * 1024, uart);

    // Enable DLAB (LCR bit 7 = 0x80), write baud divisor bytes (must NOT print to TX buffer!)
    bus.write8(UART_BASE + 0x03, 0x80).unwrap();
    bus.write8(UART_BASE, 0x0C).unwrap();
    bus.write8(UART_BASE + 0x01, 0x00).unwrap();
    // Clear DLAB, write "Hi"
    bus.write8(UART_BASE + 0x03, 0x03).unwrap();
    bus.write8(UART_BASE, b'H').unwrap();
    bus.write8(UART_BASE, b'i').unwrap();

    assert_eq!(*tx_buf.lock().unwrap(), b"Hi");

    // LSR & IIR before RX
    assert_eq!(bus.read8(UART_BASE + 0x02).unwrap(), 0x01);
    assert_eq!(bus.read8(UART_BASE + 0x05).unwrap(), 0x60);
    tx.send(b'Z').unwrap();
    assert_eq!(bus.read8(UART_BASE + 0x02).unwrap(), 0x04);
    assert_eq!(bus.read8(UART_BASE + 0x05).unwrap(), 0x61);
    assert_eq!(bus.read8(UART_BASE).unwrap(), b'Z');
    assert_eq!(bus.read8(UART_BASE + 0x02).unwrap(), 0x01);
    assert_eq!(bus.read8(UART_BASE + 0x05).unwrap(), 0x60);

    // SYSCON reboot & poweroff
    bus.write32(SYSCON_BASE, SYSCON_REBOOT).unwrap();
    assert_eq!(bus.syscon_action, Some(ferris_v::bus::SysconAction::Reboot));
    bus.write32(SYSCON_BASE, SYSCON_POWEROFF).unwrap();
    assert_eq!(
        bus.syscon_action,
        Some(ferris_v::bus::SysconAction::PowerOff)
    );
}

#[test]
fn elf32_loader_and_tohost_termination() {
    // Construct a minimal valid ELF32 RISC-V binary in memory with 1 PT_LOAD segment,
    // a .symtab/.strtab containing `tohost` at 0x8000_0100, and code writing `1` to `tohost`.
    let code: [u32; 3] = [
        enc_u(RAM_BASE, 1, 0x37),    // LUI x1, 0x80000000
        enc_i(1, 0, 0, 2, 0x13),     // ADDI x2, x0, 1
        enc_s(0x100, 2, 1, 2, 0x23), // SW x2, 0x100(x1) -> tohost = 1
    ];
    let mut code_bytes = Vec::new();
    for &inst in &code {
        code_bytes.extend_from_slice(&inst.to_le_bytes());
    }

    let strtab = b"\0tohost\0";
    let mut symtab = Vec::new();
    // Sym 0: null
    symtab.extend_from_slice(&[0u8; 16]);
    // Sym 1: tohost at 0x8000_0100
    symtab.extend_from_slice(&1u32.to_le_bytes()); // st_name = 1
    symtab.extend_from_slice(&(RAM_BASE + 0x100).to_le_bytes()); // st_value
    symtab.extend_from_slice(&4u32.to_le_bytes()); // st_size
    symtab.extend_from_slice(&[0u8; 4]); // info, other, shndx

    let ehdr_size = 52u32;
    let phdr_size = 32u32;
    let seg_off = ehdr_size + phdr_size;
    let sym_off = seg_off + code_bytes.len() as u32;
    let str_off = sym_off + symtab.len() as u32;
    let shoff = str_off + strtab.len() as u32;

    let mut elf_bytes = vec![0u8; 52];
    elf_bytes[0..4].copy_from_slice(b"\x7FELF");
    elf_bytes[4] = 1; // ELFCLASS32
    elf_bytes[5] = 1; // ELFDATA2LSB
    elf_bytes[6] = 1; // EV_CURRENT
    elf_bytes[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    elf_bytes[18..20].copy_from_slice(&0xF3u16.to_le_bytes()); // EM_RISCV
    elf_bytes[20..24].copy_from_slice(&1u32.to_le_bytes());
    elf_bytes[24..28].copy_from_slice(&RAM_BASE.to_le_bytes()); // e_entry
    elf_bytes[28..32].copy_from_slice(&ehdr_size.to_le_bytes()); // e_phoff
    elf_bytes[32..36].copy_from_slice(&shoff.to_le_bytes()); // e_shoff
    elf_bytes[40..42].copy_from_slice(&52u16.to_le_bytes());
    elf_bytes[42..44].copy_from_slice(&32u16.to_le_bytes());
    elf_bytes[44..46].copy_from_slice(&1u16.to_le_bytes()); // e_phnum
    elf_bytes[46..48].copy_from_slice(&40u16.to_le_bytes());
    elf_bytes[48..50].copy_from_slice(&3u16.to_le_bytes()); // e_shnum (null, symtab, strtab)

    // Program header (PT_LOAD)
    elf_bytes.extend_from_slice(&1u32.to_le_bytes()); // p_type = PT_LOAD
    elf_bytes.extend_from_slice(&seg_off.to_le_bytes());
    elf_bytes.extend_from_slice(&RAM_BASE.to_le_bytes());
    elf_bytes.extend_from_slice(&RAM_BASE.to_le_bytes());
    elf_bytes.extend_from_slice(&(code_bytes.len() as u32).to_le_bytes());
    elf_bytes.extend_from_slice(&(code_bytes.len() as u32).to_le_bytes());
    elf_bytes.extend_from_slice(&5u32.to_le_bytes());
    elf_bytes.extend_from_slice(&4u32.to_le_bytes());

    elf_bytes.extend_from_slice(&code_bytes);
    elf_bytes.extend_from_slice(&symtab);
    elf_bytes.extend_from_slice(strtab);

    // Section 0: SHT_NULL
    elf_bytes.extend_from_slice(&[0u8; 40]);
    // Section 1: SHT_SYMTAB (type=2, link=2, entsize=16)
    let mut sh_sym = [0u8; 40];
    sh_sym[4..8].copy_from_slice(&2u32.to_le_bytes());
    sh_sym[16..20].copy_from_slice(&sym_off.to_le_bytes());
    sh_sym[20..24].copy_from_slice(&(symtab.len() as u32).to_le_bytes());
    sh_sym[24..28].copy_from_slice(&2u32.to_le_bytes());
    sh_sym[36..40].copy_from_slice(&16u32.to_le_bytes());
    elf_bytes.extend_from_slice(&sh_sym);
    // Section 2: SHT_STRTAB (type=3)
    let mut sh_str = [0u8; 40];
    sh_str[4..8].copy_from_slice(&3u32.to_le_bytes());
    sh_str[16..20].copy_from_slice(&str_off.to_le_bytes());
    sh_str[20..24].copy_from_slice(&(strtab.len() as u32).to_le_bytes());
    elf_bytes.extend_from_slice(&sh_str);

    let mut uart = Uart8250::new_headless(None, None);
    uart.ui_quiet = true;
    let mut bus = Bus::with_ram_size(1024 * 1024, uart);
    let info = elf::load_elf(&mut bus, &elf_bytes).unwrap();
    assert_eq!(info.entry, RAM_BASE);
    assert_eq!(info.tohost_addr, Some(RAM_BASE + 0x100));

    bus.tohost_addr = info.tohost_addr;
    let mut cpu = Cpu::new(bus);
    cpu.pc = info.entry;
    cpu.run_steps(10);
    assert_eq!(cpu.bus.tohost_value, Some(1));
}

#[test]
fn umode_mret_ecall_and_strict_alignment_flag() {
    // Drop from M-mode into U-mode via MRET, run ECALL (cause 8), trap back to M-mode, poweroff.
    let prog = [
        enc_u(RAM_BASE, 1, 0x37),            // 0x00: x1 = RAM_BASE
        enc_i(0x20, 1, 0, 2, 0x13),          // 0x04: x2 = trap handler (0x8000_0020)
        enc_csr(csr_addr::MTVEC, 2, 1, 0),   // 0x08: mtvec = 0x8000_0020
        enc_i(0x14, 1, 0, 2, 0x13),          // 0x0C: x2 = U-mode entry (0x8000_0014)
        enc_csr(csr_addr::MEPC, 2, 1, 0),    // 0x10: mepc = 0x8000_0014
        enc_csr(csr_addr::MSTATUS, 0, 1, 0), // 0x14? Wait: MRET is at 0x14, U-mode at 0x18!
        0,
        0,
        0,
        0,
        0,
        0,
    ];
    let mut fixed = prog.to_vec();
    fixed[3] = enc_i(0x1C, 1, 0, 2, 0x13); // 0x0C: x2 = U-mode entry (0x8000_001C)
    fixed[4] = enc_csr(csr_addr::MEPC, 2, 1, 0); // 0x10: mepc = 0x8000_001C
    fixed[5] = enc_csr(csr_addr::MSTATUS, 0, 1, 0); // 0x14: mstatus = 0 (MPP=0 -> U-mode)
    fixed[6] = 0x3020_0073; // 0x18: MRET -> U-mode at 0x8000_001C
    fixed[7] = 0x0000_0073; // 0x1C: ECALL from U-mode -> mcause 8
                            // 0x20: M-mode trap handler
    fixed[8] = enc_csr(csr_addr::MCAUSE, 0, 2, 10); // 0x20: x10 = mcause (8)
    fixed[9] = enc_u(SYSCON_BASE, 11, 0x37); // 0x24
    fixed[10] = enc_u(0x5000, 12, 0x37); // 0x28
    fixed[11] = enc_i(0x555, 12, 0, 12, 0x13); // 0x2C
    fixed.push(enc_s(0, 12, 11, 2, 0x23)); // 0x30: SW 0x5555 -> SYSCON_BASE

    let (mut cpu, _) = make_cpu(&fixed);
    cpu.run_steps(50);

    assert!(cpu.halted);
    assert_eq!(cpu.reg(10), 8);

    // Check strict_align vs unaligned RAM behavior
    let uart = Uart8250::new_headless(None, None);
    let mut bus = Bus::with_ram_size(4096, uart);
    bus.write32(RAM_BASE + 1, 0x1122_3344).unwrap();
    assert_eq!(bus.read32(RAM_BASE + 1).unwrap(), 0x1122_3344);
    bus.strict_align = true;
    assert!(bus.read32(RAM_BASE + 1).is_err());
    assert!(bus.write16(RAM_BASE + 1, 0x1234).is_err());
}

#[test]
fn disassembler_formats_rv32ima_instructions() {
    assert_eq!(
        disasm::disassemble(enc_u(0x1234_5000, 10, 0x37), RAM_BASE),
        "lui a0, 0x12345"
    );
    assert_eq!(
        disasm::disassemble(enc_i(-5, 2, 0, 10, 0x13), RAM_BASE),
        "addi a0, sp, -5"
    );
    assert_eq!(
        disasm::disassemble(enc_r(0x01, 6, 5, 0, 10, 0x33), RAM_BASE),
        "mul a0, t0, t1"
    );
    assert_eq!(
        disasm::disassemble(enc_amo(0x02, 0, 5, 10), RAM_BASE),
        "lr.w a0, (t0)"
    );
    assert_eq!(
        disasm::disassemble(enc_csr(csr_addr::MSTATUS, 5, 1, 10), RAM_BASE),
        "csrrw a0, mstatus, t0"
    );
    assert_eq!(disasm::disassemble(0x0000_0073, RAM_BASE), "ecall");
    assert_eq!(disasm::disassemble(0x3020_0073, RAM_BASE), "mret");
    assert_eq!(disasm::disassemble(0x0000_100F, RAM_BASE), "fence.i");
    assert_eq!(
        disasm::disassemble(0x0000_0000, RAM_BASE),
        ".word 0x00000000"
    );
}

#[test]
fn decode_cache_invalidates_on_ram_write_and_fence_i() {
    let target_pc = RAM_BASE + 0x20;
    let new_inst = enc_i(99, 0, 0, 10, 0x13); // ADDI x10, x0, 99
    let prog = [
        enc_u(RAM_BASE, 1, 0x37), // 0x00: x1 = RAM_BASE
        enc_j(0x20 - 0x04, 0),    // 0x04: jump to 0x20 (warms decode cache)
        0,
        0,
        0,
        0,
        0,
        0,                         // 0x08..0x1C
        enc_i(11, 0, 0, 10, 0x13), // 0x20: ADDI x10, x0, 11 (patched later!)
        enc_i(1, 10, 0, 11, 0x13), // 0x24: ADDI x11, x10, 1 (returns 12 or 100)
        enc_b(8, 12, 11, 0x0),     // 0x28: if x11 == x12 (100), exit to 0x30
        // Patch 0x20 with new_inst, run fence.i, and jump back to 0x20
        enc_u(new_inst & 0xFFFF_F000, 3, 0x37), // 0x2C: load upper of new_inst? Wait: put in data word!
        0,
        0,
        0,
        0,
    ];
    let mut fixed = prog.to_vec();
    // Place new_inst at RAM_BASE + 0x60 and x12 = 100
    while fixed.len() <= 0x60 / 4 {
        fixed.push(0);
    }
    fixed[0x2C / 4] = enc_i(100, 0, 0, 12, 0x13); // 0x2C: x12 = 100
    fixed[0x30 / 4] = enc_i(0x60, 1, 2, 4, 0x03); // 0x30: LW x4, 0x60(x1)
    fixed[0x34 / 4] = enc_s(0x20, 4, 1, 2, 0x23); // 0x34: SW x4, 0x20(x1) -> overwrites 0x20!
    fixed[0x38 / 4] = 0x0000_100F; // 0x38: FENCE.I
    fixed[0x3C / 4] = enc_j(-(0x3C - 0x20), 0); // 0x3C: JAL x0, 0x20
                                                // Wait: 0x28 branches to +0x18 (0x40) when x11 == 100
    fixed[0x28 / 4] = enc_b(0x18, 12, 11, 0x0); // 0x28: BEQ x11, x12, +0x18 (0x40)
    fixed[0x40 / 4] = enc_u(SYSCON_BASE, 13, 0x37); // 0x40
    fixed[0x44 / 4] = enc_u(0x5000, 14, 0x37); // 0x44
    fixed[0x48 / 4] = enc_i(0x555, 14, 0, 14, 0x13); // 0x48
    fixed[0x4C / 4] = enc_s(0, 14, 13, 2, 0x23); // 0x4C: poweroff
    fixed[0x60 / 4] = new_inst;

    let (mut cpu, _) = make_cpu(&fixed);
    cpu.run_steps(100);

    assert!(cpu.halted);
    assert_eq!(cpu.reg(10), 99);
    assert_eq!(cpu.reg(11), 100);
    assert_eq!(cpu.bus.read32(target_pc).unwrap(), new_inst);
}

fn gdb_send(stream: &mut TcpStream, cmd: &str) -> String {
    let csum: u8 = cmd.bytes().fold(0u8, |a, b| a.wrapping_add(b));
    let pkt = format!("${cmd}#{csum:02x}");
    stream.write_all(pkt.as_bytes()).unwrap();
    stream.flush().unwrap();

    let mut b = [0u8; 1];
    // Read '+' ack
    loop {
        stream.read_exact(&mut b).unwrap();
        if b[0] == b'+' {
            break;
        }
    }
    // Read '$...#xx'
    loop {
        stream.read_exact(&mut b).unwrap();
        if b[0] == b'$' {
            break;
        }
    }
    let mut payload = Vec::new();
    loop {
        stream.read_exact(&mut b).unwrap();
        if b[0] == b'#' {
            break;
        }
        payload.push(b[0]);
    }
    let mut cbuf = [0u8; 2];
    stream.read_exact(&mut cbuf).unwrap();
    stream.write_all(b"+").unwrap();
    stream.flush().unwrap();
    String::from_utf8(payload).unwrap()
}

#[test]
fn gdb_rsp_breakpoints_step_and_memory() {
    let prog = [
        enc_i(42, 0, 0, 10, 0x13),     // 0x00: ADDI a0, x0, 42
        enc_i(8, 10, 0, 10, 0x13),     // 0x04: ADDI a0, a0, 8 => 50
        enc_u(SYSCON_BASE, 11, 0x37),  // 0x08
        enc_u(0x5000, 12, 0x37),       // 0x0C
        enc_i(0x555, 12, 0, 12, 0x13), // 0x10
        enc_s(0, 12, 11, 2, 0x23),     // 0x14: poweroff
    ];
    let (mut cpu, _) = make_cpu(&prog);

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();

    let server_thread = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        gdb::serve_stream(&mut cpu, stream).unwrap();
        cpu
    });

    let mut client = TcpStream::connect(addr).unwrap();
    assert_eq!(gdb_send(&mut client, "?"), "S05");
    assert!(gdb_send(&mut client, "qSupported").contains("qXfer:features:read+"));
    assert!(gdb_send(&mut client, "qXfer:features:read:target.xml:0,1000").contains("riscv:rv32"));
    assert_eq!(
        gdb_send(&mut client, &format!("Z0,{:x},4", RAM_BASE + 4)),
        "OK"
    );
    assert_eq!(gdb_send(&mut client, "c"), "S05");
    // Stopped before 0x8000_0004: a0 (reg 10 = 0x0a) should be 42 (0x2a -> "2a000000")
    assert_eq!(gdb_send(&mut client, "pa"), "2a000000");
    // Step 1 instruction (0x8000_0004): a0 becomes 50 (0x32 -> "32000000")
    assert_eq!(gdb_send(&mut client, "s"), "S05");
    assert_eq!(gdb_send(&mut client, "pa"), "32000000");
    // Read instruction bytes at RAM_BASE
    let mem_hex = gdb_send(&mut client, &format!("m{:x},4", RAM_BASE));
    assert_eq!(mem_hex.len(), 8);
    // Remove breakpoint and continue to SYSCON poweroff
    assert_eq!(
        gdb_send(&mut client, &format!("z0,{:x},4", RAM_BASE + 4)),
        "OK"
    );
    assert_eq!(gdb_send(&mut client, "c"), "W00");
    let csum: u8 = b'k'.wrapping_add(0);
    let _ = client.write_all(format!("$k#{csum:02x}").as_bytes());
    drop(client);

    let final_cpu = server_thread.join().unwrap();
    assert!(final_cpu.halted);
    assert_eq!(final_cpu.reg(10), 50);
}

#[test]
fn rvc_compressed_execution_and_cross_boundary_32bit_fetch() {
    // Mix 16-bit C instructions with a 32-bit instruction at a 2-byte aligned address (pc % 4 == 2).
    // 0x00: c.li a0, 10        (0x4529)
    // 0x02: addi a0, a0, 5     (32-bit across 0x02..0x06: 0x0055_0513)
    // 0x06: c.addi a0, 7       (0x051d) => a0 = 22
    // 0x08: c.jal +4 (0x0c)    (0x2011) => ra = 0x8000_000A, jump to 0x8000_000C
    // 0x0A: c.addi a0, 1       (0x0505) (skipped)
    // 0x0C: c.addi a0, 3       (0x050d) => a0 = 25
    // 0x0E: c.nop              (0x0001)
    // 0x10..0x20: SYSCON poweroff
    assert!(rvc::expand(0x0000).is_none()); // C.ADDI4SPN nzimm=0 is illegal

    let mut bytes = Vec::new();
    bytes.extend_from_slice(&0x4529u16.to_le_bytes()); // C.LI a0, 10
    bytes.extend_from_slice(&enc_i(5, 10, 0, 10, 0x13).to_le_bytes()); // ADDI a0, a0, 5 (at +2!)
    bytes.extend_from_slice(&0x051Du16.to_le_bytes()); // C.ADDI a0, 7
    bytes.extend_from_slice(&0x2011u16.to_le_bytes()); // C.JAL +4 (to +0x0C)
    bytes.extend_from_slice(&0x0505u16.to_le_bytes()); // C.ADDI a0, 1 (skipped)
    bytes.extend_from_slice(&0x050Du16.to_le_bytes()); // C.ADDI a0, 3
    bytes.extend_from_slice(&0x0001u16.to_le_bytes()); // C.NOP
    bytes.extend_from_slice(&enc_u(SYSCON_BASE, 11, 0x37).to_le_bytes());
    bytes.extend_from_slice(&enc_u(0x5000, 12, 0x37).to_le_bytes());
    bytes.extend_from_slice(&enc_i(0x555, 12, 0, 12, 0x13).to_le_bytes());
    bytes.extend_from_slice(&enc_s(0, 12, 11, 2, 0x23).to_le_bytes());

    let uart = Uart8250::new_headless(None, None);
    let mut bus = Bus::with_ram_size(64 * 1024, uart);
    bus.load_bytes(RAM_BASE, &bytes).unwrap();
    let mut cpu = Cpu::new(bus);
    cpu.set_enable_c(true);
    cpu.run_steps(50);

    assert!(cpu.halted);
    assert_eq!(cpu.reg(10), 25);
    assert_eq!(cpu.reg(1), RAM_BASE + 0x0A);
}

#[test]
fn plic_and_virtio_blk_read_write_roundtrip() {
    let mut uart = Uart8250::new_headless(None, None);
    uart.ui_quiet = true;
    let mut bus = Bus::with_ram_size(1024 * 1024, uart);
    let mut disk = vec![0u8; 4096];
    disk[512..516].copy_from_slice(b"BOOT");
    bus.virtio = VirtioBlk::with_disk(disk);

    // Check VirtIO discovery + capacity (4096 / 512 = 8 sectors)
    assert_eq!(bus.read32(VIRTIO_BASE).unwrap(), 0x7472_6976);
    assert_eq!(bus.read32(VIRTIO_BASE + 0x008).unwrap(), 2);
    assert_eq!(bus.read32(VIRTIO_BASE + 0x100).unwrap(), 8);

    // Configure PLIC context 1 (S-mode) for IRQ 1 with priority 3 > threshold 1
    bus.write32(PLIC_BASE + 4, 3).unwrap();
    bus.write32(PLIC_BASE + 0x2080, 1 << 1).unwrap();
    bus.write32(PLIC_BASE + 0x20_1000, 1).unwrap();

    // Set up split virtqueue (qsize = 4) at RAM_BASE + 0x1000
    let desc = RAM_BASE + 0x1000;
    let avail = RAM_BASE + 0x2000;
    let used = RAM_BASE + 0x3000;
    let hdr = RAM_BASE + 0x4000;
    let buf = RAM_BASE + 0x5000;
    let status = RAM_BASE + 0x6000;

    bus.write32(VIRTIO_BASE + 0x030, 0).unwrap();
    bus.write32(VIRTIO_BASE + 0x038, 4).unwrap();
    bus.write32(VIRTIO_BASE + 0x080, desc).unwrap();
    bus.write32(VIRTIO_BASE + 0x090, avail).unwrap();
    bus.write32(VIRTIO_BASE + 0x0A0, used).unwrap();
    bus.write32(VIRTIO_BASE + 0x044, 1).unwrap();

    // Build READ request for sector 1
    bus.write32(hdr, 0).unwrap(); // VIRTIO_BLK_T_IN
    bus.write32(hdr + 8, 1).unwrap(); // sector = 1
                                      // Desc 0: hdr (16B, NEXT=1)
    bus.write32(desc, hdr).unwrap();
    bus.write32(desc + 8, 16).unwrap();
    bus.write16(desc + 12, 1).unwrap();
    bus.write16(desc + 14, 1).unwrap();
    // Desc 1: buf (512B, WRITE=2 | NEXT=1)
    bus.write32(desc + 16, buf).unwrap();
    bus.write32(desc + 24, 512).unwrap();
    bus.write16(desc + 28, 3).unwrap();
    bus.write16(desc + 30, 2).unwrap();
    // Desc 2: status (1B, WRITE=2)
    bus.write32(desc + 32, status).unwrap();
    bus.write32(desc + 40, 1).unwrap();
    bus.write16(desc + 44, 2).unwrap();
    bus.write16(desc + 46, 0).unwrap();

    // Avail ring: idx = 1, ring[0] = 0
    bus.write16(avail + 4, 0).unwrap();
    bus.write16(avail + 2, 1).unwrap();
    bus.write32(VIRTIO_BASE + 0x050, 0).unwrap(); // QueueNotify

    assert_eq!(bus.read8(status).unwrap(), 0); // VIRTIO_BLK_S_OK
    assert!(!bus.virtio.dirty); // Read must not mark disk dirty
    assert_eq!(bus.read32(buf).unwrap(), u32::from_le_bytes(*b"BOOT"));
    assert_eq!(bus.read16(used + 2).unwrap(), 1);
    assert!(bus.plic.seip());
    assert_eq!(bus.read32(PLIC_BASE + 0x20_1004).unwrap(), 1); // Claim IRQ 1
    bus.write32(VIRTIO_BASE + 0x064, 1).unwrap(); // InterruptACK
    bus.write32(PLIC_BASE + 0x20_1004, 1).unwrap(); // Complete IRQ 1
    assert!(!bus.plic.seip());

    // Now test WRITE (VIRTIO_BLK_T_OUT = 1) to sector 2
    bus.write32(hdr, 1).unwrap();
    bus.write32(hdr + 8, 2).unwrap();
    bus.write32(buf, 0xCAFE_BABE).unwrap();
    bus.write16(desc + 28, 1).unwrap(); // driver-readable (NEXT=1, WRITE=0)
    bus.write16(avail + 6, 0).unwrap();
    bus.write16(avail + 2, 2).unwrap();
    bus.write32(VIRTIO_BASE + 0x050, 0).unwrap();
    assert_eq!(bus.read8(status).unwrap(), 0);
    assert!(bus.virtio.dirty);
    assert_eq!(
        &bus.virtio.disk_bytes()[1024..1028],
        &0xCAFE_BABEu32.to_le_bytes()
    );
}

#[test]
fn mcountinhibit_unaligned_icache_and_gdb_ebreak() {
    // 1. mcountinhibit bit 2 inhibits instret increment
    let prog = [
        enc_i(0x4, 0, 0, 1, 0x13),                 // ADDI x1, x0, 4
        enc_csr(csr_addr::MCOUNTINHIBIT, 1, 1, 0), // CSRRW mcountinhibit = 4 (IR inhibited)
        enc_i(1, 0, 0, 2, 0x13),                   // ADDI x2, x0, 1 (must NOT bump instret)
        enc_i(2, 0, 0, 3, 0x13),                   // ADDI x3, x0, 2 (must NOT bump instret)
        enc_csr(csr_addr::MCOUNTINHIBIT, 0, 1, 0), // CSRRW mcountinhibit = 0 (resume)
        enc_i(3, 0, 0, 4, 0x13),                   // ADDI x4, x0, 3 (bumps instret)
    ];
    let (mut cpu, _) = make_cpu(&prog);
    cpu.run_steps(6);
    assert_eq!(cpu.instret, 3); // insts 0, 4, 5 (inst 1 sets IR=1 before retirement)

    // 2. Unaligned write32 spanning halfword slots invalidates intermediate slot
    let mut cpu2 = Cpu::new(Bus::with_ram_size(4096, Uart8250::new_headless(None, None)));
    cpu2.set_enable_c(true);
    let c_li_5 = 0x4515u16; // C.LI a0, 5
    let c_li_9 = 0x4525u16; // C.LI a0, 9
    let bytes = [
        0x01u8,
        0x00, // 0x00: C.NOP
        (c_li_5 & 0xFF) as u8,
        (c_li_5 >> 8) as u8, // 0x02: C.LI a0, 5
        0x01,
        0x00, // 0x04: C.NOP
        0x01,
        0x00, // 0x06: C.NOP
    ];
    cpu2.bus.load_bytes(RAM_BASE, &bytes).unwrap();
    cpu2.run_steps(2); // warms slots at +0x00 and +0x02
    assert_eq!(cpu2.reg(10), 5);
    // Unaligned 4-byte write at RAM_BASE + 1 covers bytes 1,2,3,4 (middle halfword +0x02!)
    let packed = u32::from_le_bytes([0x00, (c_li_9 & 0xFF) as u8, (c_li_9 >> 8) as u8, 0x01]);
    cpu2.bus.write32(RAM_BASE + 1, packed).unwrap();
    cpu2.pc = RAM_BASE + 2;
    cpu2.step();
    assert_eq!(cpu2.reg(10), 9);

    // 3. GDB RSP pauses on guest EBREAK when mtvec == 0
    let ebreak_prog = [
        enc_i(7, 0, 0, 10, 0x13), // 0x00: ADDI a0, x0, 7
        0x0010_0073,              // 0x04: EBREAK
        enc_u(SYSCON_BASE, 11, 0x37),
        enc_u(0x5000, 12, 0x37),
        enc_i(0x555, 12, 0, 12, 0x13),
        enc_s(0, 12, 11, 2, 0x23),
    ];
    let (mut cpu3, _) = make_cpu(&ebreak_prog);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        gdb::serve_stream(&mut cpu3, stream).unwrap();
        cpu3
    });
    let mut cli = TcpStream::connect(addr).unwrap();
    assert_eq!(gdb_send(&mut cli, "c"), "S05");
    assert_eq!(gdb_send(&mut cli, "pa"), "07000000");
    assert_eq!(gdb_send(&mut cli, "p20"), "04000080"); // stopped at 0x8000_0004 (pc = reg 32 = 0x20)
    let _ = cli.write_all(b"$k#6b");
    drop(cli);
    let _ = srv.join().unwrap();
}

#[test]
fn virt_machine_uart_plic_irq_and_virtio_subword_and_tvm_tw_tsr() {
    // 1. Sub-word VirtIO config space reads + UART PLIC IRQ 10 + Virt machine CLINT/SiFive-test
    let (tx, rx) = mpsc::channel();
    let uart = Uart8250::new_headless(Some(rx), None);
    let mut bus = Bus::with_ram_size(64 * 1024, uart);
    bus.machine = MachineKind::Virt;
    bus.virtio = VirtioBlk::with_disk(vec![0u8; 4096]);

    // VirtIO config space 0x100 = 8 sectors -> read8/read16
    assert_eq!(bus.read8(VIRTIO_BASE + 0x100).unwrap(), 8);
    assert_eq!(bus.read16(VIRTIO_BASE + 0x100).unwrap(), 8);
    // VirtIO block size at 0x114 = 512 (0x0200)
    assert_eq!(bus.read16(VIRTIO_BASE + 0x114).unwrap(), 512);

    // Enable PLIC IRQ 10 (UART) for S-mode context 1
    bus.write32(PLIC_BASE + 10 * 4, 2).unwrap();
    bus.write32(PLIC_BASE + 0x2080, 1 << 10).unwrap();
    bus.write32(PLIC_BASE + 0x20_1000, 0).unwrap();
    // Enable UART RDI (IER bit 0 = 1)
    bus.write8(UART_BASE + 0x01, 0x01).unwrap();
    assert!(!bus.plic.seip());

    tx.send(b'A').unwrap();
    bus.sync_irqs(true);
    assert!(bus.plic.seip());
    assert_eq!(bus.read32(PLIC_BASE + 0x20_1004).unwrap(), 10);
    assert_eq!(bus.read8(UART_BASE).unwrap(), b'A');
    bus.write32(PLIC_BASE + 0x20_1004, 10).unwrap();
    assert!(!bus.plic.seip());

    // Virt CLINT at 0x0200_0000 and SiFive test at 0x0010_0000
    bus.write32(VIRT_CLINT_BASE + 0xBFF8, 1234).unwrap();
    assert_eq!(bus.read32(VIRT_CLINT_BASE + 0xBFF8).unwrap(), 1234);
    bus.write32(SIFIVE_TEST_BASE, SYSCON_POWEROFF).unwrap();
    assert_eq!(
        bus.syscon_action,
        Some(ferris_v::bus::SysconAction::PowerOff)
    );

    // 2. OpenSBI CSRs + TVM/TW/TSR traps from S-mode
    let prog = [
        enc_u(RAM_BASE, 1, 0x37),                // 0x00: x1 = RAM_BASE
        enc_i(0x80, 1, 0, 2, 0x13),              // 0x04: x2 = trap_handler
        enc_csr(csr_addr::MTVEC, 2, 1, 0),       // 0x08: mtvec = trap_handler
        enc_csr(csr_addr::MSTATUSH, 0, 2, 10),   // 0x0C: x10 = mstatush (0)
        enc_csr(csr_addr::MCONFIGPTR, 0, 2, 11), // 0x10: x11 = mconfigptr (0)
        enc_i(0x30, 1, 0, 2, 0x13),              // 0x14: x2 = S-mode entry (0x8000_0030)
        enc_csr(csr_addr::MEPC, 2, 1, 0),        // 0x18
        // mstatus = MPP=1 (S-mode, 0x800) | TVM | TW | TSR (0x0070_0800)
        enc_u(
            (MSTATUS_TVM | MSTATUS_TW | MSTATUS_TSR) & 0xFFFF_F000,
            2,
            0x37,
        ), // 0x1C
        enc_u(0x1000, 3, 0x37),              // 0x20: x3 = 0x1000
        enc_i(-0x800, 3, 0, 3, 0x13),        // 0x24: x3 = 0x800 (MPP=1)
        enc_r(0x00, 3, 2, 6, 2, 0x33),       // 0x28: OR x2, x2, x3
        enc_csr(csr_addr::MSTATUS, 2, 1, 0), // 0x2C
        0x3020_0073,                         // 0x30? Wait: MRET at 0x30, S-mode at 0x34!
        // 0x34: S-mode executes SFENCE.VMA (must trap with mcause=2 when TVM=1)
        0x1200_0073,
    ];
    let mut fixed = prog.to_vec();
    fixed[5] = enc_i(0x34, 1, 0, 2, 0x13); // mepc = 0x8000_0034
    while fixed.len() <= 0x80 / 4 {
        fixed.push(0);
    }
    // 0x80: M-mode trap handler records mcause -> x12 and powers off
    fixed[0x80 / 4] = enc_csr(csr_addr::MCAUSE, 0, 2, 12);
    fixed.push(enc_u(SYSCON_BASE, 13, 0x37));
    fixed.push(enc_u(0x5000, 14, 0x37));
    fixed.push(enc_i(0x555, 14, 0, 14, 0x13));
    fixed.push(enc_s(0, 14, 13, 2, 0x23));

    let (mut cpu, _) = make_cpu(&fixed);
    cpu.run_steps(40);
    assert!(cpu.halted);
    assert_eq!(cpu.reg(10), 0);
    assert_eq!(cpu.reg(11), 0);
    assert_eq!(cpu.reg(12), 2); // IllegalInstruction from TVM=1 SFENCE.VMA in S-mode

    // Also verify TW=1 and TSR=1 trap in S-mode
    let mut cpu_tw = Cpu::new(Bus::with_ram_size(4096, Uart8250::new_headless(None, None)));
    cpu_tw.priv_mode = PRIV_SUPERVISOR;
    cpu_tw.csr.mstatus = MSTATUS_TW | MSTATUS_TSR;
    cpu_tw
        .bus
        .load_bytes(RAM_BASE, &0x1050_0073u32.to_le_bytes())
        .unwrap(); // WFI
    cpu_tw.step();
    assert_eq!(cpu_tw.csr.mcause, 2);

    let mut cpu_tsr = Cpu::new(Bus::with_ram_size(4096, Uart8250::new_headless(None, None)));
    cpu_tsr.priv_mode = PRIV_SUPERVISOR;
    cpu_tsr.csr.mstatus = MSTATUS_TSR;
    cpu_tsr
        .bus
        .load_bytes(RAM_BASE, &0x1020_0073u32.to_le_bytes())
        .unwrap(); // SRET
    cpu_tsr.step();
    assert_eq!(cpu_tsr.csr.mcause, 2);
}

#[test]
fn virtio_flush_and_mip_seip_or_and_counteren_traps() {
    // 1. VirtIO-blk advertises VIRTIO_BLK_F_FLUSH (bit 9) and handles VIRTIO_BLK_T_FLUSH (4)
    let mut bus = Bus::with_ram_size(1024 * 1024, Uart8250::new_headless(None, None));
    bus.virtio = VirtioBlk::with_disk(vec![0u8; 4096]);
    bus.write32(VIRTIO_BASE + 0x014, 0).unwrap();
    assert_ne!(bus.read32(VIRTIO_BASE + 0x010).unwrap() & (1 << 9), 0);

    let desc = RAM_BASE + 0x1000;
    let avail = RAM_BASE + 0x2000;
    let used = RAM_BASE + 0x3000;
    let hdr = RAM_BASE + 0x4000;
    let status = RAM_BASE + 0x6000;
    bus.write32(VIRTIO_BASE + 0x030, 0).unwrap();
    bus.write32(VIRTIO_BASE + 0x038, 4).unwrap();
    bus.write32(VIRTIO_BASE + 0x080, desc).unwrap();
    bus.write32(VIRTIO_BASE + 0x090, avail).unwrap();
    bus.write32(VIRTIO_BASE + 0x0A0, used).unwrap();
    bus.write32(VIRTIO_BASE + 0x044, 1).unwrap();
    bus.write32(hdr, 4).unwrap(); // VIRTIO_BLK_T_FLUSH
    bus.write32(desc, hdr).unwrap();
    bus.write32(desc + 8, 16).unwrap();
    bus.write16(desc + 12, 1).unwrap(); // NEXT=1
    bus.write16(desc + 14, 1).unwrap();
    bus.write32(desc + 16, status).unwrap();
    bus.write32(desc + 24, 1).unwrap();
    bus.write16(desc + 28, 2).unwrap(); // WRITE=2
    bus.write16(avail + 4, 0).unwrap();
    bus.write16(avail + 2, 1).unwrap();
    bus.write8(status, 0xFF).unwrap();
    bus.write32(VIRTIO_BASE + 0x050, 0).unwrap();
    assert_eq!(bus.read8(status).unwrap(), 0);
    assert!(!bus.virtio.dirty);

    // 2. M-mode software MIP_SEIP survives check_pending_interrupt even when PLIC seip=false
    let prog = [enc_i(0, 0, 0, 0, 0x13); 4]; // NOPs
    let (mut cpu, _) = make_cpu(&prog);
    cpu.csr.write(csr_addr::MIP, MIP_SEIP).unwrap();
    cpu.step();
    assert_ne!(cpu.csr.mip & MIP_SEIP, 0);
    cpu.csr.write(csr_addr::MIP, 0).unwrap();
    cpu.step();
    assert_eq!(cpu.csr.mip & MIP_SEIP, 0);

    // 3. MCOUNTEREN / SCOUNTEREN gating for TIME/CYCLE/INSTRET
    let mut cpu_cnt = Cpu::new(Bus::with_ram_size(4096, Uart8250::new_headless(None, None)));
    cpu_cnt.priv_mode = PRIV_SUPERVISOR;
    cpu_cnt
        .bus
        .load_bytes(
            RAM_BASE,
            &enc_csr(csr_addr::TIME, 0, 2, 10).to_le_bytes(), // CSRRS x10, time, x0
        )
        .unwrap();
    cpu_cnt.step();
    assert_eq!(cpu_cnt.csr.mcause, 2); // Trap when mcounteren.TM == 0

    cpu_cnt.pc = RAM_BASE;
    cpu_cnt.csr.mcause = 0;
    cpu_cnt.priv_mode = PRIV_SUPERVISOR;
    cpu_cnt.csr.mcounteren = 0x7;
    cpu_cnt.bus.clint.mtime = 42;
    cpu_cnt.step();
    assert_eq!(cpu_cnt.csr.mcause, 0);
    assert_eq!(cpu_cnt.reg(10), 42);

    cpu_cnt.pc = RAM_BASE;
    cpu_cnt.priv_mode = PRIV_USER;
    cpu_cnt.csr.scounteren = 0; // Blocked in U-mode
    cpu_cnt.step();
    assert_eq!(cpu_cnt.csr.mcause, 2);
}

#[test]
fn sv32_global_pte_sfence_cross_page_rvc_and_gdb_virt_mem() {
    // Verify PTE_G survives across ASIDs, targeted SFENCE.VMA works, cross-page 32-bit RVC fetch
    // isn't stale after remap, and GDB `m`/`M` packets resolve Sv32 virtual addresses.
    let mut bus = Bus::with_ram_size(64 * 1024, Uart8250::new_headless(None, None));
    let l1_asid1 = RAM_BASE + 0x8000;
    let l1_asid2 = RAM_BASE + 0x9000;
    let l0_code = RAM_BASE + 0xA000;
    let page_p0 = RAM_BASE + 0x2000;
    let page_p1_a = RAM_BASE + 0x3000;
    let page_p1_b = RAM_BASE + 0x4000;
    let page_shared = RAM_BASE + 0x5000;
    let page_priv1 = RAM_BASE + 0x6000;
    let page_priv2 = RAM_BASE + 0x7000;

    let make_pte = |pa: u32, flags: u32| -> u32 { ((pa >> 12) << 10) | flags };
    // Map VA 0x0000_0000 .. 0x0000_1FFF via L0 at l0_code:
    // page 0 (0x0000) -> page_p0, page 1 (0x1000) -> page_p1_a
    // page 2 (0x2000) -> global shared (PTE_G = 1<<5), page 3 (0x3000) -> private per-ASID
    let pte_rwx_ad = 0xCF; // V|R|W|X|A|D
    let pte_global = 0xEF; // V|R|W|X|G|A|D
    bus.write32(l0_code, make_pte(page_p0, pte_rwx_ad)).unwrap();
    bus.write32(l0_code + 4, make_pte(page_p1_a, pte_rwx_ad))
        .unwrap();
    bus.write32(l0_code + 8, make_pte(page_shared, pte_global))
        .unwrap();
    bus.write32(l0_code + 12, make_pte(page_priv1, pte_rwx_ad))
        .unwrap();
    bus.write32(l1_asid1, make_pte(l0_code, 0x01)).unwrap();

    // ASID 2 uses same global page 2 + different L0 for private page 3
    let l0_asid2 = RAM_BASE + 0xB000;
    bus.write32(l0_asid2 + 8, make_pte(page_shared, pte_global))
        .unwrap();
    bus.write32(l0_asid2 + 12, make_pte(page_priv2, pte_rwx_ad))
        .unwrap();
    bus.write32(l1_asid2, make_pte(l0_asid2, 0x01)).unwrap();

    bus.write32(page_priv1, 0x1111_1111).unwrap();
    bus.write32(page_priv2, 0x2222_2222).unwrap();
    bus.write32(page_shared, 0x5555_5555).unwrap();

    let satp1 = (1u32 << 31) | (1u32 << 22) | (l1_asid1 >> 12);
    let satp2 = (1u32 << 31) | (2u32 << 22) | (l1_asid2 >> 12);
    let mut mmu = Mmu::new();
    let pa1 = mmu
        .translate(
            0x3000,
            AccessType::Load,
            PRIV_SUPERVISOR,
            0,
            satp1,
            &mut bus.ram,
        )
        .unwrap();
    assert_eq!(pa1, page_priv1);
    let pa_g1 = mmu
        .translate(
            0x2000,
            AccessType::Load,
            PRIV_SUPERVISOR,
            0,
            satp1,
            &mut bus.ram,
        )
        .unwrap();
    assert_eq!(pa_g1, page_shared);
    // Switching ASID 1 -> 2 resolves ASID 2 private page while keeping global hit intact
    let pa2 = mmu
        .translate(
            0x3000,
            AccessType::Load,
            PRIV_SUPERVISOR,
            0,
            satp2,
            &mut bus.ram,
        )
        .unwrap();
    assert_eq!(pa2, page_priv2);
    // SFENCE.VMA vaddr=0x3000, asid=1 leaves global 0x2000 & ASID 2 intact
    mmu.flush_sfence(Some(0x3000), Some(1));
    assert_eq!(
        mmu.peek_translate(0x2000, PRIV_SUPERVISOR, satp2, &bus.ram),
        Some(page_shared)
    );

    // Cross-page 32-bit RVC fetch at VA 0x0FFE (spanning page_p0+0xFFE and page_p1_{a,b}+0x000):
    // First pass: ADDI x10, x0, 11 at 0x0FFE, then remaps page 1 to page_p1_b (ADDI x10, x0, 77),
    // executes SFENCE.VMA x0, x0 -> must NOT execute stale cached ADDI 11!
    let insn_a = enc_i(11, 0, 0, 10, 0x13);
    let insn_b = enc_i(77, 0, 0, 10, 0x13);
    // Lower halfword identical (both ADDI rd=10 rs1=0), upper halfword differs!
    assert_eq!(insn_a & 0xFFFF, insn_b & 0xFFFF);
    bus.write16(page_p0 + 0xFFE, (insn_a & 0xFFFF) as u16)
        .unwrap();
    bus.write16(page_p1_a, (insn_a >> 16) as u16).unwrap();
    bus.write16(page_p1_b, (insn_b >> 16) as u16).unwrap();

    let mut cpu = Cpu::new(bus);
    cpu.set_enable_c(true);
    cpu.priv_mode = PRIV_SUPERVISOR;
    cpu.csr.satp = satp1;
    cpu.pc = 0x0FFE;
    cpu.step();
    assert_eq!(cpu.reg(10), 11);

    // Remap VA 0x1000 -> page_p1_b and flush TLB
    cpu.bus
        .write32(l0_code + 4, make_pte(page_p1_b, pte_rwx_ad))
        .unwrap();
    cpu.mmu.flush_all();
    cpu.pc = 0x0FFE;
    cpu.step();
    assert_eq!(cpu.reg(10), 77);

    // GDB RSP virtual read/write (`m` / `M`) through Sv32 (`0x2004` -> `page_shared + 4`)
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        gdb::serve_stream(&mut cpu, stream)
    });
    let mut cli = TcpStream::connect(addr).unwrap();
    let send_pkt = |s: &mut TcpStream, body: &str| {
        let csum: u8 = body.bytes().fold(0u8, |a, b| a.wrapping_add(b));
        let pkt = format!("${body}#{csum:02x}");
        s.write_all(pkt.as_bytes()).unwrap();
    };
    let recv_pkt = |s: &mut TcpStream| -> String {
        let mut b = [0u8; 1];
        let mut out = String::new();
        while s.read(&mut b).unwrap() == 1 {
            if b[0] == b'$' {
                out.clear();
                while s.read(&mut b).unwrap() == 1 && b[0] != b'#' {
                    out.push(b[0] as char);
                }
                let mut cs = [0u8; 2];
                s.read_exact(&mut cs).unwrap();
                return out;
            }
        }
        out
    };
    send_pkt(&mut cli, "M2004,4:78563412");
    assert_eq!(recv_pkt(&mut cli), "OK");
    send_pkt(&mut cli, "m2004,4");
    assert_eq!(recv_pkt(&mut cli), "78563412");
    send_pkt(&mut cli, "k");
    drop(cli);
    srv.join().unwrap().unwrap();
}

#[test]
fn mip_csrrc_does_not_latch_hw_seip_and_uart_thre_ack() {
    // 1. Verify NS16550A THRE interrupt fires on IER bit 1 enable and clears on IIR read
    let mut bus = Bus::with_ram_size(4096, Uart8250::new_headless(None, None));
    bus.machine = MachineKind::Virt;
    bus.write32(PLIC_BASE + 10 * 4, 1).unwrap();
    bus.write32(PLIC_BASE + 0x2080, 1 << 10).unwrap();
    bus.write32(PLIC_BASE + 0x20_1000, 0).unwrap();
    assert!(!bus.uart.irq_pending());
    bus.write8(UART_BASE + 1, 0x02).unwrap(); // Enable THRI (0 -> 1 edge)
    assert!(bus.uart.irq_pending());
    assert!(bus.plic.seip());
    assert_eq!(bus.read8(UART_BASE + 2).unwrap(), 0x02); // Reading IIR clears THRE pending
    assert!(!bus.uart.irq_pending());
    assert!(!bus.plic.seip());
    // Writing THR while THRI enabled re-arms THRE
    bus.write8(UART_BASE, b'X').unwrap();
    assert!(bus.uart.irq_pending());
    assert_eq!(bus.read8(UART_BASE + 2).unwrap(), 0x02);
    assert!(!bus.uart.irq_pending());

    // 2. Verify CSRRC/CSRRS on MIP while PLIC SEIP is asserted does NOT copy SEIP into sw_mip
    let mut cpu = Cpu::new(bus);
    cpu.bus.write8(UART_BASE, b'Y').unwrap(); // Re-arm PLIC SEIP
    assert!(cpu.bus.plic.seip());
    let prog = [
        enc_i(0x20, 0, 0, 1, 0x13),       // ADDI x1, x0, 0x20 (MIP_STIP)
        enc_csr(csr_addr::MIP, 1, 3, 10), // CSRRC x10, mip, x1
        enc_csr(csr_addr::MIP, 0, 2, 11), // CSRRS x11, mip, x0
    ];
    for (i, w) in prog.iter().enumerate() {
        cpu.bus.write32(RAM_BASE + (i as u32) * 4, *w).unwrap();
    }
    cpu.step();
    cpu.step();
    assert_ne!(cpu.reg(10) & MIP_SEIP, 0); // Observed hw PLIC SEIP during CSRRC read
    assert_eq!(cpu.csr.sw_mip & MIP_SEIP, 0); // Must NOT be latched into sw_mip
    assert_eq!(cpu.bus.read8(UART_BASE + 2).unwrap(), 0x02);
    cpu.step();
    assert_eq!(cpu.reg(11) & MIP_SEIP, 0);
}

#[test]
fn fdt_auto_generates_valid_mini_and_virt_dtbs() {
    let dtb_virt = fdt::generate_dtb(&FdtConfig {
        machine: MachineKind::Virt,
        ram_size: 64 * 1024 * 1024,
        smp_cpus: 1,
        enable_c: true,
        enable_f: true,
        enable_d: true,
        enable_b: true,
        enable_zicond: true,
        has_disk: true,
        has_rng: true,
        has_9p: true,
        has_net: true,
        bootargs: Some("console=ttyS0 root=/dev/vda rw"),
        initrd: Some((0x8300_0000, 0x8310_0000)),
        ..Default::default()
    });
    // Verify FDT v17 header magic and totalsize
    assert_eq!(
        u32::from_be_bytes(dtb_virt[0..4].try_into().unwrap()),
        0xD00D_FEED
    );
    assert_eq!(
        u32::from_be_bytes(dtb_virt[4..8].try_into().unwrap()) as usize,
        dtb_virt.len()
    );
    assert_eq!(u32::from_be_bytes(dtb_virt[20..24].try_into().unwrap()), 17);
    assert!(dtb_virt.windows(9).any(|w| w == b"riscv,sv3"));
    assert!(dtb_virt.windows(10).any(|w| w == b"rv32imafdc"));
    assert!(dtb_virt.windows(16).any(|w| w == b"_zba_zbb_zbs_zic"));
    assert!(dtb_virt.windows(19).any(|w| w == b"google,goldfish-rtc"));
    assert!(dtb_virt.windows(10).any(|w| w == b"virtio,mmi"));
    assert!(dtb_virt.windows(16).any(|w| w == b"linux,initrd-end"));
    assert!(dtb_virt.windows(12).any(|w| w == b"root=/dev/vd"));

    let dtb_mini = fdt::generate_dtb(&FdtConfig {
        machine: MachineKind::Mini,
        ram_size: 64 * 1024 * 1024,
        smp_cpus: 1,
        enable_c: false,
        enable_f: false,
        enable_d: false,
        enable_b: false,
        enable_zicond: false,
        has_disk: false,
        has_rng: false,
        has_9p: false,
        has_net: false,
        bootargs: None,
        initrd: None,
        ..Default::default()
    });
    assert_eq!(
        u32::from_be_bytes(dtb_mini[0..4].try_into().unwrap()),
        0xD00D_FEED
    );
    assert!(dtb_mini.windows(10).any(|w| w == b"riscv,none"));
    assert!(!dtb_mini.windows(10).any(|w| w == b"virtio,mmi"));
}

#[test]
fn virtio_file_backend_indirect_desc_and_subword_mmio_and_dma_reservation() {
    let path = std::env::temp_dir().join("ferris_v_virtio_test.img");
    fs::write(&path, vec![0u8; 4096]).unwrap();

    let mut bus = Bus::with_ram_size(1024 * 1024, Uart8250::new_headless(None, None));
    bus.virtio = VirtioBlk::open_rw(&path).unwrap();
    assert!(!bus.virtio.is_memory_backed());

    // Verify sub-word PLIC & VirtIO MMIO writes (priority via write8, status via write8)
    bus.write8(PLIC_BASE + 4, 5).unwrap();
    assert_eq!(bus.read32(PLIC_BASE + 4).unwrap(), 5);
    bus.write8(VIRTIO_BASE + 0x070, 0x0F).unwrap();
    assert_eq!(bus.read32(VIRTIO_BASE + 0x070).unwrap(), 0x0F);

    let desc = RAM_BASE + 0x1000;
    let avail = RAM_BASE + 0x2000;
    let used = RAM_BASE + 0x3000;
    let indirect = RAM_BASE + 0x3800;
    let hdr = RAM_BASE + 0x4000;
    let buf = RAM_BASE + 0x5000;
    let status = RAM_BASE + 0x6000;

    bus.write32(VIRTIO_BASE + 0x030, 0).unwrap();
    bus.write32(VIRTIO_BASE + 0x038, 4).unwrap();
    bus.write32(VIRTIO_BASE + 0x080, desc).unwrap();
    bus.write32(VIRTIO_BASE + 0x090, avail).unwrap();
    bus.write32(VIRTIO_BASE + 0x0A0, used).unwrap();
    bus.write32(VIRTIO_BASE + 0x044, 1).unwrap();

    // Write sector 3 via VRING_DESC_F_INDIRECT (flag = 4) table at `indirect` (3 x 16B descriptors)
    bus.write32(hdr, 1).unwrap(); // VIRTIO_BLK_T_OUT
    bus.write32(hdr + 8, 3).unwrap();
    bus.write32(buf, 0xFEED_FACE).unwrap();
    bus.write8(status, 0xFF).unwrap();

    bus.write32(indirect, hdr).unwrap();
    bus.write32(indirect + 8, 16).unwrap();
    bus.write16(indirect + 12, 1).unwrap(); // NEXT
    bus.write16(indirect + 14, 1).unwrap();

    bus.write32(indirect + 16, buf).unwrap();
    bus.write32(indirect + 24, 512).unwrap();
    bus.write16(indirect + 28, 1).unwrap(); // NEXT, device-readable
    bus.write16(indirect + 30, 2).unwrap();

    bus.write32(indirect + 32, status).unwrap();
    bus.write32(indirect + 40, 1).unwrap();
    bus.write16(indirect + 44, 2).unwrap(); // WRITE

    // Main descriptor 0 points to indirect table (len = 48, flags = VRING_DESC_F_INDIRECT (4))
    bus.write32(desc, indirect).unwrap();
    bus.write32(desc + 8, 48).unwrap();
    bus.write16(desc + 12, 4).unwrap();
    bus.write16(avail + 4, 0).unwrap();
    bus.write16(avail + 2, 1).unwrap();

    let mut cpu = Cpu::new(bus);
    cpu.reservation = Some(buf);
    cpu.bus.write32(VIRTIO_BASE + 0x050, 0).unwrap();
    assert!(cpu.bus.dma_touched);
    assert_eq!(cpu.bus.read8(status).unwrap(), 0);

    // Flush and verify file on disk was updated immediately by streaming backend
    cpu.bus.write32(hdr, 4).unwrap(); // VIRTIO_BLK_T_FLUSH
    cpu.bus.write16(indirect + 14, 2).unwrap(); // hdr -> status directly
    cpu.bus.write16(avail + 6, 0).unwrap();
    cpu.bus.write16(avail + 2, 2).unwrap();
    cpu.bus.write8(status, 0xFF).unwrap();
    cpu.bus.write32(VIRTIO_BASE + 0x050, 0).unwrap();
    assert_eq!(cpu.bus.read8(status).unwrap(), 0);

    let disk_data = fs::read(&path).unwrap();
    assert_eq!(
        &disk_data[3 * 512..3 * 512 + 4],
        &0xFEED_FACEu32.to_le_bytes()
    );

    // Step 1 instruction (NOP) so Cpu::step drains dma_touched -> clears LR/SC reservation
    cpu.bus.write32(RAM_BASE, enc_i(0, 0, 0, 0, 0x13)).unwrap();
    cpu.step();
    assert!(cpu.reservation.is_none());

    drop(cpu);
    let _ = fs::remove_file(&path);
}

#[test]
fn pmp_enforces_tor_na4_napot_lock_and_sv32_walk_faults() {
    // 1. Unit test TOR, NA4, NAPOT, and L lock behavior
    let mut pmp = Pmp::new();
    // Region 0: TOR [0x8000_0000, 0x8000_1000) RX only (R=1, X=1)
    // Region 1: NA4 [0x8000_2000, 0x8000_2004) Locked RW (L=1 | NA4 | R | W = 0x93)
    // Region 2: NAPOT 64B [0x8000_3000, 0x8000_3040) RWX
    pmp.write_addr(0, 0x8000_0000 >> 2);
    pmp.write_addr(1, 0x8000_1000 >> 2);
    pmp.write_addr(2, 0x8000_2000 >> 2);
    pmp.write_addr(3, (0x8000_3000 >> 2) | 0x7); // k=3 trailing 1s => 2^(3+3)=64B NAPOT
                                                 // Entry 0 = OFF, Entry 1 = TOR|R|X (0x0D), Entry 2 = L|NA4|R|W (0x93), Entry 3 = NAPOT|R|W|X (0x1F)
    pmp.write_cfg(0, (0x1F << 24) | (0x93 << 16) | (0x0D << 8));

    // Entry 2 is locked: writes to cfg[2] or addr[2] must be ignored
    pmp.write_addr(2, 0xDEAD_BEEF);
    assert_eq!(pmp.read_addr(2), 0x8000_2000 >> 2);

    // S-mode checks
    assert!(pmp.check(0x8000_0100, 4, AccessType::Fetch, PRIV_SUPERVISOR));
    assert!(!pmp.check(0x8000_0100, 4, AccessType::Store, PRIV_SUPERVISOR));
    assert!(pmp.check(0x8000_2000, 4, AccessType::Store, PRIV_SUPERVISOR));
    assert!(!pmp.check(0x8000_2000, 4, AccessType::Fetch, PRIV_SUPERVISOR));
    // M-mode obeys L=1 on Entry 2 (`Fetch` denied), bypasses unlocked Entry 1 (`Store` allowed)
    assert!(!pmp.check(0x8000_2000, 4, AccessType::Fetch, PRIV_MACHINE));
    assert!(pmp.check(0x8000_0100, 4, AccessType::Store, PRIV_MACHINE));
    // NAPOT 64B covers [0x8000_3000, 0x8000_3040), rejects 0x8000_3040
    assert!(pmp.check(0x8000_303C, 4, AccessType::Store, PRIV_USER));
    assert!(!pmp.check(0x8000_3040, 4, AccessType::Load, PRIV_USER));

    // 2. End-to-end CPU test: S-mode store blocked by PMP -> StoreAccessFault (mcause=7)
    let mut cpu = Cpu::new(Bus::with_ram_size(
        64 * 1024,
        Uart8250::new_headless(None, None),
    ));
    let code = [
        // Program pmpaddr0 = TOR covering RAM [0x8000_0000, 0x8000_1000) as R+X only (0x0D)
        enc_u(0x8000_1000, 1, 0x37),
        enc_i(2, 1, 5, 1, 0x13), // SRLI x1, x1, 2
        enc_csr(csr_addr::PMPADDR0, 1, 1, 0),
        enc_i(0x0D, 0, 0, 1, 0x13),
        enc_csr(csr_addr::PMPCFG0, 1, 1, 0),
        // Drop to S-mode at 0x8000_0030 (`SW x0, 0x400(x2)`)
        enc_u(RAM_BASE, 2, 0x37),
        enc_i(0x30, 2, 0, 2, 0x13),
        enc_csr(csr_addr::MEPC, 2, 1, 0),
        enc_u(0x1000, 3, 0x37),
        enc_i(-0x800, 3, 0, 3, 0x13), // x3 = 0x800 (MPP=S)
        enc_csr(csr_addr::MSTATUS, 3, 1, 0),
        0x3020_0073, // MRET
    ];
    for (i, w) in code.iter().enumerate() {
        cpu.bus.write32(RAM_BASE + (i as u32) * 4, *w).unwrap();
    }
    // 0x8000_0030: S-mode SW x0, 0x400(x2) -> must fault with StoreAccessFault (7)
    cpu.bus
        .write32(RAM_BASE + 0x30, enc_s(0x400, 0, 2, 2, 0x23))
        .unwrap();
    // 0x8000_0040 trap handler: x10 = mcause; j .
    cpu.bus
        .write32(RAM_BASE + 0x40, enc_csr(csr_addr::MCAUSE, 0, 2, 10))
        .unwrap();
    cpu.bus.write32(RAM_BASE + 0x44, 0x0000_006F).unwrap();
    cpu.csr.mtvec = RAM_BASE + 0x40;
    cpu.run_steps(20);
    assert_eq!(cpu.reg(10), 7);

    // 3. Sv32 page-table walk blocked by PMP (PTE at 0x8000_4000 is outside PMP [0x8000_0000, 0x8000_1000))
    let mut cpu2 = Cpu::new(Bus::with_ram_size(
        64 * 1024,
        Uart8250::new_headless(None, None),
    ));
    let code2 = [
        enc_u(0x8000_1000, 1, 0x37),
        enc_i(2, 1, 5, 1, 0x13),
        enc_csr(csr_addr::PMPADDR0, 1, 1, 0),
        enc_i(0x0F, 0, 0, 1, 0x13), // TOR RWX for [0x8000_0000, 0x8000_1000)
        enc_csr(csr_addr::PMPCFG0, 1, 1, 0),
        // satp = Sv32 | (0x8000_4000 >> 12)
        enc_u(0x8008_0000, 1, 0x37),
        enc_i(4, 1, 0, 1, 0x13),
        enc_csr(csr_addr::SATP, 1, 1, 0),
        // Drop to S-mode at 0x8000_0030 -> L1 PTE read at 0x8000_4xxx fails PMP -> InstructionAccessFault (1)
        enc_u(RAM_BASE, 2, 0x37),
        enc_i(0x30, 2, 0, 2, 0x13),
        enc_csr(csr_addr::MEPC, 2, 1, 0),
        enc_u(0x1000, 3, 0x37),
        enc_i(-0x800, 3, 0, 3, 0x13),
        enc_csr(csr_addr::MSTATUS, 3, 1, 0),
        0x3020_0073, // MRET
    ];
    for (i, w) in code2.iter().enumerate() {
        cpu2.bus.write32(RAM_BASE + (i as u32) * 4, *w).unwrap();
    }
    cpu2.bus
        .write32(RAM_BASE + 0x50, enc_csr(csr_addr::MCAUSE, 0, 2, 10))
        .unwrap();
    cpu2.bus.write32(RAM_BASE + 0x54, 0x0000_006F).unwrap();
    cpu2.csr.mtvec = RAM_BASE + 0x50;
    cpu2.run_steps(25);
    assert_eq!(cpu2.reg(10), 1);
}

#[test]
fn gdb_rsp_csr_xml_vcont_binary_x_and_watchpoints() {
    let mut cpu = Cpu::new(Bus::with_ram_size(
        64 * 1024,
        Uart8250::new_headless(None, None),
    ));
    // 0x00: LUI x1, RAM_BASE; ADDI x1, x1, 0x40; SW x2, 0(x1); NOP; EBREAK
    let prog = [
        enc_u(RAM_BASE, 1, 0x37),
        enc_i(0x40, 1, 0, 1, 0x13),
        enc_s(0, 2, 1, 2, 0x23),
        enc_i(0, 0, 0, 0, 0x13),
        0x0010_0073,
    ];
    for (i, w) in prog.iter().enumerate() {
        cpu.bus.write32(RAM_BASE + (i as u32) * 4, *w).unwrap();
    }

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        gdb::serve_stream(&mut cpu, stream)
    });

    let mut cli = TcpStream::connect(addr).unwrap();
    let send_raw = |s: &mut TcpStream, body: &[u8]| {
        let csum: u8 = body.iter().fold(0u8, |a, &b| a.wrapping_add(b));
        s.write_all(b"$").unwrap();
        s.write_all(body).unwrap();
        s.write_all(format!("#{csum:02x}").as_bytes()).unwrap();
    };
    let recv_pkt = |s: &mut TcpStream| -> String {
        let mut b = [0u8; 1];
        let mut out = String::new();
        while s.read(&mut b).unwrap() == 1 {
            if b[0] == b'$' {
                out.clear();
                while s.read(&mut b).unwrap() == 1 && b[0] != b'#' {
                    out.push(b[0] as char);
                }
                let mut cs = [0u8; 2];
                s.read_exact(&mut cs).unwrap();
                return out;
            }
        }
        out
    };

    send_raw(&mut cli, b"qSupported:multiprocess+");
    let supp = recv_pkt(&mut cli);
    assert!(supp.contains("vContSupported+"));

    send_raw(&mut cli, b"qXfer:features:read:csr.xml:0,fff");
    let xml = recv_pkt(&mut cli);
    assert!(xml.contains("org.gnu.gdb.riscv.csr"));
    assert!(xml.contains("name=\"satp\""));

    // Read MISA CSR via regnum = 65 + 0x301 = 0x342
    send_raw(&mut cli, b"p342");
    assert_eq!(recv_pkt(&mut cli), "01111440");

    // Binary write (`X`) with escaped `$` (0x7d 0x04), `#` (0x7d 0x03), and raw 0xFF byte
    let mut x_pkt = format!("X{:x},3:", RAM_BASE + 0x60).into_bytes();
    x_pkt.extend_from_slice(&[0x7D, 0x24 ^ 0x20, 0x7D, 0x23 ^ 0x20, 0xFF]);
    send_raw(&mut cli, &x_pkt);
    assert_eq!(recv_pkt(&mut cli), "OK");
    send_raw(&mut cli, format!("m{:x},3", RAM_BASE + 0x60).as_bytes());
    assert_eq!(recv_pkt(&mut cli), "2423ff");

    // Set write watchpoint (`Z2`) at RAM_BASE + 0x40 and continue via `vCont;c`
    send_raw(&mut cli, format!("Z2,{:x},4", RAM_BASE + 0x40).as_bytes());
    assert_eq!(recv_pkt(&mut cli), "OK");
    send_raw(&mut cli, b"vCont;c");
    assert_eq!(
        recv_pkt(&mut cli),
        format!("T05watch:{:x};", RAM_BASE + 0x40)
    );

    send_raw(&mut cli, b"k");
    drop(cli);
    srv.join().unwrap().unwrap();
}

#[test]
fn rv32f_rv32d_fpu_rvc_nanbox_mstatus_fs_and_gdb_xml() {
    // 1. mstatus.FS == 0 traps FP access as IllegalInstruction (mcause = 2)
    let mut cpu = Cpu::new(Bus::with_ram_size(
        64 * 1024,
        Uart8250::new_headless(None, None),
    ));
    cpu.set_enable_d(true);
    cpu.set_enable_c(true);
    assert_eq!(cpu.csr.mstatus & MSTATUS_FS_MASK, 0);
    // fmv.w.x f1, x10 (0xF005_00D3)
    cpu.bus.write32(RAM_BASE, 0xF005_00D3).unwrap();
    cpu.bus
        .write32(RAM_BASE + 0x40, enc_csr(csr_addr::MCAUSE, 0, 2, 11))
        .unwrap();
    cpu.csr.mtvec = RAM_BASE + 0x40;
    cpu.run_steps(2);
    assert_eq!(cpu.reg(11), 2);

    // 2. Enable FS = Initial (1 << 13), run F/D instructions, verify NaN-boxing & FS Dirty
    let mut cpu2 = Cpu::new(Bus::with_ram_size(
        64 * 1024,
        Uart8250::new_headless(None, None),
    ));
    cpu2.set_enable_d(true);
    cpu2.set_enable_c(true);
    cpu2.csr.mstatus |= 1 << 13; // FS = Initial
    cpu2.regs[10] = 3; // x10 = 3
    cpu2.regs[11] = 2; // x11 = 2
    let prog = [
        // fcvt.s.w f1, x10 (3.0f) -> f7=0x68, rs2=0, rs1=10, rm=0, rd=1, op=0x53
        enc_r(0x68, 0, 10, 0, 1, 0x53),
        // fcvt.s.w f2, x11 (2.0f)
        enc_r(0x68, 0, 11, 0, 2, 0x53),
        // fmadd.s f3, f1, f2, f1 (3.0*2.0 + 3.0 = 9.0f = 0x4110_0000)
        (1 << 27) | (2 << 20) | (1 << 15) | (3 << 7) | 0x43,
        // fcvt.d.s f4, f3 (9.0d = 0x4022_0000_0000_0000)
        enc_r(0x21, 0, 3, 0, 4, 0x53),
        // fsqrt.d f5, f4 (3.0d = 0x4008_0000_0000_0000)
        enc_r(0x2D, 0, 4, 0, 5, 0x53),
        // fcvt.w.d x12, f5, rtz (3)
        enc_r(0x61, 0, 5, 1, 12, 0x53),
        // fmv.x.w x13, f3 (0x4110_0000)
        enc_r(0x70, 0, 3, 0, 13, 0x53),
    ];
    for (i, w) in prog.iter().enumerate() {
        cpu2.bus.write32(RAM_BASE + (i as u32) * 4, *w).unwrap();
    }
    cpu2.run_steps(prog.len() as u64);
    assert_eq!(cpu2.csr.mstatus & MSTATUS_FS_MASK, MSTATUS_FS_DIRTY);
    assert_eq!(cpu2.reg(12), 3);
    assert_eq!(cpu2.reg(13), 0x4110_0000);
    assert_eq!(cpu2.fprs[3], fpu::box_f32(0x4110_0000));
    assert_eq!(cpu2.fprs[5], 3.0f64.to_bits());

    // Verify compressed C.FSD + C.FLD roundtrip + NaN-box rejection when unboxed
    assert_eq!(fpu::unbox_f32(0x4008_0000_0000_0000), fpu::CANON_QNAN_F32);
    let c_fsd = 0xA000u16 | (1 << 2); // C.FSD f9, 0(x8)
    let c_fld = 0x2000u16 | (2 << 2); // C.FLD f10, 0(x8)
    assert!(rvc::expand_fd(c_fsd, true, true).is_some());
    assert!(rvc::expand_fd(c_fld, true, true).is_some());

    // 3. GDB RSP target.xml includes fpu.xml and 64-bit f5 register reads 3.0d
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        gdb::serve_stream(&mut cpu2, stream)
    });
    let mut cli = TcpStream::connect(addr).unwrap();
    let send_raw = |s: &mut TcpStream, body: &[u8]| {
        let csum: u8 = body.iter().fold(0u8, |a, &b| a.wrapping_add(b));
        s.write_all(b"$").unwrap();
        s.write_all(body).unwrap();
        s.write_all(format!("#{csum:02x}").as_bytes()).unwrap();
    };
    let recv_pkt = |s: &mut TcpStream| -> String {
        let mut b = [0u8; 1];
        let mut out = String::new();
        while s.read(&mut b).unwrap() == 1 {
            if b[0] == b'$' {
                out.clear();
                while s.read(&mut b).unwrap() == 1 && b[0] != b'#' {
                    out.push(b[0] as char);
                }
                let mut cs = [0u8; 2];
                s.read_exact(&mut cs).unwrap();
                return out;
            }
        }
        out
    };
    send_raw(&mut cli, b"qXfer:features:read:target.xml:0,fff");
    assert!(recv_pkt(&mut cli).contains("fpu.xml"));
    send_raw(&mut cli, b"qXfer:features:read:fpu.xml:0,fff");
    assert!(recv_pkt(&mut cli).contains("bitsize=\"64\""));
    // f5 = regnum 33 + 5 = 38 = 0x26 -> 3.0f64.to_le_bytes() = 0000000000000840
    send_raw(&mut cli, b"p26");
    assert_eq!(recv_pkt(&mut cli), "0000000000000840");
    send_raw(&mut cli, b"k");
    drop(cli);
    srv.join().unwrap().unwrap();
}

#[test]
fn sstc_stimecmp_and_sdtrig_triggers() {
    // 1. Sstc: stimecmp fires delegated STI when MENVCFGH_STCE + MCOUNTEREN.TM are set
    let mut cpu = Cpu::new(Bus::with_ram_size(
        64 * 1024,
        Uart8250::new_headless(None, None),
    ));
    cpu.csr.write(csr_addr::MIDELEG, MIP_STIP).unwrap();
    cpu.csr.write(csr_addr::MIE, MIP_STIP).unwrap();
    // Without STCE, S-mode access to stimecmp must trap IllegalInstruction (2)
    cpu.priv_mode = PRIV_SUPERVISOR;
    cpu.csr.mtvec = RAM_BASE + 0x80;
    cpu.bus
        .write32(RAM_BASE, enc_csr(csr_addr::STIMECMP, 0, 2, 10))
        .unwrap();
    cpu.bus
        .write32(RAM_BASE + 0x80, enc_csr(csr_addr::MCAUSE, 0, 2, 11))
        .unwrap();
    cpu.bus.write32(RAM_BASE + 0x84, 0x0000_006F).unwrap();
    cpu.run_steps(4);
    assert_eq!(cpu.reg(11), 2);

    // Enable STCE + mcounteren.TM + SIE, arm stimecmp = 5 from S-mode
    let mut cpu2 = Cpu::new(Bus::with_ram_size(
        64 * 1024,
        Uart8250::new_headless(None, None),
    ));
    cpu2.csr.write(csr_addr::MENVCFGH, MENVCFGH_STCE).unwrap();
    cpu2.csr.write(csr_addr::MCOUNTEREN, 1 << 1).unwrap();
    cpu2.csr.write(csr_addr::MIDELEG, MIP_STIP).unwrap();
    cpu2.csr.write(csr_addr::MIE, MIP_STIP).unwrap();
    cpu2.csr.stvec = RAM_BASE + 0x90;
    cpu2.priv_mode = PRIV_SUPERVISOR;
    cpu2.csr.write(csr_addr::SSTATUS, 1 << 1).unwrap(); // SIE = 1
    let prog = [
        enc_i(0, 0, 0, 1, 0x13),
        enc_csr(csr_addr::STIMECMPH, 1, 1, 0),
        enc_i(3, 0, 0, 1, 0x13),
        enc_csr(csr_addr::STIMECMP, 1, 1, 0), // fire once mtime >= 3
        0x0000_006F,                          // spin until STI arrives
    ];
    for (i, w) in prog.iter().enumerate() {
        cpu2.bus.write32(RAM_BASE + (i as u32) * 4, *w).unwrap();
    }
    cpu2.bus
        .write32(RAM_BASE + 0x90, enc_csr(csr_addr::SCAUSE, 0, 2, 12))
        .unwrap();
    cpu2.bus.write32(RAM_BASE + 0x94, 0x0000_006F).unwrap();
    cpu2.run_steps(10);
    assert_eq!(cpu2.reg(12), 0x8000_0005); // S-mode Timer Interrupt!

    // 2. Sdtrig: execute trigger fires BEFORE instruction + load trigger fires BEFORE load completes
    let mut cpu3 = Cpu::new(Bus::with_ram_size(
        64 * 1024,
        Uart8250::new_headless(None, None),
    ));
    let exec_target = RAM_BASE + 0x20;
    cpu3.csr.write(csr_addr::TSELECT, 0).unwrap();
    cpu3.csr.write(csr_addr::TDATA2, exec_target).unwrap();
    cpu3.csr
        .write(csr_addr::TDATA1, MCONTROL_EXEC | (1 << 6)) // execute in M-mode
        .unwrap();
    // Write ADDI x10, x0, 99 at exec_target -> must NOT execute before trigger fires
    let code = [
        0x0000_0013, // 0x00 NOP
        0x0000_0013,
        0x0000_0013,
        0x0000_0013,
        0x0000_0013,
        0x0000_0013,
        0x0000_0013,
        0x0000_0013,
        enc_i(99, 0, 0, 10, 0x13), // 0x20: x10 = 99
    ];
    for (i, w) in code.iter().enumerate() {
        cpu3.bus.write32(RAM_BASE + (i as u32) * 4, *w).unwrap();
    }
    cpu3.bus
        .write32(RAM_BASE + 0x60, enc_csr(csr_addr::MCAUSE, 0, 2, 13))
        .unwrap();
    cpu3.bus
        .write32(RAM_BASE + 0x64, enc_csr(csr_addr::MEPC, 0, 2, 14))
        .unwrap();
    cpu3.bus.write32(RAM_BASE + 0x68, 0x0000_006F).unwrap();
    cpu3.csr.mtvec = RAM_BASE + 0x60;
    cpu3.run_steps(15);
    assert_eq!(cpu3.reg(13), 3); // Breakpoint
    assert_eq!(cpu3.reg(14), exec_target);
    assert_eq!(cpu3.reg(10), 0); // Trigger stopped before ADDI ran!

    // Load trigger on slot 1
    cpu3.csr.write(csr_addr::TSELECT, 0).unwrap();
    cpu3.csr.write(csr_addr::TDATA1, 0).unwrap(); // disable exec trigger
    cpu3.csr.write(csr_addr::TSELECT, 1).unwrap();
    cpu3.csr.write(csr_addr::TDATA2, RAM_BASE + 0x100).unwrap();
    cpu3.csr
        .write(csr_addr::TDATA1, MCONTROL_LOAD | (1 << 6))
        .unwrap();
    cpu3.bus.write32(RAM_BASE + 0x100, 0xDEAD_BEEF).unwrap();
    cpu3.bus
        .write32(RAM_BASE + 0x40, enc_u(RAM_BASE, 1, 0x37))
        .unwrap();
    cpu3.bus
        .write32(RAM_BASE + 0x44, enc_i(0x100, 1, 0x2, 15, 0x03)) // LW x15, 0x100(x1)
        .unwrap();
    cpu3.pc = RAM_BASE + 0x40;
    cpu3.regs[13] = 0;
    cpu3.run_steps(6);
    assert_eq!(cpu3.reg(13), 3);
    assert_eq!(cpu3.reg(15), 0); // Triggered before writeback
}

#[test]
fn zba_zbb_zbs_and_zicond_extensions() {
    // 1. Disabled by default -> IllegalInstruction (2)
    let mut cpu_dis = Cpu::new(Bus::with_ram_size(
        64 * 1024,
        Uart8250::new_headless(None, None),
    ));
    cpu_dis
        .bus
        .write32(RAM_BASE, enc_r(0x10, 2, 1, 0x2, 3, 0x33))
        .unwrap(); // sh1add
    cpu_dis
        .bus
        .write32(RAM_BASE + 0x40, enc_csr(csr_addr::MCAUSE, 0, 2, 10))
        .unwrap();
    cpu_dis.csr.mtvec = RAM_BASE + 0x40;
    cpu_dis.run_steps(2);
    assert_eq!(cpu_dis.reg(10), 2);

    // 2. Enabled -> all Zba/Zbb/Zbs/Zicond ops execute accurately
    let mut cpu = Cpu::new(Bus::with_ram_size(
        64 * 1024,
        Uart8250::new_headless(None, None),
    ));
    cpu.set_enable_b(true);
    cpu.set_enable_zicond(true);
    cpu.regs[1] = 0x1234_0081;
    cpu.regs[2] = 0x0000_0005;
    cpu.regs[3] = 0;
    let prog = [
        enc_r(0x10, 2, 1, 0x2, 4, 0x33), // x4 = sh1add(x1, x2) = 0x1234_0081*2 + 5
        enc_r(0x10, 2, 1, 0x4, 5, 0x33), // x5 = sh2add
        enc_r(0x10, 2, 1, 0x6, 6, 0x33), // x6 = sh3add
        enc_r(0x20, 2, 1, 0x7, 7, 0x33), // x7 = andn
        enc_r(0x20, 2, 1, 0x6, 8, 0x33), // x8 = orn
        enc_r(0x20, 2, 1, 0x4, 9, 0x33), // x9 = xnor
        enc_r(0x05, 2, 1, 0x6, 10, 0x33), // x10 = max
        enc_r(0x30, 2, 1, 0x1, 11, 0x33), // x11 = rol(x1, 5)
        enc_r(0x30, 2, 1, 0x5, 12, 0x33), // x12 = ror(x1, 5)
        enc_r(0x04, 0, 1, 0x4, 13, 0x33), // x13 = zext.h(x1)
        enc_r(0x14, 2, 1, 0x1, 14, 0x33), // x14 = bset(x1, 5)
        enc_r(0x24, 2, 1, 0x1, 15, 0x33), // x15 = bclr(x1, 5)
        enc_r(0x34, 2, 1, 0x1, 16, 0x33), // x16 = binv(x1, 5)
        enc_r(0x24, 2, 1, 0x5, 17, 0x33), // x17 = bext(x1, 5)
        enc_r(0x07, 3, 2, 0x5, 18, 0x33), // x18 = czero.eqz(x2, 0) -> 0
        enc_r(0x07, 2, 1, 0x5, 19, 0x33), // x19 = czero.eqz(x1, 5) -> x1
        enc_r(0x07, 3, 2, 0x7, 20, 0x33), // x20 = czero.nez(x2, 0) -> x2
        enc_i(0x600, 1, 0x1, 21, 0x13),  // x21 = clz(x1)
        enc_i(0x601, 1, 0x1, 22, 0x13),  // x22 = ctz(x1)
        enc_i(0x602, 1, 0x1, 23, 0x13),  // x23 = cpop(x1)
        enc_i(0x604, 1, 0x1, 24, 0x13),  // x24 = sext.b(0x81) = 0xFFFF_FF81
        enc_i(0x287, 1, 0x5, 25, 0x13),  // x25 = orc.b(0x1234_0081) = 0xFFFF_00FF
        enc_i(0x698, 1, 0x5, 26, 0x13),  // x26 = rev8(x1) = 0x8100_3412
        enc_i(0x280 | 5, 1, 0x1, 27, 0x13), // x27 = bseti(x1, 5)
        enc_i(0x600 | 4, 2, 0x5, 28, 0x13), // x28 = rori(5, 4)
    ];
    for (i, w) in prog.iter().enumerate() {
        cpu.bus.write32(RAM_BASE + (i as u32) * 4, *w).unwrap();
    }
    cpu.run_steps(prog.len() as u64);

    assert_eq!(cpu.reg(4), 0x1234_0081u32.wrapping_shl(1).wrapping_add(5));
    assert_eq!(cpu.reg(5), 0x1234_0081u32.wrapping_shl(2).wrapping_add(5));
    assert_eq!(cpu.reg(6), 0x1234_0081u32.wrapping_shl(3).wrapping_add(5));
    assert_eq!(cpu.reg(7), 0x1234_0081 & !5);
    assert_eq!(cpu.reg(8), 0x1234_0081 | !5);
    assert_eq!(cpu.reg(9), !(0x1234_0081 ^ 5));
    assert_eq!(cpu.reg(10), 0x1234_0081);
    assert_eq!(cpu.reg(11), 0x1234_0081u32.rotate_left(5));
    assert_eq!(cpu.reg(12), 0x1234_0081u32.rotate_right(5));
    assert_eq!(cpu.reg(13), 0x0081);
    assert_eq!(cpu.reg(14), 0x1234_0081 | (1 << 5));
    assert_eq!(cpu.reg(15), 0x1234_0081 & !(1 << 5));
    assert_eq!(cpu.reg(16), 0x1234_0081 ^ (1 << 5));
    assert_eq!(cpu.reg(17), 0);
    assert_eq!(cpu.reg(18), 0);
    assert_eq!(cpu.reg(19), 0x1234_0081);
    assert_eq!(cpu.reg(20), 5);
    assert_eq!(cpu.reg(21), 0x1234_0081u32.leading_zeros());
    assert_eq!(cpu.reg(22), 0x1234_0081u32.trailing_zeros());
    assert_eq!(cpu.reg(23), 0x1234_0081u32.count_ones());
    assert_eq!(cpu.reg(24), 0xFFFF_FF81);
    assert_eq!(cpu.reg(25), 0xFFFF_00FF);
    assert_eq!(cpu.reg(26), 0x8100_3412);
    assert_eq!(cpu.reg(27), 0x1234_0081 | (1 << 5));
    assert_eq!(cpu.reg(28), 5u32.rotate_right(4));
}

#[test]
fn goldfish_rtc_virtio_rng_and_virtio_9p() {
    let dir = std::env::temp_dir().join("ferris_v_9p_share_test");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("hello.txt"), b"hello-9p-world").unwrap();

    let mut bus = Bus::with_ram_size(1024 * 1024, Uart8250::new_headless(None, None));
    bus.machine = MachineKind::Virt;
    bus.virtio_rng = VirtioRng::with_seed(0xABCD_EF01);
    bus.virtio_9p = Virtio9p::with_root(&dir, "host").unwrap();

    // 1. Goldfish RTC: wall clock > 2020 + offset set/read + alarm IRQ via PLIC 11
    let lo = bus.read32(RTC_BASE).unwrap();
    let hi = bus.read32(RTC_BASE + 0x04).unwrap();
    let ns = ((hi as u64) << 32) | (lo as u64);
    assert!(ns > 1_577_836_800_000_000_000); // > 2020-01-01
    bus.write32(RTC_BASE + 0x0C, 0).unwrap();
    bus.write32(RTC_BASE + 0x08, 100).unwrap(); // alarm at t=100ns (already passed)
    bus.write32(RTC_BASE + 0x10, 1).unwrap(); // enable alarm IRQ
    bus.write32(PLIC_BASE + 11 * 4, 1).unwrap(); // prio[11] = 1
    bus.write32(PLIC_BASE + 0x2000, 1 << 11).unwrap(); // M-mode enable source 11
    bus.sync_irqs(false);
    assert!(bus.plic.meip());
    bus.write32(RTC_BASE + 0x1C, 1).unwrap(); // clear interrupt
    bus.sync_irqs(false);
    assert!(!bus.plic.meip());

    // 2. VirtIO-RNG: kick writable buffer and confirm random bytes + PLIC source 2
    assert_eq!(bus.read32(VIRTIO_RNG_BASE + 0x008).unwrap(), 4);
    let r_desc = RAM_BASE + 0x1000;
    let r_avail = RAM_BASE + 0x2000;
    let r_used = RAM_BASE + 0x3000;
    let r_buf = RAM_BASE + 0x4000;
    bus.write32(VIRTIO_RNG_BASE + 0x038, 4).unwrap();
    bus.write32(VIRTIO_RNG_BASE + 0x080, r_desc).unwrap();
    bus.write32(VIRTIO_RNG_BASE + 0x090, r_avail).unwrap();
    bus.write32(VIRTIO_RNG_BASE + 0x0A0, r_used).unwrap();
    bus.write32(VIRTIO_RNG_BASE + 0x044, 1).unwrap();
    bus.write32(r_desc, r_buf).unwrap();
    bus.write32(r_desc + 8, 32).unwrap();
    bus.write16(r_desc + 12, 2).unwrap(); // WRITE
    bus.write16(r_avail + 4, 0).unwrap();
    bus.write16(r_avail + 2, 1).unwrap();
    bus.write32(VIRTIO_RNG_BASE + 0x050, 0).unwrap();
    assert!(bus.dma_touched);
    let mut entropy = [0u8; 32];
    for (i, b) in entropy.iter_mut().enumerate() {
        *b = bus.read8(r_buf + i as u32).unwrap();
    }
    assert!(entropy.iter().any(|&b| b != 0));

    // 3. VirtIO-9p: config tag + Tversion + Tattach + Twalk("..", "hello.txt") + Tlopen + Tread
    assert_eq!(bus.read32(VIRTIO_9P_BASE + 0x008).unwrap(), 9);
    assert_eq!(bus.read16(VIRTIO_9P_BASE + 0x100).unwrap(), 4);
    let mut tag = [0u8; 4];
    for (i, slot) in tag.iter_mut().enumerate() {
        *slot = bus.read8(VIRTIO_9P_BASE + 0x102 + i as u32).unwrap();
    }
    assert_eq!(&tag, b"host");

    let p_desc = RAM_BASE + 0x1_0000;
    let p_avail = RAM_BASE + 0x1_1000;
    let p_used = RAM_BASE + 0x1_2000;
    let p_req = RAM_BASE + 0x1_3000;
    let p_resp = RAM_BASE + 0x1_4000;
    bus.write32(VIRTIO_9P_BASE + 0x038, 4).unwrap();
    bus.write32(VIRTIO_9P_BASE + 0x080, p_desc).unwrap();
    bus.write32(VIRTIO_9P_BASE + 0x090, p_avail).unwrap();
    bus.write32(VIRTIO_9P_BASE + 0x0A0, p_used).unwrap();
    bus.write32(VIRTIO_9P_BASE + 0x044, 1).unwrap();

    let send_9p = |b: &mut Bus, idx_ring: u16, msg_type: u8, payload: &[u8]| -> Vec<u8> {
        let total = (7 + payload.len()) as u32;
        let mut frame = Vec::with_capacity(total as usize);
        frame.extend_from_slice(&total.to_le_bytes());
        frame.push(msg_type);
        frame.extend_from_slice(&1u16.to_le_bytes());
        frame.extend_from_slice(payload);
        for (i, &byte) in frame.iter().enumerate() {
            b.write8(p_req + i as u32, byte).unwrap();
        }
        b.write32(p_desc, p_req).unwrap();
        b.write32(p_desc + 8, frame.len() as u32).unwrap();
        b.write16(p_desc + 12, 1).unwrap(); // NEXT
        b.write16(p_desc + 14, 1).unwrap();
        b.write32(p_desc + 16, p_resp).unwrap();
        b.write32(p_desc + 24, 512).unwrap();
        b.write16(p_desc + 28, 2).unwrap(); // WRITE
        b.write16(p_avail + 4 + (idx_ring as u32 % 4) * 2, 0)
            .unwrap();
        b.write16(p_avail + 2, idx_ring + 1).unwrap();
        b.write32(VIRTIO_9P_BASE + 0x050, 0).unwrap();
        let resp_len = b.read32(p_resp).unwrap() as usize;
        (0..resp_len)
            .map(|i| b.read8(p_resp + i as u32).unwrap())
            .collect()
    };

    // Tversion(100): msize=16384, "9P2000.L"
    let mut tv = Vec::new();
    tv.extend_from_slice(&16384u32.to_le_bytes());
    tv.extend_from_slice(&8u16.to_le_bytes());
    tv.extend_from_slice(b"9P2000.L");
    let rv = send_9p(&mut bus, 0, 100, &tv);
    assert_eq!(rv[4], 101);

    // Tattach(104): fid=1
    let mut ta = Vec::new();
    ta.extend_from_slice(&1u32.to_le_bytes());
    ta.extend_from_slice(&u32::MAX.to_le_bytes());
    ta.extend_from_slice(&0u16.to_le_bytes());
    ta.extend_from_slice(&0u16.to_le_bytes());
    ta.extend_from_slice(&0u32.to_le_bytes());
    assert_eq!(send_9p(&mut bus, 1, 104, &ta)[4], 105);

    // Twalk(110): fid=1 -> newfid=2 through "..", "hello.txt" (".." must stay jailed at root!)
    let mut tw = Vec::new();
    tw.extend_from_slice(&1u32.to_le_bytes());
    tw.extend_from_slice(&2u32.to_le_bytes());
    tw.extend_from_slice(&2u16.to_le_bytes());
    tw.extend_from_slice(&2u16.to_le_bytes());
    tw.extend_from_slice(b"..");
    tw.extend_from_slice(&9u16.to_le_bytes());
    tw.extend_from_slice(b"hello.txt");
    let rw = send_9p(&mut bus, 2, 110, &tw);
    assert_eq!(rw[4], 111);
    assert_eq!(u16::from_le_bytes([rw[7], rw[8]]), 2);

    // Tlopen(12) + Tread(116) on fid=2
    let lo_req = [2u32.to_le_bytes(), 0u32.to_le_bytes()].concat();
    assert_eq!(send_9p(&mut bus, 3, 12, &lo_req)[4], 13);
    let mut tr = Vec::new();
    tr.extend_from_slice(&2u32.to_le_bytes());
    tr.extend_from_slice(&0u64.to_le_bytes());
    tr.extend_from_slice(&64u32.to_le_bytes());
    let rr = send_9p(&mut bus, 4, 116, &tr);
    assert_eq!(rr[4], 117);
    let cnt = u32::from_le_bytes(rr[7..11].try_into().unwrap()) as usize;
    assert_eq!(&rr[11..11 + cnt], b"hello-9p-world");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn vm_snapshot_and_gdb_rcmd_monitor() {
    let snap = std::env::temp_dir().join("ferris_v_snapshot_test.snap");
    let mut cpu = Cpu::new(Bus::with_ram_size(
        64 * 1024,
        Uart8250::new_headless(None, None),
    ));
    let prog = [
        enc_i(10, 0, 0, 1, 0x13),   // ADDI x1, x0, 10
        enc_i(25, 1, 0, 2, 0x13),   // ADDI x2, x1, 25  <-- snapshot after 2 steps
        enc_r(0, 2, 1, 0, 3, 0x33), // ADD x3, x1, x2 (= 45)
        enc_i(7, 3, 0, 4, 0x13),    // ADDI x4, x3, 7 (= 52)
    ];
    for (i, w) in prog.iter().enumerate() {
        cpu.bus.write32(RAM_BASE + (i as u32) * 4, *w).unwrap();
    }
    cpu.run_steps(2);
    assert_eq!(cpu.reg(2), 35);
    snapshot::save_snapshot(&cpu, &snap).unwrap();

    // Mutate another CPU instance, load snapshot, finish remaining 2 steps
    let mut cpu2 = Cpu::new(Bus::with_ram_size(
        16 * 1024,
        Uart8250::new_headless(None, None),
    ));
    cpu2.regs[1] = 0xDEAD_BEEF;
    snapshot::load_snapshot(&mut cpu2, &snap).unwrap();
    cpu2.run_steps(2);
    assert_eq!(cpu2.reg(3), 45);
    assert_eq!(cpu2.reg(4), 52);
    assert_eq!(cpu2.instret, 4);
    let _ = fs::remove_file(&snap);

    // GDB RSP `qRcmd` monitor command test
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        gdb::serve_stream(&mut cpu2, stream)
    });
    let mut cli = TcpStream::connect(addr).unwrap();
    let send_raw = |s: &mut TcpStream, body: &[u8]| {
        let csum: u8 = body.iter().fold(0u8, |a, &b| a.wrapping_add(b));
        s.write_all(b"$").unwrap();
        s.write_all(body).unwrap();
        s.write_all(format!("#{csum:02x}").as_bytes()).unwrap();
    };
    let recv_pkt = |s: &mut TcpStream| -> String {
        let mut b = [0u8; 1];
        let mut out = String::new();
        while s.read(&mut b).unwrap() == 1 {
            if b[0] == b'$' {
                out.clear();
                while s.read(&mut b).unwrap() == 1 && b[0] != b'#' {
                    out.push(b[0] as char);
                }
                let mut cs = [0u8; 2];
                s.read_exact(&mut cs).unwrap();
                return out;
            }
        }
        out
    };
    // "stats" in hex = "7374617473"
    send_raw(&mut cli, b"qRcmd,7374617473");
    let hex_reply = recv_pkt(&mut cli);
    let text: Vec<u8> = (0..hex_reply.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex_reply[i..i + 2], 16).unwrap())
        .collect();
    let text = String::from_utf8(text).unwrap();
    assert!(text.contains("instret=4"));

    send_raw(&mut cli, b"k");
    drop(cli);
    srv.join().unwrap().unwrap();
}

#[test]
fn smp_multi_hart_ipi_lr_sc_plic_snapshot_fdt_and_gdb() {
    // 1. Multi-hart mhartid check + CLINT MSIP IPI wakeup from WFI
    let mut m = Machine::new(
        Bus::with_ram_size(128 * 1024, Uart8250::new_headless(None, None)),
        2,
    );
    let mhartid_csr = enc_csr(csr_addr::MHARTID, 0, 2, 10); // CSRR x10, mhartid
    assert_eq!(m.harts[0].csr.mhartid, 0);
    assert_eq!(m.harts[1].csr.mhartid, 1);

    // Boot both harts: read mhartid into x10; branch to hart0/hart1 path.
    // 0x00: CSRR x10, mhartid
    // 0x04: BNE x10, x0, +24 (to 0x1C)
    // --- hart 0 ---
    // 0x08: LUI x1, 0x02000 (CLINT_BASE)
    // 0x0C: ADDI x2, x0, 1
    // 0x10: SW x2, 4(x1)   -> sets MSIP for hart 1!
    // 0x14: WFI
    // 0x18: JAL x0, -4
    // --- hart 1 ---
    // 0x1C: ADDI x3, x0, 8 (MIP_MSIP = 1 << 3)
    // 0x20: CSRW mie, x3
    // 0x24: LUI x4, 0x80001 -> mtvec / target
    // 0x28: ADDI x4, x4, 0 (actually use 0x8000_0040 for shared buf and 0x8000_0034 for trap)
    // Simplify: enable MIE (mstatus.MIE=8) + mie.MSIE=8, set mtvec=0x8000_0034, wait in WFI,
    // trap handler clears MSIP for hart 1, writes 0xBEEF_1111 to 0x8000_0400, halts via WFI.
    let prog = [
        mhartid_csr,                  // 0x00: x10 = mhartid
        enc_b(0x1C - 0x04, 0, 10, 1), // 0x04: BNE x10, x0, +24 -> 0x1C
        enc_u(CLINT_BASE, 1, 0x37),   // 0x08: LUI x1, CLINT_BASE
        enc_i(1, 0, 0, 2, 0x13),      // 0x0C: ADDI x2, x0, 1
        enc_s(4, 2, 1, 2, 0x23),      // 0x10: SW x2, 4(x1) (msips[1] = 1)
        0x1050_0073,                  // 0x14: WFI
        enc_j(-4, 0),                 // 0x18: loop
        // hart 1 @ 0x1C:
        enc_u(RAM_BASE, 5, 0x37),            // 0x1C: LUI x5, RAM_BASE
        enc_i(0x38, 5, 0, 5, 0x13),          // 0x20: ADDI x5, x5, 0x38 (trap handler)
        enc_csr(csr_addr::MTVEC, 5, 1, 0),   // 0x24: CSRW mtvec, x5
        enc_i(8, 0, 0, 3, 0x13),             // 0x28: ADDI x3, x0, 8 (MSIP/MIE bit 3)
        enc_csr(csr_addr::MIE, 3, 1, 0),     // 0x2C: CSRW mie, x3
        enc_csr(csr_addr::MSTATUS, 3, 1, 0), // 0x30: CSRW mstatus, x3
        0x1050_0073,                         // 0x34: WFI (trap vector will be 0x38!)
        // trap handler @ 0x38:
        enc_u(CLINT_BASE, 6, 0x37),  // 0x38: LUI x6, CLINT_BASE
        enc_s(4, 0, 6, 2, 0x23),     // 0x3C: SW x0, 4(x6) (clear MSIP[1])
        enc_u(RAM_BASE, 7, 0x37),    // 0x40: LUI x7, RAM_BASE
        enc_i(0x2A, 0, 0, 8, 0x13),  // 0x44: ADDI x8, x0, 0x2A
        enc_s(0x400, 8, 7, 2, 0x23), // 0x48: SW x8, 0x400(x7)
        0x1050_0073,                 // 0x4C: WFI
    ];
    for (i, w) in prog.iter().enumerate() {
        m.bus.write32(RAM_BASE + (i as u32) * 4, *w).unwrap();
    }
    m.run_round(32);
    assert_eq!(m.harts[0].reg(10), 0);
    assert_eq!(m.harts[1].reg(10), 1);
    assert_eq!(m.bus.read32(RAM_BASE + 0x400).unwrap(), 0x2A);

    // 2. Cross-hart LR.W / SC.W invalidation
    let mut m_amo = Machine::new(
        Bus::with_ram_size(64 * 1024, Uart8250::new_headless(None, None)),
        2,
    );
    let shared_word = RAM_BASE + 0x200;
    m_amo.bus.write32(shared_word, 0x1111_2222).unwrap();
    // Hart 0: LR.W x2, (x1); SC.W x3, x4, (x1)
    m_amo.harts[0].regs[1] = shared_word;
    m_amo.harts[0].regs[4] = 0x3333_4444;
    m_amo.bus.write32(RAM_BASE, enc_amo(0x02, 0, 1, 2)).unwrap(); // LR.W
    m_amo
        .bus
        .write32(RAM_BASE + 4, enc_amo(0x03, 4, 1, 3))
        .unwrap(); // SC.W
                   // Hart 1: SW x6, 0(x5) to same word
    m_amo.harts[1].pc = RAM_BASE + 0x20;
    m_amo.harts[1].regs[5] = shared_word;
    m_amo.harts[1].regs[6] = 0xCAFE_BABE;
    m_amo
        .bus
        .write32(RAM_BASE + 0x20, enc_s(0, 6, 5, 2, 0x23))
        .unwrap();

    m_amo.step_hart(0); // hart 0 LR.W -> reservation acquired
    assert_eq!(m_amo.harts[0].reg(2), 0x1111_2222);
    assert_eq!(m_amo.bus.smp_reservations[0], Some(shared_word));

    m_amo.step_hart(1); // hart 1 SW -> invalidates hart 0 reservation!
    assert_eq!(m_amo.bus.smp_reservations[0], None);

    m_amo.step_hart(0); // hart 0 SC.W -> MUST fail with rd=1!
    assert_eq!(m_amo.harts[0].reg(3), 1);
    assert_eq!(m_amo.bus.read32(shared_word).unwrap(), 0xCAFE_BABE);

    // 3. Multi-context PLIC isolation: enable UART IRQ 10 on context 3 (hart 1 S-mode) only
    m_amo.bus.plic.write32(4 * 10, 1); // priority[10] = 1
    m_amo.bus.plic.write32(0x2180, 1 << 10); // context 3 enable bit 10 (0x2000 + 3*0x80)
    m_amo.bus.plic.write32(0x200000 + 3 * 0x1000, 0); // context 3 threshold = 0
    m_amo.bus.uart.write8(1, 0x02); // IER.ETBEI -> THRE IRQ pending
    m_amo.bus.sync_irqs(false);
    assert_eq!(m_amo.bus.plic.hart_eip(0), (false, false));
    assert_eq!(m_amo.bus.plic.hart_eip(1), (false, true));

    // 4. SMP FDT generation (4 harts)
    let dtb = fdt::generate_dtb(&FdtConfig {
        machine: MachineKind::Virt,
        ram_size: 64 * 1024 * 1024,
        smp_cpus: 4,
        enable_c: true,
        enable_f: false,
        enable_d: false,
        enable_b: false,
        enable_zicond: false,
        has_disk: false,
        has_rng: true,
        has_9p: false,
        has_net: false,
        bootargs: None,
        initrd: None,
        ..Default::default()
    });
    for node in [b"cpu@0", b"cpu@1", b"cpu@2", b"cpu@3"] {
        assert!(dtb.windows(5).any(|w| w == node));
    }

    // 5. FVSNAP03 multi-hart snapshot save/restore
    let snap = std::env::temp_dir().join("ferris_v_smp_test.snap");
    snapshot::save_machine_snapshot(&m_amo, &snap).unwrap();
    let mut m_restored = Machine::new(
        Bus::with_ram_size(16 * 1024, Uart8250::new_headless(None, None)),
        1,
    );
    snapshot::load_machine_snapshot(&mut m_restored, &snap).unwrap();
    let _ = fs::remove_file(&snap);
    assert_eq!(m_restored.harts.len(), 2);
    assert_eq!(m_restored.harts[1].reg(6), 0xCAFE_BABE);
    assert_eq!(m_restored.bus.read32(shared_word).unwrap(), 0xCAFE_BABE);

    // 6. GDB RSP multi-thread protocol (`qfThreadInfo`, `qC`, `Hg`, `k`)
    m_restored.harts[0].pc = RAM_BASE + 0x10;
    m_restored.harts[1].pc = RAM_BASE + 0x44;
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        gdb::serve_machine_stream(&mut m_restored, stream)
    });
    let mut cli = TcpStream::connect(addr).unwrap();
    let send_raw = |s: &mut TcpStream, body: &[u8]| {
        let csum: u8 = body.iter().fold(0u8, |a, &b| a.wrapping_add(b));
        s.write_all(b"$").unwrap();
        s.write_all(body).unwrap();
        s.write_all(format!("#{csum:02x}").as_bytes()).unwrap();
    };
    let recv_pkt = |s: &mut TcpStream| -> String {
        let mut b = [0u8; 1];
        let mut out = String::new();
        while s.read(&mut b).unwrap() == 1 {
            if b[0] == b'$' {
                out.clear();
                while s.read(&mut b).unwrap() == 1 && b[0] != b'#' {
                    out.push(b[0] as char);
                }
                let mut cs = [0u8; 2];
                s.read_exact(&mut cs).unwrap();
                return out;
            }
        }
        out
    };
    send_raw(&mut cli, b"qfThreadInfo");
    assert_eq!(recv_pkt(&mut cli), "m1,2");
    send_raw(&mut cli, b"qsThreadInfo");
    assert_eq!(recv_pkt(&mut cli), "l");
    send_raw(&mut cli, b"qC");
    assert_eq!(recv_pkt(&mut cli), "QC1");
    send_raw(&mut cli, b"Hg2");
    assert_eq!(recv_pkt(&mut cli), "OK");
    send_raw(&mut cli, b"qC");
    assert_eq!(recv_pkt(&mut cli), "QC2");
    send_raw(&mut cli, b"p20"); // PC (regnum 32 = 0x20) of thread 2 (hart 1)
    let le = (RAM_BASE + 0x44).to_le_bytes();
    assert_eq!(
        recv_pkt(&mut cli),
        format!("{:02x}{:02x}{:02x}{:02x}", le[0], le[1], le[2], le[3])
    );
    send_raw(&mut cli, b"k");
    drop(cli);
    srv.join().unwrap().unwrap();
}

#[test]
fn virtio_net_slirp_and_loopback_tests() {
    // Helper to configure queue `q_sel` on VirtIO-Net MMIO at VIRTIO_NET_BASE.
    let setup_queue = |bus: &mut Bus, q_sel: u32, base: u32| {
        let desc = base;
        let avail = base + 0x200;
        let used = base + 0x400;
        bus.write32(VIRTIO_NET_BASE + 0x030, q_sel).unwrap();
        assert_eq!(bus.read32(VIRTIO_NET_BASE + 0x034).unwrap(), 128);
        bus.write32(VIRTIO_NET_BASE + 0x038, 8).unwrap();
        bus.write32(VIRTIO_NET_BASE + 0x080, desc).unwrap();
        bus.write32(VIRTIO_NET_BASE + 0x084, 0).unwrap();
        bus.write32(VIRTIO_NET_BASE + 0x090, avail).unwrap();
        bus.write32(VIRTIO_NET_BASE + 0x094, 0).unwrap();
        bus.write32(VIRTIO_NET_BASE + 0x0A0, used).unwrap();
        bus.write32(VIRTIO_NET_BASE + 0x0A4, 0).unwrap();
        bus.write32(VIRTIO_NET_BASE + 0x044, 1).unwrap();
    };
    let post_desc = |bus: &mut Bus, base: u32, slot: u16, buf: u32, len: u32, write: bool| {
        let desc = base + (slot as u32) * 16;
        bus.write32(desc, buf).unwrap();
        bus.write32(desc + 4, 0).unwrap();
        bus.write32(desc + 8, len).unwrap();
        bus.write16(desc + 12, if write { 2 } else { 0 }).unwrap();
        bus.write16(desc + 14, 0).unwrap();
        let avail = base + 0x200;
        let idx = bus.read16(avail + 2).unwrap();
        bus.write16(avail + 4 + ((idx % 8) as u32) * 2, slot)
            .unwrap();
        bus.write16(avail + 2, idx.wrapping_add(1)).unwrap();
    };

    // 1. Loopback MMIO roundtrip
    let mut bus = Bus::with_ram_size(512 * 1024, Uart8250::new_headless(None, None));
    bus.virtio_net = VirtioNet::with_mode(NetMode::Loopback).unwrap();
    assert_eq!(bus.read32(VIRTIO_NET_BASE).unwrap(), 0x7472_6976);
    assert_eq!(bus.read32(VIRTIO_NET_BASE + 0x008).unwrap(), 1); // DeviceID = Net
    for (i, &b) in GUEST_MAC.iter().enumerate() {
        assert_eq!(bus.read8(VIRTIO_NET_BASE + 0x100 + i as u32).unwrap(), b);
    }
    assert_eq!(bus.read16(VIRTIO_NET_BASE + 0x106).unwrap(), 1); // LINK_UP

    let rx_q = RAM_BASE + 0x1000;
    let tx_q = RAM_BASE + 0x2000;
    let rx_buf = RAM_BASE + 0x4000;
    let tx_buf = RAM_BASE + 0x5000;
    setup_queue(&mut bus, 0, rx_q);
    setup_queue(&mut bus, 1, tx_q);
    post_desc(&mut bus, rx_q, 0, rx_buf, 1600, true);

    let mut test_pkt = [0u8; 12 + 14 + 4];
    test_pkt[12..18].copy_from_slice(&[0xFF; 6]);
    test_pkt[18..24].copy_from_slice(&GUEST_MAC);
    test_pkt[24..26].copy_from_slice(&0x88B5u16.to_be_bytes());
    test_pkt[26..30].copy_from_slice(b"PING");
    for (i, &b) in test_pkt.iter().enumerate() {
        bus.write8(tx_buf + i as u32, b).unwrap();
    }
    post_desc(&mut bus, tx_q, 0, tx_buf, test_pkt.len() as u32, false);
    bus.write32(VIRTIO_NET_BASE + 0x050, 1).unwrap(); // kick TX
    assert!(bus.dma_touched);
    assert_eq!(bus.read16(rx_q + 0x402).unwrap(), 1); // RX used_idx == 1
    assert_eq!(bus.read32(rx_q + 0x408).unwrap(), test_pkt.len() as u32);
    assert_eq!(
        bus.read32(rx_buf + 26).unwrap(),
        u32::from_le_bytes(*b"PING")
    );
    assert!(bus.virtio_net.irq_pending());
    assert!(bus.plic.snapshot_raw().1 & (1 << 4) != 0);

    // 2. SLIRP backend: ARP, DHCP, ICMP echo, and live TCP echo over localhost
    let mut slirp = slirp::SlirpBackend::new(slirp::parse_net_spec("user").unwrap()).unwrap();

    // ARP request for GATEWAY_IP
    let mut arp = Vec::new();
    arp.extend_from_slice(&[0xFF; 6]);
    arp.extend_from_slice(&GUEST_MAC);
    arp.extend_from_slice(&0x0806u16.to_be_bytes());
    arp.extend_from_slice(&1u16.to_be_bytes());
    arp.extend_from_slice(&0x0800u16.to_be_bytes());
    arp.extend_from_slice(&[6, 4]);
    arp.extend_from_slice(&1u16.to_be_bytes()); // REQUEST
    arp.extend_from_slice(&GUEST_MAC);
    arp.extend_from_slice(&GUEST_IP);
    arp.extend_from_slice(&[0u8; 6]);
    arp.extend_from_slice(&GATEWAY_IP);
    slirp.tx_frame(&arp);
    let arp_reply = slirp.next_rx().expect("expected ARP reply");
    assert_eq!(&arp_reply[6..12], &GATEWAY_MAC);
    assert_eq!(u16::from_be_bytes([arp_reply[20], arp_reply[21]]), 2); // REPLY

    // DHCP DISCOVER -> OFFER
    let mut dhcp_frame = vec![0u8; 14 + 20 + 8 + 244];
    dhcp_frame[..6].copy_from_slice(&[0xFF; 6]);
    dhcp_frame[6..12].copy_from_slice(&GUEST_MAC);
    dhcp_frame[12..14].copy_from_slice(&0x0800u16.to_be_bytes());
    dhcp_frame[14] = 0x45;
    let total_len = (20 + 8 + 244) as u16;
    dhcp_frame[16..18].copy_from_slice(&total_len.to_be_bytes());
    dhcp_frame[23] = 17; // UDP
    dhcp_frame[30..34].copy_from_slice(&[255; 4]);
    dhcp_frame[34..36].copy_from_slice(&68u16.to_be_bytes());
    dhcp_frame[36..38].copy_from_slice(&67u16.to_be_bytes());
    dhcp_frame[38..40].copy_from_slice(&(8 + 244u16).to_be_bytes());
    dhcp_frame[42] = 1; // BOOTREQUEST
    dhcp_frame[43] = 1;
    dhcp_frame[44] = 6;
    dhcp_frame[46..50].copy_from_slice(&0x1234_5678u32.to_be_bytes());
    dhcp_frame[42 + 236..42 + 240].copy_from_slice(b"\x63\x82\x53\x63");
    dhcp_frame[42 + 240..42 + 244].copy_from_slice(&[53, 1, 1, 255]); // DISCOVER
    slirp.tx_frame(&dhcp_frame);
    let dhcp_offer = slirp.next_rx().expect("expected DHCP OFFER");
    assert_eq!(&dhcp_offer[42 + 16..42 + 20], &GUEST_IP);

    // ICMP Echo Request -> Reply
    let mut icmp_frame = vec![0u8; 14 + 20 + 12];
    icmp_frame[..6].copy_from_slice(&GATEWAY_MAC);
    icmp_frame[6..12].copy_from_slice(&GUEST_MAC);
    icmp_frame[12..14].copy_from_slice(&0x0800u16.to_be_bytes());
    icmp_frame[14] = 0x45;
    icmp_frame[16..18].copy_from_slice(&32u16.to_be_bytes());
    icmp_frame[23] = 1; // ICMP
    icmp_frame[26..30].copy_from_slice(&GUEST_IP);
    icmp_frame[30..34].copy_from_slice(&GATEWAY_IP);
    icmp_frame[34] = 8; // Echo request
    icmp_frame[38..46].copy_from_slice(b"\x00\x01\x00\x02ECHO");
    slirp.tx_frame(&icmp_frame);
    let icmp_reply = slirp.next_rx().expect("expected ICMP echo reply");
    assert_eq!(icmp_reply[34], 0); // Echo reply
    assert_eq!(slirp::internet_checksum(&icmp_reply[14..34]), 0);
    assert_eq!(slirp::internet_checksum(&icmp_reply[34..]), 0);

    // TCP echo over SLIRP NAT to local TcpListener (via 10.0.2.2 -> 127.0.0.1)
    let tcp_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let srv_port = tcp_listener.local_addr().unwrap().port();
    let srv_handle = thread::spawn(move || {
        let (mut sock, _) = tcp_listener.accept().unwrap();
        let mut buf = [0u8; 5];
        sock.read_exact(&mut buf).unwrap();
        assert_eq!(&buf, b"hello");
        sock.write_all(b"world").unwrap();
    });

    let build_guest_tcp =
        |sport: u16, dport: u16, seq: u32, ack: u32, flags: u8, payload: &[u8]| {
            let mut frame = vec![0u8; 14 + 20 + 20 + payload.len()];
            frame[..6].copy_from_slice(&GATEWAY_MAC);
            frame[6..12].copy_from_slice(&GUEST_MAC);
            frame[12..14].copy_from_slice(&0x0800u16.to_be_bytes());
            frame[14] = 0x45;
            frame[16..18].copy_from_slice(&((40 + payload.len()) as u16).to_be_bytes());
            frame[23] = 6; // TCP
            frame[26..30].copy_from_slice(&GUEST_IP);
            frame[30..34].copy_from_slice(&GATEWAY_IP);
            frame[34..36].copy_from_slice(&sport.to_be_bytes());
            frame[36..38].copy_from_slice(&dport.to_be_bytes());
            frame[38..42].copy_from_slice(&seq.to_be_bytes());
            frame[42..46].copy_from_slice(&ack.to_be_bytes());
            frame[46] = 0x50;
            frame[47] = flags;
            frame[48..50].copy_from_slice(&65535u16.to_be_bytes());
            frame[54..].copy_from_slice(payload);
            frame
        };

    slirp.tx_frame(&build_guest_tcp(45000, srv_port, 1000, 0, 0x02, &[])); // SYN (nonblocking)
    let mut syn_ack = None;
    for _ in 0..100 {
        slirp.poll();
        if let Some(pkt) = slirp.next_rx() {
            if pkt.len() >= 54 && pkt[47] == 0x12 {
                syn_ack = Some(pkt);
                break;
            }
        }
        thread::sleep(std::time::Duration::from_millis(2));
    }
    let syn_ack = syn_ack.expect("expected async SYN-ACK");
    assert_eq!(syn_ack[47], 0x12);
    let host_isn = u32::from_be_bytes(syn_ack[38..42].try_into().unwrap());

    // Send "lo" (seq=1004) OUT OF ORDER before "hel" (seq=1001) -> verify OOO reassembly!
    slirp.tx_frame(&build_guest_tcp(
        45000,
        srv_port,
        1004,
        host_isn.wrapping_add(1),
        0x18,
        b"lo",
    ));
    let _ooo_ack = slirp.next_rx().expect("expected cumulative ACK");
    slirp.tx_frame(&build_guest_tcp(
        45000,
        srv_port,
        1001,
        host_isn.wrapping_add(1),
        0x18,
        b"hel",
    ));
    let _ack = slirp.next_rx().expect("expected ACK for reassembled hello");

    let mut received_world = Vec::new();
    for _ in 0..100 {
        slirp.poll();
        while let Some(pkt) = slirp.next_rx() {
            if pkt.len() > 54 && (pkt[47] & 0x08) != 0 {
                received_world.extend_from_slice(&pkt[54..]);
            }
        }
        if !received_world.is_empty() {
            break;
        }
        thread::sleep(std::time::Duration::from_millis(5));
    }
    assert_eq!(&received_world, b"world");
    srv_handle.join().unwrap();
}

#[test]
fn hardening_9p_link_and_gdb_asid_breakpoint_scoping() {
    // 1. 9P2000.L hard link (`Tlink` = 70) roundtrip via VirtIO-9p MMIO
    let dir = std::env::temp_dir().join("ferris_v_9p_link_test");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("orig.txt"), b"hardlink-ok").unwrap();

    let mut bus = Bus::with_ram_size(512 * 1024, Uart8250::new_headless(None, None));
    bus.virtio_9p = Virtio9p::with_root(&dir, "host").unwrap();
    let q_base = RAM_BASE + 0x1000;
    let desc = q_base;
    let avail = q_base + 0x200;
    let used = q_base + 0x400;
    let req_buf = RAM_BASE + 0x3000;
    let resp_buf = RAM_BASE + 0x4000;
    bus.write32(VIRTIO_9P_BASE + 0x030, 0).unwrap();
    bus.write32(VIRTIO_9P_BASE + 0x038, 8).unwrap();
    bus.write32(VIRTIO_9P_BASE + 0x080, desc).unwrap();
    bus.write32(VIRTIO_9P_BASE + 0x090, avail).unwrap();
    bus.write32(VIRTIO_9P_BASE + 0x0A0, used).unwrap();
    bus.write32(VIRTIO_9P_BASE + 0x044, 1).unwrap();

    let p9_call = |bus: &mut Bus, mtype: u8, tag: u16, body: &[u8]| -> Vec<u8> {
        let total = (7 + body.len()) as u32;
        let mut req = Vec::with_capacity(total as usize);
        req.extend_from_slice(&total.to_le_bytes());
        req.push(mtype);
        req.extend_from_slice(&tag.to_le_bytes());
        req.extend_from_slice(body);
        for (i, &b) in req.iter().enumerate() {
            bus.write8(req_buf + i as u32, b).unwrap();
        }
        bus.write32(desc, req_buf).unwrap();
        bus.write32(desc + 4, 0).unwrap();
        bus.write32(desc + 8, req.len() as u32).unwrap();
        bus.write16(desc + 12, 1).unwrap(); // NEXT
        bus.write16(desc + 14, 1).unwrap();
        bus.write32(desc + 16, resp_buf).unwrap();
        bus.write32(desc + 20, 0).unwrap();
        bus.write32(desc + 24, 512).unwrap();
        bus.write16(desc + 28, 2).unwrap(); // WRITE
        bus.write16(desc + 30, 0).unwrap();

        let idx = bus.read16(avail + 2).unwrap();
        bus.write16(avail + 4 + ((idx % 8) as u32) * 2, 0).unwrap();
        bus.write16(avail + 2, idx.wrapping_add(1)).unwrap();
        bus.write32(VIRTIO_9P_BASE + 0x050, 0).unwrap();

        let rlen = bus.read32(used + 8).unwrap() as usize;
        (0..rlen)
            .map(|i| bus.read8(resp_buf + i as u32).unwrap())
            .collect()
    };

    // Tattach fid=1
    let mut b_attach = Vec::new();
    b_attach.extend_from_slice(&1u32.to_le_bytes());
    b_attach.extend_from_slice(&u32::MAX.to_le_bytes());
    b_attach.extend_from_slice(&0u16.to_le_bytes());
    b_attach.extend_from_slice(&4u16.to_le_bytes());
    b_attach.extend_from_slice(b"host");
    assert_eq!(p9_call(&mut bus, 104, 1, &b_attach)[4], 105);

    // Twalk fid=1 -> newfid=2 ("orig.txt")
    let mut b_walk = Vec::new();
    b_walk.extend_from_slice(&1u32.to_le_bytes());
    b_walk.extend_from_slice(&2u32.to_le_bytes());
    b_walk.extend_from_slice(&1u16.to_le_bytes());
    b_walk.extend_from_slice(&8u16.to_le_bytes());
    b_walk.extend_from_slice(b"orig.txt");
    assert_eq!(p9_call(&mut bus, 110, 2, &b_walk)[4], 111);

    // Tlink (70): dfid=1, fid=2, name="linked.txt" -> Rlink (71)
    let mut b_link = Vec::new();
    b_link.extend_from_slice(&1u32.to_le_bytes());
    b_link.extend_from_slice(&2u32.to_le_bytes());
    b_link.extend_from_slice(&10u16.to_le_bytes());
    b_link.extend_from_slice(b"linked.txt");
    assert_eq!(p9_call(&mut bus, 70, 3, &b_link)[4], 71);
    assert_eq!(fs::read(dir.join("linked.txt")).unwrap(), b"hardlink-ok");

    let _ = fs::remove_dir_all(&dir);

    // 2. GDB U-mode ASID-scoped breakpoint: set under ASID 1, skip under ASID 2, hit under ASID 1
    let mut cpu = Cpu::new(Bus::with_ram_size(
        128 * 1024,
        Uart8250::new_headless(None, None),
    ));
    let l1_pa = RAM_BASE + 0x10000;
    let l0_pa = RAM_BASE + 0x11000;
    let code_pa = RAM_BASE + 0x12000;
    // Map VA 0x0040_0000 -> code_pa (U|X|R|V|A = 0x5B)
    cpu.bus
        .write32(l1_pa + 4, ((l0_pa >> 12) << 10) | 0x01)
        .unwrap();
    cpu.bus
        .write32(l0_pa, ((code_pa >> 12) << 10) | 0x5B)
        .unwrap();
    // Program at VA 0x0040_0000: 3 NOPs
    for i in 0..4u32 {
        cpu.bus
            .write32(code_pa + i * 4, enc_i(0, 0, 0, 0, 0x13))
            .unwrap();
    }
    cpu.priv_mode = PRIV_USER;
    cpu.pc = 0x0040_0000;
    let satp_asid1 = 0x8000_0000 | (1 << 22) | (l1_pa >> 12);
    let satp_asid2 = 0x8000_0000 | (2 << 22) | (l1_pa >> 12);
    cpu.csr.satp = satp_asid1;

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        gdb::serve_stream(&mut cpu, stream)
    });
    let mut cli = TcpStream::connect(addr).unwrap();
    let send_raw = |s: &mut TcpStream, body: &[u8]| {
        let csum: u8 = body.iter().fold(0u8, |a, &b| a.wrapping_add(b));
        s.write_all(b"$").unwrap();
        s.write_all(body).unwrap();
        s.write_all(format!("#{csum:02x}").as_bytes()).unwrap();
    };
    let recv_pkt = |s: &mut TcpStream| -> String {
        let mut b = [0u8; 1];
        let mut out = String::new();
        while s.read(&mut b).unwrap() == 1 {
            if b[0] == b'$' {
                out.clear();
                while s.read(&mut b).unwrap() == 1 && b[0] != b'#' {
                    out.push(b[0] as char);
                }
                let mut cs = [0u8; 2];
                s.read_exact(&mut cs).unwrap();
                return out;
            }
        }
        out
    };
    // Set Z0 at 0x0040_0004 while current ASID == 1 and priv == PRIV_USER
    send_raw(&mut cli, b"Z0,400004,4");
    assert_eq!(recv_pkt(&mut cli), "OK");
    // Under ASID 1, continuing from 0x0040_0000 stops cleanly at 0x0040_0004 (priv remains PRIV_USER)
    send_raw(&mut cli, b"c");
    assert_eq!(recv_pkt(&mut cli), "S05");
    send_raw(&mut cli, b"p20");
    let le_pc1 = 0x0040_0004u32.to_le_bytes();
    assert_eq!(
        recv_pkt(&mut cli),
        format!(
            "{:02x}{:02x}{:02x}{:02x}",
            le_pc1[0], le_pc1[1], le_pc1[2], le_pc1[3]
        )
    );

    // Switch SATP (CSR 0x180 -> regnum 65 + 0x180 = 449 = 0x1c1) to ASID 2, write EBREAK at 0x0040_0008,
    // and continue from 0x0040_0000 -> ASID-1 breakpoint at 0x0040_0004 must NOT trigger under ASID 2!
    let le_asid2 = satp_asid2.to_le_bytes();
    let p_asid2 = format!(
        "P1c1={:02x}{:02x}{:02x}{:02x}",
        le_asid2[0], le_asid2[1], le_asid2[2], le_asid2[3]
    );
    send_raw(&mut cli, p_asid2.as_bytes());
    assert_eq!(recv_pkt(&mut cli), "OK");
    send_raw(&mut cli, b"M400008,4:73001000");
    assert_eq!(recv_pkt(&mut cli), "OK");
    send_raw(&mut cli, b"c400000");
    assert_eq!(recv_pkt(&mut cli), "S05");
    send_raw(&mut cli, b"p20"); // Must have passed 0x400004 and stopped at EBREAK 0x400008!
    let le_pc2 = 0x0040_0008u32.to_le_bytes();
    assert_eq!(
        recv_pkt(&mut cli),
        format!(
            "{:02x}{:02x}{:02x}{:02x}",
            le_pc2[0], le_pc2[1], le_pc2[2], le_pc2[3]
        )
    );

    send_raw(&mut cli, b"k");
    drop(cli);
    srv.join().unwrap().unwrap();
}

#[test]
fn custom_isa_extension_and_coverage_map() {
    // Seed cacc CSR (0x800) with 10, execute mac4 (4x8-bit dot product), crc32c, mix,
    // loop branch to exercise CoverageMap, then execute unknown funct3=7 to verify Trap::IllegalInstruction.
    let prog = [
        // x1 = 10; csrrw x0, 0x800, x1
        enc_i(10, 0, 0, 1, 0x13),
        enc_csr(0x800, 1, 1, 0),
        // x2 = 0x0102_0304 (signed bytes: 4, 3, 2, 1), x3 = 0x0504_0302 (2, 3, 4, 5)
        // dot = 4*2 + 3*3 + 2*4 + 1*5 = 8 + 9 + 8 + 5 = 30; cacc = 10 + 30 = 40
        enc_u(0x0102_0000, 2, 0x37),
        enc_i(0x304, 2, 0, 2, 0x13),
        enc_u(0x0504_0000, 3, 0x37),
        enc_i(0x302, 3, 0, 3, 0x13),
        enc_r(0, 3, 2, 0, 4, OPCODE_CUSTOM0), // mac4 x4, x2, x3 -> x4 = 40
        enc_csr(0x800, 0, 2, 5),              // csrr x5, 0x800 -> x5 = 40
        enc_r(0, 3, 2, 1, 6, OPCODE_CUSTOM0), // crc32c x6, x2, x3
        enc_r(0, 3, 2, 2, 7, OPCODE_CUSTOM0), // mix x7, x2, x3
        // Loop 3 times: x8 = 3; loop: addi x8, x8, -1; bne x8, x0, -4
        enc_i(3, 0, 0, 8, 0x13),
        enc_i(-1, 8, 0, 8, 0x13),
        enc_b(-4, 0, 8, 1),
        // Set mtvec = RAM_BASE + 0x100, then trigger illegal custom funct3=7
        enc_i(0x100, 0, 0, 9, 0x13),
        enc_u(RAM_BASE, 10, 0x37),
        enc_r(0, 10, 9, 0, 9, 0x33),
        enc_csr(csr_addr::MTVEC, 9, 1, 0),
        enc_r(0, 3, 2, 7, 11, OPCODE_CUSTOM0), // illegal custom-0 funct3=7
        enc_i(0, 0, 0, 0, 0x13),
    ];
    let (mut cpu, _) = make_cpu(&prog);
    cpu.extension = Some(Box::new(CustomDemoExt::new()));
    cpu.coverage = Some(Box::new(CoverageMap::new()));
    // Trap handler at RAM_BASE + 0x100: csrr x12, mcause; wfi
    cpu.bus
        .write32(RAM_BASE + 0x100, enc_csr(csr_addr::MCAUSE, 0, 2, 12))
        .unwrap();
    cpu.bus
        .write32(RAM_BASE + 0x104, enc_i(0, 0, 0, 0, 0x13))
        .unwrap();

    cpu.run_steps(40);
    assert_eq!(cpu.reg(4), 40);
    assert_eq!(cpu.reg(5), 40);
    let expected_mix = (0x0102_0304u32.rotate_left(13) ^ 0x0504_0302u32).wrapping_add(0x9E37_79B9);
    assert_eq!(cpu.reg(7), expected_mix);
    let mut crc = 0x0102_0304u32 ^ 0x0504_0302u32;
    for _ in 0..32 {
        let m = (crc & 1).wrapping_neg();
        crc = (crc >> 1) ^ (0x82F6_3B78 & m);
    }
    assert_eq!(cpu.reg(6), crc);
    assert_eq!(cpu.reg(12), 2); // Trap::IllegalInstruction

    let cov = cpu.coverage.as_ref().unwrap();
    assert!(cov.unique_edges >= 2);
    assert!(cov.total_edges >= 3);
}

#[test]
fn cow_snapshot_microsecond_reset_and_timeline() {
    // Program writes sentinel words to 3 distinct 4 KiB pages, then spins.
    let prog = [
        enc_u(0x8000_2000, 1, 0x37),
        enc_s(0, 10, 1, 2, 0x23),
        enc_u(0x8000_5000, 2, 0x37),
        enc_s(0, 11, 2, 2, 0x23),
        enc_u(0x8000_8000, 3, 0x37),
        enc_s(0, 12, 3, 2, 0x23),
        enc_j(0, 0),
    ];
    let (mut cpu, _) = make_cpu(&prog);
    cpu.set_reg(10, 0x1111_2222);
    cpu.set_reg(11, 0x3333_4444);
    cpu.set_reg(12, 0x5555_6666);

    let baseline = CowSnapshot::capture(&mut cpu);
    cpu.run_steps(20);
    assert_eq!(cpu.bus.read32(0x8000_2000).unwrap(), 0x1111_2222);
    assert_eq!(cpu.bus.read32(0x8000_5000).unwrap(), 0x3333_4444);
    assert_eq!(cpu.bus.read32(0x8000_8000).unwrap(), 0x5555_6666);
    assert_eq!(CowSnapshot::dirty_page_count(&cpu.bus), 3);

    assert_eq!(baseline.restore(&mut cpu), 3);
    assert_eq!(cpu.pc, RAM_BASE);
    assert_eq!(cpu.instret, 0);
    assert_eq!(cpu.bus.read32(0x8000_2000).unwrap(), 0);
    assert_eq!(cpu.bus.read32(0x8000_5000).unwrap(), 0);
    assert_eq!(cpu.bus.read32(0x8000_8000).unwrap(), 0);

    for _ in 0..1000 {
        cpu.bus.write32(0x8000_2000, 0xDEAD_BEEF).unwrap();
        assert_eq!(baseline.restore(&mut cpu), 1);
    }

    let mut timeline = CowTimeline::new(std::slice::from_ref(&cpu.hart), &mut cpu.bus, 16);
    cpu.run_steps(2); // T1: wrote 0x8000_2000 only
    let t1_ins = cpu.instret;
    timeline.capture(std::slice::from_ref(&cpu.hart), &mut cpu.bus);
    cpu.run_steps(4); // T2: wrote 0x8000_5000 & 0x8000_8000
    assert_eq!(cpu.bus.read32(0x8000_8000).unwrap(), 0x5555_6666);

    assert_eq!(
        timeline.rewind_to_at_or_before(t1_ins, std::slice::from_mut(&mut cpu.hart), &mut cpu.bus),
        Some(t1_ins)
    );
    assert_eq!(cpu.bus.read32(0x8000_2000).unwrap(), 0x1111_2222);
    assert_eq!(cpu.bus.read32(0x8000_5000).unwrap(), 0);
    assert_eq!(cpu.bus.read32(0x8000_8000).unwrap(), 0);

    assert_eq!(
        timeline.rewind_to_at_or_before(0, std::slice::from_mut(&mut cpu.hart), &mut cpu.bus),
        Some(0)
    );
    assert_eq!(cpu.bus.read32(0x8000_2000).unwrap(), 0);
}

#[test]
fn basic_block_cache_smc_and_midblock_trap_pc() {
    let new_addi = enc_i(99, 0, 0, 10, 0x13);
    let hi20 = new_addi & 0xFFFF_F000;
    let lo12 = new_addi & 0xFFF;
    let smc_prog = [
        enc_u(RAM_BASE, 1, 0x37),
        enc_u(hi20, 2, 0x37),
        enc_i(lo12 as i32, 2, 6, 2, 0x13), // ORI
        enc_i(0, 0, 0, 0, 0x13),
        enc_s(0x14, 2, 1, 2, 0x23), // SW x2, 0x14(x1) patches next instruction
        enc_i(11, 0, 0, 10, 0x13),  // 0x14: replaced with ADDI x10, x0, 99
        enc_j(0, 0),
    ];
    let (mut cpu, _) = make_cpu(&smc_prog);
    cpu.run_steps(20);
    assert_eq!(cpu.reg(10), 99);

    let trap_prog = [
        enc_i(1, 0, 0, 5, 0x13),
        enc_i(2, 0, 0, 6, 0x13),
        enc_i(3, 0, 0, 7, 0x13),
        enc_i(0, 0, 2, 10, 0x03), // +0x0C: LW x10, 0(x0) -> LoadAccessFault(0)
        enc_i(4, 0, 0, 8, 0x13),
        enc_j(0, 0),
    ];
    let (mut cpu2, _) = make_cpu(&trap_prog);
    cpu2.csr.mtvec = RAM_BASE + 0x100;
    cpu2.bus.write32(RAM_BASE + 0x100, enc_j(0, 0)).unwrap();
    cpu2.run_steps(10);
    assert_eq!(cpu2.reg(5), 1);
    assert_eq!(cpu2.reg(6), 2);
    assert_eq!(cpu2.reg(7), 3);
    assert_eq!(cpu2.reg(8), 0);
    assert_eq!(cpu2.csr.mepc, RAM_BASE + 0x0C);
    assert_eq!(cpu2.csr.mcause, 5);
}

#[test]
fn deterministic_replay_and_gdb_reverse_debugging() {
    let (tx, rx) = mpsc::channel();
    let uart = Uart8250::new_headless(Some(rx), None);
    let mut bus1 = Bus::with_ram_size(1024 * 1024, uart);
    bus1.recorder = ReplayTape::record();

    let rec_prog = [
        enc_u(UART_BASE, 1, 0x37),
        enc_i(5, 1, 4, 5, 0x03),
        enc_i(1, 5, 7, 2, 0x13),
        enc_b(-8, 0, 2, 0),
        enc_i(0, 1, 4, 5, 0x03),
        enc_u(RTC_BASE, 3, 0x37),
        enc_i(0, 3, 2, 6, 0x03),
        enc_j(0, 0),
    ];
    let mut raw = Vec::new();
    for inst in rec_prog {
        raw.extend_from_slice(&inst.to_le_bytes());
    }
    bus1.load_bytes(RAM_BASE, &raw).unwrap();
    let mut cpu1 = Cpu::new(bus1);
    cpu1.run_steps(500);
    tx.send(b'Z').unwrap();
    cpu1.run_steps(600);
    assert_eq!(cpu1.reg(5), b'Z' as u32);
    let recorded_rtc = cpu1.reg(6);
    assert!(!cpu1.bus.recorder.events.is_empty());

    let tmp_rec = std::env::temp_dir().join("ferris_v_replay_test.rec");
    cpu1.bus.recorder.save_file(&tmp_rec).unwrap();

    let mut bus2 = Bus::with_ram_size(1024 * 1024, Uart8250::new_headless(None, None));
    bus2.load_bytes(RAM_BASE, &raw).unwrap();
    bus2.recorder = ReplayTape::load_file(&tmp_rec).unwrap();
    let _ = fs::remove_file(&tmp_rec);
    let mut cpu2 = Cpu::new(bus2);
    cpu2.run_steps(1100);
    assert_eq!(cpu2.reg(5), b'Z' as u32);
    assert_eq!(cpu2.reg(6), recorded_rtc);

    let tt_prog = [
        enc_i(1, 10, 0, 10, 0x13), // 0x8000_0000: x10 += 1
        enc_i(2, 10, 0, 10, 0x13), // 0x8000_0004: x10 += 2 (x10 == 3 after)
        enc_i(4, 10, 0, 10, 0x13), // 0x8000_0008: x10 += 4 (x10 == 7 after)
        enc_i(8, 10, 0, 10, 0x13), // 0x8000_000C: x10 += 8 (x10 == 15 after)
        0x0010_0073,               // 0x8000_0010: EBREAK
    ];
    let (mut cpu3, _) = make_cpu(&tt_prog);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        gdb::serve_stream_time_travel(&mut cpu3, stream).unwrap();
        cpu3
    });
    let mut cli = TcpStream::connect(addr).unwrap();
    let send_raw = |s: &mut TcpStream, body: &[u8]| {
        let csum: u8 = body.iter().fold(0u8, |a, &b| a.wrapping_add(b));
        s.write_all(b"$").unwrap();
        s.write_all(body).unwrap();
        s.write_all(format!("#{csum:02x}").as_bytes()).unwrap();
    };
    let recv_pkt = |s: &mut TcpStream| -> String {
        let mut b = [0u8; 1];
        let mut out = String::new();
        while s.read(&mut b).unwrap() == 1 {
            if b[0] == b'$' {
                out.clear();
                while s.read(&mut b).unwrap() == 1 && b[0] != b'#' {
                    out.push(b[0] as char);
                }
                let mut cs = [0u8; 2];
                s.read_exact(&mut cs).unwrap();
                return out;
            }
        }
        out
    };

    send_raw(&mut cli, b"qSupported:multiprocess+");
    let qsup = recv_pkt(&mut cli);
    assert!(qsup.contains("ReverseStep+"));
    assert!(qsup.contains("ReverseContinue+"));

    send_raw(&mut cli, b"Z0,80000008,4");
    assert_eq!(recv_pkt(&mut cli), "OK");
    send_raw(&mut cli, b"c");
    assert_eq!(recv_pkt(&mut cli), "S05");
    send_raw(&mut cli, b"c");
    assert_eq!(recv_pkt(&mut cli), "S05");

    send_raw(&mut cli, b"bs");
    assert_eq!(recv_pkt(&mut cli), "S05");
    send_raw(&mut cli, b"pa");
    let le_7 = 7u32.to_le_bytes();
    assert_eq!(
        recv_pkt(&mut cli),
        format!(
            "{:02x}{:02x}{:02x}{:02x}",
            le_7[0], le_7[1], le_7[2], le_7[3]
        )
    );

    send_raw(&mut cli, b"bc");
    assert_eq!(recv_pkt(&mut cli), "S05");
    send_raw(&mut cli, b"pa");
    let le_3 = 3u32.to_le_bytes();
    assert_eq!(
        recv_pkt(&mut cli),
        format!(
            "{:02x}{:02x}{:02x}{:02x}",
            le_3[0], le_3[1], le_3[2], le_3[3]
        )
    );
    send_raw(&mut cli, b"p20");
    let le_pc = 0x8000_0008u32.to_le_bytes();
    assert_eq!(
        recv_pkt(&mut cli),
        format!(
            "{:02x}{:02x}{:02x}{:02x}",
            le_pc[0], le_pc[1], le_pc[2], le_pc[3]
        )
    );

    send_raw(&mut cli, b"k");
    drop(cli);
    let final_cpu = srv.join().unwrap();
    assert_eq!(final_cpu.pc, 0x8000_0008);
    assert_eq!(final_cpu.reg(10), 3);
}

#[test]
fn live_web_ui_inspector_and_time_travel() {
    // Program writes 'O','K' to UART0, increments x10 across 4 instructions, then loops.
    let prog = [
        enc_u(UART_BASE, 1, 0x37),
        enc_i(b'O' as i32, 0, 0, 2, 0x13),
        enc_s(0, 2, 1, 0, 0x23),   // sb 'O', 0(UART)
        enc_i(1, 10, 0, 10, 0x13), // +0x0C: x10 += 1
        enc_i(2, 10, 0, 10, 0x13), // +0x10: x10 += 2 (BP target)
        enc_i(4, 10, 0, 10, 0x13), // +0x14: x10 += 4
        enc_j(0, 0),               // +0x18: j .
    ];
    let tx_buf = Arc::new(Mutex::new(Vec::new()));
    let uart = Uart8250::new_headless(None, Some(Arc::clone(&tx_buf)));
    let mut bus = Bus::with_ram_size(1024 * 1024, uart);
    let mut bytes = Vec::new();
    for inst in prog {
        bytes.extend_from_slice(&inst.to_le_bytes());
    }
    bus.load_bytes(RAM_BASE, &bytes).unwrap();
    let mut machine = Machine::new(bus, 1);

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = thread::spawn(move || {
        ui::serve_machine_ui_listener(listener, &mut machine, true).unwrap();
        machine
    });

    let mut http = TcpStream::connect(addr).unwrap();
    let req = |s: &mut TcpStream, raw: &[u8]| -> String {
        s.write_all(raw).unwrap();
        s.flush().unwrap();
        let mut head = Vec::new();
        let mut b = [0u8; 1];
        while !head.ends_with(b"\r\n\r\n") {
            assert_eq!(s.read(&mut b).unwrap(), 1);
            head.push(b[0]);
        }
        let hstr = String::from_utf8_lossy(&head);
        let len: usize = hstr
            .lines()
            .find_map(|l| l.strip_prefix("Content-Length: "))
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        let mut body = vec![0u8; len];
        s.read_exact(&mut body).unwrap();
        String::from_utf8_lossy(&body).into_owned()
    };

    // 1. HTML SPA loads cleanly
    let html = req(&mut http, b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(html.contains("ferris-v"));
    assert!(html.contains("/api/state"));

    // 2. Step 6 times -> UART prints 'O', x10 == 7, pc == 0x8000_0018
    let body_step = "{\"cmd\":\"step\",\"n\":6}";
    let _ = req(
        &mut http,
        format!(
            "POST /api/cmd HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
            body_step.len(),
            body_step
        )
        .as_bytes(),
    );
    let st1 = req(
        &mut http,
        b"GET /api/state?uart_from=0&mem_addr=0x80000000&mem_len=32&mem_virt=0 HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert!(st1.contains("\"pc\":\"0x80000018\""));
    assert!(st1.contains("\"text\":\"O\""));
    assert!(st1.contains("\"disasm\":["));

    // 3. Reverse-step (bs) back to 0x8000_0014
    let body_bs = "{\"cmd\":\"bs\",\"n\":1}";
    let _ = req(
        &mut http,
        format!(
            "POST /api/cmd HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
            body_bs.len(),
            body_bs
        )
        .as_bytes(),
    );
    let st2 = req(
        &mut http,
        b"GET /api/state?uart_from=1 HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert!(st2.contains("\"pc\":\"0x80000014\""));

    // 4. Toggle BP at 0x8000_0010, then reverse-continue (bc) -> lands on 0x8000_0010
    let body_bp = "{\"cmd\":\"bp_toggle\",\"addr\":\"0x80000010\"}";
    let _ = req(
        &mut http,
        format!(
            "POST /api/cmd HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
            body_bp.len(),
            body_bp
        )
        .as_bytes(),
    );
    let body_bc = "{\"cmd\":\"bc\"}";
    let _ = req(
        &mut http,
        format!(
            "POST /api/cmd HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
            body_bc.len(),
            body_bc
        )
        .as_bytes(),
    );
    let st3 = req(
        &mut http,
        b"GET /api/state?uart_from=1 HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert!(st3.contains("\"pc\":\"0x80000010\""));

    // 5. CoW Reset restores RAM & PC back to 0x8000_0000
    let body_cow = "{\"cmd\":\"cow_restore\"}";
    let _ = req(
        &mut http,
        format!(
            "POST /api/cmd HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
            body_cow.len(),
            body_cow
        )
        .as_bytes(),
    );
    let st4 = req(
        &mut http,
        b"GET /api/state?uart_from=1 HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert!(st4.contains("\"pc\":\"0x80000000\""));

    // 6. Enable live coverage map, toggle block cache, patch RAM, add watchpoint & verify `ver` cache
    let post_cmd = |s: &mut TcpStream, body: &str| {
        let _ = req(
            s,
            format!(
                "POST /api/cmd HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            )
            .as_bytes(),
        );
    };
    post_cmd(&mut http, "{\"cmd\":\"toggle_cov\"}");
    post_cmd(&mut http, "{\"cmd\":\"toggle_block\"}");
    post_cmd(
        &mut http,
        "{\"cmd\":\"add_watch\",\"addr\":\"0x80000100\",\"len\":4,\"kind\":1}",
    );
    post_cmd(
        &mut http,
        "{\"cmd\":\"write_mem\",\"addr\":\"0x80000100\",\"hex\":\"deadbeef\",\"virt\":false}",
    );

    let st5 = req(
        &mut http,
        b"GET /api/state?uart_from=1&mem_addr=0x80000100&mem_len=16&mem_virt=0 HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert!(st5.contains("\"cov\":{\"enabled\":true"));
    assert!(st5.contains("\"block_cache\":false"));
    assert!(st5.contains("\"hex\":\"deadbeef"));
    assert!(st5.contains("\"kind\":\"W\""));

    // Request with matching `ver` while paused returns compact unchanged frame
    let ver_pos = st5.find("\"ver\":").unwrap() + 6;
    let ver_end = st5[ver_pos..].find(',').unwrap() + ver_pos;
    let ver_num = &st5[ver_pos..ver_end];
    let st_cached = req(
        &mut http,
        format!(
            "GET /api/state?ver={ver_num}&uart_from=1&mem_addr=0x80000100&mem_len=16&mem_virt=0 HTTP/1.1\r\nHost: localhost\r\n\r\n"
        )
        .as_bytes(),
    );
    assert!(st_cached.contains("\"unchanged\":true"));

    // Quote-safe JSON key parser: nested string containing "\"cmd\":\"quit\"" must NOT trigger quit!
    post_cmd(
        &mut http,
        "{\"data\":\"hello \\\"cmd\\\":\\\"quit\\\"\",\"cmd\":\"uart\"}",
    );
    let st_after_uart = req(
        &mut http,
        b"GET /api/state?ver=0&uart_from=1&mem_addr=0x80000000&mem_len=16&mem_virt=0 HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert!(st_after_uart.contains("\"pc\":\"0x80000000\""));
    assert!(!st_after_uart.contains("\"hex\":\"deadbeef"));

    let body_quit = "{\"cmd\":\"quit\"}";
    let _ = req(
        &mut http,
        format!(
            "POST /api/cmd HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{}",
            body_quit.len(),
            body_quit
        )
        .as_bytes(),
    );
    drop(http);
    let m = srv.join().unwrap();
    assert_eq!(m.harts[0].pc, RAM_BASE);
}

#[test]
fn replay_tape_bounded_pruning_and_time_travel() {
    // Poll Goldfish RTC repeatedly so events accumulate across multiple checkpoints,
    // verify TimeTravelEngine with prune_old_events evicts prefix events cleanly while
    // retaining exact replay consistency within the remaining checkpoint window.
    let prog = [
        enc_u(RTC_BASE, 1, 0x37),
        enc_i(0, 1, 2, 10, 0x03), // lw x10, 0(RTC) -> triggers RtcHostNs event
        enc_i(1, 11, 0, 11, 0x13), // addi x11, x11, 1
        enc_j(-8, 0),             // j to lw x10, 0(RTC)
    ];
    let (mut cpu, _) = make_cpu(&prog);
    cpu.bus.recorder = ReplayTape::record();
    let mut harts = vec![std::mem::take(&mut cpu.hart)];
    let mut bus = cpu.bus;
    let mut tt = TimeTravelEngine::new(&harts, &mut bus, 6, 3);
    tt.prune_old_events = true;

    for _ in 0..36 {
        harts[0].step_with(&mut bus, true);
        tt.maybe_checkpoint(&harts, &mut bus);
    }

    assert!(bus.recorder.event_base_idx > 0);
    assert!(bus.recorder.events.len() < bus.recorder.total_event_count());
    let oldest = tt.oldest_instret();
    assert!(oldest > 0);

    // Capture expected live RTC register at end of forward run, then rewind to `oldest` and re-run
    let final_ins = harts[0].instret;
    let expected_x10 = harts[0].reg(10);
    let expected_x11 = harts[0].reg(11);
    assert!(tt.seek_exact(oldest, &mut harts, &mut bus));
    assert!(tt.seek_exact(final_ins, &mut harts, &mut bus));
    assert_eq!(harts[0].reg(10), expected_x10);
    assert_eq!(harts[0].reg(11), expected_x11);
}

#[test]
fn uart_ui_quiet_and_buffered_flush() {
    let mut uart = Uart8250::new_headless(None, None);
    let tap = uart.attach_ui_tap();
    uart.ui_quiet = true;
    for &b in b"Linux boot OK\n" {
        uart.write8(0, b);
    }
    let (_, end_seq, bytes) = tap.read_tx_since(0);
    assert_eq!(end_seq, 14);
    assert_eq!(bytes, b"Linux boot OK\n");
    uart.flush_stdout();
}

#[test]
fn ui_run_to_and_watchpoint_stop_within_large_batch() {
    // x10 counts iterations 0..40; when x10 == 5 it stores x10 to 0x8001_0000.
    // Tests multi-step 2048-cycle UI batch stopping precisely on write watchpoint & run_to.
    let prog = [
        enc_u(0x8001_0000, 2, 0x37), // 0x8000_0000: lui x2, 0x80010
        enc_i(0, 0, 0, 10, 0x13),    // 0x8000_0004: li x10, 0
        enc_i(5, 0, 0, 3, 0x13),     // 0x8000_0008: li x3, 5
        enc_i(40, 0, 0, 4, 0x13),    // 0x8000_000c: li x4, 40
        enc_i(1, 10, 0, 10, 0x13),   // 0x8000_0010: addi x10, x10, 1 (loop head)
        enc_b(8, 3, 10, 1),          // 0x8000_0014: bne x10, x3, +8 (skip sw)
        enc_s(0, 10, 2, 2, 0x23),    // 0x8000_0018: sw x10, 0(x2) -> watchpoint hit
        enc_b(-12, 4, 10, 1),        // 0x8000_001c: bne x10, x4, -12 (loop)
        enc_i(99, 0, 0, 11, 0x13),   // 0x8000_0020: li x11, 99 (run_to target)
        enc_j(0, 0),                 // 0x8000_0024: j .
    ];
    let mut uart = Uart8250::new_headless(None, None);
    uart.ui_quiet = true;
    let mut bus = Bus::with_ram_size(1024 * 1024, uart);
    let mut bytes = Vec::new();
    for inst in prog {
        bytes.extend_from_slice(&inst.to_le_bytes());
    }
    bus.load_bytes(RAM_BASE, &bytes).unwrap();
    let mut machine = Machine::new(bus, 1);

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = thread::spawn(move || {
        ui::serve_machine_ui_listener(listener, &mut machine, true).unwrap();
        machine
    });

    let mut http = TcpStream::connect(addr).unwrap();
    let req = |s: &mut TcpStream, raw: &[u8]| -> String {
        s.write_all(raw).unwrap();
        s.flush().unwrap();
        let mut head = Vec::new();
        let mut b = [0u8; 1];
        while !head.ends_with(b"\r\n\r\n") {
            assert_eq!(s.read(&mut b).unwrap(), 1);
            head.push(b[0]);
        }
        let hstr = String::from_utf8_lossy(&head);
        let len: usize = hstr
            .lines()
            .find_map(|l| l.strip_prefix("Content-Length: "))
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        let mut body = vec![0u8; len];
        s.read_exact(&mut body).unwrap();
        String::from_utf8(body).unwrap()
    };
    let post_cmd = |s: &mut TcpStream, body: &str| {
        let _ = req(
            s,
            format!(
                "POST /api/cmd HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            )
            .as_bytes(),
        );
    };
    let wait_paused = |s: &mut TcpStream| -> String {
        for _ in 0..80 {
            let st = req(
                s,
                b"GET /api/state?ver=0&uart_from=0 HTTP/1.1\r\nHost: localhost\r\n\r\n",
            );
            if st.contains("\"running\":false") {
                return st;
            }
            thread::sleep(std::time::Duration::from_millis(10));
        }
        panic!("timed out waiting for UI pause");
    };

    post_cmd(
        &mut http,
        "{\"cmd\":\"add_watch\",\"kind\":\"w\",\"addr\":\"0x80010000\"}",
    );
    post_cmd(&mut http, "{\"cmd\":\"run\"}");
    let st_wp = wait_paused(&mut http);
    assert!(st_wp.contains("\"pc\":\"0x8000001c\""));
    assert!(st_wp.contains("Watchpoint"));

    post_cmd(&mut http, "{\"cmd\":\"run_to\",\"addr\":\"0x80000020\"}");
    let st_to = wait_paused(&mut http);
    assert!(st_to.contains("\"pc\":\"0x80000020\""));

    let body_quit = "{\"cmd\":\"quit\"}";
    let _ = req(
        &mut http,
        format!(
            "POST /api/cmd HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{}",
            body_quit.len(),
            body_quit
        )
        .as_bytes(),
    );
    drop(http);
    let m = srv.join().unwrap();
    assert_eq!(m.harts[0].pc, 0x8000_0020);
    assert_eq!(m.harts[0].reg(10), 40);
}

#[test]
fn disasm_custom0_fpu_and_extended_csrs() {
    let mac4 = enc_r(0, 12, 11, 0, 10, OPCODE_CUSTOM0);
    let crc32c = enc_r(0, 12, 11, 1, 10, OPCODE_CUSTOM0);
    let mix = enc_r(0, 12, 11, 2, 10, OPCODE_CUSTOM0);
    assert_eq!(disasm::disassemble(mac4, RAM_BASE), "mac4 a0, a1, a2");
    assert_eq!(disasm::disassemble(crc32c, RAM_BASE), "crc32c a0, a1, a2");
    assert_eq!(disasm::disassemble(mix, RAM_BASE), "mix a0, a1, a2");

    let sh2add = enc_r(0x10, 12, 11, 4, 10, 0x33);
    let czero_eqz = enc_r(0x07, 12, 11, 5, 10, 0x33);
    let czero_nez = enc_r(0x07, 12, 11, 7, 10, 0x33);
    assert_eq!(disasm::disassemble(sh2add, RAM_BASE), "sh2add a0, a1, a2");
    assert_eq!(
        disasm::disassemble(czero_eqz, RAM_BASE),
        "czero.eqz a0, a1, a2"
    );
    assert_eq!(
        disasm::disassemble(czero_nez, RAM_BASE),
        "czero.nez a0, a1, a2"
    );

    let fadd_s = enc_r(0x00, 2, 1, 0, 3, 0x53);
    let fsub_d = enc_r(0x05, 4, 2, 0, 6, 0x53);
    let feq_s = enc_r(0x50, 2, 1, 2, 10, 0x53);
    assert_eq!(disasm::disassemble(fadd_s, RAM_BASE), "fadd.s f3, f1, f2");
    assert_eq!(disasm::disassemble(fsub_d, RAM_BASE), "fsub.d f6, f2, f4");
    assert_eq!(disasm::disassemble(feq_s, RAM_BASE), "feq.s a0, f1, f2");

    let csrrs_cacc = enc_i(0x800, 0, 2, 10, 0x73);
    let csrrw_stimecmp = enc_i(0x14D, 11, 1, 0, 0x73);
    assert_eq!(
        disasm::disassemble(csrrs_cacc, RAM_BASE),
        "csrrs a0, cacc, zero"
    );
    assert_eq!(
        disasm::disassemble(csrrw_stimecmp, RAM_BASE),
        "csrrw zero, stimecmp, a1"
    );
}

#[test]
fn ui_free_disasm_browsing_peripherals_and_snapshot_download() {
    let prog = [
        enc_i(1, 10, 0, 10, 0x13),               // 0x8000_0000: addi a0, a0, 1
        enc_i(2, 10, 0, 10, 0x13),               // 0x8000_0004: addi a0, a0, 2
        enc_i(3, 10, 0, 10, 0x13),               // 0x8000_0008: addi a0, a0, 3
        enc_r(0, 12, 11, 0, 10, OPCODE_CUSTOM0), // 0x8000_000c: mac4 a0, a1, a2
        enc_r(0x10, 12, 11, 4, 10, 0x33),        // 0x8000_0010: sh2add a0, a1, a2
        enc_j(0, 0),                             // 0x8000_0014: j .
    ];
    let mut uart = Uart8250::new_headless(None, None);
    uart.ui_quiet = true;
    let mut bus = Bus::with_ram_size(1024 * 1024, uart);
    bus.virtio = VirtioBlk::with_disk(vec![0u8; 4096]);
    bus.virtio_net = VirtioNet::with_mode(NetMode::Loopback).unwrap();
    let mut bytes = Vec::new();
    for inst in prog {
        bytes.extend_from_slice(&inst.to_le_bytes());
    }
    bus.load_bytes(RAM_BASE, &bytes).unwrap();
    let mut machine = Machine::new(bus, 1);

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = thread::spawn(move || {
        ui::serve_machine_ui_listener(listener, &mut machine, true).unwrap();
        machine
    });

    let mut http = TcpStream::connect(addr).unwrap();
    let req_bytes = |s: &mut TcpStream, raw: &[u8]| -> Vec<u8> {
        s.write_all(raw).unwrap();
        s.flush().unwrap();
        let mut head = Vec::new();
        let mut b = [0u8; 1];
        while !head.ends_with(b"\r\n\r\n") {
            assert_eq!(s.read(&mut b).unwrap(), 1);
            head.push(b[0]);
        }
        let hstr = String::from_utf8_lossy(&head);
        let len: usize = hstr
            .lines()
            .find_map(|l| l.strip_prefix("Content-Length: "))
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        let mut body = vec![0u8; len];
        s.read_exact(&mut body).unwrap();
        body
    };

    // Browse disassembly starting at 0x8000_000c explicitly while PC remains at 0x8000_0000.
    let st_raw = req_bytes(
        &mut http,
        b"GET /api/state?ver=0&disasm_addr=0x8000000c&disasm_virt=0 HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    let st = String::from_utf8(st_raw).unwrap();
    assert!(st.contains("\"disasm_base\":\"0x8000000c\""));
    assert!(st.contains("\"disasm_follow\":false"));
    assert!(st.contains("\"disasm_virt\":false"));
    assert!(st.contains("mac4 a0, a1, a2"));
    assert!(st.contains("sh2add a0, a1, a2"));
    assert!(st.contains("\"backend\":\"mem\",\"bytes\":4096"));
    assert!(st.contains("\"mode\":\"loopback\""));

    // Download binary FVSNAP03 snapshot over GET /api/snapshot.
    let snap_bytes = req_bytes(
        &mut http,
        b"GET /api/snapshot HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert!(snap_bytes.starts_with(b"FVSNAP03"));
    let tmp_path = std::env::temp_dir().join("ferris_v_ui_snap_test.snap");
    fs::write(&tmp_path, &snap_bytes).unwrap();
    let mut restored = Machine::new(
        Bus::with_ram_size(1024 * 1024, Uart8250::new_headless(None, None)),
        1,
    );
    snapshot::load_machine_snapshot(&mut restored, &tmp_path).unwrap();
    let _ = fs::remove_file(&tmp_path);
    assert_eq!(restored.harts[0].pc, RAM_BASE);

    let body_quit = "{\"cmd\":\"quit\"}";
    let _ = req_bytes(
        &mut http,
        format!(
            "POST /api/cmd HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{}",
            body_quit.len(),
            body_quit
        )
        .as_bytes(),
    );
    drop(http);
    let _ = srv.join().unwrap();
}

#[test]
fn disasm_bitmanip_and_fpu_variants() {
    // Zbb / Zbs I-type and R-type bitmanip encodings
    let clz = enc_i(0x600, 11, 1, 10, 0x13);
    let ctz = enc_i(0x601, 11, 1, 10, 0x13);
    let cpop = enc_i(0x602, 11, 1, 10, 0x13);
    let sext_b = enc_i(0x604, 11, 1, 10, 0x13);
    let sext_h = enc_i(0x605, 11, 1, 10, 0x13);
    let orc_b = enc_i(0x287, 11, 5, 10, 0x13);
    let rev8 = enc_i(0x698, 11, 5, 10, 0x13);
    let zext_h = enc_r(0x04, 0, 11, 4, 10, 0x33);
    let bseti = enc_r(0x14, 7, 11, 1, 10, 0x13);
    let bclri = enc_r(0x24, 5, 11, 1, 10, 0x13);
    let binvi = enc_r(0x34, 3, 11, 1, 10, 0x13);
    let bexti = enc_r(0x24, 9, 11, 5, 10, 0x13);
    let rori = enc_r(0x30, 4, 11, 5, 10, 0x13);
    let rol = enc_r(0x30, 12, 11, 1, 10, 0x33);
    let maxu = enc_r(0x05, 12, 11, 7, 10, 0x33);

    assert_eq!(disasm::disassemble(clz, RAM_BASE), "clz a0, a1");
    assert_eq!(disasm::disassemble(ctz, RAM_BASE), "ctz a0, a1");
    assert_eq!(disasm::disassemble(cpop, RAM_BASE), "cpop a0, a1");
    assert_eq!(disasm::disassemble(sext_b, RAM_BASE), "sext.b a0, a1");
    assert_eq!(disasm::disassemble(sext_h, RAM_BASE), "sext.h a0, a1");
    assert_eq!(disasm::disassemble(orc_b, RAM_BASE), "orc.b a0, a1");
    assert_eq!(disasm::disassemble(rev8, RAM_BASE), "rev8 a0, a1");
    assert_eq!(disasm::disassemble(zext_h, RAM_BASE), "zext.h a0, a1");
    assert_eq!(disasm::disassemble(bseti, RAM_BASE), "bseti a0, a1, 7");
    assert_eq!(disasm::disassemble(bclri, RAM_BASE), "bclri a0, a1, 5");
    assert_eq!(disasm::disassemble(binvi, RAM_BASE), "binvi a0, a1, 3");
    assert_eq!(disasm::disassemble(bexti, RAM_BASE), "bexti a0, a1, 9");
    assert_eq!(disasm::disassemble(rori, RAM_BASE), "rori a0, a1, 4");
    assert_eq!(disasm::disassemble(rol, RAM_BASE), "rol a0, a1, a2");
    assert_eq!(disasm::disassemble(maxu, RAM_BASE), "maxu a0, a1, a2");

    // RV32F / RV32D mnemonics
    let fsqrt_s = enc_r(0x2C, 0, 1, 0, 2, 0x53);
    let fmin_d = enc_r(0x15, 4, 2, 0, 6, 0x53);
    let fmv_w_x = enc_r(0x78, 0, 10, 0, 3, 0x53);
    let fclass_s = enc_r(0x70, 0, 1, 1, 10, 0x53);
    assert_eq!(disasm::disassemble(fsqrt_s, RAM_BASE), "fsqrt.s f2, f1");
    assert_eq!(disasm::disassemble(fmin_d, RAM_BASE), "fmin.d f6, f2, f4");
    assert_eq!(disasm::disassemble(fmv_w_x, RAM_BASE), "fmv.w.x f3, a0");
    assert_eq!(disasm::disassemble(fclass_s, RAM_BASE), "fclass.s a0, f1");
}

#[test]
fn ui_json_escaping_save_snap_and_multitab_state_ver() {
    // UART RX -> TX echo loop so UI JSON unescaping + escaping are both exercised live.
    let prog = [
        enc_u(UART_BASE, 1, 0x37), // lui x1, UART_BASE
        enc_i(5, 1, 4, 2, 0x03),   // 0x8000_0004: lbu x2, 5(UART) (LSR)
        enc_i(1, 2, 7, 2, 0x13),   // andi x2, x2, 1
        enc_b(-8, 0, 2, 0),        // beq x2, x0, -8 (poll LSR DR)
        enc_i(0, 1, 4, 3, 0x03),   // lbu x3, 0(UART) (RBR)
        enc_s(0, 3, 1, 0, 0x23),   // sb x3, 0(UART) (THR echo)
        enc_j(-20, 0),             // j 0x8000_0004
    ];
    let mut uart = Uart8250::new_headless(None, None);
    uart.ui_quiet = true;
    let mut bus = Bus::with_ram_size(1024 * 1024, uart);
    let mut bytes = Vec::new();
    for inst in prog {
        bytes.extend_from_slice(&inst.to_le_bytes());
    }
    bus.load_bytes(RAM_BASE, &bytes).unwrap();
    // Write distinct sentinel bytes at 0x8000_0100 for multi-tab memory checks.
    bus.load_bytes(RAM_BASE + 0x100, &[0xCA, 0xFE, 0xBA, 0xBE])
        .unwrap();
    let mut machine = Machine::new(bus, 1);

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = thread::spawn(move || {
        ui::serve_machine_ui_listener(listener, &mut machine, true).unwrap();
        machine
    });

    let req = |s: &mut TcpStream, raw: &[u8]| -> String {
        s.write_all(raw).unwrap();
        s.flush().unwrap();
        let mut head = Vec::new();
        let mut b = [0u8; 1];
        while !head.ends_with(b"\r\n\r\n") {
            assert_eq!(s.read(&mut b).unwrap(), 1);
            head.push(b[0]);
        }
        let hstr = String::from_utf8_lossy(&head);
        let len: usize = hstr
            .lines()
            .find_map(|l| l.strip_prefix("Content-Length: "))
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        let mut body = vec![0u8; len];
        s.read_exact(&mut body).unwrap();
        String::from_utf8(body).unwrap()
    };

    let mut tab1 = TcpStream::connect(addr).unwrap();
    let mut tab2 = TcpStream::connect(addr).unwrap();

    // Multi-tab check while paused: each tab queries a different memory address cleanly with ver=0,
    // and matching state_ver returns `unchanged:true`.
    let st_t1 = req(
        &mut tab1,
        b"GET /api/state?ver=0&mem_addr=0x80000000&mem_len=16 HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    let st_t2 = req(
        &mut tab2,
        b"GET /api/state?ver=0&mem_addr=0x80000100&mem_len=16 HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert!(!st_t1.contains("\"hex\":\"cafebabe"));
    assert!(st_t2.contains("\"hex\":\"cafebabe"));
    let st_t1_cached = req(
        &mut tab1,
        b"GET /api/state?ver=1&mem_addr=0x80000000&mem_len=16 HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert!(st_t1_cached.contains("\"unchanged\":true"));

    // Quote & backslash escaped JSON UART payload + run to verify lossless roundtrip.
    let body_uart = "{\"cmd\":\"uart\",\"data\":\"say \\\"ok\\\"\\\\x\\n\"}";
    let _ = req(
        &mut tab1,
        format!(
            "POST /api/cmd HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
            body_uart.len(),
            body_uart
        )
        .as_bytes(),
    );
    let body_run = "{\"cmd\":\"run\"}";
    let _ = req(
        &mut tab1,
        format!(
            "POST /api/cmd HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
            body_run.len(),
            body_run
        )
        .as_bytes(),
    );

    let mut echoed = String::new();
    for _ in 0..80 {
        let st = req(
            &mut tab1,
            b"GET /api/state?ver=0&uart_from=0 HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        if st.contains("say \\\"ok\\\"\\\\x\\n") {
            echoed = st;
            break;
        }
        thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(
        echoed.contains("say \\\"ok\\\"\\\\x\\n"),
        "unexpected echoed state: {echoed}"
    );

    // Pause, trigger server-side save_snap, verify FVSNAP03 written to disk.
    let body_pause = "{\"cmd\":\"pause\"}";
    let _ = req(
        &mut tab1,
        format!(
            "POST /api/cmd HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
            body_pause.len(),
            body_pause
        )
        .as_bytes(),
    );
    let snap_path = std::env::temp_dir().join("ferris_v_phase_d_save_snap.snap");
    let snap_str = snap_path.to_string_lossy().replace('\\', "\\\\");
    let body_save = format!("{{\"cmd\":\"save_snap\",\"path\":\"{snap_str}\"}}");
    let _ = req(
        &mut tab1,
        format!(
            "POST /api/cmd HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
            body_save.len(),
            body_save
        )
        .as_bytes(),
    );
    let saved_bytes = fs::read(&snap_path).unwrap();
    let _ = fs::remove_file(&snap_path);
    assert!(saved_bytes.starts_with(b"FVSNAP03"));

    let body_quit = "{\"cmd\":\"quit\"}";
    let _ = req(
        &mut tab1,
        format!(
            "POST /api/cmd HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{}",
            body_quit.len(),
            body_quit
        )
        .as_bytes(),
    );
    drop(tab1);
    drop(tab2);
    let _ = srv.join().unwrap();
}

#[test]
fn phase_e_code_page_bitmap_smc_and_watchpoint_coverage_batch() {
    use ferris_v::cpu::Watchpoint;

    // Code page 0 (0x8000_0000) stores data into non-code page 16 (0x8001_0000),
    // verifying `block_page_gen[16]` is untouched and page 0 catches self-modifying code.
    let new_inst = enc_i(77, 0, 0, 12, 0x13); // li x12, 77
    let prog = [
        enc_u(0x8001_0000, 2, 0x37), // 0x8000_0000: lui x2, 0x80010 (non-code data page)
        enc_i(42, 0, 0, 10, 0x13),   // 0x8000_0004: li x10, 42
        enc_s(0, 10, 2, 2, 0x23),    // 0x8000_0008: sw x10, 0(x2) -> data store only
        enc_u(0x8000_0000, 3, 0x37), // 0x8000_000c: lui x3, 0x80000 (code page)
        enc_u(new_inst & 0xFFFF_F000, 4, 0x37),
        enc_i((new_inst & 0xFFF) as i32, 4, 0, 4, 0x13),
        enc_s(0x20, 4, 3, 2, 0x23), // 0x8000_0018: sw x4, 0x20(x3) -> SMC at 0x8000_0020
        enc_j(0, 0),                // 0x8000_001c: spacer/fallthrough
        enc_i(1, 0, 0, 12, 0x13),   // 0x8000_0020: overwritten with `li x12, 77`
        enc_i(0, 0, 0, 11, 0x13),   // 0x8000_0024: nop
    ];
    let (mut cpu, _) = make_cpu(&prog);
    cpu.hart.coverage = Some(Box::new(CoverageMap::new()));
    // Replace opcode 0x8000_001c with `j +4` (to 0x8000_0020) so both SMC and CoverageMap trigger
    cpu.bus.write32(RAM_BASE + 0x1c, enc_j(4, 0)).unwrap();
    // Step 1 cycle to clear initial `poll_tick == 255`, then run block batch with CoverageMap active.
    cpu.run_steps(1);
    let batch_ran = cpu.hart.step_block_batch(&mut cpu.bus, 12, true);
    assert!(
        batch_ran > 0,
        "expected step_block_batch to run with CoverageMap active"
    );
    assert_eq!(
        cpu.bus.block_page_gen[16], 0,
        "non-code page store must not bump gen"
    );
    assert_eq!(
        cpu.bus.code_page_bitmap[16 >> 6] & (1u64 << (16 & 63)),
        0,
        "non-code page must not be marked as code page"
    );
    assert!(
        cpu.bus.block_page_gen[0] > 0,
        "SMC on code page 0 must bump block_page_gen"
    );
    // Finish remaining instructions to 0x8000_0028 and verify SMC result + coverage
    cpu.run_steps(4);
    assert_eq!(cpu.reg(12), 77);
    let cov = cpu.hart.coverage.as_ref().unwrap();
    assert!(cov.total_edges >= 1 && cov.unique_edges >= 1);

    // Watchpoint inside `step_block_batch`: must trigger `hit_watchpoint` on the exact store
    let wp_prog = [
        enc_u(0x8001_0000, 2, 0x37),
        enc_i(9, 0, 0, 10, 0x13),
        enc_s(0, 10, 2, 2, 0x23), // write watchpoint target
        enc_i(1, 10, 0, 10, 0x13),
        enc_j(0, 0),
    ];
    let (mut wp_cpu, _) = make_cpu(&wp_prog);
    wp_cpu.hart.watchpoints.push(Watchpoint {
        addr: 0x8001_0000,
        len: 4,
        kind: 1,
    });
    wp_cpu.run_steps(1);
    let ran = wp_cpu.hart.step_block_batch(&mut wp_cpu.bus, 16, true);
    assert_eq!(
        ran, 2,
        "watchpoint store on 2nd instruction of batch should stop immediately"
    );
    assert_eq!(wp_cpu.hart.hit_watchpoint, Some((2, 0x8001_0000)));
}

#[test]
fn phase_f_jit_tail_chain_bare_sv32_and_smc_parity() {
    // 1. Hot Bare-mode multi-block tail-chained loop with Zba, Zicond, mul, lw/sw, jal & jalr.
    // Code layout (page 0x8000_0000):
    //  +0x00: lui x2, 0x80010        (data base 0x8001_0000)
    //  +0x04: li x10, 0              (sum)
    //  +0x08: li x11, 1              (counter)
    //  +0x0c: li x12, 64             (limit)
    //  loop (+0x10):
    //  +0x10: jal x1, +16            (calls helper at +0x20, tests intra-page call/ret tail-chain)
    //  +0x14: addi x11, x11, 1
    //  +0x18: bne x11, x12, -8       (branches back to +0x10)
    //  +0x1c: j 0                    (done halt loop)
    //  helper (+0x20):
    //  +0x20: sh2add x13, x11, x10   (x13 = x10 + (x11 << 2))
    //  +0x24: mul x14, x11, x11
    //  +0x28: czero.eqz x14, x14, x11
    //  +0x2c: add x10, x13, x14
    //  +0x30: sw x10, 0(x2)
    //  +0x34: lw x15, 0(x2)
    //  +0x38: jalr x0, 0(x1)
    let prog = [
        enc_u(0x8001_0000, 2, 0x37),
        enc_i(0, 0, 0, 10, 0x13),
        enc_i(1, 0, 0, 11, 0x13),
        enc_i(64, 0, 0, 12, 0x13),
        enc_j(16, 1),                     // +0x10: jal ra, +0x20
        enc_i(1, 11, 0, 11, 0x13),        // +0x14
        enc_b(-8, 12, 11, 1),             // +0x18: bne x11, x12, +0x10
        enc_j(0, 0),                      // +0x1c
        enc_r(0x10, 10, 11, 4, 13, 0x33), // +0x20: sh2add x13, x11, x10
        enc_r(0x01, 11, 11, 0, 14, 0x33), // +0x24: mul x14, x11, x11
        enc_r(0x07, 11, 14, 5, 14, 0x33), // +0x28: czero.eqz x14, x14, x11
        enc_r(0x00, 14, 13, 0, 10, 0x33), // +0x2c: add x10, x13, x14
        enc_s(0, 10, 2, 2, 0x23),         // +0x30: sw x10, 0(x2)
        enc_i(0, 2, 2, 15, 0x03),         // +0x34: lw x15, 0(x2)
        enc_i(0, 1, 0, 0, 0x67),          // +0x38: jalr x0, 0(ra)
    ];
    let (mut cpu, _) = make_cpu(&prog);
    cpu.set_enable_b(true);
    cpu.set_enable_zicond(true);
    cpu.run_steps(1200);

    // Exact expected scalar recurrence for k = 1..=63: acc = (acc + 4*k) + k*k
    let mut expected = 0u32;
    for k in 1..64u32 {
        expected = expected.wrapping_add(4 * k).wrapping_add(k * k);
    }
    assert_eq!(cpu.reg(10), expected);
    assert_eq!(cpu.reg(15), expected);
    assert_eq!(cpu.bus.read32(0x8001_0000).unwrap(), expected);
    #[cfg(all(feature = "jit", target_arch = "x86_64"))]
    {
        assert!(cpu.bus.jit_cache.compiled_blocks > 0);
        assert!(cpu.bus.jit_cache.jit_execs > 0);
    }

    // 2. Same Bare code executing under active Sv32 with remapped VA data page (0x2000_0000 -> 0x8001_0000).
    let sv32_prog = [
        enc_u(0x2000_0000, 2, 0x37),
        enc_i(0, 0, 0, 10, 0x13),
        enc_i(1, 0, 0, 11, 0x13),
        enc_i(50, 0, 0, 12, 0x13),
        enc_r(0x00, 11, 10, 0, 10, 0x33), // +0x10: add x10, x10, x11
        enc_s(0, 10, 2, 2, 0x23),         // +0x14: sw x10, 0(0x2000_0000)
        enc_i(0, 2, 2, 15, 0x03),         // +0x18: lw x15, 0(0x2000_0000)
        enc_i(1, 11, 0, 11, 0x13),        // +0x1c: addi x11, x11, 1
        enc_b(-16, 12, 11, 1),            // +0x20: bne x11, x12, +0x10
        enc_j(0, 0),                      // +0x24
    ];
    let (mut sv_cpu, _) = make_cpu(&sv32_prog);
    // Root PT at 0x8002_0000:
    //  VPN1[0x200] (VA 0x8000_0000..0x803F_FFFF) -> 4MiB superpage PA 0x8000_0000 (VRWXAD)
    //  VPN1[0x080] (VA 0x2000_0000..0x203F_FFFF) -> 4MiB superpage PA 0x8000_0000... wait map via L1 at 0x8002_1000 -> PA 0x8001_0000
    let pt_root = RAM_BASE + 0x20_000;
    let pt_l0 = RAM_BASE + 0x21_000;
    // Superpage leaf flags: V(1)|R(2)|W(4)|X(8)|A(64)|D(128) = 0xCF
    let pte_code = ((RAM_BASE >> 12) << 10) | 0xCF;
    sv_cpu.bus.write32(pt_root + (0x200 * 4), pte_code).unwrap();
    // Non-leaf PDE for VA 0x2000_0000 (vpn1 = 0x080) -> L0 PT at pt_l0
    let pde_data = ((pt_l0 >> 12) << 10) | 0x01;
    sv_cpu.bus.write32(pt_root + (0x080 * 4), pde_data).unwrap();
    // L0 PTE[0] -> 0x8001_0000 (VRWAD = 0xC7)
    let pte_data = (((RAM_BASE + 0x10_000) >> 12) << 10) | 0xC7;
    sv_cpu.bus.write32(pt_l0, pte_data).unwrap();
    sv_cpu.hart.priv_mode = PRIV_SUPERVISOR;
    sv_cpu.hart.csr.satp = (1u32 << 31) | (pt_root >> 12);
    sv_cpu.run_steps(900);

    let sv_expected: u32 = (1..50).sum();
    assert_eq!(sv_cpu.reg(10), sv_expected);
    assert_eq!(sv_cpu.reg(15), sv_expected);
    assert_eq!(sv_cpu.bus.read32(RAM_BASE + 0x10_000).unwrap(), sv_expected);
}

#[test]
fn phase_h_cow_snapshot_fuzzer_finds_crash_and_saves_repro_bundle() {
    // Harness at RAM_BASE (a0 = input buffer ptr):
    // +0x00: lbu t0, 0(a0)
    // +0x04: li  t1, 0x42
    // +0x08: bne t0, t1, +0x18 (to stop @ +0x20)
    // +0x0c: lbu t0, 1(a0)
    // +0x10: li  t1, 0x55
    // +0x14: bne t0, t1, +0x0c (to stop @ +0x20)
    // +0x18: lw  x0, 0(x0)     (LoadAccessFault crash!)
    // +0x1c: j   0
    // +0x20: j   0             (clean stop_pc)
    let prog = [
        enc_i(0, 10, 4, 5, 0x03),   // lbu t0, 0(a0)
        enc_i(0x42, 0, 0, 6, 0x13), // li t1, 0x42
        enc_b(24, 6, 5, 1),         // bne t0, t1, +0x18 -> +0x20
        enc_i(1, 10, 4, 5, 0x03),   // lbu t0, 1(a0)
        enc_i(0x55, 0, 0, 6, 0x13), // li t1, 0x55
        enc_b(12, 6, 5, 1),         // bne t0, t1, +0x0c -> +0x20
        enc_i(0, 0, 2, 0, 0x03),    // lw zero, 0(zero) -> trap LoadAccessFault (cause=5)
        enc_j(0, 0),                // +0x1c
        enc_j(0, 0),                // +0x20 stop_pc
    ];
    let (cpu, _) = make_cpu(&prog);
    let mut machine = Machine {
        harts: vec![cpu.hart],
        bus: cpu.bus,
    };

    let tmp = std::env::temp_dir().join("ferris_v_phase_h_fuzz_test");
    let _ = fs::remove_dir_all(&tmp);
    let cfg = FuzzConfig {
        ram_addr: Some(RAM_BASE + 0x1_0000),
        addr_reg: Some(10),
        len_reg: Some(11),
        stop_pc: Some(RAM_BASE + 0x20),
        max_input_len: 32,
        max_steps: 256,
        iterations: Some(300),
        seed: 1337,
        out_dir: Some(tmp.clone()),
        ..Default::default()
    };

    let mut fuzzer = FuzzerEngine::new(&mut machine, cfg, vec![vec![0x00, 0x00]]).unwrap();
    let stats = fuzzer.run_campaign(&mut machine, None);
    assert!(stats.unique_edges >= 1, "expected recorded branch edges");
    assert_eq!(stats.iterations, 300);

    // Explicitly exercise coverage plateau & exact crash discovery -> repro bundle check.
    assert!(matches!(
        fuzzer.run_one(&mut machine, &[0x42, 0x00]),
        FuzzOutcome::Ok { .. }
    ));
    let crash = fuzzer.run_one(&mut machine, &[0x42, 0x55]);
    match crash {
        FuzzOutcome::Crash { cause, pc, .. } => {
            assert_eq!(cause, 5, "expected LoadAccessFault cause 5");
            assert_eq!(pc, RAM_BASE + 0x18);
        }
        other => panic!("expected Crash outcome, got {other:?}"),
    }

    let bundles = ferris_v::fuzz::list_crash_bundles(&tmp);
    assert!(!bundles.is_empty(), "expected saved crash triage bundle");
    let crash_dir = tmp.join("crashes").join(&bundles[0].0);
    assert!(crash_dir.join("input.bin").exists());
    assert!(crash_dir.join("state.snap").exists());
    assert!(crash_dir.join("seed.snap").exists());
    assert!(crash_dir.join("repro.rec").exists());
    assert!(crash_dir.join("meta.json").exists());

    // Reload `seed.snap` + `repro.rec` and verify exact deterministic crash replay.
    let mut rep_machine = Machine::new(Bus::new(), 1);
    snapshot::load_machine_snapshot(&mut rep_machine, crash_dir.join("seed.snap")).unwrap();
    rep_machine.bus.recorder = ReplayTape::load_file(crash_dir.join("repro.rec")).unwrap();
    rep_machine.harts[0].coverage = None;
    for _ in 0..32 {
        if rep_machine.harts[0].csr.mcause != 0 {
            break;
        }
        rep_machine.step_hart(0);
    }
    assert_eq!(rep_machine.harts[0].csr.mcause, 5);
    assert_eq!(rep_machine.harts[0].csr.mepc, RAM_BASE + 0x18);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn phase_h_profiler_flamegraph_and_symbol_resolution() {
    // main (+0x00): calls helper (+0x10) 4 times then halts (+0x0c)
    // +0x00: li s0, 4
    // +0x04: jal ra, +0x0c (helper @ +0x10)
    // +0x08: addi s0, s0, -1
    // +0x0c: bne s0, zero, -8 (+0x04)
    // +0x10..: wait place halt at +0x10 and helper at +0x20:
    let prog = [
        enc_i(4, 0, 0, 8, 0x13),  // +0x00: li s0, 4
        enc_j(0x1c, 1),           // +0x04: jal ra, +0x20
        enc_i(-1, 8, 0, 8, 0x13), // +0x08: addi s0, s0, -1
        enc_b(-8, 0, 8, 1),       // +0x0c: bne s0, x0, +0x04
        enc_j(0, 0),              // +0x10: halt loop
        0,
        0,
        0,
        // +0x20: helper: loop 3 iterations then return
        enc_i(3, 0, 0, 5, 0x13),  // +0x20: li t0, 3
        enc_i(-1, 5, 0, 5, 0x13), // +0x24: addi t0, t0, -1
        enc_b(-4, 0, 5, 1),       // +0x28: bne t0, x0, +0x24
        enc_i(0, 1, 0, 0, 0x67),  // +0x2c: jalr x0, 0(ra)
    ];
    let (mut cpu, _) = make_cpu(&prog);
    cpu.bus.symbols = elf::parse_symbol_map("80000000 T main\n80000020 T hot_helper\n");
    cpu.hart.profiler = Some(Box::new(CallProfiler::new(1)));
    cpu.run_steps(120);

    let prof = cpu.hart.profiler.as_ref().unwrap();
    assert!(prof.total_samples >= 50);
    let folded = prof.export_folded(&cpu.bus.symbols);
    assert!(
        folded.contains("main;hot_helper "),
        "expected folded call stack 'main;hot_helper' in:\n{folded}"
    );
    let hotspots = prof.top_hotspots(&cpu.bus.symbols, 4);
    assert!(hotspots.iter().any(|h| h.name == "hot_helper"));
    assert!(hotspots.iter().any(|h| h.name == "main"));
    let flame = prof.build_flame_nodes(&cpu.bus.symbols, 0.1);
    assert!(flame.iter().any(|n| n.depth == 0 && n.name == "main"));
    assert!(flame.iter().any(|n| n.depth == 1 && n.name == "hot_helper"));
}

#[test]
fn phase_h_ui_delta_sse_flamegraph_and_crash_load() {
    let prog = [
        enc_i(5, 0, 0, 10, 0x13),  // addi a0, x0, 5
        enc_j(12, 1),              // jal ra, +0x10
        enc_i(1, 10, 0, 10, 0x13), // addi a0, a0, 1
        enc_j(0, 0),               // +0x0c halt loop
        enc_i(2, 10, 0, 10, 0x13), // +0x10 helper
        enc_i(0, 1, 0, 0, 0x67),   // +0x14 ret
    ];
    let (cpu, _) = make_cpu(&prog);
    let mut machine = Machine {
        harts: vec![cpu.hart],
        bus: cpu.bus,
    };
    machine.bus.symbols = elf::parse_symbol_map("80000000 T entry\n80000010 T helper_fn\n");

    // Prepare a synthetic crash bundle under a temp --fuzz-out directory.
    let tmp = std::env::temp_dir().join("ferris_v_phase_h_ui_crash_test");
    let _ = fs::remove_dir_all(&tmp);
    let crash_dir = tmp.join("crashes").join("crash_0001_ill_pc_80000000");
    fs::create_dir_all(&crash_dir).unwrap();
    fs::write(crash_dir.join("input.bin"), b"ABCD").unwrap();
    fs::write(
        crash_dir.join("meta.json"),
        "{\"id\":1,\"reason\":\"ill\",\"cause\":2,\"pc\":\"0x80000000\",\"tval\":\"0x0\",\"iter\":7,\"input_hex\":\"41424344\"}\n",
    )
    .unwrap();
    snapshot::save_machine_snapshot(&machine, crash_dir.join("state.snap")).unwrap();
    snapshot::save_machine_snapshot(&machine, crash_dir.join("seed.snap")).unwrap();
    ReplayTape::record()
        .save_file(crash_dir.join("repro.rec"))
        .unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let fuzz_arg = tmp.clone();
    let srv = thread::spawn(move || {
        ui::serve_machine_ui_listener_with_fuzz(listener, &mut machine, true, Some(&fuzz_arg))
            .unwrap();
    });

    // Helper closure for single HTTP requests on fresh connection.
    let http_get = |path_q: &str| -> String {
        let mut s = TcpStream::connect(addr).unwrap();
        let req = format!("GET {path_q} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        s.write_all(req.as_bytes()).unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
        resp
    };
    let http_post = |body: &str| {
        let mut s = TcpStream::connect(addr).unwrap();
        let req = format!(
            "POST /api/cmd HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        s.write_all(req.as_bytes()).unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
    };

    // 1. Full initial GET /api/state
    let full_resp = http_get("/api/state?ver=0");
    assert!(full_resp.contains("\"delta\":false"));
    assert!(full_resp.contains("\"crashes\":[{\"dir\":\"crash_0001_ill_pc_80000000\""));
    assert!(full_resp.contains("\"sym\":\"entry\""));

    // Enable profiler + step through helper_fn, then check delta GET + folded export.
    http_post("{\"cmd\":\"toggle_prof\"}");
    http_post("{\"cmd\":\"step\",\"n\":6}");

    // Seed baseline inside delta cache, advance once, and verify delta omission works cleanly.
    let _ = http_get("/api/state?ver=0&delta=1");
    http_post("{\"cmd\":\"step\",\"n\":1}");
    let delta_resp = http_get("/api/state?ver=3&delta=1");
    assert!(delta_resp.contains("\"delta\":true"), "resp={delta_resp}");
    assert!(
        !delta_resp.contains("\"pmp\":["),
        "unchanged pmp array should be omitted in delta JSON"
    );

    let folded_resp = http_get("/api/profile.folded");
    assert!(
        folded_resp.contains("entry;helper_fn "),
        "folded={folded_resp}"
    );

    // 2. Test SSE endpoint `/api/stream` pushes initial `event: state` packet.
    {
        let mut sse = TcpStream::connect(addr).unwrap();
        sse.set_read_timeout(Some(std::time::Duration::from_secs(2)))
            .unwrap();
        sse.write_all(b"GET /api/stream?uart_from=0 HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .unwrap();
        let mut buf = [0u8; 4096];
        let mut collected = String::new();
        for _ in 0..8 {
            if let Ok(n) = sse.read(&mut buf) {
                if n == 0 {
                    break;
                }
                collected.push_str(&String::from_utf8_lossy(&buf[..n]));
                if collected.contains("\n\n") && collected.contains("event: state") {
                    break;
                }
            }
        }
        assert!(collected.contains("text/event-stream"));
        assert!(collected.contains("event: state\ndata: {"));
    }

    // 3. Test 1-click crash replay load from UI
    http_post(
        "{\"cmd\":\"load_crash\",\"dir\":\"crash_0001_ill_pc_80000000\",\"mode\":\"replay\"}",
    );
    let after_load = http_get("/api/state?ver=0");
    assert!(after_load.contains("Loaded crash replay"));

    http_post("{\"cmd\":\"quit\"}");
    srv.join().unwrap();
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn phase_i_cow_selective_code_invalidation_and_jit_cov_parity() {
    // Program writes only to data page 0x8001_0000 while looping 40 times across conditional branches.
    // +0x00: lui  sp, 0x80011       (0x8001_1000)
    // +0x04: li   a0, 0
    // +0x08: li   a1, 1
    // +0x0c: li   a2, 45
    // +0x10: andi t0, a1, 1
    // +0x14: bne  t0, x0, +8 (+0x1c)
    // +0x18: add  a0, a0, a1
    // +0x1c: addi a0, a0, 3
    // +0x20: sw   a0, -4(sp)
    // +0x24: addi a1, a1, 1
    // +0x28: bne  a1, a2, -24 (+0x10)
    // +0x2c: j    0
    let prog = [
        enc_u(0x8001_1000, 2, 0x37),
        enc_i(0, 0, 0, 10, 0x13),
        enc_i(1, 0, 0, 11, 0x13),
        enc_i(45, 0, 0, 12, 0x13),
        enc_i(1, 11, 7, 5, 0x13),
        enc_b(8, 0, 5, 1),
        enc_r(0x00, 11, 10, 0, 10, 0x33),
        enc_i(3, 10, 0, 10, 0x13),
        enc_s(-4, 10, 2, 2, 0x23),
        enc_i(1, 11, 0, 11, 0x13),
        enc_b(-24, 12, 11, 1),
        enc_j(0, 0),
    ];

    // 1. Reference interpreter run with block_cache off + CoverageMap enabled.
    let (mut ref_cpu, _) = make_cpu(&prog);
    ref_cpu.hart.cache_enabled = false;
    ref_cpu.hart.block_cache_enabled = false;
    ref_cpu.hart.coverage = Some(Box::new(CoverageMap::new()));
    ref_cpu.run_steps(800);

    // 2. Accelerated run (with JIT if enabled + CoverageMap active) + CoW snapshot baseline.
    let (mut fast_cpu, _) = make_cpu(&prog);
    fast_cpu.hart.coverage = Some(Box::new(CoverageMap::new()));
    let cow = CowSnapshot::capture(&mut fast_cpu);
    fast_cpu.run_steps(800);

    assert_eq!(fast_cpu.regs, ref_cpu.regs);
    assert_eq!(
        fast_cpu.hart.coverage.as_ref().unwrap().unique_edges,
        ref_cpu.hart.coverage.as_ref().unwrap().unique_edges
    );
    assert_eq!(
        fast_cpu.hart.coverage.as_ref().unwrap().bitmap,
        ref_cpu.hart.coverage.as_ref().unwrap().bitmap
    );
    assert_eq!(
        fast_cpu.hart.coverage.as_ref().unwrap().total_edges,
        ref_cpu.hart.coverage.as_ref().unwrap().total_edges
    );
    #[cfg(all(feature = "jit", target_arch = "x86_64"))]
    assert!(
        fast_cpu.bus.jit_cache.jit_execs > 0,
        "JIT should execute even when CoverageMap is enabled"
    );

    // 3. CoW restore after data-page mutation must NOT wipe code-page generation or global epoch!
    let code_gen_before = fast_cpu.bus.block_page_gen[0];
    let global_gen_before = fast_cpu.bus.block_global_gen;
    let restored = cow.restore(&mut fast_cpu);
    assert!(restored >= 1, "expected dirty data page restored");
    assert_eq!(fast_cpu.bus.block_page_gen[0], code_gen_before);
    assert_eq!(fast_cpu.bus.block_global_gen, global_gen_before);

    // 4. Dirtying actual code page 0 and restoring MUST selectively invalidate page 0!
    fast_cpu
        .bus
        .write32(RAM_BASE + 4, enc_i(7, 0, 0, 10, 0x13))
        .unwrap();
    let restored_code = cow.restore(&mut fast_cpu);
    assert!(restored_code >= 1);
    assert_ne!(fast_cpu.bus.block_page_gen[0], code_gen_before);
}

#[test]
fn phase_i_jit_cross_page_chaining_div_rem_and_bitmanip_parity() {
    // Page 0 (0x8000_0000): loop calls helper on Page 1 (0x8000_1000) across 4 KiB page boundary!
    // Exercises pinned ra(x1), sp(x2), a0(x10), div/divu/rem/remu corner cases, Zbb/Zbs ops.
    let mut page0 = [0u32; 1024];
    page0[0] = enc_u(0x8001_1000, 2, 0x37); // +0x00: sp = 0x8001_1000
    page0[1] = enc_i(0, 0, 0, 10, 0x13); // +0x04: a0 = 0
    page0[2] = enc_i(1, 0, 0, 11, 0x13); // +0x08: a1 = 1
    page0[3] = enc_i(40, 0, 0, 12, 0x13); // +0x0c: a2 = 40
    page0[4] = enc_j(0x1000 - 0x10, 1); // +0x10: jal ra, 0x8000_1000 (cross-page call!)
    page0[5] = enc_i(1, 11, 0, 11, 0x13); // +0x14: a1 += 1
    page0[6] = enc_b(-8, 12, 11, 1); // +0x18: bne a1, a2, +0x10
    page0[7] = enc_j(0, 0); // +0x1c: halt loop

    let helper = [
        // Compute with Zba/M-div/rem/Zbb/Zbs on (a1, a0, sp, ra):
        enc_i(-4, 11, 0, 5, 0x13),        // t0 = a1 - 4 (hits 0 at a1=4!)
        enc_r(0x01, 5, 11, 4, 6, 0x33),   // div t1, a1, t0 (includes /0 -> -1)
        enc_r(0x01, 5, 11, 6, 7, 0x33),   // rem t2, a1, t0 (includes %0 -> a1)
        enc_r(0x01, 5, 11, 5, 13, 0x33),  // divu a3, a1, t0
        enc_r(0x01, 5, 11, 7, 14, 0x33),  // remu a4, a1, t0
        enc_u(0x8000_0000, 15, 0x37),     // a5 = 0x8000_0000
        enc_i(-1, 0, 0, 16, 0x13),        // a6 = -1
        enc_r(0x01, 16, 15, 4, 15, 0x33), // div a5, MIN, -1 -> MIN
        enc_i(0x600, 11, 1, 17, 0x13),    // clz a7, a1
        enc_i(0x601, 11, 1, 18, 0x13),    // ctz s2, a1
        enc_i(0x698, 6, 5, 19, 0x13),     // rev8 s3, t1
        enc_i(0x603, 19, 5, 20, 0x13),    // rori s4, s3, 3  (f7=0x30 << 5 | 3)
        enc_i(0x285, 20, 1, 21, 0x13),    // bseti s5, s4, 5 (f7=0x14 << 5 | 5)
        enc_i(0x485, 21, 1, 22, 0x13),    // bclri s6, s5, 5 (f7=0x24 << 5 | 5)
        enc_i(0x682, 22, 1, 23, 0x13),    // binvi s7, s6, 2 (f7=0x34 << 5 | 2)
        enc_i(0x482, 23, 5, 24, 0x13),    // bexti s8, s7, 2 (f7=0x24 << 5 | 2)
        enc_r(0x14, 11, 23, 1, 25, 0x33), // bset s9, s7, a1
        enc_r(0x24, 11, 25, 1, 25, 0x33), // bclr s9, s9, a1
        enc_r(0x34, 11, 25, 1, 25, 0x33), // binv s9, s9, a1
        enc_r(0x24, 11, 25, 5, 26, 0x33), // bext s10, s9, a1
        enc_r(0x00, 6, 10, 0, 10, 0x33),  // add a0, a0, t1
        enc_r(0x00, 7, 10, 0, 10, 0x33),  // add a0, a0, t2
        enc_r(0x00, 13, 10, 0, 10, 0x33), // add a0, a0, a3
        enc_r(0x00, 14, 10, 0, 10, 0x33), // add a0, a0, a4
        enc_r(0x00, 15, 10, 0, 10, 0x33), // add a0, a0, a5
        enc_r(0x00, 17, 10, 0, 10, 0x33), // add a0, a0, a7
        enc_r(0x00, 18, 10, 0, 10, 0x33), // add a0, a0, s2
        enc_r(0x00, 24, 10, 0, 10, 0x33), // add a0, a0, s8
        enc_r(0x00, 26, 10, 0, 10, 0x33), // add a0, a0, s10
        enc_s(-4, 10, 2, 2, 0x23),        // sw a0, -4(sp)
        enc_i(0, 1, 0, 0, 0x67),          // jalr x0, 0(ra) (cross-page return!)
    ];

    let setup = |use_cache: bool| {
        let mut bus = Bus::new();
        for (idx, &w) in page0.iter().enumerate() {
            bus.write32(RAM_BASE + (idx as u32) * 4, w).unwrap();
        }
        for (idx, &w) in helper.iter().enumerate() {
            bus.write32(RAM_BASE + 0x1000 + (idx as u32) * 4, w)
                .unwrap();
        }
        let mut cpu = Cpu::new(bus);
        cpu.set_enable_b(true);
        cpu.hart.cache_enabled = use_cache;
        cpu.hart.block_cache_enabled = use_cache;
        cpu
    };

    let mut ref_cpu = setup(false);
    ref_cpu.run_steps(2500);

    let mut jit_cpu = setup(true);
    jit_cpu.run_steps(2500);

    assert_eq!(jit_cpu.regs, ref_cpu.regs);
    assert_eq!(jit_cpu.hart.pc, RAM_BASE + 0x1c);
    assert_eq!(jit_cpu.hart.csr.mcause, 0);
    assert_eq!(
        jit_cpu.bus.read32(0x8001_0FFC).unwrap(),
        ref_cpu.bus.read32(0x8001_0FFC).unwrap()
    );
    #[cfg(all(feature = "jit", target_arch = "x86_64"))]
    {
        assert!(jit_cpu.bus.jit_cache.jit_execs > 0);
        assert_eq!(
            jit_cpu.bus.jit_cache.jit_bailouts, 0,
            "cross-page div/rem/Zbb/Zbs/jal/jalr loop should finish with zero bailouts"
        );
    }

    // Same cross-page execution under active Sv32 (testing fetch_tlb cross-page chaining!)
    let mut sv_cpu = setup(true);
    let pt_root = RAM_BASE + 0x20_000;
    let pte_super = ((RAM_BASE >> 12) << 10) | 0xCF;
    sv_cpu
        .bus
        .write32(pt_root + (0x200 * 4), pte_super)
        .unwrap();
    sv_cpu.hart.priv_mode = PRIV_SUPERVISOR;
    sv_cpu.hart.csr.satp = (1u32 << 31) | (pt_root >> 12);
    sv_cpu.run_steps(2500);

    assert_eq!(sv_cpu.regs, ref_cpu.regs);
    #[cfg(all(feature = "jit", target_arch = "x86_64"))]
    {
        assert!(sv_cpu.bus.jit_cache.jit_execs > 0);
        assert_eq!(
            sv_cpu.bus.jit_cache.jit_bailouts, 0,
            "Sv32 cross-page fetch_tlb chaining should execute with zero bailouts"
        );
    }
}

#[test]
fn phase_i_ui_cid_isolated_delta_and_fuzz_outputs() {
    let prog = [enc_i(1, 10, 0, 10, 0x13), enc_j(-4, 0)];
    let (cpu, _) = make_cpu(&prog);
    let mut machine = Machine {
        harts: vec![cpu.hart],
        bus: cpu.bus,
    };
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = thread::spawn(move || {
        ui::serve_machine_ui_listener(listener, &mut machine, true).unwrap();
    });

    let http_get = |path_q: &str| -> String {
        let mut s = TcpStream::connect(addr).unwrap();
        let req = format!("GET {path_q} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        s.write_all(req.as_bytes()).unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
        resp
    };
    let http_post = |body: &str| {
        let mut s = TcpStream::connect(addr).unwrap();
        let req = format!(
            "POST /api/cmd HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        s.write_all(req.as_bytes()).unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
    };

    // Client 101 establishes delta baseline, steps, and gets delta omission:
    let _ = http_get("/api/state?ver=0&cid=101&delta=1");
    http_post("{\"cmd\":\"step\",\"n\":1}");
    let c1_delta = http_get("/api/state?ver=1&cid=101&delta=1");
    assert!(c1_delta.contains("\"delta\":true"));
    assert!(!c1_delta.contains("\"pmp\":["));

    // Client 202 has NOT established a baseline yet -> must receive full JSON even with `ver=1&delta=1`!
    let c2_first = http_get("/api/state?ver=1&cid=202&delta=1");
    assert!(c2_first.contains("\"delta\":false"));
    assert!(c2_first.contains("\"pmp\":["));

    http_post("{\"cmd\":\"quit\"}");
    srv.join().unwrap();
}

#[test]
fn phase_g_rv64imafdc_b_zicond_elf64_and_fdt() {
    let bus = Bus::with_ram_size(4 * 1024 * 1024, Uart8250::new_headless(None, None));
    let mut cpu = Cpu64::new(bus);
    cpu.set_enable_c(true);
    cpu.set_enable_d(true);
    cpu.set_enable_b(true);
    cpu.set_enable_zicond(true);
    cpu.csr.mstatus |= 1 << 13; // Enable FS = Initial

    // Program at 0x8000_0000 exercising RV64I, 6-bit shifts, W-ops, M64, A64, F64/D, B64, Zicond, RVC64
    let prog: Vec<u32> = vec![
        enc_u(0x8000_0000, 5, 0x37), // lui t0, 0x80000 -> 0xFFFF_FFFF_8000_0000
        enc_i(1, 0, 0x0, 6, 0x13),   // li t1, 1
        enc_i(40, 6, 0x1, 7, 0x13),  // slli t2, t1, 40 -> 1 << 40
        enc_i(0x400 | 35, 7, 0x5, 8, 0x13), // srai s0, t2, 35 -> 32
        enc_i(0x7FF, 0, 0x0, 9, 0x1B), // addiw s1, zero, 0x7ff -> 2047
        enc_r(0x00, 9, 8, 0x0, 10, 0x3B), // addw a0, s0, s1 -> 2079
        enc_i(0x6B8, 7, 0x5, 11, 0x13), // rev8 a1, t2 -> bswap(1<<40) = 1<<16 = 0x10000
        enc_i((0x14 << 5) | 45, 0, 0x1, 12, 0x13), // bseti a2, x0, 45 -> 1 << 45
        enc_i(0x080 | 4, 5, 0x1, 13, 0x1B), // slli.uw a3, t0, 4 -> 0x8_0000_0000
        enc_i(0x600, 6, 0x1, 14, 0x1B), // clzw a4, t1 -> 31
        enc_r(0x07, 0, 11, 0x5, 15, 0x33), // czero.eqz a5, a1, x0 -> 0
        enc_r(0x01, 12, 7, 0x3, 16, 0x33), // mulhu a6, t2, a2 -> (1<<40 * 1<<45) >> 64 = 1<<21
        enc_r(0x01, 9, 8, 0x0, 17, 0x3B), // mulw a7, s0, s1 -> 32*2047 = 65504
        // Store 64-bit value at 0x8001_0000, AMOADD.D, LD/SD, LR.D/SC.D
        enc_u(0x8001_0000, 18, 0x37), // lui s2, 0x80010 (sext if <0x80000000 else need add.uw / zero-ext)
        enc_r(0x04, 0, 18, 0x0, 18, 0x3B), // add.uw s2, s2, x0 -> 0x0000_0000_8001_0000!
        enc_s(0, 12, 18, 0x3, 0x23),  // sd a2, 0(s2)
        enc_r(0x00, 7, 18, 0x3, 19, 0x2F), // amoadd.d s3, t2, (s2) -> s3=(1<<45), mem=(1<<45)+(1<<40)
        enc_r(0x08, 0, 18, 0x3, 20, 0x2F), // lr.d s4, (s2)
        enc_r(0x0C, 12, 18, 0x3, 21, 0x2F), // sc.d s5, a2, (s2) -> s5 = 0 (success)
        enc_i(0, 18, 0x3, 22, 0x03),       // ld s6, 0(s2) -> 1 << 45
        // RV64D FPU: fcvt.d.l + fcvt.l.d + fmv.x.d
        enc_r(0x69, 2, 12, 0x0, 1, 0x53), // fcvt.d.l f1, a2
        enc_r(0x61, 2, 1, 0x1, 23, 0x53), // fcvt.l.d s7, f1 -> 1 << 45
        // Compressed RVC64 sequence: C.ADDIW s7, 1 (0x2B85 -> sext32 truncates bit 45 to 1) + C.SLLI s7, 33 (0x1B86 -> 1<<33)
        0x1B86_2B85,
        enc_j(0, 0),
    ];
    for (idx, &w) in prog.iter().enumerate() {
        cpu.bus.write32(RAM_BASE + (idx as u32) * 4, w).unwrap();
    }
    cpu.run_steps(200);

    assert_eq!(cpu.reg(5), 0xFFFF_FFFF_8000_0000);
    assert_eq!(cpu.reg(7), 1u64 << 40);
    assert_eq!(cpu.reg(8), 32);
    assert_eq!(cpu.reg(10), 2079);
    assert_eq!(cpu.reg(11), 0x1_0000);
    assert_eq!(cpu.reg(12), 1u64 << 45);
    assert_eq!(cpu.reg(13), 0x8_0000_0000);
    assert_eq!(cpu.reg(14), 31);
    assert_eq!(cpu.reg(15), 0);
    assert_eq!(cpu.reg(16), 1u64 << 21);
    assert_eq!(cpu.reg(17), 65504);
    assert_eq!(cpu.reg(19), 1u64 << 45);
    assert_eq!(cpu.reg(20), (1u64 << 45) + (1u64 << 40));
    assert_eq!(cpu.reg(21), 0);
    assert_eq!(cpu.reg(22), 1u64 << 45);
    assert_eq!(cpu.reg(23), 1u64 << 33);

    // Verify synthetic ELF64 loader + 64-bit tohost termination
    let mut elf64 = vec![0u8; 0x300];
    elf64[0..4].copy_from_slice(&[0x7F, b'E', b'L', b'F']);
    elf64[4] = 2; // ELFCLASS64
    elf64[5] = 1; // ELFDATA2LSB
    elf64[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    elf64[18..20].copy_from_slice(&0xF3u16.to_le_bytes()); // EM_RISCV
    elf64[24..32].copy_from_slice(&(RAM_BASE as u64).to_le_bytes()); // e_entry
    elf64[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
    elf64[40..48].copy_from_slice(&120u64.to_le_bytes()); // e_shoff
    elf64[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
    elf64[56..58].copy_from_slice(&1u16.to_le_bytes()); // e_phnum
    elf64[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
    elf64[60..62].copy_from_slice(&3u16.to_le_bytes()); // e_shnum
                                                        // Phdr @ 64: PT_LOAD from offset 0x200 -> RAM_BASE
    let ph = 64;
    elf64[ph..ph + 4].copy_from_slice(&1u32.to_le_bytes());
    elf64[ph + 8..ph + 16].copy_from_slice(&0x200u64.to_le_bytes());
    elf64[ph + 16..ph + 24].copy_from_slice(&(RAM_BASE as u64).to_le_bytes());
    elf64[ph + 24..ph + 32].copy_from_slice(&(RAM_BASE as u64).to_le_bytes());
    elf64[ph + 32..ph + 40].copy_from_slice(&16u64.to_le_bytes());
    elf64[ph + 40..ph + 48].copy_from_slice(&16u64.to_le_bytes());
    // Shdr[1] @ 120+64=184: SHT_SYMTAB (off=0x220, size=24, link=2, entsize=24)
    let sh1 = 184;
    elf64[sh1 + 4..sh1 + 8].copy_from_slice(&2u32.to_le_bytes());
    elf64[sh1 + 24..sh1 + 32].copy_from_slice(&0x220u64.to_le_bytes());
    elf64[sh1 + 32..sh1 + 40].copy_from_slice(&24u64.to_le_bytes());
    elf64[sh1 + 40..sh1 + 44].copy_from_slice(&2u32.to_le_bytes());
    elf64[sh1 + 56..sh1 + 64].copy_from_slice(&24u64.to_le_bytes());
    // Shdr[2] @ 248: STRTAB (off=0x240, size=16)
    let sh2 = 248;
    elf64[sh2 + 4..sh2 + 8].copy_from_slice(&3u32.to_le_bytes());
    elf64[sh2 + 24..sh2 + 32].copy_from_slice(&0x240u64.to_le_bytes());
    elf64[sh2 + 32..sh2 + 40].copy_from_slice(&16u64.to_le_bytes());
    // Code @ 0x200: write 1 to 0x8000_0100 (tohost), j 0
    let code = [
        enc_u(0x8000_0000, 10, 0x37),
        enc_r(0x04, 0, 10, 0x0, 10, 0x3B),
        enc_i(1, 0, 0x0, 11, 0x13),
        enc_s(0x100, 11, 10, 0x3, 0x23), // sd a1, 0x100(a0)
    ];
    for (i, w) in code.iter().enumerate() {
        elf64[0x200 + i * 4..0x204 + i * 4].copy_from_slice(&w.to_le_bytes());
    }
    // Sym "tohost" -> RAM_BASE + 0x100
    elf64[0x220..0x224].copy_from_slice(&1u32.to_le_bytes()); // st_name = 1
    elf64[0x228..0x230].copy_from_slice(&(RAM_BASE as u64 + 0x100).to_le_bytes());
    elf64[0x241..0x248].copy_from_slice(b"tohost\0");

    assert!(elf::is_elf64(&elf64));
    let mut b2 = Bus::with_ram_size(1024 * 1024, Uart8250::new_headless(None, None));
    let info = elf::load_elf64(&mut b2, &elf64).unwrap();
    assert_eq!(info.entry, RAM_BASE as u64);
    assert_eq!(info.tohost_addr, Some(RAM_BASE as u64 + 0x100));
    b2.tohost_addr64 = info.tohost_addr;
    let mut c2 = Cpu64::new(b2);
    c2.set_enable_b(true);
    c2.run_steps(20);
    assert_eq!(c2.bus.tohost_value64, Some(1));

    // RV64 Sv39 / Sv48 + GPU DTBs
    let dtb39 = fdt::generate_dtb(&FdtConfig {
        machine: MachineKind::Virt,
        is_rv64: true,
        mmu_sv48: false,
        enable_c: true,
        enable_d: true,
        has_gpu: true,
        ..Default::default()
    });
    assert!(dtb39.windows(9).any(|w| w == b"rv64imafd"));
    assert!(dtb39.windows(10).any(|w| w == b"riscv,sv39"));
    assert!(dtb39.windows(18).any(|w| w == b"simple-framebuffer"));

    let dtb48 = fdt::generate_dtb(&FdtConfig {
        machine: MachineKind::Virt,
        is_rv64: true,
        mmu_sv48: true,
        ..Default::default()
    });
    assert!(dtb48.windows(10).any(|w| w == b"riscv,sv48"));
}

#[test]
fn phase_g_rv64_sv39_sv48_mmu_pmp64_and_gdb64() {
    let mut m = Machine64::new(
        Bus::with_ram_size(2 * 1024 * 1024, Uart8250::new_headless(None, None)),
        1,
    );
    let ram = RAM_BASE as u64;
    // Build Sv39 3-level PT mapping canonical VA 0xFFFF_FFFF_C000_0000 -> 0x8000_0000 (4 KiB leaf + 1 GiB kernel gigapage at VPN[2]=511 -> PPN=0x80000)
    // Wait: PPN of 0x8000_0000 is 0x80000; 1 GiB aligned means low 18 bits of PPN must be 0 -> 0x80000 & 0x3_FFFF == 0! Exact 1 GiB boundary!
    let l2_pa = ram + 0x2000;
    let l1_pa = ram + 0x3000;
    let l0_pa = ram + 0x4000;
    // Sv39 VPN[2]=511 (0xFFFF_FFFF_C000_0000 bits[38:30]=511): leaf R|W|X|A|D|V at PPN=0x80000
    let giga_pte = (0x80000u64 << 10) | 0xCF;
    m.bus.write64(l2_pa + 511 * 8, giga_pte).unwrap();
    // Sv39 VPN[2]=2 (0x8000_0000..): pointer to l1_pa, l1[0] -> l0_pa, l0[0] -> PA 0x8000_0000 (code), l0[1] -> PA 0x8000_1000 (S-mode R/W/X data)
    m.bus
        .write64(l2_pa + 2 * 8, ((l1_pa >> 12) << 10) | 0x01)
        .unwrap();
    m.bus.write64(l1_pa, ((l0_pa >> 12) << 10) | 0x01).unwrap();
    m.bus.write64(l0_pa, ((ram >> 12) << 10) | 0xCF).unwrap();
    m.bus
        .write64(l0_pa + 8, (((ram + 0x1000) >> 12) << 10) | 0xCF)
        .unwrap();

    // Test Sv39 via Mmu64 directly + via S-mode CPU execution
    let satp39 = (SATP64_MODE_SV39 << SATP64_MODE_SHIFT) | (l2_pa >> 12);
    let canon_hi = 0xFFFF_FFFF_C000_0040u64;
    let pa_hi = m.harts[0]
        .mmu
        .translate_checked(
            canon_hi,
            AccessType::Load,
            PRIV_SUPERVISOR,
            0,
            satp39,
            &mut m.bus.ram,
            None,
        )
        .unwrap();
    assert_eq!(pa_hi, ram + 0x40);

    // Non-canonical VA (bit 38 = 0, bit 40 = 1) must raise LoadPageFault!
    let bad_va = 0x0000_0100_0000_0000u64;
    let err = m.harts[0].mmu.translate_checked(
        bad_va,
        AccessType::Load,
        PRIV_SUPERVISOR,
        0,
        satp39,
        &mut m.bus.ram,
        None,
    );
    assert!(matches!(err, Err(ferris_v::trap::Trap64::LoadPageFault(v)) if v == bad_va));

    // Build Sv48 4-level PT: PML4 @ 0x8000_5000, index 256 (canonical VA 0xFFFF_8000_0000_1040 -> sign-extended bit 47 = 1, VPN[3]=256)
    // Wait: for 512 GiB terapage at VPN[3]=256, PPN[2..0] (27 bits) must be 0. Instead point PML4[256] -> l2_pa -> l1_pa -> l0_pa -> 0x8000_1000!
    let l3_pa = ram + 0x5000;
    let l2_48 = ram + 0x6000;
    m.bus
        .write64(l3_pa + 256 * 8, ((l2_48 >> 12) << 10) | 0x01)
        .unwrap();
    m.bus.write64(l2_48, ((l1_pa >> 12) << 10) | 0x01).unwrap();
    let satp48 = (SATP64_MODE_SV48 << SATP64_MODE_SHIFT) | (l3_pa >> 12);
    let va48 = 0xFFFF_8000_0000_1040u64;
    let pa48 = m.harts[0]
        .mmu
        .translate_checked(
            va48,
            AccessType::Store,
            PRIV_SUPERVISOR,
            0,
            satp48,
            &mut m.bus.ram,
            None,
        )
        .unwrap();
    assert_eq!(pa48, ram + 0x1040);

    // Non-canonical bit-47 fault in Sv48
    let bad48 = 0x0000_8000_0000_0000u64;
    assert!(m.harts[0]
        .mmu
        .translate_checked(
            bad48,
            AccessType::Load,
            PRIV_SUPERVISOR,
            0,
            satp48,
            &mut m.bus.ram,
            None
        )
        .is_err());

    // Execute instruction in S-mode under Sv39 + PMP64
    m.bus.write64(ram + 0x1040, 0xCAFE_BABE_1234_5678).unwrap();
    m.bus
        .write32(RAM_BASE, enc_i(0x13, 0, 0, 10, 0x13))
        .unwrap(); // placeholder overwritten below:
                   // Use ld a0, 0x1040(x0)... load base in a1 first: lui a1, 0x80001; add.uw a1, a1, x0; ld a0, 0x40(a1)
    let s_prog = [
        enc_u(0x8000_1000, 11, 0x37),
        enc_r(0x04, 0, 11, 0x0, 11, 0x3B),
        enc_i(0x40, 11, 0x3, 10, 0x03),
        enc_i(1, 10, 0x0, 10, 0x13),
        enc_j(0, 0),
    ];
    for (idx, w) in s_prog.iter().enumerate() {
        m.bus.write32(RAM_BASE + (idx as u32) * 4, *w).unwrap();
    }
    m.harts[0].enable_b = true;
    m.harts[0].priv_mode = PRIV_SUPERVISOR;
    m.harts[0].csr.satp = satp39;
    m.harts[0].pc = 0x8000_0000;
    // Allow S-mode RWX over [0x8000_0000, 0x8020_0000) via PMP0 (NAPOT)
    let pmp_napot = ((0x8000_0000u64) >> 2) | ((2 * 1024 * 1024u64 / 8) - 1);
    m.harts[0].csr.pmp.write_addr64(0, pmp_napot);
    m.harts[0].csr.pmp.write_cfg64(0, 0x1F); // NAPOT + R|W|X

    m.run_round(4);
    assert_eq!(m.harts[0].reg(10), 0xCAFE_BABE_1234_5679);

    // GDB RSP 64-bit integration check (`target.xml` = riscv:rv64, 64-bit `g` regs, `s` step, `m` virtual mem)
    m.harts[0].pc = 0x8000_0000;
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let client = TcpStream::connect(addr).unwrap();
    let (server_stream, _) = listener.accept().unwrap();
    let srv = thread::spawn(move || {
        gdb::serve_machine64_stream(&mut m, server_stream).unwrap();
    });

    let gdb_xfer = |s: &mut TcpStream, cmd: &str| -> String {
        let csum: u8 = cmd.bytes().fold(0u8, |a, b| a.wrapping_add(b));
        s.write_all(format!("${cmd}#{csum:02x}").as_bytes())
            .unwrap();
        let mut buf = [0u8; 4096];
        let mut acc = Vec::new();
        loop {
            let n = s.read(&mut buf).unwrap();
            if n == 0 {
                return String::new();
            }
            acc.extend_from_slice(&buf[..n]);
            let st = String::from_utf8_lossy(&acc);
            if let (Some(d), Some(h)) = (st.find('$'), st.rfind('#')) {
                if st.len() >= h + 3 {
                    return st[d + 1..h].to_string();
                }
            }
        }
    };

    let mut c = client;
    let txml = gdb_xfer(&mut c, "qXfer:features:read:target.xml:0,200");
    assert!(txml.contains("riscv:rv64"));
    let gregs = gdb_xfer(&mut c, "g");
    assert_eq!(gregs.len(), 33 * 16);
    let step_r = gdb_xfer(&mut c, "s");
    assert_eq!(step_r, "S05");
    let vmem = gdb_xfer(&mut c, &format!("m{canon_hi:x},4"));
    assert_eq!(vmem.len(), 8);
    let _ = gdb_xfer(&mut c, "k");
    srv.join().unwrap();
}

#[test]
fn phase_g_simplefb_virtio_gpu_input_and_ui_canvas() {
    let mut bus = Bus::with_ram_size(2 * 1024 * 1024, Uart8250::new_headless(None, None));
    bus.enable_gpu(640, 480);

    // 1. SimpleFB direct pixel coherence ([B, G, R, A] -> [R, G, B, 255])
    bus.write32(SIMPLEFB_BASE + 8, 0x00AA_5511).unwrap();
    assert_eq!(&bus.display.fb[8..12], &[0xAA, 0x55, 0x11, 0xFF]);

    // 2. VirtIO-GPU 2D pipeline via queue 0 MMIO descriptors
    let ram = RAM_BASE;
    let desc_gpu = ram + 0x1_0000;
    let avail_gpu = ram + 0x1_1000;
    let used_gpu = ram + 0x1_2000;
    let req_pa = ram + 0x2_0000;
    let resp_pa = ram + 0x2_1000;
    let pix_pa = ram + 0x4_0000;

    // Helper: write VirtIO-GPU controlq request + kick + verify OK response
    let setup_virtq = |bus: &mut Bus, base: u32, q_sel: u32, d: u32, a: u32, u: u32| {
        bus.write32(base + 0x070, 0).unwrap(); // reset
        bus.write32(base + 0x070, 7).unwrap(); // ACK | DRIVER | DRIVER_OK
        bus.write32(base + 0x030, q_sel).unwrap();
        bus.write32(base + 0x038, 16).unwrap();
        bus.write32(base + 0x080, d).unwrap();
        bus.write32(base + 0x090, a).unwrap();
        bus.write32(base + 0x0A0, u).unwrap();
        bus.write32(base + 0x044, 1).unwrap();
    };
    let push_gpu_cmd = |bus: &mut Bus, idx_seq: u16, req: &[u8], resp_len: u32| {
        for (i, &b) in req.iter().enumerate() {
            bus.write8(req_pa + i as u32, b).unwrap();
        }
        // desc 0: readable cmd
        bus.write64(desc_gpu as u64, req_pa as u64).unwrap();
        bus.write32(desc_gpu + 8, req.len() as u32).unwrap();
        bus.write16(desc_gpu + 12, 1).unwrap(); // NEXT
        bus.write16(desc_gpu + 14, 1).unwrap();
        // desc 1: writable resp
        bus.write64((desc_gpu + 16) as u64, resp_pa as u64).unwrap();
        bus.write32(desc_gpu + 24, resp_len).unwrap();
        bus.write16(desc_gpu + 28, 2).unwrap(); // WRITE
        bus.write16(desc_gpu + 30, 0).unwrap();

        let slot = (idx_seq % 16) as u32;
        bus.write16(avail_gpu + 4 + slot * 2, 0).unwrap();
        bus.write16(avail_gpu + 2, idx_seq + 1).unwrap();
        bus.write32(VIRTIO_GPU_BASE + 0x050, 0).unwrap(); // notify queue 0
    };

    setup_virtq(&mut bus, VIRTIO_GPU_BASE, 0, desc_gpu, avail_gpu, used_gpu);

    // GET_DISPLAY_INFO (0x0100)
    let mut cmd = [0u8; 24];
    cmd[0..4].copy_from_slice(&0x0100u32.to_le_bytes());
    push_gpu_cmd(&mut bus, 0, &cmd, 24 + 16 * 24);
    assert_eq!(bus.read32(resp_pa).unwrap(), 0x1101); // RESP_OK_DISPLAY_INFO
    assert_eq!(bus.read32(resp_pa + 32).unwrap(), 640);
    assert_eq!(bus.read32(resp_pa + 36).unwrap(), 480);

    // RESOURCE_CREATE_2D (id=1, fmt=1 B8G8R8A8, 4x4)
    let mut create = [0u8; 40];
    create[0..4].copy_from_slice(&0x0101u32.to_le_bytes());
    create[24..28].copy_from_slice(&1u32.to_le_bytes());
    create[28..32].copy_from_slice(&1u32.to_le_bytes());
    create[32..36].copy_from_slice(&4u32.to_le_bytes());
    create[36..40].copy_from_slice(&4u32.to_le_bytes());
    push_gpu_cmd(&mut bus, 1, &create, 24);
    assert_eq!(bus.read32(resp_pa).unwrap(), 0x1100);

    // Paint green-ish pixel [B=0x33, G=0xEE, R=0x22, A=0xFF] = 0xFF22_EE33 at (0,0) of resource 1 backing
    bus.write32(pix_pa, 0xFF22_EE33).unwrap();
    let mut attach = [0u8; 48];
    attach[0..4].copy_from_slice(&0x0106u32.to_le_bytes());
    attach[24..28].copy_from_slice(&1u32.to_le_bytes());
    attach[28..32].copy_from_slice(&1u32.to_le_bytes()); // nr_entries
    attach[32..40].copy_from_slice(&(pix_pa as u64).to_le_bytes());
    attach[40..44].copy_from_slice(&64u32.to_le_bytes());
    push_gpu_cmd(&mut bus, 2, &attach, 24);
    assert_eq!(bus.read32(resp_pa).unwrap(), 0x1100);

    let mut xfer = [0u8; 56];
    xfer[0..4].copy_from_slice(&0x0105u32.to_le_bytes());
    xfer[32..36].copy_from_slice(&4u32.to_le_bytes());
    xfer[36..40].copy_from_slice(&4u32.to_le_bytes());
    xfer[48..52].copy_from_slice(&1u32.to_le_bytes());
    push_gpu_cmd(&mut bus, 3, &xfer, 24);
    assert_eq!(bus.read32(resp_pa).unwrap(), 0x1100);

    let mut scan = [0u8; 48];
    scan[0..4].copy_from_slice(&0x0103u32.to_le_bytes());
    scan[32..36].copy_from_slice(&4u32.to_le_bytes());
    scan[36..40].copy_from_slice(&4u32.to_le_bytes());
    scan[44..48].copy_from_slice(&1u32.to_le_bytes());
    push_gpu_cmd(&mut bus, 4, &scan, 24);
    assert_eq!(bus.read32(resp_pa).unwrap(), 0x1100);

    let mut flush = [0u8; 48];
    flush[0..4].copy_from_slice(&0x0104u32.to_le_bytes());
    flush[32..36].copy_from_slice(&4u32.to_le_bytes());
    flush[36..40].copy_from_slice(&4u32.to_le_bytes());
    flush[40..44].copy_from_slice(&1u32.to_le_bytes());
    push_gpu_cmd(&mut bus, 5, &flush, 24);
    assert_eq!(bus.read32(resp_pa).unwrap(), 0x1100);

    assert_eq!(bus.display.frames_flushed, 1);
    assert_eq!(&bus.display.fb[0..4], &[0x22, 0xEE, 0x33, 0xFF]);
    assert_ne!(bus.read32(PLIC_BASE + 0x1000).unwrap() & (1 << 5), 0);

    // 3. VirtIO-Input queue 0 setup + Web UI `/api/fb` & `/api/input` integration on Machine64
    let desc_in = ram + 0x5_0000;
    let avail_in = ram + 0x5_1000;
    let used_in = ram + 0x5_2000;
    let ev_buf = ram + 0x6_0000;
    setup_virtq(&mut bus, VIRTIO_INPUT_BASE, 0, desc_in, avail_in, used_in);
    for slot in 0..4u32 {
        bus.write64((desc_in + slot * 16) as u64, (ev_buf + slot * 16) as u64)
            .unwrap();
        bus.write32(desc_in + slot * 16 + 8, 8).unwrap();
        bus.write16(desc_in + slot * 16 + 12, 2).unwrap(); // WRITE
        bus.write16(avail_in + 4 + slot * 2, slot as u16).unwrap();
    }
    bus.write16(avail_in + 2, 4).unwrap();

    let mut machine = Machine64::new(bus, 1);
    machine.harts[0].pc = ram as u64;
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = thread::spawn(move || {
        ui::serve_machine64_ui_listener(listener, &mut machine, true).unwrap();
        machine
    });

    let http_req = |req_bytes: &[u8]| -> Vec<u8> {
        let mut s = TcpStream::connect(addr).unwrap();
        s.write_all(req_bytes).unwrap();
        let mut buf = Vec::new();
        s.read_to_end(&mut buf).unwrap();
        buf
    };

    let state_raw =
        http_req(b"GET /api/state?ver=0 HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    let state_str = String::from_utf8_lossy(&state_raw);
    assert!(state_str.contains("\"arch\":\"rv64\""));
    assert!(state_str.contains("\"display\":{\"enabled\":true,\"width\":640,\"height\":480"));

    let fb_raw =
        http_req(b"GET /api/fb?seq=0 HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    let hdr_end = fb_raw.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
    let fb_hdr = String::from_utf8_lossy(&fb_raw[..hdr_end]);
    assert!(fb_hdr.contains("X-Fb-Width: 640"));
    assert!(fb_hdr.contains("X-Fb-Height: 480"));
    let rgba = &fb_raw[hdr_end + 4..];
    assert_eq!(rgba.len(), 640 * 480 * 4);
    assert_eq!(&rgba[0..4], &[0x22, 0xEE, 0x33, 0xFF]);

    let key_json = "{\"kind\":\"key\",\"code\":30,\"down\":true}";
    let key_req = format!(
        "POST /api/input HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        key_json.len(),
        key_json
    );
    let _ = http_req(key_req.as_bytes());

    let quit_json = "{\"cmd\":\"quit\"}";
    let quit_req = format!(
        "POST /api/cmd HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        quit_json.len(),
        quit_json
    );
    let _ = http_req(quit_req.as_bytes());
    let mut machine = srv.join().unwrap();

    // Verify guest evdev packets delivered into ev_buf (KEY_A=30 down, followed by SYN_REPORT)
    assert_ne!(
        machine.bus.read32(PLIC_BASE + 0x1000).unwrap() & (1 << 6),
        0
    );
    assert_eq!(machine.bus.read16(ev_buf).unwrap(), EV_KEY);
    assert_eq!(machine.bus.read16(ev_buf + 2).unwrap(), 30);
    assert_eq!(machine.bus.read32(ev_buf + 4).unwrap(), 1);
    assert_eq!(machine.bus.read16(ev_buf + 16).unwrap(), EV_SYN);
}

#[test]
fn phase_j_cmplog_cracks_multibyte_magic_comparisons() {
    use ferris_v::fuzz::{FuzzConfig, FuzzerEngine};

    let tmp_dir =
        std::env::temp_dir().join(format!("ferris_phase_j_cmplog_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);

    let mut bus = Bus::with_ram_size(1024 * 1024, Uart8250::new_headless(None, None));
    let in_addr = RAM_BASE + 0x2000;
    let code = [
        enc_i(0, 10, 0x2, 5, 0x03),     // 0x00: lw t0, 0(a0)
        enc_u(0xCAFE_B000u32, 6, 0x37), // 0x04: lui t1, 0xCAFEB (low = -0x542? Wait: 0xCAFEB000 + (-0x542)? Let's use clean imm!)
        enc_i(0x234, 6, 0x0, 6, 0x13),  // 0x08: addi t1, t1, 0x234 -> 0xCAFEB234
        enc_b(24, 6, 5, 0x1),           // 0x0C: bne t0, t1, +24 -> 0x24 (done)
        enc_i(4, 10, 0x2, 5, 0x03),     // 0x10: lw t0, 4(a0)
        enc_u(0x1337_D000u32, 6, 0x37), // 0x14: lui t1, 0x1337D
        enc_i(0x111, 6, 0x0, 6, 0x13),  // 0x18: addi t1, t1, 0x111 -> 0x1337D111
        enc_b(8, 6, 5, 0x1),            // 0x1C: bne t0, t1, +8 -> 0x24 (done)
        0x0010_0073u32,                 // 0x20: ebreak (crash!)
        enc_i(0, 0, 0x0, 0, 0x13),      // 0x24: nop (stop_pc)
    ];
    for (idx, w) in code.iter().enumerate() {
        bus.write32(RAM_BASE + (idx as u32) * 4, *w).unwrap();
    }

    let mut machine = Machine::new(bus, 1);
    machine.harts[0].pc = RAM_BASE;
    machine.harts[0].regs[10] = in_addr;

    let cfg = FuzzConfig {
        ram_addr: Some(in_addr),
        stop_pc: Some(RAM_BASE + 0x24),
        max_input_len: 8,
        max_steps: 200,
        iterations: Some(300),
        seed: 42,
        out_dir: Some(tmp_dir.clone()),
        ..Default::default()
    };
    let mut engine = FuzzerEngine::new(&mut machine, cfg, vec![vec![0u8; 8]]).unwrap();
    let stats = engine.run_campaign(&mut machine, None);
    let _ = std::fs::remove_dir_all(&tmp_dir);

    assert!(stats.cmplog_entries > 0, "expected CmpLog trace entries");
    assert!(
        stats.cmplog_hits >= 2,
        "expected CmpLog to crack both magic words, got hits={}",
        stats.cmplog_hits
    );
    assert!(
        stats.unique_crashes >= 1,
        "expected CmpLog to unlock chained ebreak crash within 300 iters"
    );
    assert_eq!(stats.crashes[0].cause, 3);
}

#[test]
fn phase_j_parallel_fuzzer_multicore_and_smp_mt() {
    use ferris_v::fuzz::{FuzzConfig, FuzzerEngine};

    // 1. Multi-core `ferris-v fuzz -j 2` parallel worker execution
    let tmp_dir =
        std::env::temp_dir().join(format!("ferris_phase_j_parfuzz_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);

    let mut bus = Bus::with_ram_size(1024 * 1024, Uart8250::new_headless(None, None));
    let in_addr = RAM_BASE + 0x2000;
    let code = [
        enc_i(0, 10, 0x2, 5, 0x03),     // lw t0, 0(a0)
        enc_u(0xDEAD_0000u32, 6, 0x37), // lui t1, 0xDEAD0
        enc_i(0x456, 6, 0x0, 6, 0x13),  // addi t1, t1, 0x456 -> 0xDEAD0456
        enc_b(8, 6, 5, 0x1),            // bne t0, t1, +8 -> stop_pc
        0x0010_0073u32,                 // ebreak
        enc_i(0, 0, 0x0, 0, 0x13),      // stop_pc (0x14)
    ];
    for (idx, w) in code.iter().enumerate() {
        bus.write32(RAM_BASE + (idx as u32) * 4, *w).unwrap();
    }
    let mut machine = Machine::new(bus, 1);
    machine.harts[0].pc = RAM_BASE;
    machine.harts[0].regs[10] = in_addr;

    let cfg = FuzzConfig {
        ram_addr: Some(in_addr),
        stop_pc: Some(RAM_BASE + 0x14),
        max_input_len: 4,
        max_steps: 100,
        iterations: Some(200),
        seed: 7,
        jobs: 2,
        out_dir: Some(tmp_dir.clone()),
        ..Default::default()
    };
    let mut engine = FuzzerEngine::new(&mut machine, cfg, vec![vec![0u8; 4]]).unwrap();
    let stats = engine.run_parallel(&mut machine, 2, None);
    let _ = std::fs::remove_dir_all(&tmp_dir);

    assert!(stats.iterations > 0);
    assert!(stats.cmplog_hits >= 1);
    assert!(stats.unique_crashes >= 1);

    // 2. Scoped multi-threaded SMP round execution (`Machine::run_round_parallel`)
    let mut smp_bus = Bus::with_ram_size(1024 * 1024, Uart8250::new_headless(None, None));
    let mb0 = RAM_BASE + 0x3000;
    let mb1 = RAM_BASE + 0x3004;
    // Code at 0x8000_0000: each hart reads mhartid, writes (mhartid + 10) to mb + mhartid*4, loops
    let smp_prog = [
        0xF140_2573u32,                     // csrr a0, mhartid
        enc_i(10, 10, 0x0, 11, 0x13),       // addi a1, a0, 10
        enc_i(2, 10, 0x1, 10, 0x13),        // slli a0, a0, 2
        enc_u(0x8000_3000u32, 12, 0x37),    // lui a2, 0x80003
        enc_r(0x00, 12, 10, 0x0, 10, 0x33), // add a0, a0, a2
        enc_s(0, 11, 10, 0x2, 0x23),        // sw a1, 0(a0)
        enc_j(0, 0),                        // j .
    ];
    for (idx, w) in smp_prog.iter().enumerate() {
        smp_bus.write32(RAM_BASE + (idx as u32) * 4, *w).unwrap();
    }
    let mut smp = Machine::new(smp_bus, 2);
    smp.harts[0].pc = RAM_BASE;
    smp.harts[1].pc = RAM_BASE;
    smp.run_round_parallel(64);
    assert_eq!(smp.bus.read32(mb0).unwrap(), 10);
    assert_eq!(smp.bus.read32(mb1).unwrap(), 11);
}

#[test]
fn phase_j_live_ui_interactive_fuzzer_start_and_stop() {
    use ferris_v::fuzz::FuzzConfig;
    use ferris_v::ui;
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::thread;

    let tmp_dir =
        std::env::temp_dir().join(format!("ferris_phase_j_uifuzz_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);

    let mut bus = Bus::with_ram_size(1024 * 1024, Uart8250::new_headless(None, None));
    let in_addr = RAM_BASE + 0x2000;
    let code = [
        enc_i(0, 10, 0x2, 5, 0x03),     // lw t0, 0(a0)
        enc_u(0x4142_4000u32, 6, 0x37), // lui t1, 0x41424
        enc_i(0x344, 6, 0x0, 6, 0x13),  // addi t1, t1, 0x344 -> 0x41424344
        enc_b(8, 6, 5, 0x1),            // bne t0, t1, +8
        0x0010_0073u32,                 // ebreak
        enc_i(0, 0, 0x0, 0, 0x13),      // stop_pc (0x14)
    ];
    for (idx, w) in code.iter().enumerate() {
        bus.write32(RAM_BASE + (idx as u32) * 4, *w).unwrap();
    }

    let mut machine = Machine::new(bus, 1);
    machine.harts[0].pc = RAM_BASE;
    machine.harts[0].regs[10] = in_addr;

    let fcfg = FuzzConfig {
        ram_addr: Some(in_addr),
        stop_pc: Some(RAM_BASE + 0x14),
        max_input_len: 4,
        max_steps: 100,
        out_dir: Some(tmp_dir.clone()),
        ..Default::default()
    };

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = thread::spawn(move || {
        ui::serve_machine_ui_listener_with_fuzz_cfg(
            listener,
            &mut machine,
            true,
            None,
            Some((fcfg, vec![vec![0u8; 4]])),
        )
        .unwrap();
    });

    let http_req = |req_bytes: &[u8]| -> String {
        let mut s = TcpStream::connect(addr).unwrap();
        s.write_all(req_bytes).unwrap();
        let mut buf = String::new();
        s.read_to_string(&mut buf).unwrap();
        buf
    };
    let post_cmd = |json: &str| -> String {
        let req = format!(
            "POST /api/cmd HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            json.len(),
            json
        );
        http_req(req.as_bytes())
    };

    let _ = post_cmd("{\"cmd\":\"fuzz_start\"}");
    let mut found_crash = false;
    for _ in 0..40 {
        let st = http_req(
            b"GET /api/state?ver=0 HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        if st.contains("\"unique_crashes\":1") {
            found_crash = true;
            break;
        }
        thread::sleep(std::time::Duration::from_millis(15));
    }
    assert!(found_crash, "live UI fuzzer did not find crash in time");

    let _ = post_cmd("{\"cmd\":\"fuzz_stop\"}");
    let stopped_st =
        http_req(b"GET /api/state?ver=0 HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    assert!(stopped_st.contains("\"active\":false"));

    let _ = post_cmd("{\"cmd\":\"quit\"}");
    srv.join().unwrap();
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn phase_j_aarch64_jit_codegen_valid_instructions() {
    use ferris_v::block::{DecodedBlock, BLOCK_MAX_LEN};
    use ferris_v::bus::CachedInst;
    use ferris_v::cpu::DecodedOp;
    use ferris_v::jit_aarch64::compile_block_aarch64;

    let mut blk = DecodedBlock::empty();
    blk.len = 6;
    blk.insts[0] = CachedInst {
        ir: 0,
        len: 4,
        op: DecodedOp::Lui {
            rd: 10,
            imm: 0x8000_2000,
        },
    };
    blk.insts[1] = CachedInst {
        ir: 0,
        len: 4,
        op: DecodedOp::Addi {
            rd: 11,
            rs1: 0,
            imm: 42,
        },
    };
    blk.insts[2] = CachedInst {
        ir: 0,
        len: 4,
        op: DecodedOp::Op {
            kind: 12, // mulhsu
            rd: 12,
            rs1: 10,
            rs2: 11,
        },
    };
    blk.insts[3] = CachedInst {
        ir: 0,
        len: 4,
        op: DecodedOp::Store {
            f3: 2,
            rs1: 10,
            rs2: 11,
            offset: 0,
        },
    };
    blk.insts[4] = CachedInst {
        ir: 0,
        len: 4,
        op: DecodedOp::Load {
            f3: 2,
            rd: 13,
            rs1: 10,
            offset: 0,
        },
    };
    blk.insts[5] = CachedInst {
        ir: 0,
        len: 4,
        op: DecodedOp::Branch {
            f3: 0x1,
            rs1: 11,
            rs2: 13,
            offset: 0u32.wrapping_sub(20),
        },
    };

    let (code, loop_top) = compile_block_aarch64(&blk).expect("AArch64 codegen should succeed");
    assert!(loop_top > 0 && (loop_top & 3) == 0);
    assert_eq!(code.len() & 3, 0);
    let words: Vec<u32> = code
        .chunks(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    // Starts with `stp x29, x30, [sp, #-80]!`
    assert_eq!(words[0], 0xA9BB_7BFD);
    // Ends with `ret` (`0xD65F_03C0`)
    assert_eq!(*words.last().unwrap(), 0xD65F_03C0);
    // Contains tail-chaining `br x9` (`0xD61F_0120`) and `movn w0, #0` (`0x1280_0000`)
    assert!(words.contains(&0xD61F_0120));
    assert!(words.contains(&0x1280_0000));

    // Block with Ecall must cleanly reject (`None`)
    let mut sys_blk = DecodedBlock::empty();
    sys_blk.len = 1;
    sys_blk.insts[0] = CachedInst {
        ir: 0x73,
        len: 4,
        op: DecodedOp::Ecall,
    };
    assert!(compile_block_aarch64(&sys_blk).is_none());
    let _ = BLOCK_MAX_LEN;
}

#[test]
fn phase_k_fdt_64bit_ram_and_rv64_snapshot_fvsnap04_and_smp_mt() {
    use ferris_v::cpu64::Machine64;
    use ferris_v::snapshot;
    use ferris_v::ui;
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::thread;

    // 1. 64-bit >4GiB RAM FDT `/memory@80000000` cell check
    let dtb8g = fdt::generate_dtb(&FdtConfig {
        machine: MachineKind::Virt,
        ram_size: 8u64 * 1024 * 1024 * 1024,
        is_rv64: true,
        ..Default::default()
    });
    // Expected big-endian reg cell: <0x0 0x80000000 0x2 0x0>
    let expected_reg: [u8; 16] = [0, 0, 0, 0, 0x80, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0];
    assert!(
        dtb8g.windows(16).any(|w| w == expected_reg),
        "expected full 64-bit 8GiB RAM reg property in DTB"
    );

    // 2. RV64 Machine64::run_round_parallel + FVSNAP04 save/load roundtrip + Web UI /api/snapshot + PMP JSON
    let tmp_snap =
        std::env::temp_dir().join(format!("ferris_phase_k_rv64_{}.snap", std::process::id()));
    let _ = std::fs::remove_file(&tmp_snap);

    let mut bus = Bus::with_ram_size(1024 * 1024, Uart8250::new_headless(None, None));
    let mb0 = RAM_BASE + 0x3000;
    let mb1 = RAM_BASE + 0x3004;
    let smp_prog = [
        0xF140_2573u32,                     // csrr a0, mhartid
        enc_i(40, 10, 0x0, 11, 0x13),       // addi a1, a0, 40
        enc_i(2, 10, 0x1, 10, 0x13),        // slli a0, a0, 2
        enc_u(0x3000, 12, 0x17),            // auipc a2, 0x3000 -> pc + 0x3000
        enc_i(-12, 12, 0x0, 12, 0x13),      // addi a2, a2, -12 -> RAM_BASE + 0x3000
        enc_r(0x00, 12, 10, 0x0, 10, 0x33), // add a0, a0, a2
        enc_s(0, 11, 10, 0x2, 0x23),        // sw a1, 0(a0)
        enc_j(0, 0),                        // j .
    ];
    for (idx, w) in smp_prog.iter().enumerate() {
        bus.write32(RAM_BASE + (idx as u32) * 4, *w).unwrap();
    }

    let mut m64 = Machine64::new(bus, 2);
    m64.harts[0].pc = RAM_BASE as u64;
    m64.harts[1].pc = RAM_BASE as u64;
    m64.harts[0].regs[31] = 0x1234_5678_9ABC_DEF0;
    m64.harts[0].csr.mstatus = 0x0000_000A_0000_1800;
    m64.harts[0].csr.pmp.cfg[0] = 0x1F;
    m64.harts[0].csr.pmp.addr[0] = 0x2000_FFFF;
    m64.run_round_parallel(64);
    assert_eq!(m64.bus.read32(mb0).unwrap(), 40);
    assert_eq!(m64.bus.read32(mb1).unwrap(), 41);

    snapshot::save_machine64_snapshot(&m64, &tmp_snap).unwrap();
    assert!(snapshot::is_rv64_snapshot(&tmp_snap));

    let mut m64_restored = Machine64::new(
        Bus::with_ram_size(1024 * 1024, Uart8250::new_headless(None, None)),
        1,
    );
    snapshot::load_machine64_snapshot(&mut m64_restored, &tmp_snap).unwrap();
    let _ = std::fs::remove_file(&tmp_snap);
    assert_eq!(m64_restored.harts.len(), 2);
    assert_eq!(m64_restored.harts[0].regs[31], 0x1234_5678_9ABC_DEF0);
    assert_eq!(m64_restored.harts[0].csr.mstatus, 0x0000_000A_0000_1800);
    assert_eq!(m64_restored.harts[0].csr.pmp.addr[0], 0x2000_FFFF);
    assert_eq!(m64_restored.bus.read32(mb0).unwrap(), 40);
    assert_eq!(m64_restored.bus.read32(mb1).unwrap(), 41);

    // 3. UI 64-bit CSR hex fields + `/api/snapshot` FVSNAP04 download
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = thread::spawn(move || {
        ui::serve_machine64_ui_listener(listener, &mut m64_restored, true).unwrap();
    });
    let http_req = |req_bytes: &[u8]| -> Vec<u8> {
        let mut s = TcpStream::connect(addr).unwrap();
        s.write_all(req_bytes).unwrap();
        let mut buf = Vec::new();
        s.read_to_end(&mut buf).unwrap();
        buf
    };
    let st_raw =
        http_req(b"GET /api/state?ver=0 HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    let st_str = String::from_utf8_lossy(&st_raw);
    assert!(st_str.contains("\"mstatus_hex\":\"0x0000000a00001800\""));
    assert!(st_str.contains("\"pmp\":[{\"idx\":0,\"cfg\":31,\"addr\":\"0x2000ffff\"}]"));

    let snap_raw =
        http_req(b"GET /api/snapshot HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    let hdr_end = snap_raw.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
    assert!(snap_raw[hdr_end + 4..].starts_with(b"FVSNAP04"));

    let quit_json = "{\"cmd\":\"quit\"}";
    let quit_req = format!(
        "POST /api/cmd HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        quit_json.len(),
        quit_json
    );
    let _ = http_req(quit_req.as_bytes());
    srv.join().unwrap();
}

#[test]
fn phase_k_adaptive_poll_stride_and_jit32_tlb_refill_trampoline() {
    // 32-bit S-mode Sv32 loop executing >3000 cycles across multiple 4 KiB pages
    // to exercise lifted batch poll stride + in-JIT TLB refill trampoline.
    let setup = |use_cache: bool| {
        let mut bus = Bus::with_ram_size(2 * 1024 * 1024, Uart8250::new_headless(None, None));
        let root_ppn = (RAM_BASE + 0x1_0000) >> 12;
        let pt_pa = RAM_BASE + 0x1_0000;
        let code_va = 0x1000_0000u32;
        let data_va = 0x2000_0000u32;
        // Identity map code_va (VA 0x1000_0000 -> PA 0x8000_0000, RWX U=0)
        // and map data_va + 0..4 pages -> 0x8002_0000..0x8002_4000 via megapage or L1+L0
        let leaf_code = ((RAM_BASE >> 12) << 10) | 0x0F; // DAGUXWRV: D=1 A=1 X=1 W=1 R=1 V=1 (0xCF)
        bus.write32(pt_pa + ((code_va >> 22) * 4), leaf_code | 0xC0)
            .unwrap();
        let leaf_data = (((RAM_BASE + 0x40_0000) >> 12) << 10) | 0xC7; // D=1 A=1 W=1 R=1 V=1
                                                                       // Wait: RAM is 2 MiB (`RAM_BASE + 0x0..0x20_0000`); map data superpage at PA RAM_BASE cleanly!
        let _ = leaf_data;
        let leaf_rw = ((RAM_BASE >> 12) << 10) | 0xCF;
        bus.write32(pt_pa + ((data_va >> 22) * 4), leaf_rw).unwrap();

        // Loop at code_va: sum i=1..500 reading/writing strided offsets across multiple 4 KiB data pages!
        let prog = [
            enc_u(data_va + 0x2_0000, 10, 0x37), // lui a0, data_va + 0x20000
            enc_i(500, 0, 0x0, 11, 0x13),        // li a1, 500
            enc_i(0, 0, 0x0, 12, 0x13),          // li a2, 0 (sum)
            enc_i(0, 0, 0x0, 13, 0x13),          // li a3, 0 (i)
            // loop @ +16: offset = (a3 & 3) * 4096 = ((a3 & 3) << 12)
            enc_i(3, 13, 0x7, 5, 0x13),        // andi t0, a3, 3
            enc_i(12, 5, 0x1, 5, 0x13),        // slli t0, t0, 12
            enc_r(0x00, 5, 10, 0x0, 6, 0x33),  // add t1, a0, t0
            enc_s(0, 13, 6, 0x2, 0x23),        // sw a3, 0(t1)
            enc_i(0, 6, 0x2, 7, 0x03),         // lw t2, 0(t1)
            enc_r(0x00, 7, 12, 0x0, 12, 0x33), // add a2, a2, t2
            enc_i(1, 13, 0x0, 13, 0x13),       // addi a3, a3, 1
            enc_b(-28, 13, 11, 0x1),           // bne a3, a1, -28 -> loop
            enc_j(0, 0),                       // j .
        ];
        for (i, &w) in prog.iter().enumerate() {
            bus.write32(RAM_BASE + (i as u32) * 4, w).unwrap();
        }
        let mut cpu = Cpu::new(bus);
        cpu.hart.pc = code_va;
        cpu.hart.priv_mode = 1; // S-mode
        cpu.hart.csr.satp = (1u32 << 31) | root_ppn;
        cpu.hart.cache_enabled = use_cache;
        cpu.hart.block_cache_enabled = use_cache;
        cpu
    };

    let mut ref_cpu = setup(false);
    ref_cpu.run_steps(6000);

    let mut jit_cpu = setup(true);
    let ran = jit_cpu.hart.step_block_batch(&mut jit_cpu.bus, 6000, true);
    assert!(
        ran > 255,
        "expected lifted batch stride (>255) on single call, ran={ran}"
    );
    jit_cpu.run_steps(6000 - ran as u64);

    // 0+1+..+499 = 499 * 500 / 2 = 124750
    assert_eq!(ref_cpu.reg(12), 124_750);
    assert_eq!(jit_cpu.reg(12), ref_cpu.reg(12));
    assert_eq!(jit_cpu.reg(13), ref_cpu.reg(13));
    assert_eq!(jit_cpu.hart.pc, ref_cpu.hart.pc);
}

#[test]
fn phase_k_rv64_jit64_alu_op32_sv39_cross_page_and_smc_parity() {
    use ferris_v::cpu64::Hart64;

    let enc64_opimm32 =
        |imm: i32, rs1: u32, f3: u32, rd: u32| -> u32 { enc_i(imm, rs1, f3, rd, 0x1B) };
    let enc64_op32 = |f7: u32, rs2: u32, rs1: u32, f3: u32, rd: u32| -> u32 {
        enc_r(f7, rs2, rs1, f3, rd, 0x3B)
    };

    let setup64 = |use_cache: bool, with_sv39: bool| {
        let mut bus = Bus::with_ram_size(2 * 1024 * 1024, Uart8250::new_headless(None, None));
        let page0 = RAM_BASE;
        let page1 = RAM_BASE + 0x1000;
        let data_pa = RAM_BASE + 0x2000;

        let base_va: u64 = if with_sv39 {
            0xFFFF_FFFF_8000_0000u64
        } else {
            RAM_BASE as u64
        };
        let root_pt_pa = RAM_BASE + 0x1_0000;
        if with_sv39 {
            // Identity/high-half Sv39 1GiB gigapage mapping `base_va` -> `RAM_BASE`
            let vpn2 = (base_va >> 30) & 0x1FF;
            let pte = (((RAM_BASE as u64 >> 12) & !0x3_FFFF) << 10) | 0xCF;
            // Notice `(RAM_BASE >> 12)` = `0x80000`, which is 1GiB aligned (`low 18 bits == 0`)!
            bus.write64(root_pt_pa as u64 + vpn2 * 8, pte).unwrap();
        }

        // Page 0: RV64I, OpImm32, Op32 (mulw/divw/remw edge cases), RV64M (mulhsu/div/rem), loops >= 32x,
        // cross-page jump to page1, store+SMC rewrite test at end.
        let prog0 = [
            enc_u(0xFFFF_F000u32, 10, 0x37), // lui a0, -0x1000 (sext64 -> -4096)
            enc64_opimm32(0x123, 10, 0x0, 11), // addiw a1, a0, 0x123 -> -3805
            enc64_opimm32(1, 11, 0x1, 11),   // slliw a1, a1, 1
            enc_i(32, 0, 0x0, 12, 0x13),     // addi a2, x0, 32 (loop counter)
            enc_u(0x0000_2000u32, 13, 0x17), // 0x10: auipc a3, 0x2000 -> base_va + 0x2010
            enc_i(-16, 13, 0x0, 13, 0x13),   // 0x14: addi a3, a3, -16 -> data_va
            enc_i(0, 0, 0x0, 0, 0x13),       // 0x18: nop
            enc_i(0, 0, 0x0, 15, 0x13),      // 0x1C: addi a5, x0, 0 (accum)
            // loop @ +32:
            enc64_op32(0x01, 11, 12, 0x0, 5),  // mulw t0, a2, a1
            enc_r(0x01, 11, 12, 0x2, 6, 0x33), // mulhsu t1, a2, a1
            enc_r(0x00, 5, 15, 0x0, 15, 0x33), // add a5, a5, t0
            enc_r(0x00, 6, 15, 0x4, 15, 0x33), // xor a5, a5, t1
            enc_s(0, 15, 13, 0x3, 0x23),       // sd a5, 0(a3)
            enc_i(0, 13, 0x3, 7, 0x03),        // ld t2, 0(a3)
            enc_r(0x00, 7, 15, 0x0, 15, 0x33), // add a5, a5, t2
            enc_i(-1, 12, 0x0, 12, 0x13),      // addi a2, a2, -1
            enc_b(-32, 0, 12, 0x1),            // bne a2, x0, loop
            // INT32_MIN / -1 and /0 check + cross-page jump to page1
            enc_u(0x8000_0000u32, 16, 0x37), // lui a6, 0x80000 (sext INT32_MIN)
            enc_i(-1, 0, 0x0, 17, 0x13),     // addi a7, x0, -1
            enc64_op32(0x01, 17, 16, 0x4, 18), // divw s2, a6, a7 -> INT32_MIN
            enc64_op32(0x01, 0, 16, 0x4, 19), // divw s3, a6, x0 -> -1
            enc64_op32(0x01, 17, 16, 0x6, 20), // remw s4, a6, a7 -> 0
            // jump to page1 (+4096 - current offset 88 = +4008)
            enc_j(4008, 0),
        ];
        for (i, &w) in prog0.iter().enumerate() {
            bus.write32(page0 + (i as u32) * 4, w).unwrap();
        }
        let _ = data_pa;
        // Clean page1 with explicit SMC over idx 7 (`addi s6, x0, 99` = 0x0630_0B13):
        let smc_inst = enc_i(99, 0, 0x0, 22, 0x13); // 0x06300B13
        let hi_val = smc_inst.wrapping_add(0x800) & 0xFFFF_F000;
        let lo_val = (smc_inst.wrapping_sub(hi_val)) as i32;
        let prog1_final = [
            enc_i(30, 0, 0x0, 21, 0x13),      // 0: li s5, 30
            enc_i(7, 15, 0x0, 15, 0x13),      // 4: addi a5, a5, 7
            enc_i(-1, 21, 0x0, 21, 0x13),     // 8: addi s5, s5, -1
            enc_b(-8, 0, 21, 0x1),            // 12: bne s5, x0, 4
            enc_u(0, 23, 0x17),               // 16: auipc s7, 0 (page1_va + 16)
            enc_u(hi_val, 24, 0x37),          // 20: lui s8, hi(smc_inst)
            enc_i(lo_val, 24, 0x0, 24, 0x13), // 24: addi s8, s8, lo(smc_inst)
            enc_s(20, 24, 23, 0x2, 0x23),     // 28: sw s8, 20(s7) -> (page1_va+16)+20 = +36!
            enc_i(0, 0, 0x0, 0, 0x13),        // 32: nop
            enc_i(1, 0, 0x0, 22, 0x13),       // 36: (originally addi s6, x0, 1 -> patched to 99!)
            enc_j(0, 0),                      // 40: j .
        ];
        for (i, &w) in prog1_final.iter().enumerate() {
            bus.write32(page1 + (i as u32) * 4, w).unwrap();
        }

        let mut hart = Hart64::new(0);
        hart.pc = base_va;
        hart.no_cache = !use_cache;
        if with_sv39 {
            hart.priv_mode = 1;
            hart.csr.satp = (8u64 << 60) | ((root_pt_pa as u64) >> 12);
        }
        (hart, bus)
    };

    for with_sv39 in [false, true] {
        let (mut h_ref, mut b_ref) = setup64(false, with_sv39);
        for _ in 0..800 {
            h_ref.step_with(&mut b_ref, false);
        }

        let (mut h_jit, mut b_jit) = setup64(true, with_sv39);
        let mut steps = 0usize;
        while steps < 800 {
            let ran = h_jit.step_block_batch(&mut b_jit, 800 - steps, false);
            if ran > 0 {
                steps += ran;
            } else {
                h_jit.step_with(&mut b_jit, false);
                steps += 1;
            }
        }

        assert_eq!(h_jit.reg(15), h_ref.reg(15), "sv39={with_sv39} a5 mismatch");
        assert_eq!(
            h_jit.reg(18),
            h_ref.reg(18),
            "sv39={with_sv39} s2(divw) mismatch"
        );
        assert_eq!(
            h_jit.reg(19),
            h_ref.reg(19),
            "sv39={with_sv39} s3(divw/0) mismatch"
        );
        assert_eq!(
            h_jit.reg(20),
            h_ref.reg(20),
            "sv39={with_sv39} s4(remw) mismatch"
        );
        assert_eq!(
            h_jit.reg(22),
            99,
            "sv39={with_sv39} SMC s6 must be patched to 99"
        );
        assert_eq!(h_jit.pc, h_ref.pc);

        #[cfg(all(feature = "jit", target_arch = "x86_64"))]
        {
            assert!(
                h_jit.jit64.compiled_blocks >= 1,
                "expected jit64 compilation"
            );
            assert!(h_jit.jit64.jit_execs > 0, "expected jit64 executions");
        }
    }
}

#[test]
fn phase_k_aarch64_pinned_regs_codegen_parity() {
    use ferris_v::block::DecodedBlock;
    use ferris_v::bus::CachedInst;
    use ferris_v::cpu::DecodedOp;
    use ferris_v::jit_aarch64::compile_block_aarch64;

    let mut blk = DecodedBlock::empty();
    blk.len = 4;
    blk.insts[0] = CachedInst {
        ir: 0,
        len: 4,
        op: DecodedOp::Addi {
            rd: 10, // pinned a0 (x25)
            rs1: 2, // pinned sp (x24)
            imm: 16,
        },
    };
    blk.insts[1] = CachedInst {
        ir: 0,
        len: 4,
        op: DecodedOp::Addi {
            rd: 11, // pinned a1 (x26)
            rs1: 1, // pinned ra (x23)
            imm: 4,
        },
    };
    blk.insts[2] = CachedInst {
        ir: 0,
        len: 4,
        op: DecodedOp::Op {
            kind: 0,
            rd: 10,
            rs1: 10,
            rs2: 11,
        },
    };
    blk.insts[3] = CachedInst {
        ir: 0,
        len: 4,
        op: DecodedOp::Jalr {
            rd: 0,
            rs1: 1,
            offset: 0,
        },
    };
    let (code, loop_top) = compile_block_aarch64(&blk).expect("pinned A64 codegen ok");
    assert!(loop_top > 0);
    let w0 = u32::from_le_bytes([code[0], code[1], code[2], code[3]]);
    // Prologue allocates 80-byte frame: `stp x29, x30, [sp, #-80]!` (`imm7 = -10` -> `0xA9BB_7BFD`)
    assert_eq!(w0, 0xA9BB_7BFD);
    let last_w = u32::from_le_bytes([
        code[code.len() - 4],
        code[code.len() - 3],
        code[code.len() - 2],
        code[code.len() - 1],
    ]);
    assert_eq!(last_w, 0xD65F_03C0); // RET
}

#[test]
fn phase_l_jit64_bitmanip_zicond_and_in_jit_coverage_parity() {
    use ferris_v::cpu64::Machine64;
    use ferris_v::ext::CoverageMap;

    let mut prog: Vec<u32> = vec![
        // Initial operands via 32-bit sign-extended immediates / small positive seeds:
        // x10 (a0) = 0x1234_5678, x11 (a1) = 0x8000_0001 (negative i64), x12 (a2) = 5 (shift/bit)
        enc_u(0x1234_5000, 10, 0x37),    // lui a0, 0x12345
        enc_i(0x678, 10, 0x0, 10, 0x13), // addi a0, a0, 0x678
        enc_u(0x8000_0000, 11, 0x37),    // lui a1, 0x80000 -> sign-extended negative i64
        enc_i(1, 11, 0x0, 11, 0x13),     // addi a1, a1, 1
        enc_i(5, 0, 0x0, 12, 0x13),      // li a2, 5
        enc_i(40, 0, 0x0, 20, 0x13),     // li s4, 40 iterations (> HOT_THRESHOLD)
    ];

    let loop_idx = prog.len();
    // Zba 64 & .uw
    prog.push(enc_r(0x10, 11, 10, 0x2, 13, 0x33)); // sh1add a3, a0, a1
    prog.push(enc_r(0x10, 11, 10, 0x4, 14, 0x33)); // sh2add a4, a0, a1
    prog.push(enc_r(0x10, 11, 10, 0x6, 15, 0x33)); // sh3add a5, a0, a1
    prog.push(enc_r(0x04, 11, 13, 0x0, 13, 0x3B)); // add.uw a3, a3, a1
    prog.push(enc_r(0x10, 11, 14, 0x4, 14, 0x3B)); // sh2add.uw a4, a4, a1
    prog.push(enc_r(0x04, 0, 15, 0x4, 15, 0x3B)); // zext.h a5, a5 (RV64)
    prog.push(enc_i((0x02 << 6) | 7, 13, 0x1, 13, 0x1B)); // slli.uw a3, a3, 7

    // Zbb unary & binary & 32w
    prog.push(enc_i(0x600, 10, 0x1, 16, 0x13)); // clz a6, a0
    prog.push(enc_i(0x601, 11, 0x1, 17, 0x13)); // ctz a7, a1
    prog.push(enc_i(0x602, 13, 0x1, 18, 0x13)); // cpop s2, a3
    prog.push(enc_i(0x604, 18, 0x1, 18, 0x13)); // sext.b s2, s2
    prog.push(enc_i(0x605, 14, 0x1, 14, 0x13)); // sext.h a4, a4
    prog.push(enc_i(0x287, 13, 0x5, 19, 0x13)); // orc.b s3, a3
    prog.push(enc_i(0x6B8, 19, 0x5, 19, 0x13)); // rev8 s3, s3
    prog.push(enc_i(0x600, 10, 0x1, 21, 0x1B)); // clzw s5, a0
    prog.push(enc_i(0x601, 11, 0x1, 22, 0x1B)); // ctzw s6, a1
    prog.push(enc_i(0x602, 13, 0x1, 23, 0x1B)); // cpopw s7, a3
    prog.push(enc_i((0x18 << 6) | 9, 23, 0x5, 23, 0x1B)); // roriw s7, s7, 9
    prog.push(enc_r(0x20, 15, 19, 0x7, 19, 0x33)); // andn s3, s3, a5
    prog.push(enc_r(0x20, 14, 19, 0x6, 19, 0x33)); // orn s3, s3, a4
    prog.push(enc_r(0x20, 16, 19, 0x4, 19, 0x33)); // xnor s3, s3, a6
    prog.push(enc_r(0x05, 11, 10, 0x4, 24, 0x33)); // min s8, a0, a1
    prog.push(enc_r(0x05, 11, 10, 0x6, 25, 0x33)); // max s9, a0, a1
    prog.push(enc_r(0x05, 11, 10, 0x5, 26, 0x33)); // minu s10, a0, a1
    prog.push(enc_r(0x05, 11, 10, 0x7, 27, 0x33)); // maxu s11, a0, a1
    prog.push(enc_r(0x30, 12, 13, 0x1, 13, 0x33)); // rol a3, a3, a2
    prog.push(enc_r(0x30, 12, 14, 0x5, 14, 0x3B)); // rorw a4, a4, a2

    // Zbs + Zicond + loop branch
    prog.push(enc_i((0x0A << 6) | 39, 24, 0x1, 24, 0x13)); // bseti s8, s8, 39
    prog.push(enc_r(0x24, 12, 24, 0x5, 28, 0x33)); // bext t3, s8, a2
    prog.push(enc_r(0x34, 12, 24, 0x1, 24, 0x33)); // binv s8, s8, a2
    prog.push(enc_r(0x07, 28, 25, 0x5, 29, 0x33)); // czero.eqz t4, s9, t3
    prog.push(enc_r(0x07, 28, 25, 0x7, 30, 0x33)); // czero.nez t5, s9, t3

    prog.push(enc_i(1, 10, 0x0, 10, 0x13)); // addi a0, a0, 1 (mutate across iters)
    prog.push(enc_i(-1, 20, 0x0, 20, 0x13)); // addi s4, s4, -1
    let back_off = -(((prog.len() - loop_idx) * 4) as i32);
    prog.push(enc_b(back_off, 0, 20, 0x1)); // bne s4, x0, loop
    prog.push(enc_j(0, 0)); // halt `j .`
    let end_pc = RAM_BASE as u64 + ((prog.len() - 1) * 4) as u64;

    let run_variant = |no_cache: bool| {
        let mut bus = Bus::with_ram_size(1024 * 1024, Uart8250::new_headless(None, None));
        for (i, w) in prog.iter().enumerate() {
            bus.write32(RAM_BASE + (i as u32) * 4, *w).unwrap();
        }
        let mut m = Machine64::new(bus, 1);
        m.set_enable_b(true);
        m.set_enable_zicond(true);
        m.harts[0].no_cache = no_cache;
        m.harts[0].coverage = Some(CoverageMap::new());
        m.harts[0].pc = RAM_BASE as u64;
        for _ in 0..40 {
            if m.harts[0].pc == end_pc {
                break;
            }
            m.run_round(1024);
        }
        m
    };

    let m_ref = run_variant(true);
    let m_fast = run_variant(false);
    assert_eq!(m_ref.harts[0].pc, end_pc);
    assert_eq!(m_fast.harts[0].pc, end_pc);
    assert_eq!(
        m_ref.harts[0].regs, m_fast.harts[0].regs,
        "JIT64 Zba/Zbb/Zbs/Zicond register mismatch against interpreter"
    );
    let c_ref = m_ref.harts[0].coverage.as_ref().unwrap();
    let c_fast = m_fast.harts[0].coverage.as_ref().unwrap();
    assert!(c_ref.unique_edges > 0 && c_ref.total_edges >= 40);
    assert_eq!(c_ref.unique_edges, c_fast.unique_edges);
    assert_eq!(c_ref.total_edges, c_fast.total_edges);
    assert_eq!(c_ref.prev_loc, c_fast.prev_loc);
    assert_eq!(c_ref.bitmap, c_fast.bitmap);

    #[cfg(all(feature = "jit", target_arch = "x86_64"))]
    {
        assert!(m_fast.harts[0].jit64.compiled_blocks > 0);
        assert!(m_fast.harts[0].jit64.jit_execs > 0);
    }

    // Verify disabled Zbb/Zicond inside hot JIT64 block cleanly traps with IllegalInstruction
    let mut tbus = Bus::with_ram_size(512 * 1024, Uart8250::new_headless(None, None));
    tbus.write32(RAM_BASE, enc_i(0x600, 10, 0x1, 11, 0x13))
        .unwrap(); // clz (requires B)
    let mut tm = Machine64::new(tbus, 1);
    tm.harts[0].csr.mtvec = RAM_BASE as u64 + 0x100;
    tm.harts[0].pc = RAM_BASE as u64;
    tm.run_round(4);
    assert_eq!(tm.harts[0].csr.mcause, 2);
}

#[test]
fn phase_l_rv64_cow_snapshot64_and_parallel_cmplog_fuzzer() {
    use ferris_v::cow_snap::CowSnapshot64;
    use ferris_v::cpu64::Machine64;
    use ferris_v::fuzz::{FuzzConfig, FuzzOutcome, FuzzerEngine64};
    use ferris_v::snapshot;

    // 1. CowSnapshot64 dirty-page reset parity
    let mut cbus = Bus::with_ram_size(1024 * 1024, Uart8250::new_headless(None, None));
    let test_pa = RAM_BASE + 0x3000;
    cbus.write64(test_pa as u64, 0x1122_3344_5566_7788).unwrap();
    let mut cm = Machine64::new(cbus, 1);
    cm.harts[0].regs[5] = 0xCAFE_BABE_1234_5678;
    let snap64 = CowSnapshot64::capture_machine(&mut cm);

    cm.harts[0].regs[5] = 0x9999;
    cm.bus
        .write64(test_pa as u64, 0xDEAD_BEEF_0000_0001)
        .unwrap();
    assert_eq!(CowSnapshot64::dirty_page_count(&cm.bus), 1);
    let restored = snap64.restore_machine(&mut cm);
    assert_eq!(restored, 1);
    assert_eq!(cm.harts[0].regs[5], 0xCAFE_BABE_1234_5678);
    assert_eq!(
        cm.bus.read64(test_pa as u64).unwrap(),
        0x1122_3344_5566_7788
    );

    // 2. Multi-core FuzzerEngine64 with CmpLog + FVSNAP04 crash bundle
    let tmp_dir =
        std::env::temp_dir().join(format!("ferris_phase_l_fuzz64_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);

    let mut bus = Bus::with_ram_size(1024 * 1024, Uart8250::new_headless(None, None));
    let in_addr = RAM_BASE + 0x2000;
    // RV64 harness: lw t0, 0(a0); lui t1, 0x13370; addi t1, t1, 0x421; bne t0, t1, +8; ebreak; nop
    let code = [
        enc_i(0, 10, 0x2, 5, 0x03),     // lw t0, 0(a0)
        enc_u(0x1337_0000u32, 6, 0x37), // lui t1, 0x13370
        enc_i(0x421, 6, 0x0, 6, 0x13),  // addi t1, t1, 0x421 -> 0x13370421
        enc_b(8, 6, 5, 0x1),            // bne t0, t1, +8
        0x0010_0073u32,                 // ebreak
        enc_i(0, 0, 0x0, 0, 0x13),      // stop_pc (0x14)
    ];
    for (idx, w) in code.iter().enumerate() {
        bus.write32(RAM_BASE + (idx as u32) * 4, *w).unwrap();
    }

    let mut machine = Machine64::new(bus, 1);
    machine.harts[0].pc = RAM_BASE as u64;
    machine.harts[0].regs[10] = in_addr as u64;

    let cfg = FuzzConfig {
        ram_addr: Some(in_addr),
        ram_addr64: Some(in_addr as u64),
        stop_pc: Some(RAM_BASE + 0x14),
        stop_pc64: Some(RAM_BASE as u64 + 0x14),
        max_input_len: 4,
        max_steps: 100,
        iterations: Some(200),
        seed: 99,
        jobs: 2,
        out_dir: Some(tmp_dir.clone()),
        ..Default::default()
    };
    let mut engine = FuzzerEngine64::new(&mut machine, cfg, vec![vec![0u8; 4]]).unwrap();
    let ok = engine.run_one(&mut machine, &0u32.to_le_bytes());
    assert!(matches!(ok, FuzzOutcome::Ok { .. }));
    let stats = engine.run_parallel(&mut machine, 2, None);

    assert!(
        stats.unique_crashes >= 1,
        "expected RV64 fuzzer to crack magic"
    );
    assert!(snapshot::is_rv64_snapshot(tmp_dir.join("baseline.snap")));
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn phase_l_rv64_ui_cow_profiler_and_live_fuzzer() {
    use ferris_v::cpu64::Machine64;
    use ferris_v::fuzz::FuzzConfig;
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::thread;

    let tmp_dir = std::env::temp_dir().join(format!("ferris_phase_l_ui64_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);

    let mut bus = Bus::with_ram_size(1024 * 1024, Uart8250::new_headless(None, None));
    let in_addr = RAM_BASE + 0x2000;
    // Call helper at +16 then loop cleanly at +0..+12:
    // +0: jal ra, +16 ; +4: addi a0, a0, 1 ; +8: jal x0, -8 ; +12: nop ; +16: jalr x0, ra, 0
    let prog = [
        enc_j(1, 16),                // +0: jal ra, +16
        enc_i(1, 10, 0x0, 10, 0x13), // +4: addi a0, a0, 1
        enc_j(0, (-8i32) as u32),    // +8: j +0
        enc_i(0, 0, 0x0, 0, 0x13),   // +12: nop
        enc_i(0, 1, 0x0, 0, 0x67),   // +16: ret
    ];
    for (idx, w) in prog.iter().enumerate() {
        bus.write32(RAM_BASE + (idx as u32) * 4, *w).unwrap();
    }

    let mut machine = Machine64::new(bus, 1);
    machine.harts[0].pc = RAM_BASE as u64;
    machine.harts[0].regs[10] = 7;

    let fcfg = FuzzConfig {
        ram_addr: Some(in_addr),
        ram_addr64: Some(in_addr as u64),
        stop_pc: Some(RAM_BASE + 12),
        stop_pc64: Some(RAM_BASE as u64 + 12),
        max_input_len: 4,
        max_steps: 20,
        iterations: Some(8),
        out_dir: Some(tmp_dir.clone()),
        ..Default::default()
    };

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = thread::spawn(move || {
        ui::serve_machine64_ui_listener_with_fuzz_cfg(
            listener,
            &mut machine,
            true,
            None,
            Some((fcfg, vec![vec![0u8; 4]])),
        )
        .unwrap();
    });

    let http_get = |path: &str| -> String {
        let mut s = TcpStream::connect(addr).unwrap();
        let req = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        s.write_all(req.as_bytes()).unwrap();
        let mut buf = String::new();
        s.read_to_string(&mut buf).unwrap();
        buf
    };
    let post_cmd = |json: &str| -> String {
        let mut s = TcpStream::connect(addr).unwrap();
        let req = format!(
            "POST /api/cmd HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            json.len(),
            json
        );
        s.write_all(req.as_bytes()).unwrap();
        let mut buf = String::new();
        s.read_to_string(&mut buf).unwrap();
        buf
    };

    // Enable profiler + coverage, step, verify folded profile & state JSON, then test CoW reset
    let _ = post_cmd("{\"cmd\":\"toggle_prof\"}");
    let _ = post_cmd("{\"cmd\":\"toggle_cov\"}");
    let _ = post_cmd("{\"cmd\":\"step\",\"n\":30}");

    let state = http_get("/api/state?ver=0");
    assert!(state.contains("\"arch\":\"rv64\""));
    assert!(state.contains("\"prof\":{\"enabled\":true"));
    assert!(state.contains("\"cov\":{\"enabled\":true"));
    assert!(state.contains("\"cow\":{\"ready\":true"));

    let folded = http_get("/api/profile.folded");
    assert!(
        !folded.trim().is_empty(),
        "expected non-empty RV64 folded profile"
    );

    let _ = post_cmd("{\"cmd\":\"cow_restore\"}");
    let _ = post_cmd("{\"cmd\":\"fuzz_start\",\"ram_addr\":\"0x80002000\"}");
    thread::sleep(std::time::Duration::from_millis(80));
    let _ = post_cmd("{\"cmd\":\"fuzz_stop\"}");
    let fuzz_state = http_get("/api/state?ver=0");
    assert!(fuzz_state.contains("\"fuzz\":{"));

    let _ = post_cmd("{\"cmd\":\"quit\"}");
    srv.join().unwrap();
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn phase_l_aarch64_bitmanip_and_zicond_codegen_parity() {
    use ferris_v::block::DecodedBlock;
    use ferris_v::bus::CachedInst;
    use ferris_v::cpu::DecodedOp;
    use ferris_v::jit_aarch64::compile_block_aarch64;

    let mut blk = DecodedBlock::empty();
    blk.len = 9;
    blk.insts[0].op = DecodedOp::Op {
        kind: 18,
        rd: 10,
        rs1: 10,
        rs2: 11,
    }; // sh1add
    blk.insts[1].op = DecodedOp::Op {
        kind: 21,
        rd: 10,
        rs1: 10,
        rs2: 11,
    }; // andn
    blk.insts[2].op = DecodedOp::Op {
        kind: 24,
        rd: 10,
        rs1: 10,
        rs2: 11,
    }; // min
    blk.insts[3].op = DecodedOp::Op {
        kind: 28,
        rd: 10,
        rs1: 10,
        rs2: 12,
    }; // rol
    blk.insts[4].op = DecodedOp::Op {
        kind: 33,
        rd: 10,
        rs1: 10,
        rs2: 12,
    }; // bset
    blk.insts[5].op = DecodedOp::Op {
        kind: 35,
        rd: 10,
        rs1: 10,
        rs2: 11,
    }; // czero.eqz
    blk.insts[6].op = DecodedOp::UnaryB {
        kind: 0,
        rd: 10,
        rs1: 10,
    }; // clz
    blk.insts[7].op = DecodedOp::UnaryB {
        kind: 6,
        rd: 10,
        rs1: 10,
    }; // rev8
    blk.insts[8] = CachedInst {
        ir: 0,
        len: 4,
        op: DecodedOp::ImmB {
            kind: 0,
            rd: 10,
            rs1: 10,
            shamt: 7,
        },
    };
    let (code, loop_top) = compile_block_aarch64(&blk).expect("A64 Zba/Zbb/Zbs/Zicond codegen ok");
    assert!(loop_top > 0 && (code.len() & 3) == 0);
    let last_w = u32::from_le_bytes([
        code[code.len() - 4],
        code[code.len() - 3],
        code[code.len() - 2],
        code[code.len() - 1],
    ]);
    assert_eq!(last_w, 0xD65F_03C0);
}

#[test]
fn phase_m_cpu64_and_jit64_fence_coalescing() {
    use ferris_v::cpu64::Machine64;

    let fence = 0x0FF0_000Fu32; // FENCE iorw, iorw
    let prog = [
        enc_i(30, 0, 0x0, 5, 0x13),  // li t0, 30
        enc_i(3, 10, 0x0, 10, 0x13), // loop: addi a0, a0, 3
        fence,                       // fence (coalesced inside block + JIT64!)
        enc_i(-1, 5, 0x0, 5, 0x13),  // addi t0, t0, -1
        enc_b(-12, 0, 5, 0x1),       // bne t0, x0, loop
        enc_j(0, 0),                 // halt `j .`
    ];
    let end_pc = RAM_BASE as u64 + 20;

    let mut bus = Bus::with_ram_size(512 * 1024, Uart8250::new_headless(None, None));
    for (i, w) in prog.iter().enumerate() {
        bus.write32(RAM_BASE + (i as u32) * 4, *w).unwrap();
    }
    let mut m = Machine64::new(bus, 1);
    m.harts[0].pc = RAM_BASE as u64;
    for _ in 0..20 {
        if m.harts[0].pc == end_pc {
            break;
        }
        m.run_round(1024);
    }
    assert_eq!(m.harts[0].pc, end_pc);
    assert_eq!(m.harts[0].regs[10], 90);
    #[cfg(all(feature = "jit", target_arch = "x86_64"))]
    {
        assert!(m.harts[0].jit64.compiled_blocks > 0);
        assert!(m.harts[0].jit64.jit_execs > 0);
    }
}

#[test]
fn phase_m_rv64_time_travel_and_gdb_bs_bc() {
    use ferris_v::cpu64::Machine64;
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::thread;

    let mut bus = Bus::with_ram_size(512 * 1024, Uart8250::new_headless(None, None));
    let data_pa = RAM_BASE + 0x2000;
    // +0: lui t1, 0x80002 (wait: negative in RV64! Use auipc + 0x2000 for 0x80002000)
    let prog = [
        enc_u(0x2000, 6, 0x17),     // +0: auipc t1, 0x2000 -> 0x8000_2000
        enc_i(10, 0, 0x0, 5, 0x13), // +4: li t0, 10
        enc_i(42, 0, 0x0, 7, 0x13), // +8: li t2, 42
        enc_s(0, 7, 6, 0x3, 0x23),  // +12: sd t2, 0(t1)
        enc_i(1, 5, 0x0, 5, 0x13),  // +16: addi t0, t0, 1 -> 11
        0x0010_0073u32,             // +20: ebreak
    ];
    for (i, w) in prog.iter().enumerate() {
        bus.write32(RAM_BASE + (i as u32) * 4, *w).unwrap();
    }

    let mut machine = Machine64::new(bus, 1);
    machine.harts[0].pc = RAM_BASE as u64;

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        gdb::serve_machine64_stream_time_travel(&mut machine, stream).unwrap();
        machine
    });

    let mut cli = TcpStream::connect(addr).unwrap();
    let send_pkt = |s: &mut TcpStream, body: &str| {
        let sum: u8 = body.bytes().fold(0u8, |acc, b| acc.wrapping_add(b));
        let pkt = format!("${body}#{sum:02x}");
        s.write_all(pkt.as_bytes()).unwrap();
    };
    let read_pkt = |s: &mut TcpStream| -> String {
        let mut buf = [0u8; 4096];
        let mut collected = String::new();
        loop {
            let n = s.read(&mut buf).unwrap();
            if n == 0 {
                break;
            }
            collected.push_str(&String::from_utf8_lossy(&buf[..n]));
            if let Some(dollar) = collected.find('$') {
                if let Some(hash) = collected[dollar + 1..].find('#') {
                    let end = dollar + 1 + hash + 3;
                    if collected.len() >= end {
                        let _ = s.write_all(b"+");
                        return collected[dollar + 1..dollar + 1 + hash].to_string();
                    }
                }
            }
        }
        String::new()
    };

    send_pkt(&mut cli, "qSupported");
    let qsup = read_pkt(&mut cli);
    assert!(qsup.contains("ReverseStep+") && qsup.contains("ReverseContinue+"));

    // Set breakpoint at +12 (`sd`) and continue to ebreak (+20), then `bs` and `bc`!
    send_pkt(&mut cli, &format!("Z0,{:x},4", RAM_BASE + 12));
    assert_eq!(read_pkt(&mut cli), "OK");
    send_pkt(&mut cli, "c");
    assert_eq!(read_pkt(&mut cli), "S05"); // stopped on Z0 @ +12
    send_pkt(&mut cli, "c");
    assert_eq!(read_pkt(&mut cli), "S05"); // stopped on ebreak @ +20

    // Reverse step 1 instruction: should rewind addi t0 (t0 goes back 11 -> 10!)
    send_pkt(&mut cli, "bs");
    assert_eq!(read_pkt(&mut cli), "S05");
    send_pkt(&mut cli, "p5");
    let r5_after_bs = read_pkt(&mut cli);
    let r5_val = u64::from_le_bytes(
        (0..8)
            .map(|k| u8::from_str_radix(&r5_after_bs[k * 2..k * 2 + 2], 16).unwrap())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap(),
    );
    assert_eq!(r5_val, 10, "bs did not roll back addi t0");

    // Reverse continue: should roll back past `sd` to breakpoint at +12 (data_pa restored to 0!)
    send_pkt(&mut cli, "bc");
    assert_eq!(read_pkt(&mut cli), "S05");
    send_pkt(&mut cli, "p20"); // pc
    let pc_hex = read_pkt(&mut cli);
    let pc_val = u64::from_le_bytes(
        (0..8)
            .map(|k| u8::from_str_radix(&pc_hex[k * 2..k * 2 + 2], 16).unwrap())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap(),
    );
    assert_eq!(pc_val, RAM_BASE as u64 + 12);

    send_pkt(&mut cli, "D");
    let _ = read_pkt(&mut cli);
    drop(cli);
    let mut final_m = srv.join().unwrap();
    assert_eq!(final_m.bus.read64(data_pa as u64).unwrap(), 0);
}

#[test]
fn phase_m_rv64_ui_time_travel_scrubber() {
    use ferris_v::cpu64::Machine64;
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::thread;

    let mut bus = Bus::with_ram_size(512 * 1024, Uart8250::new_headless(None, None));
    let prog = [
        enc_i(1, 10, 0x0, 10, 0x13), // addi a0, a0, 1
        enc_i(1, 10, 0x0, 10, 0x13),
        enc_i(1, 10, 0x0, 10, 0x13),
        enc_i(1, 10, 0x0, 10, 0x13),
        enc_j(0, (-16i32) as u32), // loop back to +0
    ];
    for (i, w) in prog.iter().enumerate() {
        bus.write32(RAM_BASE + (i as u32) * 4, *w).unwrap();
    }
    let mut machine = Machine64::new(bus, 1);
    machine.harts[0].pc = RAM_BASE as u64;

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = thread::spawn(move || {
        ui::serve_machine64_ui_listener(listener, &mut machine, true).unwrap();
    });

    let http_get = |path: &str| -> String {
        let mut s = TcpStream::connect(addr).unwrap();
        let req = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        s.write_all(req.as_bytes()).unwrap();
        let mut buf = String::new();
        s.read_to_string(&mut buf).unwrap();
        buf
    };
    let post_cmd = |json: &str| -> String {
        let mut s = TcpStream::connect(addr).unwrap();
        let req = format!(
            "POST /api/cmd HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            json.len(),
            json
        );
        s.write_all(req.as_bytes()).unwrap();
        let mut buf = String::new();
        s.read_to_string(&mut buf).unwrap();
        buf
    };

    let _ = post_cmd("{\"cmd\":\"step\",\"n\":10}");
    let s1 = http_get("/api/state?ver=0");
    assert!(s1.contains("\"instret\":10"));

    let _ = post_cmd("{\"cmd\":\"bs\",\"n\":3}");
    let s2 = http_get("/api/state?ver=0");
    assert!(s2.contains("\"instret\":7"));

    let _ = post_cmd("{\"cmd\":\"seek\",\"instret\":2}");
    let s3 = http_get("/api/state?ver=0");
    assert!(s3.contains("\"instret\":2"));

    let _ = post_cmd("{\"cmd\":\"quit\"}");
    srv.join().unwrap();
}

#[test]
fn phase_m_aarch64_div_rem_and_sv32_refill_codegen() {
    use ferris_v::block::DecodedBlock;
    use ferris_v::bus::CachedInst;
    use ferris_v::cpu::DecodedOp;
    use ferris_v::jit_aarch64::compile_block_aarch64;

    let mut blk = DecodedBlock::empty();
    blk.len = 6;
    blk.insts[0].op = DecodedOp::Op {
        kind: 14,
        rd: 10,
        rs1: 10,
        rs2: 11,
    }; // div
    blk.insts[1].op = DecodedOp::Op {
        kind: 15,
        rd: 10,
        rs1: 10,
        rs2: 12,
    }; // divu
    blk.insts[2].op = DecodedOp::Op {
        kind: 16,
        rd: 10,
        rs1: 10,
        rs2: 11,
    }; // rem
    blk.insts[3].op = DecodedOp::Op {
        kind: 17,
        rd: 10,
        rs1: 10,
        rs2: 12,
    }; // remu
    blk.insts[4].op = DecodedOp::Load {
        f3: 2,
        rd: 10,
        rs1: 2,
        offset: 0,
    }; // lw (Sv32 + refill path)
    blk.insts[5] = CachedInst {
        ir: 0,
        len: 4,
        op: DecodedOp::Jalr {
            rd: 0,
            rs1: 1,
            offset: 0,
        },
    };
    let (code, loop_top) = compile_block_aarch64(&blk).expect("A64 div/rem + Sv32 refill ok");
    assert!(loop_top > 0 && (code.len() & 3) == 0);
    // Verify `blr x9` (`0xD63F_0120`) is emitted for in-JIT Sv32 TLB refill
    let has_blr_x9 = code
        .chunks(4)
        .any(|c| c.len() == 4 && u32::from_le_bytes([c[0], c[1], c[2], c[3]]) == 0xD63F_0120);
    assert!(
        has_blr_x9,
        "expected in-JIT BLR X9 refill call in A64 codegen"
    );
    let last_w = u32::from_le_bytes([
        code[code.len() - 4],
        code[code.len() - 3],
        code[code.len() - 2],
        code[code.len() - 1],
    ]);
    assert_eq!(last_w, 0xD65F_03C0);
}

#[test]
fn built_in_demo_firmware_boots_and_renders() {
    use ferris_v::demo::build_demo_with_symbols;

    let (fw, syms) = build_demo_with_symbols();
    assert!(!fw.is_empty());
    assert!(syms.iter().any(|s| s.name == "start"));
    assert!(syms.iter().any(|s| s.name == "shell_loop"));
    assert!(syms.iter().any(|s| s.name == "bench_fib"));
    assert!(syms.iter().any(|s| s.name == "draw_fb"));

    let tx_buf = Arc::new(Mutex::new(Vec::new()));
    let uart = Uart8250::new_headless(None, Some(Arc::clone(&tx_buf)));
    let mut bus = Bus::with_ram_size(4 * 1024 * 1024, uart);
    bus.enable_gpu(640, 480);
    bus.symbols = syms;
    for (idx, chunk) in fw.chunks(4).enumerate() {
        let mut word = [0u8; 4];
        word[..chunk.len()].copy_from_slice(chunk);
        bus.write32(RAM_BASE + (idx as u32) * 4, u32::from_le_bytes(word))
            .unwrap();
    }

    let mut cpu = Cpu::new(bus);
    cpu.set_enable_c(true);
    cpu.set_enable_b(true);
    cpu.run_steps(400_000);

    let output = String::from_utf8_lossy(&tx_buf.lock().unwrap()).into_owned();
    assert!(output.contains("[ferris-v] OpenMonitor RV32IMAC booting"));
    assert!(output.contains("fib(12)=144"));
    assert!(output.contains("ferris-v> "));

    assert_eq!(cpu.bus.read32(RAM_BASE + 0x0002_0000).unwrap(), 0x5252_4546);
    assert_eq!(cpu.bus.read32(RAM_BASE + 0x0002_0004).unwrap(), 144);
    assert_ne!(cpu.bus.display.simplefb_read32(0), 0);
}

#[test]
fn phase_n_virtio9p_sandbox_open_flags_and_dos_guards() {
    use ferris_v::virtio_9p::Virtio9p;

    let tmp = std::env::temp_dir().join(format!("ferris_v_9p_sec_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    let share = tmp.join("share");
    fs::create_dir_all(&share).unwrap();
    fs::write(tmp.join("outside_secret.txt"), b"TOP_SECRET").unwrap();
    fs::write(share.join("inside.txt"), b"hello_9p").unwrap();

    let mut dev = Virtio9p::with_root(&share, "host").unwrap();
    let mut ram = vec![0u8; 256 * 1024];

    // Setup Virtqueue 0 at PA 0x8000_0000 / 0x8000_1000 / 0x8000_2000 (relative off in ram).
    let desc_off = 0x1000usize;
    let avail_off = 0x2000usize;
    let used_off = 0x3000usize;
    let req_off = 0x4000usize;
    let resp_off = 0x8000usize;
    dev.write32(0x030, 0, &mut ram);
    dev.write32(0x038, 16, &mut ram);
    dev.write32(0x080, (RAM_BASE as usize + desc_off) as u32, &mut ram);
    dev.write32(0x090, (RAM_BASE as usize + avail_off) as u32, &mut ram);
    dev.write32(0x0A0, (RAM_BASE as usize + used_off) as u32, &mut ram);
    dev.write32(0x044, 1, &mut ram);

    let mut avail_seq = 0u16;
    let mut send_9p = |mtype: u8, tag: u16, body: &[u8]| -> (u8, Vec<u8>) {
        let total = (7 + body.len()) as u32;
        ram[req_off..req_off + 4].copy_from_slice(&total.to_le_bytes());
        ram[req_off + 4] = mtype;
        ram[req_off + 5..req_off + 7].copy_from_slice(&tag.to_le_bytes());
        ram[req_off + 7..req_off + 7 + body.len()].copy_from_slice(body);
        ram[resp_off..resp_off + 512].fill(0);

        // Desc 0 (RO req), Desc 1 (RW resp)
        let d0 = desc_off;
        ram[d0..d0 + 8].copy_from_slice(&((RAM_BASE as usize + req_off) as u64).to_le_bytes());
        ram[d0 + 8..d0 + 12].copy_from_slice(&total.to_le_bytes());
        ram[d0 + 12..d0 + 14].copy_from_slice(&1u16.to_le_bytes()); // F_NEXT
        ram[d0 + 14..d0 + 16].copy_from_slice(&1u16.to_le_bytes());
        let d1 = desc_off + 16;
        ram[d1..d1 + 8].copy_from_slice(&((RAM_BASE as usize + resp_off) as u64).to_le_bytes());
        ram[d1 + 8..d1 + 12].copy_from_slice(&512u32.to_le_bytes());
        ram[d1 + 12..d1 + 14].copy_from_slice(&2u16.to_le_bytes()); // F_WRITE

        let slot = (avail_seq % 16) as usize;
        ram[avail_off + 4 + slot * 2..avail_off + 6 + slot * 2]
            .copy_from_slice(&0u16.to_le_bytes());
        avail_seq = avail_seq.wrapping_add(1);
        ram[avail_off + 2..avail_off + 4].copy_from_slice(&avail_seq.to_le_bytes());
        dev.write32(0x050, 0, &mut ram);

        let rlen = u32::from_le_bytes(ram[resp_off..resp_off + 4].try_into().unwrap()) as usize;
        (
            ram[resp_off + 4],
            ram[resp_off + 7..resp_off + rlen].to_vec(),
        )
    };

    let push_p9_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u16).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };

    // 1. Version + Attach root fid=1
    let mut b_ver = Vec::new();
    b_ver.extend_from_slice(&65536u32.to_le_bytes());
    push_p9_str(&mut b_ver, "9P2000.L");
    assert_eq!(send_9p(100, 1, &b_ver).0, 101);

    let mut b_att = Vec::new();
    b_att.extend_from_slice(&1u32.to_le_bytes());
    b_att.extend_from_slice(&u32::MAX.to_le_bytes());
    push_p9_str(&mut b_att, "root");
    push_p9_str(&mut b_att, "");
    assert_eq!(send_9p(104, 2, &b_att).0, 105);

    // 2. Reject escaping symlink targets (`../outside_secret.txt` and `/etc/passwd`)
    for symtgt in ["../outside_secret.txt", "/etc/passwd"] {
        let mut b_sym = Vec::new();
        b_sym.extend_from_slice(&1u32.to_le_bytes());
        push_p9_str(&mut b_sym, "escape_lnk");
        push_p9_str(&mut b_sym, symtgt);
        b_sym.extend_from_slice(&0u32.to_le_bytes());
        let (rtype, err) = send_9p(16, 3, &b_sym);
        assert_eq!(
            rtype, 7,
            "escaping symlink target {symtgt} must return Rlerror"
        );
        assert_eq!(u32::from_le_bytes(err[..4].try_into().unwrap()), 13); // EACCES
    }

    // 3. Walk to `inside.txt` as fid=2; enforce open-mode checks (`TREAD` requires lopen & non-WRONLY).
    let mut b_walk = Vec::new();
    b_walk.extend_from_slice(&1u32.to_le_bytes());
    b_walk.extend_from_slice(&2u32.to_le_bytes());
    b_walk.extend_from_slice(&1u16.to_le_bytes());
    push_p9_str(&mut b_walk, "inside.txt");
    assert_eq!(send_9p(110, 4, &b_walk).0, 111);

    let mut b_read = Vec::new();
    b_read.extend_from_slice(&2u32.to_le_bytes());
    b_read.extend_from_slice(&0u64.to_le_bytes());
    b_read.extend_from_slice(&16u32.to_le_bytes());
    assert_eq!(send_9p(116, 5, &b_read).0, 7); // unopened fid -> EBADF

    let mut b_open_wo = Vec::new();
    b_open_wo.extend_from_slice(&2u32.to_le_bytes());
    b_open_wo.extend_from_slice(&1u32.to_le_bytes()); // O_WRONLY
    assert_eq!(send_9p(12, 6, &b_open_wo).0, 13);
    assert_eq!(send_9p(116, 7, &b_read).0, 7); // O_WRONLY rejects TREAD

    let mut b_open_ro = Vec::new();
    b_open_ro.extend_from_slice(&2u32.to_le_bytes());
    b_open_ro.extend_from_slice(&0u32.to_le_bytes()); // O_RDONLY
    assert_eq!(send_9p(12, 8, &b_open_ro).0, 13);
    let (rt, rd) = send_9p(116, 9, &b_read);
    assert_eq!(rt, 117);
    assert_eq!(&rd[4..], b"hello_9p");

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn phase_n_elf_gpu_and_gdb_dos_guards() {
    use ferris_v::elf;
    use ferris_v::gpu::{DisplayState, VirtioGpu};

    // 1. Crafted ELF64 with huge p_memsz & sym_size must fail cleanly without OOM or hang.
    let mut elf64 = vec![0u8; 64 + 56 + 64 * 2];
    elf64[0..4].copy_from_slice(&[0x7F, b'E', b'L', b'F']);
    elf64[4] = 2; // ELFCLASS64
    elf64[5] = 1; // ELFDATA2LSB
    elf64[18..20].copy_from_slice(&0x00F3u16.to_le_bytes()); // EM_RISCV
    elf64[32..40].copy_from_slice(&64u64.to_le_bytes()); // phoff
    elf64[40..48].copy_from_slice(&(64u64 + 56).to_le_bytes()); // shoff
    elf64[54..56].copy_from_slice(&56u16.to_le_bytes()); // phentsize
    elf64[56..58].copy_from_slice(&1u16.to_le_bytes()); // phnum
    elf64[58..60].copy_from_slice(&64u16.to_le_bytes()); // shentsize
    elf64[60..62].copy_from_slice(&2u16.to_le_bytes()); // shnum
                                                        // PT_LOAD with huge p_memsz
    let ph = 64;
    elf64[ph..ph + 4].copy_from_slice(&1u32.to_le_bytes());
    elf64[ph + 24..ph + 32].copy_from_slice(&(RAM_BASE as u64).to_le_bytes());
    elf64[ph + 40..ph + 48].copy_from_slice(&0xFFFF_FFFF_FFFFu64.to_le_bytes());
    // SYMTAB section with sym_size = u64::MAX
    let sh = 64 + 56;
    elf64[sh + 4..sh + 8].copy_from_slice(&2u32.to_le_bytes()); // SHT_SYMTAB
    elf64[sh + 24..sh + 32].copy_from_slice(&0u64.to_le_bytes());
    elf64[sh + 32..sh + 40].copy_from_slice(&u64::MAX.to_le_bytes());
    elf64[sh + 40..sh + 44].copy_from_slice(&1u32.to_le_bytes());
    elf64[sh + 56..sh + 64].copy_from_slice(&24u64.to_le_bytes());
    let sh_str = sh + 64;
    elf64[sh_str + 24..sh_str + 32].copy_from_slice(&0u64.to_le_bytes());
    elf64[sh_str + 32..sh_str + 40].copy_from_slice(&16u64.to_le_bytes());

    let mut bus = Bus::with_ram_size(128 * 1024, Uart8250::new_headless(None, None));
    assert!(elf::load_elf64(&mut bus, &elf64).is_err());
    let _ = elf::extract_symbols64(&elf64);

    // 2. VirtIO-GPU huge TRANSFER_TO_HOST_2D offset & ATTACH_BACKING nr_entries must not panic/hang.
    let mut gpu = VirtioGpu::attached();
    let mut disp = DisplayState::default();
    let mut ram = vec![0u8; 128 * 1024];
    let d_off = 0x1000usize;
    let a_off = 0x2000usize;
    let u_off = 0x3000usize;
    let req_off = 0x4000usize;
    let resp_off = 0x5000usize;
    gpu.write32(0x030, 0, &mut ram, &mut disp);
    gpu.write32(0x038, 16, &mut ram, &mut disp);
    gpu.write32(
        0x080,
        (RAM_BASE as usize + d_off) as u32,
        &mut ram,
        &mut disp,
    );
    gpu.write32(
        0x090,
        (RAM_BASE as usize + a_off) as u32,
        &mut ram,
        &mut disp,
    );
    gpu.write32(
        0x0A0,
        (RAM_BASE as usize + u_off) as u32,
        &mut ram,
        &mut disp,
    );
    gpu.write32(0x044, 1, &mut ram, &mut disp);
    // Transfer cmd with offset = u64::MAX - 8
    ram[req_off..req_off + 4].copy_from_slice(&0x0105u32.to_le_bytes());
    ram[req_off + 40..req_off + 48].copy_from_slice(&(u64::MAX - 8).to_le_bytes());
    ram[req_off + 48..req_off + 52].copy_from_slice(&1u32.to_le_bytes());
    ram[d_off..d_off + 8].copy_from_slice(&((RAM_BASE as usize + req_off) as u64).to_le_bytes());
    ram[d_off + 8..d_off + 12].copy_from_slice(&56u32.to_le_bytes());
    ram[d_off + 12..d_off + 14].copy_from_slice(&1u16.to_le_bytes());
    ram[d_off + 14..d_off + 16].copy_from_slice(&1u16.to_le_bytes());
    ram[d_off + 16..d_off + 24]
        .copy_from_slice(&((RAM_BASE as usize + resp_off) as u64).to_le_bytes());
    ram[d_off + 24..d_off + 28].copy_from_slice(&64u32.to_le_bytes());
    ram[d_off + 28..d_off + 30].copy_from_slice(&2u16.to_le_bytes());
    ram[a_off + 2..a_off + 4].copy_from_slice(&1u16.to_le_bytes());
    gpu.write32(0x050, 0, &mut ram, &mut disp);

    // 3. GDB oversized `m` length returns E01 cleanly instead of OOM.
    let (mut cpu, _) = make_cpu(&[0x0000_006F]);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = thread::spawn(move || {
        let (s, _) = listener.accept().unwrap();
        gdb::serve_stream(&mut cpu, s).unwrap();
    });
    let mut cli = TcpStream::connect(addr).unwrap();
    let pkt = |body: &str| -> String {
        let c: u8 = body.bytes().fold(0, |a, b| a.wrapping_add(b));
        format!("${body}#{c:02x}")
    };
    cli.write_all(pkt("m80000000,ffffffff").as_bytes()).unwrap();
    cli.flush().unwrap();
    let mut acc = Vec::new();
    let mut buf = [0u8; 64];
    while !String::from_utf8_lossy(&acc).contains("E01") {
        let n = cli.read(&mut buf).unwrap();
        assert!(n > 0, "unexpected EOF waiting for GDB E01");
        acc.extend_from_slice(&buf[..n]);
    }
    let s = String::from_utf8_lossy(&acc);
    assert!(s.contains("E01"), "unexpected gdb reply: {s}");
    cli.write_all(pkt("k").as_bytes()).unwrap();
    let _ = srv.join();
}

#[test]
fn phase_n_uart_fifo_and_replay_tape_preserve_events() {
    use ferris_v::replay::{NonDetEvent, ReplayMode, ReplayTape, TimeTravelEngine};

    // 1. Multi-byte push_rx_byte must queue in FIFO without dropping intermediate bytes.
    let mut uart = Uart8250::new_headless(None, None);
    for &b in b"abc" {
        uart.push_rx_byte(b);
    }
    assert!(uart.has_rx_buffered());
    assert_eq!(uart.read8_no_poll(0x00), b'a');
    assert_eq!(uart.read8_no_poll(0x00), b'b');
    assert_eq!(uart.read8_no_poll(0x00), b'c');
    assert!(!uart.has_rx_buffered());
    assert_eq!(uart.read8_no_poll(0x00), 0);

    // 2. TimeTravelEngine initialized on ReplayMode::Replay keeps ReplayMode::Replay active.
    let prog = [
        enc_i(1, 10, 0, 10, 0x13),
        enc_i(1, 10, 0, 10, 0x13),
        0x0000_006F,
    ];
    let (cpu, _) = make_cpu(&prog);
    let harts = vec![cpu.hart];
    let mut bus = cpu.bus;
    bus.recorder = ReplayTape::replay(vec![NonDetEvent::UartRx { seq: 0, byte: b'Z' }]);
    let mut tt = TimeTravelEngine::new(&harts, &mut bus, 8, 8);
    assert_eq!(bus.recorder.mode, ReplayMode::Replay);
    tt.sync_mode_for_forward(&harts, &mut bus);
    assert_eq!(bus.recorder.mode, ReplayMode::Replay);
    assert_eq!(bus.recorder.on_uart_poll(|| None), Some(b'Z'));
}

#[test]
fn phase_n_aarch64_jit_sv32_straddle_and_align_guards() {
    use ferris_v::block::DecodedBlock;
    use ferris_v::cpu::DecodedOp;
    use ferris_v::jit_aarch64::compile_block_aarch64;

    let mut blk = DecodedBlock::empty();
    blk.len = 2;
    blk.insts[0].op = DecodedOp::Load {
        f3: 2,
        rd: 10,
        rs1: 2,
        offset: 0,
    };
    blk.insts[1].op = DecodedOp::Jal { rd: 1, offset: 8 };
    let (code, _) = compile_block_aarch64(&blk).expect("A64 block compiled");
    // Cross-page fetch refill must save/restore X2 (stp x0, x2, [sp, #-16]! / ldp x3, x2, [sp], #16).
    let has_stp_x0_x2 = code
        .chunks(4)
        .any(|c| c.len() == 4 && u32::from_le_bytes([c[0], c[1], c[2], c[3]]) == 0xA9BF_0BE0);
    let has_ldp_x3_x2 = code
        .chunks(4)
        .any(|c| c.len() == 4 && u32::from_le_bytes([c[0], c[1], c[2], c[3]]) == 0xA8C1_0BE3);
    assert!(has_stp_x0_x2 && has_ldp_x3_x2);
}

#[test]
fn phase_o_mmu_pmp_csr_and_fpu_correctness() {
    use ferris_v::cpu64::Hart64;
    use ferris_v::csr::{addr as csr_addr, CsrFile, MIP_STIP};
    use ferris_v::csr64::{Csr64File, MENVCFG_STCE};
    use ferris_v::fpu::{self, FFLAGS_NX, FFLAGS_UF};
    use ferris_v::mmu::{AccessType, Mmu};
    use ferris_v::mmu64::Mmu64;
    use ferris_v::pmp::Pmp;
    use ferris_v::trap::{Trap, Trap64};

    // 1. RV32 CSR SD bit on MSTATUS/SSTATUS when FS=Dirty.
    let mut csr = CsrFile::new();
    csr.write(csr_addr::FFLAGS, 1).unwrap();
    assert_ne!(csr.read(csr_addr::MSTATUS, 0, 0).unwrap() & (1 << 31), 0);
    assert_ne!(csr.read(csr_addr::SSTATUS, 0, 0).unwrap() & (1 << 31), 0);

    // 2. RV64 CSR medeleg[11]==0, sip write mask (SSIP only), and menvcfg.STCE==0 MIP_STIP preservation.
    let mut c64 = Csr64File::new();
    c64.write(csr_addr::MEDELEG, u64::MAX).unwrap();
    assert_eq!(c64.read(csr_addr::MEDELEG).unwrap() & (1 << 11), 0);
    c64.write(csr_addr::MIDELEG, (1 << 1) | (1 << 5) | (1 << 9))
        .unwrap();
    c64.write(csr_addr::MENVCFG, 0).unwrap();
    c64.write(csr_addr::SIP, (1 << 1) | (1 << 5) | (1 << 9))
        .unwrap();
    assert_eq!(c64.read(csr_addr::SIP).unwrap(), 1 << 1);
    c64.write(csr_addr::MIP, MIP_STIP as u64).unwrap();
    let mut h64 = Hart64::new(0);
    let mut bus64 = Bus::with_ram_size(128 * 1024, Uart8250::new_headless(None, None));
    h64.csr.write(csr_addr::MENVCFG, 0).unwrap();
    h64.csr.write(csr_addr::MIP, MIP_STIP as u64).unwrap();
    h64.step_with(&mut bus64, false); // calls refresh_hw_mip without wiping MIP_STIP when STCE==0
    assert_ne!(h64.csr.read(csr_addr::MIP).unwrap() & (MIP_STIP as u64), 0);
    h64.csr.write(csr_addr::MENVCFG, MENVCFG_STCE).unwrap();
    h64.step_with(&mut bus64, false);

    // 3. PMP RV64 NAPOT 0xFFFF_FFFF (~32 GiB ceiling) must NOT match address >= 32 GiB!
    let mut pmp = Pmp::new();
    pmp.write_addr64(0, u32::MAX as u64);
    pmp.write_addr64(1, (1u64 << 54) - 1);
    pmp.write_cfg64(0, (0x1F << 8) | 0x18); // entry 0: NAPOT no-RWX [0..32GiB), entry 1: NAPOT RWX all
    assert!(!pmp.check_u64(RAM_BASE as u64, 4, AccessType::Load, 0));
    assert!(pmp.check_u64(0x10_0000_0000u64, 4, AccessType::Load, 0));

    // 4. FPU: shift == 1 | 2 exact integers have NX == 0; exp == 0 subnormal has UF | NX; FMV.X.W sign-extends on RV64.
    let (i_sh1, f_sh1) = fpu::f32_to_i32(0, 0x4A80_0002); // 4194305.0 (2^22 + 1)
    assert_eq!((i_sh1, f_sh1), (4194305, 0));
    let (i_sh2, f_sh2) = fpu::f32_to_i32(0, 0x4A00_0004); // 2097153.0 (2^21 + 1)
    assert_eq!((i_sh2, f_sh2), (2097153, 0));
    let (_, uf_flags) = fpu::f32_mul(0, 0x0080_0001, 0x3F40_0000);
    assert_eq!(uf_flags & (FFLAGS_UF | FFLAGS_NX), FFLAGS_UF | FFLAGS_NX);

    // Hart64 FMV.X.W (-1.0f32 = 0xBF80_0000 -> 0xFFFF_FFFF_BF80_0000).
    let mut h64_fmv = Hart64::new(0);
    let mut b64_fmv = Bus::with_ram_size(64 * 1024, Uart8250::new_headless(None, None));
    h64_fmv.set_enable_f(true);
    h64_fmv.csr.mstatus |= 3 << 13;
    h64_fmv.fprs[1] = 0xFFFF_FFFF_BF80_0000;
    b64_fmv.write32(RAM_BASE, 0xE000_8553).unwrap(); // FMV.X.W x10, f1
    h64_fmv.pc = RAM_BASE as u64;
    h64_fmv.step_with(&mut b64_fmv, false);
    assert_eq!(h64_fmv.reg(10), 0xFFFF_FFFF_BF80_0000u64);

    // 5. MMU Sv32: (pte >> 30) != 0 rejects BEFORE writing A/D bits, and SFENCE.VMA invalidates superpage.
    let mut mmu = Mmu::new();
    let mut ram = vec![0u8; 64 * 1024];
    let root_ppn = RAM_BASE >> 12;
    let satp = (1u32 << 31) | root_ppn;
    // L1[1] -> leaf superpage pointing to RAM_BASE (4 MiB aligned), valid, A=0, bit 30 set!
    let bad_pte = (1u32 << 30) | ((RAM_BASE >> 12) << 10) | 0x07;
    ram[4..8].copy_from_slice(&bad_pte.to_le_bytes());
    let err = mmu.translate(0x0040_0000, AccessType::Load, 1, 0, satp, &mut ram);
    assert!(matches!(err, Err(Trap::LoadAccessFault(0x0040_0000))));
    let after_pte = u32::from_le_bytes(ram[4..8].try_into().unwrap());
    assert_eq!(
        after_pte & (1 << 6),
        0,
        "A bit must not be written before >32-bit PA check"
    );

    // Valid Sv32 superpage at L1[1] -> PPN_BASE RAM_BASE, A|D|R|W|V = 0xCF, then remap & sfence.vma on sibling VA.
    let good_pte = ((RAM_BASE >> 12) << 10) | 0xCF;
    ram[4..8].copy_from_slice(&good_pte.to_le_bytes());
    let pa0 = mmu
        .translate(0x0040_0010, AccessType::Load, 1, 0, satp, &mut ram)
        .unwrap();
    assert_eq!(pa0, RAM_BASE + 0x10);
    let new_pte = (((RAM_BASE + 0x40_0000) >> 12) << 10) | 0xCF;
    ram[4..8].copy_from_slice(&new_pte.to_le_bytes());
    mmu.flush_sfence(Some(0x0040_2000), None);
    let pa1 = mmu
        .translate(0x0040_0010, AccessType::Load, 1, 0, satp, &mut ram)
        .unwrap();
    assert_eq!(pa1, RAM_BASE + 0x40_0010);

    // 6. Mmu64 2 MiB superpage SFENCE.VMA invalidation across sibling 4 KiB pages.
    let mut mmu64 = Mmu64::new();
    let mut ram64 = vec![0u8; 256 * 1024];
    let root64_pa = RAM_BASE as u64;
    let l2_pa = root64_pa + 0x1000;
    let satp64 = (8u64 << 60) | (root64_pa >> 12);
    let pte_ptr = ((l2_pa >> 12) << 10) | 0x01; // non-leaf valid
    ram64[0..8].copy_from_slice(&pte_ptr.to_le_bytes());
    let sp_pte1 = (((RAM_BASE as u64) >> 12) << 10) | 0xCF;
    ram64[0x1000..0x1008].copy_from_slice(&sp_pte1.to_le_bytes());
    let g0 = mmu64
        .translate_checked_fast(
            0x0000_1020,
            AccessType::Load,
            1,
            0,
            satp64,
            &mut ram64,
            None,
        )
        .unwrap()
        .0;
    assert_eq!(g0, (RAM_BASE as u64) + 0x1020);
    let sp_pte2 = ((((RAM_BASE as u64) + 0x20_0000) >> 12) << 10) | 0xCF;
    ram64[0x1000..0x1008].copy_from_slice(&sp_pte2.to_le_bytes());
    mmu64.flush_sfence(Some(0x0000_5000), None);
    let g1 = mmu64
        .translate_checked_fast(
            0x0000_1020,
            AccessType::Load,
            1,
            0,
            satp64,
            &mut ram64,
            None,
        )
        .unwrap()
        .0;
    assert_eq!(g1, (RAM_BASE as u64) + 0x20_1020);
    assert!(!matches!(
        mmu64.translate_checked_fast(
            0xFFFF_FFFF_8000_0000,
            AccessType::Load,
            1,
            0,
            satp64,
            &mut ram64,
            None
        ),
        Err(Trap64::InstructionPageFault(_))
    ));
}

#[test]
fn phase_o_bus_plic_rtc_slirp_and_virtio_net() {
    use ferris_v::rtc::GoldfishRtc;
    use ferris_v::slirp::{self, NetMode, GATEWAY_IP, GATEWAY_MAC, GUEST_IP, GUEST_MAC};
    use ferris_v::virtio_net::VirtioNet;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::thread;

    // 1. Subword PLIC reads must not claim interrupts; completion respects enable mask.
    let mut bus = Bus::with_ram_size(256 * 1024, Uart8250::new_headless(None, None));
    bus.write32(PLIC_BASE + 10 * 4, 2).unwrap();
    bus.write32(PLIC_BASE + 0x2000, 1 << 10).unwrap();
    bus.write32(PLIC_BASE + 0x20_0000, 0).unwrap();
    bus.plic.set_source(10, true);
    assert_eq!(bus.read8(PLIC_BASE + 10 * 4).unwrap(), 2);
    let peek_b0 = bus.read8(PLIC_BASE + 0x20_0004).unwrap();
    assert_eq!(peek_b0, 0);
    assert_eq!(
        bus.plic.snapshot_raw().2,
        0,
        "read8 must not claim PLIC IRQ"
    );
    let claim = bus.read32(PLIC_BASE + 0x20_0004).unwrap();
    assert_eq!(claim, 10);
    assert_ne!(bus.plic.snapshot_raw().2 & (1 << 10), 0);
    bus.write32(PLIC_BASE + 0x2000, 0).unwrap(); // disable source 10
    bus.write32(PLIC_BASE + 0x20_0004, 10).unwrap(); // attempt complete while disabled
    assert_ne!(bus.plic.snapshot_raw().2 & (1 << 10), 0);
    bus.write32(PLIC_BASE + 0x2000, 1 << 10).unwrap(); // re-enable source 10
    bus.write32(PLIC_BASE + 0x20_0004, 10).unwrap(); // complete now succeeds
    assert_eq!(bus.plic.snapshot_raw().2 & (1 << 10), 0);

    // 2. GoldfishRtc subword write8_at on TIME_HIGH must use pending_high, not latched_high.
    let mut rtc = GoldfishRtc::new();
    let _ = rtc.read32_at(0x00, 0x0000_0005_0000_0000); // sets latched_high = 5, pending_high = 0
    rtc.write8_at(0x04, 0x12, 0);
    rtc.write32_at(0x00, 0x3456_7890, 0);
    assert_eq!(rtc.read32_at(0x00, 0), 0x3456_7890);
    assert_eq!(rtc.read32_at(0x04, 0), 0x0000_0012);

    // 3. VirtioNet::deliver_rx_frame must requeue instead of dropping when RX buffer is undersized.
    let mut bus_net = Bus::with_ram_size(256 * 1024, Uart8250::new_headless(None, None));
    bus_net.virtio_net = VirtioNet::with_mode(NetMode::Loopback).unwrap();
    let rx_q = RAM_BASE + 0x1000;
    bus_net.write32(VIRTIO_NET_BASE + 0x030, 0).unwrap();
    bus_net.write32(VIRTIO_NET_BASE + 0x038, 8).unwrap();
    bus_net.write32(VIRTIO_NET_BASE + 0x080, rx_q).unwrap();
    bus_net
        .write32(VIRTIO_NET_BASE + 0x090, rx_q + 0x200)
        .unwrap();
    bus_net
        .write32(VIRTIO_NET_BASE + 0x0A0, rx_q + 0x400)
        .unwrap();
    bus_net.write32(VIRTIO_NET_BASE + 0x044, 1).unwrap();
    // Post undersized 8-byte descriptor for a 20-byte frame (+ 12-byte net hdr = 32 bytes needed)
    let buf0 = RAM_BASE + 0x3000;
    bus_net.write32(rx_q, buf0).unwrap();
    bus_net.write32(rx_q + 8, 8).unwrap();
    bus_net.write16(rx_q + 12, 2).unwrap();
    bus_net.write16(rx_q + 0x204, 0).unwrap();
    bus_net.write16(rx_q + 0x202, 1).unwrap();
    bus_net
        .virtio_net
        .backend
        .rx_queue
        .push_back(vec![0xAA; 20]);
    bus_net.write32(VIRTIO_NET_BASE + 0x050, 0).unwrap();
    assert_eq!(
        bus_net.read16(rx_q + 0x402).unwrap(),
        0,
        "undersized desc must not consume/drop frame"
    );
    assert_eq!(bus_net.virtio_net.backend.rx_queue.len(), 1);
    // Now point avail[0] at a 64-byte descriptor at slot 1 and kick again
    let buf1 = RAM_BASE + 0x3100;
    bus_net.write32(rx_q + 16, buf1).unwrap();
    bus_net.write32(rx_q + 24, 64).unwrap();
    bus_net.write16(rx_q + 28, 2).unwrap();
    bus_net.write16(rx_q + 0x204, 1).unwrap();
    bus_net.write32(VIRTIO_NET_BASE + 0x050, 0).unwrap();
    assert_eq!(bus_net.read16(rx_q + 0x402).unwrap(), 1);
    assert!(bus_net.virtio_net.backend.rx_queue.is_empty());

    // 4. SlirpBackend TCP half-close: guest sends FIN, server reads EOF then still replies before closing.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let srv_port = listener.local_addr().unwrap().port();
    let srv_handle = thread::spawn(move || {
        let (mut sock, _) = listener.accept().unwrap();
        let mut req = Vec::new();
        sock.read_to_end(&mut req).unwrap();
        assert_eq!(&req, b"ask");
        sock.write_all(b"half-close-reply").unwrap();
    });

    let mut slirp = slirp::SlirpBackend::new(NetMode::User {
        hostfwd: Vec::new(),
    })
    .unwrap();
    let build_tcp = |sport: u16, dport: u16, seq: u32, ack: u32, flags: u8, payload: &[u8]| {
        let mut frame = vec![0u8; 14 + 20 + 20 + payload.len()];
        frame[..6].copy_from_slice(&GATEWAY_MAC);
        frame[6..12].copy_from_slice(&GUEST_MAC);
        frame[12..14].copy_from_slice(&0x0800u16.to_be_bytes());
        frame[14] = 0x45;
        frame[16..18].copy_from_slice(&((40 + payload.len()) as u16).to_be_bytes());
        frame[23] = 6;
        frame[26..30].copy_from_slice(&GUEST_IP);
        frame[30..34].copy_from_slice(&GATEWAY_IP);
        frame[34..36].copy_from_slice(&sport.to_be_bytes());
        frame[36..38].copy_from_slice(&dport.to_be_bytes());
        frame[38..42].copy_from_slice(&seq.to_be_bytes());
        frame[42..46].copy_from_slice(&ack.to_be_bytes());
        frame[46] = 0x50;
        frame[47] = flags;
        frame[48..50].copy_from_slice(&65535u16.to_be_bytes());
        frame[54..].copy_from_slice(payload);
        frame
    };

    slirp.tx_frame(&build_tcp(45123, srv_port, 500, 0, 0x02, &[])); // SYN
    let mut host_isn = None;
    for _ in 0..100 {
        slirp.poll();
        if let Some(pkt) = slirp.next_rx() {
            if pkt.len() >= 54 && pkt[47] == 0x12 {
                host_isn = Some(u32::from_be_bytes(pkt[38..42].try_into().unwrap()));
                break;
            }
        }
        thread::sleep(std::time::Duration::from_millis(2));
    }
    let h_seq = host_isn.expect("SYN-ACK").wrapping_add(1);
    slirp.tx_frame(&build_tcp(45123, srv_port, 501, h_seq, 0x18, b"ask"));
    slirp.tx_frame(&build_tcp(45123, srv_port, 504, h_seq, 0x11, &[])); // FIN+ACK (half-close)
    let mut got_data = Vec::new();
    let mut got_fin = false;
    for _ in 0..150 {
        slirp.poll();
        while let Some(pkt) = slirp.next_rx() {
            if pkt.len() > 54 && (pkt[47] & 0x08) != 0 {
                got_data.extend_from_slice(&pkt[54..]);
            }
            if pkt.len() >= 54 && (pkt[47] & 0x01) != 0 {
                got_fin = true;
            }
        }
        if !got_data.is_empty() && got_fin {
            break;
        }
        thread::sleep(std::time::Duration::from_millis(5));
    }
    assert_eq!(&got_data, b"half-close-reply");
    assert!(got_fin);
    srv_handle.join().unwrap();
}

#[test]
fn phase_p_pmp64_cache_4way_tlb_jit_refill_and_cow_arc() {
    use ferris_v::cow_snap::CowSnapshot64;
    use ferris_v::cpu64::{Hart64, Machine64};
    use ferris_v::csr::addr as csr_addr;
    use ferris_v::mmu::{AccessType, Mmu};
    use ferris_v::mmu64::Mmu64;

    // 1. Hart64 executes block/JIT batches with PMP active and skips CowSnapshot64 cache wipe when ISA is unchanged.
    let mut m = Machine64::new(
        Bus::with_ram_size(256 * 1024, Uart8250::new_headless(None, None)),
        1,
    );
    // addi a0, a0, -1 ; bnez a0, -4 ; ebreak
    m.bus.write32(RAM_BASE, 0xFFF5_0513).unwrap();
    m.bus.write32(RAM_BASE + 4, 0xFE05_1EE3).unwrap();
    m.bus.write32(RAM_BASE + 8, 0x0010_0073).unwrap();
    m.harts[0].pc = RAM_BASE as u64;
    m.harts[0].priv_mode = 1; // S-mode so PMP checks apply actively
    m.harts[0].set_reg(10, 5);
    m.harts[0]
        .csr
        .write(csr_addr::PMPADDR0, (1u64 << 54) - 1)
        .unwrap();
    m.harts[0].csr.write(csr_addr::PMPCFG0, 0x1F).unwrap(); // NAPOT RWX all

    let ran = m.harts[0].step_block_batch(&mut m.bus, 64, false);
    assert!(
        ran > 2,
        "Hart64 step_block_batch should run with active PMP"
    );
    assert_eq!(m.harts[0].reg(10), 0);
    assert!(m.harts[0].block_cache_has_pa(RAM_BASE as u64));

    // Partial-page PMP fetch denial at RAM_BASE must fall back and trap instead of running block batch.
    m.harts[0].pc = RAM_BASE as u64;
    m.harts[0].set_reg(10, 2);
    m.harts[0]
        .csr
        .write(csr_addr::PMPADDR0, ((RAM_BASE as u64) + 0x800) >> 2)
        .unwrap();
    m.harts[0]
        .csr
        .write(csr_addr::PMPADDR0 + 1, (1u64 << 54) - 1)
        .unwrap();
    m.harts[0]
        .csr
        .write(csr_addr::PMPCFG0, (0x1F << 8) | 0x0B)
        .unwrap(); // entry 0 TOR RW no-X
    assert_eq!(m.harts[0].step_block_batch(&mut m.bus, 64, false), 0);
    m.harts[0].step_with(&mut m.bus, false);
    assert_eq!(m.harts[0].csr.mcause, 1); // InstructionAccessFault

    // 2. CowSnapshot64 restore preserves block_cache when ISA flags didn't change, and shared Arc<[u8]> clones restore dirty RAM.
    m.harts[0].priv_mode = 3;
    m.harts[0].pc = RAM_BASE as u64;
    let snap64 = CowSnapshot64::capture_machine(&mut m);
    let mut worker_bus = Bus::with_ram_size(256 * 1024, Uart8250::new_headless(None, None));
    worker_bus.ram.copy_from_slice(&m.bus.ram);
    let worker_harts = vec![Hart64::new(0)];
    let worker_snap64 = snap64.capture_with_shared_base(&worker_harts, &mut worker_bus);
    worker_bus
        .write64((RAM_BASE as u64) + 0x2000, 0xDEAD_BEEF_CAFE_BABE)
        .unwrap();
    let restored_pages = worker_snap64.restore_harts(&mut [Hart64::new(0)], &mut worker_bus);
    assert_eq!(restored_pages, 1);
    assert_eq!(worker_bus.read64((RAM_BASE as u64) + 0x2000).unwrap(), 0);

    m.bus.write64((RAM_BASE as u64) + 0x3000, 42).unwrap();
    snap64.restore_machine(&mut m);
    assert_eq!(m.bus.read64((RAM_BASE as u64) + 0x3000).unwrap(), 0);
    assert!(
        m.harts[0].block_cache_has_pa(RAM_BASE as u64),
        "CowSnapshot64::restore must not wipe block_cache when ISA flags are unchanged"
    );

    // 3. 4-way set-associative TLBs in Mmu and Mmu64 keep all 4 colliding set entries hot.
    let mut mmu = Mmu::new();
    let mut ram32 = vec![0u8; 64 * 1024];
    let satp32 = (1u32 << 31) | (RAM_BASE >> 12);
    // L1[0] -> L0 at RAM_BASE + 0x1000
    let l0_pa = RAM_BASE + 0x1000;
    let l1_pte = ((l0_pa >> 12) << 10) | 0x01;
    ram32[0..4].copy_from_slice(&l1_pte.to_le_bytes());
    let vpns32 = [1u32, 257, 513, 769];
    for (i, &vpn) in vpns32.iter().enumerate() {
        let pte_off = 0x1000 + (vpn as usize) * 4;
        let target_pa = RAM_BASE + 0x4000 + ((i as u32) << 12);
        let pte = ((target_pa >> 12) << 10) | 0xCF;
        ram32[pte_off..pte_off + 4].copy_from_slice(&pte.to_le_bytes());
        assert_eq!(
            mmu.translate(vpn << 12, AccessType::Load, 1, 0, satp32, &mut ram32)
                .unwrap(),
            target_pa
        );
    }
    // Zero out all L0 PTEs in RAM; all 4 colliding set-1 entries must still hit in 4-way TLB!
    ram32[0x1000..0x2000].fill(0);
    for (i, &vpn) in vpns32.iter().enumerate() {
        assert_eq!(
            mmu.translate(vpn << 12, AccessType::Load, 1, 0, satp32, &mut ram32)
                .unwrap(),
            RAM_BASE + 0x4000 + ((i as u32) << 12)
        );
    }

    let mut mmu64 = Mmu64::new();
    let mut ram64 = vec![0u8; 256 * 1024];
    let satp64 = (8u64 << 60) | ((RAM_BASE as u64) >> 12);
    // L2[0] -> L1 at +0x1000; L1[0] -> L0_a at +0x2000; L1[1] -> L0_b at +0x3000
    let l2_ptr = (((RAM_BASE as u64 + 0x1000) >> 12) << 10) | 0x01;
    let l1_0_ptr = (((RAM_BASE as u64 + 0x2000) >> 12) << 10) | 0x01;
    let l1_1_ptr = (((RAM_BASE as u64 + 0x3000) >> 12) << 10) | 0x01;
    ram64[0..8].copy_from_slice(&l2_ptr.to_le_bytes());
    ram64[0x1000..0x1008].copy_from_slice(&l1_0_ptr.to_le_bytes());
    ram64[0x1008..0x1010].copy_from_slice(&l1_1_ptr.to_le_bytes());
    let vpns64 = [1u64, 257, 513, 769];
    for (i, &vpn) in vpns64.iter().enumerate() {
        let pte_off = if vpn < 512 {
            0x2000 + (vpn as usize) * 8
        } else {
            0x3000 + ((vpn - 512) as usize) * 8
        };
        let target_pa = (RAM_BASE as u64) + 0x8000 + ((i as u64) << 12);
        let pte = ((target_pa >> 12) << 10) | 0xCF;
        ram64[pte_off..pte_off + 8].copy_from_slice(&pte.to_le_bytes());
        assert_eq!(
            mmu64
                .translate_checked_fast(vpn << 12, AccessType::Load, 1, 0, satp64, &mut ram64, None)
                .unwrap()
                .0,
            target_pa
        );
    }
    ram64[0x2000..0x4000].fill(0);
    for (i, &vpn) in vpns64.iter().enumerate() {
        assert_eq!(
            mmu64
                .translate_checked_fast(vpn << 12, AccessType::Load, 1, 0, satp64, &mut ram64, None)
                .unwrap()
                .0,
            (RAM_BASE as u64) + 0x8000 + ((i as u64) << 12)
        );
    }
}

#[test]
fn phase_q_csr64_write_masked_and_wfi_sret_and_sc_misaligned() {
    use ferris_v::cpu64::Cpu64;

    // 1. CSRRS/CSRRC on MIP with write_mask=0 must NOT latch hw_seip into csr.mip.
    let bus = Bus::with_ram_size(512 * 1024, Uart8250::new_headless(None, None));
    let mut cpu = Cpu64::new(bus);
    cpu.csr.mip = 0;
    cpu.csr.hw_seip = true;
    cpu.csr.write_masked(0x344, 1 << 9, 0).unwrap();
    assert_eq!(cpu.csr.mip, 0, "write_masked with mask=0 latched MIP.SEIP");

    // 2. WFI in U-mode traps as illegal instruction even when mstatus.TW == 0.
    let pc = RAM_BASE as u64;
    cpu.pc = pc;
    cpu.priv_mode = 0; // U-mode
    cpu.csr.mstatus &= !(1u64 << 21); // TW = 0
    cpu.csr.mtvec = pc + 0x100;
    cpu.bus.write32(RAM_BASE, 0x1050_0073).unwrap(); // wfi
    cpu.hart.step_with(&mut cpu.bus, false);
    assert_eq!(cpu.csr.mcause, 2, "WFI in U-mode must trap illegal inst");

    // 3. SRET in M-mode does NOT trap even when mstatus.TSR == 1.
    cpu.priv_mode = 3; // M-mode
    cpu.csr.mstatus |= 1u64 << 22; // TSR = 1
    cpu.csr.sepc = pc + 0x200;
    cpu.pc = pc + 4;
    cpu.bus.write32(RAM_BASE + 4, 0x1020_0073).unwrap(); // sret
    cpu.hart.step_with(&mut cpu.bus, false);
    assert_eq!(
        cpu.pc,
        pc + 0x200,
        "SRET in M-mode should succeed with TSR=1"
    );

    // 4. Misaligned SC.D clears local + bus reservation.
    let bus2 = Bus::with_ram_size(512 * 1024, Uart8250::new_headless(None, None));
    let mut cpu2 = Cpu64::new(bus2);
    cpu2.priv_mode = 3;
    cpu2.pc = pc;
    cpu2.csr.mtvec = pc + 0x100;
    let res_pa = (RAM_BASE + 0x2000) as u64;
    cpu2.reservation = Some((res_pa, true));
    cpu2.bus.set_hart_reservation64(0, res_pa);
    cpu2.set_reg(6, res_pa + 1); // misaligned rs1
                                 // sc.d a0, x0, (t1) -> f5=0x03, rs2=0, rs1=6, f3=3, rd=10, op=0x2F
    let sc_d = (0x03u32 << 27) | (6 << 15) | (3 << 12) | (10 << 7) | 0x2F;
    cpu2.bus.write32(RAM_BASE, sc_d).unwrap();
    cpu2.hart.step_with(&mut cpu2.bus, false);
    assert_eq!(
        cpu2.csr.mcause, 6,
        "misaligned SC.D must raise StoreAddressMisaligned"
    );
    assert!(cpu2.reservation.is_none());
    assert!(cpu2.bus.smp_reservations64[0].is_none());
}

#[test]
fn phase_q_mmu_sv32_high_ppn_and_nonleaf_dau_faults() {
    use ferris_v::mmu::{AccessType, Mmu};
    use ferris_v::trap::Trap;

    let mut mmu = Mmu::new();
    let mut ram = vec![0u8; 64 * 1024];

    // 1. root_ppn with bits 33:32 set must raise access fault, not truncate.
    let bad_satp = (1u32 << 31) | (1u32 << 20);
    let res = mmu.translate(0x1000, AccessType::Load, 1, 0, bad_satp, &mut ram);
    assert!(matches!(res, Err(Trap::LoadAccessFault(0x1000))));

    // 2. Non-leaf PTE1 with D/A/U set must raise page fault.
    let satp_ok = (1u32 << 31) | (RAM_BASE >> 12);
    let bad_nonleaf = (((RAM_BASE + 0x1000) >> 12) << 10) | 0x01 | (1 << 4); // V | U
    ram[0..4].copy_from_slice(&bad_nonleaf.to_le_bytes());
    let res2 = mmu.translate(0x1000, AccessType::Load, 1, 0, satp_ok, &mut ram);
    assert!(matches!(res2, Err(Trap::LoadPageFault(0x1000))));

    // 3. Non-leaf PTE1 with l0_ppn bits 33:32 set must raise access fault.
    let bad_l0 = (1u32 << 30) | 0x01; // l0_ppn >> 20 != 0
    ram[0..4].copy_from_slice(&bad_l0.to_le_bytes());
    mmu.flush_all();
    let res3 = mmu.translate(0x1000, AccessType::Load, 1, 0, satp_ok, &mut ram);
    assert!(matches!(res3, Err(Trap::LoadAccessFault(0x1000))));
}

#[test]
fn phase_q_aarch64_fence_and_snapshot_invalid_smp() {
    use ferris_v::block::DecodedBlock;
    use ferris_v::bus::CachedInst;
    use ferris_v::cpu::DecodedOp;
    use ferris_v::cpu64::Machine64;
    use ferris_v::jit_aarch64::compile_block_aarch64;

    // AArch64 JIT accepts DecodedOp::Fence as a no-op inside a block.
    let mut blk = DecodedBlock::empty();
    blk.len = 2;
    blk.insts[0] = CachedInst {
        ir: 0x0FF0_000F,
        len: 4,
        op: DecodedOp::Fence,
    };
    blk.insts[1] = CachedInst {
        ir: 0,
        len: 4,
        op: DecodedOp::Addi {
            rd: 10,
            rs1: 10,
            imm: 1,
        },
    };
    let compiled = compile_block_aarch64(&blk);
    assert!(
        compiled.is_some(),
        "AArch64 JIT should accept DecodedOp::Fence"
    );

    // Snapshot loader rejects out-of-range smp_count instead of silently clamping.
    let bus = Bus::with_ram_size(128 * 1024, Uart8250::new_headless(None, None));
    let mut m64 = Machine64::new(bus, 1);
    let path = std::env::temp_dir().join("ferris_v_phase_q_bad_smp.snap");
    ferris_v::snapshot::save_machine64_snapshot(&m64, path.to_str().unwrap()).unwrap();
    let mut data = std::fs::read(&path).unwrap();
    // Magic(8) + machine(1) + strict_align(1) + smp_count(1) -> index 10
    data[10] = 0;
    std::fs::write(&path, &data).unwrap();
    let err = ferris_v::snapshot::load_machine64_snapshot(&mut m64, path.to_str().unwrap());
    let _ = std::fs::remove_file(&path);
    assert!(err.is_err(), "expected InvalidData on smp_count=0");
}

#[test]
fn phase_r_profiler_u64_no_aliasing_and_parallel_clint_accounting() {
    use ferris_v::cpu64::Machine64;
    use ferris_v::elf::ElfSymbol;
    use ferris_v::profile::{CallProfiler, ProfFlow};

    // 1. High-half RV64 kernel PC must NOT collide with low-half 32-bit PC or match 32-bit ELF symbol.
    let low_pc = 0x8000_0000u64;
    let high_pc = 0xFFFF_FFFF_8000_0000u64;
    let syms = [ElfSymbol {
        addr: 0x8000_0000,
        size: 0x100,
        name: "low_entry".to_string(),
    }];
    let mut prof = CallProfiler::new(1);
    prof.record(
        low_pc,
        ProfFlow::Call {
            callee: high_pc + 0x10,
        },
    );
    prof.record(high_pc + 0x10, ProfFlow::Step);
    prof.record(high_pc + 0x10, ProfFlow::Ret);

    let hotspots = prof.top_hotspots(&syms, 10);
    assert_eq!(
        hotspots.len(),
        2,
        "64-bit PCs must not alias in CallProfiler"
    );
    assert!(hotspots
        .iter()
        .any(|h| h.addr == high_pc + 0x10 && h.name == "0xffffffff80000010"));
    assert!(hotspots
        .iter()
        .any(|h| h.addr == low_pc && h.name == "low_entry"));

    let folded = prof.export_folded(&syms);
    assert!(
        folded.contains("low_entry;0xffffffff80000010"),
        "expected distinct 64-bit folded stack, got: {folded}"
    );

    // 2. Machine64::run_round_parallel must tick CLINT by max executed steps, not full quantum,
    //    when all harts are already halted or exit early.
    let bus = Bus::with_ram_size(128 * 1024, Uart8250::new_headless(None, None));
    let mut m = Machine64::new(bus, 2);
    for h in &mut m.harts {
        h.halted = true;
    }
    let mtime_before = m.bus.clint.mtime;
    m.run_round_parallel(1000);
    assert_eq!(
        m.bus.clint.mtime, mtime_before,
        "halted SMP harts must not advance CLINT mtime"
    );
}

#[test]
fn phase_s_elf64_symbol_resolution_and_system_map_u64() {
    use ferris_v::elf::{parse_symbol_map, resolve_symbol};
    use ferris_v::profile::{CallProfiler, ProfFlow};

    let map = "\
0000000080000000 T low_boot
ffffffff80001000 T kernel_entry
ffffffff80001040 t kernel_helper
ffffffff80002000 D kernel_data
";
    let syms = parse_symbol_map(map);
    assert_eq!(
        syms.len(),
        3,
        "expected 3 text symbols from 64-bit System.map"
    );
    assert_eq!(
        resolve_symbol(&syms, 0xFFFF_FFFF_8000_1010),
        Some(("kernel_entry", 0x10, 0xFFFF_FFFF_8000_1000))
    );
    assert_eq!(
        resolve_symbol(&syms, 0xFFFF_FFFF_8000_1044),
        Some(("kernel_helper", 0x4, 0xFFFF_FFFF_8000_1040))
    );
    assert_eq!(
        resolve_symbol(&syms, 0x8000_0008),
        Some(("low_boot", 0x8, 0x8000_0000))
    );

    // CallProfiler resolves full 64-bit RV64 kernel symbols in folded stacks!
    let mut prof = CallProfiler::new(1);
    prof.record(
        0xFFFF_FFFF_8000_1000,
        ProfFlow::Call {
            callee: 0xFFFF_FFFF_8000_1040,
        },
    );
    prof.record(0xFFFF_FFFF_8000_1044, ProfFlow::Ret);
    let folded = prof.export_folded(&syms);
    assert!(
        folded.contains("kernel_entry;kernel_helper"),
        "expected resolved 64-bit folded stack, got: {folded}"
    );
}
