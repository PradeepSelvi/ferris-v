use std::sync::mpsc;
use std::sync::{Arc, Mutex};

use rv32ima_rs::bus::{Bus, CLINT_BASE, RAM_BASE, SYSCON_BASE, SYSCON_POWEROFF, SYSCON_REBOOT, UART_BASE};
use rv32ima_rs::cpu::Cpu;
use rv32ima_rs::csr::addr as csr_addr;
use rv32ima_rs::decode;
use rv32ima_rs::elf;
use rv32ima_rs::uart::Uart8250;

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
        enc_i(123, 0, 0, 0, 0x13),               // ADDI x0, x0, 123 (must stay 0)
        enc_u(0x8000_0000, 1, 0x37),             // LUI x1, 0x80000000 (i32::MIN)
        enc_i(-1, 0, 0, 2, 0x13),                // ADDI x2, x0, -1
        enc_r(0x20, 2, 1, 0, 3, 0x33),           // SUB x3, x1, x2 => 0x8000_0001
        enc_r(0x00, 2, 1, 0, 4, 0x33),           // ADD x4, x1, x2 => 0x7FFF_FFFF (wrap)
        enc_i(33, 0, 0, 5, 0x13),                // ADDI x5, x0, 33 (shamt & 0x1F == 1)
        enc_r(0x20, 5, 1, 5, 6, 0x33),           // SRA x6, x1, x5 => 0xC000_0000
        enc_r(0x00, 5, 1, 5, 7, 0x33),           // SRL x7, x1, x5 => 0x4000_0000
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
        enc_u(0x8000_0000, 1, 0x37),             // 0x00: x1 = i32::MIN
        enc_i(1, 0, 0, 2, 0x13),                 // 0x04: x2 = 1
        enc_b(8, 2, 1, 0x4),                     // 0x08: BLT x1, x2 -> jump +8 (0x10)
        enc_i(99, 0, 0, 10, 0x13),               // 0x0C: skipped
        enc_b(8, 1, 2, 0x7),                     // 0x10: BGEU x2, x1 -> NOT taken (1 < 0x8000_0000)
        enc_i(42, 0, 0, 10, 0x13),               // 0x14: executed -> x10 = 42
        enc_j(8, 11),                            // 0x18: JAL x11, +8 (to 0x20), x11 = 0x8000_001C
        enc_i(77, 0, 0, 10, 0x13),               // 0x1C: skipped
        enc_i(1, 11, 0, 12, 0x13),               // 0x20: x12 = 0x8000_001D (odd bit 0)
        enc_i(4, 12, 0, 13, 0x67),               // 0x24: JALR x13, x12, 4 => (0x8000_0021 & !1)=0x8000_0020 (Wait: let's jump forward!)
    ];
    let (mut cpu, _) = make_cpu(&prog);
    cpu.run_steps(6);
    assert_eq!(cpu.reg(10), 42);
    assert_eq!(cpu.reg(11), RAM_BASE + 0x1C);

    // Test JALR clearing LSB & !1 without faulting when aligned to 4
    let prog2 = [
        enc_u(RAM_BASE, 1, 0x37),                // 0x00: x1 = 0x8000_0000
        enc_i(0x11, 1, 0, 1, 0x13),              // 0x04: x1 = 0x8000_0011
        enc_i(0, 1, 0, 2, 0x67),                 // 0x08: JALR x2, x1, 0 => target 0x8000_0010, x2 = 0x8000_000C
        enc_i(0, 0, 0, 0, 0x13),                 // 0x0C: NOP
        enc_i(55, 0, 0, 3, 0x13),                // 0x10: x3 = 55
    ];
    let (mut cpu2, _) = make_cpu(&prog2);
    cpu2.run_steps(4);
    assert_eq!(cpu2.reg(2), RAM_BASE + 0x0C);
    assert_eq!(cpu2.reg(3), 55);
}

#[test]
fn rv32i_misaligned_taken_jump_traps_without_clobbering_rd() {
    let prog = [
        enc_u(RAM_BASE, 1, 0x37),                // 0x00: x1 = RAM_BASE
        enc_i(0x20, 1, 0, 1, 0x13),              // 0x04: x1 = trap_handler (RAM_BASE + 0x20)
        enc_csr(csr_addr::MTVEC, 1, 1, 0),       // 0x08: CSRRW x0, mtvec, x1
        enc_i(0x77, 0, 0, 5, 0x13),              // 0x0C: x5 = 0x77
        enc_j(2, 5),                             // 0x10: JAL x5, +2 (misaligned!)
        0, 0, 0,
        // 0x20: trap handler
        enc_csr(csr_addr::MCAUSE, 0, 2, 6),      // 0x20: CSRRS x6, mcause, x0
        enc_csr(csr_addr::MTVAL, 0, 2, 7),       // 0x24: CSRRS x7, mtval, x0
    ];
    let (mut cpu, _) = make_cpu(&prog);
    cpu.run_steps(7);

    assert_eq!(cpu.reg(5), 0x77); // rd was NOT overwritten by failed JAL
    assert_eq!(cpu.reg(6), 0);    // mcause = 0 (InstructionAddressMisaligned)
    assert_eq!(cpu.reg(7), RAM_BASE + 0x12); // mtval = bad target PC
}

#[test]
fn rv32m_mul_div_rem_edge_cases() {
    let prog = [
        enc_u(0x8000_0000, 1, 0x37),             // x1 = i32::MIN (0x8000_0000)
        enc_i(-1, 0, 0, 2, 0x13),                // x2 = -1 (0xFFFF_FFFF)
        enc_i(0, 0, 0, 3, 0x13),                 // x3 = 0
        enc_i(7, 0, 0, 4, 0x13),                 // x4 = 7
        enc_r(0x01, 2, 1, 4, 10, 0x33),          // DIV x10, i32::MIN, -1 => 0x8000_0000
        enc_r(0x01, 2, 1, 6, 11, 0x33),          // REM x11, i32::MIN, -1 => 0
        enc_r(0x01, 3, 4, 4, 12, 0x33),          // DIV x12, 7, 0 => -1 (0xFFFF_FFFF)
        enc_r(0x01, 3, 4, 5, 13, 0x33),          // DIVU x13, 7, 0 => 0xFFFF_FFFF
        enc_r(0x01, 3, 4, 6, 14, 0x33),          // REM x14, 7, 0 => 7
        enc_r(0x01, 3, 4, 7, 15, 0x33),          // REMU x15, 7, 0 => 7
        enc_r(0x01, 2, 1, 1, 16, 0x33),          // MULH x16, -2^31, -1 => 0
        enc_r(0x01, 2, 1, 2, 17, 0x33),          // MULHSU x17, -2^31, 0xFFFF_FFFF => 0x8000_0000_8000_0000 >> 32 = 0x8000_0000
        enc_r(0x01, 2, 2, 3, 18, 0x33),          // MULHU x18, 0xFFFF_FFFF, 0xFFFF_FFFF => 0xFFFF_FFFE
        enc_r(0x01, 4, 2, 0, 19, 0x33),          // MUL x19, -1, 7 => -7 (0xFFFF_FFF9)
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
        enc_u(data_addr, 1, 0x37),               // x1 = data_addr (0x8000_0100)
        enc_i(10, 0, 0, 2, 0x13),                // x2 = 10
        enc_s(0, 2, 1, 2, 0x23),                 // SW x2, 0(x1)
        enc_amo(0x02, 0, 1, 3),                  // LR.W x3, (x1) => x3 = 10
        enc_i(20, 0, 0, 4, 0x13),                // x4 = 20
        enc_amo(0x03, 4, 1, 5),                  // SC.W x5, x4, (x1) => x5 = 0 (success), mem = 20
        enc_amo(0x03, 2, 1, 6),                  // SC.W x6, x2, (x1) => x6 = 1 (fail, reservation cleared)
        enc_amo(0x00, 3, 1, 7),                  // AMOADD.W x7, x3, (x1) => x7 = 20, mem = 30
        enc_i(-5, 0, 0, 8, 0x13),                // x8 = -5
        enc_amo(0x10, 8, 1, 9),                  // AMOMIN.W x9, x8, (x1) => x9 = 30, mem = -5
        enc_amo(0x1C, 3, 1, 10),                 // AMOMAXU.W x10, x3, (x1) => x10 = -5, mem = -5 (since (-5 as u32) > 10)
        enc_i(0, 1, 2, 11, 0x03),                // LW x11, 0(x1)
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
        enc_s(0, 4, 3, 2, 0x23),                 // SW mtimecmp_lo = 10
        enc_s(4, 0, 3, 2, 0x23),                 // SW mtimecmp_hi = 0
        // 0x20: enable MTIE (bit 7 = 0x80) in mie & MIE (bit 3 = 0x08) in mstatus
        enc_i(0x80, 0, 0, 4, 0x13),
        enc_csr(csr_addr::MIE, 4, 1, 0),
        enc_i(0x08, 0, 0, 4, 0x13),
        enc_csr(csr_addr::MSTATUS, 4, 1, 0),
        // 0x30: WFI (halt until timer interrupt fires)
        0x1050_0073,
        // 0x34: after MRET, read mtime via TIME CSR (0xC01) into x12 and poweroff
        enc_csr(csr_addr::TIME, 0, 2, 12),       // 0x34
        enc_u(SYSCON_BASE, 13, 0x37),            // 0x38
        enc_u(0x5000, 14, 0x37),                 // 0x3C
        enc_i(0x555, 14, 0, 14, 0x13),           // 0x40: x14 = 0x5555
        enc_s(0, 14, 13, 2, 0x23),               // 0x44: SW 0x5555 -> SYSCON_BASE
        0, 0, 0, 0, 0,                           // 0x48..0x58 padding
        // 0x5C = base(0x40) + 7 * 4 = vector slot for MachineTimerInterrupt (cause 7)
        enc_csr(csr_addr::MCAUSE, 0, 2, 10),     // 0x5C: x10 = mcause (0x8000_0007)
        // Clear timer interrupt by writing mtimecmp_hi = -1
        enc_i(-1, 0, 0, 4, 0x13),
        enc_s(4, 4, 3, 2, 0x23),
        0x3020_0073,                             // MRET back to 0x34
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

    // LSR before RX
    assert_eq!(bus.read8(UART_BASE + 0x05).unwrap(), 0x60);
    tx.send(b'Z').unwrap();
    assert_eq!(bus.read8(UART_BASE + 0x05).unwrap(), 0x61);
    assert_eq!(bus.read8(UART_BASE).unwrap(), b'Z');
    assert_eq!(bus.read8(UART_BASE + 0x05).unwrap(), 0x60);

    // SYSCON reboot & poweroff
    bus.write32(SYSCON_BASE, SYSCON_REBOOT).unwrap();
    assert_eq!(
        bus.syscon_action,
        Some(rv32ima_rs::bus::SysconAction::Reboot)
    );
    bus.write32(SYSCON_BASE, SYSCON_POWEROFF).unwrap();
    assert_eq!(
        bus.syscon_action,
        Some(rv32ima_rs::bus::SysconAction::PowerOff)
    );
}

#[test]
fn elf32_loader_and_tohost_termination() {
    // Construct a minimal valid ELF32 RISC-V binary in memory with 1 PT_LOAD segment,
    // a .symtab/.strtab containing `tohost` at 0x8000_0100, and code writing `1` to `tohost`.
    let code: [u32; 3] = [
        enc_u(RAM_BASE, 1, 0x37),        // LUI x1, 0x80000000
        enc_i(1, 0, 0, 2, 0x13),         // ADDI x2, x0, 1
        enc_s(0x100, 2, 1, 2, 0x23),     // SW x2, 0x100(x1) -> tohost = 1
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
    symtab.extend_from_slice(&[0u8; 4]);           // info, other, shndx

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

    let uart = Uart8250::new_headless(None, None);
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
