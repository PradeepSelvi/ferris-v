//! Human-readable RV32IMA + Zicsr + Privileged instruction disassembler.

use crate::decode;

const ABI_REGS: [&str; 32] = [
    "zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1", "a0", "a1", "a2", "a3", "a4",
    "a5", "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "t3", "t4",
    "t5", "t6",
];

#[inline]
fn reg_name(idx: u32) -> &'static str {
    ABI_REGS[(idx & 0x1F) as usize]
}

fn csr_name(csr: u32) -> Option<&'static str> {
    match csr {
        0x100 => Some("sstatus"),
        0x104 => Some("sie"),
        0x105 => Some("stvec"),
        0x106 => Some("scounteren"),
        0x140 => Some("sscratch"),
        0x141 => Some("sepc"),
        0x142 => Some("scause"),
        0x143 => Some("stval"),
        0x144 => Some("sip"),
        0x14D => Some("stimecmp"),
        0x15D => Some("stimecmph"),
        0x180 => Some("satp"),
        0x300 => Some("mstatus"),
        0x301 => Some("misa"),
        0x302 => Some("medeleg"),
        0x303 => Some("mideleg"),
        0x304 => Some("mie"),
        0x305 => Some("mtvec"),
        0x306 => Some("mcounteren"),
        0x30A => Some("menvcfg"),
        0x310 => Some("mstatush"),
        0x31A => Some("menvcfgh"),
        0x320 => Some("mcountinhibit"),
        0x340 => Some("mscratch"),
        0x341 => Some("mepc"),
        0x342 => Some("mcause"),
        0x343 => Some("mtval"),
        0x344 => Some("mip"),
        0x7A0 => Some("tselect"),
        0x7A1 => Some("tdata1"),
        0x7A2 => Some("tdata2"),
        0x800 => Some("cacc"),
        0xB00 => Some("mcycle"),
        0xB02 => Some("minstret"),
        0xB80 => Some("mcycleh"),
        0xB82 => Some("minstreth"),
        0xC00 => Some("cycle"),
        0xC01 => Some("time"),
        0xC02 => Some("instret"),
        0xC80 => Some("cycleh"),
        0xC81 => Some("timeh"),
        0xC82 => Some("instreth"),
        0xF11 => Some("mvendorid"),
        0xF12 => Some("marchid"),
        0xF13 => Some("mimpid"),
        0xF14 => Some("mhartid"),
        _ => None,
    }
}

/// Disassembles a 32-bit RV32IMA instruction at `pc` into assembly text.
pub fn disassemble(ir: u32, pc: u32) -> String {
    disassemble_inner(ir, pc as u64, false)
}

/// Disassembles a 32-bit RV64IMAFDC instruction at `pc` into assembly text.
pub fn disassemble64(ir: u32, pc: u64) -> String {
    disassemble_inner(ir, pc, true)
}

fn disassemble_inner(ir: u32, pc: u64, rv64: bool) -> String {
    let op = decode::opcode(ir);
    let rd = decode::rd(ir);
    let f3 = decode::funct3(ir);
    let rs1 = decode::rs1(ir);
    let rs2 = decode::rs2(ir);
    let f7 = decode::funct7(ir);

    match op {
        0x37 => format!("lui {}, {:#x}", reg_name(rd), decode::imm_u(ir) >> 12),
        0x17 => format!("auipc {}, {:#x}", reg_name(rd), decode::imm_u(ir) >> 12),
        0x6F => {
            let target = pc.wrapping_add(decode::imm_j(ir) as i32 as i64 as u64);
            format!("jal {}, {target:#010x}", reg_name(rd))
        }
        0x67 if f3 == 0 => {
            let imm = decode::imm_i(ir) as i32;
            format!("jalr {}, {}({})", reg_name(rd), imm, reg_name(rs1))
        }
        0x63 => {
            let mnem = match f3 {
                0x0 => "beq",
                0x1 => "bne",
                0x4 => "blt",
                0x5 => "bge",
                0x6 => "bltu",
                0x7 => "bgeu",
                _ => return format!(".word {ir:#010x}"),
            };
            let target = pc.wrapping_add(decode::imm_b(ir) as i32 as i64 as u64);
            format!(
                "{mnem} {}, {}, {target:#010x}",
                reg_name(rs1),
                reg_name(rs2)
            )
        }
        0x03 => {
            let mnem = match f3 {
                0x0 => "lb",
                0x1 => "lh",
                0x2 => "lw",
                0x3 if rv64 => "ld",
                0x4 => "lbu",
                0x5 => "lhu",
                0x6 if rv64 => "lwu",
                _ => return format!(".word {ir:#010x}"),
            };
            let imm = decode::imm_i(ir) as i32;
            format!("{mnem} {}, {}({})", reg_name(rd), imm, reg_name(rs1))
        }
        0x23 => {
            let mnem = match f3 {
                0x0 => "sb",
                0x1 => "sh",
                0x2 => "sw",
                0x3 if rv64 => "sd",
                _ => return format!(".word {ir:#010x}"),
            };
            let imm = decode::imm_s(ir) as i32;
            format!("{mnem} {}, {}({})", reg_name(rs2), imm, reg_name(rs1))
        }
        0x1B if rv64 => {
            let imm = decode::imm_i(ir) as i32;
            let shamt = (ir >> 20) & 0x1F;
            let f6 = ir >> 26;
            match f3 {
                0x0 => format!("addiw {}, {}, {}", reg_name(rd), reg_name(rs1), imm),
                0x1 if f6 == 0x00 => format!("slliw {}, {}, {shamt}", reg_name(rd), reg_name(rs1)),
                0x1 if (ir >> 20) == 0x600 => format!("clzw {}, {}", reg_name(rd), reg_name(rs1)),
                0x1 if (ir >> 20) == 0x601 => format!("ctzw {}, {}", reg_name(rd), reg_name(rs1)),
                0x1 if (ir >> 20) == 0x602 => format!("cpopw {}, {}", reg_name(rd), reg_name(rs1)),
                0x1 if f6 == 0x02 => {
                    format!(
                        "slli.uw {}, {}, {}",
                        reg_name(rd),
                        reg_name(rs1),
                        (ir >> 20) & 0x3F
                    )
                }
                0x5 if f6 == 0x00 => format!("srliw {}, {}, {shamt}", reg_name(rd), reg_name(rs1)),
                0x5 if f6 == 0x10 => format!("sraiw {}, {}, {shamt}", reg_name(rd), reg_name(rs1)),
                0x5 if f6 == 0x18 => format!("roriw {}, {}, {shamt}", reg_name(rd), reg_name(rs1)),
                _ => format!(".word {ir:#010x}"),
            }
        }
        0x3B if rv64 => {
            if f7 == 0x04 && f3 == 0x0 && rs2 == 0 {
                return format!("add.uw {}, {}, zero", reg_name(rd), reg_name(rs1));
            }
            if f7 == 0x04 && f3 == 0x4 && rs2 == 0 {
                return format!("zext.h {}, {}", reg_name(rd), reg_name(rs1));
            }
            let mnem = match (f7, f3) {
                (0x00, 0x0) => "addw",
                (0x20, 0x0) => "subw",
                (0x00, 0x1) => "sllw",
                (0x00, 0x5) => "srlw",
                (0x20, 0x5) => "sraw",
                (0x01, 0x0) => "mulw",
                (0x01, 0x4) => "divw",
                (0x01, 0x5) => "divuw",
                (0x01, 0x6) => "remw",
                (0x01, 0x7) => "remuw",
                (0x04, 0x0) => "add.uw",
                (0x10, 0x2) => "sh1add.uw",
                (0x10, 0x4) => "sh2add.uw",
                (0x10, 0x6) => "sh3add.uw",
                (0x30, 0x1) => "rolw",
                (0x30, 0x5) => "rorw",
                _ => return format!(".word {ir:#010x}"),
            };
            format!(
                "{mnem} {}, {}, {}",
                reg_name(rd),
                reg_name(rs1),
                reg_name(rs2)
            )
        }
        0x13 => {
            let imm = decode::imm_i(ir) as i32;
            let raw_imm12 = ir >> 20;
            match f3 {
                0x0 => format!("addi {}, {}, {}", reg_name(rd), reg_name(rs1), imm),
                0x2 => format!("slti {}, {}, {}", reg_name(rd), reg_name(rs1), imm),
                0x3 => format!("sltiu {}, {}, {}", reg_name(rd), reg_name(rs1), imm),
                0x4 => format!("xori {}, {}, {}", reg_name(rd), reg_name(rs1), imm),
                0x6 => format!("ori {}, {}, {}", reg_name(rd), reg_name(rs1), imm),
                0x7 => format!("andi {}, {}, {}", reg_name(rd), reg_name(rs1), imm),
                0x1 if f7 == 0x00 => format!("slli {}, {}, {}", reg_name(rd), reg_name(rs1), rs2),
                0x1 if raw_imm12 == 0x600 => format!("clz {}, {}", reg_name(rd), reg_name(rs1)),
                0x1 if raw_imm12 == 0x601 => format!("ctz {}, {}", reg_name(rd), reg_name(rs1)),
                0x1 if raw_imm12 == 0x602 => format!("cpop {}, {}", reg_name(rd), reg_name(rs1)),
                0x1 if raw_imm12 == 0x604 => format!("sext.b {}, {}", reg_name(rd), reg_name(rs1)),
                0x1 if raw_imm12 == 0x605 => format!("sext.h {}, {}", reg_name(rd), reg_name(rs1)),
                0x1 if f7 == 0x14 => format!("bseti {}, {}, {}", reg_name(rd), reg_name(rs1), rs2),
                0x1 if f7 == 0x24 => format!("bclri {}, {}, {}", reg_name(rd), reg_name(rs1), rs2),
                0x1 if f7 == 0x34 => format!("binvi {}, {}, {}", reg_name(rd), reg_name(rs1), rs2),
                0x5 if f7 == 0x00 => format!("srli {}, {}, {}", reg_name(rd), reg_name(rs1), rs2),
                0x5 if f7 == 0x20 => format!("srai {}, {}, {}", reg_name(rd), reg_name(rs1), rs2),
                0x5 if f7 == 0x30 => format!("rori {}, {}, {}", reg_name(rd), reg_name(rs1), rs2),
                0x5 if f7 == 0x24 => format!("bexti {}, {}, {}", reg_name(rd), reg_name(rs1), rs2),
                0x5 if raw_imm12 == 0x287 => format!("orc.b {}, {}", reg_name(rd), reg_name(rs1)),
                0x5 if raw_imm12 == 0x698 => format!("rev8 {}, {}", reg_name(rd), reg_name(rs1)),
                _ => format!(".word {ir:#010x}"),
            }
        }
        0x33 => {
            if f7 == 0x04 && f3 == 0x4 && rs2 == 0 {
                return format!("zext.h {}, {}", reg_name(rd), reg_name(rs1));
            }
            let mnem = match (f7, f3) {
                (0x00, 0x0) => "add",
                (0x20, 0x0) => "sub",
                (0x00, 0x1) => "sll",
                (0x00, 0x2) => "slt",
                (0x00, 0x3) => "sltu",
                (0x00, 0x4) => "xor",
                (0x00, 0x5) => "srl",
                (0x20, 0x5) => "sra",
                (0x00, 0x6) => "or",
                (0x00, 0x7) => "and",
                (0x01, 0x0) => "mul",
                (0x01, 0x1) => "mulh",
                (0x01, 0x2) => "mulhsu",
                (0x01, 0x3) => "mulhu",
                (0x01, 0x4) => "div",
                (0x01, 0x5) => "divu",
                (0x01, 0x6) => "rem",
                (0x01, 0x7) => "remu",
                (0x10, 0x2) => "sh1add",
                (0x10, 0x4) => "sh2add",
                (0x10, 0x6) => "sh3add",
                (0x20, 0x7) => "andn",
                (0x20, 0x6) => "orn",
                (0x20, 0x4) => "xnor",
                (0x05, 0x4) => "min",
                (0x05, 0x5) => "minu",
                (0x05, 0x6) => "max",
                (0x05, 0x7) => "maxu",
                (0x30, 0x1) => "rol",
                (0x30, 0x5) => "ror",
                (0x24, 0x1) => "bclr",
                (0x24, 0x5) => "bext",
                (0x34, 0x1) => "binv",
                (0x14, 0x1) => "bset",
                (0x07, 0x5) => "czero.eqz",
                (0x07, 0x7) => "czero.nez",
                _ => return format!(".word {ir:#010x}"),
            };
            format!(
                "{mnem} {}, {}, {}",
                reg_name(rd),
                reg_name(rs1),
                reg_name(rs2)
            )
        }
        0x07 => {
            let mnem = match f3 {
                0x2 => "flw",
                0x3 => "fld",
                _ => return format!(".word {ir:#010x}"),
            };
            format!(
                "{mnem} f{rd}, {}({})",
                decode::imm_i(ir) as i32,
                reg_name(rs1)
            )
        }
        0x27 => {
            let mnem = match f3 {
                0x2 => "fsw",
                0x3 => "fsd",
                _ => return format!(".word {ir:#010x}"),
            };
            format!(
                "{mnem} f{rs2}, {}({})",
                decode::imm_s(ir) as i32,
                reg_name(rs1)
            )
        }
        0x43 | 0x47 | 0x4B | 0x4F => {
            let mnem = match op {
                0x43 => "fmadd",
                0x47 => "fmsub",
                0x4B => "fnmsub",
                _ => "fnmadd",
            };
            let suffix = if (f7 & 0x3) == 1 { "d" } else { "s" };
            let rs3 = f7 >> 2;
            format!("{mnem}.{suffix} f{rd}, f{rs1}, f{rs2}, f{rs3}")
        }
        0x53 => {
            let fmt = f7 & 0x3;
            let suffix = match fmt {
                0 => "s",
                1 => "d",
                _ => return format!(".word {ir:#010x}"),
            };
            let op5 = f7 >> 2;
            match op5 {
                0x00 => format!("fadd.{suffix} f{rd}, f{rs1}, f{rs2}"),
                0x01 => format!("fsub.{suffix} f{rd}, f{rs1}, f{rs2}"),
                0x02 => format!("fmul.{suffix} f{rd}, f{rs1}, f{rs2}"),
                0x03 => format!("fdiv.{suffix} f{rd}, f{rs1}, f{rs2}"),
                0x0B if rs2 == 0 => format!("fsqrt.{suffix} f{rd}, f{rs1}"),
                0x04 => {
                    let m = match f3 {
                        0 => "fsgnj",
                        1 => "fsgnjn",
                        2 => "fsgnjx",
                        _ => return format!("fp.{suffix} (0x{f7:02x}) f{rd}, f{rs1}, f{rs2}"),
                    };
                    format!("{m}.{suffix} f{rd}, f{rs1}, f{rs2}")
                }
                0x05 => {
                    let m = match f3 {
                        0 => "fmin",
                        1 => "fmax",
                        _ => return format!("fp.{suffix} (0x{f7:02x}) f{rd}, f{rs1}, f{rs2}"),
                    };
                    format!("{m}.{suffix} f{rd}, f{rs1}, f{rs2}")
                }
                0x14 => {
                    let m = match f3 {
                        2 => "feq",
                        1 => "flt",
                        0 => "fle",
                        _ => return format!("fp.{suffix} (0x{f7:02x}) f{rd}, f{rs1}, f{rs2}"),
                    };
                    format!("{m}.{suffix} {}, f{rs1}, f{rs2}", reg_name(rd))
                }
                0x1C if f3 == 1 && rs2 == 0 => format!("fclass.{suffix} {}, f{rs1}", reg_name(rd)),
                0x1C if f3 == 0 && fmt == 0 && rs2 == 0 => {
                    format!("fmv.x.w {}, f{rs1}", reg_name(rd))
                }
                0x1C if f3 == 0 && fmt == 1 && rs2 == 0 => {
                    format!("fmv.x.d {}, f{rs1}", reg_name(rd))
                }
                0x1E if f3 == 0 && fmt == 0 && rs2 == 0 => {
                    format!("fmv.w.x f{rd}, {}", reg_name(rs1))
                }
                0x1E if f3 == 0 && fmt == 1 && rs2 == 0 => {
                    format!("fmv.d.x f{rd}, {}", reg_name(rs1))
                }
                _ => format!("fp.{suffix} (0x{f7:02x}) f{rd}, f{rs1}, f{rs2}"),
            }
        }
        0x0B => match f3 {
            0x0 => format!(
                "mac4 {}, {}, {}",
                reg_name(rd),
                reg_name(rs1),
                reg_name(rs2)
            ),
            0x1 => format!(
                "crc32c {}, {}, {}",
                reg_name(rd),
                reg_name(rs1),
                reg_name(rs2)
            ),
            0x2 => format!("mix {}, {}, {}", reg_name(rd), reg_name(rs1), reg_name(rs2)),
            _ => format!(
                ".insn r 0x0b, 0x{f3:x}, 0x{f7:02x}, {}, {}, {}",
                reg_name(rd),
                reg_name(rs1),
                reg_name(rs2)
            ),
        },
        0x0F => match f3 {
            0x0 => "fence".to_string(),
            0x1 => "fence.i".to_string(),
            _ => format!(".word {ir:#010x}"),
        },
        0x2F if f3 == 0x2 || (rv64 && f3 == 0x3) => {
            let f5 = decode::funct5(ir);
            let w = if f3 == 0x3 { "d" } else { "w" };
            if f5 == 0x02 && rs2 == 0 {
                return format!("lr.{w} {}, ({})", reg_name(rd), reg_name(rs1));
            }
            let base = match f5 {
                0x03 => "sc",
                0x01 => "amoswap",
                0x00 => "amoadd",
                0x04 => "amoxor",
                0x0C => "amoand",
                0x08 => "amoor",
                0x10 => "amomin",
                0x14 => "amomax",
                0x18 => "amominu",
                0x1C => "amomaxu",
                _ => return format!(".word {ir:#010x}"),
            };
            format!(
                "{base}.{w} {}, {}, ({})",
                reg_name(rd),
                reg_name(rs2),
                reg_name(rs1)
            )
        }
        0x73 => {
            if f3 == 0 {
                if (ir & 0xFE00_7FFF) == 0x1200_0073 {
                    return "sfence.vma".to_string();
                }
                return match ir {
                    0x0000_0073 => "ecall".to_string(),
                    0x0010_0073 => "ebreak".to_string(),
                    0x1020_0073 => "sret".to_string(),
                    0x3020_0073 => "mret".to_string(),
                    0x1050_0073 => "wfi".to_string(),
                    _ => format!(".word {ir:#010x}"),
                };
            }
            let csr = decode::csr_addr(ir);
            let csr_str = csr_name(csr)
                .map(str::to_string)
                .unwrap_or_else(|| format!("{csr:#05x}"));
            let (mnem, src) = match f3 {
                0x1 => ("csrrw", reg_name(rs1).to_string()),
                0x2 => ("csrrs", reg_name(rs1).to_string()),
                0x3 => ("csrrc", reg_name(rs1).to_string()),
                0x5 => ("csrrwi", rs1.to_string()),
                0x6 => ("csrrsi", rs1.to_string()),
                0x7 => ("csrrci", rs1.to_string()),
                _ => return format!(".word {ir:#010x}"),
            };
            format!("{mnem} {}, {csr_str}, {src}", reg_name(rd))
        }
        _ => format!(".word {ir:#010x}"),
    }
}
