//! Built-in zero-dependency RV32IMAC interactive monitor & framebuffer demo firmware (`--demo`).
//!
//! Launches a booting UART0 serial shell (`ferris-v> `), nested `JAL`/`RET` benchmarks for
//! Flamegraph call-stack profiling, conditional loops for 64 KiB edge coverage, guest RAM
//! checkpoints (`0x8002_0000`) for memory/CoW inspection, and live `SimpleFB` (`0x5000_0000`) stripes.

use std::collections::HashMap;

const RAM_BASE: u32 = 0x8000_0000;
const UART_BASE: u32 = 0x1000_0000;
const FB_BASE: u32 = 0x5000_0000;
const SCRATCH_ADDR: u32 = 0x8002_0000;

struct Asm {
    words: Vec<u32>,
    labels: HashMap<&'static str, usize>,
    fixups: Vec<(usize, &'static str, FixupKind)>,
    rodata: Vec<u8>,
    str_fixups: Vec<(usize, u8, usize)>, // (lui_idx, reg, rodata_off)
}

#[derive(Clone, Copy)]
enum FixupKind {
    Jal(u8),
    Branch(u8, u8, u8),
}

impl Asm {
    fn new() -> Self {
        Self {
            words: Vec::new(),
            labels: HashMap::new(),
            fixups: Vec::new(),
            rodata: Vec::new(),
            str_fixups: Vec::new(),
        }
    }

    fn label(&mut self, name: &'static str) {
        self.labels.insert(name, self.words.len());
    }

    fn emit(&mut self, w: u32) {
        self.words.push(w);
    }

    fn r(&mut self, funct7: u32, rs2: u8, rs1: u8, f3: u8, rd: u8, op: u32) {
        self.emit(
            ((funct7 & 0x7F) << 25)
                | (((rs2 as u32) & 0x1F) << 20)
                | (((rs1 as u32) & 0x1F) << 15)
                | (((f3 as u32) & 0x7) << 12)
                | (((rd as u32) & 0x1F) << 7)
                | (op & 0x7F),
        );
    }

    fn i(&mut self, imm: i32, rs1: u8, f3: u8, rd: u8, op: u32) {
        let imm12 = (imm as u32) & 0xFFF;
        self.emit(
            (imm12 << 20)
                | (((rs1 as u32) & 0x1F) << 15)
                | (((f3 as u32) & 0x7) << 12)
                | (((rd as u32) & 0x1F) << 7)
                | (op & 0x7F),
        );
    }

    fn s(&mut self, imm: i32, rs2: u8, rs1: u8, f3: u8) {
        let u = imm as u32;
        let hi = (u >> 5) & 0x7F;
        let lo = u & 0x1F;
        self.emit(
            (hi << 25)
                | (((rs2 as u32) & 0x1F) << 20)
                | (((rs1 as u32) & 0x1F) << 15)
                | (((f3 as u32) & 0x7) << 12)
                | (lo << 7)
                | 0x23,
        );
    }

    fn li32(&mut self, rd: u8, val: u32) {
        let lo = (val & 0xFFF) as i32;
        let lo_sext = if (lo & 0x800) != 0 { lo - 0x1000 } else { lo };
        let hi = val.wrapping_sub(lo_sext as u32) & 0xFFFF_F000;
        if hi != 0 {
            self.emit(hi | (((rd as u32) & 0x1F) << 7) | 0x37); // lui
            if lo_sext != 0 {
                self.i(lo_sext, rd, 0, rd, 0x13);
            }
        } else {
            self.i(lo_sext, 0, 0, rd, 0x13);
        }
    }

    fn la_rodata(&mut self, rd: u8, text: &[u8]) {
        let roff = self.rodata.len();
        self.rodata.extend_from_slice(text);
        self.rodata.push(0);
        let idx = self.words.len();
        self.emit(0x37); // placeholder lui
        self.emit(0x13); // placeholder addi
        self.str_fixups.push((idx, rd, roff));
    }

    fn jal_lbl(&mut self, rd: u8, lbl: &'static str) {
        let idx = self.words.len();
        self.emit(0);
        self.fixups.push((idx, lbl, FixupKind::Jal(rd)));
    }

    fn branch_lbl(&mut self, f3: u8, rs1: u8, rs2: u8, lbl: &'static str) {
        let idx = self.words.len();
        self.emit(0);
        self.fixups
            .push((idx, lbl, FixupKind::Branch(f3, rs1, rs2)));
    }

    fn ret(&mut self) {
        self.i(0, 1, 0, 0, 0x67); // jalr x0, ra, 0
    }

    fn finish(mut self) -> (Vec<u8>, Vec<crate::elf::ElfSymbol>) {
        let code_bytes = self.words.len() * 4;
        for (idx, lbl, kind) in self.fixups {
            let target = *self
                .labels
                .get(lbl)
                .unwrap_or_else(|| panic!("missing demo label: {lbl}"));
            let off = ((target as isize - idx as isize) * 4) as i32;
            self.words[idx] = match kind {
                FixupKind::Jal(rd) => {
                    let u = off as u32;
                    let j20 = (u >> 20) & 1;
                    let j10_1 = (u >> 1) & 0x3FF;
                    let j11 = (u >> 11) & 1;
                    let j19_12 = (u >> 12) & 0xFF;
                    (j20 << 31)
                        | (j10_1 << 21)
                        | (j11 << 20)
                        | (j19_12 << 12)
                        | (((rd as u32) & 0x1F) << 7)
                        | 0x6F
                }
                FixupKind::Branch(f3, rs1, rs2) => {
                    let u = off as u32;
                    let b12 = (u >> 12) & 1;
                    let b10_5 = (u >> 5) & 0x3F;
                    let b4_1 = (u >> 1) & 0xF;
                    let b11 = (u >> 11) & 1;
                    (b12 << 31)
                        | (b10_5 << 25)
                        | (((rs2 as u32) & 0x1F) << 20)
                        | (((rs1 as u32) & 0x1F) << 15)
                        | ((f3 as u32 & 0x7) << 12)
                        | (b4_1 << 8)
                        | (b11 << 7)
                        | 0x63
                }
            };
        }

        let ro_base = RAM_BASE.wrapping_add(code_bytes as u32);
        for (idx, rd, roff) in self.str_fixups {
            let addr = ro_base.wrapping_add(roff as u32);
            let lo = (addr & 0xFFF) as i32;
            let lo_sext = if (lo & 0x800) != 0 { lo - 0x1000 } else { lo };
            let hi = addr.wrapping_sub(lo_sext as u32) & 0xFFFF_F000;
            self.words[idx] = hi | (((rd as u32) & 0x1F) << 7) | 0x37;
            self.words[idx + 1] = (((lo_sext as u32) & 0xFFF) << 20)
                | (((rd as u32) & 0x1F) << 15)
                | (((rd as u32) & 0x1F) << 7)
                | 0x13;
        }

        let mut syms: Vec<crate::elf::ElfSymbol> = self
            .labels
            .iter()
            .map(|(&name, &word_idx)| crate::elf::ElfSymbol {
                addr: RAM_BASE.wrapping_add((word_idx * 4) as u32) as u64,
                size: 0,
                name: name.to_string(),
            })
            .collect();
        syms.sort_by_key(|s| s.addr);
        for k in 0..syms.len() {
            let end = syms.get(k + 1).map_or(ro_base as u64, |next| next.addr);
            syms[k].size = end.saturating_sub(syms[k].addr).max(4);
        }

        let mut out = Vec::with_capacity(code_bytes + self.rodata.len());
        for w in self.words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out.extend_from_slice(&self.rodata);
        (out, syms)
    }
}

/// Builds the built-in RV32IMAC demo firmware together with exact resolved ELF symbols.
pub fn build_demo_with_symbols() -> (Vec<u8>, Vec<crate::elf::ElfSymbol>) {
    let mut a = Asm::new();

    // Register convention: s0=UART_BASE, s1=frame_phase, s2=fib_result, s3=SCRATCH_ADDR
    a.label("start");
    a.li32(2, 0x800F_0000); // sp
    a.li32(8, UART_BASE); // s0 = UART0
    a.li32(9, 1); // s1 = phase counter
    a.li32(19, SCRATCH_ADDR); // s3 = scratch RAM

    a.la_rodata(
        10,
        b"\r\n[ferris-v] OpenMonitor RV32IMAC booting (0-dep pure Rust)...\r\n[ferris-v] CPU: RV32IMAC+B  |  FB: SimpleFB 640x480  |  CoW + TimeTravel ON\r\n",
    );
    a.jal_lbl(1, "puts");

    // Seed initial RAM marker `0x4645_5252` ("FERR") + Fib + SimpleFB frame
    a.li32(10, 0x5252_4546);
    a.s(0, 10, 19, 2); // sw "FERR", 0(s3)
    a.li32(10, 12);
    a.jal_lbl(1, "bench_fib");
    a.r(0, 0, 10, 0, 18, 0x33); // mv s2, a0
    a.s(4, 18, 19, 2); // sw fib(12)=144, 4(s3)
    a.jal_lbl(1, "draw_fb");

    a.la_rodata(
        10,
        b"[ferris-v] Boot OK: fib(12)=144, SimpleFB frame #1 ready.\r\n[ferris-v] Commands: [h] help  [f] fib  [w] redraw FB  [r] reboot\r\nferris-v> ",
    );
    a.jal_lbl(1, "puts");

    // Interactive shell poll + heartbeat loop
    a.label("shell_loop");
    a.i(5, 8, 4, 5, 0x03); // lbu t0, 5(s0) (LSR)
    a.i(1, 5, 7, 5, 0x13); // andi t0, t0, 1 (RX ready)
    a.branch_lbl(1, 5, 0, "handle_key"); // bne t0, x0, handle_key

    // Idle pacing ticks so --ui stepping shows clean PC/register movement
    a.i(1, 9, 0, 9, 0x13); // addi s1, s1, 1
    a.i(0xFF, 9, 7, 5, 0x13); // andi t0, s1, 0xFF
    a.branch_lbl(1, 5, 0, "shell_loop");
    a.s(8, 9, 19, 2); // update heartbeat in RAM 0x80020008
    a.jal_lbl(0, "shell_loop");

    a.label("handle_key");
    a.i(0, 8, 4, 10, 0x03); // lbu a0, 0(s0) (RBR)
    a.s(0, 10, 8, 0); // echo char to UART TX

    a.i(b'h' as i32, 0, 0, 5, 0x13);
    a.branch_lbl(0, 10, 5, "cmd_help");
    a.i(b'f' as i32, 0, 0, 5, 0x13);
    a.branch_lbl(0, 10, 5, "cmd_fib");
    a.i(b'w' as i32, 0, 0, 5, 0x13);
    a.branch_lbl(0, 10, 5, "cmd_fb");
    a.i(b'r' as i32, 0, 0, 5, 0x13);
    a.branch_lbl(0, 10, 5, "cmd_reboot");
    a.i(b'\r' as i32, 0, 0, 5, 0x13);
    a.branch_lbl(0, 10, 5, "cmd_nl");
    a.i(b'\n' as i32, 0, 0, 5, 0x13);
    a.branch_lbl(0, 10, 5, "cmd_nl");
    a.jal_lbl(0, "shell_loop");

    a.label("cmd_nl");
    a.la_rodata(10, b"\r\nferris-v> ");
    a.jal_lbl(1, "puts");
    a.jal_lbl(0, "shell_loop");

    a.label("cmd_help");
    a.la_rodata(
        10,
        b"\r\nCommands:\r\n  h - this help\r\n  f - run fib(12) & update 0x80020004\r\n  w - render SimpleFB gradient\r\n  r - reboot monitor\r\nferris-v> ",
    );
    a.jal_lbl(1, "puts");
    a.jal_lbl(0, "shell_loop");

    a.label("cmd_fib");
    a.li32(10, 12);
    a.jal_lbl(1, "bench_fib");
    a.s(4, 10, 19, 2);
    a.la_rodata(
        10,
        b"\r\n[ok] fib(12) = 144 stored @ 0x80020004\r\nferris-v> ",
    );
    a.jal_lbl(1, "puts");
    a.jal_lbl(0, "shell_loop");

    a.label("cmd_fb");
    a.i(1, 9, 0, 9, 0x13);
    a.jal_lbl(1, "draw_fb");
    a.la_rodata(
        10,
        b"\r\n[ok] SimpleFB gradient frame updated\r\nferris-v> ",
    );
    a.jal_lbl(1, "puts");
    a.jal_lbl(0, "shell_loop");

    a.label("cmd_reboot");
    a.jal_lbl(0, "start");

    // puts(a0 = cstr)
    a.label("puts");
    a.label("puts_loop");
    a.i(0, 10, 4, 5, 0x03); // lbu t0, 0(a0)
    a.branch_lbl(0, 5, 0, "puts_done");
    a.s(0, 5, 8, 0); // sb t0, 0(s0)
    a.i(1, 10, 0, 10, 0x13); // addi a0, a0, 1
    a.jal_lbl(0, "puts_loop");
    a.label("puts_done");
    a.ret();

    // bench_fib(a0 = n) -> a0
    a.label("bench_fib");
    a.li32(5, 0); // a
    a.li32(6, 1); // b
    a.label("fib_loop");
    a.branch_lbl(4, 10, 0, "fib_done"); // blt a0, x0
    a.branch_lbl(0, 10, 0, "fib_done"); // beq a0, x0
    a.r(0, 6, 5, 0, 7, 0x33); // add t2, t0, t1
    a.r(0, 0, 6, 0, 5, 0x33); // mv t0, t1
    a.r(0, 0, 7, 0, 6, 0x33); // mv t1, t2
    a.i(-1, 10, 0, 10, 0x13); // addi a0, a0, -1
    a.jal_lbl(0, "fib_loop");
    a.label("fib_done");
    a.r(0, 0, 5, 0, 10, 0x33); // mv a0, t0
    a.ret();

    // draw_fb(): fills crisp 640x96 color band on SimpleFB @ 0x5000_0000 in 4-pixel strides
    a.label("draw_fb");
    a.li32(5, FB_BASE); // t0 = ptr
    a.li32(6, FB_BASE + 640 * 120 * 4); // t1 = end
    a.li32(7, 0x001F_84D4); // t2 = cyan/blue tint base
    a.r(0, 9, 7, 0, 7, 0x33); // shift color with phase s1
    a.label("fb_loop");
    a.s(0, 7, 5, 2); // sw t2, 0(t0)
    a.i(0x103, 7, 0, 7, 0x13); // slight gradient step
    a.i(4, 5, 0, 5, 0x13); // ptr += 4
    a.branch_lbl(6, 5, 6, "fb_loop"); // bltu t0, t1, fb_loop
    a.ret();

    a.finish()
}

/// Builds a self-contained RV32IMAC interactive boot monitor + shell + framebuffer demo image.
pub fn build_demo_firmware() -> Vec<u8> {
    build_demo_with_symbols().0
}
