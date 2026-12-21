//! RV64IMAFDC (+ B/Zicond, M/S/U, Sv39/Sv48, PMP, Sstc, Sdtrig, SMP) CPU core with basic-block cache.

use crate::block::{BLOCK_CACHE_MASK, BLOCK_CACHE_SIZE, BLOCK_MAX_LEN};
use crate::bus::{Bus, ICACHE_MASK, ICACHE_SIZE, RAM_BASE};
use crate::csr::{addr as csr_addr, MIP_MEIP, MIP_MSIP, MIP_MTIP, MIP_SEIP, MIP_SSIP, MIP_STIP};
use crate::csr64::{
    Csr64File, MENVCFG_STCE, MISA_BIT_C, MISA_BIT_D, MISA_BIT_F, MISA_RV64IMA, MSTATUS_MIE,
    MSTATUS_MPIE, MSTATUS_MPP_MASK, MSTATUS_MPRV, MSTATUS_SIE, MSTATUS_SPIE, MSTATUS_SPP,
    MSTATUS_TSR, MSTATUS_TVM, MSTATUS_TW,
};
use crate::decode;
use crate::ext::{CmpLog, CmpOp, CoverageMap};
use crate::fpu;
use crate::mmu::AccessType;
use crate::mmu64::Mmu64;
use crate::profile::{CallProfiler, ProfFlow};
use crate::rvc;
use crate::trap::Trap64;

pub const PRIV_USER: u8 = 0;
pub const PRIV_SUPERVISOR: u8 = 1;
pub const PRIV_MACHINE: u8 = 3;

#[inline(always)]
fn sext32(v: u32) -> u64 {
    (v as i32) as i64 as u64
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Watchpoint64 {
    pub addr: u64,
    pub len: u64,
    pub kind: u8,
}

#[derive(Debug, Clone, Copy)]
pub enum DecodedOp64 {
    Lui {
        rd: u8,
        imm: u64,
    },
    Auipc {
        rd: u8,
        imm: u64,
    },
    Jal {
        rd: u8,
        offset: u64,
    },
    Jalr {
        rd: u8,
        rs1: u8,
        offset: u64,
    },
    Branch {
        f3: u8,
        rs1: u8,
        rs2: u8,
        offset: u64,
    },
    Load {
        f3: u8,
        rd: u8,
        rs1: u8,
        offset: u64,
    },
    Store {
        f3: u8,
        rs1: u8,
        rs2: u8,
        offset: u64,
    },
    OpImm {
        f3: u8,
        f6: u8,
        f12: u32,
        rd: u8,
        rs1: u8,
        imm: u64,
        shamt: u32,
    },
    OpImm32 {
        f3: u8,
        f6: u8,
        f12: u32,
        rd: u8,
        rs1: u8,
        imm: i32,
        shamt: u32,
    },
    Op {
        f3: u8,
        f7: u8,
        rd: u8,
        rs1: u8,
        rs2: u8,
    },
    Op32 {
        f3: u8,
        f7: u8,
        rd: u8,
        rs1: u8,
        rs2: u8,
    },
    Fence,
    FenceI,
    Amo {
        f3: u8,
        f5: u8,
        rd: u8,
        rs1: u8,
        rs2: u8,
    },
    System {
        ir: u32,
        f3: u8,
        rd: u8,
        rs1: u8,
        csr: u32,
    },
    FpLoad {
        f3: u8,
        rd: u8,
        rs1: u8,
        offset: u64,
    },
    FpStore {
        f3: u8,
        rs1: u8,
        rs2: u8,
        offset: u64,
    },
    FpFma {
        opcode: u8,
        fmt: u8,
        rd: u8,
        rs1: u8,
        rs2: u8,
        rs3: u8,
        rm: u8,
    },
    FpOp {
        f7: u8,
        f3: u8,
        rd: u8,
        rs1: u8,
        rs2: u8,
    },
    Illegal,
}

#[derive(Clone, Copy)]
struct CachedInst64 {
    tag_pa: u64,
    page_gen: u32,
    global_gen: u32,
    ir: u32,
    len: u8,
    op: DecodedOp64,
}

impl Default for CachedInst64 {
    fn default() -> Self {
        Self {
            tag_pa: u64::MAX,
            page_gen: 0,
            global_gen: 0,
            ir: 0,
            len: 4,
            op: DecodedOp64::Illegal,
        }
    }
}

#[derive(Clone, Copy)]
pub struct CachedBlockInst64 {
    pub ir: u32,
    pub len: u8,
    pub op: DecodedOp64,
}

impl Default for CachedBlockInst64 {
    fn default() -> Self {
        Self {
            ir: 0,
            len: 4,
            op: DecodedOp64::Illegal,
        }
    }
}

#[derive(Clone)]
pub struct DecodedBlock64 {
    pub tag_pa: u64,
    pub page_gen: u32,
    pub global_gen: u32,
    pub byte_len: u16,
    pub len: u8,
    pub isa_flags: u8,
    pub has_store: bool,
    pub insts: [CachedBlockInst64; BLOCK_MAX_LEN],
}

impl DecodedBlock64 {
    fn empty() -> Self {
        Self {
            tag_pa: u64::MAX,
            page_gen: 0,
            global_gen: 0,
            byte_len: 0,
            len: 0,
            isa_flags: 0,
            has_store: false,
            insts: [CachedBlockInst64::default(); BLOCK_MAX_LEN],
        }
    }
}

/// Single RV64IMAFDC hardware thread (hart) state.
pub struct Hart64 {
    pub hart_id: usize,
    pub regs: [u64; 32],
    pub fprs: [u64; 32],
    pub pc: u64,
    pub priv_mode: u8,
    pub csr: Csr64File,
    pub mmu: Mmu64,
    pub reservation: Option<(u64, bool)>, // (pa, is_doubleword)
    pub halted: bool,
    pub wfi: bool,
    pub trap_count: u64,
    pub no_cache: bool,
    pub trace: bool,
    pub log_flags: u8,
    pub enable_b: bool,
    pub enable_zicond: bool,
    pub break_on_ebreak: bool,
    pub hit_ebreak: bool,
    pub watchpoints: Vec<Watchpoint64>,
    pub hit_watchpoint: Option<(u8, u64)>,
    pub coverage: Option<CoverageMap>,
    pub profiler: Option<CallProfiler>,
    pub cmp_log: Option<Box<CmpLog>>,
    poll_tick: u8,
    icache: Vec<CachedInst64>,
    block_cache: Vec<DecodedBlock64>,
    #[cfg(all(feature = "jit", target_arch = "x86_64"))]
    pub jit64: crate::jit64::Jit64Cache,
}

impl Hart64 {
    pub fn new(hart_id: usize) -> Self {
        let mut csr = Csr64File::new();
        csr.mhartid = hart_id as u64;
        csr.misa = MISA_RV64IMA;
        Self {
            hart_id,
            regs: [0; 32],
            fprs: [0; 32],
            pc: RAM_BASE as u64,
            priv_mode: PRIV_MACHINE,
            csr,
            mmu: Mmu64::new(),
            reservation: None,
            halted: false,
            wfi: false,
            trap_count: 0,
            no_cache: false,
            trace: false,
            log_flags: 0,
            enable_b: false,
            enable_zicond: false,
            break_on_ebreak: false,
            hit_ebreak: false,
            watchpoints: Vec::new(),
            hit_watchpoint: None,
            coverage: None,
            profiler: None,
            cmp_log: None,
            poll_tick: 0,
            icache: vec![CachedInst64::default(); ICACHE_SIZE],
            block_cache: vec![DecodedBlock64::empty(); BLOCK_CACHE_SIZE],
            #[cfg(all(feature = "jit", target_arch = "x86_64"))]
            jit64: crate::jit64::Jit64Cache::new(BLOCK_CACHE_SIZE),
        }
    }

    #[inline]
    pub fn poll_tick_raw(&self) -> u8 {
        self.poll_tick
    }

    #[inline]
    pub fn set_poll_tick_raw(&mut self, v: u8) {
        self.poll_tick = v;
    }

    #[inline(always)]
    pub fn reg(&self, idx: usize) -> u64 {
        self.regs[idx & 0x1F]
    }

    #[inline(always)]
    pub fn set_reg(&mut self, idx: usize, val: u64) {
        let idx = idx & 0x1F;
        if idx != 0 {
            self.regs[idx] = val;
        }
    }

    #[inline(always)]
    pub fn fpreg(&self, idx: usize) -> u64 {
        self.fprs[idx & 0x1F]
    }

    #[inline(always)]
    pub fn set_fpreg_f32(&mut self, idx: usize, val: u32) {
        self.fprs[idx & 0x1F] = fpu::box_f32(val);
        self.csr.mark_fs_dirty();
    }

    #[inline(always)]
    pub fn set_fpreg_f64(&mut self, idx: usize, val: u64) {
        self.fprs[idx & 0x1F] = val;
        self.csr.mark_fs_dirty();
    }

    #[inline(always)]
    pub fn isa_flags(&self) -> u8 {
        ((self.csr.misa & MISA_BIT_C) != 0) as u8
            | ((((self.csr.misa & MISA_BIT_F) != 0) as u8) << 1)
            | ((((self.csr.misa & MISA_BIT_D) != 0) as u8) << 2)
    }

    pub fn invalidate_caches(&mut self) {
        for c in &mut self.icache {
            c.tag_pa = u64::MAX;
        }
        for b in &mut self.block_cache {
            b.tag_pa = u64::MAX;
        }
    }

    pub fn block_cache_has_pa(&self, pa: u64) -> bool {
        let slot = ((pa >> 1) as usize) & BLOCK_CACHE_MASK;
        let b = &self.block_cache[slot];
        b.tag_pa == pa && b.len > 0
    }

    pub fn set_enable_c(&mut self, enable: bool) {
        let was = (self.csr.misa & MISA_BIT_C) != 0;
        if was == enable {
            return;
        }
        if enable {
            self.csr.misa |= MISA_BIT_C;
        } else {
            self.csr.misa &= !MISA_BIT_C;
        }
        self.invalidate_caches();
    }

    pub fn set_enable_f(&mut self, enable: bool) {
        let was_f = (self.csr.misa & MISA_BIT_F) != 0;
        let was_d = (self.csr.misa & MISA_BIT_D) != 0;
        if enable {
            if was_f {
                return;
            }
            self.csr.misa |= MISA_BIT_F;
        } else {
            if !was_f && !was_d {
                return;
            }
            self.csr.misa &= !(MISA_BIT_F | MISA_BIT_D);
        }
        self.invalidate_caches();
    }

    pub fn set_enable_d(&mut self, enable: bool) {
        let was_f = (self.csr.misa & MISA_BIT_F) != 0;
        let was_d = (self.csr.misa & MISA_BIT_D) != 0;
        if enable {
            if was_f && was_d {
                return;
            }
            self.csr.misa |= MISA_BIT_F | MISA_BIT_D;
        } else {
            if !was_d {
                return;
            }
            self.csr.misa &= !MISA_BIT_D;
        }
        self.invalidate_caches();
    }

    pub fn set_enable_b(&mut self, enable: bool) {
        if self.enable_b == enable {
            return;
        }
        self.enable_b = enable;
        self.invalidate_caches();
    }

    pub fn set_enable_zicond(&mut self, enable: bool) {
        if self.enable_zicond == enable {
            return;
        }
        self.enable_zicond = enable;
        self.invalidate_caches();
    }

    #[inline]
    fn record_cov(&mut self, next_pc: u64) {
        if let Some(cov) = &mut self.coverage {
            let from_pc = ((self.pc >> 32) as u32) ^ (self.pc as u32);
            let to_pc = ((next_pc >> 32) as u32) ^ (next_pc as u32);
            cov.record_edge(from_pc, to_pc);
        }
    }

    #[inline(always)]
    fn check_pmp(&self, va: u64, pa: u64, size: u64, access: AccessType) -> Result<(), Trap64> {
        let eff_priv = crate::mmu64::effective_priv(access, self.priv_mode, self.csr.mstatus);
        if self.csr.pmp.check_u64(pa, size, access, eff_priv) {
            Ok(())
        } else {
            Err(match access {
                AccessType::Fetch => Trap64::InstructionAccessFault(va),
                AccessType::Load => Trap64::LoadAccessFault(va),
                AccessType::Store => Trap64::StoreAccessFault(va),
            })
        }
    }

    fn check_watchpoint(&mut self, va: u64, size: u64, access_bit: u8) {
        if self.watchpoints.is_empty() {
            return;
        }
        let end = va.saturating_add(size);
        for wp in &self.watchpoints {
            if (wp.kind & access_bit) != 0
                && va < wp.addr.saturating_add(wp.len.max(1))
                && end > wp.addr
            {
                let kind = match wp.kind & 3 {
                    1 => 2,
                    2 => 3,
                    _ => 4,
                };
                self.hit_watchpoint = Some((kind, wp.addr));
                break;
            }
        }
    }

    fn translate_data(
        &mut self,
        bus: &mut Bus,
        va: u64,
        access: AccessType,
        size: u64,
    ) -> Result<u64, Trap64> {
        if Mmu64::is_active(access, self.priv_mode, self.csr.mstatus, self.csr.satp) {
            let pmp = if self.csr.pmp.is_active() {
                Some(&self.csr.pmp)
            } else {
                None
            };
            let (pa, page_pmp_ok) = self.mmu.translate_checked_fast(
                va,
                access,
                self.priv_mode,
                self.csr.mstatus,
                self.csr.satp,
                &mut bus.ram,
                pmp,
            )?;
            if self.mmu.last_ad_write_pa != 0 {
                bus.mark_dirty_pa(self.mmu.last_ad_write_pa as u32, 8);
                self.mmu.last_ad_write_pa = 0;
            }
            if !page_pmp_ok && self.csr.pmp.is_active() {
                self.check_pmp(va, pa, size, access)?;
            }
            Ok(pa)
        } else {
            self.check_pmp(va, va, size, access)?;
            Ok(va)
        }
    }

    pub fn translate_vaddr(
        &mut self,
        bus: &mut Bus,
        va: u64,
        access: AccessType,
    ) -> Result<u64, Trap64> {
        let res = self.translate_data(bus, va, access, 1);
        self.mmu.last_ad_write_pa = 0;
        res
    }

    #[inline(always)]
    fn fetch_checked(
        &mut self,
        bus: &mut Bus,
        va: u64,
        is_write_unused: bool,
    ) -> Result<u64, Trap64> {
        let _ = is_write_unused;
        if Mmu64::is_active(
            AccessType::Fetch,
            self.priv_mode,
            self.csr.mstatus,
            self.csr.satp,
        ) {
            let pmp = if self.csr.pmp.is_active() {
                Some(&self.csr.pmp)
            } else {
                None
            };
            let (pa, page_pmp_ok) = self.mmu.translate_checked_fast(
                va,
                AccessType::Fetch,
                self.priv_mode,
                self.csr.mstatus,
                self.csr.satp,
                &mut bus.ram,
                pmp,
            )?;
            if self.mmu.last_ad_write_pa != 0 {
                bus.mark_dirty_pa(self.mmu.last_ad_write_pa as u32, 8);
                self.mmu.last_ad_write_pa = 0;
            }
            if !page_pmp_ok && self.csr.pmp.is_active() {
                self.check_pmp(va, pa, 2, AccessType::Fetch)?;
            }
            Ok(pa)
        } else {
            self.check_pmp(va, va, 2, AccessType::Fetch)?;
            Ok(va)
        }
    }

    fn fetch_inst(&mut self, bus: &mut Bus, va: u64) -> Result<(u64, u32, u8), Trap64> {
        if (va & 1) != 0 {
            return Err(Trap64::InstructionAddressMisaligned(va));
        }
        let rvc_on = (self.csr.misa & MISA_BIT_C) != 0;
        if !rvc_on && (va & 3) != 0 {
            return Err(Trap64::InstructionAddressMisaligned(va));
        }
        let pa0 = self.fetch_checked(bus, va, false)?;
        if !rvc_on {
            if self.csr.pmp.is_active() {
                self.check_pmp(va, pa0, 4, AccessType::Fetch)?;
            }
            let ir = bus.fetch32_u64(pa0)?;
            return Ok((pa0, ir, 4));
        }
        let half0 = bus.fetch16_u64(pa0)?;
        if (half0 & 0x3) != 0x3 {
            return Ok((pa0, half0 as u32, 2));
        }
        let half1 = if (va & 0xFFF) <= 0xFFC {
            if self.csr.pmp.is_active() {
                self.check_pmp(
                    va.wrapping_add(2),
                    pa0.wrapping_add(2),
                    2,
                    AccessType::Fetch,
                )?;
            }
            bus.fetch16_u64(pa0.wrapping_add(2))?
        } else {
            let va2 = va.wrapping_add(2);
            let pa1 = self.fetch_checked(bus, va2, false)?;
            bus.fetch16_u64(pa1)?
        };
        Ok((pa0, (half0 as u32) | ((half1 as u32) << 16), 4))
    }

    fn decode_inst(&self, ir: u32, len: u8) -> DecodedOp64 {
        Self::decode_inst_flags(ir, len, self.isa_flags())
    }

    fn decode_inst_flags(ir: u32, len: u8, isa_flags: u8) -> DecodedOp64 {
        let word = if len == 2 {
            let f_on = (isa_flags & 2) != 0;
            let d_on = (isa_flags & 4) != 0;
            match rvc::expand64(ir as u16, f_on, d_on) {
                Some(w) => w,
                None => return DecodedOp64::Illegal,
            }
        } else {
            if (ir & 0x3) != 0x3 {
                return DecodedOp64::Illegal;
            }
            ir
        };
        let f_flag = (isa_flags & 2) != 0;
        let d_flag = (isa_flags & 4) != 0;
        let op = decode::opcode(word);
        let rd = decode::rd(word) as u8;
        let f3 = decode::funct3(word) as u8;
        let rs1 = decode::rs1(word) as u8;
        let rs2 = decode::rs2(word) as u8;
        let f7 = decode::funct7(word) as u8;

        match op {
            0x37 => DecodedOp64::Lui {
                rd,
                imm: sext32(decode::imm_u(word)),
            },
            0x17 => DecodedOp64::Auipc {
                rd,
                imm: sext32(decode::imm_u(word)),
            },
            0x6F => DecodedOp64::Jal {
                rd,
                offset: sext32(decode::imm_j(word)),
            },
            0x67 if f3 == 0 => DecodedOp64::Jalr {
                rd,
                rs1,
                offset: sext32(decode::imm_i(word)),
            },
            0x63 if matches!(f3, 0 | 1 | 4..=7) => DecodedOp64::Branch {
                f3,
                rs1,
                rs2,
                offset: sext32(decode::imm_b(word)),
            },
            0x03 if matches!(f3, 0..=6) => DecodedOp64::Load {
                f3,
                rd,
                rs1,
                offset: sext32(decode::imm_i(word)),
            },
            0x23 if matches!(f3, 0..=3) => DecodedOp64::Store {
                f3,
                rs1,
                rs2,
                offset: sext32(decode::imm_s(word)),
            },
            0x13 => DecodedOp64::OpImm {
                f3,
                f6: (word >> 26) as u8,
                f12: word >> 20,
                rd,
                rs1,
                imm: sext32(decode::imm_i(word)),
                shamt: (word >> 20) & 0x3F,
            },
            0x1B => DecodedOp64::OpImm32 {
                f3,
                f6: (word >> 26) as u8,
                f12: word >> 20,
                rd,
                rs1,
                imm: decode::imm_i(word) as i32,
                shamt: (word >> 20) & 0x1F,
            },
            0x33 => DecodedOp64::Op {
                f3,
                f7,
                rd,
                rs1,
                rs2,
            },
            0x3B => DecodedOp64::Op32 {
                f3,
                f7,
                rd,
                rs1,
                rs2,
            },
            0x0F if f3 == 0 => DecodedOp64::Fence,
            0x0F if f3 == 1 => DecodedOp64::FenceI,
            0x2F if f3 == 2 || f3 == 3 => DecodedOp64::Amo {
                f3,
                f5: decode::funct5(word) as u8,
                rd,
                rs1,
                rs2,
            },
            0x73 => DecodedOp64::System {
                ir: word,
                f3,
                rd,
                rs1,
                csr: decode::csr_addr(word),
            },
            0x07 if (f3 == 2 && f_flag) || (f3 == 3 && d_flag) => DecodedOp64::FpLoad {
                f3,
                rd,
                rs1,
                offset: sext32(decode::imm_i(word)),
            },
            0x27 if (f3 == 2 && f_flag) || (f3 == 3 && d_flag) => DecodedOp64::FpStore {
                f3,
                rs1,
                rs2,
                offset: sext32(decode::imm_s(word)),
            },
            0x43 | 0x47 | 0x4B | 0x4F if f_flag || d_flag => DecodedOp64::FpFma {
                opcode: op as u8,
                fmt: f7 & 3,
                rd,
                rs1,
                rs2,
                rs3: f7 >> 2,
                rm: f3,
            },
            0x53 if f_flag || d_flag => DecodedOp64::FpOp {
                f7,
                f3,
                rd,
                rs1,
                rs2,
            },
            _ => DecodedOp64::Illegal,
        }
    }

    pub fn refresh_hw_mip(&mut self, bus: &Bus) {
        let mut hw_mip = 0u64;
        if bus.clint.software_pending_hart(self.hart_id) {
            hw_mip |= MIP_MSIP as u64;
        }
        if bus.clint.timer_pending_hart(self.hart_id) {
            hw_mip |= MIP_MTIP as u64;
        }
        if (self.csr.menvcfg & MENVCFG_STCE) != 0 && bus.clint.mtime >= self.csr.stimecmp {
            hw_mip |= MIP_STIP as u64;
        }
        let (meip, seip) = bus.plic.hart_eip(self.hart_id);
        if meip {
            hw_mip |= MIP_MEIP as u64;
        }
        self.csr.hw_seip = seip;
        self.csr.mip = (self.csr.mip & ((1 << 1) | (1 << 5) | (1 << 9)))
            | (hw_mip & !((1 << 1) | (1 << 5) | (1 << 9)))
            | (hw_mip & ((1 << 3) | (1 << 7) | (1 << 11)));
        if (self.csr.menvcfg & MENVCFG_STCE) != 0 {
            if (hw_mip & (MIP_STIP as u64)) != 0 {
                self.csr.mip |= MIP_STIP as u64;
            } else {
                self.csr.mip &= !(MIP_STIP as u64);
            }
        }
        if (hw_mip & (MIP_SSIP as u64)) != 0 {
            self.csr.mip |= MIP_SSIP as u64;
        }
    }

    fn check_pending_interrupt(&mut self, bus: &mut Bus) -> Option<Trap64> {
        if self.poll_tick == 0 {
            bus.sync_irqs(true);
        }
        self.refresh_hw_mip(bus);
        let active = self.csr.effective_mip() & self.csr.mie;
        if active == 0 {
            return None;
        }
        self.wfi = false;

        let pick = |mask: u64| -> Option<Trap64> {
            if (mask & (MIP_MEIP as u64)) != 0 {
                Some(Trap64::MachineExternalInterrupt)
            } else if (mask & (MIP_MSIP as u64)) != 0 {
                Some(Trap64::MachineSoftwareInterrupt)
            } else if (mask & (MIP_MTIP as u64)) != 0 {
                Some(Trap64::MachineTimerInterrupt)
            } else if (mask & (MIP_SEIP as u64)) != 0 {
                Some(Trap64::SupervisorExternalInterrupt)
            } else if (mask & (MIP_SSIP as u64)) != 0 {
                Some(Trap64::SupervisorSoftwareInterrupt)
            } else if (mask & (MIP_STIP as u64)) != 0 {
                Some(Trap64::SupervisorTimerInterrupt)
            } else {
                None
            }
        };

        let m_pend = active & !self.csr.mideleg;
        if (self.priv_mode < PRIV_MACHINE || (self.csr.mstatus & MSTATUS_MIE) != 0) && m_pend != 0 {
            return pick(m_pend);
        }
        let s_pend = active & self.csr.mideleg;
        let s_en = self.priv_mode < PRIV_SUPERVISOR
            || (self.priv_mode == PRIV_SUPERVISOR && (self.csr.mstatus & MSTATUS_SIE) != 0);
        if s_en && s_pend != 0 {
            return pick(s_pend);
        }
        None
    }

    fn take_trap(&mut self, trap: Trap64, current_pc: u64) {
        self.trap_count = self.trap_count.wrapping_add(1);
        let cause = trap.mcause();
        let code = cause & 0xFFF;
        let is_int = trap.is_interrupt();
        let deleg = if self.priv_mode < PRIV_MACHINE {
            let mask = if is_int {
                self.csr.mideleg
            } else {
                self.csr.medeleg
            };
            code < 64 && ((mask >> code) & 1) != 0
        } else {
            false
        };

        let ialign_mask = if (self.csr.misa & MISA_BIT_C) != 0 {
            !0x1u64
        } else {
            !0x3u64
        };
        if deleg {
            self.csr.sepc = current_pc & ialign_mask;
            self.csr.scause = cause;
            self.csr.stval = trap.mtval();
            let sie = (self.csr.mstatus & MSTATUS_SIE) != 0;
            self.csr.mstatus = (self.csr.mstatus & !(MSTATUS_SIE | MSTATUS_SPIE | MSTATUS_SPP))
                | if sie { MSTATUS_SPIE } else { 0 }
                | if self.priv_mode == PRIV_SUPERVISOR {
                    MSTATUS_SPP
                } else {
                    0
                };
            self.priv_mode = PRIV_SUPERVISOR;
            let base = self.csr.stvec & !0x3;
            let mode = self.csr.stvec & 0x3;
            self.pc = if mode == 1 && is_int {
                base.wrapping_add(code * 4)
            } else {
                base
            };
        } else {
            self.csr.mepc = current_pc & ialign_mask;
            self.csr.mcause = cause;
            self.csr.mtval = trap.mtval();
            let mie = (self.csr.mstatus & MSTATUS_MIE) != 0;
            self.csr.mstatus = (self.csr.mstatus
                & !(MSTATUS_MIE | MSTATUS_MPIE | MSTATUS_MPP_MASK))
                | if mie { MSTATUS_MPIE } else { 0 }
                | ((self.priv_mode as u64) << 11);
            self.priv_mode = PRIV_MACHINE;
            let base = self.csr.mtvec & !0x3;
            let mode = self.csr.mtvec & 0x3;
            self.pc = if mode == 1 && is_int {
                base.wrapping_add(code * 4)
            } else {
                base
            };
        }
        self.wfi = false;
        self.reservation = None;
    }

    pub fn step_with(&mut self, bus: &mut Bus, advance_time: bool) {
        if self.halted {
            return;
        }
        self.poll_tick = self.poll_tick.wrapping_add(1);
        bus.active_hart = self.hart_id;

        if advance_time {
            if (self.csr.mcountinhibit & 0x1) == 0 {
                self.csr.mcycle = self.csr.mcycle.wrapping_add(1);
            }
            bus.clint.tick(1);
            self.csr.clint_mtime = bus.clint.mtime;
        } else {
            self.csr.clint_mtime = bus.clint.mtime;
        }

        if let Some(irq) = self.check_pending_interrupt(bus) {
            self.take_trap(irq, self.pc);
            bus.clear_hart_reservation64(self.hart_id);
            return;
        }
        if self.wfi {
            return;
        }

        let cur_pc = self.pc;
        let cached_opt = if !self.no_cache {
            let slot = ((cur_pc >> 1) as usize) & ICACHE_MASK;
            let c = self.icache[slot];
            if c.tag_pa == cur_pc
                && c.global_gen == bus.block_global_gen
                && !Mmu64::is_active(
                    AccessType::Fetch,
                    self.priv_mode,
                    self.csr.mstatus,
                    self.csr.satp,
                )
                && (!self.csr.pmp.is_active()
                    || self.csr.pmp.check_u64(
                        cur_pc,
                        c.len as u64,
                        AccessType::Fetch,
                        self.priv_mode,
                    ))
            {
                let p_ok = cur_pc.checked_sub(RAM_BASE as u64).is_some_and(|off| {
                    let pidx = (off >> 12) as usize;
                    bus.block_page_gen.get(pidx).copied().unwrap_or(0) == c.page_gen
                });
                if p_ok {
                    Some((c.ir, c.len, c.op))
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let (ir, len, op) = if let Some(hit) = cached_opt {
            hit
        } else {
            let (pa, ir, len) = match self.fetch_inst(bus, cur_pc) {
                Ok(v) => v,
                Err(t) => {
                    self.take_trap(t, cur_pc);
                    return;
                }
            };
            let op = self.decode_inst(ir, len);
            if !self.no_cache
                && !Mmu64::is_active(
                    AccessType::Fetch,
                    self.priv_mode,
                    self.csr.mstatus,
                    self.csr.satp,
                )
                && (cur_pc & 0xFFF) + (len as u64) <= 4096
            {
                if let Some(off) = pa.checked_sub(RAM_BASE as u64) {
                    let pidx = (off >> 12) as usize;
                    if let Some(&pg) = bus.block_page_gen.get(pidx) {
                        bus.mark_code_page_u64(pa);
                        let slot = ((cur_pc >> 1) as usize) & ICACHE_MASK;
                        self.icache[slot] = CachedInst64 {
                            tag_pa: cur_pc,
                            page_gen: pg,
                            global_gen: bus.block_global_gen,
                            ir,
                            len,
                            op,
                        };
                    }
                }
            }
            (ir, len, op)
        };

        if self.trace {
            let txt = if len == 2 {
                rvc::expand64(
                    ir as u16,
                    (self.csr.misa & MISA_BIT_F) != 0,
                    (self.csr.misa & MISA_BIT_D) != 0,
                )
                .map(|w| crate::disasm::disassemble64(w, cur_pc))
                .unwrap_or_else(|| format!("c.illegal {ir:#06x}"))
            } else {
                crate::disasm::disassemble64(ir, cur_pc)
            };
            eprintln!("[rv64] {cur_pc:#018x}: {txt}");
        }

        let retired = match self.execute_op(bus, op, ir, len as u64) {
            Ok(next_pc) => {
                if let Some(prof) = &mut self.profiler {
                    prof.record(cur_pc, prof_flow64(op, next_pc));
                }
                self.pc = next_pc;
                true
            }
            Err(trap) => {
                self.take_trap(trap, cur_pc);
                bus.clear_hart_reservation64(self.hart_id);
                false
            }
        };
        if bus.dma_touched {
            self.reservation = None;
            bus.dma_touched = false;
        }
        if retired && (self.csr.mcountinhibit & 0x4) == 0 {
            self.csr.minstret = self.csr.minstret.wrapping_add(1);
        }
        if bus.syscon_action.is_some() {
            self.halted = true;
        }
    }

    pub fn step_block_batch(
        &mut self,
        bus: &mut Bus,
        max_steps: usize,
        advance_time: bool,
    ) -> usize {
        if max_steps == 0
            || self.halted
            || self.wfi
            || self.no_cache
            || self.trace
            || !self.watchpoints.is_empty()
            || (self.csr.mcountinhibit & 0x5) != 0
            || self.break_on_ebreak
        {
            return 0;
        }
        bus.active_hart = self.hart_id;
        if self.check_pending_interrupt(bus).is_some() {
            return 0;
        }
        let poll_stride = if bus.virtio_net.mmio.status != 0 || bus.rtc.alarm_armed {
            512
        } else {
            4096
        };
        let mut budget = max_steps.min(poll_stride);
        if advance_time && self.csr.mie != 0 {
            if (self.csr.mie & (crate::csr::MIP_MTIP as u64)) != 0 {
                let cmp = bus.clint.mtimecmps[self.hart_id];
                if bus.clint.mtime < cmp {
                    let gap = (cmp - bus.clint.mtime).min(budget as u64) as usize;
                    budget = budget.min(gap.max(1));
                }
            }
            if (self.csr.mie & (crate::csr::MIP_STIP as u64)) != 0
                && (self.csr.menvcfg & crate::csr64::MENVCFG_STCE) != 0
            {
                let scmp = self.csr.stimecmp;
                if bus.clint.mtime < scmp {
                    let gap = (scmp - bus.clint.mtime).min(budget as u64) as usize;
                    budget = budget.min(gap.max(1));
                }
            }
        }
        if budget < 2 {
            return 0;
        }

        let mut executed = 0usize;
        let isa_flags = self.isa_flags();
        let ialign_mask = if (isa_flags & 1) != 0 {
            !0x1u64
        } else {
            !0x3u64
        };
        if (self.pc & !ialign_mask) != 0 {
            return 0;
        }
        let mut page_va = self.pc & !0xFFF;
        let mut page_pa = match self.fetch_checked(bus, self.pc, false) {
            Ok(pa) => pa & !0xFFF,
            Err(_) => return 0,
        };
        if self.csr.pmp.is_active()
            && !self
                .csr
                .pmp
                .check_u64(page_pa, 4096, AccessType::Fetch, self.priv_mode)
        {
            return 0;
        }
        let mut page_idx = match page_pa.checked_sub(RAM_BASE as u64) {
            Some(off) if (off as usize) < bus.ram.len() => (off >> 12) as usize,
            _ => return 0,
        };
        let mut page_gen = bus.block_page_gen[page_idx];
        let global_gen = bus.block_global_gen;

        while executed < budget
            && !self.halted
            && !self.wfi
            && bus.tohost_value64.is_none()
            && bus.syscon_action.is_none()
        {
            let pc = self.pc;
            if (pc & !ialign_mask) != 0 {
                break;
            }
            if (pc & !0xFFF) != page_va {
                page_va = pc & !0xFFF;
                let Ok(pa) = self.fetch_checked(bus, pc, false) else {
                    break;
                };
                page_pa = pa & !0xFFF;
                if self.csr.pmp.is_active()
                    && !self
                        .csr
                        .pmp
                        .check_u64(page_pa, 4096, AccessType::Fetch, self.priv_mode)
                {
                    break;
                }
                match page_pa.checked_sub(RAM_BASE as u64) {
                    Some(off) if (off as usize) < bus.ram.len() => {
                        page_idx = (off >> 12) as usize;
                        page_gen = bus.block_page_gen[page_idx];
                    }
                    _ => break,
                }
            }
            if bus.block_global_gen != global_gen || bus.block_page_gen[page_idx] != page_gen {
                break;
            }
            let pa = page_pa | (pc & 0xFFF);
            let slot = ((pa >> 1) as usize) & BLOCK_CACHE_MASK;
            let hit = {
                let blk = &self.block_cache[slot];
                blk.tag_pa == pa
                    && blk.global_gen == global_gen
                    && blk.page_gen == page_gen
                    && blk.isa_flags == isa_flags
                    && blk.len > 0
            };
            if !hit && !self.fill_block64(bus, slot, pa, page_gen, global_gen, isa_flags) {
                break;
            }
            #[cfg(all(feature = "jit", target_arch = "x86_64"))]
            if self.profiler.is_none()
                && self.cmp_log.is_none()
                && (budget - executed) >= (self.block_cache[slot].len as usize)
            {
                let compiled = self.jit64.get_or_compile(slot, &self.block_cache[slot]);
                if let Some(func) = compiled {
                    let mmu_ptr = &mut self.mmu as *mut Mmu64;
                    let (mmu_load_active, canon_load, load_prefix, load_tlb) = unsafe {
                        (*mmu_ptr).jit_tlb_meta(
                            AccessType::Load,
                            self.priv_mode,
                            self.csr.mstatus,
                            self.csr.satp,
                        )
                    };
                    let (mmu_store_active, canon_store, store_prefix, store_tlb) = unsafe {
                        (*mmu_ptr).jit_tlb_meta(
                            AccessType::Store,
                            self.priv_mode,
                            self.csr.mstatus,
                            self.csr.satp,
                        )
                    };
                    let (mmu_fetch_active, canon_fetch, fetch_prefix, fetch_tlb) = unsafe {
                        (*mmu_ptr).jit_tlb_meta(
                            AccessType::Fetch,
                            self.priv_mode,
                            self.csr.mstatus,
                            self.csr.satp,
                        )
                    };
                    let ram_ptr = bus.ram.as_mut_ptr();
                    let ram_len = bus.ram.len();
                    let dirty_ptr = bus.dirty_bitmap.as_mut_ptr();
                    let canon_shift = canon_load.max(canon_store).max(canon_fetch);
                    let (cov_bitmap, cov_prev_loc, cov_unique_edges, cov_total_edges) =
                        if let Some(cov) = self.coverage.as_mut() {
                            (
                                cov.bitmap.as_mut_ptr(),
                                &mut cov.prev_loc as *mut u32,
                                &mut cov.unique_edges as *mut usize,
                                &mut cov.total_edges as *mut u64,
                            )
                        } else {
                            (
                                std::ptr::null_mut(),
                                std::ptr::null_mut(),
                                std::ptr::null_mut(),
                                std::ptr::null_mut(),
                            )
                        };
                    let mut host64 = crate::jit64::JitHost64 {
                        mmu: mmu_ptr,
                        ram_ptr,
                        ram_len,
                        dirty_bitmap: dirty_ptr,
                        dirty_tracking: bus.dirty_tracking as u8,
                        pmp: &self.csr.pmp as *const crate::pmp::Pmp,
                        priv_mode: self.priv_mode,
                        mstatus: self.csr.mstatus,
                        satp: self.csr.satp,
                    };
                    let mut jctx = crate::jit64::Jit64Ctx {
                        regs: self.regs.as_mut_ptr(),
                        ram_base: ram_ptr,
                        code_bitmap: bus.code_page_bitmap.as_ptr(),
                        dirty_bitmap: dirty_ptr,
                        load_tlb,
                        store_tlb,
                        fetch_tlb,
                        entries: self.jit64.entries.as_ptr(),
                        page_gen_ptr: &bus.block_page_gen[page_idx] as *const u32,
                        page_gen_base: bus.block_page_gen.as_ptr(),
                        ram_limit: ram_len as u64,
                        pc: self.pc,
                        page_va,
                        page_pa,
                        load_prefix,
                        store_prefix,
                        fetch_prefix,
                        tlb_host: &mut host64 as *mut crate::jit64::JitHost64 as *mut u8,
                        tlb_refill: crate::jit64::jit_tlb_refill64 as *const () as usize,
                        executed: 0,
                        budget: (budget - executed) as u32,
                        expected_page_gen: page_gen,
                        expected_epoch: global_gen,
                        mmu_load_active: mmu_load_active as u8,
                        mmu_store_active: mmu_store_active as u8,
                        mmu_fetch_active: mmu_fetch_active as u8,
                        strict_align: bus.strict_align as u8,
                        dirty_tracking: bus.dirty_tracking as u8,
                        slow_store: (bus.tohost_addr64.is_some()
                            || bus.tohost_addr.is_some()
                            || bus.smp_res64_mask != 0
                            || bus.smp_res_mask != 0) as u8,
                        pmp_bare_active: self.csr.pmp.is_active() as u8,
                        isa_flags,
                        canon_shift,
                        enable_b: self.enable_b as u8,
                        enable_zicond: self.enable_zicond as u8,
                        _pad: [0; 5],
                        cov_bitmap,
                        cov_prev_loc,
                        cov_unique_edges,
                        cov_total_edges,
                    };
                    // SAFETY: `func` was emitted into W^X slab matching `Jit64Ctx` layout & Sv39/48 checks.
                    let exit_idx = unsafe { func(&mut jctx) };
                    self.pc = jctx.pc;
                    page_va = jctx.page_va;
                    page_pa = jctx.page_pa;
                    page_idx = (page_pa.wrapping_sub(RAM_BASE as u64) >> 12) as usize;
                    page_gen = jctx.expected_page_gen;
                    executed += jctx.executed as usize;
                    self.jit64.jit_execs += jctx.executed as u64;
                    if exit_idx != u32::MAX {
                        self.jit64.jit_bailouts += 1;
                        let cur_pc = self.pc;
                        match self.fetch_inst(bus, cur_pc) {
                            Ok((_fpa, ir, len)) => {
                                let op = self.decode_inst(ir, len);
                                match self.execute_op(bus, op, ir, len as u64) {
                                    Ok(next_pc) => {
                                        self.pc = next_pc;
                                        executed += 1;
                                    }
                                    Err(trap) => {
                                        self.take_trap(trap, cur_pc);
                                        bus.clear_hart_reservation64(self.hart_id);
                                    }
                                }
                            }
                            Err(trap) => {
                                self.take_trap(trap, cur_pc);
                                bus.clear_hart_reservation64(self.hart_id);
                            }
                        }
                        break;
                    }
                    if self.halted
                        || self.wfi
                        || bus.tohost_value64.is_some()
                        || bus.syscon_action.is_some()
                        || executed >= budget
                    {
                        break;
                    }
                    continue;
                }
            }
            let count = (self.block_cache[slot].len as usize).min(budget - executed);
            let has_store = self.block_cache[slot].has_store;
            let mut trapped = false;
            for i in 0..count {
                let ci = self.block_cache[slot].insts[i];
                let cur_pc = self.pc;
                match self.execute_op(bus, ci.op, ci.ir, ci.len as u64) {
                    Ok(next_pc) => {
                        if let Some(prof) = &mut self.profiler {
                            prof.record(cur_pc, prof_flow64(ci.op, next_pc));
                        }
                        self.pc = next_pc;
                        executed += 1;
                    }
                    Err(trap) => {
                        self.take_trap(trap, cur_pc);
                        bus.clear_hart_reservation64(self.hart_id);
                        trapped = true;
                        break;
                    }
                }
                if self.halted
                    || self.wfi
                    || bus.tohost_value64.is_some()
                    || bus.syscon_action.is_some()
                {
                    break;
                }
                if has_store
                    && (bus.block_global_gen != global_gen
                        || bus.block_page_gen[page_idx] != page_gen)
                {
                    break;
                }
            }
            if trapped
                || (has_store
                    && (bus.block_global_gen != global_gen
                        || bus.block_page_gen[page_idx] != page_gen))
            {
                break;
            }
        }

        if bus.dma_touched {
            self.reservation = None;
            bus.dma_touched = false;
        }
        if bus.syscon_action.is_some() {
            self.halted = true;
        }
        if executed > 0 {
            let ex = executed as u64;
            let next_poll = (self.poll_tick as usize).saturating_add(executed);
            if next_poll >= 256 {
                bus.sync_irqs(true);
                self.poll_tick = 255;
            } else {
                self.poll_tick = next_poll as u8;
            }
            self.csr.minstret = self.csr.minstret.wrapping_add(ex);
            if advance_time {
                if (self.csr.mcountinhibit & 0x1) == 0 {
                    self.csr.mcycle = self.csr.mcycle.wrapping_add(ex);
                }
                bus.clint.tick(ex);
                if executed >= 256 {
                    bus.sync_irqs(true);
                    self.poll_tick = 255;
                }
                self.csr.clint_mtime = bus.clint.mtime;
            }
        }
        executed
    }

    fn fill_block64(
        &mut self,
        bus: &mut Bus,
        slot: usize,
        start_pa: u64,
        page_gen: u32,
        global_gen: u32,
        isa_flags: u8,
    ) -> bool {
        let rvc_on = (isa_flags & 1) != 0;
        let page_off_start = (start_pa & 0xFFF) as usize;
        let Some(ram_start) = bus.ram_offset_u64(start_pa, 2) else {
            return false;
        };
        let max_page_rem = (4096 - page_off_start).min(bus.ram.len() - ram_start);
        if max_page_rem < 2 {
            return false;
        }
        bus.mark_code_page_u64(start_pa);
        let blk = &mut self.block_cache[slot];
        blk.len = 0;
        blk.has_store = false;
        let mut cursor = 0usize;

        while (blk.len as usize) < BLOCK_MAX_LEN && cursor + 2 <= max_page_rem {
            let half0 =
                u16::from_le_bytes([bus.ram[ram_start + cursor], bus.ram[ram_start + cursor + 1]]);
            let (ir, len) = if rvc_on && (half0 & 0x3) != 0x3 {
                (half0 as u32, 2u8)
            } else {
                if !rvc_on && ((page_off_start + cursor) & 3) != 0 {
                    break;
                }
                if cursor + 4 > max_page_rem {
                    break;
                }
                let word = u32::from_le_bytes(
                    bus.ram[ram_start + cursor..ram_start + cursor + 4]
                        .try_into()
                        .unwrap(),
                );
                (word, 4u8)
            };
            let op = Self::decode_inst_flags(ir, len, isa_flags);
            if matches!(
                op,
                DecodedOp64::Illegal
                    | DecodedOp64::System { .. }
                    | DecodedOp64::FenceI
                    | DecodedOp64::Amo { .. }
            ) {
                break;
            }
            if matches!(op, DecodedOp64::Store { .. } | DecodedOp64::FpStore { .. }) {
                blk.has_store = true;
            }
            let idx = blk.len as usize;
            blk.insts[idx] = CachedBlockInst64 { ir, len, op };
            blk.len += 1;
            cursor += len as usize;
            if matches!(
                op,
                DecodedOp64::Jal { .. } | DecodedOp64::Jalr { .. } | DecodedOp64::Branch { .. }
            ) {
                break;
            }
        }

        if blk.len == 0 {
            return false;
        }
        blk.tag_pa = start_pa;
        blk.page_gen = page_gen;
        blk.global_gen = global_gen;
        blk.byte_len = cursor as u16;
        blk.isa_flags = isa_flags;
        true
    }

    fn execute_op(
        &mut self,
        bus: &mut Bus,
        op: DecodedOp64,
        ir: u32,
        inst_len: u64,
    ) -> Result<u64, Trap64> {
        let next_pc = self.pc.wrapping_add(inst_len);
        match op {
            DecodedOp64::Lui { rd, imm } => {
                self.set_reg(rd as usize, imm);
                Ok(next_pc)
            }
            DecodedOp64::Auipc { rd, imm } => {
                self.set_reg(rd as usize, self.pc.wrapping_add(imm));
                Ok(next_pc)
            }
            DecodedOp64::Jal { rd, offset } => {
                let target = self.pc.wrapping_add(offset);
                if (self.csr.misa & MISA_BIT_C) == 0 && (target & 2) != 0 {
                    return Err(Trap64::InstructionAddressMisaligned(target));
                }
                self.set_reg(rd as usize, next_pc);
                self.record_cov(target);
                Ok(target)
            }
            DecodedOp64::Jalr { rd, rs1, offset } => {
                let target = self.reg(rs1 as usize).wrapping_add(offset) & !1;
                if (self.csr.misa & MISA_BIT_C) == 0 && (target & 2) != 0 {
                    return Err(Trap64::InstructionAddressMisaligned(target));
                }
                self.set_reg(rd as usize, next_pc);
                self.record_cov(target);
                Ok(target)
            }
            DecodedOp64::Branch {
                f3,
                rs1,
                rs2,
                offset,
            } => {
                let a = self.reg(rs1 as usize);
                let b = self.reg(rs2 as usize);
                let taken = match f3 {
                    0 => a == b,
                    1 => a != b,
                    4 => (a as i64) < (b as i64),
                    5 => (a as i64) >= (b as i64),
                    6 => a < b,
                    7 => a >= b,
                    _ => return Err(Trap64::IllegalInstruction(ir as u64)),
                };
                if let Some(cmp) = &mut self.cmp_log {
                    let cop = match f3 {
                        0 => CmpOp::Eq,
                        1 => CmpOp::Ne,
                        4 => CmpOp::LtS,
                        5 => CmpOp::GeS,
                        6 => CmpOp::LtU,
                        _ => CmpOp::GeU,
                    };
                    cmp.record(
                        ((self.pc >> 32) as u32) ^ (self.pc as u32),
                        cop,
                        a as u32,
                        b as u32,
                        taken,
                    );
                }
                let dst = if taken {
                    let t = self.pc.wrapping_add(offset);
                    if (self.csr.misa & MISA_BIT_C) == 0 && (t & 2) != 0 {
                        return Err(Trap64::InstructionAddressMisaligned(t));
                    }
                    t
                } else {
                    next_pc
                };
                self.record_cov(dst);
                Ok(dst)
            }
            DecodedOp64::Load {
                f3,
                rd,
                rs1,
                offset,
            } => {
                let va = self.reg(rs1 as usize).wrapping_add(offset);
                let size = match f3 {
                    0 | 4 => 1,
                    1 | 5 => 2,
                    2 | 6 => 4,
                    3 => 8,
                    _ => return Err(Trap64::IllegalInstruction(ir as u64)),
                };
                self.check_watchpoint(va, size, 0x2);
                let val = match f3 {
                    0 => {
                        let pa = self.translate_data(bus, va, AccessType::Load, 1)?;
                        (bus.read8_u64(pa)? as i8) as i64 as u64
                    }
                    1 => {
                        let v = self.read_mem16(bus, va)?;
                        (v as i16) as i64 as u64
                    }
                    2 => {
                        let v = self.read_mem32(bus, va)?;
                        (v as i32) as i64 as u64
                    }
                    3 => self.read_mem64(bus, va)?,
                    4 => {
                        let pa = self.translate_data(bus, va, AccessType::Load, 1)?;
                        bus.read8_u64(pa)? as u64
                    }
                    5 => self.read_mem16(bus, va)? as u64,
                    6 => self.read_mem32(bus, va)? as u64,
                    _ => return Err(Trap64::IllegalInstruction(ir as u64)),
                };
                self.set_reg(rd as usize, val);
                Ok(next_pc)
            }
            DecodedOp64::Store {
                f3,
                rs1,
                rs2,
                offset,
            } => {
                let va = self.reg(rs1 as usize).wrapping_add(offset);
                let val = self.reg(rs2 as usize);
                let size = 1u64 << f3;
                self.check_watchpoint(va, size, 0x1);
                match f3 {
                    0 => {
                        let pa = self.translate_data(bus, va, AccessType::Store, 1)?;
                        bus.write8_u64(pa, val as u8)?;
                    }
                    1 => self.write_mem16(bus, va, val as u16)?,
                    2 => self.write_mem32(bus, va, val as u32)?,
                    3 => self.write_mem64(bus, va, val)?,
                    _ => return Err(Trap64::IllegalInstruction(ir as u64)),
                }
                Ok(next_pc)
            }
            DecodedOp64::OpImm {
                f3,
                f6,
                f12,
                rd,
                rs1,
                imm,
                shamt,
            } => {
                let a = self.reg(rs1 as usize);
                let res = match f3 {
                    0 => a.wrapping_add(imm),
                    2 => u64::from((a as i64) < (imm as i64)),
                    3 => u64::from(a < imm),
                    4 => a ^ imm,
                    6 => a | imm,
                    7 => a & imm,
                    1 if f6 == 0x00 => a << shamt,
                    1 if self.enable_b && f12 == 0x600 => a.leading_zeros() as u64,
                    1 if self.enable_b && f12 == 0x601 => a.trailing_zeros() as u64,
                    1 if self.enable_b && f12 == 0x602 => a.count_ones() as u64,
                    1 if self.enable_b && f12 == 0x604 => (a as i8) as i64 as u64,
                    1 if self.enable_b && f12 == 0x605 => (a as i16) as i64 as u64,
                    1 if self.enable_b && f6 == 0x0A => a | (1u64 << shamt), // bseti
                    1 if self.enable_b && f6 == 0x12 => a & !(1u64 << shamt), // bclri
                    1 if self.enable_b && f6 == 0x1A => a ^ (1u64 << shamt), // binvi
                    5 if f6 == 0x00 => a >> shamt,
                    5 if f6 == 0x10 => ((a as i64) >> shamt) as u64,
                    5 if self.enable_b && f6 == 0x18 => a.rotate_right(shamt), // rori
                    5 if self.enable_b && f6 == 0x12 => (a >> shamt) & 1,      // bexti
                    5 if self.enable_b && f12 == 0x287 => orc_b64(a),
                    5 if self.enable_b && f12 == 0x6B8 => a.swap_bytes(),
                    _ => return Err(Trap64::IllegalInstruction(ir as u64)),
                };
                self.set_reg(rd as usize, res);
                Ok(next_pc)
            }
            DecodedOp64::OpImm32 {
                f3,
                f6,
                f12,
                rd,
                rs1,
                imm,
                shamt,
            } => {
                let a = self.reg(rs1 as usize) as u32;
                let f7 = f12 >> 5;
                let res = match f3 {
                    0 => sext32(a.wrapping_add(imm as u32)),
                    1 if f7 == 0x00 => sext32(a << shamt),
                    1 if self.enable_b && f6 == 0x02 => {
                        (a as u64) << (f12 & 0x3F) // slli.uw
                    }
                    1 if self.enable_b && f12 == 0x600 => a.leading_zeros() as u64, // clzw
                    1 if self.enable_b && f12 == 0x601 => a.trailing_zeros() as u64, // ctzw
                    1 if self.enable_b && f12 == 0x602 => a.count_ones() as u64,    // cpopw
                    5 if f7 == 0x00 => sext32(a >> shamt),
                    5 if f7 == 0x20 => sext32(((a as i32) >> shamt) as u32),
                    5 if self.enable_b && f7 == 0x30 => sext32(a.rotate_right(shamt)), // roriw
                    _ => return Err(Trap64::IllegalInstruction(ir as u64)),
                };
                self.set_reg(rd as usize, res);
                Ok(next_pc)
            }
            DecodedOp64::Op {
                f3,
                f7,
                rd,
                rs1,
                rs2,
            } => {
                let a = self.reg(rs1 as usize);
                let b = self.reg(rs2 as usize);
                let res = match (f7, f3) {
                    (0x00, 0) => a.wrapping_add(b),
                    (0x20, 0) => a.wrapping_sub(b),
                    (0x00, 1) => a << (b & 63),
                    (0x00, 2) => u64::from((a as i64) < (b as i64)),
                    (0x00, 3) => u64::from(a < b),
                    (0x00, 4) => a ^ b,
                    (0x00, 5) => a >> (b & 63),
                    (0x20, 5) => ((a as i64) >> (b & 63)) as u64,
                    (0x00, 6) => a | b,
                    (0x00, 7) => a & b,
                    (0x01, 0) => a.wrapping_mul(b),
                    (0x01, 1) => {
                        ((((a as i64) as i128).wrapping_mul((b as i64) as i128)) >> 64) as u64
                    }
                    (0x01, 2) => {
                        ((((a as i64) as i128).wrapping_mul(b as u128 as i128)) >> 64) as u64
                    }
                    (0x01, 3) => (((a as u128).wrapping_mul(b as u128)) >> 64) as u64,
                    (0x01, 4) => {
                        let s1 = a as i64;
                        let s2 = b as i64;
                        if s2 == 0 {
                            u64::MAX
                        } else if s1 == i64::MIN && s2 == -1 {
                            i64::MIN as u64
                        } else {
                            s1.wrapping_div(s2) as u64
                        }
                    }
                    (0x01, 5) => a.checked_div(b).unwrap_or(u64::MAX),
                    (0x01, 6) => {
                        let s1 = a as i64;
                        let s2 = b as i64;
                        if s2 == 0 {
                            a
                        } else if s1 == i64::MIN && s2 == -1 {
                            0
                        } else {
                            s1.wrapping_rem(s2) as u64
                        }
                    }
                    (0x01, 7) => {
                        if b == 0 {
                            a
                        } else {
                            a % b
                        }
                    }
                    (0x10, 2) if self.enable_b => (a << 1).wrapping_add(b),
                    (0x10, 4) if self.enable_b => (a << 2).wrapping_add(b),
                    (0x10, 6) if self.enable_b => (a << 3).wrapping_add(b),
                    (0x20, 7) if self.enable_b => a & !b,
                    (0x20, 6) if self.enable_b => a | !b,
                    (0x20, 4) if self.enable_b => !(a ^ b),
                    (0x05, 4) if self.enable_b => (a as i64).min(b as i64) as u64,
                    (0x05, 5) if self.enable_b => a.min(b),
                    (0x05, 6) if self.enable_b => (a as i64).max(b as i64) as u64,
                    (0x05, 7) if self.enable_b => a.max(b),
                    (0x30, 1) if self.enable_b => a.rotate_left((b & 63) as u32),
                    (0x30, 5) if self.enable_b => a.rotate_right((b & 63) as u32),
                    (0x24, 1) if self.enable_b => a & !(1u64 << (b & 63)),
                    (0x24, 5) if self.enable_b => (a >> (b & 63)) & 1,
                    (0x34, 1) if self.enable_b => a ^ (1u64 << (b & 63)),
                    (0x14, 1) if self.enable_b => a | (1u64 << (b & 63)),
                    (0x07, 5) if self.enable_zicond => {
                        if b == 0 {
                            0
                        } else {
                            a
                        }
                    }
                    (0x07, 7) if self.enable_zicond => {
                        if b != 0 {
                            0
                        } else {
                            a
                        }
                    }
                    _ => return Err(Trap64::IllegalInstruction(ir as u64)),
                };
                self.set_reg(rd as usize, res);
                Ok(next_pc)
            }
            DecodedOp64::Op32 {
                f3,
                f7,
                rd,
                rs1,
                rs2,
            } => {
                let a = self.reg(rs1 as usize) as u32;
                let b = self.reg(rs2 as usize) as u32;
                let b64 = self.reg(rs2 as usize);
                let res = match (f7, f3) {
                    (0x00, 0) => sext32(a.wrapping_add(b)),
                    (0x20, 0) => sext32(a.wrapping_sub(b)),
                    (0x00, 1) => sext32(a << (b & 31)),
                    (0x00, 5) => sext32(a >> (b & 31)),
                    (0x20, 5) => sext32(((a as i32) >> (b & 31)) as u32),
                    (0x01, 0) => sext32(a.wrapping_mul(b)),
                    (0x01, 4) => {
                        let s1 = a as i32;
                        let s2 = b as i32;
                        sext32(if s2 == 0 {
                            u32::MAX
                        } else if s1 == i32::MIN && s2 == -1 {
                            i32::MIN as u32
                        } else {
                            s1.wrapping_div(s2) as u32
                        })
                    }
                    (0x01, 5) => sext32(a.checked_div(b).unwrap_or(u32::MAX)),
                    (0x01, 6) => {
                        let s1 = a as i32;
                        let s2 = b as i32;
                        sext32(if s2 == 0 {
                            a
                        } else if s1 == i32::MIN && s2 == -1 {
                            0
                        } else {
                            s1.wrapping_rem(s2) as u32
                        })
                    }
                    (0x01, 7) => sext32(if b == 0 { a } else { a % b }),
                    (0x04, 0) if self.enable_b => (a as u64).wrapping_add(b64), // add.uw
                    (0x04, 4) if self.enable_b && rs2 == 0 => (a & 0xFFFF) as u64, // zext.h (RV64)
                    (0x10, 2) if self.enable_b => ((a as u64) << 1).wrapping_add(b64), // sh1add.uw
                    (0x10, 4) if self.enable_b => ((a as u64) << 2).wrapping_add(b64), // sh2add.uw
                    (0x10, 6) if self.enable_b => ((a as u64) << 3).wrapping_add(b64), // sh3add.uw
                    (0x30, 1) if self.enable_b => sext32(a.rotate_left(b & 31)),
                    (0x30, 5) if self.enable_b => sext32(a.rotate_right(b & 31)),
                    _ => return Err(Trap64::IllegalInstruction(ir as u64)),
                };
                self.set_reg(rd as usize, res);
                Ok(next_pc)
            }
            DecodedOp64::Fence => Ok(next_pc),
            DecodedOp64::FenceI => {
                self.invalidate_caches();
                bus.invalidate_icache_all();
                Ok(next_pc)
            }
            DecodedOp64::Amo {
                f3,
                f5,
                rd,
                rs1,
                rs2,
            } => {
                self.execute_amo(bus, f3, f5, rd, rs1, rs2, ir)?;
                Ok(next_pc)
            }
            DecodedOp64::System {
                ir,
                f3,
                rd,
                rs1,
                csr,
            } => self.execute_system(bus, ir, f3, rd, rs1, csr, next_pc),
            DecodedOp64::FpLoad {
                f3,
                rd,
                rs1,
                offset,
            } => {
                if !self.csr.fs_active() {
                    return Err(Trap64::IllegalInstruction(ir as u64));
                }
                let va = self.reg(rs1 as usize).wrapping_add(offset);
                let sz = if f3 == 2 { 4 } else { 8 };
                self.check_watchpoint(va, sz, 0x2);
                if f3 == 2 {
                    let w = self.read_mem32(bus, va)?;
                    self.set_fpreg_f32(rd as usize, w);
                } else {
                    let d = self.read_mem64(bus, va)?;
                    self.set_fpreg_f64(rd as usize, d);
                }
                Ok(next_pc)
            }
            DecodedOp64::FpStore {
                f3,
                rs1,
                rs2,
                offset,
            } => {
                if !self.csr.fs_active() {
                    return Err(Trap64::IllegalInstruction(ir as u64));
                }
                let va = self.reg(rs1 as usize).wrapping_add(offset);
                let sz = if f3 == 2 { 4 } else { 8 };
                self.check_watchpoint(va, sz, 0x1);
                let val = self.fpreg(rs2 as usize);
                if f3 == 2 {
                    self.write_mem32(bus, va, val as u32)?;
                } else {
                    self.write_mem64(bus, va, val)?;
                }
                Ok(next_pc)
            }
            DecodedOp64::FpFma {
                opcode,
                fmt,
                rd,
                rs1,
                rs2,
                rs3,
                rm,
            } => {
                self.execute_fma(fmt, opcode, rd, rs1, rs2, rs3, rm, ir)?;
                Ok(next_pc)
            }
            DecodedOp64::FpOp {
                f7,
                f3,
                rd,
                rs1,
                rs2,
            } => {
                self.execute_fpop(f7, f3, rd, rs1, rs2, ir)?;
                Ok(next_pc)
            }
            DecodedOp64::Illegal => Err(Trap64::IllegalInstruction(ir as u64)),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_amo(
        &mut self,
        bus: &mut Bus,
        f3: u8,
        f5: u8,
        rd: u8,
        rs1: u8,
        rs2: u8,
        ir: u32,
    ) -> Result<(), Trap64> {
        let va = self.reg(rs1 as usize);
        let align = if f3 == 2 { 3 } else { 7 };
        let is_lr = f5 == 0x02 && rs2 == 0;
        let is_sc = f5 == 0x03;
        let valid_amo = is_lr
            || is_sc
            || matches!(
                f5,
                0x00 | 0x01 | 0x04 | 0x08 | 0x0C | 0x10 | 0x14 | 0x18 | 0x1C
            );
        if !valid_amo {
            return Err(Trap64::IllegalInstruction(ir as u64));
        }

        if f3 == 2 {
            if (va & align) != 0 {
                if is_sc {
                    self.reservation = None;
                    bus.clear_hart_reservation64(self.hart_id);
                }
                return Err(if is_lr {
                    Trap64::LoadAddressMisaligned(va)
                } else {
                    Trap64::StoreAddressMisaligned(va)
                });
            }
            let acc = if is_lr {
                AccessType::Load
            } else {
                AccessType::Store
            };
            self.check_watchpoint(va, 4, if is_lr { 2 } else { 3 });
            let pa = self.translate_data(bus, va, acc, 4)?;
            if is_lr {
                let val = bus.read32_u64(pa)?;
                self.reservation = Some((pa, false));
                bus.set_hart_reservation64(self.hart_id, pa);
                self.set_reg(rd as usize, sext32(val));
                return Ok(());
            }
            if is_sc {
                let valid = self.reservation == Some((pa, false))
                    && bus.smp_reservations64[self.hart_id] == Some(pa);
                self.reservation = None;
                bus.clear_hart_reservation64(self.hart_id);
                if valid {
                    bus.write32_u64(pa, self.reg(rs2 as usize) as u32)?;
                    self.set_reg(rd as usize, 0);
                } else {
                    self.set_reg(rd as usize, 1);
                }
                return Ok(());
            }
            let old = bus
                .read32_u64(pa)
                .map_err(|_| Trap64::StoreAccessFault(va))?;
            let rhs = self.reg(rs2 as usize) as u32;
            let new_val = match f5 {
                0x01 => rhs,
                0x00 => old.wrapping_add(rhs),
                0x04 => old ^ rhs,
                0x0C => old & rhs,
                0x08 => old | rhs,
                0x10 => {
                    if (old as i32) < (rhs as i32) {
                        old
                    } else {
                        rhs
                    }
                }
                0x14 => {
                    if (old as i32) > (rhs as i32) {
                        old
                    } else {
                        rhs
                    }
                }
                0x18 => old.min(rhs),
                0x1C => old.max(rhs),
                _ => return Err(Trap64::IllegalInstruction(ir as u64)),
            };
            bus.write32_u64(pa, new_val)?;
            self.set_reg(rd as usize, sext32(old));
            Ok(())
        } else {
            if (va & align) != 0 {
                if is_sc {
                    self.reservation = None;
                    bus.clear_hart_reservation64(self.hart_id);
                }
                return Err(if is_lr {
                    Trap64::LoadAddressMisaligned(va)
                } else {
                    Trap64::StoreAddressMisaligned(va)
                });
            }
            let acc = if is_lr {
                AccessType::Load
            } else {
                AccessType::Store
            };
            self.check_watchpoint(va, 8, if is_lr { 2 } else { 3 });
            let pa = self.translate_data(bus, va, acc, 8)?;
            if is_lr {
                let val = bus.read64(pa)?;
                self.reservation = Some((pa, true));
                bus.set_hart_reservation64(self.hart_id, pa);
                self.set_reg(rd as usize, val);
                return Ok(());
            }
            if is_sc {
                let valid = self.reservation == Some((pa, true))
                    && bus.smp_reservations64[self.hart_id] == Some(pa);
                self.reservation = None;
                bus.clear_hart_reservation64(self.hart_id);
                if valid {
                    bus.write64(pa, self.reg(rs2 as usize))?;
                    self.set_reg(rd as usize, 0);
                } else {
                    self.set_reg(rd as usize, 1);
                }
                return Ok(());
            }
            let old = bus.read64(pa).map_err(|_| Trap64::StoreAccessFault(va))?;
            let rhs = self.reg(rs2 as usize);
            let new_val = match f5 {
                0x01 => rhs,
                0x00 => old.wrapping_add(rhs),
                0x04 => old ^ rhs,
                0x0C => old & rhs,
                0x08 => old | rhs,
                0x10 => {
                    if (old as i64) < (rhs as i64) {
                        old
                    } else {
                        rhs
                    }
                }
                0x14 => {
                    if (old as i64) > (rhs as i64) {
                        old
                    } else {
                        rhs
                    }
                }
                0x18 => old.min(rhs),
                0x1C => old.max(rhs),
                _ => return Err(Trap64::IllegalInstruction(ir as u64)),
            };
            bus.write64(pa, new_val)?;
            self.set_reg(rd as usize, old);
            Ok(())
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_system(
        &mut self,
        bus: &mut Bus,
        ir: u32,
        f3: u8,
        rd: u8,
        rs1: u8,
        csr: u32,
        next_pc: u64,
    ) -> Result<u64, Trap64> {
        if f3 == 0 {
            if (ir & 0xFE00_7FFF) == 0x1200_0073 {
                if self.priv_mode < PRIV_SUPERVISOR
                    || (self.priv_mode == PRIV_SUPERVISOR && (self.csr.mstatus & MSTATUS_TVM) != 0)
                {
                    return Err(Trap64::IllegalInstruction(ir as u64));
                }
                let va = if rs1 == 0 {
                    None
                } else {
                    Some(self.reg(rs1 as usize))
                };
                let rs2 = decode::rs2(ir) as usize;
                let asid = if rs2 == 0 {
                    None
                } else {
                    Some((self.reg(rs2) & 0xFFFF) as u16)
                };
                self.mmu.flush_sfence(va, asid);
                return Ok(next_pc);
            }
            return match ir {
                0x0000_0073 => match self.priv_mode {
                    PRIV_USER => Err(Trap64::EnvironmentCallFromUMode),
                    PRIV_SUPERVISOR => Err(Trap64::EnvironmentCallFromSMode),
                    _ => Err(Trap64::EnvironmentCallFromMMode),
                },
                0x0010_0073 => {
                    if self.break_on_ebreak {
                        self.hit_ebreak = true;
                        Ok(self.pc)
                    } else {
                        Err(Trap64::Breakpoint(self.pc))
                    }
                }
                0x1050_0073 => {
                    if self.priv_mode < PRIV_SUPERVISOR
                        || (self.priv_mode == PRIV_SUPERVISOR
                            && (self.csr.mstatus & MSTATUS_TW) != 0)
                    {
                        return Err(Trap64::IllegalInstruction(ir as u64));
                    }
                    self.wfi = true;
                    Ok(next_pc)
                }
                0x3020_0073 => {
                    if self.priv_mode < PRIV_MACHINE {
                        return Err(Trap64::IllegalInstruction(ir as u64));
                    }
                    let mpp = ((self.csr.mstatus & MSTATUS_MPP_MASK) >> 11) as u8;
                    let mpie = (self.csr.mstatus & MSTATUS_MPIE) != 0;
                    self.csr.mstatus = (self.csr.mstatus & !(MSTATUS_MIE | MSTATUS_MPP_MASK))
                        | if mpie { MSTATUS_MIE } else { 0 }
                        | MSTATUS_MPIE;
                    if mpp != PRIV_MACHINE {
                        self.csr.mstatus &= !MSTATUS_MPRV;
                    }
                    self.priv_mode = mpp;
                    let ialign_mask = if (self.csr.misa & MISA_BIT_C) != 0 {
                        !0x1u64
                    } else {
                        !0x3u64
                    };
                    Ok(self.csr.mepc & ialign_mask)
                }
                0x1020_0073 => {
                    if self.priv_mode < PRIV_SUPERVISOR
                        || (self.priv_mode == PRIV_SUPERVISOR
                            && (self.csr.mstatus & MSTATUS_TSR) != 0)
                    {
                        return Err(Trap64::IllegalInstruction(ir as u64));
                    }
                    let spp = ((self.csr.mstatus & MSTATUS_SPP) != 0) as u8;
                    let spie = (self.csr.mstatus & MSTATUS_SPIE) != 0;
                    self.csr.mstatus = (self.csr.mstatus & !(MSTATUS_SIE | MSTATUS_SPP))
                        | if spie { MSTATUS_SIE } else { 0 }
                        | MSTATUS_SPIE;
                    self.csr.mstatus &= !MSTATUS_MPRV;
                    self.priv_mode = spp;
                    let ialign_mask = if (self.csr.misa & MISA_BIT_C) != 0 {
                        !0x1u64
                    } else {
                        !0x3u64
                    };
                    Ok(self.csr.sepc & ialign_mask)
                }
                _ => Err(Trap64::IllegalInstruction(ir as u64)),
            };
        }

        let is_imm = (f3 & 0x4) != 0;
        let op_type = f3 & 0x3;
        let need_write = match op_type {
            1 => true,
            2 | 3 => rs1 != 0,
            _ => return Err(Trap64::IllegalInstruction(ir as u64)),
        };
        if !self.csr.check_access(csr, self.priv_mode, need_write) {
            return Err(Trap64::IllegalInstruction(ir as u64));
        }
        let need_read = op_type != 1 || rd != 0;
        let old = if need_read {
            if csr == csr_addr::SIP || csr == csr_addr::MIP {
                self.refresh_hw_mip(bus);
            }
            self.csr
                .read(csr)
                .ok_or(Trap64::IllegalInstruction(ir as u64))?
        } else {
            0
        };
        let src = if is_imm {
            rs1 as u64
        } else {
            self.reg(rs1 as usize)
        };
        if need_write {
            let (new_val, write_mask) = match op_type {
                1 => (src, !0u64),
                2 => (old | src, src),
                3 => (old & !src, src),
                _ => unreachable!(),
            };
            let prev_satp = self.csr.satp;
            self.csr
                .write_masked(csr, new_val, write_mask)
                .map_err(|_| Trap64::IllegalInstruction(ir as u64))?;
            if (csr == csr_addr::SATP && self.csr.satp != prev_satp)
                || csr == csr_addr::PMPCFG0
                || csr == 0x3A2
                || (csr_addr::PMPADDR0..=csr_addr::PMPADDR15).contains(&csr)
            {
                self.mmu.flush_all();
            }
        }
        self.set_reg(rd as usize, old);
        Ok(next_pc)
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_fma(
        &mut self,
        fmt: u8,
        opcode: u8,
        rd: u8,
        rs1: u8,
        rs2: u8,
        rs3: u8,
        rm_raw: u8,
        ir: u32,
    ) -> Result<(), Trap64> {
        if !self.csr.fs_active() {
            return Err(Trap64::IllegalInstruction(ir as u64));
        }
        let rm = if rm_raw == 7 { self.csr.frm() } else { rm_raw };
        if rm > 4 {
            return Err(Trap64::IllegalInstruction(ir as u64));
        }
        let (neg_ab, neg_c) = match opcode {
            0x43 => (false, false),
            0x47 => (false, true),
            0x4B => (true, false),
            _ => (true, true),
        };
        match fmt {
            0 if (self.csr.misa & MISA_BIT_F) != 0 => {
                let a = fpu::unbox_f32(self.fpreg(rs1 as usize));
                let b = fpu::unbox_f32(self.fpreg(rs2 as usize));
                let c = fpu::unbox_f32(self.fpreg(rs3 as usize));
                let (res, flags) = fpu::f32_fma(rm, a, b, c, neg_ab, neg_c);
                self.set_fpreg_f32(rd as usize, res);
                self.csr.add_fflags(flags);
                Ok(())
            }
            1 if (self.csr.misa & MISA_BIT_D) != 0 => {
                let a = self.fpreg(rs1 as usize);
                let b = self.fpreg(rs2 as usize);
                let c = self.fpreg(rs3 as usize);
                let (res, flags) = fpu::f64_fma(rm, a, b, c, neg_ab, neg_c);
                self.set_fpreg_f64(rd as usize, res);
                self.csr.add_fflags(flags);
                Ok(())
            }
            _ => Err(Trap64::IllegalInstruction(ir as u64)),
        }
    }

    fn execute_fpop(
        &mut self,
        f7: u8,
        f3: u8,
        rd: u8,
        rs1: u8,
        rs2: u8,
        ir: u32,
    ) -> Result<(), Trap64> {
        if !self.csr.fs_active() {
            return Err(Trap64::IllegalInstruction(ir as u64));
        }
        let fmt = f7 & 3;
        let op5 = f7 >> 2;
        if (fmt == 0 && (self.csr.misa & MISA_BIT_F) == 0)
            || (fmt == 1 && (self.csr.misa & MISA_BIT_D) == 0)
            || fmt > 1
        {
            return Err(Trap64::IllegalInstruction(ir as u64));
        }
        let rm_static = !matches!(op5, 0x04 | 0x05 | 0x14 | 0x1C | 0x1E);
        let rm = if f3 == 7 { self.csr.frm() } else { f3 };
        if rm_static && rm > 4 {
            return Err(Trap64::IllegalInstruction(ir as u64));
        }

        if fmt == 0 {
            let a = fpu::unbox_f32(self.fpreg(rs1 as usize));
            let b = fpu::unbox_f32(self.fpreg(rs2 as usize));
            match op5 {
                0x00..=0x03 | 0x0B => {
                    let (r, f) = match op5 {
                        0x00 => fpu::f32_add(rm, a, b),
                        0x01 => fpu::f32_sub(rm, a, b),
                        0x02 => fpu::f32_mul(rm, a, b),
                        0x03 => fpu::f32_div(rm, a, b),
                        _ if rs2 == 0 => fpu::f32_sqrt(rm, a),
                        _ => return Err(Trap64::IllegalInstruction(ir as u64)),
                    };
                    self.set_fpreg_f32(rd as usize, r);
                    self.csr.add_fflags(f);
                }
                0x04 => {
                    let s = match f3 {
                        0 => (a & 0x7FFF_FFFF) | (b & 0x8000_0000),
                        1 => (a & 0x7FFF_FFFF) | ((b ^ 0x8000_0000) & 0x8000_0000),
                        2 => a ^ (b & 0x8000_0000),
                        _ => return Err(Trap64::IllegalInstruction(ir as u64)),
                    };
                    self.set_fpreg_f32(rd as usize, s);
                }
                0x05 => {
                    let (r, f) = match f3 {
                        0 => fpu::f32_min(a, b),
                        1 => fpu::f32_max(a, b),
                        _ => return Err(Trap64::IllegalInstruction(ir as u64)),
                    };
                    self.set_fpreg_f32(rd as usize, r);
                    self.csr.add_fflags(f);
                }
                0x08 if rs2 == 1 && (self.csr.misa & MISA_BIT_D) != 0 => {
                    let d = self.fpreg(rs1 as usize);
                    let (r, f) = fpu::f64_to_f32(rm, d);
                    self.set_fpreg_f32(rd as usize, r);
                    self.csr.add_fflags(f);
                }
                0x14 => {
                    let (r, f) = match f3 {
                        2 => fpu::f32_eq(a, b),
                        1 => fpu::f32_lt(a, b),
                        0 => fpu::f32_le(a, b),
                        _ => return Err(Trap64::IllegalInstruction(ir as u64)),
                    };
                    self.set_reg(rd as usize, r as u64);
                    if f != 0 {
                        self.csr.add_fflags(f);
                    }
                }
                0x18 => {
                    let (r, f) = match rs2 {
                        0 => {
                            let (v, fl) = fpu::f32_to_i32(rm, a);
                            (sext32(v), fl)
                        }
                        1 => {
                            let (v, fl) = fpu::f32_to_u32(rm, a);
                            (sext32(v), fl)
                        }
                        2 => fpu::f32_to_i64(rm, a),
                        3 => fpu::f32_to_u64(rm, a),
                        _ => return Err(Trap64::IllegalInstruction(ir as u64)),
                    };
                    self.set_reg(rd as usize, r);
                    if f != 0 {
                        self.csr.add_fflags(f);
                    }
                }
                0x1A => {
                    let iv = self.reg(rs1 as usize);
                    let (r, f) = match rs2 {
                        0 => fpu::i32_to_f32(rm, iv as u32),
                        1 => fpu::u32_to_f32(rm, iv as u32),
                        2 => fpu::i64_to_f32(rm, iv),
                        3 => fpu::u64_to_f32(rm, iv),
                        _ => return Err(Trap64::IllegalInstruction(ir as u64)),
                    };
                    self.set_fpreg_f32(rd as usize, r);
                    self.csr.add_fflags(f);
                }
                0x1C if rs2 == 0 => match f3 {
                    0 => self.set_reg(rd as usize, sext32(self.fpreg(rs1 as usize) as u32)),
                    1 => self.set_reg(rd as usize, fpu::f32_class(a) as u64),
                    _ => return Err(Trap64::IllegalInstruction(ir as u64)),
                },
                0x1E if f3 == 0 && rs2 == 0 => {
                    self.set_fpreg_f32(rd as usize, self.reg(rs1 as usize) as u32);
                }
                _ => return Err(Trap64::IllegalInstruction(ir as u64)),
            }
        } else {
            let a = self.fpreg(rs1 as usize);
            let b = self.fpreg(rs2 as usize);
            match op5 {
                0x00..=0x03 | 0x0B => {
                    let (r, f) = match op5 {
                        0x00 => fpu::f64_add(rm, a, b),
                        0x01 => fpu::f64_sub(rm, a, b),
                        0x02 => fpu::f64_mul(rm, a, b),
                        0x03 => fpu::f64_div(rm, a, b),
                        _ if rs2 == 0 => fpu::f64_sqrt(rm, a),
                        _ => return Err(Trap64::IllegalInstruction(ir as u64)),
                    };
                    self.set_fpreg_f64(rd as usize, r);
                    self.csr.add_fflags(f);
                }
                0x04 => {
                    let s = match f3 {
                        0 => (a & 0x7FFF_FFFF_FFFF_FFFF) | (b & 0x8000_0000_0000_0000),
                        1 => {
                            (a & 0x7FFF_FFFF_FFFF_FFFF)
                                | ((b ^ 0x8000_0000_0000_0000) & 0x8000_0000_0000_0000)
                        }
                        2 => a ^ (b & 0x8000_0000_0000_0000),
                        _ => return Err(Trap64::IllegalInstruction(ir as u64)),
                    };
                    self.set_fpreg_f64(rd as usize, s);
                }
                0x05 => {
                    let (r, f) = match f3 {
                        0 => fpu::f64_min(a, b),
                        1 => fpu::f64_max(a, b),
                        _ => return Err(Trap64::IllegalInstruction(ir as u64)),
                    };
                    self.set_fpreg_f64(rd as usize, r);
                    self.csr.add_fflags(f);
                }
                0x08 if rs2 == 0 => {
                    let s = fpu::unbox_f32(a);
                    let (r, f) = fpu::f32_to_f64(rm, s);
                    self.set_fpreg_f64(rd as usize, r);
                    self.csr.add_fflags(f);
                }
                0x14 => {
                    let (r, f) = match f3 {
                        2 => fpu::f64_eq(a, b),
                        1 => fpu::f64_lt(a, b),
                        0 => fpu::f64_le(a, b),
                        _ => return Err(Trap64::IllegalInstruction(ir as u64)),
                    };
                    self.set_reg(rd as usize, r as u64);
                    if f != 0 {
                        self.csr.add_fflags(f);
                    }
                }
                0x18 => {
                    let (r, f) = match rs2 {
                        0 => {
                            let (v, fl) = fpu::f64_to_i32(rm, a);
                            (sext32(v), fl)
                        }
                        1 => {
                            let (v, fl) = fpu::f64_to_u32(rm, a);
                            (sext32(v), fl)
                        }
                        2 => fpu::f64_to_i64(rm, a),
                        3 => fpu::f64_to_u64(rm, a),
                        _ => return Err(Trap64::IllegalInstruction(ir as u64)),
                    };
                    self.set_reg(rd as usize, r);
                    if f != 0 {
                        self.csr.add_fflags(f);
                    }
                }
                0x1A => {
                    let iv = self.reg(rs1 as usize);
                    let (r, f) = match rs2 {
                        0 => fpu::i32_to_f64(rm, iv as u32),
                        1 => fpu::u32_to_f64(rm, iv as u32),
                        2 => fpu::i64_to_f64(rm, iv),
                        3 => fpu::u64_to_f64(rm, iv),
                        _ => return Err(Trap64::IllegalInstruction(ir as u64)),
                    };
                    self.set_fpreg_f64(rd as usize, r);
                    self.csr.add_fflags(f);
                }
                0x1C if rs2 == 0 => match f3 {
                    0 => self.set_reg(rd as usize, a), // fmv.x.d
                    1 => self.set_reg(rd as usize, fpu::f64_class(a) as u64),
                    _ => return Err(Trap64::IllegalInstruction(ir as u64)),
                },
                0x1E if f3 == 0 && rs2 == 0 => {
                    self.set_fpreg_f64(rd as usize, self.reg(rs1 as usize)); // fmv.d.x
                }
                _ => return Err(Trap64::IllegalInstruction(ir as u64)),
            }
        }
        Ok(())
    }

    pub fn read_mem16(&mut self, bus: &mut Bus, va: u64) -> Result<u16, Trap64> {
        if bus.strict_align && (va & 1) != 0 {
            return Err(Trap64::LoadAddressMisaligned(va));
        }
        if !Mmu64::is_active(
            AccessType::Load,
            self.priv_mode,
            self.csr.mstatus,
            self.csr.satp,
        ) {
            self.check_pmp(va, va, 2, AccessType::Load)?;
            return bus.read16_u64(va);
        }
        if (va & 0xFFF) <= 0xFFE {
            let pa = self.translate_data(bus, va, AccessType::Load, 2)?;
            return bus.read16_u64(pa);
        }
        let pa0 = self.translate_data(bus, va, AccessType::Load, 1)?;
        let pa1 = self.translate_data(bus, va.wrapping_add(1), AccessType::Load, 1)?;
        let b0 = bus.read8_u64(pa0)? as u16;
        let b1 = bus.read8_u64(pa1)? as u16;
        Ok(b0 | (b1 << 8))
    }

    pub fn read_mem32(&mut self, bus: &mut Bus, va: u64) -> Result<u32, Trap64> {
        if bus.strict_align && (va & 3) != 0 {
            return Err(Trap64::LoadAddressMisaligned(va));
        }
        if !Mmu64::is_active(
            AccessType::Load,
            self.priv_mode,
            self.csr.mstatus,
            self.csr.satp,
        ) {
            self.check_pmp(va, va, 4, AccessType::Load)?;
            return bus.read32_u64(va);
        }
        if (va & 0xFFF) <= 0xFFC {
            let pa = self.translate_data(bus, va, AccessType::Load, 4)?;
            return bus.read32_u64(pa);
        }
        let mut bytes = [0u8; 4];
        for (i, slot) in bytes.iter_mut().enumerate() {
            let pa = self.translate_data(bus, va.wrapping_add(i as u64), AccessType::Load, 1)?;
            *slot = bus.read8_u64(pa)?;
        }
        Ok(u32::from_le_bytes(bytes))
    }

    pub fn read_mem64(&mut self, bus: &mut Bus, va: u64) -> Result<u64, Trap64> {
        if bus.strict_align && (va & 7) != 0 {
            return Err(Trap64::LoadAddressMisaligned(va));
        }
        if !Mmu64::is_active(
            AccessType::Load,
            self.priv_mode,
            self.csr.mstatus,
            self.csr.satp,
        ) {
            self.check_pmp(va, va, 8, AccessType::Load)?;
            return bus.read64(va);
        }
        if (va & 0xFFF) <= 0xFF8 {
            let pa = self.translate_data(bus, va, AccessType::Load, 8)?;
            return bus.read64(pa);
        }
        let mut bytes = [0u8; 8];
        for (i, slot) in bytes.iter_mut().enumerate() {
            let pa = self.translate_data(bus, va.wrapping_add(i as u64), AccessType::Load, 1)?;
            *slot = bus.read8_u64(pa)?;
        }
        Ok(u64::from_le_bytes(bytes))
    }

    pub fn write_mem16(&mut self, bus: &mut Bus, va: u64, val: u16) -> Result<(), Trap64> {
        if bus.strict_align && (va & 1) != 0 {
            return Err(Trap64::StoreAddressMisaligned(va));
        }
        if !Mmu64::is_active(
            AccessType::Store,
            self.priv_mode,
            self.csr.mstatus,
            self.csr.satp,
        ) {
            self.check_pmp(va, va, 2, AccessType::Store)?;
            return bus.write16_u64(va, val);
        }
        if (va & 0xFFF) <= 0xFFE {
            let pa = self.translate_data(bus, va, AccessType::Store, 2)?;
            return bus.write16_u64(pa, val);
        }
        let b = val.to_le_bytes();
        let pa0 = self.translate_data(bus, va, AccessType::Store, 1)?;
        let pa1 = self.translate_data(bus, va.wrapping_add(1), AccessType::Store, 1)?;
        bus.write8_u64(pa0, b[0])?;
        bus.write8_u64(pa1, b[1])
    }

    pub fn write_mem32(&mut self, bus: &mut Bus, va: u64, val: u32) -> Result<(), Trap64> {
        if bus.strict_align && (va & 3) != 0 {
            return Err(Trap64::StoreAddressMisaligned(va));
        }
        if !Mmu64::is_active(
            AccessType::Store,
            self.priv_mode,
            self.csr.mstatus,
            self.csr.satp,
        ) {
            self.check_pmp(va, va, 4, AccessType::Store)?;
            return bus.write32_u64(va, val);
        }
        if (va & 0xFFF) <= 0xFFC {
            let pa = self.translate_data(bus, va, AccessType::Store, 4)?;
            return bus.write32_u64(pa, val);
        }
        let b = val.to_le_bytes();
        for (i, &byte) in b.iter().enumerate() {
            let pa = self.translate_data(bus, va.wrapping_add(i as u64), AccessType::Store, 1)?;
            bus.write8_u64(pa, byte)?;
        }
        Ok(())
    }

    pub fn write_mem64(&mut self, bus: &mut Bus, va: u64, val: u64) -> Result<(), Trap64> {
        if bus.strict_align && (va & 7) != 0 {
            return Err(Trap64::StoreAddressMisaligned(va));
        }
        if !Mmu64::is_active(
            AccessType::Store,
            self.priv_mode,
            self.csr.mstatus,
            self.csr.satp,
        ) {
            self.check_pmp(va, va, 8, AccessType::Store)?;
            return bus.write64(va, val);
        }
        if (va & 0xFFF) <= 0xFF8 {
            let pa = self.translate_data(bus, va, AccessType::Store, 8)?;
            return bus.write64(pa, val);
        }
        let b = val.to_le_bytes();
        for (i, &byte) in b.iter().enumerate() {
            let pa = self.translate_data(bus, va.wrapping_add(i as u64), AccessType::Store, 1)?;
            bus.write8_u64(pa, byte)?;
        }
        Ok(())
    }
}

#[inline(always)]
fn orc_b64(val: u64) -> u64 {
    let mut out = 0u64;
    for byte_i in 0..8 {
        let shift = byte_i * 8;
        if ((val >> shift) & 0xFF) != 0 {
            out |= 0xFFu64 << shift;
        }
    }
    out
}

#[inline(always)]
fn prof_flow64(op: DecodedOp64, next_pc: u64) -> ProfFlow {
    match op {
        DecodedOp64::Jal { rd, .. } => {
            if rd == 1 || rd == 5 {
                ProfFlow::Call { callee: next_pc }
            } else {
                ProfFlow::Step
            }
        }
        DecodedOp64::Jalr { rd, rs1, .. } => {
            if rd == 1 || rd == 5 {
                ProfFlow::Call { callee: next_pc }
            } else if rd == 0 && (rs1 == 1 || rs1 == 5) {
                ProfFlow::Ret
            } else {
                ProfFlow::Step
            }
        }
        _ => ProfFlow::Step,
    }
}

/// Single-hart ergonomic wrapper around `Hart64` + `Bus`.
pub struct Cpu64 {
    pub hart: Hart64,
    pub bus: Bus,
}

impl core::ops::Deref for Cpu64 {
    type Target = Hart64;
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.hart
    }
}

impl core::ops::DerefMut for Cpu64 {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.hart
    }
}

impl Cpu64 {
    pub fn new(bus: Bus) -> Self {
        Self {
            hart: Hart64::new(0),
            bus,
        }
    }
    pub fn set_enable_c(&mut self, enable: bool) {
        self.hart.set_enable_c(enable);
    }
    pub fn set_enable_f(&mut self, enable: bool) {
        self.hart.set_enable_f(enable);
    }
    pub fn set_enable_d(&mut self, enable: bool) {
        self.hart.set_enable_d(enable);
    }
    pub fn set_enable_b(&mut self, enable: bool) {
        self.hart.set_enable_b(enable);
    }
    pub fn set_enable_zicond(&mut self, enable: bool) {
        self.hart.set_enable_zicond(enable);
    }
    pub fn step(&mut self) {
        self.hart.step_with(&mut self.bus, true);
    }
    pub fn run_steps(&mut self, max_steps: u64) -> u64 {
        let mut count = 0u64;
        while count < max_steps && !self.hart.halted && self.bus.tohost_value64.is_none() {
            let rem = (max_steps - count).min(usize::MAX as u64) as usize;
            let ran = self.hart.step_block_batch(&mut self.bus, rem, true);
            if ran > 0 {
                count += ran as u64;
            } else {
                self.step();
                count += 1;
            }
        }
        count
    }
}

/// Multi-hart `RV64IMAFDC` SMP machine (`1..=8` harts).
pub struct Machine64 {
    pub harts: Vec<Hart64>,
    pub bus: Bus,
}

impl Machine64 {
    pub fn new(bus: Bus, smp_cpus: usize) -> Self {
        let n = smp_cpus.clamp(1, crate::clint::MAX_HARTS);
        let harts = (0..n).map(Hart64::new).collect();
        Self { harts, bus }
    }

    pub fn set_enable_c(&mut self, enable: bool) {
        for h in &mut self.harts {
            h.set_enable_c(enable);
        }
    }
    pub fn set_enable_f(&mut self, enable: bool) {
        for h in &mut self.harts {
            h.set_enable_f(enable);
        }
    }
    pub fn set_enable_d(&mut self, enable: bool) {
        for h in &mut self.harts {
            h.set_enable_d(enable);
        }
    }
    pub fn set_enable_b(&mut self, enable: bool) {
        for h in &mut self.harts {
            h.set_enable_b(enable);
        }
    }
    pub fn set_enable_zicond(&mut self, enable: bool) {
        for h in &mut self.harts {
            h.set_enable_zicond(enable);
        }
    }

    pub fn should_stop(&self) -> bool {
        self.harts.iter().all(|h| h.halted)
            || self.bus.tohost_value64.is_some()
            || self.bus.syscon_action.is_some()
    }

    pub fn step_hart(&mut self, hart_id: usize) {
        if let Some(hart) = self.harts.get_mut(hart_id) {
            hart.step_with(&mut self.bus, false);
            if self.bus.smp_reservations64[hart_id].is_none() {
                hart.reservation = None;
            }
        }
    }

    pub fn run_round(&mut self, quantum: usize) {
        let quantum = quantum.max(1);
        let n = self.harts.len();
        if n == 1 {
            let mut done = 0usize;
            while done < quantum {
                if self.harts[0].halted
                    || self.bus.tohost_value64.is_some()
                    || self.bus.syscon_action.is_some()
                {
                    break;
                }
                let prev_wfi = self.harts[0].wfi;
                let ran = self.harts[0].step_block_batch(&mut self.bus, quantum - done, true);
                if ran > 0 {
                    done += ran;
                } else {
                    self.harts[0].step_with(&mut self.bus, true);
                    done += 1;
                    if prev_wfi && self.harts[0].wfi && !self.harts[0].halted && done < quantum {
                        let until_poll = 255usize.saturating_sub(self.harts[0].poll_tick as usize);
                        let skip = (quantum - done).min(until_poll);
                        if skip > 0 && self.harts[0].csr.mie == 0 {
                            self.bus.clint.tick(skip as u64);
                            self.harts[0].csr.mcycle =
                                self.harts[0].csr.mcycle.wrapping_add(skip as u64);
                            self.harts[0].csr.clint_mtime = self.bus.clint.mtime;
                            self.harts[0].poll_tick =
                                self.harts[0].poll_tick.wrapping_add(skip as u8);
                            done += skip;
                        }
                    }
                }
            }
            if self.bus.smp_reservations64[0].is_none() {
                self.harts[0].reservation = None;
            }
            return;
        }
        let mut ticks = 0usize;
        for (i, hart) in self.harts.iter_mut().enumerate() {
            let mut done = 0usize;
            while done < quantum {
                if hart.halted
                    || self.bus.tohost_value64.is_some()
                    || self.bus.syscon_action.is_some()
                {
                    break;
                }
                let ran = hart.step_block_batch(&mut self.bus, quantum - done, false);
                if ran > 0 {
                    done += ran;
                } else {
                    hart.step_with(&mut self.bus, false);
                    done += 1;
                }
                ticks = ticks.max(done);
            }
            if self.bus.smp_reservations64[i].is_none() {
                hart.reservation = None;
            }
        }
        if ticks > 0 {
            self.bus.clint.tick(ticks as u64);
            for h in &mut self.harts {
                h.csr.clint_mtime = self.bus.clint.mtime;
            }
        }
    }

    /// Executes one multi-hart RV64 round across scoped host OS threads (`--smp-mt`) in pure safe Rust.
    pub fn run_round_parallel(&mut self, quantum: usize) {
        if self.harts.len() <= 1 || quantum == 0 {
            self.run_round(quantum);
            return;
        }
        let bus_mutex = std::sync::Mutex::new(&mut self.bus);
        let chunk_max = quantum.clamp(16, 256);
        let mut max_done = 0usize;
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(self.harts.len());
            for (h, hart) in self.harts.iter_mut().enumerate() {
                let bus_ref = &bus_mutex;
                handles.push(scope.spawn(move || -> usize {
                    if hart.halted {
                        return 0;
                    }
                    let mut done = 0usize;
                    while done < quantum {
                        let Ok(mut bus) = bus_ref.lock() else {
                            break;
                        };
                        if hart.halted
                            || bus.tohost_value64.is_some()
                            || bus.syscon_action.is_some()
                        {
                            break;
                        }
                        let step_budget = (quantum - done).min(chunk_max);
                        let ran = hart.step_block_batch(&mut bus, step_budget, false);
                        if ran > 0 {
                            if bus.smp_reservations64[h].is_none() {
                                hart.reservation = None;
                            }
                            done += ran;
                        } else {
                            let prev_wfi = hart.wfi;
                            hart.step_with(&mut bus, false);
                            if bus.smp_reservations64[h].is_none() {
                                hart.reservation = None;
                            }
                            done += 1;
                            if prev_wfi && hart.wfi {
                                break;
                            }
                        }
                        drop(bus);
                    }
                    done
                }));
            }
            for handle in handles {
                if let Ok(done) = handle.join() {
                    max_done = max_done.max(done);
                }
            }
        });
        if max_done > 0 {
            self.bus.clint.tick(max_done as u64);
            for h in &mut self.harts {
                h.csr.clint_mtime = self.bus.clint.mtime;
            }
        }
    }
}
