//! RV32IMA/IMAC (M/S/U-mode) CPU core with Sv32 MMU, direct-mapped decode cache, Zicsr, and RV32A.

use crate::block::BLOCK_CACHE_MASK;
use crate::bus::{Bus, CachedInst, SysconAction, ICACHE_MASK, RAM_BASE};
use crate::csr::{
    addr as csr_addr, CsrFile, MCONTROL_EXEC, MCONTROL_LOAD, MCONTROL_STORE, MENVCFGH_STCE,
    MIP_MEIP, MIP_MSIP, MIP_MTIP, MIP_SEIP, MIP_SSIP, MIP_STIP, MISA_BIT_C, MISA_BIT_D, MISA_BIT_F,
    MISA_RV32IMA, MSTATUS_FS_DIRTY, MSTATUS_FS_MASK, MSTATUS_MIE, MSTATUS_MPIE, MSTATUS_MPP_MASK,
    MSTATUS_MPRV, MSTATUS_SIE, MSTATUS_SPIE, MSTATUS_SPP, MSTATUS_TSR, MSTATUS_TVM, MSTATUS_TW,
};
use crate::decode;
use crate::disasm;
use crate::ext::{CmpLog, CmpOp, CoverageMap, HartStateView, IsaExtension};
use crate::fpu;
use crate::mmu::{AccessType, Mmu};
use crate::profile::{CallProfiler, ProfFlow};
use crate::rvc;
use crate::trap::Trap;

pub const PRIV_USER: u8 = 0;
pub const PRIV_SUPERVISOR: u8 = 1;
pub const PRIV_MACHINE: u8 = 3;

pub const LOG_TRAP: u8 = 1 << 0;
pub const LOG_IRQ: u8 = 1 << 1;
pub const LOG_MMIO: u8 = 1 << 2;
pub const LOG_MMU: u8 = 1 << 3;

/// Watchpoint descriptor shared between `Cpu` and GDB RSP (`Z2`/`Z3`/`Z4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Watchpoint {
    pub addr: u32,
    pub len: u32,
    /// Bit 0 = write (`Z2`), Bit 1 = read (`Z3`), both = access (`Z4`).
    pub kind: u8,
}

/// Pre-decoded instruction representation stored in the direct-mapped decode cache.
#[derive(Debug, Clone, Copy)]
pub enum DecodedOp {
    Lui {
        rd: u8,
        imm: u32,
    },
    Auipc {
        rd: u8,
        imm: u32,
    },
    Jal {
        rd: u8,
        offset: u32,
    },
    Jalr {
        rd: u8,
        rs1: u8,
        offset: u32,
    },
    Branch {
        f3: u8,
        rs1: u8,
        rs2: u8,
        offset: u32,
    },
    Load {
        f3: u8,
        rd: u8,
        rs1: u8,
        offset: u32,
    },
    Store {
        f3: u8,
        rs1: u8,
        rs2: u8,
        offset: u32,
    },
    Addi {
        rd: u8,
        rs1: u8,
        imm: u32,
    },
    Slti {
        rd: u8,
        rs1: u8,
        imm: u32,
    },
    Sltiu {
        rd: u8,
        rs1: u8,
        imm: u32,
    },
    Xori {
        rd: u8,
        rs1: u8,
        imm: u32,
    },
    Ori {
        rd: u8,
        rs1: u8,
        imm: u32,
    },
    Andi {
        rd: u8,
        rs1: u8,
        imm: u32,
    },
    Slli {
        rd: u8,
        rs1: u8,
        shamt: u8,
    },
    Srli {
        rd: u8,
        rs1: u8,
        shamt: u8,
    },
    Srai {
        rd: u8,
        rs1: u8,
        shamt: u8,
    },
    Op {
        kind: u8,
        rd: u8,
        rs1: u8,
        rs2: u8,
    },
    UnaryB {
        kind: u8,
        rd: u8,
        rs1: u8,
    },
    ImmB {
        kind: u8,
        rd: u8,
        rs1: u8,
        shamt: u8,
    },
    Fence,
    FenceI,
    SfenceVma {
        rs1: u8,
        rs2: u8,
    },
    Amo {
        f5: u8,
        rd: u8,
        rs1: u8,
        rs2: u8,
    },
    Ecall,
    Ebreak,
    Sret,
    Mret,
    Wfi,
    Csr {
        op: u8,
        rd: u8,
        rs1: u8,
        csr: u16,
    },
    LoadFp {
        f3: u8,
        rd: u8,
        rs1: u8,
        offset: u32,
    },
    StoreFp {
        f3: u8,
        rs1: u8,
        rs2: u8,
        offset: u32,
    },
    Fp,
    Custom,
    Illegal,
}

/// Per-hart RV32IMA/IMAFDC processor state supporting M, S, and U privilege modes + Sv32 MMU.
pub struct Hart {
    pub hart_id: usize,
    pub regs: [u32; 32],
    pub fprs: [u64; 32],
    pub pc: u32,
    pub csr: CsrFile,
    pub mmu: Mmu,
    pub priv_mode: u8,
    pub reservation: Option<u32>,
    pub wfi: bool,
    pub halted: bool,
    pub reboot_requested: bool,
    pub instret: u64,
    pub cache_enabled: bool,
    pub block_cache_enabled: bool,
    pub enable_c: bool,
    pub enable_f: bool,
    pub enable_d: bool,
    pub enable_b: bool,
    pub enable_zicond: bool,
    pub trace: bool,
    pub log_flags: u8,
    pub watchpoints: Vec<Watchpoint>,
    pub hit_watchpoint: Option<(u8, u32)>,
    pub extension: Option<Box<dyn IsaExtension>>,
    pub coverage: Option<Box<CoverageMap>>,
    pub cmp_log: Option<Box<CmpLog>>,
    pub profiler: Option<Box<CallProfiler>>,
    poll_tick: u8,
}

impl Default for Hart {
    fn default() -> Self {
        Self::new(0)
    }
}

impl Hart {
    /// Creates a new hart reset to `RAM_BASE` (`0x8000_0000`) in Machine mode.
    pub fn new(hart_id: usize) -> Self {
        let mut csr = CsrFile::new();
        csr.mhartid = hart_id as u32;
        Self {
            hart_id,
            regs: [0; 32],
            fprs: [0; 32],
            pc: RAM_BASE,
            csr,
            mmu: Mmu::new(),
            priv_mode: PRIV_MACHINE,
            reservation: None,
            wfi: false,
            halted: false,
            reboot_requested: false,
            instret: 0,
            cache_enabled: true,
            block_cache_enabled: true,
            enable_c: false,
            enable_f: false,
            enable_d: false,
            enable_b: false,
            enable_zicond: false,
            trace: false,
            log_flags: 0,
            watchpoints: Vec::new(),
            hit_watchpoint: None,
            extension: None,
            coverage: None,
            cmp_log: None,
            profiler: None,
            poll_tick: 255,
        }
    }

    fn sync_misa(&mut self) {
        let mut misa = MISA_RV32IMA;
        if self.enable_c {
            misa |= MISA_BIT_C;
        }
        if self.enable_f {
            misa |= MISA_BIT_F;
        }
        if self.enable_d {
            misa |= MISA_BIT_D;
        }
        self.csr.misa = misa;
        self.csr.ialign_mask = if self.enable_c { !0x1 } else { !0x3 };
    }

    /// Enables or disables the RV32C (16-bit compressed instructions) extension.
    pub fn set_enable_c(&mut self, enable: bool) {
        self.enable_c = enable;
        self.sync_misa();
    }

    /// Enables or disables the RV32F (single-precision floating-point) extension.
    pub fn set_enable_f(&mut self, enable: bool) {
        self.enable_f = enable;
        if !enable {
            self.enable_d = false;
        }
        self.sync_misa();
    }

    /// Enables or disables the RV32D (double-precision floating-point, implies RV32F) extension.
    pub fn set_enable_d(&mut self, enable: bool) {
        self.enable_d = enable;
        if enable {
            self.enable_f = true;
        }
        self.sync_misa();
    }

    /// Enables or disables the `Zba`/`Zbb`/`Zbs` bit-manipulation extensions.
    pub fn set_enable_b(&mut self, enable: bool) {
        self.enable_b = enable;
    }

    /// Enables or disables the `Zicond` conditional operations extension.
    pub fn set_enable_zicond(&mut self, enable: bool) {
        self.enable_zicond = enable;
    }

    /// Returns the internal device-polling sub-counter (used for deterministic snapshots).
    #[inline(always)]
    pub fn poll_tick_raw(&self) -> u8 {
        self.poll_tick
    }

    /// Restores the internal device-polling sub-counter.
    #[inline(always)]
    pub fn set_poll_tick_raw(&mut self, tick: u8) {
        self.poll_tick = tick;
    }

    /// Reads general-purpose register `x[idx]`.
    #[inline(always)]
    pub fn reg(&self, idx: u32) -> u32 {
        self.regs[idx as usize]
    }

    /// Writes `val` to general-purpose register `x[idx]` (no-op for `x0`).
    #[inline(always)]
    pub fn set_reg(&mut self, idx: u32, val: u32) {
        if idx != 0 {
            self.regs[idx as usize] = val;
        }
    }

    #[inline(always)]
    fn check_pmp(&self, va: u32, pa: u32, size: u32, access: AccessType) -> Result<(), Trap> {
        if !self.csr.pmp.is_active() {
            return Ok(());
        }
        let eff_priv = if access != AccessType::Fetch && (self.csr.mstatus & MSTATUS_MPRV) != 0 {
            ((self.csr.mstatus & MSTATUS_MPP_MASK) >> 11) as u8
        } else {
            self.priv_mode
        };
        if self.csr.pmp.check(pa, size, access, eff_priv) {
            Ok(())
        } else {
            Err(match access {
                AccessType::Fetch => Trap::InstructionAccessFault(va),
                AccessType::Load => Trap::LoadAccessFault(va),
                AccessType::Store => Trap::StoreAccessFault(va),
            })
        }
    }

    /// Translates `va` assuming Sv32 (`Mmu::is_active`) is already known true, and checks PMP.
    #[inline(always)]
    fn translate_active(
        &mut self,
        bus: &mut Bus,
        va: u32,
        access: AccessType,
        size: u32,
    ) -> Result<u32, Trap> {
        let pmp = if self.csr.pmp.is_active() {
            Some(&self.csr.pmp)
        } else {
            None
        };
        let (pa, pmp_page_ok) = self.mmu.translate_checked_fast(
            va,
            access,
            self.priv_mode,
            self.csr.mstatus,
            self.csr.satp,
            &mut bus.ram,
            pmp,
        )?;
        if bus.dirty_tracking && self.mmu.last_ad_write_pa != 0 {
            bus.mark_dirty_pa(self.mmu.last_ad_write_pa, 4);
            self.mmu.last_ad_write_pa = 0;
        }
        if pmp.is_some() && !(pmp_page_ok && (pa & 0xFFF) + size <= 4096) {
            self.check_pmp(va, pa, size, access)?;
        }
        #[cfg(feature = "jit")]
        self.mmu.record_jit_tlb(
            va,
            pa,
            access,
            self.priv_mode,
            self.csr.mstatus,
            self.csr.satp,
            bus.ram.len(),
            pmp,
            pmp_page_ok,
        );
        Ok(pa)
    }

    /// Translates `va` to a physical address (if Sv32 active) and checks PMP.
    #[inline(always)]
    fn translate(
        &mut self,
        bus: &mut Bus,
        va: u32,
        access: AccessType,
        size: u32,
    ) -> Result<u32, Trap> {
        if Mmu::is_active(access, self.priv_mode, self.csr.mstatus, self.csr.satp) {
            return self.translate_active(bus, va, access, size);
        }
        if self.csr.pmp.is_active() {
            self.check_pmp(va, va, size, access)?;
        }
        Ok(va)
    }

    #[inline(always)]
    fn check_watchpoint(&mut self, va: u32, size: u32, access_bit: u8) {
        if !self.watchpoints.is_empty() {
            self.check_watchpoint_slow(va, size, access_bit);
        }
    }

    #[cold]
    #[inline(never)]
    fn check_watchpoint_slow(&mut self, va: u32, size: u32, access_bit: u8) {
        let start = va as u64;
        let end = start + (size as u64);
        for wp in &self.watchpoints {
            if (wp.kind & access_bit) == 0 {
                continue;
            }
            let wstart = wp.addr as u64;
            let wend = wstart + (wp.len.max(1) as u64);
            if start < wend && end > wstart {
                let gdb_kind = match wp.kind & 0x3 {
                    0x1 => 2, // Z2 write watchpoint
                    0x2 => 3, // Z3 read watchpoint
                    _ => 4,   // Z4 access watchpoint
                };
                self.hit_watchpoint = Some((gdb_kind, wp.addr));
                break;
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn log_trap_event(&self, trap: Trap, current_pc: u32, delegated: bool) {
        if trap.is_interrupt() && (self.log_flags & LOG_IRQ) != 0 {
            eprintln!(
                "[irq] pc={current_pc:#010x} cause={:#010x} deleg={delegated} priv={}",
                trap.mcause(),
                self.priv_mode
            );
        } else if !trap.is_interrupt() && (self.log_flags & LOG_TRAP) != 0 {
            eprintln!(
                "[trap] pc={current_pc:#010x} cause={:#010x} tval={:#010x} deleg={delegated} priv={}",
                trap.mcause(),
                trap.mtval(),
                self.priv_mode
            );
        }
    }

    #[cold]
    #[inline(never)]
    fn log_mmio(&self, pa: u32, is_write: bool, val: u32, size: u32) {
        let op = if is_write { "W" } else { "R" };
        eprintln!(
            "[mmio] {op}{} pc={:#010x} pa={pa:#010x} val={val:#010x}",
            size * 8,
            self.pc
        );
    }

    /// Refreshes `csr.hw_mip` and `csr.mip` from CLINT and PLIC interrupt lines.
    #[inline]
    pub fn refresh_hw_mip(&mut self, bus: &Bus) {
        let mut hw_mip = 0u32;
        if bus.clint.software_pending_hart(self.hart_id) {
            hw_mip |= MIP_MSIP;
        }
        if bus.clint.timer_pending_hart(self.hart_id) {
            hw_mip |= MIP_MTIP;
        }
        if (self.csr.menvcfgh & MENVCFGH_STCE) != 0 && bus.clint.mtime >= self.csr.stimecmp {
            hw_mip |= MIP_STIP;
        }
        let (meip, seip) = bus.plic.hart_eip(self.hart_id);
        if meip {
            hw_mip |= MIP_MEIP;
        }
        if seip {
            hw_mip |= MIP_SEIP;
        }
        self.csr.hw_mip = hw_mip;
        self.csr.mip = hw_mip | self.csr.sw_mip;
    }

    /// Synchronizes CLINT and PLIC interrupt lines into `csr.mip` and returns the
    /// highest-priority pending, enabled, and globally deliverable interrupt.
    #[inline]
    fn check_pending_interrupt(&mut self, bus: &mut Bus) -> Option<Trap> {
        if self.poll_tick == 0 {
            bus.sync_irqs(true);
        }
        self.refresh_hw_mip(bus);

        let active = self.csr.mip & self.csr.mie;
        if active == 0 {
            return None;
        }

        // Any enabled pending interrupt wakes the core from WFI.
        self.wfi = false;

        let m_pending = active & !self.csr.mideleg;
        let m_enabled = self.priv_mode < PRIV_MACHINE || (self.csr.mstatus & MSTATUS_MIE) != 0;
        if m_enabled && m_pending != 0 {
            return pick_highest_irq(m_pending);
        }

        let s_pending = active & self.csr.mideleg;
        let s_enabled = self.priv_mode < PRIV_SUPERVISOR
            || (self.priv_mode == PRIV_SUPERVISOR && (self.csr.mstatus & MSTATUS_SIE) != 0);
        if s_enabled && s_pending != 0 {
            return pick_highest_irq(s_pending);
        }

        None
    }

    #[cold]
    #[inline(never)]
    fn trace_inst(&self, ir: u32, inst_len: u8) {
        let dis = if inst_len == 2 {
            if let Some(exp) = rvc::expand_fd(ir as u16, self.enable_f, self.enable_d) {
                format!("c: {}", disasm::disassemble(exp, self.pc))
            } else {
                format!(".half {ir:#06x}")
            }
        } else {
            disasm::disassemble(ir, self.pc)
        };
        eprintln!("{:#010x}: [{ir:#010x}] {dis}", self.pc);
    }

    #[cold]
    #[inline(never)]
    fn handle_syscon_action(&mut self, action: SysconAction) {
        match action {
            SysconAction::PowerOff => self.halted = true,
            SysconAction::Reboot => {
                self.halted = true;
                self.reboot_requested = true;
            }
        }
    }

    /// Executes a single hart cycle against `bus` (optionally advancing `clint.mtime`).
    /// Executes up to `max_steps` instructions using cached straight-line/terminator
    /// basic blocks within the current 4 KiB page. Returns the number of instructions
    /// committed (`0` means caller should fall back to `step_with` for one cycle).
    #[inline]
    pub fn step_block_batch(&mut self, bus: &mut Bus, max_steps: usize, tick_clint: bool) -> usize {
        if max_steps < 2
            || !self.cache_enabled
            || !self.block_cache_enabled
            || self.halted
            || self.wfi
            || self.trace
            || self.cmp_log.is_some()
            || self.csr.triggers_enabled
            || bus.tohost_value.is_some()
            || bus.syscon_action.is_some()
        {
            return 0;
        }

        bus.active_hart = self.hart_id;

        // Adaptive batch poll stride (up to 4096 cycles; tighter when async net/alarm active)
        // so native JIT & block batches stay resident without 255-cycle boundary churn.
        let poll_stride = if bus.virtio_net.mmio.status != 0 || bus.rtc.alarm_armed {
            512
        } else {
            4096
        };
        let mut budget = max_steps.min(poll_stride);
        if budget < 2 {
            return 0;
        }

        let (meip, seip) = bus.plic.hart_eip(self.hart_id);
        let maybe_irq = self.csr.mie != 0
            && (bus.clint.timer_pending_hart(self.hart_id)
                || bus.clint.software_pending_hart(self.hart_id)
                || ((self.csr.menvcfgh & MENVCFGH_STCE) != 0
                    && bus.clint.mtime >= self.csr.stimecmp)
                || meip
                || seip
                || self.csr.sw_mip != 0);
        if maybe_irq {
            return 0;
        }

        if tick_clint && self.csr.mie != 0 {
            if (self.csr.mie & MIP_MTIP) != 0 {
                let cmp = bus.clint.mtimecmps[self.hart_id];
                if bus.clint.mtime < cmp {
                    let gap = (cmp - bus.clint.mtime).min(budget as u64) as usize;
                    budget = budget.min(gap.max(1));
                }
            }
            if (self.csr.mie & MIP_STIP) != 0 && (self.csr.menvcfgh & MENVCFGH_STCE) != 0 {
                let scmp = self.csr.stimecmp;
                if bus.clint.mtime < scmp {
                    let gap = (scmp - bus.clint.mtime).min(budget as u64) as usize;
                    budget = budget.min(gap.max(1));
                }
            }
        }
        if budget < 2 || (self.pc & !self.csr.ialign_mask) != 0 {
            return 0;
        }

        let fetch_size = if self.enable_c { 2 } else { 4 };
        let initial_pa = match self.translate(bus, self.pc, AccessType::Fetch, fetch_size) {
            Ok(pa) => pa,
            Err(_) => return 0,
        };
        let Some(mut page_idx) = initial_pa.checked_sub(RAM_BASE).map(|v| (v >> 12) as usize)
        else {
            return 0;
        };
        if page_idx >= bus.block_page_gen.len() {
            return 0;
        }

        let mut page_va = self.pc & !0xFFF;
        let mut page_pa = initial_pa & !0xFFF;
        let pmp_page_ok = !self.csr.pmp.is_active()
            || self
                .csr
                .pmp
                .check(page_pa, 4096, AccessType::Fetch, self.priv_mode);
        if !pmp_page_ok {
            return 0;
        }

        let isa_flags =
            (self.enable_c as u8) | ((self.enable_f as u8) << 1) | ((self.enable_d as u8) << 2);
        let inhibit_instret = (self.csr.mcountinhibit & 0x4) != 0;
        let check_wp = !self.watchpoints.is_empty();
        let check_prof = self.profiler.is_some();
        let mut executed = 0usize;

        while executed < budget {
            if (self.pc & !self.csr.ialign_mask) != 0 {
                break;
            }
            if (self.pc & !0xFFF) != page_va {
                let Ok(next_pa) = self.translate(bus, self.pc, AccessType::Fetch, fetch_size)
                else {
                    break;
                };
                let Some(np_idx) = next_pa.checked_sub(RAM_BASE).map(|v| (v >> 12) as usize) else {
                    break;
                };
                if np_idx >= bus.block_page_gen.len() {
                    break;
                }
                let np_pa = next_pa & !0xFFF;
                if self.csr.pmp.is_active()
                    && !self
                        .csr
                        .pmp
                        .check(np_pa, 4096, AccessType::Fetch, self.priv_mode)
                {
                    break;
                }
                page_va = self.pc & !0xFFF;
                page_pa = np_pa;
                page_idx = np_idx;
            }
            let mut page_gen = bus.block_page_gen[page_idx];
            let mut global_gen = bus.block_global_gen;
            let mut fetch_pa = page_pa | (self.pc & 0xFFF);
            let mut slot = ((fetch_pa >> 1) as usize) & BLOCK_CACHE_MASK;

            'same_page_chain: loop {
                let hit = {
                    let c = &bus.block_cache[slot];
                    c.tag_pa == fetch_pa
                        && c.page_gen == page_gen
                        && c.epoch == global_gen
                        && c.isa_flags == isa_flags
                };
                if !hit {
                    let built = crate::block::build_block(
                        &bus.ram,
                        fetch_pa,
                        page_gen,
                        global_gen,
                        isa_flags,
                        self.enable_c,
                        self.enable_f,
                        self.enable_d,
                        decode_op,
                    );
                    if built.len == 0 {
                        return commit_block_batch(
                            self,
                            bus,
                            executed,
                            inhibit_instret,
                            tick_clint,
                        );
                    }
                    bus.block_cache[slot] = built;
                    bus.mark_code_page(fetch_pa);
                }

                #[cfg(all(feature = "jit", any(target_arch = "x86_64", target_arch = "aarch64")))]
                if !check_wp
                    && !check_prof
                    && (budget - executed) >= (bus.block_cache[slot].len as usize)
                {
                    let compiled = bus.jit_cache.get_or_compile(slot, &bus.block_cache[slot]);
                    if let Some(func) = compiled {
                        let mmu_ptr = &mut self.mmu as *mut Mmu;
                        let (mmu_load_active, load_tag_prefix, load_tlb) = unsafe {
                            (*mmu_ptr).jit_tlb_meta(
                                AccessType::Load,
                                self.priv_mode,
                                self.csr.mstatus,
                                self.csr.satp,
                            )
                        };
                        let (mmu_store_active, store_tag_prefix, store_tlb) = unsafe {
                            (*mmu_ptr).jit_tlb_meta(
                                AccessType::Store,
                                self.priv_mode,
                                self.csr.mstatus,
                                self.csr.satp,
                            )
                        };
                        let (mmu_fetch_active, fetch_tag_prefix, fetch_tlb) = unsafe {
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
                        let (cov_bitmap, cov_prev_loc, cov_unique_edges, cov_total_edges) =
                            if let Some(cov) = &mut self.coverage {
                                (
                                    cov.bitmap.as_mut_ptr(),
                                    &mut cov.prev_loc as *mut u32,
                                    &mut cov.unique_edges as *mut usize as *mut u64,
                                    &mut cov.total_edges as *mut u64,
                                )
                            } else {
                                (
                                    core::ptr::null_mut(),
                                    core::ptr::null_mut(),
                                    core::ptr::null_mut(),
                                    core::ptr::null_mut(),
                                )
                            };
                        let mut host32 = crate::jit::JitHost32 {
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
                        let tlb_refill_addr = crate::jit::jit_tlb_refill32 as *const () as usize;
                        let mut jctx = crate::jit::JitCtx {
                            regs: self.regs.as_mut_ptr(),
                            ram_base: ram_ptr,
                            code_bitmap: bus.code_page_bitmap.as_ptr(),
                            dirty_bitmap: dirty_ptr,
                            load_tlb,
                            store_tlb,
                            fetch_tlb,
                            entries: bus.jit_cache.entries.as_ptr(),
                            page_gen_ptr: &bus.block_page_gen[page_idx] as *const u32,
                            page_gen_base: bus.block_page_gen.as_ptr(),
                            cov_bitmap,
                            cov_prev_loc,
                            cov_unique_edges,
                            cov_total_edges,
                            load_tag_prefix,
                            store_tag_prefix,
                            fetch_tag_prefix,
                            ram_limit_u32: ram_len.min(u32::MAX as usize) as u32,
                            pc: self.pc,
                            executed: 0,
                            budget: (budget - executed) as u32,
                            page_va,
                            page_pa,
                            expected_page_gen: page_gen,
                            expected_epoch: global_gen,
                            mmu_load_active: mmu_load_active as u8,
                            mmu_store_active: mmu_store_active as u8,
                            mmu_fetch_active: mmu_fetch_active as u8,
                            strict_align: bus.strict_align as u8,
                            dirty_tracking: bus.dirty_tracking as u8,
                            slow_store: (bus.tohost_addr.is_some() || bus.smp_res_mask != 0) as u8,
                            pmp_bare_active: self.csr.pmp.is_active() as u8,
                            isa_flags,
                            enable_b: self.enable_b as u8,
                            enable_zicond: self.enable_zicond as u8,
                            _pad: [0; 6],
                            tlb_host: &mut host32 as *mut crate::jit::JitHost32 as *mut u8,
                            tlb_refill: tlb_refill_addr,
                        };
                        // SAFETY: `func` was emitted into W^X RX memory for `DecodedBlock` and honours `JitCtx` layout,
                        // RAM bounds, code-page SMC detection, CoverageMap bounds, and Sv32 fast-TLB tag verification.
                        let exit_idx = unsafe { func(&mut jctx) };
                        self.pc = jctx.pc;
                        page_va = jctx.page_va;
                        page_pa = jctx.page_pa;
                        page_idx = (page_pa.wrapping_sub(RAM_BASE) >> 12) as usize;
                        executed += jctx.executed as usize;
                        bus.jit_cache.jit_execs += jctx.executed as u64;
                        if exit_idx != u32::MAX {
                            bus.jit_cache.jit_bailouts += 1;
                            let bail_pa = page_pa | (self.pc & 0xFFF);
                            let ic_slot = ((bail_pa >> 1) as usize) & ICACHE_MASK;
                            let (ir, inst_len, op) = if bus.icache_tags[ic_slot] == bail_pa {
                                let e = bus.decode_cache[ic_slot];
                                (e.ir, e.len, e.op)
                            } else {
                                match self.fetch_and_decode(bus, self.pc, bail_pa) {
                                    Ok(d) => {
                                        if !(self.enable_c
                                            && d.1 == 4
                                            && (self.pc & 0xFFF) == 0xFFE)
                                        {
                                            bus.decode_cache[ic_slot] = CachedInst {
                                                ir: d.0,
                                                len: d.1,
                                                op: d.2,
                                            };
                                            bus.icache_tags[ic_slot] = bail_pa;
                                            bus.mark_code_page(bail_pa);
                                        }
                                        d
                                    }
                                    Err(trap) => {
                                        self.take_trap(trap, self.pc);
                                        bus.clear_hart_reservation(self.hart_id);
                                        return commit_block_batch(
                                            self,
                                            bus,
                                            executed,
                                            inhibit_instret,
                                            tick_clint,
                                        );
                                    }
                                }
                            };
                            let _bail_is_store = matches!(
                                op,
                                DecodedOp::Store { .. }
                                    | DecodedOp::StoreFp { .. }
                                    | DecodedOp::Amo { .. }
                            );
                            match self.execute_op(bus, op, ir, inst_len as u32) {
                                Ok(next_pc) => {
                                    self.pc = next_pc;
                                    executed += 1;
                                }
                                Err(trap) => {
                                    self.take_trap(trap, self.pc);
                                    bus.clear_hart_reservation(self.hart_id);
                                    return commit_block_batch(
                                        self,
                                        bus,
                                        executed,
                                        inhibit_instret,
                                        tick_clint,
                                    );
                                }
                            }
                            if let Some(action) = bus.syscon_action {
                                self.handle_syscon_action(action);
                            }
                            return commit_block_batch(
                                self,
                                bus,
                                executed,
                                inhibit_instret,
                                tick_clint,
                            );
                        }
                        break 'same_page_chain;
                    }
                }

                let count = (bus.block_cache[slot].len as usize).min(budget - executed);
                let has_store = bus.block_cache[slot].has_store;
                let mut trap_or_halt = false;
                for i in 0..count {
                    let inst = bus.block_cache[slot].insts[i];
                    let cur_pc = self.pc;
                    match self.execute_op(bus, inst.op, inst.ir, inst.len as u32) {
                        Ok(next_pc) => {
                            if check_prof {
                                if let Some(prof) = &mut self.profiler {
                                    prof.record(cur_pc as u64, prof_flow_for_op(inst.op, next_pc));
                                }
                            }
                            self.pc = next_pc;
                            executed += 1;
                        }
                        Err(trap) => {
                            if check_prof {
                                if let Some(prof) = &mut self.profiler {
                                    prof.record(cur_pc as u64, ProfFlow::Step);
                                }
                            }
                            self.take_trap(trap, self.pc);
                            bus.clear_hart_reservation(self.hart_id);
                            trap_or_halt = true;
                            break;
                        }
                    }
                    if (has_store
                        && (bus.block_page_gen[page_idx] != page_gen
                            || bus.block_global_gen != global_gen
                            || bus.syscon_action.is_some()
                            || bus.tohost_value.is_some()))
                        || (check_wp && self.hit_watchpoint.is_some())
                    {
                        if let Some(action) = bus.syscon_action {
                            self.handle_syscon_action(action);
                        }
                        trap_or_halt = true;
                        break;
                    }
                }
                if trap_or_halt || self.halted || self.wfi || executed >= budget {
                    if trap_or_halt || self.halted || self.wfi {
                        return commit_block_batch(
                            self,
                            bus,
                            executed,
                            inhibit_instret,
                            tick_clint,
                        );
                    }
                    break 'same_page_chain;
                }
                if (self.pc & !0xFFF) != page_va || (self.pc & !self.csr.ialign_mask) != 0 {
                    break 'same_page_chain;
                }
                if has_store {
                    page_gen = bus.block_page_gen[page_idx];
                    global_gen = bus.block_global_gen;
                }
                fetch_pa = page_pa | (self.pc & 0xFFF);
                slot = ((fetch_pa >> 1) as usize) & BLOCK_CACHE_MASK;
            }
        }

        commit_block_batch(self, bus, executed, inhibit_instret, tick_clint)
    }
}

#[inline(always)]
fn commit_block_batch(
    hart: &mut Hart,
    bus: &mut Bus,
    executed: usize,
    inhibit_instret: bool,
    tick_clint: bool,
) -> usize {
    if executed > 0 {
        let next_poll = (hart.poll_tick as usize).saturating_add(executed);
        let crossed_poll = next_poll >= 256;
        hart.poll_tick = if crossed_poll { 255 } else { next_poll as u8 };
        if !inhibit_instret {
            hart.instret = hart.instret.wrapping_add(executed as u64);
        }
        if bus.dma_touched {
            hart.reservation = None;
            bus.dma_touched = false;
        }
        if tick_clint {
            bus.clint.tick(executed as u64);
            if crossed_poll {
                bus.sync_irqs(true);
            }
        }
        if let Some(action) = bus.syscon_action {
            hart.handle_syscon_action(action);
        }
    }
    executed
}

impl Hart {
    #[inline(always)]
    pub fn step_with(&mut self, bus: &mut Bus, tick_clint: bool) {
        if self.halted {
            return;
        }
        bus.active_hart = self.hart_id;

        self.poll_tick = self.poll_tick.wrapping_add(1);
        let (meip, seip) = bus.plic.hart_eip(self.hart_id);
        let maybe_irq = self.wfi
            || self.poll_tick == 0
            || (self.csr.mie != 0
                && (bus.clint.timer_pending_hart(self.hart_id)
                    || bus.clint.software_pending_hart(self.hart_id)
                    || ((self.csr.menvcfgh & MENVCFGH_STCE) != 0
                        && bus.clint.mtime >= self.csr.stimecmp)
                    || meip
                    || seip
                    || self.csr.sw_mip != 0));
        if maybe_irq {
            if let Some(irq) = self.check_pending_interrupt(bus) {
                self.take_trap(irq, self.pc);
                bus.clear_hart_reservation(self.hart_id);
                if tick_clint {
                    bus.clint.tick(1);
                }
                return;
            }
        }

        if self.wfi {
            if tick_clint {
                bus.clint.tick(1);
            }
            return;
        }

        if (self.pc & !self.csr.ialign_mask) != 0 {
            self.take_trap(Trap::InstructionAddressMisaligned(self.pc), self.pc);
            bus.clear_hart_reservation(self.hart_id);
            if tick_clint {
                bus.clint.tick(1);
            }
            return;
        }

        if self
            .csr
            .match_trigger(self.priv_mode, MCONTROL_EXEC, self.pc, 2)
        {
            self.take_trap(Trap::Breakpoint(self.pc), self.pc);
            bus.clear_hart_reservation(self.hart_id);
            if tick_clint {
                bus.clint.tick(1);
            }
            return;
        }

        let fetch_size = if self.enable_c { 2 } else { 4 };
        let fetch_pa = match self.translate(bus, self.pc, AccessType::Fetch, fetch_size) {
            Ok(pa) => pa,
            Err(trap) => {
                self.take_trap(trap, self.pc);
                bus.clear_hart_reservation(self.hart_id);
                if tick_clint {
                    bus.clint.tick(1);
                }
                return;
            }
        };

        let slot = ((fetch_pa >> 1) as usize) & ICACHE_MASK;
        let (ir, inst_len, op) = if self.cache_enabled && bus.icache_tags[slot] == fetch_pa {
            let entry = bus.decode_cache[slot];
            if self.enable_c && entry.len == 4 {
                if let Err(trap) = self.check_pmp(self.pc, fetch_pa, 4, AccessType::Fetch) {
                    self.take_trap(trap, self.pc);
                    bus.clear_hart_reservation(self.hart_id);
                    if tick_clint {
                        bus.clint.tick(1);
                    }
                    return;
                }
            }
            (entry.ir, entry.len, entry.op)
        } else {
            let (ir, inst_len, op) = match self.fetch_and_decode(bus, self.pc, fetch_pa) {
                Ok(decoded) => decoded,
                Err(trap) => {
                    self.take_trap(trap, self.pc);
                    bus.clear_hart_reservation(self.hart_id);
                    if tick_clint {
                        bus.clint.tick(1);
                    }
                    return;
                }
            };
            if self.cache_enabled && !(self.enable_c && inst_len == 4 && (self.pc & 0xFFF) == 0xFFE)
            {
                bus.decode_cache[slot] = CachedInst {
                    ir,
                    len: inst_len,
                    op,
                };
                bus.icache_tags[slot] = fetch_pa;
                bus.mark_code_page(fetch_pa);
            }
            (ir, inst_len, op)
        };

        if self.trace {
            self.trace_inst(ir, inst_len);
        }

        let cur_pc = self.pc;
        let retired = match self.execute_op(bus, op, ir, inst_len as u32) {
            Ok(next_pc) => {
                if let Some(prof) = &mut self.profiler {
                    prof.record(cur_pc as u64, prof_flow_for_op(op, next_pc));
                }
                self.pc = next_pc;
                true
            }
            Err(trap) => {
                if let Some(prof) = &mut self.profiler {
                    prof.record(cur_pc as u64, ProfFlow::Step);
                }
                self.take_trap(trap, self.pc);
                bus.clear_hart_reservation(self.hart_id);
                false
            }
        };

        if bus.dma_touched {
            self.reservation = None;
            bus.dma_touched = false;
        }

        if retired && (self.csr.mcountinhibit & 0x4) == 0 {
            self.instret = self.instret.wrapping_add(1);
        }
        if tick_clint {
            bus.clint.tick(1);
        }

        if let Some(action) = bus.syscon_action {
            self.handle_syscon_action(action);
        }
    }

    #[inline]
    fn fetch_and_decode(
        &mut self,
        bus: &mut Bus,
        va: u32,
        pa: u32,
    ) -> Result<(u32, u8, DecodedOp), Trap> {
        if !self.enable_c {
            let ir = bus.fetch32(pa)?;
            return Ok((ir, 4, decode_op(ir)));
        }
        let lo = bus.fetch16(pa)?;
        if (lo & 0x3) != 0x3 {
            let op = match rvc::expand_fd(lo, self.enable_f, self.enable_d) {
                Some(expanded) => decode_op(expanded),
                None => DecodedOp::Illegal,
            };
            Ok((lo as u32, 2, op))
        } else {
            let hi_va = va.wrapping_add(2);
            // If the 32-bit instruction straddles a 4 KiB page boundary, translate the upper halfword.
            let hi_pa = if (va & 0xFFF) == 0xFFE {
                self.translate(bus, hi_va, AccessType::Fetch, 2)?
            } else {
                let p = pa.wrapping_add(2);
                self.check_pmp(hi_va, p, 2, AccessType::Fetch)?;
                p
            };
            let hi = bus.fetch16(hi_pa)?;
            let ir = (lo as u32) | ((hi as u32) << 16);
            Ok((ir, 4, decode_op(ir)))
        }
    }

    /// Transitions into M-mode or delegated S-mode trap handler for `trap` occurring at `current_pc`.
    pub fn take_trap(&mut self, trap: Trap, current_pc: u32) {
        let cause = trap.mcause();
        let cause_bit = 1u32 << (cause & 0x1F);
        let delegated = self.priv_mode < PRIV_MACHINE
            && if trap.is_interrupt() {
                (self.csr.mideleg & cause_bit) != 0
            } else {
                (self.csr.medeleg & cause_bit) != 0
            };

        if (self.log_flags & (LOG_TRAP | LOG_IRQ)) != 0 {
            self.log_trap_event(trap, current_pc, delegated);
        }

        if delegated {
            self.csr.sepc = current_pc & self.csr.ialign_mask;
            self.csr.scause = cause;
            self.csr.stval = trap.mtval();

            let sie = (self.csr.mstatus & MSTATUS_SIE) >> 1;
            let spp = if self.priv_mode == PRIV_SUPERVISOR {
                MSTATUS_SPP
            } else {
                0
            };
            self.csr.mstatus =
                (self.csr.mstatus & !(MSTATUS_SPIE | MSTATUS_SIE | MSTATUS_SPP)) | (sie << 5) | spp;
            self.priv_mode = PRIV_SUPERVISOR;

            let base = self.csr.stvec & !0x3;
            if (self.csr.stvec & 0x3) == 1 && trap.is_interrupt() {
                let irq_num = cause & 0x7FFF_FFFF;
                self.pc = base.wrapping_add(irq_num.wrapping_mul(4));
            } else {
                self.pc = base;
            }
        } else {
            self.csr.mepc = current_pc & self.csr.ialign_mask;
            self.csr.mcause = cause;
            self.csr.mtval = trap.mtval();

            let mie = (self.csr.mstatus & MSTATUS_MIE) >> 3;
            let mpp = (self.priv_mode as u32) & 0x3;
            self.csr.mstatus = (self.csr.mstatus
                & !(MSTATUS_MPIE | MSTATUS_MIE | MSTATUS_MPP_MASK))
                | (mie << 7)
                | (mpp << 11);
            self.priv_mode = PRIV_MACHINE;

            let base = self.csr.mtvec & !0x3;
            if (self.csr.mtvec & 0x3) == 1 && trap.is_interrupt() {
                let irq_num = cause & 0x7FFF_FFFF;
                self.pc = base.wrapping_add(irq_num.wrapping_mul(4));
            } else {
                self.pc = base;
            }
        }

        self.reservation = None;
        self.wfi = false;
    }

    /// Returns from an M-mode trap handler via `MRET`.
    pub fn mret(&mut self) {
        let mpie = (self.csr.mstatus & MSTATUS_MPIE) >> 7;
        let mpp = ((self.csr.mstatus & MSTATUS_MPP_MASK) >> 11) as u8;
        self.priv_mode = match mpp {
            PRIV_MACHINE => PRIV_MACHINE,
            PRIV_SUPERVISOR => PRIV_SUPERVISOR,
            _ => PRIV_USER,
        };
        let mprv_clear = if self.priv_mode != PRIV_MACHINE {
            MSTATUS_MPRV
        } else {
            0
        };
        self.csr.mstatus = (self.csr.mstatus & !(MSTATUS_MIE | MSTATUS_MPP_MASK | mprv_clear))
            | (mpie << 3)
            | MSTATUS_MPIE;
        self.pc = self.csr.mepc & self.csr.ialign_mask;
    }

    /// Returns from an S-mode trap handler via `SRET`.
    pub fn sret(&mut self) {
        let spie = (self.csr.mstatus & MSTATUS_SPIE) >> 5;
        self.priv_mode = if (self.csr.mstatus & MSTATUS_SPP) != 0 {
            PRIV_SUPERVISOR
        } else {
            PRIV_USER
        };
        self.csr.mstatus = (self.csr.mstatus & !(MSTATUS_SIE | MSTATUS_SPP | MSTATUS_MPRV))
            | (spie << 1)
            | MSTATUS_SPIE;
        self.pc = self.csr.sepc & self.csr.ialign_mask;
    }

    #[inline(always)]
    fn read_mem16(&mut self, bus: &mut Bus, va: u32) -> Result<u16, Trap> {
        if bus.strict_align && (va & 0x1 != 0) {
            return Err(Trap::LoadAddressMisaligned(va));
        }
        if !Mmu::is_active(
            AccessType::Load,
            self.priv_mode,
            self.csr.mstatus,
            self.csr.satp,
        ) {
            self.check_pmp(va, va, 2, AccessType::Load)?;
            return bus.read16(va);
        }
        if (va & 0xFFF) <= 0xFFE {
            let pa = self.translate_active(bus, va, AccessType::Load, 2)?;
            return bus.read16(pa);
        }
        // Unaligned halfword straddling two virtual pages
        let pa0 = self.translate_active(bus, va, AccessType::Load, 1)?;
        let pa1 = self.translate_active(bus, va.wrapping_add(1), AccessType::Load, 1)?;
        let b0 = bus.read8(pa0)? as u16;
        let b1 = bus.read8(pa1)? as u16;
        Ok(b0 | (b1 << 8))
    }

    #[inline(always)]
    fn read_mem32(&mut self, bus: &mut Bus, va: u32) -> Result<u32, Trap> {
        if bus.strict_align && (va & 0x3 != 0) {
            return Err(Trap::LoadAddressMisaligned(va));
        }
        if !Mmu::is_active(
            AccessType::Load,
            self.priv_mode,
            self.csr.mstatus,
            self.csr.satp,
        ) {
            self.check_pmp(va, va, 4, AccessType::Load)?;
            return bus.read32(va);
        }
        if (va & 0xFFF) <= 0xFFC {
            let pa = self.translate_active(bus, va, AccessType::Load, 4)?;
            return bus.read32(pa);
        }
        let mut bytes = [0u8; 4];
        for (i, slot) in bytes.iter_mut().enumerate() {
            let pa = self.translate_active(bus, va.wrapping_add(i as u32), AccessType::Load, 1)?;
            *slot = bus.read8(pa)?;
        }
        Ok(u32::from_le_bytes(bytes))
    }

    #[inline(always)]
    fn write_mem16(&mut self, bus: &mut Bus, va: u32, val: u16) -> Result<(), Trap> {
        if bus.strict_align && (va & 0x1 != 0) {
            return Err(Trap::StoreAddressMisaligned(va));
        }
        if !Mmu::is_active(
            AccessType::Store,
            self.priv_mode,
            self.csr.mstatus,
            self.csr.satp,
        ) {
            self.check_pmp(va, va, 2, AccessType::Store)?;
            return bus.write16(va, val);
        }
        if (va & 0xFFF) <= 0xFFE {
            let pa = self.translate_active(bus, va, AccessType::Store, 2)?;
            return bus.write16(pa, val);
        }
        let bytes = val.to_le_bytes();
        let pa0 = self.translate_active(bus, va, AccessType::Store, 1)?;
        let pa1 = self.translate_active(bus, va.wrapping_add(1), AccessType::Store, 1)?;
        bus.write8(pa0, bytes[0])?;
        bus.write8(pa1, bytes[1])
    }

    #[inline(always)]
    fn write_mem32(&mut self, bus: &mut Bus, va: u32, val: u32) -> Result<(), Trap> {
        if bus.strict_align && (va & 0x3 != 0) {
            return Err(Trap::StoreAddressMisaligned(va));
        }
        if !Mmu::is_active(
            AccessType::Store,
            self.priv_mode,
            self.csr.mstatus,
            self.csr.satp,
        ) {
            self.check_pmp(va, va, 4, AccessType::Store)?;
            return bus.write32(va, val);
        }
        if (va & 0xFFF) <= 0xFFC {
            let pa = self.translate_active(bus, va, AccessType::Store, 4)?;
            return bus.write32(pa, val);
        }
        let bytes = val.to_le_bytes();
        for (i, &b) in bytes.iter().enumerate() {
            let pa = self.translate_active(bus, va.wrapping_add(i as u32), AccessType::Store, 1)?;
            bus.write8(pa, b)?;
        }
        Ok(())
    }

    fn read_mem64(&mut self, bus: &mut Bus, va: u32) -> Result<u64, Trap> {
        if bus.strict_align && (va & 0x7 != 0) {
            return Err(Trap::LoadAddressMisaligned(va));
        }
        let lo = self.read_mem32(bus, va)? as u64;
        let hi = self.read_mem32(bus, va.wrapping_add(4))? as u64;
        Ok(lo | (hi << 32))
    }

    fn write_mem64(&mut self, bus: &mut Bus, va: u32, val: u64) -> Result<(), Trap> {
        if bus.strict_align && (va & 0x7 != 0) {
            return Err(Trap::StoreAddressMisaligned(va));
        }
        self.write_mem32(bus, va, val as u32)?;
        self.write_mem32(bus, va.wrapping_add(4), (val >> 32) as u32)
    }

    #[inline(always)]
    fn execute_op(
        &mut self,
        bus: &mut Bus,
        op: DecodedOp,
        raw_ir: u32,
        inst_len: u32,
    ) -> Result<u32, Trap> {
        let align_err_mask = if self.enable_c { 0x1 } else { 0x3 };
        match op {
            DecodedOp::Lui { rd, imm } => {
                self.set_reg(rd as u32, imm);
                Ok(self.pc.wrapping_add(inst_len))
            }
            DecodedOp::Auipc { rd, imm } => {
                self.set_reg(rd as u32, self.pc.wrapping_add(imm));
                Ok(self.pc.wrapping_add(inst_len))
            }
            DecodedOp::Jal { rd, offset } => {
                let target = self.pc.wrapping_add(offset);
                if target & align_err_mask != 0 {
                    return Err(Trap::InstructionAddressMisaligned(target));
                }
                if let Some(cov) = &mut self.coverage {
                    cov.record_edge(self.pc, target);
                }
                self.set_reg(rd as u32, self.pc.wrapping_add(inst_len));
                Ok(target)
            }
            DecodedOp::Jalr { rd, rs1, offset } => {
                let target = self.reg(rs1 as u32).wrapping_add(offset) & !1;
                if target & align_err_mask != 0 {
                    return Err(Trap::InstructionAddressMisaligned(target));
                }
                if let Some(cov) = &mut self.coverage {
                    cov.record_edge(self.pc, target);
                }
                self.set_reg(rd as u32, self.pc.wrapping_add(inst_len));
                Ok(target)
            }
            DecodedOp::Branch {
                f3,
                rs1,
                rs2,
                offset,
            } => {
                let a = self.reg(rs1 as u32);
                let b = self.reg(rs2 as u32);
                let take = match f3 {
                    0x0 => a == b,
                    0x1 => a != b,
                    0x4 => (a as i32) < (b as i32),
                    0x5 => (a as i32) >= (b as i32),
                    0x6 => a < b,
                    0x7 => a >= b,
                    _ => unreachable!(),
                };
                if let Some(cmp) = self.cmp_log.as_deref_mut() {
                    let op = match f3 {
                        0x0 => Some(CmpOp::Eq),
                        0x1 => Some(CmpOp::Ne),
                        0x4 => Some(CmpOp::LtS),
                        0x5 => Some(CmpOp::GeS),
                        0x6 => Some(CmpOp::LtU),
                        0x7 => Some(CmpOp::GeU),
                        _ => None,
                    };
                    if let Some(op) = op {
                        cmp.record(self.pc, op, a, b, take);
                    }
                }
                if take {
                    let target = self.pc.wrapping_add(offset);
                    if target & align_err_mask != 0 {
                        return Err(Trap::InstructionAddressMisaligned(target));
                    }
                    if let Some(cov) = &mut self.coverage {
                        cov.record_edge(self.pc, target);
                    }
                    Ok(target)
                } else {
                    let fallthrough = self.pc.wrapping_add(inst_len);
                    if let Some(cov) = &mut self.coverage {
                        cov.record_edge(self.pc, fallthrough);
                    }
                    Ok(fallthrough)
                }
            }
            DecodedOp::Load {
                f3,
                rd,
                rs1,
                offset,
            } => {
                let va = self.reg(rs1 as u32).wrapping_add(offset);
                let size = match f3 & 0x3 {
                    0 => 1,
                    1 => 2,
                    _ => 4,
                };
                self.check_watchpoint(va, size, 0x2);
                if self
                    .csr
                    .match_trigger(self.priv_mode, MCONTROL_LOAD, va, size)
                {
                    return Err(Trap::Breakpoint(va));
                }
                let val = match f3 {
                    0x0 => {
                        let pa = self.translate(bus, va, AccessType::Load, 1)?;
                        bus.read8(pa)? as i8 as i32 as u32
                    }
                    0x1 => self.read_mem16(bus, va)? as i16 as i32 as u32,
                    0x2 => self.read_mem32(bus, va)?,
                    0x4 => {
                        let pa = self.translate(bus, va, AccessType::Load, 1)?;
                        bus.read8(pa)? as u32
                    }
                    0x5 => self.read_mem16(bus, va)? as u32,
                    _ => unreachable!(),
                };
                if (self.log_flags & LOG_MMIO) != 0 && va < RAM_BASE {
                    self.log_mmio(va, false, val, size);
                }
                self.set_reg(rd as u32, val);
                Ok(self.pc.wrapping_add(inst_len))
            }
            DecodedOp::Store {
                f3,
                rs1,
                rs2,
                offset,
            } => {
                let va = self.reg(rs1 as u32).wrapping_add(offset);
                let val = self.reg(rs2 as u32);
                let size = 1u32 << (f3 & 0x3);
                self.check_watchpoint(va, size, 0x1);
                if self
                    .csr
                    .match_trigger(self.priv_mode, MCONTROL_STORE, va, size)
                {
                    return Err(Trap::Breakpoint(va));
                }
                match f3 {
                    0x0 => {
                        let pa = self.translate(bus, va, AccessType::Store, 1)?;
                        bus.write8(pa, val as u8)?;
                    }
                    0x1 => self.write_mem16(bus, va, val as u16)?,
                    0x2 => self.write_mem32(bus, va, val)?,
                    _ => unreachable!(),
                }
                if (self.log_flags & LOG_MMIO) != 0 && va < RAM_BASE {
                    self.log_mmio(va, true, val, size);
                }
                Ok(self.pc.wrapping_add(inst_len))
            }
            DecodedOp::Addi { rd, rs1, imm } => {
                self.set_reg(rd as u32, self.reg(rs1 as u32).wrapping_add(imm));
                Ok(self.pc.wrapping_add(inst_len))
            }
            DecodedOp::Slti { rd, rs1, imm } => {
                let a = self.reg(rs1 as u32);
                let val = ((a as i32) < (imm as i32)) as u32;
                if let Some(cmp) = self.cmp_log.as_deref_mut() {
                    cmp.record(self.pc, CmpOp::LtS, a, imm, val != 0);
                }
                self.set_reg(rd as u32, val);
                Ok(self.pc.wrapping_add(inst_len))
            }
            DecodedOp::Sltiu { rd, rs1, imm } => {
                let a = self.reg(rs1 as u32);
                let val = (a < imm) as u32;
                if let Some(cmp) = self.cmp_log.as_deref_mut() {
                    cmp.record(self.pc, CmpOp::LtU, a, imm, val != 0);
                }
                self.set_reg(rd as u32, val);
                Ok(self.pc.wrapping_add(inst_len))
            }
            DecodedOp::Xori { rd, rs1, imm } => {
                self.set_reg(rd as u32, self.reg(rs1 as u32) ^ imm);
                Ok(self.pc.wrapping_add(inst_len))
            }
            DecodedOp::Ori { rd, rs1, imm } => {
                self.set_reg(rd as u32, self.reg(rs1 as u32) | imm);
                Ok(self.pc.wrapping_add(inst_len))
            }
            DecodedOp::Andi { rd, rs1, imm } => {
                self.set_reg(rd as u32, self.reg(rs1 as u32) & imm);
                Ok(self.pc.wrapping_add(inst_len))
            }
            DecodedOp::Slli { rd, rs1, shamt } => {
                self.set_reg(rd as u32, self.reg(rs1 as u32).wrapping_shl(shamt as u32));
                Ok(self.pc.wrapping_add(inst_len))
            }
            DecodedOp::Srli { rd, rs1, shamt } => {
                self.set_reg(rd as u32, self.reg(rs1 as u32).wrapping_shr(shamt as u32));
                Ok(self.pc.wrapping_add(inst_len))
            }
            DecodedOp::Srai { rd, rs1, shamt } => {
                let val = ((self.reg(rs1 as u32) as i32).wrapping_shr(shamt as u32)) as u32;
                self.set_reg(rd as u32, val);
                Ok(self.pc.wrapping_add(inst_len))
            }
            DecodedOp::Op { kind, rd, rs1, rs2 } => {
                let a = self.reg(rs1 as u32);
                let b = self.reg(rs2 as u32);
                let val = match kind {
                    0 => a.wrapping_add(b),
                    1 => a.wrapping_sub(b),
                    2 => a.wrapping_shl(b & 0x1F),
                    3 => {
                        let val = ((a as i32) < (b as i32)) as u32;
                        if let Some(cmp) = self.cmp_log.as_deref_mut() {
                            cmp.record(self.pc, CmpOp::LtS, a, b, val != 0);
                        }
                        val
                    }
                    4 => {
                        let val = (a < b) as u32;
                        if let Some(cmp) = self.cmp_log.as_deref_mut() {
                            cmp.record(self.pc, CmpOp::LtU, a, b, val != 0);
                        }
                        val
                    }
                    5 => a ^ b,
                    6 => a.wrapping_shr(b & 0x1F),
                    7 => ((a as i32).wrapping_shr(b & 0x1F)) as u32,
                    8 => a | b,
                    9 => a & b,
                    10 => a.wrapping_mul(b),
                    11 => (((a as i32 as i64) * (b as i32 as i64)) >> 32) as u32,
                    12 => (((a as i32 as i64) * (b as u64 as i64)) >> 32) as u32,
                    13 => (((a as u64) * (b as u64)) >> 32) as u32,
                    14 => {
                        if b == 0 {
                            0xFFFF_FFFF
                        } else if a == 0x8000_0000 && b == 0xFFFF_FFFF {
                            0x8000_0000
                        } else {
                            ((a as i32) / (b as i32)) as u32
                        }
                    }
                    15 => a.checked_div(b).unwrap_or(0xFFFF_FFFF),
                    16 => {
                        if b == 0 {
                            a
                        } else if a == 0x8000_0000 && b == 0xFFFF_FFFF {
                            0
                        } else {
                            ((a as i32) % (b as i32)) as u32
                        }
                    }
                    17 => a.checked_rem(b).unwrap_or(a),
                    18..=34 => {
                        if !self.enable_b {
                            return Err(Trap::IllegalInstruction(raw_ir));
                        }
                        match kind {
                            18 => a.wrapping_shl(1).wrapping_add(b),
                            19 => a.wrapping_shl(2).wrapping_add(b),
                            20 => a.wrapping_shl(3).wrapping_add(b),
                            21 => a & !b,
                            22 => a | !b,
                            23 => !(a ^ b),
                            24 => ((a as i32).min(b as i32)) as u32,
                            25 => a.min(b),
                            26 => ((a as i32).max(b as i32)) as u32,
                            27 => a.max(b),
                            28 => a.rotate_left(b & 0x1F),
                            29 => a.rotate_right(b & 0x1F),
                            30 => a & !(1u32 << (b & 0x1F)),
                            31 => (a >> (b & 0x1F)) & 1,
                            32 => a ^ (1u32 << (b & 0x1F)),
                            33 => a | (1u32 << (b & 0x1F)),
                            34 => a & 0xFFFF,
                            _ => unreachable!(),
                        }
                    }
                    35 | 36 => {
                        if !self.enable_zicond {
                            return Err(Trap::IllegalInstruction(raw_ir));
                        }
                        if kind == 35 {
                            if b == 0 {
                                0
                            } else {
                                a
                            }
                        } else if b != 0 {
                            0
                        } else {
                            a
                        }
                    }
                    _ => unreachable!(),
                };
                self.set_reg(rd as u32, val);
                Ok(self.pc.wrapping_add(inst_len))
            }
            DecodedOp::UnaryB { kind, rd, rs1 } => {
                if !self.enable_b {
                    return Err(Trap::IllegalInstruction(raw_ir));
                }
                let a = self.reg(rs1 as u32);
                let val = match kind {
                    0 => a.leading_zeros(),
                    1 => a.trailing_zeros(),
                    2 => a.count_ones(),
                    3 => (a as i8 as i32) as u32,
                    4 => (a as i16 as i32) as u32,
                    5 => {
                        let bytes = a.to_le_bytes();
                        let out = [
                            if bytes[0] != 0 { 0xFF } else { 0 },
                            if bytes[1] != 0 { 0xFF } else { 0 },
                            if bytes[2] != 0 { 0xFF } else { 0 },
                            if bytes[3] != 0 { 0xFF } else { 0 },
                        ];
                        u32::from_le_bytes(out)
                    }
                    6 => a.swap_bytes(),
                    _ => unreachable!(),
                };
                self.set_reg(rd as u32, val);
                Ok(self.pc.wrapping_add(inst_len))
            }
            DecodedOp::ImmB {
                kind,
                rd,
                rs1,
                shamt,
            } => {
                if !self.enable_b {
                    return Err(Trap::IllegalInstruction(raw_ir));
                }
                let a = self.reg(rs1 as u32);
                let s = shamt as u32;
                let val = match kind {
                    0 => a.rotate_right(s),
                    1 => a & !(1u32 << s),
                    2 => (a >> s) & 1,
                    3 => a ^ (1u32 << s),
                    4 => a | (1u32 << s),
                    _ => unreachable!(),
                };
                self.set_reg(rd as u32, val);
                Ok(self.pc.wrapping_add(inst_len))
            }
            DecodedOp::Fence => Ok(self.pc.wrapping_add(inst_len)),
            DecodedOp::FenceI => {
                bus.invalidate_icache_all();
                Ok(self.pc.wrapping_add(inst_len))
            }
            DecodedOp::SfenceVma { rs1, rs2 } => {
                if self.priv_mode < PRIV_SUPERVISOR
                    || (self.priv_mode == PRIV_SUPERVISOR && (self.csr.mstatus & MSTATUS_TVM) != 0)
                {
                    return Err(Trap::IllegalInstruction(raw_ir));
                }
                let vaddr = if rs1 == 0 {
                    None
                } else {
                    Some(self.reg(rs1 as u32))
                };
                let asid = if rs2 == 0 {
                    None
                } else {
                    Some((self.reg(rs2 as u32) & 0x1FF) as u16)
                };
                if (self.log_flags & LOG_MMU) != 0 {
                    eprintln!(
                        "[mmu] sfence.vma pc={:#010x} va={vaddr:#x?} asid={asid:?}",
                        self.pc
                    );
                }
                self.mmu.flush_sfence(vaddr, asid);
                Ok(self.pc.wrapping_add(inst_len))
            }
            DecodedOp::Amo { f5, rd, rs1, rs2 } => {
                self.execute_amo(bus, raw_ir, f5, rd as u32, rs1 as u32, rs2 as u32)?;
                Ok(self.pc.wrapping_add(inst_len))
            }
            DecodedOp::Ecall => match self.priv_mode {
                PRIV_MACHINE => Err(Trap::EnvironmentCallFromMMode),
                PRIV_SUPERVISOR => Err(Trap::EnvironmentCallFromSMode),
                _ => Err(Trap::EnvironmentCallFromUMode),
            },
            DecodedOp::Ebreak => Err(Trap::Breakpoint(self.pc)),
            DecodedOp::Sret => {
                if self.priv_mode < PRIV_SUPERVISOR
                    || (self.priv_mode == PRIV_SUPERVISOR && (self.csr.mstatus & MSTATUS_TSR) != 0)
                {
                    return Err(Trap::IllegalInstruction(raw_ir));
                }
                self.sret();
                Ok(self.pc)
            }
            DecodedOp::Mret => {
                if self.priv_mode != PRIV_MACHINE {
                    return Err(Trap::IllegalInstruction(raw_ir));
                }
                self.mret();
                Ok(self.pc)
            }
            DecodedOp::Wfi => {
                if self.priv_mode < PRIV_SUPERVISOR
                    || (self.priv_mode == PRIV_SUPERVISOR && (self.csr.mstatus & MSTATUS_TW) != 0)
                {
                    return Err(Trap::IllegalInstruction(raw_ir));
                }
                self.wfi = true;
                Ok(self.pc.wrapping_add(inst_len))
            }
            DecodedOp::Csr { op, rd, rs1, csr } => {
                self.execute_csr(bus, raw_ir, op, rd as u32, rs1 as u32, csr as u32)?;
                Ok(self.pc.wrapping_add(inst_len))
            }
            DecodedOp::LoadFp {
                f3,
                rd,
                rs1,
                offset,
            } => {
                if (self.csr.mstatus & MSTATUS_FS_MASK) == 0 {
                    return Err(Trap::IllegalInstruction(raw_ir));
                }
                let va = self.reg(rs1 as u32).wrapping_add(offset);
                match f3 {
                    0x2 if self.enable_f => {
                        self.check_watchpoint(va, 4, 0x2);
                        if self.csr.match_trigger(self.priv_mode, MCONTROL_LOAD, va, 4) {
                            return Err(Trap::Breakpoint(va));
                        }
                        let val = self.read_mem32(bus, va)?;
                        self.fprs[rd as usize] = fpu::box_f32(val);
                    }
                    0x3 if self.enable_d => {
                        self.check_watchpoint(va, 8, 0x2);
                        if self.csr.match_trigger(self.priv_mode, MCONTROL_LOAD, va, 8) {
                            return Err(Trap::Breakpoint(va));
                        }
                        let val = self.read_mem64(bus, va)?;
                        self.fprs[rd as usize] = val;
                    }
                    _ => return Err(Trap::IllegalInstruction(raw_ir)),
                }
                self.csr.mstatus |= MSTATUS_FS_DIRTY;
                Ok(self.pc.wrapping_add(inst_len))
            }
            DecodedOp::StoreFp {
                f3,
                rs1,
                rs2,
                offset,
            } => {
                if (self.csr.mstatus & MSTATUS_FS_MASK) == 0 {
                    return Err(Trap::IllegalInstruction(raw_ir));
                }
                let va = self.reg(rs1 as u32).wrapping_add(offset);
                let val = self.fprs[rs2 as usize];
                match f3 {
                    0x2 if self.enable_f => {
                        self.check_watchpoint(va, 4, 0x1);
                        if self
                            .csr
                            .match_trigger(self.priv_mode, MCONTROL_STORE, va, 4)
                        {
                            return Err(Trap::Breakpoint(va));
                        }
                        self.write_mem32(bus, va, val as u32)?;
                    }
                    0x3 if self.enable_d => {
                        self.check_watchpoint(va, 8, 0x1);
                        if self
                            .csr
                            .match_trigger(self.priv_mode, MCONTROL_STORE, va, 8)
                        {
                            return Err(Trap::Breakpoint(va));
                        }
                        self.write_mem64(bus, va, val)?;
                    }
                    _ => return Err(Trap::IllegalInstruction(raw_ir)),
                }
                Ok(self.pc.wrapping_add(inst_len))
            }
            DecodedOp::Fp => {
                self.execute_fp(raw_ir)?;
                Ok(self.pc.wrapping_add(inst_len))
            }
            DecodedOp::Custom => {
                if let Some(mut ext) = self.extension.take() {
                    let mut view = HartStateView {
                        regs: &mut self.regs,
                        pc: self.pc,
                        priv_mode: self.priv_mode,
                        instret: self.instret,
                    };
                    let res = ext.execute(raw_ir, inst_len, &mut view, bus);
                    self.extension = Some(ext);
                    match res? {
                        Some(next_pc) => Ok(next_pc),
                        None => Ok(self.pc.wrapping_add(inst_len)),
                    }
                } else {
                    Err(Trap::IllegalInstruction(raw_ir))
                }
            }
            DecodedOp::Illegal => Err(Trap::IllegalInstruction(raw_ir)),
        }
    }

    fn execute_amo(
        &mut self,
        bus: &mut Bus,
        ir: u32,
        f5: u8,
        rd: u32,
        rs1: u32,
        rs2: u32,
    ) -> Result<(), Trap> {
        let va = self.reg(rs1);

        if f5 == 0x02 {
            if rs2 != 0 {
                return Err(Trap::IllegalInstruction(ir));
            }
            if va & 0x3 != 0 {
                return Err(Trap::LoadAddressMisaligned(va));
            }
            self.check_watchpoint(va, 4, 0x2);
            if self.csr.match_trigger(self.priv_mode, MCONTROL_LOAD, va, 4) {
                return Err(Trap::Breakpoint(va));
            }
            let pa = self.translate(bus, va, AccessType::Load, 4)?;
            let val = bus.read32(pa)?;
            self.reservation = Some(pa);
            bus.set_hart_reservation(self.hart_id, pa);
            self.set_reg(rd, val);
            return Ok(());
        }

        if va & 0x3 != 0 {
            if f5 == 0x03 {
                self.reservation = None;
                bus.clear_hart_reservation(self.hart_id);
            }
            return Err(Trap::StoreAddressMisaligned(va));
        }

        self.check_watchpoint(va, 4, if f5 == 0x03 { 0x1 } else { 0x3 });
        let trig_kind = if f5 == 0x03 {
            MCONTROL_STORE
        } else {
            MCONTROL_LOAD | MCONTROL_STORE
        };
        if self.csr.match_trigger(self.priv_mode, trig_kind, va, 4) {
            return Err(Trap::Breakpoint(va));
        }
        let pa = self.translate(bus, va, AccessType::Store, 4)?;

        let store_fault = |trap: Trap| match trap {
            Trap::LoadAddressMisaligned(a) => Trap::StoreAddressMisaligned(a),
            Trap::LoadAccessFault(a) => Trap::StoreAccessFault(a),
            Trap::LoadPageFault(a) => Trap::StorePageFault(a),
            other => other,
        };

        if f5 == 0x03 {
            let reserved = self.reservation.take() == Some(pa)
                && bus.smp_reservations[self.hart_id] == Some(pa);
            bus.clear_hart_reservation(self.hart_id);
            if reserved {
                let val2 = self.reg(rs2);
                bus.write32(pa, val2)?;
                self.set_reg(rd, 0);
            } else {
                self.set_reg(rd, 1);
            }
            return Ok(());
        }

        let val2 = self.reg(rs2);
        let old = bus.read32(pa).map_err(store_fault)?;
        let new = match f5 {
            0x01 => val2,
            0x00 => old.wrapping_add(val2),
            0x04 => old ^ val2,
            0x0C => old & val2,
            0x08 => old | val2,
            0x10 => ((old as i32).min(val2 as i32)) as u32,
            0x14 => ((old as i32).max(val2 as i32)) as u32,
            0x18 => old.min(val2),
            0x1C => old.max(val2),
            _ => return Err(Trap::IllegalInstruction(ir)),
        };
        bus.write32(pa, new)?;
        self.set_reg(rd, old);
        Ok(())
    }

    #[inline]
    fn resolve_rm(&self, rm_field: u32, ir: u32) -> Result<u8, Trap> {
        let rm = if rm_field == 7 {
            (self.csr.fcsr >> 5) & 0x7
        } else {
            rm_field
        };
        if rm <= 4 {
            Ok(rm as u8)
        } else {
            Err(Trap::IllegalInstruction(ir))
        }
    }

    fn execute_fp(&mut self, ir: u32) -> Result<(), Trap> {
        if (!self.enable_f && !self.enable_d) || (self.csr.mstatus & MSTATUS_FS_MASK) == 0 {
            return Err(Trap::IllegalInstruction(ir));
        }
        let op = decode::opcode(ir);
        let rd = decode::rd(ir);
        let f3 = decode::funct3(ir);
        let rs1 = decode::rs1(ir);
        let rs2 = decode::rs2(ir);
        let f7 = decode::funct7(ir);
        let fmt = f7 & 0x3;

        if matches!(op, 0x43 | 0x47 | 0x4B | 0x4F) {
            let rm = self.resolve_rm(f3, ir)?;
            let rs3 = (f7 >> 2) as usize;
            let neg_ab = op == 0x4B || op == 0x4F;
            let neg_c = op == 0x47 || op == 0x4F;
            match fmt {
                0 if self.enable_f => {
                    let a = fpu::unbox_f32(self.fprs[rs1 as usize]);
                    let b = fpu::unbox_f32(self.fprs[rs2 as usize]);
                    let c = fpu::unbox_f32(self.fprs[rs3]);
                    let (res, flags) = fpu::f32_fma(rm, a, b, c, neg_ab, neg_c);
                    self.fprs[rd as usize] = fpu::box_f32(res);
                    self.csr.fcsr |= flags & 0x1F;
                    self.csr.mstatus |= MSTATUS_FS_DIRTY;
                    return Ok(());
                }
                1 if self.enable_d => {
                    let (res, flags) = fpu::f64_fma(
                        rm,
                        self.fprs[rs1 as usize],
                        self.fprs[rs2 as usize],
                        self.fprs[rs3],
                        neg_ab,
                        neg_c,
                    );
                    self.fprs[rd as usize] = res;
                    self.csr.fcsr |= flags & 0x1F;
                    self.csr.mstatus |= MSTATUS_FS_DIRTY;
                    return Ok(());
                }
                _ => return Err(Trap::IllegalInstruction(ir)),
            }
        }

        // OP-FP (0x53)
        let f5 = f7 >> 2;
        if fmt == 0 && self.enable_f {
            let a = fpu::unbox_f32(self.fprs[rs1 as usize]);
            let b = fpu::unbox_f32(self.fprs[rs2 as usize]);
            match f5 {
                0x00..=0x03 => {
                    let rm = self.resolve_rm(f3, ir)?;
                    let (res, flags) = match f5 {
                        0x00 => fpu::f32_add(rm, a, b),
                        0x01 => fpu::f32_sub(rm, a, b),
                        0x02 => fpu::f32_mul(rm, a, b),
                        _ => fpu::f32_div(rm, a, b),
                    };
                    self.fprs[rd as usize] = fpu::box_f32(res);
                    self.csr.fcsr |= flags & 0x1F;
                    self.csr.mstatus |= MSTATUS_FS_DIRTY;
                }
                0x0B if rs2 == 0 => {
                    let rm = self.resolve_rm(f3, ir)?;
                    let (res, flags) = fpu::f32_sqrt(rm, a);
                    self.fprs[rd as usize] = fpu::box_f32(res);
                    self.csr.fcsr |= flags & 0x1F;
                    self.csr.mstatus |= MSTATUS_FS_DIRTY;
                }
                0x04 => {
                    let sbit = match f3 {
                        0x0 => b & (1 << 31),
                        0x1 => (b ^ (1 << 31)) & (1 << 31),
                        0x2 => (a ^ b) & (1 << 31),
                        _ => return Err(Trap::IllegalInstruction(ir)),
                    };
                    let res = (a & !(1 << 31)) | sbit;
                    self.fprs[rd as usize] = fpu::box_f32(res);
                    self.csr.mstatus |= MSTATUS_FS_DIRTY;
                }
                0x05 => {
                    let (res, flags) = match f3 {
                        0x0 => fpu::f32_min(a, b),
                        0x1 => fpu::f32_max(a, b),
                        _ => return Err(Trap::IllegalInstruction(ir)),
                    };
                    self.fprs[rd as usize] = fpu::box_f32(res);
                    self.csr.fcsr |= flags & 0x1F;
                    self.csr.mstatus |= MSTATUS_FS_DIRTY;
                }
                0x08 if rs2 == 1 && self.enable_d => {
                    let rm = self.resolve_rm(f3, ir)?;
                    let (res, flags) = fpu::f64_to_f32(rm, self.fprs[rs1 as usize]);
                    self.fprs[rd as usize] = fpu::box_f32(res);
                    self.csr.fcsr |= flags & 0x1F;
                    self.csr.mstatus |= MSTATUS_FS_DIRTY;
                }
                0x14 => {
                    let (res, flags) = match f3 {
                        0x0 => fpu::f32_le(a, b),
                        0x1 => fpu::f32_lt(a, b),
                        0x2 => fpu::f32_eq(a, b),
                        _ => return Err(Trap::IllegalInstruction(ir)),
                    };
                    self.set_reg(rd, res);
                    let f = flags & 0x1F;
                    if f != 0 {
                        self.csr.fcsr |= f;
                        self.csr.mstatus |= MSTATUS_FS_DIRTY;
                    }
                }
                0x18 if rs2 <= 1 => {
                    let rm = self.resolve_rm(f3, ir)?;
                    let (res, flags) = if rs2 == 0 {
                        fpu::f32_to_i32(rm, a)
                    } else {
                        fpu::f32_to_u32(rm, a)
                    };
                    self.set_reg(rd, res);
                    let f = flags & 0x1F;
                    if f != 0 {
                        self.csr.fcsr |= f;
                        self.csr.mstatus |= MSTATUS_FS_DIRTY;
                    }
                }
                0x1A if rs2 <= 1 => {
                    let rm = self.resolve_rm(f3, ir)?;
                    let x = self.reg(rs1);
                    let (res, flags) = if rs2 == 0 {
                        fpu::i32_to_f32(rm, x)
                    } else {
                        fpu::u32_to_f32(rm, x)
                    };
                    self.fprs[rd as usize] = fpu::box_f32(res);
                    self.csr.fcsr |= flags & 0x1F;
                    self.csr.mstatus |= MSTATUS_FS_DIRTY;
                }
                0x1C if rs2 == 0 => match f3 {
                    0x0 => self.set_reg(rd, self.fprs[rs1 as usize] as u32),
                    0x1 => self.set_reg(rd, fpu::f32_class(a)),
                    _ => return Err(Trap::IllegalInstruction(ir)),
                },
                0x1E if rs2 == 0 && f3 == 0 => {
                    self.fprs[rd as usize] = fpu::box_f32(self.reg(rs1));
                    self.csr.mstatus |= MSTATUS_FS_DIRTY;
                }
                _ => return Err(Trap::IllegalInstruction(ir)),
            }
            return Ok(());
        }

        if fmt == 1 && self.enable_d {
            let a = self.fprs[rs1 as usize];
            let b = self.fprs[rs2 as usize];
            match f5 {
                0x00..=0x03 => {
                    let rm = self.resolve_rm(f3, ir)?;
                    let (res, flags) = match f5 {
                        0x00 => fpu::f64_add(rm, a, b),
                        0x01 => fpu::f64_sub(rm, a, b),
                        0x02 => fpu::f64_mul(rm, a, b),
                        _ => fpu::f64_div(rm, a, b),
                    };
                    self.fprs[rd as usize] = res;
                    self.csr.fcsr |= flags & 0x1F;
                    self.csr.mstatus |= MSTATUS_FS_DIRTY;
                }
                0x0B if rs2 == 0 => {
                    let rm = self.resolve_rm(f3, ir)?;
                    let (res, flags) = fpu::f64_sqrt(rm, a);
                    self.fprs[rd as usize] = res;
                    self.csr.fcsr |= flags & 0x1F;
                    self.csr.mstatus |= MSTATUS_FS_DIRTY;
                }
                0x04 => {
                    let sbit = match f3 {
                        0x0 => b & (1u64 << 63),
                        0x1 => (b ^ (1u64 << 63)) & (1u64 << 63),
                        0x2 => (a ^ b) & (1u64 << 63),
                        _ => return Err(Trap::IllegalInstruction(ir)),
                    };
                    self.fprs[rd as usize] = (a & !(1u64 << 63)) | sbit;
                    self.csr.mstatus |= MSTATUS_FS_DIRTY;
                }
                0x05 => {
                    let (res, flags) = match f3 {
                        0x0 => fpu::f64_min(a, b),
                        0x1 => fpu::f64_max(a, b),
                        _ => return Err(Trap::IllegalInstruction(ir)),
                    };
                    self.fprs[rd as usize] = res;
                    self.csr.fcsr |= flags & 0x1F;
                    self.csr.mstatus |= MSTATUS_FS_DIRTY;
                }
                0x08 if rs2 == 0 => {
                    let rm = self.resolve_rm(f3, ir)?;
                    let src = fpu::unbox_f32(a);
                    let (res, flags) = fpu::f32_to_f64(rm, src);
                    self.fprs[rd as usize] = res;
                    self.csr.fcsr |= flags & 0x1F;
                    self.csr.mstatus |= MSTATUS_FS_DIRTY;
                }
                0x14 => {
                    let (res, flags) = match f3 {
                        0x0 => fpu::f64_le(a, b),
                        0x1 => fpu::f64_lt(a, b),
                        0x2 => fpu::f64_eq(a, b),
                        _ => return Err(Trap::IllegalInstruction(ir)),
                    };
                    self.set_reg(rd, res);
                    let f = flags & 0x1F;
                    if f != 0 {
                        self.csr.fcsr |= f;
                        self.csr.mstatus |= MSTATUS_FS_DIRTY;
                    }
                }
                0x18 if rs2 <= 1 => {
                    let rm = self.resolve_rm(f3, ir)?;
                    let (res, flags) = if rs2 == 0 {
                        fpu::f64_to_i32(rm, a)
                    } else {
                        fpu::f64_to_u32(rm, a)
                    };
                    self.set_reg(rd, res);
                    let f = flags & 0x1F;
                    if f != 0 {
                        self.csr.fcsr |= f;
                        self.csr.mstatus |= MSTATUS_FS_DIRTY;
                    }
                }
                0x1A if rs2 <= 1 => {
                    let rm = self.resolve_rm(f3, ir)?;
                    let x = self.reg(rs1);
                    let (res, flags) = if rs2 == 0 {
                        fpu::i32_to_f64(rm, x)
                    } else {
                        fpu::u32_to_f64(rm, x)
                    };
                    self.fprs[rd as usize] = res;
                    self.csr.fcsr |= flags & 0x1F;
                    self.csr.mstatus |= MSTATUS_FS_DIRTY;
                }
                0x1C if rs2 == 0 && f3 == 1 => {
                    self.set_reg(rd, fpu::f64_class(a));
                }
                _ => return Err(Trap::IllegalInstruction(ir)),
            }
            return Ok(());
        }

        Err(Trap::IllegalInstruction(ir))
    }

    fn execute_csr(
        &mut self,
        bus: &Bus,
        ir: u32,
        f3: u8,
        rd: u32,
        rs1: u32,
        csr_id: u32,
    ) -> Result<(), Trap> {
        if ((csr_id >> 8) & 0x3) > (self.priv_mode as u32) {
            return Err(Trap::IllegalInstruction(ir));
        }
        if matches!(csr_id, csr_addr::FFLAGS | csr_addr::FRM | csr_addr::FCSR)
            && ((!self.enable_f && !self.enable_d) || (self.csr.mstatus & MSTATUS_FS_MASK) == 0)
        {
            return Err(Trap::IllegalInstruction(ir));
        }
        if (csr_id == csr_addr::STIMECMP || csr_id == csr_addr::STIMECMPH)
            && self.priv_mode == PRIV_SUPERVISOR
            && ((self.csr.menvcfgh & MENVCFGH_STCE) == 0 || (self.csr.mcounteren & (1 << 1)) == 0)
        {
            return Err(Trap::IllegalInstruction(ir));
        }
        if csr_id == csr_addr::SATP
            && self.priv_mode == PRIV_SUPERVISOR
            && (self.csr.mstatus & MSTATUS_TVM) != 0
        {
            return Err(Trap::IllegalInstruction(ir));
        }

        if let Some(bit) = counter_enable_bit(csr_id) {
            if self.priv_mode < PRIV_MACHINE && (self.csr.mcounteren & bit) == 0 {
                return Err(Trap::IllegalInstruction(ir));
            }
            if self.priv_mode == PRIV_USER && (self.csr.scounteren & bit) == 0 {
                return Err(Trap::IllegalInstruction(ir));
            }
        }

        let is_imm = (f3 & 0x4) != 0;
        let op = f3 & 0x3;

        if csr_id == csr_addr::MIP || csr_id == csr_addr::SIP {
            self.refresh_hw_mip(bus);
        }

        let (old, is_custom_csr) = match self.csr.read(csr_id, bus.clint.mtime, self.instret) {
            Some(v) => (v, false),
            None => match self.extension.as_ref().and_then(|e| e.read_csr(csr_id)) {
                Some(v) => (v, true),
                None => return Err(Trap::IllegalInstruction(ir)),
            },
        };

        let src = if is_imm { rs1 } else { self.reg(rs1) };

        let mut wrote = false;
        if is_custom_csr {
            let new_val = match op {
                0x1 => Some(src),
                0x2 if rs1 != 0 => Some(old | src),
                0x3 if rs1 != 0 => Some(old & !src),
                _ => None,
            };
            if let Some(val) = new_val {
                match self
                    .extension
                    .as_mut()
                    .and_then(|e| e.write_csr(csr_id, val))
                {
                    Some(Ok(())) => wrote = true,
                    _ => return Err(Trap::IllegalInstruction(ir)),
                }
            }
            self.set_reg(rd, old);
        } else {
            match op {
                0x1 => {
                    self.csr
                        .write_masked(csr_id, src, u32::MAX)
                        .map_err(|_| Trap::IllegalInstruction(ir))?;
                    wrote = true;
                    self.set_reg(rd, old);
                }
                0x2 => {
                    if rs1 != 0 {
                        self.csr
                            .write_masked(csr_id, old | src, src)
                            .map_err(|_| Trap::IllegalInstruction(ir))?;
                        wrote = true;
                    }
                    self.set_reg(rd, old);
                }
                0x3 => {
                    if rs1 != 0 {
                        self.csr
                            .write_masked(csr_id, old & !src, src)
                            .map_err(|_| Trap::IllegalInstruction(ir))?;
                        wrote = true;
                    }
                    self.set_reg(rd, old);
                }
                _ => unreachable!(),
            }
        }

        if wrote && csr_id == csr_addr::SATP {
            let new_satp = self.csr.satp;
            if (self.log_flags & LOG_MMU) != 0 {
                eprintln!(
                    "[mmu] satp pc={:#010x} {old:#010x} -> {new_satp:#010x}",
                    self.pc
                );
            }
            let mode_changed = ((old ^ new_satp) >> 31) != 0;
            let old_asid = (old >> 22) & 0x1FF;
            let new_asid = (new_satp >> 22) & 0x1FF;
            if mode_changed || old_asid == new_asid {
                self.mmu.flush_all();
            }
        } else if wrote && matches!(csr_id, csr_addr::FFLAGS | csr_addr::FRM | csr_addr::FCSR) {
            self.csr.mstatus |= MSTATUS_FS_DIRTY;
        } else if wrote
            && ((csr_addr::PMPCFG0..=csr_addr::PMPCFG3).contains(&csr_id)
                || (csr_addr::PMPADDR0..=csr_addr::PMPADDR15).contains(&csr_id))
        {
            self.mmu.flush_all();
        }

        Ok(())
    }
}

/// Single-hart wrapper owning one `Hart` and a `Bus`, preserving full backward compatibility.
pub struct Cpu {
    pub hart: Hart,
    pub bus: Bus,
}

impl Default for Cpu {
    fn default() -> Self {
        Self::new(Bus::new())
    }
}

impl core::ops::Deref for Cpu {
    type Target = Hart;
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.hart
    }
}

impl core::ops::DerefMut for Cpu {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.hart
    }
}

impl Cpu {
    /// Creates a new single-hart CPU reset to `RAM_BASE` (`0x8000_0000`) in Machine mode.
    pub fn new(bus: Bus) -> Self {
        Self {
            hart: Hart::new(0),
            bus,
        }
    }

    /// Enables or disables the RV32C (16-bit compressed instructions) extension.
    pub fn set_enable_c(&mut self, enable: bool) {
        self.hart.set_enable_c(enable);
        self.bus.invalidate_icache_all();
    }

    /// Enables or disables the RV32F (single-precision floating-point) extension.
    pub fn set_enable_f(&mut self, enable: bool) {
        self.hart.set_enable_f(enable);
        self.bus.invalidate_icache_all();
    }

    /// Enables or disables the RV32D (double-precision floating-point, implies RV32F) extension.
    pub fn set_enable_d(&mut self, enable: bool) {
        self.hart.set_enable_d(enable);
        self.bus.invalidate_icache_all();
    }

    /// Enables or disables the `Zba`/`Zbb`/`Zbs` bit-manipulation extensions.
    pub fn set_enable_b(&mut self, enable: bool) {
        self.hart.set_enable_b(enable);
        self.bus.invalidate_icache_all();
    }

    /// Enables or disables the `Zicond` conditional operations extension.
    pub fn set_enable_zicond(&mut self, enable: bool) {
        self.hart.set_enable_zicond(enable);
        self.bus.invalidate_icache_all();
    }

    /// Executes a single CPU cycle (interrupt check, translation, fetch/cache lookup, decode, execute).
    #[inline(always)]
    pub fn step(&mut self) {
        self.hart.step_with(&mut self.bus, true);
    }

    /// Runs up to `max_steps` instructions (or until `halted` or `tohost` is written).
    pub fn run_steps(&mut self, max_steps: u64) -> u64 {
        let mut count = 0;
        while count < max_steps && !self.hart.halted && self.bus.tohost_value.is_none() {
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

/// Multi-hart RV32IMA/IMAFDC machine coordinating `1..=8` harts over a shared coherent `Bus`.
pub struct Machine {
    pub harts: Vec<Hart>,
    pub bus: Bus,
}

impl Machine {
    /// Creates an SMP machine with `smp_cpus` (`1..=8`) harts sharing `bus`.
    pub fn new(bus: Bus, smp_cpus: usize) -> Self {
        let n = smp_cpus.clamp(1, crate::clint::MAX_HARTS);
        let mut harts = Vec::with_capacity(n);
        for hart_id in 0..n {
            harts.push(Hart::new(hart_id));
        }
        Self { harts, bus }
    }

    /// Enables or disables RV32C across all harts.
    pub fn set_enable_c(&mut self, enable: bool) {
        for hart in &mut self.harts {
            hart.set_enable_c(enable);
        }
        self.bus.invalidate_icache_all();
    }

    /// Enables or disables RV32F across all harts.
    pub fn set_enable_f(&mut self, enable: bool) {
        for hart in &mut self.harts {
            hart.set_enable_f(enable);
        }
        self.bus.invalidate_icache_all();
    }

    /// Enables or disables RV32D across all harts.
    pub fn set_enable_d(&mut self, enable: bool) {
        for hart in &mut self.harts {
            hart.set_enable_d(enable);
        }
        self.bus.invalidate_icache_all();
    }

    /// Enables or disables `Zba`/`Zbb`/`Zbs` across all harts.
    pub fn set_enable_b(&mut self, enable: bool) {
        for hart in &mut self.harts {
            hart.set_enable_b(enable);
        }
        self.bus.invalidate_icache_all();
    }

    /// Enables or disables `Zicond` across all harts.
    pub fn set_enable_zicond(&mut self, enable: bool) {
        for hart in &mut self.harts {
            hart.set_enable_zicond(enable);
        }
        self.bus.invalidate_icache_all();
    }

    /// Executes a single step on `hart_id` without advancing `clint.mtime`.
    #[inline(always)]
    pub fn step_hart(&mut self, hart_id: usize) {
        if let Some(hart) = self.harts.get_mut(hart_id) {
            hart.step_with(&mut self.bus, false);
            if self.bus.smp_reservations[hart_id].is_none() {
                hart.reservation = None;
            }
        }
    }

    /// Executes one round-robin slice across all harts and advances `clint.mtime`.
    pub fn run_round(&mut self, quantum: usize) {
        let quantum = quantum.max(1);
        let n = self.harts.len();
        if n == 1 {
            let mut done = 0usize;
            while done < quantum {
                if self.harts[0].halted || self.bus.tohost_value.is_some() {
                    break;
                }
                let ran = self.harts[0].step_block_batch(&mut self.bus, quantum - done, true);
                if ran > 0 {
                    done += ran;
                } else {
                    self.harts[0].step_with(&mut self.bus, true);
                    done += 1;
                    if self.harts[0].wfi && !self.harts[0].halted && done < quantum {
                        let until_poll = 255usize.saturating_sub(self.harts[0].poll_tick as usize);
                        let mut skip = (quantum - done).min(until_poll);
                        if self.harts[0].csr.mie != 0 {
                            if (self.harts[0].csr.mie & MIP_MTIP) != 0 {
                                let cmp = self.bus.clint.mtimecmps[0];
                                if self.bus.clint.mtime < cmp {
                                    skip = skip.min((cmp - self.bus.clint.mtime) as usize);
                                } else {
                                    skip = 0;
                                }
                            }
                            if (self.harts[0].csr.mie & MIP_STIP) != 0
                                && (self.harts[0].csr.menvcfgh & MENVCFGH_STCE) != 0
                            {
                                let scmp = self.harts[0].csr.stimecmp;
                                if self.bus.clint.mtime < scmp {
                                    skip = skip.min((scmp - self.bus.clint.mtime) as usize);
                                } else {
                                    skip = 0;
                                }
                            }
                        }
                        if skip > 0 {
                            self.harts[0].poll_tick =
                                self.harts[0].poll_tick.wrapping_add(skip as u8);
                            self.bus.clint.tick(skip as u64);
                            done += skip;
                        }
                    }
                }
            }
            return;
        }
        for (h, hart) in self.harts.iter_mut().enumerate() {
            if hart.halted {
                continue;
            }
            let mut done = 0usize;
            while done < quantum {
                if hart.halted || self.bus.tohost_value.is_some() {
                    break;
                }
                let ran = hart.step_block_batch(&mut self.bus, quantum - done, false);
                if ran > 0 {
                    if self.bus.smp_reservations[h].is_none() {
                        hart.reservation = None;
                    }
                    done += ran;
                } else {
                    let prev_wfi = hart.wfi;
                    hart.step_with(&mut self.bus, false);
                    if self.bus.smp_reservations[h].is_none() {
                        hart.reservation = None;
                    }
                    done += 1;
                    if prev_wfi && hart.wfi {
                        break;
                    }
                }
            }
            if self.bus.syscon_action.is_some() {
                break;
            }
        }
        self.bus.clint.tick(quantum as u64);
    }

    /// Executes one multi-hart round of up to `quantum` instructions per hart across
    /// scoped host OS threads (`1..=8` harts), synchronized over `Bus` in 100% safe Rust.
    pub fn run_round_parallel(&mut self, quantum: usize) {
        if self.harts.len() <= 1 || quantum == 0 {
            self.run_round(quantum);
            return;
        }
        let bus_mutex = std::sync::Mutex::new(&mut self.bus);
        let chunk_max = quantum.clamp(16, 256);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(self.harts.len());
            for (h, hart) in self.harts.iter_mut().enumerate() {
                let bus_ref = &bus_mutex;
                handles.push(scope.spawn(move || {
                    if hart.halted {
                        return;
                    }
                    let mut done = 0usize;
                    while done < quantum {
                        let Ok(mut bus) = bus_ref.lock() else {
                            break;
                        };
                        if hart.halted || bus.tohost_value.is_some() || bus.syscon_action.is_some()
                        {
                            break;
                        }
                        let step_budget = (quantum - done).min(chunk_max);
                        let ran = hart.step_block_batch(&mut bus, step_budget, false);
                        if ran > 0 {
                            if bus.smp_reservations[h].is_none() {
                                hart.reservation = None;
                            }
                            done += ran;
                        } else {
                            let prev_wfi = hart.wfi;
                            hart.step_with(&mut bus, false);
                            if bus.smp_reservations[h].is_none() {
                                hart.reservation = None;
                            }
                            done += 1;
                            if prev_wfi && hart.wfi {
                                break;
                            }
                        }
                        drop(bus);
                    }
                }));
            }
            for handle in handles {
                let _ = handle.join();
            }
        });
        self.bus.clint.tick(quantum as u64);
    }

    /// Returns true if all harts are halted.
    pub fn all_halted(&self) -> bool {
        self.harts.iter().all(|h| h.halted)
    }

    /// Returns true if any hart requested a reboot.
    pub fn any_reboot_requested(&self) -> bool {
        self.harts.iter().any(|h| h.reboot_requested)
    }

    /// Returns true when the machine should exit its run loop.
    pub fn should_stop(&self) -> bool {
        self.bus.syscon_action.is_some() || self.bus.tohost_value.is_some() || self.all_halted()
    }

    /// Returns true when all runnable harts are idle in WFI.
    pub fn all_wfi(&self) -> bool {
        !self.should_stop() && self.harts.iter().all(|h| h.wfi || h.halted)
    }
}

#[inline]
fn counter_enable_bit(csr_id: u32) -> Option<u32> {
    match csr_id {
        csr_addr::CYCLE | csr_addr::CYCLEH => Some(1 << 0),
        csr_addr::TIME | csr_addr::TIMEH => Some(1 << 1),
        csr_addr::INSTRET | csr_addr::INSTRETH => Some(1 << 2),
        _ => None,
    }
}

#[inline]
fn pick_highest_irq(mask: u32) -> Option<Trap> {
    if (mask & MIP_MEIP) != 0 {
        Some(Trap::MachineExternalInterrupt)
    } else if (mask & MIP_MSIP) != 0 {
        Some(Trap::MachineSoftwareInterrupt)
    } else if (mask & MIP_MTIP) != 0 {
        Some(Trap::MachineTimerInterrupt)
    } else if (mask & MIP_SEIP) != 0 {
        Some(Trap::SupervisorExternalInterrupt)
    } else if (mask & MIP_SSIP) != 0 {
        Some(Trap::SupervisorSoftwareInterrupt)
    } else if (mask & MIP_STIP) != 0 {
        Some(Trap::SupervisorTimerInterrupt)
    } else {
        None
    }
}

/// Decodes a 32-bit RV32IMA instruction word into a pre-decoded `DecodedOp`.
#[inline]
pub(crate) fn decode_op(ir: u32) -> DecodedOp {
    let op = decode::opcode(ir);
    let rd = decode::rd(ir) as u8;
    let f3 = decode::funct3(ir) as u8;
    let rs1 = decode::rs1(ir) as u8;
    let rs2 = decode::rs2(ir) as u8;
    let f7 = decode::funct7(ir);

    match op {
        0x37 => DecodedOp::Lui {
            rd,
            imm: decode::imm_u(ir),
        },
        0x17 => DecodedOp::Auipc {
            rd,
            imm: decode::imm_u(ir),
        },
        0x6F => DecodedOp::Jal {
            rd,
            offset: decode::imm_j(ir),
        },
        0x67 if f3 == 0 => DecodedOp::Jalr {
            rd,
            rs1,
            offset: decode::imm_i(ir),
        },
        0x63 => match f3 {
            0x0 | 0x1 | 0x4 | 0x5 | 0x6 | 0x7 => DecodedOp::Branch {
                f3,
                rs1,
                rs2,
                offset: decode::imm_b(ir),
            },
            _ => DecodedOp::Illegal,
        },
        0x03 => match f3 {
            0x0 | 0x1 | 0x2 | 0x4 | 0x5 => DecodedOp::Load {
                f3,
                rd,
                rs1,
                offset: decode::imm_i(ir),
            },
            _ => DecodedOp::Illegal,
        },
        0x23 => match f3 {
            0x0..=0x2 => DecodedOp::Store {
                f3,
                rs1,
                rs2,
                offset: decode::imm_s(ir),
            },
            _ => DecodedOp::Illegal,
        },
        0x13 => {
            let imm = decode::imm_i(ir);
            let raw_imm12 = ir >> 20;
            match f3 {
                0x0 => DecodedOp::Addi { rd, rs1, imm },
                0x2 => DecodedOp::Slti { rd, rs1, imm },
                0x3 => DecodedOp::Sltiu { rd, rs1, imm },
                0x4 => DecodedOp::Xori { rd, rs1, imm },
                0x6 => DecodedOp::Ori { rd, rs1, imm },
                0x7 => DecodedOp::Andi { rd, rs1, imm },
                0x1 if f7 == 0x00 => DecodedOp::Slli {
                    rd,
                    rs1,
                    shamt: rs2,
                },
                0x1 if raw_imm12 == 0x600 => DecodedOp::UnaryB { kind: 0, rd, rs1 },
                0x1 if raw_imm12 == 0x601 => DecodedOp::UnaryB { kind: 1, rd, rs1 },
                0x1 if raw_imm12 == 0x602 => DecodedOp::UnaryB { kind: 2, rd, rs1 },
                0x1 if raw_imm12 == 0x604 => DecodedOp::UnaryB { kind: 3, rd, rs1 },
                0x1 if raw_imm12 == 0x605 => DecodedOp::UnaryB { kind: 4, rd, rs1 },
                0x1 if f7 == 0x14 => DecodedOp::ImmB {
                    kind: 4,
                    rd,
                    rs1,
                    shamt: rs2,
                },
                0x1 if f7 == 0x24 => DecodedOp::ImmB {
                    kind: 1,
                    rd,
                    rs1,
                    shamt: rs2,
                },
                0x1 if f7 == 0x34 => DecodedOp::ImmB {
                    kind: 3,
                    rd,
                    rs1,
                    shamt: rs2,
                },
                0x5 if f7 == 0x00 => DecodedOp::Srli {
                    rd,
                    rs1,
                    shamt: rs2,
                },
                0x5 if f7 == 0x20 => DecodedOp::Srai {
                    rd,
                    rs1,
                    shamt: rs2,
                },
                0x5 if f7 == 0x30 => DecodedOp::ImmB {
                    kind: 0,
                    rd,
                    rs1,
                    shamt: rs2,
                },
                0x5 if f7 == 0x24 => DecodedOp::ImmB {
                    kind: 2,
                    rd,
                    rs1,
                    shamt: rs2,
                },
                0x5 if raw_imm12 == 0x287 => DecodedOp::UnaryB { kind: 5, rd, rs1 },
                0x5 if raw_imm12 == 0x698 => DecodedOp::UnaryB { kind: 6, rd, rs1 },
                _ => DecodedOp::Illegal,
            }
        }
        0x33 => {
            if f7 == 0x04 && f3 == 0x4 && rs2 == 0 {
                return DecodedOp::Op {
                    kind: 34,
                    rd,
                    rs1,
                    rs2: 0,
                };
            }
            let kind = match (f7, f3) {
                (0x00, 0x0) => 0,
                (0x20, 0x0) => 1,
                (0x00, 0x1) => 2,
                (0x00, 0x2) => 3,
                (0x00, 0x3) => 4,
                (0x00, 0x4) => 5,
                (0x00, 0x5) => 6,
                (0x20, 0x5) => 7,
                (0x00, 0x6) => 8,
                (0x00, 0x7) => 9,
                (0x01, 0x0) => 10,
                (0x01, 0x1) => 11,
                (0x01, 0x2) => 12,
                (0x01, 0x3) => 13,
                (0x01, 0x4) => 14,
                (0x01, 0x5) => 15,
                (0x01, 0x6) => 16,
                (0x01, 0x7) => 17,
                (0x10, 0x2) => 18,
                (0x10, 0x4) => 19,
                (0x10, 0x6) => 20,
                (0x20, 0x7) => 21,
                (0x20, 0x6) => 22,
                (0x20, 0x4) => 23,
                (0x05, 0x4) => 24,
                (0x05, 0x5) => 25,
                (0x05, 0x6) => 26,
                (0x05, 0x7) => 27,
                (0x30, 0x1) => 28,
                (0x30, 0x5) => 29,
                (0x24, 0x1) => 30,
                (0x24, 0x5) => 31,
                (0x34, 0x1) => 32,
                (0x14, 0x1) => 33,
                (0x07, 0x5) => 35,
                (0x07, 0x7) => 36,
                _ => return DecodedOp::Illegal,
            };
            DecodedOp::Op { kind, rd, rs1, rs2 }
        }
        0x0F => match f3 {
            0x0 => DecodedOp::Fence,
            0x1 => DecodedOp::FenceI,
            _ => DecodedOp::Illegal,
        },
        0x2F if f3 == 0x2 => {
            let f5 = decode::funct5(ir) as u8;
            match f5 {
                0x02 | 0x03 | 0x01 | 0x00 | 0x04 | 0x0C | 0x08 | 0x10 | 0x14 | 0x18 | 0x1C => {
                    DecodedOp::Amo { f5, rd, rs1, rs2 }
                }
                _ => DecodedOp::Illegal,
            }
        }
        0x07 if f3 == 0x2 || f3 == 0x3 => DecodedOp::LoadFp {
            f3,
            rd,
            rs1,
            offset: decode::imm_i(ir),
        },
        0x27 if f3 == 0x2 || f3 == 0x3 => DecodedOp::StoreFp {
            f3,
            rs1,
            rs2,
            offset: decode::imm_s(ir),
        },
        0x43 | 0x47 | 0x4B | 0x4F | 0x53 => DecodedOp::Fp,
        0x73 => {
            if f3 == 0 {
                if (ir & 0xFE00_7FFF) == 0x1200_0073 {
                    return DecodedOp::SfenceVma { rs1, rs2 };
                }
                match ir {
                    0x0000_0073 => DecodedOp::Ecall,
                    0x0010_0073 => DecodedOp::Ebreak,
                    0x1020_0073 => DecodedOp::Sret,
                    0x3020_0073 => DecodedOp::Mret,
                    0x1050_0073 => DecodedOp::Wfi,
                    _ => DecodedOp::Illegal,
                }
            } else if (f3 & 0x3) != 0 {
                DecodedOp::Csr {
                    op: f3,
                    rd,
                    rs1,
                    csr: decode::csr_addr(ir) as u16,
                }
            } else {
                DecodedOp::Illegal
            }
        }
        0x0B | 0x2B | 0x5B | 0x7B => DecodedOp::Custom,
        _ => DecodedOp::Illegal,
    }
}

#[inline(always)]
fn prof_flow_for_op(op: DecodedOp, next_pc: u32) -> ProfFlow {
    match op {
        DecodedOp::Jal { rd, .. } if rd == 1 || rd == 5 => ProfFlow::Call {
            callee: next_pc as u64,
        },
        DecodedOp::Jalr { rd, .. } if rd == 1 || rd == 5 => ProfFlow::Call {
            callee: next_pc as u64,
        },
        DecodedOp::Jalr { rd: 0, rs1, .. } if rs1 == 1 || rs1 == 5 => ProfFlow::Ret,
        _ => ProfFlow::Step,
    }
}
