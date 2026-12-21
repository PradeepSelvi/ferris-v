//! Sv32 virtual memory address translation and direct-mapped software TLB.

use crate::bus::RAM_BASE;
use crate::csr::{MSTATUS_MPP_MASK, MSTATUS_MPRV, MSTATUS_MXR, MSTATUS_SUM};
use crate::pmp::Pmp;
use crate::trap::Trap;

const PTE_V: u32 = 1 << 0;
const PTE_R: u32 = 1 << 1;
const PTE_W: u32 = 1 << 2;
const PTE_X: u32 = 1 << 3;
const PTE_U: u32 = 1 << 4;
const PTE_G: u32 = 1 << 5;
const PTE_A: u32 = 1 << 6;
const PTE_D: u32 = 1 << 7;

const TLB_WAYS: usize = 4;
const TLB_SETS: usize = 256;
const TLB_SET_MASK: usize = TLB_SETS - 1;
const TLB_SIZE: usize = TLB_SETS * TLB_WAYS;

/// Memory access type for Sv32 permission & A/D bit checking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccessType {
    Fetch,
    Load,
    Store,
}

#[derive(Clone, Copy)]
struct TlbEntry {
    vpn: u32,
    vpn_mask: u32,
    asid: u16,
    ppn_base: u32,
    pte_flags: u8,
    valid: bool,
}

#[derive(Clone, Copy)]
struct FastTlbEntry {
    vpn: u32,
    vpn_mask: u32,
    satp: u32,
    mstatus_flags: u32,
    ppn_base: u32,
    eff_priv: u8,
    global: bool,
    pmp_page_ok: bool,
}

impl FastTlbEntry {
    const fn empty() -> Self {
        Self {
            vpn: 0,
            vpn_mask: !0,
            satp: 0,
            mstatus_flags: 0,
            ppn_base: 0,
            eff_priv: 0,
            global: false,
            pmp_page_ok: false,
        }
    }
}

#[cfg(feature = "jit")]
pub const JIT_TLB_SIZE: usize = 1024;
#[cfg(feature = "jit")]
pub const JIT_TLB_MASK: usize = JIT_TLB_SIZE - 1;

#[cfg(feature = "jit")]
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct JitTlbSlot {
    pub tag: u64,
    pub ppn_off: u32,
    pub _pad: u32,
}

/// 4-way set-associative software TLB with 3-slot inline micro-TLB for Sv32 translation.
pub struct Mmu {
    tlb: Vec<TlbEntry>,
    tlb_next_way: [u8; TLB_SETS],
    fast_fetch: FastTlbEntry,
    fast_load: FastTlbEntry,
    fast_store: FastTlbEntry,
    pub last_ad_write_pa: u32,
    #[cfg(feature = "jit")]
    jit_fetch_tlb: Vec<JitTlbSlot>,
    #[cfg(feature = "jit")]
    jit_load_tlb: Vec<JitTlbSlot>,
    #[cfg(feature = "jit")]
    jit_store_tlb: Vec<JitTlbSlot>,
    #[cfg(feature = "jit")]
    jit_epoch: u8,
    #[cfg(feature = "jit")]
    jit_has_superpage: bool,
}

impl Default for Mmu {
    fn default() -> Self {
        Self::new()
    }
}

impl Mmu {
    /// Creates an empty Sv32 TLB.
    pub fn new() -> Self {
        Self {
            tlb: vec![
                TlbEntry {
                    vpn: 0,
                    vpn_mask: !0,
                    asid: 0,
                    ppn_base: 0,
                    pte_flags: 0,
                    valid: false,
                };
                TLB_SIZE
            ],
            tlb_next_way: [0; TLB_SETS],
            fast_fetch: FastTlbEntry::empty(),
            fast_load: FastTlbEntry::empty(),
            fast_store: FastTlbEntry::empty(),
            last_ad_write_pa: 0,
            #[cfg(feature = "jit")]
            jit_fetch_tlb: vec![JitTlbSlot::default(); JIT_TLB_SIZE],
            #[cfg(feature = "jit")]
            jit_load_tlb: vec![JitTlbSlot::default(); JIT_TLB_SIZE],
            #[cfg(feature = "jit")]
            jit_store_tlb: vec![JitTlbSlot::default(); JIT_TLB_SIZE],
            #[cfg(feature = "jit")]
            jit_epoch: 1,
            #[cfg(feature = "jit")]
            jit_has_superpage: false,
        }
    }

    #[cfg(feature = "jit")]
    #[inline]
    pub fn bump_jit_epoch(&mut self) {
        self.jit_has_superpage = false;
        self.jit_epoch = self.jit_epoch.wrapping_add(1);
        if self.jit_epoch == 0 {
            self.jit_epoch = 1;
            self.jit_fetch_tlb.fill(JitTlbSlot::default());
            self.jit_load_tlb.fill(JitTlbSlot::default());
            self.jit_store_tlb.fill(JitTlbSlot::default());
        }
    }

    #[cfg(feature = "jit")]
    #[inline(always)]
    pub fn jit_tlb_meta(
        &self,
        access: AccessType,
        priv_mode: u8,
        mstatus: u32,
        satp: u32,
    ) -> (bool, u64, *const u8) {
        let ptr = match access {
            AccessType::Fetch => self.jit_fetch_tlb.as_ptr() as *const u8,
            AccessType::Store => self.jit_store_tlb.as_ptr() as *const u8,
            AccessType::Load => self.jit_load_tlb.as_ptr() as *const u8,
        };
        if (satp >> 31) == 0 {
            return (false, 0, ptr);
        }
        let eff_priv = effective_priv(access, priv_mode, mstatus);
        if eff_priv >= 3 {
            return (false, 0, ptr);
        }
        let prefix = ((self.jit_epoch as u64) << 56)
            | (((eff_priv as u64) & 0x3) << 54)
            | ((((mstatus >> 18) as u64) & 0x3) << 52)
            | ((satp as u64) << 20);
        (true, prefix, ptr)
    }

    #[cfg(feature = "jit")]
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub fn record_jit_tlb(
        &mut self,
        va: u32,
        pa: u32,
        access: AccessType,
        priv_mode: u8,
        mstatus: u32,
        satp: u32,
        ram_len: usize,
        pmp: Option<&Pmp>,
        pmp_page_ok: bool,
    ) {
        if pmp.is_some() && !pmp_page_ok {
            return;
        }
        let ppn_base = pa & !0xFFF;
        let Some(off) = ppn_base.checked_sub(RAM_BASE).map(|v| v as usize) else {
            return;
        };
        if off.saturating_add(4096) > ram_len {
            return;
        }
        let eff_priv = effective_priv(access, priv_mode, mstatus);
        if eff_priv >= 3 {
            return;
        }
        let vpn = va >> 12;
        let tag = ((self.jit_epoch as u64) << 56)
            | (((eff_priv as u64) & 0x3) << 54)
            | ((((mstatus >> 18) as u64) & 0x3) << 52)
            | ((satp as u64) << 20)
            | (vpn as u64);
        let slot = (vpn as usize) & JIT_TLB_MASK;
        let entry = JitTlbSlot {
            tag,
            ppn_off: off as u32,
            _pad: 0,
        };
        let is_superpage = match access {
            AccessType::Fetch => self.fast_fetch.vpn_mask != !0,
            AccessType::Load => self.fast_load.vpn_mask != !0,
            AccessType::Store => self.fast_store.vpn_mask != !0,
        };
        if is_superpage {
            self.jit_has_superpage = true;
        }
        match access {
            AccessType::Fetch => self.jit_fetch_tlb[slot] = entry,
            AccessType::Load => self.jit_load_tlb[slot] = entry,
            AccessType::Store => self.jit_store_tlb[slot] = entry,
        }
    }

    /// Flushes all TLB entries (`SFENCE.VMA x0, x0` or `satp` mode change).
    #[inline]
    pub fn flush_all(&mut self) {
        self.fast_fetch.satp = 0;
        self.fast_load.satp = 0;
        self.fast_store.satp = 0;
        for entry in &mut self.tlb {
            entry.valid = false;
        }
        #[cfg(feature = "jit")]
        self.bump_jit_epoch();
    }

    /// Selectively flushes TLB entries matching `vaddr` and/or `asid` for `SFENCE.VMA rs1, rs2`.
    #[inline]
    pub fn flush_sfence(&mut self, vaddr: Option<u32>, asid: Option<u16>) {
        #[cfg(feature = "jit")]
        {
            if !self.jit_has_superpage {
                if let Some(va) = vaddr {
                    let slot = ((va >> 12) as usize) & JIT_TLB_MASK;
                    self.jit_fetch_tlb[slot] = JitTlbSlot::default();
                    self.jit_load_tlb[slot] = JitTlbSlot::default();
                    self.jit_store_tlb[slot] = JitTlbSlot::default();
                } else {
                    self.bump_jit_epoch();
                }
            } else {
                self.bump_jit_epoch();
            }
        }
        for slot in [
            &mut self.fast_fetch,
            &mut self.fast_load,
            &mut self.fast_store,
        ] {
            if slot.satp == 0 {
                continue;
            }
            let vpn_hit = match vaddr {
                None => true,
                Some(va) => (slot.vpn & slot.vpn_mask) == ((va >> 12) & slot.vpn_mask),
            };
            let asid_hit = match asid {
                None => true,
                Some(a) => !slot.global && (((slot.satp >> 22) & 0x1FF) as u16) == a,
            };
            if vpn_hit && asid_hit {
                slot.satp = 0;
            }
        }
        match (vaddr, asid) {
            (None, None) => self.flush_all(),
            (Some(va), None) => {
                let vpn = va >> 12;
                for entry in &mut self.tlb {
                    if entry.valid && (entry.vpn & entry.vpn_mask) == (vpn & entry.vpn_mask) {
                        entry.valid = false;
                    }
                }
            }
            (None, Some(a)) => {
                for entry in &mut self.tlb {
                    if entry.valid && entry.asid == a && (entry.pte_flags as u32 & PTE_G) == 0 {
                        entry.valid = false;
                    }
                }
            }
            (Some(va), Some(a)) => {
                let vpn = va >> 12;
                for entry in &mut self.tlb {
                    if entry.valid
                        && (entry.vpn & entry.vpn_mask) == (vpn & entry.vpn_mask)
                        && entry.asid == a
                        && (entry.pte_flags as u32 & PTE_G) == 0
                    {
                        entry.valid = false;
                    }
                }
            }
        }
    }

    /// Returns `true` if Sv32 virtual memory translation applies to `access` in `priv_mode`.
    #[inline(always)]
    pub fn is_active(access: AccessType, priv_mode: u8, mstatus: u32, satp: u32) -> bool {
        if (satp >> 31) == 0 {
            return false;
        }
        let eff_priv = effective_priv(access, priv_mode, mstatus);
        eff_priv < 3
    }

    /// Translates virtual address `va` to a 32-bit physical address under Sv32,
    /// updating PTE A/D bits in `ram` as needed.
    #[inline]
    pub fn translate(
        &mut self,
        va: u32,
        access: AccessType,
        priv_mode: u8,
        mstatus: u32,
        satp: u32,
        ram: &mut [u8],
    ) -> Result<u32, Trap> {
        self.translate_checked(va, access, priv_mode, mstatus, satp, ram, None)
    }

    /// Translates `va` under Sv32 and optionally returns whether full 4 KiB page PMP already passed.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub fn translate_checked_fast(
        &mut self,
        va: u32,
        access: AccessType,
        priv_mode: u8,
        mstatus: u32,
        satp: u32,
        ram: &mut [u8],
        pmp: Option<&Pmp>,
    ) -> Result<(u32, bool), Trap> {
        if (satp >> 31) == 0 {
            return Ok((va, false));
        }
        let eff_priv = effective_priv(access, priv_mode, mstatus);
        if eff_priv >= 3 {
            return Ok((va, false));
        }

        let vpn = va >> 12;
        let mstatus_flags = mstatus & (MSTATUS_SUM | MSTATUS_MXR);
        let fast = match access {
            AccessType::Fetch => &self.fast_fetch,
            AccessType::Load => &self.fast_load,
            AccessType::Store => &self.fast_store,
        };
        if fast.satp == satp
            && fast.vpn == vpn
            && fast.eff_priv == eff_priv
            && fast.mstatus_flags == mstatus_flags
        {
            return Ok((fast.ppn_base | (va & 0xFFF), fast.pmp_page_ok));
        }

        let pa = self.translate_slow(
            va,
            vpn,
            access,
            eff_priv,
            mstatus,
            mstatus_flags,
            satp,
            ram,
            pmp,
        )?;
        let pmp_page_ok = match access {
            AccessType::Fetch => self.fast_fetch.pmp_page_ok,
            AccessType::Load => self.fast_load.pmp_page_ok,
            AccessType::Store => self.fast_store.pmp_page_ok,
        };
        Ok((pa, pmp_page_ok))
    }

    /// Translates `va` under Sv32 while enforcing optional PMP checks on page-table walks.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn translate_checked(
        &mut self,
        va: u32,
        access: AccessType,
        priv_mode: u8,
        mstatus: u32,
        satp: u32,
        ram: &mut [u8],
        pmp: Option<&Pmp>,
    ) -> Result<u32, Trap> {
        self.translate_checked_fast(va, access, priv_mode, mstatus, satp, ram, pmp)
            .map(|(pa, _)| pa)
    }

    #[allow(clippy::too_many_arguments)]
    fn translate_slow(
        &mut self,
        va: u32,
        vpn: u32,
        access: AccessType,
        eff_priv: u8,
        mstatus: u32,
        mstatus_flags: u32,
        satp: u32,
        ram: &mut [u8],
        pmp: Option<&Pmp>,
    ) -> Result<u32, Trap> {
        let asid = ((satp >> 22) & 0x1FF) as u16;
        let set_idx = (vpn as usize) & TLB_SET_MASK;
        let set_base = set_idx * TLB_WAYS;
        for way in 0..TLB_WAYS {
            let cached = self.tlb[set_base + way];
            if cached.valid
                && cached.vpn == vpn
                && (cached.asid == asid || (cached.pte_flags as u32 & PTE_G) != 0)
                && check_perm(cached.pte_flags as u32, access, eff_priv, mstatus)
                && (access != AccessType::Store || (cached.pte_flags as u32 & PTE_D) != 0)
            {
                let pmp_page_ok =
                    pmp.is_some_and(|p| p.check(cached.ppn_base, 4096, access, eff_priv));
                #[cfg(feature = "jit")]
                if cached.vpn_mask != !0 {
                    self.jit_has_superpage = true;
                }
                let entry = FastTlbEntry {
                    vpn,
                    vpn_mask: cached.vpn_mask,
                    satp,
                    mstatus_flags,
                    ppn_base: cached.ppn_base,
                    eff_priv,
                    global: (cached.pte_flags as u32 & PTE_G) != 0,
                    pmp_page_ok,
                };
                match access {
                    AccessType::Fetch => self.fast_fetch = entry,
                    AccessType::Load => self.fast_load = entry,
                    AccessType::Store => self.fast_store = entry,
                }
                return Ok(cached.ppn_base | (va & 0xFFF));
            }
        }

        let page_fault = || match access {
            AccessType::Fetch => Trap::InstructionPageFault(va),
            AccessType::Load => Trap::LoadPageFault(va),
            AccessType::Store => Trap::StorePageFault(va),
        };
        let access_fault = || match access {
            AccessType::Fetch => Trap::InstructionAccessFault(va),
            AccessType::Load => Trap::LoadAccessFault(va),
            AccessType::Store => Trap::StoreAccessFault(va),
        };

        let (pte_pa, mut pte, is_superpage) = match walk_pte(va, satp, ram, pmp) {
            Ok(res) => res,
            Err(true) => return Err(access_fault()),
            Err(false) => return Err(page_fault()),
        };

        if !check_perm(pte, access, eff_priv, mstatus) {
            return Err(page_fault());
        }

        // Physical address bits [33:32] must be zero in a 32-bit physical address space
        // before performing hardware A/D updates on RAM.
        if (pte >> 30) != 0 {
            return Err(access_fault());
        }

        // Hardware A/D update (Sv32).
        let need_a = (pte & PTE_A) == 0;
        let need_d = access == AccessType::Store && (pte & PTE_D) == 0;
        if need_a || need_d {
            if let Some(p) = pmp {
                if !p.check(pte_pa, 4, AccessType::Store, 1) {
                    return Err(access_fault());
                }
            }
            pte |= PTE_A;
            if need_d {
                pte |= PTE_D;
            }
            if !write_ram_u32(ram, pte_pa, pte) {
                return Err(access_fault());
            }
            self.last_ad_write_pa = pte_pa;
        }

        let ppn_base = leaf_ppn_base(va, pte, is_superpage);
        let vpn_mask = if is_superpage { !0x3FFu32 } else { !0u32 };
        #[cfg(feature = "jit")]
        if is_superpage {
            self.jit_has_superpage = true;
        }

        let victim = (0..TLB_WAYS)
            .find(|&w| !self.tlb[set_base + w].valid)
            .unwrap_or_else(|| {
                let w = self.tlb_next_way[set_idx] as usize;
                self.tlb_next_way[set_idx] = ((w + 1) & (TLB_WAYS - 1)) as u8;
                w
            });
        self.tlb[set_base + victim] = TlbEntry {
            vpn,
            vpn_mask,
            asid,
            ppn_base,
            pte_flags: (pte & 0xFF) as u8,
            valid: true,
        };
        let pmp_page_ok = pmp.is_some_and(|p| p.check(ppn_base, 4096, access, eff_priv));
        let fast = FastTlbEntry {
            vpn,
            vpn_mask,
            satp,
            mstatus_flags,
            ppn_base,
            eff_priv,
            global: (pte & PTE_G) != 0,
            pmp_page_ok,
        };
        match access {
            AccessType::Fetch => self.fast_fetch = fast,
            AccessType::Load => self.fast_load = fast,
            AccessType::Store => self.fast_store = fast,
        }

        Ok(ppn_base | (va & 0xFFF))
    }

    /// Non-mutating Sv32 translation for debugger inspection (`gdb.rs`).
    pub fn peek_translate(&self, va: u32, priv_mode: u8, satp: u32, ram: &[u8]) -> Option<u32> {
        if (satp >> 31) == 0 || priv_mode >= 3 {
            return Some(va);
        }
        let (_, pte, is_superpage) = walk_pte(va, satp, ram, None).ok()?;
        if (pte >> 30) != 0 {
            return None;
        }
        Some(leaf_ppn_base(va, pte, is_superpage) | (va & 0xFFF))
    }

    /// Non-mutating Sv32 page-table walk details `(pa, pte_pa, pte, is_superpage)` for the UI inspector.
    pub fn peek_walk_details(
        &self,
        va: u32,
        satp: u32,
        ram: &[u8],
    ) -> Option<(u32, u32, u32, bool)> {
        if (satp >> 31) == 0 {
            return None;
        }
        let (pte_pa, pte, is_superpage) = walk_pte(va, satp, ram, None).ok()?;
        if (pte >> 30) != 0 {
            return None;
        }
        let pa = leaf_ppn_base(va, pte, is_superpage) | (va & 0xFFF);
        Some((pa, pte_pa, pte, is_superpage))
    }
}

#[inline]
fn leaf_ppn_base(va: u32, pte: u32, is_superpage: bool) -> u32 {
    if is_superpage {
        ((pte >> 20) << 22) | (((va >> 12) & 0x3FF) << 12)
    } else {
        (pte >> 10) << 12
    }
}

/// Walks the Sv32 L1/L0 page table for `va`. Returns `Err(true)` for access fault, `Err(false)` for page fault.
fn walk_pte(va: u32, satp: u32, ram: &[u8], pmp: Option<&Pmp>) -> Result<(u32, u32, bool), bool> {
    let root_ppn = satp & 0x3F_FFFF;
    if (root_ppn >> 20) != 0 {
        return Err(true);
    }
    let vpn1 = (va >> 22) & 0x3FF;
    let pte1_pa = root_ppn
        .checked_shl(12)
        .and_then(|b| b.checked_add(vpn1 * 4))
        .ok_or(true)?;
    if let Some(p) = pmp {
        if !p.check(pte1_pa, 4, AccessType::Load, 1) {
            return Err(true);
        }
    }
    let pte1 = read_ram_u32(ram, pte1_pa).ok_or(true)?;
    if (pte1 & PTE_V) == 0 || ((pte1 & PTE_R) == 0 && (pte1 & PTE_W) != 0) {
        return Err(false);
    }

    if (pte1 & (PTE_R | PTE_W | PTE_X)) != 0 {
        // 4 MiB superpage: PPN[0] (bits 19:10) must be zero.
        if ((pte1 >> 10) & 0x3FF) != 0 {
            return Err(false);
        }
        Ok((pte1_pa, pte1, true))
    } else {
        if (pte1 & (PTE_D | PTE_A | PTE_U)) != 0 {
            return Err(false);
        }
        let l0_ppn = (pte1 >> 10) & 0x3F_FFFF;
        if (l0_ppn >> 20) != 0 {
            return Err(true);
        }
        let vpn0 = (va >> 12) & 0x3FF;
        let pte0_pa = l0_ppn
            .checked_shl(12)
            .and_then(|b| b.checked_add(vpn0 * 4))
            .ok_or(true)?;
        if let Some(p) = pmp {
            if !p.check(pte0_pa, 4, AccessType::Load, 1) {
                return Err(true);
            }
        }
        let pte0 = read_ram_u32(ram, pte0_pa).ok_or(true)?;
        if (pte0 & PTE_V) == 0
            || ((pte0 & PTE_R) == 0 && (pte0 & PTE_W) != 0)
            || (pte0 & (PTE_R | PTE_W | PTE_X)) == 0
        {
            return Err(false);
        }
        Ok((pte0_pa, pte0, false))
    }
}

#[inline(always)]
fn effective_priv(access: AccessType, priv_mode: u8, mstatus: u32) -> u8 {
    if access != AccessType::Fetch && (mstatus & MSTATUS_MPRV) != 0 {
        ((mstatus & MSTATUS_MPP_MASK) >> 11) as u8
    } else {
        priv_mode
    }
}

#[inline(always)]
fn check_perm(pte: u32, access: AccessType, eff_priv: u8, mstatus: u32) -> bool {
    let is_user_page = (pte & PTE_U) != 0;
    if eff_priv == 0 && !is_user_page {
        return false;
    }
    if eff_priv == 1
        && is_user_page
        && (access == AccessType::Fetch || (mstatus & MSTATUS_SUM) == 0)
    {
        return false;
    }

    match access {
        AccessType::Fetch => (pte & PTE_X) != 0,
        AccessType::Load => {
            (pte & PTE_R) != 0 || ((mstatus & MSTATUS_MXR) != 0 && (pte & PTE_X) != 0)
        }
        AccessType::Store => (pte & PTE_W) != 0,
    }
}

#[inline(always)]
fn read_ram_u32(ram: &[u8], pa: u32) -> Option<u32> {
    let off = pa.checked_sub(RAM_BASE)? as usize;
    let slice = ram.get(off..off + 4)?;
    Some(u32::from_le_bytes(slice.try_into().unwrap()))
}

#[inline(always)]
fn write_ram_u32(ram: &mut [u8], pa: u32, val: u32) -> bool {
    let Some(off) = pa.checked_sub(RAM_BASE).map(|v| v as usize) else {
        return false;
    };
    if off + 4 > ram.len() {
        return false;
    }
    ram[off..off + 4].copy_from_slice(&val.to_le_bytes());
    true
}
