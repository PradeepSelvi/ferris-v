//! Sv39 & Sv48 virtual memory address translation and direct-mapped software TLB.

use crate::bus::RAM_BASE;
use crate::csr64::{
    MSTATUS_MPP_MASK, MSTATUS_MPRV, MSTATUS_MXR, MSTATUS_SUM, SATP64_ASID_SHIFT, SATP64_MODE_BARE,
    SATP64_MODE_SHIFT, SATP64_MODE_SV39, SATP64_MODE_SV48, SATP64_PPN_MASK,
};
use crate::mmu::AccessType;
use crate::pmp::Pmp;
use crate::trap::Trap64;

const PTE_V: u64 = 1 << 0;
const PTE_R: u64 = 1 << 1;
const PTE_W: u64 = 1 << 2;
const PTE_X: u64 = 1 << 3;
const PTE_U: u64 = 1 << 4;
const PTE_G: u64 = 1 << 5;
const PTE_A: u64 = 1 << 6;
const PTE_D: u64 = 1 << 7;
const PTE_RESERVED_MASK: u64 = 0xFFC0_0000_0000_0000; // bits 63:54 (Svpbmt/N reserved=0)

const TLB_WAYS: usize = 4;
const TLB_SETS: usize = 256;
const TLB_SET_MASK: usize = TLB_SETS - 1;
pub const TLB_SIZE: usize = TLB_SETS * TLB_WAYS;

#[cfg(feature = "jit")]
pub const JIT64_TLB_SIZE: usize = 1024;
#[cfg(feature = "jit")]
pub const JIT64_TLB_MASK: usize = JIT64_TLB_SIZE - 1;

#[cfg(feature = "jit")]
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct JitTlb64Slot {
    pub tag: u64,
    pub ppn_off: u64,
}

#[derive(Clone, Copy)]
struct Tlb64Entry {
    vpn: u64,
    vpn_mask: u64,
    asid: u16,
    mode: u8,
    ppn_base: u64,
    pte_flags: u8,
    valid: bool,
}

#[derive(Clone, Copy)]
struct FastTlb64 {
    vpn: u64,
    vpn_mask: u64,
    satp: u64,
    mstatus_flags: u64,
    ppn_base: u64,
    eff_priv: u8,
    global: bool,
    pmp_page_ok: bool,
}

impl FastTlb64 {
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

/// 4-way set-associative software TLB with 3-slot inline micro-TLB for `Sv39` and `Sv48`.
pub struct Mmu64 {
    tlb: Vec<Tlb64Entry>,
    tlb_next_way: [u8; TLB_SETS],
    fast_fetch: FastTlb64,
    fast_load: FastTlb64,
    fast_store: FastTlb64,
    pub last_ad_write_pa: u64,
    #[cfg(feature = "jit")]
    jit_fetch_tlb: Vec<JitTlb64Slot>,
    #[cfg(feature = "jit")]
    jit_load_tlb: Vec<JitTlb64Slot>,
    #[cfg(feature = "jit")]
    jit_store_tlb: Vec<JitTlb64Slot>,
    #[cfg(feature = "jit")]
    jit_epoch: u8,
    #[cfg(feature = "jit")]
    jit_has_superpage: bool,
}

impl Default for Mmu64 {
    fn default() -> Self {
        Self::new()
    }
}

impl Mmu64 {
    pub fn new() -> Self {
        Self {
            tlb: vec![
                Tlb64Entry {
                    vpn: 0,
                    vpn_mask: !0,
                    asid: 0,
                    mode: 0,
                    ppn_base: 0,
                    pte_flags: 0,
                    valid: false,
                };
                TLB_SIZE
            ],
            tlb_next_way: [0; TLB_SETS],
            fast_fetch: FastTlb64::empty(),
            fast_load: FastTlb64::empty(),
            fast_store: FastTlb64::empty(),
            last_ad_write_pa: 0,
            #[cfg(feature = "jit")]
            jit_fetch_tlb: vec![JitTlb64Slot::default(); JIT64_TLB_SIZE],
            #[cfg(feature = "jit")]
            jit_load_tlb: vec![JitTlb64Slot::default(); JIT64_TLB_SIZE],
            #[cfg(feature = "jit")]
            jit_store_tlb: vec![JitTlb64Slot::default(); JIT64_TLB_SIZE],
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
        if self.jit_epoch == 0 || self.jit_epoch >= 128 {
            self.jit_epoch = 1;
            self.jit_fetch_tlb.fill(JitTlb64Slot::default());
            self.jit_load_tlb.fill(JitTlb64Slot::default());
            self.jit_store_tlb.fill(JitTlb64Slot::default());
        }
    }

    #[cfg(feature = "jit")]
    #[inline(always)]
    pub fn jit_tlb_meta(
        &self,
        access: AccessType,
        priv_mode: u8,
        mstatus: u64,
        satp: u64,
    ) -> (bool, u8, u64, *const u8) {
        let ptr = match access {
            AccessType::Fetch => self.jit_fetch_tlb.as_ptr() as *const u8,
            AccessType::Store => self.jit_store_tlb.as_ptr() as *const u8,
            AccessType::Load => self.jit_load_tlb.as_ptr() as *const u8,
        };
        let mode = satp >> SATP64_MODE_SHIFT;
        if mode != SATP64_MODE_SV39 && mode != SATP64_MODE_SV48 {
            return (false, 0, 0, ptr);
        }
        let eff_priv = effective_priv(access, priv_mode, mstatus);
        if eff_priv >= 3 {
            return (false, 0, 0, ptr);
        }
        let canon_shift = if mode == SATP64_MODE_SV39 { 25 } else { 16 };
        let prefix = self.jit_tag_prefix(access, eff_priv, mstatus, satp);
        (true, canon_shift, prefix, ptr)
    }

    #[cfg(feature = "jit")]
    #[inline(always)]
    fn jit_tag_prefix(&self, access: AccessType, eff_priv: u8, mstatus: u64, satp: u64) -> u64 {
        let mode_bit = u64::from((satp >> SATP64_MODE_SHIFT) == SATP64_MODE_SV48);
        let asid = (satp >> SATP64_ASID_SHIFT) & 0xFFFF;
        let perm_bits = match access {
            AccessType::Load => (mstatus >> 18) & 0x3, // SUM (bit 0) | MXR (bit 1)
            AccessType::Store => u64::from((mstatus & MSTATUS_SUM) != 0),
            AccessType::Fetch => 0,
        };
        (asid << 36)
            | (((self.jit_epoch as u64) & 0x7F) << 52)
            | (((eff_priv & 0x3) as u64) << 59)
            | (perm_bits << 61)
            | (mode_bit << 63)
    }

    #[inline]
    pub fn flush_all(&mut self) {
        #[cfg(feature = "jit")]
        self.bump_jit_epoch();
        self.fast_fetch.satp = 0;
        self.fast_load.satp = 0;
        self.fast_store.satp = 0;
        for entry in &mut self.tlb {
            entry.valid = false;
        }
    }

    #[inline]
    pub fn flush_sfence(&mut self, vaddr: Option<u64>, asid: Option<u16>) {
        #[cfg(feature = "jit")]
        {
            if !self.jit_has_superpage {
                if let Some(va) = vaddr {
                    let slot = ((va >> 12) as usize) & JIT64_TLB_MASK;
                    self.jit_fetch_tlb[slot] = JitTlb64Slot::default();
                    self.jit_load_tlb[slot] = JitTlb64Slot::default();
                    self.jit_store_tlb[slot] = JitTlb64Slot::default();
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
                Some(a) => {
                    !slot.global && (((slot.satp >> SATP64_ASID_SHIFT) & 0xFFFF) as u16) == a
                }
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
                    if entry.valid && entry.asid == a && ((entry.pte_flags as u64) & PTE_G) == 0 {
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
                        && ((entry.pte_flags as u64) & PTE_G) == 0
                    {
                        entry.valid = false;
                    }
                }
            }
        }
    }

    #[inline(always)]
    pub fn is_active(access: AccessType, priv_mode: u8, mstatus: u64, satp: u64) -> bool {
        let mode = satp >> SATP64_MODE_SHIFT;
        if mode != SATP64_MODE_SV39 && mode != SATP64_MODE_SV48 {
            return false;
        }
        effective_priv(access, priv_mode, mstatus) < 3
    }

    #[inline(always)]
    /// Side-effect-free page-table walk for debugger/UI address inspection.
    pub fn peek_translate(&self, va: u64, priv_mode: u8, satp: u64, ram: &[u8]) -> Option<u64> {
        let mode = satp >> SATP64_MODE_SHIFT;
        if priv_mode >= 3 || (mode != SATP64_MODE_SV39 && mode != SATP64_MODE_SV48) {
            return Some(va);
        }
        let canonical_ok = if mode == SATP64_MODE_SV39 {
            (((va as i64) << 25) >> 25) as u64 == va
        } else {
            (((va as i64) << 16) >> 16) as u64 == va
        };
        if !canonical_ok {
            return None;
        }
        let levels = if mode == SATP64_MODE_SV48 { 4 } else { 3 };
        let mut a = (satp & SATP64_PPN_MASK) << 12;
        for i in (0..levels).rev() {
            let vpn_i = (va >> (12 + 9 * i)) & 0x1FF;
            let pte = read_ram_u64(ram, a.wrapping_add(vpn_i * 8))?;
            if (pte & PTE_V) == 0 || ((pte & PTE_R) == 0 && (pte & PTE_W) != 0) {
                return None;
            }
            if (pte & (PTE_R | PTE_W | PTE_X)) != 0 {
                let ppn_full = (pte >> 10) & SATP64_PPN_MASK;
                let low_bits = (i as u32) * 9;
                let vpn = va >> 12;
                let page_ppn = if low_bits == 0 {
                    ppn_full
                } else {
                    let mask = (1u64 << low_bits) - 1;
                    (ppn_full & !mask) | (vpn & mask)
                };
                return Some((page_ppn << 12) | (va & 0xFFF));
            }
            a = ((pte >> 10) & SATP64_PPN_MASK) << 12;
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    pub fn translate_checked_fast(
        &mut self,
        va: u64,
        access: AccessType,
        priv_mode: u8,
        mstatus: u64,
        satp: u64,
        ram: &mut [u8],
        pmp: Option<&Pmp>,
    ) -> Result<(u64, bool), Trap64> {
        let mode = satp >> SATP64_MODE_SHIFT;
        if mode == SATP64_MODE_BARE || (mode != SATP64_MODE_SV39 && mode != SATP64_MODE_SV48) {
            return Ok((va, false));
        }
        let eff_priv = effective_priv(access, priv_mode, mstatus);
        if eff_priv >= 3 {
            return Ok((va, false));
        }

        // Canonical sign-extended VA check (bit 38 for Sv39, bit 47 for Sv48)
        let canonical_ok = if mode == SATP64_MODE_SV39 {
            (((va as i64) << 25) >> 25) as u64 == va
        } else {
            (((va as i64) << 16) >> 16) as u64 == va
        };
        if !canonical_ok {
            return Err(page_fault(access, va));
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

        let asid = ((satp >> SATP64_ASID_SHIFT) & 0xFFFF) as u16;
        let set_idx = ((vpn ^ (asid as u64)) as usize) & TLB_SET_MASK;
        let set_base = set_idx * TLB_WAYS;
        for way in 0..TLB_WAYS {
            let entry = self.tlb[set_base + way];
            if entry.valid
                && entry.vpn == vpn
                && entry.mode == mode as u8
                && (entry.asid == asid || ((entry.pte_flags as u64) & PTE_G) != 0)
                && check_leaf_perm(entry.pte_flags as u64, access, eff_priv, mstatus, true)
            {
                let pa_page = entry.ppn_base;
                let pa = pa_page | (va & 0xFFF);
                let pmp_page_ok = match pmp {
                    None => true,
                    Some(p) => !p.is_active() || p.check_u64(pa_page, 4096, access, eff_priv),
                };
                let slot = match access {
                    AccessType::Fetch => &mut self.fast_fetch,
                    AccessType::Load => &mut self.fast_load,
                    AccessType::Store => &mut self.fast_store,
                };
                *slot = FastTlb64 {
                    vpn,
                    vpn_mask: entry.vpn_mask,
                    satp,
                    mstatus_flags,
                    ppn_base: pa_page,
                    eff_priv,
                    global: ((entry.pte_flags as u64) & PTE_G) != 0,
                    pmp_page_ok,
                };
                #[cfg(feature = "jit")]
                if pmp_page_ok
                    && (pa_page as usize) >= (RAM_BASE as usize)
                    && ((pa_page as usize) - (RAM_BASE as usize) + 4096) <= ram.len()
                {
                    if entry.vpn_mask != !0 {
                        self.jit_has_superpage = true;
                    }
                    let jtag = self.jit_tag_prefix(access, eff_priv, mstatus, satp)
                        | (vpn & 0xF_FFFF_FFFF);
                    let ppn_off = pa_page - (RAM_BASE as u64);
                    let jslot = (vpn as usize) & JIT64_TLB_MASK;
                    let arr = match access {
                        AccessType::Fetch => &mut self.jit_fetch_tlb,
                        AccessType::Load => &mut self.jit_load_tlb,
                        AccessType::Store => &mut self.jit_store_tlb,
                    };
                    arr[jslot] = JitTlb64Slot { tag: jtag, ppn_off };
                }
                return Ok((pa, pmp_page_ok));
            }
        }

        let (pa, vpn_mask, global) =
            self.translate_slow(va, access, eff_priv, mstatus, satp, mode, ram, pmp)?;
        let pa_page = pa & !0xFFF;
        let pmp_page_ok = match pmp {
            None => true,
            Some(p) => !p.is_active() || p.check_u64(pa_page, 4096, access, eff_priv),
        };
        let slot = match access {
            AccessType::Fetch => &mut self.fast_fetch,
            AccessType::Load => &mut self.fast_load,
            AccessType::Store => &mut self.fast_store,
        };
        *slot = FastTlb64 {
            vpn,
            vpn_mask,
            satp,
            mstatus_flags,
            ppn_base: pa_page,
            eff_priv,
            global,
            pmp_page_ok,
        };
        #[cfg(feature = "jit")]
        if pmp_page_ok
            && (pa_page as usize) >= (RAM_BASE as usize)
            && ((pa_page as usize) - (RAM_BASE as usize) + 4096) <= ram.len()
        {
            let jtag = self.jit_tag_prefix(access, eff_priv, mstatus, satp) | (vpn & 0xF_FFFF_FFFF);
            let ppn_off = pa_page - (RAM_BASE as u64);
            let jslot = (vpn as usize) & JIT64_TLB_MASK;
            let arr = match access {
                AccessType::Fetch => &mut self.jit_fetch_tlb,
                AccessType::Load => &mut self.jit_load_tlb,
                AccessType::Store => &mut self.jit_store_tlb,
            };
            arr[jslot] = JitTlb64Slot { tag: jtag, ppn_off };
        }
        Ok((pa, pmp_page_ok))
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn translate_checked(
        &mut self,
        va: u64,
        access: AccessType,
        priv_mode: u8,
        mstatus: u64,
        satp: u64,
        ram: &mut [u8],
        pmp: Option<&Pmp>,
    ) -> Result<u64, Trap64> {
        self.translate_checked_fast(va, access, priv_mode, mstatus, satp, ram, pmp)
            .map(|(pa, _)| pa)
    }

    #[allow(clippy::too_many_arguments)]
    #[cold]
    #[inline(never)]
    fn translate_slow(
        &mut self,
        va: u64,
        access: AccessType,
        eff_priv: u8,
        mstatus: u64,
        satp: u64,
        mode: u64,
        ram: &mut [u8],
        pmp: Option<&Pmp>,
    ) -> Result<(u64, u64, bool), Trap64> {
        let levels: usize = if mode == SATP64_MODE_SV48 { 4 } else { 3 };
        let asid = ((satp >> SATP64_ASID_SHIFT) & 0xFFFF) as u16;
        let mut a = (satp & SATP64_PPN_MASK) << 12;

        let mut i = levels - 1;
        let (mut pte, pte_addr) = loop {
            let vpn_i = (va >> (12 + 9 * i)) & 0x1FF;
            let p_addr = a.wrapping_add(vpn_i * 8);
            if let Some(p) = pmp {
                if !p.check_u64(p_addr, 8, AccessType::Load, 1) {
                    return Err(access_fault(access, va));
                }
            }
            let Some(val) = read_ram_u64(ram, p_addr) else {
                return Err(access_fault(access, va));
            };

            if (val & PTE_V) == 0 || ((val & PTE_R) == 0 && (val & PTE_W) != 0) {
                return Err(page_fault(access, va));
            }
            if (val & PTE_RESERVED_MASK) != 0 {
                return Err(page_fault(access, va));
            }
            if (val & (PTE_R | PTE_W | PTE_X)) != 0 {
                break (val, p_addr);
            }
            if i == 0 {
                return Err(page_fault(access, va));
            }
            // Non-leaf PTE must have D=0, A=0, U=0
            if (val & (PTE_D | PTE_A | PTE_U)) != 0 {
                return Err(page_fault(access, va));
            }
            a = ((val >> 10) & SATP64_PPN_MASK) << 12;
            i -= 1;
        };

        if !check_leaf_perm(pte, access, eff_priv, mstatus, false) {
            return Err(page_fault(access, va));
        }

        // Superpage alignment check: all PPN[i-1..0] in PTE must be 0
        let ppn_full = (pte >> 10) & SATP64_PPN_MASK;
        let low_bits = (i as u32) * 9;
        if low_bits > 0 && (ppn_full & ((1u64 << low_bits) - 1)) != 0 {
            return Err(page_fault(access, va));
        }

        let need_a = (pte & PTE_A) == 0;
        let need_d = access == AccessType::Store && (pte & PTE_D) == 0;
        if need_a || need_d {
            let mut new_pte = pte | PTE_A;
            if need_d {
                new_pte |= PTE_D;
            }
            if let Some(p) = pmp {
                if !p.check_u64(pte_addr, 8, AccessType::Store, 1) {
                    return Err(access_fault(access, va));
                }
            }
            if write_ram_u64(ram, pte_addr, new_pte) {
                self.last_ad_write_pa = pte_addr;
                pte = new_pte;
            } else {
                return Err(access_fault(access, va));
            }
        }

        // Compose 4 KiB page PA (substituting lower VPN[i-1..0] bits into PA for superpages)
        let vpn = va >> 12;
        let page_ppn = if low_bits == 0 {
            ppn_full
        } else {
            let mask = (1u64 << low_bits) - 1;
            (ppn_full & !mask) | (vpn & mask)
        };
        let ppn_base = page_ppn << 12;
        let vpn_mask = if low_bits == 0 {
            !0u64
        } else {
            !((1u64 << low_bits) - 1)
        };
        #[cfg(feature = "jit")]
        if low_bits > 0 {
            self.jit_has_superpage = true;
        }

        let set_idx = ((vpn ^ (asid as u64)) as usize) & TLB_SET_MASK;
        let set_base = set_idx * TLB_WAYS;
        let victim = (0..TLB_WAYS)
            .find(|&w| !self.tlb[set_base + w].valid)
            .unwrap_or_else(|| {
                let w = self.tlb_next_way[set_idx] as usize;
                self.tlb_next_way[set_idx] = ((w + 1) & (TLB_WAYS - 1)) as u8;
                w
            });
        self.tlb[set_base + victim] = Tlb64Entry {
            vpn,
            vpn_mask,
            asid,
            mode: mode as u8,
            ppn_base,
            pte_flags: (pte & 0xFF) as u8,
            valid: true,
        };

        Ok((ppn_base | (va & 0xFFF), vpn_mask, (pte & PTE_G) != 0))
    }
}

#[inline(always)]
pub fn effective_priv(access: AccessType, priv_mode: u8, mstatus: u64) -> u8 {
    if access != AccessType::Fetch && (mstatus & MSTATUS_MPRV) != 0 {
        ((mstatus & MSTATUS_MPP_MASK) >> 11) as u8
    } else {
        priv_mode
    }
}

#[inline(always)]
fn check_leaf_perm(
    pte: u64,
    access: AccessType,
    eff_priv: u8,
    mstatus: u64,
    cached_require_ad: bool,
) -> bool {
    let is_user_pte = (pte & PTE_U) != 0;
    if eff_priv == 0 && !is_user_pte {
        return false;
    }
    if eff_priv == 1 && is_user_pte && ((mstatus & MSTATUS_SUM) == 0 || access == AccessType::Fetch)
    {
        return false;
    }
    let mxr = (mstatus & MSTATUS_MXR) != 0;
    let perm_ok = match access {
        AccessType::Fetch => (pte & PTE_X) != 0,
        AccessType::Load => (pte & PTE_R) != 0 || (mxr && (pte & PTE_X) != 0),
        AccessType::Store => (pte & PTE_W) != 0 && (pte & PTE_R) != 0,
    };
    if !perm_ok {
        return false;
    }
    if cached_require_ad
        && ((pte & PTE_A) == 0 || (access == AccessType::Store && (pte & PTE_D) == 0))
    {
        return false;
    }
    true
}

#[inline(always)]
fn page_fault(access: AccessType, va: u64) -> Trap64 {
    match access {
        AccessType::Fetch => Trap64::InstructionPageFault(va),
        AccessType::Load => Trap64::LoadPageFault(va),
        AccessType::Store => Trap64::StorePageFault(va),
    }
}

#[inline(always)]
fn access_fault(access: AccessType, va: u64) -> Trap64 {
    match access {
        AccessType::Fetch => Trap64::InstructionAccessFault(va),
        AccessType::Load => Trap64::LoadAccessFault(va),
        AccessType::Store => Trap64::StoreAccessFault(va),
    }
}

#[inline(always)]
fn read_ram_u64(ram: &[u8], pa: u64) -> Option<u64> {
    let off = pa.checked_sub(RAM_BASE as u64)?;
    let end = off.checked_add(8)?;
    if end > ram.len() as u64 {
        return None;
    }
    let off = off as usize;
    Some(u64::from_le_bytes(ram[off..off + 8].try_into().unwrap()))
}

#[inline(always)]
fn write_ram_u64(ram: &mut [u8], pa: u64, val: u64) -> bool {
    let Some(off) = pa.checked_sub(RAM_BASE as u64) else {
        return false;
    };
    let Some(end) = off.checked_add(8) else {
        return false;
    };
    if end > ram.len() as u64 {
        return false;
    }
    let off = off as usize;
    ram[off..off + 8].copy_from_slice(&val.to_le_bytes());
    true
}
