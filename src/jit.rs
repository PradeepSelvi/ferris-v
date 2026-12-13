//! Optional feature-gated (`--features jit`) native `x86_64` & `AArch64` basic-block JIT compiler.
//!
//! Disabled by default so standard builds stay 100% pure safe Rust across all hosts.
//! When enabled on `x86_64` (Windows & Linux) or `AArch64` (macOS & Linux ARM64), compiles hot
//! `DecodedBlock` traces into W^X host machine code supporting ALU, branches/jumps with
//! self/cross-page loop chaining, and direct bare/Sv32 fast-TLB loads and stores, falling back
//! seamlessly to the interpreter on TLB misses, MMIO, SMC, or unimplemented instructions.

#[cfg(all(feature = "jit", any(target_arch = "x86_64", target_arch = "aarch64")))]
mod imp {
    use crate::block::DecodedBlock;
    use crate::bus::RAM_BASE;
    #[cfg(target_arch = "x86_64")]
    use crate::cpu::DecodedOp;

    // Host x86_64 GP register numbers used by helper emitters
    #[cfg(target_arch = "x86_64")]
    const RAX: u8 = 0;
    #[cfg(target_arch = "x86_64")]
    const RCX: u8 = 1;
    #[cfg(target_arch = "x86_64")]
    const RDX: u8 = 2;
    #[cfg(target_arch = "x86_64")]
    const RSI: u8 = 6;
    #[cfg(target_arch = "x86_64")]
    const RDI: u8 = 7;
    #[cfg(target_arch = "x86_64")]
    const R8: u8 = 8;
    #[cfg(target_arch = "x86_64")]
    const R9: u8 = 9;

    // x86_64 Jcc condition codes (for 0x0F 0x80+cc / 0x0F 0x90+cc)
    #[cfg(target_arch = "x86_64")]
    const CC_B: u8 = 0x02; // below (unsigned <)
    #[cfg(target_arch = "x86_64")]
    const CC_AE: u8 = 0x03; // above or equal (unsigned >=)
    #[cfg(target_arch = "x86_64")]
    const CC_E: u8 = 0x04; // equal
    #[cfg(target_arch = "x86_64")]
    const CC_NE: u8 = 0x05; // not equal
    #[cfg(target_arch = "x86_64")]
    const CC_A: u8 = 0x07; // above (unsigned >)
    #[cfg(target_arch = "x86_64")]
    const CC_L: u8 = 0x0C; // less (signed <)
    #[cfg(target_arch = "x86_64")]
    const CC_GE: u8 = 0x0D; // greater or equal (signed >=)

    /// Execution context passed into compiled native `x86_64` blocks (`extern "sysv64"`).
    #[repr(C)]
    pub struct JitCtx {
        pub regs: *mut u32,                // +0
        pub ram_base: *mut u8,             // +8
        pub code_bitmap: *const u64,       // +16
        pub dirty_bitmap: *mut u64,        // +24
        pub load_tlb: *const u8,           // +32
        pub store_tlb: *const u8,          // +40
        pub fetch_tlb: *const u8,          // +48
        pub entries: *const CompiledEntry, // +56
        pub page_gen_ptr: *const u32,      // +64
        pub page_gen_base: *const u32,     // +72
        pub cov_bitmap: *mut u8,           // +80
        pub cov_prev_loc: *mut u32,        // +88
        pub cov_unique_edges: *mut u64,    // +96
        pub cov_total_edges: *mut u64,     // +104
        pub load_tag_prefix: u64,          // +112
        pub store_tag_prefix: u64,         // +120
        pub fetch_tag_prefix: u64,         // +128
        pub ram_limit_u32: u32,            // +136
        pub pc: u32,                       // +140
        pub executed: u32,                 // +144
        pub budget: u32,                   // +148
        pub page_va: u32,                  // +152
        pub page_pa: u32,                  // +156
        pub expected_page_gen: u32,        // +160
        pub expected_epoch: u32,           // +164
        pub mmu_load_active: u8,           // +168
        pub mmu_store_active: u8,          // +169
        pub mmu_fetch_active: u8,          // +170
        pub strict_align: u8,              // +171
        pub dirty_tracking: u8,            // +172
        pub slow_store: u8,                // +173
        pub pmp_bare_active: u8,           // +174
        pub isa_flags: u8,                 // +175
        pub enable_b: u8,                  // +176
        pub enable_zicond: u8,             // +177
        pub _pad: [u8; 6],                 // +178..184
        pub tlb_host: *mut u8,             // +184
        pub tlb_refill: usize,             // +192
    }

    /// Runtime context passed to `jit_tlb_refill32` when Sv32 JIT probes miss `jit_tlb`.
    #[repr(C)]
    pub struct JitHost32 {
        pub mmu: *mut crate::mmu::Mmu,
        pub ram_ptr: *mut u8,
        pub ram_len: usize,
        pub dirty_bitmap: *mut u64,
        pub dirty_tracking: u8,
        pub pmp: *const crate::pmp::Pmp,
        pub priv_mode: u8,
        pub mstatus: u32,
        pub satp: u32,
    }

    /// In-JIT Sv32 TLB refill helper; returns page `ppn_off` (`< ram_len`) or `u64::MAX` on trap/MMIO.
    ///
    /// # Safety
    /// `host` must point to a valid, exclusively borrowed `JitHost32` referencing live `Mmu`, `Pmp`,
    /// and guest RAM slices for the duration of the synchronous JIT call.
    #[cfg(target_arch = "x86_64")]
    pub unsafe extern "sysv64" fn jit_tlb_refill32(
        host: *mut JitHost32,
        va: u32,
        access_raw: u32,
    ) -> u64 {
        jit_tlb_refill32_inner(host, va, access_raw)
    }

    /// In-JIT Sv32 TLB refill helper (`extern "C"` for AArch64).
    ///
    /// # Safety
    /// Same safety contract as [`jit_tlb_refill32`].
    #[cfg(target_arch = "aarch64")]
    pub unsafe extern "C" fn jit_tlb_refill32(
        host: *mut JitHost32,
        va: u32,
        access_raw: u32,
    ) -> u64 {
        jit_tlb_refill32_inner(host, va, access_raw)
    }

    unsafe fn jit_tlb_refill32_inner(host: *mut JitHost32, va: u32, access_raw: u32) -> u64 {
        let h = &*host;
        let access = match access_raw {
            1 => crate::mmu::AccessType::Store,
            2 => crate::mmu::AccessType::Fetch,
            _ => crate::mmu::AccessType::Load,
        };
        let ram = std::slice::from_raw_parts_mut(h.ram_ptr, h.ram_len);
        let pmp = &*h.pmp;
        let Ok((pa, pmp_ok)) = (*h.mmu).translate_checked_fast(
            va,
            access,
            h.priv_mode,
            h.mstatus,
            h.satp,
            ram,
            Some(pmp),
        ) else {
            return u64::MAX;
        };
        if pmp.is_active() && !pmp_ok {
            return u64::MAX;
        }
        (*h.mmu).record_jit_tlb(
            va,
            pa,
            access,
            h.priv_mode,
            h.mstatus,
            h.satp,
            h.ram_len,
            Some(pmp),
            pmp_ok,
        );
        let ad_pa = (*h.mmu).last_ad_write_pa;
        if ad_pa != 0 {
            (*h.mmu).last_ad_write_pa = 0;
            if h.dirty_tracking != 0 && !h.dirty_bitmap.is_null() {
                if let Some(off) = ad_pa.checked_sub(RAM_BASE) {
                    if (off as usize) < h.ram_len {
                        let page = (off >> 12) as usize;
                        *h.dirty_bitmap.add(page >> 6) |= 1u64 << (page & 63);
                    }
                }
            }
        }
        match pa.checked_sub(RAM_BASE) {
            Some(off) if ((off as usize) & !0xFFF) + 4096 <= h.ram_len => (off & !0xFFF) as u64,
            _ => u64::MAX,
        }
    }

    #[cfg(target_arch = "x86_64")]
    const CTX_CODE_BITMAP: u16 = 16;
    #[cfg(target_arch = "x86_64")]
    const CTX_DIRTY_BITMAP: u16 = 24;
    #[cfg(target_arch = "x86_64")]
    const CTX_LOAD_TLB: u16 = 32;
    #[cfg(target_arch = "x86_64")]
    const CTX_STORE_TLB: u16 = 40;
    #[cfg(target_arch = "x86_64")]
    const CTX_FETCH_TLB: u16 = 48;
    #[cfg(target_arch = "x86_64")]
    const CTX_ENTRIES: u16 = 56;
    #[cfg(target_arch = "x86_64")]
    const CTX_PAGE_GEN_PTR: u16 = 64;
    #[cfg(target_arch = "x86_64")]
    const CTX_PAGE_GEN_BASE: u16 = 72;
    #[cfg(target_arch = "x86_64")]
    const CTX_COV_BITMAP: u16 = 80;
    #[cfg(target_arch = "x86_64")]
    const CTX_COV_PREV: u16 = 88;
    #[cfg(target_arch = "x86_64")]
    const CTX_COV_UNIQUE: u16 = 96;
    #[cfg(target_arch = "x86_64")]
    const CTX_COV_TOTAL: u16 = 104;
    #[cfg(target_arch = "x86_64")]
    const CTX_LOAD_PREFIX: u16 = 112;
    #[cfg(target_arch = "x86_64")]
    const CTX_STORE_PREFIX: u16 = 120;
    #[cfg(target_arch = "x86_64")]
    const CTX_FETCH_PREFIX: u16 = 128;
    #[cfg(target_arch = "x86_64")]
    const CTX_RAM_LIMIT: u16 = 136;
    #[cfg(target_arch = "x86_64")]
    const CTX_PC: u16 = 140;
    #[cfg(target_arch = "x86_64")]
    const CTX_EXECUTED: u16 = 144;
    #[cfg(target_arch = "x86_64")]
    const CTX_BUDGET: u16 = 148;
    #[cfg(target_arch = "x86_64")]
    const CTX_PAGE_VA: u16 = 152;
    #[cfg(target_arch = "x86_64")]
    const CTX_PAGE_PA: u16 = 156;
    #[cfg(target_arch = "x86_64")]
    const CTX_EXPECTED_PAGE_GEN: u16 = 160;
    #[cfg(target_arch = "x86_64")]
    const CTX_EXPECTED_EPOCH: u16 = 164;
    #[cfg(target_arch = "x86_64")]
    const CTX_MMU_LOAD: u16 = 168;
    #[cfg(target_arch = "x86_64")]
    const CTX_MMU_STORE: u16 = 169;
    #[cfg(target_arch = "x86_64")]
    const CTX_MMU_FETCH: u16 = 170;
    #[cfg(target_arch = "x86_64")]
    const CTX_STRICT_ALIGN: u16 = 171;
    #[cfg(target_arch = "x86_64")]
    const CTX_DIRTY_TRACKING: u16 = 172;
    #[cfg(target_arch = "x86_64")]
    const CTX_SLOW_STORE: u16 = 173;
    #[cfg(target_arch = "x86_64")]
    const CTX_PMP_BARE: u16 = 174;
    #[cfg(target_arch = "x86_64")]
    const CTX_ISA_FLAGS: u16 = 175;
    #[cfg(target_arch = "x86_64")]
    const CTX_ENABLE_B: u16 = 176;
    #[cfg(target_arch = "x86_64")]
    const CTX_ENABLE_ZICOND: u16 = 177;
    #[cfg(target_arch = "x86_64")]
    const CTX_TLB_HOST: u16 = 184;
    #[cfg(target_arch = "x86_64")]
    const CTX_TLB_REFILL: u16 = 192;

    #[cfg(target_arch = "x86_64")]
    pub type JitFn = unsafe extern "sysv64" fn(*mut JitCtx) -> u32;
    #[cfg(target_arch = "aarch64")]
    pub type JitFn = unsafe extern "C" fn(*mut JitCtx) -> u32;

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct CompiledEntry {
        pub tag_pa: u32,         // +0
        pub page_gen: u32,       // +4
        pub epoch: u32,          // +8
        pub isa_flags: u8,       // +12
        pub blk_len: u8,         // +13
        pub hits: u8,            // +14
        pub _pad: u8,            // +15
        pub body_ptr: usize,     // +16 (post-prologue entry for tail-chaining jumps)
        pub func: Option<JitFn>, // +24
    }

    const HOT_THRESHOLD: u8 = 24;

    impl CompiledEntry {
        pub const fn empty() -> Self {
            Self {
                tag_pa: u32::MAX,
                page_gen: 0,
                epoch: 0,
                isa_flags: 0,
                blk_len: 0,
                hits: 0,
                _pad: 0,
                body_ptr: 0,
                func: None,
            }
        }
    }

    #[cfg(target_os = "windows")]
    mod os_mem {
        extern "system" {
            fn VirtualAlloc(addr: *mut u8, size: usize, alloc_type: u32, protect: u32) -> *mut u8;
            fn VirtualProtect(
                addr: *mut u8,
                size: usize,
                new_protect: u32,
                old_protect: *mut u32,
            ) -> i32;
            fn VirtualFree(addr: *mut u8, size: usize, free_type: u32) -> i32;
            #[cfg(target_arch = "aarch64")]
            fn GetCurrentProcess() -> isize;
            #[cfg(target_arch = "aarch64")]
            fn FlushInstructionCache(process: isize, base: *const u8, size: usize) -> i32;
        }
        const MEM_COMMIT_RESERVE: u32 = 0x3000;
        const MEM_RELEASE: u32 = 0x8000;
        const PAGE_READWRITE: u32 = 0x04;
        const PAGE_EXECUTE_READ: u32 = 0x20;

        pub fn page_size() -> usize {
            4096
        }
        pub unsafe fn alloc_rw(size: usize) -> *mut u8 {
            VirtualAlloc(
                std::ptr::null_mut(),
                size,
                MEM_COMMIT_RESERVE,
                PAGE_READWRITE,
            )
        }
        pub unsafe fn set_rw(ptr: *mut u8, size: usize) -> bool {
            let mut old = 0u32;
            VirtualProtect(ptr, size, PAGE_READWRITE, &mut old) != 0
        }
        pub unsafe fn set_rx(ptr: *mut u8, size: usize) -> bool {
            let mut old = 0u32;
            VirtualProtect(ptr, size, PAGE_EXECUTE_READ, &mut old) != 0
        }
        pub unsafe fn free_slab(ptr: *mut u8, _size: usize) {
            if !ptr.is_null() {
                let _ = VirtualFree(ptr, 0, MEM_RELEASE);
            }
        }
        pub unsafe fn before_write() {}
        pub unsafe fn after_write() {}
        pub unsafe fn flush_icache(ptr: *mut u8, len: usize) {
            #[cfg(target_arch = "aarch64")]
            let _ = FlushInstructionCache(GetCurrentProcess(), ptr, len);
            #[cfg(not(target_arch = "aarch64"))]
            let _ = (ptr, len);
        }
    }

    #[cfg(unix)]
    mod os_mem {
        extern "C" {
            fn getpagesize() -> i32;
            fn mmap(
                addr: *mut u8,
                len: usize,
                prot: i32,
                flags: i32,
                fd: i32,
                offset: isize,
            ) -> *mut u8;
            #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
            fn mprotect(addr: *mut u8, len: usize, prot: i32) -> i32;
            fn munmap(addr: *mut u8, len: usize) -> i32;
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            fn pthread_jit_write_protect_np(enabled: i32);
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            fn sys_icache_invalidate(start: *mut u8, len: usize);
            #[cfg(all(not(target_os = "macos"), target_arch = "aarch64"))]
            fn __clear_cache(beg: *mut u8, end: *mut u8);
        }
        const PROT_READ: i32 = 0x1;
        const PROT_WRITE: i32 = 0x2;
        const PROT_EXEC: i32 = 0x4;
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        const MAP_PRIVATE_ANON: i32 = 0x1802; // MAP_PRIVATE | MAP_ANON | MAP_JIT
        #[cfg(all(target_os = "macos", not(target_arch = "aarch64")))]
        const MAP_PRIVATE_ANON: i32 = 0x1002;
        #[cfg(not(target_os = "macos"))]
        const MAP_PRIVATE_ANON: i32 = 0x22;

        pub fn page_size() -> usize {
            // SAFETY: POSIX `getpagesize()` has no preconditions and returns the OS page size.
            let p = unsafe { getpagesize() };
            if p >= 4096 {
                (p as usize).next_power_of_two()
            } else {
                4096
            }
        }
        pub unsafe fn alloc_rw(size: usize) -> *mut u8 {
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            let prot = PROT_READ | PROT_WRITE | PROT_EXEC;
            #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
            let prot = PROT_READ | PROT_WRITE;
            let p = mmap(std::ptr::null_mut(), size, prot, MAP_PRIVATE_ANON, -1, 0);
            if p as isize == -1 {
                std::ptr::null_mut()
            } else {
                p
            }
        }
        pub unsafe fn set_rw(ptr: *mut u8, size: usize) -> bool {
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            {
                let _ = (ptr, size);
                pthread_jit_write_protect_np(0);
                true
            }
            #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
            {
                mprotect(ptr, size, PROT_READ | PROT_WRITE) == 0
            }
        }
        pub unsafe fn set_rx(ptr: *mut u8, size: usize) -> bool {
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            {
                let _ = (ptr, size);
                pthread_jit_write_protect_np(1);
                true
            }
            #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
            {
                mprotect(ptr, size, PROT_READ | PROT_EXEC) == 0
            }
        }
        pub unsafe fn free_slab(ptr: *mut u8, size: usize) {
            if !ptr.is_null() {
                let _ = munmap(ptr, size);
            }
        }
        pub unsafe fn before_write() {
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            pthread_jit_write_protect_np(0);
        }
        pub unsafe fn after_write() {
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            pthread_jit_write_protect_np(1);
        }
        pub unsafe fn flush_icache(ptr: *mut u8, len: usize) {
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            sys_icache_invalidate(ptr, len);
            #[cfg(all(not(target_os = "macos"), target_arch = "aarch64"))]
            __clear_cache(ptr, ptr.add(len));
            #[cfg(not(target_arch = "aarch64"))]
            let _ = (ptr, len);
        }
    }

    pub(crate) struct ExecSlab {
        ptr: *mut u8,
        cap: usize,
        used: usize,
        page_size: usize,
        page_shift: u32,
        rx_page_bits: Vec<u64>,
    }

    // SAFETY: `ExecSlab` owns a uniquely mapped virtual memory region and is only mutated with `&mut self`.
    unsafe impl Send for ExecSlab {}

    impl ExecSlab {
        pub(crate) fn new(cap: usize) -> Option<Self> {
            let page_size = os_mem::page_size();
            let page_mask = page_size - 1;
            let cap = (cap + page_mask) & !page_mask;
            // SAFETY: OS virtual memory allocation of `cap` bytes initialized RW (never W+X).
            let ptr = unsafe { os_mem::alloc_rw(cap) };
            if ptr.is_null() {
                None
            } else {
                Some(Self {
                    ptr,
                    cap,
                    used: 0,
                    page_size,
                    page_shift: page_size.trailing_zeros(),
                    rx_page_bits: vec![0u64; cap.div_ceil(page_size).div_ceil(64)],
                })
            }
        }

        fn is_page_rx(&self, p: usize) -> bool {
            (self.rx_page_bits[p >> 6] & (1u64 << (p & 63))) != 0
        }

        fn set_page_rx(&mut self, p: usize, rx: bool) {
            if rx {
                self.rx_page_bits[p >> 6] |= 1u64 << (p & 63);
            } else {
                self.rx_page_bits[p >> 6] &= !(1u64 << (p & 63));
            }
        }

        pub(crate) fn append_raw(&mut self, bytes: &[u8]) -> Option<*const u8> {
            let aligned = (self.used + 15) & !15;
            let end = aligned + bytes.len();
            if end > self.cap {
                return None;
            }
            let first_pg = aligned >> self.page_shift;
            let last_pg = (end.saturating_sub(1)) >> self.page_shift;
            // SAFETY: Flips ONLY touched OS page(s) strictly W^X: RX -> RW -> copy -> RX -> flush_icache.
            unsafe {
                os_mem::before_write();
                for pg in first_pg..=last_pg {
                    if self.is_page_rx(pg) {
                        if !os_mem::set_rw(self.ptr.add(pg << self.page_shift), self.page_size) {
                            for prev_pg in first_pg..pg {
                                if os_mem::set_rx(
                                    self.ptr.add(prev_pg << self.page_shift),
                                    self.page_size,
                                ) {
                                    self.set_page_rx(prev_pg, true);
                                }
                            }
                            os_mem::after_write();
                            return None;
                        }
                        self.set_page_rx(pg, false);
                    }
                }
                let dst = self.ptr.add(aligned);
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
                let mut rx_ok = true;
                for pg in first_pg..=last_pg {
                    if os_mem::set_rx(self.ptr.add(pg << self.page_shift), self.page_size) {
                        self.set_page_rx(pg, true);
                    } else {
                        rx_ok = false;
                    }
                }
                os_mem::after_write();
                if !rx_ok {
                    return None;
                }
                os_mem::flush_icache(dst, bytes.len());
                self.used = end;
                Some(dst as *const u8)
            }
        }

        fn append_code(&mut self, bytes: &[u8], body_off: usize) -> Option<(JitFn, usize)> {
            let dst = self.append_raw(bytes)?;
            // SAFETY: `dst` points into executable W^X slab code matching `JitFn` signature.
            unsafe {
                let func = std::mem::transmute::<*const u8, JitFn>(dst);
                let body_ptr = (dst as usize) + body_off;
                Some((func, body_ptr))
            }
        }
    }

    impl Drop for ExecSlab {
        fn drop(&mut self) {
            // SAFETY: Frees OS slab allocated by `os_mem::alloc_rw`.
            unsafe { os_mem::free_slab(self.ptr, self.cap) };
        }
    }

    const SLAB_CAP: usize = 8 * 1024 * 1024;
    const MAX_SLABS: usize = 4;

    /// Per-`Bus` W^X JIT code cache matching `DecodedBlock` slots 1:1.
    pub struct JitCache {
        pub entries: Vec<CompiledEntry>,
        slabs: Vec<ExecSlab>,
        pub compiled_blocks: u64,
        pub jit_execs: u64,
        pub jit_bailouts: u64,
    }

    impl JitCache {
        pub fn new(num_slots: usize) -> Self {
            Self {
                entries: vec![CompiledEntry::empty(); num_slots],
                slabs: Vec::new(),
                compiled_blocks: 0,
                jit_execs: 0,
                jit_bailouts: 0,
            }
        }

        pub fn clear(&mut self) {
            self.entries.fill(CompiledEntry::empty());
            self.slabs.clear();
        }

        #[inline(always)]
        pub fn get_or_compile(&mut self, slot: usize, blk: &DecodedBlock) -> Option<JitFn> {
            let e = &mut self.entries[slot];
            if e.tag_pa == blk.tag_pa
                && e.page_gen == blk.page_gen
                && e.epoch == blk.epoch
                && e.isa_flags == blk.isa_flags
            {
                if e.func.is_some() {
                    return e.func;
                }
                if e.hits == u8::MAX {
                    return None;
                }
                e.hits += 1;
                if e.hits < HOT_THRESHOLD {
                    return None;
                }
            } else {
                *e = CompiledEntry {
                    tag_pa: blk.tag_pa,
                    page_gen: blk.page_gen,
                    epoch: blk.epoch,
                    isa_flags: blk.isa_flags,
                    blk_len: blk.len,
                    hits: 1,
                    _pad: 0,
                    body_ptr: 0,
                    func: None,
                };
                return None;
            }
            let (func, body_ptr) = match compile_block(blk)
                .and_then(|(bytes, body_off)| self.alloc_fn(&bytes, body_off))
            {
                Some((f, bp)) => (Some(f), bp),
                None => (None, 0),
            };
            self.entries[slot] = CompiledEntry {
                tag_pa: blk.tag_pa,
                page_gen: blk.page_gen,
                epoch: blk.epoch,
                isa_flags: blk.isa_flags,
                blk_len: blk.len,
                hits: u8::MAX,
                _pad: 0,
                body_ptr,
                func,
            };
            if func.is_some() {
                self.compiled_blocks += 1;
            }
            func
        }

        fn alloc_fn(&mut self, bytes: &[u8], body_off: usize) -> Option<(JitFn, usize)> {
            if let Some(last) = self.slabs.last_mut() {
                if let Some(res) = last.append_code(bytes, body_off) {
                    return Some(res);
                }
            }
            if self.slabs.len() >= MAX_SLABS {
                self.entries.fill(CompiledEntry::empty());
                self.slabs.clear();
            }
            let mut slab = ExecSlab::new(SLAB_CAP.max(bytes.len() + 64))?;
            let res = slab.append_code(bytes, body_off)?;
            self.slabs.push(slab);
            Some(res)
        }
    }

    #[cfg(target_arch = "x86_64")]
    struct CodeBuf {
        code: Vec<u8>,
        bail_sites: Vec<(usize, u32, u32)>, // (patch_pos, inst_idx, rel_pc)
    }

    #[cfg(target_arch = "x86_64")]
    impl CodeBuf {
        fn new() -> Self {
            Self {
                code: Vec::with_capacity(512),
                bail_sites: Vec::new(),
            }
        }

        #[inline(always)]
        fn push(&mut self, b: u8) {
            self.code.push(b);
        }

        #[inline(always)]
        fn push_u32(&mut self, v: u32) {
            self.code.extend_from_slice(&v.to_le_bytes());
        }

        #[inline(always)]
        fn push_i32(&mut self, v: i32) {
            self.code.extend_from_slice(&v.to_le_bytes());
        }

        fn pos(&self) -> usize {
            self.code.len()
        }

        fn patch_rel32(&mut self, patch_pos: usize, target: usize) {
            let rel = (target as isize - (patch_pos + 4) as isize) as i32;
            self.code[patch_pos..patch_pos + 4].copy_from_slice(&rel.to_le_bytes());
        }

        fn jcc_rel32(&mut self, cc: u8) -> usize {
            self.push(0x0F);
            self.push(0x80 + cc);
            let p = self.pos();
            self.push_i32(0);
            p
        }

        fn jmp_rel32(&mut self) -> usize {
            self.push(0xE9);
            let p = self.pos();
            self.push_i32(0);
            p
        }

        fn bail_jmp(&mut self, idx: u32, rel_pc: u32) {
            let p = self.jmp_rel32();
            self.bail_sites.push((p, idx, rel_pc));
        }

        fn bail_jcc(&mut self, cc: u8, idx: u32, rel_pc: u32) {
            let p = self.jcc_rel32(cc);
            self.bail_sites.push((p, idx, rel_pc));
        }

        // mov rbp, rdi; push rbx/rbp/r12/r13/r14/r15; load rbx=regs, r12=ram_base,
        // and pin guest x1(ra)->r13d, x2(sp)->r14d, x10(a0)->r15d across chained blocks.
        fn emit_prologue(&mut self) {
            self.push(0x53); // push rbx
            self.push(0x55); // push rbp
            self.code.extend_from_slice(&[0x41, 0x54]); // push r12
            self.code.extend_from_slice(&[0x41, 0x55]); // push r13
            self.code.extend_from_slice(&[0x41, 0x56]); // push r14
            self.code.extend_from_slice(&[0x41, 0x57]); // push r15
            self.code.extend_from_slice(&[0x48, 0x89, 0xFD]); // mov rbp, rdi
            self.code.extend_from_slice(&[0x48, 0x8B, 0x5D, 0x00]); // mov rbx, [rbp+0]
            self.code.extend_from_slice(&[0x4C, 0x8B, 0x65, 0x08]); // mov r12, [rbp+8]
            self.code.extend_from_slice(&[0x44, 0x8B, 0x6B, 0x04]); // mov r13d, [rbx+4]  (x1/ra)
            self.code.extend_from_slice(&[0x44, 0x8B, 0x73, 0x08]); // mov r14d, [rbx+8]  (x2/sp)
            self.code.extend_from_slice(&[0x44, 0x8B, 0x7B, 0x28]); // mov r15d, [rbx+40] (x10/a0)
        }

        fn emit_epilogue(&mut self) {
            self.code.extend_from_slice(&[0x44, 0x89, 0x6B, 0x04]); // mov [rbx+4], r13d
            self.code.extend_from_slice(&[0x44, 0x89, 0x73, 0x08]); // mov [rbx+8], r14d
            self.code.extend_from_slice(&[0x44, 0x89, 0x7B, 0x28]); // mov [rbx+40], r15d
            self.code.extend_from_slice(&[0x41, 0x5F]); // pop r15
            self.code.extend_from_slice(&[0x41, 0x5E]); // pop r14
            self.code.extend_from_slice(&[0x41, 0x5D]); // pop r13
            self.code.extend_from_slice(&[0x41, 0x5C]); // pop r12
            self.push(0x5D); // pop rbp
            self.push(0x5B); // pop rbx
            self.push(0xC3); // ret
        }

        // Load guest reg `gr` into 32-bit host reg `dst` (0..=7).
        fn load_reg(&mut self, dst: u8, gr: u8) {
            match gr {
                0 => {
                    self.push(0x31);
                    self.push(0xC0 | (dst << 3) | dst);
                }
                1 => self.code.extend_from_slice(&[0x44, 0x89, 0xE8 | dst]),
                2 => self.code.extend_from_slice(&[0x44, 0x89, 0xF0 | dst]),
                10 => self.code.extend_from_slice(&[0x44, 0x89, 0xF8 | dst]),
                _ => {
                    self.push(0x8B);
                    self.push(0x43 | (dst << 3));
                    self.push(gr * 4);
                }
            }
        }

        // Store 32-bit host reg `src` (0..=7) into guest reg `gr` (no-op if x0).
        fn store_reg(&mut self, gr: u8, src: u8) {
            match gr {
                0 => {}
                1 => self
                    .code
                    .extend_from_slice(&[0x41, 0x89, 0xC5 | (src << 3)]),
                2 => self
                    .code
                    .extend_from_slice(&[0x41, 0x89, 0xC6 | (src << 3)]),
                10 => self
                    .code
                    .extend_from_slice(&[0x41, 0x89, 0xC7 | (src << 3)]),
                _ => {
                    self.push(0x89);
                    self.push(0x43 | (src << 3));
                    self.push(gr * 4);
                }
            }
        }

        fn store_reg_imm32(&mut self, gr: u8, imm: u32) {
            match gr {
                0 => {}
                1 => {
                    self.code.extend_from_slice(&[0x41, 0xBD]);
                    self.push_u32(imm);
                }
                2 => {
                    self.code.extend_from_slice(&[0x41, 0xBE]);
                    self.push_u32(imm);
                }
                10 => {
                    self.code.extend_from_slice(&[0x41, 0xBF]);
                    self.push_u32(imm);
                }
                _ => {
                    self.push(0xC7);
                    self.push(0x43);
                    self.push(gr * 4);
                    self.push_u32(imm);
                }
            }
        }

        #[inline(always)]
        fn emit_ctx_modrm(&mut self, reg_bits: u8, off: u16) {
            let r = (reg_bits & 7) << 3;
            if off <= 127 {
                self.push(0x45 | r);
                self.push(off as u8);
            } else {
                self.push(0x85 | r);
                self.push_u32(off as u32);
            }
        }

        fn mov_reg32_ctx(&mut self, dst: u8, off: u16) {
            self.push(0x8B);
            self.emit_ctx_modrm(dst, off);
        }

        fn mov_reg64_ctx(&mut self, dst: u8, off: u16) {
            let rex = 0x48 | if dst >= 8 { 4 } else { 0 };
            self.push(rex);
            self.push(0x8B);
            self.emit_ctx_modrm(dst, off);
        }

        fn mov_ctx_reg32(&mut self, off: u16, src: u8) {
            self.push(0x89);
            self.emit_ctx_modrm(src, off);
        }

        fn mov_ctx_reg64(&mut self, off: u16, src: u8) {
            let rex = 0x48 | if src >= 8 { 4 } else { 0 };
            self.push(rex);
            self.push(0x89);
            self.emit_ctx_modrm(src, off);
        }

        fn add_ctx_u32(&mut self, off: u16, v: u32) {
            if v == 0 {
                return;
            }
            if v <= 127 {
                self.push(0x83);
                self.emit_ctx_modrm(0, off);
                self.push(v as u8);
            } else {
                self.push(0x81);
                self.emit_ctx_modrm(0, off);
                self.push_u32(v);
            }
        }

        fn cmp_ctx_u8_zero(&mut self, off: u16) {
            self.push(0x80);
            self.emit_ctx_modrm(7, off);
            self.push(0x00);
        }

        fn cmp_reg32_ctx(&mut self, reg: u8, off: u16) {
            self.push(0x3B);
            self.emit_ctx_modrm(reg, off);
        }

        fn or_reg32_ctx(&mut self, reg: u8, off: u16) {
            self.push(0x0B);
            self.emit_ctx_modrm(reg, off);
        }

        fn add_reg32_ctx(&mut self, reg: u8, off: u16) {
            self.push(0x03);
            self.emit_ctx_modrm(reg, off);
        }

        // Emits inline `CoverageMap::record_edge` if `CTX_COV_BITMAP != null`.
        // Expects `to_pc` in `EDI`; reads `from_pc` from `[rbp+CTX_PC] + from_rel_pc`.
        // Clobbers RAX, RCX, RDX, R8, R9; preserves EDI.
        fn emit_cov_edge(&mut self, from_rel_pc: u32) {
            self.mov_reg64_ctx(R8, CTX_COV_BITMAP);
            self.code.extend_from_slice(&[0x4D, 0x85, 0xC0]); // test r8, r8
            let skip_cov = self.jcc_rel32(CC_E);

            self.mov_reg32_ctx(RCX, CTX_PC);
            if from_rel_pc != 0 {
                self.code.extend_from_slice(&[0x81, 0xC1]);
                self.push_u32(from_rel_pc);
            }
            self.code.extend_from_slice(&[0x89, 0xF8]); // mov eax, edi
            self.code.extend_from_slice(&[0xD1, 0xE8]); // shr eax, 1
            self.code.extend_from_slice(&[0xC1, 0xE9, 0x02]); // shr ecx, 2
            self.code.extend_from_slice(&[0x31, 0xC8]); // xor eax, ecx (cur in eax)

            self.mov_reg64_ctx(R9, CTX_COV_PREV);
            self.code.extend_from_slice(&[0x41, 0x8B, 0x09]); // mov ecx, [r9] (old prev_loc)
            self.code.extend_from_slice(&[0x89, 0xC2, 0xD1, 0xEA]); // mov edx, eax; shr edx, 1
            self.code.extend_from_slice(&[0x81, 0xE2]);
            self.push_u32(0xFFFF); // and edx, 0xFFFF
            self.code.extend_from_slice(&[0x41, 0x89, 0x11]); // mov [r9], edx

            self.code.extend_from_slice(&[0x31, 0xC8, 0x25]); // xor eax, ecx; and eax, 0xFFFF
            self.push_u32(0xFFFF);
            self.code.extend_from_slice(&[0x41, 0x0F, 0xB6, 0x14, 0x00]); // movzx edx, byte [r8+rax]
            self.code.extend_from_slice(&[0x80, 0xFA, 0xFF]); // cmp dl, 0xFF
            let skip_inc = self.jcc_rel32(CC_E);
            self.code.extend_from_slice(&[0x84, 0xD2]); // test dl, dl
            let not_new = self.jcc_rel32(CC_NE);
            self.mov_reg64_ctx(R9, CTX_COV_UNIQUE);
            self.code.extend_from_slice(&[0x49, 0xFF, 0x01]); // inc qword [r9]
            let not_new_pos = self.pos();
            self.patch_rel32(not_new, not_new_pos);
            self.code.extend_from_slice(&[0x41, 0xFE, 0x04, 0x00]); // inc byte [r8+rax]
            let skip_inc_pos = self.pos();
            self.patch_rel32(skip_inc, skip_inc_pos);

            self.mov_reg64_ctx(R9, CTX_COV_TOTAL);
            self.code.extend_from_slice(&[0x49, 0xFF, 0x01]); // inc qword [r9]

            let done = self.pos();
            self.patch_rel32(skip_cov, done);
        }

        // Translates guest `va` in ECX to RAM byte offset in EDX; preserves RSI? No, clobbers RAX, RDX, RSI, R8, R9.
        fn emit_translate_mem(&mut self, size: u32, is_store: bool, idx: u32, rel_pc: u32) {
            if size > 1 {
                self.cmp_ctx_u8_zero(CTX_STRICT_ALIGN);
                let ok_align = self.jcc_rel32(CC_E);
                // test cl, (size - 1)
                self.code.extend_from_slice(&[0xF6, 0xC1, (size - 1) as u8]);
                self.bail_jcc(CC_NE, idx, rel_pc);
                let target_ok = self.pos();
                self.patch_rel32(ok_align, target_ok);
            }

            if size > 1 && is_store {
                // Bail on store page-straddling so SMC & dirty_bitmap cover both pages cleanly.
                self.code.extend_from_slice(&[0x89, 0xC8, 0x25]);
                self.push_u32(0xFFF);
                self.push(0x3D);
                self.push_u32(4096 - size);
                self.bail_jcc(CC_A, idx, rel_pc);
            }

            let mmu_off = if is_store {
                CTX_MMU_STORE
            } else {
                CTX_MMU_LOAD
            };
            self.cmp_ctx_u8_zero(mmu_off);
            let bare_jump = self.jcc_rel32(CC_E);

            // --- Sv32 Active TLB Fast-Path ---
            if size > 1 && !is_store {
                // mov eax, ecx; and eax, 0xFFF; cmp eax, 4096 - size; ja bail
                self.code.extend_from_slice(&[0x89, 0xC8, 0x25]);
                self.push_u32(0xFFF);
                self.push(0x3D);
                self.push_u32(4096 - size);
                self.bail_jcc(CC_A, idx, rel_pc);
            }
            // mov eax, ecx; shr eax, 12; mov esi, eax; and eax, 0x3FF; shl eax, 4
            self.code.extend_from_slice(&[0x89, 0xC8]); // mov eax, ecx
            self.code.extend_from_slice(&[0xC1, 0xE8, 0x0C]); // shr eax, 12
            self.code.extend_from_slice(&[0x89, 0xC6]); // mov esi, eax (zero-extended vpn)
            self.push(0x25);
            self.push_u32(0x3FF); // and eax, 0x3FF
            self.code.extend_from_slice(&[0xC1, 0xE0, 0x04]); // shl eax, 4
            self.mov_reg64_ctx(
                R8,
                if is_store {
                    CTX_STORE_TLB
                } else {
                    CTX_LOAD_TLB
                },
            );
            self.mov_reg64_ctx(
                R9,
                if is_store {
                    CTX_STORE_PREFIX
                } else {
                    CTX_LOAD_PREFIX
                },
            );
            // or r9, rsi (0x49, 0x09, 0xF1: REX.WB=0x49, reg=RSI(6), rm=R9(1) -> 11_110_001=0xF1)
            self.code.extend_from_slice(&[0x49, 0x09, 0xF1]);
            // cmp r9, [r8 + rax] (0x4D, 0x3B, 0x0C, 0x00)
            self.code.extend_from_slice(&[0x4D, 0x3B, 0x0C, 0x00]);
            let tlb_hit_fast = self.jcc_rel32(CC_E);
            // Cold Sv32 refill via in-JIT trampoline:
            // mov r8, [rbp+CTX_TLB_REFILL]; test r8, r8; jz bail
            self.mov_reg64_ctx(R8, CTX_TLB_REFILL);
            self.code.extend_from_slice(&[0x4D, 0x85, 0xC0]);
            self.bail_jcc(CC_E, idx, rel_pc);
            self.push(0x51); // push rcx (aligns RSP to 0 mod 16 and preserves VA)
            self.mov_reg64_ctx(RDI, CTX_TLB_HOST);
            self.code.extend_from_slice(&[0x89, 0xCE]); // mov esi, ecx
            self.push(0xBA); // mov edx, imm32
            self.push_u32(if is_store { 1 } else { 0 });
            self.code.extend_from_slice(&[0x41, 0xFF, 0xD0]); // call r8
            self.push(0x59); // pop rcx
            self.code.extend_from_slice(&[0x48, 0x85, 0xC0]); // test rax, rax
            self.bail_jcc(0x08, idx, rel_pc); // js bail (SF=1 => u64::MAX fault/MMIO)
            self.code.extend_from_slice(&[0x89, 0xC2]); // mov edx, eax
            let tlb_have_ppn = self.jmp_rel32();

            let hit_pos = self.pos();
            self.patch_rel32(tlb_hit_fast, hit_pos);
            // mov edx, [r8 + rax + 8]
            self.code.extend_from_slice(&[0x41, 0x8B, 0x54, 0x00, 0x08]);
            let ppn_done = self.pos();
            self.patch_rel32(tlb_have_ppn, ppn_done);
            // mov esi, ecx; and esi, 0xFFF; add edx, esi
            self.code.extend_from_slice(&[0x89, 0xCE]);
            self.code.extend_from_slice(&[0x81, 0xE6]);
            self.push_u32(0xFFF);
            self.code.extend_from_slice(&[0x01, 0xF2]); // add edx, esi
            let done_xlate = self.jmp_rel32();

            // --- Bare Mode Path ---
            let bare_pos = self.pos();
            self.patch_rel32(bare_jump, bare_pos);
            self.cmp_ctx_u8_zero(CTX_PMP_BARE);
            self.bail_jcc(CC_NE, idx, rel_pc);
            // mov edx, ecx; sub edx, RAM_BASE
            self.code.extend_from_slice(&[0x89, 0xCA, 0x81, 0xEA]);
            self.push_u32(RAM_BASE);
            // mov eax, [rbp + CTX_RAM_LIMIT]; sub eax, size; jb bail; cmp edx, eax; ja bail
            self.mov_reg32_ctx(RAX, CTX_RAM_LIMIT);
            self.code.extend_from_slice(&[0x83, 0xE8, size as u8]);
            self.bail_jcc(CC_B, idx, rel_pc);
            self.code.extend_from_slice(&[0x39, 0xC2]); // cmp edx, eax
            self.bail_jcc(CC_A, idx, rel_pc);

            let after_xlate = self.pos();
            self.patch_rel32(done_xlate, after_xlate);

            if is_store {
                // Reject stores when `tohost_addr.is_some()` or `smp_res_mask != 0`
                self.cmp_ctx_u8_zero(CTX_SLOW_STORE);
                self.bail_jcc(CC_NE, idx, rel_pc);

                // SMC check on `code_page_bitmap` (`r8d = edx >> 12`):
                self.code.extend_from_slice(&[0x41, 0x89, 0xD0]); // mov r8d, edx
                self.code.extend_from_slice(&[0x41, 0xC1, 0xE8, 0x0C]); // shr r8d, 12
                self.mov_reg64_ctx(R9, CTX_CODE_BITMAP);
                // bt qword ptr [r9], r8
                self.code.extend_from_slice(&[0x4D, 0x0F, 0xA3, 0x01]);
                self.bail_jcc(CC_B, idx, rel_pc); // jc bail (CF=1 -> CC_B)

                // CoW dirty-page bitmap tracking (`dirty_bitmap`)
                self.cmp_ctx_u8_zero(CTX_DIRTY_TRACKING);
                let skip_dirty = self.jcc_rel32(CC_E);
                self.mov_reg64_ctx(R9, CTX_DIRTY_BITMAP);
                // bts qword ptr [r9], r8
                self.code.extend_from_slice(&[0x4D, 0x0F, 0xAB, 0x01]);
                let dirty_done = self.pos();
                self.patch_rel32(skip_dirty, dirty_done);
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    pub fn compile_block(blk: &DecodedBlock) -> Option<(Vec<u8>, usize)> {
        crate::jit_aarch64::compile_block_aarch64(blk)
    }

    #[cfg(target_arch = "x86_64")]
    pub fn compile_block(blk: &DecodedBlock) -> Option<(Vec<u8>, usize)> {
        let len = blk.len as usize;
        if len == 0 {
            return None;
        }
        let align_err_mask: u8 = if (blk.isa_flags & 1) != 0 { 0x1 } else { 0x3 };
        let mut cb = CodeBuf::new();
        cb.emit_prologue();

        let loop_top = cb.pos();
        let mut rel_pc = 0u32;
        let mut ended_with_terminator = false;
        let mut unconditional_bail = false;

        for (idx, &inst) in blk.insts[..len].iter().enumerate() {
            let inst_len = inst.len as u32;
            let idx_u32 = idx as u32;

            match inst.op {
                DecodedOp::Lui { rd, imm } => cb.store_reg_imm32(rd, imm),
                DecodedOp::Auipc { rd, imm } => {
                    if rd != 0 {
                        cb.mov_reg32_ctx(RAX, CTX_PC);
                        let delta = rel_pc.wrapping_add(imm);
                        if delta != 0 {
                            cb.push(0x05); // add eax, imm32
                            cb.push_u32(delta);
                        }
                        cb.store_reg(rd, RAX);
                    }
                }
                DecodedOp::Addi { rd, rs1, imm } => {
                    if rd != 0 {
                        cb.load_reg(RAX, rs1);
                        if imm != 0 {
                            cb.push(0x05);
                            cb.push_u32(imm);
                        }
                        cb.store_reg(rd, RAX);
                    }
                }
                DecodedOp::Slti { rd, rs1, imm } => {
                    if rd != 0 {
                        cb.load_reg(RAX, rs1);
                        cb.push(0x3D);
                        cb.push_u32(imm);
                        cb.code.extend_from_slice(&[0x0F, 0x9C, 0xC0]); // setl al
                        cb.code.extend_from_slice(&[0x0F, 0xB6, 0xC0]); // movzx eax, al
                        cb.store_reg(rd, RAX);
                    }
                }
                DecodedOp::Sltiu { rd, rs1, imm } => {
                    if rd != 0 {
                        cb.load_reg(RAX, rs1);
                        cb.push(0x3D);
                        cb.push_u32(imm);
                        cb.code.extend_from_slice(&[0x0F, 0x92, 0xC0]); // setb al
                        cb.code.extend_from_slice(&[0x0F, 0xB6, 0xC0]); // movzx eax, al
                        cb.store_reg(rd, RAX);
                    }
                }
                DecodedOp::Xori { rd, rs1, imm } => {
                    if rd != 0 {
                        cb.load_reg(RAX, rs1);
                        cb.push(0x35);
                        cb.push_u32(imm);
                        cb.store_reg(rd, RAX);
                    }
                }
                DecodedOp::Ori { rd, rs1, imm } => {
                    if rd != 0 {
                        cb.load_reg(RAX, rs1);
                        if imm != 0 {
                            cb.push(0x0D);
                            cb.push_u32(imm);
                        }
                        cb.store_reg(rd, RAX);
                    }
                }
                DecodedOp::Andi { rd, rs1, imm } => {
                    if rd != 0 {
                        cb.load_reg(RAX, rs1);
                        cb.push(0x25);
                        cb.push_u32(imm);
                        cb.store_reg(rd, RAX);
                    }
                }
                DecodedOp::Slli { rd, rs1, shamt } => {
                    if rd != 0 {
                        cb.load_reg(RAX, rs1);
                        if shamt != 0 {
                            cb.code.extend_from_slice(&[0xC1, 0xE0, shamt]);
                        }
                        cb.store_reg(rd, RAX);
                    }
                }
                DecodedOp::Srli { rd, rs1, shamt } => {
                    if rd != 0 {
                        cb.load_reg(RAX, rs1);
                        if shamt != 0 {
                            cb.code.extend_from_slice(&[0xC1, 0xE8, shamt]);
                        }
                        cb.store_reg(rd, RAX);
                    }
                }
                DecodedOp::Srai { rd, rs1, shamt } => {
                    if rd != 0 {
                        cb.load_reg(RAX, rs1);
                        if shamt != 0 {
                            cb.code.extend_from_slice(&[0xC1, 0xF8, shamt]);
                        }
                        cb.store_reg(rd, RAX);
                    }
                }
                DecodedOp::Op { kind, rd, rs1, rs2 } => {
                    match kind {
                        0..=36 => {
                            if (18..=34).contains(&kind) {
                                cb.cmp_ctx_u8_zero(CTX_ENABLE_B);
                                cb.bail_jcc(CC_E, idx_u32, rel_pc);
                            } else if kind >= 35 {
                                cb.cmp_ctx_u8_zero(CTX_ENABLE_ZICOND);
                                cb.bail_jcc(CC_E, idx_u32, rel_pc);
                            }
                            if rd != 0 {
                                cb.load_reg(RAX, rs1);
                                cb.load_reg(RCX, rs2);
                                match kind {
                                    0 => cb.code.extend_from_slice(&[0x01, 0xC8]), // add eax, ecx
                                    1 => cb.code.extend_from_slice(&[0x29, 0xC8]), // sub eax, ecx
                                    2 => cb.code.extend_from_slice(&[0xD3, 0xE0]), // shl eax, cl
                                    3 => {
                                        cb.code.extend_from_slice(&[
                                            0x39, 0xC8, 0x0F, 0x9C, 0xC0, 0x0F, 0xB6, 0xC0,
                                        ]);
                                    }
                                    4 => {
                                        cb.code.extend_from_slice(&[
                                            0x39, 0xC8, 0x0F, 0x92, 0xC0, 0x0F, 0xB6, 0xC0,
                                        ]);
                                    }
                                    5 => cb.code.extend_from_slice(&[0x31, 0xC8]), // xor eax, ecx
                                    6 => cb.code.extend_from_slice(&[0xD3, 0xE8]), // shr eax, cl
                                    7 => cb.code.extend_from_slice(&[0xD3, 0xF8]), // sar eax, cl
                                    8 => cb.code.extend_from_slice(&[0x09, 0xC8]), // or eax, ecx
                                    9 => cb.code.extend_from_slice(&[0x21, 0xC8]), // and eax, ecx
                                    10 => cb.code.extend_from_slice(&[0x0F, 0xAF, 0xC1]), // imul eax, ecx
                                    11 => {
                                        cb.code.extend_from_slice(&[
                                            0x48, 0x63, 0xC0, 0x48, 0x63, 0xC9,
                                        ]);
                                        cb.code.extend_from_slice(&[
                                            0x48, 0x0F, 0xAF, 0xC1, 0x48, 0xC1, 0xE8, 0x20,
                                        ]);
                                    }
                                    12 => {
                                        cb.code.extend_from_slice(&[0x48, 0x63, 0xC0]);
                                        cb.code.extend_from_slice(&[
                                            0x48, 0x0F, 0xAF, 0xC1, 0x48, 0xC1, 0xE8, 0x20,
                                        ]);
                                    }
                                    13 => {
                                        cb.code.extend_from_slice(&[
                                            0x48, 0x0F, 0xAF, 0xC1, 0x48, 0xC1, 0xE8, 0x20,
                                        ]);
                                    }
                                    14 => {
                                        // div: b==0 => -1; MIN/-1 => MIN; else cdq; idiv ecx
                                        cb.code.extend_from_slice(&[0x85, 0xC9]); // test ecx, ecx
                                        let not_zero = cb.jcc_rel32(CC_NE);
                                        cb.code.extend_from_slice(&[0xB8, 0xFF, 0xFF, 0xFF, 0xFF]);
                                        let done_zero = cb.jmp_rel32();
                                        let nz_pos = cb.pos();
                                        cb.patch_rel32(not_zero, nz_pos);
                                        cb.push(0x3D);
                                        cb.push_u32(0x8000_0000);
                                        let do_div_a = cb.jcc_rel32(CC_NE);
                                        cb.code.extend_from_slice(&[0x83, 0xF9, 0xFF]); // cmp ecx, -1
                                        let done_ovf = cb.jcc_rel32(CC_E);
                                        let div_pos = cb.pos();
                                        cb.patch_rel32(do_div_a, div_pos);
                                        cb.code.extend_from_slice(&[0x99, 0xF7, 0xF9]); // cdq; idiv ecx
                                        let done_pos = cb.pos();
                                        cb.patch_rel32(done_zero, done_pos);
                                        cb.patch_rel32(done_ovf, done_pos);
                                    }
                                    15 => {
                                        // divu: b==0 => -1; else xor edx,edx; div ecx
                                        cb.code.extend_from_slice(&[0x85, 0xC9]);
                                        let not_zero = cb.jcc_rel32(CC_NE);
                                        cb.code.extend_from_slice(&[0xB8, 0xFF, 0xFF, 0xFF, 0xFF]);
                                        let done_zero = cb.jmp_rel32();
                                        let nz_pos = cb.pos();
                                        cb.patch_rel32(not_zero, nz_pos);
                                        cb.code.extend_from_slice(&[0x31, 0xD2, 0xF7, 0xF1]); // xor edx,edx; div ecx
                                        let done_pos = cb.pos();
                                        cb.patch_rel32(done_zero, done_pos);
                                    }
                                    16 => {
                                        // rem: b==0 => a; MIN/-1 => 0; else cdq; idiv ecx; mov eax, edx
                                        cb.code.extend_from_slice(&[0x85, 0xC9]);
                                        let done_zero = cb.jcc_rel32(CC_E);
                                        cb.push(0x3D);
                                        cb.push_u32(0x8000_0000);
                                        let do_rem_a = cb.jcc_rel32(CC_NE);
                                        cb.code.extend_from_slice(&[0x83, 0xF9, 0xFF]);
                                        let not_ovf = cb.jcc_rel32(CC_NE);
                                        cb.code.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
                                        let done_ovf = cb.jmp_rel32();
                                        let rem_pos = cb.pos();
                                        cb.patch_rel32(do_rem_a, rem_pos);
                                        cb.patch_rel32(not_ovf, rem_pos);
                                        cb.code.extend_from_slice(&[0x99, 0xF7, 0xF9, 0x89, 0xD0]); // cdq; idiv ecx; mov eax, edx
                                        let done_pos = cb.pos();
                                        cb.patch_rel32(done_zero, done_pos);
                                        cb.patch_rel32(done_ovf, done_pos);
                                    }
                                    17 => {
                                        // remu: b==0 => a; else xor edx,edx; div ecx; mov eax, edx
                                        cb.code.extend_from_slice(&[0x85, 0xC9]);
                                        let done_zero = cb.jcc_rel32(CC_E);
                                        cb.code.extend_from_slice(&[
                                            0x31, 0xD2, 0xF7, 0xF1, 0x89, 0xD0,
                                        ]);
                                        let done_pos = cb.pos();
                                        cb.patch_rel32(done_zero, done_pos);
                                    }
                                    18..=20 => {
                                        cb.code.extend_from_slice(&[
                                            0xC1,
                                            0xE0,
                                            kind - 17,
                                            0x01,
                                            0xC8,
                                        ]);
                                    }
                                    21 => {
                                        cb.code.extend_from_slice(&[0xF7, 0xD1, 0x21, 0xC8]);
                                    }
                                    22 => {
                                        cb.code.extend_from_slice(&[0xF7, 0xD1, 0x09, 0xC8]);
                                    }
                                    23 => {
                                        cb.code.extend_from_slice(&[0x31, 0xC8, 0xF7, 0xD0]);
                                    }
                                    24 => {
                                        cb.code.extend_from_slice(&[0x39, 0xC8, 0x0F, 0x4F, 0xC1]);
                                    }
                                    25 => {
                                        cb.code.extend_from_slice(&[0x39, 0xC8, 0x0F, 0x47, 0xC1]);
                                    }
                                    26 => {
                                        cb.code.extend_from_slice(&[0x39, 0xC8, 0x0F, 0x4C, 0xC1]);
                                    }
                                    27 => {
                                        cb.code.extend_from_slice(&[0x39, 0xC8, 0x0F, 0x42, 0xC1]);
                                    }
                                    28 => cb.code.extend_from_slice(&[0xD3, 0xC0]), // rol eax, cl
                                    29 => cb.code.extend_from_slice(&[0xD3, 0xC8]), // ror eax, cl
                                    30 => cb.code.extend_from_slice(&[0x0F, 0xB3, 0xC8]), // btr eax, ecx (bclr)
                                    31 => {
                                        cb.code.extend_from_slice(&[
                                            0x0F, 0xA3, 0xC8, 0x0F, 0x92, 0xC0, 0x0F, 0xB6, 0xC0,
                                        ]); // bt eax, ecx; setc al; movzx eax, al (bext)
                                    }
                                    32 => cb.code.extend_from_slice(&[0x0F, 0xBB, 0xC8]), // btc eax, ecx (binv)
                                    33 => cb.code.extend_from_slice(&[0x0F, 0xAB, 0xC8]), // bts eax, ecx (bset)
                                    34 => {
                                        cb.push(0x25);
                                        cb.push_u32(0xFFFF);
                                    }
                                    35 => {
                                        cb.code.extend_from_slice(&[
                                            0x31, 0xD2, 0x85, 0xC9, 0x0F, 0x44, 0xC2,
                                        ]);
                                    }
                                    36 => {
                                        cb.code.extend_from_slice(&[
                                            0x31, 0xD2, 0x85, 0xC9, 0x0F, 0x45, 0xC2,
                                        ]);
                                    }
                                    _ => unreachable!(),
                                }
                                cb.store_reg(rd, RAX);
                            }
                        }
                        _ => unreachable!(),
                    }
                }
                DecodedOp::UnaryB { kind, rd, rs1 } => {
                    cb.cmp_ctx_u8_zero(CTX_ENABLE_B);
                    cb.bail_jcc(CC_E, idx_u32, rel_pc);
                    if rd != 0 {
                        match kind {
                            0 => {
                                // clz: if eax == 0 => 32 else (bsr eax, eax) ^ 31
                                cb.load_reg(RAX, rs1);
                                cb.code.extend_from_slice(&[0x85, 0xC0]);
                                let nz = cb.jcc_rel32(CC_NE);
                                cb.code.extend_from_slice(&[0xB8, 32, 0, 0, 0]);
                                let done = cb.jmp_rel32();
                                let nz_pos = cb.pos();
                                cb.patch_rel32(nz, nz_pos);
                                cb.code
                                    .extend_from_slice(&[0x0F, 0xBD, 0xC0, 0x83, 0xF0, 31]);
                                let done_pos = cb.pos();
                                cb.patch_rel32(done, done_pos);
                                cb.store_reg(rd, RAX);
                            }
                            1 => {
                                // ctz: if eax == 0 => 32 else bsf eax, eax
                                cb.load_reg(RAX, rs1);
                                cb.code.extend_from_slice(&[0x85, 0xC0]);
                                let nz = cb.jcc_rel32(CC_NE);
                                cb.code.extend_from_slice(&[0xB8, 32, 0, 0, 0]);
                                let done = cb.jmp_rel32();
                                let nz_pos = cb.pos();
                                cb.patch_rel32(nz, nz_pos);
                                cb.code.extend_from_slice(&[0x0F, 0xBC, 0xC0]);
                                let done_pos = cb.pos();
                                cb.patch_rel32(done, done_pos);
                                cb.store_reg(rd, RAX);
                            }
                            3 => {
                                cb.load_reg(RAX, rs1);
                                cb.code.extend_from_slice(&[0x0F, 0xBE, 0xC0]); // movsx eax, al
                                cb.store_reg(rd, RAX);
                            }
                            4 => {
                                cb.load_reg(RAX, rs1);
                                cb.code.extend_from_slice(&[0x0F, 0xBF, 0xC0]); // movsx eax, ax
                                cb.store_reg(rd, RAX);
                            }
                            6 => {
                                cb.load_reg(RAX, rs1);
                                cb.code.extend_from_slice(&[0x0F, 0xC8]); // bswap eax (rev8)
                                cb.store_reg(rd, RAX);
                            }
                            _ => {
                                cb.bail_jmp(idx_u32, rel_pc);
                                unconditional_bail = true;
                                break;
                            }
                        }
                    }
                }
                DecodedOp::ImmB {
                    kind,
                    rd,
                    rs1,
                    shamt,
                } => {
                    cb.cmp_ctx_u8_zero(CTX_ENABLE_B);
                    cb.bail_jcc(CC_E, idx_u32, rel_pc);
                    if rd != 0 {
                        let s = shamt & 31;
                        cb.load_reg(RAX, rs1);
                        match kind {
                            0 => cb.code.extend_from_slice(&[0xC1, 0xC8, s]), // rori
                            1 => cb.code.extend_from_slice(&[0x0F, 0xBA, 0xF0, s]), // bclri
                            2 => cb.code.extend_from_slice(&[
                                0x0F, 0xBA, 0xE0, s, 0x0F, 0x92, 0xC0, 0x0F, 0xB6, 0xC0,
                            ]), // bexti
                            3 => cb.code.extend_from_slice(&[0x0F, 0xBA, 0xF8, s]), // binvi
                            4 => cb.code.extend_from_slice(&[0x0F, 0xBA, 0xE8, s]), // bseti
                            _ => unreachable!(),
                        }
                        cb.store_reg(rd, RAX);
                    }
                }
                DecodedOp::Fence => {}
                DecodedOp::Load {
                    f3,
                    rd,
                    rs1,
                    offset,
                } => {
                    let size = match f3 & 0x3 {
                        0 => 1,
                        1 => 2,
                        _ => 4,
                    };
                    // va = regs[rs1] + offset -> ECX
                    cb.load_reg(RCX, rs1);
                    if offset != 0 {
                        cb.code.extend_from_slice(&[0x81, 0xC1]);
                        cb.push_u32(offset);
                    }
                    cb.emit_translate_mem(size, false, idx_u32, rel_pc);
                    match f3 {
                        0x0 => cb.code.extend_from_slice(&[0x41, 0x0F, 0xBE, 0x04, 0x14]), // movsx eax, byte [r12+rdx]
                        0x1 => cb.code.extend_from_slice(&[0x41, 0x0F, 0xBF, 0x04, 0x14]), // movsx eax, word [r12+rdx]
                        0x2 => cb.code.extend_from_slice(&[0x41, 0x8B, 0x04, 0x14]), // mov eax, [r12+rdx]
                        0x4 => cb.code.extend_from_slice(&[0x41, 0x0F, 0xB6, 0x04, 0x14]), // movzx eax, byte [r12+rdx]
                        0x5 => cb.code.extend_from_slice(&[0x41, 0x0F, 0xB7, 0x04, 0x14]), // movzx eax, word [r12+rdx]
                        _ => {
                            cb.bail_jmp(idx_u32, rel_pc);
                            unconditional_bail = true;
                            break;
                        }
                    }
                    cb.store_reg(rd, RAX);
                }
                DecodedOp::Store {
                    f3,
                    rs1,
                    rs2,
                    offset,
                } => {
                    let size = 1u32 << (f3 & 0x3);
                    cb.load_reg(RCX, rs1);
                    if offset != 0 {
                        cb.code.extend_from_slice(&[0x81, 0xC1]);
                        cb.push_u32(offset);
                    }
                    cb.emit_translate_mem(size, true, idx_u32, rel_pc);
                    cb.load_reg(RAX, rs2);
                    match f3 {
                        0x0 => cb.code.extend_from_slice(&[0x41, 0x88, 0x04, 0x14]),
                        0x1 => cb.code.extend_from_slice(&[0x66, 0x41, 0x89, 0x04, 0x14]),
                        0x2 => cb.code.extend_from_slice(&[0x41, 0x89, 0x04, 0x14]),
                        _ => {
                            cb.bail_jmp(idx_u32, rel_pc);
                            unconditional_bail = true;
                            break;
                        }
                    }
                }
                DecodedOp::Jal { rd, offset } => {
                    let rel_target = rel_pc.wrapping_add(offset);
                    // Alignment check BEFORE mutating `rd`:
                    cb.mov_reg32_ctx(RAX, CTX_PC);
                    if rel_target != 0 {
                        cb.push(0x05);
                        cb.push_u32(rel_target);
                    }
                    cb.code.extend_from_slice(&[0xA8, align_err_mask]);
                    cb.bail_jcc(CC_NE, idx_u32, rel_pc);
                    cb.code.extend_from_slice(&[0x89, 0xC7]); // mov edi, eax

                    if rd != 0 {
                        cb.mov_reg32_ctx(RDX, CTX_PC);
                        cb.code.extend_from_slice(&[0x81, 0xC2]); // add edx, rel_pc + inst_len
                        cb.push_u32(rel_pc.wrapping_add(inst_len));
                        cb.store_reg(rd, RDX);
                    }
                    cb.emit_cov_edge(rel_pc);
                    cb.mov_ctx_reg32(CTX_PC, RDI);
                    cb.add_ctx_u32(CTX_EXECUTED, idx_u32 + 1);
                    ended_with_terminator = true;
                    break;
                }
                DecodedOp::Jalr { rd, rs1, offset } => {
                    cb.load_reg(RAX, rs1);
                    if offset != 0 {
                        cb.push(0x05);
                        cb.push_u32(offset);
                    }
                    cb.code.extend_from_slice(&[0x83, 0xE0, 0xFE]); // and eax, -2
                    cb.code.extend_from_slice(&[0xA8, align_err_mask]);
                    cb.bail_jcc(CC_NE, idx_u32, rel_pc);
                    cb.code.extend_from_slice(&[0x89, 0xC7]); // mov edi, eax

                    if rd != 0 {
                        cb.mov_reg32_ctx(RDX, CTX_PC);
                        cb.code.extend_from_slice(&[0x81, 0xC2]);
                        cb.push_u32(rel_pc.wrapping_add(inst_len));
                        cb.store_reg(rd, RDX);
                    }
                    cb.emit_cov_edge(rel_pc);
                    cb.mov_ctx_reg32(CTX_PC, RDI);
                    cb.add_ctx_u32(CTX_EXECUTED, idx_u32 + 1);
                    ended_with_terminator = true;
                    break;
                }
                DecodedOp::Branch {
                    f3,
                    rs1,
                    rs2,
                    offset,
                } => {
                    cb.load_reg(RAX, rs1);
                    cb.load_reg(RCX, rs2);
                    cb.code.extend_from_slice(&[0x39, 0xC8]); // cmp eax, ecx
                    let cc = match f3 {
                        0x0 => CC_E,
                        0x1 => CC_NE,
                        0x4 => CC_L,
                        0x5 => CC_GE,
                        0x6 => CC_B,
                        0x7 => CC_AE,
                        _ => return None,
                    };
                    let taken_jmp = cb.jcc_rel32(cc);

                    // Not taken -> fallthrough
                    cb.mov_reg32_ctx(RDI, CTX_PC);
                    cb.code.extend_from_slice(&[0x81, 0xC7]);
                    cb.push_u32(rel_pc.wrapping_add(inst_len));
                    cb.emit_cov_edge(rel_pc);
                    cb.mov_ctx_reg32(CTX_PC, RDI);
                    cb.add_ctx_u32(CTX_EXECUTED, idx_u32 + 1);
                    let done_jmp = cb.jmp_rel32();

                    // Taken branch target
                    let taken_pos = cb.pos();
                    cb.patch_rel32(taken_jmp, taken_pos);
                    let rel_target = rel_pc.wrapping_add(offset);
                    cb.mov_reg32_ctx(RAX, CTX_PC);
                    if rel_target != 0 {
                        cb.push(0x05);
                        cb.push_u32(rel_target);
                        cb.code.extend_from_slice(&[0xA8, align_err_mask]);
                        cb.bail_jcc(CC_NE, idx_u32, rel_pc);
                    }
                    cb.code.extend_from_slice(&[0x89, 0xC7]); // mov edi, eax
                    cb.emit_cov_edge(rel_pc);
                    if rel_target != 0 {
                        cb.mov_ctx_reg32(CTX_PC, RDI);
                    }
                    cb.add_ctx_u32(CTX_EXECUTED, idx_u32 + 1);

                    let end_branch = cb.pos();
                    cb.patch_rel32(done_jmp, end_branch);
                    ended_with_terminator = true;
                    break;
                }
                _ => {
                    cb.bail_jmp(idx_u32, rel_pc);
                    unconditional_bail = true;
                    break;
                }
            }
            rel_pc = rel_pc.wrapping_add(inst_len);
        }

        if !ended_with_terminator && !unconditional_bail {
            cb.add_ctx_u32(CTX_PC, rel_pc);
            cb.add_ctx_u32(CTX_EXECUTED, len as u32);
        }

        // Fast intra-page AND cross-page direct tail-chaining dispatcher:
        let mut exit_ok_sites = Vec::with_capacity(12);
        cb.mov_reg32_ctx(RAX, CTX_EXECUTED);
        cb.cmp_reg32_ctx(RAX, CTX_BUDGET);
        exit_ok_sites.push(cb.jcc_rel32(CC_AE));

        cb.mov_reg32_ctx(RCX, CTX_PC);
        cb.code.extend_from_slice(&[0xF6, 0xC1, align_err_mask]); // test cl, align_err_mask
        exit_ok_sites.push(cb.jcc_rel32(CC_NE));

        // Check same-page VA first
        cb.code.extend_from_slice(&[0x89, 0xC8, 0x25]); // mov eax, ecx; and eax, 0xFFFFF000
        cb.push_u32(0xFFFF_F000);
        cb.cmp_reg32_ctx(RAX, CTX_PAGE_VA);
        let same_page_check = cb.jcc_rel32(CC_E);

        // --- Cross-page translation resolution (Bare RAM or Sv32 Fetch TLB, PMP off) ---
        cb.cmp_ctx_u8_zero(CTX_PMP_BARE);
        exit_ok_sites.push(cb.jcc_rel32(CC_NE));
        cb.cmp_ctx_u8_zero(CTX_MMU_FETCH);
        let bare_cross = cb.jcc_rel32(CC_E);

        // Sv32 cross-page fetch TLB lookup (`vpn = ecx >> 12`)
        cb.code.extend_from_slice(&[0x89, 0xCA, 0xC1, 0xEA, 0x0C]); // mov edx, ecx; shr edx, 12
        cb.code.extend_from_slice(&[0x89, 0xD6, 0x81, 0xE6]); // mov esi, edx; and esi, 0x3FF
        cb.push_u32(0x3FF);
        cb.code.extend_from_slice(&[0xC1, 0xE6, 0x04]); // shl esi, 4
        cb.mov_reg64_ctx(R8, CTX_FETCH_TLB);
        cb.mov_reg64_ctx(R9, CTX_FETCH_PREFIX);
        cb.code.extend_from_slice(&[0x49, 0x09, 0xD1]); // or r9, rdx
        cb.code.extend_from_slice(&[0x4D, 0x3B, 0x0C, 0x30]); // cmp r9, [r8 + rsi]
        let fetch_tlb_hit = cb.jcc_rel32(CC_E);
        cb.mov_reg64_ctx(R8, CTX_TLB_REFILL);
        cb.code.extend_from_slice(&[0x4D, 0x85, 0xC0]);
        exit_ok_sites.push(cb.jcc_rel32(CC_E));
        cb.push(0x51); // push rcx
        cb.mov_reg64_ctx(RDI, CTX_TLB_HOST);
        cb.code.extend_from_slice(&[0x89, 0xCE]); // mov esi, ecx
        cb.push(0xBA);
        cb.push_u32(2); // AccessType::Fetch
        cb.code.extend_from_slice(&[0x41, 0xFF, 0xD0]); // call r8
        cb.push(0x59); // pop rcx
        cb.code.extend_from_slice(&[0x48, 0x85, 0xC0]); // test rax, rax
        exit_ok_sites.push(cb.jcc_rel32(0x08)); // js exit_ok
        cb.code.extend_from_slice(&[0x89, 0xC2]); // mov edx, eax
        cb.code.extend_from_slice(&[0x89, 0xC8, 0x25]); // recompute eax = ecx & ~0xFFF
        cb.push_u32(0xFFFF_F000);
        let fetch_ppn_done = cb.jmp_rel32();

        let fetch_hit_pos = cb.pos();
        cb.patch_rel32(fetch_tlb_hit, fetch_hit_pos);
        cb.code.extend_from_slice(&[0x41, 0x8B, 0x54, 0x30, 0x08]); // mov edx, [r8 + rsi + 8] (ppn_off)
        let fetch_after = cb.pos();
        cb.patch_rel32(fetch_ppn_done, fetch_after);
        cb.mov_ctx_reg32(CTX_PAGE_VA, RAX);
        cb.code.extend_from_slice(&[0x89, 0xD6, 0x81, 0xC6]); // mov esi, edx; add esi, RAM_BASE
        cb.push_u32(RAM_BASE);
        cb.mov_ctx_reg32(CTX_PAGE_PA, RSI);
        let sv32_done_cross = cb.jmp_rel32();

        // Bare cross-page bounds check (`new_page_va` in EAX)
        let bare_cross_pos = cb.pos();
        cb.patch_rel32(bare_cross, bare_cross_pos);
        cb.code.extend_from_slice(&[0x89, 0xC2, 0x81, 0xEA]); // mov edx, eax; sub edx, RAM_BASE
        cb.push_u32(RAM_BASE);
        cb.mov_reg32_ctx(RSI, CTX_RAM_LIMIT);
        cb.code.extend_from_slice(&[0x81, 0xEE]); // sub esi, 4096
        cb.push_u32(4096);
        exit_ok_sites.push(cb.jcc_rel32(CC_B));
        cb.code.extend_from_slice(&[0x39, 0xF2]); // cmp edx, esi
        exit_ok_sites.push(cb.jcc_rel32(CC_A));
        cb.mov_ctx_reg32(CTX_PAGE_VA, RAX);
        cb.mov_ctx_reg32(CTX_PAGE_PA, RAX);

        let update_gen_pos = cb.pos();
        cb.patch_rel32(sv32_done_cross, update_gen_pos);
        // EDX holds `ppn_off`; compute page_gen_ptr = page_gen_base + (ppn_off >> 12) * 4
        cb.code
            .extend_from_slice(&[0xC1, 0xEA, 0x0C, 0xC1, 0xE2, 0x02]); // shr edx, 12; shl edx, 2
        cb.mov_reg64_ctx(R8, CTX_PAGE_GEN_BASE);
        cb.code.extend_from_slice(&[0x4D, 0x8D, 0x04, 0x10]); // lea r8, [r8 + rdx]
        cb.mov_ctx_reg64(CTX_PAGE_GEN_PTR, R8);
        cb.code.extend_from_slice(&[0x41, 0x8B, 0x00]); // mov eax, [r8]
        cb.mov_ctx_reg32(CTX_EXPECTED_PAGE_GEN, RAX);
        let after_cross_update = cb.jmp_rel32();

        // Same-page verification (`page_gen` unchanged)
        let same_page_pos = cb.pos();
        cb.patch_rel32(same_page_check, same_page_pos);
        cb.mov_reg64_ctx(R8, CTX_PAGE_GEN_PTR);
        cb.code.extend_from_slice(&[0x41, 0x8B, 0x00]); // mov eax, [r8]
        cb.cmp_reg32_ctx(RAX, CTX_EXPECTED_PAGE_GEN);
        exit_ok_sites.push(cb.jcc_rel32(CC_NE));

        let dispatch_pos = cb.pos();
        cb.patch_rel32(after_cross_update, dispatch_pos);
        // Compute next_pa = CTX_PAGE_PA | (pc & 0xFFF), slot_off = ((next_pa >> 1) & BLOCK_CACHE_MASK) << 5
        cb.code.extend_from_slice(&[0x89, 0xCA, 0x81, 0xE2]);
        cb.push_u32(0xFFF);
        cb.or_reg32_ctx(RDX, CTX_PAGE_PA);
        cb.code.extend_from_slice(&[0x89, 0xD0, 0xD1, 0xE8, 0x25]); // mov eax, edx; shr eax, 1; and eax, MASK
        cb.push_u32(crate::block::BLOCK_CACHE_MASK as u32);
        cb.code.extend_from_slice(&[0xC1, 0xE0, 0x05]); // shl eax, 5 (* 32 bytes)

        cb.mov_reg64_ctx(R9, CTX_ENTRIES);
        cb.code.extend_from_slice(&[0x41, 0x39, 0x14, 0x01]); // cmp dword [r9+rax], edx
        exit_ok_sites.push(cb.jcc_rel32(CC_NE));
        cb.mov_reg32_ctx(RSI, CTX_EXPECTED_PAGE_GEN);
        cb.code.extend_from_slice(&[0x41, 0x39, 0x74, 0x01, 0x04]); // cmp [r9+rax+4], esi
        exit_ok_sites.push(cb.jcc_rel32(CC_NE));
        cb.mov_reg32_ctx(RSI, CTX_EXPECTED_EPOCH);
        cb.code.extend_from_slice(&[0x41, 0x39, 0x74, 0x01, 0x08]); // cmp [r9+rax+8], esi
        exit_ok_sites.push(cb.jcc_rel32(CC_NE));
        cb.code.extend_from_slice(&[0x0F, 0xB6]); // movzx esi, byte [rbp+CTX_ISA_FLAGS]
        cb.emit_ctx_modrm(RSI, CTX_ISA_FLAGS);
        cb.code.extend_from_slice(&[0x41, 0x38, 0x74, 0x01, 12]); // cmp byte [r9+rax+12], sil
        exit_ok_sites.push(cb.jcc_rel32(CC_NE));

        // Guarantee target block fits strictly inside remaining `budget`:
        cb.code
            .extend_from_slice(&[0x41, 0x0F, 0xB6, 0x54, 0x01, 13]);
        cb.add_reg32_ctx(RDX, CTX_EXECUTED);
        cb.cmp_reg32_ctx(RDX, CTX_BUDGET);
        exit_ok_sites.push(cb.jcc_rel32(CC_A));

        cb.code.extend_from_slice(&[0x4D, 0x8B, 0x4C, 0x01, 16]); // mov r9, qword [r9+rax+16]
        cb.code.extend_from_slice(&[0x4D, 0x85, 0xC9]); // test r9, r9
        exit_ok_sites.push(cb.jcc_rel32(CC_E));
        cb.code.extend_from_slice(&[0x41, 0xFF, 0xE1]); // jmp r9 (direct tail jump!)

        let exit_ok_pos = cb.pos();
        for p in exit_ok_sites {
            cb.patch_rel32(p, exit_ok_pos);
        }
        cb.code.extend_from_slice(&[0xB8, 0xFF, 0xFF, 0xFF, 0xFF]); // mov eax, u32::MAX
        let finish_jmp = cb.jmp_rel32();

        // Emit deduplicated per-instruction bailout handlers
        let bail_list = std::mem::take(&mut cb.bail_sites);
        let mut bail_epilogue_jmps = Vec::new();
        for inst_i in 0..len as u32 {
            let mut rel_for_i = None;
            for &(patch_pos, b_idx, b_rel) in &bail_list {
                if b_idx == inst_i {
                    if rel_for_i.is_none() {
                        rel_for_i = Some((cb.pos(), b_rel));
                    }
                    cb.patch_rel32(patch_pos, rel_for_i.unwrap().0);
                }
            }
            if let Some((_, b_rel)) = rel_for_i {
                cb.add_ctx_u32(CTX_PC, b_rel);
                cb.add_ctx_u32(CTX_EXECUTED, inst_i);
                cb.push(0xB8); // mov eax, inst_i
                cb.push_u32(inst_i);
                bail_epilogue_jmps.push(cb.jmp_rel32());
            }
        }

        let epilogue_pos = cb.pos();
        cb.patch_rel32(finish_jmp, epilogue_pos);
        for p in bail_epilogue_jmps {
            cb.patch_rel32(p, epilogue_pos);
        }
        cb.emit_epilogue();

        Some((cb.code, loop_top))
    }
}

#[cfg(not(all(feature = "jit", any(target_arch = "x86_64", target_arch = "aarch64"))))]
mod imp {
    use crate::block::DecodedBlock;

    #[repr(C)]
    pub struct JitCtx {
        pub pc: u32,
        pub executed: u32,
    }

    pub struct JitCache;

    impl JitCache {
        pub fn new(_num_slots: usize) -> Self {
            Self
        }

        pub fn clear(&mut self) {}

        pub fn compile_noop(_blk: &DecodedBlock) {}
    }
}

pub use imp::*;
