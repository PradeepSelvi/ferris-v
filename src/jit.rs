//! Optional feature-gated (`--features jit`) native `x86_64` basic-block JIT compiler.
//!
//! Disabled by default so standard builds stay 100% pure safe Rust across all hosts.
//! When enabled on `x86_64` (Windows & Linux), compiles hot `DecodedBlock` traces into
//! W^X host machine code supporting ALU, branches/jumps with self-loop chaining, and
//! direct bare/Sv32 fast-TLB loads and stores, falling back seamlessly to the interpreter
//! on TLB misses, MMIO, SMC, or unimplemented instructions.

#[cfg(all(feature = "jit", target_arch = "x86_64"))]
mod imp {
    use crate::block::DecodedBlock;
    use crate::bus::RAM_BASE;
    use crate::cpu::DecodedOp;

    // Host x86_64 GP register numbers used by helper emitters
    const RAX: u8 = 0;
    const RCX: u8 = 1;
    const RDX: u8 = 2;
    const RSI: u8 = 6;
    const R8: u8 = 8;
    const R9: u8 = 9;

    // x86_64 Jcc condition codes (for 0x0F 0x80+cc / 0x0F 0x90+cc)
    const CC_B: u8 = 0x02; // below (unsigned <)
    const CC_AE: u8 = 0x03; // above or equal (unsigned >=)
    const CC_E: u8 = 0x04; // equal
    const CC_NE: u8 = 0x05; // not equal
    const CC_A: u8 = 0x07; // above (unsigned >)
    const CC_L: u8 = 0x0C; // less (signed <)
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
        pub entries: *const CompiledEntry, // +48
        pub page_gen_ptr: *const u32,      // +56
        pub load_tag_prefix: u64,          // +64
        pub store_tag_prefix: u64,         // +72
        pub ram_limit_u32: u32,            // +80
        pub pc: u32,                       // +84
        pub executed: u32,                 // +88
        pub budget: u32,                   // +92
        pub page_va: u32,                  // +96
        pub page_pa: u32,                  // +100
        pub expected_page_gen: u32,        // +104
        pub expected_epoch: u32,           // +108
        pub mmu_load_active: u8,           // +112
        pub mmu_store_active: u8,          // +113
        pub strict_align: u8,              // +114
        pub dirty_tracking: u8,            // +115
        pub slow_store: u8,                // +116
        pub pmp_bare_active: u8,           // +117
        pub isa_flags: u8,                 // +118
        pub enable_b: u8,                  // +119
        pub enable_zicond: u8,             // +120
        pub _pad: [u8; 7],                 // +121..128
    }

    const CTX_CODE_BITMAP: u8 = 16;
    const CTX_DIRTY_BITMAP: u8 = 24;
    const CTX_LOAD_TLB: u8 = 32;
    const CTX_STORE_TLB: u8 = 40;
    const CTX_ENTRIES: u8 = 48;
    const CTX_PAGE_GEN_PTR: u8 = 56;
    const CTX_LOAD_PREFIX: u8 = 64;
    const CTX_STORE_PREFIX: u8 = 72;
    const CTX_RAM_LIMIT: u8 = 80;
    const CTX_PC: u8 = 84;
    const CTX_EXECUTED: u8 = 88;
    const CTX_BUDGET: u8 = 92;
    const CTX_PAGE_VA: u8 = 96;
    const CTX_PAGE_PA: u8 = 100;
    const CTX_EXPECTED_PAGE_GEN: u8 = 104;
    const CTX_EXPECTED_EPOCH: u8 = 108;
    const CTX_MMU_LOAD: u8 = 112;
    const CTX_MMU_STORE: u8 = 113;
    const CTX_STRICT_ALIGN: u8 = 114;
    const CTX_DIRTY_TRACKING: u8 = 115;
    const CTX_SLOW_STORE: u8 = 116;
    const CTX_PMP_BARE: u8 = 117;
    const CTX_ISA_FLAGS: u8 = 118;
    const CTX_ENABLE_B: u8 = 119;
    const CTX_ENABLE_ZICOND: u8 = 120;

    pub type JitFn = unsafe extern "sysv64" fn(*mut JitCtx) -> u32;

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
        }
        const MEM_COMMIT_RESERVE: u32 = 0x3000;
        const MEM_RELEASE: u32 = 0x8000;
        const PAGE_READWRITE: u32 = 0x04;
        const PAGE_EXECUTE_READ: u32 = 0x20;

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
    }

    #[cfg(unix)]
    mod os_mem {
        extern "C" {
            fn mmap(
                addr: *mut u8,
                len: usize,
                prot: i32,
                flags: i32,
                fd: i32,
                offset: isize,
            ) -> *mut u8;
            fn mprotect(addr: *mut u8, len: usize, prot: i32) -> i32;
            fn munmap(addr: *mut u8, len: usize) -> i32;
        }
        const PROT_READ: i32 = 0x1;
        const PROT_WRITE: i32 = 0x2;
        const PROT_EXEC: i32 = 0x4;
        #[cfg(target_os = "macos")]
        const MAP_PRIVATE_ANON: i32 = 0x1002;
        #[cfg(not(target_os = "macos"))]
        const MAP_PRIVATE_ANON: i32 = 0x22;

        pub unsafe fn alloc_rw(size: usize) -> *mut u8 {
            let p = mmap(
                std::ptr::null_mut(),
                size,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE_ANON,
                -1,
                0,
            );
            if p as isize == -1 {
                std::ptr::null_mut()
            } else {
                p
            }
        }
        pub unsafe fn set_rw(ptr: *mut u8, size: usize) -> bool {
            mprotect(ptr, size, PROT_READ | PROT_WRITE) == 0
        }
        pub unsafe fn set_rx(ptr: *mut u8, size: usize) -> bool {
            mprotect(ptr, size, PROT_READ | PROT_EXEC) == 0
        }
        pub unsafe fn free_slab(ptr: *mut u8, size: usize) {
            if !ptr.is_null() {
                let _ = munmap(ptr, size);
            }
        }
    }

    struct ExecSlab {
        ptr: *mut u8,
        cap: usize,
        used: usize,
        rx_page_bits: Vec<u64>,
    }

    // SAFETY: `ExecSlab` owns a uniquely mapped virtual memory region and is only mutated with `&mut self`.
    unsafe impl Send for ExecSlab {}

    impl ExecSlab {
        fn new(cap: usize) -> Option<Self> {
            let cap = (cap + 4095) & !4095;
            // SAFETY: OS virtual memory allocation of `cap` bytes initialized RW (never W+X).
            let ptr = unsafe { os_mem::alloc_rw(cap) };
            if ptr.is_null() {
                None
            } else {
                Some(Self {
                    ptr,
                    cap,
                    used: 0,
                    rx_page_bits: vec![0u64; cap.div_ceil(4096).div_ceil(64)],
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

        fn append_code(&mut self, bytes: &[u8], body_off: usize) -> Option<(JitFn, usize)> {
            let aligned = (self.used + 15) & !15;
            let end = aligned + bytes.len();
            if end > self.cap {
                return None;
            }
            let first_pg = aligned >> 12;
            let last_pg = (end.saturating_sub(1)) >> 12;
            // SAFETY: Flips ONLY touched 4 KiB page(s) strictly W^X: RX -> RW -> copy -> RX.
            unsafe {
                for pg in first_pg..=last_pg {
                    if self.is_page_rx(pg) {
                        if !os_mem::set_rw(self.ptr.add(pg << 12), 4096) {
                            return None;
                        }
                        self.set_page_rx(pg, false);
                    }
                }
                let dst = self.ptr.add(aligned);
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
                for pg in first_pg..=last_pg {
                    if !os_mem::set_rx(self.ptr.add(pg << 12), 4096) {
                        return None;
                    }
                    self.set_page_rx(pg, true);
                }
                self.used = end;
                let func = std::mem::transmute::<*const u8, JitFn>(dst as *const u8);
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

    struct CodeBuf {
        code: Vec<u8>,
        bail_sites: Vec<(usize, u32, u32)>, // (patch_pos, inst_idx, rel_pc)
    }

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

        // mov rbp, rdi; push rbx/rbp/r12; load rbx=regs, r12=ram_base
        fn emit_prologue(&mut self) {
            self.push(0x53); // push rbx
            self.push(0x55); // push rbp
            self.code.extend_from_slice(&[0x41, 0x54]); // push r12
            self.code.extend_from_slice(&[0x48, 0x89, 0xFD]); // mov rbp, rdi
            self.code.extend_from_slice(&[0x48, 0x8B, 0x5D, 0x00]); // mov rbx, [rbp+0]
            self.code.extend_from_slice(&[0x4C, 0x8B, 0x65, 0x08]); // mov r12, [rbp+8]
        }

        fn emit_epilogue(&mut self) {
            self.code.extend_from_slice(&[0x41, 0x5C]); // pop r12
            self.push(0x5D); // pop rbp
            self.push(0x5B); // pop rbx
            self.push(0xC3); // ret
        }

        // Load guest reg `gr` into 32-bit host reg `dst` (0..=7).
        fn load_reg(&mut self, dst: u8, gr: u8) {
            if gr == 0 {
                self.push(0x31);
                self.push(0xC0 | (dst << 3) | dst);
            } else {
                self.push(0x8B);
                self.push(0x43 | (dst << 3));
                self.push(gr * 4);
            }
        }

        // Store 32-bit host reg `src` (0..=7) into guest reg `gr` (no-op if x0).
        fn store_reg(&mut self, gr: u8, src: u8) {
            if gr != 0 {
                self.push(0x89);
                self.push(0x43 | (src << 3));
                self.push(gr * 4);
            }
        }

        fn store_reg_imm32(&mut self, gr: u8, imm: u32) {
            if gr != 0 {
                self.push(0xC7);
                self.push(0x43);
                self.push(gr * 4);
                self.push_u32(imm);
            }
        }

        fn mov_reg32_ctx(&mut self, dst: u8, off: u8) {
            self.push(0x8B);
            self.push(0x45 | (dst << 3));
            self.push(off);
        }

        fn mov_reg64_ctx(&mut self, dst: u8, off: u8) {
            let rex = 0x48 | if dst >= 8 { 4 } else { 0 };
            self.push(rex);
            self.push(0x8B);
            self.push(0x45 | ((dst & 7) << 3));
            self.push(off);
        }

        fn mov_ctx_reg32(&mut self, off: u8, src: u8) {
            self.push(0x89);
            self.push(0x45 | (src << 3));
            self.push(off);
        }

        fn add_ctx_u32(&mut self, off: u8, v: u32) {
            if v == 0 {
                return;
            }
            if v <= 127 {
                self.code.extend_from_slice(&[0x83, 0x45, off, v as u8]);
            } else {
                self.code.extend_from_slice(&[0x81, 0x45, off]);
                self.push_u32(v);
            }
        }

        fn cmp_ctx_u8_zero(&mut self, off: u8) {
            self.code.extend_from_slice(&[0x80, 0x7D, off, 0x00]);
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

            let mmu_off = if is_store {
                CTX_MMU_STORE
            } else {
                CTX_MMU_LOAD
            };
            self.cmp_ctx_u8_zero(mmu_off);
            let bare_jump = self.jcc_rel32(CC_E);

            // --- Sv32 Active TLB Fast-Path ---
            if size > 1 {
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
            self.bail_jcc(CC_NE, idx, rel_pc);
            // mov edx, [r8 + rax + 8]
            self.code.extend_from_slice(&[0x41, 0x8B, 0x54, 0x00, 0x08]);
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

        for idx in 0..len {
            let inst = blk.insts[idx];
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
                        0..=13 | 18..=29 | 34..=36 => {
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
                                        // movsxd rax, eax; movsxd rcx, ecx; imul rax, rcx; shr rax, 32
                                        cb.code.extend_from_slice(&[
                                            0x48, 0x63, 0xC0, 0x48, 0x63, 0xC9,
                                        ]);
                                        cb.code.extend_from_slice(&[
                                            0x48, 0x0F, 0xAF, 0xC1, 0x48, 0xC1, 0xE8, 0x20,
                                        ]);
                                    }
                                    12 => {
                                        // movsxd rax, eax; (ecx zero-ext); imul rax, rcx; shr rax, 32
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
                                        // not ecx; and eax, ecx
                                    }
                                    22 => {
                                        cb.code.extend_from_slice(&[0xF7, 0xD1, 0x09, 0xC8]);
                                        // not ecx; or eax, ecx
                                    }
                                    23 => {
                                        cb.code.extend_from_slice(&[0x31, 0xC8, 0xF7, 0xD0]);
                                        // xor; not eax
                                    }
                                    24 => {
                                        cb.code.extend_from_slice(&[0x39, 0xC8, 0x0F, 0x4F, 0xC1]);
                                        // cmp eax,ecx; cmovg eax,ecx
                                    }
                                    25 => {
                                        cb.code.extend_from_slice(&[0x39, 0xC8, 0x0F, 0x47, 0xC1]);
                                        // cmova eax,ecx
                                    }
                                    26 => {
                                        cb.code.extend_from_slice(&[0x39, 0xC8, 0x0F, 0x4C, 0xC1]);
                                        // cmovl eax,ecx
                                    }
                                    27 => {
                                        cb.code.extend_from_slice(&[0x39, 0xC8, 0x0F, 0x42, 0xC1]);
                                        // cmovb eax,ecx
                                    }
                                    28 => cb.code.extend_from_slice(&[0xD3, 0xC0]), // rol eax, cl
                                    29 => cb.code.extend_from_slice(&[0xD3, 0xC8]), // ror eax, cl
                                    34 => {
                                        cb.push(0x25);
                                        cb.push_u32(0xFFFF);
                                    }
                                    35 => {
                                        // czero.eqz: if ecx == 0 => 0 else eax
                                        cb.code.extend_from_slice(&[
                                            0x31, 0xD2, 0x85, 0xC9, 0x0F, 0x44, 0xC2,
                                        ]); // xor edx,edx; test ecx,ecx; cmove eax,edx
                                    }
                                    36 => {
                                        // czero.nez: if ecx != 0 => 0 else eax
                                        cb.code.extend_from_slice(&[
                                            0x31, 0xD2, 0x85, 0xC9, 0x0F, 0x45, 0xC2,
                                        ]); // cmovne eax,edx
                                    }
                                    _ => unreachable!(),
                                }
                                cb.store_reg(rd, RAX);
                            }
                        }
                        _ => {
                            cb.bail_jmp(idx_u32, rel_pc);
                            unconditional_bail = true;
                            break;
                        }
                    }
                }
                DecodedOp::UnaryB { kind, rd, rs1 } => {
                    cb.cmp_ctx_u8_zero(CTX_ENABLE_B);
                    cb.bail_jcc(CC_E, idx_u32, rel_pc);
                    if rd != 0 {
                        match kind {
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
                            _ => {
                                cb.bail_jmp(idx_u32, rel_pc);
                                unconditional_bail = true;
                                break;
                            }
                        }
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

                    if rd != 0 {
                        cb.mov_reg32_ctx(RDX, CTX_PC);
                        cb.code.extend_from_slice(&[0x81, 0xC2]); // add edx, rel_pc + inst_len
                        cb.push_u32(rel_pc.wrapping_add(inst_len));
                        cb.store_reg(rd, RDX);
                    }
                    cb.add_ctx_u32(CTX_EXECUTED, idx_u32 + 1);
                    if rel_target != 0 {
                        cb.mov_ctx_reg32(CTX_PC, RAX);
                    }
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

                    if rd != 0 {
                        cb.mov_reg32_ctx(RDX, CTX_PC);
                        cb.code.extend_from_slice(&[0x81, 0xC2]);
                        cb.push_u32(rel_pc.wrapping_add(inst_len));
                        cb.store_reg(rd, RDX);
                    }
                    cb.mov_ctx_reg32(CTX_PC, RAX);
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
                    cb.add_ctx_u32(CTX_PC, rel_pc.wrapping_add(inst_len));
                    cb.add_ctx_u32(CTX_EXECUTED, idx_u32 + 1);
                    let done_jmp = cb.jmp_rel32();

                    // Taken branch target
                    let taken_pos = cb.pos();
                    cb.patch_rel32(taken_jmp, taken_pos);
                    let rel_target = rel_pc.wrapping_add(offset);
                    if rel_target != 0 {
                        cb.mov_reg32_ctx(RAX, CTX_PC);
                        cb.push(0x05);
                        cb.push_u32(rel_target);
                        cb.code.extend_from_slice(&[0xA8, align_err_mask]);
                        cb.bail_jcc(CC_NE, idx_u32, rel_pc);
                        cb.mov_ctx_reg32(CTX_PC, RAX);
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

        // Fast intra-page direct tail-chaining dispatcher: if next_pc is still inside page_va,
        // budget remains, page wasn't invalidated, and target block is compiled, `jmp r9` (`body_ptr`)!
        let mut exit_ok_sites = Vec::with_capacity(8);
        cb.mov_reg32_ctx(RAX, CTX_EXECUTED);
        cb.push(0x3B);
        cb.code.extend_from_slice(&[0x45, CTX_BUDGET]); // cmp eax, [rbp+CTX_BUDGET]
        exit_ok_sites.push(cb.jcc_rel32(CC_AE));

        cb.mov_reg32_ctx(RCX, CTX_PC);
        cb.code.extend_from_slice(&[0xF6, 0xC1, align_err_mask]); // test cl, align_err_mask
        exit_ok_sites.push(cb.jcc_rel32(CC_NE));

        // mov eax, ecx; and eax, 0xFFFFF000; cmp eax, [rbp+CTX_PAGE_VA]; jne exit_ok
        cb.code.extend_from_slice(&[0x89, 0xC8, 0x25]);
        cb.push_u32(0xFFFF_F000);
        cb.push(0x3B);
        cb.code.extend_from_slice(&[0x45, CTX_PAGE_VA]);
        exit_ok_sites.push(cb.jcc_rel32(CC_NE));

        // Verify page_gen hasn't changed (catches SMC/DMA coherently)
        cb.mov_reg64_ctx(R8, CTX_PAGE_GEN_PTR);
        cb.code.extend_from_slice(&[0x41, 0x8B, 0x00]); // mov eax, [r8]
        cb.push(0x3B);
        cb.code.extend_from_slice(&[0x45, CTX_EXPECTED_PAGE_GEN]);
        exit_ok_sites.push(cb.jcc_rel32(CC_NE));

        // Compute next_pa = page_pa | (pc & 0xFFF), slot_off = ((next_pa >> 1) & BLOCK_CACHE_MASK) << 5
        cb.code.extend_from_slice(&[0x89, 0xCA, 0x81, 0xE2]);
        cb.push_u32(0xFFF);
        cb.push(0x0B);
        cb.code.extend_from_slice(&[0x55, CTX_PAGE_PA]); // or edx, [rbp+CTX_PAGE_PA]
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
        cb.code
            .extend_from_slice(&[0x0F, 0xB6, 0x75, CTX_ISA_FLAGS]); // movzx esi, byte [rbp+CTX_ISA_FLAGS]
        cb.code.extend_from_slice(&[0x41, 0x38, 0x74, 0x01, 12]); // cmp byte [r9+rax+12], sil
        exit_ok_sites.push(cb.jcc_rel32(CC_NE));

        // Guarantee target block fits strictly inside remaining `budget`:
        // movzx edx, byte [r9+rax+13]; add edx, [rbp+CTX_EXECUTED]; cmp edx, [rbp+CTX_BUDGET]; ja exit_ok
        cb.code
            .extend_from_slice(&[0x41, 0x0F, 0xB6, 0x54, 0x01, 13]);
        cb.code.extend_from_slice(&[0x03, 0x55, CTX_EXECUTED]);
        cb.code.extend_from_slice(&[0x3B, 0x55, CTX_BUDGET]);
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

#[cfg(not(all(feature = "jit", target_arch = "x86_64")))]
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
