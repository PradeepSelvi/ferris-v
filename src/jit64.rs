//! Optional feature-gated (`--features jit`) native `x86_64` RV64 basic-block JIT compiler.
//!
//! Compiles hot `DecodedBlock64` traces into W^X native `x86_64` machine code sharing
//! [`ExecSlab`](crate::jit) allocation and supporting RV64I/M (64-bit & `*W` 32-bit ops),
//! Bare & Sv39/Sv48 fast-TLB loads/stores, in-JIT TLB refill trampoline, and cross-page chaining.

#[cfg(all(feature = "jit", target_arch = "x86_64"))]
mod imp {
    use crate::block::BLOCK_CACHE_MASK;
    use crate::bus::RAM_BASE;
    use crate::cpu64::{DecodedBlock64, DecodedOp64};
    use crate::jit::ExecSlab;
    use crate::mmu::AccessType;
    use crate::mmu64::{Mmu64, JIT64_TLB_MASK};
    use crate::pmp::Pmp;

    const RAX: u8 = 0;
    const RCX: u8 = 1;
    const RDX: u8 = 2;
    const RSI: u8 = 6;
    const RDI: u8 = 7;
    const R8: u8 = 8;
    const R9: u8 = 9;

    const CC_B: u8 = 0x02;
    const CC_AE: u8 = 0x03;
    const CC_E: u8 = 0x04;
    const CC_NE: u8 = 0x05;
    const CC_A: u8 = 0x07;
    const CC_S: u8 = 0x08;
    const CC_L: u8 = 0x0C;
    const CC_GE: u8 = 0x0D;

    /// Execution context passed into compiled RV64 native blocks (`extern "sysv64"`).
    #[repr(C)]
    pub struct Jit64Ctx {
        pub regs: *mut u64,                  // +0
        pub ram_base: *mut u8,               // +8
        pub code_bitmap: *const u64,         // +16
        pub dirty_bitmap: *mut u64,          // +24
        pub load_tlb: *const u8,             // +32
        pub store_tlb: *const u8,            // +40
        pub fetch_tlb: *const u8,            // +48
        pub entries: *const Compiled64Entry, // +56
        pub page_gen_ptr: *const u32,        // +64
        pub page_gen_base: *const u32,       // +72
        pub ram_limit: u64,                  // +80
        pub pc: u64,                         // +88
        pub page_va: u64,                    // +96
        pub page_pa: u64,                    // +104
        pub load_prefix: u64,                // +112
        pub store_prefix: u64,               // +120
        pub fetch_prefix: u64,               // +128
        pub tlb_host: *mut u8,               // +136
        pub tlb_refill: usize,               // +144
        pub executed: u32,                   // +152
        pub budget: u32,                     // +156
        pub expected_page_gen: u32,          // +160
        pub expected_epoch: u32,             // +164
        pub mmu_load_active: u8,             // +168
        pub mmu_store_active: u8,            // +169
        pub mmu_fetch_active: u8,            // +170
        pub strict_align: u8,                // +171
        pub dirty_tracking: u8,              // +172
        pub slow_store: u8,                  // +173
        pub pmp_bare_active: u8,             // +174
        pub isa_flags: u8,                   // +175
        pub canon_shift: u8,                 // +176
        pub enable_b: u8,                    // +177
        pub enable_zicond: u8,               // +178
        pub _pad: [u8; 5],                   // +179..184
        pub cov_bitmap: *mut u8,             // +184
        pub cov_prev_loc: *mut u32,          // +192
        pub cov_unique_edges: *mut usize,    // +200
        pub cov_total_edges: *mut u64,       // +208
    }

    const CTX_CODE_BITMAP: u16 = 16;
    const CTX_DIRTY_BITMAP: u16 = 24;
    const CTX_LOAD_TLB: u16 = 32;
    const CTX_STORE_TLB: u16 = 40;
    const CTX_FETCH_TLB: u16 = 48;
    const CTX_ENTRIES: u16 = 56;
    const CTX_PAGE_GEN_PTR: u16 = 64;
    const CTX_PAGE_GEN_BASE: u16 = 72;
    const CTX_RAM_LIMIT: u16 = 80;
    const CTX_PC: u16 = 88;
    const CTX_PAGE_VA: u16 = 96;
    const CTX_PAGE_PA: u16 = 104;
    const CTX_LOAD_PREFIX: u16 = 112;
    const CTX_STORE_PREFIX: u16 = 120;
    const CTX_FETCH_PREFIX: u16 = 128;
    const CTX_TLB_HOST: u16 = 136;
    const CTX_TLB_REFILL: u16 = 144;
    const CTX_EXECUTED: u16 = 152;
    const CTX_BUDGET: u16 = 156;
    const CTX_EXPECTED_PAGE_GEN: u16 = 160;
    const CTX_EXPECTED_EPOCH: u16 = 164;
    const CTX_MMU_LOAD: u16 = 168;
    const CTX_MMU_STORE: u16 = 169;
    const CTX_MMU_FETCH: u16 = 170;
    const CTX_STRICT_ALIGN: u16 = 171;
    const CTX_DIRTY_TRACKING: u16 = 172;
    const CTX_SLOW_STORE: u16 = 173;
    const CTX_PMP_BARE: u16 = 174;
    const CTX_ISA_FLAGS: u16 = 175;
    const CTX_CANON_SHIFT: u16 = 176;
    const CTX_ENABLE_B: u16 = 177;
    const CTX_ENABLE_ZICOND: u16 = 178;
    const CTX_COV_BITMAP: u16 = 184;
    const CTX_COV_PREV: u16 = 192;
    const CTX_COV_UNIQUE: u16 = 200;
    const CTX_COV_TOTAL: u16 = 208;

    pub type Jit64Fn = unsafe extern "sysv64" fn(*mut Jit64Ctx) -> u32;

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct Compiled64Entry {
        pub tag_pa: u64,           // +0
        pub page_gen: u32,         // +8
        pub epoch: u32,            // +12
        pub isa_flags: u8,         // +16
        pub blk_len: u8,           // +17
        pub hits: u8,              // +18
        pub _pad: u8,              // +19
        pub _pad2: u32,            // +20
        pub body_ptr: usize,       // +24
        pub func: Option<Jit64Fn>, // +32
    }

    const HOT_THRESHOLD: u8 = 24;
    const SLAB_CAP: usize = 8 * 1024 * 1024;
    const MAX_SLABS: usize = 4;

    impl Compiled64Entry {
        pub const fn empty() -> Self {
            Self {
                tag_pa: u64::MAX,
                page_gen: 0,
                epoch: 0,
                isa_flags: 0,
                blk_len: 0,
                hits: 0,
                _pad: 0,
                _pad2: 0,
                body_ptr: 0,
                func: None,
            }
        }
    }

    /// Runtime state passed into `jit_tlb_refill64` when an Sv39/Sv48 probe misses.
    #[repr(C)]
    pub struct JitHost64 {
        pub mmu: *mut Mmu64,
        pub ram_ptr: *mut u8,
        pub ram_len: usize,
        pub dirty_bitmap: *mut u64,
        pub dirty_tracking: u8,
        pub pmp: *const Pmp,
        pub priv_mode: u8,
        pub mstatus: u64,
        pub satp: u64,
    }

    /// In-JIT Sv39/Sv48 TLB refill helper (`sysv64`); returns `ppn_off` or `u64::MAX` on fault/MMIO.
    ///
    /// # Safety
    /// `host` must point to a valid, exclusively borrowed `JitHost64` referencing live `Mmu64`, `Pmp`,
    /// and guest RAM slices for the duration of the synchronous JIT call.
    pub unsafe extern "sysv64" fn jit_tlb_refill64(
        host: *mut JitHost64,
        va: u64,
        access_raw: u32,
    ) -> u64 {
        let h = &*host;
        let access = match access_raw {
            1 => AccessType::Store,
            2 => AccessType::Fetch,
            _ => AccessType::Load,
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
        let ad_pa = (*h.mmu).last_ad_write_pa;
        if ad_pa != 0 {
            (*h.mmu).last_ad_write_pa = 0;
            if h.dirty_tracking != 0 && !h.dirty_bitmap.is_null() {
                if let Some(off) = ad_pa.checked_sub(RAM_BASE as u64) {
                    if (off as usize) < h.ram_len {
                        let page = (off >> 12) as usize;
                        *h.dirty_bitmap.add(page >> 6) |= 1u64 << (page & 63);
                    }
                }
            }
        }
        match pa.checked_sub(RAM_BASE as u64) {
            Some(off) if ((off as usize) & !0xFFF) + 4096 <= h.ram_len => off & !0xFFF,
            _ => u64::MAX,
        }
    }

    /// Per-hart/bus W^X JIT cache for RV64 `DecodedBlock64` entries.
    pub struct Jit64Cache {
        pub entries: Vec<Compiled64Entry>,
        slabs: Vec<ExecSlab>,
        pub compiled_blocks: u64,
        pub jit_execs: u64,
        pub jit_bailouts: u64,
    }

    impl Jit64Cache {
        pub fn new(num_slots: usize) -> Self {
            Self {
                entries: vec![Compiled64Entry::empty(); num_slots],
                slabs: Vec::new(),
                compiled_blocks: 0,
                jit_execs: 0,
                jit_bailouts: 0,
            }
        }

        pub fn clear(&mut self) {
            self.entries.fill(Compiled64Entry::empty());
            self.slabs.clear();
        }

        #[inline(always)]
        pub fn get_or_compile(&mut self, slot: usize, blk: &DecodedBlock64) -> Option<Jit64Fn> {
            let e = &mut self.entries[slot];
            if e.tag_pa == blk.tag_pa
                && e.page_gen == blk.page_gen
                && e.epoch == blk.global_gen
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
                *e = Compiled64Entry {
                    tag_pa: blk.tag_pa,
                    page_gen: blk.page_gen,
                    epoch: blk.global_gen,
                    isa_flags: blk.isa_flags,
                    blk_len: blk.len,
                    hits: 1,
                    _pad: 0,
                    _pad2: 0,
                    body_ptr: 0,
                    func: None,
                };
                return None;
            }
            let (func, body_ptr) = match compile_block64(blk)
                .and_then(|(bytes, body_off)| self.alloc_fn(&bytes, body_off))
            {
                Some((f, bp)) => (Some(f), bp),
                None => (None, 0),
            };
            self.entries[slot] = Compiled64Entry {
                tag_pa: blk.tag_pa,
                page_gen: blk.page_gen,
                epoch: blk.global_gen,
                isa_flags: blk.isa_flags,
                blk_len: blk.len,
                hits: u8::MAX,
                _pad: 0,
                _pad2: 0,
                body_ptr,
                func,
            };
            if func.is_some() {
                self.compiled_blocks += 1;
            }
            func
        }

        fn alloc_fn(&mut self, bytes: &[u8], body_off: usize) -> Option<(Jit64Fn, usize)> {
            if let Some(last) = self.slabs.last_mut() {
                if let Some(dst) = last.append_raw(bytes) {
                    // SAFETY: `dst` lives inside RX W^X slab built for `Jit64Fn`.
                    let func = unsafe { std::mem::transmute::<*const u8, Jit64Fn>(dst) };
                    return Some((func, (dst as usize) + body_off));
                }
            }
            if self.slabs.len() >= MAX_SLABS {
                self.entries.fill(Compiled64Entry::empty());
                self.slabs.clear();
            }
            let mut slab = ExecSlab::new(SLAB_CAP.max(bytes.len() + 64))?;
            let dst = slab.append_raw(bytes)?;
            // SAFETY: `dst` lives inside RX W^X slab built for `Jit64Fn`.
            let func = unsafe { std::mem::transmute::<*const u8, Jit64Fn>(dst) };
            let body_ptr = (dst as usize) + body_off;
            self.slabs.push(slab);
            Some((func, body_ptr))
        }
    }

    struct CodeBuf64 {
        code: Vec<u8>,
        bail_sites: Vec<(usize, u32, u64)>,
    }

    impl CodeBuf64 {
        fn new() -> Self {
            Self {
                code: Vec::with_capacity(640),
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

        #[inline(always)]
        fn push_u64(&mut self, v: u64) {
            self.code.extend_from_slice(&v.to_le_bytes());
        }

        #[inline(always)]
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

        fn bail_jcc(&mut self, cc: u8, idx: u32, rel_pc: u64) {
            let p = self.jcc_rel32(cc);
            self.bail_sites.push((p, idx, rel_pc));
        }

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
            self.code.extend_from_slice(&[0x4C, 0x8B, 0x6B, 0x08]); // mov r13, [rbx+8] (x1/ra)
            self.code.extend_from_slice(&[0x4C, 0x8B, 0x73, 0x10]); // mov r14, [rbx+16] (x2/sp)
            self.code.extend_from_slice(&[0x4C, 0x8B, 0x7B, 0x50]); // mov r15, [rbx+80] (x10/a0)
        }

        fn emit_epilogue(&mut self) {
            self.code.extend_from_slice(&[0x4C, 0x89, 0x6B, 0x08]); // mov [rbx+8], r13
            self.code.extend_from_slice(&[0x4C, 0x89, 0x73, 0x10]); // mov [rbx+16], r14
            self.code.extend_from_slice(&[0x4C, 0x89, 0x7B, 0x50]); // mov [rbx+80], r15
            self.code.extend_from_slice(&[0x41, 0x5F]);
            self.code.extend_from_slice(&[0x41, 0x5E]);
            self.code.extend_from_slice(&[0x41, 0x5D]);
            self.code.extend_from_slice(&[0x41, 0x5C]);
            self.push(0x5D);
            self.push(0x5B);
            self.push(0xC3);
        }

        fn emit_rbx_disp(&mut self, reg: u8, off: u32) {
            if off < 128 {
                self.push(0x43 | ((reg & 7) << 3));
                self.push(off as u8);
            } else {
                self.push(0x83 | ((reg & 7) << 3));
                self.push_u32(off);
            }
        }

        fn load_reg64(&mut self, dst: u8, gr: u8) {
            match gr {
                0 => {
                    self.push(0x31);
                    self.push(0xC0 | (dst << 3) | dst);
                }
                1 => self.code.extend_from_slice(&[0x4C, 0x89, 0xE8 | dst]),
                2 => self.code.extend_from_slice(&[0x4C, 0x89, 0xF0 | dst]),
                10 => self.code.extend_from_slice(&[0x4C, 0x89, 0xF8 | dst]),
                _ => {
                    self.push(0x48);
                    self.push(0x8B);
                    self.emit_rbx_disp(dst, (gr as u32) * 8);
                }
            }
        }

        fn store_reg64(&mut self, gr: u8, src: u8) {
            match gr {
                0 => {}
                1 => self
                    .code
                    .extend_from_slice(&[0x49, 0x89, 0xC5 | (src << 3)]),
                2 => self
                    .code
                    .extend_from_slice(&[0x49, 0x89, 0xC6 | (src << 3)]),
                10 => self
                    .code
                    .extend_from_slice(&[0x49, 0x89, 0xC7 | (src << 3)]),
                _ => {
                    self.push(0x48);
                    self.push(0x89);
                    self.emit_rbx_disp(src, (gr as u32) * 8);
                }
            }
        }

        fn mov_reg64_imm64(&mut self, dst: u8, imm: u64) {
            if imm == 0 {
                self.push(0x31);
                self.push(0xC0 | (dst << 3) | dst);
            } else if imm <= u32::MAX as u64 {
                self.push(0xB8 + dst);
                self.push_u32(imm as u32);
            } else {
                self.push(0x48);
                self.push(0xB8 + dst);
                self.push_u64(imm);
            }
        }

        fn emit_ctx_modrm(&mut self, reg: u8, off: u16) {
            let r = reg & 7;
            if off <= 127 {
                self.push(0x45 | (r << 3));
                self.push(off as u8);
            } else {
                self.push(0x85 | (r << 3));
                self.push_i32(off as i32);
            }
        }

        fn mov_reg32_ctx(&mut self, dst: u8, off: u16) {
            if dst >= 8 {
                self.push(0x44);
            }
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
            if src >= 8 {
                self.push(0x44);
            }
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

        fn add_ctx_u64(&mut self, off: u16, v: u64) {
            if v == 0 {
                return;
            }
            if v <= 127 {
                self.push(0x48);
                self.push(0x83);
                self.emit_ctx_modrm(0, off);
                self.push(v as u8);
            } else if (v as i64) >= i32::MIN as i64 && (v as i64) <= i32::MAX as i64 {
                self.push(0x48);
                self.push(0x81);
                self.emit_ctx_modrm(0, off);
                self.push_i32(v as i32);
            } else {
                self.mov_reg64_imm64(RAX, v);
                self.push(0x48);
                self.push(0x01);
                self.emit_ctx_modrm(RAX, off);
            }
        }

        fn add_reg64_imm64(&mut self, dst: u8, imm: u64) {
            if imm == 0 {
                return;
            }
            if (imm as i64) >= -128 && (imm as i64) <= 127 {
                self.push(0x48);
                self.push(0x83);
                self.push(0xC0 + dst);
                self.push(imm as i8 as u8);
            } else if (imm as i64) >= i32::MIN as i64 && (imm as i64) <= i32::MAX as i64 {
                self.push(0x48);
                if dst == RAX {
                    self.push(0x05);
                } else {
                    self.push(0x81);
                    self.push(0xC0 + dst);
                }
                self.push_i32(imm as i32);
            } else {
                let tmp = if dst == RAX { RDX } else { RAX };
                self.mov_reg64_imm64(tmp, imm);
                self.push(0x48);
                self.push(0x01);
                self.push(0xC0 | (tmp << 3) | dst);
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

        fn add_reg32_ctx(&mut self, reg: u8, off: u16) {
            self.push(0x03);
            self.emit_ctx_modrm(reg, off);
        }

        // Emits inline `CoverageMap::record_edge` if `CTX_COV_BITMAP != null`.
        // Expects `to_pc` in `RDI`; reads `from_pc` from `[rbp+CTX_PC] + from_rel_pc`.
        // Preserves `RDI`; clobbers `RAX, RCX, RDX, R8, R9`.
        fn emit_cov_edge(&mut self, from_rel_pc: u64) {
            self.mov_reg64_ctx(R8, CTX_COV_BITMAP);
            self.code.extend_from_slice(&[0x4D, 0x85, 0xC0]); // test r8, r8
            let skip_cov = self.jcc_rel32(CC_E);

            self.mov_reg64_ctx(RCX, CTX_PC);
            self.add_reg64_imm64(RCX, from_rel_pc);
            // ecx = ((from_pc >> 32) ^ from_pc) as u32
            self.code.extend_from_slice(&[
                0x48, 0x89, 0xCA, // mov rdx, rcx
                0x48, 0xC1, 0xEA, 32, // shr rdx, 32
                0x31, 0xD1, // xor ecx, edx
            ]);
            // eax = ((to_pc >> 32) ^ to_pc) as u32
            self.code.extend_from_slice(&[
                0x48, 0x89, 0xF8, // mov rax, rdi
                0x48, 0x89, 0xC2, // mov rdx, rax
                0x48, 0xC1, 0xEA, 32, // shr rdx, 32
                0x31, 0xD0, // xor eax, edx
            ]);
            self.code.extend_from_slice(&[0xD1, 0xE8]); // shr eax, 1
            self.code.extend_from_slice(&[0xC1, 0xE9, 0x02]); // shr ecx, 2
            self.code.extend_from_slice(&[0x31, 0xC8]); // xor eax, ecx

            self.mov_reg64_ctx(R9, CTX_COV_PREV);
            self.code.extend_from_slice(&[0x41, 0x8B, 0x09]); // mov ecx, [r9]
            self.code.extend_from_slice(&[0x89, 0xC2, 0xD1, 0xEA]); // mov edx, eax; shr edx, 1
            self.code.extend_from_slice(&[0x81, 0xE2]);
            self.push_u32(0xFFFF);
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

        // Portable SWAR 64-bit popcount of `rax` into `rax` (clobbers `rcx, rdx`).
        fn emit_swar_cpop64(&mut self) {
            self.code
                .extend_from_slice(&[0x48, 0x89, 0xC1, 0x48, 0xD1, 0xE9]); // mov rcx, rax; shr rcx, 1
            self.mov_reg64_imm64(RDX, 0x5555_5555_5555_5555);
            self.code
                .extend_from_slice(&[0x48, 0x21, 0xD1, 0x48, 0x29, 0xC8]); // and rcx, rdx; sub rax, rcx
            self.mov_reg64_imm64(RCX, 0x3333_3333_3333_3333);
            self.code.extend_from_slice(&[
                0x48, 0x89, 0xC2, 0x48, 0xC1, 0xEA, 2, 0x48, 0x21,
                0xCA, // rdx = (rax>>2)&33..
                0x48, 0x21, 0xC8, 0x48, 0x01, 0xD0, // rax = (rax&33..)+rdx
            ]);
            self.code
                .extend_from_slice(&[0x48, 0x89, 0xC2, 0x48, 0xC1, 0xEA, 4, 0x48, 0x01, 0xD0]); // rdx=rax>>4; rax+=rdx
            self.mov_reg64_imm64(RCX, 0x0F0F_0F0F_0F0F_0F0F);
            self.code.extend_from_slice(&[0x48, 0x21, 0xC8]);
            self.mov_reg64_imm64(RCX, 0x0101_0101_0101_0101);
            self.code
                .extend_from_slice(&[0x48, 0x0F, 0xAF, 0xC1, 0x48, 0xC1, 0xE8, 56]);
            // imul rax, rcx; shr rax, 56
        }

        // Portable SWAR 32-bit popcount of `eax` into `eax` (clobbers `rcx, rdx`).
        fn emit_swar_cpop32(&mut self) {
            self.code.extend_from_slice(&[0x89, 0xC1, 0xD1, 0xE9]); // mov ecx, eax; shr ecx, 1
            self.push(0xBA);
            self.push_u32(0x5555_5555);
            self.code.extend_from_slice(&[0x21, 0xD1, 0x29, 0xC8]);
            self.push(0xB9);
            self.push_u32(0x3333_3333);
            self.code.extend_from_slice(&[
                0x89, 0xC2, 0xC1, 0xEA, 2, 0x21, 0xCA, 0x21, 0xC8, 0x01, 0xD0,
            ]);
            self.code
                .extend_from_slice(&[0x89, 0xC2, 0xC1, 0xEA, 4, 0x01, 0xD0]);
            self.push(0x25);
            self.push_u32(0x0F0F_0F0F);
            self.push(0x69);
            self.push(0xC0);
            self.push_u32(0x0101_0101);
            self.code.extend_from_slice(&[0xC1, 0xE8, 24]);
        }

        /// Translates guest VA in `RCX` to RAM byte offset in `RDX` (`0..ram_limit`).
        fn emit_translate_mem(&mut self, size: u32, is_store: bool, idx: u32, rel_pc: u64) {
            if size > 1 {
                self.cmp_ctx_u8_zero(CTX_STRICT_ALIGN);
                let ok_align = self.jcc_rel32(CC_E);
                self.code.extend_from_slice(&[0xF6, 0xC1, (size - 1) as u8]);
                self.bail_jcc(CC_NE, idx, rel_pc);
                let ok_pos = self.pos();
                self.patch_rel32(ok_align, ok_pos);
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

            // Sv39 / Sv48 TLB Fast Path
            if size > 1 && !is_store {
                self.code.extend_from_slice(&[0x89, 0xC8, 0x25]);
                self.push_u32(0xFFF);
                self.push(0x3D);
                self.push_u32(4096 - size);
                self.bail_jcc(CC_A, idx, rel_pc);
            }
            // Save VA (`RCX`) in `R8`, check canonical sign extension via `shl/sar cl`.
            self.code.extend_from_slice(&[0x49, 0x89, 0xC8]); // mov r8, rcx
            self.code.extend_from_slice(&[0x8A]); // mov cl, byte [rbp+CTX_CANON_SHIFT]
            self.emit_ctx_modrm(RCX, CTX_CANON_SHIFT);
            self.code.extend_from_slice(&[0x4C, 0x89, 0xC0]); // mov rax, r8
            self.code.extend_from_slice(&[0x48, 0xD3, 0xE0]); // shl rax, cl
            self.code.extend_from_slice(&[0x48, 0xD3, 0xF8]); // sar rax, cl
            self.code.extend_from_slice(&[0x4C, 0x39, 0xC0]); // cmp rax, r8
            self.code.extend_from_slice(&[0x4C, 0x89, 0xC1]); // mov rcx, r8 (restore VA)
            self.bail_jcc(CC_NE, idx, rel_pc);

            // vpn = (rcx >> 12) & 0xF_FFFF_FFFF -> rsi; slot_off = (vpn & 0x3FF) << 4 -> rax
            self.code
                .extend_from_slice(&[0x48, 0x89, 0xC8, 0x48, 0xC1, 0xE8, 0x0C]); // mov rax, rcx; shr rax, 12
            self.mov_reg64_imm64(RSI, 0xF_FFFF_FFFF);
            self.code.extend_from_slice(&[0x48, 0x21, 0xC6]); // and rsi, rax (masked 36-bit vpn)
            self.push(0x25);
            self.push_u32(JIT64_TLB_MASK as u32);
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
            self.code.extend_from_slice(&[0x49, 0x09, 0xF1]); // or r9, rsi
            self.code.extend_from_slice(&[0x4D, 0x3B, 0x0C, 0x00]); // cmp r9, [r8+rax]
            let tlb_hit = self.jcc_rel32(CC_E);

            // Cold TLB refill trampoline
            self.mov_reg64_ctx(R8, CTX_TLB_REFILL);
            self.code.extend_from_slice(&[0x4D, 0x85, 0xC0]);
            self.bail_jcc(CC_E, idx, rel_pc);
            self.push(0x51); // push rcx
            self.mov_reg64_ctx(RDI, CTX_TLB_HOST);
            self.code.extend_from_slice(&[0x48, 0x89, 0xCE]); // mov rsi, rcx
            self.push(0xBA);
            self.push_u32(if is_store { 1 } else { 0 });
            self.code.extend_from_slice(&[0x41, 0xFF, 0xD0]); // call r8
            self.push(0x59); // pop rcx
            self.code.extend_from_slice(&[0x48, 0x85, 0xC0]); // test rax, rax
            self.bail_jcc(CC_S, idx, rel_pc);
            self.code.extend_from_slice(&[0x48, 0x89, 0xC2]); // mov rdx, rax
            let have_ppn = self.jmp_rel32();

            let hit_pos = self.pos();
            self.patch_rel32(tlb_hit, hit_pos);
            self.code.extend_from_slice(&[0x49, 0x8B, 0x54, 0x00, 0x08]); // mov rdx, [r8+rax+8]
            let ppn_pos = self.pos();
            self.patch_rel32(have_ppn, ppn_pos);
            self.code.extend_from_slice(&[0x89, 0xCE, 0x81, 0xE6]);
            self.push_u32(0xFFF);
            self.code.extend_from_slice(&[0x48, 0x01, 0xF2]); // add rdx, rsi
            let done_xlate = self.jmp_rel32();

            // Bare Mode Path
            let bare_pos = self.pos();
            self.patch_rel32(bare_jump, bare_pos);
            self.cmp_ctx_u8_zero(CTX_PMP_BARE);
            self.bail_jcc(CC_NE, idx, rel_pc);
            self.mov_reg64_imm64(RAX, RAM_BASE as u64);
            self.code
                .extend_from_slice(&[0x48, 0x89, 0xCA, 0x48, 0x29, 0xC2]); // mov rdx, rcx; sub rdx, rax
            self.mov_reg64_ctx(RAX, CTX_RAM_LIMIT);
            self.code.extend_from_slice(&[0x48, 0x83, 0xE8, size as u8]); // sub rax, size
            self.bail_jcc(CC_B, idx, rel_pc);
            self.code.extend_from_slice(&[0x48, 0x39, 0xC2]); // cmp rdx, rax
            self.bail_jcc(CC_A, idx, rel_pc);

            let done_pos = self.pos();
            self.patch_rel32(done_xlate, done_pos);
        }

        fn emit_store_guards_and_dirty(&mut self, idx: u32, rel_pc: u64) {
            // Skip SMC bitmap check cleanly if offset exceeds 32-bit guest RAM index or check bit.
            // Self-modifying code check on [r9 + (rdx >> 15)*8] bit ((rdx >> 12) & 63)
            self.code
                .extend_from_slice(&[0x48, 0x89, 0xD0, 0x48, 0xC1, 0xE8, 0x0C]); // mov rax, rdx; shr rax, 12
            self.mov_reg64_ctx(R9, CTX_CODE_BITMAP);
            // bt qword ptr [r9], rax
            self.code.extend_from_slice(&[0x49, 0x0F, 0xA3, 0x01]);
            self.bail_jcc(CC_B, idx, rel_pc);
        }

        fn emit_mark_dirty(&mut self) {
            self.cmp_ctx_u8_zero(CTX_DIRTY_TRACKING);
            let skip = self.jcc_rel32(CC_E);
            self.code
                .extend_from_slice(&[0x48, 0x89, 0xD0, 0x48, 0xC1, 0xE8, 0x0C]);
            self.mov_reg64_ctx(R9, CTX_DIRTY_BITMAP);
            self.code.extend_from_slice(&[0x49, 0x0F, 0xAB, 0x01]); // bts [r9], rax
            let done = self.pos();
            self.patch_rel32(skip, done);
        }
    }

    /// Compiles an RV64 `DecodedBlock64` into position-independent `x86_64` code,
    /// returning `(bytes, body_offset)` or `None` for unsupported FP/Zbb/Zicond/system blocks.
    pub fn compile_block64(blk: &DecodedBlock64) -> Option<(Vec<u8>, usize)> {
        let len = blk.len as usize;
        if len == 0 {
            return None;
        }

        // Pre-validate block instructions so unimplemented extensions cleanly stay in interpreter.
        for ci in &blk.insts[..len] {
            match ci.op {
                DecodedOp64::Lui { .. }
                | DecodedOp64::Auipc { .. }
                | DecodedOp64::Jal { .. }
                | DecodedOp64::Jalr { .. }
                | DecodedOp64::Branch { .. }
                | DecodedOp64::Fence => {}
                DecodedOp64::Load { f3, .. } if f3 <= 6 => {}
                DecodedOp64::Store { f3, .. } if f3 <= 3 => {}
                DecodedOp64::OpImm { f3, f6, f12, .. } => match f3 {
                    0 | 2 | 3 | 4 | 6 | 7 => {}
                    1 if f6 == 0x00
                        || matches!(f12, 0x600 | 0x601 | 0x602 | 0x604 | 0x605)
                        || matches!(f6 & !0x1, 0x0A | 0x12 | 0x1A) => {}
                    5 if matches!(f6, 0x00 | 0x10 | 0x18)
                        || (f6 & !0x1) == 0x12
                        || matches!(f12, 0x287 | 0x6B8) => {}
                    _ => return None,
                },
                DecodedOp64::OpImm32 { f3, f6, f12, .. } => match f3 {
                    0 => {}
                    1 if matches!(f6, 0x00 | 0x02) || matches!(f12, 0x600..=0x602) => {}
                    5 if matches!(f6, 0x00 | 0x10 | 0x18) => {}
                    _ => return None,
                },
                DecodedOp64::Op { f3, f7, .. } => {
                    let ok = matches!(
                        (f7, f3),
                        (0x00 | 0x01, _)
                            | (0x20, 0 | 4 | 5 | 6 | 7)
                            | (0x10, 2 | 4 | 6)
                            | (0x05, 4..=7)
                            | (0x30, 1 | 5)
                            | (0x24, 1 | 5)
                            | (0x34, 1)
                            | (0x14, 1)
                            | (0x07, 5 | 7)
                    );
                    if !ok {
                        return None;
                    }
                }
                DecodedOp64::Op32 { f3, f7, rs2, .. } => {
                    let ok = matches!(
                        (f7, f3),
                        (0x00, 0 | 1 | 5)
                            | (0x20, 0 | 5)
                            | (0x01, 0 | 4 | 5 | 6 | 7)
                            | (0x04, 0)
                            | (0x10, 2 | 4 | 6)
                            | (0x30, 1 | 5)
                    ) || (f7 == 0x04 && f3 == 4 && rs2 == 0);
                    if !ok {
                        return None;
                    }
                }
                _ => return None,
            }
        }

        let align_err_mask: u8 = if (blk.isa_flags & 1) != 0 { 0x1 } else { 0x3 };
        let mut cb = CodeBuf64::new();
        cb.emit_prologue();

        let loop_top = cb.pos();
        let mut rel_pc = 0u64;
        let mut ended_with_terminator = false;

        for (idx, ci) in blk.insts[..len].iter().enumerate() {
            let inst_len = ci.len as u64;
            let idx_u32 = idx as u32;

            match ci.op {
                DecodedOp64::Lui { rd, imm } => {
                    if rd != 0 {
                        cb.mov_reg64_imm64(RAX, imm);
                        cb.store_reg64(rd, RAX);
                    }
                }
                DecodedOp64::Auipc { rd, imm } => {
                    if rd != 0 {
                        cb.mov_reg64_ctx(RAX, CTX_PC);
                        cb.add_reg64_imm64(RAX, rel_pc.wrapping_add(imm));
                        cb.store_reg64(rd, RAX);
                    }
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
                    let is_b = (f3 == 1 && f6 != 0x00) || (f3 == 5 && f6 != 0x00 && f6 != 0x10);
                    if is_b {
                        cb.cmp_ctx_u8_zero(CTX_ENABLE_B);
                        cb.bail_jcc(CC_E, idx_u32, rel_pc);
                    }
                    if rd != 0 {
                        cb.load_reg64(RAX, rs1);
                        match f3 {
                            0 => cb.add_reg64_imm64(RAX, imm),
                            2 => {
                                cb.mov_reg64_imm64(RCX, imm);
                                cb.code.extend_from_slice(&[0x48, 0x39, 0xC8]); // cmp rax, rcx
                                cb.code
                                    .extend_from_slice(&[0x0F, 0x9C, 0xC0, 0x0F, 0xB6, 0xC0]);
                            }
                            3 => {
                                cb.mov_reg64_imm64(RCX, imm);
                                cb.code.extend_from_slice(&[0x48, 0x39, 0xC8]);
                                cb.code
                                    .extend_from_slice(&[0x0F, 0x92, 0xC0, 0x0F, 0xB6, 0xC0]);
                            }
                            4 => {
                                cb.mov_reg64_imm64(RCX, imm);
                                cb.code.extend_from_slice(&[0x48, 0x31, 0xC8]);
                            }
                            6 => {
                                cb.mov_reg64_imm64(RCX, imm);
                                cb.code.extend_from_slice(&[0x48, 0x09, 0xC8]);
                            }
                            7 => {
                                cb.mov_reg64_imm64(RCX, imm);
                                cb.code.extend_from_slice(&[0x48, 0x21, 0xC8]);
                            }
                            1 if f6 == 0x00 => {
                                let s = (shamt & 63) as u8;
                                if s != 0 {
                                    cb.code.extend_from_slice(&[0x48, 0xC1, 0xE0, s]);
                                }
                            }
                            1 if f12 == 0x600 => {
                                cb.code.extend_from_slice(&[0x48, 0x85, 0xC0]);
                                let nz = cb.jcc_rel32(CC_NE);
                                cb.code.extend_from_slice(&[0xB8, 64, 0, 0, 0]);
                                let done = cb.jmp_rel32();
                                let nzp = cb.pos();
                                cb.patch_rel32(nz, nzp);
                                cb.code
                                    .extend_from_slice(&[0x48, 0x0F, 0xBD, 0xC0, 0x83, 0xF0, 63]);
                                let dp = cb.pos();
                                cb.patch_rel32(done, dp);
                            }
                            1 if f12 == 0x601 => {
                                cb.code.extend_from_slice(&[0x48, 0x85, 0xC0]);
                                let nz = cb.jcc_rel32(CC_NE);
                                cb.code.extend_from_slice(&[0xB8, 64, 0, 0, 0]);
                                let done = cb.jmp_rel32();
                                let nzp = cb.pos();
                                cb.patch_rel32(nz, nzp);
                                cb.code.extend_from_slice(&[0x48, 0x0F, 0xBC, 0xC0]);
                                let dp = cb.pos();
                                cb.patch_rel32(done, dp);
                            }
                            1 if f12 == 0x602 => cb.emit_swar_cpop64(),
                            1 if f12 == 0x604 => {
                                cb.code.extend_from_slice(&[0x48, 0x0F, 0xBE, 0xC0]);
                            }
                            1 if f12 == 0x605 => {
                                cb.code.extend_from_slice(&[0x48, 0x0F, 0xBF, 0xC0]);
                            }
                            1 if (f6 & !0x1) == 0x0A => {
                                cb.code.extend_from_slice(&[
                                    0x48,
                                    0x0F,
                                    0xBA,
                                    0xE8,
                                    (shamt & 63) as u8,
                                ]);
                            }
                            1 if (f6 & !0x1) == 0x12 => {
                                cb.code.extend_from_slice(&[
                                    0x48,
                                    0x0F,
                                    0xBA,
                                    0xF0,
                                    (shamt & 63) as u8,
                                ]);
                            }
                            1 if (f6 & !0x1) == 0x1A => {
                                cb.code.extend_from_slice(&[
                                    0x48,
                                    0x0F,
                                    0xBA,
                                    0xF8,
                                    (shamt & 63) as u8,
                                ]);
                            }
                            5 if f6 == 0x00 || f6 == 0x10 => {
                                let s = (shamt & 63) as u8;
                                if s != 0 {
                                    let ext = if f6 == 0x10 { 0xF8 } else { 0xE8 };
                                    cb.code.extend_from_slice(&[0x48, 0xC1, ext, s]);
                                }
                            }
                            5 if f6 == 0x18 => {
                                let s = (shamt & 63) as u8;
                                if s != 0 {
                                    cb.code.extend_from_slice(&[0x48, 0xC1, 0xC8, s]);
                                }
                            }
                            5 if (f6 & !0x1) == 0x12 => {
                                cb.code.extend_from_slice(&[
                                    0x48,
                                    0x0F,
                                    0xBA,
                                    0xE0,
                                    (shamt & 63) as u8,
                                    0x0F,
                                    0x92,
                                    0xC0,
                                    0x0F,
                                    0xB6,
                                    0xC0,
                                ]);
                            }
                            5 if f12 == 0x287 => {
                                // orc.b64 SWAR
                                cb.mov_reg64_imm64(RCX, 0x7F7F_7F7F_7F7F_7F7F);
                                cb.code.extend_from_slice(&[
                                    0x48, 0x89, 0xC2, // mov rdx, rax
                                    0x48, 0x21, 0xCA, // and rdx, rcx
                                    0x48, 0x01, 0xCA, // add rdx, rcx
                                    0x48, 0x09, 0xD0, // or rax, rdx
                                ]);
                                cb.mov_reg64_imm64(RCX, 0x8080_8080_8080_8080);
                                cb.code.extend_from_slice(&[
                                    0x48, 0x21, 0xC8, // and rax, rcx
                                    0x48, 0xC1, 0xE8, 7, // shr rax, 7
                                    0x48, 0x69, 0xC0, 0xFF, 0x00, 0x00,
                                    0x00, // imul rax, rax, 255
                                ]);
                            }
                            5 if f12 == 0x6B8 => {
                                cb.code.extend_from_slice(&[0x48, 0x0F, 0xC8]);
                            }
                            _ => unreachable!(),
                        }
                        cb.store_reg64(rd, RAX);
                    }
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
                    let is_b = (f3 == 1 && f6 != 0x00) || (f3 == 5 && f6 != 0x00 && f6 != 0x10);
                    if is_b {
                        cb.cmp_ctx_u8_zero(CTX_ENABLE_B);
                        cb.bail_jcc(CC_E, idx_u32, rel_pc);
                    }
                    if rd != 0 {
                        cb.load_reg64(RAX, rs1);
                        let mut skip_sext = false;
                        match f3 {
                            0 => {
                                if imm != 0 {
                                    cb.push(0x05);
                                    cb.push_i32(imm);
                                }
                            }
                            1 if f6 == 0x00 => {
                                let s = (shamt & 31) as u8;
                                if s != 0 {
                                    cb.code.extend_from_slice(&[0xC1, 0xE0, s]);
                                }
                            }
                            1 if f6 == 0x02 => {
                                // slli.uw: zero-extend low 32 then shift left by f12 & 0x3F
                                cb.code.extend_from_slice(&[0x89, 0xC0]);
                                let s = (f12 & 0x3F) as u8;
                                if s != 0 {
                                    cb.code.extend_from_slice(&[0x48, 0xC1, 0xE0, s]);
                                }
                                skip_sext = true;
                            }
                            1 if f12 == 0x600 => {
                                cb.code.extend_from_slice(&[0x85, 0xC0]);
                                let nz = cb.jcc_rel32(CC_NE);
                                cb.code.extend_from_slice(&[0xB8, 32, 0, 0, 0]);
                                let done = cb.jmp_rel32();
                                let nzp = cb.pos();
                                cb.patch_rel32(nz, nzp);
                                cb.code
                                    .extend_from_slice(&[0x0F, 0xBD, 0xC0, 0x83, 0xF0, 31]);
                                let dp = cb.pos();
                                cb.patch_rel32(done, dp);
                                skip_sext = true;
                            }
                            1 if f12 == 0x601 => {
                                cb.code.extend_from_slice(&[0x85, 0xC0]);
                                let nz = cb.jcc_rel32(CC_NE);
                                cb.code.extend_from_slice(&[0xB8, 32, 0, 0, 0]);
                                let done = cb.jmp_rel32();
                                let nzp = cb.pos();
                                cb.patch_rel32(nz, nzp);
                                cb.code.extend_from_slice(&[0x0F, 0xBC, 0xC0]);
                                let dp = cb.pos();
                                cb.patch_rel32(done, dp);
                                skip_sext = true;
                            }
                            1 if f12 == 0x602 => {
                                cb.emit_swar_cpop32();
                                skip_sext = true;
                            }
                            5 if f6 == 0x00 || f6 == 0x10 => {
                                let s = (shamt & 31) as u8;
                                if s != 0 {
                                    let ext = if f6 == 0x10 { 0xF8 } else { 0xE8 };
                                    cb.code.extend_from_slice(&[0xC1, ext, s]);
                                }
                            }
                            5 if f6 == 0x18 => {
                                let s = (shamt & 31) as u8;
                                if s != 0 {
                                    cb.code.extend_from_slice(&[0xC1, 0xC8, s]);
                                }
                            }
                            _ => unreachable!(),
                        }
                        if !skip_sext {
                            cb.code.extend_from_slice(&[0x48, 0x63, 0xC0]); // movsxd rax, eax
                        }
                        cb.store_reg64(rd, RAX);
                    }
                }
                DecodedOp64::Op {
                    f3,
                    f7,
                    rd,
                    rs1,
                    rs2,
                } => {
                    if f7 == 0x07 {
                        cb.cmp_ctx_u8_zero(CTX_ENABLE_ZICOND);
                        cb.bail_jcc(CC_E, idx_u32, rel_pc);
                    } else if !matches!(f7, 0x00 | 0x01) && !(f7 == 0x20 && (f3 == 0 || f3 == 5)) {
                        cb.cmp_ctx_u8_zero(CTX_ENABLE_B);
                        cb.bail_jcc(CC_E, idx_u32, rel_pc);
                    }
                    if rd != 0 {
                        cb.load_reg64(RAX, rs1);
                        cb.load_reg64(RCX, rs2);
                        match (f7, f3) {
                            (0x00, 0) => cb.code.extend_from_slice(&[0x48, 0x01, 0xC8]),
                            (0x20, 0) => cb.code.extend_from_slice(&[0x48, 0x29, 0xC8]),
                            (0x00, 1) => cb.code.extend_from_slice(&[0x48, 0xD3, 0xE0]),
                            (0x00, 2) => cb.code.extend_from_slice(&[
                                0x48, 0x39, 0xC8, 0x0F, 0x9C, 0xC0, 0x0F, 0xB6, 0xC0,
                            ]),
                            (0x00, 3) => cb.code.extend_from_slice(&[
                                0x48, 0x39, 0xC8, 0x0F, 0x92, 0xC0, 0x0F, 0xB6, 0xC0,
                            ]),
                            (0x00, 4) => cb.code.extend_from_slice(&[0x48, 0x31, 0xC8]),
                            (0x00, 5) => cb.code.extend_from_slice(&[0x48, 0xD3, 0xE8]),
                            (0x20, 5) => cb.code.extend_from_slice(&[0x48, 0xD3, 0xF8]),
                            (0x00, 6) => cb.code.extend_from_slice(&[0x48, 0x09, 0xC8]),
                            (0x00, 7) => cb.code.extend_from_slice(&[0x48, 0x21, 0xC8]),
                            (0x01, 0) => cb.code.extend_from_slice(&[0x48, 0x0F, 0xAF, 0xC1]), // imul rax, rcx
                            (0x01, 1) => {
                                cb.code
                                    .extend_from_slice(&[0x48, 0xF7, 0xE9, 0x48, 0x89, 0xD0]);
                                // imul rcx; mov rax, rdx
                            }
                            (0x01, 2) => {
                                // mulhsu: (a as i64 as i128 * b as u64 as i128) >> 64
                                // unsigned mul puts high in rdx; if a < 0, rdx -= b
                                cb.code.extend_from_slice(&[
                                    0x48, 0x89, 0xC6, // mov rsi, rax (save a)
                                    0x48, 0xF7, 0xE1, // mul rcx -> rdx:rax unsigned
                                    0x48, 0xC1, 0xFE,
                                    63, // sar rsi, 63 (mask = -1 if a < 0 else 0)
                                    0x48, 0x21, 0xCE, // and rsi, rcx (b if a < 0 else 0)
                                    0x48, 0x29, 0xF2, // sub rdx, rsi
                                    0x48, 0x89, 0xD0, // mov rax, rdx
                                ]);
                            }
                            (0x01, 3) => {
                                cb.code
                                    .extend_from_slice(&[0x48, 0xF7, 0xE1, 0x48, 0x89, 0xD0]);
                                // mul rcx; mov rax, rdx
                            }
                            (0x01, 4 | 6) => {
                                // Signed 64-bit div/rem handling /0 and INT64_MIN/-1 cleanly.
                                let is_rem = f3 == 6;
                                cb.code.extend_from_slice(&[0x48, 0x85, 0xC9]); // test rcx, rcx
                                let dz = cb.jcc_rel32(CC_E);
                                cb.mov_reg64_imm64(RDX, i64::MIN as u64);
                                cb.code.extend_from_slice(&[0x48, 0x39, 0xD0]); // cmp rax, rdx
                                let not_min = cb.jcc_rel32(CC_NE);
                                cb.code.extend_from_slice(&[0x48, 0x83, 0xF9, 0xFF]); // cmp rcx, -1
                                let not_ov = cb.jcc_rel32(CC_NE);
                                if is_rem {
                                    cb.code.extend_from_slice(&[0x31, 0xC0]);
                                } else {
                                    cb.code.extend_from_slice(&[0x48, 0x89, 0xD0]);
                                    // INT64_MIN
                                }
                                let ov_done = cb.jmp_rel32();

                                let nmin_p = cb.pos();
                                cb.patch_rel32(not_min, nmin_p);
                                cb.patch_rel32(not_ov, nmin_p);
                                cb.code.extend_from_slice(&[0x48, 0x99, 0x48, 0xF7, 0xF9]); // cqo; idiv rcx
                                if is_rem {
                                    cb.code.extend_from_slice(&[0x48, 0x89, 0xD0]);
                                }
                                let norm_done = cb.jmp_rel32();

                                let dz_p = cb.pos();
                                cb.patch_rel32(dz, dz_p);
                                if !is_rem {
                                    cb.code.extend_from_slice(&[
                                        0x48, 0xC7, 0xC0, 0xFF, 0xFF, 0xFF, 0xFF,
                                    ]);
                                }
                                let end_p = cb.pos();
                                cb.patch_rel32(ov_done, end_p);
                                cb.patch_rel32(norm_done, end_p);
                            }
                            (0x01, 5 | 7) => {
                                let is_rem = f3 == 7;
                                cb.code.extend_from_slice(&[0x48, 0x85, 0xC9]);
                                let dz = cb.jcc_rel32(CC_E);
                                cb.code.extend_from_slice(&[0x31, 0xD2, 0x48, 0xF7, 0xF1]); // xor edx,edx; div rcx
                                if is_rem {
                                    cb.code.extend_from_slice(&[0x48, 0x89, 0xD0]);
                                }
                                let ok_d = cb.jmp_rel32();
                                let dz_p = cb.pos();
                                cb.patch_rel32(dz, dz_p);
                                if !is_rem {
                                    cb.code.extend_from_slice(&[
                                        0x48, 0xC7, 0xC0, 0xFF, 0xFF, 0xFF, 0xFF,
                                    ]);
                                }
                                let end_p = cb.pos();
                                cb.patch_rel32(ok_d, end_p);
                            }
                            (0x10, 2) => cb.code.extend_from_slice(&[0x48, 0x8D, 0x04, 0x41]), // sh1add
                            (0x10, 4) => cb.code.extend_from_slice(&[0x48, 0x8D, 0x04, 0x81]), // sh2add
                            (0x10, 6) => cb.code.extend_from_slice(&[0x48, 0x8D, 0x04, 0xC1]), // sh3add
                            (0x20, 7) => {
                                cb.code
                                    .extend_from_slice(&[0x48, 0xF7, 0xD1, 0x48, 0x21, 0xC8]);
                            }
                            (0x20, 6) => {
                                cb.code
                                    .extend_from_slice(&[0x48, 0xF7, 0xD1, 0x48, 0x09, 0xC8]);
                            }
                            (0x20, 4) => {
                                cb.code
                                    .extend_from_slice(&[0x48, 0x31, 0xC8, 0x48, 0xF7, 0xD0]);
                            }
                            (0x05, 4) => {
                                cb.code
                                    .extend_from_slice(&[0x48, 0x39, 0xC8, 0x48, 0x0F, 0x4F, 0xC1]);
                            }
                            (0x05, 5) => {
                                cb.code
                                    .extend_from_slice(&[0x48, 0x39, 0xC8, 0x48, 0x0F, 0x47, 0xC1]);
                            }
                            (0x05, 6) => {
                                cb.code
                                    .extend_from_slice(&[0x48, 0x39, 0xC8, 0x48, 0x0F, 0x4C, 0xC1]);
                            }
                            (0x05, 7) => {
                                cb.code
                                    .extend_from_slice(&[0x48, 0x39, 0xC8, 0x48, 0x0F, 0x42, 0xC1]);
                            }
                            (0x30, 1) => cb.code.extend_from_slice(&[0x48, 0xD3, 0xC0]),
                            (0x30, 5) => cb.code.extend_from_slice(&[0x48, 0xD3, 0xC8]),
                            (0x24, 1) => {
                                cb.code
                                    .extend_from_slice(&[0x83, 0xE1, 63, 0x48, 0x0F, 0xB3, 0xC8]);
                            }
                            (0x24, 5) => {
                                cb.code.extend_from_slice(&[
                                    0x83, 0xE1, 63, 0x48, 0x0F, 0xA3, 0xC8, 0x0F, 0x92, 0xC0, 0x0F,
                                    0xB6, 0xC0,
                                ]);
                            }
                            (0x34, 1) => {
                                cb.code
                                    .extend_from_slice(&[0x83, 0xE1, 63, 0x48, 0x0F, 0xBB, 0xC8]);
                            }
                            (0x14, 1) => {
                                cb.code
                                    .extend_from_slice(&[0x83, 0xE1, 63, 0x48, 0x0F, 0xAB, 0xC8]);
                            }
                            (0x07, 5) => {
                                cb.code.extend_from_slice(&[
                                    0x31, 0xD2, 0x48, 0x85, 0xC9, 0x48, 0x0F, 0x44, 0xC2,
                                ]);
                            }
                            (0x07, 7) => {
                                cb.code.extend_from_slice(&[
                                    0x31, 0xD2, 0x48, 0x85, 0xC9, 0x48, 0x0F, 0x45, 0xC2,
                                ]);
                            }
                            _ => return None,
                        }
                        cb.store_reg64(rd, RAX);
                    }
                }
                DecodedOp64::Op32 {
                    f3,
                    f7,
                    rd,
                    rs1,
                    rs2,
                } => {
                    let is_b = matches!(f7, 0x04 | 0x10 | 0x30);
                    if is_b {
                        cb.cmp_ctx_u8_zero(CTX_ENABLE_B);
                        cb.bail_jcc(CC_E, idx_u32, rel_pc);
                    }
                    if rd != 0 {
                        cb.load_reg64(RAX, rs1);
                        cb.load_reg64(RCX, rs2);
                        let mut skip_sext = false;
                        match (f7, f3) {
                            (0x00, 0) => cb.code.extend_from_slice(&[0x01, 0xC8]),
                            (0x20, 0) => cb.code.extend_from_slice(&[0x29, 0xC8]),
                            (0x00, 1) => cb.code.extend_from_slice(&[0xD3, 0xE0]),
                            (0x00, 5) => cb.code.extend_from_slice(&[0xD3, 0xE8]),
                            (0x20, 5) => cb.code.extend_from_slice(&[0xD3, 0xF8]),
                            (0x01, 0) => cb.code.extend_from_slice(&[0x0F, 0xAF, 0xC1]),
                            (0x01, 4 | 6) => {
                                let is_rem = f3 == 6;
                                cb.code.extend_from_slice(&[0x85, 0xC9]);
                                let dz = cb.jcc_rel32(CC_E);
                                cb.push(0x3D);
                                cb.push_u32(0x8000_0000);
                                let nmin = cb.jcc_rel32(CC_NE);
                                cb.code.extend_from_slice(&[0x83, 0xF9, 0xFF]);
                                let nov = cb.jcc_rel32(CC_NE);
                                if is_rem {
                                    cb.code.extend_from_slice(&[0x31, 0xC0]);
                                }
                                let ov_d = cb.jmp_rel32();
                                let nmin_p = cb.pos();
                                cb.patch_rel32(nmin, nmin_p);
                                cb.patch_rel32(nov, nmin_p);
                                cb.code.extend_from_slice(&[0x99, 0xF7, 0xF9]);
                                if is_rem {
                                    cb.code.extend_from_slice(&[0x89, 0xD0]);
                                }
                                let norm_d = cb.jmp_rel32();
                                let dz_p = cb.pos();
                                cb.patch_rel32(dz, dz_p);
                                if !is_rem {
                                    cb.push(0xB8);
                                    cb.push_u32(u32::MAX);
                                }
                                let end_p = cb.pos();
                                cb.patch_rel32(ov_d, end_p);
                                cb.patch_rel32(norm_d, end_p);
                            }
                            (0x01, 5 | 7) => {
                                let is_rem = f3 == 7;
                                cb.code.extend_from_slice(&[0x85, 0xC9]);
                                let dz = cb.jcc_rel32(CC_E);
                                cb.code.extend_from_slice(&[0x31, 0xD2, 0xF7, 0xF1]);
                                if is_rem {
                                    cb.code.extend_from_slice(&[0x89, 0xD0]);
                                }
                                let ok_d = cb.jmp_rel32();
                                let dz_p = cb.pos();
                                cb.patch_rel32(dz, dz_p);
                                if !is_rem {
                                    cb.push(0xB8);
                                    cb.push_u32(u32::MAX);
                                }
                                let end_p = cb.pos();
                                cb.patch_rel32(ok_d, end_p);
                            }
                            (0x04, 0) => {
                                cb.code.extend_from_slice(&[0x89, 0xC0, 0x48, 0x01, 0xC8]);
                                skip_sext = true;
                            }
                            (0x04, 4) => {
                                cb.code.extend_from_slice(&[0x0F, 0xB7, 0xC0]);
                                skip_sext = true;
                            }
                            (0x10, 2) => {
                                cb.code
                                    .extend_from_slice(&[0x89, 0xC0, 0x48, 0x8D, 0x04, 0x41]);
                                skip_sext = true;
                            }
                            (0x10, 4) => {
                                cb.code
                                    .extend_from_slice(&[0x89, 0xC0, 0x48, 0x8D, 0x04, 0x81]);
                                skip_sext = true;
                            }
                            (0x10, 6) => {
                                cb.code
                                    .extend_from_slice(&[0x89, 0xC0, 0x48, 0x8D, 0x04, 0xC1]);
                                skip_sext = true;
                            }
                            (0x30, 1) => cb.code.extend_from_slice(&[0xD3, 0xC0]),
                            (0x30, 5) => cb.code.extend_from_slice(&[0xD3, 0xC8]),
                            _ => return None,
                        }
                        if !skip_sext {
                            cb.code.extend_from_slice(&[0x48, 0x63, 0xC0]); // movsxd rax, eax
                        }
                        cb.store_reg64(rd, RAX);
                    }
                }
                DecodedOp64::Load {
                    f3,
                    rd,
                    rs1,
                    offset,
                } => {
                    let size = match f3 {
                        0 | 4 => 1u32,
                        1 | 5 => 2u32,
                        2 | 6 => 4u32,
                        3 => 8u32,
                        _ => return None,
                    };
                    cb.load_reg64(RCX, rs1);
                    cb.add_reg64_imm64(RCX, offset);
                    cb.emit_translate_mem(size, false, idx_u32, rel_pc);
                    if rd != 0 {
                        match f3 {
                            0 => cb.code.extend_from_slice(&[0x49, 0x0F, 0xBE, 0x04, 0x14]), // movsx rax, byte [r12+rdx]
                            1 => cb.code.extend_from_slice(&[0x49, 0x0F, 0xBF, 0x04, 0x14]), // movsx rax, word [r12+rdx]
                            2 => cb.code.extend_from_slice(&[0x49, 0x63, 0x04, 0x14]), // movsxd rax, dword [r12+rdx]
                            3 => cb.code.extend_from_slice(&[0x49, 0x8B, 0x04, 0x14]), // mov rax, qword [r12+rdx]
                            4 => cb.code.extend_from_slice(&[0x41, 0x0F, 0xB6, 0x04, 0x14]), // movzx eax, byte [r12+rdx]
                            5 => cb.code.extend_from_slice(&[0x41, 0x0F, 0xB7, 0x04, 0x14]), // movzx eax, word [r12+rdx]
                            6 => cb.code.extend_from_slice(&[0x41, 0x8B, 0x04, 0x14]), // mov eax, dword [r12+rdx] (zero-extends rax!)
                            _ => unreachable!(),
                        }
                        cb.store_reg64(rd, RAX);
                    }
                }
                DecodedOp64::Store {
                    f3,
                    rs1,
                    rs2,
                    offset,
                } => {
                    let size = 1u32 << f3;
                    cb.cmp_ctx_u8_zero(CTX_SLOW_STORE);
                    cb.bail_jcc(CC_NE, idx_u32, rel_pc);
                    cb.load_reg64(RCX, rs1);
                    cb.add_reg64_imm64(RCX, offset);
                    cb.emit_translate_mem(size, true, idx_u32, rel_pc);
                    cb.emit_store_guards_and_dirty(idx_u32, rel_pc);

                    cb.load_reg64(RAX, rs2);
                    match f3 {
                        0 => cb.code.extend_from_slice(&[0x41, 0x88, 0x04, 0x14]), // mov [r12+rdx], al
                        1 => cb.code.extend_from_slice(&[0x66, 0x41, 0x89, 0x04, 0x14]), // mov [r12+rdx], ax
                        2 => cb.code.extend_from_slice(&[0x41, 0x89, 0x04, 0x14]), // mov [r12+rdx], eax
                        3 => cb.code.extend_from_slice(&[0x49, 0x89, 0x04, 0x14]), // mov [r12+rdx], rax
                        _ => return None,
                    }
                    cb.emit_mark_dirty();
                }
                DecodedOp64::Jal { rd, offset } => {
                    cb.mov_reg64_ctx(RDI, CTX_PC);
                    cb.add_reg64_imm64(RDI, rel_pc.wrapping_add(offset));
                    cb.code
                        .extend_from_slice(&[0x40, 0xF6, 0xC7, align_err_mask]);
                    cb.bail_jcc(CC_NE, idx_u32, rel_pc);
                    if rd != 0 {
                        cb.mov_reg64_ctx(RDX, CTX_PC);
                        cb.add_reg64_imm64(RDX, rel_pc.wrapping_add(inst_len));
                        cb.store_reg64(rd, RDX);
                    }
                    cb.emit_cov_edge(rel_pc);
                    cb.mov_ctx_reg64(CTX_PC, RDI);
                    cb.add_ctx_u32(CTX_EXECUTED, idx_u32 + 1);
                    ended_with_terminator = true;
                    break;
                }
                DecodedOp64::Jalr { rd, rs1, offset } => {
                    cb.load_reg64(RAX, rs1);
                    cb.add_reg64_imm64(RAX, offset);
                    cb.code.extend_from_slice(&[0x48, 0x83, 0xE0, 0xFE]); // and rax, -2
                    cb.code.extend_from_slice(&[0xA8, align_err_mask]);
                    cb.bail_jcc(CC_NE, idx_u32, rel_pc);
                    cb.code.extend_from_slice(&[0x48, 0x89, 0xC7]); // mov rdi, rax
                    if rd != 0 {
                        cb.mov_reg64_ctx(RDX, CTX_PC);
                        cb.add_reg64_imm64(RDX, rel_pc.wrapping_add(inst_len));
                        cb.store_reg64(rd, RDX);
                    }
                    cb.emit_cov_edge(rel_pc);
                    cb.mov_ctx_reg64(CTX_PC, RDI);
                    cb.add_ctx_u32(CTX_EXECUTED, idx_u32 + 1);
                    ended_with_terminator = true;
                    break;
                }
                DecodedOp64::Branch {
                    f3,
                    rs1,
                    rs2,
                    offset,
                } => {
                    let cc = match f3 {
                        0x0 => CC_E,
                        0x1 => CC_NE,
                        0x4 => CC_L,
                        0x5 => CC_GE,
                        0x6 => CC_B,
                        0x7 => CC_AE,
                        _ => return None,
                    };
                    cb.load_reg64(RAX, rs1);
                    cb.load_reg64(RCX, rs2);
                    cb.code.extend_from_slice(&[0x48, 0x39, 0xC8]); // cmp rax, rcx
                    let j_taken = cb.jcc_rel32(cc);

                    // Not taken -> fallthrough
                    cb.mov_reg64_ctx(RDI, CTX_PC);
                    cb.add_reg64_imm64(RDI, rel_pc.wrapping_add(inst_len));
                    cb.emit_cov_edge(rel_pc);
                    cb.mov_ctx_reg64(CTX_PC, RDI);
                    cb.add_ctx_u32(CTX_EXECUTED, idx_u32 + 1);
                    let j_nt_done = cb.jmp_rel32();

                    let taken_p = cb.pos();
                    cb.patch_rel32(j_taken, taken_p);
                    cb.mov_reg64_ctx(RDI, CTX_PC);
                    cb.add_reg64_imm64(RDI, rel_pc.wrapping_add(offset));
                    cb.code
                        .extend_from_slice(&[0x40, 0xF6, 0xC7, align_err_mask]);
                    cb.bail_jcc(CC_NE, idx_u32, rel_pc);
                    cb.emit_cov_edge(rel_pc);
                    cb.mov_ctx_reg64(CTX_PC, RDI);
                    cb.add_ctx_u32(CTX_EXECUTED, idx_u32 + 1);

                    let nt_done_p = cb.pos();
                    cb.patch_rel32(j_nt_done, nt_done_p);
                    ended_with_terminator = true;
                    break;
                }
                DecodedOp64::Fence => {}
                _ => return None,
            }
            rel_pc = rel_pc.wrapping_add(inst_len);
        }

        if !ended_with_terminator {
            cb.add_ctx_u64(CTX_PC, rel_pc);
            cb.add_ctx_u32(CTX_EXECUTED, len as u32);
        }

        // Fast 64-bit intra-page & cross-page tail-chaining dispatcher
        let mut exit_ok_sites = Vec::with_capacity(12);
        cb.mov_reg32_ctx(RAX, CTX_EXECUTED);
        cb.cmp_reg32_ctx(RAX, CTX_BUDGET);
        exit_ok_sites.push(cb.jcc_rel32(CC_AE));

        cb.mov_reg64_ctx(RCX, CTX_PC);
        cb.code.extend_from_slice(&[0xF6, 0xC1, align_err_mask]);
        exit_ok_sites.push(cb.jcc_rel32(CC_NE));

        // new_page_va = rcx & ~0xFFF -> rax
        cb.mov_reg64_imm64(RAX, !0xFFFu64);
        cb.code.extend_from_slice(&[0x48, 0x21, 0xC8]); // and rax, rcx
        cb.code.extend_from_slice(&[0x48, 0x3B]); // cmp rax, qword [rbp+CTX_PAGE_VA]
        cb.emit_ctx_modrm(RAX, CTX_PAGE_VA);
        let same_page_check = cb.jcc_rel32(CC_E);

        // Cross-page check: PMP off, canonical (if Sv39/Sv48), Fetch TLB or Bare
        cb.cmp_ctx_u8_zero(CTX_PMP_BARE);
        exit_ok_sites.push(cb.jcc_rel32(CC_NE));
        cb.cmp_ctx_u8_zero(CTX_MMU_FETCH);
        let bare_cross = cb.jcc_rel32(CC_E);

        // Canonical check before Fetch TLB probe (`rcx` is target_pc)
        cb.code.extend_from_slice(&[0x49, 0x89, 0xC8]); // mov r8, rcx
        cb.code.extend_from_slice(&[0x8A]); // mov cl, [rbp+CTX_CANON_SHIFT]
        cb.emit_ctx_modrm(RCX, CTX_CANON_SHIFT);
        cb.code.extend_from_slice(&[
            0x4C, 0x89, 0xC0, 0x48, 0xD3, 0xE0, 0x48, 0xD3, 0xF8, 0x4C, 0x39, 0xC0, 0x4C, 0x89,
            0xC1,
        ]);
        exit_ok_sites.push(cb.jcc_rel32(CC_NE));

        cb.code
            .extend_from_slice(&[0x48, 0x89, 0xCA, 0x48, 0xC1, 0xEA, 0x0C]); // mov rdx, rcx; shr rdx, 12
        cb.mov_reg64_imm64(RSI, 0xF_FFFF_FFFF);
        cb.code.extend_from_slice(&[0x48, 0x21, 0xF2]); // and rdx, rsi
        cb.code.extend_from_slice(&[0x89, 0xD6, 0x81, 0xE6]);
        cb.push_u32(JIT64_TLB_MASK as u32);
        cb.code.extend_from_slice(&[0xC1, 0xE6, 0x04]); // shl esi, 4
        cb.mov_reg64_ctx(R8, CTX_FETCH_TLB);
        cb.mov_reg64_ctx(R9, CTX_FETCH_PREFIX);
        cb.code.extend_from_slice(&[0x49, 0x09, 0xD1]); // or r9, rdx
        cb.code.extend_from_slice(&[0x4D, 0x3B, 0x0C, 0x30]); // cmp r9, [r8+rsi]
        let f_hit = cb.jcc_rel32(CC_E);

        cb.mov_reg64_ctx(R8, CTX_TLB_REFILL);
        cb.code.extend_from_slice(&[0x4D, 0x85, 0xC0]);
        exit_ok_sites.push(cb.jcc_rel32(CC_E));
        cb.push(0x51); // push rcx
        cb.mov_reg64_ctx(RDI, CTX_TLB_HOST);
        cb.code.extend_from_slice(&[0x48, 0x89, 0xCE]); // mov rsi, rcx
        cb.push(0xBA);
        cb.push_u32(2);
        cb.code.extend_from_slice(&[0x41, 0xFF, 0xD0]); // call r8
        cb.push(0x59); // pop rcx
        cb.code.extend_from_slice(&[0x48, 0x85, 0xC0]);
        exit_ok_sites.push(cb.jcc_rel32(CC_S));
        cb.code.extend_from_slice(&[0x48, 0x89, 0xC2]); // mov rdx, rax
        let f_done = cb.jmp_rel32();

        let f_hit_p = cb.pos();
        cb.patch_rel32(f_hit, f_hit_p);
        cb.code.extend_from_slice(&[0x49, 0x8B, 0x54, 0x30, 0x08]); // mov rdx, [r8+rsi+8]
        let f_after = cb.pos();
        cb.patch_rel32(f_done, f_after);

        // Update page_va & page_pa
        cb.mov_reg64_imm64(RAX, !0xFFFu64);
        cb.code.extend_from_slice(&[0x48, 0x21, 0xC8]);
        cb.mov_ctx_reg64(CTX_PAGE_VA, RAX);
        cb.code.extend_from_slice(&[0x48, 0x89, 0xD6]);
        cb.add_reg64_imm64(RSI, RAM_BASE as u64);
        cb.mov_ctx_reg64(CTX_PAGE_PA, RSI);
        let sv_done_cross = cb.jmp_rel32();

        // Bare cross-page check
        let bare_p = cb.pos();
        cb.patch_rel32(bare_cross, bare_p);
        cb.mov_reg64_imm64(RSI, RAM_BASE as u64);
        cb.code
            .extend_from_slice(&[0x48, 0x89, 0xC2, 0x48, 0x29, 0xF2]); // rdx = new_page_va - RAM_BASE
        cb.mov_reg64_ctx(RSI, CTX_RAM_LIMIT);
        cb.code.extend_from_slice(&[0x48, 0x81, 0xEE]);
        cb.push_u32(4096);
        exit_ok_sites.push(cb.jcc_rel32(CC_B));
        cb.code.extend_from_slice(&[0x48, 0x39, 0xF2]); // cmp rdx, rsi
        exit_ok_sites.push(cb.jcc_rel32(CC_A));
        cb.mov_ctx_reg64(CTX_PAGE_VA, RAX);
        cb.mov_ctx_reg64(CTX_PAGE_PA, RAX);

        let update_gen_p = cb.pos();
        cb.patch_rel32(sv_done_cross, update_gen_p);
        cb.code
            .extend_from_slice(&[0x48, 0xC1, 0xEA, 0x0C, 0x48, 0xC1, 0xE2, 0x02]); // shr rdx, 12; shl rdx, 2
        cb.mov_reg64_ctx(R8, CTX_PAGE_GEN_BASE);
        cb.code.extend_from_slice(&[0x4D, 0x8D, 0x04, 0x10]); // lea r8, [r8+rdx]
        cb.mov_ctx_reg64(CTX_PAGE_GEN_PTR, R8);
        cb.code.extend_from_slice(&[0x41, 0x8B, 0x00]); // mov eax, [r8]
        cb.mov_ctx_reg32(CTX_EXPECTED_PAGE_GEN, RAX);
        let after_cross = cb.jmp_rel32();

        // Same-page verification
        let same_p = cb.pos();
        cb.patch_rel32(same_page_check, same_p);
        cb.mov_reg64_ctx(R8, CTX_PAGE_GEN_PTR);
        cb.code.extend_from_slice(&[0x41, 0x8B, 0x00]);
        cb.cmp_reg32_ctx(RAX, CTX_EXPECTED_PAGE_GEN);
        exit_ok_sites.push(cb.jcc_rel32(CC_NE));

        let disp_p = cb.pos();
        cb.patch_rel32(after_cross, disp_p);
        // next_pa = CTX_PAGE_PA | (rcx & 0xFFF) -> rdx
        cb.code
            .extend_from_slice(&[0x48, 0x89, 0xCA, 0x48, 0x81, 0xE2]);
        cb.push_u32(0xFFF);
        cb.code.extend_from_slice(&[0x48, 0x0B]); // or rdx, qword [rbp+CTX_PAGE_PA]
        cb.emit_ctx_modrm(RDX, CTX_PAGE_PA);
        // slot = ((rdx >> 1) & MASK); byte_off = slot * 40 (`lea rax, [rax+rax*4]; shl rax, 3`)
        cb.code
            .extend_from_slice(&[0x48, 0x89, 0xD0, 0x48, 0xD1, 0xE8, 0x25]);
        cb.push_u32(BLOCK_CACHE_MASK as u32);
        cb.code
            .extend_from_slice(&[0x48, 0x8D, 0x04, 0x80, 0x48, 0xC1, 0xE0, 0x03]);

        cb.mov_reg64_ctx(R9, CTX_ENTRIES);
        cb.code.extend_from_slice(&[0x49, 0x39, 0x14, 0x01]); // cmp qword [r9+rax], rdx
        exit_ok_sites.push(cb.jcc_rel32(CC_NE));
        cb.mov_reg32_ctx(RSI, CTX_EXPECTED_PAGE_GEN);
        cb.code.extend_from_slice(&[0x41, 0x39, 0x74, 0x01, 8]); // cmp [r9+rax+8], esi
        exit_ok_sites.push(cb.jcc_rel32(CC_NE));
        cb.mov_reg32_ctx(RSI, CTX_EXPECTED_EPOCH);
        cb.code.extend_from_slice(&[0x41, 0x39, 0x74, 0x01, 12]); // cmp [r9+rax+12], esi
        exit_ok_sites.push(cb.jcc_rel32(CC_NE));
        cb.code.extend_from_slice(&[0x0F, 0xB6]); // movzx esi, byte [rbp+CTX_ISA_FLAGS]
        cb.emit_ctx_modrm(RSI, CTX_ISA_FLAGS);
        cb.code.extend_from_slice(&[0x41, 0x38, 0x74, 0x01, 16]); // cmp [r9+rax+16], sil
        exit_ok_sites.push(cb.jcc_rel32(CC_NE));

        cb.code
            .extend_from_slice(&[0x41, 0x0F, 0xB6, 0x54, 0x01, 17]); // movzx edx, byte [r9+rax+17] (blk_len)
        cb.add_reg32_ctx(RDX, CTX_EXECUTED);
        cb.cmp_reg32_ctx(RDX, CTX_BUDGET);
        exit_ok_sites.push(cb.jcc_rel32(CC_A));

        cb.code.extend_from_slice(&[0x4D, 0x8B, 0x4C, 0x01, 24]); // mov r9, qword [r9+rax+24]
        cb.code.extend_from_slice(&[0x4D, 0x85, 0xC9]);
        exit_ok_sites.push(cb.jcc_rel32(CC_E));
        cb.code.extend_from_slice(&[0x41, 0xFF, 0xE1]); // jmp r9

        let exit_ok_pos = cb.pos();
        for p in exit_ok_sites {
            cb.patch_rel32(p, exit_ok_pos);
        }
        cb.code.extend_from_slice(&[0xB8, 0xFF, 0xFF, 0xFF, 0xFF]);
        let finish_jmp = cb.jmp_rel32();

        let bail_list = std::mem::take(&mut cb.bail_sites);
        let mut bail_epilogues = Vec::with_capacity(bail_list.len());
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
                cb.add_ctx_u64(CTX_PC, b_rel);
                cb.add_ctx_u32(CTX_EXECUTED, inst_i);
                cb.push(0xB8);
                cb.push_u32(inst_i);
                bail_epilogues.push(cb.jmp_rel32());
            }
        }

        let epi_pos = cb.pos();
        cb.patch_rel32(finish_jmp, epi_pos);
        for p in bail_epilogues {
            cb.patch_rel32(p, epi_pos);
        }
        cb.emit_epilogue();

        Some((cb.code, loop_top))
    }
}

#[cfg(not(all(feature = "jit", target_arch = "x86_64")))]
mod imp {
    use crate::cpu64::DecodedBlock64;

    pub struct Jit64Cache;

    impl Jit64Cache {
        pub fn new(_num_slots: usize) -> Self {
            Self
        }
        pub fn clear(&mut self) {}
        pub fn compile_noop(_blk: &DecodedBlock64) {}
    }
}

pub use imp::*;
