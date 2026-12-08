//! Zero-dependency Flattened Device Tree (DTB v17) generator for `mini` and `virt` boards.

use crate::bus::{
    MachineKind, CLINT_BASE, PLIC_BASE, RAM_BASE, RTC_BASE, SIFIVE_TEST_BASE, SIMPLEFB_BASE,
    SYSCON_BASE, SYSCON_POWEROFF, SYSCON_REBOOT, UART_BASE, VIRTIO_9P_BASE, VIRTIO_BASE,
    VIRTIO_GPU_BASE, VIRTIO_INPUT_BASE, VIRTIO_NET_BASE, VIRTIO_RNG_BASE, VIRT_CLINT_BASE,
};
use crate::gpu::{DEFAULT_FB_HEIGHT, DEFAULT_FB_WIDTH};

const FDT_MAGIC: u32 = 0xD00D_FEED;
const FDT_VERSION: u32 = 17;
const FDT_LAST_COMP_VERSION: u32 = 16;

const FDT_BEGIN_NODE: u32 = 1;
const FDT_END_NODE: u32 = 2;
const FDT_PROP: u32 = 3;
const FDT_END: u32 = 9;

/// Parameters controlling automatic Device Tree Blob synthesis.
#[derive(Debug, Clone)]
pub struct FdtConfig<'a> {
    pub machine: MachineKind,
    pub ram_size: u64,
    pub smp_cpus: usize,
    pub enable_c: bool,
    pub enable_f: bool,
    pub enable_d: bool,
    pub enable_b: bool,
    pub enable_zicond: bool,
    pub is_rv64: bool,
    pub mmu_sv48: bool,
    pub has_disk: bool,
    pub has_rng: bool,
    pub has_9p: bool,
    pub has_net: bool,
    pub has_gpu: bool,
    pub fb_width: u32,
    pub fb_height: u32,
    pub bootargs: Option<&'a str>,
    pub initrd: Option<(u32, u32)>,
}

impl Default for FdtConfig<'_> {
    fn default() -> Self {
        Self {
            machine: MachineKind::Virt,
            ram_size: crate::bus::RAM_SIZE as u64,
            smp_cpus: 1,
            enable_c: false,
            enable_f: false,
            enable_d: false,
            enable_b: false,
            enable_zicond: false,
            is_rv64: false,
            mmu_sv48: false,
            has_disk: false,
            has_rng: false,
            has_9p: false,
            has_net: false,
            has_gpu: false,
            fb_width: DEFAULT_FB_WIDTH,
            fb_height: DEFAULT_FB_HEIGHT,
            bootargs: None,
            initrd: None,
        }
    }
}

struct FdtBuilder {
    tree: Vec<u8>,
    strings: Vec<u8>,
    str_offsets: Vec<(String, u32)>,
}

impl FdtBuilder {
    fn new() -> Self {
        Self {
            tree: Vec::with_capacity(2048),
            strings: Vec::with_capacity(512),
            str_offsets: Vec::new(),
        }
    }

    fn push_u32(&mut self, val: u32) {
        self.tree.extend_from_slice(&val.to_be_bytes());
    }

    fn align4(&mut self) {
        while (self.tree.len() & 3) != 0 {
            self.tree.push(0);
        }
    }

    fn intern_str(&mut self, s: &str) -> u32 {
        for (existing, off) in &self.str_offsets {
            if existing == s {
                return *off;
            }
        }
        let off = self.strings.len() as u32;
        self.strings.extend_from_slice(s.as_bytes());
        self.strings.push(0);
        self.str_offsets.push((s.to_string(), off));
        off
    }

    fn begin_node(&mut self, name: &str) {
        self.push_u32(FDT_BEGIN_NODE);
        self.tree.extend_from_slice(name.as_bytes());
        self.tree.push(0);
        self.align4();
    }

    fn end_node(&mut self) {
        self.push_u32(FDT_END_NODE);
    }

    fn prop_bytes(&mut self, name: &str, data: &[u8]) {
        let name_off = self.intern_str(name);
        self.push_u32(FDT_PROP);
        self.push_u32(data.len() as u32);
        self.push_u32(name_off);
        self.tree.extend_from_slice(data);
        self.align4();
    }

    fn prop_empty(&mut self, name: &str) {
        self.prop_bytes(name, &[]);
    }

    fn prop_u32(&mut self, name: &str, val: u32) {
        self.prop_bytes(name, &val.to_be_bytes());
    }

    fn prop_cells(&mut self, name: &str, cells: &[u32]) {
        let mut buf = Vec::with_capacity(cells.len() * 4);
        for &c in cells {
            buf.extend_from_slice(&c.to_be_bytes());
        }
        self.prop_bytes(name, &buf);
    }

    fn prop_str(&mut self, name: &str, val: &str) {
        let mut buf = Vec::with_capacity(val.len() + 1);
        buf.extend_from_slice(val.as_bytes());
        buf.push(0);
        self.prop_bytes(name, &buf);
    }

    fn prop_str_list(&mut self, name: &str, vals: &[&str]) {
        let mut buf = Vec::new();
        for v in vals {
            buf.extend_from_slice(v.as_bytes());
            buf.push(0);
        }
        self.prop_bytes(name, &buf);
    }

    fn finish(mut self) -> Vec<u8> {
        self.push_u32(FDT_END);

        let header_size = 40u32;
        let rsvmap_size = 16u32; // Terminating (0, 0) entry
        let off_mem_rsvmap = header_size;
        let off_dt_struct = off_mem_rsvmap + rsvmap_size;
        let size_dt_struct = self.tree.len() as u32;
        let off_dt_strings = off_dt_struct + size_dt_struct;
        let size_dt_strings = self.strings.len() as u32;
        let totalsize = off_dt_strings + size_dt_strings;

        let mut out = Vec::with_capacity(totalsize as usize);
        for word in [
            FDT_MAGIC,
            totalsize,
            off_dt_struct,
            off_dt_strings,
            off_mem_rsvmap,
            FDT_VERSION,
            FDT_LAST_COMP_VERSION,
            0, // boot_cpuid_phys
            size_dt_strings,
            size_dt_struct,
        ] {
            out.extend_from_slice(&word.to_be_bytes());
        }
        out.extend_from_slice(&[0u8; 16]); // empty mem_rsvmap
        out.extend_from_slice(&self.tree);
        out.extend_from_slice(&self.strings);
        out
    }
}

/// Builds a valid Flattened Device Tree Blob matching `cfg`.
pub fn generate_dtb(cfg: &FdtConfig<'_>) -> Vec<u8> {
    const PHANDLE_INTC_BASE: u32 = 1;
    const PHANDLE_PLIC: u32 = 16;
    const PHANDLE_SYSCON: u32 = 17;

    let smp = cfg.smp_cpus.clamp(1, crate::clint::MAX_HARTS);
    let mut b = FdtBuilder::new();
    let is_virt = cfg.machine == MachineKind::Virt;

    b.begin_node("");
    b.prop_u32("#address-cells", 2);
    b.prop_u32("#size-cells", 2);
    if is_virt {
        b.prop_str("compatible", "riscv-virtio");
        b.prop_str("model", "riscv-virtio,qemu");
    } else {
        b.prop_str("compatible", "riscv-minimal-nommu");
        b.prop_str("model", "riscv-minimal-nommu");
    }

    // /chosen
    b.begin_node("chosen");
    let default_bootargs = match (is_virt, cfg.has_disk) {
        (true, true) => "root=/dev/vda rw rootwait console=ttyS0 earlycon=sbi",
        (true, false) => "console=ttyS0 earlycon=sbi",
        (false, true) => {
            "root=/dev/vda rw rootwait earlycon=uart8250,mmio,0x10000000,1000000 console=ttyS0"
        }
        (false, false) => "earlycon=uart8250,mmio,0x10000000,1000000 console=ttyS0",
    };
    b.prop_str("bootargs", cfg.bootargs.unwrap_or(default_bootargs));
    b.prop_str("stdout-path", "/soc/serial@10000000");
    if let Some((start, end)) = cfg.initrd {
        b.prop_cells("linux,initrd-start", &[0, start]);
        b.prop_cells("linux,initrd-end", &[0, end]);
    }
    b.end_node();

    // /memory@80000000
    b.begin_node("memory@80000000");
    b.prop_str("device_type", "memory");
    b.prop_cells(
        "reg",
        &[
            0,
            RAM_BASE,
            (cfg.ram_size >> 32) as u32,
            cfg.ram_size as u32,
        ],
    );
    b.end_node();

    // /cpus
    b.begin_node("cpus");
    b.prop_u32("#address-cells", 1);
    b.prop_u32("#size-cells", 0);
    b.prop_u32(
        "timebase-frequency",
        if is_virt { 10_000_000 } else { 1_000_000 },
    );
    let mut isa = String::from(if cfg.is_rv64 { "rv64ima" } else { "rv32ima" });
    let mut exts = vec!["i", "m", "a"];
    if cfg.enable_f || cfg.enable_d {
        isa.push('f');
        exts.push("f");
    }
    if cfg.enable_d {
        isa.push('d');
        exts.push("d");
    }
    if cfg.enable_c {
        isa.push('c');
        exts.push("c");
    }
    isa.push_str("_zicsr_zifencei");
    exts.extend_from_slice(&["zicsr", "zifencei"]);
    if is_virt {
        isa.push_str("_sstc");
        exts.push("sstc");
    }
    if cfg.enable_b {
        isa.push_str("_zba_zbb_zbs");
        exts.extend_from_slice(&["zba", "zbb", "zbs"]);
    }
    if cfg.enable_zicond {
        isa.push_str("_zicond");
        exts.push("zicond");
    }

    let mmu_str = if !is_virt {
        "riscv,none"
    } else if cfg.is_rv64 {
        if cfg.mmu_sv48 {
            "riscv,sv48"
        } else {
            "riscv,sv39"
        }
    } else {
        "riscv,sv32"
    };

    for hart in 0..smp {
        b.begin_node(&format!("cpu@{hart}"));
        b.prop_str("device_type", "cpu");
        b.prop_u32("reg", hart as u32);
        b.prop_str("status", "okay");
        b.prop_str("compatible", "riscv");
        b.prop_str("riscv,isa", &isa);
        b.prop_str_list("riscv,isa-extensions", &exts);
        b.prop_str("mmu-type", mmu_str);
        b.begin_node("interrupt-controller");
        b.prop_u32("#interrupt-cells", 1);
        b.prop_empty("interrupt-controller");
        b.prop_str("compatible", "riscv,cpu-intc");
        b.prop_u32("phandle", PHANDLE_INTC_BASE + hart as u32);
        b.end_node(); // interrupt-controller
        b.end_node(); // cpu@{hart}
    }
    b.end_node(); // cpus

    // /soc
    b.begin_node("soc");
    b.prop_u32("#address-cells", 2);
    b.prop_u32("#size-cells", 2);
    b.prop_str("compatible", "simple-bus");
    b.prop_empty("ranges");

    let mut clint_irqs = Vec::with_capacity(smp * 4);
    let mut plic_irqs = Vec::with_capacity(smp * 4);
    for hart in 0..smp {
        let intc = PHANDLE_INTC_BASE + hart as u32;
        clint_irqs.extend_from_slice(&[intc, 3, intc, 7]);
        plic_irqs.extend_from_slice(&[intc, 11, intc, 9]);
    }

    let clint_base = if is_virt { VIRT_CLINT_BASE } else { CLINT_BASE };
    b.begin_node(&format!("clint@{clint_base:x}"));
    b.prop_str("compatible", "riscv,clint0");
    b.prop_cells("interrupts-extended", &clint_irqs);
    b.prop_cells("reg", &[0, clint_base, 0, 0x10000]);
    b.end_node();

    if is_virt || cfg.has_disk {
        b.begin_node(&format!("plic@{PLIC_BASE:x}"));
        b.prop_u32("phandle", PHANDLE_PLIC);
        b.prop_u32("riscv,ndev", 0x20);
        b.prop_cells("reg", &[0, PLIC_BASE, 0, 0x60_0000]);
        b.prop_cells("interrupts-extended", &plic_irqs);
        b.prop_empty("interrupt-controller");
        b.prop_str("compatible", "riscv,plic0");
        b.prop_u32("#interrupt-cells", 1);
        b.end_node();
    }

    b.begin_node(&format!("serial@{UART_BASE:x}"));
    if is_virt {
        b.prop_u32("interrupts", 10);
        b.prop_u32("interrupt-parent", PHANDLE_PLIC);
    }
    b.prop_u32("clock-frequency", 0x0038_4000);
    b.prop_cells("reg", &[0, UART_BASE, 0, 0x100]);
    b.prop_str("compatible", "ns16550a");
    b.end_node();

    if is_virt || cfg.has_disk {
        b.begin_node(&format!("virtio_mmio@{VIRTIO_BASE:x}"));
        b.prop_u32("interrupts", 1);
        b.prop_u32("interrupt-parent", PHANDLE_PLIC);
        b.prop_cells("reg", &[0, VIRTIO_BASE, 0, 0x1000]);
        b.prop_str("compatible", "virtio,mmio");
        b.end_node();
    }

    if is_virt && cfg.has_rng {
        b.begin_node(&format!("virtio_mmio@{VIRTIO_RNG_BASE:x}"));
        b.prop_u32("interrupts", 2);
        b.prop_u32("interrupt-parent", PHANDLE_PLIC);
        b.prop_cells("reg", &[0, VIRTIO_RNG_BASE, 0, 0x1000]);
        b.prop_str("compatible", "virtio,mmio");
        b.end_node();
    }

    if is_virt && cfg.has_9p {
        b.begin_node(&format!("virtio_mmio@{VIRTIO_9P_BASE:x}"));
        b.prop_u32("interrupts", 3);
        b.prop_u32("interrupt-parent", PHANDLE_PLIC);
        b.prop_cells("reg", &[0, VIRTIO_9P_BASE, 0, 0x1000]);
        b.prop_str("compatible", "virtio,mmio");
        b.end_node();
    }

    if is_virt && cfg.has_net {
        b.begin_node(&format!("virtio_mmio@{VIRTIO_NET_BASE:x}"));
        b.prop_u32("interrupts", 4);
        b.prop_u32("interrupt-parent", PHANDLE_PLIC);
        b.prop_cells("reg", &[0, VIRTIO_NET_BASE, 0, 0x1000]);
        b.prop_str("compatible", "virtio,mmio");
        b.end_node();
    }

    if cfg.has_gpu {
        if is_virt {
            b.begin_node(&format!("virtio_mmio@{VIRTIO_GPU_BASE:x}"));
            b.prop_u32("interrupts", 5);
            b.prop_u32("interrupt-parent", PHANDLE_PLIC);
            b.prop_cells("reg", &[0, VIRTIO_GPU_BASE, 0, 0x1000]);
            b.prop_str("compatible", "virtio,mmio");
            b.end_node();

            b.begin_node(&format!("virtio_mmio@{VIRTIO_INPUT_BASE:x}"));
            b.prop_u32("interrupts", 6);
            b.prop_u32("interrupt-parent", PHANDLE_PLIC);
            b.prop_cells("reg", &[0, VIRTIO_INPUT_BASE, 0, 0x1000]);
            b.prop_str("compatible", "virtio,mmio");
            b.end_node();
        }

        let w = cfg.fb_width.max(64);
        let h = cfg.fb_height.max(64);
        let stride = w * 4;
        let size = stride * h;
        b.begin_node(&format!("framebuffer@{SIMPLEFB_BASE:x}"));
        b.prop_str("compatible", "simple-framebuffer");
        b.prop_cells("reg", &[0, SIMPLEFB_BASE, 0, size]);
        b.prop_u32("width", w);
        b.prop_u32("height", h);
        b.prop_u32("stride", stride);
        b.prop_str("format", "a8r8g8b8");
        b.end_node();
    }

    if is_virt {
        b.begin_node(&format!("rtc@{RTC_BASE:x}"));
        b.prop_u32("interrupts", 11);
        b.prop_u32("interrupt-parent", PHANDLE_PLIC);
        b.prop_cells("reg", &[0, RTC_BASE, 0, 0x1000]);
        b.prop_str("compatible", "google,goldfish-rtc");
        b.end_node();
    }

    let syscon_base = if is_virt {
        SIFIVE_TEST_BASE
    } else {
        SYSCON_BASE
    };
    b.begin_node(&format!("test@{syscon_base:x}"));
    b.prop_u32("phandle", PHANDLE_SYSCON);
    b.prop_cells("reg", &[0, syscon_base, 0, 0x1000]);
    if is_virt {
        b.prop_str_list("compatible", &["sifive,test1", "sifive,test0", "syscon"]);
    } else {
        b.prop_str("compatible", "syscon");
    }
    b.end_node();

    b.end_node(); // soc

    b.begin_node("poweroff");
    b.prop_str("compatible", "syscon-poweroff");
    b.prop_u32("regmap", PHANDLE_SYSCON);
    b.prop_u32("offset", 0);
    b.prop_u32("value", SYSCON_POWEROFF);
    b.end_node();

    b.begin_node("reboot");
    b.prop_str("compatible", "syscon-reboot");
    b.prop_u32("regmap", PHANDLE_SYSCON);
    b.prop_u32("offset", 0);
    b.prop_u32("value", SYSCON_REBOOT);
    b.end_node();

    b.end_node(); // root
    b.finish()
}
