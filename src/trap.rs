//! Hardware exceptions and asynchronous interrupts for RV32IMAC (M/S/U-mode).

/// Represents a synchronous exception or asynchronous interrupt raised during execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Trap {
    // Synchronous Exceptions (mcause/scause MSB = 0)
    InstructionAddressMisaligned(u32), // cause 0, tval = bad target pc
    InstructionAccessFault(u32),       // cause 1, tval = bad pc
    IllegalInstruction(u32),           // cause 2, tval = raw instruction
    Breakpoint(u32),                   // cause 3, tval = pc
    LoadAddressMisaligned(u32),        // cause 4, tval = bad addr
    LoadAccessFault(u32),              // cause 5, tval = bad addr
    StoreAddressMisaligned(u32),       // cause 6, tval = bad addr
    StoreAccessFault(u32),             // cause 7, tval = bad addr
    EnvironmentCallFromUMode,          // cause 8, tval = 0
    EnvironmentCallFromSMode,          // cause 9, tval = 0
    EnvironmentCallFromMMode,          // cause 11, tval = 0
    InstructionPageFault(u32),         // cause 12, tval = bad va
    LoadPageFault(u32),                // cause 13, tval = bad va
    StorePageFault(u32),               // cause 15, tval = bad va

    // Asynchronous Interrupts (mcause/scause MSB = 1)
    SupervisorSoftwareInterrupt, // cause 0x8000_0001
    MachineSoftwareInterrupt,    // cause 0x8000_0003
    SupervisorTimerInterrupt,    // cause 0x8000_0005
    MachineTimerInterrupt,       // cause 0x8000_0007
    SupervisorExternalInterrupt, // cause 0x8000_0009
    MachineExternalInterrupt,    // cause 0x8000_000B
}

impl Trap {
    /// Returns the architectural `mcause`/`scause` encoding for this trap.
    #[inline]
    pub fn mcause(self) -> u32 {
        match self {
            Trap::InstructionAddressMisaligned(_) => 0,
            Trap::InstructionAccessFault(_) => 1,
            Trap::IllegalInstruction(_) => 2,
            Trap::Breakpoint(_) => 3,
            Trap::LoadAddressMisaligned(_) => 4,
            Trap::LoadAccessFault(_) => 5,
            Trap::StoreAddressMisaligned(_) => 6,
            Trap::StoreAccessFault(_) => 7,
            Trap::EnvironmentCallFromUMode => 8,
            Trap::EnvironmentCallFromSMode => 9,
            Trap::EnvironmentCallFromMMode => 11,
            Trap::InstructionPageFault(_) => 12,
            Trap::LoadPageFault(_) => 13,
            Trap::StorePageFault(_) => 15,
            Trap::SupervisorSoftwareInterrupt => 0x8000_0001,
            Trap::MachineSoftwareInterrupt => 0x8000_0003,
            Trap::SupervisorTimerInterrupt => 0x8000_0005,
            Trap::MachineTimerInterrupt => 0x8000_0007,
            Trap::SupervisorExternalInterrupt => 0x8000_0009,
            Trap::MachineExternalInterrupt => 0x8000_000B,
        }
    }

    /// Returns the architectural `mtval`/`stval` payload for this trap.
    #[inline]
    pub fn mtval(self) -> u32 {
        match self {
            Trap::InstructionAddressMisaligned(v)
            | Trap::InstructionAccessFault(v)
            | Trap::IllegalInstruction(v)
            | Trap::Breakpoint(v)
            | Trap::LoadAddressMisaligned(v)
            | Trap::LoadAccessFault(v)
            | Trap::StoreAddressMisaligned(v)
            | Trap::StoreAccessFault(v)
            | Trap::InstructionPageFault(v)
            | Trap::LoadPageFault(v)
            | Trap::StorePageFault(v) => v,
            Trap::EnvironmentCallFromUMode
            | Trap::EnvironmentCallFromSMode
            | Trap::EnvironmentCallFromMMode
            | Trap::SupervisorSoftwareInterrupt
            | Trap::MachineSoftwareInterrupt
            | Trap::SupervisorTimerInterrupt
            | Trap::MachineTimerInterrupt
            | Trap::SupervisorExternalInterrupt
            | Trap::MachineExternalInterrupt => 0,
        }
    }

    /// Returns `true` if this trap is an asynchronous interrupt.
    #[inline]
    pub fn is_interrupt(self) -> bool {
        matches!(
            self,
            Trap::SupervisorSoftwareInterrupt
                | Trap::MachineSoftwareInterrupt
                | Trap::SupervisorTimerInterrupt
                | Trap::MachineTimerInterrupt
                | Trap::SupervisorExternalInterrupt
                | Trap::MachineExternalInterrupt
        )
    }
}

/// Hardware exceptions and asynchronous interrupts for RV64IMAFDC (`XLEN = 64`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Trap64 {
    InstructionAddressMisaligned(u64),
    InstructionAccessFault(u64),
    IllegalInstruction(u64),
    Breakpoint(u64),
    LoadAddressMisaligned(u64),
    LoadAccessFault(u64),
    StoreAddressMisaligned(u64),
    StoreAccessFault(u64),
    EnvironmentCallFromUMode,
    EnvironmentCallFromSMode,
    EnvironmentCallFromMMode,
    InstructionPageFault(u64),
    LoadPageFault(u64),
    StorePageFault(u64),
    SupervisorSoftwareInterrupt,
    MachineSoftwareInterrupt,
    SupervisorTimerInterrupt,
    MachineTimerInterrupt,
    SupervisorExternalInterrupt,
    MachineExternalInterrupt,
}

impl Trap64 {
    #[inline]
    pub fn from_trap(t: Trap, override_addr: u64) -> Self {
        match t {
            Trap::InstructionAddressMisaligned(_) => {
                Trap64::InstructionAddressMisaligned(override_addr)
            }
            Trap::InstructionAccessFault(_) => Trap64::InstructionAccessFault(override_addr),
            Trap::IllegalInstruction(v) => Trap64::IllegalInstruction(v as u64),
            Trap::Breakpoint(_) => Trap64::Breakpoint(override_addr),
            Trap::LoadAddressMisaligned(_) => Trap64::LoadAddressMisaligned(override_addr),
            Trap::LoadAccessFault(_) => Trap64::LoadAccessFault(override_addr),
            Trap::StoreAddressMisaligned(_) => Trap64::StoreAddressMisaligned(override_addr),
            Trap::StoreAccessFault(_) => Trap64::StoreAccessFault(override_addr),
            Trap::EnvironmentCallFromUMode => Trap64::EnvironmentCallFromUMode,
            Trap::EnvironmentCallFromSMode => Trap64::EnvironmentCallFromSMode,
            Trap::EnvironmentCallFromMMode => Trap64::EnvironmentCallFromMMode,
            Trap::InstructionPageFault(_) => Trap64::InstructionPageFault(override_addr),
            Trap::LoadPageFault(_) => Trap64::LoadPageFault(override_addr),
            Trap::StorePageFault(_) => Trap64::StorePageFault(override_addr),
            Trap::SupervisorSoftwareInterrupt => Trap64::SupervisorSoftwareInterrupt,
            Trap::MachineSoftwareInterrupt => Trap64::MachineSoftwareInterrupt,
            Trap::SupervisorTimerInterrupt => Trap64::SupervisorTimerInterrupt,
            Trap::MachineTimerInterrupt => Trap64::MachineTimerInterrupt,
            Trap::SupervisorExternalInterrupt => Trap64::SupervisorExternalInterrupt,
            Trap::MachineExternalInterrupt => Trap64::MachineExternalInterrupt,
        }
    }

    #[inline]
    pub fn mcause(self) -> u64 {
        const INT_BIT: u64 = 1u64 << 63;
        match self {
            Trap64::InstructionAddressMisaligned(_) => 0,
            Trap64::InstructionAccessFault(_) => 1,
            Trap64::IllegalInstruction(_) => 2,
            Trap64::Breakpoint(_) => 3,
            Trap64::LoadAddressMisaligned(_) => 4,
            Trap64::LoadAccessFault(_) => 5,
            Trap64::StoreAddressMisaligned(_) => 6,
            Trap64::StoreAccessFault(_) => 7,
            Trap64::EnvironmentCallFromUMode => 8,
            Trap64::EnvironmentCallFromSMode => 9,
            Trap64::EnvironmentCallFromMMode => 11,
            Trap64::InstructionPageFault(_) => 12,
            Trap64::LoadPageFault(_) => 13,
            Trap64::StorePageFault(_) => 15,
            Trap64::SupervisorSoftwareInterrupt => INT_BIT | 1,
            Trap64::MachineSoftwareInterrupt => INT_BIT | 3,
            Trap64::SupervisorTimerInterrupt => INT_BIT | 5,
            Trap64::MachineTimerInterrupt => INT_BIT | 7,
            Trap64::SupervisorExternalInterrupt => INT_BIT | 9,
            Trap64::MachineExternalInterrupt => INT_BIT | 11,
        }
    }

    #[inline]
    pub fn mtval(self) -> u64 {
        match self {
            Trap64::InstructionAddressMisaligned(v)
            | Trap64::InstructionAccessFault(v)
            | Trap64::IllegalInstruction(v)
            | Trap64::Breakpoint(v)
            | Trap64::LoadAddressMisaligned(v)
            | Trap64::LoadAccessFault(v)
            | Trap64::StoreAddressMisaligned(v)
            | Trap64::StoreAccessFault(v)
            | Trap64::InstructionPageFault(v)
            | Trap64::LoadPageFault(v)
            | Trap64::StorePageFault(v) => v,
            Trap64::EnvironmentCallFromUMode
            | Trap64::EnvironmentCallFromSMode
            | Trap64::EnvironmentCallFromMMode
            | Trap64::SupervisorSoftwareInterrupt
            | Trap64::MachineSoftwareInterrupt
            | Trap64::SupervisorTimerInterrupt
            | Trap64::MachineTimerInterrupt
            | Trap64::SupervisorExternalInterrupt
            | Trap64::MachineExternalInterrupt => 0,
        }
    }

    #[inline]
    pub fn is_interrupt(self) -> bool {
        matches!(
            self,
            Trap64::SupervisorSoftwareInterrupt
                | Trap64::MachineSoftwareInterrupt
                | Trap64::SupervisorTimerInterrupt
                | Trap64::MachineTimerInterrupt
                | Trap64::SupervisorExternalInterrupt
                | Trap64::MachineExternalInterrupt
        )
    }
}
