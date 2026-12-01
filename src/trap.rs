//! Hardware exceptions and asynchronous interrupts for RV32IMA M-mode.

/// Represents a synchronous exception or asynchronous interrupt raised during execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Trap {
    // Synchronous Exceptions (mcause MSB = 0)
    InstructionAddressMisaligned(u32), // cause 0, mtval = bad target pc
    InstructionAccessFault(u32),       // cause 1, mtval = bad pc
    IllegalInstruction(u32),           // cause 2, mtval = raw instruction
    Breakpoint(u32),                   // cause 3, mtval = pc
    LoadAddressMisaligned(u32),        // cause 4, mtval = bad addr
    LoadAccessFault(u32),              // cause 5, mtval = bad addr
    StoreAddressMisaligned(u32),       // cause 6, mtval = bad addr
    StoreAccessFault(u32),             // cause 7, mtval = bad addr
    EnvironmentCallFromUMode,          // cause 8, mtval = 0
    EnvironmentCallFromMMode,          // cause 11, mtval = 0

    // Asynchronous Interrupts (mcause MSB = 1)
    MachineSoftwareInterrupt,          // cause 0x8000_0003
    MachineTimerInterrupt,             // cause 0x8000_0007
}

impl Trap {
    /// Returns the architectural `mcause` encoding for this trap.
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
            Trap::EnvironmentCallFromMMode => 11,
            Trap::MachineSoftwareInterrupt => 0x8000_0003,
            Trap::MachineTimerInterrupt => 0x8000_0007,
        }
    }

    /// Returns the architectural `mtval` payload for this trap.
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
            | Trap::StoreAccessFault(v) => v,
            Trap::EnvironmentCallFromUMode
            | Trap::EnvironmentCallFromMMode
            | Trap::MachineSoftwareInterrupt
            | Trap::MachineTimerInterrupt => 0,
        }
    }

    /// Returns `true` if this trap is an asynchronous interrupt.
    #[inline]
    pub fn is_interrupt(self) -> bool {
        matches!(
            self,
            Trap::MachineSoftwareInterrupt | Trap::MachineTimerInterrupt
        )
    }
}
