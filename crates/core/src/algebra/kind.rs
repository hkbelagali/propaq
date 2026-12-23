//! Names of the supported bases.

/// Which algebra a basis string belongs to.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u32)]
pub enum BasisKind {
    /// Pauli strings.
    Pauli = 0,
    /// Majorana monomials.
    Majorana = 1,
    /// A basis compiled from Python instance methods. See docs/architecture/compiler.md.
    Custom = 2,
}

impl BasisKind {
    /// The ABI's encoding of this kind.
    #[inline]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }
}
