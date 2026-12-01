//!
//! The term type that a `BasisCodec` stores and reports to Python.
//!
//! The algebra of a term (commutation, product, trace) is not here.
//! It lives in the traced `Basis<W>` programs.
//!

use std::hash::Hash;

/// A term type with a size. The engine reads the unit count from it.
pub trait AbstractTerm: Clone + PartialEq + Eq + Hash + Send + Sync + 'static {
    /// The size of the system this term belongs to (qubits or modes).
    fn system_size(&self) -> u64;
}
