//! Hybrid Schrodinger-Heisenberg expectation values.
//!
//! The crate contracts a Heisenberg-picture operator, stored as a sum of
//! Pauli-like terms, against a state in matrix product form. The [`mps`]
//! module holds the state and its boundary environments. The [`contract`]
//! module evaluates the weighted sum of term expectation values.

pub mod contract;
pub mod mps;
