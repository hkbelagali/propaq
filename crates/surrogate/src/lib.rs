//! Symbolic propagation and compiled expectation models.
pub mod build;
pub mod general;
/// Real compiled surrogate evaluation and persistence.
pub mod model;
mod scalar_policy;
pub mod symcoeff;
pub use symcoeff::{CompiledCoeff, GateParam, SymbolicCoeff};
