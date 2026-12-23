//! Symbolic propagation and compiled expectation models.

/// Symbolic propagation through the shared engine.
pub mod build;
/// Compiled scalar tape evaluation and persistence.
pub mod model;
/// Symbolic propagation through the hash partition engine.
pub mod propagation;
/// Gate and truncation records for symbolic propagation.
pub mod reporting;
mod scalar_policy;

/// A fixed angle or a symbolic parameter slot for a rotation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GateParam {
    /// A free variational parameter, resolved later against a lookup table of angles.
    Symbolic {
        /// Zero-based angle slot.
        param: u32,
    },
    /// A fixed, concrete rotation angle.
    Numeric {
        /// Fixed rotation angle in radians.
        angle: f64,
    },
}
