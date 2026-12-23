//! Gates as an engine receives them, and the log record of one gate.

use crate::algebra::coeff::CoeffRepr;

/// Widest key that a run accepts, in bits.
pub const MAX_DISPATCH_BITS: usize = 4096;

/// One gate, lowered by a basis crate. The generator is raw words.
pub struct RunGate<C: CoeffRepr> {
    /// Position of the originating qiskit instruction, when there was one.
    pub qiskit_gate_idx: Option<usize>,
    /// Key words of the rotation generator.
    pub generator: Vec<u64>,
    /// Phase that multiplies the generator.
    pub generator_phase: num_complex::Complex64,
    /// Rotation angle, or the parameter index in surrogate mode.
    pub angle: C::GateParam,
}

/// One gate, as the verbose log sees it.
#[derive(Clone, Debug)]
pub struct GateRecord {
    /// Zero-based index of the gate in the run.
    pub gate_idx: usize,
    /// Zero-based index of the layer that holds the gate.
    pub layer_idx: usize,
    /// Position of the originating qiskit instruction, when there was one.
    pub qiskit_gate_idx: Option<usize>,
    /// Number of live terms before the gate.
    pub terms_before: usize,
    /// Number of live terms after the gate and its truncation.
    pub terms_after: usize,
    /// New live-term keys created by branching this gate.
    pub terms_gained: usize,
    /// Number of branches that the emission cutoff declined.
    pub declined: u64,
    /// Sum of the magnitudes of the coefficients that the gate discarded.
    pub discarded_coeff_l1: f64,
    /// Largest magnitude of a coefficient that the gate discarded.
    pub discarded_coeff_max: f64,
    /// Wall time of the gate in milliseconds.
    pub elapsed_ms: f64,
}
