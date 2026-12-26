//! Gates as an engine receives them, and the log record of one gate.

/// Widest key that a run accepts, in bits.
pub const MAX_DISPATCH_BITS: usize = 4096;

/// One rotation of a circuit with an angle of type `A`.
pub struct RunGate<A> {
    /// Position of the originating qiskit instruction, when there was one.
    pub qiskit_gate_idx: Option<usize>,
    /// Key words of the rotation generator.
    pub generator: Vec<u64>,
    /// Phase that multiplies the generator.
    pub generator_phase: num_complex::Complex64,
    /// Rotation angle. A surrogate build also permits a parameter.
    pub angle: A,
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
    /// Increase of the number of terms by the gate, before the truncation.
    pub terms_gained: usize,
    /// Number of terms that the truncation removed.
    pub discarded: usize,
    /// Sum of the magnitudes of the coefficients that the gate discarded.
    pub discarded_coeff_l1: f64,
    /// Largest magnitude of a coefficient that the gate discarded.
    pub discarded_coeff_max: f64,
    /// Wall time of the gate in milliseconds.
    pub elapsed_ms: f64,
}
