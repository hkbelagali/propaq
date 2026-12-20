//! Gate and truncation records from symbolic propagation.

/// One truncation pass, recorded for the verbose log.
pub struct MergeRecord {
    /// Zero-based gate index in Heisenberg execution order.
    pub gate_idx: usize,
    /// Zero-based layer index in Heisenberg execution order.
    pub layer_idx: usize,
    /// Source instruction index, if framework lowering recorded one.
    pub qiskit_gate_idx: Option<usize>,
    /// Operation that caused this truncation pass.
    pub trigger: &'static str,
    /// Live basis terms before the pass.
    pub terms_before: usize,
    /// Live basis terms after the pass.
    pub terms_after: usize,
    /// Monomial-instance upper bound before the pass.
    pub monomials_before: u128,
    /// Monomial-instance upper bound after the pass.
    pub monomials_after: u128,
    /// Frequency limit active for this pass, if any.
    pub frequency: Option<usize>,
    /// Basis-weight limit active for this pass, if any.
    pub weight: Option<u32>,
    /// Magnitude limit active for this pass, if any.
    pub coefficient: Option<f64>,
    /// Wall time of this pass in milliseconds.
    pub elapsed_ms: f64,
}

/// One gate application, recorded for the verbose log.
pub struct GateRecord {
    /// Zero-based gate index in Heisenberg execution order.
    pub gate_idx: usize,
    /// Zero-based layer index in Heisenberg execution order.
    pub layer_idx: usize,
    /// Source instruction index, if framework lowering recorded one.
    pub qiskit_gate_idx: Option<usize>,
    /// Live basis terms after the gate.
    pub terms: usize,
    /// Monomial-instance upper bound after the gate.
    pub monomials: u128,
    /// Wall time of the rotation in milliseconds.
    pub ms_per_gate: f64,
}
