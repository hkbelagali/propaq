//! Summary of a propagation run.

/// Summary values of one propagation run.
#[derive(Clone, Debug, Default)]
pub struct PropagationResult {
    /// Number of live terms after each gate. It is empty unless the run
    /// collects counts.
    pub n_terms: Vec<usize>,
    /// Real part of the expectation value in the diagonal state, or zero if
    /// the run had no state.
    pub expectation_value: f64,
    /// Bytes of resident key storage at the end of the run.
    pub sparse_key_bytes: usize,
    /// Number of final terms whose coefficient magnitude is below the
    /// coefficient cutoff, or zero if the run has no cutoff.
    pub terms_below_cutoff: usize,
}
