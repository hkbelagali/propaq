//!
//! What a propagation run reports back to Python.
//!
use pyo3::prelude::*;

/// The expectation value and run diagnostics of one propagation.
#[pyo3_stub_gen::derive::gen_stub_pyclass]
#[pyclass(module = "propaq._rust_core")]
pub struct PropagationResult {
    /// The number of live terms after each gate, in execution order.
    #[pyo3(get)]
    pub n_terms: Vec<usize>,
    /// The real expectation value in the reference state.
    #[pyo3(get)]
    pub expectation_value: f64,
    /// The memory of the term keys and their index at the end of the run, in bytes.
    #[pyo3(get)]
    pub sparse_key_bytes: usize,
    /// The number of live terms with a magnitude below the coefficient cutoff.
    #[pyo3(get)]
    pub terms_below_cutoff: usize,
}

#[pyo3_stub_gen::derive::gen_stub_pymethods]
#[pymethods]
impl PropagationResult {
    /// Create a result from its values.
    ///
    /// Args:
    ///     expectation_value: The real expectation value.
    ///     n_terms: The number of live terms after each gate.
    ///     sparse_key_bytes: The memory of the stored term keys in bytes.
    ///     terms_below_cutoff: The number of live terms below the coefficient cutoff.
    #[new]
    #[pyo3(signature = (expectation_value, n_terms, sparse_key_bytes=0, terms_below_cutoff=0))]
    fn new(
        expectation_value: f64,
        n_terms: Vec<usize>,
        sparse_key_bytes: usize,
        terms_below_cutoff: usize,
    ) -> Self {
        PropagationResult {
            n_terms,
            expectation_value,
            sparse_key_bytes,
            terms_below_cutoff,
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "PropagationResult(expectation_value={}, n_terms=[{} entries], \
             sparse_key_bytes={}, terms_below_cutoff={})",
            self.expectation_value,
            self.n_terms.len(),
            self.sparse_key_bytes,
            self.terms_below_cutoff
        )
    }
}

impl From<propaq_core::engine::results::PropagationResult> for PropagationResult {
    fn from(value: propaq_core::engine::results::PropagationResult) -> Self {
        Self {
            n_terms: value.n_terms,
            expectation_value: value.expectation_value,
            sparse_key_bytes: value.sparse_key_bytes,
            terms_below_cutoff: value.terms_below_cutoff,
        }
    }
}
