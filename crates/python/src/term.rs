//! Raw term keys at the Python boundary.

use pyo3::prelude::*;

/// A basis term key with raw words and a unit count.
///
/// The runtime validates the key width against the bound basis.
#[::pyo3_stub_gen::derive::gen_stub_pyclass]
#[pyclass(name = "Term", module = "propaq._rust_core", frozen, eq, hash)]
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct RawKey {
    pub(crate) words: Vec<u64>,
    pub(crate) n_units: usize,
}

impl RawKey {
    /// Canonicalization drops trailing zero words and retains one word.
    pub(crate) fn canonical(mut words: Vec<u64>, n_units: usize) -> Self {
        while words.len() > 1 && words.last() == Some(&0) {
            words.pop();
        }
        if words.is_empty() {
            words.push(0);
        }
        RawKey { words, n_units }
    }
}

#[::pyo3_stub_gen::derive::gen_stub_pymethods]
#[pymethods]
impl RawKey {
    /// Create a term from raw words.
    ///
    /// The list can be shorter than the full key. Missing words are zero.
    ///
    /// Args:
    ///     words: The key words. For `b` bits per unit, bit `u * b + j` is bit `j` of
    ///         unit `u`.
    ///     n_units: The number of units of the system.
    #[new]
    fn new(words: Vec<u64>, n_units: usize) -> PyResult<Self> {
        Ok(RawKey::canonical(words, n_units))
    }

    /// The raw words of the key.
    #[getter(words)]
    fn words_py(&self) -> Vec<u64> {
        self.words.clone()
    }

    /// The number of units of the system.
    #[getter(n_units)]
    fn n_units_py(&self) -> usize {
        self.n_units
    }

    fn __repr__(&self) -> String {
        let words: Vec<String> = self.words.iter().map(|w| format!("{w:#x}")).collect();
        format!(
            "Term(words=[{}], n_units={})",
            words.join(", "),
            self.n_units
        )
    }
}
