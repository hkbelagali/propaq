//!
//! The Pauli string term type and its storage codec.
//!
//! Term operations use the LLVM-compiled Python Pauli basis.
//! The first algebra call compiles the program for the term size.
//!

use num_complex::Complex64;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rustc_hash::FxHasher;
use std::hash::{Hash, Hasher};

use crate::compiled::CompiledBasis;
use crate::helpers::{bitset_to_pyint, pyint_to_bitset};
use propaq_core::algebra::bitset::Bitset;
use propaq_core::algebra::traits::AbstractTerm;
use propaq_core::storage::terms::TermBasis;

use super::codec::{term_from_words, words_of};

/// An n-qubit Pauli operator as two integer bitmasks.
///
/// Bit `k` of `x` and bit `k` of `z` select the operator on qubit `k`. No bit means I,
/// only `x` means X, only `z` means Z, and both bits mean Y.
#[pyo3_stub_gen::derive::gen_stub_pyclass]
#[pyclass(module = "propaq._rust_core")]
#[derive(Clone)]
pub struct PauliString {
    /// Qubit bits with an X or Y factor.
    pub x: Bitset,
    /// Qubit bits with a Z or Y factor.
    pub z: Bitset,
    /// The total number of qubits in the system.
    #[pyo3(get)]
    pub n_qubits: usize,
    /// Number of qubits with a nonidentity factor.
    pub weight: u32,
}

impl PauliString {
    fn check_size(&self, other: &Self) -> PyResult<()> {
        if self.n_qubits != other.n_qubits {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Pauli strings must have the same n_qubits",
            ));
        }
        Ok(())
    }
}

#[pyo3_stub_gen::derive::gen_stub_pymethods]
#[pymethods]
impl PauliString {
    /// Create a Pauli string from two bitmasks.
    ///
    /// Args:
    ///     x: The bitmask of the qubits with an X or Y operator.
    ///     z: The bitmask of the qubits with a Z or Y operator.
    ///     n_qubits: The total number of qubits in the system.
    #[new]
    #[pyo3(signature = (x, z, n_qubits))]
    fn new(x: &Bound<'_, PyAny>, z: &Bound<'_, PyAny>, n_qubits: usize) -> PyResult<Self> {
        let x_bits = pyint_to_bitset(x, n_qubits)?;
        let z_bits = pyint_to_bitset(z, n_qubits)?;
        let weight = (&x_bits | &z_bits).count_ones();
        Ok(PauliString {
            x: x_bits,
            z: z_bits,
            n_qubits,
            weight,
        })
    }

    /// The bitmask of the qubits with an X or Y operator.
    #[getter]
    fn x(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        bitset_to_pyint(py, &self.x)
    }

    /// The bitmask of the qubits with a Z or Y operator.
    #[getter]
    fn z(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        bitset_to_pyint(py, &self.z)
    }

    /// The total number of qubits in the system.
    #[getter]
    fn n_qubits(&self) -> usize {
        self.n_qubits
    }

    /// The number of qubits with a nonidentity operator.
    #[getter]
    fn weight(&self) -> u32 {
        self.weight
    }

    /// Return whether this string commutes with another string.
    ///
    /// Args:
    ///     other: The other string.
    ///
    /// Raises:
    ///     ValueError: If the two strings have different numbers of qubits.
    fn commutes_with(&self, py: Python<'_>, other: &PauliString) -> PyResult<bool> {
        self.check_size(other)?;
        let owner = CompiledBasis::builtin(py, "Pauli", self.n_qubits)?;
        let result = owner
            .borrow()
            .monomial_commutes(&words_of(self), &words_of(other));
        result
    }

    /// Multiply two strings and return the phase and the product.
    ///
    /// The phase is 1, i, -1, or -i.
    fn __matmul__(
        &self,
        py: Python<'_>,
        other: &PauliString,
    ) -> PyResult<(Complex64, PauliString)> {
        self.check_size(other)?;
        let owner = CompiledBasis::builtin(py, "Pauli", self.n_qubits)?;
        let (words, phase) = owner
            .borrow()
            .monomial_product(&words_of(self), &words_of(other))?;
        Ok((phase, term_from_words(&words, self.n_qubits)))
    }

    /// Return the diagonal expectation \(\langle \psi | P | \psi \rangle\) in a basis state.
    ///
    /// The value is 0 if the string has an X or Y operator. Otherwise, it is 1 or -1.
    ///
    /// Args:
    ///     diag_state: The computational basis state as an integer bitmask.
    fn trace_with_diag_state(&self, diag_state: &Bound<'_, PyAny>) -> PyResult<f64> {
        let bs = pyint_to_bitset(diag_state, self.n_qubits)?;
        let owner = CompiledBasis::builtin(diag_state.py(), "Pauli", self.n_qubits)?;
        let result = owner
            .borrow()
            .diagonal_overlap(&words_of(self), bs.as_words());
        result
    }

    /// Return the little-endian bytes of `x`, followed by the bytes of `z`.
    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let n_bytes = self.n_qubits.div_ceil(8);
        let mut x_bytes = self.x.to_le_bytes();
        let mut z_bytes = self.z.to_le_bytes();
        x_bytes.resize(n_bytes, 0);
        z_bytes.resize(n_bytes, 0);
        x_bytes.extend_from_slice(&z_bytes);
        PyBytes::new(py, &x_bytes)
    }

    fn __hash__(&self) -> u64 {
        let mut h = FxHasher::default();
        self.x.hash(&mut h);
        self.z.hash(&mut h);
        h.finish()
    }

    fn __eq__(&self, other: &PauliString) -> bool {
        self.x == other.x && self.z == other.z
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let x_int: u64 = bitset_to_pyint(py, &self.x)?.extract(py)?;
        let z_int: u64 = bitset_to_pyint(py, &self.z)?.extract(py)?;
        Ok(format!(
            "PauliString(x={x_int:#b}, z={z_int:#b}, n_qubits={})",
            self.n_qubits
        ))
    }
}

impl AbstractTerm for PauliString {
    fn system_size(&self) -> u64 {
        self.n_qubits as u64
    }
}

impl PartialEq for PauliString {
    fn eq(&self, other: &Self) -> bool {
        self.x == other.x && self.z == other.z
    }
}

impl Eq for PauliString {}

impl Hash for PauliString {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.x.hash(state);
        self.z.hash(state);
    }
}

/// The storage codec of `PauliString`. It maps a string to the word planes
/// of a stored row (plane 0 = x, plane 1 = z) and back.
pub struct PauliCodec;

impl TermBasis for PauliCodec {
    type Term = PauliString;

    fn term_from_planes(term: [&[u64]; 2], n_units: usize) -> PauliString {
        let x = Bitset::from_slice(term[0]);
        let z = Bitset::from_slice(term[1]);
        let weight = (&x | &z).count_ones();
        PauliString {
            x,
            z,
            n_qubits: n_units,
            weight,
        }
    }

    fn term_into_planes(term: &PauliString, _n_units: usize, out: [&mut [u64]; 2]) {
        let xw = term.x.as_words();
        let zw = term.z.as_words();
        out[0].fill(0);
        out[0][..xw.len()].copy_from_slice(xw);
        out[1].fill(0);
        out[1][..zw.len()].copy_from_slice(zw);
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/pauli.rs"]
mod tests;
