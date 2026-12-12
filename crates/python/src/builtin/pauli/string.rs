//!
//! The Pauli string term type and its storage codec.
//!
//! The rules of the algebra (commutation, product, trace) live in the compiled
//! program `propaq_bases::pauli::Pauli`. The methods of `PauliString` call
//! that program. This file has no copy of the rules.
//!

use num_complex::Complex64;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rustc_hash::FxHasher;
use std::hash::{Hash, Hasher};

use crate::helpers::{bitset_to_pyint, pyint_to_bitset};
use crate::raw_basis::{raw_commutes, raw_product, raw_trace};
use propaq_bases::pauli::Pauli;
use propaq_core::algebra::bitset::Bitset;
use propaq_core::algebra::traits::AbstractTerm;
use propaq_core::storage::terms::TermBasis;

use super::engine::{term_from_words, words_of};

/// An n-qubit Pauli operator encoded as two integer bitmasks.
///
/// `x` and `z` together encode the single-qubit Pauli on each qubit.
///
/// 00 -> I, 01 -> X, 10 -> Z, 11 -> Y
///
/// Arguments:
///     x: Integer bitmask where bit k is set if qubit k has an X or Y component.
///     z: Integer bitmask where bit k is set if qubit k has a Z or Y component.
///     n_qubits: Total number of qubits in the system.
#[pyo3_stub_gen::derive::gen_stub_pyclass]
#[pyclass(module = "propaq._rust_core")]
#[derive(Clone)]
pub struct PauliString {
    /// Qubit bits with an X or Y factor.
    pub x: Bitset,
    /// Qubit bits with a Z or Y factor.
    pub z: Bitset,
    /// Number of qubits used by this operator.
    #[pyo3(get)]
    pub n_qubits: usize,
    /// Number of qubits with a nonidentity factor.
    pub weight: u32,
}

impl PauliString {
    /// True if the two strings commute. The traced program decides.
    fn commutes_with_impl(&self, other: &PauliString) -> bool {
        raw_commutes::<Pauli>(&words_of(self), &words_of(other))
    }

    /// The product `self * other` as (phase, string). The traced program decides.
    pub(crate) fn matmul_impl(&self, other: &PauliString) -> (Complex64, PauliString) {
        // `raw_product(t, g)` is `g * t`. So `self * other` has `g = self` and `t = other`.
        let (words, phase) = raw_product::<Pauli>(&words_of(other), &words_of(self));
        (phase, term_from_words(&words, self.n_qubits))
    }

    /// The expectation value against a basis state. The traced program decides.
    fn trace_diag_state_impl(&self, diag_state: &Bitset) -> f64 {
        raw_trace::<Pauli>(&words_of(self), self.n_qubits, diag_state.as_words())
    }
}

#[pyo3_stub_gen::derive::gen_stub_pymethods]
#[pymethods]
impl PauliString {
    /// Construct a Pauli monomial from X and Z bitmasks.
    ///
    /// Arguments:
    ///     x: Integer bitmask where bit k is set if qubit k has an X or Y component.
    ///     z: Integer bitmask where bit k is set if qubit k has a Z or Y component.
    ///     n_qubits: Total number of qubits in the system.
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

    /// X-component bitmask as a Python int.
    #[getter]
    fn x(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        bitset_to_pyint(py, &self.x)
    }

    /// Z-component bitmask as a Python int.
    #[getter]
    fn z(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        bitset_to_pyint(py, &self.z)
    }

    /// @private
    #[getter]
    fn n_qubits(&self) -> usize {
        self.n_qubits
    }

    /// Number of non-identity single-qubit Pauli operators (popcount of x | z).
    #[getter]
    fn weight(&self) -> u32 {
        self.weight
    }

    /// Return True if this Pauli string commutes with *other*.
    ///
    /// Two Pauli strings commute iff the number of positions where they
    /// anticommute is even.
    ///
    /// Arguments:
    ///     other: Another PauliString to check commutation with.
    ///
    /// Returns:
    ///    True if self and other commute, False otherwise.
    fn commutes_with(&self, other: &PauliString) -> bool {
        self.commutes_with_impl(other)
    }

    /// Multiply two Pauli strings, returning (phase, product).
    ///
    /// The phase factor is in {1, i, -1, -i}. Phase and monomial are returned
    /// separately so that equal monomials (modulo phase) hash identically.
    fn __matmul__(&self, other: &PauliString) -> PyResult<(Complex64, PauliString)> {
        Ok(self.matmul_impl(other))
    }

    /// Compute \(\langle \psi | P | \psi \rangle\) for this Pauli string P.
    ///
    /// Returns 0.0 if P has any X or Y components (off-diagonal).
    /// For Z-only P, returns \((-1)^{\text{popcount}(z \text{ AND } \psi)}\).
    ///
    /// Arguments:
    ///     diag_state: Computational basis state as a bitstring integer.
    /// Returns:
    ///     Expectation value of the Pauli string in the given basis state.
    fn trace_with_diag_state(&self, diag_state: &Bound<'_, PyAny>) -> PyResult<f64> {
        let bs = pyint_to_bitset(diag_state, self.n_qubits)?;
        Ok(self.trace_diag_state_impl(&bs))
    }

    /// Serialize the monomial as little-endian X bytes concatenated with Z bytes.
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
/// The algebra comes from the traced program in `propaq_bases::pauli::Pauli`.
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
