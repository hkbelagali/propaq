//!
//! The Majorana monomial term type and its storage codec.
//!
//! The rules of the algebra (commutation, product, trace) live in the compiled
//! program `propaq_bases::majorana::Majorana`. The methods of `MajoranaMonomial`
//! call that program. This file has no copy of the rules.
//!

use num_complex::Complex64;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rustc_hash::FxHasher;
use std::hash::{Hash, Hasher};

use crate::helpers::{bitset_to_pyint, pyint_to_bitset};
use crate::raw_basis::{raw_commutes, raw_product, raw_trace};
use propaq_bases::majorana::Majorana;
use propaq_core::algebra::bitset::Bitset;
use propaq_core::algebra::traits::AbstractTerm;
use propaq_core::storage::terms::{split_planes, Position, TermBasis};

use super::engine::term_from_words;

/// A Majorana monomial, a product of Majorana operators encoded as a mode bitmask.
///
/// Bit 2k is set if \(\gamma_{2k}\) (even mode) is active on site k.
/// Bit 2k+1 is set if \(\gamma_{2k+1}\) (odd mode) is active on site k.
///
/// Arguments:
///     modes: Integer bitmask encoding occupied Majorana modes.
///     n_modes: Total number of Majorana modes (must be even, equal to 2 * n_qubits).
///     is_number_preserving: Whether the monomial preserves particle number (default True).
#[pyo3_stub_gen::derive::gen_stub_pyclass]
#[pyclass(module = "propaq._rust_core")]
#[derive(Clone)]
pub struct MajoranaMonomial {
    /// Occupied Majorana-operator indices.
    pub modes: Bitset,
    /// Total number of Majorana-operator slots.
    #[pyo3(get)]
    pub n_modes: usize,
    /// Number-preservation flag supplied by Python or derived by `from_modes`.
    #[pyo3(get)]
    pub is_number_preserving: bool,
    /// Pauli weight after the Jordan-Wigner mapping.
    pub weight: u32,
    /// Cached prefix-parity plane used by the storage codec.
    pub p: Bitset,
}

impl MajoranaMonomial {
    /// The mode words, padded to `n_words` words.
    fn padded_words(&self, n_words: usize) -> Vec<u64> {
        let mut words = self.modes.as_words().to_vec();
        words.resize(n_words.max(words.len()), 0);
        words
    }

    /// True if the two monomials commute. The traced program decides.
    fn commutes_with_impl(&self, other: &MajoranaMonomial) -> bool {
        let n = self.n_modes.max(other.n_modes).div_ceil(64).max(1);
        raw_commutes::<Majorana>(&self.padded_words(n), &other.padded_words(n))
    }

    /// The expectation value against a basis state. The traced program decides.
    fn trace_diag_state_impl(&self, diag_state: &Bitset) -> f64 {
        let n = self.n_modes.div_ceil(64).max(1);
        raw_trace::<Majorana>(
            &self.padded_words(n),
            self.n_modes / 2,
            diag_state.as_words(),
        )
    }

    fn compress_single_occupied(modes: &Bitset, n_qubits: usize) -> (Bitset, Bitset) {
        let x_bits = compress_to_qubits(modes, n_qubits, 0);
        let y_bits = compress_to_qubits(modes, n_qubits, 1);
        let occupied = &x_bits | &y_bits;
        let single = &x_bits ^ &y_bits;
        (single, occupied)
    }

    fn scan_p(single: &Bitset, n_qubits: usize, qubit_mask: &Bitset) -> Bitset {
        let mut p = single.clone();
        let mut shift = 1usize;
        while shift < n_qubits {
            p = &p ^ &(&p.shl(shift) & qubit_mask);
            shift <<= 1;
        }
        p
    }

    /// Final weight from the compressed parts. The function complements `p` into
    /// the Jordan-Wigner Z-string parity, then counts non-identity qubits.
    fn weight_from_parts(
        single: &Bitset,
        occupied: &Bitset,
        p: &Bitset,
        qubit_mask: &Bitset,
    ) -> u32 {
        let string = if single.count_ones() & 1 == 1 {
            p ^ qubit_mask
        } else {
            p.clone()
        };
        (single | &(occupied ^ &string)).count_ones()
    }

    /// Builds a monomial from a mode set, deriving everything else.
    pub fn from_modes(modes: Bitset, n_modes: usize) -> Self {
        let (weight, p) = Self::weight_and_p_for(&modes, n_modes);
        let is_number_preserving =
            (0..n_modes / 2).all(|k| modes.bit(2 * k) == modes.bit(2 * k + 1));
        MajoranaMonomial {
            modes,
            n_modes,
            is_number_preserving,
            weight,
            p,
        }
    }

    /// Computes the Jordan-Wigner qubit weight of a Majorana mode set
    pub fn compute_weight_for(modes: &Bitset, n_modes: usize) -> u32 {
        let n_qubits = n_modes / 2;
        if n_qubits == 0 {
            return 0;
        }
        let qubit_mask = Bitset::all_ones_upto(n_qubits);
        let (single, occupied) = Self::compress_single_occupied(modes, n_qubits);
        let p = Self::scan_p(&single, n_qubits, &qubit_mask);
        Self::weight_from_parts(&single, &occupied, &p, &qubit_mask)
    }

    /// Computes both the Jordan-Wigner qubit weight and the `p` (Z-string parity) plane for a
    /// Majorana mode set.
    pub fn weight_and_p_for(modes: &Bitset, n_modes: usize) -> (u32, Bitset) {
        let n_qubits = n_modes / 2;
        if n_qubits == 0 {
            return (0, Bitset::zero());
        }
        let qubit_mask = Bitset::all_ones_upto(n_qubits);
        let (single, occupied) = Self::compress_single_occupied(modes, n_qubits);
        let p = Self::scan_p(&single, n_qubits, &qubit_mask);
        let weight = Self::weight_from_parts(&single, &occupied, &p, &qubit_mask);
        (weight, p)
    }

    /// The product `self * other` as (phase, monomial). The traced program decides.
    pub(crate) fn matmul_internal(
        &self,
        other: &MajoranaMonomial,
    ) -> (Complex64, MajoranaMonomial) {
        let n_modes = self.n_modes;
        let n = n_modes.max(other.n_modes).div_ceil(64).max(1);
        // `raw_product(t, g)` is `g * t`. So `self * other` has `g = self` and `t = other`.
        let (words, phase) = raw_product::<Majorana>(&other.padded_words(n), &self.padded_words(n));
        (phase, term_from_words(&words, n_modes))
    }
}

#[pyo3_stub_gen::derive::gen_stub_pymethods]
#[pymethods]
impl MajoranaMonomial {
    /// Construct a Majorana monomial from a mode bitmask.
    ///
    /// Arguments:
    ///     modes: Integer bitmask where bit 2k (2k+1) is set if Majorana mode gamma_{2k} (gamma_{2k+1}) is active.
    ///     n_modes: Total number of Majorana modes (must be even).
    ///     is_number_preserving: Whether the monomial preserves particle number.
    #[new]
    #[pyo3(signature = (modes, n_modes, is_number_preserving = true))]
    fn new(modes: &Bound<'_, PyAny>, n_modes: usize, is_number_preserving: bool) -> PyResult<Self> {
        let bitset = pyint_to_bitset(modes, n_modes)?;
        let (weight, p) = Self::weight_and_p_for(&bitset, n_modes);
        Ok(MajoranaMonomial {
            modes: bitset,
            n_modes,
            is_number_preserving,
            weight,
            p,
        })
    }

    /// The active mode indices as a Python integer bitmask.
    #[getter]
    fn modes(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        bitset_to_pyint(py, &self.modes)
    }

    /// The number of Majorana modes in the system
    #[getter]
    fn n_modes(&self) -> usize {
        self.n_modes
    }

    /// Whether or not the monomial preserves particle number (i.e. fully paired).
    #[getter]
    fn is_number_preserving(&self) -> bool {
        self.is_number_preserving
    }

    /// Number of active Majorana modes in the monomial (popcount of the mode bitmask).
    #[getter]
    fn length(&self) -> usize {
        self.modes.count_ones() as usize
    }

    /// Pauli weight of this monomial under the Jordan-Wigner mapping.
    #[getter]
    fn weight(&self) -> u32 {
        self.weight
    }

    /// Number of Majorana modes shared with *other* (popcount of modes & other.modes).
    /// Arguments:
    ///     other: Another MajoranaMonomial to compare with.
    /// Returns:
    ///     The number of Majorana modes that are active in both self and other.
    fn overlap(&self, other: &MajoranaMonomial) -> u32 {
        (&self.modes & &other.modes).count_ones()
    }

    /// Return True if this monomial commutes with *other*.
    /// Arguments:
    ///     other: Another MajoranaMonomial to check commutation with.
    /// Returns:
    ///     True if self and other commute, False otherwise.
    pub fn commutes_with(&self, other: &MajoranaMonomial) -> bool {
        self.commutes_with_impl(other)
    }

    /// Pauli weight of the product monomial self @ other, without computing the full product.
    /// Arguments:
    ///     other: Another MajoranaMonomial to multiply with.
    /// Returns:
    ///     The Pauli weight of the resulting monomial from multiplying self and other.
    fn resulting_weight(&self, other: &MajoranaMonomial) -> u32 {
        let result_modes = &self.modes ^ &other.modes;
        Self::compute_weight_for(&result_modes, self.n_modes)
    }

    /// Multiply two Majorana monomials, returning (phase, product).
    ///
    /// The phase factor accounts for the anticommutation relations of Majorana operators.
    fn __matmul__(&self, other: &MajoranaMonomial) -> PyResult<(Complex64, MajoranaMonomial)> {
        Ok(self.matmul_internal(other))
    }

    /// Compute \(\langle \psi |M| \psi \rangle\) for this Majorana monomial M.
    ///
    /// Returns 0.0 if M has any unpaired modes.
    /// For paired modes, returns the product of \((2n_k - 1)\) values for each occupied pair.
    ///
    /// Arguments:
    ///     diag_state: Computational basis state as a bitstring integer.
    /// Returns:
    ///     Expectation value of the Majorana monomial in the given basis state.
    pub fn trace_with_diag_state(&self, diag_state: &Bound<'_, PyAny>) -> PyResult<f64> {
        let bs = pyint_to_bitset(diag_state, self.n_modes)?;
        Ok(self.trace_diag_state_impl(&bs))
    }

    /// Serialize the mode bitmask as a little-endian byte string.
    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let byte_length = self.n_modes.div_ceil(8);
        let mut bytes = self.modes.to_le_bytes();
        bytes.resize(byte_length, 0);
        PyBytes::new(py, &bytes)
    }

    fn __hash__(&self) -> u64 {
        let mut h = FxHasher::default();
        self.modes.hash(&mut h);
        h.finish()
    }

    fn __eq__(&self, other: &MajoranaMonomial) -> bool {
        self.modes == other.modes
    }
}

impl AbstractTerm for MajoranaMonomial {
    fn system_size(&self) -> u64 {
        self.n_modes as u64
    }
}

impl PartialEq for MajoranaMonomial {
    fn eq(&self, other: &Self) -> bool {
        self.modes == other.modes
    }
}

impl Eq for MajoranaMonomial {}

impl Hash for MajoranaMonomial {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.modes.hash(state);
    }
}

/// The storage codec of `MajoranaMonomial`. It maps a monomial to the word planes
/// of a stored row (plane 0 = modes, plane 1 = the cached `p` plane) and back.
/// The algebra comes from the traced program in `propaq_bases::majorana::Majorana`.
pub struct MajoranaCodec;

impl TermBasis for MajoranaCodec {
    type Term = MajoranaMonomial;

    fn term_from_planes(term: [&[u64]; 2], n_units: usize) -> MajoranaMonomial {
        let modes = Bitset::from_slice(term[0]);
        let p = Bitset::from_slice(term[1]);
        let n_qubits = n_units / 2;
        let weight = if n_qubits == 0 {
            0
        } else {
            let qubit_mask = Bitset::all_ones_upto(n_qubits);
            let (single, occupied) = MajoranaMonomial::compress_single_occupied(&modes, n_qubits);
            MajoranaMonomial::weight_from_parts(&single, &occupied, &p, &qubit_mask)
        };
        let is_np = (0..n_qubits).all(|k| modes.bit(2 * k) == modes.bit(2 * k + 1));
        MajoranaMonomial {
            modes,
            n_modes: n_units,
            is_number_preserving: is_np,
            weight,
            p,
        }
    }

    fn term_into_planes(term: &MajoranaMonomial, _n_units: usize, out: [&mut [u64]; 2]) {
        let mw = term.modes.as_words();
        out[0].fill(0);
        out[0][..mw.len()].copy_from_slice(mw);
        let pw = term.p.as_words();
        out[1].fill(0);
        out[1][..pw.len()].copy_from_slice(pw);
    }

    /// The Jordan-Wigner qubit weight, as set algebra over the qubits the mode
    /// positions and the `p` positions touch.
    fn weight_sparse(row: &[Position], plane_span: usize, n_units: usize) -> u32 {
        let n_qubits = n_units / 2;
        if n_qubits == 0 {
            return 0;
        }
        let parts = QubitSets::of(row, plane_span, n_qubits);
        let (occ, single, p) = (parts.occupied as i64, parts.single as i64, parts.p as i64);
        let (occ_p, single_p) = (parts.occupied_and_p as i64, parts.single_and_p as i64);

        let weight = if parts.single.is_multiple_of(2) {
            occ + p - 2 * occ_p + single_p
        } else {
            n_qubits as i64 + 2 * occ_p - occ - p + single - single_p
        };
        debug_assert!(weight >= 0 && weight <= n_qubits as i64);
        weight as u32
    }
}

struct QubitSets {
    /// Qubits with at least one Majorana mode set.
    occupied: u32,
    /// Qubits with exactly one of their two modes set.
    single: u32,
    /// Qubits set in the `p` plane.
    p: u32,
    occupied_and_p: u32,
    single_and_p: u32,
}

impl QubitSets {
    fn of(row: &[Position], plane_span: usize, n_qubits: usize) -> Self {
        let (modes, p_positions) = split_planes(row, plane_span);
        let mode_limit = (2 * n_qubits) as Position;
        let modes = &modes[..modes.partition_point(|&m| m < mode_limit)];
        let p_limit = (plane_span + n_qubits) as Position;
        let p_positions = &p_positions[..p_positions.partition_point(|&p| p < p_limit)];

        let mut sets = QubitSets {
            occupied: 0,
            single: 0,
            p: p_positions.len() as u32,
            occupied_and_p: 0,
            single_and_p: 0,
        };
        let (mut i, mut j) = (0usize, 0usize);
        while i < modes.len() {
            let k = (modes[i] >> 1) as usize;
            let paired = i + 1 < modes.len() && (modes[i + 1] >> 1) as usize == k;
            i += if paired { 2 } else { 1 };
            sets.occupied += 1;
            if !paired {
                sets.single += 1;
            }

            while j < p_positions.len() && (p_positions[j] as usize - plane_span) < k {
                j += 1;
            }
            if j < p_positions.len() && (p_positions[j] as usize - plane_span) == k {
                sets.occupied_and_p += 1;
                if !paired {
                    sets.single_and_p += 1;
                }
            }
        }
        sets
    }
}

fn compress_to_qubits(modes: &Bitset, n_qubits: usize, offset: usize) -> Bitset {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("bmi2") {
        // SAFETY: The runtime check above shows that this CPU supports BMI2,
        // which is the only requirement of `compress_to_qubits_bmi2`.
        return unsafe { compress_to_qubits_bmi2(modes, n_qubits, offset) };
    }
    compress_to_qubits_scalar(modes, n_qubits, offset)
}

/// Packs the even or odd mode bits into qubit bits with the BMI2 `pext` instruction.
///
/// # Safety
///
/// The CPU must support the BMI2 instruction set. The caller checks this with
/// `is_x86_feature_detected!`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
unsafe fn compress_to_qubits_bmi2(modes: &Bitset, n_qubits: usize, offset: usize) -> Bitset {
    use std::arch::x86_64::_pext_u64;
    let mask: u64 = if offset == 0 {
        0x5555_5555_5555_5555
    } else {
        0xAAAA_AAAA_AAAA_AAAA
    };
    let n_qubit_words = n_qubits.div_ceil(64);
    let mut words = vec![0u64; n_qubit_words];
    let mode_words = modes.as_words();
    for (qw, word) in words.iter_mut().enumerate().take(n_qubit_words) {
        let lo = mode_words.get(2 * qw).copied().unwrap_or(0);
        let hi = mode_words.get(2 * qw + 1).copied().unwrap_or(0);
        *word = _pext_u64(lo, mask) | (_pext_u64(hi, mask) << 32);
    }
    Bitset::from_words(words)
}

fn compress_to_qubits_scalar(modes: &Bitset, n_qubits: usize, offset: usize) -> Bitset {
    let n_words = n_qubits.div_ceil(64);
    let mut words = vec![0u64; n_words];
    for k in 0..n_qubits {
        if modes.bit(2 * k + offset) != 0 {
            words[k / 64] |= 1u64 << (k % 64);
        }
    }
    Bitset::from_words(words)
}

#[cfg(test)]
#[path = "../../../tests/unit/majorana.rs"]
mod tests;
