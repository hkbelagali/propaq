//! Hybrid expectation values for an observable and a matrix product state.
//!
//! The functions read the MPS tensors from numpy arrays and copy them into
//! Rust storage. The contraction runs without the Python interpreter lock.

use num_complex::Complex64;
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::gen_stub_pyfunction;

#[cfg(feature = "builtin")]
use crate::builtin::pauli::PauliTermSum;

use propaq_hybrid::contract::{check_dims, hybrid_expectation_sum, LocalTable};
use propaq_hybrid::mps::{build_environments, norm_squared, Mps, MpsTensor};

fn normalize_expectation(sum: Complex64, norm: Complex64) -> Result<Complex64, String> {
    if !norm.re.is_finite() || !norm.im.is_finite() || norm.re <= 0.0 {
        return Err("MPS norm must be positive and finite".into());
    }
    let value = sum / norm;
    if !value.re.is_finite() || !value.im.is_finite() {
        return Err("MPS expectation must be finite".into());
    }
    Ok(value)
}

fn mps_from_numpy(arrays: &[PyReadonlyArray3<'_, Complex64>]) -> PyResult<Mps> {
    let mut tensors = Vec::with_capacity(arrays.len());
    for arr in arrays {
        let view = arr.as_array();
        let (chi_l, phys, chi_r) = view.dim();
        let mut data = Vec::with_capacity(chi_l * phys * chi_r);
        for l in 0..chi_l {
            for s in 0..phys {
                for r in 0..chi_r {
                    data.push(view[[l, s, r]]);
                }
            }
        }
        tensors.push(MpsTensor::new(data, chi_l, phys, chi_r));
    }
    Mps::new(tensors).map_err(PyValueError::new_err)
}

/// Compute the normalized expectation value of a Pauli observable.
///
/// The result is \(\sum_i c_i \langle\Psi|P_i|\Psi\rangle / \langle\Psi|\Psi\rangle\)
/// over every term of `observable`. Each MPS site tensor is rank 3 with shape
/// `(bond_left, 2, bond_right)`. The open boundaries use bonds of size 1.
///
/// Arguments:
///     observable: A `PauliTermSum` that Heisenberg propagation produced, for
///         example by `PauliPropagator.propagate(observable, circuit1)`.
///     mps_arrays: The site tensors of \(|\Psi\rangle\) in left-to-right
///         qubit order. Each array is complex128 and rank 3.
///
/// Returns:
///     The real part of the expectation value.
///
/// Raises:
///     ValueError: The site count differs from the qubit count of the
///         observable, the tensor dimensions are inconsistent, or the state
///         has zero or nonfinite norm.
#[cfg(feature = "builtin")]
#[gen_stub_pyfunction(module = "propaq._rust_core")]
#[pyfunction]
pub fn hybrid_expectation(
    py: Python<'_>,
    observable: &PauliTermSum,
    mps_arrays: Vec<PyReadonlyArray3<'_, Complex64>>,
) -> PyResult<f64> {
    let mps = mps_from_numpy(&mps_arrays)?;
    if mps.n_sites() != observable.n_units() {
        return Err(PyValueError::new_err(format!(
            "mps_arrays has {} sites but observable is defined on {} qubits",
            mps.n_sites(),
            observable.n_units()
        )));
    }
    let table = LocalTable::pauli();
    check_dims(&mps, &table).map_err(PyValueError::new_err)?;
    let terms = observable.as_f64().map_coeffs(|c| Complex64::new(*c, 0.0));
    let result = py
        .detach(|| {
            let env = build_environments(&mps);
            let sum = hybrid_expectation_sum(
                &mps,
                &env,
                &table,
                terms.words(),
                terms.width(),
                2,
                &terms.coeffs,
            );
            normalize_expectation(sum, norm_squared(&env))
        })
        .map_err(PyValueError::new_err)?;
    if result.im.abs() >= 1e-6 * result.norm().max(1.0) {
        return Err(PyValueError::new_err("hybrid expectation must be real"));
    }
    Ok(result.re)
}

/// Compute the normalized expectation value of an observable in any basis.
///
/// The observable is a set of raw term keys with coefficients. The result is
/// \(\langle\Psi|\Theta|\Psi\rangle / \langle\Psi|\Psi\rangle\) as a
/// complex number. The basis supplies one matrix for each unit label in
/// `local_table`.
///
/// Arguments:
///     words: Term keys as a `uint64` array with shape `(n_terms, stride)`.
///         Unit `u` owns the bits from `u * bits_per_unit` to
///         `(u + 1) * bits_per_unit - 1`.
///     coeffs: One complex coefficient for each term.
///     bits_per_unit: Bits of one unit label. The value divides 64 and is at
///         most 8.
///     local_dim: Physical dimension of one unit.
///     local_table: Flat complex array with `2 ** bits_per_unit * local_dim ** 2`
///         entries. The matrix of a label is stored at index
///         `[label][sigma * local_dim + sigma_p]`. Label 0 is the identity.
///     mps_arrays: Site tensors with shape `(bond_left, local_dim, bond_right)`
///         and dtype complex128.
///
/// Returns:
///     The complex expectation value.
///
/// Raises:
///     ValueError: An argument has an inconsistent shape or an invalid value.
#[gen_stub_pyfunction(module = "propaq._rust_core")]
#[pyfunction]
pub fn hybrid_expectation_raw(
    py: Python<'_>,
    words: PyReadonlyArray2<'_, u64>,
    coeffs: PyReadonlyArray1<'_, Complex64>,
    bits_per_unit: usize,
    local_dim: usize,
    local_table: PyReadonlyArray1<'_, Complex64>,
    mps_arrays: Vec<PyReadonlyArray3<'_, Complex64>>,
) -> PyResult<Complex64> {
    if bits_per_unit == 0 || bits_per_unit > 8 || !64usize.is_multiple_of(bits_per_unit) {
        return Err(PyValueError::new_err(
            "bits_per_unit must divide 64 and be at most 8",
        ));
    }
    let words = words.as_array();
    let (n_terms, stride) = words.dim();
    let coeffs = coeffs.as_array();
    if coeffs.len() != n_terms {
        return Err(PyValueError::new_err(format!(
            "{} coefficients for {n_terms} terms",
            coeffs.len()
        )));
    }
    let mps = mps_from_numpy(&mps_arrays)?;
    if stride * 64 < mps.n_sites() * bits_per_unit {
        return Err(PyValueError::new_err(format!(
            "terms have {stride} words, too few for {} units of {bits_per_unit} bits",
            mps.n_sites()
        )));
    }
    let table = LocalTable::new(local_dim, local_table.as_array().iter().copied().collect())
        .map_err(PyValueError::new_err)?;
    if table.n_labels() != 1usize << bits_per_unit {
        return Err(PyValueError::new_err(format!(
            "local table has {} labels, expected {}",
            table.n_labels(),
            1usize << bits_per_unit
        )));
    }
    check_dims(&mps, &table).map_err(PyValueError::new_err)?;
    let flat_words: Vec<u64> = words.iter().copied().collect();
    let used_bits = mps.n_sites() * bits_per_unit;
    let tail_word = used_bits / 64;
    let tail_bits = used_bits % 64;
    for row in flat_words.chunks_exact(stride) {
        if tail_word < row.len()
            && (row[tail_word] >> tail_bits != 0
                || row[tail_word + 1..].iter().any(|word| *word != 0))
        {
            return Err(PyValueError::new_err(
                "the observable acts beyond the MPS sites",
            ));
        }
    }
    let flat_coeffs: Vec<Complex64> = coeffs.iter().copied().collect();
    py.detach(|| {
        let env = build_environments(&mps);
        let sum = hybrid_expectation_sum(
            &mps,
            &env,
            &table,
            &flat_words,
            stride,
            bits_per_unit,
            &flat_coeffs,
        );
        normalize_expectation(sum, norm_squared(&env))
    })
    .map_err(PyValueError::new_err)
}
