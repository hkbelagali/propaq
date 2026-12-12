//! Helpers for converting between Python integers and bitsets.

use propaq_core::algebra::bitset::Bitset;
use pyo3::prelude::*;

/// Read a nonnegative Python integer into owned little-endian words.
///
/// The `_n_bits` argument is retained for callers. Width checks occur at the
/// term or descriptor boundary.
///
/// # Errors
///
/// Returns a Python exception if the object is not a nonnegative integer.
pub fn pyint_to_bitset(obj: &Bound<'_, PyAny>, _n_bits: usize) -> PyResult<Bitset> {
    let bit_length: usize = obj.call_method0("bit_length")?.extract()?;
    let byte_len = bit_length.div_ceil(8);
    let bytes: Vec<u8> = obj
        .call_method1("to_bytes", (byte_len, "little"))?
        .extract()?;
    Ok(Bitset::from_le_bytes(&bytes))
}

/// Copy little-endian bitset words into a Python integer.
///
/// # Errors
///
/// Returns a Python exception if integer construction fails.
pub fn bitset_to_pyint(py: Python<'_>, bs: &Bitset) -> PyResult<Py<PyAny>> {
    let bytes = bs.to_le_bytes();
    let builtins = py.import("builtins")?;
    let int_type = builtins.getattr("int")?;
    Ok(int_type
        .call_method1("from_bytes", (bytes.as_slice(), "little"))?
        .into())
}
