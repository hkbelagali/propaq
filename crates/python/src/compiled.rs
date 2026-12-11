//! Python ownership and metadata bridge for compiler-produced basis kernels.

use std::sync::Arc;

use propaq_core::algebra::basis::BasisKind;
use propaq_core::algebra::compiled::{CompiledBasis as CoreCompiledBasis, CompiledBasisSpec};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Version and callback count of the compiler/runtime vtable ABI.
#[pyo3_stub_gen::derive::gen_stub_pyfunction(module = "propaq._rust_core")]
#[pyfunction]
pub fn compiled_runtime_abi() -> (u32, u32) {
    (2, 21)
}

/// Immutable descriptor for one compiled basis at one system size.
///
/// The Python owner keeps LLVM machine code alive for every Rust run that
/// retains this descriptor.
#[pyo3_stub_gen::derive::gen_stub_pyclass]
#[pyclass(module = "propaq._rust_core", frozen)]
pub struct CompiledBasis {
    inner: Arc<CoreCompiledBasis>,
    owner: Py<PyAny>,
}

#[pyo3_stub_gen::derive::gen_stub_pymethods]
#[pymethods]
impl CompiledBasis {
    #[new]
    #[pyo3(signature = (basis_name, file_identity, source_hash, kind, n_units, bits_per_unit, state_bits_per_unit, word_count, flags, addresses, owner, max_fixed_branches=0, max_positions_per_weight=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        basis_name: String,
        file_identity: String,
        source_hash: String,
        kind: &str,
        n_units: usize,
        bits_per_unit: usize,
        state_bits_per_unit: usize,
        word_count: usize,
        flags: u64,
        addresses: &Bound<'_, PyDict>,
        owner: Py<PyAny>,
        max_fixed_branches: usize,
        max_positions_per_weight: Option<usize>,
    ) -> PyResult<Self> {
        let total_bits = n_units
            .checked_mul(bits_per_unit)
            .filter(|bits| *bits <= 4096);
        let expected_words = total_bits.map(|bits| bits.div_ceil(64).max(1).next_power_of_two());
        if n_units == 0
            || bits_per_unit == 0
            || state_bits_per_unit == 0
            || state_bits_per_unit > bits_per_unit
            || word_count == 0
            || expected_words != Some(word_count)
        {
            return Err(PyValueError::new_err("invalid compiled basis dimensions"));
        }
        let kind = match kind {
            "Pauli" => BasisKind::Pauli,
            "Majorana" => BasisKind::Majorana,
            "Custom" => BasisKind::Custom,
            _ => return Err(PyValueError::new_err("unknown compiled basis kind")),
        };
        let source_hash = parse_hash(&source_hash)?;
        let address = |name: &str| -> PyResult<Option<usize>> {
            let Some(value) = addresses.get_item(name)? else {
                return Ok(None);
            };
            if value.is_none() {
                return Ok(None);
            }
            let pointer = value.extract::<usize>().map_err(|_| {
                PyTypeError::new_err(format!(
                    "compiled function address {name:?} must be an integer"
                ))
            })?;
            if pointer == 0 {
                return Err(PyValueError::new_err(format!(
                    "compiled function address {name:?} must be nonzero"
                )));
            }
            Ok(Some(pointer))
        };
        let spec = CompiledBasisSpec {
            basis_name,
            file_identity,
            source_hash,
            kind,
            n_units,
            bits_per_unit,
            state_bits_per_unit,
            word_count,
            max_positions_per_weight,
            flags,
            dynamic_action: address("action")?,
            symbolic_action: address("symbolic_action")?,
            fixed_action: address("fixed_action")?,
            max_fixed_branches,
            weight: address("weight")?,
            overlap: address("overlap")?,
            canonical: address("canonical")?,
            keep: address("keep")?,
            noise_key: address("noise_key")?,
            fold: address("fold")?,
        };
        if spec.dynamic_action.is_none()
            && spec.symbolic_action.is_none()
            && spec.fixed_action.is_none()
        {
            return Err(PyValueError::new_err("compiled basis has no action kernel"));
        }
        // SAFETY: CompiledProgram owns the JIT object passed as `owner`; its
        // addresses are validated by the LLVM compiler and stay live here.
        let inner = unsafe { CoreCompiledBasis::new(spec) };
        Ok(Self {
            inner: Arc::new(inner),
            owner,
        })
    }

    #[getter]
    fn n_units(&self) -> usize {
        self.inner.n_units()
    }

    #[getter]
    fn bits_per_unit(&self) -> usize {
        self.inner.bits_per_unit()
    }

    #[getter]
    fn word_count(&self) -> usize {
        self.inner.word_count()
    }

    #[getter]
    fn state_bits_per_unit(&self) -> usize {
        self.inner.state_bits_per_unit()
    }

    #[getter]
    fn basis_name(&self) -> &str {
        self.inner.basis_name()
    }

    #[getter]
    fn file_identity(&self) -> &str {
        self.inner.file_identity()
    }

    #[getter]
    fn owner(&self, py: Python<'_>) -> Py<PyAny> {
        self.owner.clone_ref(py)
    }
}

impl CompiledBasis {
    pub fn core(&self) -> Arc<CoreCompiledBasis> {
        self.inner.clone()
    }
}

fn parse_hash(value: &str) -> PyResult<[u8; 32]> {
    if value.len() != 64 || !value.is_ascii() {
        return Err(PyValueError::new_err(
            "source_hash must be 64 hexadecimal characters",
        ));
    }
    let mut output = [0u8; 32];
    for (index, byte) in output.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&value[index * 2..index * 2 + 2], 16)
            .map_err(|_| PyValueError::new_err("source_hash must be hexadecimal"))?;
    }
    Ok(output)
}
