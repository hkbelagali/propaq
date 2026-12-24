//! Python ownership and metadata bridge for compiler-produced basis kernels.

use std::sync::Arc;

use propaq_core::algebra::basis::BasisKind;
use propaq_core::algebra::compiled::{CompiledBasis as CoreCompiledBasis, CompiledBasisSpec};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::pyclass::{PyTraverseError, PyVisit};
use pyo3::types::PyDict;

/// Return the version and callback count of the compiler interface.
#[pyo3_stub_gen::derive::gen_stub_pyfunction(module = "propaq._rust_core")]
#[pyfunction]
pub fn compiled_runtime_abi() -> (u32, u32) {
    propaq_core::algebra::compiled::RUNTIME_ABI_VERSION
}

/// An immutable descriptor for one compiled basis at one system size.
///
/// The `owner` object keeps the machine code alive for each run that uses this
/// descriptor. Only the compiler can create instances, because the constructor trusts
/// the function addresses. All addresses must come from a compiled module that `owner`
/// keeps alive.
#[pyo3_stub_gen::derive::gen_stub_pyclass]
#[pyclass(module = "propaq._rust_core", frozen)]
pub struct CompiledBasis {
    inner: Arc<CoreCompiledBasis>,
    owner: Py<PyAny>,
}

#[pymethods]
impl CompiledBasis {
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.owner)
    }
}

#[cfg(feature = "builtin")]
impl CompiledBasis {
    pub(crate) fn builtin<'py>(
        py: Python<'py>,
        name: &str,
        n_units: usize,
    ) -> PyResult<Bound<'py, Self>> {
        let basis = py.import("propaq.bases")?.getattr(name)?;
        py.import("propaq.compiler.build")?
            .getattr("build")?
            .call1((basis,))?
            .call_method1("descriptor", (n_units.max(1),))?
            .extract()
            .map_err(Into::into)
    }

    pub(crate) fn monomial_product(
        &self,
        left: &[u64],
        right: &[u64],
    ) -> PyResult<(Vec<u64>, num_complex::Complex64)> {
        use propaq_core::algebra::compiled::{ActionCall, RuntimeScalar, ACTION_PRODUCT};

        let mut left = left.to_vec();
        let mut right = right.to_vec();
        if left.len() > self.inner.word_count() || right.len() > self.inner.word_count() {
            return Err(PyValueError::new_err("term exceeds the compiled key width"));
        }
        left.resize(self.inner.word_count(), 0);
        right.resize(self.inner.word_count(), 0);
        let mut terms = self
            .inner
            .invoke_action(ActionCall {
                keys: &left,
                rows: 1,
                generator: &right,
                angle: RuntimeScalar::Numeric(num_complex::Complex64::new(0.0, 0.0)),
                phase: num_complex::Complex64::new(1.0, 0.0),
                kind: ACTION_PRODUCT,
                symbolic: false,
            })
            .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
        if terms.len() != 1 {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "compiled monomial product must return exactly one term",
            ));
        }
        let term = terms.pop().expect("one compiled product term").term;
        let factor = term.factor.numeric_value().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("compiled product returned a symbolic factor")
        })?;
        Ok((term.key, factor))
    }

    pub(crate) fn monomial_commutes(&self, left: &[u64], right: &[u64]) -> PyResult<bool> {
        Ok(self.monomial_product(left, right)? == self.monomial_product(right, left)?)
    }

    pub(crate) fn diagonal_overlap(&self, key: &[u64], state: &[u64]) -> PyResult<f64> {
        if key.len() > self.inner.word_count() {
            return Err(PyValueError::new_err("term exceeds the compiled key width"));
        }
        let mut key = key.to_vec();
        key.resize(self.inner.word_count(), 0);
        let values = self
            .inner
            .overlap_batch(&key, 1, state)
            .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
        Ok(values[0].re)
    }
}

#[pyo3_stub_gen::derive::gen_stub_pymethods]
#[pymethods]
impl CompiledBasis {
    /// Create a descriptor from compiler output.
    ///
    /// Args:
    ///     basis_name: The name of the basis class.
    ///     file_identity: The name of the basis in term files.
    ///     source_hash: The hash of the basis source as 64 hexadecimal characters.
    ///     kind: The basis kind, which is `Pauli`, `Majorana`, or `Custom`.
    ///     n_units: The number of basis units.
    ///     bits_per_unit: The number of key bits for each unit.
    ///     state_bits_per_unit: The number of reference state bits for each unit.
    ///     word_count: The number of 64-bit words in a key.
    ///     flags: The capability flags of the compiled functions.
    ///     addresses: The mapping from function names to addresses.
    ///     owner: The object that keeps the machine code alive.
    ///     max_fixed_branches: The largest number of branches of a fixed action.
    ///     max_positions_per_weight: The largest number of set key bits for each unit
    ///         of weight, or None.
    ///
    /// Raises:
    ///     ValueError: If the dimensions do not agree, the kind is unknown, an address
    ///         is zero, or no action function is present.
    ///     TypeError: If an address is not an integer.
    #[new]
    #[pyo3(signature = (basis_name, file_identity, source_hash, kind, n_units, bits_per_unit, state_bits_per_unit, word_count, flags, addresses, owner, max_fixed_branches=0, max_positions_per_weight=None))]
    // The Python signature is public API and Python callers pass these
    // arguments by name. Inside Rust, the body gathers them in a
    // `CompiledBasisSpec`.
    #[allow(
        clippy::too_many_arguments,
        reason = "the Python constructor signature is public API and callers pass these arguments by name"
    )]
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
            rotation_sign: address("rotation_sign")?,
        };
        // SAFETY: `try_new` rejects null addresses and inconsistent
        // dimensions. It cannot show that an address is a function with the
        // declared ABI, so this call relies on the Python caller. The
        // supported caller is the compiler front end. It passes entry points
        // of one JIT module and passes the owner of that module as `owner`.
        // This descriptor stores `owner`, so the machine code stays mapped for
        // as long as the descriptor lives. Run objects keep the descriptor
        // alive through `Py<CompiledBasis>`. A direct Python call with
        // arbitrary addresses is not memory safe.
        let inner = unsafe { CoreCompiledBasis::try_new(spec) }
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(Self {
            inner: Arc::new(inner),
            owner,
        })
    }

    /// The number of basis units.
    #[getter]
    fn n_units(&self) -> usize {
        self.inner.n_units()
    }

    /// The number of key bits for each unit.
    #[getter]
    fn bits_per_unit(&self) -> usize {
        self.inner.bits_per_unit()
    }

    /// The number of 64-bit words in a key.
    #[getter]
    fn word_count(&self) -> usize {
        self.inner.word_count()
    }

    /// The number of reference state bits for each unit.
    #[getter]
    fn state_bits_per_unit(&self) -> usize {
        self.inner.state_bits_per_unit()
    }

    /// The name of the basis class.
    #[getter]
    fn basis_name(&self) -> &str {
        self.inner.basis_name()
    }

    /// The name of the basis in term files.
    #[getter]
    fn file_identity(&self) -> &str {
        self.inner.file_identity()
    }

    /// The object that keeps the machine code alive.
    #[getter]
    fn owner(&self, py: Python<'_>) -> Py<PyAny> {
        self.owner.clone_ref(py)
    }
}

impl CompiledBasis {
    /// Clone the callback table while its Python executable owner stays live.
    ///
    /// # Safety
    ///
    /// The caller must retain this descriptor or its Python owner until every
    /// returned callback table and its clones are dropped. The table itself
    /// does not own the executable memory.
    pub unsafe fn core(&self) -> Arc<CoreCompiledBasis> {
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
