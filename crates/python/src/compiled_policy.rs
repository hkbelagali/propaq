//! Runtime bridge for compiler-produced noise and truncation policies.

use std::cell::Cell;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use propaq_core::algebra::kind::BasisKind;
use propaq_core::engine::gate::MAX_DISPATCH_BITS;
use propaq_core::error::{Error, Result};
use propaq_core::policy::term_kernel::{
    BatchView, Depends, LayerContext, NoiseKernel, TermView, TruncationKernel,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

const ABI_VERSION: u32 = 1;

type NextCounter = unsafe extern "C" fn(*mut c_void, u64) -> u64;
type Scalar<T> = unsafe extern "C" fn(
    *const u64,
    u32,
    u32,
    u32,
    f64,
    *const f64,
    *const u64,
    *mut c_void,
    NextCounter,
    *mut T,
) -> i32;
type Batch<T> = unsafe extern "C" fn(
    *const u64,
    u64,
    *const u32,
    u64,
    u32,
    u32,
    *const f64,
    *const f64,
    *const u64,
    *mut c_void,
    NextCounter,
    *mut T,
) -> i32;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum EvaluationScope {
    Auto,
    Term,
    WeightTable,
}

impl EvaluationScope {
    fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Term => "term",
            Self::WeightTable => "weight_table",
        }
    }
}

struct CounterCall<'a> {
    counters: &'a [AtomicU64],
    invalid_index: Cell<bool>,
}

impl CounterCall<'_> {
    fn pointer(&self) -> *mut c_void {
        std::ptr::from_ref(self).cast_mut().cast()
    }
}

unsafe extern "C" fn next_counter(opaque: *mut c_void, index: u64) -> u64 {
    // SAFETY: Both entry points pass a live CounterCall as opaque and only
    // call next_counter synchronously on the calling thread. The code does
    // not retain opaque. The shared counters use only atomic operations.
    let call = unsafe { &*opaque.cast::<CounterCall<'_>>() };
    let counter = usize::try_from(index)
        .ok()
        .and_then(|index| call.counters.get(index));
    match counter {
        // Only the ordering of operations on this counter matters.
        Some(counter) => counter.fetch_add(1, Ordering::Relaxed),
        None => {
            call.invalid_index.set(true);
            0
        }
    }
}

struct Binding<T> {
    scalar: Scalar<T>,
    batch: Batch<T>,
    depends: Depends,
    n_units: usize,
    word_count: usize,
    bits_per_unit: usize,
    kind: BasisKind,
    scope: EvaluationScope,
    real: Vec<f64>,
    ints: Vec<u64>,
    counter_initials: Vec<u64>,
    counters: Vec<AtomicU64>,
    owner: Py<PyAny>,
}

struct Descriptor {
    version: u32,
    scalar_address: usize,
    batch_address: usize,
    dependency_bits: u32,
    n_units: usize,
    word_count: usize,
    basis_kind: u32,
    real_params: Vec<f64>,
    int_params: Vec<u64>,
    counter_initials: Vec<u64>,
    real_param_count: usize,
    int_param_count: usize,
    counter_count: usize,
    owner: Py<PyAny>,
}

impl<T: Default> Binding<T> {
    // SAFETY: The caller supplies entry points from the policy compiler with
    // the matching T output ABI. The buffers have the compiler's declared
    // lengths and the owner retains the executable code.
    unsafe fn from_compiler(
        py: Python<'_>,
        descriptor: Descriptor,
        evaluation_scope: &str,
        truncation: bool,
    ) -> PyResult<Self> {
        let invalid = PyValueError::new_err;
        if descriptor.version != ABI_VERSION {
            return Err(invalid("unknown compiled policy ABI version"));
        }
        if descriptor.scalar_address == 0 || descriptor.batch_address == 0 {
            return Err(invalid("compiled policy entry point address is zero"));
        }
        let depends = Depends::from_bits(descriptor.dependency_bits)
            .ok_or_else(|| invalid("unknown compiled policy dependency bits"))?;
        if !truncation && depends.contains(Depends::COEFFICIENT) {
            return Err(invalid(
                "compiled noise cannot read the coefficient magnitude",
            ));
        }
        let scope = match evaluation_scope {
            "auto" => EvaluationScope::Auto,
            "term" if !truncation => EvaluationScope::Term,
            "weight_table" if !truncation && !depends.key() => EvaluationScope::WeightTable,
            "weight_table" if !truncation => {
                return Err(invalid("weight-table noise cannot read the term key"));
            }
            _ => return Err(invalid("unsupported compiled policy evaluation scope")),
        };
        let kind = match descriptor.basis_kind {
            0 => BasisKind::Pauli,
            1 => BasisKind::Majorana,
            2 => BasisKind::Custom,
            _ => return Err(invalid("unknown compiled policy basis kind")),
        };
        let owner = descriptor.owner.bind(py);
        let owner_type = py
            .import("propaq.compiler.policy")?
            .getattr("_PolicyCode")?;
        if !owner.get_type().is(&owner_type) {
            return Err(invalid("compiled policy requires its compiler code owner"));
        }
        let owner_addresses: (usize, usize) = (
            owner.getattr("scalar")?.extract()?,
            owner.getattr("batch")?.extract()?,
        );
        let owner_geometry: (usize, usize, u32) = (
            owner.getattr("n_units")?.extract()?,
            owner.getattr("word_count")?.extract()?,
            owner.getattr("basis_kind")?.extract()?,
        );
        let owner_dependencies: u32 = owner.getattr("dependencies")?.extract()?;
        let owner_truncation: bool = owner.getattr("truncation")?.extract()?;
        let owner_counts: (usize, usize, usize) = owner.getattr("param_counts")?.extract()?;
        if owner_addresses != (descriptor.scalar_address, descriptor.batch_address)
            || owner_geometry
                != (
                    descriptor.n_units,
                    descriptor.word_count,
                    descriptor.basis_kind,
                )
            || owner_dependencies != descriptor.dependency_bits
            || owner_truncation != truncation
            || owner_counts
                != (
                    descriptor.real_param_count,
                    descriptor.int_param_count,
                    descriptor.counter_count,
                )
        {
            return Err(invalid(
                "compiled policy descriptor does not match its code owner",
            ));
        }
        let bits_per_unit: usize = owner.getattr("bits_per_unit")?.extract()?;
        let bits = descriptor
            .n_units
            .checked_mul(bits_per_unit)
            .filter(|&bits| bits <= MAX_DISPATCH_BITS)
            .ok_or_else(|| invalid("compiled policy geometry exceeds the key capacity"))?;
        if bits_per_unit == 0 || descriptor.word_count != bits.div_ceil(64).max(1) {
            return Err(invalid(
                "compiled policy word count does not match its geometry",
            ));
        }
        if descriptor.real_params.len() != descriptor.real_param_count
            || descriptor.int_params.len() != descriptor.int_param_count
            || descriptor.counter_initials.len() != descriptor.counter_count
        {
            return Err(invalid(
                "compiled policy parameter lengths do not match the descriptor",
            ));
        }
        if descriptor
            .real_params
            .iter()
            .any(|parameter| !parameter.is_finite())
        {
            return Err(invalid("compiled policy real parameters must be finite"));
        }
        if depends.contains(Depends::STATE) && descriptor.counter_initials.is_empty() {
            return Err(invalid("compiled state operations require a bound counter"));
        }
        let counters = descriptor
            .counter_initials
            .iter()
            .copied()
            .map(AtomicU64::new)
            .collect();
        // SAFETY: After the checked metadata above, the private compiler
        // caller guarantees that these are live addresses with these
        // signatures. owner is moved into the same object as the pointers.
        let (scalar, batch) = unsafe {
            (
                std::mem::transmute::<usize, Scalar<T>>(descriptor.scalar_address),
                std::mem::transmute::<usize, Batch<T>>(descriptor.batch_address),
            )
        };
        Ok(Self {
            scalar,
            batch,
            depends,
            n_units: descriptor.n_units,
            word_count: descriptor.word_count,
            bits_per_unit,
            kind,
            scope,
            real: descriptor.real_params,
            ints: descriptor.int_params,
            counter_initials: descriptor.counter_initials,
            counters,
            owner: descriptor.owner,
        })
    }

    fn validate_geometry(
        &self,
        kind: BasisKind,
        n_units: usize,
        bits_per_unit: usize,
    ) -> Result<()> {
        if (kind, n_units, bits_per_unit) != (self.kind, self.n_units, self.bits_per_unit) {
            return Err(Error::Value(
                "compiled policy geometry does not match this run".into(),
            ));
        }
        Ok(())
    }

    fn validate_view(&self, kind: BasisKind, n_units: usize, stride: usize) -> Result<()> {
        if kind != self.kind
            || n_units != self.n_units
            || (self.depends.key() && stride < self.word_count)
        {
            return Err(Error::Value(
                "compiled policy geometry does not match the term view".into(),
            ));
        }
        Ok(())
    }

    fn direct_term<'a>(&self, words: &'a [u64], weight: u32, layer: LayerContext) -> TermView<'a> {
        TermView {
            basis_kind: self.kind,
            words,
            n_units: self.n_units,
            weight,
            layer,
        }
    }

    fn direct_batch<'a>(
        &self,
        keys: &'a [u64],
        weights: &'a [u32],
        layer: LayerContext,
    ) -> Result<BatchView<'a>> {
        let stride = if keys.is_empty() && !self.depends.key() {
            0
        } else {
            self.word_count
        };
        if weights.len().checked_mul(stride) != Some(keys.len()) {
            return Err(Error::Value(
                "compiled policy batch key buffer length does not match its row count".into(),
            ));
        }
        Ok(BatchView::new(
            self.kind,
            keys,
            stride,
            weights,
            self.n_units,
            layer,
        ))
    }

    fn compute(&self, term: TermView<'_>, magnitude: f64) -> Result<T> {
        self.validate_view(term.basis_kind, term.n_units, term.words.len())?;
        let mut output = T::default();
        let call = CounterCall {
            counters: &self.counters,
            invalid_index: Cell::new(false),
        };
        // SAFETY: Validation establishes the geometry and minimum key length.
        // If the key is unused, the verified program never reads the pointer.
        // The binding retains the code and immutable parameter buffers. The
        // counter context and exclusive output remain live during this call.
        let status = unsafe {
            (self.scalar)(
                term.words.as_ptr(),
                term.weight,
                term.layer.index,
                term.layer.total,
                magnitude,
                self.real.as_ptr(),
                self.ints.as_ptr(),
                call.pointer(),
                next_counter,
                &mut output,
            )
        };
        check_status(status, &call)?;
        Ok(output)
    }

    fn compute_batch(
        &self,
        batch: &BatchView<'_>,
        magnitudes: Option<&[f64]>,
        output: &mut [T],
    ) -> Result<()> {
        self.validate_view(batch.basis_kind(), batch.n_units(), batch.stride())?;
        if output.len() != batch.len()
            || magnitudes.is_some_and(|magnitudes| magnitudes.len() != batch.len())
        {
            return Err(Error::Value(
                "compiled policy batch column lengths differ".into(),
            ));
        }
        if batch.is_empty() {
            return Ok(());
        }
        let call = CounterCall {
            counters: &self.counters,
            invalid_index: Cell::new(false),
        };
        // SAFETY: BatchView validates the key and weight lengths and the
        // checks above validate all other column lengths and the geometry.
        // Noise code does not read magnitudes. Input buffers and the counter
        // context remain live and output is exclusively borrowed. The
        // binding retains the executable code throughout the call.
        let status = unsafe {
            (self.batch)(
                batch.words().as_ptr(),
                batch.stride() as u64,
                batch.weights().as_ptr(),
                batch.len() as u64,
                batch.layer().index,
                batch.layer().total,
                magnitudes.map_or(std::ptr::null(), |column| column.as_ptr()),
                self.real.as_ptr(),
                self.ints.as_ptr(),
                call.pointer(),
                next_counter,
                output.as_mut_ptr(),
            )
        };
        check_status(status, &call)
    }

    fn state_values(&self) -> Vec<u64> {
        self.counters
            .iter()
            .map(|counter| counter.load(Ordering::Relaxed))
            .collect()
    }

    fn reset_state(&self) {
        for (counter, &initial) in self.counters.iter().zip(&self.counter_initials) {
            counter.store(initial, Ordering::Relaxed);
        }
    }
}

fn check_status(status: i32, counters: &CounterCall<'_>) -> Result<()> {
    if counters.invalid_index.get() {
        return Err(Error::Runtime(
            "compiled policy counter index is out of bounds".into(),
        ));
    }
    let message = match status {
        0 => return Ok(()),
        1 => "compiled policy table index is out of bounds",
        2 => "compiled noise factor must be finite",
        3 => "compiled policy arithmetic domain error",
        status => {
            return Err(Error::Runtime(format!(
                "compiled policy failed with status {status}"
            )))
        }
    };
    Err(Error::Runtime(message.into()))
}

/// A compiled noise model that is bound to one basis and system size.
#[pyo3_stub_gen::derive::gen_stub_pyclass]
#[pyclass(module = "propaq._rust_core", frozen)]
#[derive(Clone)]
pub struct CompiledNoisePolicy {
    inner: Arc<Binding<f64>>,
}

/// A compiled truncation predicate that is bound to one basis and system size.
#[pyo3_stub_gen::derive::gen_stub_pyclass]
#[pyclass(module = "propaq._rust_core", frozen)]
#[derive(Clone)]
pub struct CompiledTruncationPolicy {
    inner: Arc<Binding<u8>>,
}

impl CompiledNoisePolicy {
    pub(crate) fn scope(&self) -> EvaluationScope {
        self.inner.scope
    }

    pub(crate) fn validate_geometry(
        &self,
        kind: BasisKind,
        n_units: usize,
        bits_per_unit: usize,
    ) -> PyResult<()> {
        self.inner
            .validate_geometry(kind, n_units, bits_per_unit)
            .map_err(crate::error::into_py)
    }
}

macro_rules! binding_methods {
    ($class:ident, $truncation:literal) => {
        #[pyo3_stub_gen::derive::gen_stub_pymethods]
        #[pymethods]
        impl $class {
            /// Create a bound policy from compiler output.
            #[staticmethod]
            #[allow(clippy::too_many_arguments, reason = "private compiler ABI metadata")]
            fn _from_compiler(
                py: Python<'_>,
                version: u32,
                scalar_address: usize,
                batch_address: usize,
                dependency_bits: u32,
                n_units: usize,
                word_count: usize,
                basis_kind: u32,
                real_params: Vec<f64>,
                int_params: Vec<u64>,
                counter_initials: Vec<u64>,
                real_param_count: usize,
                int_param_count: usize,
                counter_count: usize,
                evaluation_scope: &str,
                owner: Py<PyAny>,
            ) -> PyResult<Self> {
                let descriptor = Descriptor {
                    version,
                    scalar_address,
                    batch_address,
                    dependency_bits,
                    n_units,
                    word_count,
                    basis_kind,
                    real_params,
                    int_params,
                    counter_initials,
                    real_param_count,
                    int_param_count,
                    counter_count,
                    owner,
                };
                // SAFETY: The only supported caller is the policy compiler.
                // It supplies the two verified entry points and their owner.
                // Direct calls with arbitrary addresses are outside the ABI.
                let inner = unsafe {
                    Binding::from_compiler(py, descriptor, evaluation_scope, $truncation)?
                };
                Ok(Self {
                    inner: Arc::new(inner),
                })
            }

            /// The inputs that the policy reads, as a bit mask.
            ///
            /// Bit 0 is the key, bit 1 is the layer, bit 2 is the state, and bit 3 is the
            /// magnitude.
            #[getter]
            fn depends(&self) -> u32 {
                self.inner.depends.bits()
            }

            /// The number of basis units.
            #[getter]
            fn n_units(&self) -> usize {
                self.inner.n_units
            }

            /// The number of 64-bit words in a key.
            #[getter]
            fn word_count(&self) -> usize {
                self.inner.word_count
            }

            /// The basis kind. 0 is Pauli, 1 is Majorana, and 2 is a custom basis.
            #[getter]
            fn basis_kind(&self) -> u32 {
                self.inner.kind.as_u32()
            }

            /// The number of key bits for each unit.
            #[getter]
            fn bits_per_unit(&self) -> usize {
                self.inner.bits_per_unit
            }

            /// The basis class of the policy.
            #[getter]
            fn basis(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
                Ok(self.inner.owner.bind(py).getattr("basis")?.unbind())
            }

            /// The evaluation scope, which is `term` or `weight_table`.
            #[getter]
            fn evaluation_scope(&self) -> &'static str {
                self.inner.scope.name()
            }

            /// The verified xDSL module of the policy.
            #[getter]
            fn ir(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
                Ok(self.inner.owner.bind(py).getattr("ir")?.unbind())
            }

            /// The generated LLVM code of the policy.
            #[getter]
            fn llvm_ir(&self, py: Python<'_>) -> PyResult<String> {
                self.inner.owner.bind(py).getattr("llvm_ir")?.extract()
            }

            /// Return the current value of each counter, in declaration order.
            fn state_values(&self) -> Vec<u64> {
                self.inner.state_values()
            }

            /// Restore the initial value of each counter.
            fn reset_state(&self) {
                self.inner.reset_state();
            }
        }
    };
}
binding_methods!(CompiledNoisePolicy, false);
binding_methods!(CompiledTruncationPolicy, true);

#[pyo3_stub_gen::derive::gen_stub_pymethods]
#[pymethods]
impl CompiledNoisePolicy {
    /// Return the factor for one term.
    ///
    /// Args:
    ///     words: The term key as 64-bit words.
    ///     weight: The weight of the term.
    ///     layer: The index of the layer.
    ///     n_layers: The total number of layers.
    ///
    /// Raises:
    ///     ValueError: If the key does not match the policy or the factor is not finite.
    #[pyo3(signature = (words, weight, layer=0, n_layers=0))]
    fn factor_term(
        &self,
        words: Vec<u64>,
        weight: u32,
        layer: u32,
        n_layers: u32,
    ) -> PyResult<f64> {
        let term = self
            .inner
            .direct_term(&words, weight, LayerContext::new(layer, n_layers));
        self.factor(term).map_err(crate::error::into_py)
    }

    /// Return the factors for a batch of terms.
    ///
    /// Args:
    ///     keys: The term keys in one flat list, with one row for each term.
    ///     weights: The weight of each term.
    ///     layer: The index of the layer.
    ///     n_layers: The total number of layers.
    ///
    /// Raises:
    ///     ValueError: If the inputs do not match the policy or a factor is not finite.
    #[pyo3(name = "factor_batch", signature = (keys, weights, layer=0, n_layers=0))]
    fn factors(
        &self,
        py: Python<'_>,
        keys: Vec<u64>,
        weights: Vec<u32>,
        layer: u32,
        n_layers: u32,
    ) -> PyResult<Vec<f64>> {
        py.detach(|| {
            let batch =
                self.inner
                    .direct_batch(&keys, &weights, LayerContext::new(layer, n_layers))?;
            let mut factors = vec![0.0; batch.len()];
            self.factor_batch(&batch, &mut factors)?;
            Ok(factors)
        })
        .map_err(crate::error::into_py)
    }
}

#[pyo3_stub_gen::derive::gen_stub_pymethods]
#[pymethods]
impl CompiledTruncationPolicy {
    /// Return whether the predicate retains one term.
    ///
    /// Args:
    ///     words: The term key as 64-bit words.
    ///     weight: The weight of the term.
    ///     magnitude: The absolute value of the coefficient.
    ///     layer: The index of the layer.
    ///     n_layers: The total number of layers.
    ///
    /// Raises:
    ///     ValueError: If the key does not match the policy.
    #[pyo3(signature = (words, weight, magnitude, layer=0, n_layers=0))]
    fn keep_term(
        &self,
        words: Vec<u64>,
        weight: u32,
        magnitude: f64,
        layer: u32,
        n_layers: u32,
    ) -> PyResult<bool> {
        let term = self
            .inner
            .direct_term(&words, weight, LayerContext::new(layer, n_layers));
        self.keep(term, magnitude).map_err(crate::error::into_py)
    }

    /// Return whether the predicate retains each term of a batch.
    ///
    /// Args:
    ///     keys: The term keys in one flat list, with one row for each term.
    ///     weights: The weight of each term.
    ///     magnitudes: The absolute value of each coefficient.
    ///     layer: The index of the layer.
    ///     n_layers: The total number of layers.
    ///
    /// Raises:
    ///     ValueError: If the inputs do not match the policy.
    #[pyo3(name = "keep_batch", signature = (keys, weights, magnitudes, layer=0, n_layers=0))]
    fn decisions(
        &self,
        py: Python<'_>,
        keys: Vec<u64>,
        weights: Vec<u32>,
        magnitudes: Vec<f64>,
        layer: u32,
        n_layers: u32,
    ) -> PyResult<Vec<bool>> {
        py.detach(|| {
            let batch =
                self.inner
                    .direct_batch(&keys, &weights, LayerContext::new(layer, n_layers))?;
            let mut decisions = vec![0; batch.len()];
            self.keep_batch(&batch, &magnitudes, &mut decisions)?;
            Ok(decisions.into_iter().map(|flag| flag != 0).collect())
        })
        .map_err(crate::error::into_py)
    }
}

impl NoiseKernel for CompiledNoisePolicy {
    fn depends(&self) -> Depends {
        self.inner.depends
    }

    fn factor(&self, term: TermView<'_>) -> Result<f64> {
        self.inner.compute(term, 0.0)
    }

    fn factor_batch(&self, batch: &BatchView<'_>, out: &mut [f64]) -> Result<()> {
        self.inner.compute_batch(batch, None, out)
    }
}

impl TruncationKernel for CompiledTruncationPolicy {
    fn depends(&self) -> Depends {
        self.inner.depends
    }

    fn validate_geometry(
        &self,
        kind: BasisKind,
        n_units: usize,
        bits_per_unit: usize,
    ) -> Result<()> {
        self.inner.validate_geometry(kind, n_units, bits_per_unit)
    }

    fn keep(&self, term: TermView<'_>, magnitude: f64) -> Result<bool> {
        Ok(self.inner.compute(term, magnitude)? != 0)
    }

    fn keep_batch(&self, batch: &BatchView<'_>, magnitudes: &[f64], out: &mut [u8]) -> Result<()> {
        self.inner.compute_batch(batch, Some(magnitudes), out)
    }
}
