//! Built-in damping models and Python noise hooks.

use std::collections::HashMap;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

/// Exponential damping by term weight.
///
/// The model multiplies a term of weight \(w\) by \(\exp(-\gamma w)\), where
/// \(\gamma\) is the damping rate. The active basis defines the weight.
#[pyo3_stub_gen::derive::gen_stub_pyclass]
#[pyclass(subclass, module = "propaq._rust_core")]
#[derive(Clone)]
pub struct UniformNoiseModel {
    /// The damping rate \(\gamma\) for each unit of weight.
    #[pyo3(get, set)]
    pub damping: f64,
}

#[pyo3_stub_gen::derive::gen_stub_pymethods]
#[pymethods]
impl UniformNoiseModel {
    /// Create a uniform noise model.
    ///
    /// Args:
    ///     damping: The damping rate \(\gamma\) for each unit of weight.
    #[new]
    fn new(damping: f64) -> Self {
        UniformNoiseModel { damping }
    }

    /// Return the factor \(\exp(-\gamma w)\) for a term weight.
    ///
    /// Args:
    ///     term_weight: The weight \(w\) of the term.
    ///     active_modes: An unused argument of the noise model interface.
    // `active_modes` is unused by uniform damping but is part of the documented
    // noise-model interface, and pyo3 exposes the parameter name to Python, so
    // renaming it would break `damping_factor(w, active_modes=0)`.
    #[allow(
        unused_variables,
        reason = "active_modes is part of the Python noise-model signature and renaming it breaks keyword callers"
    )]
    fn damping_factor(&self, term_weight: u32, active_modes: u32) -> f64 {
        (-self.damping * term_weight as f64).exp()
    }

    /// Apply the damping to all terms of a term sum in place.
    ///
    /// Args:
    ///     term_sum: The `PauliTermSum` or `MajoranaTermSum` to damp.
    fn apply_noise(&self, py: Python<'_>, term_sum: &Bound<'_, PyAny>) -> PyResult<()> {
        term_sum.call_method1("apply_damping", (self.clone().into_pyobject(py)?, 0u32))?;
        Ok(())
    }
}

/// The base class for a noise model with a Python hook.
///
/// Define `damping_factor` or `damping_factor_term` in a subclass.
#[pyo3_stub_gen::derive::gen_stub_pyclass]
#[pyclass(subclass, module = "propaq._rust_core")]
pub struct GateNoiseModel;

#[pyo3_stub_gen::derive::gen_stub_pymethods]
#[pymethods]
impl GateNoiseModel {
    /// Create the base object and ignore all arguments.
    ///
    /// A subclass can therefore define its own `__init__` arguments.
    #[new]
    #[pyo3(signature = (*_args, **_kwargs))]
    fn new(_args: &Bound<'_, PyTuple>, _kwargs: Option<&Bound<'_, PyDict>>) -> Self {
        GateNoiseModel
    }

    /// Return the damping factor for a term weight.
    ///
    /// A subclass must override this method or define `damping_factor_term`.
    ///
    /// Args:
    ///     _term_weight: The weight of the term.
    ///     _active_modes: A reserved argument. Propagators pass 0.
    ///
    /// Raises:
    ///     NotImplementedError: If the subclass does not override this method.
    // Override this in subclasses
    fn damping_factor(&self, _term_weight: u32, _active_modes: u32) -> PyResult<f64> {
        Err(not_overridden("damping_factor"))
    }

    // We don't need to scaffold `damping_factor_term` because its existence
    // determines if the model is key-aware or not.
}

fn not_overridden(method: &str) -> PyErr {
    pyo3::exceptions::PyNotImplementedError::new_err(format!(
        "GateNoiseModel.{method} must be overridden by a subclass"
    ))
}

pub use propaq_core::policy::noise::{KeyTable, KeyedFactors};

/// A noise model that selects each factor by the noise key of a term.
///
/// The `noise_key` method of the basis computes the key. The model maps each key to a
/// factor. A key without an entry has the `default` factor.
#[pyo3_stub_gen::derive::gen_stub_pyclass]
#[pyclass(subclass, module = "propaq._rust_core")]
#[derive(Clone)]
pub struct KeyedNoiseModel {
    entries: Vec<(i64, Vec<f64>)>,
    /// The factor of a noise key that has no entry.
    #[pyo3(get)]
    pub default: f64,
}

fn factor_list(value: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    let list: Vec<f64> = match value.extract::<f64>() {
        Ok(x) => vec![x],
        Err(_) => value.extract()?,
    };
    if list.is_empty() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "a factor list must not be empty",
        ));
    }
    Ok(list)
}

#[pyo3_stub_gen::derive::gen_stub_pymethods]
#[pymethods]
impl KeyedNoiseModel {
    /// Create a noise model from a mapping of factors.
    ///
    /// A factor is a number or a list with one number for each layer. Layer 0 is the
    /// first layer that acts on the observable. If the list is shorter than the circuit,
    /// its last entry repeats.
    ///
    /// Args:
    ///     factors: The mapping from integer noise keys to factors.
    ///     default: The factor of a key that has no entry.
    ///
    /// Raises:
    ///     ValueError: If a factor list is empty.
    #[new]
    #[pyo3(signature = (factors, default=1.0))]
    fn new(factors: &Bound<'_, PyDict>, default: f64) -> PyResult<Self> {
        Self::from_dict(factors, default)
    }

    /// The mapping from each key to its list of factors for the layers.
    #[getter]
    fn factors(&self) -> HashMap<i64, Vec<f64>> {
        self.entries.iter().cloned().collect()
    }

    /// Return the factor of a noise key in one layer.
    ///
    /// Args:
    ///     key: The noise key.
    ///     layer: The index of the layer.
    #[pyo3(signature = (key, layer=0))]
    fn factor(&self, key: i64, layer: usize) -> f64 {
        self.table_for(layer).get(key)
    }

    fn __repr__(&self) -> String {
        format!(
            "KeyedNoiseModel({} keys, default={})",
            self.entries.len(),
            self.default
        )
    }
}

impl KeyedNoiseModel {
    /// Copy the sorted key-to-layer-factor mapping.
    pub fn entries(&self) -> Vec<(i64, Vec<f64>)> {
        self.entries.clone()
    }

    /// Read `{key: factor or [factor per layer]}`.
    pub fn from_dict(factors: &Bound<'_, PyDict>, default: f64) -> PyResult<Self> {
        let mut entries = Vec::with_capacity(factors.len());
        for (k, v) in factors.iter() {
            entries.push((k.extract::<i64>()?, factor_list(&v)?));
        }
        entries.sort_by_key(|e| e.0);
        Ok(KeyedNoiseModel { entries, default })
    }

    /// Resolve factors for a layer, repeating each key's last factor as needed.
    pub fn table_for(&self, layer: usize) -> KeyTable {
        self.resolved().table_for(layer)
    }

    /// Copy the factors into the engine's validated representation.
    pub fn resolved(&self) -> KeyedFactors {
        KeyedFactors::try_new(self.entries.clone(), self.default)
            .expect("from_dict sorts unique dictionary keys and rejects empty factor lists")
    }
}
