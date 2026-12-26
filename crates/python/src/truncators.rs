//!
//! Truncation policy for composable truncators used by propagators. The flat
//! config they resolve into, and the legacy single-policy `TruncationPolicy`
//! that decomposes into them.
//!
use pyo3::prelude::*;

use crate::compiled_policy::CompiledTruncationPolicy;

/// Limit the grade of parameter-dependent scalar contributions in a surrogate build.
///
/// Constants have grade zero. Parameter-dependent factors such as sine and cosine
/// have grade one. Multiplication adds grades. This is not a physical Fourier frequency.
#[pyo3_stub_gen::derive::gen_stub_pyclass]
#[pyclass(subclass, module = "propaq._rust_core")]
#[derive(Clone)]
pub struct FrequencyTruncator {
    /// The largest retained scalar-factor grade, or None for no limit.
    #[pyo3(get, set)]
    pub frequency: Option<usize>,
}

#[pyo3_stub_gen::derive::gen_stub_pymethods]
#[pymethods]
impl FrequencyTruncator {
    /// Create a scalar-factor grade limit for a surrogate build.
    ///
    /// Args:
    ///     frequency: The largest retained scalar-factor grade, or None for no limit.
    #[new]
    #[pyo3(signature = (frequency=None))]
    pub fn new(frequency: Option<usize>) -> Self {
        FrequencyTruncator { frequency }
    }
    fn __repr__(&self) -> String {
        format!(
            "FrequencyTruncator(frequency={})",
            self.frequency
                .map_or_else(|| "None".to_string(), |v| v.to_string()),
        )
    }
}

/// Remove contributions with a small coefficient magnitude.
///
/// The limit applies after equal terms combine.
#[pyo3_stub_gen::derive::gen_stub_pyclass]
#[pyclass(subclass, module = "propaq._rust_core")]
#[derive(Clone)]
pub struct CoefficientTruncator {
    /// The smallest retained magnitude, or None for no limit.
    #[pyo3(get, set)]
    pub coefficient: Option<f64>,
}

#[pyo3_stub_gen::derive::gen_stub_pymethods]
#[pymethods]
impl CoefficientTruncator {
    /// Create a coefficient limit.
    ///
    /// Args:
    ///     coefficient: The smallest retained magnitude, or None for no limit.
    #[new]
    #[pyo3(signature = (coefficient=None))]
    pub fn new(coefficient: Option<f64>) -> Self {
        CoefficientTruncator { coefficient }
    }
    fn __repr__(&self) -> String {
        format!(
            "CoefficientTruncator(coefficient={})",
            self.coefficient
                .map_or_else(|| "None".to_string(), |v| v.to_string()),
        )
    }
}

/// Remove terms whose basis-defined weight is larger than `weight`.
///
/// This truncator applies to numerical and surrogate propagators. A weight limit
/// gives no general bound on the error of the expectation value.
#[pyo3_stub_gen::derive::gen_stub_pyclass]
#[pyclass(subclass, module = "propaq._rust_core")]
#[derive(Clone)]
pub struct WeightTruncator {
    /// The largest retained weight, or None for no limit.
    #[pyo3(get, set)]
    pub weight: Option<u32>,
}

#[pyo3_stub_gen::derive::gen_stub_pymethods]
#[pymethods]
impl WeightTruncator {
    /// Create a weight limit.
    ///
    /// Args:
    ///     weight: The largest retained weight, or None for no limit.
    #[new]
    #[pyo3(signature = (weight=None))]
    pub fn new(weight: Option<u32>) -> Self {
        WeightTruncator { weight }
    }
    fn __repr__(&self) -> String {
        format!(
            "WeightTruncator(weight={})",
            self.weight
                .map_or_else(|| "None".to_string(), |v| v.to_string()),
        )
    }
}

/// Set the live-term threshold that activates lossy truncation.
///
/// Below the threshold, lossy truncators are inactive. A truncation pass can
/// reduce the count below the threshold. Merging and cancellation can also reduce it.
#[pyo3_stub_gen::derive::gen_stub_pyclass]
#[pyclass(subclass, module = "propaq._rust_core")]
#[derive(Clone)]
pub struct TermBudget {
    /// The activation threshold for lossy truncation, or None for no threshold.
    #[pyo3(get, set)]
    pub min_terms: Option<usize>,
}

#[pyo3_stub_gen::derive::gen_stub_pymethods]
#[pymethods]
impl TermBudget {
    /// Create an activation threshold for lossy truncation.
    ///
    /// Args:
    ///     min_terms: The activation threshold for lossy truncation, or None for no threshold.
    #[new]
    #[pyo3(signature = (min_terms=None))]
    pub fn new(min_terms: Option<usize>) -> Self {
        TermBudget { min_terms }
    }
    fn __repr__(&self) -> String {
        let f = |v: Option<usize>| v.map_or_else(|| "None".to_string(), |x| x.to_string());
        format!("TermBudget(min_terms={})", f(self.min_terms))
    }
}

/// Simplify scalar expressions without loss in a surrogate build.
///
/// Share equivalent scalar subexpressions and apply value-preserving rewrites.
#[pyo3_stub_gen::derive::gen_stub_pyclass]
#[pyclass(subclass, module = "propaq._rust_core")]
#[derive(Clone)]
pub struct Simplify {
    /// Whether the surrogate build simplifies its coefficients.
    #[pyo3(get, set)]
    pub enabled: bool,
}

#[pyo3_stub_gen::derive::gen_stub_pymethods]
#[pymethods]
impl Simplify {
    /// Create the simplification switch.
    ///
    /// Args:
    ///     enabled: Whether the surrogate build simplifies its coefficients.
    #[new]
    #[pyo3(signature = (enabled=true))]
    pub fn new(enabled: bool) -> Self {
        Simplify { enabled }
    }
    fn __repr__(&self) -> String {
        format!("Simplify(enabled={})", self.enabled)
    }
}

/// One operation in a resolved truncation pipeline.
#[derive(Clone, FromPyObject)]
pub enum Truncator {
    /// A scalar-factor grade limit.
    Frequency(FrequencyTruncator),
    /// A coefficient magnitude limit.
    Coefficient(CoefficientTruncator),
    /// A basis-weight limit.
    Weight(WeightTruncator),
    /// An activation threshold for lossy truncation.
    TermBudget(TermBudget),
    /// Lossless symbolic simplification.
    Simplify(Simplify),
    /// A bound compiled truncation predicate.
    Compiled(CompiledTruncationPolicy),
}

impl Truncator {
    /// Create a Python wrapper that retains the policy and its executable owner.
    pub fn to_object(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        use pyo3::IntoPyObjectExt;
        match self {
            Truncator::Frequency(t) => t.clone().into_py_any(py),
            Truncator::Coefficient(t) => t.clone().into_py_any(py),
            Truncator::Weight(t) => t.clone().into_py_any(py),
            Truncator::TermBudget(t) => t.clone().into_py_any(py),
            Truncator::Simplify(t) => t.clone().into_py_any(py),
            Truncator::Compiled(t) => t.clone().into_py_any(py),
        }
    }

    /// Whether this operation requires symbolic propagation.
    pub fn is_surrogate_only(&self) -> bool {
        matches!(self, Truncator::Frequency(_) | Truncator::Simplify(_))
    }

    /// Whether this operation requires numerical propagation.
    pub fn is_numerical_only(&self) -> bool {
        matches!(self, Truncator::Compiled(_))
    }
}

/// Reject symbolic-only operations for a numerical propagator.
///
/// # Errors
///
/// Returns `ValueError` if the pipeline contains a symbolic-only operation.
pub fn reject_surrogate_only(truncators: &[Truncator]) -> PyResult<()> {
    if truncators.iter().any(Truncator::is_surrogate_only) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "FrequencyTruncator/Simplify only apply to surrogate propagation, \
             use WeightTruncator / CoefficientTruncator / TermBudget with the numerical propagator",
        ));
    }
    Ok(())
}

/// Reject numerical-only operations for a symbolic propagator.
///
/// # Errors
///
/// Returns `ValueError` if the pipeline contains a numerical-only operation.
pub fn reject_numerical_only(truncators: &[Truncator]) -> PyResult<()> {
    if truncators.iter().any(Truncator::is_numerical_only) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "compiled truncation predicates require numerical coefficients",
        ));
    }
    Ok(())
}

pub use propaq_core::policy::truncation::ResolvedConfig;

/// Collapse a truncator pipeline into a flat config.
pub fn resolve_config(truncators: &[Truncator]) -> ResolvedConfig {
    let mut r = ResolvedConfig::default();
    for t in truncators {
        match t {
            Truncator::Frequency(x) => r.frequency = x.frequency,
            Truncator::Coefficient(x) => r.coefficient = x.coefficient,
            Truncator::Weight(x) => r.weight = x.weight,
            Truncator::TermBudget(x) => r.min_terms = x.min_terms,
            Truncator::Simplify(x) => r.simplify = x.enabled,
            Truncator::Compiled(x) => r.compiled = Some(std::sync::Arc::new(x.clone())),
        }
    }
    r
}

/// A combined policy with weight and coefficient limits and a truncation activation threshold.
///
/// The activation threshold does not guarantee a minimum retained term count.
///
/// New code can use a list of truncators instead.
#[pyo3_stub_gen::derive::gen_stub_pyclass]
#[pyclass(subclass, module = "propaq._rust_core")]
#[derive(Clone)]
pub struct TruncationPolicy {
    /// The largest retained weight, or None for no limit.
    #[pyo3(get, set)]
    pub weight_cutoff: Option<u32>,
    /// The smallest retained coefficient magnitude.
    #[pyo3(get, set)]
    pub coeff_cutoff: f64,
    /// The activation threshold for lossy truncation, or None for no threshold.
    #[pyo3(get, set)]
    pub min_terms: Option<usize>,
}

#[pyo3_stub_gen::derive::gen_stub_pymethods]
#[pymethods]
impl TruncationPolicy {
    /// Create the combined policy.
    ///
    /// Args:
    ///     weight_cutoff: The largest retained weight, or None for no limit.
    ///     coeff_cutoff: The smallest retained coefficient magnitude.
    ///     min_terms: The activation threshold for lossy truncation, or None for no threshold.
    #[new]
    #[pyo3(signature = (weight_cutoff=None, coeff_cutoff=0.0, min_terms=None))]
    fn new(weight_cutoff: Option<u32>, coeff_cutoff: f64, min_terms: Option<usize>) -> Self {
        TruncationPolicy {
            weight_cutoff,
            coeff_cutoff,
            min_terms,
        }
    }

    /// Return whether the limits remove a term.
    ///
    /// Args:
    ///     weight: The weight of the term.
    ///     abs_coeff: The magnitude of the coefficient.
    fn should_truncate(&self, weight: u32, abs_coeff: f64) -> bool {
        self.weight_cutoff.is_some_and(|wc| weight > wc) || abs_coeff < self.coeff_cutoff
    }
}

impl TruncationPolicy {
    /// Decompose the legacy single-policy form into the composable
    /// truncator list the propagators run internally.
    ///
    /// `weight_cutoff` maps to `WeightTruncator`, a positive `coeff_cutoff`
    /// maps to `CoefficientTruncator`, and `min_terms` maps to `TermBudget`.
    pub fn decompose(&self) -> Vec<crate::truncators::Truncator> {
        use crate::truncators::{CoefficientTruncator, TermBudget, Truncator, WeightTruncator};
        let mut ops = Vec::new();
        if let Some(weight) = self.weight_cutoff {
            ops.push(Truncator::Weight(WeightTruncator {
                weight: Some(weight),
            }));
        }
        if self.coeff_cutoff > 0.0 {
            ops.push(Truncator::Coefficient(CoefficientTruncator {
                coefficient: Some(self.coeff_cutoff),
            }));
        }
        if self.min_terms.is_some() {
            ops.push(Truncator::TermBudget(TermBudget {
                min_terms: self.min_terms,
            }));
        }
        ops
    }
}

/// Reads plain-data truncation settings. The supported keys are `frequency`, `weight`, `coefficient`, and `min_terms`. The names of
/// `TruncationPolicy` (`weight_cutoff`, `coeff_cutoff`) also work.
/// A value of `None` leaves that cutoff off.
fn truncators_from_dict(dict: &Bound<'_, pyo3::types::PyDict>) -> PyResult<Vec<Truncator>> {
    let mut ops = Vec::new();
    for (k, v) in dict.iter() {
        let name: String = k.extract()?;
        if v.is_none() {
            continue;
        }
        match name.as_str() {
            "frequency" | "max_frequency" => ops.push(Truncator::Frequency(FrequencyTruncator {
                frequency: Some(v.extract()?),
            })),
            "weight" | "weight_cutoff" => ops.push(Truncator::Weight(WeightTruncator {
                weight: Some(v.extract()?),
            })),
            "coefficient" | "coeff_cutoff" => {
                ops.push(Truncator::Coefficient(CoefficientTruncator {
                    coefficient: Some(v.extract()?),
                }))
            }
            "min_terms" => ops.push(Truncator::TermBudget(TermBudget {
                min_terms: Some(v.extract()?),
            })),
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "unknown truncation setting {name:?}; use frequency, weight, coefficient or min_terms"
                )));
            }
        }
    }
    Ok(ops)
}

/// Resolve the flexible `truncation` constructor argument into a truncator list.
///
/// Recognizes lists and single truncators, legacy policies, and `None`.
pub fn resolve_truncation(truncation: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<Truncator>> {
    let Some(obj) = truncation else {
        return Ok(Vec::new());
    };
    if let Ok(dict) = obj.cast::<pyo3::types::PyDict>() {
        return truncators_from_dict(dict);
    }
    if let Ok(legacy) = obj.extract::<PyRef<TruncationPolicy>>() {
        return Ok(legacy.decompose());
    }
    #[cfg(feature = "surrogate")]
    if let Ok(legacy) = obj.extract::<PyRef<crate::surrogate::FrequencyTruncationPolicy>>() {
        return Ok(legacy.decompose());
    }
    if let Ok(ops) = obj.extract::<Vec<Truncator>>() {
        return Ok(ops);
    }
    if let Ok(one) = obj.extract::<Truncator>() {
        return Ok(vec![one]);
    }
    Err(pyo3::exceptions::PyTypeError::new_err(
        "truncation must be a truncator (FrequencyTruncator/CoefficientTruncator/\
         WeightTruncator/TermBudget/Simplify/CompiledTruncationPolicy), a list of truncators, a \
         TruncationPolicy, or None",
    ))
}

#[cfg(test)]
#[path = "../tests/unit/truncators.rs"]
mod tests;
