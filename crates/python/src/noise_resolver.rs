//! Resolve noise models into the form the engine applies.

use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::compiled_policy::{CompiledNoisePolicy, EvaluationScope};
use crate::noise::{KeyedNoiseModel, UniformNoiseModel};
use propaq_core::algebra::basis::BasisKind;
use propaq_core::policy::term_kernel::{Depends, LayerContext, NoiseKernel};

/// The method a Python model defines to opt into per-term, key-aware damping.
pub const PYTHON_TERM_HOOK: &str = "damping_factor_term";

pub use propaq_core::policy::noise_resolver::{retabulate, NoiseTable, ResolvedNoise};

/// Resolve noise for a general-action basis without a fixed weight table.
///
/// # Errors
///
/// Returns a Python exception for an invalid model or a failed factor hook.
pub fn resolve_action_noise(
    model: Option<&Bound<'_, PyAny>>,
    max_weight: usize,
    kind: BasisKind,
    bits_per_unit: usize,
) -> PyResult<Option<ResolvedNoise>> {
    let Some(model) = model else { return Ok(None) };
    if let Ok(rate) = model.extract::<f64>() {
        return Ok(Some(ResolvedNoise::UniformRate(rate)));
    }
    if let Ok(uniform) = model.extract::<PyRef<UniformNoiseModel>>() {
        return Ok(Some(ResolvedNoise::UniformRate(uniform.damping)));
    }
    if let Ok(compiled) = model.extract::<PyRef<CompiledNoisePolicy>>() {
        return resolve_compiled(&compiled, max_weight, kind, bits_per_unit, false).map(Some);
    }
    if let Ok(dict) = model.cast::<PyDict>() {
        let resolved = resolve_noise_dict(dict, max_weight)?;
        if let Some(rate) = dict.get_item("damping")? {
            return Ok(Some(ResolvedNoise::UniformRate(rate.extract()?)));
        }
        return Ok(resolved);
    }
    if !model.hasattr(PYTHON_TERM_HOOK)? && model.hasattr("damping_factor")? {
        return Ok(Some(python_weight(model.clone().unbind())));
    }
    resolve_noise(Some(model), max_weight, kind, bits_per_unit)
}

fn uniform_table(damping: f64, max_weight: usize) -> ResolvedNoise {
    ResolvedNoise::WeightTable(
        (0..=max_weight)
            .map(|w| (-damping * w as f64).exp())
            .collect(),
    )
}

/// Reads the dict form of a noise setting.
fn resolve_noise_dict(
    dict: &Bound<'_, PyDict>,
    max_weight: usize,
) -> PyResult<Option<ResolvedNoise>> {
    let bad = |m: String| pyo3::exceptions::PyValueError::new_err(m);
    for (k, _) in dict.iter() {
        let k: String = k.extract()?;
        if !matches!(k.as_str(), "damping" | "key_factors" | "default" | "action") {
            return Err(bad(format!(
                "unknown noise setting {k:?}; use \"damping\", \"action\", or \"key_factors\" with \"default\""
            )));
        }
    }
    if let Some(strength) = dict.get_item("action")? {
        if dict.len() != 1 {
            return Err(bad(
                "give the noise action without damping or key factors".into()
            ));
        }
        let strength: f64 = strength.extract()?;
        if !strength.is_finite() {
            return Err(bad("noise action strength must be finite".into()));
        }
        return Ok(Some(ResolvedNoise::BasisAction(strength)));
    }
    match (dict.get_item("damping")?, dict.get_item("key_factors")?) {
        (Some(_), Some(_)) => Err(bad(
            "give either \"damping\" or \"key_factors\", not both".into()
        )),
        (Some(d), None) => Ok(Some(uniform_table(d.extract()?, max_weight))),
        (None, Some(f)) => {
            let f = f
                .cast_into::<PyDict>()
                .map_err(|_| bad("\"key_factors\" must be a dict".into()))?;
            let default = dict.get_item("default")?.map_or(Ok(1.0), |d| d.extract())?;
            let model = KeyedNoiseModel::from_dict(&f, default)?;
            Ok(Some(ResolvedNoise::KeyTable(model.resolved())))
        }
        (None, None) => Ok(None),
    }
}

/// Resolves `model` into the form the engine applies, or `None` when there is
/// no model.
pub fn resolve_noise(
    model: Option<&Bound<'_, PyAny>>,
    max_weight: usize,
    basis_kind: BasisKind,
    bits_per_unit: usize,
) -> PyResult<Option<ResolvedNoise>> {
    let Some(model) = model else {
        return Ok(None);
    };

    // Plain data uses a number for uniform damping. A dict has the form
    // `{"damping": rate}` or `{"key_factors": {key: factor}, "default": factor}`.
    if let Ok(rate) = model.extract::<f64>() {
        return Ok(Some(uniform_table(rate, max_weight)));
    }
    if let Ok(dict) = model.cast::<PyDict>() {
        return resolve_noise_dict(dict, max_weight);
    }

    if let Ok(uniform) = model.extract::<PyRef<UniformNoiseModel>>() {
        return Ok(Some(uniform_table(uniform.damping, max_weight)));
    }
    if let Ok(keyed) = model.extract::<PyRef<KeyedNoiseModel>>() {
        return Ok(Some(ResolvedNoise::KeyTable(keyed.resolved())));
    }

    if let Ok(compiled) = model.extract::<PyRef<CompiledNoisePolicy>>() {
        return resolve_compiled(&compiled, max_weight, basis_kind, bits_per_unit, true).map(Some);
    }

    // A GateNoiseModel subclass (or any other custom Python noise object)
    // defines its damping hooks directly on itself.
    if model.hasattr(PYTHON_TERM_HOOK)? {
        return Ok(Some(python_term(
            model.clone().unbind(),
            basis_kind,
            max_weight,
        )));
    }

    let mut table = Vec::with_capacity(max_weight + 1);
    for w in 0..=max_weight {
        table.push(
            model
                .call_method1("damping_factor", (w as u32, 0u32))?
                .extract()?,
        );
    }
    Ok(Some(ResolvedNoise::WeightTable(table)))
}

fn resolve_compiled(
    policy: &CompiledNoisePolicy,
    n_units: usize,
    kind: BasisKind,
    bits_per_unit: usize,
    bounded_weight: bool,
) -> PyResult<ResolvedNoise> {
    policy.validate_geometry(kind, n_units, bits_per_unit)?;
    let scope = policy.scope();
    if scope == EvaluationScope::WeightTable && !bounded_weight {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "weight-table noise requires a proven weight bound",
        ));
    }
    let depends = NoiseKernel::depends(policy);
    let stateful = depends.contains(Depends::STATE);
    if scope == EvaluationScope::Term
        || !bounded_weight
        || depends.key()
        || (stateful && scope == EvaluationScope::Auto)
    {
        return Ok(ResolvedNoise::TermKernel(Arc::new(policy.clone())));
    }
    if depends.layer() {
        return Ok(ResolvedNoise::LayeredWeightTable(Arc::new(policy.clone())));
    }
    let mut table = NoiseTable::new();
    retabulate(policy, kind, n_units, LayerContext::default(), &mut table)
        .map_err(crate::error::into_py)?;
    Ok(ResolvedNoise::CompiledWeightTable(table))
}

fn python_weight(model: Py<PyAny>) -> ResolvedNoise {
    ResolvedNoise::WeightCallback(Arc::new(move |weight| {
        Python::attach(|py| {
            model
                .bind(py)
                .call_method1("damping_factor", (weight, 0u32))?
                .extract()
        })
        .map_err(crate::error::external)
    }))
}
fn python_term(model: Py<PyAny>, kind: BasisKind, n_units: usize) -> ResolvedNoise {
    ResolvedNoise::TermCallback(Arc::new(move |words, weight| {
        Python::attach(|py| {
            model
                .bind(py)
                .call_method1(
                    PYTHON_TERM_HOOK,
                    (kind.as_u32(), words.to_vec(), n_units, weight),
                )?
                .extract()
        })
        .map_err(crate::error::external)
    }))
}
