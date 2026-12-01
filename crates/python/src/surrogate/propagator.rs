//!
//! impl for the surrogate/symbolic propagator! This uses the same
//! partitioned engine as the numerical propagators, with a symbolic
//! coefficient type.
//!
use std::fs::OpenOptions;
use std::io::{BufWriter, Write};
use std::marker::PhantomData;
use std::sync::Arc;

use pyo3::prelude::*;

use crate::codec::BasisCodec;
use crate::progress::Progress;
use propaq_core::algebra::bitset::Bitset;
use propaq_core::algebra::traits::AbstractTerm;
use propaq_core::storage::terms::TermBasis;

use super::truncation::FrequencyTruncationPolicy;
use crate::truncators::{resolve_config, resolve_truncation as core_resolve_truncation, Truncator};
use propaq_surrogate::build::{build, BuildOutput};
use propaq_surrogate::model::SurrogateModel;
use propaq_surrogate::SymbolicCoeff;

pub fn resolve_truncation(truncation: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<Truncator>> {
    if let Some(obj) = truncation {
        if let Ok(legacy) = obj.extract::<PyRef<FrequencyTruncationPolicy>>() {
            return Ok(legacy.decompose());
        }
    }
    core_resolve_truncation(truncation)
}

/// Configuration for a surrogate build.
pub struct SurrogatePropagator<B: TermBasis> {
    config: crate::run_config::RunConfig,
    _marker: PhantomData<B>,
}
impl<B: TermBasis> std::ops::Deref for SurrogatePropagator<B> {
    type Target = crate::run_config::RunConfig;
    fn deref(&self) -> &Self::Target {
        &self.config
    }
}
impl<B: TermBasis> std::ops::DerefMut for SurrogatePropagator<B> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.config
    }
}
impl<B: TermBasis> SurrogatePropagator<B> {
    pub fn new(
        truncators: Vec<Truncator>,
        n_threads: Option<usize>,
        logger: Option<Py<PyAny>>,
        progress_bar: bool,
        progress_every: usize,
    ) -> PyResult<Self> {
        Ok(Self {
            config: crate::run_config::RunConfig::new(
                None,
                truncators,
                n_threads,
                logger,
                false,
                progress_bar,
                progress_every,
            )?,
            _marker: PhantomData,
        })
    }
}

impl<B: BasisCodec> SurrogatePropagator<B>
where
    B::Term: AbstractTerm,
{
    /// Builds a surrogate model on the core run loop.
    ///
    /// `terms` is the observable and `n_units` is its size in the basis's own
    /// units (for example modes). The engine runs with `B::Alg`, the algebra
    /// of the basis.
    pub fn build_model(
        &self,
        py: Python<'_>,
        terms: &[(B::Term, f64)],
        n_units: usize,
        circuit: &Bound<'_, PyAny>,
        initial_state: &Bitset,
    ) -> PyResult<SurrogateModel> {
        use pyo3::exceptions::PyValueError;
        propaq_surrogate::build::check_supported::<B::Alg>().map_err(crate::error::into_py)?;
        let n_params: usize = circuit.getattr("n_params")?.extract()?;
        let engine_units = B::engine_units(n_units)
            .filter(|u| *u <= B::MAX_UNITS)
            .ok_or_else(|| {
                PyValueError::new_err(format!(
                    "propaq: {} {} exceeds the engine's maximum of {}",
                    n_units,
                    B::UNIT_NAME,
                    B::MAX_UNITS
                ))
            })?;
        let layers = crate::lowering::extract_layers::<B, SymbolicCoeff>(py, circuit)?;
        let obs: Vec<(Vec<u64>, f64)> = terms.iter().map(|(t, c)| (B::to_words(t), *c)).collect();
        let cfg = resolve_config(&self.truncators);
        let pool = Arc::clone(&self.pool);
        let partitions = pool.current_num_threads().max(1);
        let total_gates = layers.iter().map(Vec::len).sum();
        let progress = Progress::new(py, self.progress_bar, total_gates, self.progress_every)?;
        let out = py.detach(|| {
            pool.install(|| {
                build::<B::Alg>(
                    &obs,
                    &layers,
                    engine_units,
                    engine_units * B::BITS_PER_UNIT,
                    partitions,
                    &cfg,
                    initial_state.as_words(),
                    n_params,
                    progress
                        .as_ref()
                        .map(|p| p as &dyn propaq_core::engine::progress::Progress),
                )
            })
        });
        if let Some(p) = progress.as_ref() {
            p.close();
        }
        let BuildOutput {
            model,
            gates,
            merges,
            phases,
        } = out.map_err(crate::error::into_py)?.ok_or_else(|| {
            PyValueError::new_err(format!(
                "propaq: {} {} exceeds the engine's maximum of {}",
                n_units,
                B::UNIT_NAME,
                B::MAX_UNITS
            ))
        })?;
        write_merge_log(
            self.log_filename.as_deref(),
            self.log_every,
            &gates,
            &merges,
            &phases,
        )?;
        Ok(model)
    }
}

/// Replays the build's collected gate and merge records into the verbose log.
pub(crate) fn write_merge_log(
    log_filename: Option<&str>,
    log_every: usize,
    gates: &[propaq_surrogate::build::GateRecord],
    merges: &[propaq_surrogate::build::MergeRecord],
    phases: &propaq_core::engine::distributed::PhaseStats,
) -> PyResult<()> {
    let Some(filename) = log_filename else {
        return Ok(());
    };
    let f = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(filename)
        .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
    let mut log = BufWriter::new(f);
    let log = &mut log;
    let every = log_every.max(1);
    for g in gates.iter().filter(|g| g.gate_idx % every == 0) {
        let qki = g
            .qiskit_gate_idx
            .map_or_else(|| "null".to_string(), |v| v.to_string());
        let _ = writeln!(
            log,
            r#"{{"event":"gate","gate_idx":{},"layer_idx":{},"qiskit_gate_idx":{},"terms":{},"monomials":{},"ms_per_gate":{:.3e}}}"#,
            g.gate_idx, g.layer_idx, qki, g.terms, g.monomials, g.ms_per_gate
        );
    }
    for m in merges.iter().filter(|m| m.gate_idx % every == 0) {
        let discarded = m.terms_before.saturating_sub(m.terms_after);
        let mono_discarded = m.monomials_before.saturating_sub(m.monomials_after);
        let qki = m
            .qiskit_gate_idx
            .map_or_else(|| "null".to_string(), |v| v.to_string());
        let freq = m
            .frequency
            .map_or_else(|| "null".to_string(), |v| v.to_string());
        let weight = m
            .weight
            .map_or_else(|| "null".to_string(), |v| v.to_string());
        let coeff = m
            .coefficient
            .map_or_else(|| "null".to_string(), |v| format!("{v:.6e}"));
        let _ = writeln!(
            log,
            r#"{{"event":"surrogate_merge","gate_idx":{},"layer_idx":{},"qiskit_gate_idx":{},"trigger":"{}","terms_before":{},"terms_after":{},"terms_discarded":{},"monomials_before":{},"monomials_after":{},"monomials_discarded":{},"frequency":{},"weight":{},"coefficient":{},"elapsed_ms":{:.3e}}}"#,
            m.gate_idx,
            m.layer_idx,
            qki,
            m.trigger,
            m.terms_before,
            m.terms_after,
            discarded,
            m.monomials_before,
            m.monomials_after,
            mono_discarded,
            freq,
            weight,
            coeff,
            m.elapsed_ms,
        );
    }
    propaq_core::engine::reporting::write_phase_event(log, phases);
    Ok(())
}
