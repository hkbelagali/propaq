use crate::codec::BasisCodec;
use crate::noise_resolver::{resolve_action_noise, resolve_noise};
use crate::parameter::ParameterCodec;
use crate::progress::Progress;
use crate::truncators::ResolvedConfig;
use propaq_core::algebra::basis::Basis;
use propaq_core::algebra::traits::AbstractTerm;
use propaq_core::engine::partition::EmitCutoff;
pub use propaq_core::engine::run::*;
use pyo3::prelude::*;
use std::sync::Arc;

pub fn extract_generator_phase(rotation: &Bound<'_, PyAny>) -> PyResult<num_complex::Complex64> {
    let phase = if rotation.hasattr("generator_phase")? {
        rotation
            .getattr("generator_phase")?
            .extract::<num_complex::Complex64>()?
    } else {
        num_complex::Complex64::new(1.0, 0.0)
    };
    if !phase.re.is_finite() || !phase.im.is_finite() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "generator_phase must be finite",
        ));
    }
    Ok(phase)
}

/// Runs a lowered circuit. `bits_per_unit` sets the key width used for
/// dispatch (`n_units * bits_per_unit` bits). Returns `Ok(None)` when the
/// key is too wide for the dispatch.
#[allow(clippy::too_many_arguments)]
pub fn run_circuit<B: BasisCodec, C: ParameterCodec>(
    py: Python<'_>,
    observable: &[(Vec<u64>, C)],
    layers: &[Vec<RunGate<C>>],
    diag_state: Option<&[u64]>,
    n_units: usize,
    bits_per_unit: usize,
    cfg: &ResolvedConfig,
    pool: &rayon::ThreadPool,
    n_threads: Option<usize>,
    noise: Option<&Bound<'_, PyAny>>,
    collect_counts: bool,
    want_terms: bool,
    log_gates: bool,
    progress_bar: bool,
    progress_every: usize,
    batch_kernel: Option<Arc<propaq_core::engine::partition::BatchKernel>>,
) -> PyResult<Option<RunOutput<C>>>
where
    B::Term: AbstractTerm,
{
    let Some(run) = C::runner::<B>(n_units * bits_per_unit) else {
        return Ok(None);
    };
    let mut cutoff = EmitCutoff::from(cfg);
    cutoff.batch_kernel = batch_kernel;
    let partitions = n_threads.unwrap_or_else(rayon::current_num_threads).max(1);
    let noise = if <B::Alg as Basis<1>>::HAS_ACTION {
        resolve_action_noise(noise, n_units, <B::Alg as Basis<1>>::KIND)?
    } else {
        resolve_noise(noise, n_units, <B::Alg as Basis<1>>::KIND)?
    };
    let total_gates = layers.iter().map(Vec::len).sum();
    let progress = Progress::new(py, progress_bar, total_gates, progress_every)?;

    let out = py.detach(|| {
        pool.install(|| {
            run(&RunInputs {
                observable,
                layers,
                n_units,
                partitions,
                cutoff: &cutoff,
                noise: noise.as_ref(),
                collect_counts,
                diag_state,
                want_terms,
                log_gates,
                progress: progress
                    .as_ref()
                    .map(|p| p as &dyn propaq_core::engine::progress::Progress),
            })
        })
    });

    if let Some(p) = progress.as_ref() {
        p.close();
    }
    Ok(Some(out.map_err(crate::error::into_py)?))
}
