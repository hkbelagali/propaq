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

#[cfg(test)]
mod gate_index_tests {
    use super::extract_gate_index;
    use pyo3::prelude::*;

    #[test]
    fn optional_metadata_does_not_hide_invalid_values_or_property_errors() {
        Python::initialize();
        Python::attach(|py| {
            let module = PyModule::from_code(
                py,
                c"class Missing: pass\nclass Invalid: qiskit_gate_idx = 'invalid'\nclass Failing:\n    @property\n    def qiskit_gate_idx(self): raise RuntimeError('metadata failed')\n",
                c"gate_index_test.py",
                c"gate_index_test",
            )
            .unwrap();
            let missing = module.getattr("Missing").unwrap().call0().unwrap();
            assert_eq!(extract_gate_index(&missing).unwrap(), None);
            missing.setattr("qiskit_gate_idx", 4).unwrap();
            assert_eq!(extract_gate_index(&missing).unwrap(), Some(4));
            missing.setattr("qiskit_gate_idx", py.None()).unwrap();
            assert_eq!(extract_gate_index(&missing).unwrap(), None);
            let invalid = module.getattr("Invalid").unwrap().call0().unwrap();
            assert!(extract_gate_index(&invalid)
                .unwrap_err()
                .is_instance_of::<pyo3::exceptions::PyTypeError>(py));
            let failing = module.getattr("Failing").unwrap().call0().unwrap();
            assert!(extract_gate_index(&failing)
                .unwrap_err()
                .is_instance_of::<pyo3::exceptions::PyRuntimeError>(py));
        });
    }
}

/// Read optional source-gate metadata without hiding a failing property.
pub(crate) fn extract_gate_index(rotation: &Bound<'_, PyAny>) -> PyResult<Option<usize>> {
    match rotation.getattr("qiskit_gate_idx") {
        Ok(value) => value.extract(),
        Err(error) if error.is_instance_of::<pyo3::exceptions::PyAttributeError>(rotation.py()) => {
            Ok(None)
        }
        Err(error) => Err(error),
    }
}

/// Read the optional finite generator phase. Missing phases default to one.
///
/// # Errors
///
/// Returns a Python exception for a failing attribute or invalid phase.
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

/// What a run reports besides the evolved terms.
#[derive(Clone, Copy, Debug, Default)]
pub struct RunOutputs {
    /// Collect the term counts of the run.
    pub collect_counts: bool,
    /// Return the evolved terms.
    pub want_terms: bool,
    /// Record one entry for each gate.
    pub log_gates: bool,
}

/// Settings of the progress bar of a run.
#[derive(Clone, Copy, Debug)]
pub struct ProgressSettings {
    /// Draw a bar when true.
    pub enabled: bool,
    /// Number of gates between updates.
    pub every: usize,
}

/// The inputs of one circuit run.
///
/// The fields travel together from the binding layer to the engine. Gathering
/// them keeps the run functions free of long argument lists.
pub struct CircuitRun<'a, 'py, C: propaq_core::algebra::coeff::CoeffRepr> {
    /// Initial observable as raw key words with coefficients.
    pub observable: &'a [(Vec<u64>, C)],
    /// Lowered gate layers in application order.
    pub layers: &'a [Vec<RunGate<C>>],
    /// Basis state for an expectation value, if one is requested.
    pub diag_state: Option<&'a [u64]>,
    /// Number of units of the system.
    pub n_units: usize,
    /// Key width of one unit. The run dispatches on `n_units * bits_per_unit`.
    pub bits_per_unit: usize,
    /// Resolved truncation settings.
    pub cfg: &'a ResolvedConfig,
    /// Worker pool that runs the engine.
    pub pool: &'a rayon::ThreadPool,
    /// Number of partitions. The default is the size of the global pool.
    pub n_threads: Option<usize>,
    /// Python noise model, if any.
    pub noise: Option<&'a Bound<'py, PyAny>>,
    /// Outputs and logging switches.
    pub outputs: RunOutputs,
    /// Progress bar settings.
    pub progress: ProgressSettings,
    /// Compiled batch kernel, if any.
    pub batch_kernel: Option<Arc<propaq_core::engine::partition::BatchKernel>>,
}

/// Runs a lowered circuit with a hook.
///
/// Returns `None` when the key width is unsupported.
pub fn run_circuit_with_hook<B: BasisCodec, C: ParameterCodec, H: GateHook<C>>(
    py: Python<'_>,
    run: CircuitRun<'_, '_, C>,
    hook: &H,
) -> PyResult<Option<RunOutput<C>>>
where
    B::Term: AbstractTerm,
{
    let Some(runner) = C::hooked_runner::<B, H>(run.n_units * run.bits_per_unit) else {
        return Ok(None);
    };
    run_circuit_impl::<B, C, H, _>(py, run, hook, runner)
}

fn run_circuit_impl<B, C, H, F>(
    py: Python<'_>,
    run: CircuitRun<'_, '_, C>,
    hook: &H,
    runner: F,
) -> PyResult<Option<RunOutput<C>>>
where
    B: BasisCodec,
    B::Term: AbstractTerm,
    C: ParameterCodec,
    H: GateHook<C>,
    F: for<'a> Fn(&RunInputs<'a, C>, &H) -> propaq_core::error::Result<RunOutput<C>> + Sync,
{
    let mut cutoff = EmitCutoff::from(run.cfg);
    cutoff.batch_kernel = run.batch_kernel;
    let partitions = run
        .n_threads
        .unwrap_or_else(rayon::current_num_threads)
        .max(1);
    let noise = if <B::Alg as Basis<1>>::HAS_ACTION {
        resolve_action_noise(
            run.noise,
            run.n_units,
            <B::Alg as Basis<1>>::KIND,
            run.bits_per_unit,
        )?
    } else {
        resolve_noise(
            run.noise,
            run.n_units,
            <B::Alg as Basis<1>>::KIND,
            run.bits_per_unit,
        )?
    };
    let total_gates = run.layers.iter().map(Vec::len).sum();
    let progress = Progress::new(py, run.progress.enabled, total_gates, run.progress.every)?;

    let out = py.detach(|| {
        run.pool.install(|| {
            runner(
                &RunInputs {
                    observable: run.observable,
                    layers: run.layers,
                    n_units: run.n_units,
                    partitions,
                    cutoff: &cutoff,
                    noise: noise.as_ref(),
                    collect_counts: run.outputs.collect_counts,
                    diag_state: run.diag_state,
                    want_terms: run.outputs.want_terms,
                    log_gates: run.outputs.log_gates,
                    progress: progress
                        .as_ref()
                        .map(|p| p as &dyn propaq_core::engine::progress::Progress),
                },
                hook,
            )
        })
    });

    if let Some(p) = progress.as_ref() {
        p.close();
    }
    Ok(Some(out.map_err(crate::error::into_py)?))
}
