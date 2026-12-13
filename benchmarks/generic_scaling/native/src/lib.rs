//! Fixed-width benchmark adapter for the production generic core and LLVM ABI.

mod probe;
mod telemetry;

use std::sync::Arc;
use std::time::Instant;

use num_complex::Complex64;
use propaq_core::algebra::basis::BasisKind;
use propaq_core::algebra::compiled::{CompiledBasis, CompiledBasisSpec, RuntimeBasis};
use propaq_core::engine::affinity::{available_cpus, cpu_for_worker, pin_current_thread};
use propaq_core::engine::partition::EmitCutoff;
use propaq_core::engine::run::{run_at_width, run_at_width_hooked, RunGate, RunInputs, RunOutput};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

#[pyfunction]
fn compiled_runtime_abi() -> (u32, u32) {
    propaq_core::algebra::compiled::RUNTIME_ABI_VERSION
}

/// A retained compiled program, native inputs and one pinned worker pool.
#[pyclass]
struct Workload {
    pool: rayon::ThreadPool,
    basis: Arc<CompiledBasis>,
    _owner: Py<PyAny>,
    observable: Vec<(Vec<u64>, Complex64)>,
    layers: Vec<Vec<RunGate<Complex64>>>,
    cutoff: EmitCutoff,
    state: Vec<u64>,
}

fn option<'py, T>(options: &'py Bound<'py, PyDict>, name: &str, default: T) -> PyResult<T>
where
    for<'a> T: FromPyObject<'a, 'py>,
    for<'a> <T as FromPyObject<'a, 'py>>::Error: Into<PyErr>,
{
    match options.get_item(name)? {
        Some(value) => value.extract().map_err(Into::into),
        None => Ok(default),
    }
}

#[pymethods]
impl Workload {
    /// Bind a trusted compiler program to 128-bit complex128 core execution.
    #[new]
    fn new(
        program: &Bound<'_, PyAny>,
        observable: Vec<(Vec<u64>, Complex64)>,
        gates: Vec<(Vec<u64>, f64)>,
        options: &Bound<'_, PyDict>,
    ) -> PyResult<Self> {
        let n_units = program.getattr("n_units")?.extract::<usize>()?;
        let bits = program.getattr("bits_per_unit")?.extract::<usize>()?;
        let word_count = program.getattr("word_count")?.extract::<usize>()?;
        if word_count != 2 || n_units * bits > 128 || n_units * bits <= 64 {
            return Err(PyValueError::new_err(
                "benchmark requires a two-word program",
            ));
        }
        if observable
            .iter()
            .any(|(key, value)| key.len() != 2 || !value.re.is_finite() || !value.im.is_finite())
            || gates
                .iter()
                .any(|(key, angle)| key.len() != 2 || !angle.is_finite())
        {
            return Err(PyValueError::new_err("invalid native benchmark inputs"));
        }
        let workers: usize = option(options, "workers", 1)?;
        let general: bool = option(options, "general", false)?;
        let pin: bool = option(options, "pin", true)?;
        if workers == 0 {
            return Err(PyValueError::new_err("workers must be positive"));
        }
        let addresses = program.getattr("addresses")?;
        let addresses = addresses.cast::<PyDict>()?;
        let address = |name: &str| -> PyResult<Option<usize>> {
            addresses
                .get_item(name)?
                .map(|value| value.extract())
                .transpose()
        };
        let kind = match program.getattr("kind")?.extract::<String>()?.as_str() {
            "Pauli" => BasisKind::Pauli,
            "Majorana" => BasisKind::Majorana,
            _ => BasisKind::Custom,
        };
        let hash: String = program.getattr("source_hash")?.extract()?;
        if hash.len() != 64 {
            return Err(PyValueError::new_err("invalid program source hash"));
        }
        let mut source_hash = [0; 32];
        for (index, output) in source_hash.iter_mut().enumerate() {
            *output = u8::from_str_radix(&hash[2 * index..2 * index + 2], 16)
                .map_err(|_| PyValueError::new_err("invalid program source hash"))?;
        }
        let mut flags = program.getattr("flags")?.extract::<u64>()?;
        flags &= !64; // Benchmarks never defer Clifford gates.
        if general {
            flags &= !512;
        }
        let spec = CompiledBasisSpec {
            basis_name: program.getattr("basis_name")?.extract()?,
            file_identity: program.getattr("file_identity")?.extract()?,
            source_hash,
            kind,
            n_units,
            bits_per_unit: bits,
            state_bits_per_unit: program.getattr("state_bits_per_unit")?.extract()?,
            word_count,
            max_positions_per_weight: program.getattr("max_positions_per_weight")?.extract()?,
            flags,
            dynamic_action: address("action")?,
            symbolic_action: address("symbolic_action")?,
            fixed_action: if general {
                None
            } else {
                address("fixed_action")?
            },
            max_fixed_branches: if general {
                0
            } else {
                program.getattr("max_fixed_branches")?.extract()?
            },
            weight: address("weight")?,
            overlap: address("overlap")?,
            canonical: address("canonical")?,
            keep: address("keep")?,
            noise_key: address("noise_key")?,
            fold: if general { None } else { address("fold")? },
            rotation_sign: if general {
                None
            } else {
                address("rotation_sign")?
            },
        };
        let state_bits = n_units * spec.state_bits_per_unit;
        // SAFETY: Only verified compiler programs are accepted by this internal
        // benchmark adapter. The Python owner retains their matching ABI code
        // for the full lifetime of the workload and its detached calls.
        let basis = Arc::new(
            unsafe { CompiledBasis::try_new(spec) }
                .map_err(|error| PyValueError::new_err(error.to_string()))?,
        );
        let mut builder = rayon::ThreadPoolBuilder::new().num_threads(workers);
        if pin {
            let cpus = available_cpus();
            builder = builder.start_handler(move |index| {
                if let Some(cpu) = cpu_for_worker(index, &cpus) {
                    pin_current_thread(cpu);
                }
            });
        }
        let pool = builder
            .build()
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        let cutoff = EmitCutoff {
            min_coeff: option(options, "min_coeff", None)?,
            runtime_basis: Some(Arc::clone(&basis)),
            use_keep: true,
            ..Default::default()
        };
        let mut state = vec![u64::MAX; state_bits.div_ceil(64)];
        if !state_bits.is_multiple_of(64) {
            *state.last_mut().expect("positive validated state width") &=
                (1 << (state_bits % 64)) - 1;
        }
        Ok(Self {
            pool,
            basis,
            _owner: program.clone().unbind(),
            observable,
            layers: gates
                .into_iter()
                .map(|(generator, angle)| {
                    vec![RunGate {
                        generator,
                        angle,
                        generator_phase: Complex64::new(1.0, 0.0),
                        qiskit_gate_idx: None,
                    }]
                })
                .collect(),
            cutoff,
            state,
        })
    }

    /// Execute the same core run function used by the production runtime.
    #[pyo3(signature = (terms=false))]
    fn run<'py>(&self, py: Python<'py>, terms: bool) -> PyResult<Bound<'py, PyDict>> {
        let input = self.inputs(terms);
        let start = Instant::now();
        let result = py
            .detach(|| {
                self.pool
                    .install(|| run_at_width::<RuntimeBasis, Complex64, 2, u8>(&input))
            })
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        result_dict(py, result, start.elapsed().as_secs_f64())
    }

    /// Measure only the selected native window after compiler and pool setup.
    #[pyo3(signature = (scope="gates", control_fd=None, terms=false))]
    fn probe<'py>(
        &self,
        py: Python<'py>,
        scope: &str,
        control_fd: Option<i32>,
        terms: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        if !matches!(scope, "gates" | "run") {
            return Err(PyValueError::new_err("scope must be gates or run"));
        }
        let gates: usize = self.layers.iter().map(Vec::len).sum();
        if gates < 2 {
            return Err(PyValueError::new_err(
                "profiling requires at least two gates",
            ));
        }
        let input = self.inputs(terms);
        let hook = probe::Probe::new(&self.pool, scope == "gates", gates, control_fd)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        let start = Instant::now();
        let result = py
            .detach(|| {
                if scope == "run" {
                    hook.begin();
                }
                let result = self.pool.install(|| {
                    run_at_width_hooked::<RuntimeBasis, Complex64, _, 2, u8>(&input, &hook)
                });
                hook.end();
                result
            })
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        let (seconds, snapshot) = hook.result().map_err(PyRuntimeError::new_err)?;
        let output = result_dict(py, result, start.elapsed().as_secs_f64())?;
        output.set_item("scope_seconds", seconds)?;
        output.set_item(
            "measured_gates",
            if scope == "gates" { gates - 1 } else { gates },
        )?;
        output.set_item("telemetry_enabled", cfg!(feature = "telemetry"))?;
        output.set_item("callback_counts", snapshot.callbacks.to_vec())?;
        output.set_item("allocation_counts", snapshot.allocations.to_vec())?;
        #[cfg(feature = "telemetry")]
        output.set_item(
            "callback_names",
            propaq_core::profiling::CALLBACK_NAMES.to_vec(),
        )?;
        Ok(output)
    }
}

impl Workload {
    fn inputs(&self, terms: bool) -> RunInputs<'_, Complex64> {
        RunInputs {
            observable: &self.observable,
            layers: &self.layers,
            n_units: self.basis.n_units(),
            partitions: self.pool.current_num_threads(),
            cutoff: &self.cutoff,
            noise: None,
            collect_counts: true,
            diag_state: Some(&self.state),
            want_terms: terms,
            log_gates: false,
            progress: None,
        }
    }
}

fn result_dict<'py>(
    py: Python<'py>,
    result: RunOutput<Complex64>,
    seconds: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let output = PyDict::new(py);
    output.set_item("seconds", seconds)?;
    output.set_item("counts", result.result.n_terms)?;
    output.set_item("expectation", result.result.expectation_value)?;
    output.set_item("scan", result.phases.scan_seconds)?;
    output.set_item("absorb", result.phases.absorb_seconds)?;
    output.set_item("claims", result.phases.claims_seconds)?;
    output.set_item("scan_busy", result.phases.scan_busy_seconds)?;
    output.set_item("absorb_busy", result.phases.absorb_busy_seconds)?;
    output.set_item("visited", result.phases.visited)?;
    output.set_item("emitted", result.phases.emitted)?;
    output.set_item("hits", result.phases.exchange_hits)?;
    if let Some(terms) = result.terms {
        output.set_item("terms", terms)?;
    }
    Ok(output)
}

#[pymodule]
fn _engine_scaling(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(compiled_runtime_abi, module)?)?;
    module.add_class::<Workload>()
}
