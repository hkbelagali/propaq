//! Connection between compiled bases and the hash partition engine.
//!
//! [`BasisAlgebra`] gives the engine the functions of a compiled basis. [`Run`]
//! converts the inputs and the outputs of one propagation.

use num_complex::Complex64;
use propaq_core::algebra::compiled::{
    ActionCall, CompiledBasis, Query, RuntimeArena, RuntimeScalar, ACTION_NOISE, ACTION_ROTATION,
    FLAG_BINARY_ROTATION, FLAG_HAS_GENERATOR_PHASE, FLAG_HAS_KEEP, FLAG_HAS_NOISE_ACTION,
    FLAG_HAS_NOISE_KEY, FLAG_SUPPORTS_FRAME,
};
use propaq_core::algebra::scalar::Scalar;
use propaq_core::engine::batch::BatchKernel;
use propaq_core::engine::gate::{GateRecord, RunGate};
use propaq_core::engine::progress::Progress;
use propaq_core::engine::results::PropagationResult;
use propaq_core::error::{Error, Result};
use propaq_core::policy::noise_resolver::ResolvedNoise;
use propaq_core::policy::truncation::ResolvedConfig;
use propaq_propagation::{
    Action, Angle, Caps, Coeff, Factor, Gate, Hook, Inputs, KeyAlgebra, Operator, Options, Scratch,
    Trigger, TruncationRecord,
};
use pyo3::prelude::*;

use crate::codec::StoreCoeff;
use crate::logger::GateLogWriter;

/// Environment variable that selects the engine. It exists for benchmarks.
const ENGINE_VARIABLE: &str = "PROPAQ_ENGINE";
/// Rows in one call of the fixed action.
const FIXED_ROWS: usize = 256;
/// Largest sine of a rotation that changes only the phase of a term.
const PHASE_ONLY_SINE: f64 = 1e-9;
const ONE: Complex64 = Complex64::new(1.0, 0.0);

/// Returns true if numerical runs use the hash partition engine.
///
/// The variable `PROPAQ_ENGINE` can be `hash`, which is the default, or
/// `current` for the engine in `propaq-core`.
pub(crate) fn selected() -> PyResult<bool> {
    match std::env::var(ENGINE_VARIABLE).as_deref() {
        Err(std::env::VarError::NotPresent) | Ok("hash") => Ok(true),
        Ok("current") => Ok(false),
        _ => Err(pyo3::exceptions::PyValueError::new_err(
            "PROPAQ_ENGINE must be hash or current",
        )),
    }
}

fn failure(message: &'static str) -> Error {
    Error::Runtime(message.into())
}

/// Buffers that one worker keeps between calls.
struct Buffers {
    arena: RuntimeArena,
    keys: Vec<u64>,
    factors: Vec<f64>,
    counts: Vec<u32>,
}

/// Functions of a compiled basis in the form that the engine needs.
struct BasisAlgebra<'a> {
    basis: &'a CompiledBasis,
    /// Kernel for gates without a generator phase.
    kernel: Option<BatchKernel>,
    /// True if the caller installed the kernel and expects its use.
    forced_kernel: bool,
    /// True for a surrogate build. All actions then get symbolic angles. The
    /// build controls the truncation and reads the keys, so the algebra has
    /// no keep rule and no Clifford frame.
    symbolic: bool,
}

impl BasisAlgebra<'_> {
    /// Emits the branches of the fixed action.
    fn act_fixed(
        &self,
        kernel: &BatchKernel,
        gate: (&[u64], f64),
        keys: &[u64],
        buffers: &mut Buffers,
        emit: &mut dyn FnMut(usize, &[u64], Factor),
    ) -> Result<()> {
        let (generator, angle) = gate;
        let words = self.basis.word_count();
        let branches = kernel.max_branches();
        let phase_only = self.phase_only(angle);
        let batch = kernel.batch_size().max(1);
        for (index, chunk) in keys.chunks(batch * words).enumerate() {
            let rows = chunk.len() / words;
            buffers.keys.resize(rows * branches * words, 0);
            buffers.factors.resize(rows * branches * 2, 0.0);
            buffers.counts.clear();
            buffers.counts.resize(rows, 0);
            let status = kernel
                .call(
                    chunk,
                    generator,
                    angle,
                    &mut buffers.keys,
                    &mut buffers.factors,
                    &mut buffers.counts,
                )
                .map_err(|_| failure("compiled batch kernel layout mismatch"))?;
            if status != 0 || buffers.counts.iter().any(|&n| n as usize > branches) {
                return Err(failure("compiled batch kernel failed"));
            }
            for (row, &count) in buffers.counts.iter().enumerate() {
                let source = &chunk[row * words..(row + 1) * words];
                for slot in row * branches..row * branches + count as usize {
                    let key = &buffers.keys[slot * words..(slot + 1) * words];
                    let factor =
                        Complex64::new(buffers.factors[slot * 2], buffers.factors[slot * 2 + 1]);
                    if factor.is_nan() {
                        return Err(failure("compiled batch kernel gave an invalid factor"));
                    }
                    if factor == Complex64::ZERO || (phase_only && key != source) {
                        continue;
                    }
                    emit(index * batch + row, key, Factor::Number(factor));
                }
            }
        }
        Ok(())
    }

    /// Returns a real argument in the form that the action needs.
    fn scalar(&self, value: f64) -> RuntimeScalar {
        if self.symbolic {
            RuntimeScalar::Symbolic(Scalar::real(value))
        } else {
            RuntimeScalar::Numeric(Complex64::new(value, 0.0))
        }
    }

    /// True if a proven binary rotation changes no key at this angle.
    fn phase_only(&self, angle: f64) -> bool {
        self.basis.has_flag(FLAG_BINARY_ROTATION) && angle.sin().abs() < PHASE_ONLY_SINE
    }
}

impl KeyAlgebra for BasisAlgebra<'_> {
    fn words(&self) -> usize {
        self.basis.word_count()
    }

    fn caps(&self) -> Caps {
        let basis = self.basis;
        Caps {
            binary_rotation: !self.forced_kernel
                && basis.has_flag(FLAG_BINARY_ROTATION)
                && basis.has_query(Query::RotationSign),
            generator_phase: basis.has_flag(FLAG_HAS_GENERATOR_PHASE),
            noise_action: basis.has_flag(FLAG_HAS_NOISE_ACTION),
            keep: !self.symbolic && basis.has_flag(FLAG_HAS_KEEP) && basis.has_query(Query::Keep),
            noise_key: basis.has_flag(FLAG_HAS_NOISE_KEY) && basis.has_query(Query::NoiseKey),
            overlap: basis.has_query(Query::Overlap),
            weight: basis.has_query(Query::Weight),
            clifford_frame: !self.symbolic && basis.has_flag(FLAG_SUPPORTS_FRAME),
        }
    }

    fn commutation_mask(&self, generator: &[u64], mask: &mut [u64]) -> Result<bool> {
        self.basis
            .commutation_mask(generator, mask)
            .map_err(failure)
    }

    fn rotation_signs(&self, generator: &[u64], keys: &[u64], signs: &mut [i8]) -> Result<()> {
        self.basis
            .rotation_signs(generator, keys, signs)
            .map_err(failure)
    }

    fn act(
        &self,
        action: Action<'_>,
        keys: &[u64],
        scratch: &mut Scratch,
        emit: &mut dyn FnMut(usize, &[u64], Factor),
    ) -> Result<()> {
        let words = self.basis.word_count();
        let rows = keys.len() / words;
        let slot = scratch.0.get_or_insert_with(|| {
            Box::new(Buffers {
                arena: RuntimeArena::empty(words, 0),
                keys: Vec::new(),
                factors: Vec::new(),
                counts: Vec::new(),
            })
        });
        let buffers = slot
            .downcast_mut::<Buffers>()
            .ok_or_else(|| failure("the scratch storage has another type"))?;
        let zero = [0; 64];
        let mut phase_only = false;
        let (generator, angle, phase, kind) = match action {
            Action::Gate {
                generator,
                phase,
                angle,
            } => {
                let angle = match angle {
                    Angle::Number(value) => {
                        phase_only = phase == ONE && self.phase_only(*value);
                        if let Some(kernel) = self.kernel.as_ref().filter(|_| phase == ONE) {
                            let gate = (generator, *value);
                            return self.act_fixed(kernel, gate, keys, buffers, emit);
                        }
                        self.scalar(*value)
                    }
                    Angle::Symbol(value) => RuntimeScalar::Symbolic(value.clone()),
                };
                (generator, angle, phase, ACTION_ROTATION)
            }
            Action::Noise { strength, .. } => {
                (&zero[..words], self.scalar(strength), ONE, ACTION_NOISE)
            }
        };
        let symbolic = matches!(angle, RuntimeScalar::Symbolic(_));
        self.basis
            .invoke_action_into(
                &mut buffers.arena,
                ActionCall {
                    keys,
                    rows,
                    generator,
                    angle,
                    phase,
                    kind,
                    symbolic,
                },
            )
            .map_err(|_| failure("compiled action kernel failed or returned invalid output"))?;

        buffers.keys.clear();
        for (row, key, _) in buffers.arena.emitted() {
            if row >= rows || key.len() != words {
                return Err(failure("a compiled action gave an invalid branch"));
            }
            buffers.keys.extend_from_slice(key);
        }
        if self.basis.has_query(Query::Canonical) && !buffers.keys.is_empty() {
            let count = buffers.keys.len() / words;
            buffers.keys = self
                .basis
                .canonical_batch(&buffers.keys, count)
                .map_err(failure)?;
        }
        for ((row, _, factor), key) in buffers
            .arena
            .emitted()
            .zip(buffers.keys.chunks_exact(words))
        {
            if phase_only && key != &keys[row * words..(row + 1) * words] {
                continue;
            }
            let factor = match factor {
                RuntimeScalar::Numeric(value) if value.is_nan() => {
                    return Err(failure("a compiled action gave an invalid factor"));
                }
                RuntimeScalar::Numeric(value) if *value == Complex64::ZERO => continue,
                RuntimeScalar::Numeric(value) => Factor::Number(*value),
                RuntimeScalar::Symbolic(value) => Factor::Symbol(value.clone()),
            };
            emit(row, key, factor);
        }
        Ok(())
    }

    fn weights(&self, keys: &[u64], out: &mut [u32]) -> Result<()> {
        let values = self.basis.weight_batch(keys, out.len()).map_err(failure)?;
        out.copy_from_slice(&values);
        Ok(())
    }

    fn overlaps(&self, state: &[u64], keys: &[u64], out: &mut [Complex64]) -> Result<()> {
        let values = self
            .basis
            .overlap_batch(keys, out.len(), state)
            .map_err(failure)?;
        out.copy_from_slice(&values);
        Ok(())
    }

    fn canonicalize(&self, keys: &mut [u64]) -> Result<()> {
        if self.basis.has_query(Query::Canonical) && !keys.is_empty() {
            let rows = keys.len() / self.basis.word_count();
            let values = self.basis.canonical_batch(keys, rows).map_err(failure)?;
            keys.copy_from_slice(&values);
        }
        Ok(())
    }

    fn keep(&self, keys: &[u64], out: &mut [bool]) -> Result<()> {
        let values = self
            .basis
            .integer_query_batch(keys, out.len(), false)
            .map_err(failure)?;
        for (kept, value) in out.iter_mut().zip(values) {
            *kept = value != 0;
        }
        Ok(())
    }

    fn noise_keys(&self, keys: &[u64], out: &mut [i64]) -> Result<()> {
        let values = self
            .basis
            .integer_query_batch(keys, out.len(), true)
            .map_err(failure)?;
        out.copy_from_slice(&values);
        Ok(())
    }
}

/// Writes the gate events of a run as the engine finishes each gate.
struct LogHook<'a> {
    log: Option<&'a GateLogWriter>,
    live: usize,
    pass: Option<TruncationRecord>,
}

impl<C> Hook<C> for LogHook<'_> {
    fn reads_operator(&self) -> bool {
        false
    }

    fn wants_truncation(&self) -> bool {
        self.log.is_some()
    }

    fn on_truncation(&mut self, record: &TruncationRecord) -> Result<()> {
        if record.trigger == Trigger::Gate {
            self.pass = Some(*record);
        } else {
            self.live = record.terms_after;
        }
        Ok(())
    }

    fn after_gate(
        &mut self,
        gate: &propaq_propagation::GateRecord,
        _operator: &mut dyn Operator<C>,
    ) -> Result<()> {
        let Some(log) = self.log else {
            return Ok(());
        };
        let pass = self.pass.take();
        log.write_gate(&GateRecord {
            gate_idx: gate.gate_idx,
            layer_idx: gate.layer_idx,
            qiskit_gate_idx: gate.source_idx,
            terms_before: self.live,
            terms_after: gate.terms,
            terms_gained: pass.map_or(0, |pass| pass.terms_gained),
            declined: pass.map_or(0, |pass| pass.terms_discarded as u64),
            discarded_coeff_l1: pass.map_or(0.0, |pass| pass.discarded_l1),
            discarded_coeff_max: pass.map_or(0.0, |pass| pass.discarded_max),
            elapsed_ms: gate.seconds * 1e3,
        })?;
        self.live = gate.terms;
        Ok(())
    }
}

/// Returns `key` with the number of words that the basis uses.
fn padded(key: &[u64], words: usize) -> Vec<u64> {
    let mut key = key.to_vec();
    key.resize(words, 0);
    key
}

/// Rows of an operator as key words and coefficients.
type Rows<C> = Vec<(Vec<u64>, C)>;

/// Inputs of one numerical run.
pub(crate) struct Run<'a, C: StoreCoeff> {
    /// Compiled basis.
    pub basis: &'a CompiledBasis,
    /// Batch kernel that the caller installed, if any.
    pub kernel: Option<&'a BatchKernel>,
    /// Initial terms.
    pub observable: &'a [(Vec<u64>, C)],
    /// Layers in Heisenberg order.
    pub layers: &'a [Vec<RunGate<C>>],
    /// Noise model.
    pub noise: Option<&'a ResolvedNoise>,
    /// Truncation limits.
    pub truncation: &'a ResolvedConfig,
    /// Computational state for the expectation value.
    pub state: Option<&'a [u64]>,
    /// Record the number of terms after each gate.
    pub collect_counts: bool,
    /// Return the final terms.
    pub return_terms: bool,
    /// Receiver of progress updates.
    pub progress: Option<&'a dyn Progress>,
    /// Gate log.
    pub log: Option<&'a GateLogWriter>,
}

impl<C: StoreCoeff<GateParam = f64> + Coeff> Run<'_, C> {
    /// Runs the engine in the current Rayon pool.
    pub(crate) fn execute(&self) -> Result<(PropagationResult, Option<Rows<C>>)> {
        let words = self.basis.word_count();
        let pad = |key: &[u64]| padded(key, words);
        let algebra = BasisAlgebra {
            basis: self.basis,
            kernel: self
                .kernel
                .cloned()
                .or_else(|| self.basis.fixed_kernel(FIXED_ROWS)),
            forced_kernel: self.kernel.is_some(),
            symbolic: false,
        };
        if algebra
            .kernel
            .as_ref()
            .is_some_and(|k| k.words() != words || k.n_units() != self.basis.n_units())
        {
            return Err(failure("the batch kernel does not match the basis"));
        }
        let layers: Vec<Vec<Gate>> = self
            .layers
            .iter()
            .map(|layer| {
                layer
                    .iter()
                    .map(|gate| Gate {
                        generator: pad(&gate.generator),
                        phase: gate.generator_phase,
                        angle: Angle::Number(gate.angle),
                        source_idx: gate.qiskit_gate_idx,
                    })
                    .collect()
            })
            .collect();
        let keys: Vec<u64> = self
            .observable
            .iter()
            .flat_map(|(key, _)| pad(key))
            .collect();
        let mut hook = LogHook {
            log: self.log,
            live: self.observable.len(),
            pass: None,
        };
        let output = propaq_propagation::run(
            Inputs {
                algebra: &algebra,
                kind: self.basis.kind(),
                n_units: self.basis.n_units(),
                keys: &keys,
                coeffs: self.observable.iter().map(|(_, c)| c.clone()).collect(),
                layers: &layers,
                noise: self.noise,
                truncation: self.truncation,
                options: Options {
                    collect_counts: self.collect_counts,
                    return_terms: self.return_terms,
                    measure_load: self.log.is_some(),
                    state: self.state,
                    progress: self.progress,
                },
            },
            &mut hook,
        )?;
        if let Some(log) = self.log {
            log.finish_partition_run(&output)?;
        }
        let used = (self.basis.n_units() * self.basis.bits_per_unit())
            .div_ceil(64)
            .max(1);
        let rows = self.return_terms.then(|| {
            output
                .keys
                .chunks_exact(words)
                .map(|key| key[..used].to_vec())
                .zip(output.coeffs)
                .collect()
        });
        let result = PropagationResult {
            n_terms: output.n_terms,
            expectation_value: output.expectation_value.unwrap_or(0.0),
            sparse_key_bytes: output.key_bytes,
            terms_below_cutoff: output.terms_below_cutoff,
        };
        Ok((result, rows))
    }
}

/// Inputs of one surrogate build.
#[cfg(feature = "surrogate")]
pub(crate) struct SurrogateRun<'a> {
    /// Compiled basis.
    pub basis: &'a CompiledBasis,
    /// Initial terms.
    pub observable: &'a [(Vec<u64>, Complex64)],
    /// Layers in Heisenberg order.
    pub layers: &'a [Vec<RunGate<propaq_surrogate::build::Coefficient>>],
    /// Noise model.
    pub noise: Option<&'a ResolvedNoise>,
    /// Truncation settings.
    pub truncation: &'a ResolvedConfig,
    /// Computational state for the expectation value.
    pub state: &'a [u64],
    /// Number of circuit parameters.
    pub n_params: usize,
    /// Make records for the log.
    pub record: bool,
    /// Receiver of progress updates.
    pub progress: Option<&'a dyn Progress>,
}

#[cfg(feature = "surrogate")]
impl SurrogateRun<'_> {
    /// Builds the surrogate in the current Rayon pool.
    pub(crate) fn execute(&self) -> Result<propaq_surrogate::propagation::BuildOutput> {
        use propaq_surrogate::GateParam;

        let words = self.basis.word_count();
        let algebra = BasisAlgebra {
            basis: self.basis,
            kernel: None,
            forced_kernel: false,
            symbolic: true,
        };
        let layers: Vec<Vec<Gate>> = self
            .layers
            .iter()
            .map(|layer| {
                layer
                    .iter()
                    .map(|gate| Gate {
                        generator: padded(&gate.generator, words),
                        phase: gate.generator_phase,
                        angle: match gate.angle {
                            GateParam::Symbolic { param } => {
                                Angle::Symbol(Scalar::parameter(param as usize))
                            }
                            GateParam::Numeric { angle } => Angle::Number(angle),
                        },
                        source_idx: gate.qiskit_gate_idx,
                    })
                    .collect()
            })
            .collect();
        let (keys, coeffs): (Vec<_>, Vec<_>) = self
            .observable
            .iter()
            .map(|(key, value)| (padded(key, words), *value))
            .unzip();
        propaq_surrogate::propagation::build(propaq_surrogate::propagation::BuildInputs {
            algebra: &algebra,
            kind: self.basis.kind(),
            n_units: self.basis.n_units(),
            keys: &keys.concat(),
            coeffs: &coeffs,
            layers: &layers,
            noise: self.noise,
            cfg: self.truncation,
            initial_state: self.state,
            n_params: self.n_params,
            record: self.record,
            progress: self.progress,
        })
    }
}
