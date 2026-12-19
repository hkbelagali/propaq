//!
//! The one generic run loop.
//!
//! The loop is generic over the basis `A` and the coefficient type `C`.
//! Callers supply `RunGate` values with raw key words and select a runner
//! with `runner_for` or `hooked_runner_for`. Width dispatch lives here too.
//!
//! The loop shape (layers, noise, reclaim, adaptive width) follows the
//! per-basis loops it replaces.
//!

use crate::error::{Error, Result};

use crate::algebra::basis::Basis;
use crate::algebra::coeff::CoeffRepr;
use crate::algebra::strings::BasisString;
use crate::engine::distributed::{PartitionedTermSum, PhaseStats};
use crate::engine::partition::EmitCutoff;
use crate::engine::progress::Progress;
use crate::engine::results::PropagationResult;
use crate::policy::noise::KeyTable;
use crate::policy::noise_resolver::{retabulate, NoiseTable, ResolvedNoise};
use crate::policy::term_kernel::{BatchView, Depends, LayerContext, NoiseKernel, TermView};
use crate::storage::operator_index::Pos;

/// Inline row width the store starts at when nothing bounds a term's support.
pub const INITIAL_INLINE_POSITIONS: usize = 24;

/// Share of overflowed rows that triggers a repack to a wider row.
pub const OVERFLOW_REPACK_THRESHOLD: f64 = 0.20;

/// Widest key the dispatch covers, in bits.
pub const MAX_DISPATCH_BITS: usize = 4096;

/// A basis that has an implementation at every dispatched width.
pub trait BasisAll:
    Basis<1> + Basis<2> + Basis<4> + Basis<8> + Basis<16> + Basis<32> + Basis<64>
{
}

impl<T> BasisAll for T where
    T: Basis<1> + Basis<2> + Basis<4> + Basis<8> + Basis<16> + Basis<32> + Basis<64>
{
}

/// One gate, lowered by a basis crate. The generator is raw words.
pub struct RunGate<C: CoeffRepr> {
    /// Position of the originating qiskit instruction, when there was one.
    pub qiskit_gate_idx: Option<usize>,
    /// Key words of the rotation generator.
    pub generator: Vec<u64>,
    /// Phase that multiplies the generator.
    pub generator_phase: num_complex::Complex64,
    /// Rotation angle, or the parameter index in surrogate mode.
    pub angle: C::GateParam,
}

/// One gate, as the verbose log sees it.
#[derive(Clone, Debug)]
pub struct GateRecord {
    /// Zero-based index of the gate in the run.
    pub gate_idx: usize,
    /// Zero-based index of the layer that holds the gate.
    pub layer_idx: usize,
    /// Position of the originating qiskit instruction, when there was one.
    pub qiskit_gate_idx: Option<usize>,
    /// Number of live terms before the gate.
    pub terms_before: usize,
    /// Number of live terms after the gate and its truncation.
    pub terms_after: usize,
    /// New live-term keys created by branching this gate.
    pub terms_gained: usize,
    /// Number of branches that the emission cutoff declined.
    pub declined: u64,
    /// Sum of the magnitudes of the coefficients that the gate discarded.
    pub discarded_coeff_l1: f64,
    /// Largest magnitude of a coefficient that the gate discarded.
    pub discarded_coeff_max: f64,
    /// Wall time of the gate in milliseconds.
    pub elapsed_ms: f64,
}

/// The result of one run. Terms are raw words, `W` words each at the
/// width the run used. The caller trims them to its own length.
pub struct RunOutput<C> {
    /// Summary values of the run.
    pub result: PropagationResult,
    /// One record per gate if the run logs gates, otherwise empty.
    pub gates: Vec<GateRecord>,
    /// Final terms as key words and coefficients, if the run asked for them.
    pub terms: Option<Vec<(Vec<u64>, C)>>,
    /// Phase timings and kernel counters for the run's log.
    pub phases: PhaseStats,
}

/// Everything one run needs, borrowed.
pub struct RunInputs<'a, C: CoeffRepr> {
    /// Initial terms as key words and coefficients.
    pub observable: &'a [(Vec<u64>, C)],
    /// Layers in Heisenberg execution order. Noise applies before each layer's gates.
    pub layers: &'a [Vec<RunGate<C>>],
    /// Number of units in the system.
    pub n_units: usize,
    /// Number of partitions of the term sum.
    pub partitions: usize,
    /// Truncation and emission cutoff of the run.
    pub cutoff: &'a EmitCutoff,
    /// Noise model applied before each Heisenberg layer's gates, if any.
    pub noise: Option<&'a ResolvedNoise>,
    /// Records the number of live terms after each gate.
    pub collect_counts: bool,
    /// Computational state for the expectation value, if any.
    pub diag_state: Option<&'a [u64]>,
    /// Returns the final terms in the output.
    pub want_terms: bool,
    /// Records one [`GateRecord`] per gate.
    pub log_gates: bool,
    /// Receiver of progress updates, if any.
    pub progress: Option<&'a dyn Progress>,
}

/// Copies raw words into a key. Extra words are dropped, missing ones are zero.
#[inline]
pub fn key_from_words<const W: usize>(words: &[u64]) -> BasisString<W> {
    let mut w = [0u64; W];
    let n = words.len().min(W);
    w[..n].copy_from_slice(&words[..n]);
    BasisString::from_words(w)
}

fn runtime_err(e: impl ToString) -> Error {
    Error::Runtime(e.to_string())
}

fn propagation_err(error: crate::engine::partition::PropagationError) -> Error {
    match error {
        crate::engine::partition::PropagationError::Policy(error) => error,
        error => runtime_err(error),
    }
}

/// What a hook learns about the gate that just ran.
pub struct GateCtx {
    /// Zero-based index of the gate in the run.
    pub gate_idx: usize,
    /// Zero-based index of the layer that holds the gate.
    pub layer_idx: usize,
    /// Position of the originating qiskit instruction, when there was one.
    pub qiskit_gate_idx: Option<usize>,
    /// Time of the rotation step in milliseconds. It is zero when `H::ACTIVE` is false.
    pub rotate_ms: f64,
}

/// A hook into the run loop. It lets a caller work on the operator after
/// each gate and after the last gate. The surrogate build uses it to
/// truncate symbolic coefficients and to compile them.
///
/// The methods are generic, so a hook is a type parameter of the loop and
/// not a trait object. `NoHook` does nothing and compiles to no code.
pub trait GateHook<C: CoeffRepr>: Sync {
    /// False for a hook that does nothing. The loop skips the calls.
    const ACTIVE: bool = true;
    /// True if the hook truncates the operator itself. The loop then applies
    /// only the lossless part of the cutoff.
    const MANAGES_TRUNCATION: bool = false;

    /// Records a completed gate. Return true when the hook consumes the
    /// record instead of retaining it in the run output.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if recording fails. The run stops after this error.
    fn on_gate_record(&self, _record: &GateRecord) -> std::io::Result<bool> {
        Ok(false)
    }

    /// Called after each gate, with the operator.
    fn after_gate<A, P, const W: usize>(
        &self,
        _op: &mut PartitionedTermSum<C, P, W>,
        _ctx: &GateCtx,
    ) where
        A: Basis<W>,
        P: Pos,
    {
    }

    /// Called after the noise of each layer, with the operator.
    fn after_noise<A, P, const W: usize>(
        &self,
        _op: &mut PartitionedTermSum<C, P, W>,
        _ctx: &GateCtx,
    ) where
        A: Basis<W>,
        P: Pos,
    {
    }

    /// Called once, after the last gate. `inline_positions` is the row width of the run.
    fn finish<A, P, const W: usize>(&self, _op: &mut PartitionedTermSum<C, P, W>, _n_units: usize)
    where
        A: Basis<W>,
        P: Pos,
    {
    }

    /// Advances the progress bar. The default shows the term count.
    fn tick(&self, progress: &dyn Progress, advance: usize, n_terms: usize) {
        progress.tick(advance, n_terms);
    }
}

/// The hook that does nothing.
pub struct NoHook;

impl<C: CoeffRepr> GateHook<C> for NoHook {
    const ACTIVE: bool = false;
}

/// The one-layer noise kernel uses the table entry of a term's `noise_key` as its factor.
struct KeyedKernel<A, const W: usize> {
    table: KeyTable,
    runtime_basis: Option<std::sync::Arc<crate::algebra::compiled::CompiledBasis>>,
    _basis: std::marker::PhantomData<fn() -> A>,
}

impl<A: Basis<W>, const W: usize> NoiseKernel for KeyedKernel<A, W> {
    fn depends(&self) -> Depends {
        Depends::KEY
    }

    #[inline]
    fn factor(&self, term: TermView<'_>) -> Result<f64> {
        let key = key_from_words::<W>(term.words);
        let noise_key = if let Some(basis) = &self.runtime_basis {
            basis
                .integer_query_batch(term.words, 1, true)
                .map_err(runtime_err)?[0]
        } else {
            A::noise_key(&key, term.n_units)
        };
        Ok(self.table.get(noise_key))
    }

    fn factor_batch(&self, batch: &BatchView<'_>, out: &mut [f64]) -> Result<()> {
        if let Some(basis) = &self.runtime_basis {
            let keys = basis
                .integer_query_batch(batch.words(), batch.len(), true)
                .map_err(runtime_err)?;
            for (output, key) in out.iter_mut().zip(keys) {
                *output = self.table.get(key);
            }
        } else {
            for (i, slot) in out.iter_mut().enumerate().take(batch.len()) {
                *slot = self.factor(batch.term(i))?;
            }
        }
        Ok(())
    }
}

/// Runs one circuit at a fixed storage width.
///
/// # Errors
///
/// Returns an error if the noise model needs a program that the basis does
/// not define, if the compiled basis does not match the run width, if the
/// circuit has more than `u32::MAX` layers, if a partition reaches the term
/// index ceiling, if a gate or a noise callback fails, if a compiled query
/// fails, or if the expectation value is not real for a basis with an action.
pub fn run_at_width<A, C, const W: usize, P>(inp: &RunInputs<'_, C>) -> Result<RunOutput<C>>
where
    A: Basis<W>,
    C: CoeffRepr,
    P: Pos,
{
    run_at_width_hooked::<A, C, NoHook, W, P>(inp, &NoHook)
}

/// Runs one circuit at a fixed storage width, with a hook.
pub fn run_at_width_hooked<A, C, H, const W: usize, P>(
    inp: &RunInputs<'_, C>,
    hook: &H,
) -> Result<RunOutput<C>>
where
    A: Basis<W>,
    C: CoeffRepr,
    H: GateHook<C>,
    P: Pos,
{
    let profile_start = std::env::var_os("PROPAQ_WORKER_STATS").map(|_| std::time::Instant::now());
    let n_units = inp.n_units;
    let noise = inp.noise;
    if C::SYMBOLIC_ACTION && inp.cutoff.term.is_some() {
        return Err(Error::Value(
            "compiled truncation predicates require numerical coefficients".into(),
        ));
    }
    let mut cutoff = if H::MANAGES_TRUNCATION {
        inp.cutoff.lossless()
    } else {
        inp.cutoff.clone()
    };
    if cutoff.runtime_basis.is_none()
        && matches!(noise, Some(ResolvedNoise::BasisAction(_)))
        && !A::HAS_NOISE_ACTION
    {
        return Err(runtime_err("this basis has no compiled noise method"));
    }
    if cutoff.runtime_basis.is_none()
        && matches!(noise, Some(ResolvedNoise::KeyTable(_)))
        && !<A as Basis<W>>::HAS_NOISE_KEY
    {
        return Err(runtime_err(
            "this basis has no noise_key program, so a KeyedNoiseModel cannot apply",
        ));
    }
    let n_layers = u32::try_from(inp.layers.len())
        .map_err(|_| Error::Value("a circuit can have at most u32::MAX layers".into()))?;
    if let Some(basis) = cutoff.runtime_basis.as_ref() {
        if basis.n_units() != n_units
            || basis.word_count() != W
            || basis.bits_per_unit() == 0
            || (C::SYMBOLIC_ACTION && basis.symbolic_action.is_none())
            || (!C::SYMBOLIC_ACTION
                && basis.dynamic_action.is_none()
                && basis.fixed_action.is_none())
        {
            return Err(runtime_err(
                "compiled basis descriptor does not match this run",
            ));
        }
        if matches!(noise, Some(ResolvedNoise::BasisAction(_)))
            && !basis.has_flag(crate::algebra::compiled::FLAG_HAS_NOISE_ACTION)
        {
            return Err(runtime_err("compiled basis has no noise action"));
        }
        if matches!(noise, Some(ResolvedNoise::KeyTable(_)))
            && (!basis.has_flag(crate::algebra::compiled::FLAG_HAS_NOISE_KEY)
                || basis.noise_key.is_none())
        {
            return Err(runtime_err("compiled basis has no noise_key query"));
        }
        if cutoff.use_keep
            && basis.has_flag(crate::algebra::compiled::FLAG_HAS_KEEP)
            && basis.keep.is_none()
        {
            return Err(runtime_err("compiled basis has no keep query"));
        }
        if cutoff.max_weight.is_some() && basis.weight.is_none() {
            return Err(runtime_err("compiled basis has no weight query"));
        }
    }
    if let Some(kernel) = &inp.cutoff.term {
        let (kind, bits_per_unit) = cutoff
            .runtime_basis
            .as_ref()
            .map_or((A::KIND, A::BITS_PER_UNIT), |basis| {
                (basis.kind(), basis.bits_per_unit())
            });
        kernel.validate_geometry(kind, n_units, bits_per_unit)?;
    }
    let key_bits = cutoff
        .runtime_basis
        .as_ref()
        .map_or_else(
            || A::BITS_PER_UNIT.saturating_mul(n_units),
            |basis| basis.bits_per_unit().saturating_mul(n_units),
        )
        .min(W * 64);
    let position_bound = if cutoff.min_terms.is_none() {
        cutoff.max_weight.and_then(|weight| {
            cutoff
                .runtime_basis
                .as_ref()
                .and_then(|basis| basis.max_positions_per_weight())
                .or(A::MAX_POSITIONS_PER_WEIGHT)
                .map(|scale| scale.saturating_mul(weight as usize).min(key_bits))
        })
    } else {
        None
    };
    let inline_positions = position_bound
        .unwrap_or(INITIAL_INLINE_POSITIONS.min(key_bits))
        .max(1);
    let adaptive_width = position_bound.is_none();
    let mut op: PartitionedTermSum<C, P, W> =
        PartitionedTermSum::with_inline_positions(n_units, inp.partitions, inline_positions);
    op.set_runtime_basis(
        cutoff.runtime_basis.clone(),
        cutoff.runtime_query_failed.clone(),
    );

    // Clifford frames only exist for the +-1 class.
    let supports_frame = cutoff.runtime_basis.as_ref().map_or(
        <A as Basis<W>>::SUPPORTS_FRAME
            && !<A as Basis<W>>::HAS_ACTION
            && !<A as Basis<W>>::HAS_KEEP,
        |basis| {
            basis.has_flag(crate::algebra::compiled::FLAG_SUPPORTS_FRAME)
                && !basis.has_flag(crate::algebra::compiled::FLAG_HAS_KEEP)
        },
    );
    if !supports_frame
        || cutoff.depends_on_key()
        || noise.is_some_and(ResolvedNoise::depends_on_key)
    {
        op.set_defer_cliffords(false);
    }
    let runtime_canonical = if let Some(basis) = cutoff.runtime_basis.as_ref() {
        let mut keys = Vec::with_capacity(inp.observable.len() * W);
        for (words, _) in inp.observable {
            keys.extend_from_slice(key_from_words::<W>(words).words());
        }
        if basis.canonical.is_some() {
            Some(
                basis
                    .canonical_batch(&keys, inp.observable.len())
                    .map_err(runtime_err)?,
            )
        } else {
            Some(keys)
        }
    } else {
        None
    };
    let initial = inp
        .observable
        .iter()
        .enumerate()
        .filter_map(|(i, (words, coeff))| {
            let key = if let Some(canonical) = runtime_canonical.as_ref() {
                let start = i * W;
                key_from_words::<W>(&canonical[start..start + W])
            } else {
                A::canonical_key(&key_from_words::<W>(words), n_units)
            };
            let c = coeff.clone();
            c.is_nonzero().then_some((key, c))
        });
    op.add_many(initial).map_err(runtime_err)?;

    op.retain::<A>(|_, c| c.is_nonzero()).map_err(runtime_err)?;
    let initial_cutoff = inp.cutoff.at_size(op.len());
    op.try_retain::<crate::engine::partition::PropagationError>(|key, c| {
        Ok(initial_cutoff.admits_initial::<A, C, W>(key, c, n_units)?)
    })
    .map_err(propagation_err)?;
    drop(initial_cutoff);
    let initialized_ns = profile_start.map(|start| start.elapsed().as_nanos());
    let mut n_terms = Vec::new();
    let mut gate_records: Vec<GateRecord> = Vec::new();
    let mut gate_idx = 0usize;
    let mut layer_table: NoiseTable = Vec::new();
    for (layer_idx, layer) in inp.layers.iter().enumerate() {
        // `layer_idx` is below `n_layers`, which fits in `u32`.
        cutoff.layer = LayerContext::new(layer_idx as u32, n_layers);
        if let Some(noise) = noise {
            match noise {
                ResolvedNoise::BasisAction(strength) => {
                    op.apply_noise_action::<A>(*strength, &cutoff)
                        .map_err(propagation_err)?;
                }
                ResolvedNoise::UniformRate(rate) => {
                    let mut factors = std::collections::HashMap::new();
                    op.try_scale_by_weight::<A, std::convert::Infallible>(|w| {
                        Ok(*factors.entry(w).or_insert_with(|| (-rate * w as f64).exp()))
                    })
                    .unwrap_or_else(|never| match never {});
                }
                ResolvedNoise::WeightCallback(factor) => {
                    let mut factors = std::collections::HashMap::new();
                    op.try_scale_by_weight::<A, crate::error::Error>(|w| {
                        if let Some(value) = factors.get(&w) {
                            return Ok(*value);
                        }
                        let value = factor(w)?;
                        factors.insert(w, value);
                        Ok(value)
                    })?;
                }
                ResolvedNoise::WeightTable(table) => {
                    op.scale_by_weight::<A>(|w| table[(w as usize).min(table.len() - 1)]);
                }
                ResolvedNoise::CompiledWeightTable(table) => {
                    op.scale_by_weight_table::<A>(table)?;
                }
                ResolvedNoise::LayeredWeightTable(kernel) => {
                    retabulate(
                        kernel.as_ref(),
                        cutoff
                            .runtime_basis
                            .as_ref()
                            .map_or(A::KIND, |basis| basis.kind()),
                        n_units,
                        cutoff.layer,
                        &mut layer_table,
                    )?;
                    op.scale_by_weight_table::<A>(&layer_table)?;
                }
                ResolvedNoise::TermKernel(kernel) => {
                    op.scale_by_key::<A>(kernel.as_ref(), cutoff.layer)?;
                }
                ResolvedNoise::KeyTable(model) => {
                    let kernel = KeyedKernel::<A, W> {
                        table: model.table_for(layer_idx),
                        runtime_basis: cutoff.runtime_basis.clone(),
                        _basis: std::marker::PhantomData,
                    };
                    op.scale_by_key::<A>(&kernel, cutoff.layer)?;
                }
                ResolvedNoise::TermCallback(factor) => {
                    op.try_scale_by_key::<A, crate::error::Error>(|key, weight| {
                        factor(key.words(), weight)
                    })?;
                }
            }
            if !matches!(noise, ResolvedNoise::BasisAction(_)) {
                op.reclaim::<A>(&cutoff).map_err(propagation_err)?;
            }
        }
        if noise.is_some() && H::ACTIVE {
            hook.after_noise::<A, P, W>(
                &mut op,
                &GateCtx {
                    gate_idx,
                    layer_idx,
                    qiskit_gate_idx: None,
                    rotate_ms: 0.0,
                },
            );
        }
        if adaptive_width {
            op.repack_if_overflowing(OVERFLOW_REPACK_THRESHOLD);
        }
        for gate in layer {
            if cutoff.runtime_basis.is_none()
                && gate.generator_phase != num_complex::Complex64::new(1.0, 0.0)
                && !A::HAS_GENERATOR_PHASE
            {
                return Err(runtime_err("this basis does not accept generator_phase"));
            }
            if let Some(basis) = cutoff.runtime_basis.as_ref() {
                if gate.generator_phase != num_complex::Complex64::new(1.0, 0.0)
                    && !basis.has_flag(crate::algebra::compiled::FLAG_HAS_GENERATOR_PHASE)
                {
                    return Err(runtime_err(
                        "compiled basis does not accept generator_phase",
                    ));
                }
            }
            let gen: BasisString<W> = key_from_words::<W>(&gate.generator);
            let (before, declined_before, l1_before, t0) = if inp.log_gates {
                (
                    op.len(),
                    op.scan_counts().1,
                    op.discard_stats().0,
                    Some(std::time::Instant::now()),
                )
            } else {
                (0, 0, 0.0, None)
            };
            let hook_t0 = H::ACTIVE.then(std::time::Instant::now);
            let gained = op
                .apply_phased_rotation::<A>(&gen, &gate.angle, gate.generator_phase, &cutoff)
                .map_err(propagation_err)?;
            let rotate_ms = hook_t0.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
            if let Some(t0) = t0 {
                let (l1_after, discarded_coeff_max) = op.discard_stats();
                let record = GateRecord {
                    gate_idx,
                    layer_idx,
                    qiskit_gate_idx: gate.qiskit_gate_idx,
                    terms_before: before,
                    terms_after: op.len(),
                    terms_gained: gained,
                    declined: op.scan_counts().1 - declined_before,
                    discarded_coeff_l1: l1_after - l1_before,
                    discarded_coeff_max,
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
                };
                if !hook.on_gate_record(&record)? {
                    gate_records.push(record);
                }
            }
            if H::ACTIVE {
                hook.after_gate::<A, P, W>(
                    &mut op,
                    &GateCtx {
                        gate_idx,
                        layer_idx,
                        qiskit_gate_idx: gate.qiskit_gate_idx,
                        rotate_ms,
                    },
                );
            }
            gate_idx += 1;
            if inp.collect_counts {
                n_terms.push(op.len());
            }
            if let Some(p) = inp.progress {
                if gate_idx.is_multiple_of(p.every()) {
                    hook.tick(p, p.every(), op.len());
                }
            }
        }
    }

    if let Some(p) = inp.progress {
        let remainder = gate_idx % p.every();
        if remainder != 0 {
            hook.tick(p, remainder, op.len());
        }
    }

    let gates_finished_ns = profile_start.map(|start| start.elapsed().as_nanos());
    let phases = op.phase_stats(inline_positions);
    if H::ACTIVE {
        hook.finish::<A, P, W>(&mut op, n_units);
    }

    let readout_start = profile_start.map(|_| std::time::Instant::now());
    let terms = inp.want_terms.then(|| {
        op.iter::<A>()
            .map(|(key, sign, c)| {
                let mut coeff = c.clone();
                coeff.scale_real(sign);
                (key.words().to_vec(), coeff)
            })
            .collect::<Vec<_>>()
    });
    let value = inp
        .diag_state
        .map_or(num_complex::Complex64::new(0.0, 0.0), |f| {
            op.expectation_complex::<A>(f)
        });
    if cutoff
        .runtime_query_failed
        .load(std::sync::atomic::Ordering::Relaxed)
    {
        return Err(Error::Runtime("compiled basis query failed".into()));
    }
    if A::HAS_ACTION && value.im.abs() > 1e-9 * value.re.abs().max(1.0) {
        return Err(Error::Value(
            "expectation_value requires a real expectation; use propagate() for a complex observable".into(),
        ));
    }
    let expectation_value = value.re;
    if let (Some(initial), Some(gates), Some(readout)) =
        (initialized_ns, gates_finished_ns, readout_start)
    {
        eprintln!(
            "{{\"propaq_run_stats\":{{\"initial_ns\":{initial},\"gates_ns\":{},\"readout_ns\":{}}}}}",
            gates - initial, readout.elapsed().as_nanos(),
        );
    }
    let terms_below_cutoff = cutoff.min_coeff.map_or(0, |c| op.terms_below(c));
    Ok(RunOutput {
        gates: gate_records,
        phases,
        result: PropagationResult {
            n_terms,
            expectation_value,
            sparse_key_bytes: op.key_bytes(),
            terms_below_cutoff,
        },
        terms,
    })
}

/// The width ladder maps each key size to its storage width and position type.
/// `$pick!(W, Pos)` gives the value for one rung.
macro_rules! width_ladder {
    ($bits:expr, $pick:ident) => {{
        let bits = $bits;
        if bits <= 64 {
            Some($pick!(1, u8))
        } else if bits <= 128 {
            Some($pick!(2, u8))
        } else if bits <= 256 {
            Some($pick!(4, u16))
        } else if bits <= 512 {
            Some($pick!(8, u16))
        } else if bits <= 1024 {
            Some($pick!(16, u16))
        } else if bits <= 2048 {
            Some($pick!(32, u16))
        } else if bits <= 4096 {
            Some($pick!(64, u16))
        } else {
            None
        }
    }};
}

/// A run at one fixed width.
pub type Runner<C> = for<'a> fn(&RunInputs<'a, C>) -> Result<RunOutput<C>>;

/// Picks the monomorphized runner for a key of `bits` bits.
/// Returns `None` when the key is wider than `MAX_DISPATCH_BITS`.
pub fn runner_for<A: BasisAll, C: CoeffRepr>(bits: usize) -> Option<Runner<C>> {
    macro_rules! pick {
        ($w:expr, $pos:ty) => {
            run_at_width::<A, C, $w, $pos>
        };
    }
    width_ladder!(bits, pick)
}

/// A run at one fixed width, with a hook.
pub type HookRunner<C, H> = for<'a> fn(&RunInputs<'a, C>, &H) -> Result<RunOutput<C>>;

/// Like `runner_for`, for a run with a hook.
pub fn hooked_runner_for<A: BasisAll, C: CoeffRepr, H: GateHook<C>>(
    bits: usize,
) -> Option<HookRunner<C, H>> {
    macro_rules! pick {
        ($w:expr, $pos:ty) => {
            run_at_width_hooked::<A, C, H, $w, $pos>
        };
    }
    width_ladder!(bits, pick)
}
