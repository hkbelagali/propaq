//! Run loop.

use std::time::Instant;

use num_complex::Complex64;
use propaq_core::algebra::basis::BasisKind;
use propaq_core::engine::progress::Progress;
use propaq_core::error::{Error, Result};
use propaq_core::policy::noise_resolver::ResolvedNoise;
use propaq_core::policy::term_kernel::LayerContext;
use propaq_core::policy::truncation::ResolvedConfig;
use rayon::prelude::*;

use crate::algebra::{Action, Angle, KeyAlgebra};
use crate::coeff::Coeff;
use crate::exchange::{flat, Exchange, Workers};
use crate::frame::{quarter_turns, Frame};
use crate::hook::{GateRecord, Hook, Operator, Retain, Trigger, TruncationRecord, Update, Visit};
use crate::noise::Noise;
use crate::truncation::{Limits, Scope};

/// Largest imaginary part of an expectation value, relative to the larger of
/// 1 and the magnitude of the real part.
const REAL_TOLERANCE: f64 = 1e-9;

/// One gate of the circuit.
#[derive(Clone)]
pub struct Gate {
    /// Key words of the generator.
    pub generator: Vec<u64>,
    /// Phase of the generator.
    pub phase: Complex64,
    /// Rotation angle.
    pub angle: Angle,
    /// Source instruction index, if the circuit has one.
    pub source_idx: Option<usize>,
}

/// Optional outputs and reports of a run.
#[derive(Clone, Copy, Default)]
pub struct Options<'a> {
    /// Record the number of terms after each gate.
    pub collect_counts: bool,
    /// Return the final terms.
    pub return_terms: bool,
    /// Computational state for the expectation value.
    pub state: Option<&'a [u64]>,
    /// Receiver of progress updates.
    pub progress: Option<&'a dyn Progress>,
}

/// Inputs of a run.
pub struct Inputs<'a, C> {
    /// Algebra of the basis.
    pub algebra: &'a dyn KeyAlgebra,
    /// Basis identity that the compiled policies read.
    pub kind: BasisKind,
    /// System size.
    pub n_units: usize,
    /// Key words of the observable in row order. Keys can repeat.
    pub keys: &'a [u64],
    /// One coefficient for each key.
    pub coeffs: Vec<C>,
    /// Layers in Heisenberg order. Each layer is a list of gates in order.
    pub layers: &'a [Vec<Gate>],
    /// Noise model.
    pub noise: Option<&'a ResolvedNoise>,
    /// Truncation limits.
    pub truncation: &'a ResolvedConfig,
    /// Optional outputs and reports.
    pub options: Options<'a>,
}

/// Wall time of each phase in seconds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PhaseTimes {
    /// Application of gates to the terms of each partition.
    pub scatter: f64,
    /// Addition of the exchanged contributions.
    pub gather: f64,
    /// Truncation passes.
    pub truncation: f64,
    /// Noise.
    pub noise: f64,
    /// Changes of the number of partitions.
    pub balance: f64,
    /// Application of deferred Clifford rotations to the terms.
    pub frame: f64,
}

/// Outputs of a run.
#[derive(Clone, Debug, Default)]
pub struct Output<C> {
    /// Final key words in row order. Empty unless the run returns terms.
    pub keys: Vec<u64>,
    /// Final coefficients. Empty unless the run returns terms.
    pub coeffs: Vec<C>,
    /// Number of final terms.
    pub terms: usize,
    /// Real part of the expectation value. It is `None` without a state or
    /// with a symbolic coefficient type.
    pub expectation_value: Option<f64>,
    /// Number of terms after each gate, if the run collects counts.
    pub n_terms: Vec<usize>,
    /// Final terms with a magnitude below the coefficient limit.
    pub terms_below_cutoff: usize,
    /// Bytes of the key columns and the tables at the end of the run.
    pub key_bytes: usize,
    /// Number of worker threads.
    pub workers: usize,
    /// Wall time of each phase.
    pub times: PhaseTimes,
}

/// Runs `work` and adds its wall time to `total`.
fn timed<T>(total: &mut f64, work: impl FnOnce() -> Result<T>) -> Result<T> {
    let start = Instant::now();
    let result = work();
    *total += start.elapsed().as_secs_f64();
    result
}

fn value_error<T>(message: &str) -> Result<T> {
    Err(Error::Value(message.into()))
}

/// Propagates an observable through a circuit.
///
/// The run uses the Rayon pool of the caller.
///
/// # Errors
///
/// Returns an error if the inputs are not compatible, if a function of the
/// basis, a policy or the hook fails, if a partition has too many terms, or if
/// the expectation value is not real.
pub fn run<C: Coeff, H: Hook<C>>(inputs: Inputs<'_, C>, hook: &mut H) -> Result<Output<C>> {
    validate(&inputs)?;
    match inputs.algebra.words() {
        1 => propagate::<C, H, 1>(inputs, hook),
        2 => propagate::<C, H, 2>(inputs, hook),
        4 => propagate::<C, H, 4>(inputs, hook),
        8 => propagate::<C, H, 8>(inputs, hook),
        16 => propagate::<C, H, 16>(inputs, hook),
        32 => propagate::<C, H, 32>(inputs, hook),
        64 => propagate::<C, H, 64>(inputs, hook),
        words if words > 64 => value_error("the basis is too large for a key of 4096 bits"),
        _ => value_error("the number of key words must be a power of two"),
    }
}

fn validate<C: Coeff>(inputs: &Inputs<'_, C>) -> Result<()> {
    let (words, caps) = (inputs.algebra.words(), inputs.algebra.caps());
    if words == 0 {
        return value_error("the number of key words must be a power of two");
    }
    if inputs.coeffs.len().checked_mul(words) != Some(inputs.keys.len()) {
        return value_error("the key width differs from the width of the basis");
    }
    if u32::try_from(inputs.layers.len()).is_err() {
        return value_error("the circuit has too many layers");
    }
    for gate in inputs.layers.iter().flatten() {
        if gate.generator.len() != words {
            return value_error("a generator width differs from the width of the basis");
        }
        if gate.phase != Complex64::new(1.0, 0.0) && !caps.generator_phase {
            return value_error("the basis does not accept a generator phase");
        }
    }
    let limits = inputs.truncation;
    if !caps.weight && (limits.weight.is_some() || limits.compiled.is_some()) {
        return value_error("the truncation needs a weight, and the basis has none");
    }
    if limits.compiled.is_some() && !C::NUMERIC {
        return value_error("a compiled truncation predicate needs numerical coefficients");
    }
    if matches!(inputs.noise, Some(ResolvedNoise::BasisAction(_))) && !caps.noise_action {
        return Err(Error::Runtime("compiled basis has no noise action".into()));
    }
    let supported = match inputs.noise {
        None => true,
        Some(ResolvedNoise::BasisAction(_)) => caps.noise_action,
        Some(ResolvedNoise::KeyTable(_)) => caps.noise_key,
        Some(_) => caps.weight,
    };
    if !supported {
        return value_error("the noise model needs a function that the basis does not have");
    }
    if inputs.options.state.is_some() && !caps.overlap {
        return value_error("the basis has no overlap with a computational state");
    }
    Ok(())
}

/// Operator access for a hook.
struct View<'a, C, const W: usize> {
    exchange: &'a mut Exchange<C, W>,
    changed: bool,
}

impl<C: Coeff, const W: usize> Operator<C> for View<'_, C, W> {
    fn words(&self) -> usize {
        W
    }

    fn len(&self) -> usize {
        self.exchange.len()
    }

    fn for_each(&self, visit: &mut Visit<'_, C>) -> Result<()> {
        for part in &self.exchange.parts {
            visit(flat(part.keys()), part.coeffs())?;
        }
        Ok(())
    }

    fn update(&mut self, update: &Update<'_, C>) -> Result<()> {
        self.changed = true;
        self.exchange.parts.par_iter_mut().try_for_each(|part| {
            let (keys, coeffs) = part.columns_mut();
            update(flat(keys), coeffs)
        })
    }

    fn replace(&mut self, replace: &mut dyn FnMut(&[C]) -> Result<Vec<C>>) -> Result<()> {
        self.changed = true;
        let mut all = Vec::with_capacity(self.len());
        for part in &self.exchange.parts {
            all.extend_from_slice(part.coeffs());
        }
        let new = replace(&all)?;
        if new.len() != all.len() {
            return value_error("a replacement changed the number of coefficients");
        }
        let mut new = new.into_iter();
        for part in &mut self.exchange.parts {
            for (old, new) in part.columns_mut().1.iter_mut().zip(&mut new) {
                *old = new;
            }
        }
        Ok(())
    }

    fn retain(&mut self, keep: &Retain<'_, C>) -> Result<()> {
        self.exchange.parts.par_iter_mut().try_for_each(|part| {
            let mut kept = vec![true; part.len()];
            keep(flat(part.keys()), part.coeffs(), &mut kept)?;
            let dead: Vec<u32> = (0u32..)
                .zip(kept)
                .filter_map(|(row, kept)| (!kept).then_some(row))
                .collect();
            part.remove(&dead);
            Ok(())
        })
    }
}

/// Position in the circuit and the state of a run.
struct Run<'a, C, H, const W: usize> {
    exchange: Exchange<C, W>,
    limits: Limits<'a>,
    /// Deferred rotations, if the run can use them.
    frame: Option<Frame<W>>,
    workers: Workers,
    hook: &'a mut H,
    times: PhaseTimes,
}

impl<C: Coeff, H: Hook<C>, const W: usize> Run<'_, C, H, W> {
    /// Applies the limits, changes the number of partitions if necessary, and
    /// reports the pass. `prior` is the number of terms before the operation.
    fn truncate(
        &mut self,
        scope: Scope,
        trigger: Trigger,
        layer: LayerContext,
        gate: (usize, Option<usize>),
        prior: usize,
    ) -> Result<usize> {
        let start = Instant::now();
        let summary = self.limits.apply(&mut self.exchange, scope, layer)?;
        let seconds = start.elapsed().as_secs_f64();
        self.times.truncation += seconds;
        timed(&mut self.times.balance, || self.exchange.balance())?;
        if self.hook.wants_truncation() {
            self.hook.on_truncation(&TruncationRecord {
                gate_idx: gate.0,
                layer_idx: layer.index as usize,
                source_idx: gate.1,
                trigger,
                terms_before: summary.before,
                terms_after: summary.after,
                terms_gained: summary.before.saturating_sub(prior),
                terms_discarded: summary.discarded,
                discarded_l1: summary.l1,
                discarded_max: summary.max,
                seconds,
            })?;
        }
        Ok(summary.after)
    }

    /// Gives the operator to a function of the hook.
    fn observe(
        &mut self,
        call: impl FnOnce(&mut H, &mut dyn Operator<C>) -> Result<()>,
    ) -> Result<()> {
        let mut view = View {
            exchange: &mut self.exchange,
            changed: false,
        };
        call(self.hook, &mut view)?;
        if view.changed {
            self.limits.mark_stale();
        }
        Ok(())
    }

    /// Applies one gate. Returns false if the terms did not change.
    fn apply_gate(&mut self, algebra: &dyn KeyAlgebra, gate: &Gate) -> Result<bool> {
        let mut generator = [0; W];
        generator.copy_from_slice(&gate.generator);
        let one = Complex64::new(1.0, 0.0);
        let binary = algebra.caps().binary_rotation && gate.phase == one;
        let mut angle = gate.angle.signed(false);
        if !binary || self.frame.as_ref().is_some_and(Frame::is_full) {
            self.materialize(algebra)?;
        }
        if let Some(frame) = self.frame.as_mut().filter(|_| binary) {
            if let Some(quarters) = quarter_turns(&gate.angle) {
                frame.defer(generator, quarters);
                return Ok(false);
            }
            let negative;
            (generator, negative) = frame.pull(algebra, generator)?;
            angle = gate.angle.signed(negative);
        }
        let Self {
            exchange,
            workers,
            times,
            ..
        } = self;
        timed(&mut times.scatter, || {
            if binary {
                return exchange.scatter_rotation(algebra, &generator, &angle);
            }
            let action = Action::Gate {
                generator: &generator,
                phase: gate.phase,
                angle: &gate.angle,
            };
            exchange.scatter_action(algebra, action, workers)
        })?;
        timed(&mut times.gather, || exchange.gather(binary))?;
        Ok(true)
    }

    /// Applies the deferred rotations to the terms.
    fn materialize(&mut self, algebra: &dyn KeyAlgebra) -> Result<()> {
        if let Some(frame) = self.frame.as_mut().filter(|frame| !frame.is_empty()) {
            let exchange = &mut self.exchange;
            timed(&mut self.times.frame, || {
                exchange.materialize(algebra, frame)
            })?;
            *frame = Frame::new();
        }
        Ok(())
    }
}

fn propagate<C: Coeff, H: Hook<C>, const W: usize>(
    inputs: Inputs<'_, C>,
    hook: &mut H,
) -> Result<Output<C>> {
    let Inputs {
        algebra,
        kind,
        n_units,
        keys,
        coeffs,
        layers,
        noise,
        truncation,
        options,
    } = inputs;
    let noise = noise.map(|model| Noise {
        model,
        algebra,
        kind,
        n_units,
    });
    let mut keys = keys.to_vec();
    algebra.canonicalize(&mut keys)?;
    let limits = Limits::new(algebra, kind, n_units, truncation);
    let caps = algebra.caps();
    let framed = caps.clifford_frame && caps.binary_rotation && noise.is_none() && !limits.any();
    let mut run = Run::<C, H, W> {
        exchange: Exchange::new(&keys, coeffs)?,
        limits,
        frame: framed.then(Frame::new),
        workers: Workers::new(),
        hook,
        times: PhaseTimes::default(),
    };
    drop(keys);

    // The number of layers fits in a `u32` after the validation.
    let total = layers.len() as u32;
    let gates: usize = layers.iter().map(Vec::len).sum();
    let mut n_terms = Vec::new();
    let mut gate_idx = 0;
    let mut reported = 0;
    let prior = run.exchange.len();
    let first = LayerContext::new(0, total);
    let mut terms = run.truncate(Scope::All, Trigger::Initial, first, (0, None), prior)?;

    for (index, gates_of_layer) in (0u32..).zip(layers) {
        let layer = LayerContext::new(index, total);
        if let Some(noise) = &noise {
            let Run {
                exchange,
                workers,
                times,
                ..
            } = &mut run;
            let replaced = timed(&mut times.noise, || noise.apply(exchange, layer, workers))?;
            let scope = if replaced { Scope::Changed } else { Scope::All };
            run.truncate(scope, Trigger::Noise, layer, (gate_idx, None), terms)?;
            run.observe(|hook, view| hook.after_noise(index as usize, view))?;
            terms = run.exchange.len();
        } else if index > 0 && run.limits.reads_layer() {
            terms = run.truncate(Scope::All, Trigger::Noise, layer, (gate_idx, None), terms)?;
        }
        for gate in gates_of_layer {
            let start = Instant::now();
            if run.apply_gate(algebra, gate)? {
                let position = (gate_idx, gate.source_idx);
                terms = run.truncate(Scope::Changed, Trigger::Gate, layer, position, terms)?;
            }
            let record = GateRecord {
                gate_idx,
                layer_idx: index as usize,
                source_idx: gate.source_idx,
                terms,
                seconds: start.elapsed().as_secs_f64(),
            };
            run.observe(|hook, view| hook.after_gate(&record, view))?;
            terms = run.exchange.len();
            gate_idx += 1;
            if options.collect_counts {
                n_terms.push(terms);
            }
            if let Some(progress) = options.progress {
                if gate_idx - reported >= progress.every().max(1) || gate_idx == gates {
                    progress.tick(gate_idx - reported, terms);
                    reported = gate_idx;
                }
            }
        }
    }
    run.materialize(algebra)?;
    run.observe(|hook, view| hook.finish(view))?;

    let exchange = run.exchange;
    let expectation_value = match options.state {
        Some(state) => exchange
            .expectation(algebra, state)?
            .map(real_value)
            .transpose()?,
        None => None,
    };
    let terms_below_cutoff = truncation.coefficient.map_or(0, |limit| {
        let below = |c: &&C| c.magnitude() < limit;
        let parts = exchange.parts.par_iter();
        parts.map(|p| p.coeffs().iter().filter(below).count()).sum()
    });
    let mut output = Output {
        keys: Vec::new(),
        coeffs: Vec::new(),
        terms: exchange.len(),
        expectation_value,
        n_terms,
        terms_below_cutoff,
        key_bytes: exchange.key_bytes(),
        workers: rayon::current_num_threads(),
        times: run.times,
    };
    if options.return_terms {
        output.keys.reserve_exact(output.terms * W);
        output.coeffs.reserve_exact(output.terms);
        for part in exchange.parts {
            output.keys.extend_from_slice(flat(part.keys()));
            output.coeffs.extend_from_slice(part.coeffs());
        }
    }
    Ok(output)
}

fn real_value(value: Complex64) -> Result<f64> {
    if value.im.abs() > REAL_TOLERANCE * value.re.abs().max(1.0) {
        return value_error(
            "expectation_value requires a real expectation; use propagate() for a complex observable",
        );
    }
    Ok(value.re)
}
