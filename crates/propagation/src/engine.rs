//! Run loop.

use std::sync::Arc;
use std::time::Instant;

use num_complex::Complex64;
use propaq_core::algebra::kind::BasisKind;
use propaq_core::engine::progress::Progress;
use propaq_core::error::{Error, Result};
use propaq_core::policy::noise_resolver::ResolvedNoise;
use propaq_core::policy::term_kernel::LayerContext;
use propaq_core::policy::truncation::ResolvedConfig;

use crate::algebra::{Action, Angle, KeyAlgebra};
use crate::coeff::Coeff;
use crate::exchange::{flat, Exchange, Rotation, HEAVY_ROWS, LIGHT_ROWS};
use crate::flags::{Block, FlaggedGate, BLOCK_GATES};
use crate::frame::{quarter_turns, Frame};
use crate::hook::{
    GateRecord, Hidden, Hook, Operator, Retain, Trigger, TruncationRecord, Update, Visit,
};
use crate::load::{Load, PhaseLoad};
use crate::noise::Noise;
use crate::team::Team;
use crate::truncation::{Limits, Scope};

/// Largest imaginary part of an expectation value, relative to the larger of
/// 1 and the magnitude of the real part.
const REAL_TOLERANCE: f64 = 1e-9;

/// A block uses commutation flags if the previous block changed at most one
/// term in this number. If more terms change, the gates read many of the
/// keys, and the flags remove only a small part of the memory traffic.
const FLAGGED_FRACTION: usize = 4;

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
    /// Measure the division of the work between the threads. This adds a small
    /// cost to each phase.
    pub measure_load: bool,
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
    /// Addition of the exchanged contributions. It includes the truncation
    /// after a gate if the run has no minimum number of terms.
    pub gather: f64,
    /// Passes that complete one gate as in `gather` and apply the next gate as
    /// in `scatter`.
    pub combined: f64,
    /// Separate truncation passes.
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
    /// Number of terms that each gate read, summed over all gates.
    pub visited: usize,
    /// Final terms with a magnitude below the coefficient limit.
    pub terms_below_cutoff: usize,
    /// Bytes of the key columns and the tables at the end of the run.
    pub key_bytes: usize,
    /// Number of worker threads.
    pub workers: usize,
    /// Wall time of each phase.
    pub times: PhaseTimes,
    /// Division of the work between the threads, if the run measures it.
    pub load: Option<Load>,
}

/// Runs `work` and adds its load to one phase of `load`.
fn measured<T>(
    load: &mut Option<Load>,
    phase: impl FnOnce(&mut Load) -> &mut PhaseLoad,
    team: &Team,
    work: impl FnOnce() -> Result<T>,
) -> Result<T> {
    match load {
        Some(load) => phase(load).measure(team, work),
        None => work(),
    }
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
    let measures = inputs.options.measure_load;
    match inputs.algebra.words() {
        1 => Team::run(measures, |team| propagate::<C, H, 1>(team, inputs, hook)),
        2 => Team::run(measures, |team| propagate::<C, H, 2>(team, inputs, hook)),
        4 => Team::run(measures, |team| propagate::<C, H, 4>(team, inputs, hook)),
        8 => Team::run(measures, |team| propagate::<C, H, 8>(team, inputs, hook)),
        16 => Team::run(measures, |team| propagate::<C, H, 16>(team, inputs, hook)),
        32 => Team::run(measures, |team| propagate::<C, H, 32>(team, inputs, hook)),
        64 => Team::run(measures, |team| propagate::<C, H, 64>(team, inputs, hook)),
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
    team: &'a Team,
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
        self.team.each(self.exchange.parts.iter_mut(), |_, part| {
            let (keys, coeffs) = part.columns_mut();
            update(flat(keys), coeffs)
        })?;
        Ok(())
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
        self.team.each(self.exchange.parts.iter_mut(), |_, part| {
            let mut kept = vec![true; part.len()];
            keep(flat(part.keys()), part.coeffs(), &mut kept)?;
            let dead: Vec<u32> = (0u32..)
                .zip(kept)
                .filter_map(|(row, kept)| (!kept).then_some(row))
                .collect();
            part.replace(&dead, &mut Vec::new())
        })?;
        Ok(())
    }
}

/// Input of a truncation pass.
#[derive(Clone, Copy)]
enum Pass {
    /// The stored terms.
    Stored(Scope),
    /// The stored terms and the contributions in the outboxes.
    /// [`Exchange::gather`] describes `unique`.
    Gather { unique: bool },
}

/// How the gates of the current block of [`BLOCK_GATES`] gates find the terms
/// that they change.
enum BlockPlan<const W: usize> {
    /// The run has no current block.
    NotStarted,
    /// The gates of the block with this index read all keys.
    ReadKeys(usize),
    /// The gates read the commutation flags of the block.
    ReadFlags(Arc<Block<W>>),
}

impl<const W: usize> BlockPlan<W> {
    /// Returns the index of the block, or `None` without a block.
    fn index(&self) -> Option<usize> {
        match self {
            Self::NotStarted => None,
            Self::ReadKeys(index) => Some(*index),
            Self::ReadFlags(block) => Some(block.index()),
        }
    }
}

/// State of a run.
struct Run<'a, C, H, const W: usize> {
    team: &'a Team,
    exchange: Exchange<C, W>,
    /// Gates of all layers in order.
    gates: Vec<&'a Gate>,
    plan: BlockPlan<W>,
    limits: Limits<'a>,
    /// Deferred rotations, if the run can use them.
    frame: Option<Frame<W>>,
    hook: &'a mut H,
    times: PhaseTimes,
    load: Option<Load>,
    visited: usize,
    /// True if the last pass applied the next gate.
    started: bool,
}

impl<C: Coeff, H: Hook<C>, const W: usize> Run<'_, C, H, W> {
    /// Applies the limits to the rows in `pass`, changes the number of
    /// partitions if necessary, and reports the pass. `prior` is the number of
    /// terms before the operation.
    ///
    /// If `next` is a rotation, the pass can also apply it to the terms. The
    /// function then sets `started`.
    fn truncate(
        &mut self,
        pass: Pass,
        trigger: Trigger,
        layer: LayerContext,
        gate: (usize, Option<usize>),
        prior: usize,
        next: Option<&Rotation<'_, C, W>>,
    ) -> Result<usize> {
        let Self {
            team,
            exchange,
            limits,
            times,
            load,
            ..
        } = self;
        let mut seconds = 0.0;
        let summary = match pass {
            Pass::Gather { unique } if limits.is_local() => {
                // A partition count that must change waits for a pass that does
                // not start the next gate.
                let next = next.filter(|_| exchange.is_balanced());
                self.started = next.is_some();
                let summary = timed(&mut seconds, || {
                    measured(
                        load,
                        |load| match next {
                            Some(_) => &mut load.combined,
                            None => &mut load.gather,
                        },
                        team,
                        || limits.gather(team, exchange, unique, next, layer),
                    )
                })?;
                if self.started {
                    times.combined += seconds;
                    self.visited += exchange.len();
                } else {
                    times.gather += seconds;
                }
                summary
            }
            _ => {
                if let Pass::Gather { unique } = pass {
                    timed(&mut times.gather, || {
                        measured(
                            load,
                            |load| &mut load.gather,
                            team,
                            || exchange.gather(team, unique, None, |_, _, _| Ok(())),
                        )
                    })?;
                }
                let scope = match pass {
                    Pass::Stored(scope) => scope,
                    Pass::Gather { .. } => Scope::Changed,
                };
                let summary = timed(&mut seconds, || {
                    measured(
                        load,
                        |load| &mut load.gather,
                        team,
                        || limits.apply(team, exchange, scope, layer),
                    )
                })?;
                times.truncation += seconds;
                summary
            }
        };
        if !self.started {
            timed(&mut self.times.balance, || self.exchange.balance(self.team))?;
        }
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
            team: self.team,
            exchange: &mut self.exchange,
            changed: false,
        };
        call(self.hook, &mut view)?;
        if view.changed {
            self.limits.mark_stale();
        }
        Ok(())
    }

    /// Returns gate `index` with the flags of its block, or `None` if the gate
    /// does not use commutation flags.
    ///
    /// The first call for a block decides if its gates use the flags. All gates
    /// of the block must have a commutation mask.
    fn flagged_gate(&mut self, algebra: &dyn KeyAlgebra, index: usize) -> Option<FlaggedGate<W>> {
        // The frame changes the generators, so the later masks are not known.
        if self.frame.is_some() {
            return None;
        }
        let (number, position) = (index / BLOCK_GATES, index % BLOCK_GATES);
        if self.plan.index() != Some(number) {
            let activity = self.exchange.take_activity();
            let gates = self.gates.chunks(BLOCK_GATES).nth(number)?;
            let mask = |gate: &&Gate| {
                let mut mask = [0; W];
                // `Rotation::new` reports the error when the gate runs.
                let has_mask = gate.phase == Complex64::ONE
                    && algebra
                        .commutation_mask(&gate.generator, &mut mask)
                        .unwrap_or(false);
                has_mask.then_some(mask)
            };
            let masks = (activity.changed * FLAGGED_FRACTION <= activity.read)
                .then(|| gates.iter().map(mask).collect::<Option<Vec<_>>>())
                .flatten();
            self.plan = match masks {
                Some(masks) => BlockPlan::ReadFlags(Arc::new(Block::new(number, &masks))),
                None => BlockPlan::ReadKeys(number),
            };
        }
        match &self.plan {
            BlockPlan::ReadFlags(block) => Some(FlaggedGate {
                block: Arc::clone(block),
                position,
            }),
            BlockPlan::NotStarted | BlockPlan::ReadKeys(_) => None,
        }
    }

    /// Returns the rotation of gate `index`, or `None` if the gate needs the
    /// general action or belongs to the frame.
    fn rotation<'g>(
        &mut self,
        algebra: &'g dyn KeyAlgebra,
        index: usize,
    ) -> Result<Option<Rotation<'g, C, W>>> {
        let gate = self.gates[index];
        if !algebra.caps().binary_rotation || gate.phase != Complex64::ONE {
            return Ok(None);
        }
        let mut generator = [0; W];
        generator.copy_from_slice(&gate.generator);
        let mut negative = false;
        if let Some(frame) = &self.frame {
            if quarter_turns(&gate.angle).is_some() {
                return Ok(None);
            }
            (generator, negative) = frame.pull(algebra, generator)?;
        }
        let flagged = self.flagged_gate(algebra, index);
        Rotation::new(algebra, generator, &gate.angle.signed(negative), flagged).map(Some)
    }

    /// Applies gate `index` and leaves the contributions to other rows in the
    /// outboxes. Returns the next pass, or `None` if no term changed.
    fn apply_gate(&mut self, algebra: &dyn KeyAlgebra, index: usize) -> Result<Option<Pass>> {
        let gate = self.gates[index];
        if std::mem::take(&mut self.started) {
            return Ok(Some(Pass::Gather { unique: true }));
        }
        let binary = algebra.caps().binary_rotation && gate.phase == Complex64::ONE;
        if !binary || self.frame.as_ref().is_some_and(Frame::is_full) {
            self.materialize(algebra)?;
        }
        if let Some(frame) = self.frame.as_mut().filter(|_| binary) {
            if let Some(quarters) = quarter_turns(&gate.angle) {
                let mut generator = [0; W];
                generator.copy_from_slice(&gate.generator);
                frame.defer(generator, quarters);
                return Ok(None);
            }
        }
        let rotation = self.rotation(algebra, index)?;
        self.visited += self.exchange.len();
        let Self {
            team,
            exchange,
            times,
            load,
            ..
        } = self;
        let scatter = || match &rotation {
            Some(rotation) => exchange.scatter_rotation(team, rotation),
            None => {
                let action = Action::Gate {
                    generator: &gate.generator,
                    phase: gate.phase,
                    angle: &gate.angle,
                };
                exchange.scatter_action(team, algebra, action)
            }
        };
        timed(&mut times.scatter, || {
            measured(load, |load| &mut load.scatter, team, scatter)
        })?;
        Ok(Some(Pass::Gather { unique: binary }))
    }

    /// Applies the deferred rotations to the terms.
    fn materialize(&mut self, algebra: &dyn KeyAlgebra) -> Result<()> {
        if let Some(frame) = self.frame.as_mut().filter(|frame| !frame.is_empty()) {
            let (team, exchange) = (self.team, &mut self.exchange);
            timed(&mut self.times.frame, || {
                measured(
                    &mut self.load,
                    |load| &mut load.frame,
                    team,
                    || exchange.materialize(team, algebra, frame),
                )
            })?;
            *frame = Frame::new();
        }
        Ok(())
    }
}

fn propagate<C: Coeff, H: Hook<C>, const W: usize>(
    team: &Team,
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
        team,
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
    let rows = if caps.binary_rotation {
        LIGHT_ROWS
    } else {
        HEAVY_ROWS
    };
    let mut run = Run::<C, H, W> {
        team,
        exchange: Exchange::new(team, &keys, coeffs, rows)?,
        gates: layers.iter().flatten().collect(),
        plan: BlockPlan::NotStarted,
        limits,
        frame: framed.then(Frame::new),
        hook,
        times: PhaseTimes::default(),
        load: options.measure_load.then(Load::default),
        visited: 0,
        started: false,
    };
    drop(keys);

    // The number of layers fits in a `u32` after the validation.
    let total = layers.len() as u32;
    let gates = run.gates.len();
    let mut n_terms = Vec::new();
    let mut gate_idx = 0;
    let mut reported = 0;
    let prior = run.exchange.len();
    let first = LayerContext::new(0, total);
    let everything = Pass::Stored(Scope::All);
    let mut terms = run.truncate(everything, Trigger::Initial, first, (0, None), prior, None)?;

    for (index, gates_of_layer) in (0u32..).zip(layers) {
        let layer = LayerContext::new(index, total);
        if let Some(noise) = &noise {
            let Run {
                exchange, times, ..
            } = &mut run;
            let replaced = timed(&mut times.noise, || noise.apply(exchange, layer))?;
            let pass = if replaced && !run.limits.reads_layer() {
                Pass::Stored(Scope::Changed)
            } else {
                everything
            };
            run.truncate(pass, Trigger::Noise, layer, (gate_idx, None), terms, None)?;
            run.observe(|hook, view| hook.after_noise(index as usize, view))?;
            terms = run.exchange.len();
        } else if index > 0 && run.limits.reads_layer() {
            terms = run.truncate(
                everything,
                Trigger::Noise,
                layer,
                (gate_idx, None),
                terms,
                None,
            )?;
        }
        // The engine does nothing between two layers in this case.
        let joined = noise.is_none() && !run.limits.reads_layer();
        for (position, gate) in gates_of_layer.iter().enumerate() {
            let start = Instant::now();
            if let Some(pass) = run.apply_gate(algebra, gate_idx)? {
                let later = joined.then(|| layers[index as usize + 1..].iter().flatten());
                let next = gates_of_layer[position + 1..]
                    .iter()
                    .chain(later.into_iter().flatten())
                    .next()
                    .filter(|_| !run.hook.reads_operator());
                // An error in the next gate must not hide this gate from the
                // hook. The next gate finds the error again.
                let next = next.and_then(|_| run.rotation(algebra, gate_idx + 1).ok().flatten());
                let gate = (gate_idx, gate.source_idx);
                terms = run.truncate(pass, Trigger::Gate, layer, gate, terms, next.as_ref())?;
            }
            let record = GateRecord {
                gate_idx,
                layer_idx: index as usize,
                source_idx: gate.source_idx,
                terms,
                seconds: start.elapsed().as_secs_f64(),
            };
            if run.started {
                run.hook
                    .after_gate(&record, &mut Hidden { words: W, terms })?;
            } else {
                run.observe(|hook, view| hook.after_gate(&record, view))?;
            }
            terms = run.exchange.len();
            if let Some(load) = run.load.as_mut().filter(|load| terms > load.peak.terms) {
                load.peak = run.exchange.sizes();
            }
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
            .expectation(team, algebra, state)?
            .map(real_value)
            .transpose()?,
        None => None,
    };
    let terms_below_cutoff = match truncation.coefficient {
        Some(limit) => {
            let below = |c: &&C| c.magnitude() < limit;
            let counts = team.each(exchange.parts.iter(), |_, part| {
                Ok(part.coeffs().iter().filter(below).count())
            })?;
            counts.into_iter().sum()
        }
        None => 0,
    };
    if let Some(load) = &mut run.load {
        load.last = exchange.sizes();
        load.taken = team.taken();
    }
    let mut output = Output {
        keys: Vec::new(),
        coeffs: Vec::new(),
        terms: exchange.len(),
        expectation_value,
        n_terms,
        visited: run.visited,
        terms_below_cutoff,
        key_bytes: exchange.key_bytes(),
        workers: rayon::current_num_threads(),
        times: run.times,
        load: run.load,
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
