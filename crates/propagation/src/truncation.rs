//! Truncation limits on merged coefficients.

use std::sync::Arc;

use propaq_core::algebra::kind::BasisKind;
use propaq_core::error::Result;
use propaq_core::policy::term_kernel::{BatchView, Depends, LayerContext, TruncationKernel};
use propaq_core::policy::truncation::ResolvedConfig;

use crate::algebra::KeyAlgebra;
use crate::coeff::Coeff;
use crate::exchange::{flat, Changes, Exchange, Rotation, Workspace, BATCH};
use crate::partition::Partition;
use crate::team::Team;

/// Rows that a pass examines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Scope {
    /// The rows that the last operation changed.
    Changed,
    /// All rows.
    All,
}

/// Counts and discarded magnitudes of one pass.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Summary {
    pub(crate) before: usize,
    pub(crate) after: usize,
    pub(crate) discarded: usize,
    pub(crate) l1: f64,
    pub(crate) max: f64,
}

impl Summary {
    /// Adds the results of [`Limits::filter`] for all partitions.
    fn new(after: usize, parts: Vec<(usize, f64, f64)>) -> Self {
        let mut summary = Self {
            after,
            ..Self::default()
        };
        for (discarded, l1, max) in parts {
            summary.discarded += discarded;
            summary.l1 += l1;
            summary.max = summary.max.max(max);
        }
        // Exact zeros do not count as terms.
        summary.before = after + summary.discarded;
        summary
    }
}

/// Returns the number of terms with the arrivals and without exact zeros.
///
/// Only the rows in `scope` can be zero.
fn live<C: Coeff, const W: usize>(
    team: &Team,
    exchange: &Exchange<C, W>,
    scope: Scope,
) -> Result<usize> {
    let parts = exchange.parts.iter().zip(&exchange.changes);
    let counts = team.each(parts, |_, (part, changes)| {
        let coeffs = part.coeffs();
        let zeros = match scope {
            Scope::Changed => changes.rows.iter().filter(|&r| coeffs[r].is_zero()).count(),
            Scope::All => coeffs.iter().filter(|c| c.is_zero()).count(),
        };
        Ok(part.len() + changes.arrivals.len() - zeros)
    })?;
    Ok(counts.into_iter().sum())
}

/// Term limits of a run.
pub(crate) struct Limits<'a> {
    algebra: &'a dyn KeyAlgebra,
    kind: BasisKind,
    n_units: usize,
    weight: Option<u32>,
    coefficient: Option<f64>,
    kernel: Option<Arc<dyn TruncationKernel>>,
    keep: bool,
    min_terms: usize,
    /// True if the operator can hold terms that did not pass the limits.
    stale: bool,
}

/// Buffers for a pass on one partition.
#[derive(Default)]
pub(crate) struct Buffers {
    /// Rows that fail a limit.
    dead: Vec<u32>,
    /// Rows of a batch.
    rows: Vec<usize>,
    /// Results for the arrivals of all batches.
    arrivals: Vec<bool>,
    weights: Vec<u32>,
    magnitudes: Vec<f64>,
    kept: Vec<bool>,
    flags: Vec<bool>,
    bytes: Vec<u8>,
}

impl<'a> Limits<'a> {
    pub(crate) fn new(
        algebra: &'a dyn KeyAlgebra,
        kind: BasisKind,
        n_units: usize,
        config: &ResolvedConfig,
    ) -> Self {
        Self {
            algebra,
            kind,
            n_units,
            weight: config.weight,
            coefficient: config.coefficient,
            kernel: config.compiled.clone(),
            keep: algebra.caps().keep,
            min_terms: config.min_terms.unwrap_or(0),
            stale: true,
        }
    }

    /// True if the run has a limit on the terms.
    pub(crate) fn any(&self) -> bool {
        self.weight.is_some() || self.coefficient.is_some() || self.kernel.is_some() || self.keep
    }

    fn kernel_reads(&self, input: Depends) -> bool {
        self.kernel
            .as_ref()
            .is_some_and(|kernel| kernel.depends().contains(input))
    }

    /// True if a new layer can change the result for a term that no gate
    /// changed.
    pub(crate) fn reads_layer(&self) -> bool {
        self.kernel_reads(Depends::LAYER)
    }

    /// Records that the coefficients changed outside a gate.
    pub(crate) fn mark_stale(&mut self) {
        self.stale = true;
    }

    /// True if a partition can apply the limits before the other partitions
    /// have their contributions. A floor needs the number of all terms first.
    pub(crate) fn is_local(&self) -> bool {
        !self.any() || self.min_terms == 0
    }

    fn scope(&self, scope: Scope, active: bool) -> Scope {
        // A predicate with a counter runs for each live term in each pass.
        if active && (self.stale || self.kernel_reads(Depends::STATE)) {
            Scope::All
        } else {
            scope
        }
    }

    /// Adds the contributions in the outboxes and applies the limits in one
    /// pass. The limits must be local.
    ///
    /// [`Exchange::gather`] describes `unique` and `next`.
    pub(crate) fn gather<C: Coeff, const W: usize>(
        &mut self,
        team: &Team,
        exchange: &mut Exchange<C, W>,
        unique: bool,
        next: Option<&Rotation<'_, C, W>>,
        layer: LayerContext,
    ) -> Result<Summary> {
        let active = self.any();
        let scope = self.scope(Scope::Changed, active);
        let this = &*self;
        let parts = exchange.gather(team, unique, next, |part, changes, workspace| {
            this.filter(part, changes, workspace, scope, active, layer)
        })?;
        self.stale = false;
        Ok(Summary::new(exchange.len(), parts))
    }

    /// Inserts the arrivals, and removes exact zeros and the terms that fail a
    /// limit.
    ///
    /// The floor compares with the number of nonzero terms before the pass. If
    /// the floor prevents the limits, the next active pass examines all rows.
    pub(crate) fn apply<C: Coeff, const W: usize>(
        &mut self,
        team: &Team,
        exchange: &mut Exchange<C, W>,
        scope: Scope,
        layer: LayerContext,
    ) -> Result<Summary> {
        let active =
            self.any() && (self.min_terms == 0 || live(team, exchange, scope)? >= self.min_terms);
        let scope = self.scope(scope, active);
        let this = &*self;
        let parts = exchange.parts.iter_mut().zip(&mut exchange.changes);
        let workers = &exchange.workers;
        let parts = team.each(parts, |_, (part, changes)| {
            this.filter(part, changes, &mut workers.lock(), scope, active, layer)
        })?;
        self.stale = self.any() && !active;
        Ok(Summary::new(exchange.len(), parts))
    }

    /// Returns the number, the sum and the largest magnitude of the nonzero
    /// terms that the pass removes from one partition.
    fn filter<C: Coeff, const W: usize>(
        &self,
        part: &mut Partition<C, W>,
        changes: &mut Changes<C, W>,
        workspace: &mut Workspace<C, W>,
        scope: Scope,
        active: bool,
        layer: LayerContext,
    ) -> Result<(usize, f64, f64)> {
        let mut totals = (0, 0.0, 0.0f64);
        let Workspace {
            gathered, limits, ..
        } = workspace;
        let buffers = limits;
        let mut dead = std::mem::take(&mut buffers.dead);
        dead.clear();
        let mut discard = |coeff: &C| {
            if !coeff.is_zero() {
                let magnitude = coeff.magnitude();
                totals.0 += 1;
                totals.1 += magnitude;
                totals.2 = totals.2.max(magnitude);
            }
        };
        let (keys, coeffs) = (part.keys(), part.coeffs());
        // The weight and the keep rule read only the key. A row that was in
        // the operator before a rotation already meets them.
        let full = self.kernel.is_some() || (changes.grown && (self.weight.is_some() || self.keep));
        if active && scope == Scope::All {
            for (batch, (keys, coeffs)) in keys.chunks(BATCH).zip(coeffs.chunks(BATCH)).enumerate()
            {
                self.examine(keys, coeffs.iter(), layer, buffers)?;
                for (index, coeff) in coeffs.iter().enumerate() {
                    if !buffers.kept[index] {
                        discard(coeff);
                        dead.push((batch * BATCH + index) as u32);
                    }
                }
            }
        } else if active && full {
            let mut changed = changes.rows.iter();
            loop {
                let mut rows = std::mem::take(&mut buffers.rows);
                rows.clear();
                rows.extend(changed.by_ref().take(BATCH));
                gathered.clear();
                gathered.extend(rows.iter().map(|&row| keys[row]));
                let selected = rows.iter().map(|&row| &coeffs[row]);
                self.examine(gathered, selected, layer, buffers)?;
                for (&row, _) in rows.iter().zip(&buffers.kept).filter(|(_, kept)| !**kept) {
                    discard(&coeffs[row]);
                    dead.push(row as u32);
                }
                let is_last = rows.len() < BATCH;
                buffers.rows = rows;
                if is_last {
                    break;
                }
            }
        } else if scope == Scope::All {
            dead.extend((0..coeffs.len() as u32).filter(|&r| coeffs[r as usize].is_zero()));
        } else {
            let limit = self.coefficient.filter(|_| active);
            for row in changes.rows.iter() {
                let coeff = &coeffs[row];
                if coeff.is_zero() || limit.is_some_and(|limit| coeff.magnitude() < limit) {
                    discard(coeff);
                    dead.push(row as u32);
                }
            }
        }
        let arrivals = &mut changes.arrivals;
        if active && (self.weight.is_some() || self.kernel.is_some() || self.keep) {
            buffers.arrivals.clear();
            for arrivals in arrivals.chunks(BATCH) {
                gathered.clear();
                gathered.extend(arrivals.iter().map(|arrival| arrival.key));
                let coeffs = arrivals.iter().map(|arrival| &arrival.coeff);
                self.examine(gathered, coeffs, layer, buffers)?;
                buffers.arrivals.extend_from_slice(&buffers.kept);
            }
            let mut kept = buffers.arrivals.iter().copied();
            arrivals.retain(|arrival| {
                let kept = kept.next().unwrap_or(true);
                if !kept {
                    discard(&arrival.coeff);
                }
                kept
            });
        } else if let Some(limit) = self.coefficient.filter(|_| active) {
            arrivals.retain(|arrival| {
                // A magnitude that is not a number is not less than the limit.
                let below = arrival.coeff.magnitude() < limit;
                if below {
                    discard(&arrival.coeff);
                }
                !below
            });
        }
        part.replace(&dead, arrivals)?;
        buffers.dead = dead;
        Ok(totals)
    }

    /// Sets `buffers.kept` to the result of all limits for one batch.
    fn examine<'c, C: Coeff, const W: usize>(
        &self,
        keys: &[[u64; W]],
        coeffs: impl Iterator<Item = &'c C>,
        layer: LayerContext,
        buffers: &mut Buffers,
    ) -> Result<()> {
        let words = flat(keys);
        buffers.magnitudes.clear();
        buffers.kept.clear();
        for coeff in coeffs {
            let magnitude = coeff.magnitude();
            buffers.magnitudes.push(magnitude);
            // A magnitude that is not a number is not less than the limit.
            let below = self.coefficient.is_some_and(|limit| magnitude < limit);
            buffers.kept.push(!coeff.is_zero() && !below);
        }
        if self.weight.is_some() || self.kernel.is_some() {
            buffers.weights.resize(keys.len(), 0);
            self.algebra.weights(words, &mut buffers.weights)?;
        }
        if let Some(limit) = self.weight {
            for (kept, weight) in buffers.kept.iter_mut().zip(&buffers.weights) {
                *kept &= *weight <= limit;
            }
        }
        if self.keep {
            buffers.flags.resize(keys.len(), true);
            self.algebra.keep(words, &mut buffers.flags)?;
            for (kept, flag) in buffers.kept.iter_mut().zip(&buffers.flags) {
                *kept &= flag;
            }
        }
        if let Some(kernel) = &self.kernel {
            buffers.bytes.resize(keys.len(), 0);
            let batch = BatchView::new(self.kind, words, W, &buffers.weights, self.n_units, layer);
            kernel.keep_batch(&batch, &buffers.magnitudes, &mut buffers.bytes)?;
            for (kept, byte) in buffers.kept.iter_mut().zip(&buffers.bytes) {
                *kept &= *byte != 0;
            }
        }
        Ok(())
    }
}
