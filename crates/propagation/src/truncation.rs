//! Truncation limits on merged coefficients.

use std::sync::Arc;

use propaq_core::algebra::basis::BasisKind;
use propaq_core::error::Result;
use propaq_core::policy::term_kernel::{BatchView, Depends, LayerContext, TruncationKernel};
use propaq_core::policy::truncation::ResolvedConfig;
use rayon::prelude::*;

use crate::algebra::KeyAlgebra;
use crate::coeff::Coeff;
use crate::exchange::{flat, Changes, Exchange, BATCH};
use crate::partition::Partition;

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

/// Buffers for the limits of one batch.
#[derive(Default)]
struct Buffers {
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

    /// Inserts the arrivals, and removes exact zeros and the terms that fail a
    /// limit.
    ///
    /// The floor compares with the number of nonzero terms before the pass. If
    /// the floor prevents the limits, the next active pass examines all rows.
    pub(crate) fn apply<C: Coeff, const W: usize>(
        &mut self,
        exchange: &mut Exchange<C, W>,
        scope: Scope,
        layer: LayerContext,
    ) -> Result<Summary> {
        let arrivals: usize = exchange.changes.iter().map(|c| c.arrivals.len()).sum();
        let zeros: usize = match scope {
            Scope::Changed => exchange.changes.iter().map(|c| c.zeros).sum(),
            Scope::All => exchange
                .parts
                .par_iter()
                .map(|part| part.coeffs().iter().filter(|c| c.is_zero()).count())
                .sum(),
        };
        let before = exchange.len() + arrivals - zeros;
        let active = self.any() && before >= self.min_terms;
        // A predicate with a counter runs for each live term in each pass.
        let scope = if active && (self.stale || self.kernel_reads(Depends::STATE)) {
            Scope::All
        } else {
            scope
        };
        let this = &*self;
        let parts = exchange
            .parts
            .par_iter_mut()
            .zip(&mut exchange.changes)
            .map(|(part, changes)| this.filter(part, changes, scope, active, layer))
            .collect::<Result<Vec<_>>>()?;
        self.stale = self.any() && !active;
        let mut summary = Summary {
            before,
            after: exchange.len(),
            ..Summary::default()
        };
        for (discarded, l1, max) in parts {
            summary.discarded += discarded;
            summary.l1 += l1;
            summary.max = summary.max.max(max);
        }
        Ok(summary)
    }

    /// Returns the number, the sum and the largest magnitude of the nonzero
    /// terms that the pass removes from one partition.
    fn filter<C: Coeff, const W: usize>(
        &self,
        part: &mut Partition<C, W>,
        changes: &mut Changes<C, W>,
        scope: Scope,
        active: bool,
        layer: LayerContext,
    ) -> Result<(usize, f64, f64)> {
        let mut totals = (0, 0.0, 0.0f64);
        let mut dead = Vec::new();
        let mut buffers = Buffers::default();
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
        let full =
            self.kernel.is_some() || (changes.replaced && (self.weight.is_some() || self.keep));
        if active && scope == Scope::All {
            for (batch, (keys, coeffs)) in keys.chunks(BATCH).zip(coeffs.chunks(BATCH)).enumerate()
            {
                self.examine(keys, coeffs.iter(), layer, &mut buffers)?;
                for (index, coeff) in coeffs.iter().enumerate() {
                    if !buffers.kept[index] {
                        discard(coeff);
                        dead.push((batch * BATCH + index) as u32);
                    }
                }
            }
        } else if active && full {
            let rows: Vec<usize> = changes.rows.iter().collect();
            for rows in rows.chunks(BATCH) {
                let gathered: Vec<_> = rows.iter().map(|&row| keys[row]).collect();
                let selected = rows.iter().map(|&row| &coeffs[row]);
                self.examine(&gathered, selected, layer, &mut buffers)?;
                for (&row, _) in rows.iter().zip(&buffers.kept).filter(|(_, kept)| !**kept) {
                    discard(&coeffs[row]);
                    dead.push(row as u32);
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
        let arrivals = std::mem::take(&mut changes.arrivals);
        let mut kept = vec![true; arrivals.len()];
        let reads_key = self.weight.is_some() || self.kernel.is_some() || self.keep;
        if active && !reads_key {
            for ((_, _, coeff), kept) in arrivals.iter().zip(&mut kept) {
                if self
                    .coefficient
                    .is_some_and(|limit| coeff.magnitude() < limit)
                {
                    *kept = false;
                    discard(coeff);
                }
            }
        } else if active {
            for (arrivals, kept) in arrivals.chunks(BATCH).zip(kept.chunks_mut(BATCH)) {
                let gathered: Vec<_> = arrivals.iter().map(|(_, key, _)| *key).collect();
                let coeffs = arrivals.iter().map(|(_, _, coeff)| coeff);
                self.examine(&gathered, coeffs, layer, &mut buffers)?;
                kept.copy_from_slice(&buffers.kept);
                for ((_, _, coeff), _) in arrivals.iter().zip(kept).filter(|(_, kept)| !**kept) {
                    discard(coeff);
                }
            }
        }
        part.remove(&dead);
        part.reserve(kept.iter().filter(|&&kept| kept).count());
        for ((hash, key, coeff), _) in arrivals.into_iter().zip(kept).filter(|(_, kept)| *kept) {
            part.push(hash, key, coeff)?;
        }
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
