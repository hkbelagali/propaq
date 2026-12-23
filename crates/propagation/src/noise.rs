//! Noise factors on the terms of the operator.

use propaq_core::algebra::basis::BasisKind;
use propaq_core::error::{Error, Result};
use propaq_core::policy::noise_resolver::{retabulate, ResolvedNoise};
use propaq_core::policy::term_kernel::{BatchView, LayerContext};
use rayon::prelude::*;

use crate::algebra::{Action, KeyAlgebra};
use crate::coeff::Coeff;
use crate::exchange::{flat, Exchange, Workers, BATCH};

/// A noise model with the geometry of the run.
pub(crate) struct Noise<'a> {
    pub(crate) model: &'a ResolvedNoise,
    pub(crate) algebra: &'a dyn KeyAlgebra,
    pub(crate) kind: BasisKind,
    pub(crate) n_units: usize,
}

fn lookup(table: &[f64], weight: u32) -> Result<f64> {
    table
        .get(weight as usize)
        .copied()
        .ok_or_else(|| Error::Value(format!("the noise table has no factor for weight {weight}")))
}

impl Noise<'_> {
    /// Applies the noise of one layer to every term.
    ///
    /// Returns true if the terms were replaced by a noise action.
    pub(crate) fn apply<C: Coeff, const W: usize>(
        &self,
        exchange: &mut Exchange<C, W>,
        layer: LayerContext,
        workers: &Workers,
    ) -> Result<bool> {
        match self.model {
            ResolvedNoise::BasisAction(strength) => {
                let action = Action::Noise {
                    strength: *strength,
                    layer: layer.index,
                };
                exchange.scatter_action(self.algebra, action, workers)?;
                exchange.gather(false)?;
                return Ok(true);
            }
            ResolvedNoise::UniformRate(rate) => {
                self.damp(exchange, |weight| Ok((-rate * f64::from(weight)).exp()))?;
            }
            ResolvedNoise::WeightTable(table) | ResolvedNoise::CompiledWeightTable(table) => {
                self.damp(exchange, |weight| lookup(table, weight))?;
            }
            ResolvedNoise::LayeredWeightTable(kernel) => {
                let mut table = Vec::new();
                retabulate(kernel.as_ref(), self.kind, self.n_units, layer, &mut table)?;
                self.damp(exchange, |weight| lookup(&table, weight))?;
            }
            ResolvedNoise::WeightCallback(callback) => {
                self.damp(exchange, |weight| callback(weight))?;
            }
            ResolvedNoise::TermKernel(kernel) => {
                self.scale(exchange, |words, factors| {
                    let mut weights = vec![0; factors.len()];
                    self.algebra.weights(words, &mut weights)?;
                    let batch = BatchView::new(self.kind, words, W, &weights, self.n_units, layer);
                    kernel.factor_batch(&batch, factors)
                })?;
            }
            ResolvedNoise::TermCallback(callback) => {
                self.scale(exchange, |words, factors| {
                    let mut weights = vec![0; factors.len()];
                    self.algebra.weights(words, &mut weights)?;
                    for ((key, weight), factor) in
                        words.chunks_exact(W).zip(weights).zip(factors.iter_mut())
                    {
                        *factor = callback(key, weight)?;
                    }
                    Ok(())
                })?;
            }
            ResolvedNoise::KeyTable(factors) => {
                let table = factors.table_for(layer.index as usize);
                self.scale(exchange, |words, factors| {
                    let mut noise_keys = vec![0; factors.len()];
                    self.algebra.noise_keys(words, &mut noise_keys)?;
                    for (factor, key) in factors.iter_mut().zip(noise_keys) {
                        *factor = table.get(key);
                    }
                    Ok(())
                })?;
            }
        }
        Ok(false)
    }

    /// Multiplies each term by a function of its weight. The function runs
    /// once for each weight that occurs, in increasing order.
    fn damp<C: Coeff, const W: usize>(
        &self,
        exchange: &mut Exchange<C, W>,
        factor: impl Fn(u32) -> Result<f64>,
    ) -> Result<()> {
        let present = exchange
            .parts
            .par_iter()
            .map(|part| {
                let mut present = Vec::new();
                let mut weights = [0; BATCH];
                for keys in part.keys().chunks(BATCH) {
                    let weights = &mut weights[..keys.len()];
                    self.algebra.weights(flat(keys), weights)?;
                    for weight in weights.iter().map(|&weight| weight as usize) {
                        if weight >= present.len() {
                            present.resize(weight + 1, false);
                        }
                        present[weight] = true;
                    }
                }
                Ok::<_, Error>(present)
            })
            .try_reduce(Vec::new, |mut a, mut b| {
                if a.len() < b.len() {
                    std::mem::swap(&mut a, &mut b);
                }
                a.iter_mut().zip(b).for_each(|(a, b)| *a |= b);
                Ok(a)
            })?;
        let table = present
            .iter()
            .zip(0u32..)
            .map(|(&present, weight)| if present { factor(weight) } else { Ok(1.0) })
            .collect::<Result<Vec<f64>>>()?;
        self.scale(exchange, |words, factors| {
            let mut weights = vec![0; factors.len()];
            self.algebra.weights(words, &mut weights)?;
            for (factor, weight) in factors.iter_mut().zip(weights) {
                *factor = lookup(&table, weight)?;
            }
            Ok(())
        })
    }

    /// Multiplies each batch of terms by the factors that `fill` writes.
    fn scale<C: Coeff, const W: usize>(
        &self,
        exchange: &mut Exchange<C, W>,
        fill: impl Fn(&[u64], &mut [f64]) -> Result<()> + Sync,
    ) -> Result<()> {
        exchange.parts.par_iter_mut().try_for_each(|part| {
            let mut factors = [1.0; BATCH];
            let (keys, coeffs) = part.columns_mut();
            for (keys, coeffs) in keys.chunks(BATCH).zip(coeffs.chunks_mut(BATCH)) {
                let factors = &mut factors[..keys.len()];
                fill(flat(keys), factors)?;
                for (coeff, factor) in coeffs.iter_mut().zip(factors.iter()) {
                    coeff.scale(*factor);
                }
            }
            Ok(())
        })
    }
}
