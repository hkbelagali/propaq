//! Noise models after resolution to the form the engine applies.

use crate::algebra::basis::BasisKind;
use crate::error::{Error, Result};
use crate::policy::noise::KeyedFactors;
use crate::policy::term_kernel::{LayerContext, NoiseKernel, TermView};
use std::sync::Arc;
/// Damping factors indexed by term weight.
pub type NoiseTable = Vec<f64>;
/// Callback that returns the damping factor of a term weight.
pub type WeightCallback = dyn Fn(u32) -> Result<f64> + Send + Sync;
/// Callback that returns the damping factor of a term from its key words and
/// weight.
pub type TermCallback = dyn Fn(&[u64], u32) -> Result<f64> + Send + Sync;
/// Noise model that the engine applies before each Heisenberg layer's gates.
pub enum ResolvedNoise {
    /// Compiled noise action of the basis, with this strength.
    BasisAction(f64),
    /// Damping `exp(-rate * w)` for a term of weight `w`.
    UniformRate(f64),
    /// Damping factor computed from the weight by a callback.
    WeightCallback(Arc<WeightCallback>),
    /// Damping factor looked up by weight.
    WeightTable(NoiseTable),
    /// Compiled factor by weight, tabulated again for each layer.
    LayeredWeightTable(Arc<dyn NoiseKernel>),
    /// Compiled factor table for a proven weight domain.
    CompiledWeightTable(NoiseTable),
    /// Compiled factor evaluated for every term.
    TermKernel(Arc<dyn NoiseKernel>),
    /// Damping factor computed from the key words by a callback.
    TermCallback(Arc<TermCallback>),
    /// Damping factor looked up by the noise key of each term.
    KeyTable(KeyedFactors),
}
impl ResolvedNoise {
    /// Whether this model must apply to the physical term store.
    pub fn depends_on_key(&self) -> bool {
        matches!(
            self,
            Self::TermKernel(_) | Self::TermCallback(_) | Self::KeyTable(_) | Self::BasisAction(_)
        )
    }
}
/// Fills `out` with the factors of `kernel` for weights 0 to `n_units` in
/// layer `layer`.
///
/// # Errors
///
/// Returns an error if the kernel cannot evaluate a factor.
pub fn retabulate(
    kernel: &dyn NoiseKernel,
    basis_kind: BasisKind,
    n_units: usize,
    layer: LayerContext,
    out: &mut NoiseTable,
) -> Result<()> {
    let maximum = u32::try_from(n_units)
        .map_err(|_| Error::Value("the weight table exceeds the supported weight range".into()))?;
    let len = n_units
        .checked_add(1)
        .ok_or_else(|| Error::Value("the weight table exceeds the supported length".into()))?;
    out.clear();
    out.reserve(len);
    for weight in 0..=maximum {
        out.push(kernel.factor(TermView {
            basis_kind,
            words: &[],
            n_units,
            weight,
            layer,
        })?);
    }
    Ok(())
}
