//! Noise models after resolution to the form the engine applies.

use crate::algebra::basis::BasisKind;
use crate::error::Result;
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
    /// Plugin factor by weight and layer, tabulated again for each layer.
    LayeredWeightTable(Arc<dyn NoiseKernel>),
    /// Plugin factor that reads the key words of each term.
    TermKernel(Arc<dyn NoiseKernel>),
    /// Damping factor computed from the key words by a callback.
    TermCallback(Arc<TermCallback>),
    /// Damping factor looked up by the noise key of each term.
    KeyTable(KeyedFactors),
}
impl ResolvedNoise {
    /// Whether this resolved model requires a term key rather than weight alone.
    pub fn depends_on_key(&self) -> bool {
        matches!(
            self,
            Self::TermKernel(_) | Self::TermCallback(_) | Self::KeyTable(_) | Self::BasisAction(_)
        )
    }
}
/// Fills `out` with the factors of `kernel` for weights 0 to `max_weight` in
/// layer `layer`.
pub fn retabulate(
    kernel: &dyn NoiseKernel,
    basis_kind: BasisKind,
    max_weight: usize,
    layer: LayerContext,
    out: &mut NoiseTable,
) {
    out.clear();
    out.reserve(max_weight + 1);
    for w in 0..=max_weight {
        out.push(kernel.factor(TermView {
            basis_kind,
            words: &[],
            n_units: max_weight,
            // Weights are at most the number of key bits, so they fit in `u32`.
            weight: w as u32,
            layer,
        }));
    }
}
