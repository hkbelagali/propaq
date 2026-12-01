use crate::algebra::basis::BasisKind;
use crate::error::Result;
use crate::policy::noise::KeyedFactors;
use crate::policy::term_kernel::{LayerContext, NoiseKernel, TermView};
use std::sync::Arc;
pub type NoiseTable = Vec<f64>;
pub type WeightCallback = dyn Fn(u32) -> Result<f64> + Send + Sync;
pub type TermCallback = dyn Fn(&[u64], u32) -> Result<f64> + Send + Sync;
pub enum ResolvedNoise {
    BasisAction(f64),
    UniformRate(f64),
    WeightCallback(Arc<WeightCallback>),
    WeightTable(NoiseTable),
    LayeredWeightTable(Arc<dyn NoiseKernel>),
    TermKernel(Arc<dyn NoiseKernel>),
    TermCallback(Arc<TermCallback>),
    KeyTable(KeyedFactors),
}
impl ResolvedNoise {
    pub fn depends_on_key(&self) -> bool {
        matches!(
            self,
            Self::TermKernel(_) | Self::TermCallback(_) | Self::KeyTable(_) | Self::BasisAction(_)
        )
    }
}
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
            weight: w as u32,
            layer,
        }));
    }
}
