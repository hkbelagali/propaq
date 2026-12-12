//!
//! Custom noise and truncation models that require an
//! individual term's key are implemented as a plugin ABI.
//!

use crate::algebra::basis::BasisKind;

/// What a plugin reads, and therefore how the engine may evaluate it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Depends(u32);

impl Depends {
    /// A function of term weight alone.
    pub const NONE: Self = Depends(0);
    /// Reads the term's key words.
    pub const KEY: Self = Depends(1 << 0);
    /// Reads the layer index / layer count.
    pub const LAYER: Self = Depends(1 << 1);
    /// Every bit this build understands.
    pub const KNOWN: u32 = 0b11;

    /// The declaration a plugin returned, if every bit is one we understand.
    pub const fn from_bits(bits: u32) -> Option<Self> {
        if bits & !Self::KNOWN != 0 {
            return None;
        }
        Some(Depends(bits))
    }

    /// Returns the raw declaration bits.
    #[inline]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Returns true if every bit of `other` is set in `self`.
    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    /// True when the plugin reads the term's key words.
    #[inline]
    pub const fn key(self) -> bool {
        self.contains(Self::KEY)
    }

    /// True when the plugin reads the layer index.
    #[inline]
    pub const fn layer(self) -> bool {
        self.contains(Self::LAYER)
    }
}

impl std::ops::BitOr for Depends {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Depends(self.0 | rhs.0)
    }
}

/// Where in the circuit a call is being made.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LayerContext {
    /// Zero-based index of the layer being applied.
    pub index: u32,
    /// Layers in the circuit.
    pub total: u32,
}

impl LayerContext {
    /// Creates the context for layer `index` of `total` layers.
    #[inline]
    pub const fn new(index: u32, total: u32) -> Self {
        LayerContext { index, total }
    }
}

/// A wrapper on the term view for the plugin.
pub struct TermView<'a> {
    /// Which algebra the words belong to.
    pub basis_kind: BasisKind,
    /// The term's key, as raw storage words. Empty when the caller is a
    /// weight-only path, which only happens for a plugin that declared no
    /// `Depends::KEY`.
    pub words: &'a [u64],
    /// Number of basis units. Each Majorana unit contains two Majorana operators.
    pub n_units: usize,
    /// The term's weight, as the basis defines it.
    pub weight: u32,
    /// Where in the circuit this call is happening.
    pub layer: LayerContext,
}

/// A borrowed batch of terms for a batched kernel call.
///
/// The batch holds `len()` keys of `stride()` words each in one contiguous
/// slice, and one weight for each key. The view never allocates. The
/// constructor checks the slice lengths once per batch, so a kernel can index
/// the slices without further checks.
#[derive(Clone, Copy, Debug)]
pub struct BatchView<'a> {
    basis_kind: BasisKind,
    words: &'a [u64],
    stride: usize,
    weights: &'a [u32],
    n_units: usize,
    layer: LayerContext,
}

impl<'a> BatchView<'a> {
    /// Creates a view of `weights.len()` terms.
    ///
    /// `words` holds the keys in term order, `stride` words for each key.
    ///
    /// # Panics
    ///
    /// Panics if `words.len()` is not `weights.len() * stride`. A caller that
    /// builds the buffers itself always meets this contract.
    pub fn new(
        basis_kind: BasisKind,
        words: &'a [u64],
        stride: usize,
        weights: &'a [u32],
        n_units: usize,
        layer: LayerContext,
    ) -> Self {
        assert_eq!(
            Some(words.len()),
            weights.len().checked_mul(stride),
            "batch key buffer length"
        );
        BatchView {
            basis_kind,
            words,
            stride,
            weights,
            n_units,
            layer,
        }
    }

    /// Number of terms in the batch.
    #[inline]
    pub fn len(&self) -> usize {
        self.weights.len()
    }

    /// True when the batch has no terms.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.weights.is_empty()
    }

    /// Which algebra the keys belong to.
    #[inline]
    pub fn basis_kind(&self) -> BasisKind {
        self.basis_kind
    }

    /// All key words, `len() * stride()` words in term order.
    #[inline]
    pub fn words(&self) -> &'a [u64] {
        self.words
    }

    /// Words of one key.
    #[inline]
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// One weight for each term, as the basis defines it.
    #[inline]
    pub fn weights(&self) -> &'a [u32] {
        self.weights
    }

    /// Qubits or modes the operator is sized for.
    #[inline]
    pub fn n_units(&self) -> usize {
        self.n_units
    }

    /// Where in the circuit this call happens.
    #[inline]
    pub fn layer(&self) -> LayerContext {
        self.layer
    }

    /// The scalar view of term `index`.
    ///
    /// # Panics
    ///
    /// Panics if `index >= self.len()`.
    #[inline]
    pub fn term(&self, index: usize) -> TermView<'a> {
        TermView {
            basis_kind: self.basis_kind,
            words: &self.words[index * self.stride..(index + 1) * self.stride],
            n_units: self.n_units,
            weight: self.weights[index],
            layer: self.layer,
        }
    }
}

/// Number of terms a batched call covers at once.
pub const KERNEL_BATCH: usize = 1024;

/// A custom noise model that reads each term's key.
pub trait NoiseKernel: Send + Sync {
    /// What this model reads, which decides how the engine evaluates it.
    fn depends(&self) -> Depends {
        Depends::NONE
    }

    /// The multiplicative factor for this term's coefficient.
    fn factor(&self, term: TermView<'_>) -> f64;

    /// Computes the factors of a batch of terms.
    ///
    /// The length contract is as follows. `batch.words()` holds `batch.len()` keys of
    /// `batch.stride()` words each, `batch.weights()` holds `batch.len()`
    /// weights, and `out` holds exactly `batch.len()` items. `out` receives
    /// one factor per term. The default implementation calls
    /// [`Self::factor`] once for each term.
    ///
    /// # Panics
    ///
    /// The default implementation panics if `out` is shorter than the batch.
    fn factor_batch(&self, batch: &BatchView<'_>, out: &mut [f64]) {
        assert!(out.len() >= batch.len(), "batch output length");
        for (i, slot) in out.iter_mut().enumerate().take(batch.len()) {
            *slot = self.factor(batch.term(i));
        }
    }
}

/// A custom truncation predicate that reads each term's key.
pub trait TruncationKernel: Send + Sync {
    /// What this model reads, which decides how the engine evaluates it.
    fn depends(&self) -> Depends {
        Depends::NONE
    }

    /// True if this term belongs in the store.
    fn keep(&self, term: TermView<'_>, coeff_magnitude: f64) -> bool;

    /// Decides a batch of terms in one call.
    ///
    /// The slices of `batch` follow the length contract of
    /// [`NoiseKernel::factor_batch`]. In addition, `coeff_magnitudes` and
    /// `out` hold exactly `batch.len()` items.
    ///
    /// Returns `false` when the kernel has no batch form. The engine then
    /// falls back to [`Self::keep`] for each term. Otherwise `out` receives
    /// one flag per term.
    fn keep_batch(
        &self,
        _batch: &BatchView<'_>,
        _coeff_magnitudes: &[f64],
        _out: &mut [u8],
    ) -> bool {
        false
    }
}
