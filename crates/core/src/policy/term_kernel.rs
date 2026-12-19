//! Inputs and interfaces for compiled noise and truncation kernels.

use crate::algebra::basis::BasisKind;
use crate::error::{Error, Result};

/// Inputs and effects that constrain how the engine evaluates a kernel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Depends(u32);

impl Depends {
    /// A function of term weight alone.
    pub const NONE: Self = Depends(0);
    /// Reads the term's key words.
    pub const KEY: Self = Depends(1 << 0);
    /// Reads the layer index / layer count.
    pub const LAYER: Self = Depends(1 << 1);
    /// Advances one or more counters.
    pub const STATE: Self = Depends(1 << 2);
    /// Reads the coefficient magnitude.
    pub const COEFFICIENT: Self = Depends(1 << 3);
    /// Every bit this build understands.
    pub const KNOWN: u32 = 0b1111;

    /// The dependencies, if every bit is known.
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

    /// True when the kernel reads the term's key words.
    #[inline]
    pub const fn key(self) -> bool {
        self.contains(Self::KEY)
    }

    /// True when the kernel reads the layer index or count.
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

/// A borrowed view of the inputs for one term.
pub struct TermView<'a> {
    /// Which algebra the words belong to.
    pub basis_kind: BasisKind,
    /// The term's key, as raw storage words. Empty when the caller is a
    /// weight-only path, which requires a kernel without [`Depends::KEY`].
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

/// A custom noise factor for each term.
pub trait NoiseKernel: Send + Sync {
    /// What this model reads, which decides how the engine evaluates it.
    fn depends(&self) -> Depends {
        Depends::NONE
    }

    /// The multiplicative factor for this term's coefficient.
    ///
    /// # Errors
    ///
    /// Returns an error if the kernel cannot evaluate its factor.
    fn factor(&self, term: TermView<'_>) -> Result<f64>;

    /// Computes the factors of a batch of terms.
    ///
    /// The length contract is as follows. `batch.words()` holds `batch.len()` keys of
    /// `batch.stride()` words each, `batch.weights()` holds `batch.len()`
    /// weights, and `out` holds exactly `batch.len()` items. `out` receives
    /// one factor per term. The default implementation calls
    /// [`Self::factor`] once for each term.
    ///
    /// # Errors
    ///
    /// Returns an error if the output length differs or a factor fails.
    fn factor_batch(&self, batch: &BatchView<'_>, out: &mut [f64]) -> Result<()> {
        if out.len() != batch.len() {
            return Err(Error::Value(
                "noise batch output length differs from its row count".into(),
            ));
        }
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = self.factor(batch.term(i))?;
        }
        Ok(())
    }
}

/// A custom truncation predicate for each term.
pub trait TruncationKernel: Send + Sync {
    /// What this model reads, which decides how the engine evaluates it.
    fn depends(&self) -> Depends {
        Depends::NONE
    }

    /// Checks that the kernel can evaluate terms of this geometry.
    ///
    /// # Errors
    ///
    /// Returns an error if the compiled geometry does not match.
    fn validate_geometry(
        &self,
        _kind: BasisKind,
        _n_units: usize,
        _bits_per_unit: usize,
    ) -> Result<()> {
        Ok(())
    }

    /// True if this term belongs in the store.
    ///
    /// # Errors
    ///
    /// Returns an error if the kernel cannot evaluate its predicate.
    fn keep(&self, term: TermView<'_>, coeff_magnitude: f64) -> Result<bool>;

    /// Decides a batch of terms in one call.
    ///
    /// The slices of `batch` follow the length contract of
    /// [`NoiseKernel::factor_batch`]. In addition, `coeff_magnitudes` and
    /// `out` hold exactly `batch.len()` items.
    ///
    /// The default implementation calls [`Self::keep`] for each term.
    ///
    /// # Errors
    ///
    /// Returns an error if the column lengths differ or a predicate fails.
    fn keep_batch(
        &self,
        batch: &BatchView<'_>,
        coeff_magnitudes: &[f64],
        out: &mut [u8],
    ) -> Result<()> {
        if out.len() != batch.len() || coeff_magnitudes.len() != batch.len() {
            return Err(Error::Value(
                "truncation batch column lengths differ".into(),
            ));
        }
        for (i, (slot, &magnitude)) in out.iter_mut().zip(coeff_magnitudes).enumerate() {
            *slot = u8::from(self.keep(batch.term(i), magnitude)?);
        }
        Ok(())
    }
}
