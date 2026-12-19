//!
//! Trait for a basis-specific algebra, i.e. Pauli or Majorana.
//! The trait is defined over `BasisString<W>` bitset whose width
//! `W` is a compile-time constant.
//!
//! The `Basis<W>` trait was adopted from monoprop [1].
//!
//! [1]: https://github.com/Algorithmiq/monoprop
//!
//! Copyright and license from [1].
//!
//! Copyright 2026 Algorithmiq
//!
//! Licensed under the Apache License, Version 2.0 (the "License");
//! you may not use this file except in compliance with the License.
//! You may obtain a copy of the License at
//!
//! <http://www.apache.org/licenses/LICENSE-2.0>
//!
//! Unless required by applicable law or agreed to in writing, software
//! distributed under the License is distributed on an "AS IS" BASIS,
//! WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
//! See the License for the specific language governing permissions and
//! limitations under the License.

use num_complex::Complex64;

use crate::algebra::fold::LinearFold;
use crate::algebra::strings::BasisString;

/// Which algebra a basis string belongs to.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u32)]
pub enum BasisKind {
    /// Pauli strings.
    Pauli = 0,
    /// Majorana monomials.
    Majorana = 1,
    /// A basis compiled from Python instance methods. See docs/architecture/compiler.md.
    Custom = 2,
}

impl BasisKind {
    /// The ABI's encoding of this kind.
    #[inline]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }
}

/// Trait for a basis-specific algebra.
///
/// A basis defines the key layout, the weight, the diagonal trace and the
/// action of a rotation on one term. The engine is generic over this trait.
pub trait Basis<const W: usize>: Send + Sync + 'static {
    /// Key bits for each unit.
    const BITS_PER_UNIT: usize;
    /// Bound on the number of positions that a term of one weight can set.
    const MAX_POSITIONS_PER_WEIGHT: Option<usize> = None;
    /// True if the basis supports deferred Clifford frames.
    const SUPPORTS_FRAME: bool = Self::Rotation::SUPPORTS_FRAME;
    /// State bits for each unit in a diagonal state.
    const STATE_BITS_PER_UNIT: usize = 1;
    /// True if rotations go through [`Basis::action`] and not the rotation
    /// specialization.
    const HAS_ACTION: bool = !Self::Rotation::ENABLED;
    /// True if a generator can carry a phase other than one.
    const HAS_GENERATOR_PHASE: bool = false;
    /// True if [`Basis::symbolic_action`] is defined.
    const HAS_SYMBOLIC_ACTION: bool = false;
    /// True if [`Basis::noise_action`] is defined.
    const HAS_NOISE_ACTION: bool = false;

    /// Builds the context for a noise action of the given strength.
    fn prepare_noise_action(n_units: usize, strength: f64) -> Self::GenContext {
        Self::prepare_action(&BasisString::zero(), n_units, strength, 0)
    }

    /// Applies the noise action to `_term` and passes each branch to `_emit`.
    ///
    /// # Panics
    ///
    /// The default implementation always panics. Bases with
    /// `HAS_NOISE_ACTION` set override it.
    fn noise_action(
        _ctx: &Self::GenContext,
        _term: &BasisString<W>,
        _emit: impl FnMut(BasisString<W>, Complex64),
    ) {
        unreachable!("this basis has no noise action")
    }

    /// Maps a term to the canonical key of its equivalence class.
    ///
    /// The default implementation returns the term unchanged.
    fn canonical_key(term: &BasisString<W>, _n_units: usize) -> BasisString<W> {
        *term
    }

    /// Builds the per-gate context of a rotation action.
    fn prepare_action(
        gen: &BasisString<W>,
        _n_units: usize,
        _theta: f64,
        _n_terms: usize,
    ) -> Self::GenContext {
        Self::Rotation::make_gen_context(gen)
    }

    /// Builds the per-gate context of a rotation action with a generator phase.
    ///
    /// # Panics
    ///
    /// The default implementation panics if `phase` is not one. Bases with
    /// `HAS_GENERATOR_PHASE` set override it.
    fn prepare_phased_action(
        gen: &BasisString<W>,
        n_units: usize,
        theta: f64,
        n_terms: usize,
        phase: Complex64,
    ) -> Self::GenContext {
        assert_eq!(phase, Complex64::new(1.0, 0.0));
        Self::prepare_action(gen, n_units, theta, n_terms)
    }

    /// A linear fold that selects the terms the action changes, if one exists.
    fn action_fold(_ctx: &Self::GenContext) -> Option<&LinearFold<W>> {
        None
    }

    /// Applies the rotation action to `_term` and passes each branch to `_emit`.
    ///
    /// # Panics
    ///
    /// The default implementation always panics. Bases with `HAS_ACTION` set
    /// override it.
    fn action(
        _ctx: &Self::GenContext,
        _term: &BasisString<W>,
        _emit: impl FnMut(BasisString<W>, Complex64),
    ) {
        unreachable!("this basis uses the rotation specialization")
    }

    /// Applies the symbolic rotation action to `_term` and passes each branch
    /// to `_emit`.
    ///
    /// # Panics
    ///
    /// The default implementation always panics. Bases with
    /// `HAS_SYMBOLIC_ACTION` set override it.
    fn symbolic_action(
        _ctx: &Self::GenContext,
        _angle: &crate::algebra::scalar::Scalar,
        _term: &BasisString<W>,
        _emit: impl FnMut(BasisString<W>, crate::algebra::scalar::Scalar),
    ) {
        unreachable!("this basis has no symbolic action")
    }

    /// Applies the rotation action to a term that a fold already selected.
    fn selected_action(
        ctx: &Self::GenContext,
        term: &BasisString<W>,
        emit: impl FnMut(BasisString<W>, Complex64),
    ) {
        Self::action(ctx, term, emit)
    }

    /// The overlap of a term with a state. The default uses [`Basis::trace`].
    fn overlap(term: &BasisString<W>, n_units: usize, state: &[u64]) -> Complex64 {
        Complex64::new(Self::trace(term, n_units, state), 0.0)
    }

    /// Which algebra this is, for models that read a term's raw words.
    const KIND: BasisKind;

    /// Generator data that the basis computes once per gate and reuses for
    /// every term in storage.
    type GenContext: Send + Sync;
    /// The rotation specialization, or [`NoRotation`] if the basis has none.
    type Rotation: RotationKernel<W, Context = Self::GenContext>;

    /// The generator this context was built from.
    fn generator(ctx: &Self::GenContext) -> &BasisString<W>;

    /// The term's weight, this is taken to be the normal Pauli
    /// weight for Pauli terms, and the Pauli weight of the JW
    /// image for Majorana terms
    fn weight(mono: &BasisString<W>, n_units: usize) -> u32;

    /// The term's diagonal expectation against a computational basis state,
    /// with `diag_state` holding one bit per unit.
    fn trace(mono: &BasisString<W>, n_units: usize, diag_state: &[u64]) -> f64;

    // Per-term noise and truncation programs.

    /// True if the basis defines `noise_key`. The engine then lets a keyed
    /// noise model map each key to a damping factor.
    const HAS_NOISE_KEY: bool = false;

    /// True if the basis defines `keep`.
    const HAS_KEEP: bool = false;

    /// The noise class of a term. A keyed noise model maps it to a factor.
    #[inline]
    fn noise_key(_mono: &BasisString<W>, _n_units: usize) -> i64 {
        0
    }

    /// Zero means the term is dropped. Other values keep it.
    #[inline]
    fn keep(_mono: &BasisString<W>, _n_units: usize) -> i64 {
        1
    }
}

/// Rotation specialization of a basis for generators with two branches.
pub trait RotationKernel<const W: usize>: Send + Sync {
    /// False for [`NoRotation`], which routes rotations through actions.
    const ENABLED: bool = true;
    /// True if rotations of this kernel can be deferred into a Clifford frame.
    const SUPPORTS_FRAME: bool = true;
    /// Per-gate context that the kernel builds from a generator.
    type Context: Send + Sync;
    /// Builds the per-gate context.
    fn make_gen_context(gen: &BasisString<W>) -> Self::Context {
        Self::make_signed_gen_context(gen, 1.0)
    }
    /// Builds a context for a generator carrying an overall sign. This matters
    /// if we have a negative sign in front of the generator with a symbolic
    /// parameter. Since we can't negate the symbolic angle, we fold the
    /// sign into the product phase.
    fn make_signed_gen_context(gen: &BasisString<W>, sign: f64) -> Self::Context;
    /// Like [`RotationKernel::make_signed_gen_context`], with the unit count.
    fn make_sized_gen_context(gen: &BasisString<W>, sign: f64, _n_units: usize) -> Self::Context {
        Self::make_signed_gen_context(gen, sign)
    }
    /// True if `mono` anticommutes with the context's generator, and therefore
    /// branches under a rotation about it.
    fn anticommutes(ctx: &Self::Context, mono: &BasisString<W>) -> bool;
    /// The string whose set positions inform what columns
    /// to XOR for determining anticommutation. This is
    /// the generator itself for the Majorana basis,
    /// but a pair-swapped version for the Pauli basis.
    fn fold_generator(ctx: &Self::Context) -> &BasisString<W>;
    /// Whether or not to XOR in the row-parity for anticommutation.
    /// This is used for odd-weight Majorana generators.
    fn fold_needs_odd_correction(_ctx: &Self::Context) -> bool {
        false
    }
    /// The product `G * mono` gives its key and phase factor.
    fn product(ctx: &Self::Context, mono: &BasisString<W>) -> (BasisString<W>, Complex64);
    /// Sine-branch phase encoding, which need not equal the algebra product.
    #[inline]
    fn action_product(ctx: &Self::Context, mono: &BasisString<W>) -> (BasisString<W>, Complex64) {
        Self::product(ctx, mono)
    }
    /// The character as a linear form in the bits of the term, if it is one.
    /// The engine then evaluates it from bit columns for all terms at once.
    #[inline]
    fn linear_fold(ctx: &Self::Context) -> Option<LinearFold<W>> {
        Some(LinearFold::z2(
            *Self::fold_generator(ctx),
            Self::fold_needs_odd_correction(ctx),
        ))
    }
}

/// Placeholder rotation kernel for bases that define a general action.
///
/// Every method panics. The engine never calls them because `ENABLED` is
/// false.
pub struct NoRotation<C>(std::marker::PhantomData<C>);
impl<C: Send + Sync, const W: usize> RotationKernel<W> for NoRotation<C> {
    const ENABLED: bool = false;
    const SUPPORTS_FRAME: bool = false;
    type Context = C;
    fn make_signed_gen_context(_: &BasisString<W>, _: f64) -> C {
        unreachable!("this basis has no rotation specialization")
    }
    fn anticommutes(_: &C, _: &BasisString<W>) -> bool {
        unreachable!("no rotation specialization")
    }
    fn fold_generator(_: &C) -> &BasisString<W> {
        unreachable!("no rotation specialization")
    }
    fn product(_: &C, _: &BasisString<W>) -> (BasisString<W>, Complex64) {
        unreachable!("no rotation specialization")
    }
}
