//!
//! Trait for a basis-specific algebra, i.e. Pauli or Majorana.
//! The trait is defined over `BasisString<W>` bitset whose width
//! `W` is a compile-time constant.
//!
//! The Basis<W> trait was adopted from monoprop [1].
//!
//! [1]: https://github.com/Algorithmiq/monoprop
//!
//! Copyright and license from [1]:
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
    Pauli = 0,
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

///
/// Trait for a basis-specific algebra
///
pub trait Basis<const W: usize>: Send + Sync + 'static {
    const BITS_PER_UNIT: usize;
    const MAX_POSITIONS_PER_WEIGHT: Option<usize> = None;
    const SUPPORTS_FRAME: bool = Self::Rotation::SUPPORTS_FRAME;
    const STATE_BITS_PER_UNIT: usize = 1;
    const HAS_ACTION: bool = !Self::Rotation::ENABLED;
    const HAS_GENERATOR_PHASE: bool = false;
    const HAS_SYMBOLIC_ACTION: bool = false;
    const HAS_NOISE_ACTION: bool = false;

    fn prepare_noise_action(n_units: usize, strength: f64) -> Self::GenContext {
        Self::prepare_action(&BasisString::zero(), n_units, strength, 0)
    }

    fn noise_action(
        _ctx: &Self::GenContext,
        _term: &BasisString<W>,
        _emit: impl FnMut(BasisString<W>, Complex64),
    ) {
        unreachable!("this basis has no noise action")
    }

    fn canonical_key(term: &BasisString<W>, _n_units: usize) -> BasisString<W> {
        *term
    }

    fn prepare_action(
        gen: &BasisString<W>,
        _n_units: usize,
        _theta: f64,
        _n_terms: usize,
    ) -> Self::GenContext {
        Self::Rotation::make_gen_context(gen)
    }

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

    fn action_fold(_ctx: &Self::GenContext) -> Option<&LinearFold<W>> {
        None
    }

    fn action(
        _ctx: &Self::GenContext,
        _term: &BasisString<W>,
        _emit: impl FnMut(BasisString<W>, Complex64),
    ) {
        unreachable!("this basis uses the rotation specialization")
    }

    fn symbolic_action(
        _ctx: &Self::GenContext,
        _angle: &crate::algebra::scalar::Scalar,
        _term: &BasisString<W>,
        _emit: impl FnMut(BasisString<W>, crate::algebra::scalar::Scalar),
    ) {
        unreachable!("this basis has no symbolic action")
    }

    fn selected_action(
        ctx: &Self::GenContext,
        term: &BasisString<W>,
        emit: impl FnMut(BasisString<W>, Complex64),
    ) {
        Self::action(ctx, term, emit)
    }

    fn overlap(term: &BasisString<W>, n_units: usize, state: &[u64]) -> Complex64 {
        Complex64::new(Self::trace(term, n_units, state), 0.0)
    }

    /// Which algebra this is, for models that read a term's raw words.
    const KIND: BasisKind;

    /// GenContext caches generator information, that way we can compute it once
    /// and reuse it for every term in storage.
    type GenContext: Send + Sync;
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

    // ---- Per-term noise and truncation programs (spec 12.2) ----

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

    /// Zero means: drop this term. Other values keep it.
    #[inline]
    fn keep(_mono: &BasisString<W>, _n_units: usize) -> i64 {
        1
    }
}

pub trait RotationKernel<const W: usize>: Send + Sync {
    const ENABLED: bool = true;
    const SUPPORTS_FRAME: bool = true;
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
    /// The product `G * mono`: its key and its phase factor.
    fn product(ctx: &Self::Context, mono: &BasisString<W>) -> (BasisString<W>, Complex64);
    #[inline]
    /// Sine-branch phase encoding, which need not equal the algebra product.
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
