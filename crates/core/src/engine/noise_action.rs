//! Apply a basis noise program through the action engine.

use std::marker::PhantomData;

use num_complex::Complex64;

use crate::algebra::basis::{Basis, NoRotation};
use crate::algebra::kind::BasisKind;
use crate::algebra::strings::BasisString;

pub(crate) struct NoiseAction<A>(PhantomData<A>);

impl<A: Basis<W>, const W: usize> Basis<W> for NoiseAction<A> {
    const KIND: BasisKind = A::KIND;
    const BITS_PER_UNIT: usize = A::BITS_PER_UNIT;
    const MAX_POSITIONS_PER_WEIGHT: Option<usize> = A::MAX_POSITIONS_PER_WEIGHT;
    const HAS_ACTION: bool = true;
    const HAS_KEEP: bool = A::HAS_KEEP;
    type GenContext = A::GenContext;
    type Rotation = NoRotation<A::GenContext>;

    #[inline(always)]
    fn action(
        ctx: &Self::GenContext,
        term: &BasisString<W>,
        emit: impl FnMut(BasisString<W>, Complex64),
    ) {
        A::noise_action(ctx, term, emit);
    }

    fn generator(ctx: &Self::GenContext) -> &BasisString<W> {
        A::generator(ctx)
    }

    #[inline(always)]
    fn weight(term: &BasisString<W>, n: usize) -> u32 {
        A::weight(term, n)
    }

    fn trace(term: &BasisString<W>, n: usize, state: &[u64]) -> f64 {
        A::trace(term, n, state)
    }

    #[inline(always)]
    fn keep(term: &BasisString<W>, n: usize) -> i64 {
        A::keep(term, n)
    }
}
