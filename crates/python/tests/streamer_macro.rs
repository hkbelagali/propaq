//! Compile test for `define_basis_streamer!` expansion with a minimal codec.

use num_complex::Complex64;

use propaq_core::algebra::basis::{Basis, BasisKind, RotationKernel};
use propaq_core::algebra::strings::BasisString;
use propaq_python::raw_basis::{RawBasis, RawTerm};

/// A toy +-1 algebra, defined at every width.
struct Toy;

impl<const W: usize> Basis<W> for Toy {
    const BITS_PER_UNIT: usize = 2;
    const KIND: BasisKind = BasisKind::Custom;
    type GenContext = BasisString<W>;
    type Rotation = Self;

    fn generator(ctx: &Self::GenContext) -> &BasisString<W> {
        ctx
    }

    fn weight(m: &BasisString<W>, _n: usize) -> u32 {
        m.count() as u32
    }
    fn trace(_m: &BasisString<W>, _n: usize, _d: &[u64]) -> f64 {
        0.0
    }
}
impl<const W: usize> RotationKernel<W> for Toy {
    type Context = BasisString<W>;

    fn make_signed_gen_context(gen: &BasisString<W>, _sign: f64) -> Self::Context {
        *gen
    }

    fn anticommutes(ctx: &Self::Context, m: &BasisString<W>) -> bool {
        m.parity_and(ctx)
    }
    fn fold_generator(ctx: &Self::Context) -> &BasisString<W> {
        ctx
    }

    fn product(ctx: &Self::Context, m: &BasisString<W>) -> (BasisString<W>, Complex64) {
        (*m ^ *ctx, Complex64::new(0.0, 1.0))
    }
}

type Codec = RawBasis<Toy, 2>;
type Tm = RawTerm<Toy, 2>;

propaq_python::define_basis_streamer!(Codec, Tm, TmStreamer);

#[test]
fn the_streamer_class_exists() {
    assert!(std::mem::size_of::<TmStreamer>() > 0);
}
