//! Micro-benchmark for the built-in bases on random terms.
//! Run it with `cargo run --release -p propaq-bases --example bench`.

use propaq_bases::majorana::Majorana;
use propaq_bases::pauli::Pauli;
use propaq_core::algebra::basis::{Basis, RotationKernel};
use propaq_core::algebra::strings::BasisString;
use std::hint::black_box;
use std::time::Instant;

fn splitmix(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// ns per term for character + product + weight.
fn run<const W: usize, A: Basis<W>>(terms: &[BasisString<W>], gen: &BasisString<W>) -> f64 {
    let ctx = A::Rotation::make_gen_context(gen);
    let n_units = 32 * W;
    let t0 = Instant::now();
    let mut acc = 0u64;
    for t in terms {
        let (k, p) = A::Rotation::product(&ctx, black_box(t));
        acc = acc.wrapping_add(
            u32::from(A::Rotation::anticommutes(&ctx, t)) as u64
                + A::weight(&k, n_units) as u64
                + p.re as i64 as u64,
        );
    }
    black_box(acc);
    t0.elapsed().as_nanos() as f64 / terms.len() as f64
}

fn bench<const W: usize>() {
    let mut s = 1u64;
    let terms: Vec<BasisString<W>> = (0..1_000_000)
        .map(|_| {
            BasisString::from_words(core::array::from_fn(|_| {
                splitmix(&mut s) & splitmix(&mut s)
            }))
        })
        .collect();
    let gen =
        BasisString::<W>::from_words(core::array::from_fn(|i| 0x0123_4567_89AB_CDEF ^ i as u64));
    for _ in 0..2 {
        run::<W, Pauli>(&terms, &gen);
        run::<W, Majorana>(&terms, &gen);
    }
    let (tp, tm) = (
        run::<W, Pauli>(&terms, &gen),
        run::<W, Majorana>(&terms, &gen),
    );
    println!("W={W}: pauli {tp:.2} ns | majorana {tm:.2} ns");
}

fn main() {
    bench::<1>();
    bench::<2>();
    bench::<4>();
    bench::<8>();
}
