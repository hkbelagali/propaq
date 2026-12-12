//!
//! Gate lowering and codec for the Pauli basis. The run loop lives in
//! `propaq_core::engine::run`. The shared Python logic lives in
//! `propaq_python::propagation`.
//!

use pyo3::prelude::*;

use crate::codec::BasisCodec;

use super::string::{PauliCodec, PauliString};
use propaq_core::algebra::bitset::Bitset;

/// Widest qubit count the dispatch covers.
pub const MAX_DISPATCH_QUBITS: usize = 2048;

impl BasisCodec for PauliCodec {
    type Alg = propaq_bases::pauli::Pauli;

    const UNIT_NAME: &'static str = "qubits";
    const MAX_UNITS: usize = MAX_DISPATCH_QUBITS;

    fn runner_f64(bits: usize) -> Option<propaq_core::engine::run::Runner<f64>> {
        propaq_bases::runtime::pauli::float64(bits)
    }
    fn runner_f32(bits: usize) -> Option<propaq_core::engine::run::Runner<f32>> {
        propaq_bases::runtime::pauli::float32(bits)
    }
    fn runner_c64(bits: usize) -> Option<propaq_core::engine::run::Runner<num_complex::Complex64>> {
        propaq_bases::runtime::pauli::complex128(bits)
    }
    fn hooked_runner<C, H>(bits: usize) -> Option<propaq_core::engine::run::HookRunner<C, H>>
    where
        C: propaq_core::algebra::coeff::CoeffRepr,
        H: propaq_core::engine::run::GateHook<C>,
    {
        propaq_bases::runtime::pauli::hooked::<C, H>(bits)
    }
    fn engine_units(n_units: usize) -> Option<usize> {
        Some(n_units)
    }

    fn extract_term(obj: &Bound<'_, PyAny>) -> PyResult<PauliString> {
        obj.extract().map_err(Into::into)
    }

    fn to_words(term: &PauliString) -> Vec<u64> {
        words_of(term)
    }

    fn from_words(words: &[u64], n_units: usize) -> PauliString {
        term_from_words(words, n_units)
    }

    fn file_identity() -> propaq_core::io::terms::BasisId {
        // The built-in id, although `Alg` is a traced program (term file format v2).
        propaq_core::io::terms::BasisId::new(propaq_core::algebra::basis::BasisKind::Pauli, 2)
    }
}

/// Spread the 32 bits of `v` to the even bit positions of a `u64`.
#[inline]
fn spread32(v: u32) -> u64 {
    let mut x = u64::from(v);
    x = (x | (x << 16)) & 0x0000_FFFF_0000_FFFF;
    x = (x | (x << 8)) & 0x00FF_00FF_00FF_00FF;
    x = (x | (x << 4)) & 0x0F0F_0F0F_0F0F_0F0F;
    x = (x | (x << 2)) & 0x3333_3333_3333_3333;
    (x | (x << 1)) & 0x5555_5555_5555_5555
}

/// Gather the even bits of `v` into the low 32 bits. It is the inverse of `spread32`.
#[inline]
fn squeeze32(v: u64) -> u32 {
    let mut x = v & 0x5555_5555_5555_5555;
    x = (x | (x >> 1)) & 0x3333_3333_3333_3333;
    x = (x | (x >> 2)) & 0x0F0F_0F0F_0F0F_0F0F;
    x = (x | (x >> 4)) & 0x00FF_00FF_00FF_00FF;
    x = (x | (x >> 8)) & 0x0000_FFFF_0000_FFFF;
    x = (x | (x >> 16)) & 0x0000_0000_FFFF_FFFF;
    x as u32
}

/// Mask for the qubits of block `block` (32 qubits per block) that exist.
#[inline]
fn block_mask(block: usize, n_qubits: usize) -> u32 {
    let left = n_qubits.saturating_sub(32 * block);
    if left >= 32 {
        u32::MAX
    } else {
        (1u32 << left) - 1
    }
}

/// The interleaved raw words of a `PauliString` (bit 2q = x, bit 2q+1 = z).
/// One output word holds 32 qubits.
pub(crate) fn words_of(term: &PauliString) -> Vec<u64> {
    let n_words = (2 * term.n_qubits).div_ceil(64).max(1);
    let xw = term.x.as_words();
    let zw = term.z.as_words();
    let half = |w: &[u64], block: usize| -> u32 {
        let word = w.get(block / 2).copied().unwrap_or(0);
        ((word >> (32 * (block % 2))) as u32) & block_mask(block, term.n_qubits)
    };
    (0..n_words)
        .map(|b| spread32(half(xw, b)) | (spread32(half(zw, b)) << 1))
        .collect()
}

/// Rebuilds a `PauliString` from raw interleaved words.
pub(crate) fn term_from_words(words: &[u64], n_qubits: usize) -> PauliString {
    let n_words = n_qubits.div_ceil(64).max(1);
    let mut xw = vec![0u64; n_words];
    let mut zw = vec![0u64; n_words];
    for block in 0..n_qubits.div_ceil(32) {
        let w = words.get(block).copied().unwrap_or(0);
        let mask = block_mask(block, n_qubits);
        xw[block / 2] |= u64::from(squeeze32(w) & mask) << (32 * (block % 2));
        zw[block / 2] |= u64::from(squeeze32(w >> 1) & mask) << (32 * (block % 2));
    }
    let x = Bitset::from_words(xw);
    let z = Bitset::from_words(zw);
    let weight = (&x | &z).count_ones();
    PauliString {
        x,
        z,
        n_qubits,
        weight,
    }
}

#[cfg(test)]
mod word_tests {
    use super::*;

    /// The reference processes one bit at a time.
    fn naive_words(x: &[u64], z: &[u64], n: usize) -> Vec<u64> {
        let mut out = vec![0u64; (2 * n).div_ceil(64).max(1)];
        for q in 0..n {
            if x[q / 64] >> (q % 64) & 1 != 0 {
                out[(2 * q) / 64] |= 1u64 << ((2 * q) % 64);
            }
            if z[q / 64] >> (q % 64) & 1 != 0 {
                out[(2 * q + 1) / 64] |= 1u64 << ((2 * q + 1) % 64);
            }
        }
        out
    }

    fn next(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *state ^ (*state >> 29)
    }

    #[test]
    fn spread_and_squeeze_match_one_bit_at_a_time() {
        let mut st = 12345u64;
        for n in [
            1usize, 2, 31, 32, 33, 63, 64, 65, 95, 96, 100, 128, 129, 200,
        ] {
            for _ in 0..20 {
                let n_words = n.div_ceil(64).max(1);
                let mask_last = |mut w: Vec<u64>| {
                    let rest = n % 64;
                    if rest != 0 {
                        *w.last_mut().unwrap() &= (1u64 << rest) - 1;
                    }
                    w
                };
                let xw = mask_last((0..n_words).map(|_| next(&mut st)).collect());
                let zw = mask_last((0..n_words).map(|_| next(&mut st)).collect());
                let term = PauliString {
                    x: Bitset::from_words(xw.clone()),
                    z: Bitset::from_words(zw.clone()),
                    n_qubits: n,
                    weight: 0,
                };
                let words = words_of(&term);
                assert_eq!(words, naive_words(&xw, &zw, n), "words_of, n = {n}");
                let back = term_from_words(&words, n);
                // `Bitset` may drop trailing zero words, so compare as padded vectors.
                let pad = |w: &[u64]| {
                    let mut v = w.to_vec();
                    v.resize(n_words, 0);
                    v
                };
                assert_eq!(pad(back.x.as_words()), xw, "x round trip, n = {n}");
                assert_eq!(pad(back.z.as_words()), zw, "z round trip, n = {n}");
            }
        }
    }
}
