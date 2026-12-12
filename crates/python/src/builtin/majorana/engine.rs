//!
//! Gate lowering and codec for the Majorana basis. The run loop lives in
//! `propaq_core::engine::run`. The shared Python logic lives in
//! `propaq_python::propagation`.
//!

use pyo3::prelude::*;

use crate::codec::BasisCodec;

use super::monomial::{MajoranaCodec, MajoranaMonomial};
use propaq_core::algebra::bitset::Bitset;

/// Widest site count the dispatch covers.
pub const MAX_DISPATCH_SITES: usize = 2048;

impl BasisCodec for MajoranaCodec {
    type Alg = propaq_bases::majorana::Majorana;

    const UNIT_NAME: &'static str = "modes";
    const MAX_UNITS: usize = MAX_DISPATCH_SITES;

    fn runner_f64(bits: usize) -> Option<propaq_core::engine::run::Runner<f64>> {
        propaq_bases::runtime::majorana::float64(bits)
    }
    fn runner_f32(bits: usize) -> Option<propaq_core::engine::run::Runner<f32>> {
        propaq_bases::runtime::majorana::float32(bits)
    }
    fn runner_c64(bits: usize) -> Option<propaq_core::engine::run::Runner<num_complex::Complex64>> {
        propaq_bases::runtime::majorana::complex128(bits)
    }
    fn hooked_runner<C, H>(bits: usize) -> Option<propaq_core::engine::run::HookRunner<C, H>>
    where
        C: propaq_core::algebra::coeff::CoeffRepr,
        H: propaq_core::engine::run::GateHook<C>,
    {
        propaq_bases::runtime::majorana::hooked::<C, H>(bits)
    }
    fn engine_units(n_units: usize) -> Option<usize> {
        n_units.is_multiple_of(2).then_some(n_units / 2)
    }

    fn extract_term(obj: &Bound<'_, PyAny>) -> PyResult<MajoranaMonomial> {
        obj.extract().map_err(Into::into)
    }

    fn to_words(term: &MajoranaMonomial) -> Vec<u64> {
        words_of(term)
    }

    fn from_words(words: &[u64], n_units: usize) -> MajoranaMonomial {
        term_from_words(words, n_units)
    }

    fn file_identity() -> propaq_core::io::terms::BasisId {
        // The built-in id, although `Alg` is a traced program (term file format v2).
        propaq_core::io::terms::BasisId::new(propaq_core::algebra::basis::BasisKind::Majorana, 2)
    }
}

/// The raw words of a `MajoranaMonomial` (bit i = gamma_i).
fn words_of(term: &MajoranaMonomial) -> Vec<u64> {
    term.modes.as_words().to_vec()
}

/// Rebuilds a `MajoranaMonomial` from raw words. Bits at or past `n_modes` are dropped.
pub(crate) fn term_from_words(words: &[u64], n_modes: usize) -> MajoranaMonomial {
    let mut out = vec![0u64; n_modes.div_ceil(64).max(1)];
    for (i, o) in out.iter_mut().enumerate() {
        *o = words.get(i).copied().unwrap_or(0);
    }
    let rem = n_modes % 64;
    if rem != 0 {
        if let Some(last) = out.get_mut(n_modes / 64) {
            *last &= (1u64 << rem) - 1;
        }
    }
    MajoranaMonomial::from_modes(Bitset::from_words(out), n_modes)
}
