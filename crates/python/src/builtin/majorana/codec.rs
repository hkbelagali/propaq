//! Storage layout conversion for native Majorana terms.

use pyo3::prelude::*;

use crate::codec::BasisCodec;

use super::monomial::{MajoranaCodec, MajoranaMonomial};
use propaq_core::algebra::bitset::Bitset;

impl BasisCodec for MajoranaCodec {
    type Term = MajoranaMonomial;

    fn engine_units(n_units: usize) -> Option<usize> {
        n_units.is_multiple_of(2).then_some(n_units / 2)
    }

    fn word_count(n_units: usize) -> usize {
        n_units.div_ceil(64).max(1)
    }

    fn weight(term: &MajoranaMonomial) -> u32 {
        term.weight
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
        propaq_core::io::terms::BasisId::new(propaq_core::algebra::kind::BasisKind::Majorana, 2)
    }
}

/// The raw words of a `MajoranaMonomial` (bit i = gamma_i).
fn words_of(term: &MajoranaMonomial) -> Vec<u64> {
    term.modes.as_words().to_vec()
}

/// Rebuilds a `MajoranaMonomial` from raw words. Bits at or past `n_modes` are dropped.
pub(crate) fn term_from_words(words: &[u64], n_modes: usize) -> MajoranaMonomial {
    let mut out = vec![0u64; MajoranaCodec::word_count(n_modes)];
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
