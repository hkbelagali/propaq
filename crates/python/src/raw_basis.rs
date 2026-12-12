//!
//! A generic raw-word term codec.
//!
//! A term is represented by raw words and a unit count. The bits of unit `u`
//! sit at bits `u * B .. (u + 1) * B`. This codec also provides raw adapters
//! for the built-in basis implementations and streaming codec tests.
//!
//! Storage keeps the raw words in plane 0 of a `TermSum` row. Plane 1 stays
//! empty. The width-generic algebra is reached through `at_width!`.
//!

use propaq_core::algebra::basis::RotationKernel;
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;

use num_complex::Complex64;
use pyo3::prelude::*;
use pyo3_stub_gen::{PyStubType, TypeInfo};
use smallvec::{smallvec, SmallVec};

use crate::codec::BasisCodec;
use crate::run::BasisAll;
use propaq_core::algebra::strings::BasisString;
use propaq_core::algebra::traits::AbstractTerm;
use propaq_core::storage::sparse::{self, Position};
use propaq_core::storage::terms::TermBasis;

/// Widest key the raw codec covers, in words. Same as the engine dispatch.
pub const MAX_RAW_WORDS: usize = 64;

/// Runs `$body` with `$W` set to the power-of-two word count that holds `$n` words.
#[macro_export]
macro_rules! at_width {
    ($n:expr, |$W:ident| $body:expr) => {{
        match ($n).max(1).next_power_of_two() {
            1 => {
                const $W: usize = 1;
                $body
            }
            2 => {
                const $W: usize = 2;
                $body
            }
            4 => {
                const $W: usize = 4;
                $body
            }
            8 => {
                const $W: usize = 8;
                $body
            }
            16 => {
                const $W: usize = 16;
                $body
            }
            32 => {
                const $W: usize = 32;
                $body
            }
            64 => {
                const $W: usize = 64;
                $body
            }
            // Callers reach this macro only with keys that the term extractor
            // accepted. The extractor rejects keys wider than `MAX_RAW_WORDS`
            // words, so this arm marks a broken internal invariant.
            n => panic!("propaq: a raw term of {n} words is too wide"),
        }
    }};
}

fn key_of<const W: usize>(words: &[u64]) -> BasisString<W> {
    let mut w = [0u64; W];
    let n = words.len().min(W);
    w[..n].copy_from_slice(&words[..n]);
    BasisString::from_words(w)
}

fn words_of<const W: usize>(key: &BasisString<W>, len: usize) -> Vec<u64> {
    key.words()[..len.min(W)].to_vec()
}

/// Number of words a term of `n_units` units holds.
#[inline]
pub fn raw_stride(n_units: usize, bits_per_unit: usize) -> usize {
    (n_units * bits_per_unit).div_ceil(64).max(1)
}

/// A traced basis term for Python. It has raw words and a unit count.
///
/// Equal terms have equal words. Words beyond the unit count must be zero.
#[::pyo3_stub_gen::derive::gen_stub_pyclass]
#[pyclass(name = "Term", module = "propaq._rust_core", frozen, eq, hash)]
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct RawKey {
    pub(crate) words: Vec<u64>,
    pub(crate) n_units: usize,
}

impl RawKey {
    /// Canonicalization drops trailing zero words and retains one word.
    pub(crate) fn canonical(mut words: Vec<u64>, n_units: usize) -> Self {
        while words.len() > 1 && words.last() == Some(&0) {
            words.pop();
        }
        if words.is_empty() {
            words.push(0);
        }
        RawKey { words, n_units }
    }
}

#[::pyo3_stub_gen::derive::gen_stub_pymethods]
#[pymethods]
impl RawKey {
    /// A term from raw words. `words` may be shorter than the full key. Missing words are zero.
    ///
    /// Arguments:
    ///     words: The key words, bit `u * b + j` is bit `j` of unit `u`.
    ///     n_units: Number of units (qudits, qubits, sites) of the system.
    #[new]
    fn new(words: Vec<u64>, n_units: usize) -> PyResult<Self> {
        Ok(RawKey::canonical(words, n_units))
    }

    /// The raw words of the key.
    #[getter(words)]
    fn words_py(&self) -> Vec<u64> {
        self.words.clone()
    }

    /// Number of units of the system.
    #[getter(n_units)]
    fn n_units_py(&self) -> usize {
        self.n_units
    }

    fn __repr__(&self) -> String {
        let words: Vec<String> = self.words.iter().map(|w| format!("{w:#x}")).collect();
        format!(
            "Term(words=[{}], n_units={})",
            words.join(", "),
            self.n_units
        )
    }
}

/// A term of an algebra `A` with `B` bits per unit. Rust side of `RawKey`.
pub struct RawTerm<A, const B: usize> {
    /// Canonical little-endian key words with trailing zero words removed.
    pub words: Vec<u64>,
    /// Number of basis units encoded by this key.
    pub n_units: usize,
    _alg: PhantomData<fn() -> A>,
}

impl<A, const B: usize> RawTerm<A, B> {
    /// Builds a term. Words are cut or zero-extended to the key length.
    pub fn new(words: &[u64], n_units: usize) -> Self {
        let len = raw_stride(n_units, B);
        let mut w = vec![0u64; len];
        let n = words.len().min(len);
        w[..n].copy_from_slice(&words[..n]);
        let bits = n_units * B;
        if bits == 0 {
            w.fill(0);
        } else if !bits.is_multiple_of(64) {
            w[bits / 64] &= (1u64 << (bits % 64)) - 1;
        }
        RawTerm {
            words: w,
            n_units,
            _alg: PhantomData,
        }
    }
}

impl<A, const B: usize> Clone for RawTerm<A, B> {
    fn clone(&self) -> Self {
        RawTerm {
            words: self.words.clone(),
            n_units: self.n_units,
            _alg: PhantomData,
        }
    }
}

impl<A, const B: usize> PartialEq for RawTerm<A, B> {
    fn eq(&self, other: &Self) -> bool {
        self.n_units == other.n_units && self.words == other.words
    }
}

impl<A, const B: usize> Eq for RawTerm<A, B> {}

impl<A, const B: usize> Hash for RawTerm<A, B> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.n_units.hash(state);
        self.words.hash(state);
    }
}

impl<'py, A, const B: usize> IntoPyObject<'py> for RawTerm<A, B> {
    type Target = RawKey;
    type Output = Bound<'py, RawKey>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        Bound::new(py, RawKey::canonical(self.words, self.n_units))
    }
}

impl<'a, 'py, A, const B: usize> FromPyObject<'a, 'py> for RawTerm<A, B> {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> Result<Self, Self::Error> {
        let key = obj.cast::<RawKey>().map_err(|_| {
            pyo3::exceptions::PyTypeError::new_err("expected a Term of this basis module")
        })?;
        let key = key.get();
        if key.n_units > MAX_RAW_WORDS * 64 / B {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "term exceeds the backend bit capacity",
            ));
        }
        let len = raw_stride(key.n_units, B);
        if key.words.len() > len && key.words[len..].iter().any(|&w| w != 0) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "term has set bits beyond its unit count",
            ));
        }
        let bits = key.n_units * B;
        if (bits == 0 && key.words.iter().any(|&word| word != 0))
            || (!bits.is_multiple_of(64)
                && key
                    .words
                    .get(bits / 64)
                    .is_some_and(|word| word >> (bits % 64) != 0))
        {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "term has set bits beyond its unit count",
            ));
        }
        Ok(RawTerm::new(&key.words, key.n_units))
    }
}

impl<A, const B: usize> PyStubType for RawTerm<A, B> {
    fn type_output() -> TypeInfo {
        <RawKey as PyStubType>::type_output()
    }
    fn type_input() -> TypeInfo {
        <RawKey as PyStubType>::type_input()
    }
}

// ------------------------------------------------------- hybrid support

/// Exports the terms of a raw term sum for the hybrid contraction.
///
/// The function returns little-endian bytes. The first buffer holds the key
/// words (`n_terms * stride` words of plane 0). The second buffer holds the
/// complex coefficients (`n_terms` pairs of `f64`). The last value is the
/// stride.
pub fn export_terms_bytes<B: crate::codec::BasisCodec>(
    sum: &crate::terms::GenericTermSum<B>,
) -> (Vec<u8>, Vec<u8>, usize)
where
    B::Term: AbstractTerm,
{
    use crate::terms::Storage;
    use propaq_core::storage::terms::TermSum;

    fn rows<C>(s: &TermSum<C>, to_c: impl Fn(&C) -> Complex64) -> (Vec<u8>, Vec<u8>, usize)
    where
        C: propaq_core::algebra::coeff::CoeffRepr,
    {
        let stride = s.stride;
        let mut buf = vec![0u64; 2 * stride];
        let mut words = Vec::with_capacity(s.len() * stride * 8);
        let mut coeffs = Vec::with_capacity(s.len() * 16);
        for i in 0..s.len() {
            let planes = s.decode_row(i, &mut buf);
            for w in planes[0] {
                words.extend_from_slice(&w.to_le_bytes());
            }
            let c = to_c(s.coeff(i));
            coeffs.extend_from_slice(&c.re.to_le_bytes());
            coeffs.extend_from_slice(&c.im.to_le_bytes());
        }
        (words, coeffs, stride)
    }
    match &sum.inner {
        Storage::F64(s) => rows(s, |c| Complex64::new(*c, 0.0)),
        Storage::F32(s) => rows(s, |c| Complex64::new(*c as f64, 0.0)),
        Storage::C64(s) => rows(s, |c| *c),
    }
}

/// The flat `f64` form of a local table stores the real and imaginary parts of each entry.
pub fn local_table_floats(table: &[Complex64]) -> Vec<f64> {
    table.iter().flat_map(|c| [c.re, c.im]).collect()
}

// ------------------------------------------------------- algebra helpers

/// Weight of the raw term `words`.
pub fn raw_weight<A: BasisAll>(words: &[u64], n_units: usize) -> u32 {
    at_width!(words.len(), |W| <A as propaq_core::algebra::basis::Basis<
        W,
    >>::weight(&key_of::<W>(words), n_units))
}

/// The character chi in Z_M of `t` against the generator `g`.
pub fn raw_character<A: BasisAll>(g: &[u64], t: &[u64]) -> u32 {
    at_width!(t.len().max(g.len()), |W| {
        let ctx = <A as propaq_core::algebra::basis::Basis<W>>::Rotation::make_gen_context(
            &key_of::<W>(g),
        );
        u32::from(
            <A as propaq_core::algebra::basis::Basis<W>>::Rotation::anticommutes(
                &ctx,
                &key_of::<W>(t),
            ),
        )
    })
}

/// The exponent `e` with `phase = exp(2 pi i e / D)`, for the phase order `D` of `A`.
pub fn phase_exponent<A: BasisAll>(phase: Complex64) -> u32 {
    let d = 4.0;
    let e = (phase.arg() * d / std::f64::consts::TAU).round() as i64;
    e.rem_euclid(d as i64) as u32
}

/// True if the character of `t` against `g` is zero, so a rotation about `g` leaves `t` unchanged.
pub fn raw_commutes<A: BasisAll>(t: &[u64], g: &[u64]) -> bool {
    at_width!(t.len().max(g.len()), |W| {
        let ctx = <A as propaq_core::algebra::basis::Basis<W>>::Rotation::make_gen_context(
            &key_of::<W>(g),
        );
        !<A as propaq_core::algebra::basis::Basis<W>>::Rotation::anticommutes(&ctx, &key_of::<W>(t))
    })
}

/// The product `g * t` has key words of length `t.len()` and a phase.
pub fn raw_product<A: BasisAll>(t: &[u64], g: &[u64]) -> (Vec<u64>, Complex64) {
    at_width!(t.len().max(g.len()), |W| {
        let ctx = <A as propaq_core::algebra::basis::Basis<W>>::Rotation::make_gen_context(
            &key_of::<W>(g),
        );
        let (key, phase) =
            <A as propaq_core::algebra::basis::Basis<W>>::Rotation::product(&ctx, &key_of::<W>(t));
        (words_of::<W>(&key, t.len()), phase)
    })
}

/// Diagonal expectation of the term `t` against `diag_state` (one bit per unit).
pub fn raw_trace<A: BasisAll>(t: &[u64], n_units: usize, diag_state: &[u64]) -> f64 {
    at_width!(t.len(), |W| {
        <A as propaq_core::algebra::basis::Basis<W>>::trace(&key_of::<W>(t), n_units, diag_state)
    })
}

/// The noise key of the raw term `t` (0 when the basis has no `noise_key` program).
pub fn raw_noise_key<A: BasisAll>(t: &[u64], n_units: usize) -> i64 {
    at_width!(t.len(), |W| {
        <A as propaq_core::algebra::basis::Basis<W>>::noise_key(&key_of::<W>(t), n_units)
    })
}

/// The `keep` value of the raw term `t` (1 when the basis has no `keep` program).
pub fn raw_keep<A: BasisAll>(t: &[u64], n_units: usize) -> i64 {
    at_width!(t.len(), |W| {
        <A as propaq_core::algebra::basis::Basis<W>>::keep(&key_of::<W>(t), n_units)
    })
}

/// Decodes a sparse row into raw words (plane 0 only).
fn decode_words(row: &[Position], plane_span: usize) -> SmallVec<[u64; 8]> {
    let stride = plane_span / 64;
    let mut buf: SmallVec<[u64; 8]> = smallvec![0u64; 2 * stride];
    let (a, b) = buf.split_at_mut(stride);
    sparse::decode_row_into(row, plane_span, [a, b]);
    buf.truncate(stride);
    buf
}

// ------------------------------------------------------------------ codec

/// The codec of algebra `A` with `B` bits per unit.
pub struct RawBasis<A, const B: usize>(PhantomData<fn() -> A>);

impl<A: BasisAll, const B: usize> AbstractTerm for RawTerm<A, B> {
    fn system_size(&self) -> u64 {
        self.n_units as u64
    }
}

impl<A: BasisAll, const B: usize> TermBasis for RawBasis<A, B> {
    type Term = RawTerm<A, B>;

    fn stride_words(n_units: usize) -> usize {
        raw_stride(n_units, B)
    }

    fn term_from_planes(term: [&[u64]; 2], n_units: usize) -> RawTerm<A, B> {
        RawTerm::new(term[0], n_units)
    }

    fn term_into_planes(term: &RawTerm<A, B>, _n_units: usize, out: [&mut [u64]; 2]) {
        out[0].fill(0);
        out[1].fill(0);
        let n = term.words.len().min(out[0].len());
        out[0][..n].copy_from_slice(&term.words[..n]);
    }

    fn weight_sparse(row: &[Position], plane_span: usize, n_units: usize) -> u32 {
        raw_weight::<A>(&decode_words(row, plane_span), n_units)
    }
}

impl<A: BasisAll, const B: usize> BasisCodec for RawBasis<A, B> {
    type Alg = A;

    const UNIT_NAME: &'static str = "units";
    const MAX_UNITS: usize = MAX_RAW_WORDS * 64 / B;
    const BITS_PER_UNIT: usize = B;

    fn state_bits(n_units: usize) -> usize {
        n_units * <A as propaq_core::algebra::basis::Basis<1>>::STATE_BITS_PER_UNIT
    }

    fn engine_units(n_units: usize) -> Option<usize> {
        Some(n_units)
    }

    fn extract_term(obj: &Bound<'_, PyAny>) -> PyResult<RawTerm<A, B>> {
        obj.extract()
    }

    fn to_words(term: &RawTerm<A, B>) -> Vec<u64> {
        term.words.clone()
    }

    fn from_words(words: &[u64], n_units: usize) -> RawTerm<A, B> {
        RawTerm::new(words, n_units)
    }

    fn file_identity() -> crate::term_io::BasisId {
        let id =
            crate::term_io::BasisId::new(<A as propaq_core::algebra::basis::Basis<1>>::KIND, B);
        match IR_HASH.get() {
            Some(h) => id.with_hash(h),
            None => id,
        }
    }
}

/// The IR hash (16 hex characters) used by the optional fixed-width raw codec.
static IR_HASH: std::sync::OnceLock<String> = std::sync::OnceLock::new();

/// Sets the IR hash that term files of raw bases carry. Only the first call counts.
pub fn set_ir_hash(hash: &str) {
    let _ = IR_HASH.set(hash.to_string());
}
