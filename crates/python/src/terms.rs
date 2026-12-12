use crate::codec::{BasisCodec, PyCoeff, StoreCoeff};
use crate::term_io::{FileCoeff, TermFileHeader, TermFileReader, TermFileWriter};
use crate::truncators::TruncationPolicy;
use num_complex::Complex64;
use propaq_core::algebra::coeff::CoeffRepr;
use propaq_core::algebra::traits::AbstractTerm;
use propaq_core::storage::terms::{TermBasis, TermSum};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rustc_hash::FxHashMap;
use std::marker::PhantomData;

/// Backing storage for a term sum.
pub enum Storage {
    /// Real f64 coefficient storage.
    F64(TermSum<f64>),
    /// Real f32 coefficient storage.
    F32(TermSum<f32>),
    /// Complex coefficients, for bases whose coefficients leave the reals.
    C64(TermSum<Complex64>),
}

impl Storage {
    /// Number of stored basis terms.
    pub fn len(&self) -> usize {
        match self {
            Storage::F64(s) => s.len(),
            Storage::F32(s) => s.len(),
            Storage::C64(s) => s.len(),
        }
    }

    /// Whether the store contains no terms.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// System size shared by the stored terms.
    pub fn n_units(&self) -> usize {
        match self {
            Storage::F64(s) => s.n_units,
            Storage::F32(s) => s.n_units,
            Storage::C64(s) => s.n_units,
        }
    }
}

/// A mutable, weighted sum of terms of basis `B`.
pub struct GenericTermSum<B: BasisCodec>
where
    B::Term: AbstractTerm,
{
    /// Owned row storage. Keep it consistent with the decoded-term index.
    pub inner: Storage,
    index: FxHashMap<B::Term, usize>,
    _basis: PhantomData<fn() -> B>,
}

/// Maps a `dtype` string to a storage kind. The coefficient type `K` of the
/// module decides which names are valid.
fn parse_dtype<K: PyCoeff>(dtype: Option<&str>) -> PyResult<&'static str> {
    match (K::COMPLEX, dtype) {
        (false, None | Some("float64")) => Ok("float64"),
        (false, Some("float32")) => Ok("float32"),
        (true, None | Some("complex128")) => Ok("complex128"),
        (true, Some("float64")) => Ok("float64"),
        (true, Some("float32")) => Ok("float32"),
        (_, Some(other)) => Err(PyValueError::new_err(format!("unknown dtype: {other}"))),
    }
}

fn require_real(z: Complex64) -> PyResult<()> {
    if z.im != 0.0 {
        return Err(PyValueError::new_err(
            "real coefficient storage cannot discard an imaginary component",
        ));
    }
    Ok(())
}

fn units_of<B: BasisCodec>(term: &B::Term) -> usize
where
    B::Term: AbstractTerm,
{
    term.system_size() as usize
}

fn ensure_sized<B: BasisCodec, C: CoeffRepr>(inner: &mut TermSum<C>, n_units: usize) -> PyResult<()>
where
    B::Term: AbstractTerm,
{
    if inner.n_units != n_units {
        if !inner.is_empty() {
            return Err(PyValueError::new_err(format!(
                "term system size {n_units} does not match the populated sum size {}",
                inner.n_units
            )));
        }
        *inner = new_sum::<B, C>(n_units)?;
    }
    Ok(())
}

/// Creates an empty sum sized for `n_units` and maps a width error to Python.
fn new_sum<B: BasisCodec, C: CoeffRepr>(n_units: usize) -> PyResult<TermSum<C>>
where
    B::Term: AbstractTerm,
{
    TermSum::new(n_units, B::stride_words(n_units)).map_err(crate::error::into_py)
}

fn planes_of<B: BasisCodec>(term: &B::Term, stride: usize) -> (Vec<u64>, Vec<u64>)
where
    B::Term: AbstractTerm,
{
    let mut a = vec![0u64; stride];
    let mut b = vec![0u64; stride];
    B::term_into_planes(term, units_of::<B>(term), [&mut a, &mut b]);
    (a, b)
}

fn add_raw<B: BasisCodec, C: CoeffRepr>(
    inner: &mut TermSum<C>,
    index: &mut FxHashMap<B::Term, usize>,
    term: B::Term,
    coeff: C,
) -> PyResult<()>
where
    B::Term: AbstractTerm,
{
    ensure_sized::<B, C>(inner, units_of::<B>(&term))?;
    if let Some(&row) = index.get(&term) {
        inner.coeffs[row].add_assign(coeff);
        return Ok(());
    }
    let (a, b) = planes_of::<B>(&term, inner.stride);
    let row = inner.len();
    inner.push([&a, &b], coeff);
    index.insert(term, row);
    Ok(())
}

/// Builds a term sum from the (key, coefficient) pairs the engine produces.
/// Keys are distinct there, but `add_raw` folds duplicates anyway.
pub fn term_sum_from_pairs<B: BasisCodec, C: CoeffRepr>(
    pairs: Vec<(B::Term, C)>,
    n_units: usize,
) -> PyResult<TermSum<C>>
where
    B::Term: AbstractTerm,
{
    let mut inner = new_sum::<B, C>(n_units)?;
    let mut index = FxHashMap::default();
    index.reserve(pairs.len());
    for (term, coeff) in pairs {
        add_raw::<B, C>(&mut inner, &mut index, term, coeff)?;
    }
    Ok(inner)
}

/// A one-row decode buffer, reused across rows.
struct RowDecoder {
    buf: Vec<u64>,
}

impl RowDecoder {
    fn new(stride: usize) -> Self {
        RowDecoder {
            buf: vec![0u64; 2 * stride],
        }
    }

    fn term<B: BasisCodec, C: CoeffRepr>(&mut self, terms: &TermSum<C>, i: usize) -> B::Term
    where
        B::Term: AbstractTerm,
    {
        B::term_from_planes(terms.decode_row(i, &mut self.buf), terms.n_units)
    }
}

/// The flat map the file I/O understands.
pub fn materialize<B: BasisCodec, C: CoeffRepr>(terms: &TermSum<C>) -> FxHashMap<B::Term, f64>
where
    B::Term: AbstractTerm,
{
    let mut map = FxHashMap::default();
    map.reserve(terms.len());
    let mut decoder = RowDecoder::new(terms.stride);
    for i in 0..terms.len() {
        map.insert(decoder.term::<B, C>(terms, i), terms.coeff(i).to_f64());
    }
    map
}

fn truncate_impl<B: BasisCodec, C: CoeffRepr>(
    inner: &TermSum<C>,
    policy: &Bound<'_, PyAny>,
) -> PyResult<TermSum<C>>
where
    B::Term: AbstractTerm,
{
    let n = inner.len();
    let plane_span = inner.plane_span();
    let n_units = inner.n_units;
    let mut kept = TermSum::new(n_units, inner.stride).map_err(crate::error::into_py)?;

    if let Ok(tp) = policy.extract::<PyRef<TruncationPolicy>>() {
        let wc = tp.weight_cutoff;
        let cc = tp.coeff_cutoff;
        for i in 0..n {
            let row = inner.row_positions(i);
            let w = B::weight_sparse(row, plane_span, n_units);
            let c = inner.coeff(i);
            if wc.is_none_or(|ww| w <= ww) && c.passes_coeff_cutoff(cc) {
                kept.push_positions(row, c.clone());
            }
        }
    } else {
        for i in 0..n {
            let row = inner.row_positions(i);
            let w = B::weight_sparse(row, plane_span, n_units);
            let c = inner.coeff(i);
            let should_remove: bool = policy
                .call_method1("should_truncate", (w, c.magnitude()))?
                .extract()?;
            if !should_remove {
                kept.push_positions(row, c.clone());
            }
        }
    }
    Ok(kept)
}

fn apply_damping_impl<B: BasisCodec, C: CoeffRepr>(
    inner: &mut TermSum<C>,
    noise: &Bound<'_, PyAny>,
    active_modes: u32,
) -> PyResult<()>
where
    B::Term: AbstractTerm,
{
    use crate::noise::UniformNoiseModel;
    let n = inner.len();
    let plane_span = inner.plane_span();
    let n_units = inner.n_units;
    if let Ok(unm) = noise.extract::<PyRef<UniformNoiseModel>>() {
        let d = unm.damping;
        for i in 0..n {
            let w = B::weight_sparse(inner.row_positions(i), plane_span, n_units);
            inner.coeffs[i].scale_real((-d * w as f64).exp());
        }
        return Ok(());
    }
    for i in 0..n {
        let w = B::weight_sparse(inner.row_positions(i), plane_span, n_units);
        let damping: f64 = noise
            .call_method1("damping_factor", (w, active_modes))?
            .extract()?;
        inner.coeffs[i].scale_real(damping);
    }
    Ok(())
}

fn norm_squared_impl<C: CoeffRepr>(inner: &TermSum<C>) -> f64 {
    inner.coeffs[..inner.len()]
        .iter()
        .map(|c| {
            let v = c.magnitude();
            v * v
        })
        .sum()
}

fn items_impl<B: BasisCodec, C: StoreCoeff, K: PyCoeff>(inner: &TermSum<C>) -> Vec<(B::Term, K)>
where
    B::Term: AbstractTerm,
{
    let mut decoder = RowDecoder::new(inner.stride);
    (0..inner.len())
        .map(|i| {
            (
                decoder.term::<B, C>(inner, i),
                K::py_from_complex(inner.coeff(i).to_complex()),
            )
        })
        .collect()
}

/// The (term, coefficient) pairs of a stored sum, with the stored coefficient type.
pub fn pairs_of<B: BasisCodec, C: CoeffRepr>(inner: &TermSum<C>) -> Vec<(B::Term, C)>
where
    B::Term: AbstractTerm,
{
    let mut decoder = RowDecoder::new(inner.stride);
    (0..inner.len())
        .map(|i| (decoder.term::<B, C>(inner, i), inner.coeff(i).clone()))
        .collect()
}

fn setitem_impl<B: BasisCodec, C: CoeffRepr>(
    inner: &mut TermSum<C>,
    index: &mut FxHashMap<B::Term, usize>,
    term: B::Term,
    coeff: C,
) -> PyResult<()>
where
    B::Term: AbstractTerm,
{
    ensure_sized::<B, C>(inner, units_of::<B>(&term))?;
    if let Some(&row) = index.get(&term) {
        inner.coeffs[row] = coeff;
        return Ok(());
    }
    let (a, b) = planes_of::<B>(&term, inner.stride);
    let row = inner.len();
    inner.push([&a, &b], coeff);
    index.insert(term, row);
    Ok(())
}

fn getitem_impl<B: BasisCodec, C: StoreCoeff, K: PyCoeff>(
    inner: &TermSum<C>,
    index: &FxHashMap<B::Term, usize>,
    term: &B::Term,
) -> K
where
    B::Term: AbstractTerm,
{
    index
        .get(term)
        .map(|&row| K::py_from_complex(inner.coeff(row).to_complex()))
        .unwrap_or_else(|| K::py_from_complex(Complex64::new(0.0, 0.0)))
}

fn fill_index<B: BasisCodec, C: CoeffRepr>(s: &TermSum<C>) -> FxHashMap<B::Term, usize>
where
    B::Term: AbstractTerm,
{
    let mut index = FxHashMap::default();
    index.reserve(s.len());
    let mut decoder = RowDecoder::new(s.stride);
    for i in 0..s.len() {
        index.insert(decoder.term::<B, C>(s, i), i);
    }
    index
}

fn no_complex_into_real() -> PyErr {
    pyo3::exceptions::PyValueError::new_err(
        "the term file has complex coefficients, but this term sum has real coefficients",
    )
}

/// Writes all rows of `terms` to a v2 term file.
fn save_sum<B: BasisCodec, C: StoreCoeff>(terms: &TermSum<C>, path: &str) -> PyResult<()>
where
    B::Term: AbstractTerm,
{
    let bits = B::BITS_PER_UNIT;
    let mut decoder = RowDecoder::new(terms.stride);
    let mut id = B::file_identity().normalized();
    id.bits_per_unit = bits as u32;
    let (n_units, wpk) = if terms.is_empty() {
        (0u64, 1usize)
    } else {
        let first = decoder.term::<B, C>(terms, 0);
        let units = B::engine_units(first.system_size() as usize).ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(
                "the terms have a size that has no term file layout",
            )
        })?;
        (
            units as u64,
            crate::term_io::words_for(units as u64, bits as u32) as usize,
        )
    };
    let header = TermFileHeader {
        id,
        n_units,
        words_per_key: wpk as u32,
        complex: C::IS_COMPLEX,
        n_terms: terms.len() as u64,
        legacy: false,
    };
    let mut writer = TermFileWriter::create(path, &header)?;
    for i in 0..terms.len() {
        let term = decoder.term::<B, C>(terms, i);
        let mut words = B::to_words(&term);
        if words.len() > wpk && words[wpk..].iter().any(|&w| w != 0) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "a term does not fit the file layout",
            ));
        }
        words.resize(wpk, 0);
        let z = terms.coeff(i).to_complex();
        let coeff = if C::IS_COMPLEX {
            FileCoeff::Complex(z)
        } else {
            FileCoeff::Real(z.re)
        };
        writer.write_term(&words, coeff)?;
    }
    writer.finish()
}

/// A loaded sum and its term index.
type Loaded<B, C> = (TermSum<C>, FxHashMap<<B as TermBasis>::Term, usize>);

/// Reads a term file into a stored sum.
fn load_sum<B: BasisCodec, C: StoreCoeff>(
    mut reader: TermFileReader,
    size: usize,
) -> PyResult<Loaded<B, C>>
where
    B::Term: AbstractTerm,
{
    let mut inner = new_sum::<B, C>(size)?;
    let mut index = FxHashMap::default();
    index.reserve((reader.header.n_terms as usize).min(1 << 24));
    while let Some((words, coeff)) = reader.next_term()? {
        let term = B::from_words(&words, size);
        add_raw::<B, C>(
            &mut inner,
            &mut index,
            term,
            C::from_complex(coeff.to_complex()),
        )?;
    }
    Ok((inner, index))
}

/// Opens `path` for basis `B`, checks it, and gives the reader and the term size.
pub fn open_term_file<B: BasisCodec>(path: &str) -> PyResult<(TermFileReader, usize)>
where
    B::Term: AbstractTerm,
{
    let reader = TermFileReader::open(path, &B::file_identity())?;
    let units = reader.header.n_units as usize;
    let size = if units == 0 {
        0
    } else {
        B::size_of_units(units).ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "the term file has {units} units. This basis has no term size for that"
            ))
        })?
    };
    Ok((reader, size))
}

impl<B: BasisCodec> GenericTermSum<B>
where
    B::Term: AbstractTerm,
{
    /// Wrap owned f64 rows and build the decoded-term index.
    pub fn from_store(inner: TermSum<f64>) -> Self {
        Self::from_storage(Storage::F64(inner))
    }

    /// Same as `from_store`, for an f32-backed `TermSum`.
    pub fn from_store_f32(inner: TermSum<f32>) -> Self {
        Self::from_storage(Storage::F32(inner))
    }

    /// Same as `from_store`, for a complex-backed `TermSum`.
    pub fn from_store_c64(inner: TermSum<Complex64>) -> Self {
        Self::from_storage(Storage::C64(inner))
    }

    /// Wrap owned rows of any supported dtype and build their term index.
    pub fn from_storage(inner: Storage) -> Self {
        let index = match &inner {
            Storage::F64(s) => fill_index::<B, f64>(s),
            Storage::F32(s) => fill_index::<B, f32>(s),
            Storage::C64(s) => fill_index::<B, Complex64>(s),
        };
        GenericTermSum {
            inner,
            index,
            _basis: PhantomData,
        }
    }

    /// Number of units (precision-independent).
    /// System size shared by the stored terms.
    pub fn n_units(&self) -> usize {
        self.inner.n_units()
    }

    /// Coefficients widened to f64, regardless of storage precision.
    /// Complex coefficients lose their imaginary part.
    pub fn as_f64(&self) -> TermSum<f64> {
        match &self.inner {
            Storage::F64(s) => s.map_coeffs(|c| *c),
            Storage::F32(s) => s.map_coeffs(|c| *c as f64),
            Storage::C64(s) => s.map_coeffs(|c| c.re),
        }
    }

    /// Builds a term sum from a Python dict of term to coefficient.
    pub fn from_dict<K: PyCoeff>(
        terms: Option<&Bound<'_, PyDict>>,
        dtype: Option<&str>,
    ) -> PyResult<Self> {
        fn fill<B: BasisCodec, C: StoreCoeff, K: PyCoeff>(
            terms: Option<&Bound<'_, PyDict>>,
            index: &mut FxHashMap<B::Term, usize>,
        ) -> PyResult<TermSum<C>>
        where
            B::Term: AbstractTerm,
        {
            let mut inner = new_sum::<B, C>(0)?;
            if let Some(dict) = terms {
                index.reserve(dict.len());
                for (k, v) in dict.iter() {
                    let key = B::extract_term(&k)?;
                    let val: K = v.extract().map_err(Into::into)?;
                    let z = val.py_to_complex();
                    if !C::IS_COMPLEX {
                        require_real(z)?;
                    }
                    add_raw::<B, C>(&mut inner, index, key, C::from_complex(z))?;
                }
            }
            Ok(inner)
        }
        let mut index = FxHashMap::default();
        let inner = match parse_dtype::<K>(dtype)? {
            "float32" => Storage::F32(fill::<B, f32, K>(terms, &mut index)?),
            "complex128" => Storage::C64(fill::<B, Complex64, K>(terms, &mut index)?),
            _ => Storage::F64(fill::<B, f64, K>(terms, &mut index)?),
        };
        Ok(GenericTermSum {
            inner,
            index,
            _basis: PhantomData,
        })
    }

    /// Name of the stored coefficient dtype.
    pub fn dtype(&self) -> &'static str {
        match &self.inner {
            Storage::F64(_) => "float64",
            Storage::F32(_) => "float32",
            Storage::C64(_) => "complex128",
        }
    }

    /// Add a coefficient to a term, inserting the term if absent.
    ///
    /// # Errors
    ///
    /// Returns a Python exception for a mismatched system size, an unsupported
    /// width or a complex value that real storage cannot represent.
    pub fn add<K: PyCoeff>(&mut self, term: B::Term, coeff: K) -> PyResult<()> {
        let z = coeff.py_to_complex();
        if !matches!(self.inner, Storage::C64(_)) {
            require_real(z)?;
        }
        match &mut self.inner {
            Storage::F64(inner) => {
                add_raw::<B, f64>(inner, &mut self.index, term, f64::from_complex(z))
            }
            Storage::F32(inner) => {
                add_raw::<B, f32>(inner, &mut self.index, term, f32::from_complex(z))
            }
            Storage::C64(inner) => add_raw::<B, Complex64>(inner, &mut self.index, term, z),
        }
    }

    /// Multiply every stored coefficient in place by a real factor.
    pub fn scale(&mut self, factor: f64) {
        match &mut self.inner {
            Storage::F64(inner) => {
                let n = inner.len();
                inner.coeffs[..n]
                    .iter_mut()
                    .for_each(|c| c.scale_real(factor));
            }
            Storage::F32(inner) => {
                let n = inner.len();
                inner.coeffs[..n]
                    .iter_mut()
                    .for_each(|c| c.scale_real(factor));
            }
            Storage::C64(inner) => {
                let n = inner.len();
                inner.coeffs[..n]
                    .iter_mut()
                    .for_each(|c| c.scale_real(factor));
            }
        }
    }

    /// `merge`. `type_name` appears in the dtype-mismatch error.
    pub fn merge(&mut self, other: &Self, type_name: &str) -> PyResult<()> {
        fn merge_rows<B: BasisCodec, C: CoeffRepr>(
            dst: &mut TermSum<C>,
            index: &mut FxHashMap<B::Term, usize>,
            src: &TermSum<C>,
        ) -> PyResult<()>
        where
            B::Term: AbstractTerm,
        {
            let mut decoder = RowDecoder::new(src.stride);
            for i in 0..src.len() {
                let term = decoder.term::<B, C>(src, i);
                add_raw::<B, C>(dst, index, term, src.coeff(i).clone())?;
            }
            Ok(())
        }
        match (&mut self.inner, &other.inner) {
            (Storage::F64(dst), Storage::F64(src)) => {
                merge_rows::<B, f64>(dst, &mut self.index, src)
            }
            (Storage::F32(dst), Storage::F32(src)) => {
                merge_rows::<B, f32>(dst, &mut self.index, src)
            }
            (Storage::C64(dst), Storage::C64(src)) => {
                merge_rows::<B, Complex64>(dst, &mut self.index, src)
            }
            _ => Err(PyValueError::new_err(format!(
                "cannot merge {type_name}s with different dtypes"
            ))),
        }
    }

    /// Merges a stream of terms, one at a time.
    pub fn merge_stream(
        &mut self,
        stream: impl Iterator<Item = PyResult<(B::Term, FileCoeff)>>,
    ) -> PyResult<()> {
        match &mut self.inner {
            Storage::F64(inner) => {
                for result in stream {
                    let (term, coeff) = result?;
                    let FileCoeff::Real(coeff) = coeff else {
                        return Err(no_complex_into_real());
                    };
                    add_raw::<B, f64>(inner, &mut self.index, term, coeff)?;
                }
            }
            Storage::F32(inner) => {
                for result in stream {
                    let (term, coeff) = result?;
                    let FileCoeff::Real(coeff) = coeff else {
                        return Err(no_complex_into_real());
                    };
                    add_raw::<B, f32>(inner, &mut self.index, term, coeff as f32)?;
                }
            }
            Storage::C64(inner) => {
                for result in stream {
                    let (term, coeff) = result?;
                    add_raw::<B, Complex64>(inner, &mut self.index, term, coeff.to_complex())?;
                }
            }
        }
        Ok(())
    }

    /// Replace the sum with terms admitted by a supported Python policy.
    ///
    /// A failed policy leaves the sum unchanged.
    ///
    /// # Errors
    ///
    /// Returns a Python exception for an unsupported or failing policy.
    pub fn truncate(&mut self, policy: &Bound<'_, PyAny>) -> PyResult<()> {
        let new_self = match &self.inner {
            Storage::F64(inner) => Self::from_store(truncate_impl::<B, f64>(inner, policy)?),
            Storage::F32(inner) => Self::from_store_f32(truncate_impl::<B, f32>(inner, policy)?),
            Storage::C64(inner) => {
                Self::from_store_c64(truncate_impl::<B, Complex64>(inner, policy)?)
            }
        };
        *self = new_self;
        Ok(())
    }

    /// Apply weight damping in place through a Python noise hook.
    ///
    /// # Errors
    ///
    /// Returns a Python exception if the hook fails. Earlier rows may be changed.
    pub fn apply_damping(&mut self, noise: &Bound<'_, PyAny>, active_modes: u32) -> PyResult<()> {
        match &mut self.inner {
            Storage::F64(inner) => apply_damping_impl::<B, f64>(inner, noise, active_modes),
            Storage::F32(inner) => apply_damping_impl::<B, f32>(inner, noise, active_modes),
            Storage::C64(inner) => apply_damping_impl::<B, Complex64>(inner, noise, active_modes),
        }
    }

    /// Bytes occupied by resident sparse keys, excluding coefficients.
    pub fn sparse_key_bytes(&self) -> usize {
        match &self.inner {
            Storage::F64(s) => s.sparse_key_bytes(),
            Storage::F32(s) => s.sparse_key_bytes(),
            Storage::C64(s) => s.sparse_key_bytes(),
        }
    }

    /// Sum the squared magnitudes of the stored coefficients.
    pub fn norm_squared(&self) -> f64 {
        match &self.inner {
            Storage::F64(inner) => norm_squared_impl(inner),
            Storage::F32(inner) => norm_squared_impl(inner),
            Storage::C64(inner) => norm_squared_impl(inner),
        }
    }

    /// Copy decoded terms and coefficients into an owned vector.
    pub fn items<K: PyCoeff>(&self) -> Vec<(B::Term, K)> {
        match &self.inner {
            Storage::F64(inner) => items_impl::<B, f64, K>(inner),
            Storage::F32(inner) => items_impl::<B, f32, K>(inner),
            Storage::C64(inner) => items_impl::<B, Complex64, K>(inner),
        }
    }

    /// Number of stored basis terms.
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// Whether the store contains no terms.
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Replace a term's coefficient, inserting the term if absent.
    ///
    /// # Errors
    ///
    /// Returns a Python exception for a mismatched system size, an unsupported
    /// width or a complex value that real storage cannot represent.
    pub fn set_item<K: PyCoeff>(&mut self, term: B::Term, coeff: K) -> PyResult<()> {
        let z = coeff.py_to_complex();
        if !matches!(self.inner, Storage::C64(_)) {
            require_real(z)?;
        }
        match &mut self.inner {
            Storage::F64(inner) => {
                setitem_impl::<B, f64>(inner, &mut self.index, term, f64::from_complex(z))
            }
            Storage::F32(inner) => {
                setitem_impl::<B, f32>(inner, &mut self.index, term, f32::from_complex(z))
            }
            Storage::C64(inner) => setitem_impl::<B, Complex64>(inner, &mut self.index, term, z),
        }
    }

    /// Return a term's coefficient, or zero when the term is absent.
    pub fn get_item<K: PyCoeff>(&self, term: &B::Term) -> K {
        match &self.inner {
            Storage::F64(inner) => getitem_impl::<B, f64, K>(inner, &self.index, term),
            Storage::F32(inner) => getitem_impl::<B, f32, K>(inner, &self.index, term),
            Storage::C64(inner) => getitem_impl::<B, Complex64, K>(inner, &self.index, term),
        }
    }

    /// Copy row storage and its term index into an independent sum.
    pub fn copy(&self) -> Self {
        let inner = match &self.inner {
            Storage::F64(s) => Storage::F64(s.copy()),
            Storage::F32(s) => Storage::F32(s.copy()),
            Storage::C64(s) => Storage::C64(s.copy()),
        };
        GenericTermSum {
            inner,
            index: self.index.clone(),
            _basis: PhantomData,
        }
    }

    /// Loads a v2 or legacy term file. `module_complex` says that the Python
    /// coefficient type of the module is complex. A complex file needs it.
    /// A real file loads as f64, or as complex128 if `module_complex` is set.
    pub fn from_file(path: &str, module_complex: bool) -> PyResult<Self> {
        let (reader, size) = open_term_file::<B>(path)?;
        if reader.header.complex && !module_complex {
            return Err(no_complex_into_real());
        }
        if reader.header.complex || module_complex {
            let (inner, index) = load_sum::<B, Complex64>(reader, size)?;
            Ok(GenericTermSum {
                inner: Storage::C64(inner),
                index,
                _basis: PhantomData,
            })
        } else {
            let (inner, index) = load_sum::<B, f64>(reader, size)?;
            Ok(GenericTermSum {
                inner: Storage::F64(inner),
                index,
                _basis: PhantomData,
            })
        }
    }

    /// Write a compressed term file and flush the completed stream.
    ///
    /// # Errors
    ///
    /// Returns a Python exception for an invalid layout or an IO failure.
    pub fn save(&self, path: &str) -> PyResult<()> {
        match &self.inner {
            Storage::F64(inner) => save_sum::<B, f64>(inner, path),
            Storage::F32(inner) => save_sum::<B, f32>(inner, path),
            Storage::C64(inner) => save_sum::<B, Complex64>(inner, path),
        }
    }
}

// ------------------------------------------------------------- propagation
