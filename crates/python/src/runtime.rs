//! Python bindings for the universal, runtime-described basis engine.

use num_complex::Complex64;
use propaq_core::algebra::basis::BasisKind;
use propaq_core::algebra::bitset::Bitset;
use propaq_core::algebra::compiled::{CompiledBasis as CoreCompiledBasis, RuntimeBasis};
use propaq_core::engine::partition::EmitCutoff;
use propaq_core::engine::run::{hooked_runner_for, RunGate, RunInputs};
use propaq_core::io::terms::{BasisId, TermFileHeader};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::pyclass::{PyTraverseError, PyVisit};
use pyo3::types::{PyDict, PyList, PyTuple};
use std::sync::Arc;

use crate::codec::StoreCoeff;
use crate::compiled::CompiledBasis;
use crate::progress::Progress;
use crate::run_config::RunConfig;
use crate::term_io::{FileCoeff, TermFileReader, TermFileWriter};
use crate::truncators::{
    reject_numerical_only, reject_surrogate_only, resolve_config, resolve_truncation,
};

const MAX_RUNTIME_BITS: usize = 4096;

fn runtime_width(n_units: usize, bits_per_unit: usize) -> PyResult<usize> {
    if n_units == 0 {
        return Err(PyValueError::new_err(
            "unit count must be positive for populated term sums",
        ));
    }
    n_units
        .checked_mul(bits_per_unit)
        .filter(|bits| *bits <= MAX_RUNTIME_BITS)
        .ok_or_else(|| {
            PyValueError::new_err(format!(
                "unit count exceeds the basis width capacity of {MAX_RUNTIME_BITS} bits"
            ))
        })
}

fn normalize_runtime_key(
    words: &[u64],
    n_units: usize,
    bits_per_unit: usize,
) -> PyResult<Vec<u64>> {
    let n_bits = runtime_width(n_units, bits_per_unit)?;
    let n_words = n_bits.div_ceil(64).max(1);
    if words.len() > n_words {
        return Err(PyValueError::new_err("term exceeds the basis width"));
    }
    let mut normalized = vec![0; n_words];
    normalized[..words.len()].copy_from_slice(words);
    if !n_bits.is_multiple_of(64) && normalized[n_bits / 64] >> (n_bits % 64) != 0 {
        return Err(PyValueError::new_err("term exceeds the basis width"));
    }
    Ok(normalized)
}

/// The terms and coefficients of a compiled basis in Rust storage.
#[pyo3_stub_gen::derive::gen_stub_pyclass]
#[pyclass(module = "propaq._rust_core")]
pub struct RuntimeTermSum {
    pub(crate) terms: Vec<(Vec<u64>, Complex64)>,
    n_units: usize,
    bits_per_unit: usize,
    dtype: String,
    file_identity: String,
    source_hash: String,
    kind: String,
}

#[pyo3_stub_gen::derive::gen_stub_pymethods]
#[pymethods]
impl RuntimeTermSum {
    /// Create a term sum.
    ///
    /// Args:
    ///     terms: An optional mapping from `Term` to coefficient.
    ///     n_units: The number of units of each term. The first term sets it when it is
    ///         None.
    ///     bits_per_unit: The number of key bits for each unit.
    ///     dtype: The coefficient type, which is `float64`, `float32`, or `complex128`.
    ///     file_identity: The name of the basis in term files.
    ///     source_hash: The hash of the basis source as 64 hexadecimal characters.
    ///     kind: The basis kind, which is `Pauli`, `Majorana`, or `Custom`.
    ///
    /// Raises:
    ///     ValueError: If an argument is invalid or a term does not fit the width.
    ///     TypeError: If `terms` is not a mapping.
    #[new]
    #[pyo3(signature = (terms=None, *, n_units=None, bits_per_unit, dtype="complex128", file_identity="custom", source_hash="0000000000000000000000000000000000000000000000000000000000000000", kind="Custom"))]
    // The Python signature is public API and its keyword arguments are part of
    // the contract. The Rust body passes them on to `RuntimeTermSum::empty`.
    #[allow(
        clippy::too_many_arguments,
        reason = "the Python constructor signature is public API and callers pass these arguments by name"
    )]
    fn new(
        terms: Option<&Bound<'_, PyAny>>,
        n_units: Option<usize>,
        bits_per_unit: usize,
        dtype: &str,
        file_identity: &str,
        source_hash: &str,
        kind: &str,
    ) -> PyResult<Self> {
        let mut out = Self::empty(
            n_units.unwrap_or(0),
            bits_per_unit,
            dtype,
            file_identity,
            source_hash,
            kind,
        )?;
        if let Some(terms) = terms {
            let mapping = terms.cast::<PyDict>().map_err(|_| {
                PyTypeError::new_err("terms must be a mapping from Term to coefficient")
            })?;
            out.terms.reserve(mapping.len());
            for (key, value) in mapping.iter() {
                let key = key.extract::<PyRef<crate::term::RawKey>>()?;
                if out.n_units == 0 {
                    out.n_units = key.n_units;
                }
                if key.n_units != out.n_units {
                    return Err(PyValueError::new_err(
                        "all terms must have the same n_units",
                    ));
                }
                let words = normalize_runtime_key(&key.words, out.n_units, bits_per_unit)?;
                let coefficient = out.storage_coefficient(value.extract::<Complex64>()?)?;
                // RawKey has canonical words and dictionary keys are unique.
                // Width normalization preserves equality at this unit count.
                out.terms.push((words, coefficient));
            }
        }
        Ok(out)
    }

    /// The number of units of each term, or 0 for an empty sum.
    #[getter]
    fn n_units(&self) -> usize {
        self.n_units
    }

    /// The coefficient type.
    #[getter]
    fn dtype(&self) -> &str {
        &self.dtype
    }

    fn __len__(&self) -> usize {
        self.terms.len()
    }

    fn __getitem__(&self, term: PyRef<'_, crate::term::RawKey>) -> PyResult<Complex64> {
        if self.n_units != 0 && term.n_units != self.n_units {
            return Err(PyValueError::new_err(
                "term n_units does not match term sum",
            ));
        }
        let n_units = if self.n_units == 0 {
            term.n_units
        } else {
            self.n_units
        };
        let words = normalize_runtime_key(&term.words, n_units, self.bits_per_unit)?;
        self.terms
            .iter()
            .find(|(key, _)| *key == words)
            .map(|(_, value)| *value)
            .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err("term is not present"))
    }

    fn __setitem__(
        &mut self,
        term: PyRef<'_, crate::term::RawKey>,
        coefficient: Complex64,
    ) -> PyResult<()> {
        if self.n_units != 0 && term.n_units != self.n_units {
            return Err(PyValueError::new_err(
                "term n_units does not match term sum",
            ));
        }
        let n_units = if self.n_units == 0 {
            term.n_units
        } else {
            self.n_units
        };
        let words = normalize_runtime_key(&term.words, n_units, self.bits_per_unit)?;
        self.n_units = n_units;
        self.insert(words, coefficient)
    }

    /// Add a coefficient to a term.
    ///
    /// Args:
    ///     term: The term.
    ///     coefficient: The coefficient to add.
    ///
    /// Raises:
    ///     ValueError: If the term does not fit the system size.
    fn add(
        &mut self,
        term: PyRef<'_, crate::term::RawKey>,
        coefficient: Complex64,
    ) -> PyResult<()> {
        self.__setitem__(term, coefficient)
    }

    /// Add all terms of a term stream to this sum.
    ///
    /// Args:
    ///     stream: An iterable of term and coefficient pairs, such as a
    ///         `RuntimeTermStreamer`.
    ///
    /// Raises:
    ///     ValueError: If a term does not fit the system size.
    fn merge_from_file(&mut self, stream: &Bound<'_, PyAny>) -> PyResult<()> {
        let iterator = stream.try_iter()?;
        for row in iterator {
            let row = row?;
            let pair = row.cast::<PyTuple>()?;
            let term = pair.get_item(0)?.extract::<PyRef<crate::term::RawKey>>()?;
            let coefficient = pair.get_item(1)?.extract::<Complex64>()?;
            self.__setitem__(term, coefficient)?;
        }
        Ok(())
    }

    /// Return a list of term and coefficient pairs.
    fn items(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let rows = PyList::empty(py);
        for (words, coeff) in &self.terms {
            let term = crate::term::RawKey::canonical(words.clone(), self.n_units);
            rows.append((term, *coeff))?;
        }
        Ok(rows.into_any().unbind())
    }

    /// Save the terms to a gzip-compressed term file.
    ///
    /// Args:
    ///     path: The path of the output file.
    fn save(&self, py: Python<'_>, path: &str) -> PyResult<()> {
        py.detach(|| self.write_file(path))
    }

    /// Load a term sum from a term file.
    ///
    /// Args:
    ///     path: The path of the input file.
    ///     bits_per_unit: The number of key bits for each unit.
    ///     file_identity: The name of the basis in term files.
    ///     source_hash: The hash of the basis source.
    ///     kind: The basis kind, which is `Pauli`, `Majorana`, or `Custom`.
    ///
    /// Returns:
    ///     The loaded term sum.
    ///
    /// Raises:
    ///     ValueError: If the file does not match the basis.
    #[staticmethod]
    #[pyo3(signature = (path, *, bits_per_unit, file_identity, source_hash, kind))]
    fn from_file(
        py: Python<'_>,
        path: &str,
        bits_per_unit: usize,
        file_identity: &str,
        source_hash: &str,
        kind: &str,
    ) -> PyResult<Self> {
        py.detach(|| Self::read_file(path, bits_per_unit, file_identity, source_hash, kind))
    }
}

impl RuntimeTermSum {
    /// Writes the terms to a term file. This function needs no interpreter access.
    fn write_file(&self, path: &str) -> PyResult<()> {
        let id = self.basis_id()?;
        let n_bits = runtime_width(self.n_units, self.bits_per_unit)?;
        let header = TermFileHeader {
            id,
            n_units: self.n_units as u64,
            words_per_key: (n_bits.div_ceil(64).max(1)) as u32,
            complex: self.dtype == "complex128",
            n_terms: self.terms.len() as u64,
            legacy: false,
        };
        let mut writer = TermFileWriter::create(path, &header)?;
        for (words, coeff) in &self.terms {
            let coefficient = if header.complex {
                FileCoeff::Complex(*coeff)
            } else {
                FileCoeff::Real(coeff.re)
            };
            writer.write_term(&words[..header.words_per_key as usize], coefficient)?;
        }
        writer.finish()
    }

    /// Reads a term file. This function needs no interpreter access.
    fn read_file(
        path: &str,
        bits_per_unit: usize,
        file_identity: &str,
        source_hash: &str,
        kind: &str,
    ) -> PyResult<Self> {
        let mut identity = Self::empty(
            1,
            bits_per_unit,
            "complex128",
            file_identity,
            source_hash,
            kind,
        )?;
        let expected = identity.basis_id()?;
        let mut reader = TermFileReader::open(path, &expected)?;
        let n_units = reader.header.n_units as usize;
        runtime_width(n_units, bits_per_unit)?;
        identity.n_units = n_units;
        identity.dtype = if reader.header.complex {
            "complex128"
        } else {
            "float64"
        }
        .into();
        while let Some((words, coeff)) = reader.next_term()? {
            identity.terms.push((words, coeff.to_complex()));
        }
        Ok(identity)
    }
}

/// An iterator over the terms of a term file for a compiled basis.
#[pyo3_stub_gen::derive::gen_stub_pyclass]
#[pyclass(module = "propaq._rust_core")]
pub struct RuntimeTermStreamer {
    reader: TermFileReader,
}

#[pyo3_stub_gen::derive::gen_stub_pymethods]
#[pymethods]
impl RuntimeTermStreamer {
    /// Open a term file for lazy iteration.
    ///
    /// Args:
    ///     path: The path of the input file.
    ///     bits_per_unit: The number of key bits for each unit.
    ///     file_identity: The name of the basis in term files.
    ///     source_hash: The hash of the basis source.
    ///     kind: The basis kind, which is `Pauli`, `Majorana`, or `Custom`.
    ///
    /// Returns:
    ///     The iterator over term and coefficient pairs.
    ///
    /// Raises:
    ///     ValueError: If the file does not match the basis.
    #[staticmethod]
    #[pyo3(signature = (path, *, bits_per_unit, file_identity, source_hash, kind))]
    fn from_file(
        path: &str,
        bits_per_unit: usize,
        file_identity: &str,
        source_hash: &str,
        kind: &str,
    ) -> PyResult<Self> {
        let id = runtime_file_id(bits_per_unit, source_hash, kind)?;
        let reader = TermFileReader::open(path, &id)?;
        runtime_width(reader.header.n_units as usize, bits_per_unit)?;
        let _ = file_identity;
        Ok(Self { reader })
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(mut slf: PyRefMut<'_, Self>) -> PyResult<Option<(crate::term::RawKey, Complex64)>> {
        let Some((words, coefficient)) = slf.reader.next_term()? else {
            return Ok(None);
        };
        let term = crate::term::RawKey::canonical(words, slf.reader.header.n_units as usize);
        Ok(Some((term, coefficient.to_complex())))
    }
}

fn runtime_file_id(bits_per_unit: usize, source_hash: &str, kind: &str) -> PyResult<BasisId> {
    if bits_per_unit == 0 {
        return Err(PyValueError::new_err("bits_per_unit must be positive"));
    }
    let mut id = BasisId::new(parse_kind(kind)?, bits_per_unit);
    if source_hash.len() != 64 || !source_hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(PyValueError::new_err(
            "source_hash must be 64 hexadecimal characters",
        ));
    }
    if &source_hash[..16] != "0000000000000000" {
        id = id.with_hash(&source_hash[..16]);
    }
    Ok(id.normalized())
}

impl RuntimeTermSum {
    fn empty(
        n_units: usize,
        bits_per_unit: usize,
        dtype: &str,
        file_identity: &str,
        source_hash: &str,
        kind: &str,
    ) -> PyResult<Self> {
        if bits_per_unit == 0 {
            return Err(PyValueError::new_err("bits_per_unit must be positive"));
        }
        if n_units != 0 {
            runtime_width(n_units, bits_per_unit)?;
        }
        if !matches!(dtype, "float64" | "float32" | "complex128") {
            return Err(PyValueError::new_err(
                "dtype must be float64, float32, or complex128",
            ));
        }
        if source_hash.len() != 64 || !source_hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return Err(PyValueError::new_err(
                "source_hash must have 64 hexadecimal characters",
            ));
        }
        Ok(Self {
            terms: Vec::new(),
            n_units,
            bits_per_unit,
            dtype: dtype.into(),
            file_identity: file_identity.into(),
            source_hash: source_hash.into(),
            kind: kind.into(),
        })
    }

    fn storage_coefficient(&self, coeff: Complex64) -> PyResult<Complex64> {
        if self.dtype != "complex128" && coeff.im != 0.0 {
            return Err(PyValueError::new_err(
                "real coefficient storage cannot discard an imaginary component",
            ));
        }
        Ok(if self.dtype == "float32" {
            Complex64::new(f64::from(coeff.re as f32), 0.0)
        } else if self.dtype == "float64" {
            Complex64::new(coeff.re, 0.0)
        } else {
            coeff
        })
    }

    fn insert(&mut self, words: Vec<u64>, coeff: Complex64) -> PyResult<()> {
        let coeff = self.storage_coefficient(coeff)?;
        if let Some((_, value)) = self.terms.iter_mut().find(|(key, _)| *key == words) {
            *value += coeff;
        } else {
            self.terms.push((words, coeff));
        }
        Ok(())
    }

    fn basis_id(&self) -> PyResult<BasisId> {
        let kind = parse_kind(&self.kind)?;
        let mut id = BasisId::new(kind, self.bits_per_unit);
        let hash = self.source_hash.get(..16).unwrap_or("");
        if hash != "0000000000000000" {
            id = id.with_hash(hash);
        }
        Ok(id.normalized())
    }
}

/// A propagator that runs a compiled basis through a circuit.
///
/// The compiler front end installs a `CompiledBasis` before a run. The run releases the
/// Python interpreter lock while the worker threads operate.
#[pyo3_stub_gen::derive::gen_stub_pyclass]
#[pyclass(module = "propaq._rust_core")]
pub struct RuntimePropagator {
    inner: RunConfig,
    compiled_basis: Option<Arc<CoreCompiledBasis>>,
    compiled_owner: Option<Py<CompiledBasis>>,
    symbolic: bool,
    bounded_weight: bool,
    last_result: Option<crate::results::PropagationResult>,
}

#[pymethods]
impl RuntimePropagator {
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.inner.noise)?;
        visit.call(&self.inner.batch_owner)?;
        visit.call(&self.compiled_owner)
    }

    fn __clear__(&mut self) {
        // Drop callback tables before the Python objects that own their code.
        self.inner.batch_kernel = None;
        self.compiled_basis = None;
        self.inner.batch_owner = None;
        self.compiled_owner = None;
        self.inner.noise = None;
    }
}

#[pyo3_stub_gen::derive::gen_stub_pymethods]
#[pymethods]
impl RuntimePropagator {
    /// Create a propagator and its worker threads.
    ///
    /// Args:
    ///     noise: An optional noise model.
    ///     truncation: An optional truncation policy or list of truncators.
    ///     n_threads: The number of worker threads. The default uses all cores.
    ///     logger: An optional `Logger`.
    ///     pin_threads: Whether to pin each worker thread to one CPU.
    ///     progress_bar: Whether to show a tqdm progress bar.
    ///     progress_every: The number of gates between progress updates.
    ///     symbolic: Whether to build surrogate models instead of numerical results.
    ///     bounded_weight: Whether the weight of each term has a known bound, so that
    ///         noise can use a weight table.
    ///
    /// Raises:
    ///     ValueError: If a truncator does not fit the propagator mode.
    ///     RuntimeError: If the worker threads cannot start.
    #[new]
    #[pyo3(signature = (noise=None, truncation=None, n_threads=None, logger=None, pin_threads=true, progress_bar=false, progress_every=1, symbolic=false, bounded_weight=false))]
    // The Python signature is public API and Python callers pass these
    // arguments by name. The body gathers the pool and log settings in
    // `RunConfig`.
    #[allow(
        clippy::too_many_arguments,
        reason = "the Python constructor signature is public API and callers pass these arguments by name"
    )]
    fn new(
        noise: Option<Py<PyAny>>,
        truncation: Option<&Bound<'_, PyAny>>,
        n_threads: Option<usize>,
        logger: Option<Py<PyAny>>,
        pin_threads: bool,
        progress_bar: bool,
        progress_every: usize,
        symbolic: bool,
        bounded_weight: bool,
    ) -> PyResult<Self> {
        let truncators = resolve_truncation(truncation)?;
        if symbolic {
            reject_numerical_only(&truncators)?;
        } else {
            reject_surrogate_only(&truncators)?;
        }
        Ok(Self {
            inner: RunConfig::new(
                noise,
                truncators,
                n_threads,
                logger,
                pin_threads,
                progress_bar,
                progress_every,
            )?,
            compiled_basis: None,
            compiled_owner: None,
            symbolic,
            bounded_weight,
            last_result: None,
        })
    }

    /// Install the compiled basis for the next run.
    fn _set_compiled_basis(&mut self, basis: Py<CompiledBasis>, py: Python<'_>) -> PyResult<()> {
        let descriptor = basis.bind(py).borrow();
        // SAFETY: `compiled_owner` retains this descriptor while the core
        // callback table is installed. Replacement and GC clear the table
        // before releasing its Python owner.
        self.compiled_basis = Some(unsafe { descriptor.core() });
        self.compiled_owner = Some(basis);
        Ok(())
    }

    /// Install a compiled batch function for the next run.
    #[pyo3(signature = (address, words, n_units, max_branches, owner, batch_size=256))]
    fn _set_batch_kernel(
        &mut self,
        address: usize,
        words: usize,
        n_units: usize,
        max_branches: usize,
        owner: Py<PyAny>,
        batch_size: usize,
    ) -> PyResult<()> {
        // SAFETY: This method is private to the package. Its only supported
        // caller is the LLVM propagator front end. That caller passes the
        // entry point of a batch kernel it compiled, the metadata of that
        // kernel, and the object that owns the machine code. A direct Python
        // call with arbitrary values is not memory safe.
        unsafe {
            self.inner
                .set_batch_kernel(address, words, n_units, max_branches, owner, batch_size)
        }
    }

    /// The current noise model, or None.
    #[getter]
    fn noise(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.inner.noise.as_ref().map(|value| value.clone_ref(py))
    }

    /// Replace the noise model.
    ///
    /// Args:
    ///     noise: The new noise model, or None to disable noise.
    fn set_noise(&mut self, noise: Option<Py<PyAny>>) {
        self.inner.noise = noise;
    }

    /// The current truncators, in application order.
    #[getter]
    fn truncators(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        self.inner
            .truncators
            .iter()
            .map(|t| t.to_object(py))
            .collect()
    }

    /// Replace the truncation pipeline.
    ///
    /// Args:
    ///     truncation: The new truncation policy or list of truncators, or None.
    ///
    /// Raises:
    ///     ValueError: If a truncator does not fit the propagator mode.
    fn set_truncation(&mut self, truncation: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        let truncators = resolve_truncation(truncation)?;
        if self.symbolic {
            reject_numerical_only(&truncators)?;
        } else {
            reject_surrogate_only(&truncators)?;
        }
        self.inner.truncators = truncators;
        Ok(())
    }

    /// Measure general-action evaluation on fixed input keys with this worker pool.
    ///
    /// This diagnostic includes the shared scalar and expansion arena. It excludes
    /// coefficient propagation, key routing, merging, pruning and readout. The
    /// executable owner remains borrowed until all worker calls return.
    #[pyo3(signature = (keys, generator, angle, *, repeats=1, batch_size=256))]
    fn _profile_action(
        &self,
        py: Python<'_>,
        keys: Vec<u64>,
        generator: Vec<u64>,
        angle: f64,
        repeats: usize,
        batch_size: usize,
    ) -> PyResult<(f64, usize, usize)> {
        use propaq_core::algebra::compiled::{
            ActionCall, RuntimeArena, RuntimeScalar, ACTION_ROTATION,
        };
        use rayon::prelude::*;

        let basis = self.compiled_basis.as_ref().ok_or_else(|| {
            PyValueError::new_err("compiled basis descriptor must be installed before profiling")
        })?;
        let width = basis.word_count();
        if !keys.len().is_multiple_of(width)
            || generator.len() != width
            || !angle.is_finite()
            || repeats == 0
            || !(1..=65536).contains(&batch_size)
        {
            return Err(PyValueError::new_err("invalid action profiling inputs"));
        }
        let rows = keys.len() / width;
        let evaluations = rows
            .checked_mul(repeats)
            .ok_or_else(|| PyValueError::new_err("action profiling row count exceeds usize"))?;
        let pool = &self.inner.pool;
        let (seconds, branches) = py
            .detach(|| {
                let start = std::time::Instant::now();
                let mut branches = 0usize;
                for _ in 0..repeats {
                    let count = pool.install(|| {
                        keys.par_chunks(width * batch_size)
                            .map_init(
                                || (RuntimeArena::empty(width, 0), Vec::new()),
                                |(arena, output), chunk| {
                                    basis.invoke_action_into(
                                        arena,
                                        ActionCall {
                                            keys: chunk,
                                            rows: chunk.len() / width,
                                            generator: &generator,
                                            angle: RuntimeScalar::Numeric(Complex64::new(
                                                angle, 0.0,
                                            )),
                                            phase: Complex64::new(1.0, 0.0),
                                            kind: ACTION_ROTATION,
                                            symbolic: false,
                                        },
                                    )?;
                                    arena.drain_emitted_into(output);
                                    Ok(output.len())
                                },
                            )
                            .try_reduce(
                                || 0usize,
                                |a, b| a.checked_add(b).ok_or("profile branch count overflow"),
                            )
                    })?;
                    branches = branches
                        .checked_add(count)
                        .ok_or("profile branch count overflow")?;
                }
                Ok::<_, &'static str>((start.elapsed().as_secs_f64(), branches))
            })
            .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
        Ok((seconds, evaluations, branches))
    }

    /// Capture ordered numeric action branches for fixed input keys.
    ///
    /// Each result contains the source row, destination key and numeric factor.
    /// This untimed diagnostic retains the executable owner for the full call.
    fn _capture_action(
        &self,
        py: Python<'_>,
        keys: Vec<u64>,
        generator: Vec<u64>,
        angle: f64,
    ) -> PyResult<Vec<(usize, Vec<u64>, Complex64)>> {
        use propaq_core::algebra::compiled::{
            ActionCall, RuntimeArena, RuntimeScalar, ACTION_ROTATION,
        };

        let basis = self.compiled_basis.as_ref().ok_or_else(|| {
            PyValueError::new_err("compiled basis descriptor must be installed before capture")
        })?;
        let width = basis.word_count();
        if !keys.len().is_multiple_of(width) || generator.len() != width || !angle.is_finite() {
            return Err(PyValueError::new_err("invalid action capture inputs"));
        }
        py.detach(|| {
            let rows = keys.len() / width;
            let mut arena = RuntimeArena::empty(width, rows);
            basis.invoke_action_into(
                &mut arena,
                ActionCall {
                    keys: &keys,
                    rows,
                    generator: &generator,
                    angle: RuntimeScalar::Numeric(Complex64::new(angle, 0.0)),
                    phase: Complex64::new(1.0, 0.0),
                    kind: ACTION_ROTATION,
                    symbolic: false,
                },
            )?;
            arena
                .take_emitted()
                .into_iter()
                .map(|branch| {
                    let factor = branch
                        .term
                        .factor
                        .numeric_value()
                        .ok_or("action capture requires numeric factors")?;
                    Ok((branch.row, branch.term.key, factor))
                })
                .collect::<Result<Vec<_>, &'static str>>()
        })
        .map_err(pyo3::exceptions::PyRuntimeError::new_err)
    }

    /// Propagate terms backward through a circuit.
    ///
    /// Args:
    ///     terms: The observable.
    ///     circuit: The converted circuit.
    ///     filename: An optional path for the evolved terms.
    ///
    /// Returns:
    ///     The evolved terms.
    fn propagate(
        &mut self,
        py: Python<'_>,
        terms: PyRef<'_, RuntimeTermSum>,
        circuit: &Bound<'_, PyAny>,
        filename: Option<String>,
    ) -> PyResult<Py<RuntimeTermSum>> {
        let result = self.run(py, &terms, circuit, None, false, true)?;
        let (out, _, _) = result;
        if let Some(path) = filename {
            py.detach(|| out.write_file(&path))?;
        }
        Py::new(py, out)
    }

    /// Compute the expectation value of an observable after a circuit.
    ///
    /// Args:
    ///     terms: The observable.
    ///     circuit: The converted circuit.
    ///     initial_state: The packed reference state. None is the zero state.
    ///     filename: An optional path for the evolved terms.
    ///
    /// Returns:
    ///     The expectation value and the run diagnostics.
    ///
    /// Raises:
    ///     ValueError: If the propagator is symbolic.
    fn expectation_value(
        &mut self,
        py: Python<'_>,
        terms: PyRef<'_, RuntimeTermSum>,
        circuit: &Bound<'_, PyAny>,
        initial_state: Option<&Bound<'_, PyAny>>,
        filename: Option<String>,
    ) -> PyResult<crate::results::PropagationResult> {
        self.last_result = None;
        if self.symbolic {
            return Err(PyValueError::new_err(
                "symbolic runtime expectation is not available through this entry point",
            ));
        }
        let n_bits = terms.n_units
            * self
                .compiled_basis
                .as_ref()
                .map_or(terms.bits_per_unit, |basis| basis.state_bits_per_unit());
        let state = match initial_state {
            Some(value) => crate::helpers::pyint_to_bitset(value, n_bits)?,
            None => Bitset::zero(),
        };
        let (out, _, _) = self.run(py, &terms, circuit, Some(&state), true, filename.is_some())?;
        if let Some(path) = filename {
            py.detach(|| out.write_file(&path))?;
        }
        // The run result is stored by run() for the expectation path.
        self.last_result.take().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("expectation result was not produced")
        })
    }
}

#[cfg(feature = "surrogate")]
#[pyo3_stub_gen::derive::gen_stub_pymethods]
#[pymethods]
impl RuntimePropagator {
    /// Build a surrogate model for an observable and a circuit.
    ///
    /// Args:
    ///     terms: The observable.
    ///     n_units: The number of basis units.
    ///     circuit: The converted circuit with symbolic angles.
    ///     initial_state: The packed reference state. None is the zero state.
    ///
    /// Returns:
    ///     The compiled surrogate model.
    ///
    /// Raises:
    ///     ValueError: If the propagator is not symbolic.
    fn build(
        &self,
        py: Python<'_>,
        terms: PyRef<'_, RuntimeTermSum>,
        n_units: usize,
        circuit: &Bound<'_, PyAny>,
        initial_state: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<crate::surrogate::model::ActionModel> {
        if !self.symbolic {
            return Err(PyValueError::new_err(
                "build requires a symbolic propagator",
            ));
        }
        let descriptor = self.compiled_basis.as_ref().ok_or_else(|| {
            PyValueError::new_err("compiled basis descriptor must be installed before a run")
        })?;
        if n_units != terms.n_units
            || descriptor.n_units() != n_units
            || descriptor.bits_per_unit() != terms.bits_per_unit
        {
            return Err(PyValueError::new_err(
                "compiled basis descriptor does not match term width",
            ));
        }
        let state_bits = runtime_width(n_units, descriptor.state_bits_per_unit())?;
        let state = match initial_state {
            Some(value) => crate::helpers::pyint_to_bitset(value, state_bits)?,
            None => Bitset::zero(),
        };
        let layers = parse_symbolic_layers(py, circuit, n_units, terms.bits_per_unit)?;
        let n_params: usize = circuit.getattr("n_params")?.extract()?;
        crate::lowering::validate_parameters(&layers, n_params)?;
        let observable = terms.terms.clone();
        let cfg = resolve_config(&self.inner.truncators);
        let noise_obj = self.inner.noise.as_ref().map(|n| n.bind(py));
        let noise = if self.bounded_weight {
            crate::noise_resolver::resolve_noise(
                noise_obj,
                n_units,
                descriptor.kind(),
                descriptor.bits_per_unit(),
            )?
        } else {
            crate::noise_resolver::resolve_action_noise(
                noise_obj,
                n_units,
                descriptor.kind(),
                descriptor.bits_per_unit(),
            )?
        };
        let progress = Progress::new(
            py,
            self.inner.progress_bar,
            layers.iter().map(Vec::len).sum(),
            self.inner.progress_every,
        )?;
        let basis = descriptor.clone();
        let bits = runtime_width(n_units, terms.bits_per_unit)?;
        let pool = Arc::clone(&self.inner.pool);
        let partitions = pool.current_num_threads().max(1);
        let inputs = propaq_surrogate::build::BuildInputs {
            observable: &observable,
            layers: &layers,
            n_units,
            bits,
            partitions,
            cfg: &cfg,
            initial_state: state.as_words(),
            n_params,
            noise: noise.as_ref(),
            progress: progress
                .as_ref()
                .map(|p| p as &dyn propaq_core::engine::progress::Progress),
        };
        let output =
            py.detach(|| pool.install(|| propaq_surrogate::build::build_runtime(&inputs, basis)));
        if let Some(progress) = progress.as_ref() {
            progress.close();
        }
        let output = output
            .map_err(crate::error::into_py)?
            .ok_or_else(|| PyValueError::new_err("basis size exceeds the backend width"))?;
        crate::surrogate::logging::write_merge_log(
            self.inner.log_filename.as_deref(),
            self.inner.log_every,
            &output.gates,
            &output.merges,
            &output.phases,
        )?;
        Ok(crate::surrogate::model::ActionModel {
            inner: output.model,
        })
    }
}

impl RuntimePropagator {
    fn run(
        &mut self,
        py: Python<'_>,
        terms: &RuntimeTermSum,
        circuit: &Bound<'_, PyAny>,
        state: Option<&Bitset>,
        collect_counts: bool,
        want_terms: bool,
    ) -> PyResult<(
        RuntimeTermSum,
        Vec<propaq_core::engine::run::GateRecord>,
        propaq_core::engine::distributed::PhaseStats,
    )> {
        let descriptor = self.compiled_basis.as_ref().ok_or_else(|| {
            PyValueError::new_err("compiled basis descriptor must be installed before a run")
        })?;
        if descriptor.n_units() != terms.n_units
            || descriptor.bits_per_unit() != terms.bits_per_unit
        {
            return Err(PyValueError::new_err(
                "compiled basis descriptor does not match term width",
            ));
        }
        if self.symbolic {
            return Err(PyValueError::new_err(
                "symbolic runtime propagation is not ready",
            ));
        }
        match terms.dtype.as_str() {
            "float64" => {
                self.run_typed::<f64>(py, terms, circuit, state, collect_counts, want_terms)
            }
            "float32" => {
                self.run_typed::<f32>(py, terms, circuit, state, collect_counts, want_terms)
            }
            "complex128" => {
                self.run_typed::<Complex64>(py, terms, circuit, state, collect_counts, want_terms)
            }
            other => Err(PyValueError::new_err(format!(
                "unsupported term sum dtype {other:?}"
            ))),
        }
    }

    fn run_typed<C>(
        &mut self,
        py: Python<'_>,
        terms: &RuntimeTermSum,
        circuit: &Bound<'_, PyAny>,
        state: Option<&Bitset>,
        collect_counts: bool,
        want_terms: bool,
    ) -> PyResult<(
        RuntimeTermSum,
        Vec<propaq_core::engine::run::GateRecord>,
        propaq_core::engine::distributed::PhaseStats,
    )>
    where
        C: StoreCoeff<GateParam = f64>,
    {
        let descriptor = self.compiled_basis.as_ref().ok_or_else(|| {
            PyValueError::new_err("compiled basis descriptor must be installed before a run")
        })?;
        let basis_kind = descriptor.kind();
        let gates = parse_layers::<C>(py, circuit, terms.n_units, terms.bits_per_unit)?;
        let observable: Vec<_> = terms
            .terms
            .iter()
            .map(|(key, coeff)| (key.clone(), C::from_complex(*coeff)))
            .collect();
        let cfg = resolve_config(&self.inner.truncators);
        let mut cutoff = EmitCutoff::from(&cfg);
        cutoff.runtime_basis = Some(descriptor.clone());
        cutoff.batch_kernel = self.inner.batch_kernel.clone();
        let noise_obj = self.inner.noise.as_ref().map(|n| n.bind(py));
        let noise = if self.bounded_weight {
            crate::noise_resolver::resolve_noise(
                noise_obj,
                terms.n_units,
                basis_kind,
                terms.bits_per_unit,
            )?
        } else {
            crate::noise_resolver::resolve_action_noise(
                noise_obj,
                terms.n_units,
                basis_kind,
                terms.bits_per_unit,
            )?
        };
        let bits = runtime_width(terms.n_units, terms.bits_per_unit)?;
        let runner = hooked_runner_for::<RuntimeBasis, C, crate::logger::GateRecordHook>(bits)
            .ok_or_else(|| PyValueError::new_err("basis size exceeds the backend width"))?;
        let total_gates = gates.iter().map(Vec::len).sum();
        let progress = Progress::new(
            py,
            self.inner.progress_bar,
            total_gates,
            self.inner.progress_every,
        )?;
        let gate_log = crate::logger::GateLogWriter::new(
            self.inner.log_filename.as_deref(),
            self.inner.log_every,
            &cfg,
        )?;
        let gate_hook = crate::logger::GateRecordHook {
            writer: gate_log.as_ref(),
        };
        let inputs = RunInputs {
            observable: &observable,
            layers: &gates,
            n_units: terms.n_units,
            partitions: self.inner.pool.current_num_threads().max(1),
            cutoff: &cutoff,
            noise: noise.as_ref(),
            collect_counts,
            diag_state: state.map(Bitset::as_words),
            want_terms,
            log_gates: self.inner.log_filename.is_some(),
            progress: progress
                .as_ref()
                .map(|p| p as &dyn propaq_core::engine::progress::Progress),
        };
        let pool = Arc::clone(&self.inner.pool);
        let output = py.detach(|| pool.install(|| runner(&inputs, &gate_hook)));
        if let Some(progress) = progress.as_ref() {
            progress.close();
        }
        let output = output.map_err(crate::error::into_py)?;
        if let Some(writer) = gate_log.as_ref() {
            writer.finish(&output.phases)?;
        }
        if collect_counts {
            self.last_result = Some(output.result.into());
        }
        let mut out = RuntimeTermSum::empty(
            terms.n_units,
            terms.bits_per_unit,
            &terms.dtype,
            &terms.file_identity,
            &terms.source_hash,
            &terms.kind,
        )?;
        if let Some(rows) = output.terms {
            // The distributed store returns unique keys in the selected storage
            // dtype. Re-inserting them would scan the growing output per row.
            out.terms = rows
                .into_iter()
                .map(|(key, coeff)| (key, coeff.to_complex()))
                .collect();
        }
        Ok((out, output.gates, output.phases))
    }
}

fn parse_kind(name: &str) -> PyResult<BasisKind> {
    match name {
        "Pauli" => Ok(BasisKind::Pauli),
        "Majorana" => Ok(BasisKind::Majorana),
        "Custom" => Ok(BasisKind::Custom),
        _ => Err(PyValueError::new_err("unknown compiled basis kind")),
    }
}

fn parse_layers<C>(
    py: Python<'_>,
    circuit: &Bound<'_, PyAny>,
    n_units: usize,
    bits_per_unit: usize,
) -> PyResult<Vec<Vec<RunGate<C>>>>
where
    C: StoreCoeff<GateParam = f64>,
{
    let layers: Vec<Vec<Py<PyAny>>> = circuit.getattr("layers")?.extract()?;
    let mut out = Vec::with_capacity(layers.len());
    for layer in layers.iter().rev() {
        let mut gates = Vec::with_capacity(layer.len());
        for object in layer.iter().rev() {
            let gate = object.bind(py);
            let term = gate.getattr("generator")?;
            let term = term.extract::<PyRef<crate::term::RawKey>>()?;
            if term.n_units != n_units {
                return Err(PyValueError::new_err(
                    "generator n_units does not match observable",
                ));
            }
            let generator = normalize_runtime_key(&term.words, n_units, bits_per_unit)?;
            let angle = gate.getattr("angle")?.extract::<f64>()?;
            if !angle.is_finite() {
                return Err(PyValueError::new_err("gate angle must be finite"));
            }
            let phase = crate::lowering::extract_generator_phase(gate)?;
            let qiskit_gate_idx = crate::lowering::extract_gate_index(gate)?;
            gates.push(RunGate {
                generator,
                generator_phase: phase,
                angle,
                qiskit_gate_idx,
            });
        }
        out.push(gates);
    }
    Ok(out)
}

#[cfg(feature = "surrogate")]
fn parse_symbolic_layers(
    py: Python<'_>,
    circuit: &Bound<'_, PyAny>,
    n_units: usize,
    bits_per_unit: usize,
) -> PyResult<Vec<Vec<RunGate<propaq_surrogate::build::Coefficient>>>> {
    use propaq_surrogate::GateParam;

    let layers: Vec<Vec<Py<PyAny>>> = circuit.getattr("layers")?.extract()?;
    let mut out = Vec::with_capacity(layers.len());
    for layer in layers.iter().rev() {
        let mut gates = Vec::with_capacity(layer.len());
        for object in layer.iter().rev() {
            let gate = object.bind(py);
            let raw_term = gate.getattr("generator")?;
            let term = raw_term.extract::<PyRef<crate::term::RawKey>>()?;
            if term.n_units != n_units {
                return Err(PyValueError::new_err(
                    "generator n_units does not match observable",
                ));
            }
            let generator = normalize_runtime_key(&term.words, n_units, bits_per_unit)?;
            let param = gate.getattr("param_index")?.extract::<Option<u32>>()?;
            let angle = match param {
                Some(param) => GateParam::Symbolic { param },
                None => {
                    let angle = gate.getattr("angle")?.extract::<f64>()?;
                    if !angle.is_finite() {
                        return Err(PyValueError::new_err("fixed angles must be finite"));
                    }
                    GateParam::Numeric { angle }
                }
            };
            let qiskit_gate_idx = crate::lowering::extract_gate_index(gate)?;
            gates.push(RunGate {
                generator,
                generator_phase: crate::lowering::extract_generator_phase(gate)?,
                angle,
                qiskit_gate_idx,
            });
        }
        out.push(gates);
    }
    Ok(out)
}
