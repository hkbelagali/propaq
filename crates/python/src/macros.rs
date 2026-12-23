/// Define the Python term-sum class for one basis. Add `pyo3` and
/// `pyo3-stub-gen` as dependencies.
///
/// Replace the placeholder types and docs with project values.
///
/// ```text
/// propaq_python::define_basis_classes! {
///     codec: MyCodec,
///     term: MyTerm,
///     coeff: f64,
///     termsum: MyTermSum,
///     streamer: MyTermStreamer,
///     streamer_repr: "MyTermStreamer",
///     add_doc: "Add a term with a coefficient to the sum.",
///     item_doc: "Return a list of term and coefficient pairs.",
///     sum_doc: "Load a term sum from a gzip-compressed binary file.",
///     file_item_doc: "Add all terms of a term file to this sum, one term at a time.",
///     streamer_doc: "The term streamer supplies the terms of an open file.",
///     termsum_docs: { #[doc = "A term sum."] },
/// }
/// ```
#[macro_export]
macro_rules! define_basis_classes {
    (
        codec: $B:ty,
        term: $T:ty,
        coeff: $K:ty,
        termsum: $S:ident,
        streamer: $St:ident,
        streamer_repr: $sr:literal,
        add_doc: $adddoc:literal,
        item_doc: $item:literal,
        sum_doc: $sumname:literal,
        file_item_doc: $fitem:literal,
        streamer_doc: $stname:literal,
        termsum_docs: { $(#[$sdoc:meta])* } $(,)?
    ) => {
        $(#[$sdoc])*
        #[::pyo3_stub_gen::derive::gen_stub_pyclass]
        #[::pyo3::pyclass(subclass, module = "propaq._rust_core")]
        pub struct $S {
            /// Owned typed storage and its decoded-term index.
            pub core: $crate::terms::GenericTermSum<$B>,
        }

        impl $S {
            /// Wrap owned f64 storage and build its decoded-term index.
            pub fn from_store(inner: ::propaq_core::storage::terms::TermSum<f64>) -> Self {
                $S { core: $crate::terms::GenericTermSum::from_store(inner) }
            }

            /// Same as `from_store`, for an f32-backed `TermSum`.
            pub fn from_store_f32(inner: ::propaq_core::storage::terms::TermSum<f32>) -> Self {
                $S { core: $crate::terms::GenericTermSum::from_store_f32(inner) }
            }

            /// Number of units (precision-independent).
            pub fn n_units(&self) -> usize {
                self.core.n_units()
            }

            /// Coefficients widened to f64, regardless of storage precision.
            pub fn as_f64(&self) -> ::propaq_core::storage::terms::TermSum<f64> {
                self.core.as_f64()
            }
        }

        #[::pyo3_stub_gen::derive::gen_stub_pymethods]
        #[::pyo3::pymethods]
        impl $S {
            /// Create a term sum.
            ///
            /// All terms must have the same system size.
            ///
            /// Args:
            ///     terms: An optional mapping from terms to coefficients.
            ///     dtype: The coefficient precision, which is `"float64"` or `"float32"`. The
            ///         default is `"float64"`.
            ///
            /// Raises:
            ///     ValueError: If the terms differ in system size or `dtype` is unknown.
            #[new]
            #[pyo3(signature = (terms=None, dtype=None))]
            fn new(
                terms: Option<&::pyo3::Bound<'_, ::pyo3::types::PyDict>>,
                dtype: Option<&str>,
            ) -> ::pyo3::PyResult<Self> {
                Ok($S { core: $crate::terms::GenericTermSum::from_dict::<$K>(terms, dtype)? })
            }

            /// The coefficient precision, which is `float64` or `float32`.
            #[getter]
            fn dtype(&self) -> &str {
                self.core.dtype()
            }

            /// The number of units of each term.
            #[getter(n_units)]
            fn n_units_py(&self) -> usize {
                self.core.n_units()
            }

            #[doc = $adddoc]
            ///
            /// If the term exists, the method adds to its coefficient.
            ///
            /// Args:
            ///     term: The term to add. It must have the system size of the sum.
            ///     coeff: The coefficient of the term.
            ///
            /// Raises:
            ///     ValueError: If the system sizes differ.
            pub fn add(&mut self, term: $T, coeff: $K) -> ::pyo3::PyResult<()> {
                self.core.add(term, coeff)
            }

            /// Multiply every coefficient by a factor in place.
            ///
            /// Args:
            ///     factor: The factor.
            fn scale(&mut self, factor: f64) {
                self.core.scale(factor)
            }

            /// Add all terms of another sum to this sum in place.
            ///
            /// Args:
            ///     other: The sum to add. It must have the same `dtype` and system size.
            ///
            /// Raises:
            ///     ValueError: If the precisions or system sizes differ.
            pub fn merge(&mut self, other: &$S) -> ::pyo3::PyResult<()> {
                self.core.merge(&other.core, stringify!($S))
            }

            #[doc = $fitem]
            ///
            #[doc = $stname]
            /// The method converts each coefficient to the precision of this sum.
            ///
            /// Args:
            ///     streamer: The term streamer that opened the file.
            ///
            /// Raises:
            ///     ValueError: If the system sizes differ or the file is not valid.
            fn merge_from_file(
                &mut self,
                #[gen_stub(override_type(type_repr = $sr))] streamer: &mut $St,
            ) -> ::pyo3::PyResult<()> {
                self.core.merge_stream(streamer.inner.by_ref())
            }

            /// Remove terms in place according to a truncation policy.
            ///
            /// Args:
            ///     policy: A truncator, a list of truncators, or a `TruncationPolicy`.
            pub fn truncate(&mut self, policy: &::pyo3::Bound<'_, ::pyo3::PyAny>) -> ::pyo3::PyResult<()> {
                self.core.truncate(policy)
            }

            /// Apply the factors of a noise model to every coefficient in place.
            ///
            /// Args:
            ///     noise: The noise model.
            ///     active_modes: The value for the `active_modes` argument of the noise model.
            pub fn apply_damping(
                &mut self,
                noise: &::pyo3::Bound<'_, ::pyo3::PyAny>,
                active_modes: u32,
            ) -> ::pyo3::PyResult<()> {
                self.core.apply_damping(noise, active_modes)
            }

            /// The memory of the stored term keys in bytes, without coefficients.
            #[getter]
            fn sparse_key_bytes(&self) -> usize {
                self.core.sparse_key_bytes()
            }

            /// Return the sum of the squared coefficient magnitudes.
            pub fn norm_squared(&self) -> f64 {
                self.core.norm_squared()
            }

            #[doc = $item]
            fn items(&self) -> Vec<($T, $K)> {
                self.core.items::<$K>()
            }

            fn __len__(&self) -> usize {
                self.core.len()
            }

            fn __setitem__(&mut self, term: $T, coeff: $K) -> ::pyo3::PyResult<()> {
                self.core.set_item(term, coeff)
            }

            fn __getitem__(&self, term: $T) -> $K {
                self.core.get_item::<$K>(&term)
            }

            /// Return a copy of this term sum.
            fn copy(&self) -> $S {
                $S { core: self.core.copy() }
            }

            #[doc = $sumname]
            ///
            /// Real coefficients load as `float64`.
            ///
            /// Args:
            ///     path: The path of a file from `save` or from the `filename` argument of a
            ///         propagator.
            ///
            /// Returns:
            ///     The loaded term sum.
            ///
            /// Raises:
            ///     ValueError: If the file is not valid, has another basis, or has complex
            ///         coefficients.
            #[staticmethod]
            fn from_file(py: ::pyo3::Python<'_>, path: &str) -> ::pyo3::PyResult<$S> {
                let core = py.detach(|| {
                    $crate::terms::GenericTermSum::from_file(path, <$K as $crate::codec::PyCoeff>::COMPLEX)
                })?;
                Ok($S { core })
            }

            /// Save this term sum to a gzip-compressed binary file.
            ///
            /// Args:
            ///     path: The path of the output file.
            fn save(&self, py: ::pyo3::Python<'_>, path: &str) -> ::pyo3::PyResult<()> {
                py.detach(|| self.core.save(path))
            }
        }
    };
}

/// Defines the term streamer class of one basis.
#[macro_export]
macro_rules! define_basis_streamer {
    ($B:ty, $T:ty, $St:ident) => {
        /// An iterator that reads the terms of a term file one at a time.
        #[::pyo3_stub_gen::derive::gen_stub_pyclass]
        #[::pyo3::pyclass(module = "propaq._rust_core")]
        pub struct $St {
            /// Owned lazy file reader for this basis.
            pub inner: $crate::streamer::TermStreamer<$B>,
        }

        #[::pyo3_stub_gen::derive::gen_stub_pymethods]
        #[::pyo3::pymethods]
        impl $St {
            /// Open a gzip-compressed term file for lazy iteration.
            ///
            /// Args:
            ///     path: The path of a file from the `save` method of a term sum.
            ///
            /// Returns:
            ///     The iterator over term and coefficient pairs.
            ///
            /// Raises:
            ///     ValueError: If the file is not valid or has another basis.
            #[staticmethod]
            fn from_file(path: &str) -> ::pyo3::PyResult<Self> {
                Ok(Self {
                    inner: $crate::streamer::TermStreamer::open(path)?,
                })
            }

            fn __iter__(slf: ::pyo3::PyRef<Self>) -> ::pyo3::PyRef<Self> {
                slf
            }

            fn __next__(&mut self) -> ::pyo3::PyResult<Option<($T, $crate::term_io::FileCoeff)>> {
                match self.inner.next() {
                    None => Ok(None),
                    Some(Ok(pair)) => Ok(Some(pair)),
                    Some(Err(e)) => Err(e),
                }
            }
        }
    };
}

/// Defines the term sum and term streamer of one basis.
/// A crate that keeps its own streamer type calls `define_basis_classes!`
/// instead and passes that type as `streamer:`.
#[macro_export]
macro_rules! define_basis_module {
    (
        codec: $B:ty,
        term: $T:ty,
        coeff: $K:ty,
        termsum: $S:ident,
        streamer: $St:ident,
        streamer_repr: $sr:literal,
        add_doc: $adddoc:literal,
        item_doc: $item:literal,
        sum_doc: $sumname:literal,
        file_item_doc: $fitem:literal,
        streamer_doc: $stname:literal,
        termsum_docs: { $(#[$sdoc:meta])* } $(,)?
    ) => {
        $crate::define_basis_streamer!($B, $T, $St);
        $crate::define_basis_classes! {
            codec: $B,
            term: $T,
            coeff: $K,
            termsum: $S,
            streamer: $St,
            streamer_repr: $sr,
            add_doc: $adddoc,
            item_doc: $item,
            sum_doc: $sumname,
            file_item_doc: $fitem,
            streamer_doc: $stname,
            termsum_docs: { $(#[$sdoc])* },
        }
    };
}
