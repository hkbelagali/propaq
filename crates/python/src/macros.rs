/// Defines the Python term-sum class of one basis. The caller needs `pyo3` and
/// `pyo3-stub-gen` as dependencies.
///
/// ```ignore
/// propaq_python::define_basis_module! {
///     codec: MyCodec,           // implements BasisCodec
///     term: MyTerm,             // the Python term class (== MyCodec::Term)
///     coeff: f64,               // Python coefficient type: f64, or `Cx` for complex sums
///     termsum: MyTermSum,
///     streamer: MyTermStreamer,
///     streamer_repr: "MyTermStreamer",
///     termsum_docs: { /// Class doc lines. },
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
            pub core: $crate::terms::GenericTermSum<$B>,
        }

        impl $S {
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
            /// Initialize a term sum.
            ///
            /// Arguments:
            ///     terms: Optional initial mapping of term to real coefficient.
            ///     dtype: Coefficient precision, "float64" (default) or "float32".
            #[new]
            #[pyo3(signature = (terms=None, dtype=None))]
            fn new(
                terms: Option<&::pyo3::Bound<'_, ::pyo3::types::PyDict>>,
                dtype: Option<&str>,
            ) -> ::pyo3::PyResult<Self> {
                Ok($S { core: $crate::terms::GenericTermSum::from_dict::<$K>(terms, dtype)? })
            }

            /// Coefficient precision: "float64" or "float32".
            #[getter]
            fn dtype(&self) -> &str {
                self.core.dtype()
            }

            #[getter(n_units)]
            fn n_units_py(&self) -> usize {
                self.core.n_units()
            }

            #[doc = $adddoc]
            pub fn add(&mut self, term: $T, coeff: $K) -> ::pyo3::PyResult<()> {
                self.core.add(term, coeff)
            }

            /// Multiply every coefficient by *factor* in-place.
            fn scale(&mut self, factor: f64) {
                self.core.scale(factor)
            }

            /// Add all terms from *other* into this sum. Both sums must share the same dtype.
            pub fn merge(&mut self, other: &$S) -> ::pyo3::PyResult<()> {
                self.core.merge(&other.core, stringify!($S))
            }

            /// Stream terms from a file and merge them into this sum one at a time,
            #[doc = concat!("accumulating coefficients for ", $fitem, " already present. The file is")]
            /// always f64; values are cast down if this sum is float32.
            ///
            /// Arguments:
            #[doc = concat!("    streamer: A ", $stname, " opened with ", $stname, ".from_file().")]
            fn merge_from_file(
                &mut self,
                #[gen_stub(override_type(type_repr = $sr))] streamer: &mut $St,
            ) -> ::pyo3::PyResult<()> {
                self.core.merge_stream(streamer.inner.by_ref())
            }

            /// Deduplicate and remove terms according to *policy*.
            pub fn truncate(&mut self, policy: &::pyo3::Bound<'_, ::pyo3::PyAny>) -> ::pyo3::PyResult<()> {
                self.core.truncate(policy)
            }

            /// Apply noise damping to every coefficient.
            pub fn apply_damping(
                &mut self,
                noise: &::pyo3::Bound<'_, ::pyo3::PyAny>,
                active_modes: u32,
            ) -> ::pyo3::PyResult<()> {
                self.core.apply_damping(noise, active_modes)
            }

            /// Bytes of resident sparse key storage held by this term sum.
            ///
            /// Keys only: coefficients and merge metadata are excluded.
            #[getter]
            fn sparse_key_bytes(&self) -> usize {
                self.core.sparse_key_bytes()
            }

            /// Return the sum of |coefficient|^2 over all terms.
            pub fn norm_squared(&self) -> f64 {
                self.core.norm_squared()
            }

            #[doc = concat!("Return all (", $item, ", coefficient) pairs.")]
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

            /// Return a shallow copy of this term sum.
            fn copy(&self) -> $S {
                $S { core: self.core.copy() }
            }

            #[doc = concat!("Load a ", $sumname, " from a gzip-compressed binary file saved by `propagate` or")]
            /// `expectation_value`. A real file loads as float64. A complex file needs a complex module.
            ///
            /// Arguments:
            ///     path: Path to the file written by the `filename` parameter.
            #[staticmethod]
            fn from_file(path: &str) -> ::pyo3::PyResult<$S> {
                Ok($S { core: $crate::terms::GenericTermSum::from_file(path, <$K as $crate::codec::PyCoeff>::COMPLEX)? })
            }

            /// Save this term sum to a gzip-compressed binary file. Real coefficients
            /// are written as f64 and complex ones as complex128 (term file format v2).
            ///
            /// Arguments:
            ///     path: Destination file path.
            fn save(&self, path: &str) -> ::pyo3::PyResult<()> {
                self.core.save(path)
            }
        }
    };
}

/// Defines the term streamer class of one basis.
#[macro_export]
macro_rules! define_basis_streamer {
    ($B:ty, $T:ty, $St:ident) => {
        /// Lazy loading of terms from a term file.
        #[::pyo3_stub_gen::derive::gen_stub_pyclass]
        #[::pyo3::pyclass(module = "propaq._rust_core")]
        pub struct $St {
            pub inner: $crate::streamer::TermStreamer<$B>,
        }

        #[::pyo3_stub_gen::derive::gen_stub_pymethods]
        #[::pyo3::pymethods]
        impl $St {
            /// Open a gzip-compressed binary file for lazy streaming.
            ///
            /// Arguments:
            ///     path: Path to a file written by `TermSum.save()`.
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
