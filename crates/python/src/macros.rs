/// Defines the Python classes of one basis: a propagator, a term sum and a
/// term streamer. All logic is in core. The caller needs `pyo3` and
/// `pyo3-stub-gen` as dependencies.
///
/// ```ignore
/// propaq_python::define_basis_module! {
///     codec: MyCodec,           // implements BasisCodec
///     term: MyTerm,             // the Python term class (== MyCodec::Term)
///     coeff: f64,               // Python coefficient type: f64, or `Cx` for complex sums
///     propagator: MyPropagator,
///     termsum: MyTermSum,
///     streamer: MyTermStreamer,
///     streamer_repr: "MyTermStreamer",
///     state_doc: "Reference state as a bitstring integer.",
///     propagator_docs: { /// Class doc lines. },
///     termsum_docs: { /// Class doc lines. },
/// }
/// ```
#[macro_export]
macro_rules! define_basis_classes {
    (
        codec: $B:ty,
        term: $T:ty,
        coeff: $K:ty,
        propagator: $P:ident,
        termsum: $S:ident,
        streamer: $St:ident,
        streamer_repr: $sr:literal,
        state_doc: $state:literal,
        obs_doc: $obs:literal,
        circuit_doc: $circ:literal,
        add_doc: $adddoc:literal,
        item_doc: $item:literal,
        sum_doc: $sumname:literal,
        file_item_doc: $fitem:literal,
        streamer_doc: $stname:literal,
        propagator_docs: { $(#[$pdoc:meta])* },
        termsum_docs: { $(#[$sdoc:meta])* } $(,)?
    ) => {
        $(#[$pdoc])*
        #[::pyo3_stub_gen::derive::gen_stub_pyclass]
        #[::pyo3::pyclass(module = "propaq._rust_core")]
        pub struct $P {
            inner: $crate::run_config::RunConfig,
        }

        #[::pyo3_stub_gen::derive::gen_stub_pymethods]
        #[::pyo3::pymethods]
        impl $P {
            /// Initialize the propagator. See the class docstring for arguments.
            #[new]
            #[pyo3(signature = (noise=None, truncation=None, n_threads=None, logger=None, pin_threads=true, progress_bar=false, progress_every=1))]
            fn new(
                noise: Option<::pyo3::Py<::pyo3::PyAny>>,
                truncation: Option<::pyo3::Bound<'_, ::pyo3::PyAny>>,
                n_threads: Option<usize>,
                logger: Option<::pyo3::Py<::pyo3::PyAny>>,
                pin_threads: bool,
                progress_bar: bool,
                progress_every: usize,
            ) -> ::pyo3::PyResult<Self> {
                let truncators = $crate::truncators::resolve_truncation(truncation.as_ref())?;
                $crate::truncators::reject_surrogate_only(&truncators)?;
                Ok($P {
                    inner: $crate::run_config::RunConfig::new(
                        noise,
                        truncators,
                        n_threads,
                        logger,
                        pin_threads,
                        progress_bar,
                        progress_every,
                    )?,
                })
            }

            /// Back-propagate *circuit* through *observable*, returning the evolved term sum.
            ///
            /// Arguments:
            #[doc = concat!("    observable: The ", $obs, " to back-propagate.")]
            #[doc = concat!("    circuit: A ", $circ, " whose rotations are applied in reverse.")]
            ///     filename: If given, save the final terms to a gzip-compressed binary file at this path.
            #[pyo3(signature = (observable, circuit, filename=None))]
            fn propagate(
                &mut self,
                py: ::pyo3::Python<'_>,
                observable: &$S,
                circuit: &::pyo3::Bound<'_, ::pyo3::PyAny>,
                filename: Option<String>,
            ) -> ::pyo3::PyResult<$S> {
                $crate::propagation::propagate::<$B>(
                    &self.inner,
                    py,
                    &observable.core,
                    circuit,
                    filename,
                )
                .map(|core| $S { core })
            }

            /// Compute the expectation value of *observable* in the state prepared by *circuit*.
            ///
            /// Arguments:
            #[doc = concat!("    observable: The ", $obs, ".")]
            #[doc = concat!("    circuit: A ", $circ, " applied to the reference state.")]
            #[doc = $state]
            ///     filename: If given, save the final terms to a gzip-compressed binary file at this path.
            #[pyo3(signature = (observable, circuit, initial_state=None, filename=None))]
            fn expectation_value(
                &mut self,
                py: ::pyo3::Python<'_>,
                observable: &$S,
                circuit: &::pyo3::Bound<'_, ::pyo3::PyAny>,
                initial_state: Option<&::pyo3::Bound<'_, ::pyo3::PyAny>>,
                filename: Option<String>,
            ) -> ::pyo3::PyResult<$crate::results::PropagationResult> {
                let initial_state = match initial_state {
                    Some(v) => $crate::helpers::pyint_to_bitset(v, <$B as $crate::codec::BasisCodec>::state_bits(observable.core.n_units()))?,
                    None => ::propaq_core::algebra::bitset::Bitset::zero(),
                };
                $crate::propagation::expectation_value::<$B>(
                    &self.inner,
                    py,
                    &observable.core,
                    circuit,
                    initial_state,
                    filename,
                )
            }

            /// The noise model used during propagation, if any.
            #[getter]
            fn noise(&self, py: ::pyo3::Python<'_>) -> Option<::pyo3::Py<::pyo3::PyAny>> {
                self.inner.noise.as_ref().map(|n| n.clone_ref(py))
            }

            /// Set the noise model for this propagator.
            #[pyo3(signature = (noise=None))]
            fn set_noise(&mut self, noise: Option<::pyo3::Py<::pyo3::PyAny>>) {
                self.inner.noise = noise;
            }

            /// The active truncation pipeline as a list of truncator objects.
            #[getter]
            fn truncators(&self, py: ::pyo3::Python<'_>) -> ::pyo3::PyResult<Vec<::pyo3::Py<::pyo3::PyAny>>> {
                self.inner.truncators.iter().map(|t| t.to_object(py)).collect()
            }

            /// Replace the truncation pipeline (accepts the same forms as the
            /// constructor's `truncation`).
            #[pyo3(signature = (truncation=None))]
            fn set_truncation(
                &mut self,
                truncation: Option<::pyo3::Bound<'_, ::pyo3::PyAny>>,
            ) -> ::pyo3::PyResult<()> {
                let truncators = $crate::truncators::resolve_truncation(truncation.as_ref())?;
                $crate::truncators::reject_surrogate_only(&truncators)?;
                self.inner.truncators = truncators;
                Ok(())
            }
        }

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

/// Defines the propagator, term sum and term streamer of one basis.
/// A crate that keeps its own streamer type calls `define_basis_classes!`
/// instead and passes that type as `streamer:`.
#[macro_export]
macro_rules! define_basis_module {
    (
        codec: $B:ty,
        term: $T:ty,
        coeff: $K:ty,
        propagator: $P:ident,
        termsum: $S:ident,
        streamer: $St:ident,
        streamer_repr: $sr:literal,
        state_doc: $state:literal,
        obs_doc: $obs:literal,
        circuit_doc: $circ:literal,
        add_doc: $adddoc:literal,
        item_doc: $item:literal,
        sum_doc: $sumname:literal,
        file_item_doc: $fitem:literal,
        streamer_doc: $stname:literal,
        propagator_docs: { $(#[$pdoc:meta])* },
        termsum_docs: { $(#[$sdoc:meta])* } $(,)?
    ) => {
        $crate::define_basis_streamer!($B, $T, $St);
        $crate::define_basis_classes! {
            codec: $B,
            term: $T,
            coeff: $K,
            propagator: $P,
            termsum: $S,
            streamer: $St,
            streamer_repr: $sr,
            state_doc: $state,
            obs_doc: $obs,
            circuit_doc: $circ,
            add_doc: $adddoc,
            item_doc: $item,
            sum_doc: $sumname,
            file_item_doc: $fitem,
            streamer_doc: $stname,
            propagator_docs: { $(#[$pdoc])* },
            termsum_docs: { $(#[$sdoc])* },
        }
    };
}
