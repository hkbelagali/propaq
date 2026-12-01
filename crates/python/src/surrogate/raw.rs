//!
//! Surrogate classes for compiled traced bases.
//!
//! A generated basis crate calls `define_raw_surrogate!` and lists
//! `register_surrogate` in the `extra:` list of `define_raw_basis_module!`.
//! The module then holds `SurrogatePropagator` and `SurrogateModel`.
//!

#[doc(hidden)]
pub use super::model::RawSurrogateModel;

/// Defines `SurrogatePropagator` and `register_surrogate` for one traced basis.
///
/// `codec` is the codec type of the basis (`Codec` in the module of
/// `define_raw_basis_module!`). `termsum` is the term sum class of that module.
/// Call it in the same module as `define_raw_basis_module!`.
#[macro_export]
macro_rules! define_raw_surrogate {
    (codec: $B:ty, termsum: $S:ident $(,)?) => {
        $crate::define_surrogate_propagator! { codec: $B, termsum: $S, propagator: SurrogatePropagator, model: $crate::surrogate::raw::RawSurrogateModel }
        pub fn register_surrogate(m: &::pyo3::Bound<'_, ::pyo3::types::PyModule>) -> ::pyo3::PyResult<()> {
            use ::pyo3::types::PyModuleMethods;
            m.add_class::<SurrogatePropagator>()?;
            m.add_class::<$crate::surrogate::raw::RawSurrogateModel>()?;
            Ok(())
        }
    };
}

#[macro_export]
macro_rules! define_surrogate_propagator {
    (codec: $B:ty, termsum: $S:ident, propagator: $P:ident, model: $M:path $(,)?) => {
        /// Back-propagates observables of a traced basis symbolically, producing a compiled
        /// model that can be re-evaluated for any parameter assignment.
        ///
        /// A basis with more than 2 branches per rotation raises ValueError in `build`.
        ///
        /// Arguments:
        ///     truncation: A truncator from this module, a list of them, or None.
        ///     n_threads: Number of worker threads. Defaults to the system thread count.
        ///     logger: Optional Logger for verbose JSON Lines event logging.
        ///     progress_bar: Draw a tqdm bar over the build's gate loop.
        ///     progress_every: Gates between progress bar ticks. Defaults to 1.
        #[::pyo3_stub_gen::derive::gen_stub_pyclass]
        #[::pyo3::pyclass(module = "propaq._rust_core")]
        pub struct $P {
            inner: $crate::surrogate::propagator::SurrogatePropagator<$B>,
        }

        #[::pyo3_stub_gen::derive::gen_stub_pymethods]
        #[::pyo3::pymethods]
        impl $P {
            #[new]
            #[pyo3(signature = (truncation=None, n_threads=None, logger=None, progress_bar=false, progress_every=1))]
            fn new(
                truncation: Option<::pyo3::Bound<'_, ::pyo3::PyAny>>,
                n_threads: Option<usize>,
                logger: Option<::pyo3::Py<::pyo3::PyAny>>,
                progress_bar: bool,
                progress_every: usize,
            ) -> ::pyo3::PyResult<Self> {
                let truncators = $crate::surrogate::propagator::resolve_truncation(truncation.as_ref())?;
                $crate::truncators::reject_numerical_only(&truncators)?;
                Ok($P {
                    inner: $crate::surrogate::propagator::SurrogatePropagator::new(
                        truncators,
                        n_threads,
                        logger,
                        progress_bar,
                        progress_every,
                    )?,
                })
            }

            /// Compile the observable back-propagated through the circuit into a SurrogateModel.
            ///
            /// Arguments:
            ///     observable: The observable to back-propagate (real coefficients).
            ///     circuit: A circuit with `layers` and `n_params`. Each rotation has a
            ///         `generator` term, a `param_index` or an `angle`, and `qiskit_gate_idx`.
            ///     initial_state: Computational basis reference state as a bitstring integer.
            #[pyo3(signature = (observable, circuit, initial_state=None))]
            fn build(
                &mut self,
                py: ::pyo3::Python<'_>,
                observable: &$S,
                circuit: &::pyo3::Bound<'_, ::pyo3::PyAny>,
                initial_state: Option<&::pyo3::Bound<'_, ::pyo3::PyAny>>,
            ) -> ::pyo3::PyResult<$M> {
                $crate::surrogate::build::check_supported::<<$B as $crate::codec::BasisCodec>::Alg>().map_err($crate::error::into_py)?;
                let n_units = observable.core.n_units();
                let initial_state = match initial_state {
                    Some(v) => $crate::helpers::pyint_to_bitset(v, <$B as $crate::codec::BasisCodec>::state_bits(n_units))?,
                    None => ::propaq_core::algebra::bitset::Bitset::zero(),
                };
                let obs: Vec<_> = $crate::terms::materialize::<$B, f64>(
                    &observable.core.as_f64(),
                )
                .into_iter()
                .collect();
                let inner = self
                    .inner
                    .build_model(py, &obs, n_units, circuit, &initial_state)?;
                Ok(<$M>::from(inner))
            }

            /// The active truncation pipeline as a list of truncator objects.
            #[getter]
            fn truncators(&self, py: ::pyo3::Python<'_>) -> ::pyo3::PyResult<Vec<::pyo3::Py<::pyo3::PyAny>>> {
                self.inner.truncators.iter().map(|t| t.to_object(py)).collect()
            }

            /// Replace the truncation pipeline.
            #[pyo3(signature = (truncation=None))]
            fn set_truncation(
                &mut self,
                truncation: Option<::pyo3::Bound<'_, ::pyo3::PyAny>>,
            ) -> ::pyo3::PyResult<()> {
                let truncators = $crate::surrogate::propagator::resolve_truncation(truncation.as_ref())?;
                $crate::truncators::reject_numerical_only(&truncators)?;
                self.inner.truncators = truncators;
                Ok(())
            }
        }

    };
}
