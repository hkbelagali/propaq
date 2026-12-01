use super::propagator::SurrogatePropagator;
use crate::codec::BasisCodec;
use propaq_core::algebra::basis::Basis;
use propaq_core::algebra::bitset::Bitset;
use propaq_core::algebra::traits::AbstractTerm;
use propaq_surrogate::general::Coefficient;
use pyo3::prelude::*;

pub fn build_model<B: BasisCodec>(
    builder: &SurrogatePropagator<B>,
    py: Python<'_>,
    observable: Vec<(Vec<u64>, num_complex::Complex64)>,
    n: usize,
    circuit: &Bound<'_, PyAny>,
    state: &Bitset,
    noise: Option<&Bound<'_, PyAny>>,
) -> PyResult<ActionModel>
where
    B::Term: AbstractTerm,
{
    let cfg = crate::truncators::resolve_config(&builder.truncators);
    let n_params: usize = circuit.getattr("n_params")?.extract()?;
    let layers = crate::lowering::extract_layers::<B, Coefficient>(py, circuit)?;
    crate::lowering::validate_parameters(&layers, n_params)?;
    let units = B::engine_units(n)
        .filter(|u| *u <= B::MAX_UNITS)
        .ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("basis size exceeds the backend width")
        })?;
    let count = layers.iter().map(Vec::len).sum();
    let progress =
        crate::progress::Progress::new(py, builder.progress_bar, count, builder.progress_every)?;
    let noise =
        crate::noise_resolver::resolve_action_noise(noise, units, <B::Alg as Basis<1>>::KIND)?;
    let output = py.detach(|| {
        builder.pool.install(|| {
            propaq_surrogate::general::build::<B::Alg>(
                &observable,
                &layers,
                units,
                units * B::BITS_PER_UNIT,
                builder.pool.current_num_threads(),
                &cfg,
                state.as_words(),
                n_params,
                noise.as_ref(),
                progress
                    .as_ref()
                    .map(|p| p as &dyn propaq_core::engine::progress::Progress),
            )
        })
    });
    if let Some(progress) = progress.as_ref() {
        progress.close();
    }
    let propaq_surrogate::build::BuildOutput {
        model: inner,
        gates,
        merges,
        phases,
    } = output.map_err(crate::error::into_py)?.ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err("basis size exceeds the backend width")
    })?;
    super::propagator::write_merge_log(
        builder.log_filename.as_deref(),
        builder.log_every,
        &gates,
        &merges,
        &phases,
    )?;
    Ok(ActionModel { inner })
}

#[pyo3_stub_gen::derive::gen_stub_pyclass]
#[pyclass(name = "SurrogateModel", module = "propaq._rust_core")]
pub struct ActionModel {
    inner: propaq_surrogate::general::ActionModel,
}
#[pyo3_stub_gen::derive::gen_stub_pymethods]
#[pymethods]
impl ActionModel {
    fn evaluate(&self, py: Python<'_>, params: Vec<f64>) -> PyResult<f64> {
        py.detach(|| self.inner.evaluate(params))
            .map_err(crate::error::into_py)
    }
    fn evaluate_complex(
        &self,
        py: Python<'_>,
        params: Vec<f64>,
    ) -> PyResult<num_complex::Complex64> {
        py.detach(|| self.inner.evaluate_complex(params))
            .map_err(crate::error::into_py)
    }
    fn evaluate_batch(&self, py: Python<'_>, param_sets: Vec<Vec<f64>>) -> PyResult<Vec<f64>> {
        py.detach(|| self.inner.evaluate_batch(param_sets))
            .map_err(crate::error::into_py)
    }
    fn evaluate_complex_batch(
        &self,
        py: Python<'_>,
        param_sets: Vec<Vec<f64>>,
    ) -> PyResult<Vec<num_complex::Complex64>> {
        py.detach(|| self.inner.evaluate_complex_batch(param_sets))
            .map_err(crate::error::into_py)
    }
    #[getter]
    fn n_params(&self) -> usize {
        self.inner.n_params()
    }
    #[getter]
    fn n_terms(&self) -> usize {
        self.inner.n_terms()
    }
    #[getter]
    fn n_nodes(&self) -> usize {
        self.inner.n_nodes()
    }
    #[getter]
    fn n_monomials(&self) -> u128 {
        self.inner.n_monomials()
    }
    fn save(&self, path: &str) -> PyResult<()> {
        self.inner.save(path).map_err(crate::error::into_py)
    }
    #[staticmethod]
    fn load(path: &str) -> PyResult<Self> {
        propaq_surrogate::general::ActionModel::load(path)
            .map(|inner| Self { inner })
            .map_err(crate::error::into_py)
    }
}
#[macro_export]
macro_rules! define_raw_action_surrogate {
    (codec: $B:ty $(,)?) => {
        #[::pyo3_stub_gen::derive::gen_stub_pyclass]
        #[::pyo3::pyclass(module="propaq._rust_core")]
        pub struct SurrogatePropagator { inner:$crate::surrogate::propagator::SurrogatePropagator<$B>, noise:Option<::pyo3::Py<::pyo3::PyAny>> }
        #[::pyo3_stub_gen::derive::gen_stub_pymethods]
        #[::pyo3::pymethods]
        impl SurrogatePropagator {
            #[new]
            #[pyo3(signature=(truncation=None,n_threads=None,logger=None,progress_bar=false,progress_every=1,noise=None))]
            fn new(truncation:Option<::pyo3::Bound<'_,::pyo3::PyAny>>,n_threads:Option<usize>,logger:Option<::pyo3::Py<::pyo3::PyAny>>,progress_bar:bool,progress_every:usize,noise:Option<::pyo3::Py<::pyo3::PyAny>>)->::pyo3::PyResult<Self> {
                let truncators=$crate::surrogate::propagator::resolve_truncation(truncation.as_ref())?;
                $crate::truncators::reject_numerical_only(&truncators)?;
                Ok(Self{inner:$crate::surrogate::propagator::SurrogatePropagator::new(truncators,n_threads,logger,progress_bar,progress_every)?, noise})
            }
            #[pyo3(signature=(observable,n_units,circuit,initial_state=None))]
            fn build(&self,py: ::pyo3::Python<'_>,observable:Vec<(Vec<u64>,::num_complex::Complex64)>,n_units:usize,circuit:&::pyo3::Bound<'_,::pyo3::PyAny>,initial_state:Option<&::pyo3::Bound<'_,::pyo3::PyAny>>)->::pyo3::PyResult<$crate::surrogate::general::ActionModel> {
                let state=match initial_state {Some(value)=>$crate::helpers::pyint_to_bitset(value,<$B as $crate::codec::BasisCodec>::state_bits(n_units))?,None=>::propaq_core::algebra::bitset::Bitset::zero()};
                $crate::surrogate::general::build_model::<$B>(&self.inner,py,observable,n_units,circuit,&state,self.noise.as_ref().map(|n|n.bind(py)))
            }
        }
        pub fn register_surrogate(module:&::pyo3::Bound<'_,::pyo3::types::PyModule>)->::pyo3::PyResult<()> {
            use ::pyo3::types::PyModuleMethods;
            module.add_class::<SurrogatePropagator>()?;module.add_class::<$crate::surrogate::general::ActionModel>()?;module.add("general_surrogate",true)?;Ok(())
        }
    };
}
