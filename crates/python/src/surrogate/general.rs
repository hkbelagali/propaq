use pyo3::prelude::*;

/// Python owner of a compiled general-action expectation tape.
#[pyo3_stub_gen::derive::gen_stub_pyclass]
#[pyclass(name = "SurrogateModel", module = "propaq._rust_core")]
pub struct ActionModel {
    pub(crate) inner: propaq_surrogate::general::ActionModel,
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
    fn __repr__(&self) -> String {
        format!(
            "SurrogateModel(n_params={}, n_terms={}, n_nodes={})",
            self.inner.n_params(),
            self.inner.n_terms(),
            self.inner.n_nodes()
        )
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
