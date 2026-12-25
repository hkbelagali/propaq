use pyo3::prelude::*;

/// A compiled surrogate model of an expectation value.
///
/// A surrogate propagator builds the model. The model evaluates many sets of angles
/// without a new propagation.
#[pyo3_stub_gen::derive::gen_stub_pyclass]
#[pyclass(name = "SurrogateModel", module = "propaq._rust_core")]
pub struct ActionModel {
    pub(crate) inner: propaq_surrogate::model::ActionModel,
}
#[pyo3_stub_gen::derive::gen_stub_pymethods]
#[pymethods]
impl ActionModel {
    /// Evaluate the expectation value for one set of angles.
    ///
    /// Args:
    ///     params: One finite angle for each parameter slot.
    ///
    /// Returns:
    ///     The real expectation value.
    ///
    /// Raises:
    ///     ValueError: If the values are not finite, do not cover every slot, or give
    ///         a complex result.
    fn evaluate(&self, py: Python<'_>, params: Vec<f64>) -> PyResult<f64> {
        py.detach(|| self.inner.evaluate(params))
            .map_err(crate::error::into_py)
    }
    /// Evaluate a complex expectation value for one set of angles.
    ///
    /// Args:
    ///     params: One finite angle for each parameter slot.
    ///
    /// Returns:
    ///     The complex expectation value.
    ///
    /// Raises:
    ///     ValueError: If the values are not finite or do not cover every slot.
    fn evaluate_complex(
        &self,
        py: Python<'_>,
        params: Vec<f64>,
    ) -> PyResult<num_complex::Complex64> {
        py.detach(|| self.inner.evaluate_complex(params))
            .map_err(crate::error::into_py)
    }
    /// Evaluate the expectation value for many sets of angles in parallel.
    ///
    /// Args:
    ///     param_sets: The sets of angles. Each set has one value for each slot.
    ///
    /// Returns:
    ///     One real expectation value for each set, in the same order.
    ///
    /// Raises:
    ///     ValueError: If the values are not finite, do not cover every slot, or give
    ///         a complex result.
    fn evaluate_batch(&self, py: Python<'_>, param_sets: Vec<Vec<f64>>) -> PyResult<Vec<f64>> {
        py.detach(|| self.inner.evaluate_batch(param_sets))
            .map_err(crate::error::into_py)
    }
    /// Evaluate a complex expectation value for many sets of angles in parallel.
    ///
    /// Args:
    ///     param_sets: The sets of angles. Each set has one value for each slot.
    ///
    /// Returns:
    ///     One complex expectation value for each set, in the same order.
    ///
    /// Raises:
    ///     ValueError: If the values are not finite or do not cover every slot.
    fn evaluate_complex_batch(
        &self,
        py: Python<'_>,
        param_sets: Vec<Vec<f64>>,
    ) -> PyResult<Vec<num_complex::Complex64>> {
        py.detach(|| self.inner.evaluate_complex_batch(param_sets))
            .map_err(crate::error::into_py)
    }
    /// The number of parameter slots.
    #[getter]
    fn n_params(&self) -> usize {
        self.inner.n_params()
    }
    /// The number of terms that contribute to the expectation value.
    #[getter]
    fn n_terms(&self) -> usize {
        self.inner.n_terms()
    }
    /// The number of scalar instructions in the model.
    #[getter]
    fn n_nodes(&self) -> usize {
        self.inner.n_nodes()
    }
    /// An upper bound for the number of scalar monomials in the model.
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
    /// Save the model to a gzip-compressed file.
    ///
    /// Args:
    ///     path: The path of the output file.
    ///
    /// Raises:
    ///     OSError: If the file cannot be written.
    fn save(&self, path: &str) -> PyResult<()> {
        self.inner.save(path).map_err(crate::error::into_py)
    }
    /// Load a model from a file of `save`.
    ///
    /// Args:
    ///     path: The path of the input file.
    ///
    /// Returns:
    ///     The loaded model.
    ///
    /// Raises:
    ///     OSError: If the file cannot be read.
    ///     ValueError: If the file content is not valid.
    #[staticmethod]
    fn load(path: &str) -> PyResult<Self> {
        propaq_surrogate::model::ActionModel::load(path)
            .map(|inner| Self { inner })
            .map_err(crate::error::into_py)
    }
}
