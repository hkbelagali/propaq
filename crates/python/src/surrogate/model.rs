use propaq_surrogate::model::SurrogateModel;
use pyo3::prelude::*;

macro_rules! model {
    ($name:ident, $pyname:literal) => {
        #[pyo3_stub_gen::derive::gen_stub_pyclass]
        #[pyclass(name = $pyname, module = "propaq._rust_core")]
        pub struct $name {
            pub inner: SurrogateModel,
        }
        impl From<SurrogateModel> for $name {
            fn from(inner: SurrogateModel) -> Self {
                Self { inner }
            }
        }
        #[pyo3_stub_gen::derive::gen_stub_pymethods]
        #[pymethods]
        impl $name {
            fn evaluate(&self, py: Python<'_>, params: Vec<f64>) -> PyResult<f64> {
                if params.len() < self.inner.n_params {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "params has {} elements but model requires {}",
                        params.len(),
                        self.inner.n_params
                    )));
                }
                Ok(py.detach(|| self.inner.evaluate(&params)))
            }

            fn evaluate_batch(
                &self,
                py: Python<'_>,
                param_sets: Vec<Vec<f64>>,
            ) -> PyResult<Vec<f64>> {
                for (i, params) in param_sets.iter().enumerate() {
                    if params.len() < self.inner.n_params {
                        return Err(pyo3::exceptions::PyValueError::new_err(format!(
                            "param_sets[{i}] has {} elements but model requires {}",
                            params.len(),
                            self.inner.n_params
                        )));
                    }
                }
                Ok(py.detach(|| self.inner.evaluate_batch(&param_sets)))
            }

            /// Save to a gzip-compressed binary file.
            fn save(&self, path: &str) -> PyResult<()> {
                self.inner
                    .save(path)
                    .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))
            }

            /// Load a model from a file produced by `save`.
            #[staticmethod]
            fn load(path: &str) -> PyResult<Self> {
                let inner = SurrogateModel::load(path)
                    .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
                Ok($name { inner })
            }

            /// Number of parameter indices used by this model.
            #[getter]
            fn n_params(&self) -> usize {
                self.inner.n_params
            }

            /// Number of compiled terms.
            #[getter]
            fn n_terms(&self) -> usize {
                self.inner.n_terms()
            }

            #[getter]
            fn n_monomials(&self) -> u128 {
                self.inner.n_monomials()
            }

            fn __repr__(&self) -> String {
                format!(
                    concat!($pyname, "(n_terms={}, n_params={})"),
                    self.inner.n_terms(),
                    self.inner.n_params
                )
            }
        }
    };
}
#[cfg(feature = "builtin")]
model!(PauliSurrogateModel, "PauliSurrogateModel");
#[cfg(feature = "builtin")]
model!(MajoranaSurrogateModel, "MajoranaSurrogateModel");
model!(RawSurrogateModel, "SurrogateModel");
