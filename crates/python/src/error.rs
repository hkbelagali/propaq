use pyo3::prelude::*;

pub fn into_py(error: propaq_core::error::Error) -> PyErr {
    use propaq_core::error::Error;
    match error {
        Error::Value(message) => pyo3::exceptions::PyValueError::new_err(message),
        Error::Runtime(message) => pyo3::exceptions::PyRuntimeError::new_err(message),
        Error::Io(error) => pyo3::exceptions::PyIOError::new_err(error.to_string()),
        Error::External(error) => match error.downcast::<PyErr>() {
            Ok(error) => *error,
            Err(error) => pyo3::exceptions::PyRuntimeError::new_err(error.to_string()),
        },
    }
}
pub fn external(error: PyErr) -> propaq_core::error::Error {
    propaq_core::error::Error::External(Box::new(error))
}
