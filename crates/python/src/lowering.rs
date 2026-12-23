//! Validation of Python rotation metadata and symbolic parameter slots.

#[cfg(feature = "surrogate")]
use propaq_core::engine::gate::RunGate;
use pyo3::prelude::*;

/// Read optional source-gate metadata without hiding a failing property.
pub(crate) fn extract_gate_index(rotation: &Bound<'_, PyAny>) -> PyResult<Option<usize>> {
    match rotation.getattr("qiskit_gate_idx") {
        Ok(value) => value.extract(),
        Err(error) if error.is_instance_of::<pyo3::exceptions::PyAttributeError>(rotation.py()) => {
            Ok(None)
        }
        Err(error) => Err(error),
    }
}

/// Read the optional finite generator phase. Missing phases default to one.
///
/// # Errors
///
/// Returns a Python exception for a failing attribute or invalid phase.
pub fn extract_generator_phase(rotation: &Bound<'_, PyAny>) -> PyResult<num_complex::Complex64> {
    let phase = if rotation.hasattr("generator_phase")? {
        rotation
            .getattr("generator_phase")?
            .extract::<num_complex::Complex64>()?
    } else {
        num_complex::Complex64::new(1.0, 0.0)
    };
    if !phase.re.is_finite() || !phase.im.is_finite() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "generator_phase must be finite",
        ));
    }
    Ok(phase)
}

/// Check that every symbolic gate refers to a declared parameter slot.
///
/// # Errors
///
/// Returns `ValueError` if a parameter index is outside `n_params`.
#[cfg(feature = "surrogate")]
pub fn validate_parameters<
    C: propaq_core::algebra::coeff::CoeffRepr<GateParam = propaq_surrogate::GateParam>,
>(
    layers: &[Vec<RunGate<C>>],
    n_params: usize,
) -> PyResult<()> {
    for gate in layers.iter().flatten() {
        match gate.angle {
            propaq_surrogate::GateParam::Symbolic { param } if param as usize >= n_params => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "parameter index exceeds circuit.n_params",
                ));
            }
            propaq_surrogate::GateParam::Numeric { angle } if !angle.is_finite() => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "fixed angles must be finite",
                ));
            }
            _ => {}
        }
    }
    Ok(())
}

#[cfg(test)]
mod gate_index_tests {
    use super::extract_gate_index;
    use pyo3::prelude::*;

    #[test]
    fn optional_metadata_does_not_hide_invalid_values_or_property_errors() {
        Python::initialize();
        Python::attach(|py| {
            let module = PyModule::from_code(
                py,
                c"class Missing: pass\nclass Invalid: qiskit_gate_idx = 'invalid'\nclass Failing:\n    @property\n    def qiskit_gate_idx(self): raise RuntimeError('metadata failed')\n",
                c"gate_index_test.py",
                c"gate_index_test",
            )
            .unwrap();
            let missing = module.getattr("Missing").unwrap().call0().unwrap();
            assert_eq!(extract_gate_index(&missing).unwrap(), None);
            missing.setattr("qiskit_gate_idx", 4).unwrap();
            assert_eq!(extract_gate_index(&missing).unwrap(), Some(4));
            missing.setattr("qiskit_gate_idx", py.None()).unwrap();
            assert_eq!(extract_gate_index(&missing).unwrap(), None);
            let invalid = module.getattr("Invalid").unwrap().call0().unwrap();
            assert!(extract_gate_index(&invalid)
                .unwrap_err()
                .is_instance_of::<pyo3::exceptions::PyTypeError>(py));
            let failing = module.getattr("Failing").unwrap().call0().unwrap();
            assert!(extract_gate_index(&failing)
                .unwrap_err()
                .is_instance_of::<pyo3::exceptions::PyRuntimeError>(py));
        });
    }
}
