use crate::codec::BasisCodec;
use crate::parameter::ParameterCodec;
use propaq_core::algebra::traits::AbstractTerm;
use propaq_core::engine::run::RunGate;
use pyo3::prelude::*;

/// Reads a circuit's layers into lowered gates in application order.
pub fn extract_layers<B: BasisCodec, C: ParameterCodec>(
    py: Python<'_>,
    circuit: &Bound<'_, PyAny>,
) -> PyResult<Vec<Vec<RunGate<C>>>>
where
    B::Term: AbstractTerm,
{
    let layers: Vec<Vec<Py<PyAny>>> = circuit.getattr("layers")?.extract()?;
    let mut out = Vec::with_capacity(layers.len());
    for layer in layers.iter().rev() {
        let mut gates = Vec::with_capacity(layer.len());
        for rot_obj in layer.iter().rev() {
            let rot = rot_obj.bind(py);
            let generator = B::extract_term(&rot.getattr("generator")?)?;
            let angle = C::extract_gate_param(rot)?;
            let qiskit_gate_idx = crate::run::extract_gate_index(rot)?;
            gates.push(RunGate {
                generator_phase: crate::run::extract_generator_phase(rot)?,
                generator: B::to_words(&generator),
                angle,
                qiskit_gate_idx,
            });
        }
        out.push(gates);
    }
    Ok(out)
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
