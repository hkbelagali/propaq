use crate::codec::BasisCodec;
use propaq_core::algebra::coeff::CoeffRepr;
use propaq_core::algebra::traits::AbstractTerm;
use propaq_core::engine::run::{runner_for, Runner};
use pyo3::prelude::*;

pub trait ParameterCodec: CoeffRepr {
    fn extract_gate_param(object: &Bound<'_, PyAny>) -> PyResult<Self::GateParam>;
    fn runner<B: BasisCodec>(bits: usize) -> Option<Runner<Self>>
    where
        B::Term: AbstractTerm,
    {
        runner_for::<B::Alg, Self>(bits)
    }
}
macro_rules! numeric {
    ($($type:ty => $runner:ident),*) => {$ (
        impl ParameterCodec for $type {
            fn runner<B: BasisCodec>(bits: usize) -> Option<Runner<Self>> where B::Term: AbstractTerm { B::$runner(bits) }
            fn extract_gate_param(object: &Bound<'_, PyAny>) -> PyResult<f64> {
                object.getattr("angle")?.extract()
            }
        }
    )*};
}
numeric!(f64 => runner_f64, f32 => runner_f32, num_complex::Complex64 => runner_c64);
#[cfg(feature = "surrogate")]
impl ParameterCodec for propaq_surrogate::SymbolicCoeff {
    fn extract_gate_param(object: &Bound<'_, PyAny>) -> PyResult<propaq_surrogate::GateParam> {
        let param: Option<u32> = object.getattr("param_index")?.extract()?;
        match param {
            Some(param) => Ok(propaq_surrogate::GateParam::Symbolic { param }),
            None => Ok(propaq_surrogate::GateParam::Numeric {
                angle: object.getattr("angle")?.extract()?,
            }),
        }
    }
}
#[cfg(feature = "surrogate")]
impl ParameterCodec for propaq_surrogate::general::Coefficient {
    fn extract_gate_param(object: &Bound<'_, PyAny>) -> PyResult<propaq_surrogate::GateParam> {
        <propaq_surrogate::SymbolicCoeff as ParameterCodec>::extract_gate_param(object)
    }
}
