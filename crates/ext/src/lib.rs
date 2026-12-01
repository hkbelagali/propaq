///
/// Export the core Rust functionality to Python via PyO3.
///
use pyo3::prelude::*;
use pyo3_stub_gen::{derive::gen_stub_pyfunction, Result as StubResult, StubInfo};
use std::collections::HashSet;

use propaq_python::builtin::majorana::{
    MajoranaMonomial, MajoranaPropagator, MajoranaTermStreamer, MajoranaTermSum,
};
use propaq_python::builtin::pauli::{
    PauliPropagator, PauliString, PauliTermStreamer, PauliTermSum,
};
use propaq_python::hybrid::{hybrid_expectation, hybrid_expectation_raw};
use propaq_python::surrogate::{
    FrequencyTruncationPolicy, MajoranaSurrogateModel, MajoranaSurrogatePropagator,
    PauliSurrogateModel, PauliSurrogatePropagator,
};
use propaq_python::truncators::{
    CoefficientTruncator, FrequencyTruncator, Simplify, TermBudget, WeightTruncator,
};
use propaq_python::{
    GateNoiseModel, Logger, NativeNoiseModel, NativeTruncator, PropagationResult, TruncationPolicy,
    UniformNoiseModel,
};

#[gen_stub_pyfunction(module = "propaq._rust_core")]
#[pyfunction]
fn rust_available() -> bool {
    true
}

#[pymodule]
fn _rust_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(rust_available, m)?)?;
    m.add_class::<MajoranaMonomial>()?;
    m.add_class::<PauliString>()?;
    m.add_class::<MajoranaTermSum>()?;
    m.add_class::<MajoranaTermStreamer>()?;
    m.add_class::<PauliTermSum>()?;
    m.add_class::<PauliTermStreamer>()?;
    m.add_class::<TruncationPolicy>()?;
    m.add_class::<UniformNoiseModel>()?;
    m.add_class::<GateNoiseModel>()?;
    m.add_class::<NativeNoiseModel>()?;
    m.add_class::<MajoranaPropagator>()?;
    m.add_class::<PauliPropagator>()?;
    m.add_class::<PropagationResult>()?;
    m.add_class::<Logger>()?;
    m.add_class::<FrequencyTruncationPolicy>()?;
    m.add_class::<FrequencyTruncator>()?;
    m.add_class::<CoefficientTruncator>()?;
    m.add_class::<WeightTruncator>()?;
    m.add_class::<TermBudget>()?;
    m.add_class::<NativeTruncator>()?;
    m.add_class::<Simplify>()?;
    m.add_class::<PauliSurrogateModel>()?;
    m.add_class::<MajoranaSurrogateModel>()?;
    m.add_class::<PauliSurrogatePropagator>()?;
    m.add_class::<MajoranaSurrogatePropagator>()?;
    m.add_function(wrap_pyfunction!(hybrid_expectation, m)?)?;
    m.add_function(wrap_pyfunction!(hybrid_expectation_raw, m)?)?;
    Ok(())
}

pub fn stub_info() -> StubResult<StubInfo> {
    let manifest_dir: &std::path::Path = env!("CARGO_MANIFEST_DIR").as_ref();
    let mut stub = StubInfo::from_pyproject_toml(manifest_dir.join("../../pyproject.toml"))?;
    Python::initialize();
    let exported = Python::attach(|py| -> PyResult<HashSet<String>> {
        let module = pyo3::wrap_pymodule!(crate::_rust_core)(py);
        let names: Vec<String> = module.bind(py).dict().keys().extract()?;
        Ok(names.into_iter().collect())
    })?;
    if let Some(module) = stub.modules.get_mut("propaq._rust_core") {
        module
            .class
            .retain(|_, class| exported.contains(class.name));
    }
    Ok(stub)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_stubs_exclude_unexported_jit_classes() {
        let stub = stub_info().unwrap();
        let module = &stub.modules["propaq._rust_core"];
        let names: HashSet<_> = module.class.values().map(|class| class.name).collect();
        assert_eq!(names.len(), module.class.len());
        assert!(names.contains("PauliSurrogateModel"));
        assert!(names.contains("MajoranaSurrogateModel"));
        assert!(!names.contains("SurrogateModel"));
        assert!(!names.contains("Term"));
    }
}
