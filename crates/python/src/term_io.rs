pub use propaq_core::io::terms::{words_for, BasisId, TermFileHeader};
use pyo3::prelude::*;
use pyo3_stub_gen::{PyStubType, TypeInfo};

#[derive(Clone, Copy)]
pub enum FileCoeff {
    Real(f64),
    Complex(num_complex::Complex64),
}
impl FileCoeff {
    pub fn to_complex(self) -> num_complex::Complex64 {
        match self {
            Self::Real(x) => num_complex::Complex64::new(x, 0.0),
            Self::Complex(z) => z,
        }
    }
}
impl From<propaq_core::io::terms::FileCoeff> for FileCoeff {
    fn from(value: propaq_core::io::terms::FileCoeff) -> Self {
        match value {
            propaq_core::io::terms::FileCoeff::Real(x) => Self::Real(x),
            propaq_core::io::terms::FileCoeff::Complex(z) => Self::Complex(z),
        }
    }
}
impl From<FileCoeff> for propaq_core::io::terms::FileCoeff {
    fn from(value: FileCoeff) -> Self {
        match value {
            FileCoeff::Real(x) => Self::Real(x),
            FileCoeff::Complex(z) => Self::Complex(z),
        }
    }
}
impl<'py> IntoPyObject<'py> for FileCoeff {
    type Target = PyAny;
    type Output = Bound<'py, PyAny>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        match self {
            FileCoeff::Real(r) => Ok(r.into_pyobject(py)?.into_any()),
            FileCoeff::Complex(z) => Ok(z.into_pyobject(py)?.into_any()),
        }
    }
}

impl PyStubType for FileCoeff {
    fn type_output() -> TypeInfo {
        TypeInfo::builtin("float | complex")
    }
    fn type_input() -> TypeInfo {
        TypeInfo::builtin("float | complex")
    }
}

pub struct TermFileReader {
    inner: propaq_core::io::terms::TermFileReader,
    pub header: TermFileHeader,
}
impl TermFileReader {
    pub fn open(path: &str, expect: &BasisId) -> PyResult<Self> {
        let inner = propaq_core::io::terms::TermFileReader::open(path, expect)
            .map_err(crate::error::into_py)?;
        let header = inner.header.clone();
        Ok(Self { inner, header })
    }
    pub fn next_term(&mut self) -> PyResult<Option<(Vec<u64>, FileCoeff)>> {
        self.inner
            .next_term()
            .map(|v| v.map(|(words, c)| (words, FileCoeff::from(c))))
            .map_err(crate::error::into_py)
    }
}
pub struct TermFileWriter(propaq_core::io::terms::TermFileWriter);
impl TermFileWriter {
    pub fn create(path: &str, header: &TermFileHeader) -> PyResult<Self> {
        propaq_core::io::terms::TermFileWriter::create(path, header)
            .map(Self)
            .map_err(crate::error::into_py)
    }
    pub fn write_term(&mut self, words: &[u64], coefficient: FileCoeff) -> PyResult<()> {
        self.0
            .write_term(words, coefficient.into())
            .map_err(crate::error::into_py)
    }
    pub fn finish(self) -> PyResult<()> {
        self.0.finish().map_err(crate::error::into_py)
    }
}
