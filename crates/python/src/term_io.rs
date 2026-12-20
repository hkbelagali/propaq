pub use propaq_core::io::terms::{words_for, BasisId, TermFileHeader};
use pyo3::prelude::*;
use pyo3_stub_gen::{PyStubType, TypeInfo};

/// A file coefficient with Python conversion support.
#[derive(Clone, Copy)]
pub enum FileCoeff {
    /// A real coefficient.
    Real(f64),
    /// A complex coefficient.
    Complex(num_complex::Complex64),
}
impl FileCoeff {
    /// Widen a real coefficient or return the stored complex value.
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

/// A checked core reader whose errors map to Python exceptions.
pub struct TermFileReader {
    inner: propaq_core::io::terms::TermFileReader,
    /// Metadata copied from the checked core reader.
    pub header: TermFileHeader,
}
impl TermFileReader {
    /// Open a term file with the expected basis identity.
    ///
    /// # Errors
    ///
    /// Returns a Python IO or value error for an unreadable or incompatible file.
    pub fn open(path: &str, expect: &BasisId) -> PyResult<Self> {
        let inner = propaq_core::io::terms::TermFileReader::open(path, expect)
            .map_err(crate::error::into_py)?;
        let header = inner.header.clone();
        Ok(Self { inner, header })
    }
    /// Read one canonical key and coefficient, or return `None` at the end.
    ///
    /// # Errors
    ///
    /// Returns a Python exception for an incomplete or invalid record.
    pub fn next_term(&mut self) -> PyResult<Option<(Vec<u64>, FileCoeff)>> {
        self.inner
            .next_term()
            .map(|v| v.map(|(words, c)| (words, FileCoeff::from(c))))
            .map_err(crate::error::into_py)
    }
}
/// An owned core writer with Python error conversion.
pub struct TermFileWriter(propaq_core::io::terms::TermFileWriter);
impl TermFileWriter {
    /// Validate the header and create a compressed term file.
    ///
    /// # Errors
    ///
    /// Returns a Python exception for an invalid header or an IO failure.
    pub fn create(path: &str, header: &TermFileHeader) -> PyResult<Self> {
        propaq_core::io::terms::TermFileWriter::create(path, header)
            .map(Self)
            .map_err(crate::error::into_py)
    }
    /// Write one record without consuming a slot on validation failure.
    ///
    /// # Errors
    ///
    /// Returns a Python exception for a bad record or an IO failure.
    pub fn write_term(&mut self, words: &[u64], coefficient: FileCoeff) -> PyResult<()> {
        self.0
            .write_term(words, coefficient.into())
            .map_err(crate::error::into_py)
    }
    /// Finish compression and flush buffered bytes.
    ///
    /// # Errors
    ///
    /// Returns a Python exception for missing records or an IO failure.
    pub fn finish(self) -> PyResult<()> {
        self.0.finish().map_err(crate::error::into_py)
    }
}
