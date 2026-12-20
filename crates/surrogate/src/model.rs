//! Scalar tape evaluation and persistence for surrogate models.

use std::io::{Read, Write};

use flate2::{read::GzDecoder, write::GzEncoder, Compression};
use num_complex::Complex64;
use propaq_core::algebra::scalar::{Instruction, Program, Scalar};
use propaq_core::error::{Error, Result};
use rayon::prelude::*;

#[cfg(test)]
#[path = "../tests/unit/model.rs"]
mod tests;

/// An owned scalar tape for a compiled general-action expectation.
pub struct ActionModel {
    program: Program,
    n_params: usize,
    n_terms: usize,
}

fn value_error(message: impl ToString) -> Error {
    Error::Value(message.to_string())
}
fn io_error(error: std::io::Error) -> Error {
    Error::Io(error)
}

impl ActionModel {
    fn checked(&self, parameters: &[f64]) -> Result<Complex64> {
        if parameters.len() < self.n_params || parameters.iter().any(|v| !v.is_finite()) {
            return Err(value_error(
                "parameter values must be finite and cover every angle slot",
            ));
        }
        Ok(self.program.evaluate(parameters).map_err(value_error)?[0])
    }
    fn real(&self, parameters: &[f64]) -> Result<f64> {
        let value = self.checked(parameters)?;
        if value.im.abs() > 1e-9 * value.re.abs().max(1.0) {
            return Err(value_error(
                "expectation requires a real value; use evaluate_complex for a complex observable",
            ));
        }
        Ok(value.re)
    }
}

impl ActionModel {
    /// Evaluate a real expectation value.
    pub fn evaluate(&self, params: Vec<f64>) -> Result<f64> {
        self.real(&params)
    }
    /// Evaluate an observable whose expectation may be complex.
    pub fn evaluate_complex(&self, params: Vec<f64>) -> Result<Complex64> {
        self.checked(&params)
    }
    /// Evaluate independent parameter assignments.
    pub fn evaluate_batch(&self, param_sets: Vec<Vec<f64>>) -> Result<Vec<f64>> {
        param_sets.par_iter().map(|p| self.real(p)).collect()
    }
    /// Evaluate complex expectations for independent parameter assignments.
    pub fn evaluate_complex_batch(&self, param_sets: Vec<Vec<f64>>) -> Result<Vec<Complex64>> {
        param_sets.par_iter().map(|p| self.checked(p)).collect()
    }
    /// Number of parameter slots required by evaluation.
    pub fn n_params(&self) -> usize {
        self.n_params
    }
    /// Number of terms that contribute to the compiled readout.
    pub fn n_terms(&self) -> usize {
        self.n_terms
    }
    /// Number of scalar instructions in the compiled tape.
    pub fn n_nodes(&self) -> usize {
        self.program.instructions.len()
    }
    /// Upper bound on scalar monomials in the compiled readout.
    pub fn n_monomials(&self) -> u128 {
        crate::scalar_policy::program_monomials(&self.program)
    }
    /// Save the compiled tape to a gzip-compressed file.
    pub fn save(&self, path: &str) -> Result<()> {
        self.write(path).map_err(io_error)
    }
    /// Load and validate a saved general-action tape.
    pub fn load(path: &str) -> Result<Self> {
        Self::read(path).map_err(io_error)
    }
}

impl ActionModel {
    fn write(&self, path: &str) -> std::io::Result<()> {
        let mut out = GzEncoder::new(std::fs::File::create(path)?, Compression::default());
        out.write_all(b"PQGA0001")?;
        for v in [
            self.n_params,
            self.n_terms,
            self.program.instructions.len(),
            self.program.roots[0],
        ] {
            out.write_all(&(v as u64).to_le_bytes())?;
        }
        for op in &self.program.instructions {
            let (tag, a, b) = match *op {
                Instruction::Constant(c) => (0, c.re.to_bits(), c.im.to_bits()),
                Instruction::Parameter(i) => (1, i as u64, 0),
                Instruction::Add(a, b) => (2, a as u64, b as u64),
                Instruction::Mul(a, b) => (3, a as u64, b as u64),
                Instruction::Div(a, b) => (4, a as u64, b as u64),
                Instruction::Conj(a) => (5, a as u64, 0),
                Instruction::Sin(a) => (6, a as u64, 0),
                Instruction::Cos(a) => (7, a as u64, 0),
                Instruction::Sqrt(a) => (8, a as u64, 0),
                Instruction::Pow(a, n) => (9, a as u64, n as u64),
            };
            out.write_all(&[tag])?;
            out.write_all(&a.to_le_bytes())?;
            out.write_all(&b.to_le_bytes())?;
        }
        out.finish()?;
        Ok(())
    }
    fn read(path: &str) -> std::io::Result<Self> {
        fn invalid() -> std::io::Error {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "invalid general surrogate tape",
            )
        }
        fn word(input: &mut impl Read) -> std::io::Result<u64> {
            let mut bytes = [0; 8];
            input.read_exact(&mut bytes)?;
            Ok(u64::from_le_bytes(bytes))
        }
        let mut input = GzDecoder::new(std::fs::File::open(path)?);
        let mut magic = [0; 8];
        input.read_exact(&mut magic)?;
        if magic != *b"PQGA0001" {
            return Err(invalid());
        }
        let mut size = || usize::try_from(word(&mut input)?).map_err(|_| invalid());
        let (n_params, n_terms, count, root) = (size()?, size()?, size()?, size()?);
        if root >= count {
            return Err(invalid());
        }
        let mut instructions = Vec::new();
        for i in 0..count {
            let mut tag = [0];
            input.read_exact(&mut tag)?;
            let (a, b) = (word(&mut input)?, word(&mut input)?);
            let index = |v: u64| -> std::io::Result<usize> {
                let v = usize::try_from(v).map_err(|_| invalid())?;
                if v >= i {
                    Err(invalid())
                } else {
                    Ok(v)
                }
            };
            instructions.push(match tag[0] {
                0 => {
                    let c = Complex64::new(f64::from_bits(a), f64::from_bits(b));
                    if !c.re.is_finite() || !c.im.is_finite() {
                        return Err(invalid());
                    }
                    Instruction::Constant(c)
                }
                1 => {
                    let p = usize::try_from(a).map_err(|_| invalid())?;
                    if p >= n_params {
                        return Err(invalid());
                    }
                    Instruction::Parameter(p)
                }
                2 => Instruction::Add(index(a)?, index(b)?),
                3 => Instruction::Mul(index(a)?, index(b)?),
                4 => Instruction::Div(index(a)?, index(b)?),
                5 => Instruction::Conj(index(a)?),
                6 => Instruction::Sin(index(a)?),
                7 => Instruction::Cos(index(a)?),
                8 => Instruction::Sqrt(index(a)?),
                9 => Instruction::Pow(index(a)?, b as i64),
                _ => return Err(invalid()),
            });
        }
        if input.read(&mut [0])? != 0 {
            return Err(invalid());
        }
        Ok(Self {
            program: Program {
                instructions,
                roots: vec![root],
            },
            n_params,
            n_terms,
        })
    }
}

impl ActionModel {
    pub(crate) fn from_readout(readout: Scalar, n_params: usize, n_terms: usize) -> Self {
        Self {
            program: Scalar::compile(&[readout]),
            n_params,
            n_terms,
        }
    }
}
