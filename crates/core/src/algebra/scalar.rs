//! Scalar expressions used by general symbolic actions.

use std::collections::HashMap;
use std::sync::Arc;

use num_complex::Complex64;

#[derive(Clone)]
pub struct Scalar(Arc<Node>);

struct Node {
    op: Op,
    bound: f64,
    real: bool,
}

enum Op {
    Constant(Complex64),
    Parameter(usize),
    Add(Scalar, Scalar),
    Mul(Scalar, Scalar),
    Div(Scalar, Scalar),
    Conj(Scalar),
    Sin(Scalar),
    Cos(Scalar),
    Sqrt(Scalar),
    Pow(Scalar, i64),
}

impl Drop for Node {
    fn drop(&mut self) {
        let mut pending = Vec::new();
        fn children(op: Op, pending: &mut Vec<Scalar>) {
            match op {
                Op::Add(a, b) | Op::Mul(a, b) | Op::Div(a, b) => pending.extend([a, b]),
                Op::Conj(a) | Op::Sin(a) | Op::Cos(a) | Op::Sqrt(a) | Op::Pow(a, _) => {
                    pending.push(a)
                }
                _ => {}
            }
        }
        children(
            std::mem::replace(&mut self.op, Op::Constant(Complex64::new(0.0, 0.0))),
            &mut pending,
        );
        while let Some(Scalar(node)) = pending.pop() {
            if let Ok(mut node) = Arc::try_unwrap(node) {
                children(
                    std::mem::replace(&mut node.op, Op::Constant(Complex64::new(0.0, 0.0))),
                    &mut pending,
                );
            }
        }
    }
}

#[derive(Clone, Debug)]
pub enum Instruction {
    Constant(Complex64),
    Parameter(usize),
    Add(usize, usize),
    Mul(usize, usize),
    Div(usize, usize),
    Conj(usize),
    Sin(usize),
    Cos(usize),
    Sqrt(usize),
    Pow(usize, i64),
}

#[derive(Clone, Debug)]
pub struct Program {
    pub instructions: Vec<Instruction>,
    pub roots: Vec<usize>,
}

fn power(mut value: Complex64, exponent: i64) -> Complex64 {
    let mut n = exponent.unsigned_abs();
    if exponent < 0 {
        value = Complex64::new(1.0, 0.0) / value;
    }
    let mut result = Complex64::new(1.0, 0.0);
    while n != 0 {
        if n & 1 != 0 {
            result *= value;
        }
        n >>= 1;
        if n != 0 {
            value *= value;
        }
    }
    result
}

impl Scalar {
    pub fn constant(value: Complex64) -> Self {
        Self(Arc::new(Node {
            op: Op::Constant(value),
            bound: value.norm(),
            real: value.im == 0.0,
        }))
    }

    pub fn real(value: f64) -> Self {
        Self::constant(Complex64::new(value, 0.0))
    }

    pub fn parameter(index: usize) -> Self {
        Self(Arc::new(Node {
            op: Op::Parameter(index),
            bound: f64::INFINITY,
            real: true,
        }))
    }

    pub fn value(&self) -> Option<Complex64> {
        match self.0.op {
            Op::Constant(value) => Some(value),
            _ => None,
        }
    }

    pub fn real_value(&self) -> f64 {
        let value = self
            .value()
            .expect("symbolic control flow must be angle-independent");
        assert_eq!(value.im, 0.0);
        value.re
    }

    pub fn bound(&self) -> f64 {
        self.0.bound
    }
    pub fn is_zero(&self) -> bool {
        self.value() == Some(Complex64::new(0.0, 0.0))
    }

    fn unary(self, opcode: u8, exponent: i64) -> Self {
        if let Some(value) = self.value() {
            let result = match opcode {
                5 => value.conj(),
                6 => value.sin(),
                7 => value.cos(),
                8 => Complex64::new(
                    value.re.sqrt(),
                    if value.im == 0.0 { 0.0 } else { f64::NAN },
                ),
                9 => power(value, exponent),
                _ => unreachable!(),
            };
            return Self::constant(result);
        }
        if opcode == 5 && self.0.real {
            return self;
        }
        if opcode == 9 && exponent == 0 {
            return Self::real(1.0);
        }
        if opcode == 9 && exponent == 1 {
            return self;
        }
        let real = self.0.real;
        let bound = match opcode {
            5 => self.bound(),
            6 | 7 if self.0.real => 1.0,
            8 => self.bound().sqrt(),
            9 if exponent >= 0 => self.bound().powf(exponent as f64),
            _ => f64::INFINITY,
        };
        let op = match opcode {
            5 => Op::Conj(self),
            6 => Op::Sin(self),
            7 => Op::Cos(self),
            8 => Op::Sqrt(self),
            9 => Op::Pow(self, exponent),
            _ => unreachable!(),
        };
        Self(Arc::new(Node { op, bound, real }))
    }

    pub fn real_part(self) -> Self {
        (self.clone() + self.conj()) * Self::real(0.5)
    }
    pub fn imag_part(self) -> Self {
        (self.clone() - self.conj()) * Self::constant(Complex64::new(0.0, -0.5))
    }

    pub fn conj(self) -> Self {
        self.unary(5, 0)
    }
    pub fn sin(self) -> Self {
        self.unary(6, 0)
    }
    pub fn cos(self) -> Self {
        self.unary(7, 0)
    }
    pub fn sqrt(self) -> Self {
        self.unary(8, 0)
    }
    pub fn powi(self, exponent: i64) -> Self {
        self.unary(9, exponent)
    }

    pub fn compile(values: &[Self]) -> Program {
        let mut instructions = Vec::new();
        let mut memo = HashMap::new();
        for value in values {
            let mut pending = vec![(value, false)];
            while let Some((value, ready)) = pending.pop() {
                let id = Arc::as_ptr(&value.0);
                if memo.contains_key(&id) {
                    continue;
                }
                if !ready {
                    pending.push((value, true));
                    match &value.0.op {
                        Op::Add(a, b) | Op::Mul(a, b) | Op::Div(a, b) => {
                            pending.push((b, false));
                            pending.push((a, false));
                        }
                        Op::Conj(a) | Op::Sin(a) | Op::Cos(a) | Op::Sqrt(a) | Op::Pow(a, _) => {
                            pending.push((a, false))
                        }
                        _ => {}
                    }
                    continue;
                }
                let at = |v: &Self| memo[&Arc::as_ptr(&v.0)];
                let op = match &value.0.op {
                    Op::Constant(c) => Instruction::Constant(*c),
                    Op::Parameter(i) => Instruction::Parameter(*i),
                    Op::Add(a, b) => Instruction::Add(at(a), at(b)),
                    Op::Mul(a, b) => Instruction::Mul(at(a), at(b)),
                    Op::Div(a, b) => Instruction::Div(at(a), at(b)),
                    Op::Conj(a) => Instruction::Conj(at(a)),
                    Op::Sin(a) => Instruction::Sin(at(a)),
                    Op::Cos(a) => Instruction::Cos(at(a)),
                    Op::Sqrt(a) => Instruction::Sqrt(at(a)),
                    Op::Pow(a, n) => Instruction::Pow(at(a), *n),
                };
                memo.insert(id, instructions.len());
                instructions.push(op);
            }
        }
        let roots = values.iter().map(|v| memo[&Arc::as_ptr(&v.0)]).collect();
        Program {
            instructions,
            roots,
        }
    }
}

impl Default for Scalar {
    fn default() -> Self {
        Self::real(0.0)
    }
}
impl std::ops::Add for Scalar {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        if self.is_zero() {
            return rhs;
        }
        if rhs.is_zero() {
            return self;
        }
        if let (Some(a), Some(b)) = (self.value(), rhs.value()) {
            return Self::constant(a + b);
        }
        let (bound, real) = (self.bound() + rhs.bound(), self.0.real && rhs.0.real);
        Self(Arc::new(Node {
            op: Op::Add(self, rhs),
            bound,
            real,
        }))
    }
}
impl std::ops::Neg for Scalar {
    type Output = Self;
    fn neg(self) -> Self {
        Self::real(-1.0) * self
    }
}
impl std::ops::Sub for Scalar {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        self + -rhs
    }
}
impl std::ops::Mul for Scalar {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        if self.is_zero() || rhs.is_zero() {
            return Self::default();
        }
        if self.value() == Some(Complex64::new(1.0, 0.0)) {
            return rhs;
        }
        if rhs.value() == Some(Complex64::new(1.0, 0.0)) {
            return self;
        }
        if let (Some(a), Some(b)) = (self.value(), rhs.value()) {
            return Self::constant(a * b);
        }
        let (bound, real) = (self.bound() * rhs.bound(), self.0.real && rhs.0.real);
        Self(Arc::new(Node {
            op: Op::Mul(self, rhs),
            bound,
            real,
        }))
    }
}
impl std::ops::Div for Scalar {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        if let Some(b) = rhs.value() {
            return self * Self::constant(Complex64::new(1.0, 0.0) / b);
        }
        let real = self.0.real && rhs.0.real;
        Self(Arc::new(Node {
            op: Op::Div(self, rhs),
            bound: f64::INFINITY,
            real,
        }))
    }
}

impl Program {
    pub fn evaluate(&self, parameters: &[f64]) -> Result<Vec<Complex64>, String> {
        let mut values: Vec<Complex64> = Vec::with_capacity(self.instructions.len());
        for op in &self.instructions {
            let value = match *op {
                Instruction::Constant(c) => c,
                Instruction::Parameter(i) => {
                    Complex64::new(*parameters.get(i).ok_or("missing angle parameter")?, 0.0)
                }
                Instruction::Add(a, b) => values[a] + values[b],
                Instruction::Mul(a, b) => values[a] * values[b],
                Instruction::Div(a, b) => values[a] / values[b],
                Instruction::Conj(a) => values[a].conj(),
                Instruction::Sin(a) => values[a].sin(),
                Instruction::Cos(a) => values[a].cos(),
                Instruction::Sqrt(a) => Complex64::new(
                    values[a].re.sqrt(),
                    if values[a].im == 0.0 { 0.0 } else { f64::NAN },
                ),
                Instruction::Pow(a, n) => power(values[a], n),
            };
            if !value.re.is_finite() || !value.im.is_finite() {
                return Err("non-finite symbolic scalar".into());
            }
            values.push(value);
        }
        Ok(self.roots.iter().map(|i| values[*i]).collect())
    }
}

pub type Expansion<const W: usize> = super::expansion::Expansion<Scalar, W>;
pub use super::expansion::{add, adjoint, product, scale, term};

impl std::ops::AddAssign for Scalar {
    fn add_assign(&mut self, rhs: Self) {
        *self = self.clone() + rhs;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complex_expressions_share_parameters_and_match_arithmetic() {
        let theta = Scalar::parameter(0);
        let phase = Scalar::constant(Complex64::new(0.0, 1.0));
        let value = (theta.clone() / Scalar::real(2.0)).sin() * phase + theta.clone().cos();
        let program = Scalar::compile(&[value.clone(), value.conj()]);
        let expected = Complex64::new(0.4f64.cos(), 0.2f64.sin());
        let result = program.evaluate(&[0.4]).unwrap();
        assert!((result[0] - expected).norm() < 1e-14);
        assert!((result[1] - expected.conj()).norm() < 1e-14);
        assert_eq!(
            program
                .instructions
                .iter()
                .filter(|op| matches!(op, Instruction::Parameter(_)))
                .count(),
            1
        );
    }

    #[test]
    fn long_histories_compile_evaluate_and_drop_iteratively() {
        let mut value = Scalar::parameter(0);
        for _ in 0..30000 {
            value += Scalar::real(1.0);
        }
        let program = Scalar::compile(&[value]);
        assert_eq!(program.evaluate(&[2.0]).unwrap()[0].re, 30002.0);
    }

    #[test]
    fn square_roots_preserve_the_real_scalar_domain() {
        let program = Scalar::compile(&[Scalar::parameter(0).sqrt()]);
        assert_eq!(
            program.evaluate(&[4.0]).unwrap()[0],
            Complex64::new(2.0, 0.0)
        );
        assert!(program.evaluate(&[-1.0]).is_err());
        assert!(Scalar::compile(&[Scalar::real(-1.0).sqrt()])
            .evaluate(&[])
            .is_err());
    }

    #[test]
    fn invalid_evaluations_are_errors() {
        let value = Scalar::real(1.0) / Scalar::parameter(0);
        let program = Scalar::compile(&[value]);
        assert!(program.evaluate(&[]).is_err());
        assert!(program.evaluate(&[0.0]).is_err());
        assert!(program.evaluate(&[f64::NAN]).is_err());
    }
}
