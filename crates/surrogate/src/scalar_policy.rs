//! Lossless sharing and frequency grading for general scalar tapes.

use std::collections::{BTreeMap, HashMap};

use num_complex::Complex64;
use propaq_core::algebra::scalar::{Instruction, Program, Scalar};

type Grades = BTreeMap<usize, Scalar>;

fn key(op: &Instruction, indices: &[usize]) -> [u64; 3] {
    let at = |i: usize| indices[i] as u64;
    match *op {
        Instruction::Constant(c) => [0, c.re.to_bits(), c.im.to_bits()],
        Instruction::Parameter(i) => [1, i as u64, 0],
        Instruction::Add(a, b) => [2, at(a).min(at(b)), at(a).max(at(b))],
        Instruction::Mul(a, b) => [3, at(a).min(at(b)), at(a).max(at(b))],
        Instruction::Div(a, b) => [4, at(a), at(b)],
        Instruction::Conj(a) => [5, at(a), 0],
        Instruction::Sin(a) => [6, at(a), 0],
        Instruction::Cos(a) => [7, at(a), 0],
        Instruction::Sqrt(a) => [8, at(a), 0],
        Instruction::Pow(a, n) => [9, at(a), n as u64],
    }
}

fn restore(program: &Program) -> Vec<Scalar> {
    let mut unique: Vec<Scalar> = Vec::new();
    let mut indices = Vec::new();
    let mut memo = HashMap::new();
    for op in &program.instructions {
        let key = key(op, &indices);
        if let Some(index) = memo.get(&key) {
            indices.push(*index);
            continue;
        }
        let at = |i: usize| unique[indices[i]].clone();
        let value = match *op {
            Instruction::Constant(c) => Scalar::constant(c),
            Instruction::Parameter(i) => Scalar::parameter(i),
            Instruction::Add(a, b) => at(a) + at(b),
            Instruction::Mul(a, b) => at(a) * at(b),
            Instruction::Div(a, b) => at(a) / at(b),
            Instruction::Conj(a) => at(a).conj(),
            Instruction::Sin(a) => at(a).sin(),
            Instruction::Cos(a) => at(a).cos(),
            Instruction::Sqrt(a) => at(a).sqrt(),
            Instruction::Pow(a, n) => at(a).powi(n),
        };
        memo.insert(key, unique.len());
        indices.push(unique.len());
        unique.push(value);
    }
    indices.into_iter().map(|i| unique[i].clone()).collect()
}

pub fn simplify(values: &[Scalar]) -> Vec<Scalar> {
    let program = Scalar::compile(values);
    let restored = restore(&program);
    program.roots.iter().map(|i| restored[*i].clone()).collect()
}

fn add(into: &mut Grades, from: &Grades) {
    for (degree, value) in from {
        let previous = into.remove(degree).unwrap_or_default();
        let value = previous + value.clone();
        if !value.is_zero() {
            into.insert(*degree, value);
        }
    }
}
fn multiply(a: &Grades, b: &Grades, limit: usize) -> Grades {
    let mut result = Grades::new();
    for (ka, a) in a {
        for (kb, b) in b {
            if let Some(degree) = ka.checked_add(*kb).filter(|k| *k <= limit) {
                let previous = result.remove(&degree).unwrap_or_default();
                let value = previous + a.clone() * b.clone();
                if !value.is_zero() {
                    result.insert(degree, value);
                }
            }
        }
    }
    result
}

pub fn truncate(values: &[Scalar], limit: usize) -> Vec<Scalar> {
    let program = Scalar::compile(values);
    let restored = restore(&program);
    let mut grades: Vec<Grades> = Vec::new();
    for (i, op) in program.instructions.iter().enumerate() {
        let value = &restored[i];
        let graded = if value.is_zero() {
            Grades::new()
        } else if value.value().is_some() {
            Grades::from([(0, value.clone())])
        } else {
            match *op {
                Instruction::Add(a, b) => {
                    let mut result = grades[a].clone();
                    add(&mut result, &grades[b]);
                    result
                }
                Instruction::Mul(a, b) => multiply(&grades[a], &grades[b], limit),
                Instruction::Conj(a) => grades[a]
                    .iter()
                    .map(|(k, v)| (*k, v.clone().conj()))
                    .collect(),
                Instruction::Pow(a, n) if n >= 0 => {
                    let mut exponent = n as u64;
                    let mut base = grades[a].clone();
                    let mut result = Grades::from([(0, Scalar::real(1.0))]);
                    while exponent != 0 {
                        if exponent & 1 != 0 {
                            result = multiply(&result, &base, limit);
                        }
                        exponent >>= 1;
                        if exponent != 0 {
                            base = multiply(&base, &base, limit);
                        }
                    }
                    result
                }
                _ if limit >= 1 => Grades::from([(1, value.clone())]),
                _ => Grades::new(),
            }
        };
        grades.push(graded);
    }
    program
        .roots
        .iter()
        .map(|i| {
            grades[*i]
                .values()
                .cloned()
                .fold(Scalar::default(), |a, b| a + b)
        })
        .collect()
}

pub fn monomials(values: &[Scalar]) -> u128 {
    program_monomials(&Scalar::compile(values))
}

pub fn program_monomials(program: &Program) -> u128 {
    let mut counts: Vec<u128> = Vec::new();
    for op in &program.instructions {
        counts.push(match *op {
            Instruction::Constant(c) => u128::from(c != Complex64::new(0.0, 0.0)),
            Instruction::Add(a, b) => counts[a].saturating_add(counts[b]),
            Instruction::Mul(a, b) => counts[a].saturating_mul(counts[b]),
            Instruction::Conj(a) => counts[a],
            Instruction::Pow(a, n) if n >= 0 => {
                counts[a].saturating_pow(n.min(u32::MAX as i64) as u32)
            }
            _ => 1,
        });
    }
    program
        .roots
        .iter()
        .fold(0u128, |total, i| total.saturating_add(counts[*i]))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn grading_prunes_monomials_without_sampling_parameters() {
        let x = Scalar::parameter(0);
        let y = Scalar::parameter(1);
        let expression =
            (Scalar::real(1.0) + x.clone().sin()) * (Scalar::real(2.0) + y.clone().cos());
        let values = [expression];
        assert_eq!(monomials(&values), 4);
        for (cutoff, expected) in [
            (0, 2.0),
            (1, 2.0 + 2.0 * 0.3f64.sin() + 0.7f64.cos()),
            (2, (1.0 + 0.3f64.sin()) * (2.0 + 0.7f64.cos())),
        ] {
            let result = Scalar::compile(&truncate(&values, cutoff))
                .evaluate(&[0.3, 0.7])
                .unwrap()[0];
            assert!((result.re - expected).abs() < 1e-14);
        }
    }
    #[test]
    fn simplify_shares_equivalent_factors_across_roots() {
        let a = Scalar::parameter(0).sin();
        let b = Scalar::parameter(0).sin();
        let before = Scalar::compile(&[a.clone(), b.clone()]);
        let after = Scalar::compile(&simplify(&[a, b]));
        assert!(after.instructions.len() < before.instructions.len());
        assert_eq!(
            after.evaluate(&[0.3]).unwrap(),
            before.evaluate(&[0.3]).unwrap()
        );
    }
}
