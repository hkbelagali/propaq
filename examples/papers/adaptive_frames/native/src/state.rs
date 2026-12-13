//! Sparse orchestration for compiled adaptive local-frame kernels.
//!
//! The engine owns keys, coefficients and frames. Numeric block operations are
//! injected through LocalFrameKernels. No Python callbacks occur in a gate step.

use std::collections::BTreeMap;

use propaq_core::error::{Error, Result};

/// Numeric stages in the adaptive two-site update.
#[derive(Clone, Copy)]
#[repr(usize)]
pub enum FrameKernel {
    /// Reduce grouped coefficients to a Gram matrix.
    Gram,
    /// Compose the physical gate and prior frames.
    Compose,
    /// Form local polarization blocks.
    Polarization,
    /// Select proper principal axes.
    Eigenframe,
    /// Merge the inverse new frames into the action.
    Merge,
    /// Apply the merged action to grouped coefficients.
    Apply,
}

/// Execute compiled numeric stages over borrowed input and output buffers.
///
/// Buffers are row-major f64 arrays. Inputs precede outputs in the native ABI.
/// Gram takes blocks and writes 256 values. Compose takes T and two 16-value
/// frames and writes 256 values. Polarization takes action and Gram, and writes
/// two 9-value blocks and 512 work values. Eigenframe takes a 9-value block and
/// a 16-value prior frame, and writes a 16-value frame and 18 work values.
/// Merge takes two frames and an action, and writes 256 values. Apply takes
/// blocks and an action and writes count blocks of 16 values.
pub trait LocalFrameKernels {
    /// Run a numeric stage and reject nonfinite outputs or arithmetic failures.
    fn run(
        &self,
        kernel: FrameKernel,
        inputs: &[&[f64]],
        outputs: &mut [&mut [f64]],
        count: usize,
    ) -> Result<()>;
}

/// A sparse Hermitian observable in moving local Pauli frames.
///
/// Keys store two bits per site in I, X, Z, Y order. Frames map stored labels
/// to laboratory Pauli components. Successful steps commit atomically.
pub struct FrameState {
    n_units: usize,
    terms: BTreeMap<Vec<u64>, f64>,
    frames: Vec<[f64; 16]>,
    discarded_bound: f64,
}

fn identity_frame() -> [f64; 16] {
    let mut frame = [0.0; 16];
    for index in 0..4 {
        frame[index * 4 + index] = 1.0;
    }
    frame
}

fn label(key: &[u64], site: usize) -> usize {
    ((key[site / 32] >> (2 * (site % 32))) & 3) as usize
}

fn set_label(key: &mut [u64], site: usize, value: usize) {
    let shift = 2 * (site % 32);
    key[site / 32] = (key[site / 32] & !(3 << shift)) | ((value as u64) << shift);
}

impl FrameState {
    /// Construct laboratory-frame state from finite real coefficients.
    ///
    /// # Errors
    /// Rejects invalid sizes, nonfinite coefficients and keys outside the size.
    pub fn new(n_units: usize, keys: Vec<Vec<u64>>, coefficients: Vec<f64>) -> Result<Self> {
        if n_units == 0 || n_units > 2048 || keys.len() != coefficients.len() {
            return Err(Error::Value(
                "invalid adaptive frame input dimensions".into(),
            ));
        }
        let words = n_units.div_ceil(32);
        let mut terms = BTreeMap::new();
        for (key, coefficient) in keys.into_iter().zip(coefficients) {
            if key.len() != words
                || (!n_units.is_multiple_of(32) && key[words - 1] >> (2 * (n_units % 32)) != 0)
                || !coefficient.is_finite()
            {
                return Err(Error::Value(
                    "invalid adaptive frame key or coefficient".into(),
                ));
            }
            let value = terms.entry(key).or_insert(0.0);
            *value += coefficient;
            if !value.is_finite() {
                return Err(Error::Value(
                    "adaptive frame coefficient sum overflowed".into(),
                ));
            }
        }
        terms.retain(|_, coefficient| *coefficient != 0.0);
        Ok(Self {
            n_units,
            terms,
            frames: vec![identity_frame(); n_units],
            discarded_bound: 0.0,
        })
    }

    /// Return the retained moving-frame term count.
    pub fn term_count(&self) -> usize {
        self.terms.len()
    }

    /// Return the accumulated normalized Hilbert-Schmidt truncation bound.
    pub fn discarded_bound(&self) -> f64 {
        self.discarded_bound
    }

    /// Borrow the sparse terms for explicit readout or reference inspection.
    pub fn terms(&self) -> &BTreeMap<Vec<u64>, f64> {
        &self.terms
    }

    /// Borrow the laboratory-component frame matrices.
    pub fn frames(&self) -> &[[f64; 16]] {
        &self.frames
    }

    /// Apply a two-site transfer matrix and optional adaptive frame update.
    ///
    /// Calls follow Heisenberg order. Top-K ties use the unsigned integer key.
    /// Coefficients of magnitude at most 1e-15 are removed even without a budget.
    ///
    /// # Errors
    /// Rejects invalid gates, zero budgets, kernel failures and nonfinite results.
    /// A failed step leaves the state unchanged.
    pub fn step(
        &mut self,
        kernels: &impl LocalFrameKernels,
        sites: (usize, usize),
        transfer: &[f64; 256],
        budget: Option<usize>,
        adapt: bool,
    ) -> Result<()> {
        let (first, second) = sites;
        if first == second
            || first >= self.n_units
            || second >= self.n_units
            || budget == Some(0)
            || transfer.iter().any(|value| !value.is_finite())
        {
            return Err(Error::Value("invalid adaptive frame gate or budget".into()));
        }
        let mut unchanged = BTreeMap::new();
        let mut groups = BTreeMap::<Vec<u64>, [f64; 16]>::new();
        for (key, &coefficient) in &self.terms {
            let local = label(key, first) + 4 * label(key, second);
            if local == 0 {
                unchanged.insert(key.clone(), coefficient);
            } else {
                let mut spectator = key.clone();
                set_label(&mut spectator, first, 0);
                set_label(&mut spectator, second, 0);
                groups.entry(spectator).or_insert([0.0; 16])[local] = coefficient;
            }
        }
        let blocks: Vec<f64> = groups.values().flatten().copied().collect();
        let mut action = [0.0; 256];
        kernels.run(
            FrameKernel::Compose,
            &[transfer, &self.frames[first], &self.frames[second]],
            &mut [&mut action],
            0,
        )?;
        let mut next_first = self.frames[first];
        let mut next_second = self.frames[second];
        if adapt {
            let mut gram = [0.0; 256];
            kernels.run(
                FrameKernel::Gram,
                &[&blocks],
                &mut [&mut gram],
                groups.len(),
            )?;
            let mut left = [0.0; 9];
            let mut right = [0.0; 9];
            let mut work = [0.0; 512];
            kernels.run(
                FrameKernel::Polarization,
                &[&action, &gram],
                &mut [&mut left, &mut right, &mut work],
                0,
            )?;
            let mut eigen_work = [0.0; 18];
            kernels.run(
                FrameKernel::Eigenframe,
                &[&left, &self.frames[first]],
                &mut [&mut next_first, &mut eigen_work],
                0,
            )?;
            kernels.run(
                FrameKernel::Eigenframe,
                &[&right, &self.frames[second]],
                &mut [&mut next_second, &mut eigen_work],
                0,
            )?;
        }
        let mut merged = [0.0; 256];
        kernels.run(
            FrameKernel::Merge,
            &[&next_first, &next_second, &action],
            &mut [&mut merged],
            0,
        )?;
        let mut output = vec![0.0; blocks.len()];
        kernels.run(
            FrameKernel::Apply,
            &[&blocks, &merged],
            &mut [&mut output],
            groups.len(),
        )?;
        for ((spectator, _), block) in groups.into_iter().zip(output.as_chunks::<16>().0) {
            for (local, &coefficient) in block.iter().enumerate() {
                let mut key = spectator.clone();
                set_label(&mut key, first, local % 4);
                set_label(&mut key, second, local / 4);
                *unchanged.entry(key).or_insert(0.0) += coefficient;
            }
        }
        if unchanged.values().any(|value| !value.is_finite()) {
            return Err(Error::Runtime(
                "nonfinite adaptive frame coefficients".into(),
            ));
        }
        let mut ranked: Vec<_> = unchanged.into_iter().collect();
        ranked.sort_by(|(left_key, left), (right_key, right)| {
            right
                .abs()
                .total_cmp(&left.abs())
                .then_with(|| left_key.iter().rev().cmp(right_key.iter().rev()))
        });
        let mut kept = BTreeMap::new();
        let mut discarded = 0.0_f64;
        for (key, coefficient) in ranked {
            if coefficient.abs() <= 1e-15 || budget.is_some_and(|limit| kept.len() >= limit) {
                discarded = discarded.hypot(coefficient);
            } else {
                kept.insert(key, coefficient);
            }
        }
        let bound = self.discarded_bound + discarded;
        if !bound.is_finite() {
            return Err(Error::Runtime(
                "adaptive truncation bound overflowed".into(),
            ));
        }
        self.terms = kept;
        self.frames[first] = next_first;
        self.frames[second] = next_second;
        self.discarded_bound = bound;
        Ok(())
    }

    /// Read out a product state using laboratory Bloch vectors in XYZ order.
    ///
    /// # Errors
    /// Rejects wrong vector counts, nonfinite vectors and norms above one.
    pub fn product_expectation(&self, vectors: &[[f64; 3]]) -> Result<f64> {
        if vectors.len() != self.n_units
            || vectors.iter().any(|vector| {
                vector.iter().any(|value| !value.is_finite())
                    || vector.iter().map(|value| value * value).sum::<f64>() > 1.0 + 2e-12
            })
        {
            return Err(Error::Value("invalid product-state Bloch vectors".into()));
        }
        let overlaps: Vec<[f64; 4]> = self
            .frames
            .iter()
            .zip(vectors)
            .map(|(frame, vector)| {
                let laboratory = [1.0, vector[0], vector[2], vector[1]];
                std::array::from_fn(|column| {
                    (0..4)
                        .map(|row| frame[row * 4 + column] * laboratory[row])
                        .sum()
                })
            })
            .collect();
        let value: f64 = self
            .terms
            .iter()
            .map(|(key, coefficient)| {
                coefficient
                    * overlaps
                        .iter()
                        .enumerate()
                        .map(|(site, overlap)| overlap[label(key, site)])
                        .product::<f64>()
            })
            .sum();
        if !value.is_finite() {
            return Err(Error::Runtime("adaptive expectation overflowed".into()));
        }
        Ok(value)
    }
}
