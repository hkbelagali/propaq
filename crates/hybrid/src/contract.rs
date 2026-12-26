//! Per-term window contraction and the parallel weighted sum across an
//! entire sum of terms.
//!
//! The contraction does not know the basis. The basis gives one matrix for
//! each unit label (a `LocalTable`). A unit label is the `bits_per_unit`
//! bits of one unit of a term key. Label 0 must be the identity.

use num_complex::Complex64;
use rayon::prelude::*;

use crate::mps::{apply_transfer, Environments, Mps};

const ZERO: Complex64 = Complex64::new(0.0, 0.0);

/// Chunk-size floor below which the per-row loop runs serially
const PAR_MIN_LEN: usize = 512;

/// A term site has a unit index and a label.
pub type Site = (usize, u32);

/// The contraction accepts label tables with 8 bits per unit.
pub const MAX_LABELS: usize = 256;

/// One `dim x dim` matrix for each unit label, row-major.
/// Entry `[label][sigma * dim + sigma_p]` is `<sigma|M_label|sigma_p>`.
#[derive(Clone, Debug, PartialEq)]
pub struct LocalTable {
    dim: usize,
    n_labels: usize,
    data: Vec<Complex64>,
}

impl LocalTable {
    /// Builds a table from flat data of length `n_labels * dim * dim`.
    ///
    /// # Errors
    ///
    /// Returns a message if `dim` is zero, if the data length is not a
    /// nonzero multiple of `dim * dim`, if there are more than
    /// `MAX_LABELS` labels, or if the matrix of label 0 is not the identity.
    pub fn new(dim: usize, data: Vec<Complex64>) -> Result<Self, String> {
        if dim == 0 {
            return Err("local dimension must be at least 1".to_string());
        }
        let block = dim
            .checked_mul(dim)
            .ok_or("local dimension squared overflows usize")?;
        if data.is_empty() || !data.len().is_multiple_of(block) {
            return Err(format!(
                "local table has {} entries, not a multiple of dim^2 = {block}",
                data.len()
            ));
        }
        let n_labels = data.len() / block;
        if n_labels > MAX_LABELS {
            return Err(format!(
                "local table has {n_labels} labels, at most {MAX_LABELS} are allowed"
            ));
        }
        let table = LocalTable {
            dim,
            n_labels,
            data,
        };
        // Label 0 must be the identity because the contraction skips those units.
        for s in 0..dim {
            for sp in 0..dim {
                let want = if s == sp {
                    Complex64::new(1.0, 0.0)
                } else {
                    ZERO
                };
                if table.matrix(0)[s * dim + sp] != want {
                    return Err("local matrix of label 0 must be the identity".to_string());
                }
            }
        }
        Ok(table)
    }

    /// The qubit table of the Pauli basis. Label bit 0 is x, bit 1 is z.
    /// Label values are 0 for I, 1 for X, 2 for Z, and 3 for Y. Y is the Hermitian `i^(x z) X^x Z^z`.
    pub fn pauli() -> Self {
        let z = ZERO;
        let o = Complex64::new(1.0, 0.0);
        let i = Complex64::new(0.0, 1.0);
        let data = vec![
            o, z, z, o, // I
            z, o, o, z, // X
            o, z, z, -o, // Z
            z, -i, i, z, // Y
        ];
        LocalTable::new(2, data).expect("the Pauli table is valid")
    }

    /// The physical dimension of one unit.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Number of labels in the table.
    pub fn n_labels(&self) -> usize {
        self.n_labels
    }

    /// The matrix of `label`, flat row-major.
    ///
    /// # Panics
    ///
    /// Panics if `label` is not below [`Self::n_labels`].
    #[inline]
    pub fn matrix(&self, label: u32) -> &[Complex64] {
        let block = self.dim * self.dim;
        let k = label as usize;
        &self.data[k * block..(k + 1) * block]
    }
}

/// Decodes the nonzero units of a raw-word key.
///
/// Unit `u` owns the bits `u * bits .. (u + 1) * bits`. Labels can cross word boundaries.
///
/// # Panics
///
/// Panics if `bits` is zero.
pub fn decode_word_sites(words: &[u64], bits: usize, n_units: usize) -> Vec<Site> {
    assert!(bits != 0, "bits must be nonzero");
    let mask: u64 = if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    if !64usize.is_multiple_of(bits) {
        let mut sites = Vec::new();
        for unit in 0..n_units {
            let (word_index, shift) = (unit * bits / 64, unit * bits % 64);
            let Some(word) = words.get(word_index) else {
                break;
            };
            let mut label = word >> shift;
            if shift + bits > 64 {
                if let Some(next) = words.get(word_index + 1) {
                    label |= next << (64 - shift);
                }
            }
            let label = label & mask;
            if label != 0 {
                sites.push((unit, label as u32));
            }
        }
        return sites;
    }
    let per_word = 64 / bits;
    let mut sites = Vec::new();
    for (wi, &word) in words.iter().enumerate() {
        let mut rest = word;
        while rest != 0 {
            let unit_in_word = rest.trailing_zeros() as usize / bits;
            let shift = unit_in_word * bits;
            let label = (rest >> shift) & mask;
            rest &= !(mask << shift);
            let unit = wi * per_word + unit_in_word;
            if unit < n_units {
                sites.push((unit, label as u32));
            }
        }
    }
    sites
}

/// \(\langle\Psi|P|\Psi\rangle\) for a single term. `sites` holds the
/// nonidentity units in increasing order.
///
/// # Panics
///
/// Panics if a site lies beyond the MPS, if `env` was not built from `mps`, or
/// if a label is not below `table.n_labels()`.
pub fn window_expectation(
    mps: &Mps,
    env: &Environments,
    table: &LocalTable,
    sites: &[Site],
) -> Complex64 {
    if sites.is_empty() {
        return env.l[env.l.len() - 1][0];
    }
    let s_min = sites[0].0;
    let s_max = sites[sites.len() - 1].0;

    let mut current = env.l[s_min].clone();
    let mut idx = 0;
    for (k, tensor) in mps.tensors().iter().enumerate().take(s_max + 1).skip(s_min) {
        let op = if idx < sites.len() && sites[idx].0 == k {
            let m = table.matrix(sites[idx].1);
            idx += 1;
            Some(m)
        } else {
            None
        };
        let bond_in = tensor.chi_l();
        current = apply_transfer(&current, bond_in, tensor, op);
    }

    let r = &env.r[s_max + 1];
    current.iter().zip(r.iter()).map(|(a, b)| a * b).sum()
}

/// Sums `row(i)` over `0..n`, in parallel when `n` is large.
fn parallel_sum(n: usize, row: impl Fn(usize) -> Complex64 + Sync + Send) -> Complex64 {
    if n >= PAR_MIN_LEN {
        (0..n)
            .into_par_iter()
            .fold(|| ZERO, |acc, i| acc + row(i))
            .reduce(|| ZERO, |a, b| a + b)
    } else {
        (0..n).map(row).fold(ZERO, |a, b| a + b)
    }
}

/// Checks that the table and the MPS agree on the unit dimension.
///
/// # Errors
///
/// Returns a message if the two physical dimensions differ.
pub fn check_dims(mps: &Mps, table: &LocalTable) -> Result<(), String> {
    if mps.local_dim() != table.dim() {
        return Err(format!(
            "the MPS has physical dimension {} but the basis has local dimension {}",
            mps.local_dim(),
            table.dim()
        ));
    }
    Ok(())
}

/// \(\sum_i c_i \langle\Psi|P_i|\Psi\rangle\) over terms in raw words. Row `i` is
/// `words[i * stride .. (i + 1) * stride]` with `bits` bits per unit.
///
/// # Panics
///
/// Panics if `words` holds fewer than `coeffs.len() * stride` words, if `bits`
/// is zero, or under the conditions of `window_expectation`.
pub fn hybrid_expectation_sum(
    mps: &Mps,
    env: &Environments,
    table: &LocalTable,
    words: &[u64],
    stride: usize,
    bits: usize,
    coeffs: &[Complex64],
) -> Complex64 {
    parallel_sum(coeffs.len(), |i| {
        let row = &words[i * stride..(i + 1) * stride];
        let sites = decode_word_sites(row, bits, mps.n_sites());
        window_expectation(mps, env, table, &sites) * coeffs[i]
    })
}

#[cfg(test)]
#[path = "../tests/unit/contract.rs"]
mod tests;
