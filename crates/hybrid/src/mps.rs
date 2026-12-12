//! Plain-Rust matrix-product-state representation and boundary-environment
//! precompute, shared by every Pauli term in a hybrid expectation-value call.
//!
//! This crate uses one index convention. Every boundary/environment
//! vector (`Environments::l[k]`, `Environments::r[k]`, and the running
//! accumulator in `apply_transfer`) is a flattened `bond x bond` matrix
//! indexed `[ket_index * bond + bra_index]`. The ket index always contracts
//! against an un-conjugated tensor entry, the bra index against a conjugated one
//!

use ndarray::ArrayView2;
use num_complex::Complex64;

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
const ONE: Complex64 = Complex64::new(1.0, 0.0);

/// One MPS site tensor, row-major over `(left_bond, physical, right_bond)`.
#[derive(Clone)]
pub struct MpsTensor {
    data: Vec<Complex64>,
    chi_l: usize,
    phys: usize,
    chi_r: usize,
}

impl MpsTensor {
    /// Builds a tensor from flat row-major data.
    ///
    /// # Panics
    ///
    /// Panics if the dimensions overflow `usize`, or if `data.len()` is not
    /// `chi_l * phys * chi_r`.
    pub fn new(data: Vec<Complex64>, chi_l: usize, phys: usize, chi_r: usize) -> Self {
        assert_eq!(
            data.len(),
            chi_l
                .checked_mul(phys)
                .and_then(|size| size.checked_mul(chi_r))
                .expect("MpsTensor dimensions overflow usize"),
            "MpsTensor data length mismatch"
        );
        MpsTensor {
            data,
            chi_l,
            phys,
            chi_r,
        }
    }

    /// The entry at left bond `l`, physical index `s` and right bond `r`.
    /// The caller must keep each index below its corresponding dimension.
    ///
    /// # Panics
    ///
    /// Panics if the computed flat index is outside the stored data.
    #[inline]
    pub fn at(&self, l: usize, s: usize, r: usize) -> Complex64 {
        self.data[(l * self.phys() + s) * self.chi_r() + r]
    }

    /// Dimension of the left bond.
    #[inline]
    pub fn chi_l(&self) -> usize {
        self.chi_l
    }

    /// Dimension of the physical index.
    #[inline]
    pub fn phys(&self) -> usize {
        self.phys
    }

    /// Dimension of the right bond.
    #[inline]
    pub fn chi_r(&self) -> usize {
        self.chi_r
    }

    /// The tensor's raw flat data, `(left_bond, physical, right_bond)`
    /// row-major
    #[inline]
    fn data(&self) -> &[Complex64] {
        &self.data
    }
}

/// An open-boundary MPS has `n_sites` tensors.
///
/// The boundary bonds satisfy `chi_l[0] == chi_r[n_sites - 1] == 1`, and
/// adjacent bond dimensions agree. Every site has the same physical dimension
/// `local_dim` (2 for qubits, 4 for a Z4 qudit).
pub struct Mps {
    tensors: Vec<MpsTensor>,
    n_sites: usize,
    local_dim: usize,
}

impl Mps {
    /// Builds an MPS from site tensors and checks the bond structure.
    ///
    /// # Errors
    ///
    /// Returns a message if `tensors` is empty, if a boundary bond is not 1,
    /// if a physical dimension is zero or differs between sites, or if two
    /// adjacent bond dimensions differ.
    pub fn new(tensors: Vec<MpsTensor>) -> Result<Self, String> {
        let n_sites = tensors.len();
        if n_sites == 0 {
            return Err("Mps must have at least one site".to_string());
        }
        if tensors[0].chi_l() != 1 {
            return Err(format!(
                "left boundary bond must be 1, got {}",
                tensors[0].chi_l()
            ));
        }
        if tensors[n_sites - 1].chi_r() != 1 {
            return Err(format!(
                "right boundary bond must be 1, got {}",
                tensors[n_sites - 1].chi_r()
            ));
        }
        let local_dim = tensors[0].phys();
        if local_dim == 0 {
            return Err("physical dimension must be at least 1".to_string());
        }
        for k in 0..n_sites {
            if tensors[k].phys() != local_dim {
                return Err(format!(
                    "site {k} has physical dimension {}, expected {local_dim}",
                    tensors[k].phys()
                ));
            }
            if k + 1 < n_sites && tensors[k].chi_r() != tensors[k + 1].chi_l() {
                return Err(format!(
                    "bond mismatch between site {k} (chi_r={}) and site {} (chi_l={})",
                    tensors[k].chi_r(),
                    k + 1,
                    tensors[k + 1].chi_l()
                ));
            }
        }
        Ok(Mps {
            tensors,
            n_sites,
            local_dim,
        })
    }

    /// Site tensors in order from the left end.
    #[inline]
    pub fn tensors(&self) -> &[MpsTensor] {
        &self.tensors
    }

    /// Number of sites, equal to `tensors().len()`.
    #[inline]
    pub fn n_sites(&self) -> usize {
        self.n_sites
    }

    /// Physical dimension that every site shares.
    #[inline]
    pub fn local_dim(&self) -> usize {
        self.local_dim
    }
}

/// Precomputed left/right boundary environments, one per site plus one at
/// each open end.
pub struct Environments {
    /// Left environments. Entry `k` covers sites `0..k`.
    pub l: Vec<Vec<Complex64>>,
    /// Right environments. Entry `k` covers sites `k..n_sites`.
    pub r: Vec<Vec<Complex64>>,
}

/// Applies one site's bra-ket transfer step to a running left-to-right
/// environment, optionally sandwiching the physical index with a
/// `phys x phys` operator.
///
/// Store the operator in a flat row-major slice. Entry `[sigma * phys +
/// sigma_p]` is `<sigma|O|sigma_p>`.
///
/// # Panics
///
/// Panics if `bond_in` differs from `tensor.chi_l()`, if `current` does not
/// hold `bond_in * bond_in` entries, or if `op` holds fewer than
/// `phys * phys` entries.
#[allow(
    clippy::needless_range_loop,
    reason = "the loops index v, o and the tensor with computed offsets, and an iterator form hides that arithmetic"
)]
pub fn apply_transfer(
    current: &[Complex64],
    bond_in: usize,
    tensor: &MpsTensor,
    op: Option<&[Complex64]>,
) -> Vec<Complex64> {
    assert_eq!(
        bond_in,
        tensor.chi_l(),
        "bond_in must equal the tensor's chi_l"
    );
    let phys = tensor.phys();
    let bond_out = tensor.chi_r();

    let current_mat = ArrayView2::from_shape((bond_in, bond_in), current)
        .expect("the environment holds bond_in x bond_in entries");

    let a_eff_owned: Vec<Complex64>;
    let a_eff_slice: &[Complex64] = match op {
        Some(o) => {
            let mut v = vec![ZERO; bond_in * phys * bond_out];
            for l in 0..bond_in {
                for sigma in 0..phys {
                    for a in 0..bond_out {
                        let mut acc = ZERO;
                        for sigma_p in 0..phys {
                            acc += tensor.at(l, sigma_p, a) * o[sigma * phys + sigma_p];
                        }
                        v[(l * phys + sigma) * bond_out + a] = acc;
                    }
                }
            }
            a_eff_owned = v;
            &a_eff_owned
        }
        None => tensor.data(),
    };
    let a_eff_mat = ArrayView2::from_shape((bond_in, phys * bond_out), a_eff_slice)
        .expect("the effective tensor holds bond_in x (phys * bond_out) entries");

    let tmp = current_mat.t().dot(&a_eff_mat);
    let tmp_slice = tmp.as_slice().expect("dot() result is contiguous");

    let tmp_reshaped = ArrayView2::from_shape((bond_in * phys, bond_out), tmp_slice)
        .expect("the product keeps the entry count of the tensor");

    let a_conj: Vec<Complex64> = tensor.data().iter().map(|c| c.conj()).collect();
    let a_conj_mat = ArrayView2::from_shape((bond_in * phys, bond_out), &a_conj)
        .expect("the tensor holds (chi_l * phys) x chi_r entries");

    let out = tmp_reshaped.t().dot(&a_conj_mat);
    out.as_slice().expect("dot() result is contiguous").to_vec()
}

fn apply_transfer_reverse(
    next: &[Complex64],
    bond_out: usize,
    tensor: &MpsTensor,
) -> Vec<Complex64> {
    let phys = tensor.phys();
    let bond_in = tensor.chi_l();

    let a_mat = ArrayView2::from_shape((bond_in * phys, bond_out), tensor.data())
        .expect("the tensor holds (chi_l * phys) x chi_r entries");
    let next_mat = ArrayView2::from_shape((bond_out, bond_out), next)
        .expect("the environment holds bond_out x bond_out entries");

    let tmp = a_mat.dot(&next_mat);
    let tmp_slice = tmp.as_slice().expect("dot() result is contiguous");

    let tmp_reshaped = ArrayView2::from_shape((bond_in, phys * bond_out), tmp_slice)
        .expect("the product keeps the entry count of the tensor");

    let a_conj: Vec<Complex64> = tensor.data().iter().map(|c| c.conj()).collect();
    let a_conj_mat = ArrayView2::from_shape((bond_in, phys * bond_out), &a_conj)
        .expect("the tensor holds chi_l x (phys * chi_r) entries");

    let out = tmp_reshaped.dot(&a_conj_mat.t());
    out.as_slice().expect("dot() result is contiguous").to_vec()
}

/// Builds the left and right boundary environments for `mps`.
///
/// The cost grows linearly with `n_sites`.
pub fn build_environments(mps: &Mps) -> Environments {
    let n = mps.n_sites();

    let mut l = Vec::with_capacity(n + 1);
    l.push(vec![ONE]);
    for k in 0..n {
        let bond_in = mps.tensors()[k].chi_l();
        let next = apply_transfer(&l[k], bond_in, &mps.tensors()[k], None);
        l.push(next);
    }

    let mut r: Vec<Vec<Complex64>> = vec![Vec::new(); n + 1];
    r[n] = vec![ONE];
    for k in (0..n).rev() {
        let bond_out = mps.tensors()[k].chi_r();
        r[k] = apply_transfer_reverse(&r[k + 1], bond_out, &mps.tensors()[k]);
    }

    Environments { l, r }
}

/// \(\langle\Psi|\Psi\rangle\), read off the fully-contracted left environment.
pub fn norm_squared(env: &Environments) -> Complex64 {
    env.l[env.l.len() - 1][0]
}

#[cfg(test)]
#[path = "../tests/unit/mps.rs"]
pub(crate) mod tests;
