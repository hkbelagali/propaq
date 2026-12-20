//!
//! Store terms as sparse lists and a parallel coefficient column
//!

use crate::algebra::coeff::CoeffRepr;
use crate::error::Result;
use crate::storage::sparse;

pub use crate::storage::sparse::{Position, SparseRows};

/// Splits a row into its plane-0 and plane-1 position slices.
#[inline]
pub fn split_planes(row: &[Position], plane_span: usize) -> (&[Position], &[Position]) {
    row.split_at(row.partition_point(|&p| (p as usize) < plane_span))
}

/// What a `TermSum` needs from a term type to store and read it.
///
/// The trait covers storage only. It converts a term to and from its word
/// planes and it gives the weight of a stored row. The algebra (commutation,
/// product, trace) lives in the traced `Basis<W>` programs.
pub trait TermBasis: Send + Sync + 'static {
    /// Decoded term type for this storage layout.
    type Term: Clone + Send + Sync;

    /// Words per plane for a term sum of `n_units` units.
    fn stride_words(n_units: usize) -> usize {
        let width = n_units.next_power_of_two().max(1);
        width.div_ceil(64)
    }

    /// Reconstructs the owned `Self::Term` from its word planes.
    fn term_from_planes(term: [&[u64]; 2], n_units: usize) -> Self::Term;

    /// Writes `term`'s word planes into `out`.
    fn term_into_planes(term: &Self::Term, n_units: usize, out: [&mut [u64]; 2]);

    /// The weight of a term given as a sparse row.
    fn weight_sparse(row: &[Position], plane_span: usize, _n_units: usize) -> u32 {
        let (p0, p1) = split_planes(row, plane_span);
        sparse::shifted_union_count(p0, p1, plane_span)
    }
}

/// Structure-of-Arrays storage for a sum of terms.
pub struct TermSum<C: CoeffRepr> {
    /// Sparse, row-major term keys.
    rows: SparseRows,

    /// Per-row coefficients, parallel to `rows`.
    pub coeffs: Vec<C>,

    /// Number of `u64` words one decoded row occupies per plane.
    pub stride: usize,
    /// Number of qubits (Pauli) or modes (Majorana) this term sum's rows are sized for.
    pub n_units: usize,
}

impl<C: CoeffRepr> TermSum<C> {
    /// Creates an empty term sum sized for `n_units` qubits/modes at the given `stride`
    ///
    /// # Errors
    ///
    /// Returns [`Error::Value`](crate::error::Error::Value) if `stride` exceeds the sparse position
    /// representation. See [`SparseRows::new`].
    pub fn new(n_units: usize, stride: usize) -> Result<Self> {
        Ok(TermSum {
            rows: SparseRows::new(stride)?,
            coeffs: Vec::new(),
            stride,
            n_units,
        })
    }

    /// Number of live rows.
    #[inline]
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// True if there are no live rows.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// The sparse key rows.
    #[inline]
    pub fn rows(&self) -> &SparseRows {
        &self.rows
    }

    /// Row `i`'s ascending set-bit positions.
    #[inline]
    pub fn row_positions(&self, i: usize) -> &[Position] {
        self.rows.row(i)
    }

    /// Position offset between the two algebra planes (`stride * 64`).
    #[inline]
    pub fn plane_span(&self) -> usize {
        self.rows.plane_span()
    }

    /// Row `i`'s coefficient.
    #[inline]
    pub fn coeff(&self, i: usize) -> &C {
        &self.coeffs[i]
    }

    /// Decodes row `i` into `buf` and returns its two word planes.
    pub fn decode_row<'a>(&self, i: usize, buf: &'a mut [u64]) -> [&'a [u64]; 2] {
        let stride = self.stride;
        assert!(
            buf.len() >= 2 * stride,
            "decode buffer must hold both planes"
        );
        let (a, rest) = buf.split_at_mut(stride);
        let (b, _) = rest.split_at_mut(stride);
        self.rows.decode_into(i, [&mut *a, &mut *b]);
        [&*a, &*b]
    }

    /// Appends one new row with the given word planes and coefficient, growing capacity if
    /// needed.
    pub fn push(&mut self, term_planes: [&[u64]; 2], coeff: C) {
        self.coeffs.push(coeff);
        self.rows.push_planes(term_planes);
    }

    /// Appends one new row from an ascending position list.
    pub fn push_positions(&mut self, positions: &[Position], coeff: C) {
        self.coeffs.push(coeff);
        self.rows.push_row(positions);
    }

    /// Truncates to zero live rows. Does not shrink or clear coefficient capacity.
    pub fn clear(&mut self) {
        self.rows.clear();
        self.coeffs.clear();
    }

    /// Bytes occupied by the resident sparse term keys.
    ///
    /// Excludes coefficients and merge metadata.
    pub fn sparse_key_bytes(&self) -> usize {
        self.rows.memory_bytes()
    }

    /// Deep-copies the live rows into a fresh term sum
    pub fn copy(&self) -> Self
    where
        C: Clone,
    {
        TermSum {
            rows: self.rows.clone(),
            coeffs: self.coeffs[..self.len()].to_vec(),
            stride: self.stride,
            n_units: self.n_units,
        }
    }

    /// Maps every live row's coefficient through `f`
    pub fn map_coeffs<C2: CoeffRepr>(&self, f: impl Fn(&C) -> C2) -> TermSum<C2> {
        TermSum {
            rows: self.rows.clone(),
            coeffs: self.coeffs[..self.len()].iter().map(f).collect(),
            stride: self.stride,
            n_units: self.n_units,
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/storage/store.rs"]
mod tests;
