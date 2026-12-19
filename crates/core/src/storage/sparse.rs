//!
//! Sparse storage for a term's keys. This architecture
//! is adopted from monoprop [1]
//!
//! [1]: https://github.com/Algorithmiq/monoprop
//!
//! Copyright and license from [1].
//!
//! Copyright 2026 Algorithmiq
//!
//! Licensed under the Apache License, Version 2.0 (the "License");
//! you may not use this file except in compliance with the License.
//! You may obtain a copy of the License at
//!
//! <http://www.apache.org/licenses/LICENSE-2.0>
//!
//! Unless required by applicable law or agreed to in writing, software
//! distributed under the License is distributed on an "AS IS" BASIS,
//! WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
//! See the License for the specific language governing permissions and
//! limitations under the License.

use crate::error::{Error, Result};

/// One set bit of a term key, encoded as `plane * stride * 64 + word * 64 + bit`.
pub type Position = u32;

/// Largest `2 * stride * 64` a `Position` can address.
const MAX_SPAN: usize = Position::MAX as usize + 1;

/// Encodes `planes` as ascending positions appended to `out`.
pub fn encode_planes_into(planes: [&[u64]; 2], plane_span: usize, out: &mut Vec<Position>) {
    for (plane, words) in planes.into_iter().enumerate() {
        let base = plane * plane_span;
        for (word, &bits) in words.iter().enumerate() {
            let mut b = bits;
            while b != 0 {
                let bit = b.trailing_zeros() as usize;
                out.push((base + word * 64 + bit) as Position);
                b &= b - 1;
            }
        }
    }
}

/// Decodes ascending `row` positions into the two zero-filled word planes `out`.
pub fn decode_row_into(row: &[Position], plane_span: usize, out: [&mut [u64]; 2]) {
    out[0].fill(0);
    out[1].fill(0);
    for &pos in row {
        let pos = pos as usize;
        let (plane, local) = if pos >= plane_span {
            (1usize, pos - plane_span)
        } else {
            (0usize, pos)
        };
        out[plane][local >> 6] |= 1u64 << (local & 63);
    }
}

/// Number of distinct values in the union of `a` and `b - shift`.
pub fn shifted_union_count(a: &[Position], b: &[Position], shift: usize) -> u32 {
    let shift = shift as Position;
    let (mut i, mut j, mut n) = (0usize, 0usize, 0u32);
    while i < a.len() && j < b.len() {
        let y = b[j] - shift;
        match a[i].cmp(&y) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                i += 1;
                j += 1;
            }
        }
        n += 1;
    }
    n + (a.len() - i) as u32 + (b.len() - j) as u32
}

/// An append-friendly store of sparse term keys, one row per term.
pub struct SparseRows {
    row_offsets: Vec<usize>,
    positions: Vec<Position>,
    stride: usize,
    plane_span: usize,
}

impl SparseRows {
    /// Creates an empty store for terms of `stride` words per plane.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Value`] if `stride` is so large that the term width
    /// overflows `usize` or exceeds the sparse position representation.
    pub fn new(stride: usize) -> Result<Self> {
        let oversized = || {
            Error::Value(format!(
                "term width of {stride} words per plane exceeds the sparse position representation"
            ))
        };
        let plane_span = stride.checked_mul(64).ok_or_else(oversized)?;
        let span = plane_span.checked_mul(2).ok_or_else(oversized)?;
        if span > MAX_SPAN {
            return Err(oversized());
        }
        Ok(SparseRows {
            row_offsets: vec![0],
            positions: Vec::new(),
            stride,
            plane_span,
        })
    }

    /// Number of `u64` words per plane a decoded row occupies.
    #[inline]
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// Position offset between plane 0 and plane 1 (`stride * 64`).
    #[inline]
    pub fn plane_span(&self) -> usize {
        self.plane_span
    }

    /// Number of stored rows.
    #[inline]
    pub fn len(&self) -> usize {
        self.row_offsets.len() - 1
    }

    /// True if no rows are stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Row `i`'s ascending positions.
    #[inline]
    pub fn row(&self, i: usize) -> &[Position] {
        &self.positions[self.row_offsets[i]..self.row_offsets[i + 1]]
    }

    /// Drops every row without releasing capacity.
    pub fn clear(&mut self) {
        self.row_offsets.truncate(1);
        self.positions.clear();
    }

    /// Appends one row encoded from its two word planes.
    pub fn push_planes(&mut self, planes: [&[u64]; 2]) {
        debug_assert!(planes[0].len() <= self.stride && planes[1].len() <= self.stride);
        encode_planes_into(planes, self.plane_span, &mut self.positions);
        self.row_offsets.push(self.positions.len());
    }

    /// Appends one row from an already-ascending position slice.
    pub fn push_row(&mut self, row: &[Position]) {
        debug_assert!(
            row.windows(2).all(|w| w[0] < w[1]),
            "sparse row positions must be strictly ascending"
        );
        self.positions.extend_from_slice(row);
        self.row_offsets.push(self.positions.len());
    }

    /// Decodes row `i` into the two word planes `out`, each `stride` words long.
    pub fn decode_into(&self, i: usize, out: [&mut [u64]; 2]) {
        decode_row_into(self.row(i), self.plane_span, out);
    }

    /// Bytes of resident key storage for offsets and positions, excluding scratch.
    pub fn memory_bytes(&self) -> usize {
        self.row_offsets.capacity() * std::mem::size_of::<usize>()
            + self.positions.capacity() * std::mem::size_of::<Position>()
    }
}

impl Clone for SparseRows {
    fn clone(&self) -> Self {
        SparseRows {
            row_offsets: self.row_offsets.clone(),
            positions: self.positions.clone(),
            stride: self.stride,
            plane_span: self.plane_span,
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/storage/sparse.rs"]
mod tests;
