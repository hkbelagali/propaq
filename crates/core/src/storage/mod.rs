//! Term storage. It holds the key index, the transposed index and the sparse
//! row formats.

pub mod inverted_index;
pub mod operator_index;
pub(crate) mod overflow;
pub mod sparse;
pub mod terms;
