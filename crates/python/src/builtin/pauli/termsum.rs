//!
//! The Pauli term sum and term streamer. The classes come from
//! `propaq_python::define_basis_module!`. The shared bindings own the Python logic.
//!

use super::string::{PauliCodec, PauliString};

crate::define_basis_module! {
    codec: PauliCodec,
    term: PauliString,
    coeff: f64,
    termsum: PauliTermSum,
    streamer: PauliTermStreamer,
    streamer_repr: "PauliTermStreamer",
    add_doc: "Add *coeff* x *term* to the sum, accumulating if the monomial is already present.",
    item_doc: "monomial",
    sum_doc: "PauliTermSum",
    file_item_doc: "strings",
    streamer_doc: "PauliTermStreamer",
    termsum_docs: {
        /// A mutable, weighted sum of Pauli strings with real coefficients.
        ///
        /// Arguments:
        ///     terms: Optional initial mapping of PauliString to real coefficient.
        ///     dtype: Coefficient precision, "float64" (default) or "float32".
    },
}
