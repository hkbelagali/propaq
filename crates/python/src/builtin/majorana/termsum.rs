//!
//! The Majorana term sum and term streamer. The classes come from
//! `propaq_python::define_basis_module!`. The shared bindings own the Python logic.
//!

use super::monomial::{MajoranaCodec, MajoranaMonomial};

crate::define_basis_module! {
    codec: MajoranaCodec,
    term: MajoranaMonomial,
    coeff: f64,
    termsum: MajoranaTermSum,
    streamer: MajoranaTermStreamer,
    streamer_repr: "MajoranaTermStreamer",
    add_doc: "Add *coeff* * *term* to the sum, accumulating if the monomial is already present.",
    item_doc: "monomial",
    sum_doc: "MajoranaTermSum",
    file_item_doc: "monomials",
    streamer_doc: "MajoranaTermStreamer",
    termsum_docs: {
        /// A mutable, weighted sum of Majorana monomials with real coefficients.
        ///
        /// Arguments:
        ///     terms: Optional initial mapping of MajoranaMonomial to real coefficient.
        ///     dtype: Coefficient precision, "float64" (default) or "float32".
    },
}
