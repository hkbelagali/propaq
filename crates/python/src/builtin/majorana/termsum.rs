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
    add_doc: "Add a Majorana monomial with a coefficient to the sum.",
    item_doc: "Return a list of Majorana monomial and coefficient pairs.",
    sum_doc: "Load a `MajoranaTermSum` from a gzip-compressed binary file.",
    file_item_doc: "Add all Majorana monomials of a term file to this sum, one term at a time.",
    streamer_doc: "The `MajoranaTermStreamer` supplies the terms of an open file.",
    termsum_docs: {
        /// A mutable sum of Majorana monomials with real coefficients.
    },
}
