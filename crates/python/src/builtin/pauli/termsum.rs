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
    add_doc: "Add a Pauli string with a coefficient to the sum.",
    item_doc: "Return a list of Pauli string and coefficient pairs.",
    sum_doc: "Load a `PauliTermSum` from a gzip-compressed binary file.",
    file_item_doc: "Add all Pauli strings of a term file to this sum, one term at a time.",
    streamer_doc: "The `PauliTermStreamer` supplies the terms of an open file.",
    termsum_docs: {
        /// A mutable sum of Pauli strings with real coefficients.
    },
}
