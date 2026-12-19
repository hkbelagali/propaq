//! Compile the standalone streamer macro with an existing storage codec.

#![cfg(feature = "builtin")]

use propaq_python::builtin::pauli::string::{PauliCodec, PauliString};

propaq_python::define_basis_streamer!(PauliCodec, PauliString, TestStreamer);

#[test]
fn the_streamer_class_exists() {
    assert!(std::mem::size_of::<TestStreamer>() > 0);
}
