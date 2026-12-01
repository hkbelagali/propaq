//!
//! The Pauli term sum, propagator and term streamer. The classes come from
//! `propaq_python::define_basis_module!`. The shared bindings own the Python logic.
//!

use super::string::{PauliCodec, PauliString};

crate::define_basis_module! {
    codec: PauliCodec,
    term: PauliString,
    coeff: f64,
    propagator: PauliPropagator,
    termsum: PauliTermSum,
    streamer: PauliTermStreamer,
    streamer_repr: "PauliTermStreamer",
    state_doc: "     initial_state: Computational basis reference state as a bitstring integer.",
    obs_doc: "Pauli observable",
    circuit_doc: "PauliCircuit",
    add_doc: "Add *coeff* x *term* to the sum, accumulating if the monomial is already present.",
    item_doc: "monomial",
    sum_doc: "PauliTermSum",
    file_item_doc: "strings",
    streamer_doc: "PauliTermStreamer",
    propagator_docs: {
        /// Back-propagates Pauli observables through quantum circuits in the Heisenberg picture.
        ///
        /// Arguments:
        ///     noise: Optional noise model (UniformNoiseModel, GateNoiseModel, or custom).
        ///     truncation: A list of truncators (WeightTruncator, CoefficientTruncator, TermBudget), a single such
        ///         truncator, a legacy TruncationPolicy (decomposed), or None. The
        ///         symbolic-only FrequencyTruncator is rejected.
        ///     n_threads: Number of worker threads. Defaults to the system thread count.
        ///     logger: Optional Logger for verbose JSON Lines event logging.
        ///     pin_threads: Bind each worker to its own CPU.
        ///     progress_bar: Draw a tqdm bar over the gate loop.
        ///     progress_every: Gates between progress bar ticks. Defaults to 1.
    },
    termsum_docs: {
        /// A mutable, weighted sum of Pauli strings with real coefficients.
        ///
        /// Arguments:
        ///     terms: Optional initial mapping of PauliString to real coefficient.
        ///     dtype: Coefficient precision, "float64" (default) or "float32".
    },
}
