//!
//! The Majorana term sum, propagator and term streamer. The classes come from
//! `propaq_python::define_basis_module!`. The shared bindings own the Python logic.
//!

use super::monomial::{MajoranaCodec, MajoranaMonomial};

crate::define_basis_module! {
    codec: MajoranaCodec,
    term: MajoranaMonomial,
    coeff: f64,
    propagator: MajoranaPropagator,
    termsum: MajoranaTermSum,
    streamer: MajoranaTermStreamer,
    streamer_repr: "MajoranaTermStreamer",
    state_doc: "     initial_state: Fock state as a bitstring integer.",
    obs_doc: "Majorana observable",
    circuit_doc: "MajoranaCircuit",
    add_doc: "Add *coeff* * *term* to the sum, accumulating if the monomial is already present.",
    item_doc: "monomial",
    sum_doc: "MajoranaTermSum",
    file_item_doc: "monomials",
    streamer_doc: "MajoranaTermStreamer",
    propagator_docs: {
        /// Back-propagates Majorana observables through quantum circuits in the Heisenberg picture.
        ///
        /// Arguments:
        ///     noise: Optional noise model (UniformNoiseModel, GateNoiseModel, or custom).
        ///     truncation: A list of truncators
        ///         (WeightTruncator, CoefficientTruncator, TermBudget), a single such
        ///         truncator, a legacy TruncationPolicy (decomposed), or None. The
        ///         symbolic-only FrequencyTruncator is rejected.
        ///     n_threads: Number of worker threads. Defaults to the system thread count.
        ///     logger: Optional Logger for verbose JSON Lines event logging.
        ///     pin_threads: Bind each worker to its own CPU.
        ///     progress_bar: Draw a tqdm bar over the gate loop.
        ///     progress_every: Gates between progress bar ticks. Defaults to 1.
        ///
    },
    termsum_docs: {
        /// A mutable, weighted sum of Majorana monomials with real coefficients.
        ///
        /// Arguments:
        ///     terms: Optional initial mapping of MajoranaMonomial to real coefficient.
        ///     dtype: Coefficient precision, "float64" (default) or "float32".
    },
}
