"""Interacting Dirac propagation with an exact particle-number cutoff."""

from math import isclose

from propaq import Circuit, Dirac, Propagator, Rotation, WeightTruncator


def main() -> None:
    """Compare unrestricted and particle-truncated two-particle propagation."""
    n_units = 4
    state = 0b0011
    observable = Dirac(3, n_units=n_units) + 0.3 * Dirac(3 << 6, n_units=n_units)
    circuit = Circuit(
        [
            Rotation(Dirac(36, n_units=n_units), 0.7),
            Rotation(Dirac(15, n_units=n_units), 0.9),
            Rotation(Dirac(165, n_units=n_units), 0.4),
        ]
    )
    exact = Propagator(basis=Dirac, n_threads=2, pin_threads=False)
    bounded = Propagator(
        basis=Dirac,
        truncation=WeightTruncator(state.bit_count()),
        n_threads=2,
        pin_threads=False,
    )
    reference = exact.expectation_value(observable, circuit, initial_state=state)
    result = bounded.expectation_value(observable, circuit, initial_state=state)
    assert isclose(reference.expectation_value, result.expectation_value, abs_tol=1e-12)
    print(f"Unrestricted expectation: {reference.expectation_value:.12f}")
    print(f"Particle-cutoff expectation: {result.expectation_value:.12f}")
    print(f"Final terms: {reference.n_terms[-1]} unrestricted, {result.n_terms[-1]} with cutoff")


if __name__ == "__main__":
    main()
