"""
Noise hooks see the same basis identities through native and compiled APIs.
"""

import pytest

from propaq import BitMask, Circuit, Dirac, Majorana, Pauli, Propagator, SurrogatePropagator


@pytest.mark.parametrize(
    "basis, key, expected_kind", [(Pauli, 2, 0), (Majorana, 3, 1), (Dirac, 3, 2)]
)
def test_builtin_and_custom_identities_reach_numerical_and_symbolic_noise(
    basis, key, expected_kind
):
    class Noise:
        def __init__(self):
            self.kinds = []

        def damping_factor_term(self, kind, words, n_units, weight):
            self.kinds.append(kind)
            return 0.5

    noise = Noise()
    observable = basis(key, n_units=1)
    circuit = Circuit([[]])
    expected = 0.5 * observable.overlap(BitMask(1, n_bits=1))
    numeric = Propagator(basis=basis, noise=noise, n_threads=1, pin_threads=False)
    result = numeric.expectation_value(observable, circuit, initial_state=1)
    assert result.expectation_value == pytest.approx(expected)
    symbolic = SurrogatePropagator(basis=basis, noise=noise, n_threads=1)
    assert symbolic.build(observable, circuit, initial_state=1).evaluate([]) == pytest.approx(
        expected
    )
    assert noise.kinds and set(noise.kinds) == {expected_kind}
