"""
Independent numerical checks for compiled noise and truncation models.
"""

from __future__ import annotations

import gc
import math
from concurrent.futures import ThreadPoolExecutor

import pytest

from propaq import Circuit, Dirac, Majorana, Pauli, Propagator, Rotation, SurrogatePropagator
from propaq.noise import CompiledNoise, NoiseModel, UniformNoiseModel
from propaq.policies import PolicyCounter, PolicyTerm, splitmix64, u64
from propaq.truncation import CompiledTruncator, TermBudget, Truncator, WeightTruncator
from tests.basis_examples import Weyl


class ExponentialNoise(CompiledNoise):
    def __init__(self, gamma: float = 0.13) -> None:
        self.gamma = gamma

    def factor(self, term: PolicyTerm) -> float:
        return math.exp(-self.gamma * term.weight)


class ThermalNoise(CompiledNoise):
    def __init__(self, gamma: float, beta: float) -> None:
        self.gamma, self.beta = gamma, beta

    def factor(self, term: PolicyTerm) -> float:
        return math.exp(-((self.gamma * term.weight) ** self.beta))


class BoundaryNoise(CompiledNoise):
    def __init__(self, word: int = 0, gamma: float = 0.3) -> None:
        self.word, self.gamma = word, gamma

    def factor(self, term: PolicyTerm) -> float:
        if term.words[self.word] & u64(3) != u64(0):
            return math.exp(-self.gamma)
        return 1.0


class LayerNoise(CompiledNoise):
    def __init__(self, gamma: float = 0.03) -> None:
        self.gamma = gamma

    def factor(self, term: PolicyTerm) -> float:
        return math.exp(-self.gamma * term.weight * (1 + term.layer_index))


class DriftNoise(CompiledNoise):
    def __init__(self, scope: str = "term") -> None:
        self.counter = PolicyCounter(0)
        self.evaluation_scope = scope

    def factor(self, term: PolicyTerm) -> float:
        count = self.counter.next_u64()
        return 1.0 / (1.0 + float(count))


class TableNoise(CompiledNoise):
    def __init__(self, rates: tuple[float, ...]) -> None:
        self.rates = rates

    def factor(self, term: PolicyTerm) -> float:
        return self.rates[term.weight]


class ConditionalCounterNoise(CompiledNoise):
    def __init__(self) -> None:
        self.counter = PolicyCounter(0)

    def factor(self, term: PolicyTerm) -> float:
        first = self.counter.next_u64()
        if term.weight > 1:
            second = self.counter.next_u64()
            return 1.0 / (1.0 + float(first) + float(second))
        return 1.0 / (1.0 + float(first))


class ScoreCutoff(CompiledTruncator):
    def __init__(self, threshold: float = 0.1, alpha: float = 0.2) -> None:
        self.threshold, self.alpha = threshold, alpha

    def keep(self, term: PolicyTerm, magnitude: float) -> bool:
        return magnitude * math.exp(-self.alpha * term.weight) > self.threshold


class SupportCutoff(CompiledTruncator):
    def keep(self, term: PolicyTerm, magnitude: float) -> bool:
        return term.words[0] & u64(3) != u64(0)


class SeededCutoff(CompiledTruncator):
    def __init__(self, seed: int = 7, threshold: float = 1.0) -> None:
        self.seed = u64(seed)
        self.threshold = threshold

    def keep(self, term: PolicyTerm, magnitude: float) -> bool:
        if magnitude >= self.threshold:
            return True
        state = self.seed
        for index in range(term.word_count):
            state = splitmix64(state ^ term.words[index])
        draw = float(splitmix64(state) >> u64(11)) / 9007199254740992.0
        return draw < magnitude / self.threshold


@pytest.mark.parametrize("basis", [Pauli, Majorana, Dirac, Weyl])
def test_compiled_noise_matches_weight_formula_for_every_basis(basis: type) -> None:
    observable = basis(3, n_units=3) + 0.5 * basis(15, n_units=3)
    result = Propagator(
        basis=basis, noise=ExponentialNoise(), n_threads=1, pin_threads=False
    ).propagate(observable, Circuit([[], [], []]))
    assert result.terms == pytest.approx(
        {key: value * math.exp(-0.13 * key.weight() * 3) for key, value in observable.items()}
    )


def test_compiled_noise_agrees_with_builtin_on_noncommuting_gates() -> None:
    observable = Pauli(3, n_units=3) + 0.5 * Pauli(12, n_units=3)
    circuit = Circuit([Rotation(Pauli(key, n_units=3), 0.3) for key in [1, 4, 16, 5]])
    common = {"basis": Pauli, "n_threads": 1, "pin_threads": False}
    actual = Propagator(noise=ExponentialNoise(), **common).propagate(observable, circuit)
    expected = Propagator(noise=UniformNoiseModel(0.13), **common).propagate(observable, circuit)
    assert actual.terms == pytest.approx(expected.terms, abs=2e-13)


def test_custom_cutoff_composes_with_builtin_restrictions_and_live_floor() -> None:
    observable = Pauli(3, n_units=3) + 0.05 * Pauli(12, n_units=3)
    policy = ScoreCutoff()
    common = {"basis": Pauli, "n_threads": 1, "pin_threads": False}
    actual = Propagator(truncation=policy, **common).propagate(observable, Circuit([]))
    assert actual.terms == {Pauli(3, n_units=3): pytest.approx(1.0)}
    exact = Propagator(truncation=[policy, TermBudget(10)], **common).propagate(
        observable, Circuit([[]])
    )
    assert exact.terms == pytest.approx(observable.terms)
    rejected = Propagator(truncation=[policy, WeightTruncator(0)], **common).propagate(
        observable, Circuit([])
    )
    assert rejected.terms == {}


def test_term_aware_noise_and_cutoff_see_physical_keys_through_cliffords() -> None:
    observable = Pauli(3, n_units=2) + Pauli(12, n_units=2)
    circuit = Circuit([Rotation(Pauli(1, n_units=2), math.pi / 2)])
    results = []
    for frame in [False, True]:
        result = Propagator(
            basis=Pauli,
            noise=BoundaryNoise(),
            truncation=SupportCutoff(),
            clifford_frame=frame,
            n_threads=1,
            pin_threads=False,
        ).propagate(observable, circuit)
        results.append(result.terms)
    assert results[0] == pytest.approx(results[1])
    assert results[0]


def test_wide_term_noise_and_batch_decisions() -> None:
    bound = BoundaryNoise(word=2).compile(Pauli, 65)
    assert bound.depends & 1
    keys = [0, 0, 2, 3, 0, 0]
    expected = [math.exp(-0.3), 1.0]
    assert bound.factor_batch(keys, [1, 1]) == pytest.approx(expected)
    assert bound.factor_term(keys[:3], 1) == pytest.approx(expected[0])
    observable = Pauli(2 << 128, n_units=65) + Pauli(3, n_units=65)
    actual = Propagator(basis=Pauli, noise=bound, n_threads=2, pin_threads=False).propagate(
        observable, Circuit([[]])
    )
    assert actual.terms == pytest.approx(
        {Pauli(2 << 128, n_units=65): expected[0], Pauli(3, n_units=65): expected[1]}
    )


def test_layer_factors_have_the_engine_layer_convention() -> None:
    bound = LayerNoise().compile(Pauli, 3)
    assert bound.depends & 2 and not bound.depends & 1
    observable = Pauli(3, n_units=3)
    result = Propagator(basis=Pauli, noise=bound, n_threads=1, pin_threads=False).propagate(
        observable, Circuit([[], [], [], []])
    )
    assert result.terms[observable] == pytest.approx(math.exp(-0.03 * 10))


def test_effectful_policy_is_not_implicitly_tabulated() -> None:
    bound = DriftNoise().compile(Pauli, 3)
    assert bound.depends & 4
    assert bound.factor_batch([3, 12, 48], [1, 1, 1]) == pytest.approx([1.0, 0.5, 1 / 3])
    assert bound.state_values() == [3]
    bound.reset_state()
    assert bound.factor_term([3], 1) == 1.0
    observable = Pauli(3, n_units=3)
    result = Propagator(basis=Pauli, noise=bound, n_threads=1, pin_threads=False).propagate(
        observable, Circuit([[], []])
    )
    assert result.terms[observable] == pytest.approx(1 / 6)
    assert bound.state_values() == [3]


def test_explicit_weight_table_state_scope_consumes_ordered_weights() -> None:
    bound = DriftNoise("weight_table").compile(Pauli, 3)
    observable = Pauli(3, n_units=3)
    propagator = Propagator(basis=Pauli, noise=bound, n_threads=1, pin_threads=False)
    first = propagator.propagate(observable, Circuit([[], []]))
    assert first.terms[observable] == pytest.approx(0.25)
    assert bound.state_values() == [4]
    second = propagator.propagate(observable, Circuit([[]]))
    assert second.terms[observable] == pytest.approx(1 / 6)
    assert bound.state_values() == [8]


def test_conditional_state_effects_are_preserved_in_batch_rows() -> None:
    bound = ConditionalCounterNoise().compile(Pauli, 3)
    assert bound.factor_batch([3, 15, 48], [1, 2, 1]) == pytest.approx([1.0, 0.25, 0.25])
    assert bound.state_values() == [4]
    bound.reset_state()
    assert [bound.factor_term([key], weight) for key, weight in [(3, 1), (15, 2), (48, 1)]] == (
        pytest.approx([1.0, 0.25, 0.25])
    )


def test_seeded_decisions_match_unsigned_python_reference() -> None:
    bound = SeededCutoff().compile(Pauli, 65)
    keys = [[key, 0, 2] for key in range(24)]
    expected = []
    for words in keys:
        state = u64(7)
        for word in words:
            state = splitmix64(state ^ u64(word))
        draw = float(splitmix64(state) >> 11) / 9007199254740992.0
        expected.append(draw < 0.5)
    actual = [bound.keep_term(words, 2, 0.5) for words in keys]
    assert actual == expected
    assert (
        bound.keep_batch([word for row in keys for word in row], [2] * 24, [0.5] * 24) == expected
    )
    assert any(actual) and not all(actual)
    assert (
        SeededCutoff(99)
        .compile(Pauli, 65)
        .keep_batch([word for row in keys for word in row], [2] * 24, [0.5] * 24)
        != actual
    )


def test_bound_code_survives_source_and_cache_owner_collection() -> None:
    model = ThermalNoise(0.2, 0.8)
    bound = model.compile(Pauli, 4)
    del model
    gc.collect()
    expected = math.exp(-((0.2 * 2) ** 0.8))
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(lambda _: bound.factor_term([15], 2), range(24)))
    assert results == pytest.approx([expected] * 24)


def test_policy_setters_and_markers() -> None:
    assert issubclass(CompiledNoise, NoiseModel)
    assert issubclass(CompiledTruncator, Truncator)
    observable = Pauli(3, n_units=2)
    propagator = Propagator(basis=Pauli, noise=ExponentialNoise(), n_threads=1)
    propagator.set_noise(None)
    assert propagator.propagate(observable, Circuit([[]])).terms == {observable: 1.0}
    policy = ScoreCutoff(2.0)
    propagator.set_truncation(policy)
    assert propagator.truncators == [policy]
    assert propagator.propagate(observable, Circuit([])).terms == {}


def test_compiled_noise_supports_custom_surrogate_actions() -> None:
    observable = Weyl(4, n_units=2)
    model = SurrogatePropagator(basis=Weyl, noise=ExponentialNoise(), n_threads=1).build(
        observable, Circuit([[]])
    )
    assert model.evaluate([]) == pytest.approx(math.exp(-0.13))
    with pytest.raises(ValueError, match="numerical"):
        SurrogatePropagator(basis=Weyl, truncation=ScoreCutoff(), n_threads=1)


def test_checked_table_errors_propagate_out_of_engine() -> None:
    bound = TableNoise((1.0,)).compile(Pauli, 3)
    with pytest.raises((RuntimeError, ValueError), match="policy|bounds|table|kernel"):
        bound.factor_term([15], 2)
    with pytest.raises((RuntimeError, ValueError), match="policy|bounds|table|kernel"):
        Propagator(basis=Pauli, noise=bound, n_threads=2).propagate(
            Pauli(15, n_units=3), Circuit([[]])
        )
