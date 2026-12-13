"""Contract tests for the abstract families and the construction helpers."""

from __future__ import annotations

import pytest

from propaq import (
    AbstractCircuit,
    AbstractPropagator,
    AbstractRotation,
    AbstractTerm,
    AbstractTermSum,
    Basis,
    BasisNoise,
    CompiledNoise,
    GateNoiseModel,
    MajoranaCircuit,
    MajoranaMonomial,
    NoiseModel,
    Pauli,
    PauliCircuit,
    PauliPropagator,
    PauliString,
    Propagator,
    SurrogatePropagator,
    UniformNoiseModel,
    WeightTruncator,
)
from propaq.circuits import (
    AbstractSurrogateCircuit,
    MajoranaRotation,
    PauliRotation,
    SurrogateMajoranaCircuit,
    SurrogatePauliCircuit,
)
from propaq.circuits.adapters.lowering import lower_framework
from propaq.extrapolators import ZeroCutoffExtrapolator
from propaq.noise import WeightDampingNoise
from propaq.propagators import MajoranaPropagator
from propaq.truncation import (
    CoefficientTruncator,
    CompiledTruncator,
    FrequencyTruncator,
    Simplify,
    TermBudget,
    Truncator,
)

ABSTRACT_FAMILIES = [
    AbstractTerm,
    AbstractTermSum,
    AbstractPropagator,
    ZeroCutoffExtrapolator,
    Basis,
    CompiledNoise,
    CompiledTruncator,
]


@pytest.mark.parametrize("family", ABSTRACT_FAMILIES)
def test_abstract_family_cannot_be_instantiated(family):
    assert family.__abstractmethods__
    with pytest.raises(TypeError, match="abstract"):
        family()


@pytest.mark.parametrize("family", ABSTRACT_FAMILIES)
def test_incomplete_subclass_is_rejected(family):
    incomplete = type("Incomplete", (family,), {})
    with pytest.raises(TypeError, match="abstract"):
        incomplete()


def test_every_abstract_method_blocks_a_partial_term_sum():
    class Partial(AbstractTermSum):
        def add(self, term, coeff):
            pass

    with pytest.raises(TypeError, match="abstract"):
        Partial()


def test_propagator_requires_apply_gate():
    assert AbstractPropagator.__abstractmethods__ == {"apply_gate"}


def test_optional_term_hooks_stay_concrete():
    assert "from_bytes" not in AbstractTerm.__abstractmethods__
    assert "dagger" not in AbstractTerm.__abstractmethods__


def test_marker_bases_have_no_abstract_members():
    assert not NoiseModel.__abstractmethods__
    assert not Truncator.__abstractmethods__


@pytest.mark.parametrize("model", [UniformNoiseModel(0.1), GateNoiseModel(), CompiledNoise])
def test_builtin_noise_models_register_with_the_marker(model):
    cls = model if isinstance(model, type) else type(model)
    assert issubclass(cls, NoiseModel)


@pytest.mark.parametrize(
    "truncator",
    [
        WeightTruncator(3),
        CoefficientTruncator(1e-6),
        TermBudget(10),
        FrequencyTruncator(2),
        Simplify(),
    ],
)
def test_builtin_truncators_register_with_the_marker(truncator):
    assert isinstance(truncator, Truncator)


def test_uniform_noise_meets_the_weight_damping_protocol():
    model: WeightDampingNoise = UniformNoiseModel(0.1)
    assert 0.0 < model.damping_factor(2, 0) < 1.0


@pytest.mark.parametrize(
    "propagator",
    [PauliPropagator(), MajoranaPropagator()],
)
def test_native_propagators_meet_the_sweep_contract(propagator):
    for name in ("noise", "truncators", "set_noise", "set_truncation", "expectation_value"):
        assert hasattr(propagator, name)


class _Gate(AbstractPropagator):
    basis_kind = 0

    def apply_gate(self, term, coeff, rotation):
        yield term, coeff


def test_concrete_propagator_keeps_truncation_through_construction():
    propagator = _Gate(truncation=WeightTruncator(2))
    assert len(propagator.truncators) == 1
    propagator.set_truncation(None)
    assert propagator.truncators == []


def test_construction_does_not_call_overridable_setters():
    calls = []

    class Spy(_Gate):
        def set_noise(self, noise=None):
            calls.append("noise")
            super().set_noise(noise)

        def set_truncation(self, truncation=None):
            calls.append("truncation")
            super().set_truncation(truncation)

    Spy()
    assert calls == []


def test_circuit_families_share_the_abstract_base():
    assert issubclass(PauliCircuit, AbstractCircuit)
    assert issubclass(MajoranaCircuit, AbstractCircuit)
    assert issubclass(PauliRotation, AbstractRotation)
    assert issubclass(MajoranaRotation, AbstractRotation)
    assert issubclass(SurrogatePauliCircuit, AbstractSurrogateCircuit)
    assert issubclass(SurrogateMajoranaCircuit, AbstractSurrogateCircuit)


def test_circuit_inverse_is_an_involution():
    gens = [PauliString(1, 0, 2), PauliString(0, 3, 2)]
    circuit = PauliCircuit.from_generators_and_angles(gens, [0.3, 0.7])
    twice = circuit.inverse().inverse()
    assert [r.angle for r in twice.rotations] == [r.angle for r in circuit.rotations]
    assert [r.generator for r in twice.rotations] == gens
    assert [r.angle for r in circuit.inverse().rotations] == [-0.7, -0.3]


def test_surrogate_circuit_param_count_and_defaults():
    gens = [PauliString(1, 0, 2), PauliString(0, 3, 2)]
    circuit = SurrogatePauliCircuit.from_generators_and_param_indices(gens, [0, 3])
    assert circuit.n_params == 4
    assert circuit.parameter_sources == []
    assert circuit.qiskit_parameters == ()


def test_majorana_surrogate_circuit_keeps_mode_count():
    monomial = MajoranaMonomial(0b11, 4)
    circuit = SurrogateMajoranaCircuit.from_generators_and_param_indices([monomial], [1], 4)
    assert circuit.n_modes == 4
    assert circuit.n_params == 2


def test_unknown_framework_is_an_explicit_error():
    with pytest.raises(ValueError, match="unknown framework"):
        lower_framework(object(), Pauli, "pennylane")


def test_propagator_validates_cross_field_rules_at_construction():
    with pytest.raises(TypeError, match="Basis subclass"):
        Propagator(basis=int)
    with pytest.raises(ValueError, match="dtype"):
        Propagator(basis=Pauli, dtype="float16")
    with pytest.raises(TypeError, match="boolean"):
        Propagator(basis=Pauli, clifford_frame=1)
    with pytest.raises(ValueError, match="compiled noise method"):
        Propagator(basis=Pauli, noise=BasisNoise(0.1))


def test_surrogate_validates_at_construction():
    with pytest.raises(TypeError, match="Basis subclass"):
        SurrogatePropagator(basis=int)
    with pytest.raises(TypeError, match="boolean"):
        SurrogatePropagator(basis=Pauli, generic=1)


def test_set_truncation_keeps_other_settings_and_replaces_policy():
    propagator = Propagator(basis=Pauli, truncation=WeightTruncator(3))
    assert propagator.truncators[0].weight == 3
    propagator.set_truncation(WeightTruncator(5))
    assert propagator.truncators[0].weight == 5
    propagator.set_truncation(None)
    assert propagator.truncators == []


def test_failed_replacement_keeps_previous_state():
    propagator = Propagator(basis=Pauli, truncation=WeightTruncator(3))
    with pytest.raises(ValueError, match="compiled noise method"):
        propagator.set_noise(BasisNoise(0.1))
    assert propagator.truncators[0].weight == 3
    assert propagator.noise is None
