import pytest

from propaq import MajoranaMonomial, Parameter, PauliString
from propaq.circuits.majorana.circuit import MajoranaCircuit
from propaq.circuits.majorana.rotations import SurrogateMajoranaRotation
from propaq.circuits.pauli.circuit import PauliCircuit
from propaq.circuits.pauli.rotations import SurrogateRotation
from propaq.datatypes.abstract import BitMask


@pytest.mark.parametrize(
    "generators, angles",
    [(["g"], []), ([], [0.1])],
)
@pytest.mark.parametrize(
    "builder",
    [
        lambda generators, angles: PauliCircuit.from_generators_and_angles(generators, angles),
        lambda generators, angles: MajoranaCircuit.from_generators_and_angles(
            generators, angles, n_modes=2
        ),
    ],
)
def test_generator_angle_factories_reject_unequal_lengths(builder, generators, angles):
    with pytest.raises(ValueError, match="equal length"):
        builder(generators, angles)


@pytest.mark.parametrize("index", [-1, True, 1.5, "0"])
@pytest.mark.parametrize(
    "builder",
    [
        Parameter,
        lambda index: SurrogateRotation(PauliString(BitMask(0), BitMask(1), 1), param_index=index),
        lambda index: SurrogateMajoranaRotation(MajoranaMonomial(BitMask(1), 2), param_index=index),
    ],
)
def test_symbolic_constructors_reject_invalid_parameter_indices(builder, index):
    with pytest.raises(ValueError, match="nonnegative integer"):
        builder(index)


def test_symbolic_constructors_accept_parameter_zero():
    assert Parameter(0).index == 0
    assert SurrogateRotation(PauliString(BitMask(0), BitMask(1), 1), param_index=0).param_index == 0
    assert (
        SurrogateMajoranaRotation(MajoranaMonomial(BitMask(1), 2), param_index=0).param_index == 0
    )
