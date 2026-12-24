"""
Reference-state layouts are independent of operator-key widths.
"""

import math

import pytest

from propaq import Circuit, Parameter, Pauli, Propagator, Rotation, SurrogatePropagator
from propaq.compiler.dialects import functions, literal


class GroupedPauli(Pauli):
    group_bits = 2

    @property
    def n_bits(self):
        return 2 * self.group_bits * self.n_units

    @property
    def n_state_bits(self):
        return self.group_bits * self.n_units


class InvalidStateWidth(GroupedPauli):
    @property
    def n_state_bits(self):
        return 5 * self.n_units


def test_state_layout_is_checked_and_captured_in_ir():
    assert Pauli.state_bits_per_unit() == 1
    assert GroupedPauli.state_bits_per_unit() == 2
    assert GroupedPauli.bits_per_unit() == 4
    metadata = next(
        fn for fn in functions(GroupedPauli.ir()) if fn.sym_name.data == "__state_bits_per_unit"
    )
    assert literal(metadata.body.block.last_op.operands[0]) == 2
    with pytest.raises(ValueError, match="uniform width"):
        InvalidStateWidth.ir()


def test_rotation_specialization_preserves_reference_state_width():
    x, z = GroupedPauli(4, n_units=1), GroupedPauli(8, n_units=1)
    circuit = Circuit([Rotation(x, Parameter(0))])
    builder = SurrogatePropagator(basis=GroupedPauli, n_threads=1)
    model = builder.build(z, circuit, initial_state=3)
    for angle in (0, 0.37, 0.8):
        assert model.evaluate([angle]) == pytest.approx(-math.cos(angle))
    with pytest.raises(ValueError, match="fit"):
        builder.build(z, circuit, initial_state=4)


class StateNamedMask(Pauli):
    def upper_weight(self, state):
        return state[self.n_units :].count()

    def weight(self):
        return self.upper_weight(self.bits)


def test_helper_mask_width_does_not_depend_on_its_parameter_name():
    observable = StateNamedMask(1 << 7, n_units=4)
    prop = Propagator(
        basis=StateNamedMask, truncation={"weight": 0}, n_threads=1, pin_threads=False
    )
    assert prop.propagate(observable, Circuit([])).terms == {}
