"""
Assignments to arguments remain local to each propagated source.
"""

import math

import pytest

from propaq import Circuit, Pauli, Propagator, Rotation
from propaq.compiler import BasisCompileError
from propaq.compiler.dialects import functions
from propaq.compiler.passes.analysis import hoist_gate_values
from propaq.math import cos


class MutableAngle(Pauli):
    def conjugate(self, generator, angle):
        angle = angle + self.bits.count()
        return cos(angle) * self


class MutableGenerator(Pauli):
    def conjugate(self, generator, angle):
        generator = self.with_bits(self.bits ^ generator.bits)
        return cos(angle) * self + 0.2 * generator


class ShadowedLoop(Pauli):
    def weight(self):
        index = 0
        for index in range(self.n_units):
            index = index + 1
        return index


@pytest.mark.parametrize(
    "basis, argument", [(MutableAngle, "angle"), (MutableGenerator, "generator")]
)
def test_argument_mutation_disables_speculation(basis, argument):
    algebra = basis.ir()
    action = next(
        function for function in functions(algebra) if function.sym_name.data == "conjugate"
    )
    kernel, values = hoist_gate_values(action, algebra=algebra)
    assert not values
    assert argument in [arg.name_hint for arg in kernel.body.block.args]
    kernel.verify()


def test_mutable_angles_are_reset_for_each_source():
    prop = Propagator(basis=MutableAngle, n_threads=1, pin_threads=False)
    a, b = (MutableAngle(bits, n_units=1) for bits in (2, 3))
    circuit = Circuit([Rotation(MutableAngle(1, n_units=1), 0.3)])
    result = prop.propagate(a + 0.2 * b, circuit)
    assert result.terms == pytest.approx({a: math.cos(1.3), b: 0.2 * math.cos(2.3)})


def test_shadowed_loop_variables_have_a_source_diagnostic():
    with pytest.raises(BasisCompileError, match=r"ShadowedLoop.weight:\d+:.*loop variables"):
        ShadowedLoop.ir()
