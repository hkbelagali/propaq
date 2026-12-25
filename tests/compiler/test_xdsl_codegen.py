"""
Structured lowering preserves nested SSA scopes and shared expansions.
"""

import pytest

from propaq import Circuit, Pauli, Propagator, Rotation
from propaq.compiler.dialects import BITS, INT, functions, operands, verify_program
from tests.basis_examples import SitewiseDirac


class SharedExpansion(Pauli):
    def conjugate(self, generator, angle):
        local = angle * self + generator
        return local + local


def test_nested_loop_block_arguments_keep_their_own_ssa_scope():
    module = SitewiseDirac.ir()
    verify_program(module)
    function = next(fn for fn in functions(module) if fn.sym_name.data == "product")
    inductions = [op.body.block.args[0] for op in function.walk() if op.name == "propaq.loop"]
    assert any(value.type == BITS for value in inductions)
    assert any(value.type == INT for value in inductions)
    assert len(inductions) == len(set(inductions))


def test_reused_expansion_is_preserved_by_llvm_lowering():
    module = SharedExpansion.ir()
    function = next(fn for fn in functions(module) if fn.sym_name.data == "conjugate")
    returned = next(op for op in function.walk() if op.name == "propaq.return")
    shared, repeated = operands(returned.values[0])
    assert shared is repeated

    source, generator = SharedExpansion(2, n_units=1), SharedExpansion(1, n_units=1)
    result = Propagator(basis=SharedExpansion, n_threads=1, pin_threads=False).propagate(
        source, Circuit([Rotation(generator, 0.3)])
    )
    assert result.terms == pytest.approx({source: 0.6, generator: 2})
