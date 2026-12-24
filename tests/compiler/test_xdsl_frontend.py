"""
Direct AST lowering keeps structured control flow and SSA joins in xDSL.
"""

import inspect

import pytest

from propaq import Circuit, Pauli, Propagator, Rotation
from propaq.compiler import BasisCompileError
from propaq.compiler.dialects import BOOL, INT, functions, literal, opcode, operands


class LoopCarry(Pauli):
    def weight(self):
        total = 0
        for index in range(self.n_units):
            total = total + 1
        return total


class BranchJoin(Pauli):
    def weight(self):
        count = 0
        if self.bits.count() > 0:
            count = self.bits.count()
        else:
            count = 1
        return count


class EarlyReturn(Pauli):
    def weight(self):
        if self.bits.any():
            return 1
        return 0


class BothBranchReturns(Pauli):
    def weight(self):
        if self.bits.any():
            return 1
        else:
            return 0


class LoopBranchReturns(Pauli):
    def weight(self):
        for index in range(self.n_units):
            if self.bits.any():
                return 1
            else:
                return 0
        return 2


class BooleanConstant(Pauli):
    def keep(self):
        enabled = True
        return enabled == 1


class BadCondition(Pauli):
    def weight(self):
        if self.bits:
            return 1
        return 0


class GuardedAnd(Pauli):
    def weight(self):
        return 0

    def keep(self):
        return self.bits.any() and (1 // self.weight() > 0)


class GuardedOr(Pauli):
    def weight(self):
        return 0

    def keep(self):
        return self.bits.any() or (1 // self.weight() > 0)


def _function(basis, name):
    return next(fn for fn in functions(basis.ir()) if fn.sym_name.data == name)


def test_loop_carries_only_reassigned_values():
    function = _function(LoopCarry, "weight")
    loop = next(op for op in function.walk() if op.name == "propaq.loop")
    assert len(loop.results) == 1
    assert len(loop.body.block.args) == 2  # induction value plus carried total
    yielded = loop.body.block.last_op.values[0]
    assert opcode(yielded) == "add"
    assert operands(yielded)[0] is loop.body.block.args[1]


def test_branch_join_merges_mutated_value():
    function = _function(BranchJoin, "weight")
    branch = next(op for op in function.walk() if op.name == "propaq.if")
    assert len(branch.results) == 1
    assert all(len(region.block.last_op.values) == 1 for region in branch.regions)
    assert function.body.block.last_op.name == "propaq.return"


def test_early_return_is_preserved_as_a_region_terminator():
    function = _function(EarlyReturn, "weight")
    branch = next(op for op in function.walk() if op.name == "propaq.if")
    assert branch.regions[0].block.last_op.name == "propaq.return"
    assert branch.regions[1].block.last_op.name == "propaq.yield"
    assert function.body.block.last_op.name == "propaq.return"


def test_both_returning_branches_terminate_the_function_tail():
    function = _function(BothBranchReturns, "weight")
    branch = next(op for op in function.walk() if op.name == "propaq.if")
    assert all(region.block.last_op.name == "propaq.return" for region in branch.regions)
    assert function.body.block.last_op.name == "propaq.unreachable"


def test_loop_body_with_both_returning_branches_is_terminated():
    function = _function(LoopBranchReturns, "weight")
    loop = next(op for op in function.walk() if op.name == "propaq.loop")
    branch = next(op for op in loop.walk() if op.name == "propaq.if")
    assert all(region.block.last_op.name == "propaq.return" for region in branch.regions)
    assert loop.body.block.last_op.name == "propaq.unreachable"


def test_boolean_constants_keep_i1_type():
    function = _function(BooleanConstant, "keep")
    constants = [
        result for op in function.walk() for result in op.results if opcode(result) == "constant"
    ]
    assert any(value.type == BOOL and literal(value) is True for value in constants)
    assert INT != BOOL


def test_diagnostic_uses_original_source_line():
    lines, first_line = inspect.getsourcelines(BadCondition.weight)
    expected_line = first_line + next(
        index for index, line in enumerate(lines) if "if self.bits:" in line
    )
    with pytest.raises(
        BasisCompileError,
        match=rf"BadCondition.weight:{expected_line}: conditions must be boolean",
    ):
        BadCondition.ir()


@pytest.mark.parametrize(
    "basis, rhs_region, short_region",
    [(GuardedAnd, 0, 1), (GuardedOr, 1, 0)],
)
def test_boolean_short_circuit_keeps_trapping_rhs_in_its_region(basis, rhs_region, short_region):
    function = _function(basis, "keep")
    branch = next(op for op in function.walk() if op.name == "propaq.if")
    rhs_names = {op.name for op in branch.regions[rhs_region].block.ops}
    short_names = {op.name for op in branch.regions[short_region].block.ops}

    assert "propaq.floordiv" in rhs_names
    assert "propaq.floordiv" not in short_names


@pytest.mark.parametrize(
    "basis, term",
    [(GuardedAnd, 0), (GuardedOr, 1)],
)
def test_boolean_short_circuit_skips_zero_division_at_runtime(basis, term):
    propagator = Propagator(basis=basis, n_threads=1, pin_threads=False)
    source = basis(term, n_units=1)
    result = propagator.propagate(source, Circuit([Rotation(basis(0, n_units=1), 0.3)]))
    assert result.terms == ({} if basis is GuardedAnd else {source: 1})


class UnsignedLiteral(Pauli):
    def weight(self):
        return 18446744073709551615


def test_integer_literals_cannot_silently_wrap_to_signed_values():
    with pytest.raises(BasisCompileError, match=r"UnsignedLiteral.weight:\d+:.*fit in i64"):
        UnsignedLiteral.ir()
