"""
Focused checks for the authoritative Propaq xDSL dialect.
"""

import pytest
from xdsl.dialects.builtin import ArrayAttr, FloatAttr, UnitAttr
from xdsl.dialects.func import FuncOp
from xdsl.ir import Region
from xdsl.traits import IsTerminator
from xdsl.utils.exceptions import VerifyException

from propaq.compiler.dialects import (
    BITS,
    BOOL,
    COMPLEX,
    EXPANSION,
    INT,
    REAL,
    TERM,
    Propaq,
    bits_per_unit,
    clifford_frame,
    emit_value,
    expression_key,
    functions,
    literal,
    make_block,
    make_function,
    make_module,
    make_unreachable,
    make_value,
    module_name,
    same,
    source_location,
    stable_digest,
    stable_print,
    type_of,
    verify_program,
)
from propaq.compiler.dialects.ops import (
    VALUE_OPS,
    EmitOp,
    make_emit,
    make_if,
    make_loop,
    make_return,
    make_yield,
)


def _function(name="f", arg_name="value", location=None):
    block = make_block([INT])
    returned = make_return([block.args[0]], location=location)
    block.add_op(returned)
    return make_function(name, [arg_name], [INT], INT, block)


def test_boolean_any_accepts_multiple_boolean_operands():
    block = make_block([BOOL, BOOL])
    result = make_value("any", BOOL, tuple(block.args))
    result.owner.verify()


def test_boolean_negation_has_integer_result():
    argument = make_block([BOOL]).args[0]
    make_value("neg", INT, (argument,)).owner.verify()
    with pytest.raises(VerifyException, match="promoting bools"):
        make_value("neg", BOOL, (argument,)).owner.verify()


def test_dialect_uses_distinct_typed_ops_and_native_literal_attributes():
    assert Propaq.name == "propaq"
    assert len(VALUE_OPS) >= 40
    real = make_value("constant", REAL, value=1.5)
    complex_value = make_value("constant", COMPLEX, value=(1.0, -2.0))
    truth = make_value("constant", BOOL, value=True)

    assert real.owner.name == "propaq.constant"
    assert isinstance(real.owner.attributes["data"], FloatAttr)
    assert type_of(real) == REAL and literal(real) == 1.5
    assert isinstance(complex_value.owner.attributes["data"], ArrayAttr)
    assert literal(complex_value) == (1.0, -2.0)
    assert literal(truth) is True
    assert len({str(value) for value in (BITS, TERM, EXPANSION, INT, REAL, COMPLEX, BOOL)}) == 7


def test_expression_equality_is_structural_and_block_arguments_are_identity_based():
    one_a = make_value("constant", INT, value=1)
    one_b = make_value("constant", INT, value=1)
    plus_a = make_value("add", INT, (one_a, one_b))
    plus_b = make_value(
        "add",
        INT,
        (make_value("constant", INT, value=1), make_value("constant", INT, value=1)),
    )
    assert same(one_a, one_b)
    assert same(plus_a, plus_b)
    assert expression_key(plus_a) == expression_key(plus_b)

    left_arg = make_block([INT]).args[0]
    right_arg = make_block([INT]).args[0]
    left_arg.name_hint = right_arg.name_hint = "same_name"
    assert not same(left_arg, right_arg)


def test_module_metadata_and_digest_ignore_source_locations_and_ssa_names():
    first = make_module(
        "Audit", 2, [_function("measure", "first", source_location("a.py", 10, 3))], True
    )
    second = make_module(
        "Audit", 2, [_function("measure", "renamed", source_location("b.py", 99, 1))], True
    )
    assert module_name(first) == "Audit"
    assert bits_per_unit(first) == 2
    assert clifford_frame(first) is True
    assert len(functions(first)) == 1
    assert stable_digest(first) == stable_digest(second)
    assert stable_print(first) == stable_print(second)
    assert first.verify() is None


def test_value_ops_reject_wrong_literal_and_if_region_types():
    malformed = make_value("constant", INT, value=1.25)
    with pytest.raises(VerifyException, match="matching integer attributes"):
        malformed.owner.verify()

    condition = make_value("constant", BOOL, value=True)
    true_value = make_value("constant", INT, value=1)
    false_value = make_value("constant", REAL, value=0.0)
    then_block, else_block = make_block(), make_block()
    then_block.add_op(make_yield([true_value]))
    else_block.add_op(make_yield([false_value]))
    branch = make_if(condition, then_block, else_block, [INT])
    with pytest.raises(VerifyException, match="yield types"):
        branch.verify()

    term = make_block([TERM]).args[0]
    wrongly_typed_bits = make_value("bits", INT, (term,))
    with pytest.raises(VerifyException, match="must return"):
        wrongly_typed_bits.owner.verify()


def test_loop_carries_values_and_emission_is_a_terminator():
    start = make_value("constant", INT, value=0)
    stop = make_value("constant", INT, value=4)
    initial = make_value("constant", INT, value=7)
    body = make_block([INT, INT])
    body.add_op(make_yield([body.args[1]]))
    loop = make_loop("range", [start, stop], [initial], body)
    block = make_block()
    emit_value(block, loop.operands[0])
    emit_value(block, loop.operands[1])
    emit_value(block, loop.operands[2])
    block.add_op(loop)
    assert loop.verify() is None
    with pytest.raises(VerifyException, match="exactly one expansion"):
        make_emit([loop.results[0]]).verify()
    term = make_block([TERM]).args[0]
    expansion = make_value("promote", EXPANSION, (term,))
    emitted = make_emit([expansion])
    assert emitted.verify() is None
    assert isinstance(emitted, EmitOp)
    assert emitted.has_trait(IsTerminator)


def test_module_rejects_calls_with_wrong_signature():
    callee_block = make_block([INT])
    callee_block.add_op(make_return([callee_block.args[0]]))
    callee = make_function("callee", ["x"], [INT], INT, callee_block)

    caller_block = make_block()
    wrong_arg = make_value("constant", REAL, value=2.0)
    emit_value(caller_block, wrong_arg)
    call = make_value("call", INT, (wrong_arg,), value="callee")
    emit_value(caller_block, call)
    caller_block.add_op(make_return([call]))
    caller = make_function("caller", [], [], INT, caller_block)
    module = make_module("Calls", 1, [callee, caller])
    with pytest.raises(VerifyException, match="mismatched argument types"):
        module.verify()


def test_terminating_if_arms_and_emission_regions_verify():
    condition = make_value("constant", BOOL, value=True)
    left, right = make_block(), make_block()
    for branch, result in ((left, 0), (right, 1)):
        value = make_value("constant", INT, value=result)
        emit_value(branch, value)
        branch.add_op(make_return([value]))
    body = make_block()
    emit_value(body, condition)
    body.add_op(make_if(condition, left, right))
    body.add_op(make_unreachable())
    module = make_module("Terminal", 1, [make_function("f", [], [], INT, body)])
    assert module.verify() is None

    with pytest.raises(VerifyException, match="exactly one expansion"):
        make_emit([make_value("constant", INT, value=3)]).verify()
    kernel_body = make_block([TERM, BOOL])
    kernel_expansion = make_value("promote", EXPANSION, (kernel_body.args[0],))
    emit_value(kernel_body, kernel_expansion)
    then_block, else_block = make_block(), make_block()
    then_block.add_op(make_emit([kernel_expansion]))
    else_block.add_op(make_emit([kernel_expansion]))
    kernel_body.add_op(make_if(kernel_body.args[1], then_block, else_block))
    kernel_body.add_op(make_unreachable())
    kernel = FuncOp.from_region("kernel", [TERM, BOOL], [], Region(kernel_body))
    kernel.attributes["propaq.kernel"] = UnitAttr()
    assert kernel.verify() is None

    ordinary_body = make_block([TERM])
    ordinary_expansion = make_value("promote", EXPANSION, (ordinary_body.args[0],))
    emit_value(ordinary_body, ordinary_expansion)
    ordinary_body.add_op(make_emit([ordinary_expansion]))
    ordinary = FuncOp.from_region("ordinary", [TERM], [EXPANSION], Region(ordinary_body))
    with pytest.raises(VerifyException, match="void kernel function"):
        ordinary.verify()


def test_program_verifier_rejects_forward_detached_and_sibling_region_values():
    later = make_value("constant", INT, value=3)
    forward_use = make_value("add", INT, (later, later))
    forward_block = make_block()
    forward_block.add_op(forward_use.owner)
    forward_block.add_op(later.owner)
    forward_block.add_op(make_return([forward_use]))
    forward_module = make_module("Forward", 1, [make_function("f", [], [], INT, forward_block)])
    with pytest.raises(VerifyException, match="outside its dominating scope"):
        verify_program(forward_module)

    detached = make_value("constant", INT, value=4)
    detached_use = make_value("neg", INT, (detached,))
    detached_block = make_block()
    detached_block.add_op(detached_use.owner)
    detached_block.add_op(make_return([detached_use]))
    detached_module = make_module("Detached", 1, [make_function("f", [], [], INT, detached_block)])
    with pytest.raises(VerifyException):
        verify_program(detached_module)

    then_block, else_block = make_block(), make_block()
    branch_value = make_value("constant", INT, value=5)
    emit_value(then_block, branch_value)
    then_block.add_op(make_yield())
    else_block.add_op(make_yield())
    branch_body = make_block([BOOL])
    branch_body.add_op(make_if(branch_body.args[0], then_block, else_block))
    branch_body.add_op(make_return([branch_value]))
    branch_module = make_module(
        "Sibling", 1, [make_function("f", ["cond"], [BOOL], INT, branch_body)]
    )
    with pytest.raises(VerifyException, match="outside its dominating scope"):
        verify_program(branch_module)
