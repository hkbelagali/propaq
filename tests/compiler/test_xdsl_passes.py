"""xDSL passes preserve their input module and produce verified kernels."""

from xdsl.context import Context
from xdsl.dialects.builtin import Builtin
from xdsl.dialects.func import Func
from xdsl.parser import Parser

from propaq import Dirac, Majorana, Pauli
from propaq.compiler.dialects import (
    EXPANSION,
    Propaq,
    functions,
    result_type,
    stable_digest,
    stable_print,
)
from propaq.compiler.passes.analysis import hoist_gate_values
from propaq.compiler.passes.kernel import lower
from propaq.compiler.passes.pipeline import optimize


def test_optimization_preserves_the_frontend_module():
    source = Pauli.ir()
    identity = stable_digest(source)
    optimized = optimize(source)
    assert optimized is not source
    optimized.verify()
    assert stable_digest(source) == identity
    assert any(op.name == "propaq.count_stride" for op in optimized.walk())


def test_kernel_lowering_is_verified_and_preserves_functions():
    for basis in (Pauli, Majorana, Dirac):
        module = basis.ir()
        identity = stable_digest(module)
        for function in functions(module):
            if result_type(function) != EXPANSION:
                continue
            prepared, _ = hoist_gate_values(function, algebra=module)
            lowered = lower(prepared)
            lowered.verify()
            assert not lowered.function_type.outputs
            assert any(op.name == "propaq.emit" for op in lowered.walk())
        assert stable_digest(module) == identity


def test_algebra_assembly_round_trips_through_the_xdsl_parser():
    context = Context()
    for dialect in (Builtin, Func, Propaq):
        context.load_dialect(dialect)
    for basis in (Pauli, Majorana, Dirac):
        source = basis.ir()
        parsed = Parser(context, stable_print(source)).parse_module()
        parsed.verify()
        assert stable_digest(parsed) == stable_digest(source)
