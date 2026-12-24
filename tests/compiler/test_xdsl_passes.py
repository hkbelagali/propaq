"""
xDSL optimization preserves its input module and produces verified assembly.
"""

from xdsl.context import Context
from xdsl.dialects.builtin import Builtin
from xdsl.dialects.func import Func
from xdsl.parser import Parser

from propaq import Dirac, Majorana, Pauli
from propaq.compiler.dialects import (
    Propaq,
    stable_digest,
    stable_print,
)
from propaq.compiler.passes.pipeline import optimize


def test_optimization_preserves_the_frontend_module():
    source = Pauli.ir()
    identity = stable_digest(source)
    optimized = optimize(source)
    assert optimized is not source
    optimized.verify()
    assert stable_digest(source) == identity
    assert any(op.name == "propaq.count_stride" for op in optimized.walk())


def test_algebra_assembly_round_trips_through_the_xdsl_parser():
    context = Context()
    for dialect in (Builtin, Func, Propaq):
        context.load_dialect(dialect)
    for basis in (Pauli, Majorana, Dirac):
        source = basis.ir()
        parsed = Parser(context, stable_print(source)).parse_module()
        parsed.verify()
        assert stable_digest(parsed) == stable_digest(source)
