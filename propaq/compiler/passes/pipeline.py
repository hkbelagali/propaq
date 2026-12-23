"""
xDSL pass pipeline for operator algebra simplification.
"""

from dataclasses import dataclass

from xdsl.context import Context
from xdsl.dialects.builtin import ModuleOp
from xdsl.passes import ModulePass
from xdsl.rewriter import Rewriter

from propaq.compiler.dialects import functions, verify_program
from propaq.compiler.passes.analysis import optimize_function


@dataclass(frozen=True)
class OptimizeAlgebraPass(ModulePass):
    """
    Fuse proven mask projections without speculating guarded operations.
    """

    name = "propaq-optimize-algebra"

    def apply(self, ctx: Context, op: ModuleOp) -> None:
        """
        Rewrite functions against the module's original algebra definitions.
        """
        definitions = op.clone()
        for function in functions(op):
            Rewriter.replace_op(function, optimize_function(function, algebra=definitions))
        verify_program(op)


def optimize(module: ModuleOp) -> ModuleOp:
    """
    Optimize an independent module without mutating the frontend program.
    """
    optimized = module.clone()
    OptimizeAlgebraPass().apply(Context(), optimized)
    return optimized
