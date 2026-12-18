"""Lower expansion returns into explicit streaming emission terminators."""

from xdsl.dialects.builtin import FunctionType, UnitAttr
from xdsl.dialects.func import FuncOp

from propaq.compiler.dialects import EXPANSION, result_type
from propaq.compiler.dialects.ops import EmitOp, ReturnOp


def lower(function: FuncOp) -> FuncOp:
    """Return a cloned function with expansion returns changed to emit terminators."""
    if result_type(function) != EXPANSION:
        raise TypeError("only expansion-valued functions lower to action kernels")
    lowered = function.clone()

    def transform(block):
        for op in tuple(block.ops):
            if isinstance(op, ReturnOp):
                replacement = EmitOp.create(operands=list(op.values), location=op.location)
                block.insert_op_before(replacement, op)
                block.erase_op(op)
            for region in op.regions:
                for child in region.blocks:
                    transform(child)

    transform(lowered.body.block)
    lowered.properties["function_type"] = FunctionType.from_lists(
        [arg.type for arg in lowered.args], []
    )
    lowered.attributes["propaq.kernel"] = UnitAttr()
    lowered.verify()
    return lowered
