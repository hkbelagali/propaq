"""Checked flat numeric-buffer operations for operator-wide compiled stages."""

from xdsl.dialects.builtin import DYNAMIC_INDEX, MemRefType
from xdsl.irdl import IRDLOperation, irdl_op_definition, operand_def, result_def

from propaq.compiler.dialects import INT, REAL

BUFFER = MemRefType(REAL, [DYNAMIC_INDEX])


@irdl_op_definition
class BufferLoadOp(IRDLOperation):
    """Read one element of a bounded flat f64 buffer."""

    name = "propaq.buffer_load"
    buffer = operand_def(BUFFER)
    index = operand_def(INT)
    value = result_def(REAL)


@irdl_op_definition
class BufferStoreOp(IRDLOperation):
    """Store one element and return zero after the checked store."""

    name = "propaq.buffer_store"
    buffer = operand_def(BUFFER)
    index = operand_def(INT)
    value = operand_def(REAL)
    status = result_def(INT)
