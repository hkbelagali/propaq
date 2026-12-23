"""
Typed operations and construction/introspection helpers for Propaq IR.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any, cast

from xdsl.dialects.builtin import (
    ArrayAttr,
    Float64Type,
    FloatAttr,
    FunctionType,
    IntegerAttr,
    IntegerType,
    LocationAttr,
    ModuleOp,
    StringAttr,
)
from xdsl.dialects.func import FuncOp
from xdsl.ir import Attribute, Block, Operation, Region, SSAValue
from xdsl.irdl import (
    IRDLOperation,
    attr_def,
    irdl_op_definition,
    opt_attr_def,
    region_def,
    result_def,
    traits_def,
    var_operand_def,
    var_result_def,
)
from xdsl.traits import IsTerminator
from xdsl.utils.exceptions import VerifyException

from .types import BITS, BOOL, COMPLEX, EXPANSION, INT, POLICY_MODEL, POLICY_TERM, REAL, TERM, UINT


def _encode(value: Any) -> Attribute:
    if isinstance(value, bool):
        return IntegerAttr(int(value), IntegerType(1))
    if isinstance(value, int):
        if not -(1 << 63) <= value < 1 << 63:
            raise ValueError("scalar integer constants must fit in i64")
        return IntegerAttr(value, IntegerType(64))
    if isinstance(value, float):
        return FloatAttr(value, Float64Type())
    if isinstance(value, complex):
        value = (value.real, value.imag)
    if (
        isinstance(value, tuple)
        and len(value) == 2
        and all(isinstance(part, int | float) for part in value)
    ):
        return ArrayAttr([FloatAttr(float(part), Float64Type()) for part in value])
    if isinstance(value, str):
        return StringAttr(value)
    raise TypeError(f"unsupported Propaq IR attribute payload: {type(value).__name__}")


def _decode(attr: Attribute) -> Any:
    if isinstance(attr, StringAttr):
        return attr.data
    if isinstance(attr, IntegerAttr):
        return bool(attr.value.data) if attr.type == IntegerType(1) else attr.value.data
    if isinstance(attr, FloatAttr):
        return attr.value.data
    if isinstance(attr, ArrayAttr):
        if all(isinstance(part, FloatAttr) for part in attr.data):
            values = cast(Sequence[FloatAttr], attr.data)
            return tuple(part.value.data for part in values)
    return attr


def _ancestors(operation: Operation) -> Iterator[Operation]:
    current = operation
    while current.parent is not None:
        block = current.parent
        region = block.parent
        if region is None:
            return
        parent = region.parent
        if not isinstance(parent, Operation):
            return
        current = parent
        yield current


# Policy operations have fixed input and output types. Parameter loads also
# undergo schema verification against their binding before code generation.
POLICY_OP_TYPES = {
    "policy_key": ((POLICY_TERM,), (BITS,)),
    "policy_identity": ((POLICY_TERM,), (BOOL,)),
    "policy_word": ((POLICY_TERM, INT), (UINT,)),
    **{
        f"policy_{field}": ((POLICY_TERM,), (INT,))
        for field in (
            "weight",
            "layer_index",
            "n_layers",
            "basis_kind",
            "n_bits",
            "word_count",
            "n_units",
        )
    },
    "policy_param": ((POLICY_MODEL,), (BOOL, INT, UINT, REAL, BITS)),
    "policy_table": ((POLICY_MODEL, INT), (BOOL, INT, UINT, REAL)),
    "policy_next": ((POLICY_MODEL,), (UINT,)),
    "u64_cast": ((INT,), (UINT,)),
    "u64_float": ((UINT,), (REAL,)),
    "u64_invert": ((UINT,), (UINT,)),
    "u64_hash": ((UINT,), (UINT,)),
    **{
        f"u64_{op}": ((UINT, UINT), (UINT,))
        for op in ("add", "sub", "mul", "and", "or", "xor", "floordiv", "mod")
    },
    **{f"u64_{op}": ((UINT, UINT), (UINT,)) for op in ("shl", "shr")},
    **{f"u64_{op}": ((UINT, UINT), (BOOL,)) for op in ("eq", "ne", "lt", "le", "gt", "ge")},
    "exp": ((REAL,), (REAL,)),
    "pow_real": ((REAL, REAL), (REAL,)),
}

_POLICY_PARAMETER_OPS = {"policy_param", "policy_table", "policy_next"}


def _make_value_class(mnemonic: str) -> type[IRDLOperation]:
    """
    Create a distinct, registered IRDL operation class for an expression.
    """

    def verify_(self: Any) -> None:
        argc = len(self.args)
        if mnemonic in POLICY_OP_TYPES:
            inputs, outputs = POLICY_OP_TYPES[mnemonic]
            if tuple(arg.type for arg in self.args) != inputs or self.res.type not in outputs:
                raise VerifyException(f"{mnemonic} has an invalid operand or result type")
            if mnemonic in _POLICY_PARAMETER_OPS and not isinstance(self.data, StringAttr):
                raise VerifyException(f"{mnemonic} must name a bound parameter")
            return
        if mnemonic == "constant":
            if argc != 0 or "data" not in self.attributes:
                raise VerifyException("constant needs a native literal attribute and no operands")
            literal_attr = self.data
            if self.res.type in {BOOL, INT, UINT}:
                if not isinstance(literal_attr, IntegerAttr) or literal_attr.type != self.res.type:
                    raise VerifyException(
                        "integer and boolean constants need matching integer attributes"
                    )
            elif self.res.type == REAL:
                if not isinstance(literal_attr, FloatAttr) or literal_attr.type != REAL:
                    raise VerifyException("real constants need an f64 attribute")
            elif self.res.type == COMPLEX:
                if (
                    not isinstance(literal_attr, ArrayAttr)
                    or len(literal_attr.data) != 2
                    or any(
                        not isinstance(part, FloatAttr) or part.type != REAL
                        for part in literal_attr.data
                    )
                ):
                    raise VerifyException("complex constants need a pair of f64 attributes")
            else:
                raise VerifyException("constant result must be scalar")
        elif mnemonic == "call":
            if "data" not in self.attributes or not isinstance(self.attributes["data"], StringAttr):
                raise VerifyException("call needs a callee name attribute")
            module = next((op for op in _ancestors(self) if isinstance(op, ModuleOp)), None)
            if module is not None:
                callee_name = cast(StringAttr, self.attributes["data"]).data
                callees = tuple(
                    op
                    for op in module.body.block.ops
                    if isinstance(op, FuncOp) and cast(StringAttr, op.sym_name).data == callee_name
                )
                if len(callees) != 1:
                    raise VerifyException(
                        f"call references unknown or ambiguous function {callee_name!r}"
                    )
                callee = callees[0]
                callee_type = cast(FunctionType, callee.function_type)
                if tuple(value.type for value in self.args) != tuple(callee_type.inputs.data):
                    raise VerifyException(f"call to {callee_name!r} has mismatched argument types")
                if (
                    len(callee_type.outputs.data) != 1
                    or self.res.type != callee_type.outputs.data[0]
                ):
                    raise VerifyException(f"call to {callee_name!r} has mismatched result type")
        elif mnemonic == "mask":
            if argc != 2:
                raise VerifyException("mask takes a scalar and a width")
        elif mnemonic == "slice":
            if argc != 4:
                raise VerifyException("slice takes mask, start, stop, and step")
        elif mnemonic in {"count_stride", "any_stride"}:
            if argc != 3:
                raise VerifyException(f"{mnemonic} takes mask, start, and step")
        elif mnemonic == "all":
            if argc < 2:
                raise VerifyException("boolean reductions need at least two operands")
        elif mnemonic not in {"call"}:
            unary = {
                "cast",
                "promote",
                "bits",
                "units",
                "width",
                "count",
                "any",
                "to_int",
                "prefix_parity",
                "real",
                "imag",
                "sin",
                "cos",
                "sqrt",
                "conj",
                "not",
                "neg",
                "invert",
                "adjoint",
            }
            binary = {
                "with_bits",
                "bit",
                "interleave",
                "add",
                "sub",
                "mul",
                "div",
                "floordiv",
                "mod",
                "and",
                "or",
                "xor",
                "shl",
                "shr",
                "pow",
                "eq",
                "ne",
                "lt",
                "le",
                "gt",
                "ge",
                "product",
            }
            if mnemonic == "any" and argc > 1:
                if any(argument.type != BOOL for argument in self.args) or self.res.type != BOOL:
                    raise VerifyException("multi operand any is a boolean reduction")
            elif mnemonic in unary and argc != 1:
                raise VerifyException(f"{mnemonic} takes one operand")
            if mnemonic in binary and argc != 2:
                raise VerifyException(f"{mnemonic} takes two operands")
        if mnemonic in {"bits", "units"} and self.args[0].type != TERM:
            raise VerifyException(f"{mnemonic} expects a term")
        if mnemonic == "width" and self.args[0].type != BITS:
            raise VerifyException("width expects a bit mask")
        if mnemonic == "with_bits" and (self.args[0].type != TERM or self.args[1].type != BITS):
            raise VerifyException("with_bits expects term and bit mask")
        if (
            mnemonic
            in {
                "slice",
                "count",
                "count_stride",
                "any",
                "any_stride",
                "to_int",
                "prefix_parity",
                "interleave",
            }
            and (mnemonic != "any" or argc == 1)
            and self.args[0].type != BITS
        ):
            raise VerifyException(f"{mnemonic} expects a bit mask as its first operand")
        if mnemonic == "any" and argc == 1 and (self.args[0].type != BITS or self.res.type != BOOL):
            raise VerifyException("single operand any expects a bit mask and returns bool")
        if mnemonic == "promote" and self.res.type != EXPANSION:
            raise VerifyException("promote returns an expansion")
        if mnemonic in {"and", "or", "xor"} and self.res.type == BOOL:
            if any(argument.type != BOOL for argument in self.args):
                raise VerifyException("boolean logic expects boolean operands")

        result = self.res.type
        arg_types = tuple(argument.type for argument in self.args)
        fixed_results = {
            "bits": BITS,
            "slice": BITS,
            "mask": BITS,
            "interleave": BITS,
            "prefix_parity": BITS,
            "units": INT,
            "width": INT,
            "bit": INT,
            "count": INT,
            "count_stride": INT,
            "to_int": INT,
            "any": BOOL,
            "any_stride": BOOL,
            "all": BOOL,
            "not": BOOL,
            "eq": BOOL,
            "ne": BOOL,
            "lt": BOOL,
            "le": BOOL,
            "gt": BOOL,
            "ge": BOOL,
            "real": REAL,
            "imag": REAL,
            "sin": REAL,
            "cos": REAL,
            "sqrt": REAL,
            "conj": COMPLEX,
            "with_bits": TERM,
        }
        if mnemonic in fixed_results and result != fixed_results[mnemonic]:
            raise VerifyException(f"{mnemonic} must return {fixed_results[mnemonic]}")
        if mnemonic == "bits" and arg_types != (TERM,):
            raise VerifyException("bits expects a term")
        if mnemonic == "units" and arg_types != (TERM,):
            raise VerifyException("units expects a term")
        if mnemonic == "width" and arg_types != (BITS,):
            raise VerifyException("width expects a bit mask")
        if mnemonic == "with_bits" and arg_types != (TERM, BITS):
            raise VerifyException("with_bits expects term and bit mask")
        if mnemonic == "mask" and arg_types != (INT, INT):
            raise VerifyException("mask expects integer width and scalar operands")
        if mnemonic == "slice" and arg_types != (BITS, INT, INT, INT):
            raise VerifyException("slice expects bit mask and integer indices")
        if mnemonic == "interleave" and arg_types != (BITS, BITS):
            raise VerifyException("interleave expects two bit masks")
        if mnemonic in {"count", "to_int", "prefix_parity"} and arg_types != (BITS,):
            raise VerifyException(f"{mnemonic} expects one bit mask")
        if mnemonic == "any" and argc == 1 and arg_types != (BITS,):
            raise VerifyException("single operand any expects one bit mask")
        if mnemonic in {"count_stride", "any_stride"} and arg_types != (BITS, INT, INT):
            raise VerifyException(f"{mnemonic} expects a mask and integer stride arguments")
        if mnemonic == "bit" and (arg_types[0] != BITS or arg_types[1] != INT):
            raise VerifyException("bit expects a mask and integer index")
        if mnemonic in {"sin", "cos", "sqrt"} and arg_types != (REAL,):
            raise VerifyException(f"{mnemonic} expects one real value")
        if mnemonic in {"real", "imag", "conj"}:
            expected_type = COMPLEX
            if arg_types != (expected_type,):
                raise VerifyException(f"{mnemonic} expects one complex value")
        if mnemonic == "not" and arg_types != (BOOL,):
            raise VerifyException("not expects one boolean value")
        if mnemonic == "promote":
            if result != EXPANSION or arg_types[0] not in {TERM, INT, REAL, COMPLEX, BOOL}:
                raise VerifyException("promote takes a term or scalar and returns an expansion")
        if mnemonic in {"product", "adjoint"}:
            if result != EXPANSION or any(value_type != EXPANSION for value_type in arg_types):
                raise VerifyException(f"{mnemonic} takes and returns expansions")
        if mnemonic == "neg":
            operand_type = arg_types[0]
            expected = (
                EXPANSION if operand_type == TERM else INT if operand_type == BOOL else operand_type
            )
            if (
                operand_type not in {INT, REAL, COMPLEX, BOOL, TERM, EXPANSION}
                or result != expected
            ):
                raise VerifyException("neg requires a numeric operand, promoting bools and terms")
        if mnemonic == "cast" and result not in {INT, REAL, COMPLEX, BOOL}:
            raise VerifyException("cast target must be a scalar type")
        if (
            mnemonic in {"add", "sub"}
            and result == EXPANSION
            and arg_types != (EXPANSION, EXPANSION)
        ):
            raise VerifyException(f"expansion {mnemonic} takes two expansions")
        if (
            mnemonic == "mul"
            and result == EXPANSION
            and not (arg_types[0] in {INT, REAL, COMPLEX, BOOL} and arg_types[1] == EXPANSION)
        ):
            raise VerifyException("expansion multiplication takes scalar then expansion")
        if mnemonic in {"add", "sub", "mul"}:
            if result != EXPANSION and (
                result not in {INT, REAL, COMPLEX}
                or any(value_type not in {INT, REAL, COMPLEX, BOOL} for value_type in arg_types)
            ):
                raise VerifyException(f"scalar {mnemonic} needs scalar operands and result")
        if mnemonic == "div" and (
            result not in {REAL, COMPLEX}
            or any(value_type not in {INT, REAL, COMPLEX, BOOL} for value_type in arg_types)
        ):
            raise VerifyException("division needs scalar operands and real or complex result")
        if mnemonic in {"floordiv", "mod"} and (result != INT or arg_types != (INT, INT)):
            raise VerifyException(f"{mnemonic} requires integer operands and result")
        if mnemonic == "pow" and (
            result != COMPLEX
            or arg_types[1] != INT
            or arg_types[0] not in {INT, REAL, COMPLEX, BOOL}
        ):
            raise VerifyException("pow needs a scalar base, integer exponent, and complex result")
        if mnemonic in {"and", "or", "xor"}:
            if result == BITS:
                if arg_types[0] != BITS or arg_types[1] not in {BITS, INT}:
                    raise VerifyException("bitmask logic expects a mask and mask or integer")
            elif result == INT and arg_types != (INT, INT):
                raise VerifyException("integer bitwise logic needs integer operands")
            elif result not in {BITS, INT, BOOL}:
                raise VerifyException("bitwise logic has an invalid result type")
        if mnemonic in {"shl", "shr"}:
            if result == BITS and arg_types != (BITS, INT):
                raise VerifyException("mask shifts take a mask and integer shift count")
            if result == INT and arg_types != (INT, INT):
                raise VerifyException("integer shifts need integer operands")
            if result not in {BITS, INT}:
                raise VerifyException("shift has an invalid result type")
        if mnemonic in {"eq", "ne", "lt", "le", "gt", "ge"} and result != BOOL:
            raise VerifyException("comparisons return bool")
        if mnemonic in {"eq", "ne"}:
            if (
                len(arg_types) != 2
                or not (arg_types[0] == arg_types[1] and arg_types[0] in {BITS, TERM})
                and any(value_type not in {INT, REAL, COMPLEX, BOOL} for value_type in arg_types)
            ):
                raise VerifyException("equality compares matching terms/masks or scalar values")
        if mnemonic in {"lt", "le", "gt", "ge"} and any(
            value_type not in {INT, REAL, COMPLEX, BOOL} for value_type in arg_types
        ):
            raise VerifyException("ordered comparisons require scalar operands")
        if mnemonic == "all" and any(value_type != BOOL for value_type in arg_types):
            raise VerifyException("all expects boolean operands")

    cls = type(
        "".join(part.title() for part in mnemonic.split("_")) + "Op",
        (IRDLOperation,),
        {
            "name": f"propaq.{mnemonic}",
            "args": var_operand_def(Attribute),
            "res": result_def(Attribute),
            "data": opt_attr_def(Attribute),
            "verify_": verify_,
            "__module__": __name__,
        },
    )
    return irdl_op_definition(cls)


VALUE_OPS: dict[str, type[IRDLOperation]] = {}


def _register(mnemonic: str) -> type[IRDLOperation]:
    op = _make_value_class(mnemonic)
    VALUE_OPS[mnemonic] = op
    globals()[op.__name__] = op
    return op


# Every expression has its own operation class and printed operation name.
for _name in (
    "constant",
    "cast",
    "promote",
    "call",
    "bits",
    "units",
    "width",
    "with_bits",
    "slice",
    "mask",
    "bit",
    "count",
    "count_stride",
    "any",
    "any_stride",
    "to_int",
    "prefix_parity",
    "interleave",
    "real",
    "imag",
    "sin",
    "cos",
    "sqrt",
    "conj",
    "all",
    "not",
    "neg",
    "invert",
    "add",
    "sub",
    "mul",
    "div",
    "floordiv",
    "mod",
    "and",
    "or",
    "xor",
    "shl",
    "shr",
    "pow",
    "eq",
    "ne",
    "lt",
    "le",
    "gt",
    "ge",
    "product",
    "adjoint",
):
    _register(_name)

for _name in POLICY_OP_TYPES:
    _register(_name)


@irdl_op_definition
class ReturnOp(IRDLOperation):
    """
    Return one value from a basis function.
    """

    name = "propaq.return"
    values = var_operand_def(Attribute)
    traits = traits_def(IsTerminator())

    def verify_(self: ReturnOp) -> None:
        """
        Check return arity and the enclosing function's result type.
        """
        if len(self.values) != 1:
            raise VerifyException("basis functions return exactly one value")
        function = next((op for op in _ancestors(self) if isinstance(op, FuncOp)), None)
        if function is not None:
            function_type = cast(FunctionType, function.function_type)
            if tuple(value.type for value in self.values) != tuple(function_type.outputs.data):
                raise VerifyException("return type must match the enclosing function result")


@irdl_op_definition
class YieldOp(IRDLOperation):
    """
    Yield carried values from a structured region.
    """

    name = "propaq.yield"
    values = var_operand_def(Attribute)
    traits = traits_def(IsTerminator())

    def verify_(self: YieldOp) -> None:
        """
        Require an enclosing structured control-flow operation.
        """
        parent = next(_ancestors(self), None)
        if not isinstance(parent, IfOp | LoopOp):
            raise VerifyException("yield is only valid at the end of an if or loop region")


@irdl_op_definition
class EmitOp(IRDLOperation):
    """
    Terminate an action kernel by emitting an expansion.
    """

    name = "propaq.emit"
    values = var_operand_def(Attribute)
    traits = traits_def(IsTerminator())

    def verify_(self: EmitOp) -> None:
        """
        Check the emitted expansion and kernel function signature.
        """
        if len(self.values) != 1 or self.values[0].type != EXPANSION:
            raise VerifyException("emit terminator takes exactly one expansion")
        function = next((op for op in _ancestors(self) if isinstance(op, FuncOp)), None)
        if function is not None:
            function_type = cast(FunctionType, function.function_type)
            if function_type.outputs.data:
                raise VerifyException("emit terminators require a void kernel function")
            if "propaq.kernel" not in function.attributes:
                raise VerifyException("emit terminators are only valid in lowered kernel functions")


@irdl_op_definition
class UnreachableOp(IRDLOperation):
    """
    Mark a function path that terminates in every preceding branch.
    """

    name = "propaq.unreachable"
    traits = traits_def(IsTerminator())


@irdl_op_definition
class IfOp(IRDLOperation):
    """
    Structured conditional with SSA results for continuing branches.
    """

    name = "propaq.if"
    condition = var_operand_def(Attribute)
    res = var_result_def(Attribute)
    then_region = region_def()
    else_region = region_def()

    def verify_(self: IfOp) -> None:
        """
        Check the condition, branch terminators, and yielded result types.
        """
        if len(self.condition) != 1 or self.condition[0].type != BOOL:
            raise VerifyException("if condition must be boolean")
        continuing = 0
        for region in (self.then_region, self.else_region):
            if len(region.blocks) != 1 or not region.block.last_op:
                raise VerifyException("if regions need one block and a terminator")
            if region.block.args:
                raise VerifyException("if regions cannot take block arguments")
            terminator = region.block.last_op
            if isinstance(terminator, ReturnOp | EmitOp | UnreachableOp):
                continue
            if not isinstance(terminator, YieldOp):
                raise VerifyException("if regions must end in yield or return")
            continuing += 1
            if tuple(value.type for value in terminator.values) != tuple(
                result.type for result in self.results
            ):
                raise VerifyException("if yield types must match result types")
        if continuing == 0 and len(self.results):
            raise VerifyException("if needs at least one continuing branch")


@irdl_op_definition
class LoopOp(IRDLOperation):
    """
    Structured loop with an induction value and carried SSA values.
    """

    name = "propaq.loop"
    operands_ = var_operand_def(Attribute)
    res = var_result_def(Attribute)
    body = region_def()
    kind = attr_def(StringAttr)
    n_bounds = attr_def(IntegerAttr)

    def verify_(self: LoopOp) -> None:
        """
        Check loop bounds, block arguments, and carried result types.
        """
        kind = self.kind
        n_bounds = self.n_bounds
        if not isinstance(kind, StringAttr) or kind.data not in {"range", "subsets"}:
            raise VerifyException("loop kind must be range or subsets")
        if not isinstance(n_bounds, IntegerAttr):
            raise VerifyException("loop needs a bound count")
        count = n_bounds.value.data
        if count != (2 if kind.data == "range" else 1):
            raise VerifyException("loop has wrong number of bounds")
        if len(self.operands) != count + len(self.results):
            raise VerifyException("loop operand count does not match bounds and carried values")
        expected_bound_type = INT if kind.data == "range" else BITS
        if any(value.type != expected_bound_type for value in self.operands[:count]):
            raise VerifyException("loop bounds have the wrong type for loop kind")
        if tuple(value.type for value in self.operands[count:]) != tuple(
            result.type for result in self.results
        ):
            raise VerifyException("loop carried operands and results must have matching types")
        if len(self.body.blocks) != 1:
            raise VerifyException("loop body must have one block")
        block = self.body.block
        induction_type = IntegerType(64) if kind.data == "range" else BITS
        expected = (induction_type, *(result.type for result in self.results))
        if tuple(arg.type for arg in block.args) != expected:
            raise VerifyException(
                "loop body arguments must be induction value followed by carried values"
            )
        if not block.last_op:
            raise VerifyException("loop body needs a terminator")
        terminator = block.last_op
        if isinstance(terminator, ReturnOp | EmitOp | UnreachableOp):
            return
        if not isinstance(terminator, YieldOp) or tuple(v.type for v in terminator.values) != tuple(
            r.type for r in self.results
        ):
            raise VerifyException("loop yield types must match carried result types")


def make_value(
    mnemonic: str,
    result_type: Attribute,
    args: tuple[SSAValue, ...] = (),
    value: Any = None,
    location: LocationAttr | None = None,
) -> SSAValue:
    """
    Build an expression op detached from a block and return its single result.
    """
    op_class = VALUE_OPS[mnemonic]
    attrs: dict[str, Attribute]
    if mnemonic == "constant" and result_type == UINT:
        attrs = {"data": IntegerAttr(value, UINT)}
    else:
        attrs = {"data": _encode(value)} if value is not None else {}
    op = op_class.build(operands=[list(args)], result_types=[result_type], attributes=attrs)
    if location is not None:
        op.location = location
    return op.results[0]


def make_if(
    condition: SSAValue,
    then_block: Block,
    else_block: Block,
    result_types: Sequence[Attribute] = (),
    location: LocationAttr | None = None,
) -> IfOp:
    """
    Create a conditional with its two region blocks and result types.
    """
    op = IfOp.build(
        operands=[[condition]],
        result_types=[list(result_types)],
        regions=[Region(then_block), Region(else_block)],
    )
    if location is not None:
        op.location = location
    return op


def make_loop(
    kind: str,
    bounds: Sequence[SSAValue],
    iter_args: Sequence[SSAValue],
    body_block: Block,
    location: LocationAttr | None = None,
) -> LoopOp:
    """
    Create a loop with bounds, carried values, and a body block.
    """
    op = LoopOp.build(
        operands=[list(bounds) + list(iter_args)],
        result_types=[list(arg.type for arg in iter_args)],
        attributes={
            "kind": StringAttr(kind),
            "n_bounds": IntegerAttr(len(bounds), IntegerType(64)),
        },
        regions=[Region(body_block)],
    )
    if location is not None:
        op.location = location
    return op


def make_return(values: Sequence[SSAValue] = (), location: LocationAttr | None = None) -> ReturnOp:
    """
    Create a typed function return terminator.
    """
    op = ReturnOp.build(operands=[list(values)])
    if location is not None:
        op.location = location
    return op


def make_yield(values: Sequence[SSAValue] = (), location: LocationAttr | None = None) -> YieldOp:
    """
    Create a structured-region yield terminator.
    """
    op = YieldOp.build(operands=[list(values)])
    if location is not None:
        op.location = location
    return op


def make_emit(values: Sequence[SSAValue] = (), location: LocationAttr | None = None) -> EmitOp:
    """
    Create an expansion-emission terminator.
    """
    op = EmitOp.build(operands=[list(values)])
    if location is not None:
        op.location = location
    return op


def make_unreachable(location: LocationAttr | None = None) -> UnreachableOp:
    """
    Create a terminator for a path proven to be unreachable.
    """
    op = UnreachableOp.build()
    if location is not None:
        op.location = location
    return op


def emit_value(block: Block, value: SSAValue) -> SSAValue:
    """
    Insert a detached expression and all detached expression dependencies.
    """
    op = value.owner
    if not isinstance(op, Operation) or op.parent is not None:
        return value
    for operand in op.operands:
        if isinstance(operand, SSAValue):
            emit_value(block, operand)
    block.add_op(op)
    return value


def opcode(value: SSAValue) -> str:
    """
    Return the Propaq operation mnemonic or `argument`.
    """
    if isinstance(value, Block) or not isinstance(value.owner, Operation):
        return "argument"
    name = value.owner.name
    return name.split(".", 1)[1] if name.startswith("propaq.") else name


def operands(value: SSAValue) -> tuple[SSAValue, ...]:
    """
    Return the SSA operands of an operation result.
    """
    owner = value.owner
    return tuple(owner.operands) if isinstance(owner, Operation) else ()


def literal(value: SSAValue) -> Any:
    """
    Decode a native operation attribute payload.
    """
    owner = value.owner
    if isinstance(owner, Operation) and "data" in owner.attributes:
        return _decode(owner.attributes["data"])
    return None


def type_of(value: SSAValue) -> Attribute:
    """
    Return a value's xDSL type attribute.
    """
    return value.type


def same(lhs: SSAValue, rhs: SSAValue) -> bool:
    """
    Compare expression structure and block argument identity.
    """
    if lhs is rhs:
        return True
    left, right = lhs.owner, rhs.owner
    if not isinstance(left, Operation) or not isinstance(right, Operation):
        return False
    return (
        left.name == right.name
        and lhs.type == rhs.type
        and literal(lhs) == literal(rhs)
        and len(left.operands) == len(right.operands)
        and all(same(a, b) for a, b in zip(left.operands, right.operands))
    )


def expression_key(value: SSAValue) -> tuple[Any, ...]:
    """
    Return a structural key for an expression SSA value.
    """
    owner = value.owner
    if not isinstance(owner, Operation):
        return ("arg", id(value))
    return (
        owner.name,
        str(value.type),
        repr(literal(value)),
        tuple(expression_key(arg) for arg in owner.operands),
    )


__all__ = [
    "VALUE_OPS",
    "ReturnOp",
    "YieldOp",
    "EmitOp",
    "UnreachableOp",
    "IfOp",
    "LoopOp",
    "make_value",
    "make_if",
    "make_loop",
    "make_return",
    "make_yield",
    "make_emit",
    "make_unreachable",
    "emit_value",
    "opcode",
    "operands",
    "literal",
    "type_of",
    "same",
    "expression_key",
    *(operation.__name__ for operation in VALUE_OPS.values()),
]
