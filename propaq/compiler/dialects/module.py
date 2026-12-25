"""
Module and function construction plus stable identity helpers.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from io import StringIO
from typing import cast

from xdsl.dialects.builtin import (
    ArrayAttr,
    FileLineColLoc,
    FunctionType,
    IntAttr,
    IntegerAttr,
    IntegerType,
    LocationAttr,
    ModuleOp,
    StringAttr,
)
from xdsl.dialects.func import FuncOp
from xdsl.ir import Attribute, Block, BlockArgument, Region, SSAValue
from xdsl.printer import Printer
from xdsl.utils.exceptions import VerifyException


def make_block(arg_types: Sequence[Attribute] = ()) -> Block:
    """
    Create a block with the requested SSA argument types.
    """
    return Block(arg_types=arg_types)


def make_function(
    name: str,
    arg_names: Sequence[str],
    arg_types: Sequence[Attribute],
    result_type: Attribute,
    body_block: Block,
    mutated_arguments: Sequence[str] = (),
) -> FuncOp:
    """
    Wrap a body block in a builtin func.func with one typed result.
    """
    if len(body_block.args) != len(arg_names) or len(arg_types) != len(arg_names):
        raise ValueError(
            "function argument names, types, and block arguments must have equal length"
        )
    for argument, arg_name in zip(body_block.args, arg_names):
        argument.name_hint = arg_name
    function = FuncOp.from_region(name, arg_types, [result_type], Region(body_block))
    if mutated_arguments:
        function.attributes["propaq.mutated_arguments"] = ArrayAttr(
            [StringAttr(argument) for argument in mutated_arguments]
        )
    return function


def make_module(
    name: str,
    bits_per_unit: int,
    functions: Sequence[FuncOp],
    clifford_frame: bool = False,
) -> ModuleOp:
    """
    Build a module with basis metadata and function definitions.
    """
    module = ModuleOp(
        list(functions),
        attributes={
            "propaq.name": StringAttr(name),
            "propaq.bits_per_unit": IntegerAttr(bits_per_unit, IntegerType(64)),
            "propaq.clifford_frame": IntegerAttr(int(clifford_frame), IntegerType(1)),
        },
    )
    return module


def functions(module: ModuleOp) -> tuple[FuncOp, ...]:
    """
    Return functions in module order.
    """
    return tuple(op for op in module.body.block.ops if isinstance(op, FuncOp))


def function_name(function: FuncOp) -> str:
    """
    Return a function's symbol name.
    """
    return cast(StringAttr, function.sym_name).data


def function_args(function: FuncOp) -> tuple[BlockArgument, ...]:
    """
    Return the entry block arguments.
    """
    return tuple(function.body.block.args)


def result_type(function: FuncOp) -> Attribute:
    """
    Return the function's single result type.
    """
    function_type = cast(FunctionType, function.function_type)
    outputs = function_type.outputs.data
    if len(outputs) != 1:
        raise VerifyException("Propaq functions must have one result")
    return cast(Attribute, outputs[0])


def module_name(module: ModuleOp) -> str:
    """
    Return the basis name stored on the module.
    """
    return cast(StringAttr, module.attributes["propaq.name"]).data


def bits_per_unit(module: ModuleOp) -> int:
    """
    Return the basis bit width per unit.
    """
    return cast(IntegerAttr, module.attributes["propaq.bits_per_unit"]).value.data


def clifford_frame(module: ModuleOp) -> bool:
    """
    Return whether the basis declares a Clifford frame.
    """
    return bool(cast(IntegerAttr, module.attributes["propaq.clifford_frame"]).value.data)


def stable_print(module: ModuleOp) -> str:
    """
    Return the canonical generic xDSL assembly used for caches.
    """
    module = module.clone()
    names = []
    for operation in module.walk():
        for result in operation.results:
            names.append((result, result.name_hint))
        for region in operation.regions:
            for block in region.blocks:
                for argument in block.args:
                    names.append((argument, argument.name_hint))
    for value, _ in names:
        value.name_hint = ""
    stream = StringIO()
    printer = Printer(stream=stream, print_generic_format=True, print_debuginfo=False)
    printer.print_op(module)
    return stream.getvalue()


def source_location(filename: str, line: int, column: int = 0) -> LocationAttr:
    """
    Construct a stable file/line/column xDSL location for imported AST nodes.
    """
    return FileLineColLoc(
        StringAttr(filename),
        IntAttr(line),
        IntAttr(column),
    )


def stable_digest(module: ModuleOp) -> str:
    """
    Hash the canonical generic module assembly.
    """
    return hashlib.sha256(stable_print(module).encode()).hexdigest()


def verify_program(module: ModuleOp) -> None:
    """
    Verify the module and structured SSA visibility for its single-block regions.
    """
    module.verify()

    def verify_region(region: Region, inherited: set[SSAValue]) -> None:
        if len(region.blocks) != 1:
            raise VerifyException("Propaq structured regions must contain exactly one block")
        verify_block(region.block, inherited)

    def verify_block(block: Block, inherited: set[SSAValue]) -> None:
        available = set(inherited)
        available.update(block.args)
        for operation in block.ops:
            missing = [operand for operand in operation.operands if operand not in available]
            if missing:
                raise VerifyException(
                    f"{operation.name} uses an SSA value outside its dominating scope"
                )
            region_scope = set() if isinstance(operation, FuncOp) else available
            for region in operation.regions:
                verify_region(region, region_scope)
            available.update(operation.results)

    verify_block(module.body.block, set())
