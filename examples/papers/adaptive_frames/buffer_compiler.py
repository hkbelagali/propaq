"""Compile source-visible numeric buffer kernels through xDSL and LLVM.

This experimental extension handles flat f64 buffers, scalar arithmetic,
conditions and range loops. Buffer reads and stores have native bounds checks.
The caller owns all buffers and must keep the compiled program alive.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Protocol

from xdsl.dialects.builtin import ModuleOp
from xdsl.ir import SSAValue

from propaq.compiler.codegen.jit import JitModule, jit_compile
from propaq.compiler.codegen.lowering import _FunctionLowerer, _ProgramEmitter
from propaq.compiler.dialects import (
    INT,
    REAL,
    emit_value,
    function_name,
    functions,
    make_module,
    verify_program,
)
from propaq.compiler.frontend import BasisCompileError, _Frontend

from .buffer_ops import BUFFER, BufferLoadOp, BufferStoreOp


class FloatBuffer(Protocol):
    """Source-level interface for native f64 buffers in numeric kernels."""

    def __getitem__(self, index: int) -> float:
        """Read an element with a native bounds check."""
        ...

    def store(self, index: int, value: float) -> None:
        """Write an element with a native bounds check."""
        ...


@dataclass(frozen=True)
class BufferKernel:
    """Describe a function taking buffers followed by an optional row count.

    Functions return an integer status. Zero indicates success. Use
    buffer[index] for reads and buffer.store(index, value) for stores.
    Buffer objects describe native memory and have no Python evaluation path.
    """

    function: Callable[..., int]
    buffers: int
    counted: bool = False


@dataclass(frozen=True)
class BufferProgram:
    """Own executable kernels and their inspectable xDSL and LLVM programs.

    The native ABI is i64(BufferDescriptor*, i64). Each descriptor holds an f64
    pointer, an i64 element count and an i64 writable flag. The second argument
    is the row count. Input descriptors must have a zero writable flag.
    Status 1 means a bounds error. Other nonzero statuses belong to the kernel.
    """

    owner: JitModule
    ir: ModuleOp
    llvm_ir: str
    addresses: dict[str, int]


class _BufferFrontend(_Frontend):
    method_family = "buffer kernel"

    def _subscript(self, node, env):
        buffer = self._expression(node.value, env)
        if buffer.type != BUFFER:
            return super()._subscript(node, env)
        index = self._coerce(self._expression(node.slice, env), INT, node)
        return BufferLoadOp(operands=[buffer, index], result_types=[REAL]).value

    def _expression_statement(self, node, env, block):
        call = node.value
        if not (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == "store"
            and len(call.args) == 2
            and not call.keywords
        ):
            return False
        buffer = self._expression(call.func.value, env)
        if buffer.type != BUFFER:
            self._error(node, "store requires a numeric buffer")
        index = self._coerce(self._expression(call.args[0], env), INT, node)
        value = self._coerce(self._expression(call.args[1], env), REAL, node)
        for operand in (buffer, index, value):
            emit_value(block, operand)
        block.add_op(BufferStoreOp(operands=[buffer, index, value], result_types=[INT]))
        return True


class _BufferEmitter(_ProgramEmitter):
    def __init__(self, module):
        """Reuse scalar and structured LLVM lowering with a bounded buffer ABI."""
        super().__init__(
            module, 0, 0, 1, 0, api_type=None, mode="buffer", function_map={}, callbacks={}
        )
        self.buffer_type = self.ir.LiteralStructType([self.double_ptr, self.i64, self.i64])

    def _type(self, attr):
        return self.buffer_type if attr == BUFFER else super()._type(attr)

    def _from_llvm(self, builder, attr, value, width_hint=None):
        if attr == BUFFER:
            return value
        return super()._from_llvm(builder, attr, value, width_hint)

    def _to_llvm(self, builder, value, result):
        return result if value.type == BUFFER else super()._to_llvm(builder, value, result)

    def _fail_when(self, builder, condition, code=1):
        with builder.if_then(condition):
            builder.ret(self._c(self.i64, 1))

    def _eval(self, value: SSAValue, env: dict[SSAValue, Any], builder):
        if value in env:
            return env[value]
        operation = value.owner
        if isinstance(operation, BufferLoadOp | BufferStoreOp):
            buffer = self._eval(operation.buffer, env, builder)
            index = self._eval(operation.index, env, builder)
            length = builder.extract_value(buffer, 1)
            # Unsigned comparison also rejects negative signed indices.
            self._fail_when(builder, builder.icmp_unsigned(">=", index, length))
            pointer = builder.gep(builder.extract_value(buffer, 0), [index])
            if isinstance(operation, BufferLoadOp):
                result = builder.load(pointer)
            else:
                self._fail_when(
                    builder,
                    builder.icmp_unsigned(
                        "==", builder.extract_value(buffer, 2), self._c(self.i64, 0)
                    ),
                )
                builder.store(self._eval(operation.value, env, builder), pointer)
                result = self._c(self.i64, 0)
            env[value] = result
            return result
        return super()._eval(value, env, builder)


def compile_buffer_program(kernels: Mapping[str, BufferKernel]) -> BufferProgram:
    """Verify numeric source kernels and compile checked native entry points.

    This operation compiles code but does not invoke the kernels. Export names
    must match the source function names. No native code is cached globally.
    The returned program owns all function addresses until it is released.
    """
    from llvmlite import binding, ir

    if not kernels:
        raise ValueError("at least one buffer kernel is required")
    namespace = SimpleNamespace(__name__="BufferKernels")
    for name, kernel in kernels.items():
        if name != kernel.function.__name__ or kernel.buffers < 1:
            raise ValueError("kernel names must match their source and need positive buffer counts")
        setattr(namespace, name, kernel.function)
    frontend = _BufferFrontend(namespace)
    for name, kernel in kernels.items():
        frontend.return_types = {name: INT}
        frontend._method(name, [BUFFER] * kernel.buffers + ([INT] if kernel.counted else []))
    source = make_module("BufferKernels", 0, frontend.functions)
    verify_program(source)
    module = ir.Module(name="propaq.buffer_kernels")
    module.triple = binding.get_default_triple()
    emitter = _BufferEmitter(module)
    addresses = {}
    for function in functions(source):
        name = function_name(function)
        kernel = kernels[name]
        types = [emitter.buffer_type] * kernel.buffers + ([emitter.i64] if kernel.counted else [])
        # The shared structured lowerer reserves two unused context arguments.
        types += [emitter.i64, emitter.i64]
        body = ir.Function(module, ir.FunctionType(emitter.i64, types), name=f"_{name}")
        body.linkage = "internal"
        _FunctionLowerer(emitter, function, body, "buffer").run()
        entry = ir.Function(
            module,
            ir.FunctionType(emitter.i64, [emitter.buffer_type.as_pointer(), emitter.i64]),
            name=name,
        )
        builder = ir.IRBuilder(entry.append_basic_block("entry"))
        args = [
            builder.load(builder.gep(entry.args[0], [ir.Constant(emitter.i64, index)]))
            for index in range(kernel.buffers)
        ]
        if kernel.counted:
            args.append(entry.args[1])
        args += [ir.Constant(emitter.i64, 0), ir.Constant(emitter.i64, 0)]
        builder.ret(builder.call(body, args))
    llvm_ir = str(module)
    owner = jit_compile(llvm_ir)
    for name in kernels:
        address = owner.engine.get_function_address(name)
        if not address:
            raise BasisCompileError(f"LLVM did not export buffer kernel {name}")
        addresses[name] = address
    return BufferProgram(owner, source, llvm_ir, addresses)
