"""Finite-domain action replay controls for the closed engine workloads."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from propaq import _rust_core
from propaq.compiler.codegen.abi import RUNTIME_API_FIELDS
from propaq.compiler.codegen.jit import JitModule, jit_compile

if TYPE_CHECKING:
    from propaq.compiler.codegen.lowering import CompiledProgram

Branch = tuple[int, complex]
Signature = tuple[Branch, ...]
Capture = tuple[int, list[int], complex]


def key_integer(words: list[int]) -> int:
    """Decode little-endian key words without changing their width."""
    return sum(word << (64 * index) for index, word in enumerate(words))


def signature_index(key: int) -> int:
    """Select the active label and spectator weight modulo four."""
    return (key & 15) + 16 * ((key >> 4).bit_count() % 4)


@dataclass(frozen=True)
class ReplayTable:
    """Validated branches for every source in one closed input key set.

    The compact selector is accepted only after exhaustive capture validation.
    These tables are benchmark controls for four fixed gates, not a basis API.
    """

    generators: tuple[int, ...]
    angles: tuple[float, ...]
    signatures: tuple[Signature | None, ...]
    word_count: int
    validated_rows: int

    def __post_init__(self) -> None:
        if (
            self.word_count < 1
            or not self.generators
            or len(set(self.generators)) != len(self.generators)
            or any(not 0 <= key < 16 for key in self.generators)
            or len(self.angles) != len(self.generators)
            or any(not math.isfinite(angle) for angle in self.angles)
            or len(self.signatures) != 64 * len(self.generators)
            or not any(row is not None for row in self.signatures)
        ):
            raise ValueError("invalid replay table dimensions or gate inputs")
        for row in self.signatures:
            if row is not None and any(
                not 0 <= delta < 16
                or not math.isfinite(factor.real)
                or not math.isfinite(factor.imag)
                for delta, factor in row
            ):
                raise ValueError("invalid replay branch")

    @classmethod
    def from_captures(
        cls,
        keys: list[list[int]],
        generators: tuple[int, ...],
        angles: tuple[float, ...],
        captures: list[list[Capture]],
    ) -> ReplayTable:
        """Reject unclosed keys, differing signatures and invalid capture rows."""
        if not keys or len(generators) != len(angles) or len(captures) != len(angles):
            raise ValueError("replay needs keys and matching gate captures")
        if len(set(generators)) != len(generators) or not generators:
            raise ValueError("replay generators must be distinct")
        width = len(keys[0])
        if not width or any(len(key) != width for key in keys):
            raise ValueError("replay key widths must match")
        if any(not 0 <= word < 1 << 64 for key in keys for word in key):
            raise ValueError("replay words must fit unsigned 64-bit storage")
        integers = [key_integer(key) for key in keys]
        domain = set(integers)
        if len(domain) != len(keys):
            raise ValueError("replay keys must be distinct")
        signatures: list[Signature | None] = [None] * (64 * len(angles))
        for gate, captured in enumerate(captures):
            rows: list[list[Branch]] = [[] for _ in keys]
            previous = -1
            for row, destination, factor in captured:
                if row < previous or not 0 <= row < len(keys) or len(destination) != width:
                    raise ValueError("invalid captured row order or key width")
                previous = row
                child = key_integer(destination)
                delta = integers[row] ^ child
                if child not in domain or delta >> 4:
                    raise ValueError("replay action must preserve the closed spectator keys")
                rows[row].append((delta, factor))
            for key, branches in zip(integers, rows, strict=True):
                signature = tuple(branches)
                if len({delta for delta, _ in signature}) != len(signature):
                    raise ValueError("capture has duplicate destinations")
                index = gate * 64 + signature_index(key)
                if signatures[index] is not None and signatures[index] != signature:
                    raise ValueError("spectator selector does not determine the action")
                signatures[index] = signature
        return cls(generators, angles, tuple(signatures), width, len(keys) * len(angles))

    @property
    def max_branches(self) -> int:
        """Return the fixed kernel capacity including empty signatures."""
        return max(1, max(len(row) for row in self.signatures if row is not None))

    @property
    def digest(self) -> str:
        """Identify all captured factors, gate inputs and key deltas."""
        content = (
            self.generators,
            [angle.hex() for angle in self.angles],
            [
                None
                if row is None
                else [(key, factor.real.hex(), factor.imag.hex()) for key, factor in row]
                for row in self.signatures
            ],
            self.word_count,
        )
        return hashlib.sha256(json.dumps(content).encode()).hexdigest()


@dataclass(frozen=True)
class ReplayKernel:
    """Own the table and native code until every descriptor call returns."""

    table: ReplayTable
    jit: JitModule
    module_ir: str

    def descriptor(
        self, program: CompiledProgram, mode: Literal["arena", "fixed"], folded: bool
    ) -> Any:
        """Retain original queries and optional row selection for numeric replay."""
        if program.word_count != self.table.word_count:
            raise ValueError("replay and basis key widths differ")
        if mode not in {"arena", "fixed"}:
            raise ValueError("unknown replay mode")
        addresses: dict[str, int | None] = dict(program.queries)
        addresses.update(
            action=self.jit.engine.get_function_address("replay_arena"),
            symbolic_action=None,
            fixed_action=(
                self.jit.engine.get_function_address("replay_fixed") if mode == "fixed" else None
            ),
            fold=program.fold_address if folded else None,
            rotation_sign=None,
        )
        return _rust_core.CompiledBasis(
            basis_name=program.basis_name,
            file_identity=program.file_identity,
            source_hash=program.source_hash,
            kind=program.kind,
            n_units=program.n_units,
            bits_per_unit=program.bits_per_unit,
            state_bits_per_unit=program.state_bits_per_unit,
            word_count=program.word_count,
            flags=program.flags & ~(512 | 64 | 4 | 8),
            addresses=addresses,
            owner=(self, program),
            max_fixed_branches=self.table.max_branches if mode == "fixed" else 0,
            max_positions_per_weight=program.max_positions_per_weight,
        )


def compile_replay(table: ReplayTable) -> ReplayKernel:
    """Build numeric arena and fixed-output controls with identical lookup data."""
    from llvmlite import binding, ir

    module = ir.Module(name="matched_action_replay")
    module.triple = binding.get_default_triple()
    i8, i32, i64, f64 = ir.IntType(8), ir.IntType(32), ir.IntType(64), ir.DoubleType()
    wordptr, doubleptr, countptr = i64.as_pointer(), f64.as_pointer(), i32.as_pointer()
    voidptr = i8.as_pointer()
    api_type = ir.LiteralStructType([voidptr] * len(RUNTIME_API_FIELDS))
    capacity = table.max_branches

    def constant(ty: Any, value: Any) -> Any:
        return ir.Constant(ty, value)

    def array(name: str, ty: Any, values: list[Any]) -> Any:
        ty_array = ir.ArrayType(ty, len(values))
        result = ir.GlobalVariable(module, ty_array, name)
        result.global_constant = True
        result.linkage = "internal"
        result.initializer = constant(ty_array, [constant(ty, value) for value in values])
        return result

    counts = array(
        "branch_counts", i32, [-1 if row is None else len(row) for row in table.signatures]
    )
    deltas: list[int] = []
    factors: list[float] = []
    for signature in table.signatures:
        padded = list(signature or ()) + [(0, 0j)] * (capacity - len(signature or ()))
        deltas.extend(delta for delta, _ in padded)
        factors.extend(
            component for _, factor in padded for component in (factor.real, factor.imag)
        )
    delta_data, factor_data = array("deltas", i64, deltas), array("factors", f64, factors)
    ctpop = module.declare_intrinsic("llvm.ctpop", [i64])

    for mode in ("arena", "fixed"):
        args = (
            [wordptr, i64, wordptr, i64, f64, f64, i32, api_type.as_pointer(), voidptr]
            if mode == "arena"
            else [wordptr, i64, wordptr, f64, wordptr, doubleptr, countptr]
        )
        fn = ir.Function(module, ir.FunctionType(i32, args), f"replay_{mode}")
        keys, rows, generator = fn.args[:3]
        entry, header, body, latch, done, invalid = [
            fn.append_basic_block(name)
            for name in ("entry", "header", "body", "latch", "done", "invalid")
        ]
        b = ir.IRBuilder(entry)
        scratch = b.alloca(i64, constant(i64, table.word_count)) if mode == "arena" else None
        api, context = fn.args[7:] if mode == "arena" else (None, None)

        def api_call(name: str, returns: Any, types: list[Any], values: list[Any]) -> Any:
            pointer = b.gep(api, [constant(i32, 0), constant(i32, RUNTIME_API_FIELDS.index(name))])
            function = b.bitcast(
                b.load(pointer), ir.FunctionType(returns, [voidptr, *types]).as_pointer()
            )
            return b.call(function, [context, *values])

        angle = (
            api_call("scalar_component", f64, [i64, i32], [fn.args[3], constant(i32, 0)])
            if mode == "arena"
            else fn.args[3]
        )
        first = b.load(generator)
        gate_index = constant(i64, 0)
        valid = constant(ir.IntType(1), 0)
        for index, (key, theta) in enumerate(zip(table.generators, table.angles, strict=True)):
            match = b.and_(
                b.icmp_unsigned("==", first, constant(i64, key)),
                b.fcmp_ordered("==", angle, constant(f64, theta)),
            )
            valid = b.or_(valid, match)
            gate_index = b.select(match, constant(i64, index * 64), gate_index)
        for word in range(1, table.word_count):
            valid = b.and_(
                valid,
                b.icmp_unsigned(
                    "==", b.load(b.gep(generator, [constant(i64, word)])), constant(i64, 0)
                ),
            )
        if mode == "arena":
            for check in (
                b.icmp_unsigned("==", fn.args[6], constant(i32, 0)),
                b.fcmp_ordered("==", fn.args[4], constant(f64, 1)),
                b.fcmp_ordered("==", fn.args[5], constant(f64, 0)),
            ):
                valid = b.and_(valid, check)
        b.cbranch(valid, header, invalid)
        b.position_at_end(header)
        row = b.phi(i64, "row")
        row.add_incoming(constant(i64, 0), entry)
        b.cbranch(b.icmp_unsigned("<", row, rows), body, done)
        b.position_at_end(body)
        source = [
            b.load(
                b.gep(keys, [b.add(b.mul(row, constant(i64, table.word_count)), constant(i64, w))])
            )
            for w in range(table.word_count)
        ]
        weight = constant(i64, 0)
        for w, value in enumerate(source):
            spectator = b.and_(value, constant(i64, (1 << 64) - 16)) if w == 0 else value
            weight = b.add(weight, b.call(ctpop, [spectator]))
        index = b.add(
            gate_index,
            b.add(
                b.and_(source[0], constant(i64, 15)),
                b.mul(b.and_(weight, constant(i64, 3)), constant(i64, 16)),
            ),
        )
        count = b.load(b.gep(counts, [constant(i32, 0), index]))
        branch_header = fn.append_basic_block("branches")
        b.cbranch(b.icmp_signed(">=", count, constant(i32, 0)), branch_header, invalid)
        b.position_at_end(branch_header)
        if mode == "fixed":
            b.store(count, b.gep(fn.args[6], [row]))
        expansion = api_call("expansion_empty", i64, [], []) if mode == "arena" else None
        # Capacity is small and fixed. Conditional blocks preserve captured order.
        for branch in range(capacity):
            emit, following = (
                fn.append_basic_block(f"branch.{branch}"),
                fn.append_basic_block(f"next.{branch}"),
            )
            prior = b.block
            b.cbranch(b.icmp_unsigned(">", count, constant(i32, branch)), emit, following)
            b.position_at_end(emit)
            slot = b.add(b.mul(index, constant(i64, capacity)), constant(i64, branch))
            delta = b.load(b.gep(delta_data, [constant(i32, 0), slot]))
            coefficient = [
                b.load(
                    b.gep(
                        factor_data,
                        [
                            constant(i32, 0),
                            b.add(b.mul(slot, constant(i64, 2)), constant(i64, part)),
                        ],
                    )
                )
                for part in (0, 1)
            ]
            output_slot = b.add(b.mul(row, constant(i64, capacity)), constant(i64, branch))
            for w, value in enumerate(source):
                child = b.xor(value, delta) if w == 0 else value
                pointer = (
                    b.gep(scratch, [constant(i64, w)])
                    if mode == "arena"
                    else b.gep(
                        fn.args[4],
                        [
                            b.add(
                                b.mul(output_slot, constant(i64, table.word_count)),
                                constant(i64, w),
                            )
                        ],
                    )
                )
                b.store(child, pointer)
            if mode == "arena":
                scalar = api_call("scalar_constant", i64, [f64, f64], coefficient)
                single = api_call("expansion_single", i64, [wordptr, i64], [scratch, scalar])
                updated = api_call("expansion_add", i64, [i64, i64], [expansion, single])
            else:
                for part, value in enumerate(coefficient):
                    b.store(
                        value,
                        b.gep(
                            fn.args[5],
                            [b.add(b.mul(output_slot, constant(i64, 2)), constant(i64, part))],
                        ),
                    )
            emitted_block = b.block
            b.branch(following)
            b.position_at_end(following)
            if mode == "arena":
                joined = b.phi(i64)
                joined.add_incoming(expansion, prior)
                joined.add_incoming(updated, emitted_block)
                expansion = joined
        if mode == "arena":
            status = api_call("emit_expansion", i32, [i64, i64], [row, expansion])
            b.cbranch(b.icmp_signed("==", status, constant(i32, 0)), latch, invalid)
        else:
            b.branch(latch)
        b.position_at_end(latch)
        next_row = b.add(row, constant(i64, 1))
        b.branch(header)
        row.add_incoming(next_row, latch)
        b.position_at_end(done)
        b.ret(constant(i32, 0))
        b.position_at_end(invalid)
        b.ret(constant(i32, -1))
    text = str(module)
    return ReplayKernel(table, jit_compile(text), text)
