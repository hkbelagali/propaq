"""
Check policy source import, dependency inference, and native lowering.
"""

from __future__ import annotations

import math

import pytest
from xdsl.dialects.builtin import ModuleOp

from propaq import Dirac, Pauli
from propaq.bits import BitMask
from propaq.compiler.policy import _prepare
from propaq.policies import (
    CompiledNoise,
    CompiledTruncator,
    PolicyBasisKind,
    PolicyCompileError,
    PolicyCounter,
    PolicyTerm,
    splitmix64,
    u64,
)
from tests.basis_examples import Weyl


class CombinedNoise(CompiledNoise):
    def __init__(self, mask: BitMask, table: list[float], scale: float) -> None:
        self.mask = mask
        self.table = table
        self.scale = scale

    def factor(self, term: PolicyTerm) -> float:
        if term.is_identity:
            return 1.0
        return self._masked(term)

    def _masked(self, term: PolicyTerm) -> float:
        support = (term.key & self.mask).count()
        return self._decay(term, support)

    def _decay(self, term: PolicyTerm, support: int) -> float:
        if term.basis_kind == PolicyBasisKind.PAULI:
            scale = self.scale
        else:
            scale = self.scale / 2
        geometry = term.n_bits - term.n_units + len(term.words) - term.word_count
        return math.exp(-scale * support * (term.layer_index + 1) / term.n_layers) * (
            self.table[term.weight] ** (1.0 / geometry)
        )


class ConditionalCounter(CompiledNoise):
    def __init__(self, initial: int = 0) -> None:
        self.counter = PolicyCounter(initial)
        self.table = (1.0,)

    def factor(self, term: PolicyTerm) -> float:
        if term.is_identity:
            return 1.0
        denominator = 1.0 + float(self._next())
        if term.weight == 2:
            self.counter.next_u64()
        return 1.0 / denominator

    def _next(self) -> int:
        return self.counter.next_u64()


class CheckedHelper(CompiledNoise):
    def __init__(self) -> None:
        self.table = (2.0,)
        self.counter = PolicyCounter()

    def factor(self, term: PolicyTerm) -> float:
        factor = self._read(term.weight)
        self.counter.next_u64()
        return factor

    def _read(self, weight: int) -> float:
        return self.table[weight]


class HashVector(CompiledTruncator):
    def __init__(self, expected: int) -> None:
        self.expected = u64(expected)

    def keep(self, term: PolicyTerm, magnitude: float) -> bool:
        return splitmix64(term.words[0]) == self.expected


class TypedTable(CompiledTruncator):
    def __init__(self) -> None:
        self.flags = (False, True)
        self.signed = (-1, -(1 << 63))
        self.unsigned = (u64(1), u64(1 << 63))

    def keep(self, term: PolicyTerm, magnitude: float) -> bool:
        index = term.weight
        return (
            self.flags[index]
            and self.signed[index] == -9223372036854775808
            and self.unsigned[index] == 0x8000000000000000
        )


class Unsupported(CompiledNoise):
    def factor(self, term: PolicyTerm) -> float:
        return self._helper(term)

    def _helper(self, term: PolicyTerm) -> float:
        return sum([term.weight])


class NonfiniteFactor(CompiledNoise):
    def factor(self, term: PolicyTerm) -> float:
        return math.exp(10000.0)


def test_inferred_dependencies_are_transitive_and_bindings_copy_parameters() -> None:
    width = 130
    table = [1.0, 0.7, 0.5]
    mask = BitMask(1 | 2 << 128, n_bits=width)
    model = CombinedNoise(mask, table, 0.4)
    bound = model.compile(Pauli, 65)
    assert bound.depends == 3
    assert bound.basis is Pauli
    assert bound.bits_per_unit == 2
    assert bound.word_count == 3
    assert isinstance(bound.ir, ModuleOp)
    assert "policy_layer_index" in str(bound.ir)
    assert "propaq_policy_batch" in bound.llvm_ir
    keys = [1, 0, 2, 0, 0, 0]
    expected = math.exp(-0.4 * 2 * 2 / 4) * (0.5 ** (1 / 65))
    assert bound.factor_batch(keys, [2, 0], layer=1, n_layers=4) == pytest.approx([expected, 1])
    table[2] = 1.0
    assert bound.factor_term(keys[:3], 2, layer=1, n_layers=4) == pytest.approx(expected)
    assert model.compile(Pauli, 65).factor_term(keys[:3], 2, layer=1, n_layers=4) == pytest.approx(
        math.exp(-0.4)
    )


def test_code_cache_uses_schema_and_layout_without_binding_values() -> None:
    small_mask = BitMask(3, n_bits=4)
    first = CombinedNoise(small_mask, [1.0, 0.5], 1.0)
    second = CombinedNoise(small_mask, [0.2, 0.7], 2.0)
    code, _, _ = _prepare(first, Dirac, 2)
    assert _prepare(second, Dirac, 2)[0] is code
    assert _prepare(first, Weyl, 1)[0] is not code
    second.table.append(0.1)
    assert _prepare(second, Dirac, 2)[0] is not code


def test_counter_effects_follow_control_flow_and_bindings_are_independent() -> None:
    model = ConditionalCounter()
    bound = model.compile(Pauli, 4)
    fresh = model.compile(Pauli, 4)
    assert bound.depends == 5
    assert bound.factor_batch([], []) == []
    assert bound.state_values() == [0]
    factors = bound.factor_batch([0, 3, 15, 12], [0, 1, 2, 1])
    assert factors == pytest.approx([1.0, 1.0, 0.5, 0.25])
    assert bound.state_values() == [4]
    assert fresh.state_values() == [0]
    bound.reset_state()
    assert bound.factor_term([3], 1) == 1.0


def test_bounds_failure_aborts_before_later_counter_effects() -> None:
    bound = CheckedHelper().compile(Pauli, 1)
    with pytest.raises((RuntimeError, ValueError), match="bounds"):
        bound.factor_batch([], [0, 1, 0])
    assert bound.state_values() == [1]


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        (0, 0xE220A8397B1DCDAF),
        (1, 0x910A2DEC89025CC1),
        (0xFFFFFFFFFFFFFFFF, 0xE4D971771B652C20),
    ],
)
def test_full_width_splitmix64_vectors(word: int, expected: int) -> None:
    bound = HashVector(expected).compile(Pauli, 32)
    assert splitmix64(word) == expected
    assert bound.depends == 1
    assert bound.keep_term([word], 1, 0.0)
    assert bound.keep_batch([word, word ^ 1], [1, 1], [0.0, 0.0]) == [True, False]


def test_typed_table_indices_preserve_u64_and_i64() -> None:
    bound = TypedTable().compile(Pauli, 2)
    assert bound.keep_batch([], [0, 1], [0.0, 0.0]) == [False, True]
    assert bound.keep_term([], 1, 0.0)


def test_invalid_policy_shapes_parameters_and_result_errors() -> None:
    with pytest.raises(TypeError, match="abstract"):
        CompiledNoise()
    with pytest.raises(PolicyCompileError, match=r"Unsupported\._helper:\d+:"):
        Unsupported().compile(Pauli, 1)
    with pytest.raises(PolicyCompileError, match="width"):
        CombinedNoise(BitMask(0, n_bits=1), [1.0], 0.0).compile(Pauli, 1)
    with pytest.raises(PolicyCompileError, match="finite"):
        CombinedNoise(BitMask(0, n_bits=2), [float("nan")], 0.0).compile(Pauli, 1)
    with pytest.raises(ValueError, match="64-bit"):
        PolicyCounter(-1)
    with pytest.raises((RuntimeError, ValueError), match="nonfinite|non-finite|finite"):
        NonfiniteFactor().compile(Pauli, 1).factor_term([], 0)
