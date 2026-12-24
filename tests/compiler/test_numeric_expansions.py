"""
Numeric expansion values preserve intermediate compaction and failure guards.
"""

from __future__ import annotations

import pytest

from propaq import Circuit, Expansion, Pauli, Propagator, Rotation, _rust_core
from propaq.compiler.codegen.abi import RUNTIME_ABI_VERSION, RUNTIME_API_FIELDS
from propaq.compiler.codegen.lowering import _LLVMProgramLowerer
from propaq.compiler.codegen.numeric import _NumericExpansionLowerer
from propaq.compiler.dialects import function_name, functions
from propaq.compiler.passes.pipeline import optimize


class OrderedCancellation(Pauli):
    """
    Require rounding before scaling an intermediate expansion.
    """

    def conjugate(self, generator: Pauli, angle: float) -> Expansion:
        return angle * ((1e16 * self + self) - 1e16 * self) + self.with_bits(
            self.bits ^ generator.bits
        )


class InactiveProduct(Pauli):
    """
    A zero input must not execute a failing basis product.
    """

    def product(self, other: Pauli) -> Expansion:
        return (1 / self.bits.to_int()) * self.with_bits(self.bits ^ other.bits)

    def conjugate(self, generator: Pauli, angle: float) -> Expansion:
        return (0 * self).product(generator) + angle * self


class DynamicSum(Pauli):
    """
    Grow an expansion by a key-dependent number of loop iterations.
    """

    def conjugate(self, generator: Pauli, angle: float) -> Expansion:
        result = 0 * self
        for index in range(self.bits.count()):
            result = result + (index + 1) * self
        return result


class AliasedInputs(Pauli):
    """
    Merge two compact inputs whose keys can alias at runtime.
    """

    def conjugate(self, generator: Pauli, angle: float) -> Expansion:
        left = angle * self + (1 - angle) * generator
        right = self - generator
        return angle * (left + right)


class InvalidLateRow(Pauli):
    """
    Produce an invalid factor after multiple batches of valid rows.
    """

    def conjugate(self, generator: Pauli, angle: float) -> Expansion:
        return (angle / (10000 - self.bits.to_int())) * self


@pytest.mark.parametrize("source_key,generator_key", [(1, 1), (1, 2), (0, 0), (0, 3)])
@pytest.mark.parametrize("angle", [0.0, 0.13, 1.0, -0.7, 1e16])
def test_compact_input_merge_preserves_aliases_and_scaling(
    source_key: int, generator_key: int, angle: float
) -> None:
    source = AliasedInputs(source_key, n_units=2)
    generator = AliasedInputs(generator_key, n_units=2)
    expected = Expansion(source.conjugate(generator, angle))
    result = Propagator(basis=AliasedInputs, n_threads=1, pin_threads=False).propagate(
        source, Circuit([Rotation(generator, angle)])
    )
    assert result.terms == expected.terms


@pytest.mark.parametrize("units", [1, 32, 65, 257, 1025])
def test_intermediate_compaction_precedes_scaling(units: int) -> None:
    source = OrderedCancellation(1, n_units=units)
    generator = OrderedCancellation(2, n_units=units)
    result = Propagator(basis=OrderedCancellation, n_threads=1, pin_threads=False).propagate(
        source, Circuit([Rotation(generator, 0.13)])
    )
    assert result.terms == {OrderedCancellation(3, n_units=units): 1.0}


def test_zero_product_does_not_execute_invalid_scalar_arithmetic() -> None:
    source = InactiveProduct(0, n_units=1)
    generator = InactiveProduct(1, n_units=1)
    result = Propagator(basis=InactiveProduct, n_threads=1, pin_threads=False).propagate(
        source, Circuit([Rotation(generator, 0.1)])
    )
    assert result.terms == {source: 0.1}


def test_dynamic_expansion_loop_retains_general_path() -> None:
    source = DynamicSum(255, n_units=4)
    result = Propagator(basis=DynamicSum, n_threads=1, pin_threads=False).propagate(
        source, Circuit([Rotation(DynamicSum(1, n_units=4), 0.2)])
    )
    assert result.terms == {source: 36.0}
    definitions = {function_name(fn): fn for fn in functions(optimize(DynamicSum.ir()))}
    assert _NumericExpansionLowerer.capacity(definitions["conjugate"], 8) is None


def test_leaf_capacity_uses_ir_bounds() -> None:
    definitions = {function_name(fn): fn for fn in functions(optimize(InactiveProduct.ir()))}
    assert _NumericExpansionLowerer.capacity(definitions["product"], 8) == 1
    assert _NumericExpansionLowerer.capacity(definitions["product"], 0) is None


class ExistingNumericKernel(Pauli):
    """
    Use the compiler's existing direct numeric action strategy.
    """


def test_existing_numeric_kernel_keeps_its_lowering() -> None:
    module = ExistingNumericKernel.compile()
    automatic = _LLVMProgramLowerer(module.algebra, ExistingNumericKernel, 2).build()
    control = _LLVMProgramLowerer(
        module.algebra, ExistingNumericKernel, 2, numeric_expansion_limit=0
    ).build()
    assert automatic.fixed_action is not None
    assert automatic.module_ir == control.module_ir
    assert automatic.fingerprint == control.fingerprint


def test_numeric_runtime_abi_matches_compiler_metadata() -> None:
    assert tuple(_rust_core.compiled_runtime_abi()) == RUNTIME_ABI_VERSION
    assert RUNTIME_ABI_VERSION[1] == len(RUNTIME_API_FIELDS)


@pytest.mark.parametrize("units", [8, 72, 1025])
def test_general_action_preserves_rows_across_multiple_batches(units: int) -> None:
    terms = {OrderedCancellation(index, n_units=units): float(index + 1) for index in range(10003)}
    circuit = Circuit(
        [
            Rotation(OrderedCancellation(1, n_units=units), 0.13),
            Rotation(OrderedCancellation(2, n_units=units), -0.17),
        ]
    )
    result = Propagator(basis=OrderedCancellation, n_threads=1, pin_threads=False).propagate(
        Expansion(terms), circuit
    )
    expected = {
        OrderedCancellation(index ^ 3, n_units=units): float(index + 1) for index in range(10003)
    }
    assert result.terms == expected


def test_invalid_late_batch_fails_without_poisoning_the_next_run() -> None:
    propagator = Propagator(basis=InvalidLateRow, n_threads=1, pin_threads=False)
    terms = Expansion({InvalidLateRow(index, n_units=8): 1.0 for index in range(10003)})
    circuit = Circuit([Rotation(InvalidLateRow(1, n_units=8), 0.0)])
    with pytest.raises(RuntimeError):
        propagator.propagate(terms, circuit)
    source = InvalidLateRow(7, n_units=8)
    circuit = Circuit([Rotation(InvalidLateRow(1, n_units=8), 0.25)])
    result = propagator.propagate(source, circuit)
    assert result.terms == {source: 0.25 / (10000 - 7)}
