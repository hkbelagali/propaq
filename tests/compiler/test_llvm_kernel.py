import math
import random

import pytest

pytest.importorskip("llvmlite")

from propaq import Circuit, Propagator, Rotation
from propaq.bases.dirac import Dirac
from propaq.bases.majorana import Majorana
from propaq.bases.pauli import Pauli
from propaq.basis import Basis, Expansion
from propaq.compiler.codegen.llvm import LLVMCompileUnsupported, _Emitter, compile_batch


class FixedFour(Basis):
    """
    A fixed four-term action used to exercise direct expansion lowering.
    """

    clifford_frame = False

    @property
    def n_bits(self):
        return 2 * self.n_units

    def product(self, other):
        return self.with_bits(self.bits ^ other.bits)

    def adjoint(self):
        return self

    def weight(self):
        return self.bits.count()

    def overlap(self, state):
        return 1

    def conjugate(self, generator, angle):
        return (
            self
            + generator
            + self.with_bits(self.bits ^ generator.bits)
            + self.with_bits(self.bits ^ self.bits)
        )


class FixedFloor(FixedFour):
    def conjugate(self, generator, angle):
        return (-3 // 2) * self


class FixedModulo(FixedFour):
    def conjugate(self, generator, angle):
        return (-3 % 2) * self


class FixedBoolean(FixedFour):
    def conjugate(self, generator, angle):
        return self.bits.any() * self


class FixedDivision(FixedFour):
    def conjugate(self, generator, angle):
        return (self.bits.count() / 2) * self


class IntegerMask(FixedFour):
    def conjugate(self, generator, angle):
        return self.bits.to_int() * self


@pytest.mark.parametrize("bits", [1 << 63, 1 << 64])
def test_mask_to_integer_rejects_values_outside_signed_i64(bits):
    with pytest.raises(LLVMCompileUnsupported, match="63 logical bits"):
        compile_batch(IntegerMask, 33)
    source = IntegerMask(bits, n_units=33)
    circuit = Circuit([Rotation(IntegerMask(0, n_units=33), 0.0)])
    with pytest.raises(RuntimeError, match="action kernel"):
        Propagator(basis=IntegerMask).propagate(source, circuit)


def test_wide_mask_to_integer_accepts_a_small_value():
    source = IntegerMask(7, n_units=33)
    circuit = Circuit([Rotation(IntegerMask(0, n_units=33), 0.0)])
    assert Propagator(basis=IntegerMask).propagate(source, circuit).terms == {source: 7}


class BooleanAdd(FixedFour):
    def conjugate(self, generator, angle):
        return (self.bits.any() + True) * self


class BooleanSubtract(FixedFour):
    def conjugate(self, generator, angle):
        return (self.bits.any() - 1) * self


class BooleanNegate(FixedFour):
    def conjugate(self, generator, angle):
        return -self.bits.any() * self


class BooleanCompare(FixedFour):
    def conjugate(self, generator, angle):
        return (self.bits.any() < 1) * self


@pytest.mark.parametrize(
    "basis,coefficients",
    [
        (BooleanAdd, [1, 2]),
        (BooleanSubtract, [-1, 0]),
        (BooleanNegate, [0, -1]),
        (BooleanCompare, [1, 0]),
    ],
)
def test_boolean_integer_arithmetic_matches_python(basis, coefficients):
    kernel = compile_batch(basis, 1)
    _, factors, counts = kernel.run([0, 1], 0, 0.0)
    assert counts == [1, 1]
    assert [row[0][0] for row in factors] == coefficients
    for bits, coefficient in enumerate(coefficients):
        source = basis(bits, n_units=1)
        circuit = Circuit([Rotation(basis(0, n_units=1), 0.0)])
        result = Propagator(basis=basis).propagate(source, circuit)
        assert result.terms == ({source: coefficient} if coefficient else {})


def test_integer_true_division_preserves_fractional_coefficient():
    kernel = compile_batch(FixedDivision, 3)
    _, factors, counts = kernel.run([7], 0, 0.0)
    assert counts == [1]
    assert factors[0][0] == pytest.approx([1.5, 0.0], rel=0, abs=1e-15)

    source = FixedDivision(7, n_units=3)
    circuit = Circuit([Rotation(FixedDivision(0, n_units=3), 0.0)])
    result = Propagator(basis=FixedDivision).propagate(source, circuit)
    assert result.terms == {source: pytest.approx(1.5, rel=0, abs=1e-15)}


def test_boolean_coefficient_is_zero_or_one():
    kernel = compile_batch(FixedBoolean, 1)
    _, factors, counts = kernel.run([0, 1], 0, 0.0)
    assert counts == [1, 1]
    assert factors == [[[0.0, 0.0]], [[1.0, 0.0]]]


@pytest.mark.parametrize("basis", [Pauli, Majorana])
@pytest.mark.parametrize("n_units", [1, 33, 65])
@pytest.mark.parametrize("portable", [False, True])
def test_rotation_batch_kernel_matches_eager_actions(basis, n_units, portable, monkeypatch):
    _select_portable(monkeypatch, portable)
    kernel = compile_batch(basis, n_units)
    rng = random.Random(sum(map(ord, basis.__name__)) + n_units)
    width = basis.bits_per_unit() * n_units
    sources = [rng.getrandbits(width) for _ in range(5)]
    generator = rng.getrandbits(width)
    angle = 0.25

    keys, factors, counts = kernel.run(sources, generator, angle)

    assert kernel.address == kernel.function_address
    assert kernel.n_units == n_units
    assert kernel.word_count == 1 << (max(1, (width + 63) // 64) - 1).bit_length()
    for row, source in enumerate(sources):
        expected = basis(source, n_units=n_units).conjugate(
            basis(generator, n_units=n_units), angle
        )
        actual = {
            sum(word << (64 * index) for index, word in enumerate(keys[row][slot])): complex(
                *factors[row][slot]
            )
            for slot in range(counts[row])
        }
        expected_values = {
            term.bits.value: complex(coefficient)
            for term, coefficient in Expansion(expected).items()
        }
        assert actual.keys() == expected_values.keys()
        for term, coefficient in expected_values.items():
            assert actual[term] == pytest.approx(coefficient)

    assert kernel.run([], 0, angle) == ([], [], [])


def test_dispatch_words_and_logical_tail_are_preserved():
    kernel = compile_batch(Pauli, 65)

    keys, factors, counts = kernel.run([1], [2], 0.25)

    assert kernel.word_count == 4
    assert counts == [2]
    assert len(keys[0][0]) == 4
    assert keys[0][0][1:] == [0, 0, 0]
    assert factors[0][0][0] == pytest.approx(math.cos(0.25))
    with pytest.raises(ValueError, match="logical width"):
        kernel.run([1 << 130], [0], 0.25)


@pytest.mark.parametrize("word", [1.5, "1"])
def test_batch_kernel_rejects_noninteger_words(word):
    kernel = compile_batch(Pauli, 1)
    with pytest.raises(TypeError):
        kernel.run([[word]], [0], 0.25)
    with pytest.raises(TypeError):
        kernel.run([[1]], [word], 0.25)


@pytest.mark.parametrize("angle", [math.nan, math.inf, -math.inf])
def test_batch_kernel_rejects_nonfinite_angles(angle):
    kernel = compile_batch(Pauli, 1)
    with pytest.raises(ValueError, match="finite"):
        kernel.run([1], 0, angle)


def test_fixed_four_term_action_is_batched():
    kernel = compile_batch(FixedFour, 1)

    keys, factors, counts = kernel.run([1], [2], 0.0)

    assert kernel.max_branches == 4
    assert counts == [4]
    assert keys[0] == [[1], [2], [3], [0]]
    assert [row[0] for row in factors[0]] == [1.0] * 4


@pytest.mark.parametrize(("basis", "coefficient"), [(FixedFloor, -2), (FixedModulo, 1)])
def test_constant_negative_floor_division_and_modulo(basis, coefficient):
    kernel = compile_batch(basis, 1)
    _, factors, counts = kernel.run([1], [2], 0.0)

    assert counts == [1]
    assert factors[0][0] == pytest.approx([coefficient, 0.0])


def test_dirac_action_is_rejected_by_the_fixed_capacity_kernel_subset():
    with pytest.raises(LLVMCompileUnsupported):
        compile_batch(Dirac, 1)


def _select_portable(monkeypatch, portable):
    if portable:
        original_init = _Emitter.__init__

        def portable_init(self, *args, **kwargs):
            original_init(self, *args, **kwargs)
            self.pext = self.pdep = None

        monkeypatch.setattr(_Emitter, "__init__", portable_init)


class Interleaved(Pauli):
    def conjugate(self, generator, angle):
        return self.with_bits(self.x.interleave(generator.z))


@pytest.mark.parametrize("portable", [False, True])
def test_interleave_preserves_packed_lanes_at_word_boundaries(portable, monkeypatch):
    _select_portable(monkeypatch, portable)

    class Case(Interleaved):
        pass

    rng = random.Random(71)
    sources = [Case(rng.getrandbits(130), n_units=65) for _ in range(16)]
    generator = Case(rng.getrandbits(130), n_units=65)
    observable = sum(sources, Expansion(basis=Case, n_units=65))
    expected = sum(
        (source.conjugate(generator, 0.3) for source in sources),
        Expansion(basis=Case, n_units=65),
    )
    result = Propagator(basis=Case, n_threads=1, pin_threads=False).propagate(
        observable, Circuit([Rotation(generator, 0.3)])
    )
    assert result.terms == expected.terms
