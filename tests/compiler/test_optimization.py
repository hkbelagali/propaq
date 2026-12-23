"""
Gate-only scalar lifting preserves term-dependent work and guards.
"""

from propaq import Circuit, Expansion, Majorana, Pauli, Propagator, Rotation
from propaq.compiler.dialects import BITS, INT, REAL, functions, opcode
from propaq.compiler.passes.analysis import hoist_gate_values
from propaq.math import cos, sin


class Repeated(Pauli):
    def conjugate(self, generator, angle):
        return cos(angle) * self + cos(angle) * generator


class TermDependent(Pauli):
    def conjugate(self, generator, angle):
        return cos(angle + self.bits.count()) * self


class GuardedDivision(Pauli):
    def conjugate(self, generator, angle):
        if self.commutes(generator):
            return self
        factor = 1 // generator.bits.count()
        return factor * sin(angle) * self


class LocalName(Pauli):
    def conjugate(self, generator, angle):
        _gate0 = self.bits.count()
        return _gate0 * sin(angle) * self


def prepared(basis):
    algebra = basis.ir()
    function = next(
        function for function in functions(algebra) if function.sym_name.data == "conjugate"
    )
    return hoist_gate_values(function, algebra=algebra)


def test_trigonometry_moves_out_of_the_term_kernel():
    function, values = prepared(Pauli)
    code = str(function)
    assert {opcode(value) for _, value in values if value.type == REAL} == {"sin", "cos"}
    assert "propaq.sin" not in code and "propaq.cos" not in code


def test_repeated_gate_values_are_computed_once():
    _, values = prepared(Repeated)
    assert len(values) == 1 and opcode(values[0][1]) == "cos"


def test_term_dependent_angles_stay_in_the_term_kernel():
    function, values = prepared(TermDependent)
    assert not values
    assert "propaq.cos" in str(function)


def test_potentially_trapping_division_stays_behind_its_guard():
    function, values = prepared(GuardedDivision)
    assert any(opcode(value) == "sin" for _, value in values)
    assert all(opcode(value) != "floordiv" for _, value in values)
    assert "propaq.floordiv" in str(function)


def test_generated_arguments_do_not_shadow_user_locals():
    function, values = prepared(LocalName)
    assert values[0][0] != "_gate0"
    assert len({arg.name_hint for arg in function.body.block.args}) == len(function.body.block.args)


class WidthMismatch(Pauli):
    def conjugate(self, generator, angle):
        if self.commutes(generator):
            return self
        return (generator.bits & generator.bits[0::2]).count() * self


class UnusedArgument(Pauli):
    def ignore(self, other):
        return 1

    def conjugate(self, generator, angle):
        if self.commutes(generator):
            return self
        return self.ignore(generator.with_bits(generator.bits[0::2])) * sin(angle) * self


class Overflowing(Pauli):
    def conjugate(self, generator, angle):
        if self.commutes(generator):
            return self
        return (generator.bits.count() * 9223372036854775807) * sin(angle) * self


def test_generator_masks_and_phases_move_into_the_gate_context():
    function, values = prepared(Pauli)
    assert any(value.type == BITS for _, value in values)
    assert any(
        value.type == INT and opcode(value) in {"count", "count_stride"} for _, value in values
    )
    assert "propaq.product" not in str(function)


def test_majorana_prefix_parity_is_computed_per_gate():
    function, values = prepared(Majorana)
    assert any(opcode(value) == "prefix_parity" for _, value in values)
    assert "propaq.prefix_parity" not in str(function)


def test_incompatible_mask_widths_are_not_speculated():
    _, values = prepared(WidthMismatch)
    assert all(opcode(value) != "count" for _, value in values)


def test_unused_call_arguments_keep_their_original_evaluation():
    function, values = prepared(UnusedArgument)
    assert "ignore" in str(function)
    assert all(opcode(value) != "with_bits" for _, value in values)


def test_potential_integer_overflow_is_not_speculated():
    _, values = prepared(Overflowing)
    assert all("9223372036854775807" not in repr(value) for _, value in values)


def test_unchanged_terms_do_not_evaluate_guarded_width_errors():
    observable = Expansion({UnusedArgument(bits, n_units=2): bits + 1 for bits in range(16)})
    prop = Propagator(basis=UnusedArgument, n_threads=1, pin_threads=False)
    circuit = Circuit([Rotation(UnusedArgument(0, n_units=2), 0.4)])
    assert prop.propagate(observable, circuit).terms == observable.terms
