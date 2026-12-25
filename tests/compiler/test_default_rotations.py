"""
Default numerical rotations merge the terms of a gate and then apply the cutoff.
"""

import gzip
import math

import pytest

from propaq import Circuit, CoefficientTruncator, Expansion, Majorana, Pauli, Propagator, Rotation
from propaq.compiler.dialects import stable_digest


class WithoutFrame(Pauli):
    clifford_frame = False


def assert_terms(actual, expected, dtype):
    assert actual.terms.keys() == expected.terms.keys()
    for term, coefficient in expected.items():
        assert actual.terms[term] == pytest.approx(
            coefficient, abs=2e-6 if dtype == "float32" else 1e-12
        )


def above_cutoff(terms, cutoff=0.1):
    return Expansion({term: c for term, c in terms.items() if abs(c) >= cutoff})


@pytest.mark.parametrize("basis", [Pauli, Majorana])
@pytest.mark.parametrize("units", [1, 65])
@pytest.mark.parametrize("dtype", ["float32", "float64", "complex128"])
@pytest.mark.parametrize("threads", [1, 4])
def test_cutoff_applies_after_the_terms_of_a_gate_merge(basis, units, dtype, threads):
    shift = 2 * (units - 1)
    source, child, generator = (basis(bits << shift, n_units=units) for bits in (2, 3, 1))
    prop = Propagator(
        basis=basis,
        dtype=dtype,
        truncation=CoefficientTruncator(0.1),
        n_threads=threads,
        pin_threads=False,
    )
    assert not prop.clifford_frame

    # A small new term is dropped, but the original term remains.
    result = prop.propagate(source, Circuit([Rotation(generator, 0.01)]))
    assert_terms(result, math.cos(0.01) * source, dtype)

    # A contribution below the cutoff must still add to an existing term.
    for angle in (0.05, -0.05, 0.2, -0.2):
        observable = source + 0.2 * child
        expected = sum(
            (
                coefficient * term.conjugate(generator, angle)
                for term, coefficient in observable.items()
            ),
            0,
        )
        result = prop.propagate(observable, Circuit([Rotation(generator, angle)]))
        assert_terms(result, above_cutoff(expected), dtype)

    # The gate makes the coefficient of the source fall below the cutoff.
    angle = math.acos(0.05)
    result = prop.propagate(source, Circuit([Rotation(generator, angle)]))
    expected = above_cutoff(source.conjugate(generator, angle))
    assert source not in expected.terms and len(expected.terms) == 1
    assert_terms(result, expected, dtype)


def test_rotation_selection_does_not_require_a_frame_capability():
    term, generator = WithoutFrame(2, n_units=1), WithoutFrame(1, n_units=1)
    prop = Propagator(
        basis=WithoutFrame, truncation=CoefficientTruncator(0.1), n_threads=1, pin_threads=False
    )
    angle = math.acos(0.05)
    assert_terms(
        prop.propagate(term, Circuit([Rotation(generator, angle)])),
        above_cutoff(term.conjugate(generator, angle)),
        "complex128",
    )


def test_default_rotation_does_not_enable_clifford_deferral():
    term, generator = Pauli(2, n_units=1), Pauli(1, n_units=1)
    circuit = Circuit([Rotation(generator, math.pi / 2)])
    plain = Propagator(basis=Pauli, n_threads=1, pin_threads=False)
    framed = Propagator(basis=Pauli, clifford_frame=True, n_threads=1, pin_threads=False)
    assert not plain.clifford_frame and framed.clifford_frame
    assert max(plain.expectation_value(term, circuit).n_terms) == 2
    assert max(framed.expectation_value(term, circuit).n_terms) == 1


def test_truncation_disables_deferral_but_keeps_the_rotation_kernel():
    term, generator = Pauli(2, n_units=1), Pauli(1, n_units=1)
    angle = math.acos(0.05)
    prop = Propagator(
        basis=Pauli,
        clifford_frame=True,
        truncation=CoefficientTruncator(0.1),
        n_threads=1,
        pin_threads=False,
    )
    assert not prop.clifford_frame
    assert_terms(
        prop.propagate(term, Circuit([Rotation(generator, angle)])),
        above_cutoff(term.conjugate(generator, angle)),
        "float64",
    )


def test_complex_observables_use_the_checked_rotation_with_truncation():
    term, generator = Pauli(2, n_units=1), Pauli(1, n_units=1)
    angle = math.acos(0.05)
    prop = Propagator(basis=Pauli, truncation=CoefficientTruncator(0.1), n_threads=1)
    result = prop.propagate((1 + 0.4j) * term, Circuit([Rotation(generator, angle)]))
    expected = above_cutoff((1 + 0.4j) * term.conjugate(generator, angle))
    assert_terms(result, expected, "complex128")


def test_default_rotation_files_keep_the_custom_algebra_hash(tmp_path):
    original = 0.5 * WithoutFrame(2, n_units=1)
    path = tmp_path / "rotation.gz"
    original.save(path)
    with gzip.open(path, "rb") as stream:
        header = stream.read(32)
    assert header[:8] == b"PQTERMS\0"
    assert header[16:32] == stable_digest(WithoutFrame.ir())[:16].encode("ascii")
    assert WithoutFrame.load_terms(path).terms == original.terms


@pytest.mark.parametrize("basis", [Pauli, Majorana])
@pytest.mark.parametrize("dtype", ["float64", "complex128"])
def test_pi_rotation_does_not_create_roundoff_children(basis, dtype):
    term, generator = basis(2, n_units=1), basis(1, n_units=1)
    prop = Propagator(basis=basis, dtype=dtype, n_threads=1, pin_threads=False)
    result = prop.propagate(term, Circuit([Rotation(generator, math.pi)]))
    assert result.terms == {term: -1}
