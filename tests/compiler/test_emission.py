"""Streaming preserves real scalar factors without introducing complex arithmetic."""

import math

import pytest

from propaq import Circuit, Pauli, Propagator, Rotation


class Scaled(Pauli):
    def conjugate(self, generator, angle):
        return angle * self


class Repeated(Pauli):
    def conjugate(self, generator, angle):
        return angle * self + 2 * self - self


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_real_infinite_factor_does_not_acquire_an_imaginary_component(dtype):
    prop = Propagator(basis=Scaled, dtype=dtype, n_threads=1, pin_threads=False)
    term = Scaled(2, n_units=1)
    result = prop.propagate(term, Circuit([Rotation(Scaled(0, n_units=1), math.inf)]))
    assert result.terms[term].real == math.inf
    assert result.terms[term].imag == 0


@pytest.mark.parametrize("dtype", ["float32", "float64", "complex128"])
@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("angle", [-1, 0, 0.5])
def test_repeated_source_emissions_merge_and_cancel(dtype, threads, angle):
    prop = Propagator(basis=Repeated, dtype=dtype, n_threads=threads, pin_threads=False)
    term = Repeated(2, n_units=1)
    result = prop.propagate(term, Circuit([Rotation(Repeated(1, n_units=1), angle)]))
    assert result.terms == ({term: angle + 1} if angle != -1 else {})
