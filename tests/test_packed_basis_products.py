"""Packed algebra products against independent dense matrices."""

from __future__ import annotations

import numpy as np
import pytest

from benchmarks.engine_rates.bases import Weyl
from propaq import Dirac
from propaq.basis import Basis
from tests.test_engine_rates import dense


@pytest.mark.parametrize("basis", [Dirac, Weyl])
def test_packed_products_against_dense(basis: type[Basis]) -> None:
    """Cover every two-site Dirac product and every one-site Weyl product."""
    units = 2 if basis is Dirac else 1
    terms = [basis(key, n_units=units) for key in range(16)]
    for left in terms:
        for right in terms:
            product = left.product(right)
            if isinstance(product, int):
                assert product == 0
                actual = np.zeros_like(dense(left))
            else:
                actual = dense(product)
            np.testing.assert_allclose(actual, dense(left) @ dense(right), atol=2e-12, rtol=2e-12)


@pytest.mark.parametrize("basis", [Dirac, Weyl])
def test_packed_multisite_products(basis: type[Basis]) -> None:
    """Exercise cross-site carries and fermion crossing signs."""
    random = np.random.default_rng(9238)
    units = 4 if basis is Dirac else 2
    for _ in range(60):
        left, right = [
            basis(int(random.integers(1 << (units * basis.bits_per_unit()))), n_units=units)
            for _ in range(2)
        ]
        product = left.product(right)
        if isinstance(product, int):
            assert product == 0
            actual = np.zeros_like(dense(left))
        else:
            actual = dense(product)
        np.testing.assert_allclose(actual, dense(left) @ dense(right), atol=2e-12, rtol=2e-12)


@pytest.mark.parametrize("units", [17, 33, 65])
def test_packed_products_match_site_reference_at_word_boundaries(units: int) -> None:
    """Compare arbitrary-width packed keys with scalar local multiplication."""
    import random

    from propaq.basis import Expansion
    from tests.basis_examples import SitewiseDirac
    from tests.basis_examples import Weyl as SitewiseWeyl

    random_bits = random.Random(39214)
    pairs: tuple[tuple[type[Basis], type[Basis]], ...] = (
        (Dirac, SitewiseDirac),
        (Weyl, SitewiseWeyl),
    )
    for basis, reference in pairs:
        width = units * basis.bits_per_unit()
        for _ in range(20):
            left = random_bits.getrandbits(width)
            right = (
                random_bits.getrandbits(width)
                if basis is Weyl
                else (1 << random_bits.randrange(width))
            )
            if basis is Weyl:
                assert (
                    Weyl(left, n_units=units).weight() == SitewiseWeyl(left, n_units=units).weight()
                )
                assert Weyl(left, n_units=units).commutes(
                    Weyl(right, n_units=units)
                ) == SitewiseWeyl(left, n_units=units).commutes(SitewiseWeyl(right, n_units=units))
            actual = Expansion(basis(left, n_units=units).product(basis(right, n_units=units)))
            expected = Expansion(
                reference(left, n_units=units).product(reference(right, n_units=units))
            )
            assert {t.bits.value: c for t, c in actual.items()} == pytest.approx(
                {t.bits.value: c for t, c in expected.items()}, abs=2e-12, rel=2e-12
            )
