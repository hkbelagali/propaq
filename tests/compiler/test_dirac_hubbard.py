"""
Interacting Dirac lattice dynamics agree with a fixed-particle reference.
"""

import pytest

from examples.usage.dirac_hubbard import validate


def test_hubbard_particle_cutoff_matches_independent_sector_dynamics():
    value, terms, dimension, gates = validate()
    assert value == pytest.approx(0.766346162786, abs=2e-11)
    assert terms <= 4501
    assert dimension == 66 and gates == 40


def test_reference_size_is_bounded_before_allocating_matrices():
    with pytest.raises(ValueError, match="limited to 256"):
        validate(rows=20, columns=20)
    with pytest.raises(ValueError, match="positive"):
        validate(rows=0)
