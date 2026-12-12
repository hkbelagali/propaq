"""Analytical GBP cases that require no optional circuit framework."""

import numpy as np
import pytest

from propaq.ucj.gbp import UCJCircuit, UCJLayer, gbp_energy


@pytest.mark.parametrize("one_body", [False, True])
def test_empty_hamiltonian_term_groups_keep_core_energy(one_body):
    circuit = UCJCircuit(2, (1, 1), (UCJLayer(np.eye(2), np.zeros((4, 4))),))
    h1 = np.diag([0.5, 0.0]) if one_body else np.zeros((2, 2))
    result = gbp_energy(circuit, h1, np.zeros((2, 2, 2, 2)), ecore=1.25)
    expected = 2.25 if one_body else 1.25
    assert result.energy == pytest.approx(expected, rel=0, abs=1e-14)
    assert result.noci_energy == pytest.approx(expected, rel=0, abs=1e-14)
    assert result.norm2 == pytest.approx(1.0, rel=0, abs=1e-14)


def test_zero_norm_after_truncation_raises():
    layer = UCJLayer(np.eye(2), np.zeros((4, 4)))
    circuit = UCJCircuit(2, (1, 1), (layer, layer))
    with pytest.raises(ValueError, match="positive finite norm"):
        gbp_energy(circuit, np.zeros((2, 2)), np.zeros((2, 2, 2, 2)), max_dets=0)
