"""Independent physical checks for the paper-inspired validation curves."""

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import expm

from benchmarks.dirac_paper.model import edges, free_hamiltonian, free_matrix
from benchmarks.dirac_paper.report import load
from benchmarks.dirac_paper.run import free_curve, interacting_curve, weyl_curve


def test_six_by_six_exact_free_revival() -> None:
    """The independent Hamiltonian has the integer spectrum needed for revival."""
    hamiltonian = free_hamiltonian(6, 6)
    eigenvalues = np.linalg.eigvalsh(hamiltonian)
    np.testing.assert_allclose(eigenvalues, np.rint(eigenvalues), atol=2e-14, rtol=0)
    np.testing.assert_allclose(expm(-2j * np.pi * hamiltonian), np.eye(36), atol=2e-14, rtol=0)
    assert len(edges(6, 6)) == 72 and (0, 5) in edges(6, 6) and (0, 30) in edges(6, 6)


def test_free_trotter_is_unitary_and_second_order() -> None:
    """Compare fixed-time evolution with an independent dense exponential."""
    exact = expm(-0.2j * free_hamiltonian(3, 3))
    coarse = np.linalg.matrix_power(free_matrix(3, 3, 0.1), 2)
    fine = np.linalg.matrix_power(free_matrix(3, 3, 0.05), 4)
    np.testing.assert_allclose(coarse.conj().T @ coarse, np.eye(9), atol=2e-14, rtol=0)
    assert np.linalg.norm(fine - exact) < 0.3 * np.linalg.norm(coarse - exact)


def test_free_dirac_factorization_matches_dense_reference() -> None:
    """Check actual propagation, normalization and the initial doublon value."""
    result = free_curve(rows=2, columns=2, doublons=2, steps=2, dt=0.1, workers=1)
    assert result["records"][0]["doublons"] == pytest.approx(2)
    assert max(row["max_density_error"] for row in result["records"]) < 2e-12
    assert max(row["terms"] for row in result["records"]) <= 17


@pytest.mark.parametrize("interaction", [1.0, 8.0])
def test_interacting_species_cutoff_matches_fixed_sector(interaction: float) -> None:
    """Use full fixed-sector dynamics to check the exact species projection."""
    result = interacting_curve(interaction=interaction, steps=2, dt=0.1, workers=1)
    assert result["sector_dimension"] == 36
    assert result["records"][0]["doublons"] == pytest.approx(2)
    for row in result["records"]:
        assert row["doublons"] == pytest.approx(row["trotter_reference"], abs=2e-11)
        assert row["terms"] <= 53**2


def test_weyl_clock_model_matches_dense_reference() -> None:
    """The Weyl control is a separate model with independently assembled matrices."""
    result = weyl_curve(steps=2, dt=0.1, workers=1)
    for row in result["records"]:
        assert row["value"] == pytest.approx(row["trotter_reference"], abs=2e-11)
        assert row["terms"] <= 4**6


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 0.5])
def test_physics_report_rejects_invalid_reference_agreement(tmp_path: Path, value: float) -> None:
    """Do not publish nonfinite values or a failed numerical comparison."""
    path = tmp_path / "curves.jsonl"
    metadata = {"metadata": {"host": "test"}}
    case = {
        "case": "weyl_clock_separate_control",
        "records": [{"time": 0, "value": value, "trotter_reference": 1, "terms": 2}],
    }
    path.write_text(json.dumps(metadata) + "\n" + json.dumps(case) + "\n")
    with pytest.raises(ValueError, match="invalid or unverified"):
        load(path)
