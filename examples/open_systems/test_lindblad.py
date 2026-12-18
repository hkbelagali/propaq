"""Check compiled channels against analytical limits and independent density evolution."""

import numpy as np
import pytest

from examples.open_systems.lindblad_qubit import (
    AmplitudeDampedPauli,
    DrivenQubit,
    HeisenbergStep,
    simulate,
)
from propaq import Expansion


@pytest.mark.parametrize("omega,gamma", [(0, 0.6), (2, 0), (2, 0.4)])
def test_compiled_trajectory_matches_independent_kraus_maps(omega: float, gamma: float) -> None:
    """Check density evolution and the exact decay and coherent limits."""
    result = simulate(DrivenQubit(omega, gamma), dt=0.04, steps=40)
    np.testing.assert_allclose(result.bloch, result.kraus_split, atol=2e-12, rtol=0)
    if omega == 0:
        np.testing.assert_allclose(
            (1 - result.bloch[:, 2]) / 2, np.exp(-gamma * result.times), atol=2e-12, rtol=0
        )
    if gamma == 0:
        np.testing.assert_allclose(result.bloch[:, 2], -np.cos(omega * result.times), atol=2e-12)
        np.testing.assert_allclose(result.bloch[:, 1], np.sin(omega * result.times), atol=2e-12)


def test_strang_splitting_converges_at_second_order() -> None:
    """Halving the time step must reduce observable error by approximately four."""
    errors = []
    for dt, steps in [(0.08, 25), (0.04, 50)]:
        result = simulate(DrivenQubit(2, 0.6), dt=dt, steps=steps)
        errors.append(np.max(abs(result.bloch - result.lindblad)))
    assert 3.8 < errors[0] / errors[1] < 4.2


def test_noise_and_rotations_run_without_python_basis_callbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject any Python algebra callback after the LLVM program is built."""
    evolution = HeisenbergStep(DrivenQubit(2, 0.5), 0.04)

    def fail(*args, **kwargs):
        raise AssertionError("compiled propagation must not call Python basis methods")

    monkeypatch.setattr(AmplitudeDampedPauli, "noise", fail)
    monkeypatch.setattr(AmplitudeDampedPauli, "conjugate", fail)
    result = evolution.advance(Expansion(AmplitudeDampedPauli(2, n_units=1)))
    assert np.isfinite(evolution.readout(result))


@pytest.mark.parametrize("omega,gamma", [(np.nan, 1), (1, np.inf), (1, -0.1)])
def test_invalid_model_is_rejected(omega: float, gamma: float) -> None:
    """Reject invalid rates and nonfinite Hamiltonian parameters."""
    with pytest.raises(ValueError, match="finite"):
        DrivenQubit(omega, gamma)


@pytest.mark.parametrize("dt", [0, -0.1, np.nan, np.inf])
def test_invalid_time_step_is_rejected(dt: float) -> None:
    """Reject a step that cannot define a finite decay channel."""
    with pytest.raises(ValueError, match="positive"):
        HeisenbergStep(DrivenQubit(2, 0.5), dt)


def test_step_rejects_geometry_other_than_one_qubit() -> None:
    """Keep the local drive geometry explicit."""
    evolution = HeisenbergStep(DrivenQubit(2, 0.5), 0.04)
    with pytest.raises(ValueError, match="one unit"):
        evolution.advance(Expansion(AmplitudeDampedPauli(2, n_units=2)))
