"""Tests for Gaussian-branch propagation (propaq/ucj/gbp.py) against ffsim statevectors."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ffsim = pytest.importorskip("ffsim")
scipy_linalg = pytest.importorskip("scipy.linalg")

_spec = importlib.util.spec_from_file_location(
    "propaq_ucj_gbp", Path(__file__).resolve().parents[2] / "propaq" / "ucj" / "gbp.py"
)
gbp = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = gbp
_spec.loader.exec_module(gbp)


def det_to_vec(norb, nelec, ca, cb):
    """ffsim vector of the determinant with orbital columns ca (alpha) and cb (beta)."""

    def complete(c):
        return np.hstack([c, scipy_linalg.null_space(c.conj().T)])

    return ffsim.slater_determinant(
        norb, (range(nelec[0]), range(nelec[1])), orbital_rotation=(complete(ca), complete(cb))
    )


def ffsim_energy(op, ham, norb, nelec):
    vec = ffsim.apply_unitary(ffsim.hartree_fock_state(norb, nelec), op, norb=norb, nelec=nelec)
    lin = ffsim.linear_operator(ham, norb=norb, nelec=nelec)
    return float(np.real(np.vdot(vec, lin @ vec)))


def make(norb, nelec, n_reps, seed, final=True):
    op = ffsim.random.random_ucj_op_spin_balanced(
        norb, n_reps=n_reps, with_final_orbital_rotation=final, seed=seed
    )
    ham = ffsim.random.random_molecular_hamiltonian(norb, seed=seed + 1)
    return op, ham


def test_branch_identity_on_determinant():
    norb, nelec = 4, (2, 2)
    rng = np.random.default_rng(3)
    op, _ = make(norb, nelec, 1, seed=11, final=False)
    circ = gbp.UCJCircuit.from_ffsim(op, nelec)
    jso = circ.layers[0].jastrow
    # random determinant
    ca = np.linalg.qr(rng.normal(size=(norb, 2)) + 1j * rng.normal(size=(norb, 2)))[0]
    cb = np.linalg.qr(rng.normal(size=(norb, 2)) + 1j * rng.normal(size=(norb, 2)))[0]
    v0 = det_to_vec(norb, nelec, ca, cb)
    aa, ab = op.diag_coulomb_mats[0]
    ref = ffsim.apply_diag_coulomb_evolution(v0, (aa, ab, aa), time=-1.0, norb=norb, nelec=nelec)
    br = gbp.jastrow_branches(jso)
    st = gbp.DetExpansion(np.ones(1, complex), ca[None], cb[None])
    out, _, _ = gbp._apply_jastrow_branches(st, br, norb, 0.0, None)
    vec = sum(
        c * det_to_vec(norb, nelec, a, b) for c, a, b in zip(out.coeffs, out.orbs_a, out.orbs_b)
    )
    assert np.abs(vec - ref).max() < 1e-12


@pytest.mark.parametrize("final", [False, True])
def test_single_layer_energy_exact(final):
    norb, nelec = 4, (2, 2)
    op, ham = make(norb, nelec, 1, seed=5, final=final)
    circ = gbp.UCJCircuit.from_ffsim(op, nelec)
    res = gbp.gbp_energy(circ, ham.one_body_tensor, ham.two_body_tensor, ham.constant)
    assert res.n_dets == 1
    assert abs(res.energy - ffsim_energy(op, ham, norb, nelec)) < 1e-10


@pytest.mark.parametrize("norb,nelec,n_reps", [(4, (2, 2), 2), (3, (2, 1), 2), (2, (1, 1), 3)])
def test_multi_layer_untruncated_exact(norb, nelec, n_reps):
    op, ham = make(norb, nelec, n_reps, seed=21, final=True)
    circ = gbp.UCJCircuit.from_ffsim(op, nelec)
    res = gbp.gbp_energy(circ, ham.one_body_tensor, ham.two_body_tensor, ham.constant)
    assert abs(res.norm2 - 1) < 1e-10
    assert abs(res.energy - ffsim_energy(op, ham, norb, nelec)) < 1e-9


def test_truncated_energy_is_variational():
    norb, nelec = 4, (2, 2)
    op, ham = make(norb, nelec, 2, seed=31, final=True)
    circ = gbp.UCJCircuit.from_ffsim(op, nelec)
    lin = ffsim.linear_operator(ham, norb=norb, nelec=nelec)
    from scipy.sparse.linalg import eigsh

    e0 = eigsh(lin, k=1, which="SA")[0][0]
    for m in (1, 3, 10, 30):
        res = gbp.gbp_energy(
            circ, ham.one_body_tensor, ham.two_body_tensor, ham.constant, max_dets=m
        )
        assert res.energy >= e0 - 1e-10
        assert res.noci_energy >= e0 - 1e-10
        assert res.noci_energy <= res.energy + 1e-10


def test_truncated_matches_fock_space_with_singular_overlaps():
    """Exactly singular overlaps between branch determinants. Compare truncated GBP energies with the
    Fock-space energy of the same truncated state pushed through the exact last layer."""
    norb, nelec = 4, (2, 2)
    base = ffsim.random.random_ucj_op_spin_balanced(
        norb, n_reps=2, with_final_orbital_rotation=True, seed=41
    )
    # With 45-degree rotations in blocks {0,2} and {1,3}, flipping mode 2 (or 3)
    # maps an occupied orbital to an orthogonal one, so some branch overlaps are exactly 0.
    c = 1 / np.sqrt(2)
    u0 = np.zeros((norb, norb))
    u0[np.ix_([0, 2], [0, 2])] = [[c, -c], [c, c]]
    u0[np.ix_([1, 3], [1, 3])] = [[c, -c], [c, c]]
    rots = base.orbital_rotations.copy()
    rots[0] = u0
    rots[1] = np.eye(norb)
    dcm = base.diag_coulomb_mats.copy()
    dcm[1] = (
        0.0  # Zero last Jastrow gives no term phases, so <A|B> = 0 enters the matrix elements directly
    )
    op = ffsim.UCJOpSpinBalanced(
        diag_coulomb_mats=dcm,
        orbital_rotations=rots,
        final_orbital_rotation=base.final_orbital_rotation,
    )
    ham = ffsim.random.random_molecular_hamiltonian(norb, seed=42)
    circ = gbp.UCJCircuit.from_ffsim(op, nelec)
    last = ffsim.UCJOpSpinBalanced(
        diag_coulomb_mats=op.diag_coulomb_mats[-1:],
        orbital_rotations=op.orbital_rotations[-1:],
        final_orbital_rotation=op.final_orbital_rotation,
    )
    lin = ffsim.linear_operator(ham, norb=norb, nelec=nelec)
    ev = gbp.FinalLayerEvaluator(circ, ham.one_body_tensor, ham.two_body_tensor, ham.constant)
    saw_singular = False
    for m in (2, 5, 12, 40):
        state, _ = gbp.propagate_layers(circ, max_dets=m)
        vec = sum(
            c * det_to_vec(norb, nelec, a, b)
            for c, a, b in zip(state.coeffs, state.orbs_a, state.orbs_b)
        )
        out = ffsim.apply_unitary(vec, last, norb=norb, nelec=nelec)
        e_ref = float(np.real(np.vdot(out, lin @ out) / np.vdot(vec, vec)))
        H, S, dmin = ev.matrices(state)
        c = state.coeffs
        e = float(np.real(c.conj() @ H @ c) / np.real(c.conj() @ S @ c))
        saw_singular |= dmin < 1e-12
        assert abs(e - e_ref) < 1e-10
    assert saw_singular


def _vec_of(state, norb, nelec):
    return sum(
        c * det_to_vec(norb, nelec, a, b)
        for c, a, b in zip(state.coeffs, state.orbs_a, state.orbs_b)
    )


@pytest.mark.parametrize("norb,nelec,n_reps", [(4, (2, 2), 2), (3, (2, 1), 2), (2, (1, 1), 3)])
def test_branch_all_untruncated_exact(norb, nelec, n_reps):
    op, ham = make(norb, nelec, n_reps, seed=51, final=True)
    circ = gbp.UCJCircuit.from_ffsim(op, nelec)
    state, _ = gbp.propagate_all_layers(circ)
    ref = ffsim.apply_unitary(ffsim.hartree_fock_state(norb, nelec), op, norb=norb, nelec=nelec)
    assert np.abs(_vec_of(state, norb, nelec) - ref).max() < 1e-10
    if len(state) <= 300:
        ev = gbp.DeterminantPairEvaluator(
            norb, ham.one_body_tensor, ham.two_body_tensor, ham.constant
        )
        H, S = ev.matrices(state)
        c = state.coeffs
        e = float(np.real(c.conj() @ H @ c) / np.real(c.conj() @ S @ c))
        assert abs(e - ffsim_energy(op, ham, norb, nelec)) < 1e-9


def test_branch_all_truncated_matches_fock_space_singular():
    """Determinant-pair evaluator vs Fock space, with exactly singular overlaps (45-degree blocks)."""
    norb, nelec = 4, (2, 2)
    base = ffsim.random.random_ucj_op_spin_balanced(
        norb, n_reps=2, with_final_orbital_rotation=True, seed=61
    )
    c = 1 / np.sqrt(2)
    u0 = np.zeros((norb, norb))
    u0[np.ix_([0, 2], [0, 2])] = [[c, -c], [c, c]]
    u0[np.ix_([1, 3], [1, 3])] = [[c, -c], [c, c]]
    rots = base.orbital_rotations.copy()
    rots[0] = u0
    op = ffsim.UCJOpSpinBalanced(
        diag_coulomb_mats=base.diag_coulomb_mats,
        orbital_rotations=rots,
        final_orbital_rotation=base.final_orbital_rotation,
    )
    ham = ffsim.random.random_molecular_hamiltonian(norb, seed=62)
    circ = gbp.UCJCircuit.from_ffsim(op, nelec)
    lin = ffsim.linear_operator(ham, norb=norb, nelec=nelec)
    ev = gbp.DeterminantPairEvaluator(norb, ham.one_body_tensor, ham.two_body_tensor, ham.constant)
    saw = False
    for m in (2, 6, 20, 60):
        state, _ = gbp.propagate_all_layers(circ, max_dets=m)
        vec = _vec_of(state, norb, nelec)
        e_ref = float(np.real(np.vdot(vec, lin @ vec) / np.vdot(vec, vec)))
        H, S = ev.matrices(state)
        cc = state.coeffs
        e = float(np.real(cc.conj() @ H @ cc) / np.real(cc.conj() @ S @ cc))
        saw |= bool((np.abs(S) < 1e-12).any())
        assert abs(e - e_ref) < 1e-9
    assert saw
