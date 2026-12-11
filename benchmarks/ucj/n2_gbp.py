"""Gaussian-branch propagation (GBP) on N2 (10e, 8o) cc-pVDZ with CCSD-initialised LUCJ.

Reference values come from ffsim statevectors. For each cap on the number of
determinants kept after the first Jastrow layer(s), the script reports:
  E_GBP   Rayleigh quotient of the truncated state (variational)
  E_NOCI  lowest eigenvalue of H in the span of the kept determinants (after the last layer)
  norm2   <chi|chi> of the truncated state (1 when nothing is dropped)
  fid     fidelity of the truncated state before the last layer with the exact state
"""

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
_spec = importlib.util.spec_from_file_location("propaq_ucj_gbp", HERE.parents[2] / "propaq" / "ucj" / "gbp.py")
gbp = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = gbp
_spec.loader.exec_module(gbp)

import ffsim  # noqa: E402
import pyscf  # noqa: E402
from pyscf import cc, mcscf, scf  # noqa: E402
from scipy.linalg import null_space  # noqa: E402


def det_to_vec(norb, nelec, ca, cb):
    def complete(c):
        return np.hstack([c, null_space(c.conj().T)])
    return ffsim.slater_determinant(norb, (range(nelec[0]), range(nelec[1])), orbital_rotation=(complete(ca), complete(cb)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bond", type=float, default=1.10)
    ap.add_argument("--n-reps", type=int, default=2)
    ap.add_argument("--max-dets", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128])
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--mode", choices=["exact_last", "branch_all"], default="exact_last")
    args = ap.parse_args()

    mol = pyscf.gto.M(atom=f"N 0 0 0; N 0 0 {args.bond}", basis="cc-pvdz", symmetry=False, verbose=0)
    mf = scf.RHF(mol).run()
    ncore, norb, nelec = 2, 8, (5, 5)
    active = range(ncore, ncore + norb)
    mol_data = ffsim.MolecularData.from_scf(mf, active_space=active)
    ham = mol_data.hamiltonian
    e_casci = mcscf.CASCI(mf, norb, sum(nelec)).kernel()[0]
    frozen = list(range(ncore)) + list(range(ncore + norb, mf.mo_coeff.shape[1]))
    ccsd = cc.CCSD(mf, frozen=frozen).run()
    pairs = ([(p, p + 1) for p in range(norb - 1)], [(p, p) for p in range(norb)])

    lin = ffsim.linear_operator(ham, norb=norb, nelec=nelec)
    hf = ffsim.hartree_fock_state(norb, nelec)

    def e_of(vec):
        return float(np.real(np.vdot(vec, lin @ vec)))

    rec = {"bond": args.bond, "norb": norb, "nelec": nelec, "n_reps": args.n_reps,
           "e_hf": float(mf.e_tot), "e_ccsd": float(ccsd.e_tot), "e_fci": float(e_casci),
           "e_hf_active": e_of(hf)}
    ops = {}
    for n in sorted({1, args.n_reps}):
        ops[n] = ffsim.UCJOpSpinBalanced.from_t_amplitudes(ccsd.t2, t1=ccsd.t1, n_reps=n, interaction_pairs=pairs)
        rec[f"e_ucj{n}"] = e_of(ffsim.apply_unitary(hf, ops[n], norb=norb, nelec=nelec))
    op = ops[args.n_reps]
    circ = gbp.UCJCircuit.from_ffsim(op, nelec)

    # exact state before the last layer (layers 1..L-1, no final rotation)
    pre = ffsim.UCJOpSpinBalanced(diag_coulomb_mats=op.diag_coulomb_mats[:-1],
                                  orbital_rotations=op.orbital_rotations[:-1], final_orbital_rotation=None)
    chi_exact = ffsim.apply_unitary(hf, pre, norb=norb, nelec=nelec)
    last = ffsim.UCJOpSpinBalanced(diag_coulomb_mats=op.diag_coulomb_mats[-1:],
                                   orbital_rotations=op.orbital_rotations[-1:],
                                   final_orbital_rotation=op.final_orbital_rotation)

    lam = []
    for k, layer in enumerate(circ.layers):
        eta, theta = layer.eta_theta()
        br = gbp.jastrow_branches(layer.jastrow)
        lam.append({"layer": k + 1, "pairs": br.n_pairs, "sum_abs_theta": float(np.abs(np.triu(theta, 1)).sum()),
                    "max_abs_theta": float(np.abs(theta).max()), "n_branches_untruncated": len(br.coeffs),
                    "branch_l1": br.l1, "top_branch_abs": float(np.abs(br.coeffs[:5]).round(6).tolist()[0])})
    rec["layers"] = lam
    print(json.dumps(rec), flush=True)
    with open(args.out, "a") as f:
        f.write(json.dumps({"kind": "reference", **rec}) + "\n")

    full = ffsim.apply_unitary(hf, op, norb=norb, nelec=nelec)
    if args.mode == "exact_last":
        ev = gbp.FinalLayerEvaluator(circ, ham.one_body_tensor, ham.two_body_tensor, ham.constant)
    else:
        ev = gbp.DeterminantPairEvaluator(norb, ham.one_body_tensor, ham.two_body_tensor, ham.constant)
    for m in args.max_dets:
        t0 = time.perf_counter()
        if args.mode == "exact_last":
            state, stats = gbp.propagate_layers(circ, eps=0.0, max_dets=m)
        else:
            state, stats = gbp.propagate_all_layers(circ, eps=0.0, max_dets=m)
        t_prop = time.perf_counter() - t0
        vec = sum(c * det_to_vec(norb, nelec, a, b) for c, a, b in zip(state.coeffs, state.orbs_a, state.orbs_b))
        nrm = float(np.real(np.vdot(vec, vec)))
        if args.mode == "exact_last":
            fid = float(abs(np.vdot(chi_exact, vec)) ** 2 / nrm)
            e_check = e_of(ffsim.apply_unitary(vec, last, norb=norb, nelec=nelec)) / nrm
        else:
            fid = float(abs(np.vdot(full, vec)) ** 2 / nrm)
            e_check = e_of(vec) / nrm
        t0 = time.perf_counter()
        if args.mode == "exact_last":
            H, S, dmin = ev.matrices(state)
        else:
            H, S = ev.matrices(state)
            dmin = float(np.abs(S).min())
        t_eval = time.perf_counter() - t0
        c = state.coeffs
        norm2 = float(np.real(c.conj() @ S @ c))
        e = float(np.real(c.conj() @ H @ c) / norm2)
        e_noci = gbp._noci_energy(H, S)
        npairs = len(state) * (len(state) + 1) // 2
        out = {"kind": "gbp", "mode": args.mode, "bond": args.bond, "max_dets": m, "n_dets": len(state), "e_gbp": e,
               "e_noci": e_noci, "e_fock_check": e_check, "check_diff": e - e_check,
               "norm2": norm2, "norm2_check": nrm, "fidelity": fid,
               "err_vs_ucj_mha": 1e3 * (e - rec[f"e_ucj{args.n_reps}"]), "err_vs_fci_mha": 1e3 * (e - rec["e_fci"]),
               "noci_err_vs_fci_mha": 1e3 * (e_noci - rec["e_fci"]), "min_abs": dmin,
               "t_propagate_s": t_prop, "t_matrix_s": t_eval, "n_pairs": npairs, "t_per_pair_ms": 1e3 * t_eval / npairs,
               "dropped_l1": [s.dropped_l1 for s in stats]}
        print(json.dumps(out), flush=True)
        with open(args.out, "a") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
