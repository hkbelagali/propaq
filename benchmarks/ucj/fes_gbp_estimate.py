"""Cost inputs for Gaussian-branch propagation on the 4Fe-4S (54e, 36o) two-layer CCSD UCJ circuit.

Rebuilds the n_reps=2 CCSD UCJ operator (the run_UCJ.py `base_op` before it is cut to 1.5 layers),
then reports per-layer Jastrow angle statistics, branch counts versus cutoff, and the time of
one determinant-pair energy evaluation at N = 36.
"""

import argparse
import importlib.util
import json
import pickle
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
import pyscf.cc  # noqa: E402
import pyscf.tools.fcidump  # noqa: E402


def enumerate_counts(jso, eps, max_entries, time_cap):
    """Parity-branch enumeration with partial-branch cutoff eps. Returns counts or None if capped."""
    layer = gbp.UCJLayer(np.eye(1), jso)
    eta, theta = layer.eta_theta()
    m = theta.shape[0]
    iu, iv = np.triu_indices(m, 1)
    t = theta[iu, iv]
    keep = np.abs(t) > 0
    iu, iv, t = iu[keep], iv[keep], t[keep]
    order = np.argsort(-np.abs(t))
    br = {0: 1.0 + 0j}
    dropped_partial = 0.0
    t0 = time.perf_counter()
    for n_done, k in enumerate(order):
        c, s = np.cos(t[k] / 4), 1j * np.sin(t[k] / 4)
        flip = (1 << int(iu[k])) | (1 << int(iv[k]))
        new = {}
        for key, val in br.items():
            a = val * c
            if abs(a) > eps:
                new[key] = new.get(key, 0) + a
            else:
                dropped_partial += abs(a)
            b = val * s
            if abs(b) > eps:
                k2 = key ^ flip
                new[k2] = new.get(k2, 0) + b
            else:
                dropped_partial += abs(b)
        br = new
        if len(br) > max_entries or time.perf_counter() - t0 > time_cap:
            return {"eps": eps, "capped": True, "pairs_done": n_done + 1, "entries": len(br)}
    coeffs = np.array(list(br.values()))
    return {"eps": eps, "capped": False, "n_branches": len(coeffs), "kept_l1": float(np.abs(coeffs).sum()),
            "top_abs": float(np.abs(coeffs).max()), "dropped_partial_l1": dropped_partial,
            "n_ge_1e-2": int((np.abs(coeffs) >= 1e-2).sum()), "n_ge_1e-3": int((np.abs(coeffs) >= 1e-3).sum()),
            "t_s": time.perf_counter() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True)
    ap.add_argument("--fcidump", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eps", type=float, nargs="+", default=[1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4])
    args = ap.parse_args()
    out = {}

    with open(args.pkl, "rb") as f:
        cached = pickle.load(f)
    h1e, h2e, nelec, ecore = cached["h1e"], cached["h2e"], tuple(cached["nelec"]), cached["ecore"]
    norb = int(cached["num_orb"])
    out.update(norb=norb, nelec=nelec, e_hf=float(cached["hf_energy"]), e_ccsd=float(cached["ccsd_energy"]))

    t0 = time.perf_counter()
    mf = pyscf.tools.fcidump.to_scf(args.fcidump)
    mf.max_cycle, mf.conv_tol = 100, 1e-9
    mf = mf.newton()
    mf.kernel()
    cc = pyscf.cc.CCSD(mf)
    cc.kernel()
    out["ccsd_rerun"] = {"e_hf": float(mf.e_tot), "e_ccsd": float(cc.e_tot), "converged": bool(cc.converged),
                         "t_s": time.perf_counter() - t0}
    op2 = ffsim.UCJOpSpinBalanced.from_t_amplitudes(cc.t2, n_reps=2)
    cached_op = cached["ucj_op"]
    out["layer1_matches_cached"] = float(np.abs(op2.diag_coulomb_mats[0] - cached_op.diag_coulomb_mats[0]).max())
    circ = gbp.UCJCircuit.from_ffsim(op2, nelec)
    print(json.dumps(out), flush=True)

    layers = []
    for k, layer in enumerate(circ.layers):
        eta, theta = layer.eta_theta()
        tri = np.abs(theta[np.triu_indices(2 * norb, 1)])
        rec = {"layer": k + 1, "pairs_nonzero": int((tri > 0).sum()), "sum_abs_theta": float(tri.sum()),
               "max_abs_theta": float(tri.max()),
               "quantiles_abs_theta": {q: float(np.quantile(tri[tri > 0], q)) for q in (0.5, 0.9, 0.99)},
               "n_pairs_gt": {str(x): int((tri > x).sum()) for x in (1e-1, 1e-2, 1e-3)},
               "l1_bound": float(np.exp(np.sum(np.log(np.abs(np.cos(tri / 4)) + np.abs(np.sin(tri / 4)))))),
               "counts": []}
        for eps in args.eps:
            rec["counts"].append(enumerate_counts(layer.jastrow, eps, max_entries=3_000_000, time_cap=900))
            print(json.dumps({"layer": k + 1, **rec["counts"][-1]}), flush=True)
        layers.append(rec)
    out["layers"] = layers

    # time one determinant-pair evaluation at N = 36 (branch-all evaluator)
    rng = np.random.default_rng(0)
    def rand_det(ne):
        return np.linalg.qr(rng.normal(size=(norb, ne)) + 1j * rng.normal(size=(norb, ne)))[0]
    ev = gbp.DeterminantPairEvaluator(norb, h1e, h2e, ecore)
    A = (rand_det(nelec[0]), rand_det(nelec[1]))
    B = (rand_det(nelec[0]), rand_det(nelec[1]))
    ev.pair(*A, *B)
    ts = []
    for _ in range(5):
        t0 = time.perf_counter(); ev.pair(*A, *B); ts.append(time.perf_counter() - t0)
    out["t_pair_branch_all_s"] = float(np.median(ts))
    # HF determinant energy check through the same evaluator
    eye = np.eye(norb, dtype=complex)
    hfd = (eye[:, :nelec[0]], eye[:, :nelec[1]])
    out["e_hf_from_pair_evaluator"] = float(np.real(ev.pair(*hfd, *hfd)[0]))
    print(json.dumps({k: out[k] for k in ("t_pair_branch_all_s", "e_hf_from_pair_evaluator")}), flush=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
