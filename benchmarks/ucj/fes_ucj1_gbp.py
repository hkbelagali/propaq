"""Single-layer (L)UCJ on 4Fe-4S (54e, 36o): Gaussian-branch expansion versus the exact polynomial energy.

The exact value comes from fermiprop.UCJBackPropagator (arXiv:2607.21337). The GBP value branches the
single Jastrow into parity branches, keeps the top M determinants, and evaluates the Rayleigh quotient
with the non-orthogonal Wick evaluator. Also reports the NOCI energy over the kept determinants.
"""
import argparse, importlib.util, json, pickle, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve()
_spec = importlib.util.spec_from_file_location("propaq_ucj_gbp", HERE.parents[2] / "propaq" / "ucj" / "gbp.py")
gbp = importlib.util.module_from_spec(_spec); sys.modules[_spec.name] = gbp; _spec.loader.exec_module(gbp)
import ffsim  # noqa: E402
from pyscf import cc  # noqa: E402
import pyscf.tools.fcidump  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--fermiprop", required=True)
ap.add_argument("--variant", required=True, choices=["hex_lucj1", "hex_lucj1p5", "dense_ucj1p5"])
ap.add_argument("--max-dets", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128, 256])
ap.add_argument("--out", required=True)
ap.add_argument("--branch-eps", type=float, default=1e-9)
ap.add_argument("--e-exact", type=float, default=None, help="skip fermiprop and use this exact energy")
args = ap.parse_args()
sys.path.insert(0, args.fermiprop)
from fermiprop import UCJBackPropagator  # noqa: E402

with open(f"{args.dir}/ucj_op.pkl", "rb") as f:
    cached = pickle.load(f)
h1e, h2e, ecore = cached["h1e"], cached["h2e"], cached["ecore"]
norb, nelec = int(cached["num_orb"]), tuple(int(x) for x in cached["nelec"])

if args.variant == "dense_ucj1p5":
    op = cached["ucj_op"]
else:
    mf = pyscf.tools.fcidump.to_scf(f"{args.dir}/fcidump_Fe4S4_MO.txt"); mf.max_cycle, mf.conv_tol = 100, 1e-9
    mf = mf.newton(); mf.kernel()
    c = cc.CCSD(mf); c.kernel()
    pairs = ([(p, p + 1) for p in range(norb - 1)], [(p, p) for p in range(0, norb, 4) if p <= 16])
    if args.variant == "hex_lucj1":
        op = ffsim.UCJOpSpinBalanced.from_t_amplitudes(c.t2, n_reps=1, interaction_pairs=pairs)
    else:
        base = ffsim.UCJOpSpinBalanced.from_t_amplitudes(c.t2, n_reps=2, interaction_pairs=pairs)
        op = ffsim.UCJOpSpinBalanced(diag_coulomb_mats=base.diag_coulomb_mats[:1], orbital_rotations=base.orbital_rotations[:1],
                                     final_orbital_rotation=base.orbital_rotations[1].conj().T)

t0 = time.perf_counter()
if args.e_exact is not None:
    e_exact = args.e_exact
else:
    e_exact = float(UCJBackPropagator(op, nelec=nelec, num_orb=norb, h1e=h1e, h2e=h2e, ecore=ecore).propagate(show_progress=False))
t_exact = time.perf_counter() - t0
circ = gbp.UCJCircuit.from_ffsim(op, nelec)
br = gbp.jastrow_branches(circ.layers[0].jastrow, eps=args.branch_eps)
w = np.sort(np.abs(br.coeffs) ** 2)[::-1]
cum = np.cumsum(w)
eta, theta = circ.layers[0].eta_theta()
tri = np.abs(theta[np.triu_indices(2 * norb, 1)])
ref = {"kind": "reference", "variant": args.variant, "e_exact": e_exact, "t_exact_s": t_exact,
       "e_hf": float(cached["hf_energy"]), "e_ccsd": float(cached["ccsd_energy"]),
       "pairs_nonzero": int((tri > 1e-14).sum()), "sum_abs_theta": float(tri.sum()), "branch_eps": args.branch_eps, "n_branches": len(w), "kept_parseval": float(cum[-1])}
print(json.dumps(ref), flush=True)
with open(args.out, "a") as f:
    f.write(json.dumps(ref) + "\n")

ev = gbp.DeterminantPairEvaluator(norb, h1e, h2e, ecore)
for m in args.max_dets:
    t0 = time.perf_counter()
    state, stats = gbp.propagate_all_layers(circ, max_dets=m, branch_eps=args.branch_eps)
    t_prop = time.perf_counter() - t0
    t0 = time.perf_counter()
    H, S = ev.matrices(state)
    t_mat = time.perf_counter() - t0
    cvec = state.coeffs
    norm2 = float(np.real(cvec.conj() @ S @ cvec))
    e = float(np.real(cvec.conj() @ H @ cvec) / norm2)
    rec = {"kind": "gbp", "variant": args.variant, "n_dets": len(state), "e_gbp": e, "e_noci": gbp._noci_energy(H, S),
           "err_mha": 1e3 * (e - e_exact), "noci_minus_exact_mha": 1e3 * (gbp._noci_energy(H, S) - e_exact),
           "norm2": norm2, "missing_parseval": float(1 - cum[min(m, len(cum)) - 1]),
           "dropped_l1": stats[0].dropped_l1, "t_propagate_s": t_prop, "t_matrix_s": t_mat}
    print(json.dumps(rec), flush=True)
    with open(args.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
