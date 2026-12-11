"""Branch weights for two-layer CCSD LUCJ on 4Fe-4S (54e, 36o) with heavy-hex and square pair sets.

For each variant and each layer: number of Jastrow pairs, sum |theta|, max |theta|, and the
missing Parseval (l2) weight 1 - sum_{top M} |c_v|^2 of the parity branches.
"""
import importlib.util, json, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve()
_spec = importlib.util.spec_from_file_location("propaq_ucj_gbp", HERE.parents[2] / "propaq" / "ucj" / "gbp.py")
gbp = importlib.util.module_from_spec(_spec); sys.modules[_spec.name] = gbp; _spec.loader.exec_module(gbp)
import ffsim  # noqa: E402
from pyscf import cc  # noqa: E402
import pyscf.tools.fcidump  # noqa: E402

MS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]
D, out_path = sys.argv[1], sys.argv[2]
mf = pyscf.tools.fcidump.to_scf(f"{D}/fcidump_Fe4S4_MO.txt"); mf.max_cycle, mf.conv_tol = 100, 1e-9
mf = mf.newton(); mf.kernel()
c = cc.CCSD(mf); c.kernel()
norb = 36
aa = [(p, p + 1) for p in range(norb - 1)]
variants = {
    "hex_truncated": (aa, [(p, p) for p in range(0, norb, 4) if p <= 16]),  # as in Sci. Adv. 11, 25 (2025)
    "hex": (aa, [(p, p) for p in range(0, norb, 4)]),
    "square": (aa, [(p, p) for p in range(norb)]),
}
out = {}
for name, pairs in variants.items():
    op = ffsim.UCJOpSpinBalanced.from_t_amplitudes(c.t2, n_reps=2, interaction_pairs=pairs)
    circ = gbp.UCJCircuit.from_ffsim(op, (27, 27))
    recs = []
    for k, layer in enumerate(circ.layers):
        eta, theta = layer.eta_theta()
        tri = np.abs(theta[np.triu_indices(2 * norb, 1)])
        rec = {"layer": k + 1, "pairs_nonzero": int((tri > 1e-14).sum()), "sum_abs_theta": float(tri.sum()),
               "max_abs_theta": float(tri.max()), "n_pairs_gt_0.1": int((tri > 0.1).sum()),
               "l1_bound": float(np.prod(np.abs(np.cos(tri / 4)) + np.abs(np.sin(tri / 4))))}
        for eps in (1e-6, 1e-7):
            t0 = time.perf_counter()
            br = gbp.jastrow_branches(layer.jastrow, eps=eps)
            p = np.sort(np.abs(br.coeffs) ** 2)[::-1]
            cum = np.cumsum(p)
            rec[f"eps{eps:g}"] = {"n_branches": len(p), "kept_total": float(cum[-1]), "t_s": time.perf_counter() - t0,
                                  "missing_vs_M": {M: float(1 - cum[min(M, len(p)) - 1]) for M in MS if M <= len(p)}}
        recs.append(rec)
        print(name, json.dumps(rec), flush=True)
    out[name] = recs
json.dump(out, open(out_path, "w"), indent=1)
