"""Kept Parseval (l2) weight of the top-M parity branches of one Jastrow layer.

For exp(iJ) = s D sum_v c_v Z^v, sum_v |c_v|^2 = 1 exactly (Parseval: the Walsh transform of a
unit-modulus diagonal function). So 1 - sum_{top M} |c_v|^2 is a well-defined truncation measure.
Compares N2 (10e,8o) CCSD LUCJ layers, where energy errors are known, with the 4Fe-4S UCJ layer.
"""
import importlib.util, json, pickle, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve()
_spec = importlib.util.spec_from_file_location("propaq_ucj_gbp", HERE.parents[2] / "propaq" / "ucj" / "gbp.py")
gbp = importlib.util.module_from_spec(_spec); sys.modules[_spec.name] = gbp; _spec.loader.exec_module(gbp)
import ffsim, pyscf  # noqa: E402
from pyscf import cc, scf  # noqa: E402
import pyscf.tools.fcidump  # noqa: E402

MS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144]


def weights(jso, eps):
    br = gbp.jastrow_branches(jso, eps=eps)
    p = np.sort(np.abs(br.coeffs) ** 2)[::-1]
    cum = np.cumsum(p)
    return {"eps": eps, "n_branches": len(p), "kept_total": float(cum[-1]),
            "missing_vs_M": {M: float(1 - cum[min(M, len(p)) - 1]) for M in MS if M <= len(p)}}


out = {}
for bond in (1.10, 2.00):
    mol = pyscf.gto.M(atom=f"N 0 0 0; N 0 0 {bond}", basis="cc-pvdz", verbose=0)
    mf = scf.RHF(mol).run()
    frozen = [0, 1] + list(range(10, mf.mo_coeff.shape[1]))
    c = cc.CCSD(mf, frozen=frozen).run()
    pairs = ([(p, p + 1) for p in range(7)], [(p, p) for p in range(8)])
    op = ffsim.UCJOpSpinBalanced.from_t_amplitudes(c.t2, t1=c.t1, n_reps=2, interaction_pairs=pairs)
    circ = gbp.UCJCircuit.from_ffsim(op, (5, 5))
    out[f"N2_{bond}"] = weights(circ.layers[0].jastrow, 0.0)
    print(f"N2 {bond}", json.dumps(out[f"N2_{bond}"]), flush=True)

D = sys.argv[1]
mf = pyscf.tools.fcidump.to_scf(f"{D}/fcidump_Fe4S4_MO.txt"); mf.max_cycle, mf.conv_tol = 100, 1e-9
mf = mf.newton(); mf.kernel()
c = cc.CCSD(mf); c.kernel()
op = ffsim.UCJOpSpinBalanced.from_t_amplitudes(c.t2, n_reps=2)
circ = gbp.UCJCircuit.from_ffsim(op, (27, 27))
for eps in (1e-4, 3e-5, 1e-5):
    t0 = time.perf_counter()
    w = weights(circ.layers[0].jastrow, eps)
    w["t_s"] = time.perf_counter() - t0
    out.setdefault("FeS", []).append(w)
    print("FeS", json.dumps(w), flush=True)
json.dump(out, open(sys.argv[2], "w"), indent=1)
