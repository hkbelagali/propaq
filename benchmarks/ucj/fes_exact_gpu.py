"""Exact single-layer UCJ energy on GPU with fermiprop's JAX path (energy_and_grad_jax)."""
import json, pickle, sys, time
import importlib.util
import jax, jax.numpy as jnp
_spec = importlib.util.spec_from_file_location("fp_jax", sys.argv[1] + "/fermiprop/jax_propagator.py")
_mod = importlib.util.module_from_spec(_spec); sys.modules["fp_jax"] = _mod; _spec.loader.exec_module(_mod)
energy_and_grad_jax = _mod.energy_and_grad_jax

D, out = sys.argv[2], sys.argv[3]
with open(f"{D}/ucj_op.pkl", "rb") as f:
    c = pickle.load(f)
op = c["ucj_op"]
norb, nelec = int(c["num_orb"]), tuple(int(x) for x in c["nelec"])
params = jnp.array(op.to_parameters(interaction_pairs=None))
fn = jax.jit(lambda p: energy_and_grad_jax(p, jnp.array(c["h1e"]), jnp.array(c["h2e"]), c["ecore"], nelec, norb,
                                           1, None, op.final_orbital_rotation is not None, None))
t0 = time.perf_counter(); e, g = fn(params); e = float(e); t_first = time.perf_counter() - t0
t0 = time.perf_counter(); e2, _ = fn(params); e2 = float(e2); t_second = time.perf_counter() - t0
rec = {"variant": "dense_ucj1p5", "e_exact": e, "e_repeat": e2, "t_first_s": t_first, "t_second_s": t_second,
       "devices": [str(d) for d in jax.devices()]}
print(json.dumps(rec)); json.dump(rec, open(out, "w"))
