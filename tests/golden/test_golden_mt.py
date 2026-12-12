"""Check thread-count invariance on the reference workloads."""

import math
import os

import pytest

from .generate_golden import cases, run_case

HEAVY = {"pauli_ising4x4_s5_noise_w8"}
CASES = {name: rest for name, *rest in cases()}


@pytest.mark.parametrize("name", sorted(CASES))
def test_four_threads_match_one_thread(name):
    if name in HEAVY and os.environ.get("PROPAQ_GOLDEN_FULL") != "1":
        pytest.skip("heavy case. Set PROPAQ_GOLDEN_FULL=1 to run it.")
    kind, qc, observable, noise, truncation = CASES[name]
    single = run_case(kind, qc, observable, noise, truncation, n_threads=1)
    parallel = run_case(kind, qc, observable, noise, truncation, n_threads=4)

    assert parallel["n_terms"] == single["n_terms"]
    assert parallel["terms_below_cutoff"] == single["terms_below_cutoff"]
    assert math.isfinite(single["expectation_value"])
    assert parallel["expectation_value"] == pytest.approx(
        single["expectation_value"], rel=1e-10, abs=1e-12
    )
