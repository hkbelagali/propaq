"""
Reject inconsistent compiler descriptors before executing a policy.
"""

from __future__ import annotations

import pytest

from propaq import Pauli, _rust_core
from propaq.compiler.policy import _prepare
from tests.noise.test_compiled_models import ExponentialNoise, ScoreCutoff


@pytest.mark.parametrize("field", ["scalar_address", "batch_address", "dependency_bits", "n_units"])
def test_descriptor_must_match_the_retained_code(field: str) -> None:
    code, params, scope = _prepare(ExponentialNoise(), Pauli, 2)
    descriptor = dict(
        version=1,
        scalar_address=code.scalar,
        batch_address=code.batch,
        dependency_bits=code.dependencies,
        n_units=code.n_units,
        word_count=code.word_count,
        basis_kind=int(code.basis_kind),
        real_params=params.reals,
        int_params=params.words,
        counter_initials=params.counters,
        real_param_count=code.param_counts[0],
        int_param_count=code.param_counts[1],
        counter_count=code.param_counts[2],
        evaluation_scope=scope,
        owner=code,
    )
    descriptor[field] += 1
    with pytest.raises(ValueError, match="owner|descriptor|metadata|coefficient"):
        _rust_core.CompiledNoisePolicy._from_compiler(**descriptor)


def test_noise_descriptor_rejects_a_truncation_entry_signature() -> None:
    code, params, scope = _prepare(ScoreCutoff(), Pauli, 2)
    with pytest.raises(ValueError, match="owner|signature|coefficient|role|kind"):
        _rust_core.CompiledNoisePolicy._from_compiler(
            1,
            code.scalar,
            code.batch,
            code.dependencies,
            code.n_units,
            code.word_count,
            int(code.basis_kind),
            params.reals,
            params.words,
            params.counters,
            *code.param_counts,
            scope,
            code,
        )
