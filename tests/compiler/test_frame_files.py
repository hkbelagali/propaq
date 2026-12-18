"""Execution specializations keep the term-file identity of their algebra."""

import pytest

from propaq import Expansion, Majorana, Pauli
from propaq.propagators._backend import from_backend


@pytest.mark.parametrize("basis", [Pauli, Majorana])
def test_numeric_symbolic_and_tableau_files_share_basis_identity(basis, tmp_path):
    term = basis(2 if basis is Pauli else 3, n_units=2)
    original = 0.5 * term
    path = tmp_path / "basis.gz"
    original.save(path)
    for options in (
        {"surrogate": True},
        {"surrogate": True, "generic": True},
        {"clifford_frame": True},
    ):
        module = basis.compile(**options)
        restored = module.TermSum.from_file(str(path))
        assert from_backend(restored, basis, 2).terms == Expansion(original).terms
