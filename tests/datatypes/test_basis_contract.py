import pytest

from propaq import Basis, Expansion, Majorana, Pauli


def test_basis_requires_compilable_operations():
    class IncompleteBasis(Basis):
        pass

    with pytest.raises(TypeError, match="abstract"):
        IncompleteBasis(0, n_units=1)


def test_expansion_infers_size_when_the_basis_is_explicit():
    term = Pauli(2, n_units=1)
    expansion = Expansion({term: 1.0}, basis=Pauli)
    assert expansion.basis is Pauli
    assert expansion.n_units == 1
    assert expansion.terms == {term: 1.0}


@pytest.mark.parametrize("copy_source", [False, True])
def test_expansion_rejects_an_explicit_size_conflict(copy_source):
    term = Pauli(2, n_units=1)
    source = Expansion(term) if copy_source else {term: 1.0}
    with pytest.raises(ValueError, match="system size"):
        Expansion(source, n_units=2)


def test_expansion_copy_rejects_an_explicit_basis_conflict():
    with pytest.raises(ValueError, match="basis"):
        Expansion(Expansion(Pauli(2, n_units=1)), basis=Majorana)


def test_empty_expansion_combines_partial_space_metadata():
    term = Pauli(2, n_units=1)
    empty = Expansion(basis=Pauli)
    result = empty + term
    assert result.basis is Pauli
    assert result.n_units == 1
    assert result.terms == {term: 1.0}
    product = empty.product(term)
    assert product.basis is Pauli and product.n_units == 1
    assert not product.terms


@pytest.mark.parametrize("n_units", [0, -1, True, 1.5])
def test_empty_expansion_rejects_invalid_system_sizes(n_units):
    with pytest.raises(ValueError, match="positive integer"):
        Expansion(basis=Pauli, n_units=n_units)
