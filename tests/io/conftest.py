"""
Fixtures for the term file tests.
"""

import pytest

from propaq import Majorana, Pauli
from tests.basis_examples import Weyl


@pytest.fixture(scope="session")
def compiled():
    """
    Compile public basis definitions for native/custom file interoperability.
    """
    modules = {}
    for name, basis in (("pauli", Pauli), ("majorana", Majorana), ("z4", Weyl)):
        modules[name] = basis.compile()
        modules[name].ir = basis.ir()
    return modules
