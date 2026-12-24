"""
Framework adapters produce public circuits without legacy circuit wrappers.
"""

import pytest

from propaq import Circuit, Dirac, Pauli, Rotation


class Adapted(Dirac):
    @classmethod
    def lower_qiskit_gate(cls, instruction, indices, *, n_units):
        if instruction.name != "p":
            raise ValueError("this adapter accepts phase gates")
        return [
            [
                Rotation(
                    cls(3 << (2 * indices[0]), n_units=n_units),
                    2 * instruction.params[0],
                    generator_phase=-1,
                )
            ]
        ]


def test_custom_gate_adapter_preserves_symbolic_bindings():
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter

    theta = Parameter("theta")
    source = QuantumCircuit(2)
    source.p(2 * theta + 0.1, 1)
    symbolic = Circuit.from_qiskit(source, basis=Adapted, symbolic=True)
    numerical = Circuit.from_qiskit(source.assign_parameters({theta: 0.3}), basis=Adapted)
    bound = symbolic.bind({theta: 0.3}).layers[0]
    assert all(rotation.generator == Adapted(12, n_units=2) for rotation in bound)
    assert all(rotation.generator_phase == -1 for rotation in bound)
    assert sum(rotation.angle for rotation in bound) == pytest.approx(1.4)
    assert numerical.layers == [[Rotation(Adapted(12, n_units=2), 1.4, 0, -1)]]


def test_public_lowering_does_not_construct_legacy_circuits(monkeypatch):
    from qiskit import QuantumCircuit

    from propaq.circuits import PauliCircuit, SurrogatePauliCircuit

    def forbidden(*args, **kwargs):
        raise AssertionError("legacy circuit constructor called")

    monkeypatch.setattr(PauliCircuit, "from_qiskit", forbidden)
    monkeypatch.setattr(SurrogatePauliCircuit, "from_qiskit", forbidden)
    source = QuantumCircuit(1)
    source.rx(0.2, 0)
    expected = [[Rotation(Pauli(1, n_units=1), 0.2, 0)]]
    assert Circuit.from_qiskit(source, basis=Pauli).layers == expected
    assert Circuit.from_qiskit(source, basis=Pauli, symbolic=True).layers == expected


def test_unknown_basis_requires_explicit_adapter():
    from qiskit import QuantumCircuit

    source = QuantumCircuit(1)
    source.rx(0.2, 0)
    with pytest.raises(NotImplementedError, match="lower_qiskit_gate"):
        Circuit.from_qiskit(source, basis=Dirac)
