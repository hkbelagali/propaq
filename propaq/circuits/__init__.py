"""
Circuit representations and gate parameterizations for propaq.
"""

from .abstract import AbstractCircuit as AbstractCircuit
from .abstract import AbstractRotation as AbstractRotation
from .abstract import AbstractSurrogateCircuit as AbstractSurrogateCircuit
from .adapters.gates import GateDecompositionWarning as GateDecompositionWarning
from .adapters.gates import GateRep as GateRep
from .adapters.gates import pauli_rotation_generator as pauli_rotation_generator
from .adapters.qiskit_symbolic import ParamSource as ParamSource
from .adapters.registry import register_cirq_gate as register_cirq_gate
from .adapters.registry import register_qiskit_gate as register_qiskit_gate
from .adapters.validation import GateValidationError as GateValidationError
from .circuit import Circuit as Circuit
from .circuit import Parameter as Parameter
from .circuit import Rotation as Rotation
from .majorana.circuit import MajoranaCircuit as MajoranaCircuit
from .majorana.rotations import MajoranaRotation as MajoranaRotation
from .majorana.rotations import (
    SurrogateMajoranaRotation as SurrogateMajoranaRotation,
)
from .majorana.surrogate_circuit import SurrogateMajoranaCircuit as SurrogateMajoranaCircuit
from .pauli.circuit import PauliCircuit as PauliCircuit
from .pauli.rotations import PauliRotation as PauliRotation
from .pauli.rotations import SurrogateRotation as SurrogateRotation
from .pauli.surrogate_circuit import SurrogatePauliCircuit as SurrogatePauliCircuit

__all__ = [
    "Circuit",
    "Rotation",
    "Parameter",
    "AbstractCircuit",
    "AbstractRotation",
    "AbstractSurrogateCircuit",
    "GateDecompositionWarning",
    "GateValidationError",
    "GateRep",
    "ParamSource",
    "pauli_rotation_generator",
    "register_qiskit_gate",
    "register_cirq_gate",
    "MajoranaRotation",
    "MajoranaCircuit",
    "SurrogateMajoranaRotation",
    "SurrogateMajoranaCircuit",
    "PauliRotation",
    "PauliCircuit",
    "SurrogateRotation",
    "SurrogatePauliCircuit",
]
