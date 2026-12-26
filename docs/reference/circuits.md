# `propaq.circuits`

The instance-based API uses `propaq.Circuit`, `propaq.Rotation`, and
`propaq.Parameter`. See [custom bases](../guides/custom-basis.md#symbolic-circuits)
for numerical and symbolic circuits sharing one basis definition.

Generic and named circuit representations, Qiskit and Cirq converters, and
the registry for non-native gate decompositions.

See the [circuits and gates guide](../guides/circuits.md).

::: propaq.circuits
    options:
      members:
        - Circuit
        - Rotation
        - Parameter
        - PauliCircuit
        - MajoranaCircuit
        - SurrogatePauliCircuit
        - SurrogateMajoranaCircuit
        - PauliRotation
        - MajoranaRotation
        - SurrogateRotation
        - SurrogateMajoranaRotation
        - AbstractRotation
        - AbstractCircuit
        - AbstractSurrogateCircuit
        - register_qiskit_gate
        - register_cirq_gate
        - pauli_rotation_generator
        - GateRep
        - GateDecompositionWarning
        - GateValidationError
        - ParamSource
