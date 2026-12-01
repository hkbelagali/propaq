"""Framework gates lower directly to public basis rotations."""

from types import SimpleNamespace

from propaq.bases import Majorana, Pauli
from propaq.circuits.circuit import Circuit, Parameter, Rotation


def _builtin_terms(basis, framework, instruction, indices, n_units):
    from propaq.circuits.adapters.gates import MAJORANA, PAULI, gate_terms

    if issubclass(basis, Pauli):
        rep, width = PAULI, n_units

        def convert(generator):
            return sum(
                (((int(generator.x) >> i) & 1) << (2 * i))
                | (((int(generator.z) >> i) & 1) << (2 * i + 1))
                for i in range(n_units)
            )
    elif issubclass(basis, Majorana):
        rep, width = MAJORANA, 2 * n_units

        def convert(generator):
            return int(generator.modes)
    else:
        raise NotImplementedError(f"this basis needs a lower_{framework}_gate adapter")
    if framework == "cirq":
        from propaq.circuits.adapters.cirq import cirq_gate_terms

        gate_terms = cirq_gate_terms
    return [
        [(basis(convert(generator), n_units=n_units), angle) for generator, angle in group]
        for group in gate_terms(instruction, indices, width, rep)
    ]


def lower_framework(source, basis, framework, *, symbolic=False):
    """Use a basis gate adapter, sharing decomposition and affine binding helpers."""
    if framework == "qiskit":
        from qiskit.converters import circuit_to_dag

        from propaq.circuits.adapters.qiskit_symbolic import ParamIndexPool, expand_affine_rotation

        n_units = source.num_qubits
        layers = [
            [
                (node.op, [source.find_bit(q).index for q in node.qargs])
                for node in layer["graph"].topological_op_nodes()
                if node.op.name not in {"measure", "barrier"}
            ]
            for layer in circuit_to_dag(source).layers()
        ]
    else:
        from propaq.circuits.adapters.cirq_symbolic import ParamIndexPool, expand_affine_rotation

        qubits = sorted(source.all_qubits())
        n_units = len(qubits)
        indices = {q: i for i, q in enumerate(qubits)}
        layers = [
            [(op, [indices[q] for q in op.qubits]) for op in moment.operations] for moment in source
        ]
    adapter = getattr(basis, f"lower_{framework}_gate", None)
    pool = ParamIndexPool()
    output = []
    gate_index = 0
    for layer in layers:
        rotations = []
        for instruction, indices in layer:
            groups = (
                adapter(instruction, indices, n_units=n_units)
                if adapter is not None
                else _builtin_terms(basis, framework, instruction, indices, n_units)
            )
            for group in groups:
                for item in group:
                    if isinstance(item, Rotation):
                        generator, angle, phase = item.generator, item.angle, item.generator_phase
                    else:
                        generator, angle = item
                        phase = 1
                    if symbolic:
                        values = expand_affine_rotation(
                            generator, angle, pool, SimpleNamespace, gate_index
                        )
                        rotations.extend(
                            Rotation(
                                value.generator,
                                Parameter(value.param_index)
                                if value.param_index is not None
                                else value.angle,
                                gate_index,
                                phase,
                            )
                            for value in values
                        )
                    else:
                        rotations.append(Rotation(generator, float(angle), gate_index, phase))
            gate_index += 1
        if rotations:
            output.append(rotations)
    result = Circuit(output)
    if symbolic:
        result.parameter_sources = tuple(pool.sources)
        result.qiskit_parameters = pool.parameters
    return result
