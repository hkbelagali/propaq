"""Convert public terms and circuits to compiled backend inputs."""

from math import isfinite
from types import SimpleNamespace

from propaq.basis import Expansion
from propaq.circuits.circuit import Parameter


def words(term):
    """Little-endian words of a public term."""
    return [(term.bits.value >> i) & ((1 << 64) - 1) for i in range(0, term.n_bits, 64)]


def storage_dtype(expansion, dtype=None):
    """Use the basis default storage, promoting complex observables."""
    if dtype is not None:
        return dtype
    if any(c.imag != 0 or not isfinite(c.real) for c in expansion.terms.values()):
        return "complex128"
    return expansion.basis.coefficient_dtype


def to_backend(expansion, module, *, dtype=None):
    """Convert a public expansion to the compiled module's storage."""
    values = {module.Term(words(t), t.n_units): c for t, c in expansion.items()}
    if not values:
        values[module.Term([0], expansion.n_units)] = 0j
    return module.TermSum(values, dtype=storage_dtype(expansion, dtype))


def from_backend(terms, basis, n_units):
    """Restore public terms from compiled storage."""
    return Expansion(
        {
            basis(sum(word << (64 * i) for i, word in enumerate(t.words)), n_units=n_units): c
            for t, c in terms.items()
        },
        basis=basis,
        n_units=n_units,
    )


def lower_circuit(circuit, basis, module, n_units, *, symbolic=False):
    """Convert public rotations to the compiled module's circuit protocol."""
    from propaq.compiler.dialects import function_args, function_name, functions

    action = next(fn for fn in functions(module.algebra) if function_name(fn) == "conjugate")
    accepts_phase = len(function_args(action)) == 4
    layers = []
    for layer in circuit.layers:
        values = []
        for r in layer:
            if type(r.generator) is not basis or r.generator.n_units != n_units:
                raise ValueError("circuit and observable must share a basis and system size")
            if complex(r.generator_phase) != 1 and not accepts_phase:
                raise ValueError(
                    "this basis does not accept generator_phase; define a fourth conjugate argument"
                )
            parameter = isinstance(r.angle, Parameter)
            if parameter and not symbolic:
                raise ValueError("bind symbolic angles before numerical propagation")
            angle = None if parameter else float(r.angle)
            if angle is not None and not isfinite(angle):
                raise ValueError("gate actions require finite numeric angles")
            values.append(
                SimpleNamespace(
                    generator=module.Term(words(r.generator), n_units),
                    angle=angle,
                    param_index=r.angle.index if parameter else None,
                    generator_phase=r.generator_phase,
                    qiskit_gate_idx=r.qiskit_gate_idx,
                )
            )
        layers.append(values)
    return SimpleNamespace(layers=layers, n_params=circuit.n_params)
