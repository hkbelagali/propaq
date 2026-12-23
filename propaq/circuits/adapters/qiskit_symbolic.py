"""
Resolve symbolic Qiskit angles to surrogate parameter slots.
"""

from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from qiskit.circuit import Parameter
from qiskit.circuit.parameterexpression import ParameterExpression

ParameterT = TypeVar("ParameterT")


@dataclass(frozen=True)
class ParamSource(Generic[ParameterT]):
    """
    The rule that gives the value of one surrogate parameter slot.

    With a parameter, the value is `scale` times the value of the parameter. Without
    a parameter, the value is the constant `scale`.
    """

    parameter: ParameterT | None
    """
    The framework parameter of this slot, or None for a fixed constant.
    """
    scale: float
    """
    The factor of the parameter value, or the constant.
    """


def affine_components(
    expr: "ParameterExpression | float",
) -> tuple[list[tuple[Parameter, float]], float]:
    """
    Decompose a gate angle into its affine components.

    Args:
        expr: A number, or a Qiskit `ParameterExpression` that is affine in each free parameter.

    Returns:
        A pair `(terms, offset)`. The first element holds one parameter and slope pair
        for each nonzero slope. The second element is the constant term.

    Raises:
        ValueError: If `expr` is not affine in one of its free parameters.
    """
    if isinstance(expr, int | float):
        return [], float(expr)

    terms: list[tuple[Parameter, float]] = []
    residual = expr
    for p in expr.parameters:
        grad = expr.gradient(p)
        if isinstance(grad, ParameterExpression) and grad.parameters:
            raise ValueError(
                f"Gate angle is not affine in parameter '{p.name}'. propaq's surrogate "
                "propagator only supports rotation angles that are affine (real-linear) "
                "combinations of Parameters."
            )
        slope = float(grad)
        if slope != 0.0:
            terms.append((p, slope))
        residual = residual.assign(p, 0)
    offset = float(residual)
    return terms, offset


class ParamIndexPool:
    """
    Allocate and reuse surrogate `param_index` values.

    A parameter and scale pair identifies each index. One pool serves one `from_qiskit`
    conversion, so equal angle expressions share one index.
    """

    def __init__(self) -> None:
        """
        Start an empty angle-slot table.
        """
        self._index_of: dict[tuple[Parameter | None, float], int] = {}
        self.sources: list[ParamSource[Parameter]] = []

    def index_for(self, parameter: "Parameter | None", scale: float) -> int:
        """
        Return the slot of an affine angle component, with a new slot if necessary.

        Args:
            parameter: The Qiskit parameter, or None for a constant.
            scale: The factor of the parameter, or the constant.
        """
        key = (parameter, scale)
        idx = self._index_of.get(key)
        if idx is None:
            idx = len(self.sources)
            self._index_of[key] = idx
            self.sources.append(ParamSource(parameter, scale))
        return idx

    @property
    def parameters(self) -> tuple[Parameter, ...]:
        """
        The distinct Qiskit parameters, in first-allocated order.
        """
        seen: dict[Parameter, None] = {}
        for src in self.sources:
            if src.parameter is not None and src.parameter not in seen:
                seen[src.parameter] = None
        return tuple(seen)


def expand_affine_rotation(
    generator: Any,
    raw_angle: "ParameterExpression | float",
    pool: ParamIndexPool,
    rotation_cls: type,
    qiskit_gate_idx: "int | None",
) -> list[Any]:
    """
    Expand one gate term into rotations about the same generator.

    Each affine component of the angle becomes one rotation. All rotations except the
    last one are intermediate.

    Args:
        generator: The generator of the rotation.
        raw_angle: The numeric or affine angle.
        pool: The pool that allocates the parameter indices.
        rotation_cls: The surrogate rotation class to construct.
        qiskit_gate_idx: The index of the originating gate, or None.

    Returns:
        The rotations, or an empty list if the angle is exactly zero.
    """
    terms, offset = affine_components(raw_angle)
    if not terms and offset == 0.0:
        return []

    specs: list[tuple[int | None, float | None]] = [
        (pool.index_for(parameter, slope), None) for parameter, slope in terms
    ]
    if offset != 0.0 or not specs:
        specs.append((None, offset))

    return [
        rotation_cls(
            generator=generator,
            param_index=param_index,
            angle=angle,
            is_intermediate=i < len(specs) - 1,
            qiskit_gate_idx=qiskit_gate_idx,
        )
        for i, (param_index, angle) in enumerate(specs)
    ]
