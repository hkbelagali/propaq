"""
Resolve symbolic Cirq angles to surrogate parameter slots.

This module uses SymPy expressions. The module `qiskit_symbolic` has the same
functions for Qiskit parameter expressions.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from propaq.circuits.adapters.qiskit_symbolic import ParamSource as ParamSource

if TYPE_CHECKING:
    import sympy


def affine_components(expr: sympy.Expr | float) -> tuple[list[tuple[sympy.Symbol, float]], float]:
    """
    Decompose a gate angle into its affine components.

    Args:
        expr: A number, or a SymPy expression that is affine in each free symbol.

    Returns:
        A pair `(terms, offset)`. The first element holds one symbol and slope pair
        for each nonzero slope. The second element is the constant term.

    Raises:
        ValueError: If `expr` is not affine in one of its free symbols.
    """
    if isinstance(expr, int | float):
        return [], float(expr)

    import sympy

    terms: list[tuple[sympy.Symbol, float]] = []
    residual = expr
    for p in expr.free_symbols:
        grad = sympy.diff(expr, p)
        if isinstance(grad, sympy.Expr) and grad.free_symbols:
            raise ValueError(
                f"Gate angle is not affine in symbol '{p.name}'. propaq's surrogate "
                "propagator only supports rotation angles that are affine (real-linear) "
                "combinations of symbols."
            )
        slope = float(grad)
        if slope != 0.0:
            terms.append((p, slope))
        residual = residual.subs(p, 0)
    offset = float(residual)
    return terms, offset


class ParamIndexPool:
    """
    Allocate and reuse surrogate `param_index` values.

    A symbol and scale pair identifies each index. One pool serves one `from_cirq`
    conversion, so equal angle expressions share one index.
    """

    def __init__(self) -> None:
        """
        Start an empty angle-slot table.
        """
        self._index_of: dict[tuple[sympy.Symbol | None, float], int] = {}
        self.sources: list[ParamSource[sympy.Symbol]] = []

    def index_for(self, symbol: sympy.Symbol | None, scale: float) -> int:
        """
        Return the slot of an affine angle component, with a new slot if necessary.

        Args:
            symbol: The SymPy symbol, or None for a constant.
            scale: The factor of the symbol, or the constant.
        """
        key = (symbol, scale)
        idx = self._index_of.get(key)
        if idx is None:
            idx = len(self.sources)
            self._index_of[key] = idx
            self.sources.append(ParamSource(symbol, scale))
        return idx

    @property
    def parameters(self) -> tuple[sympy.Symbol, ...]:
        """
        The distinct SymPy symbols, in first-allocated order.
        """
        seen: dict[sympy.Symbol, None] = {}
        for src in self.sources:
            if src.parameter is not None and src.parameter not in seen:
                seen[src.parameter] = None
        return tuple(seen)


def expand_affine_rotation(
    generator: Any,
    raw_angle: sympy.Expr | float,
    pool: ParamIndexPool,
    rotation_cls: type,
    qiskit_gate_idx: int | None,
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
        (pool.index_for(symbol, slope), None) for symbol, slope in terms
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
