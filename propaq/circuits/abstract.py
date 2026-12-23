"""
Reusable base classes for a custom basis's gate and circuit representation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Generic, Protocol, TypeVar, cast

from ._utils import compound_gate_reversed as _compound_gate_reversed

if TYPE_CHECKING:
    from .adapters.qiskit_symbolic import ParamSource

GeneratorT = TypeVar("GeneratorT")
RotationT = TypeVar("RotationT", bound="AbstractRotation")


class AbstractRotation(Generic[GeneratorT]):
    r"""
    A gate parameterized by a basis element and a rotation angle.

    ```math
    G = e^{-i \theta g / 2}
    ```

    Here \(g\) is the generator and \(\theta\) is the angle in radians.
    """

    generator: GeneratorT
    """
    The generator \\(g\\) that parameterizes the rotation.
    """

    angle: float
    r"""
    The rotation angle \(\theta\) in radians.
    """

    is_intermediate: bool
    """
    Whether truncation must not run after this rotation.

    For example, a gate that conserves particle number can split into two rotations.
    Truncation after the first rotation can break the symmetry.
    """

    qiskit_gate_idx: int | None
    """
    The index of the originating Qiskit gate, or None for other circuits.
    """

    def __init__(
        self,
        generator: GeneratorT,
        angle: float,
        is_intermediate: bool = False,
        qiskit_gate_idx: int | None = None,
    ) -> None:
        """
        Construct a rotation from a generator and an angle.

        Args:
            generator: The basis element that generates the rotation.
            angle: The rotation angle in radians.
            is_intermediate: Whether truncation must not run after this rotation.
            qiskit_gate_idx: The index of the originating Qiskit gate, or None.
        """
        self.generator = generator
        self.angle = angle
        self.is_intermediate = is_intermediate
        self.qiskit_gate_idx = qiskit_gate_idx

    def __repr__(self) -> str:
        """
        Return a short representation with the generator and angle.
        """
        return f"{type(self).__name__}({self.generator!r}, {self.angle!r})"


class AbstractCircuit(Generic[RotationT]):
    """
    A circuit as a list of layers of rotations.

    The rotations of one layer can run in parallel.
    """

    def __init__(self, rotations_or_layers: list[RotationT] | list[list[RotationT]]) -> None:
        """
        Construct a circuit from rotations or from layers of rotations.

        Args:
            rotations_or_layers: A flat list of rotations, or a list of layers. Each
                rotation of a flat list becomes its own layer.
        """
        if rotations_or_layers and isinstance(rotations_or_layers[0], list):
            self._layers: list[list[RotationT]] = cast("list[list[RotationT]]", rotations_or_layers)
        else:
            self._layers = [[r] for r in cast("list[RotationT]", rotations_or_layers)]

    @property
    def layers(self) -> list[list[RotationT]]:
        """
        The layers of the circuit. The gates of one layer can run in parallel.
        """
        return self._layers

    @property
    def rotations(self) -> list[RotationT]:
        """
        The flat list of all rotations, in application order.
        """
        return [r for layer in self._layers for r in layer]

    def append(self, rotation: RotationT, *, new_layer: bool = True) -> None:
        """
        Append a rotation to the circuit.

        Args:
            rotation: The rotation to append.
            new_layer: Whether the rotation starts its own layer. If False, the
                rotation joins the last layer.
        """
        if new_layer or not self._layers:
            self._layers.append([rotation])
        else:
            self._layers[-1].append(rotation)

    def inverse(self) -> AbstractCircuit[RotationT]:
        """
        Return a new circuit with reversed layers and negated angles.
        """
        return type(self)([_compound_gate_reversed(layer) for layer in reversed(self._layers)])


class _SurrogateRotationLike(Protocol):
    """
    Structural match for a rotation that carries a symbolic parameter index.
    """

    @property
    def param_index(self) -> int | None:
        """
        The index of the symbolic angle, or None for a fixed angle.
        """
        ...


SurrogateRotationT = TypeVar("SurrogateRotationT", bound=_SurrogateRotationLike)


class AbstractSurrogateCircuit(Generic[SurrogateRotationT]):
    """
    A circuit of surrogate rotations whose gates carry symbolic parameter indices.

    The class holds the layer structure and the parameter records that every
    surrogate circuit shares. A subclass adds the named constructors for its basis.
    These differ by basis, so no abstract method can state them.
    """

    parameter_sources: list[ParamSource]
    """
    One `ParamSource` for each parameter index.

    The `from_qiskit` and `from_cirq` constructors fill this list. Other constructors
    leave it empty.
    """
    qiskit_parameters: tuple[Any, ...]
    """
    The distinct framework parameters in first-seen order.

    The `from_qiskit` and `from_cirq` constructors fill this tuple.
    """

    def __init__(self, layers: list[list[SurrogateRotationT]]) -> None:
        """
        Construct a circuit from layers of surrogate rotations.

        Args:
            layers: The layers, in application order.
        """
        self._layers = layers
        self.parameter_sources = []
        self.qiskit_parameters = ()

    @property
    def layers(self) -> list[list[SurrogateRotationT]]:
        """
        The layers of surrogate rotations.
        """
        return self._layers

    @property
    def rotations(self) -> list[SurrogateRotationT]:
        """
        The flat list of all surrogate rotations, in circuit order.
        """
        return [r for layer in self._layers for r in layer]

    @property
    def n_params(self) -> int:
        """
        The number of parameter slots, which is the largest index plus one.
        """
        indices = [r.param_index for r in self.rotations if r.param_index is not None]
        return max(indices) + 1 if indices else 0
