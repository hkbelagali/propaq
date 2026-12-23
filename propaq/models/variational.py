"""
Evaluate a compiled surrogate model with Qiskit parameter values.
"""

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from qiskit.circuit import Parameter

from propaq.circuits.adapters.qiskit_symbolic import ParamSource

if TYPE_CHECKING:
    from . import MajoranaSurrogateModel, PauliSurrogateModel


class VariationalSurrogateModel:
    """
    A surrogate model that accepts Qiskit `Parameter` values.

    The class combines a compiled model with the parameter bindings of a surrogate
    circuit. The `from_qiskit` constructors of `SurrogatePauliCircuit` and
    `SurrogateMajoranaCircuit` record these bindings.

    Attributes:
        parameters: The distinct Qiskit parameters, in the order of positional values.
    """

    def __init__(
        self,
        model: "PauliSurrogateModel | MajoranaSurrogateModel",
        parameter_sources: list[ParamSource[Parameter]],
        qiskit_parameters: tuple[Parameter, ...],
    ) -> None:
        """
        Combine a compiled model with its Qiskit parameter bindings.

        Args:
            model: The compiled surrogate model.
            parameter_sources: The `parameter_sources` of the surrogate circuit.
            qiskit_parameters: The `qiskit_parameters` of the surrogate circuit.
        """
        self._model = model
        self._parameter_sources = parameter_sources
        self.parameters = qiskit_parameters

    @property
    def n_params(self) -> int:
        """
        The number of parameter slots in the compiled model.

        This number can be larger than the number of Qiskit parameters.
        """
        return len(self._parameter_sources)

    def _bind(self, values: "Mapping[Parameter, float] | Sequence[float]") -> list[float]:
        """
        Convert Qiskit parameter values to the parameter vector of the model.

        Raises:
            ValueError: If a sequence has the wrong length.
        """
        if isinstance(values, Mapping):
            binding = values
        else:
            if len(values) != len(self.parameters):
                raise ValueError(
                    f"values has {len(values)} elements but model has "
                    f"{len(self.parameters)} distinct parameters"
                )
            binding = dict(zip(self.parameters, values))

        return [
            source.scale * binding[source.parameter]
            if source.parameter is not None
            else source.scale
            for source in self._parameter_sources
        ]

    def evaluate(self, values: "Mapping[Parameter, float] | Sequence[float]") -> float:
        """
        Evaluate the expectation value for one set of parameter values.

        Args:
            values: A mapping from parameters to values, or a sequence in the order of
                `parameters`.

        Returns:
            The expectation value.

        Raises:
            ValueError: If a sequence has the wrong length.
            KeyError: If a mapping lacks a parameter.
        """
        return self._model.evaluate(self._bind(values))

    def evaluate_batch(
        self, values_batch: "Sequence[Mapping[Parameter, float] | Sequence[float]]"
    ) -> list[float]:
        """
        Evaluate the expectation value for many sets of parameter values in parallel.

        Args:
            values_batch: A sequence of value sets. Each set has a form that `evaluate`
                accepts.

        Returns:
            One expectation value for each set, in the same order.

        Raises:
            ValueError: If a sequence has the wrong length.
            KeyError: If a mapping lacks a parameter.
        """
        return self._model.evaluate_batch([self._bind(values) for values in values_batch])
