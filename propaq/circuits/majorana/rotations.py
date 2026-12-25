"""
Rotation gates in the Majorana representation.
"""

from propaq.circuits._utils import _validate_parameter_index
from propaq.circuits.abstract import AbstractRotation
from propaq.datatypes import MajoranaMonomial


class MajoranaRotation(AbstractRotation[MajoranaMonomial]):
    r"""
    A gate parameterized by a Majorana monomial and a rotation angle.

    ```math
    G = e^{-i \theta M / 2}
    ```

    Here \(M\) is the Majorana monomial and \(\theta\) is the angle in radians.
    """

    generator: MajoranaMonomial
    """
    The Majorana monomial \\(M\\) that generates the rotation.
    """


class SurrogateMajoranaRotation:
    """
    A Majorana rotation with a symbolic parameter index or a fixed angle.

    Exactly one of `param_index` and `angle` has a value. For a symbolic index, the
    surrogate records the trigonometric factors of each term. The user supplies the
    angle at evaluation time. For a fixed angle, the build multiplies the sine and
    cosine into the coefficient of each term.
    """

    generator: MajoranaMonomial
    """
    The Majorana monomial that generates the rotation.
    """
    param_index: int | None
    """
    The position in the parameter vector, or None for a fixed angle.
    """
    angle: float | None
    """
    The fixed rotation angle in radians, or None for a symbolic index.
    """
    is_intermediate: bool
    """
    Whether truncation must not run after this rotation.
    """
    qiskit_gate_idx: int | None
    """
    The index of the originating Qiskit gate, or None for other circuits.
    """

    def __init__(
        self,
        generator: MajoranaMonomial,
        param_index: int | None = None,
        angle: float | None = None,
        is_intermediate: bool = False,
        qiskit_gate_idx: int | None = None,
    ) -> None:
        """
        Construct a rotation from a generator and an index or an angle.

        Args:
            generator: The Majorana monomial that generates the rotation.
            param_index: The position in the parameter vector.
            angle: The fixed rotation angle in radians.
            is_intermediate: Whether truncation must not run after this rotation.
            qiskit_gate_idx: The index of the originating Qiskit gate, or None.

        Raises:
            ValueError: If both or neither of `param_index` and `angle` are given, or
                if the index is invalid.
        """
        if (param_index is None) == (angle is None):
            raise ValueError(
                "SurrogateMajoranaRotation requires exactly one of `param_index` "
                "(symbolic) or `angle` (numeric, baked in at build time), got "
                f"param_index={param_index!r}, angle={angle!r}"
            )
        if param_index is not None:
            _validate_parameter_index(param_index)
        self.generator = generator
        self.param_index = param_index
        self.angle = angle
        self.is_intermediate = is_intermediate
        self.qiskit_gate_idx = qiskit_gate_idx
