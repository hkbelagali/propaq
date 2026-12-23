"""
Configuration of one cached basis compilation.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BuildOptions:
    """
    Select the program variants compiled for one basis class.

    The record is immutable and hashable, so it serves as part of the module cache key.
    Use `dataclasses.replace` to derive a variant from an existing record. The checks in
    `__post_init__` run again for every derived record.

    Attributes:
        surrogate: Compile the symbolic action used by surrogate models.
        clifford_frame: Compile the tableau support of a Clifford frame.

    Raises:
        TypeError: If an option is not a `bool`.
    """

    surrogate: bool = False
    clifford_frame: bool = False

    def __post_init__(self) -> None:
        """
        Validate the option types.
        """
        values = (self.surrogate, self.clifford_frame)
        if not all(isinstance(value, bool) for value in values):
            raise TypeError("compiler options must be booleans")
