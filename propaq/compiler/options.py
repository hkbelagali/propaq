"""Configuration of one cached basis compilation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BuildOptions:
    """Select the program variants compiled for one basis class.

    The record is immutable and hashable, so it serves as part of the module cache key.
    Use `dataclasses.replace` to derive a variant from an existing record. The checks in
    `__post_init__` run again for every derived record.

    Attributes:
        surrogate: Compile the symbolic action used by surrogate models.
        clifford_frame: Compile the tableau support of a Clifford frame.
        generic: Compile the generic symbolic action. This option requires `surrogate`.

    Raises:
        TypeError: If an option is not a `bool`.
        ValueError: If `generic` is set without `surrogate`, or together with
            `clifford_frame`.
    """

    surrogate: bool = False
    clifford_frame: bool = False
    generic: bool = False

    def __post_init__(self) -> None:
        """Validate the option types and the cross-field constraints."""
        values = (self.surrogate, self.clifford_frame, self.generic)
        if not all(isinstance(value, bool) for value in values):
            raise TypeError("compiler options must be booleans")
        if self.generic and not self.surrogate:
            raise ValueError("generic compilation requires surrogate=True")
        if self.generic and self.clifford_frame:
            raise ValueError("generic symbolic actions cannot use a Clifford frame")
