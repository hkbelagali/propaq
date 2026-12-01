"""Typed algebra IR with structured control flow."""

import hashlib
import json
from dataclasses import asdict, dataclass
from enum import Enum


class Kind(str, Enum):
    """Value types in the algebra IR."""

    BITS = "bits"
    INT = "int"
    REAL = "real"
    COMPLEX = "complex"
    BOOL = "bool"
    TERM = "term"
    EXPANSION = "expansion"


@dataclass(frozen=True)
class Expr:
    """A typed, pure expression."""

    kind: Kind
    op: str
    args: tuple = ()
    value: object = None


@dataclass(frozen=True)
class Statement:
    """Assignment, return, branch, or bounded iteration."""

    op: str
    value: object
    body: tuple = ()
    otherwise: tuple = ()


@dataclass(frozen=True)
class Function:
    """A typed basis method with structured control flow."""

    name: str
    arguments: tuple
    result: Kind
    body: tuple


@dataclass(frozen=True)
class Algebra:
    """The complete compiled contract of an operator basis."""

    name: str
    bits_per_unit: int
    functions: tuple
    version: int = 3
    clifford_frame: bool = False

    def to_json(self):
        """Serialize the typed program deterministically."""
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))

    @property
    def digest(self):
        """Cache identity of the complete algebra."""
        return hashlib.sha256(self.to_json().encode()).hexdigest()
