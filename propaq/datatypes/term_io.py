"""
Generic term sum I/O operations
"""

from __future__ import annotations

import gzip
import struct
from typing import TYPE_CHECKING, TypeVar

from propaq.datatypes.abstract import AbstractTerm

if TYPE_CHECKING:
    from collections.abc import Iterable

TermT = TypeVar("TermT", bound=AbstractTerm)

_HEADER = struct.Struct("<QQQ")
_COEFF = struct.Struct("<d")
_MAGIC = b"PQTERMS\0"
_V2_HEAD = struct.Struct("<II16sIQIIQ")  # version, kind, hash, bits, n_units, wpk, ctype, n_terms


def _read_exact(stream: gzip.GzipFile, size: int) -> bytes:
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("term file is truncated or corrupt")
    return data


def save_terms(items: Iterable[tuple[TermT, complex]], path: str) -> None:
    """Write a ``(term, coefficient)`` sequence to a gzip-compressed binary file.

    Arguments:
        items: The terms and their coefficients.
        path: Destination path.

    Raises:
        ValueError: If a coefficient has a non-negligible imaginary part (the
            on-disk format, shared with `PauliTermSum`/`MajoranaTermSum`, is
            real-valued), or if the terms do not all serialize to the same
            number of bytes or do not have the same system size.

    """
    materialized = list(items)
    key_stride = len(materialized[0][0].to_bytes()) if materialized else 0
    system_size = materialized[0][0].n_units if materialized else 0

    with gzip.open(path, "wb") as f:
        f.write(_HEADER.pack(len(materialized), key_stride, system_size))
        for term, coeff in materialized:
            if term.n_units != system_size:
                raise ValueError("all saved terms must have the same system size")
            key = term.to_bytes()
            if len(key) != key_stride:
                raise ValueError(
                    f"term {term!r} serializes to {len(key)} bytes, expected {key_stride}."
                )
            value = complex(coeff)
            if abs(value.imag) > 1e-12:
                raise ValueError(
                    f"cannot save a complex coefficient ({coeff!r}) to the "
                    "real-valued term file format"
                )
            f.write(key)
            f.write(_COEFF.pack(value.real))


def load_terms(term_type: type[TermT], path: str) -> dict[TermT, complex]:
    """Read a term map written by `save_terms`, `PauliTermSum.save`, or `MajoranaTermSum.save`.

    Arguments:
        term_type: The `AbstractTerm` subclass to rebuild keys as, via its
            `AbstractTerm.from_bytes`.
        path: Source path.

    Returns:
        The terms and their (real-valued) coefficients.

    Raises:
        ValueError: If the header is inconsistent or a record is truncated.
    """
    terms: dict[TermT, complex] = {}
    with gzip.open(path, "rb") as f:
        first = _read_exact(f, 8)
        if first == _MAGIC:
            return _load_v2(term_type, f)
        n_terms, key_stride, system_size = _HEADER.unpack(first + _read_exact(f, _HEADER.size - 8))
        for _ in range(n_terms):
            key = _read_exact(f, key_stride)
            (coeff,) = _COEFF.unpack(_read_exact(f, _COEFF.size))
            terms[term_type.from_bytes(key, system_size)] = complex(coeff)
    return terms


def _load_v2(term_type: type[TermT], f: gzip.GzipFile) -> dict[TermT, complex]:
    """Read the rest of a v2 file (the magic is read). Keys are canonical words.

    The term type must have a classmethod ``from_words(words, n_units)``.
    """
    version, kind, _hash, bits, n_units, wpk, ctype, n_terms = _V2_HEAD.unpack(
        _read_exact(f, _V2_HEAD.size)
    )
    if version != 2:
        raise ValueError(f"term file has format version {version}, this propaq reads 2 and legacy")
    if ctype not in (0, 1):
        raise ValueError(f"term file has an unknown coefficient type {ctype}")
    if bits == 0 or wpk != max(1, (bits * n_units + 63) // 64):
        raise ValueError("term file header has inconsistent key dimensions")
    from_words = getattr(term_type, "from_words", None)
    if from_words is None:
        raise ValueError(
            f"{term_type.__name__} has no from_words classmethod. "
            "It cannot read a v2 term file (basis kind "
            f"{kind}, {bits} bits per unit)."
        )
    word = struct.Struct(f"<{wpk}Q")
    coeff = struct.Struct("<dd" if ctype == 1 else "<d")
    terms: dict[TermT, complex] = {}
    for _ in range(n_terms):
        words = list(word.unpack(_read_exact(f, word.size)))
        vals = coeff.unpack(_read_exact(f, coeff.size))
        terms[from_words(words, n_units)] = complex(*vals)
    return terms
