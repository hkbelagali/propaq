"""Shared nominal policy families without compiler or runtime imports."""

from abc import ABC


class NoiseModel(ABC):
    """Identify a supported noise model.

    Compiled definitions inherit this family. Built-in runtime classes join
    it through ABC registration. Distinct hook signatures remain separate
    structural interfaces.
    """


class Truncator(ABC):
    """Identify a supported truncation operation.

    Compiled predicates inherit this family. Built-in runtime operations join
    it through ABC registration. Engines validate each concrete operation
    before installation.
    """
