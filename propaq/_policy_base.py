"""
Shared nominal policy families without compiler or runtime imports.
"""

from abc import ABC


class NoiseModel(ABC):
    """
    Identify a supported noise model.

    Compiled definitions inherit from this class. Built-in runtime classes join it
    through ABC registration. The hook protocols in `propaq.noise.base` are separate
    structural interfaces.
    """


class Truncator(ABC):
    """
    Identify a supported truncation operation.

    Compiled predicates inherit from this class. Built-in runtime operations join it
    through ABC registration. An engine validates each operation before it installs
    the operation.
    """
