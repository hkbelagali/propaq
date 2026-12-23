"""
Compiled surrogate models.
"""

from propaq._rust_core import SurrogateModel as MajoranaSurrogateModel
from propaq._rust_core import SurrogateModel as PauliSurrogateModel

from .variational import VariationalSurrogateModel as VariationalSurrogateModel

__all__ = [
    "PauliSurrogateModel",
    "MajoranaSurrogateModel",
    "VariationalSurrogateModel",
]
