"""Fixed-spin Trotter state reference without a many-body dense matrix."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from numpy.typing import NDArray

from benchmarks.dirac_paper.model import edges


@dataclass
class SectorTrotter:
    """Own a fixed two-particle-per-spin state and exact elementary gate updates."""

    state: NDArray[np.complex128]
    doublons: NDArray[np.float64]
    pairs: list[tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]]
    interaction_phase: NDArray[np.complex128]
    cosine: float
    sine: complex

    @classmethod
    def from_lattice(cls, rows: int, columns: int, interaction: float, dt: float) -> SectorTrotter:
        """Use two adjacent doublons and the same sorted palindromic gate order."""
        sites = rows * columns
        occupations = [sum(1 << site for site in pair) for pair in combinations(range(sites), 2)]
        indices = {key: index for index, key in enumerate(occupations)}
        dimension = len(occupations)
        state = np.zeros((dimension, dimension), dtype=complex)
        initial = indices[3]
        state[initial, initial] = 1
        doublons = np.array(
            [[(up & down).bit_count() for down in occupations] for up in occupations], dtype=float
        )
        pairs = []
        for left, right in edges(rows, columns):
            a, b, signs = [], [], []
            between = ((1 << right) - 1) ^ ((1 << (left + 1)) - 1)
            for index, key in enumerate(occupations):
                if key & (1 << left) and not key & (1 << right):
                    a.append(index)
                    b.append(indices[key ^ (1 << left) ^ (1 << right)])
                    signs.append((-1.0) ** ((key & between).bit_count()))
            pairs.append(
                (np.array(a, dtype=np.int64), np.array(b, dtype=np.int64), np.array(signs))
            )
        return cls(
            state,
            doublons,
            pairs,
            np.exp(-1j * interaction * dt * doublons),
            float(np.cos(dt / 2)),
            1j * float(np.sin(dt / 2)),
        )

    def _hopping(
        self, pair: tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]], spin: int
    ) -> None:
        left, right, sign = pair
        if spin == 0:
            a, b = self.state[left], self.state[right]
            self.state[left] = self.cosine * a + self.sine * sign[:, None] * b
            self.state[right] = self.cosine * b + self.sine * sign[:, None] * a
        else:
            a, b = self.state[:, left], self.state[:, right]
            self.state[:, left] = self.cosine * a + self.sine * sign * b
            self.state[:, right] = self.cosine * b + self.sine * sign * a

    def advance(self) -> float:
        """Advance one Trotter step and return the total doublon expectation."""
        for pair in self.pairs:
            self._hopping(pair, 0)
            self._hopping(pair, 1)
        self.state *= self.interaction_phase
        for pair in reversed(self.pairs):
            self._hopping(pair, 1)
            self._hopping(pair, 0)
        probabilities = np.abs(self.state) ** 2
        if abs(float(probabilities.sum()) - 1) > 1e-8:
            raise AssertionError("fixed-sector reference lost normalization")
        return float(np.sum(probabilities * self.doublons))
