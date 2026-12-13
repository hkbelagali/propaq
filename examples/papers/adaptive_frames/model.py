"""LLVM-backed frame-adaptive Pauli propagation with dense reference checks.

This reference example implements the local update of Algorithm 1 in
https://arxiv.org/abs/2611.11647. Pauli multiplication and gate actions use
propaq. Numeric buffer methods lower through xDSL to LLVM. Rust owns sparse
terms and top-K selection. Python prepares gates and explicit dense readout.
ReferenceFrameExpansion retains the NumPy algorithm for independent comparisons.

Run main for product-operator and dense evolution checks. Run replicate for
the paper's bond-gate circuit. RESULTS.md records measured endpoint comparisons.
This is an example-local serial driver rather than a production propagator.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from math import cos, isfinite, sin, sqrt

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm

from propaq import Circuit, Expansion, Pauli, Propagator, Rotation

from .kernels import compile_kernels
from .native_loader import AdaptiveFrameState

RealArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]
_ROUNDOFF = 1e-15


@cache
def pauli_transfer(generator: int, angle: float) -> RealArray:
    """Build a two-qubit transfer matrix with existing compiled Pauli actions.

    Rows are output labels and columns are input labels. The first site is
    the low two bits. Propaq uses I, X, Z, Y rather than the paper's I, X, Y, Z.
    Both the frames and their partial traces use this same ordering below.
    """
    propagator = Propagator(basis=Pauli, n_threads=1, pin_threads=False)
    circuit = Circuit([Rotation(Pauli(generator, n_units=2), angle)])
    transfer = np.zeros((16, 16), dtype=float)
    for column in range(16):
        output = propagator.propagate(Pauli(column, n_units=2), circuit)
        for term, coefficient in output.items():
            if abs(coefficient.imag) > 1e-12:
                raise ValueError("a Hermitian Pauli transfer matrix must be real")
            transfer[term.bits.value, column] = coefficient.real
    np.testing.assert_allclose(transfer.T @ transfer, np.eye(16), atol=2e-12, rtol=0)
    transfer.setflags(write=False)
    return transfer


@dataclass(frozen=True)
class LocalRotation:
    """A Pauli rotation on a pair of sites, including one-site generators."""

    sites: tuple[int, int]
    generator: int
    angle: float

    def __post_init__(self) -> None:
        """Validate the local generator and the pair's orientation."""
        if len(self.sites) != 2 or min(self.sites) < 0 or self.sites[0] == self.sites[1]:
            raise ValueError("a rotation needs two different nonnegative sites")
        if not 0 <= self.generator < 16 or not isfinite(self.angle):
            raise ValueError("a rotation needs a four-bit generator and a finite angle")

    def global_rotation(self, n_units: int) -> Rotation:
        """Return the same physical rotation in the laboratory Pauli basis."""
        if max(self.sites) >= n_units:
            raise ValueError("rotation sites exceed the observable width")
        first, second = self.sites
        key = ((self.generator & 3) << (2 * first)) | ((self.generator >> 2) << (2 * second))
        return Rotation(Pauli(key, n_units=n_units), self.angle)

    def transfer_matrix(self) -> RealArray:
        """Return the cached physical transfer matrix before native execution."""
        return pauli_transfer(self.generator, self.angle)


@dataclass(frozen=True)
class LocalGate:
    """A physical two-site gate represented by its real Pauli transfer matrix."""

    sites: tuple[int, int]
    transfer: RealArray

    def __post_init__(self) -> None:
        """Validate and own the physical gate matrix independently of its source."""
        if len(self.sites) != 2 or min(self.sites) < 0 or self.sites[0] == self.sites[1]:
            raise ValueError("a gate needs two different nonnegative sites")
        matrix = np.array(self.transfer, dtype=float, copy=True)
        if matrix.shape != (16, 16) or not np.isfinite(matrix).all():
            raise ValueError("a gate needs a finite 16 by 16 transfer matrix")
        if not np.allclose(matrix.T @ matrix, np.eye(16), atol=1e-10, rtol=0):
            raise ValueError("a gate transfer matrix must be orthogonal")
        identity = np.eye(16)[0]
        if not (
            np.allclose(matrix[0], identity, atol=1e-12, rtol=0)
            and np.allclose(matrix[:, 0], identity, atol=1e-12, rtol=0)
        ):
            raise ValueError("a physical gate must preserve the identity component")
        matrix.setflags(write=False)
        object.__setattr__(self, "transfer", matrix)

    def transfer_matrix(self) -> RealArray:
        """Return the owned transfer matrix in low-site-first label order."""
        return self.transfer


def _eigenframe(polarization: RealArray, previous: RealArray) -> RealArray:
    """Choose proper principal axes, with the largest eigenvalue assigned to Z."""
    block = polarization[1:, 1:]
    if float(np.trace(block)) < 1e-14:
        return previous.copy()
    _, vectors = np.linalg.eigh((block + block.T) / 2)
    # Stored labels are X, Z, Y, so the largest eigenvector occupies column 1.
    rotation = vectors[:, [0, 2, 1]].copy()
    if np.linalg.det(rotation) < 0:
        rotation[:, 0] *= -1
    frame = np.eye(4)
    frame[1:, 1:] = rotation
    return frame


class ReferenceFrameExpansion:
    """Own real coefficients together with the local frames that give them meaning.

    Frame columns contain laboratory Pauli components. Integer keys label the
    moving basis. They must not be read as laboratory strings after adaptation.
    The constructor starts in the laboratory frame.
    """

    def __init__(self, observable: Pauli | Expansion) -> None:
        """Accept a finite Hermitian Pauli observable with a known width."""
        expansion = Expansion(observable)
        if expansion.basis is not Pauli or expansion.n_units is None:
            raise ValueError("the example requires a sized Pauli expansion")
        coefficients = {}
        for term, coefficient in expansion.items():
            if not isfinite(coefficient.real) or coefficient.imag != 0:
                raise ValueError("the example requires finite real Pauli coefficients")
            coefficients[term.bits.value] = float(coefficient.real)
        self._n_units = expansion.n_units
        self._coefficients: dict[int, float] = coefficients
        self._frames = np.repeat(np.eye(4)[None, :, :], self._n_units, axis=0)
        self._discarded_bound = 0.0

    @property
    def term_count(self) -> int:
        """Return the number of retained moving-frame strings."""
        return len(self._coefficients)

    @property
    def discarded_bound(self) -> float:
        """Return the accumulated discarded Hilbert-Schmidt norm.

        This bound includes the explicit small-coefficient removal below.
        It does not certify floating-point arithmetic error.
        """
        return self._discarded_bound

    def step(
        self, gate: LocalRotation | LocalGate, *, budget: int | None, adapt: bool = True
    ) -> None:
        """Merge a physical gate and frame update, then keep the largest coefficients.

        Calls must follow Heisenberg order. `budget=None` disables top-K
        truncation. Coefficients at or below 1e-15 are still removed.
        The 16-dimensional temporary blocks remain in Python.
        """
        if max(gate.sites) >= self._n_units or (budget is not None and budget < 1):
            raise ValueError("invalid rotation sites or coefficient budget")
        first, second = gate.sites
        mask = (3 << (2 * first)) | (3 << (2 * second))
        unchanged: dict[int, float] = {}
        groups: dict[int, RealArray] = {}
        for key, coefficient in self._coefficients.items():
            local = ((key >> (2 * first)) & 3) | (((key >> (2 * second)) & 3) << 2)
            if local == 0:
                # Identity on both sites cannot enter a nonidentity flavor block.
                unchanged[key] = coefficient
            else:
                spectator = key & ~mask
                if spectator not in groups:
                    groups[spectator] = np.zeros(16)
                groups[spectator][local] = coefficient

        transfer = gate.transfer_matrix()
        old_frame = np.kron(self._frames[second], self._frames[first])
        laboratory_action = transfer @ old_frame
        if adapt:
            gram = np.zeros((16, 16))
            for block in groups.values():
                gram += np.outer(block, block)
            density = laboratory_action @ gram @ laboratory_action.T
            if not np.isfinite(density).all():
                raise ValueError("nonfinite operator polarization")
            # Index order is first, second, first-prime, second-prime.
            tensor = density.reshape(4, 4, 4, 4, order="F")
            left = np.einsum("abcb->ac", tensor)
            right = np.einsum("abad->bd", tensor)
            next_first = _eigenframe(left, self._frames[first])
            next_second = _eigenframe(right, self._frames[second])
        else:
            next_first = self._frames[first]
            next_second = self._frames[second]
        merged = np.kron(next_second, next_first).T @ laboratory_action

        output = unchanged.copy()
        for spectator, block in groups.items():
            for local, coefficient in enumerate(merged @ block):
                key = spectator | ((local & 3) << (2 * first)) | ((local >> 2) << (2 * second))
                output[key] = output.get(key, 0.0) + float(coefficient)
        ranked = sorted(output.items(), key=lambda item: (-abs(item[1]), item[0]))
        kept: dict[int, float] = {}
        discarded = 0.0
        for key, coefficient in ranked:
            if abs(coefficient) <= _ROUNDOFF or (budget is not None and len(kept) >= budget):
                discarded += coefficient * coefficient
            else:
                kept[key] = coefficient
        self._coefficients = kept
        self._frames[first] = next_first
        self._frames[second] = next_second
        self._discarded_bound += sqrt(discarded)

    def product_expectation(self, bloch_vectors: Sequence[Sequence[float]]) -> float:
        """Evaluate a product state whose Bloch vectors are given in X, Y, Z order."""
        vectors = np.asarray(bloch_vectors, dtype=float)
        if vectors.shape != (self._n_units, 3) or not np.isfinite(vectors).all():
            raise ValueError("one finite Bloch vector is required for each site")
        if np.any(np.linalg.norm(vectors, axis=1) > 1 + 1e-12):
            raise ValueError("Bloch vectors must have norm at most one")
        overlaps = [
            frame.T @ np.array([1.0, vector[0], vector[2], vector[1]])
            for frame, vector in zip(self._frames, vectors, strict=True)
        ]
        value = 0.0
        for key, coefficient in self._coefficients.items():
            for site, overlap in enumerate(overlaps):
                coefficient *= float(overlap[(key >> (2 * site)) & 3])
            value += coefficient
        return value

    def dense(self) -> ComplexArray:
        """Reconstruct the physical matrix for a small-system reference check."""
        if self._n_units > 8:
            raise ValueError("the example's dense reconstruction is limited to eight qubits")
        paulis = np.array([Pauli.local_matrix(label) for label in range(4)], dtype=complex)
        result = np.zeros((2**self._n_units, 2**self._n_units), dtype=complex)
        for key, coefficient in self._coefficients.items():
            operator = np.ones((1, 1), dtype=complex)
            for site in reversed(range(self._n_units)):
                column = self._frames[site, :, (key >> (2 * site)) & 3]
                local = np.einsum("a,aij->ij", column, paulis)
                operator = np.kron(operator, local)
            result += coefficient * operator
        return result


class FrameExpansion:
    """Own a native sparse state whose adaptive numeric kernels execute in LLVM.

    Construction compiles six kernels on first use. Propagation uses a serial
    Rust driver and makes no Python callback per term or per gate. This example
    does not replace the general Propagator API or add parallel execution.
    """

    def __init__(self, observable: Pauli | Expansion) -> None:
        """Compile the numeric program and transfer the initial observable once."""
        initial = ReferenceFrameExpansion(observable)
        self._n_units = initial._n_units
        words = (2 * self._n_units + 63) // 64
        self.program = compile_kernels()
        names = ("gram", "compose", "polarization", "eigenframe", "merge", "apply")
        self._native = AdaptiveFrameState._from_compiler(
            1,
            [self.program.addresses[name] for name in names],
            self.program,
            self._n_units,
            [
                [(key >> (64 * word)) & ((1 << 64) - 1) for word in range(words)]
                for key in initial._coefficients
            ],
            list(initial._coefficients.values()),
        )

    @property
    def term_count(self) -> int:
        """Return the retained moving-frame term count without exporting the terms."""
        return self._native.term_count

    @property
    def discarded_bound(self) -> float:
        """Return the accumulated normalized Hilbert-Schmidt truncation bound."""
        return self._native.discarded_bound

    def _prepare(
        self, gates: Sequence[LocalRotation | LocalGate]
    ) -> list[tuple[int, int, list[float]]]:
        """Prepare cached physical transfer matrices before native propagation."""
        prepared = []
        for gate in gates:
            if max(gate.sites) >= self._n_units:
                raise ValueError("rotation sites exceed the observable width")
            prepared.append((*gate.sites, gate.transfer_matrix().ravel().tolist()))
        return prepared

    def step(
        self, gate: LocalRotation | LocalGate, *, budget: int | None, adapt: bool = True
    ) -> None:
        """Apply one Heisenberg-order gate using native sparse and LLVM numeric stages."""
        self._native.propagate(self._prepare([gate]), budget=budget, adapt=adapt)

    def propagate(
        self, gates: Sequence[LocalRotation | LocalGate], *, budget: int | None, adapt: bool = True
    ) -> None:
        """Prepare forward-order gates and run their full reverse trajectory natively.

        A failed gate leaves prior successful gates committed. The current gate
        commits only after all kernels and truncation succeed.
        """
        self._native.propagate(self._prepare(list(reversed(gates))), budget=budget, adapt=adapt)

    def product_expectation(self, bloch_vectors: Sequence[Sequence[float]]) -> float:
        """Evaluate a product state in Rust using laboratory XYZ Bloch vectors."""
        return self._native.product_expectation([list(vector) for vector in bloch_vectors])

    def dense(self) -> ComplexArray:
        """Export the native state only for explicit small-system reference readout."""
        if self._n_units > 8:
            raise ValueError("the example's dense reconstruction is limited to eight qubits")
        keys, coefficients, frames = self._native.snapshot()
        reference = ReferenceFrameExpansion(Expansion(basis=Pauli, n_units=self._n_units))
        reference._coefficients = {
            sum(word << (64 * index) for index, word in enumerate(key)): coefficient
            for key, coefficient in zip(keys, coefficients, strict=True)
        }
        reference._frames = np.asarray(frames, dtype=float).reshape(self._n_units, 4, 4)
        return reference.dense()


def main() -> None:
    """Illustrate compression and compare a small tilted-field circuit with dense evolution.

    The paper circuit and its measured comparisons are in replicate and RESULTS.md.
    """
    n_units = 4
    theta = 0.37
    coefficients = {0: 1.0}
    for site in range(n_units):
        coefficients = {
            key | (label << (2 * site)): coefficient * factor
            for key, coefficient in coefficients.items()
            for label, factor in [(1, sin(theta)), (2, cos(theta))]
        }
    product = Expansion({Pauli(key, n_units=n_units): value for key, value in coefficients.items()})
    compressed = FrameExpansion(product)
    before = compressed.dense()
    for site in (0, 2):
        compressed.step(LocalRotation((site, site + 1), 0, 0.0), budget=None)
    np.testing.assert_allclose(compressed.dense(), before, atol=2e-12, rtol=0)
    assert compressed.term_count == 1
    print(f"Tilted product strings {len(product)} -> {compressed.term_count}")

    observable = Pauli(2 << (2 * (n_units // 2)), n_units=n_units)
    gates: list[LocalRotation] = []
    for _ in range(3):
        gates.extend(LocalRotation((site, site + 1), 10, 0.10) for site in range(n_units - 1))
        for site in range(n_units):
            pair = (site, (site + 1) % n_units)
            gates.extend([LocalRotation(pair, 1, 0.105), LocalRotation(pair, 2, 0.05)])

    exact = ReferenceFrameExpansion(observable).dense()
    for gate in reversed(gates):
        rotation = gate.global_rotation(n_units)
        generator = ReferenceFrameExpansion(Expansion(rotation.generator)).dense()
        unitary = expm(-0.5j * gate.angle * generator)
        exact = unitary.conj().T @ exact @ unitary

    untruncated = FrameExpansion(observable)
    untruncated.propagate(gates, budget=None)
    np.testing.assert_allclose(untruncated.dense(), exact, atol=1e-10, rtol=0)

    reference = ReferenceFrameExpansion(observable)
    for gate in reversed(gates):
        reference.step(gate, budget=None)
    np.testing.assert_allclose(untruncated.dense(), reference.dense(), atol=1e-10, rtol=0)

    bloch = [[1 / sqrt(2), 0.0, 1 / sqrt(2)] for _ in range(n_units)]
    for adapt in (False, True):
        approximate = FrameExpansion(observable)
        approximate.propagate(gates, budget=16, adapt=adapt)
        error = float(np.linalg.norm(approximate.dense() - exact, ord="fro") / sqrt(2**n_units))
        assert error <= approximate.discarded_bound + 1e-10
        local_state = np.asarray(
            (
                np.eye(2, dtype=complex)
                + np.array(Pauli.local_matrix(1), dtype=complex) / sqrt(2)
                + np.array(Pauli.local_matrix(2), dtype=complex) / sqrt(2)
            )
            / 2,
            dtype=np.complex128,
        )
        state = local_state
        for _ in range(n_units - 1):
            state = np.asarray(np.kron(state, local_state), dtype=np.complex128)
        reference_value = float(np.trace(state @ approximate.dense()).real)
        value = approximate.product_expectation(bloch)
        np.testing.assert_allclose(value, reference_value, atol=1e-12, rtol=0)
        print(
            f"Adaptive {adapt}, terms {approximate.term_count}, "
            f"HS error {error:.6g}, value {value:.8f}"
        )


if __name__ == "__main__":
    main()
