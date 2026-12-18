"""Propagate a driven, decaying qubit through compiled Heisenberg channels."""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm

from propaq import BasisNoise, Circuit, Expansion, Pauli, Propagator, Rotation
from propaq.math import sqrt


class AmplitudeDampedPauli(Pauli):
    """Pauli strings with independent local amplitude damping toward state zero."""

    def noise(self, strength: float) -> Expansion:
        """Apply the adjoint amplitude-damping channel with decay probability strength."""
        diagonal = self.z & ~self.x
        result = 0 * self
        for contracted in diagonal.subsets():
            empty = contracted ^ contracted
            erase = empty.interleave(contracted)
            factor = (
                sqrt(1 - strength) ** self.x.count()
                * strength ** contracted.count()
                * (1 - strength) ** (diagonal.count() - contracted.count())
            )
            result = result + factor * self.with_bits(self.bits ^ erase)
        return result


@dataclass(frozen=True)
class DrivenQubit:
    """Set H = omega X / 2 and jump operator sqrt(gamma) times |0><1|."""

    omega: float
    gamma: float

    def __post_init__(self) -> None:
        """Reject nonfinite parameters and negative decay rates."""
        if not math.isfinite(self.omega) or not math.isfinite(self.gamma) or self.gamma < 0:
            raise ValueError("omega must be finite and gamma must be finite and nonnegative")


@dataclass
class Trajectory:
    """Store time and XYZ expectations for initial state |1>."""

    times: NDArray[np.float64]
    bloch: NDArray[np.float64]
    lindblad: NDArray[np.float64]
    kraus_split: NDArray[np.float64]
    propagation_seconds: float
    warmup_seconds: float


class HeisenbergStep:
    """Compose compiled half-decay, drive, and half-decay actions."""

    def __init__(self, model: DrivenQubit, dt: float) -> None:
        """Compile reusable propagators for a positive finite time step."""
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        probability = -math.expm1(-model.gamma * dt / 2)
        self.decay = Propagator(
            basis=AmplitudeDampedPauli,
            noise=BasisNoise(probability),
            n_threads=1,
            pin_threads=False,
        )
        self.drive = Propagator(basis=AmplitudeDampedPauli, n_threads=1, pin_threads=False)
        self.decay_layer = Circuit([[]])
        self.drive_layer = Circuit([Rotation(AmplitudeDampedPauli(1, n_units=1), model.omega * dt)])
        self.readout_layer = Circuit([])
        identity = Expansion(AmplitudeDampedPauli(0, n_units=1))
        if self.advance(identity).terms != identity.terms:
            raise AssertionError("the adjoint step must preserve identity")

    def advance(self, observable: Expansion) -> Expansion:
        """Advance a one-qubit observable by one second-order split step."""
        if observable.n_units != 1:
            raise ValueError("the driven-qubit example requires one unit")
        result = self.decay.propagate(observable, self.decay_layer)
        result = self.drive.propagate(result, self.drive_layer)
        return self.decay.propagate(result, self.decay_layer)

    def readout(self, observable: Expansion) -> float:
        """Evaluate the evolved observable in the fixed initial state |1>."""
        result = self.drive.expectation_value(observable, self.readout_layer, initial_state=1)
        return float(result.expectation_value.real)


def dense_references(
    model: DrivenQubit, dt: float, steps: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Evolve density matrices with the full generator and independent split Kraus maps."""
    identity = np.eye(2, dtype=complex)
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    z = np.diag([1, -1]).astype(complex)
    lower = np.array([[0, 1], [0, 0]], dtype=complex)
    number = lower.conj().T @ lower
    hamiltonian = model.omega * x / 2
    generator = -1j * (
        np.kron(identity, hamiltonian) - np.kron(hamiltonian.T, identity)
    ) + model.gamma * (
        np.kron(lower.conj(), lower)
        - 0.5 * np.kron(identity, number)
        - 0.5 * np.kron(number.T, identity)
    )
    continuous_step = expm(dt * generator)
    unitary = expm(-1j * dt * hamiltonian)
    probability = -math.expm1(-model.gamma * dt / 2)
    kraus = (
        np.diag([1, math.sqrt(1 - probability)]),
        math.sqrt(probability) * lower,
    )
    rho = np.diag([0, 1]).astype(complex)
    split_rho = rho.copy()
    exact = np.empty((steps + 1, 3))
    split = np.empty_like(exact)
    for index in range(steps + 1):
        for state, values in ((rho, exact), (split_rho, split)):
            values[index] = [np.trace(state @ operator).real for operator in (x, y, z)]
        if index == steps:
            break
        rho = (continuous_step @ rho.reshape(4, order="F")).reshape((2, 2), order="F")
        split_rho = sum(k @ split_rho @ k.conj().T for k in kraus)
        split_rho = unitary @ split_rho @ unitary.conj().T
        split_rho = sum(k @ split_rho @ k.conj().T for k in kraus)
    return exact, split


def simulate(model: DrivenQubit, *, dt: float, steps: int) -> Trajectory:
    """Evolve full Pauli observables with no coefficient or weight truncation."""
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer")
    started = time.perf_counter()
    evolution = HeisenbergStep(model, dt)
    warmup = time.perf_counter() - started
    reference, split_reference = dense_references(model, dt, steps)
    operators = [Expansion(AmplitudeDampedPauli(label, n_units=1)) for label in (1, 3, 2)]
    values = np.empty((steps + 1, 3))
    values[0] = [evolution.readout(operator) for operator in operators]
    started = time.perf_counter()
    for index in range(1, steps + 1):
        operators = [evolution.advance(operator) for operator in operators]
        values[index] = [evolution.readout(operator) for operator in operators]
    elapsed = time.perf_counter() - started
    np.testing.assert_allclose(values, split_reference, atol=2e-11, rtol=0)
    if np.max(np.sum(values**2, axis=1)) > 1 + 2e-11:
        raise AssertionError("computed Bloch vectors must remain inside the unit ball")
    times = np.arange(steps + 1, dtype=np.float64)
    times *= dt
    return Trajectory(times, values, reference, split_reference, elapsed, warmup)


def save_trajectory(path: Path, result: Trajectory) -> None:
    """Write XYZ observables, populations, and dense reference values as CSV."""
    data = np.column_stack(
        (
            result.times,
            result.bloch,
            (1 - result.bloch[:, 2]) / 2,
            result.lindblad,
            (1 - result.lindblad[:, 2]) / 2,
        )
    )
    np.savetxt(
        path,
        data,
        delimiter=",",
        header="time,x,y,z,p_excited,x_exact,y_exact,z_exact,p_excited_exact",
        comments="",
    )


def main() -> None:
    """Run decay and driven cases, validate convergence, and save compiler artifacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument("--time", type=float, default=12.0)
    parser.add_argument("--output", type=Path, default=Path("examples/open_systems/results"))
    args = parser.parse_args()
    if not all(math.isfinite(x) and x > 0 for x in (args.dt, args.time)):
        parser.error("dt and time must be finite and positive")
    steps = round(args.time / args.dt)
    if steps < 1 or not math.isclose(steps * args.dt, args.time, rel_tol=1e-12):
        parser.error("time must be an integer multiple of dt")
    args.output.mkdir(parents=True, exist_ok=True)
    cases = {
        "decay": DrivenQubit(0, 0.4),
        "closed": DrivenQubit(2, 0),
        "weak_decay": DrivenQubit(2, 0.4),
        "strong_decay": DrivenQubit(2, 1.2),
    }
    summary: dict[str, object] = {"dt": args.dt, "final_time": args.time, "cases": {}}
    records = {}
    for name, model in cases.items():
        result = simulate(model, dt=args.dt, steps=steps)
        save_trajectory(args.output / f"{name}.csv", result)
        records[name] = {
            **asdict(model),
            "max_continuous_error": float(np.max(np.abs(result.bloch - result.lindblad))),
            "max_split_error": float(np.max(np.abs(result.bloch - result.kraus_split))),
            "propagation_seconds": result.propagation_seconds,
            "warmup_seconds": result.warmup_seconds,
        }
        if model.omega == 0:
            np.testing.assert_allclose(
                (1 - result.bloch[:, 2]) / 2,
                np.exp(-model.gamma * result.times),
                atol=2e-12,
                rtol=0,
            )
    summary["cases"] = records
    convergence = []
    for factor in (2, 1, 0.5):
        dt = args.dt * factor
        count = round(args.time / dt)
        if not math.isclose(count * dt, args.time, rel_tol=1e-12):
            raise ValueError("time must also be a multiple of twice dt for convergence")
        result = simulate(cases["weak_decay"], dt=dt, steps=count)
        convergence.append(
            {"dt": dt, "max_error": float(np.max(abs(result.bloch - result.lindblad)))}
        )
    order = float(
        np.polyfit(
            np.log([row["dt"] for row in convergence]),
            np.log([row["max_error"] for row in convergence]),
            1,
        )[0]
    )
    if not 1.8 < order < 2.2:
        raise AssertionError(f"expected second-order convergence, observed {order}")
    summary["convergence"] = convergence
    summary["observed_order"] = order
    module = AmplitudeDampedPauli.compile()
    program = module.program(1)
    if not program.action_address or "propaq_numeric_noise" not in program.function_addresses:
        raise AssertionError("the basis must export a compiled LLVM noise action")
    (args.output / "basis.xdsl").write_text(str(module.algebra) + "\n", encoding="utf-8")
    (args.output / "basis.ll").write_text(program.module_ir, encoding="utf-8")
    summary["backend"] = {"kind": "xDSL to LLVM to Rust", "fingerprint": program.fingerprint}
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
