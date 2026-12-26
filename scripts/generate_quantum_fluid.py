"""
Render the documentation background from Propaq density-operator evolution.

The model is a periodic 8 by 8 mean-field lattice in dimensionless units.
Run this script from an installed source checkout. FFmpeg must support libx264.
The site build uses the saved media and does not execute this script.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from importlib.metadata import version
from itertools import chain
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import Colormap, LinearSegmentedColormap
from numpy.typing import NDArray
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates

from propaq import Circuit, Expansion, Pauli, Propagator, Rotation, __version__

LIGHT_COLORMAP = LinearSegmentedColormap.from_list(
    "indigo_blue_arctic",
    [(0.0, "#24134f"), (0.30, "#2563eb"), (0.58, "#aecfe8"), (0.82, "#c9e6f4"), (1.0, "#c9e6f4")],
    N=1024,
)
"""
The light-mode map reaches pale arctic blue within the rendered texture range.
"""


class Fluid:
    """
    Evolve a mean-field lattice through six-qubit Pauli expansions.

    The position index is x + 8*y with the least significant qubit first.
    The density operator has unit trace. Physical density has spatial mean one.
    """

    def __init__(self, seed: int = 17) -> None:
        """
        Construct the basis, kinetic Hamiltonian, and seeded pure state.

        Args:
            seed: Seed for the initial low-frequency complex field.
        """
        self.size = 64
        self.spacing = (2.0, 32.0 / 9.0)
        self.indices = np.arange(self.size)
        self.signs = np.array([[(-1) ** (z & j).bit_count() for j in range(64)] for z in range(64)])
        self.phases = np.array([[1j ** (x & z).bit_count() for z in range(64)] for x in range(64)])
        self.keys = [
            [
                Pauli(
                    sum(
                        (((x >> q) & 1) << (2 * q)) | (((z >> q) & 1) << (2 * q + 1))
                        for q in range(6)
                    ),
                    n_units=6,
                )
                for z in range(64)
            ]
            for x in range(64)
        ]
        self.lookup = {key: (x, z) for x, row in enumerate(self.keys) for z, key in enumerate(row)}
        kinetic = np.zeros((64, 64), dtype=complex)
        for site in range(64):
            y, x = divmod(site, 8)
            for yy, xx, spacing in (
                (y, (x + 1) % 8, self.spacing[1]),
                (y, (x - 1) % 8, self.spacing[1]),
                ((y + 1) % 8, x, self.spacing[0]),
                ((y - 1) % 8, x, self.spacing[0]),
            ):
                kinetic[site, yy * 8 + xx] -= 0.5 / spacing**2
        self.kinetic = list(self.encode(kinetic).items())
        self.propagator = Propagator(basis=Pauli, n_threads=1, pin_threads=False)
        rng = np.random.default_rng(seed)
        y, x = np.mgrid[:8, :8]
        wave = np.zeros((8, 8), dtype=complex)
        for kx, ky in (
            (0, 0),
            (1, 0),
            (-1, 0),
            (0, 1),
            (0, -1),
            (1, 1),
            (-1, -1),
            (1, -1),
            (-1, 1),
            (2, 0),
            (0, 2),
        ):
            wave += (rng.normal() + 1j * rng.normal()) * np.exp(2j * np.pi * (kx * x + ky * y) / 8)
        wave = np.tanh(np.abs(wave)) * np.exp(1j * np.angle(wave))
        wave /= np.linalg.norm(wave)
        self.state = self.encode(np.outer(wave.ravel(), wave.ravel().conj()))

    def encode(self, matrix: NDArray) -> Expansion:
        """
        Expand a Hermitian matrix in the complete Pauli basis.

        Args:
            matrix: Complex matrix with shape `(64, 64)` in position order.

        Returns:
            The real Pauli expansion with coefficients `Tr(P matrix)/64`.

        Raises:
            ValueError: If a coefficient has an imaginary part above `1e-12`.
        """
        coefficients = np.array(
            [
                (matrix[self.indices ^ x, self.indices] @ self.signs.T) * self.phases[x].conj() / 64
                for x in range(64)
            ]
        )
        if np.max(np.abs(coefficients.imag)) > 1e-12:
            raise ValueError("matrix must be Hermitian")
        return Expansion(
            {
                self.keys[x][z]: float(coefficients[x, z].real)
                for x in range(64)
                for z in range(64)
                if coefficients[x, z] != 0
            }
        )

    def coefficients(self) -> NDArray:
        """
        Return the current real Pauli coefficients indexed by X and Z masks.
        """
        values = np.zeros((64, 64))
        for key, coefficient in self.state.items():
            values[self.lookup[key]] = coefficient.real
        return values

    def wave(self) -> NDArray:
        """
        Recover the pure wavefunction from a nonzero density-matrix column.

        Returns:
            A complex `(8, 8)` array with a fixed global phase and unit norm.
        """
        coefficients = self.coefficients()
        diagonal = coefficients[0] @ self.signs
        anchor = int(np.argmax(diagonal))
        column = (coefficients * self.phases) @ self.signs[:, anchor]
        wave = np.empty(64, dtype=complex)
        wave[self.indices ^ anchor] = column / np.sqrt(diagonal[anchor])
        return wave.reshape(8, 8)

    def _potential(self, dt: float) -> None:
        density = 64 * (self.coefficients()[0] @ self.signs)
        potential = ((density - 1) @ self.signs.T) / 64
        self._apply(
            [Rotation(self.keys[0][z], -2 * dt * float(potential[z])) for z in range(1, 64)]
        )

    def _apply(self, inverse_rotations: list[Rotation]) -> None:
        # Backward propagation through the inverse circuit evolves rho forward.
        self.state = self.propagator.propagate(
            self.state, Circuit(list(reversed(inverse_rotations)))
        )

    def step(self, dt: float) -> None:
        """
        Apply a symmetric nonlinear split step without term truncation.

        Args:
            dt: Positive dimensionless time increment.

        Raises:
            ValueError: If `dt` is not finite and positive.
        """
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        self._potential(dt / 2)
        half = [Rotation(key, -dt * float(value.real)) for key, value in self.kinetic]
        self._apply(half + list(reversed(half)))
        self._potential(dt / 2)

    def diagnostics(self) -> dict[str, float]:
        """
        Return mass, purity, and finite-difference mean energy density.
        """
        wave = 8 * self.wave()
        density = np.abs(wave) ** 2
        kinetic = sum(
            np.abs(np.roll(wave, -1, axis=axis) - wave) ** 2 / (2 * spacing**2)
            for axis, spacing in enumerate(self.spacing)
        )
        coefficients = self.coefficients()
        return {
            "mass": float(64 * coefficients[0, 0]),
            "purity": float(64 * np.sum(coefficients**2)),
            "energy": float(np.mean(kinetic + 0.5 * (density - 1) ** 2)),
        }


def reference_step(wave: NDArray, dt: float, spacing: tuple[float, float]) -> NDArray:
    """
    Apply a separate finite-difference Fourier split step for verification.

    Args:
        wave: Normalized complex position amplitudes with shape `(8, 8)`.
        dt: Dimensionless time increment.
        spacing: Grid spacing in y and x order.

    Returns:
        The evolved amplitudes with exact kinetic evolution for this lattice.
    """
    wave = wave * np.exp(-0.5j * dt * (64 * np.abs(wave) ** 2 - 1))
    ky, kx = np.meshgrid(
        2 * np.pi * np.fft.fftfreq(8), 2 * np.pi * np.fft.fftfreq(8), indexing="ij"
    )
    energy = (1 - np.cos(ky)) / spacing[0] ** 2 + (1 - np.cos(kx)) / spacing[1] ** 2
    wave = np.fft.ifft2(np.fft.fft2(wave) * np.exp(-1j * dt * energy))
    return wave * np.exp(-0.5j * dt * (64 * np.abs(wave) ** 2 - 1))


def verify() -> dict[str, float]:
    """
    Compare Propaq against an independent lattice split step and time refinement.

    Returns:
        Maximum density-operator errors and the time-refinement error ratio.

    Raises:
        AssertionError: If errors exceed the numerical acceptance limits.
    """
    errors = []
    for dt in (0.04, 0.02):
        fluid = Fluid()
        reference = fluid.wave()
        for _ in range(round(0.16 / dt)):
            fluid.step(dt)
            reference = reference_step(reference, dt, fluid.spacing)
        wave = fluid.wave().ravel()
        reference = reference.ravel()
        error = float(
            np.max(np.abs(np.outer(wave, wave.conj()) - np.outer(reference, reference.conj())))
        )
        errors.append(error)
        diagnostics = fluid.diagnostics()
        assert abs(diagnostics["mass"] - 1) < 1e-10
        assert abs(diagnostics["purity"] - 1) < 1e-10
    assert errors[1] < 1e-6
    assert errors[0] / errors[1] > 3.5
    return {
        "reference_error_dt_004": errors[0],
        "reference_error_dt_002": errors[1],
        "refinement_ratio": errors[0] / errors[1],
    }


def _encode_video(
    work_dir: Path,
    output: Path,
    palette: Colormap,
    ffmpeg: str,
    *,
    frames: int,
    first_frame: int = 0,
) -> None:
    """
    Encode forward and reverse playback with a fixed color map.

    Each endpoint appears once per cycle. The reverse pass reuses saved images.

    Args:
        work_dir: Directory with numbered float32 scalar images. Each image has
            shape `(180, 320)` and values from zero to one.
        output: Video destination. This file and its matching poster are replaced.
        palette: The color map applied without per-frame normalization.
        ffmpeg: Path or command name for an FFmpeg executable with libx264.
        frames: Positive number of distinct cached images. Playback uses 24 frames
            per second and includes the reverse sequence without its endpoints.
        first_frame: First cached image included in both playback directions.

    Raises:
        ValueError: If a frame count or cached image is invalid.
        RuntimeError: If FFmpeg fails.
    """
    if frames <= 0:
        raise ValueError("frames must be positive")
    if not 0 <= first_frame < frames:
        raise ValueError("first_frame must select a cached image")
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "960x540",
        "-r",
        "24",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-threads",
        "2",
        "-crf",
        "24",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        if encoder.stdin is None:
            raise RuntimeError("FFmpeg has no input pipe")
        for frame in chain(range(first_frame, frames), range(frames - 2, first_frame, -1)):
            field = np.load(work_dir / f"field-{frame:04d}.npy", allow_pickle=False)
            if (
                field.shape != (180, 320)
                or not np.all(np.isfinite(field))
                or np.any((field < 0) | (field > 1))
            ):
                raise ValueError(
                    "cached scalar images must be finite with shape (180, 320) and values from zero to one"
                )
            rgb = (255 * palette(field)[..., :3]).astype(np.uint8)
            image = Image.fromarray(rgb).resize((960, 540), Image.Resampling.LANCZOS)
            if frame == first_frame:
                image.save(output.with_name(f"{output.stem}-poster.webp"), quality=90)
            encoder.stdin.write(image.tobytes())
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("FFmpeg failed")


def render(
    output: Path,
    ffmpeg: str,
    *,
    frames: int = 288,
    work_dir: Path = Path("target/quantum-fluid-render"),
    batch_frames: int | None = None,
    resume: bool = False,
) -> None:
    """
    Write the simulation, poster, diagnostics, and provenance to `output`.

    Args:
        output: Destination directory. Matching generated filenames are replaced.
        ffmpeg: Path or command name for an FFmpeg executable with libx264.
        frames: Positive number of simulation frames at 24 frames per second.
            Clips longer than one second omit their first 24 frames in both
            playback directions. Shorter previews retain all their frames.
        work_dir: Directory for scalar frames and an atomic simulation checkpoint.
        batch_frames: Optional maximum number of simulation frames for this call.
            An incomplete batch saves its state and returns without encoding.
        resume: Whether to continue a matching checkpoint in `work_dir`.

    Raises:
        ValueError: If a frame count is not positive or a checkpoint does not
            match the generator and settings.
        RuntimeError: If the encoder fails or conservation errors exceed limits.
    """
    if frames <= 0 or (batch_frames is not None and batch_frames <= 0):
        raise ValueError("frame counts must be positive")
    verification = verify()
    fluid = Fluid()
    dt, substeps, warmup = 0.04, 3, 80
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(18)
    height, width = 180, 320
    y, x = np.mgrid[:height, :width].astype(float)
    coordinates = [y * 8 / height, x * 8 / width]

    def sample(field: NDArray, yy: NDArray, xx: NDArray) -> NDArray:
        return map_coordinates(field, [yy, xx], order=1, mode="grid-wrap", prefilter=False)

    def noise(sigma: float) -> NDArray:
        field = gaussian_filter(rng.normal(size=(height, width)), sigma, mode="wrap")
        return field / field.std()

    base = noise(0.8)
    dye = 0.65 * noise(1.5) + 0.35 * noise(6)
    palettes = {"magma": colormaps["magma"].resampled(1024), "indigo": LIGHT_COLORMAP}
    videos = {
        "magma": output / "quantum-fluid.mp4",
        "indigo": output / "quantum-fluid-light.mp4",
    }
    work_dir.mkdir(parents=True, exist_ok=True)
    signature = hashlib.sha256(
        (
            hashlib.sha256(Path(__file__).read_bytes()).hexdigest() + __version__ + str(frames)
        ).encode()
    ).hexdigest()
    names = ("time", "mass", "purity", "energy")
    checkpoint = work_dir / "checkpoint.npz"
    if resume:
        with np.load(checkpoint, allow_pickle=False) as saved:
            if str(saved["signature"]) != signature:
                raise ValueError("checkpoint does not match this generator and frame count")
            coefficients = saved["coefficients"]
            fluid.state = Expansion(
                {fluid.keys[x][z]: float(coefficients[x, z]) for x in range(64) for z in range(64)}
            )
            dye = saved["dye"].copy()
            diagnostics = [dict(zip(names, row, strict=True)) for row in saved["diagnostics"]]
    else:
        for _ in range(warmup):
            fluid.step(dt)
        diagnostics = [{"time": 0.0, **fluid.diagnostics()}]
    start = len(diagnostics) - 1
    stop = min(frames, start + batch_frames) if batch_frames is not None else frames
    for frame in range(start, stop):
        for _ in range(substeps):
            fluid.step(dt)
        wave = 8 * fluid.wave()
        density = np.abs(wave) ** 2
        currents = [
            np.imag(
                wave.conj()
                * (np.roll(wave, -1, axis=axis) - np.roll(wave, 1, axis=axis))
                / (2 * spacing)
            )
            for axis, spacing in enumerate(fluid.spacing)
        ]
        rho = sample(density, *coordinates)
        jy, jx = [sample(current, *coordinates) for current in currents]
        vx, vy = jx / (rho + 0.12), jy / (rho + 0.12)
        # Convert the dimensionless velocity to pixels per simulation time.
        px, py = vx * width / (8 * fluid.spacing[1]), vy * height / (8 * fluid.spacing[0])
        interval = substeps * dt
        mid_y, mid_x = y - 0.5 * interval * py, x - 0.5 * interval * px
        dye = (
            0.994
            * sample(
                dye,
                y - interval * sample(py, mid_y, mid_x),
                x - interval * sample(px, mid_y, mid_x),
            )
            + 0.006 * base
        )
        speed = np.hypot(vx, vy)
        ux, uy = vx / (speed + 0.08), vy / (speed + 0.08)
        lic, total = dye.copy(), 1.0
        for direction in (-1, 1):
            yy, xx = y.copy(), x.copy()
            for step in range(1, 9):
                yy += direction * 1.25 * sample(uy, yy, xx)
                xx += direction * 1.25 * sample(ux, yy, xx)
                weight = 1 - step / 10
                lic += weight * sample(dye, yy, xx)
                total += weight
        ribbon = 0.5 + 0.5 * np.tanh(1.6 * lic / total)
        current = np.tanh(gaussian_filter(np.hypot(jx, jy), 0.6, mode="wrap") / 0.65)
        smooth = gaussian_filter(rho, 0.45, mode="wrap")
        ridge = np.exp(-(((smooth - 0.62) / 0.28) ** 2)) * 0.075
        z = 0.055 + 0.29 * ribbon + 0.19 * current + ridge - 0.18 * np.clip(1 - smooth, 0, 1)
        z = 0.025 + 0.865 * np.clip((z - 0.09) / (0.445 - 0.09), 0, 1)
        np.save(work_dir / f"field-{frame:04d}.npy", z.astype(np.float32))
        diagnostics.append({"time": (frame + 1) * interval, **fluid.diagnostics()})
        if (frame + 1) % 6 == 0 or frame + 1 == stop:
            temporary = work_dir / "checkpoint-next.npz"
            np.savez(
                temporary,
                signature=signature,
                coefficients=fluid.coefficients(),
                dye=dye,
                diagnostics=np.array([[row[name] for name in names] for row in diagnostics]),
            )
            temporary.replace(checkpoint)
        if frame % 24 == 0:
            print(f"Simulated {frame + 1}/{frames} frames", flush=True)
    if stop < frames:
        print(f"Checkpoint saved after frame {stop}. Continue with --resume.", flush=True)
        return
    first_frame = 24 if frames > 24 else 0
    for name, palette in palettes.items():
        _encode_video(
            work_dir, videos[name], palette, ffmpeg, frames=frames, first_frame=first_frame
        )
    drifts = {
        key: max(abs(row[key] / diagnostics[0][key] - 1) for row in diagnostics)
        for key in ("mass", "purity", "energy")
    }
    if drifts["mass"] > 1e-10 or drifts["purity"] > 1e-10 or drifts["energy"] > 0.001:
        raise RuntimeError(f"Conservation check failed {drifts}")
    with (output / "quantum-fluid-diagnostics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(diagnostics[0]))
        writer.writeheader()
        writer.writerows(diagnostics)
    provenance = {
        "engine": "Propaq",
        "propaq_version": __version__,
        "grid": [8, 8],
        "spacing_yx": list(fluid.spacing),
        "seed": 17,
        "render_seed": 18,
        "dt": dt,
        "warmup_steps": warmup,
        "steps_per_frame": substeps,
        "frames": frames,
        "playback": "forward_then_reverse",
        "playback_start_frame": first_frame,
        "playback_start_seconds": first_frame / 24,
        "playback_frames": max(1, 2 * (frames - first_frame) - 2),
        "playback_seconds": max(1, 2 * (frames - first_frame) - 2) / 24,
        "fps": 24,
        "resolution": [960, 540],
        "model": "Mean-field lattice GPE in a six-qubit position encoding",
        "dtype": "float64",
        "truncation": None,
        "audio": False,
        "maximum_relative_drift": drifts,
        "verification": verification,
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "render_generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "palette_packages": {"matplotlib": version("matplotlib")},
        "videos": {
            name: {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for name, path in videos.items()
        },
    }
    (output / "quantum-fluid.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance, indent=2), flush=True)


def main() -> None:
    """
    Parse CLI options and render the background or run numerical verification.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("docs/assets/media"))
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--frames", type=int, default=288)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--work-dir", type=Path, default=Path("target/quantum-fluid-render"))
    parser.add_argument("--batch-frames", type=int)
    parser.add_argument("--resume", action="store_true")
    options = parser.parse_args()
    if options.verify_only:
        print(json.dumps(verify(), indent=2))
    else:
        render(
            options.output,
            options.ffmpeg,
            frames=options.frames,
            work_dir=options.work_dir,
            batch_frames=options.batch_frames,
            resume=options.resume,
        )


if __name__ == "__main__":
    main()
