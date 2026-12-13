"""Build matched production-width controls and restore the working sources."""

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path


def main() -> None:
    """Compile frozen core variants with identical flags and adapter code."""
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    campaigns = parser.add_mutually_exclusive_group()
    campaigns.add_argument("--round2", action="store_true")
    campaigns.add_argument("--round3", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    root = base.parent.parent
    paths = [
        Path("crates/core/src/algebra/compiled.rs"),
        Path("crates/core/src/engine/partition.rs"),
        Path("crates/core/src/engine/distributed.rs"),
        Path("crates/core/src/engine/run.rs"),
    ]
    if args.round3:
        retained = json.loads((base / "round3/starting-sources.json").read_text())
        paths = [Path(path) for path in retained]
        baseline = {Path(path): content.encode() for path, content in retained.items()}
    else:
        revision = "a0470b5f86bfea68b51ade5bda4fc9ea56ca9958"
        baseline = {
            path: subprocess.check_output(["git", "show", f"{revision}:{path}"], cwd=root)
            for path in paths
        }
    original = {path: (root / path).read_bytes() for path in paths}
    written = dict(original)
    try:
        variants: tuple[str, ...]
        if args.round3:
            variants = ("control", "stream", "dispatch", "both", "copy", "stream-copy")
        elif args.round2:
            variants = ("control", "canonical", "move", "flat")
        else:
            variants = ("baseline", "bulk", "inline", "lean")
        for variant in variants:
            with tempfile.TemporaryDirectory() as temporary:
                staging = Path(temporary)
                for path, content in baseline.items():
                    (staging / path).parent.mkdir(parents=True, exist_ok=True)
                    (staging / path).write_bytes(content)
                patches = [
                    base / f"{change}-u8.patch"
                    for change in ("bulk", "inline")
                    if args.round2 or variant in (change, "lean")
                ]
                if args.round3:
                    patches = [] if variant == "control" else [base / f"round3/{variant}.patch"]
                if args.round2:
                    changes = list(variants[: variants.index(variant) + 1])
                    patches.extend(base / "round2" / f"{change}.patch" for change in changes)
                for patch in patches:
                    if patch == base / "round2/control.patch":
                        subprocess.run(
                            [
                                "rustfmt",
                                "--edition",
                                "2021",
                                "--config",
                                "skip_children=true",
                                *[str(staging / path) for path in paths],
                            ],
                            check=True,
                        )
                    subprocess.run(
                        ["patch", "--batch", "-p1", "-i", str(patch)],
                        cwd=staging,
                        check=True,
                    )
                contents = {path: (staging / path).read_bytes() for path in paths}
            campaign = "round3" if args.round3 else "round2"
            manifest = base / (
                f"{campaign}/{variant}.build.json"
                if args.round2 or args.round3
                else f"{variant}-u8.build.json"
            )
            if args.verify_only:
                hashes = {
                    str(path): hashlib.sha256(content).hexdigest()
                    for path, content in contents.items()
                }
                if hashes != json.loads(manifest.read_text())["source_sha256"]:
                    raise RuntimeError(f"source reconstruction differs for {variant}")
                print(f"Verified {variant}", flush=True)
                continue
            for path, content in contents.items():
                if (root / path).read_bytes() != written[path]:
                    raise RuntimeError(f"concurrent source change at {path}")
                (root / path).write_bytes(content)
                written[path] = content
            subprocess.run(
                [
                    "cargo",
                    "build",
                    "--release",
                    "--offline",
                    "--manifest-path",
                    str(base / "native/Cargo.toml"),
                ],
                cwd=root,
                check=True,
            )
            binary = base / (
                f"{campaign}-{variant}.so" if args.round2 or args.round3 else f"{variant}-u8.so"
            )
            shutil.copy2(base / "native/target/release/lib_engine_scaling.so", binary)
            manifest.write_text(
                json.dumps(
                    {
                        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
                        "source_sha256": {
                            str(path): hashlib.sha256(content).hexdigest()
                            for path, content in contents.items()
                        },
                        "position_bits": 8,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            print(f"Built {binary.name}", flush=True)
    finally:
        for path, content in original.items():
            if (root / path).read_bytes() == written[path] and written[path] != content:
                (root / path).write_bytes(content)


if __name__ == "__main__":
    main()
