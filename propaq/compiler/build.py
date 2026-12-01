"""Build and cache compiled algebra modules."""

import fcntl
import hashlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from propaq.compiler.codegen.rust import emit_rust
from propaq.compiler.passes.rotation import analyze_rotation

from .frontend import compile_basis


class BuildUnavailable(RuntimeError):
    """No Rust toolchain, or no core source tree."""


PACKAGED_SOURCES = Path(__file__).resolve().parent.parent / "rust_sources"


def tree_dir() -> Path:
    """Directory of a propaq source tree (it holds `crates/core`).

    Search order: `PROPAQ_SOURCE_DIR`, the parents of this file, the working
    directory and its parents. Tools that write into the tree use this.
    """
    env = os.environ.get("PROPAQ_SOURCE_DIR")
    if env:
        cands = [Path(env)]
    else:
        cwd = Path.cwd().resolve()
        cands = [*Path(__file__).resolve().parents, cwd, *cwd.parents]
    for c in cands:
        if (c / "crates" / "core" / "Cargo.toml").is_file():
            return c
    raise BuildUnavailable("propaq-core sources not found; set PROPAQ_SOURCE_DIR")


def source_dir() -> Path:
    """Select an explicit tree, canonical checkout sources, or the installed bundle."""
    if os.environ.get("PROPAQ_SOURCE_DIR"):
        return tree_dir()
    workspace = Path(__file__).resolve().parents[2]
    if (core_path(workspace) / "Cargo.toml").is_file():
        return workspace
    if (core_path(PACKAGED_SOURCES) / "Cargo.toml").is_file():
        return PACKAGED_SOURCES
    return tree_dir()


def core_path(source: Path) -> Path:
    """The `propaq-core` crate directory under a `source_dir()` result."""
    return source / "crates" / "core"


def python_path(source: Path) -> Path:
    """Shared bindings used by native and JIT extensions."""
    return source / "crates" / "python"


def surrogate_path(source: Path) -> Path:
    """The `propaq-surrogate` crate directory under a `source_dir()` result."""
    return source / "crates" / "surrogate"


def cache_root() -> Path:
    """Directory for generated crates and their compiled libraries."""
    env = os.environ.get("PROPAQ_CACHE_DIR")
    return Path(env) if env else Path.home() / ".cache" / "propaq" / "bases"


def core_stamp(source: Path) -> str:
    """SHA-256 of the core sources. A change of core invalidates cached builds."""
    return _tree_stamp(core_path(source))


def _tree_stamp(root: Path) -> str:
    """SHA-256 of the Rust sources of one crate."""
    h = hashlib.sha256()
    for p in sorted([root / "Cargo.toml", *root.joinpath("src").rglob("*.rs")]):
        h.update(p.relative_to(root).as_posix().encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def import_extension(so_path: Path, name: str):
    """Import a built extension module by path."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, so_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load compiled basis {name!r} from {so_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return mod


def build_environment():
    """Use host CPU instructions for JIT builds unless flags were supplied."""
    env = dict(os.environ, PYO3_PYTHON=sys.executable, CARGO_INCREMENTAL="0")
    if "RUSTFLAGS" not in env and "CARGO_ENCODED_RUSTFLAGS" not in env:
        env["RUSTFLAGS"] = "-C target-cpu=native"
    return env


def build_settings(env=None):
    """Cache identity of code generation settings and the host ABI."""
    env = build_environment() if env is None else env
    values = {
        key: value
        for key, value in env.items()
        if key in {"RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "PYO3_PYTHON"}
        or key.startswith("CARGO_PROFILE_RELEASE_")
    }
    values["python"] = sys.implementation.cache_tag
    values["platform"] = sys.platform + "-" + platform.machine()
    cpu = Path("/proc/cpuinfo")
    if cpu.is_file():
        values["cpu"] = "\n".join(
            line
            for line in cpu.read_text().split("\n\n", 1)[0].splitlines()
            if line.partition(":")[0].strip().lower() in {"model name", "flags", "features"}
        )
    return json.dumps(values, sort_keys=True)


def cargo_command():
    """Keep JIT compilation inside an existing process-group guard when present."""
    cargo = shutil.which("cargo")
    if cargo is None:
        raise BuildUnavailable("compiling a basis requires cargo")
    command = [cargo, "build", "--release", "-j", "1"]
    if os.environ.get("PROPAQ_GUARDED_GROUP") != str(os.getpgrp()):
        command = [sys.executable, str(Path(__file__).with_name("guard.py")), "--", *command]
    return command


def build(basis, *, surrogate=False, clifford_frame=False, generic=False):
    """Compile a basis against the shared Rust backend, under a memory guard."""
    from ..bases import Majorana, Pauli

    algebra = compile_basis(basis)
    from propaq.compiler.codegen.symbolic import emit_symbolic, validate_symbolic

    if not isinstance(generic, bool):
        raise TypeError("generic must be a boolean")
    if generic and clifford_frame:
        raise ValueError("generic symbolic actions cannot use a Clifford frame")
    if generic and not surrogate:
        raise ValueError("generic compilation requires surrogate=True")
    general = surrogate and (generic or analyze_rotation(algebra) is None)
    if general:
        validate_symbolic(algebra)
    if clifford_frame and analyze_rotation(algebra) is None:
        raise ValueError("this basis needs a real two-branch XOR rotation for tableau compilation")
    if clifford_frame and not algebra.clifford_frame:
        raise ValueError("this basis does not declare the clifford_frame capability")
    suffix = "g" if general else "s" if surrogate else "f" if clifford_frame else ""
    name = f"propaq_basis_{algebra.digest[:16]}{suffix}"
    if name in sys.modules:
        return sys.modules[name]
    source = source_dir()
    root = cache_root() / "actions" / (algebra.digest[:16] + suffix)
    root.mkdir(parents=True, exist_ok=True)
    features = '["surrogate"]' if surrogate else "[]"
    dependency = f'propaq-python = {{ path = "{python_path(source).as_posix()}", default-features = false, features = {features} }}\n'
    manifest = f'''[package]
name = "{name}"
version = "0.0.0"
edition = "2021"

[lib]
name = "{name}"
crate-type = ["cdylib"]

[dependencies]
{dependency}propaq-core = {{ path = "{core_path(source).as_posix()}" }}
num-complex = "0.4"
pyo3 = {{ version = "0.27", features = ["num-complex", "extension-module"] }}
pyo3-stub-gen = "0.23"

[workspace]

[profile.release]
opt-level = 3
codegen-units = 4
'''
    registration = (
        """
propaq_python::define_raw_surrogate! { codec: Codec, termsum: TermSum, }
"""
        if surrogate
        else ""
    )
    if general:
        registration = "propaq_python::define_raw_action_surrogate! { codec: Codec, }\n"
    extra = "    extra: [register_surrogate]," if surrogate else ""
    implementation = (
        "SymbolicAction" if general else "Rotation" if surrogate or clifford_frame else "Compiled"
    )
    code = (
        emit_rust(
            algebra,
            basis_kind="Pauli" if basis is Pauli else "Majorana" if basis is Majorana else "Custom",
        )
        + (emit_symbolic(algebra) if general else "")
        + registration
        + f"""
propaq_python::define_raw_basis_module! {{
    module: {name},
    algebra: {implementation},
    bits_per_unit: {algebra.bits_per_unit},
    coeff: propaq_python::codec::Cx,
{extra}
}}
"""
    )
    lock_source = source / "Cargo.lock"
    lock_text = lock_source.read_text() if lock_source.is_file() else ""
    build_flags = build_settings()
    stamp = hashlib.sha256(
        (
            manifest
            + code
            + core_stamp(source)
            + _tree_stamp(python_path(source))
            + lock_text
            + build_flags
            + (_tree_stamp(surrogate_path(source)) if surrogate else "")
        ).encode()
    ).hexdigest()
    library = root / f"{name}.so"
    stamp_file = root / "build.stamp"
    with (root / "build.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not library.is_file() or not stamp_file.is_file() or stamp_file.read_text() != stamp:
            (root / "src").mkdir(exist_ok=True)
            (root / "Cargo.toml").write_text(manifest)
            (root / "src" / "lib.rs").write_text(code)
            (root / "algebra.json").write_text(algebra.to_json())
            if lock_source.is_file():
                shutil.copyfile(lock_source, root / "Cargo.lock")
            target = Path(os.environ.get("CARGO_TARGET_DIR", cache_root() / "actions" / "target"))
            env = dict(
                build_environment(),
                CARGO_TARGET_DIR=str(target),
                CARGO_BUILD_JOBS="1",
                CARGO_INCREMENTAL="0",
                PYO3_PYTHON=sys.executable,
            )
            run = subprocess.run(cargo_command(), cwd=root, env=env, capture_output=True, text=True)
            (root / "build.log").write_text(run.stderr + run.stdout)
            if run.returncode:
                raise RuntimeError(
                    f"basis compilation failed:\n{run.stderr[-10000:]}\n{run.stdout[-1000:]}"
                )
            pending = library.with_suffix(".so.tmp")
            shutil.copyfile(target / "release" / f"lib{name}.so", pending)
            os.replace(pending, library)
            stamp_file.write_text(stamp)
    return import_extension(library, name)
