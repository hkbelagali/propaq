"""Source selection, packaged crate layout, and the built-in IR hashes in term_io.rs."""

import re
from pathlib import Path

import pytest

build = pytest.importorskip("propaq.compiler.build")

REPO = Path(__file__).resolve().parents[2]
HAVE_TREE = (REPO / "crates" / "core" / "Cargo.toml").is_file()
needs_tree = pytest.mark.skipif(not HAVE_TREE, reason="no source tree")


def test_source_dir_prefers_env(monkeypatch, tmp_path):
    (tmp_path / "crates" / "core").mkdir(parents=True)
    (tmp_path / "crates" / "core" / "Cargo.toml").write_text("")
    monkeypatch.setenv("PROPAQ_SOURCE_DIR", str(tmp_path))
    assert build.source_dir() == tmp_path
    assert build.core_path(tmp_path) == tmp_path / "crates" / "core"


@needs_tree
def test_checkout_uses_workspace_sources(monkeypatch):
    monkeypatch.delenv("PROPAQ_SOURCE_DIR", raising=False)
    assert build.source_dir() == REPO
    assert build.core_path(REPO) == REPO / "crates" / "core"


def test_packaged_sources_work_without_checkout(monkeypatch, tmp_path):
    root = tmp_path / "rust_sources"
    (root / "crates" / "core").mkdir(parents=True)
    (root / "crates" / "core" / "Cargo.toml").write_text("")
    monkeypatch.delenv("PROPAQ_SOURCE_DIR", raising=False)
    monkeypatch.setattr(build, "PACKAGED_SOURCES", root)
    monkeypatch.setattr(build, "__file__", str(tmp_path / "package/propaq/compiler/build.py"))
    assert build.source_dir() == root
    assert build.surrogate_path(root) == root / "crates" / "surrogate"


@needs_tree
def test_intrinsic_hashes_in_term_io_match_the_programs():
    from propaq import Majorana, Pauli

    text = (REPO / "crates" / "core" / "src" / "io" / "intrinsic_hashes.rs").read_text()
    table = dict(re.findall(r'\("([0-9a-f]{16})", BasisKind::(\w+)\)', text))
    want = {"8c78739211713c67": "Pauli", "47024e944beb662a": "Majorana"}
    want.update({Pauli.ir().digest[:16]: "Pauli", Majorana.ir().digest[:16]: "Majorana"})
    assert table == want


@needs_tree
def test_checkout_ignores_a_staged_bundle(monkeypatch, tmp_path):
    staged = tmp_path / "rust_sources"
    (staged / "crates/core").mkdir(parents=True)
    (staged / "crates/core/Cargo.toml").write_text("")
    monkeypatch.delenv("PROPAQ_SOURCE_DIR", raising=False)
    monkeypatch.setattr(build, "PACKAGED_SOURCES", staged)
    assert build.source_dir() == REPO


@needs_tree
def test_native_algebras_are_generated_from_the_public_basis_definitions():
    from propaq.compiler.regen import generate

    for name, code in generate().items():
        assert (REPO / name).read_text() == code, f"regenerate {name} with propaq.compiler.regen"


@needs_tree
@pytest.mark.parametrize("crate", ["core", "bases", "surrogate", "hybrid"])
def test_runtime_dependencies_do_not_cross_the_python_boundary(crate):
    import tomllib

    pending = [REPO / "crates" / crate]
    visited = set()
    while pending:
        source = pending.pop().resolve()
        if source in visited:
            continue
        visited.add(source)
        manifest = tomllib.loads((source / "Cargo.toml").read_text())
        dependencies = manifest.get("dependencies", {})
        assert not {"pyo3", "pyo3-stub-gen", "numpy", "propaq-python"} & dependencies.keys()
        pending.extend(
            source / dependency["path"]
            for dependency in dependencies.values()
            if isinstance(dependency, dict) and "path" in dependency
        )
