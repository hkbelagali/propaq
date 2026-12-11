"""Runtime identities and crate dependency boundaries."""

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
HAVE_TREE = (REPO / "crates" / "core" / "Cargo.toml").is_file()
needs_tree = pytest.mark.skipif(not HAVE_TREE, reason="no source tree")


@needs_tree
def test_intrinsic_hashes_in_term_io_match_the_programs():
    from propaq import Majorana, Pauli
    from propaq.compiler.dialects import stable_digest

    text = (REPO / "crates" / "core" / "src" / "io" / "intrinsic_hashes.rs").read_text()
    table = dict(re.findall(r'\("([0-9a-f]{16})", BasisKind::(\w+)\)', text))
    want = {"8c78739211713c67": "Pauli", "47024e944beb662a": "Majorana"}
    want.update({"8c65fd0bdd1ef012": "Pauli", "1e718743a965dad9": "Majorana"})
    want.update(
        {stable_digest(Pauli.ir())[:16]: "Pauli", stable_digest(Majorana.ir())[:16]: "Majorana"}
    )
    assert table == want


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
