"""
Check example discovery, published notebook paths, and isolated run outputs.
"""

import base64
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import check_notebooks, run_examples


def test_fluid_tutorial_embeds_the_exact_homepage_clips():
    root = Path(__file__).resolve().parents[1]
    notebook = json.loads(
        (root / "examples/bases_and_states/12_mean_field_quantum_fluid.ipynb").read_text()
    )
    assert all(
        cell["execution_count"] is not None
        for cell in notebook["cells"]
        if cell["cell_type"] == "code" and "hide_output" not in cell["metadata"].get("tags", [])
    )
    media = root / "docs/assets/media"
    settings = json.loads((media / "quantum-fluid.json").read_text())
    payloads = [
        payload
        for cell in notebook["cells"]
        for output in cell.get("outputs", [])
        for payload in re.findall(
            r'src="data:video/mp4;base64,([A-Za-z0-9+/=]+)"',
            "".join(output.get("data", {}).get("text/html", [])),
        )
    ]

    assert len(payloads) == 2
    embedded_hashes = {
        hashlib.sha256(base64.b64decode(payload, validate=True)).hexdigest() for payload in payloads
    }
    for video in settings["videos"].values():
        actual_hash = hashlib.sha256((media / video["file"]).read_bytes()).hexdigest()
        assert actual_hash == video["sha256"]
        assert actual_hash in embedded_hashes


@pytest.fixture
def docs_hooks():
    pytest.importorskip("mkdocs")
    from scripts import mkdocs_hooks

    yield mkdocs_hooks
    mkdocs_hooks.on_post_build({})


def write_notebook(path: Path, source: str = "answer = 42") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "nbformat": 4,
                "nbformat_minor": 5,
                "metadata": {"widgets": {"state": {}}, "kernelspec": {"name": "python3"}},
                "cells": [
                    {
                        "id": "example-cell",
                        "cell_type": "code",
                        "metadata": {},
                        "source": source,
                        "execution_count": 1,
                        "outputs": [{"output_type": "stream", "name": "stdout", "text": "42\n"}],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )


def test_staging_retains_published_paths_across_topics(tmp_path, monkeypatch, docs_hooks):
    notebook_plugin = pytest.importorskip("mkdocs_jupyter.plugin")
    from mkdocs.config.defaults import MkDocsConfig
    from mkdocs.plugins import PluginCollection
    from mkdocs.structure.files import File, Files

    first = tmp_path / "examples/propagation/01_first.ipynb"
    second = tmp_path / "examples/extrapolation/07_cutoff.ipynb"
    write_notebook(first)
    write_notebook(second)
    source_bytes = first.read_bytes()
    published = tmp_path / "docs/examples/usage"
    published.mkdir(parents=True)
    (published / "stale.ipynb").write_text("{}")
    monkeypatch.setattr(docs_hooks, "REPO_ROOT", tmp_path)
    config = MkDocsConfig()
    config.docs_dir = str(tmp_path / "docs")
    config.site_dir = str(tmp_path / "site")
    config.plugins = PluginCollection()
    files = Files([File("examples/usage/stale.ipynb", config.docs_dir, config.site_dir, True)])

    docs_hooks.on_pre_build(config)
    files = docs_hooks.on_files(files, config)

    assert set(files.src_uris) == {f"examples/usage/{first.name}", f"examples/usage/{second.name}"}
    staged_file = files.get_file_from_path(f"examples/usage/{first.name}")
    staged_file = notebook_plugin.NotebookFile(
        staged_file, use_directory_urls=True, site_dir=config.site_dir
    )
    staged = json.loads(staged_file.content_bytes)
    original = json.loads(source_bytes)
    assert "widgets" not in staged["metadata"]
    assert staged["cells"] == original["cells"]
    assert first.read_bytes() == source_bytes
    temporary = Path(staged_file.abs_src_path)
    docs_hooks.on_post_build(config)
    assert not temporary.exists()


def test_tutorial_notebook_retains_the_background_methods_url(tmp_path, monkeypatch, docs_hooks):
    notebook_plugin = pytest.importorskip("mkdocs_jupyter.plugin")
    from mkdocs.config.defaults import MkDocsConfig
    from mkdocs.structure.files import Files

    source = tmp_path / "examples/bases_and_states/12_mean_field_quantum_fluid.ipynb"
    write_notebook(source)
    monkeypatch.setattr(docs_hooks, "REPO_ROOT", tmp_path)
    config = MkDocsConfig()
    config.docs_dir = str(tmp_path / "docs")
    config.site_dir = str(tmp_path / "site")

    docs_hooks.on_pre_build(config)
    files = docs_hooks.on_files(Files([]), config)

    assert set(files.src_uris) == {"tutorials/quantum-fluid.ipynb"}
    rendered = notebook_plugin.NotebookFile(
        files.get_file_from_path("tutorials/quantum-fluid.ipynb"),
        use_directory_urls=True,
        site_dir=config.site_dir,
    )
    assert rendered.url == "tutorials/quantum-fluid/"
    assert json.loads(rendered.content_bytes)["cells"][0]["source"] == "answer = 42"


def test_staging_rejects_colliding_urls_before_removing_files(tmp_path, monkeypatch, docs_hooks):
    write_notebook(tmp_path / "examples/propagation/example.ipynb")
    write_notebook(tmp_path / "examples/results/example.ipynb")
    published = tmp_path / "docs/examples/usage"
    published.mkdir(parents=True)
    existing = published / "existing.ipynb"
    existing.write_text("keep this output")
    monkeypatch.setattr(docs_hooks, "REPO_ROOT", tmp_path)

    with pytest.raises(ValueError, match="filenames must be unique"):
        docs_hooks.on_pre_build({"docs_dir": tmp_path / "docs"})

    assert existing.read_text() == "keep this output"


def test_notebook_math_uses_the_site_renderer(docs_hooks):
    page = SimpleNamespace(file=SimpleNamespace(src_uri="tutorials/quantum-fluid.ipynb"))
    setup = '<script type="text/x-mathjax-config">\nMathJax.Hub.Config({});\n</script>'
    retained = "<p>$$x^2$$</p><script>window.viewerReady = true;</script>"

    assert docs_hooks.on_page_content(setup + retained, page) == retained
    page.file.src_uri = "guide.md"
    assert docs_hooks.on_page_content(setup + retained, page) == setup + retained


def test_checker_discovers_notebooks_in_all_topics(tmp_path, monkeypatch, capsys):
    write_notebook(tmp_path / "examples/propagation/first.ipynb")
    write_notebook(tmp_path / "examples/results/streaming.ipynb")
    monkeypatch.setattr(check_notebooks, "REPO_ROOT", tmp_path)

    assert check_notebooks.main() == 0
    assert "checked 2 notebook(s)" in capsys.readouterr().out


def test_runner_discovers_scripts_and_notebooks_and_isolates_outputs(tmp_path, monkeypatch):
    notebook = tmp_path / "examples/propagation/first.ipynb"
    policy = tmp_path / "examples/truncation_and_noise/noise.py"
    write_notebook(notebook)
    policy.parent.mkdir(parents=True)
    policy.write_text("print('policy')")
    output = tmp_path / "target/examples"
    monkeypatch.setattr(run_examples, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_examples.py", "--output-dir", str(output)])
    if hasattr(run_examples.os, "sched_setaffinity"):
        monkeypatch.setattr(run_examples.os, "sched_setaffinity", lambda *_: None)
    calls = []

    def execute(command, *, cwd, env, stdout, stderr):
        calls.append((command, cwd))
        assert cwd.is_relative_to(output)
        assert env["PYTHONPATH"] == str(tmp_path)
        (cwd / "result.txt").write_text("generated output")
        stdout.write("passed\n")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(run_examples.subprocess, "run", execute)

    assert run_examples.main() == 0
    assert [Path(command[-1]) for command, _ in calls] == [notebook, policy]
    assert all((directory / "result.txt").is_file() for _, directory in calls)
    assert not list((tmp_path / "examples").rglob("result.txt"))
    assert (output / "examples/propagation/first.log").read_text() == "passed\n"


def test_notebook_cells_write_inside_the_output_directory(tmp_path, monkeypatch):
    pytest.importorskip("nbformat")
    pytest.importorskip("IPython")
    notebook = tmp_path / "examples/results/streaming.ipynb"
    write_notebook(notebook, "from pathlib import Path\nPath('result.txt').write_text('42')")
    original = notebook.read_bytes()
    output = tmp_path / "target/examples/results/streaming.ipynb"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", sys.path.copy())

    run_examples.notebook(notebook, output)

    assert (output.with_suffix("") / "result.txt").read_text() == "42"
    assert not (notebook.parent / "result.txt").exists()
    assert output.is_file()
    assert notebook.read_bytes() == original
