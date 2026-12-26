"""
Provide the MkDocs build hooks for propaq.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from mkdocs.plugins import event_priority
from mkdocs.structure.files import File, Files

log = logging.getLogger("mkdocs.hooks.propaq")

REPO_ROOT = Path(__file__).resolve().parent.parent

#: Source notebook roots mapped to published directories relative to ``docs/``.
NOTEBOOK_SOURCES: dict[str, str] = {"examples": "examples/usage"}

#: Published paths for notebooks that have a tutorial URL.
NOTEBOOK_PAGES: dict[str, str] = {
    "examples/bases_and_states/12_mean_field_quantum_fluid.ipynb": "tutorials/quantum-fluid.ipynb",
}

STRIPPED_METADATA = ("widgets", "vscode")
_staging: TemporaryDirectory[str] | None = None
_staged_notebooks: dict[str, Path] = {}


def _staged_bytes(src: Path) -> bytes:
    """
    Return notebook content without editor and widget metadata.
    """
    nb: dict[str, Any] = json.loads(src.read_text(encoding="utf-8"))
    metadata = nb.get("metadata")
    if isinstance(metadata, dict):
        for key in STRIPPED_METADATA:
            metadata.pop(key, None)
    return (json.dumps(nb, indent=1, ensure_ascii=False) + "\n").encode("utf-8")


def _cleanup() -> None:
    global _staging
    if _staging is not None:
        _staging.cleanup()
        _staging = None
    _staged_notebooks.clear()


def on_pre_build(config: Any, **kwargs: Any) -> None:
    """
    Prepare temporary notebook copies with stable published paths.

    Args:
        config: The MkDocs configuration.
        **kwargs: Other hook arguments, which this hook ignores.

    Raises:
        ValueError: If two notebooks have the same published path.
        FileNotFoundError: If a configured source directory is missing.
        json.JSONDecodeError: If a source notebook is not valid JSON.
    """
    global _staging
    notebooks: dict[str, Path] = {}
    for src_rel, dest_rel in NOTEBOOK_SOURCES.items():
        src_dir = REPO_ROOT / src_rel
        if not src_dir.is_dir():
            raise FileNotFoundError(f"notebook source {src_dir} does not exist")
        for notebook in sorted(src_dir.rglob("*.ipynb")):
            published = NOTEBOOK_PAGES.get(
                notebook.relative_to(REPO_ROOT).as_posix(),
                (Path(dest_rel) / notebook.name).as_posix(),
            )
            if published in notebooks:
                raise ValueError("notebook filenames must be unique in a published directory")
            notebooks[published] = notebook

    _cleanup()
    _staging = TemporaryDirectory(prefix="propaq-docs-notebooks-")
    for published, source in notebooks.items():
        staged = Path(_staging.name) / published
        staged.parent.mkdir(parents=True, exist_ok=True)
        staged.write_bytes(_staged_bytes(source))
        _staged_notebooks[published] = staged
    log.info("prepared %d example notebook(s)", len(notebooks))


@event_priority(50)
def on_files(files: Files, config: Any, **kwargs: Any) -> Files:
    """
    Register notebook copies before the notebook renderer processes files.

    Args:
        files: The source files collected by MkDocs.
        config: The MkDocs configuration.
        **kwargs: Other hook arguments, which this hook ignores.

    Returns:
        Files with each notebook registered at its published URL.
    """
    prefixes = tuple(f"{destination}/" for destination in NOTEBOOK_SOURCES.values())
    for file in list(files):
        if file.src_uri in _staged_notebooks or (
            file.src_uri.startswith(prefixes) and file.src_uri.endswith(".ipynb")
        ):
            files.remove(file)
    if _staging is None:
        raise RuntimeError("notebook staging must run before file registration")
    for published in _staged_notebooks:
        # The notebook renderer derives physical paths from src_dir and src_uri.
        files.append(File(published, _staging.name, config.site_dir, config.use_directory_urls))
    return files


def on_page_content(html: str, page: Any, **kwargs: Any) -> str:
    """
    Use the site MathJax configuration for rendered notebooks.

    Args:
        html: The rendered page content.
        page: The current documentation page.
        **kwargs: Other hook arguments, which this hook ignores.

    Returns:
        Notebook HTML without the MathJax 2 setup script.
    """
    if not page.file.src_uri.endswith(".ipynb"):
        return html
    return re.sub(r'<script type="text/x-mathjax-config">.*?</script>', "", html, flags=re.DOTALL)


def on_post_build(config: Any, **kwargs: Any) -> None:
    """
    Release temporary notebooks after the site build.

    Args:
        config: The MkDocs configuration.
        **kwargs: Other hook arguments, which this hook ignores.
    """
    _cleanup()


def on_build_error(error: Exception, **kwargs: Any) -> None:
    """
    Release temporary notebooks when a site build fails.

    Args:
        error: The build error reported by MkDocs.
        **kwargs: Other hook arguments, which this hook ignores.
    """
    _cleanup()
