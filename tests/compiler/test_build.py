"""Cargo subprocesses stay within the configured resource budget."""

import os
import sys
from importlib.machinery import ModuleSpec

import pytest

from propaq.compiler import build
from propaq.compiler.build import build_environment, build_settings


def test_codegen_settings_invalidate_the_library_cache():
    settings = {"RUSTFLAGS": "-C target-cpu=native", "CARGO_PROFILE_RELEASE_LTO": "false"}
    original = build_settings(settings)
    assert build_settings(dict(reversed(list(settings.items())))) == original
    assert build_settings(dict(settings, RUSTFLAGS="")) != original
    assert build_settings(dict(settings, CARGO_PROFILE_RELEASE_LTO="thin")) != original


def test_explicit_codegen_flags_override_host_defaults(monkeypatch):
    monkeypatch.delenv("RUSTFLAGS", raising=False)
    monkeypatch.delenv("CARGO_ENCODED_RUSTFLAGS", raising=False)
    assert build_environment()["RUSTFLAGS"] == "-C target-cpu=native"
    monkeypatch.setenv("RUSTFLAGS", "")
    assert build_environment()["RUSTFLAGS"] == ""


@pytest.mark.parametrize("guarded", [False, True])
def test_jit_compilation_stays_within_one_guard_and_one_cargo_job(monkeypatch, guarded):
    monkeypatch.setattr(build.shutil, "which", lambda _: "/usr/bin/cargo")
    monkeypatch.setenv("CARGO_BUILD_JOBS", "16")
    monkeypatch.delenv("PROPAQ_GUARDED_GROUP", raising=False)
    if guarded:
        monkeypatch.setenv("PROPAQ_GUARDED_GROUP", str(os.getpgrp()))
    command = build.cargo_command()
    assert command[-5:] == ["/usr/bin/cargo", "build", "--release", "-j", "1"]
    assert any(argument.endswith("guard.py") for argument in command) is not guarded


def test_failed_extension_import_can_be_retried(monkeypatch, tmp_path):
    class Loader:
        fail = True

        def create_module(self, spec):
            return None

        def exec_module(self, module):
            if self.fail:
                raise ImportError("initialization failed")
            module.ready = True

    name = "propaq_test_extension_retry"
    loader = Loader()
    spec = ModuleSpec(name, loader)
    monkeypatch.setattr(build.importlib.util, "spec_from_file_location", lambda *args: spec)
    with pytest.raises(ImportError, match="initialization failed"):
        build.import_extension(tmp_path / "extension.so", name)
    assert name not in sys.modules
    loader.fail = False
    try:
        assert build.import_extension(tmp_path / "extension.so", name).ready
    finally:
        sys.modules.pop(name, None)


@pytest.mark.parametrize("spec", [None, ModuleSpec("invalid", None)])
def test_invalid_extension_spec_is_rejected(monkeypatch, tmp_path, spec):
    monkeypatch.setattr(build.importlib.util, "spec_from_file_location", lambda *args: spec)
    with pytest.raises(ImportError, match="cannot load compiled basis"):
        build.import_extension(tmp_path / "extension.so", "invalid")
