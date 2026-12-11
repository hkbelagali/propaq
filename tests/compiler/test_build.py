"""Basis compilation uses LLVM without spawning a source toolchain."""

import subprocess

import pytest

from propaq import Pauli
from propaq.compiler.build import build_settings


class LocalBasis(Pauli):
    def adjoint(self):
        return self


def test_codegen_settings_identify_the_llvm_target():
    settings = build_settings()
    assert settings["pipeline"].startswith("llvm-")
    assert settings["llvm"]
    assert settings["triple"] and settings["cpu"]
    assert settings["optimization"] == 3


def test_basis_compiles_without_an_external_toolchain(monkeypatch):
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: pytest.fail("basis compilation spawned a process"),
    )
    module = LocalBasis.compile()
    program = module.program(1)
    assert program.action_address
    assert program.word_count == 1
    assert "define" in program.module_ir


def test_compiled_module_is_cached_but_specializes_system_width():
    module = Pauli.compile()
    assert Pauli.compile() is module
    first, second = module.program(1), module.program(65)
    assert module.program(1) is first
    assert first is not second
    assert first.fingerprint != second.fingerprint
    assert first.word_count == 1 and second.word_count == 4
    assert first.n_units == 1 and second.n_units == 65
