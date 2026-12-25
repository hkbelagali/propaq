"""
Basis compilation uses LLVM without spawning a source toolchain.
"""

import subprocess

import pytest

from propaq import Majorana, Pauli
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


def test_warm_build_skips_tracing_analysis_and_hashing(monkeypatch):
    import propaq.compiler.build as compiler

    module = LocalBasis.compile()
    for name in ("compile_basis", "analyze_rotation", "stable_digest"):
        monkeypatch.setattr(compiler, name, lambda *args: pytest.fail("warm build retraced"))
    assert LocalBasis.compile() is module
    with pytest.raises(TypeError):
        compiler.build(LocalBasis, surrogate=1)


def test_build_reuses_the_first_trace(monkeypatch):
    import propaq.compiler.build as compiler

    class Once(Pauli):
        pass

    original = compiler.compile_basis
    calls = []

    def trace(basis):
        calls.append(basis)
        return original(basis)

    monkeypatch.setattr(compiler, "compile_basis", trace)
    module = Once.compile()
    assert module.algebra is not None
    assert Once.compile() is module
    assert calls == [Once]


def test_cached_build_invalidates_when_an_inherited_method_changes(monkeypatch):
    class Parent(Pauli):
        pass

    class Child(Parent):
        pass

    before = Child.compile()
    monkeypatch.setattr(Parent, "weight", Majorana.weight)
    assert Child.compile() is not before


@pytest.mark.parametrize("symbolic", [False, True])
def test_backend_releases_native_owner_without_cyclic_gc(monkeypatch, symbolic):
    import gc
    import weakref

    import propaq.compiler.runtime as runtime

    created = []

    class Native:
        def __init__(self, **options):
            created.append(weakref.ref(self))

    monkeypatch.setattr(runtime._rust_core, "RuntimePropagator", Native)
    module = Pauli.compile()
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        backend = module._propagator(symbolic=symbolic)
        assert created[-1]() is not None
        del backend
        assert created[-1]() is None, "backend kept its native owner until cyclic GC"
    finally:
        if was_enabled:
            gc.enable()


def test_module_factories_are_reused():
    module = Pauli.compile()
    for name in ("TermSum", "Propagator", "SurrogatePropagator", "TermStreamer"):
        assert getattr(module, name) is getattr(module, name)
    with pytest.raises(TypeError):
        module.Propagator(unknown_option=True)
