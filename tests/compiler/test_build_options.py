"""
Tests for build options, the module cache, and the shared compiler contracts.
"""

import ctypes
import dataclasses

import pytest

from propaq.bases import Majorana, Pauli
from propaq.compiler.build import build, build_module
from propaq.compiler.codegen.bitmask import DynamicBitMasks
from propaq.compiler.codegen.jit import jit_compile
from propaq.compiler.options import BuildOptions
from propaq.compiler.runtime import CompiledModule, _FileReaderFactory

ADD_ONE_IR = """
define i64 @add_one(i64 %x) {
entry:
  %y = add i64 %x, 1
  ret i64 %y
}
"""


def test_defaults_are_all_false():
    options = BuildOptions()
    assert (options.surrogate, options.clifford_frame) == (False, False)


def test_options_are_frozen_and_hashable():
    options = BuildOptions(surrogate=True)
    with pytest.raises(dataclasses.FrozenInstanceError):
        options.surrogate = False  # type: ignore[misc]
    assert hash(options) == hash(BuildOptions(surrogate=True))
    assert options != BuildOptions()


@pytest.mark.parametrize("field", ["surrogate", "clifford_frame"])
@pytest.mark.parametrize("value", [1, 0, None, "yes"])
def test_non_boolean_option_is_rejected(field, value):
    with pytest.raises(TypeError, match="booleans"):
        BuildOptions(**{field: value})


def test_replace_validates_the_derived_record():
    base = BuildOptions(surrogate=True)
    derived = dataclasses.replace(base, clifford_frame=True)
    assert derived == BuildOptions(surrogate=True, clifford_frame=True)
    assert base.clifford_frame is False
    with pytest.raises(TypeError, match="booleans"):
        dataclasses.replace(derived, surrogate=1)


@pytest.mark.parametrize("basis", [Pauli, Majorana])
def test_keyword_build_matches_options_build(basis):
    assert build(basis) is build_module(basis, BuildOptions())
    assert build(basis, surrogate=True) is build_module(basis, BuildOptions(surrogate=True))
    assert build(basis) is not build(basis, surrogate=True)


def test_build_keeps_its_error_contract():
    with pytest.raises(TypeError, match="booleans"):
        build(Pauli, surrogate=1)


@pytest.mark.parametrize("factory", [BuildOptions, Pauli.compile, build, CompiledModule])
def test_retired_generic_switch_is_rejected(factory):
    args = (Pauli,) if factory in (build, CompiledModule) else ()
    with pytest.raises(TypeError, match="generic"):
        factory(*args, generic=True)


@pytest.mark.parametrize(
    "options, error, message",
    [
        ({"surrogate": 1}, TypeError, "booleans"),
        ({"clifford_frame": 1}, TypeError, "booleans"),
    ],
)
def test_direct_module_constructor_rejects_invalid_options(options, error, message):
    with pytest.raises(error, match=message):
        CompiledModule(Pauli, **options)


def test_incomplete_file_reader_factory_cannot_be_created():
    class Incomplete(_FileReaderFactory):
        pass

    with pytest.raises(TypeError, match="abstract"):
        Incomplete(build(Pauli))  # type: ignore[abstract]


@pytest.mark.parametrize("basis", [Pauli, Majorana])
def test_module_identity_string_has_the_documented_form(basis):
    module = build(basis)
    assert module.file_identity == f"{module.kind}:{module.bits_per_unit}:{module.source_hash[:16]}"


def test_bitmask_mixin_requires_the_runtime_api_hook():
    class Incomplete(DynamicBitMasks):
        pass

    with pytest.raises(TypeError, match="_api_call"):
        Incomplete()  # type: ignore[abstract]


def test_jit_compile_returns_callable_machine_code():
    jit = jit_compile(ADD_ONE_IR)
    address = jit.engine.get_function_address("add_one")
    function = ctypes.CFUNCTYPE(ctypes.c_int64, ctypes.c_int64)(address)
    assert function(41) == 42


def test_jit_compile_rejects_invalid_ir():
    with pytest.raises(RuntimeError):
        jit_compile("define i64 @broken(")
