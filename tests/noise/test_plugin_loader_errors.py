"""Error paths of the shared native plugin loader.

Each test builds a tiny C library in a temporary directory. The library
omits or changes one part of the plugin ABI. The tests check the Python
exception type and message for the noise and the truncator families.
"""

import ctypes
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from propaq import Pauli, Propagator
from propaq.noise.native import NativeNoiseModel
from propaq.truncation import NativeTruncator

pytestmark = pytest.mark.skipif(
    shutil.which("cc") is None or sys.platform == "win32",
    reason="needs a C compiler to build the fixture libraries",
)

# Compiler definitions switch each export of the fixture on or off.
NOISE_BODY = r"""
static uint32_t create_calls = 0;
uint32_t probe_create_calls(void) { return create_calls; }
#ifdef WITH_ABI
uint32_t propaq_noise_abi_version(void) { return ABI_VERSION; }
#endif
#ifdef WITH_ENTRY
double propaq_noise_factor(void *ctx, uint32_t basis_kind, const uint64_t *words,
                           size_t n_words, uint32_t n_units, uint32_t weight,
                           uint32_t layer_index, uint32_t n_layers) {
    (void)ctx; (void)basis_kind; (void)words; (void)n_words; (void)n_units;
    (void)weight; (void)layer_index; (void)n_layers;
    return 1.0;
}
#endif
#ifdef WITH_CREATE
void *propaq_noise_create(const char *config) {
    (void)config;
    ++create_calls;
    return NULL;
}
#endif
#ifdef WITH_DESTROY
void propaq_noise_destroy(void *ctx) { (void)ctx; }
#endif
"""

TRUNCATOR_BODY = r"""
static uint32_t create_calls = 0;
uint32_t probe_create_calls(void) { return create_calls; }
#ifdef WITH_ABI
uint32_t propaq_truncator_abi_version(void) { return ABI_VERSION; }
#endif
#ifdef WITH_ENTRY
int32_t propaq_truncator_keep(void *ctx, uint32_t basis_kind, const uint64_t *words,
                              size_t n_words, uint32_t n_units, uint32_t weight,
                              double magnitude, uint32_t layer_index, uint32_t n_layers) {
    (void)ctx; (void)basis_kind; (void)words; (void)n_words; (void)n_units;
    (void)weight; (void)magnitude; (void)layer_index; (void)n_layers;
    return 1;
}
#endif
#ifdef WITH_CREATE
void *propaq_truncator_create(const char *config) {
    (void)config;
    ++create_calls;
    return NULL;
}
#endif
#ifdef WITH_DESTROY
void propaq_truncator_destroy(void *ctx) { (void)ctx; }
#endif
"""

HEADER = "#include <stddef.h>\n#include <stdint.h>\n"

FAMILIES = {
    "noise": (NativeNoiseModel, NOISE_BODY, "propaq_noise_", "factor"),
    "truncator": (NativeTruncator, TRUNCATOR_BODY, "propaq_truncator_", "keep"),
}

Build = Callable[..., str]


@pytest.fixture
def build_fixture(tmp_path: Path) -> Build:
    """Return a function that compiles one fixture library and gives its path."""

    def build(family: str, *definitions: str, abi_version: int = 1) -> str:
        body = FAMILIES[family][1]
        source = tmp_path / f"{family}_{'_'.join(definitions) or 'empty'}.c"
        source.write_text(HEADER + body)
        output = source.with_suffix(".so")
        flags = [f"-D{name}" for name in definitions] + [f"-DABI_VERSION={abi_version}u"]
        subprocess.run(
            ["cc", "-shared", "-fPIC", "-O0", *flags, "-o", str(output), str(source)],
            check=True,
        )
        return str(output)

    return build


@pytest.fixture(params=sorted(FAMILIES))
def family(request: pytest.FixtureRequest) -> str:
    """Run each test once for the noise family and once for the truncator family."""
    return str(request.param)


def test_a_complete_plugin_loads(build_fixture: Build, family: str) -> None:
    loader = FAMILIES[family][0]
    path = build_fixture(family, "WITH_ABI", "WITH_ENTRY")
    assert loader(path).abi_version == 1


def test_direct_plugin_calls_accept_the_compiled_custom_basis_kind(
    build_fixture: Build, family: str
) -> None:
    loader = FAMILIES[family][0]
    model = loader(build_fixture(family, "WITH_ABI", "WITH_ENTRY"))
    if family == "noise":
        assert model.factor_term(2, [1], 1, 1) == 1.0
        with pytest.raises(ValueError, match="basis_kind"):
            model.factor_term(3, [1], 1, 1)
    else:
        assert model.keep_term(2, [1], 1, 1, 1.0)
        with pytest.raises(ValueError, match="basis_kind"):
            model.keep_term(3, [1], 1, 1, 1.0)


def test_a_missing_library_raises_os_error(tmp_path: Path, family: str) -> None:
    loader = FAMILIES[family][0]
    missing = str(tmp_path / "absent.so")
    with pytest.raises(OSError, match=re.escape(f"failed to load {family} plugin '{missing}'")):
        loader(missing)


def test_a_missing_abi_symbol_raises_value_error(build_fixture: Build, family: str) -> None:
    loader, _, prefix, _ = FAMILIES[family]
    path = build_fixture(family, "WITH_ENTRY")
    expected = f"{family} plugin '{path}' does not export {prefix}abi_version"
    with pytest.raises(ValueError, match=re.escape(expected)):
        loader(path)


def test_a_missing_entry_point_raises_value_error(build_fixture: Build, family: str) -> None:
    loader, _, prefix, entry = FAMILIES[family]
    path = build_fixture(family, "WITH_ABI")
    expected = f"{family} plugin '{path}' does not export {prefix}{entry}"
    with pytest.raises(ValueError, match=re.escape(expected)):
        loader(path)


def test_create_without_destroy_raises_value_error(build_fixture: Build, family: str) -> None:
    loader, _, prefix, _ = FAMILIES[family]
    path = build_fixture(family, "WITH_ABI", "WITH_ENTRY", "WITH_CREATE")
    expected = f"must export both {prefix}create and {prefix}destroy, or neither"
    with pytest.raises(ValueError, match=re.escape(expected)):
        loader(path)


def test_destroy_without_create_raises_value_error(build_fixture: Build, family: str) -> None:
    loader, _, prefix, _ = FAMILIES[family]
    path = build_fixture(family, "WITH_ABI", "WITH_ENTRY", "WITH_DESTROY")
    expected = f"must export both {prefix}create and {prefix}destroy, or neither"
    with pytest.raises(ValueError, match=re.escape(expected)):
        loader(path)


def test_create_and_destroy_together_load(build_fixture: Build, family: str) -> None:
    loader = FAMILIES[family][0]
    path = build_fixture(family, "WITH_ABI", "WITH_ENTRY", "WITH_CREATE", "WITH_DESTROY")
    assert loader(path).abi_version == 1


def test_propagator_reuses_the_supplied_plugin_context(build_fixture: Build, family: str) -> None:
    loader = FAMILIES[family][0]
    path = build_fixture(family, "WITH_ABI", "WITH_ENTRY", "WITH_CREATE", "WITH_DESTROY")
    library = ctypes.CDLL(path)
    library.probe_create_calls.restype = ctypes.c_uint32
    policy = loader(path)
    assert library.probe_create_calls() == 1

    keyword = "noise" if family == "noise" else "truncation"
    propagator = Propagator(basis=Pauli, n_threads=1, pin_threads=False, **{keyword: policy})
    assert library.probe_create_calls() == 1
    if family == "noise":
        propagator.set_noise(policy)
    else:
        propagator.set_truncation(policy)
    assert library.probe_create_calls() == 1


@pytest.mark.parametrize("version", [0, 2, 4_294_967_295])
def test_a_wrong_abi_version_raises_value_error(
    build_fixture: Build, family: str, version: int
) -> None:
    loader = FAMILIES[family][0]
    path = build_fixture(family, "WITH_ABI", "WITH_ENTRY", abi_version=version)
    expected = f"{family} plugin '{path}' targets ABI version {version}, expected 1"
    with pytest.raises(ValueError, match=re.escape(expected)):
        loader(path)
