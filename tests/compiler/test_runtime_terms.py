"""
Bulk runtime storage preserves incremental coefficient and key semantics.
"""

import pytest

from propaq import _rust_core


@pytest.mark.parametrize("dtype", ["float32", "float64", "complex128"])
@pytest.mark.parametrize("units", [2, 65])
def test_mapping_constructor_matches_incremental_storage(dtype, units):
    values = [0.0, 1 / 3, -1 / 7, 1e-30]
    if dtype == "complex128":
        values = [complex(value, value / 3) for value in values]
    mapping = {_rust_core.Term([key], units): value for key, value in enumerate(values)}
    if units == 65:
        mapping[_rust_core.Term([0, 0, 1], units)] = 0.25
    bulk = _rust_core.RuntimeTermSum(mapping, bits_per_unit=2, dtype=dtype)
    incremental = _rust_core.RuntimeTermSum(bits_per_unit=2, dtype=dtype)
    for key, value in mapping.items():
        incremental.add(key, value)
    assert bulk.n_units == incremental.n_units == units
    assert bulk.dtype == incremental.dtype == dtype
    assert bulk.items() == incremental.items()
    key = _rust_core.Term([1, 0], units)
    bulk.add(key, 0.25)
    incremental.add(key, 0.25)
    assert bulk.items() == incremental.items()


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_mapping_constructor_rejects_imaginary_real_storage(dtype):
    with pytest.raises(ValueError, match="imaginary"):
        _rust_core.RuntimeTermSum({_rust_core.Term([1], 2): 0.5j}, bits_per_unit=2, dtype=dtype)


def test_mapping_constructor_validates_keys_and_system_size():
    with pytest.raises(ValueError, match="same n_units"):
        _rust_core.RuntimeTermSum(
            {_rust_core.Term([1], 2): 1, _rust_core.Term([2], 3): 2}, bits_per_unit=2
        )
    with pytest.raises(ValueError, match="basis width"):
        _rust_core.RuntimeTermSum({_rust_core.Term([16], 2): 1}, bits_per_unit=2)
    empty = _rust_core.RuntimeTermSum({}, bits_per_unit=2)
    assert len(empty) == 0
    assert empty.n_units == 0


def test_mapping_constructor_preserves_canonical_dictionary_keys():
    short = _rust_core.Term([1], 65)
    padded = _rust_core.Term([1, 0, 0], 65)
    mapping = {short: 1.0, padded: 2.0}
    bulk = _rust_core.RuntimeTermSum(mapping, bits_per_unit=2)
    assert len(bulk) == 1
    assert bulk[short] == 2.0
