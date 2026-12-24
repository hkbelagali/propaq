"""
Native term containers preserve a single declared system size.
"""

import pytest

from propaq.datatypes import (
    MajoranaMonomial,
    MajoranaTermStreamer,
    MajoranaTermSum,
    PauliString,
    PauliTermStreamer,
    PauliTermSum,
)


@pytest.fixture(params=["pauli", "majorana"])
def sized_terms(request):
    if request.param == "pauli":
        return (
            PauliTermSum,
            PauliTermStreamer,
            PauliString(1, 0, 1),
            PauliString(2, 0, 2),
        )
    return (
        MajoranaTermSum,
        MajoranaTermStreamer,
        MajoranaMonomial(3, 2),
        MajoranaMonomial(12, 4),
    )


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("operation", ["construct", "add", "assign", "merge", "stream"])
def test_native_sum_rejects_mixed_sizes(sized_terms, dtype, operation, tmp_path):
    sum_type, streamer_type, first, second = sized_terms
    terms = sum_type({first: 1.0}, dtype=dtype)
    before = dict(terms.items())
    with pytest.raises(ValueError, match="system size"):
        if operation == "construct":
            sum_type({first: 1.0, second: 2.0}, dtype=dtype)
        elif operation == "add":
            terms.add(second, 2.0)
        elif operation == "assign":
            terms[second] = 2.0
        elif operation == "merge":
            terms.merge(sum_type({second: 2.0}, dtype=dtype))
        else:
            path = str(tmp_path / "other-size.gz")
            sum_type({second: 2.0}, dtype=dtype).save(path)
            terms.merge_from_file(streamer_type.from_file(path))
    assert dict(terms.items()) == before


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_empty_native_sum_adopts_the_first_term_size(sized_terms, dtype):
    sum_type, _, _, second = sized_terms
    terms = sum_type(dtype=dtype)
    terms.add(second, 2.0)
    assert dict(terms.items()) == {second: 2.0}
