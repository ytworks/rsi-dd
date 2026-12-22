"""The output-container parser (pure Python: runs in the dev image too)."""
import pytest

from rsi.edit import testing as T
from rsi.edit.validate import EditRejected, parse_container

F32 = b"\x00\x00\x80\x3f"  # 1.0


def entry(shape, start, end, dtype="F32"):
    return {"dtype": dtype, "shape": list(shape), "data_offsets": [start, end]}


def rejected(raw):
    with pytest.raises(EditRejected) as e:
        parse_container(raw)
    assert e.value.reason == "malformed_container", str(e.value)


def test_parses_a_well_formed_container():
    raw = T.raw_container({"a": entry((1, 2), 0, 8), "b": entry((2, 1), 8, 16)}, F32 * 4)
    t = parse_container(raw)
    assert t["a"][0] == (1, 2) and bytes(t["b"][1]) == F32 * 2
    assert parse_container(T.raw_container({})) == {}


@pytest.mark.parametrize("raw", [
    b"", b"\x00" * 7,
    (10**6).to_bytes(8, "little") + b"{}",                       # header longer than the file
    (2**63).to_bytes(8, "little") + b"{}",
    T.raw_container(None, header_bytes=b"not json"),
    T.raw_container(None, header_bytes=b"\xff\xfe{}"),           # not UTF-8
    T.raw_container([1, 2]),                                     # header is not an object
    T.raw_container(None, header_bytes=b"[" * 100_000),          # nesting bomb
    T.raw_container(None, header_bytes=b'{"a": NaN}'),
    T.raw_container({"a": "x"}),
    T.raw_container({"a": entry((1, 1), 0, 4, "F64")}, F32),
    T.raw_container({"a": entry((1, 1), 0, 4, "BOOL")}, F32),
    T.raw_container({"a": {**entry((1, 1), 0, 4), "extra": 1}}, F32),
    T.raw_container({"a": {"dtype": "F32", "shape": [1, 1]}}, F32),
    T.raw_container({"a": entry((4,), 0, 16)}, F32 * 4),          # not 2-D
    T.raw_container({"a": entry((1, 1, 1), 0, 4)}, F32),
    T.raw_container({"a": entry((0, 4), 0, 0)}),                  # empty dimension
    T.raw_container({"a": entry((-1, -4), 0, 16)}, F32 * 4),
    T.raw_container({"a": entry((1.0, 1), 0, 4)}, F32),           # float dimension
    T.raw_container({"a": entry((True, 1), 0, 4)}, F32),          # bool is not an integer here
    T.raw_container({"a": entry((1, 1), 0, 8)}, F32 * 2),         # size does not match the shape
    T.raw_container({"a": entry((1, 1), 4, 8)}, F32 * 2),         # gap before the first tensor
    T.raw_container({"a": entry((1, 1), 0, 4)}, F32 * 2),         # trailing bytes
    T.raw_container({"a": entry((1, 1), 0, 4), "b": entry((1, 1), 0, 4)}, F32),       # overlapping ranges
    T.raw_container({"a": entry((1, 1), 0, 4), "b": entry((1, 1), 2, 6)}, F32 * 2),
    T.raw_container({"a": entry((1, 1), 8, 12)}, F32),            # beyond the data
    T.raw_container({"a": entry((1, 1), -4, 0)}, F32),
    T.raw_container({"a": entry((2**24, 2**24), 0, 4)}, F32),
    T.raw_container({"a": entry((1, 1), 0, 10**30)}, F32),
    T.raw_container({"a": {"dtype": "F32", "shape": [1, 1], "data_offsets": [0]}}, F32),
    T.raw_container({"a": {"dtype": "F32", "shape": [1, 1], "data_offsets": "04"}}, F32),
    T.raw_container(None, F32, header_bytes=b'{"a": {"dtype":"F32","shape":[1,1],"data_offsets":[0,4]}, '
                                            b'"a": {"dtype":"F32","shape":[1,1],"data_offsets":[0,4]}}'),  # duplicate key
])
def test_malformed_containers_are_rejected(raw):
    rejected(raw)


def test_header_and_tensor_count_limits():
    big = T.raw_container(None, header_bytes=b"{" + b" " * 2000 + b"}")
    with pytest.raises(EditRejected):
        parse_container(big, max_header_bytes=1000)
    assert parse_container(big, max_header_bytes=4000) == {}
    many = T.raw_container({f"t{i}": entry((1, 1), 4 * i, 4 * i + 4) for i in range(10)}, F32 * 10)
    assert len(parse_container(many)) == 10
    with pytest.raises(EditRejected):
        parse_container(many, max_tensors=9)


def test_a_pickle_or_npy_file_is_not_a_container():
    import pickle

    rejected(pickle.dumps({"x": [1.0] * 100}))
    rejected(b"\x93NUMPY\x01\x00v\x00{'descr': '<f4', 'fortran_order': False, 'shape': (1,), }" + b" " * 60 + b"\n" + F32)
