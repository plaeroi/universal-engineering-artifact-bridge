"""Tests for NumPyAdapter (.npy safety, precision, byte order, limits)."""

from __future__ import annotations

from pathlib import Path

import pytest

import ueab.numpy_adapter as numpy_adapter_mod
from ueab.contracts import MultidimensionalArray
from ueab.exceptions import SecurityError, UnsupportedFormatError, ValidationError
from ueab.numpy_adapter import NumPyAdapter

np = pytest.importorskip("numpy")


def test_npy_precision_byte_order_and_round_trip(tmp_path: Path) -> None:
    arr = np.array([[1.25, 2.5], [3.75, 4.0]], dtype=">f8")
    npy_path = tmp_path / "big_endian.npy"
    np.save(npy_path, arr, allow_pickle=False)

    adapter = NumPyAdapter()
    record = adapter.read(npy_path)
    assert isinstance(record.descriptor, MultidimensionalArray)
    assert record.descriptor.shape == (2, 2)
    assert record.descriptor.dtype == "float64"
    assert record.metadata.extensions["byte_order"] == ">"

    out_path = tmp_path / "roundtrip.npy"
    adapter.write(record, out_path)
    reloaded = adapter.read(out_path)
    assert np.array_equal(reloaded.data, arr)


def test_npy_rejects_pickled_object_arrays(tmp_path: Path) -> None:
    obj_arr = np.array([{"evil": "payload"}], dtype=object)
    npy_path = tmp_path / "pickle.npy"
    np.save(npy_path, obj_arr, allow_pickle=True)

    adapter = NumPyAdapter()
    with pytest.raises(SecurityError) as exc_info:
        adapter.read(npy_path)
    assert exc_info.value.code == "unsafe_npy_payload"


def test_npy_rejects_corrupt_header_and_element_limits(tmp_path: Path) -> None:
    bad_path = tmp_path / "corrupt.npy"
    bad_path.write_bytes(b"NOT_NUMPY_DATA")
    adapter = NumPyAdapter()
    with pytest.raises(ValidationError) as exc_bad:
        adapter.read(bad_path)
    assert exc_bad.value.code == "invalid_npy_header"

    big_arr = np.zeros((10, 10), dtype=np.float32)
    big_path = tmp_path / "big.npy"
    np.save(big_path, big_arr, allow_pickle=False)
    limited = NumPyAdapter(max_elements=50)
    with pytest.raises(SecurityError) as exc_lim:
        limited.read(big_path)
    assert exc_lim.value.code == "array_too_large"


def test_npy_surfaces_nonfinite_warning(tmp_path: Path) -> None:
    arr = np.array([1.0, np.nan], dtype=np.float64)
    path = tmp_path / "nan.npy"
    np.save(path, arr, allow_pickle=False)

    adapter = NumPyAdapter()
    report = adapter.validate(path)
    assert report.is_valid is True
    assert any(w.code == "nonfinite_values" for w in report.warnings)


def test_npy_optional_dependency_missing_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "x.npy"
    path.write_bytes(b"\x93NUMPY")
    monkeypatch.setattr(numpy_adapter_mod, "_np", None)
    adapter = NumPyAdapter()
    with pytest.raises(UnsupportedFormatError) as exc_info:
        adapter.read(path)
    assert exc_info.value.code == "optional_dependency_missing"
