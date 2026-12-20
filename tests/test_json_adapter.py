"""Tests for JSONDataAdapter (tabular, arrays, scalars, strict bounds, round-trip)."""

from __future__ import annotations

from pathlib import Path

import pytest

from ueab.contracts import MultidimensionalArray, ScalarQuantity, StructuredMetadata, TabularDataset
from ueab.exceptions import SecurityError, ValidationError
from ueab.json_adapter import JSONDataAdapter


def test_json_tabular_and_array_round_trip(tmp_path: Path) -> None:
    adapter = JSONDataAdapter()

    tab_path = tmp_path / "table.json"
    tab_path.write_text('[{"id": 1, "val": 2.5}, {"id": 2, "val": 3.5}]', encoding="utf-8")
    tab_record = adapter.read(tab_path)
    assert isinstance(tab_record.descriptor, TabularDataset)
    assert tab_record.descriptor.row_count == 2

    tab_out = tmp_path / "table_out.json"
    adapter.write(tab_record, tab_out)
    assert adapter.read(tab_out).data == tab_record.data

    arr_path = tmp_path / "matrix.json"
    arr_path.write_text("[[1.0, 2.0], [3.0, 4.0]]", encoding="utf-8")
    arr_record = adapter.read(arr_path)
    assert isinstance(arr_record.descriptor, MultidimensionalArray)
    assert arr_record.descriptor.shape == (2, 2)
    assert arr_record.descriptor.dtype == "float64"


def test_json_scalar_and_structured_object(tmp_path: Path) -> None:
    adapter = JSONDataAdapter()

    scalar_path = tmp_path / "scalar.json"
    scalar_path.write_text("42", encoding="utf-8")
    scalar_rec = adapter.read(scalar_path)
    assert isinstance(scalar_rec.descriptor, ScalarQuantity)
    assert scalar_rec.descriptor.value == 42

    obj_path = tmp_path / "obj.json"
    obj_path.write_text('{"solver": "rans", "iter": 100}', encoding="utf-8")
    obj_rec = adapter.read(obj_path)
    assert isinstance(obj_rec.descriptor, StructuredMetadata)


def test_json_rejects_ragged_arrays_duplicate_keys_and_inconsistent_rows(tmp_path: Path) -> None:
    adapter = JSONDataAdapter()

    ragged = tmp_path / "ragged.json"
    ragged.write_text("[[1, 2], [3]]", encoding="utf-8")
    with pytest.raises(ValidationError) as exc_rag:
        adapter.read(ragged)
    assert exc_rag.value.code == "ragged_array"

    inconsistent = tmp_path / "inconsistent.json"
    inconsistent.write_text('[{"a": 1}, {"b": 2}]', encoding="utf-8")
    with pytest.raises(ValidationError) as exc_inc:
        adapter.read(inconsistent)
    assert exc_inc.value.code == "inconsistent_tabular_keys"

    dup = tmp_path / "dup.json"
    dup.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(SecurityError) as exc_dup:
        adapter.read(dup)
    assert exc_dup.value.code == "duplicate_json_key"
