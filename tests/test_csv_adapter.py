"""Tests for CSVAdapter (RFC 4180, schema, units, limits, round-trip)."""

from __future__ import annotations

from pathlib import Path

import pytest

from ueab.contracts import TabularDataset, UnitSpec, ValidationStatus
from ueab.csv_adapter import CSVAdapter, CSVOptions
from ueab.exceptions import SecurityError, ValidationError


def test_csv_round_trip_with_explicit_units_and_rfc4180_quoting(tmp_path: Path) -> None:
    csv_path = tmp_path / "aero.csv"
    csv_path.write_text(
        'case_id,mach,drag_n,notes\n1,0.85,1234.5,"steady, nominal"\n2,0.92,1500.0,"shocked"\n',
        encoding="utf-8",
    )

    opts = CSVOptions(
        column_dtypes={
            "case_id": "int64",
            "mach": "float64",
            "drag_n": "float64",
            "notes": "string",
        },
        column_units={
            "drag_n": UnitSpec("N", verified=True, system="SI"),
        },
    )
    adapter = CSVAdapter(options=opts)
    report = adapter.validate(csv_path)
    assert report.status == ValidationStatus.VERIFIED
    assert report.content_verified is True

    record = adapter.read(csv_path)
    assert isinstance(record.descriptor, TabularDataset)
    assert record.descriptor.row_count == 2
    assert record.descriptor.columns[2].unit == UnitSpec("N", verified=True, system="SI")
    assert record.descriptor.columns[1].unit is None
    assert record.data[0]["notes"] == "steady, nominal"

    out_path = tmp_path / "exported.csv"
    adapter.write(record, out_path)
    reloaded = adapter.read(out_path)
    assert reloaded.data == record.data


def test_csv_missing_value_policies(tmp_path: Path) -> None:
    csv_path = tmp_path / "missing.csv"
    csv_path.write_text("a,b\n1,NA\n2,3.5\n", encoding="utf-8")

    preserve_adapter = CSVAdapter(options=CSVOptions(missing_policy="preserve_null"))
    record = preserve_adapter.read(csv_path)
    assert record.data[0]["b"] is None
    assert isinstance(record.descriptor, TabularDataset)
    assert record.descriptor.columns[1].nullable is True

    reject_adapter = CSVAdapter(options=CSVOptions(missing_policy="reject"))
    with pytest.raises(ValidationError) as exc_info:
        reject_adapter.read(csv_path)
    assert exc_info.value.code == "missing_csv_value"


@pytest.mark.parametrize(
    ("content", "expected_code"),
    [
        ("", "empty_csv"),
        ("a,a\n1,2\n", "duplicate_column"),
        ("a,b\n1\n", "ragged_csv_row"),
        ("a,b\n1,NaN\n", "nonfinite_number"),
    ],
)
def test_csv_malformed_inputs_rejected(
    tmp_path: Path,
    content: str,
    expected_code: str,
) -> None:
    path = tmp_path / "bad.csv"
    path.write_text(content, encoding="utf-8")
    adapter = CSVAdapter()
    with pytest.raises(ValidationError) as exc_info:
        adapter.read(path)
    assert exc_info.value.code == expected_code


def test_csv_row_and_column_limits_enforced(tmp_path: Path) -> None:
    path = tmp_path / "rows.csv"
    path.write_text("x\n1\n2\n3\n", encoding="utf-8")
    adapter = CSVAdapter(options=CSVOptions(max_rows=2))
    with pytest.raises(SecurityError) as exc_info:
        adapter.read(path)
    assert exc_info.value.code == "csv_too_many_rows"
