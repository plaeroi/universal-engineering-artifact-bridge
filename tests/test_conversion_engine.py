"""Tests for the Phase 2 conversion engine, atomic writes, and CLI convert."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from ueab.cli import create_default_registry, main
from ueab.converter import convert_artifact
from ueab.exceptions import UnsupportedConversionError
from ueab.safety import atomic_write_bytes


def test_csv_to_json_to_csv_round_trip(tmp_path: Path) -> None:
    registry = create_default_registry()
    src_csv = tmp_path / "input.csv"
    src_csv.write_text("id,pressure\n1,101325.0\n2,101200.5\n", encoding="utf-8")

    mid_json = tmp_path / "middle.json"
    res1 = convert_artifact(src_csv, mid_json, registry)
    assert res1.validation_report.is_valid is True

    out_csv = tmp_path / "roundtrip.csv"
    res2 = convert_artifact(mid_json, out_csv, registry)
    assert res2.validation_report.is_valid is True
    assert res2.output_record.data == res1.source_record.data


def test_json_to_npy_to_json_round_trip(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    registry = create_default_registry()
    src_json = tmp_path / "matrix.json"
    src_json.write_text("[[1.5, 2.5], [3.5, 4.5]]", encoding="utf-8")

    mid_npy = tmp_path / "matrix.npy"
    res1 = convert_artifact(src_json, mid_npy, registry)
    assert res1.validation_report.is_valid is True
    assert isinstance(res1.output_record.data, np.ndarray)

    out_json = tmp_path / "roundtrip.json"
    res2 = convert_artifact(mid_npy, out_json, registry)
    assert res2.validation_report.is_valid is True
    assert out_json.read_text(encoding="utf-8") == "[[1.5,2.5],[3.5,4.5]]"


def test_lossy_conversion_requires_explicit_approval(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    registry = create_default_registry()
    src_npy = tmp_path / "f64.npy"
    np.save(src_npy, np.array([1.123456789012345], dtype=np.float64), allow_pickle=False)
    dst_npy = tmp_path / "f32.npy"

    with pytest.raises(UnsupportedConversionError) as exc_info:
        convert_artifact(src_npy, dst_npy, registry, target_dtype="float32")
    assert exc_info.value.code == "approval_required"
    assert not dst_npy.exists()

    res = convert_artifact(
        src_npy,
        dst_npy,
        registry,
        target_dtype="float32",
        approved_decisions=frozenset({"approve_lossy_dtype_cast"}),
    )
    assert res.output_record.metadata.dtype == "float32"


def test_numpy_nan_to_json_fails_closed(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    registry = create_default_registry()
    src_npy = tmp_path / "nan.npy"
    np.save(src_npy, np.array([1.0, np.nan], dtype=np.float64), allow_pickle=False)
    dst_json = tmp_path / "out.json"

    with pytest.raises(UnsupportedConversionError) as exc_info:
        convert_artifact(src_npy, dst_json, registry)
    assert exc_info.value.code == "nonfinite_array_for_json"
    assert not dst_json.exists()


def test_atomic_write_cleans_up_on_replace_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "atomic.json"
    target.write_text('{"original": true}', encoding="utf-8")

    def _boom(src: str | Path, dst: str | Path) -> None:
        raise OSError("simulated disk failure")

    monkeypatch.setattr(os, "replace", _boom)
    with pytest.raises(OSError, match="simulated disk failure"):
        atomic_write_bytes(target, b'{"corrupted": true}')

    assert target.read_text(encoding="utf-8") == '{"original": true}'
    leftover_parts = list(tmp_path.glob(".ueab_tmp_*"))
    assert leftover_parts == []


def test_cli_convert_and_formats(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["formats"]) == 0
    fmt_out = capsys.readouterr().out
    assert "csv" in fmt_out
    assert "json-data" in fmt_out
    assert "numpy-npy" in fmt_out

    src = tmp_path / "data.csv"
    src.write_text("k,v\n1,2\n", encoding="utf-8")
    dst = tmp_path / "data.json"
    assert main(["convert", str(src), str(dst)]) == 0
    conv_out = capsys.readouterr().out
    assert "Converted csv -> json-data" in conv_out
    assert dst.exists()
