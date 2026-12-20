"""Regression tests for scientific correctness and security hardening."""

from __future__ import annotations

from pathlib import Path

import pytest

from ueab.contracts import (
    ArtifactKind,
    ArtifactMetadata,
    ArtifactRecord,
    CoordinateReference,
    MultidimensionalArray,
)
from ueab.exceptions import SecurityError, UnsupportedConversionError, ValidationError
from ueab.manifest_adapter import ManifestAdapter
from ueab.planning import plan_conversion
from ueab.safety import SafetyLimits, validate_safe_path


def test_symlink_access_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "real.ueab.json"
    target.write_text("{}", encoding="utf-8")
    link = tmp_path / "link.ueab.json"

    try:
        link.symlink_to(target)
        with pytest.raises(SecurityError) as exc_info:
            validate_safe_path(link, root=tmp_path)
        assert exc_info.value.code == "symlink_rejected"
    except OSError:
        # Windows without Developer Mode / elevated privileges may disallow symlink creation.
        monkeypatch.setattr(Path, "is_symlink", lambda self: self == link)
        with pytest.raises(SecurityError) as exc_info:
            validate_safe_path(link, root=tmp_path, must_exist=False)
        assert exc_info.value.code == "symlink_rejected"


def test_write_destination_rejects_existing_directory(tmp_path: Path) -> None:
    with pytest.raises(SecurityError) as exc_info:
        validate_safe_path(tmp_path, must_exist=False)
    assert exc_info.value.code == "not_a_regular_file"


@pytest.mark.parametrize(
    ("src_dtype", "dst_dtype"),
    [
        ("uint64", "int64"),
        ("int64", "float64"),
        ("int32", "float32"),
        ("int16", "uint16"),
    ],
)
def test_lossy_numeric_casts_require_explicit_approval(src_dtype: str, dst_dtype: str) -> None:
    adapter = ManifestAdapter()
    record = ArtifactRecord(
        metadata=ArtifactMetadata(
            artifact_kind=ArtifactKind.MULTIDIMENSIONAL_ARRAY,
            format_id="ueab-manifest",
            format_version="1.0",
            shape=(4,),
            dtype=src_dtype,
        ),
        descriptor=MultidimensionalArray(shape=(4,), dtype=src_dtype),
    )

    plan = plan_conversion(record, adapter, adapter, target_dtype=dst_dtype)
    assert plan.can_proceed is False
    assert any(loss.category == "precision_loss" for loss in plan.potential_information_loss)
    assert any(d.decision_id == "approve_lossy_dtype_cast" for d in plan.required_user_decisions)


def test_widening_int_to_float64_is_lossless() -> None:
    adapter = ManifestAdapter()
    record = ArtifactRecord(
        metadata=ArtifactMetadata(
            artifact_kind=ArtifactKind.MULTIDIMENSIONAL_ARRAY,
            format_id="ueab-manifest",
            format_version="1.0",
            shape=(4,),
            dtype="int32",
        ),
        descriptor=MultidimensionalArray(shape=(4,), dtype="int32"),
    )

    plan = plan_conversion(record, adapter, adapter, target_dtype="float64")
    assert all(loss.category != "precision_loss" for loss in plan.potential_information_loss)


def test_unsupported_dtype_conversion_fails_closed() -> None:
    adapter = ManifestAdapter()
    record = ArtifactRecord(
        metadata=ArtifactMetadata(
            artifact_kind=ArtifactKind.MULTIDIMENSIONAL_ARRAY,
            format_id="ueab-manifest",
            format_version="1.0",
            shape=(4,),
            dtype="string",
        ),
        descriptor=MultidimensionalArray(shape=(4,), dtype="string"),
    )
    with pytest.raises(UnsupportedConversionError) as exc_info:
        plan_conversion(record, adapter, adapter, target_dtype="float64")
    assert exc_info.value.code == "unsupported_dtype_conversion"


def test_invalid_coordinate_frame_rejected() -> None:
    with pytest.raises(ValidationError):
        CoordinateReference(frame_id="   ")


def test_manifest_validate_catches_duplicate_keys_and_oversized_file(tmp_path: Path) -> None:
    dup_path = tmp_path / "dup.ueab.json"
    dup_path.write_text('{"ueab_manifest": "1.0", "ueab_manifest": "1.0"}', encoding="utf-8")
    adapter = ManifestAdapter(limits=SafetyLimits(max_file_bytes=1024))
    report = adapter.validate(dup_path)
    assert report.is_valid is False
    assert "duplicate_json_key" in report.errors[0]

    big_path = tmp_path / "big.ueab.json"
    big_path.write_text("{" + (" " * 2048) + "}", encoding="utf-8")
    big_report = adapter.validate(big_path)
    assert big_report.is_valid is False
    assert "file_too_large" in big_report.errors[0]
