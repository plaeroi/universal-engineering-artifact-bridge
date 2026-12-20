"""Tests for bounded safety checks, strict JSON parsing, and ManifestAdapter."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ueab.contracts import (
    ArtifactKind,
    ArtifactMetadata,
    ArtifactRecord,
    Checksum,
    ScalarQuantity,
    UnitSpec,
    ValidationStatus,
)
from ueab.exceptions import IntegrityError, SecurityError, ValidationError
from ueab.manifest_adapter import ManifestAdapter
from ueab.safety import SafetyLimits, parse_strict_json, read_bounded_bytes, validate_safe_path
from ueab.serialization import canonical_sha256


def test_safe_path_rejects_traversal_null_bytes_and_root_escape(tmp_path: Path) -> None:
    with pytest.raises(SecurityError) as exc_null:
        validate_safe_path("bad\x00path.json")
    assert exc_null.value.code == "null_byte_path"

    with pytest.raises(SecurityError) as exc_trav:
        validate_safe_path("../outside.json")
    assert exc_trav.value.code == "path_traversal"

    root = tmp_path / "sandbox"
    root.mkdir()
    outside = tmp_path / "secret.json"
    outside.write_text("{}", encoding="utf-8")

    with pytest.raises(SecurityError) as exc_escape:
        validate_safe_path(outside, root=root)
    assert exc_escape.value.code == "path_escape"

    with pytest.raises(SecurityError) as exc_dir:
        validate_safe_path(root, root=tmp_path)
    assert exc_dir.value.code == "not_a_regular_file"


def test_read_bounded_bytes_enforces_size_limit(tmp_path: Path) -> None:
    target = tmp_path / "big.ueab.json"
    target.write_bytes(b"x" * 200)
    limits = SafetyLimits(max_file_bytes=100)

    with pytest.raises(SecurityError) as exc_info:
        read_bounded_bytes(target, limits=limits)
    assert exc_info.value.code == "file_too_large"


def test_parse_strict_json_rejects_duplicate_keys_nonfinite_and_deep_nesting() -> None:
    with pytest.raises(SecurityError) as exc_dup:
        parse_strict_json('{"a": 1, "a": 2}')
    assert exc_dup.value.code == "duplicate_json_key"

    with pytest.raises(ValidationError) as exc_nan:
        parse_strict_json('{"x": NaN}')
    assert exc_nan.value.code == "nonfinite_number"

    deep = "[" * 10 + "1" + "]" * 10
    with pytest.raises(SecurityError) as exc_depth:
        parse_strict_json(deep, limits=SafetyLimits(max_json_depth=5))
    assert exc_depth.value.code == "json_depth_exceeded"


def test_manifest_adapter_verified_vs_structurally_valid_vs_tampered(tmp_path: Path) -> None:
    adapter = ManifestAdapter()
    payload = {"values": [1.0, 2.0, 3.0]}
    payload_digest = canonical_sha256(payload)

    verified_doc = {
        "ueab_manifest": "1.0",
        "metadata": {
            "schema_version": "1.0",
            "artifact_kind": "scalar_quantity",
            "format_id": "ueab-manifest",
            "format_version": "1.0",
            "dtype": "float64",
            "unit": {"symbol": "Pa", "verified": True, "system": "SI"},
            "checksum": {"algorithm": "sha256", "digest": payload_digest},
            "extensions": {"experiment": "tunnel-04"},
        },
        "descriptor": {
            "name": "static_pressure",
            "value": 101325.0,
            "dtype": "float64",
            "unit": {"symbol": "Pa", "verified": True, "system": "SI"},
        },
        "payload": payload,
    }

    verified_path = tmp_path / "verified.ueab.json"
    verified_path.write_text(json.dumps(verified_doc), encoding="utf-8")

    report = adapter.validate(verified_path)
    assert report.status == ValidationStatus.VERIFIED
    assert report.is_valid is True
    assert report.content_verified is True

    record = adapter.read(verified_path)
    assert record.metadata.extensions["experiment"] == "tunnel-04"

    # Without payload: structurally valid, NOT content_verified
    structural_doc = dict(verified_doc)
    del structural_doc["payload"]
    structural_path = tmp_path / "structural.ueab.json"
    structural_path.write_text(json.dumps(structural_doc), encoding="utf-8")

    struct_report = adapter.validate(structural_path)
    assert struct_report.status == ValidationStatus.STRUCTURALLY_VALID
    assert struct_report.is_valid is True
    assert struct_report.content_verified is False
    assert any(w.code == "payload_not_verified" for w in struct_report.warnings)

    # Tampered payload: validate returns INVALID, read raises IntegrityError
    tampered_doc = dict(verified_doc)
    tampered_doc["payload"] = {"values": [1.0, 2.0, 999.0]}
    tampered_path = tmp_path / "tampered.ueab.json"
    tampered_path.write_text(json.dumps(tampered_doc), encoding="utf-8")

    tampered_report = adapter.validate(tampered_path)
    assert tampered_report.status == ValidationStatus.INVALID
    assert tampered_report.is_valid is False
    assert tampered_report.content_verified is False

    with pytest.raises(IntegrityError) as exc_tamper:
        adapter.read(tampered_path)
    assert exc_tamper.value.code == "checksum_mismatch"


def test_manifest_adapter_rejects_unknown_top_level_metadata_keys(tmp_path: Path) -> None:
    adapter = ManifestAdapter()
    bad_doc = {
        "ueab_manifest": "1.0",
        "metadata": {
            "artifact_kind": "scalar_quantity",
            "format_id": "ueab-manifest",
            "format_version": "1.0",
            "rogue_field": "should-fail",
        },
        "descriptor": {"name": "temp", "value": 300.0, "dtype": "float64"},
    }
    bad_path = tmp_path / "bad.ueab.json"
    bad_path.write_text(json.dumps(bad_doc), encoding="utf-8")

    report = adapter.validate(bad_path)
    assert report.status == ValidationStatus.INVALID
    assert report.is_valid is False


def test_manifest_adapter_write_roundtrip(tmp_path: Path) -> None:
    adapter = ManifestAdapter()
    record = ArtifactRecord(
        metadata=ArtifactMetadata(
            artifact_kind=ArtifactKind.SCALAR_QUANTITY,
            format_id="ueab-manifest",
            format_version="1.0",
            dtype="float64",
            unit=UnitSpec("K", verified=True),
            checksum=Checksum(algorithm="sha256", digest="a" * 64),
        ),
        descriptor=ScalarQuantity(
            name="temperature",
            value=293.15,
            dtype="float64",
            unit=UnitSpec("K", verified=True),
        ),
    )
    out_path = tmp_path / "roundtrip.ueab.json"
    adapter.write(record, out_path)
    loaded = adapter.inspect(out_path)
    assert loaded == record
