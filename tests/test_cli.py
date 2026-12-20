"""Tests for the minimal UEAB CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ueab.cli import main
from ueab.serialization import canonical_sha256


def test_cli_formats_lists_manifest_adapter(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(["formats"])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "ueab-manifest" in captured.out


def test_cli_inspect_and_validate_verified_manifest(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    payload = [1, 2, 3]
    doc = {
        "ueab_manifest": "1.0",
        "metadata": {
            "artifact_kind": "multidimensional_array",
            "format_id": "ueab-manifest",
            "format_version": "1.0",
            "shape": [3],
            "dtype": "int64",
            "checksum": {"algorithm": "sha256", "digest": canonical_sha256(payload)},
        },
        "descriptor": {"shape": [3], "dtype": "int64"},
        "payload": payload,
    }
    artifact_path = tmp_path / "arr.ueab.json"
    artifact_path.write_text(json.dumps(doc), encoding="utf-8")

    assert main(["inspect", str(artifact_path)]) == 0
    inspect_out = capsys.readouterr().out
    assert "multidimensional_array" in inspect_out
    assert "Metadata SHA-256:" in inspect_out

    assert main(["validate", str(artifact_path)]) == 0
    validate_out = capsys.readouterr().out
    assert "Status: verified" in validate_out
    assert "content_verified=True" in validate_out


def test_cli_unsupported_format_returns_actionable_error(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bad_file = tmp_path / "mesh.stl"
    bad_file.write_text("solid empty\nendsolid empty\n", encoding="utf-8")

    exit_code = main(["inspect", str(bad_file)])
    captured = capsys.readouterr()
    assert exit_code == 2
    assert "unsupported_format" in captured.err
    assert "ueab-manifest" in captured.err
