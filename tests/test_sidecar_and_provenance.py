"""Tests for verified .ueab.json sidecars, coupled publication, provenance, and diagnostics."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from ueab.diagnostics import ErrorCategory, Recoverability, diagnostic_from_exception
from ueab.exceptions import ValidationError
from ueab.provenance import compute_plan_fingerprint, verify_provenance_record
from ueab.sidecar import (
    create_sidecar,
    inspect_sidecar,
    migrate_sidecar_dict,
    publication_pointer_path,
    publish_coupled_artifact_and_sidecar,
    verify_sidecar,
)


def test_sidecar_create_inspect_and_verify_stale_detection(tmp_path: Path) -> None:
    art = tmp_path / "data.csv"
    art.write_text("x,y\n1,2\n", encoding="utf-8")

    sc_path, sc = create_sidecar(art, artifact_format="csv")
    assert sc_path.exists()
    assert inspect_sidecar(sc_path) == sc

    rep = verify_sidecar(art, sc_path)
    assert rep.is_valid is True
    assert rep.artifact_sha256_match is True
    assert rep.size_match is True
    assert "not cryptographic authenticity" in rep.integrity_note

    # Mutate artifact -> sidecar must fail verification as stale.
    art.write_text("x,y\n1,999\n", encoding="utf-8")
    stale_rep = verify_sidecar(art, sc_path)
    assert stale_rep.is_valid is False
    assert stale_rep.artifact_sha256_match is False


def test_sidecar_rejects_unknown_critical_fields_and_migration(tmp_path: Path) -> None:
    sc_path = tmp_path / "bad.ueab.json"
    sc_path.write_text(
        json.dumps(
            {
                "sidecar_schema_version": "1.0",
                "ueab_version": "0.5.0",
                "generation_id": "abc",
                "artifact_filename": "x.csv",
                "artifact_format": "csv",
                "artifact_size_bytes": 10,
                "artifact_sha256": "0" * 64,
                "rogue_critical_key": True,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError) as exc_info:
        inspect_sidecar(sc_path)
    assert exc_info.value.code == "unsupported_sidecar_fields"

    with pytest.raises(ValidationError) as exc_mig:
        migrate_sidecar_dict({"sidecar_schema_version": "0.9"}, target_version="1.0")
    assert exc_mig.value.code == "unsupported_sidecar_migration"


def test_coupled_publication_and_mixed_generation_failure_injection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    art = tmp_path / "mesh.vtk"
    sc = tmp_path / "mesh.vtk.ueab.json"

    sc1 = publish_coupled_artifact_and_sidecar(
        art, sc, b"GEN1_BYTES", artifact_format="vtk-legacy-ascii"
    )
    assert verify_sidecar(art, sc).is_valid is True

    # Simulate crash right before publication pointer update (os.replace on pointer fails).
    real_replace = os.replace

    def _fail_on_pointer(src: str | Path, dst: str | Path) -> None:
        if str(dst).endswith(".ueab.pub.json"):
            raise OSError("simulated power loss before pointer swap")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _fail_on_pointer)
    with pytest.raises(OSError, match="simulated power loss"):
        publish_coupled_artifact_and_sidecar(
            art, sc, b"GEN2_BYTES", artifact_format="vtk-legacy-ascii"
        )

    # Pointer still holds GEN1 while art/sc hold GEN2 -> mixed generation MUST be rejected!
    mixed_rep = verify_sidecar(art, sc)
    assert mixed_rep.is_valid is False
    assert mixed_rep.generation_match is False
    assert publication_pointer_path(art).exists()
    _ = sc1


def test_provenance_fingerprint_determinism_and_diagnostics() -> None:
    fp1 = compute_plan_fingerprint(
        source_format="csv",
        destination_format="json-data",
        options={"b": 2, "a": 1},
        approvals=("z", "a"),
    )
    fp2 = compute_plan_fingerprint(
        source_format="csv",
        destination_format="json-data",
        options={"a": 1, "b": 2},
        approvals=("a", "z"),
    )
    assert fp1 == fp2

    ok, errs = verify_provenance_record(
        {
            "provenance_schema_version": "1.0",
            "plan_fingerprint": fp1,
            "source_sha256": "a" * 64,
            "source_format": "csv",
            "destination_format": "json-data",
            "options": {"a": 1, "b": 2},
            "applied_approvals": ["a", "z"],
        }
    )
    assert ok is True
    assert errs == []

    diag = diagnostic_from_exception(
        ValidationError("bad input", code="invalid_shape"),
        operation="batch_convert",
        affected_artifact="item-1",
    )
    assert diag.category == ErrorCategory.VALIDATION
    assert diag.recoverability == Recoverability.USER_ACTION_REQUIRED
