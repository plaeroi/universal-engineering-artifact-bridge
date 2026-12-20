"""Structured provenance contracts and deterministic plan fingerprinting."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ueab.exceptions import ValidationError
from ueab.safety import DEFAULT_LIMITS, SafetyLimits, parse_strict_json, read_bounded_bytes
from ueab.serialization import canonical_sha256

PROVENANCE_SCHEMA_VERSION = "1.0"


@dataclass(frozen=True, slots=True)
class AdapterVersionInfo:
    """Recorded adapter version used during an interchange step."""

    format_id: str
    format_version: str


@dataclass(frozen=True, slots=True)
class ConversionProvenance:
    """Reproducible transformation provenance and separate audit metadata."""

    provenance_schema_version: str
    plan_fingerprint: str
    source_sha256: str
    destination_sha256: str | None
    source_format: str
    destination_format: str
    applied_approvals: tuple[str, ...]
    ueab_version: str
    adapter_versions: tuple[AdapterVersionInfo, ...]
    options: dict[str, Any] = field(default_factory=dict)
    verification_policy: dict[str, Any] = field(default_factory=dict)
    verification_outcome: bool = False
    execution_status: str = "completed"
    recorded_at_utc: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    nondeterminism_notes: tuple[str, ...] = ()


def compute_plan_fingerprint(
    *,
    source_format: str,
    destination_format: str,
    options: dict[str, Any] | None = None,
    approvals: tuple[str, ...] = (),
    verification_policy: dict[str, Any] | None = None,
) -> str:
    """Compute a deterministic SHA-256 fingerprint of material conversion parameters.

    Timestamps, environment variables, and random IDs are intentionally excluded.
    """
    material = {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "source_format": source_format,
        "destination_format": destination_format,
        "options": options or {},
        "approvals": sorted(approvals),
        "verification_policy": verification_policy or {},
    }
    return canonical_sha256(material)


def inspect_provenance_file(
    path: str | Path,
    *,
    limits: SafetyLimits = DEFAULT_LIMITS,
) -> dict[str, Any]:
    """Load and validate a JSON provenance or sidecar provenance block."""
    raw = read_bounded_bytes(path, limits=limits)
    parsed = parse_strict_json(raw, limits=limits)
    if not isinstance(parsed, dict):
        raise ValidationError(
            "Provenance document must be a JSON object.", code="invalid_provenance"
        )
    if "provenance" in parsed and isinstance(parsed["provenance"], dict):
        return dict(parsed["provenance"])
    return dict(parsed)


def verify_provenance_record(record: dict[str, Any]) -> tuple[bool, list[str]]:
    """Verify structural completeness and plan fingerprint consistency of a provenance dict."""
    errors: list[str] = []
    required = (
        "provenance_schema_version",
        "plan_fingerprint",
        "source_sha256",
        "source_format",
        "destination_format",
    )
    for key in required:
        if key not in record or not record[key]:
            errors.append(f"Missing required provenance field: '{key}'.")

    if record.get("provenance_schema_version") not in (None, PROVENANCE_SCHEMA_VERSION):
        errors.append(
            f"Unsupported provenance_schema_version: {record.get('provenance_schema_version')!r}."
        )

    if not errors:
        expected_fp = compute_plan_fingerprint(
            source_format=str(record["source_format"]),
            destination_format=str(record["destination_format"]),
            options=record.get("options", {}),
            approvals=tuple(record.get("applied_approvals", ())),
            verification_policy=record.get("verification_policy", {}),
        )
        if record["plan_fingerprint"] != expected_fp:
            errors.append(
                f"Plan fingerprint mismatch: expected "
                f"{expected_fp}, got {record['plan_fingerprint']}."
            )

    return (len(errors) == 0, errors)
