"""Verified .ueab.json metadata sidecars with SHA-256 binding and coupled publication."""

from __future__ import annotations

import os
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ueab.contracts import Checksum, ValidationWarning
from ueab.exceptions import IntegrityError, SecurityError, ValidationError
from ueab.mesh_contracts import Mesh
from ueab.publication import (
    PublicationState,
    _write_file_fsync,
    advisory_file_lock,
    generation_store_dir,
)
from ueab.safety import (
    DEFAULT_LIMITS,
    SafetyLimits,
    atomic_write_bytes,
    enforce_json_bounds,
    parse_strict_json,
    read_bounded_bytes,
    validate_safe_path,
)
from ueab.serialization import canonical_json_bytes, canonical_sha256, sha256_hex

SIDECAR_SCHEMA_VERSION = "1.0"
SUPPORTED_SIDECAR_VERSIONS: frozenset[str] = frozenset({SIDECAR_SCHEMA_VERSION})
_UEAB_VERSION = "0.5.0"

_SIDECAR_ALLOWED_KEYS = frozenset(
    {
        "sidecar_schema_version",
        "ueab_version",
        "generation_id",
        "artifact_filename",
        "artifact_format",
        "artifact_size_bytes",
        "artifact_sha256",
        "spatial_dimension",
        "topological_dimension",
        "coordinate_reference",
        "coordinate_unit",
        "field_metadata",
        "physical_groups",
        "approved_losses",
        "provenance",
        "created_at_utc",
    }
)


@dataclass(frozen=True, slots=True)
class ArtifactSidecar:
    """Versioned metadata sidecar cryptographically bound to an engineering artifact."""

    artifact_filename: str
    artifact_format: str
    artifact_size_bytes: int
    artifact_sha256: str
    generation_id: str
    sidecar_schema_version: str = SIDECAR_SCHEMA_VERSION
    ueab_version: str = _UEAB_VERSION
    spatial_dimension: int | None = None
    topological_dimension: int | None = None
    coordinate_reference: dict[str, Any] | None = None
    coordinate_unit: dict[str, Any] | None = None
    field_metadata: tuple[dict[str, Any], ...] = ()
    physical_groups: tuple[dict[str, Any], ...] = ()
    approved_losses: tuple[str, ...] = ()
    provenance: dict[str, Any] | None = None
    created_at_utc: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def __post_init__(self) -> None:
        if self.sidecar_schema_version not in SUPPORTED_SIDECAR_VERSIONS:
            raise ValidationError(
                f"Unsupported sidecar_schema_version: {self.sidecar_schema_version!r}.",
                code="unsupported_schema_version",
            )
        Checksum(algorithm="sha256", digest=self.artifact_sha256)
        if self.artifact_size_bytes < 0:
            raise ValidationError("artifact_size_bytes must be non-negative.", code="invalid_size")
        if (
            not self.artifact_filename
            or "/" in self.artifact_filename
            or "\\" in self.artifact_filename
        ):
            raise ValidationError(
                "artifact_filename must be a bare filename without directory separators.",
                code="invalid_artifact_filename",
            )
        enforce_json_bounds(asdict(self))


@dataclass(frozen=True, slots=True)
class SidecarVerificationReport:
    """Result of verifying a sidecar against its bound artifact and publication pointer."""

    is_valid: bool
    artifact_sha256_match: bool
    size_match: bool
    generation_match: bool
    errors: tuple[str, ...] = ()
    warnings: tuple[ValidationWarning, ...] = ()
    integrity_note: str = (
        "SHA-256 digest provides integrity binding only, not cryptographic authenticity or trust."
    )


def default_sidecar_path(artifact_path: str | Path) -> Path:
    """Return the conventional ``<artifact>.ueab.json`` sidecar path."""
    p = Path(artifact_path)
    return Path(f"{p}.ueab.json")


def publication_pointer_path(artifact_path: str | Path) -> Path:
    """Return the generation-pinned publication pointer path ``<artifact>.ueab.pub.json``."""
    p = Path(artifact_path)
    return Path(f"{p}.ueab.pub.json")


def build_sidecar_for_artifact(
    artifact_path: str | Path,
    *,
    artifact_format: str,
    mesh: Mesh | None = None,
    approved_losses: tuple[str, ...] = (),
    provenance: dict[str, Any] | None = None,
    generation_id: str | None = None,
    limits: SafetyLimits = DEFAULT_LIMITS,
) -> ArtifactSidecar:
    """Construct a validated ArtifactSidecar from an existing artifact file."""
    safe_art = validate_safe_path(artifact_path, must_exist=True)
    raw = read_bounded_bytes(safe_art, limits=limits)
    digest = sha256_hex(raw)
    size = len(raw)

    spatial_dim: int | None = None
    topo_dim: int | None = None
    crs_dict: dict[str, Any] | None = None
    unit_dict: dict[str, Any] | None = None
    field_meta: list[dict[str, Any]] = []
    phys_groups: list[dict[str, Any]] = []

    if mesh is not None:
        spatial_dim = mesh.geometry.spatial_dimension
        topo_dim = mesh.topology.topological_dimension
        if mesh.geometry.coordinate_reference is not None:
            crs_dict = asdict(mesh.geometry.coordinate_reference)
        if mesh.geometry.coordinate_unit is not None:
            unit_dict = asdict(mesh.geometry.coordinate_unit)
        for fld in mesh.fields.fields:
            field_meta.append(
                {
                    "name": fld.name,
                    "association": fld.association.value,
                    "tensor_rank": fld.tensor_rank,
                    "dtype": fld.dtype,
                    "unit": asdict(fld.unit) if fld.unit else None,
                    "components": [asdict(c) for c in fld.components],
                    "time_step": asdict(fld.time_step) if fld.time_step else None,
                }
            )
        for grp in mesh.boundary_groups:
            phys_groups.append(
                {
                    "kind": "boundary",
                    "id": grp.group_id,
                    "name": grp.name,
                    "dimension": grp.dimension,
                }
            )
        for reg in mesh.regions:
            phys_groups.append(
                {
                    "kind": "region",
                    "id": reg.region_id,
                    "name": reg.name,
                    "dimension": reg.dimension,
                }
            )

    gen_id = (
        generation_id
        or canonical_sha256(
            {"filename": safe_art.name, "size": size, "sha256": digest, "format": artifact_format}
        )[:16]
    )

    return ArtifactSidecar(
        artifact_filename=safe_art.name,
        artifact_format=artifact_format,
        artifact_size_bytes=size,
        artifact_sha256=digest,
        generation_id=gen_id,
        spatial_dimension=spatial_dim,
        topological_dimension=topo_dim,
        coordinate_reference=crs_dict,
        coordinate_unit=unit_dict,
        field_metadata=tuple(field_meta),
        physical_groups=tuple(phys_groups),
        approved_losses=approved_losses,
        provenance=provenance,
    )


def inspect_sidecar(
    sidecar_path: str | Path,
    *,
    limits: SafetyLimits = DEFAULT_LIMITS,
) -> ArtifactSidecar:
    """Parse and structurally validate a ``.ueab.json`` sidecar file."""
    raw = read_bounded_bytes(sidecar_path, limits=limits)
    parsed = parse_strict_json(raw, limits=limits)
    if not isinstance(parsed, dict):
        raise ValidationError("Sidecar must be a JSON object.", code="invalid_sidecar")

    unknown = sorted(set(parsed.keys()) - _SIDECAR_ALLOWED_KEYS)
    if unknown:
        raise ValidationError(
            f"Sidecar contains unsupported critical fields: {unknown}.",
            code="unsupported_sidecar_fields",
        )

    return ArtifactSidecar(
        sidecar_schema_version=parsed.get("sidecar_schema_version", ""),
        ueab_version=parsed.get("ueab_version", ""),
        generation_id=parsed.get("generation_id", ""),
        artifact_filename=parsed.get("artifact_filename", ""),
        artifact_format=parsed.get("artifact_format", ""),
        artifact_size_bytes=parsed.get("artifact_size_bytes", -1),
        artifact_sha256=parsed.get("artifact_sha256", ""),
        spatial_dimension=parsed.get("spatial_dimension"),
        topological_dimension=parsed.get("topological_dimension"),
        coordinate_reference=parsed.get("coordinate_reference"),
        coordinate_unit=parsed.get("coordinate_unit"),
        field_metadata=tuple(parsed.get("field_metadata", ())),
        physical_groups=tuple(parsed.get("physical_groups", ())),
        approved_losses=tuple(parsed.get("approved_losses", ())),
        provenance=parsed.get("provenance"),
        created_at_utc=parsed.get("created_at_utc", ""),
    )


def verify_sidecar(
    artifact_path: str | Path,
    sidecar_path: str | Path,
    *,
    limits: SafetyLimits = DEFAULT_LIMITS,
) -> SidecarVerificationReport:
    """Verify cryptographic binding, metadata structure, and generation pointer."""
    errors: list[str] = []
    size_match = False
    sha_match = False
    gen_match = True

    try:
        safe_art = validate_safe_path(artifact_path, must_exist=True)
        art_bytes = read_bounded_bytes(safe_art, limits=limits)
        sidecar = inspect_sidecar(sidecar_path, limits=limits)
    except (SecurityError, ValidationError, IntegrityError, OSError) as exc:
        return SidecarVerificationReport(
            is_valid=False,
            artifact_sha256_match=False,
            size_match=False,
            generation_match=False,
            errors=(str(exc),),
        )

    if sidecar.artifact_filename != safe_art.name:
        errors.append(
            f"Sidecar artifact_filename {sidecar.artifact_filename!r} does not match "
            f"target {safe_art.name!r}."
        )

    actual_size = len(art_bytes)
    size_match = actual_size == sidecar.artifact_size_bytes
    if not size_match:
        errors.append(
            f"Artifact size mismatch: expected {sidecar.artifact_size_bytes}, got {actual_size}."
        )

    actual_sha = sha256_hex(art_bytes)
    sha_match = actual_sha == sidecar.artifact_sha256
    if not sha_match:
        errors.append(
            f"Artifact SHA-256 mismatch: expected {sidecar.artifact_sha256}, got {actual_sha}."
        )

    pub_path = publication_pointer_path(safe_art)
    if pub_path.exists():
        try:
            pub_raw = read_bounded_bytes(pub_path, limits=limits)
            pub_data = parse_strict_json(pub_raw, limits=limits)
            if not isinstance(pub_data, dict):
                gen_match = False
                errors.append("Publication pointer is malformed.")
            else:
                if pub_data.get("generation_id") != sidecar.generation_id:
                    gen_match = False
                    errors.append(
                        f"Mixed generation detected: publication pointer has "
                        f"{pub_data.get('generation_id')!r}, sidecar has {sidecar.generation_id!r}."
                    )
                if pub_data.get("artifact_sha256") != actual_sha:
                    gen_match = False
                    errors.append("Publication pointer artifact_sha256 does not match artifact.")
        except (SecurityError, ValidationError, OSError) as exc:
            gen_match = False
            errors.append(f"Failed to verify publication pointer: {exc}")

    return SidecarVerificationReport(
        is_valid=len(errors) == 0,
        artifact_sha256_match=sha_match,
        size_match=size_match,
        generation_match=gen_match,
        errors=tuple(errors),
    )


def create_sidecar(
    artifact_path: str | Path,
    sidecar_path: str | Path | None = None,
    *,
    artifact_format: str,
    mesh: Mesh | None = None,
    approved_losses: tuple[str, ...] = (),
    provenance: dict[str, Any] | None = None,
    limits: SafetyLimits = DEFAULT_LIMITS,
) -> tuple[Path, ArtifactSidecar]:
    """Create and atomically write a verified sidecar for an existing artifact."""
    safe_art = validate_safe_path(artifact_path, must_exist=True)
    target_sc = Path(sidecar_path) if sidecar_path is not None else default_sidecar_path(safe_art)
    sidecar = build_sidecar_for_artifact(
        safe_art,
        artifact_format=artifact_format,
        mesh=mesh,
        approved_losses=approved_losses,
        provenance=provenance,
        limits=limits,
    )
    atomic_write_bytes(target_sc, canonical_json_bytes(asdict(sidecar)))
    return target_sc, sidecar


def publish_coupled_artifact_and_sidecar(
    artifact_path: str | Path,
    sidecar_path: str | Path,
    artifact_bytes: bytes,
    *,
    artifact_format: str,
    mesh: Mesh | None = None,
    approved_losses: tuple[str, ...] = (),
    provenance: dict[str, Any] | None = None,
) -> ArtifactSidecar:
    """Publish artifact + sidecar via an immutable generation store and advisory lock.

    Limitations: Uses advisory cross-process locking and local ``os.replace``;
    not guaranteed atomic on network filesystems or against uncooperating processes.
    """
    safe_art = validate_safe_path(artifact_path, must_exist=False)
    safe_sc = validate_safe_path(sidecar_path, must_exist=False)
    pub_path = publication_pointer_path(safe_art)
    store_dir = generation_store_dir(safe_art)

    digest = sha256_hex(artifact_bytes)
    size = len(artifact_bytes)
    gen_id = canonical_sha256(
        {
            "filename": safe_art.name,
            "size": size,
            "sha256": digest,
            "ts": datetime.now(UTC).isoformat(),
        }
    )[:16]

    sidecar = ArtifactSidecar(
        artifact_filename=safe_art.name,
        artifact_format=artifact_format,
        artifact_size_bytes=size,
        artifact_sha256=digest,
        generation_id=gen_id,
        spatial_dimension=mesh.geometry.spatial_dimension if mesh else None,
        topological_dimension=mesh.topology.topological_dimension if mesh else None,
        coordinate_reference=(
            asdict(mesh.geometry.coordinate_reference)
            if mesh and mesh.geometry.coordinate_reference
            else None
        ),
        coordinate_unit=(
            asdict(mesh.geometry.coordinate_unit)
            if mesh and mesh.geometry.coordinate_unit
            else None
        ),
        approved_losses=approved_losses,
        provenance=provenance,
    )
    sc_bytes = canonical_json_bytes(asdict(sidecar))
    sc_digest = sha256_hex(sc_bytes)

    with advisory_file_lock(safe_art):
        prev_gen: str | None = None
        if pub_path.is_file():
            try:
                prev_data = parse_strict_json(read_bounded_bytes(pub_path))
                if isinstance(prev_data, dict) and isinstance(prev_data.get("generation_id"), str):
                    prev_gen = prev_data["generation_id"]
            except (SecurityError, ValidationError, OSError):
                prev_gen = None

        gen_dir = store_dir / f"gen-{gen_id}"
        gen_dir.mkdir(parents=True, exist_ok=True)
        _write_file_fsync(
            gen_dir / "status.json",
            canonical_json_bytes(
                {"state": PublicationState.PREPARING.value, "generation_id": gen_id}
            ),
        )
        _write_file_fsync(gen_dir / "artifact", artifact_bytes)
        _write_file_fsync(gen_dir / "sidecar.json", sc_bytes)
        _write_file_fsync(
            gen_dir / "status.json",
            canonical_json_bytes(
                {"state": PublicationState.VERIFIED.value, "generation_id": gen_id}
            ),
        )

        # Stage compatibility copies at target paths, then commit pointer.
        fd_art, tmp_art_name = tempfile.mkstemp(
            prefix=".ueab_art_", suffix=".part", dir=str(safe_art.parent)
        )
        tmp_art = Path(tmp_art_name)
        fd_sc, tmp_sc_name = tempfile.mkstemp(
            prefix=".ueab_sc_", suffix=".part", dir=str(safe_sc.parent)
        )
        tmp_sc = Path(tmp_sc_name)

        try:
            with os.fdopen(fd_art, "wb") as f_art:
                f_art.write(artifact_bytes)
                f_art.flush()
                os.fsync(f_art.fileno())
            with os.fdopen(fd_sc, "wb") as f_sc:
                f_sc.write(sc_bytes)
                f_sc.flush()
                os.fsync(f_sc.fileno())

            os.replace(tmp_art, safe_art)
            os.replace(tmp_sc, safe_sc)

            pub_payload = canonical_json_bytes(
                {
                    "schema_version": "1.0",
                    "generation_id": gen_id,
                    "previous_generation": prev_gen,
                    "artifact_sha256": digest,
                    "sidecar_sha256": sc_digest,
                }
            )
            atomic_write_bytes(pub_path, pub_payload)
            _write_file_fsync(
                gen_dir / "status.json",
                canonical_json_bytes(
                    {"state": PublicationState.COMMITTED.value, "generation_id": gen_id}
                ),
            )
        except Exception:
            tmp_art.unlink(missing_ok=True)
            tmp_sc.unlink(missing_ok=True)
            raise

    return sidecar


def migrate_sidecar_dict(
    raw: dict[str, Any], *, target_version: str = SIDECAR_SCHEMA_VERSION
) -> dict[str, Any]:
    """Explicit sidecar schema migration interface (only v1.0 exists in Phase 5)."""
    src_ver = raw.get("sidecar_schema_version")
    if src_ver == target_version and target_version in SUPPORTED_SIDECAR_VERSIONS:
        return dict(raw)
    raise ValidationError(
        f"No migration path defined from sidecar schema {src_ver!r} to {target_version!r}.",
        code="unsupported_sidecar_migration",
    )
