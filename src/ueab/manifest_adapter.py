"""Built-in ueab-manifest (v1.0) reference adapter."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from ueab.adapters import AdapterCapabilities
from ueab.contracts import (
    SCHEMA_VERSION,
    ArtifactDescriptor,
    ArtifactKind,
    ArtifactMetadata,
    ArtifactRecord,
    Checksum,
    ColumnDescriptor,
    CoordinateReference,
    MeshDescriptor,
    MultidimensionalArray,
    ProvenanceRecord,
    ScalarQuantity,
    ScientificFieldDescriptor,
    SourceIdentity,
    StructuredMetadata,
    TabularDataset,
    UnitSpec,
    ValidationReport,
    ValidationStatus,
    ValidationWarning,
)
from ueab.exceptions import IntegrityError, UEABError, ValidationError
from ueab.safety import (
    DEFAULT_LIMITS,
    SafetyLimits,
    parse_strict_json,
    read_bounded_bytes,
    validate_safe_path,
)
from ueab.serialization import canonical_json_bytes, canonical_sha256

_MANIFEST_ALLOWED_KEYS = frozenset({"ueab_manifest", "metadata", "descriptor", "payload"})
_METADATA_ALLOWED_KEYS = frozenset(
    {
        "schema_version",
        "artifact_kind",
        "format_id",
        "format_version",
        "shape",
        "dtype",
        "unit",
        "coordinate_reference",
        "source",
        "checksum",
        "provenance",
        "warnings",
        "extensions",
    }
)


def _reject_unknown_keys(mapping: dict[str, Any], allowed: frozenset[str], context: str) -> None:
    unknown = sorted(set(mapping.keys()) - allowed)
    if unknown:
        raise ValidationError(
            f"Unknown keys in {context}: {unknown}. Use 'metadata.extensions' for custom fields.",
            code="unknown_metadata_keys",
            details={"unknown_keys": unknown, "context": context},
        )


def _require_dict(value: Any, context: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValidationError(
            f"Expected JSON object for {context}, got {type(value).__name__}.",
            code="invalid_type",
        )
    return value


def _parse_unit(raw: Any) -> UnitSpec | None:
    if raw is None:
        return None
    data = _require_dict(raw, "unit")
    _reject_unknown_keys(data, frozenset({"symbol", "verified", "system"}), "unit")
    return UnitSpec(
        symbol=data.get("symbol", ""),
        verified=bool(data.get("verified", False)),
        system=data.get("system"),
    )


def _parse_coord_ref(raw: Any) -> CoordinateReference | None:
    if raw is None:
        return None
    data = _require_dict(raw, "coordinate_reference")
    _reject_unknown_keys(
        data,
        frozenset({"frame_id", "dimensions", "crs_authority", "verified"}),
        "coordinate_reference",
    )
    dims_raw = data.get("dimensions", [])
    if not isinstance(dims_raw, list):
        raise ValidationError(
            "coordinate_reference.dimensions must be a list.", code="invalid_type"
        )
    return CoordinateReference(
        frame_id=data.get("frame_id", ""),
        dimensions=tuple(dims_raw),
        crs_authority=data.get("crs_authority"),
        verified=bool(data.get("verified", False)),
    )


def _parse_source(raw: Any) -> SourceIdentity | None:
    if raw is None:
        return None
    data = _require_dict(raw, "source")
    _reject_unknown_keys(
        data,
        frozenset({"artifact_id", "uri", "producer", "created_at"}),
        "source",
    )
    return SourceIdentity(
        artifact_id=data.get("artifact_id", ""),
        uri=data.get("uri"),
        producer=data.get("producer"),
        created_at=data.get("created_at"),
    )


def _parse_checksum(raw: Any) -> Checksum | None:
    if raw is None:
        return None
    data = _require_dict(raw, "checksum")
    _reject_unknown_keys(data, frozenset({"algorithm", "digest"}), "checksum")
    return Checksum(
        algorithm=data.get("algorithm", ""),
        digest=data.get("digest", ""),
    )


def _parse_shape(raw: Any, context: str) -> tuple[int, ...] | None:
    if raw is None:
        return None
    if not isinstance(raw, list):
        raise ValidationError(f"{context} must be a list of integers.", code="invalid_shape")
    return tuple(raw)


def _parse_descriptor(kind: ArtifactKind, raw: Any) -> ArtifactDescriptor:
    data = _require_dict(raw, "descriptor")
    if kind == ArtifactKind.SCALAR_QUANTITY:
        _reject_unknown_keys(data, frozenset({"name", "value", "dtype", "unit"}), "scalar_quantity")
        return ScalarQuantity(
            name=data.get("name", ""),
            value=data.get("value"),  # type: ignore[arg-type]
            dtype=data.get("dtype", ""),
            unit=_parse_unit(data.get("unit")),
        )
    if kind == ArtifactKind.TABULAR_DATASET:
        _reject_unknown_keys(data, frozenset({"columns", "row_count"}), "tabular_dataset")
        cols_raw = data.get("columns")
        if not isinstance(cols_raw, list):
            raise ValidationError("tabular_dataset.columns must be a list.", code="invalid_type")
        cols: list[ColumnDescriptor] = []
        for idx, col_raw in enumerate(cols_raw):
            col_dict = _require_dict(col_raw, f"columns[{idx}]")
            _reject_unknown_keys(
                col_dict,
                frozenset({"name", "dtype", "unit", "nullable"}),
                f"columns[{idx}]",
            )
            cols.append(
                ColumnDescriptor(
                    name=col_dict.get("name", ""),
                    dtype=col_dict.get("dtype", ""),
                    unit=_parse_unit(col_dict.get("unit")),
                    nullable=bool(col_dict.get("nullable", False)),
                )
            )
        return TabularDataset(columns=tuple(cols), row_count=data.get("row_count"))
    if kind == ArtifactKind.MULTIDIMENSIONAL_ARRAY:
        _reject_unknown_keys(
            data,
            frozenset({"shape", "dtype", "axis_names", "unit"}),
            "multidimensional_array",
        )
        shape = _parse_shape(data.get("shape"), "multidimensional_array.shape")
        if shape is None:
            raise ValidationError("multidimensional_array.shape is required.", code="invalid_shape")
        axis_raw = data.get("axis_names")
        axis_names: tuple[str, ...] | None = None
        if axis_raw is not None:
            if not isinstance(axis_raw, list):
                raise ValidationError("axis_names must be a list.", code="invalid_type")
            axis_names = tuple(axis_raw)
        return MultidimensionalArray(
            shape=shape,
            dtype=data.get("dtype", ""),
            axis_names=axis_names,
            unit=_parse_unit(data.get("unit")),
        )
    if kind == ArtifactKind.STRUCTURED_METADATA:
        _reject_unknown_keys(data, frozenset({"schema_name", "entries"}), "structured_metadata")
        entries = _require_dict(data.get("entries", {}), "structured_metadata.entries")
        return StructuredMetadata(
            schema_name=data.get("schema_name", ""),
            entries=entries,
        )
    if kind == ArtifactKind.MESH_DESCRIPTOR:
        _reject_unknown_keys(
            data,
            frozenset(
                {
                    "topology",
                    "dimension",
                    "vertex_count",
                    "cell_count",
                    "coordinate_dtype",
                    "coordinate_unit",
                }
            ),
            "mesh_descriptor",
        )
        return MeshDescriptor(
            topology=data.get("topology", ""),
            dimension=data.get("dimension"),  # type: ignore[arg-type]
            vertex_count=data.get("vertex_count"),  # type: ignore[arg-type]
            cell_count=data.get("cell_count"),  # type: ignore[arg-type]
            coordinate_dtype=data.get("coordinate_dtype", "float64"),
            coordinate_unit=_parse_unit(data.get("coordinate_unit")),
        )
    if kind == ArtifactKind.SCIENTIFIC_FIELD:
        _reject_unknown_keys(
            data,
            frozenset({"name", "location", "value_rank", "dtype", "shape", "unit", "mesh_ref"}),
            "scientific_field",
        )
        shape = _parse_shape(data.get("shape"), "scientific_field.shape")
        if shape is None:
            raise ValidationError("scientific_field.shape is required.", code="invalid_shape")
        return ScientificFieldDescriptor(
            name=data.get("name", ""),
            location=data.get("location", ""),
            value_rank=data.get("value_rank"),  # type: ignore[arg-type]
            dtype=data.get("dtype", ""),
            shape=shape,
            unit=_parse_unit(data.get("unit")),
            mesh_ref=data.get("mesh_ref"),
        )
    raise ValidationError(f"Unsupported artifact_kind: {kind!r}.", code="invalid_artifact_kind")


class ManifestAdapter:
    """Reference adapter for ``ueab-manifest`` v1.0 JSON artifact files."""

    def __init__(self, *, limits: SafetyLimits = DEFAULT_LIMITS) -> None:
        self._limits = limits
        self._capabilities = AdapterCapabilities(
            format_id="ueab-manifest",
            format_version="1.0",
            extensions=(".ueab.json",),
            supported_kinds=frozenset(ArtifactKind),
            can_inspect=True,
            can_validate=True,
            can_read=True,
            can_write=True,
            supports_streaming=False,
        )

    @property
    def capabilities(self) -> AdapterCapabilities:
        """Return static capabilities for the ueab-manifest adapter."""
        return self._capabilities

    def detect(self, path: Path, head_bytes: bytes | None = None) -> bool:
        """Detect ``.ueab.json`` files or JSON files declaring ``ueab_manifest``."""
        if path.name.lower().endswith(".ueab.json"):
            return True
        if path.suffix.lower() == ".json" and head_bytes is not None:
            return b'"ueab_manifest"' in head_bytes
        return False

    def inspect(self, path: Path) -> ArtifactRecord:
        """Parse and structurally validate a ueab-manifest file."""
        record, _payload, _has_payload = self._load_manifest(path)
        return record

    def read(self, path: Path) -> ArtifactRecord:
        """Read a ueab-manifest file, verifying payload checksum if payload is present."""
        record, payload, has_payload = self._load_manifest(path)
        if has_payload and record.metadata.checksum is not None:
            actual_digest = canonical_sha256(payload)
            if actual_digest != record.metadata.checksum.digest:
                raise IntegrityError(
                    "Payload SHA-256 checksum mismatch.",
                    code="checksum_mismatch",
                    details={
                        "expected": record.metadata.checksum.digest,
                        "actual": actual_digest,
                    },
                )
        return record

    def validate(self, path: Path) -> ValidationReport:
        """Validate manifest structure and verify payload checksum when payload is present."""
        try:
            record, payload, has_payload = self._load_manifest(path)
        except UEABError as exc:
            return ValidationReport(
                status=ValidationStatus.INVALID,
                is_valid=False,
                content_verified=False,
                errors=(str(exc),),
            )

        meta_sha = canonical_sha256(record.metadata)
        warnings = list(record.metadata.warnings)

        if has_payload and record.metadata.checksum is not None:
            actual_digest = canonical_sha256(payload)
            if actual_digest != record.metadata.checksum.digest:
                return ValidationReport(
                    status=ValidationStatus.INVALID,
                    is_valid=False,
                    content_verified=False,
                    warnings=tuple(warnings),
                    errors=(
                        f"Checksum mismatch: expected {record.metadata.checksum.digest}, "
                        f"got {actual_digest}.",
                    ),
                    metadata_sha256=meta_sha,
                )
            return ValidationReport(
                status=ValidationStatus.VERIFIED,
                is_valid=True,
                content_verified=True,
                warnings=tuple(warnings),
                metadata_sha256=meta_sha,
            )

        warnings.append(
            ValidationWarning(
                code="payload_not_verified",
                message=(
                    "Structural metadata is valid, but payload content was not verified "
                    "(missing inline payload or checksum)."
                ),
            )
        )
        return ValidationReport(
            status=ValidationStatus.STRUCTURALLY_VALID,
            is_valid=True,
            content_verified=False,
            warnings=tuple(warnings),
            metadata_sha256=meta_sha,
        )

    def write(self, record: ArtifactRecord, path: Path) -> None:
        """Write an ArtifactRecord as a canonical ueab-manifest JSON file."""
        safe_path = validate_safe_path(path, must_exist=False)
        manifest_obj = {
            "ueab_manifest": "1.0",
            "metadata": asdict(record.metadata),
            "descriptor": asdict(record.descriptor),
        }
        payload_bytes = canonical_json_bytes(manifest_obj)
        safe_path.write_bytes(payload_bytes)

    def _load_manifest(self, path: Path) -> tuple[ArtifactRecord, Any, bool]:
        raw_bytes = read_bounded_bytes(path, limits=self._limits)
        parsed = parse_strict_json(raw_bytes, limits=self._limits)
        root = _require_dict(parsed, "manifest")
        _reject_unknown_keys(root, _MANIFEST_ALLOWED_KEYS, "manifest")

        manifest_version = root.get("ueab_manifest")
        if manifest_version != "1.0":
            raise ValidationError(
                f"Unsupported ueab_manifest version: {manifest_version!r}.",
                code="unsupported_manifest_version",
            )

        meta_dict = _require_dict(root.get("metadata"), "metadata")
        _reject_unknown_keys(meta_dict, _METADATA_ALLOWED_KEYS, "metadata")

        kind_raw = meta_dict.get("artifact_kind")
        try:
            if not isinstance(kind_raw, str):
                raise ValueError("artifact_kind must be a string")
            kind = ArtifactKind(kind_raw)
        except ValueError as exc:
            raise ValidationError(
                f"Unsupported artifact_kind: {kind_raw!r}.",
                code="invalid_artifact_kind",
            ) from exc

        prov_raw = meta_dict.get("provenance", [])
        if not isinstance(prov_raw, list):
            raise ValidationError("metadata.provenance must be a list.", code="invalid_type")
        provenance: list[ProvenanceRecord] = []
        for idx, entry in enumerate(prov_raw):
            entry_dict = _require_dict(entry, f"provenance[{idx}]")
            _reject_unknown_keys(
                entry_dict,
                frozenset({"step", "tool", "timestamp", "parameters"}),
                f"provenance[{idx}]",
            )
            params = _require_dict(
                entry_dict.get("parameters", {}), f"provenance[{idx}].parameters"
            )
            provenance.append(
                ProvenanceRecord(
                    step=entry_dict.get("step", ""),
                    tool=entry_dict.get("tool", ""),
                    timestamp=entry_dict.get("timestamp"),
                    parameters=params,
                )
            )

        warn_raw = meta_dict.get("warnings", [])
        if not isinstance(warn_raw, list):
            raise ValidationError("metadata.warnings must be a list.", code="invalid_type")
        warnings: list[ValidationWarning] = []
        for idx, entry in enumerate(warn_raw):
            entry_dict = _require_dict(entry, f"warnings[{idx}]")
            _reject_unknown_keys(
                entry_dict,
                frozenset({"code", "message", "field"}),
                f"warnings[{idx}]",
            )
            warnings.append(
                ValidationWarning(
                    code=entry_dict.get("code", ""),
                    message=entry_dict.get("message", ""),
                    field=entry_dict.get("field"),
                )
            )

        extensions = _require_dict(meta_dict.get("extensions", {}), "metadata.extensions")

        metadata = ArtifactMetadata(
            schema_version=meta_dict.get("schema_version", SCHEMA_VERSION),
            artifact_kind=kind,
            format_id=meta_dict.get("format_id", ""),
            format_version=meta_dict.get("format_version", ""),
            shape=_parse_shape(meta_dict.get("shape"), "metadata.shape"),
            dtype=meta_dict.get("dtype"),
            unit=_parse_unit(meta_dict.get("unit")),
            coordinate_reference=_parse_coord_ref(meta_dict.get("coordinate_reference")),
            source=_parse_source(meta_dict.get("source")),
            checksum=_parse_checksum(meta_dict.get("checksum")),
            provenance=tuple(provenance),
            warnings=tuple(warnings),
            extensions=extensions,
        )
        descriptor = _parse_descriptor(kind, root.get("descriptor"))
        record = ArtifactRecord(metadata=metadata, descriptor=descriptor)
        has_payload = "payload" in root
        return record, root.get("payload"), has_payload
