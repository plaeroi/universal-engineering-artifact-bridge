"""Typed artifact contracts and strict structural validation for UEAB."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

from ueab._enums import StringEnum
from ueab.exceptions import ValidationError
from ueab.safety import DEFAULT_LIMITS, enforce_json_bounds

SCHEMA_VERSION = "1.0"
SUPPORTED_SCHEMA_VERSIONS: frozenset[str] = frozenset({SCHEMA_VERSION})

SUPPORTED_DTYPES: frozenset[str] = frozenset(
    {
        "bool",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "float16",
        "float32",
        "float64",
        "complex64",
        "complex128",
        "string",
        "bytes",
    }
)

FLOAT_DTYPES: frozenset[str] = frozenset({"float16", "float32", "float64"})
INT_DTYPES: frozenset[str] = frozenset(
    {"int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"}
)

MESH_TOPOLOGIES: frozenset[str] = frozenset(
    {"unstructured", "structured", "rectilinear", "curvilinear", "polyhedral", "point_cloud"}
)

FIELD_LOCATIONS: frozenset[str] = frozenset({"node", "cell", "face", "edge", "global"})

_UNIT_PATTERN = re.compile(r"^[A-Za-z0-9_./*^()+-]{1,64}\Z")
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}\Z")


def _require_nonempty_str(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(
            f"Field '{field_name}' must be a non-empty string.",
            code="invalid_field",
            details={"field": field_name},
        )
    if len(value) > DEFAULT_LIMITS.max_string_length:
        raise ValidationError(
            f"Field '{field_name}' exceeds maximum string length.",
            code="string_too_large",
            details={"field": field_name},
        )
    return value


def _validate_shape(shape: tuple[int, ...], *, allow_empty: bool = False) -> None:
    if not isinstance(shape, tuple):
        raise ValidationError(
            "Shape must be a tuple of non-negative integers.",
            code="invalid_shape",
        )
    if not allow_empty and len(shape) == 0:
        raise ValidationError(
            "Shape must have at least one dimension.",
            code="invalid_shape",
        )
    if len(shape) > DEFAULT_LIMITS.max_array_ndim:
        raise ValidationError(
            f"Array rank {len(shape)} exceeds maximum of {DEFAULT_LIMITS.max_array_ndim}.",
            code="invalid_shape",
        )
    for dim in shape:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
            raise ValidationError(
                f"Shape dimensions must be non-negative integers, got {dim!r}.",
                code="invalid_shape",
            )
        if dim > DEFAULT_LIMITS.max_shape_dim:
            raise ValidationError(
                f"Shape dimension {dim} exceeds maximum of {DEFAULT_LIMITS.max_shape_dim}.",
                code="invalid_shape",
            )


def _validate_dtype(dtype: str, *, field_name: str = "dtype") -> str:
    if dtype not in SUPPORTED_DTYPES:
        raise ValidationError(
            f"Unsupported {field_name}: {dtype!r}.",
            code="unsupported_dtype",
            details={"dtype": dtype},
        )
    return dtype


class ArtifactKind(StringEnum):
    """Supported engineering artifact categories."""

    SCALAR_QUANTITY = "scalar_quantity"
    TABULAR_DATASET = "tabular_dataset"
    MULTIDIMENSIONAL_ARRAY = "multidimensional_array"
    STRUCTURED_METADATA = "structured_metadata"
    MESH_DESCRIPTOR = "mesh_descriptor"
    SCIENTIFIC_FIELD = "scientific_field"


class ValidationStatus(StringEnum):
    """Distinguishes structural metadata checks from verified content checks."""

    INVALID = "invalid"
    STRUCTURALLY_VALID = "structurally_valid"
    VERIFIED = "verified"


@dataclass(frozen=True, slots=True)
class UnitSpec:
    """Explicit physical unit declaration with verification status."""

    symbol: str
    verified: bool = False
    system: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.symbol, str) or not _UNIT_PATTERN.match(self.symbol):
            raise ValidationError(
                f"Malformed unit symbol: {self.symbol!r}.",
                code="malformed_unit",
                details={"symbol": self.symbol},
            )
        if self.system is not None:
            _require_nonempty_str(self.system, "unit.system")


@dataclass(frozen=True, slots=True)
class CoordinateReference:
    """Explicit coordinate reference frame metadata."""

    frame_id: str
    dimensions: tuple[str, ...] = ()
    crs_authority: str | None = None
    verified: bool = False
    handedness: str | None = None
    origin_description: str | None = None

    def __post_init__(self) -> None:
        _require_nonempty_str(self.frame_id, "coordinate_reference.frame_id")
        for dim_name in self.dimensions:
            _require_nonempty_str(dim_name, "coordinate_reference.dimensions")
        if self.crs_authority is not None:
            _require_nonempty_str(self.crs_authority, "coordinate_reference.crs_authority")
        if self.handedness is not None and self.handedness not in ("right_handed", "left_handed"):
            raise ValidationError(
                f"CoordinateReference.handedness must be 'right_handed' or 'left_handed', "
                f"got {self.handedness!r}.",
                code="invalid_handedness",
            )


@dataclass(frozen=True, slots=True)
class SourceIdentity:
    """Origin identity of an engineering artifact."""

    artifact_id: str
    uri: str | None = None
    producer: str | None = None
    created_at: str | None = None

    def __post_init__(self) -> None:
        _require_nonempty_str(self.artifact_id, "source.artifact_id")
        if self.uri is not None:
            _require_nonempty_str(self.uri, "source.uri")
        if self.producer is not None:
            _require_nonempty_str(self.producer, "source.producer")
        if self.created_at is not None:
            _require_nonempty_str(self.created_at, "source.created_at")


@dataclass(frozen=True, slots=True)
class Checksum:
    """Cryptographic content digest for artifact integrity verification."""

    algorithm: str
    digest: str

    def __post_init__(self) -> None:
        if self.algorithm != "sha256":
            raise ValidationError(
                f"Unsupported checksum algorithm: {self.algorithm!r}. Only 'sha256' is supported.",
                code="invalid_checksum",
                details={"algorithm": self.algorithm},
            )
        if not isinstance(self.digest, str) or not _SHA256_PATTERN.match(self.digest):
            raise ValidationError(
                "SHA-256 checksum digest must be 64 lowercase hexadecimal characters.",
                code="invalid_checksum",
            )


@dataclass(frozen=True, slots=True)
class ProvenanceRecord:
    """Immutable provenance log entry."""

    step: str
    tool: str
    timestamp: str | None = None
    parameters: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_nonempty_str(self.step, "provenance.step")
        _require_nonempty_str(self.tool, "provenance.tool")
        if self.timestamp is not None:
            _require_nonempty_str(self.timestamp, "provenance.timestamp")
        enforce_json_bounds(self.parameters)


@dataclass(frozen=True, slots=True)
class ValidationWarning:
    """Non-fatal warning surfaced during inspection or validation."""

    code: str
    message: str
    field: str | None = None

    def __post_init__(self) -> None:
        _require_nonempty_str(self.code, "warning.code")
        _require_nonempty_str(self.message, "warning.message")


@dataclass(frozen=True, slots=True)
class ValidationReport:
    """Result of validating an artifact, distinguishing structure from content."""

    status: ValidationStatus
    is_valid: bool
    content_verified: bool
    warnings: tuple[ValidationWarning, ...] = ()
    errors: tuple[str, ...] = ()
    metadata_sha256: str | None = None

    def __post_init__(self) -> None:
        if self.content_verified and self.status != ValidationStatus.VERIFIED:
            raise ValidationError(
                "content_verified=True requires status=ValidationStatus.VERIFIED.",
                code="inconsistent_validation_report",
            )
        expected_valid = self.status in (
            ValidationStatus.STRUCTURALLY_VALID,
            ValidationStatus.VERIFIED,
        )
        if self.is_valid != expected_valid:
            raise ValidationError(
                "ValidationReport.is_valid is inconsistent with ValidationReport.status.",
                code="inconsistent_validation_report",
            )


@dataclass(frozen=True, slots=True)
class ScalarQuantity:
    """Contract for a typed scalar engineering quantity."""

    name: str
    value: int | float | bool | str
    dtype: str
    unit: UnitSpec | None = None

    def __post_init__(self) -> None:
        _require_nonempty_str(self.name, "scalar.name")
        _validate_dtype(self.dtype, field_name="scalar.dtype")
        if self.dtype == "bool":
            if not isinstance(self.value, bool):
                raise ValidationError(
                    "Scalar value must be bool for dtype 'bool'.",
                    code="dtype_value_mismatch",
                )
        elif self.dtype in INT_DTYPES:
            if isinstance(self.value, bool) or not isinstance(self.value, int):
                raise ValidationError(
                    f"Scalar value must be int for dtype '{self.dtype}'.",
                    code="dtype_value_mismatch",
                )
        elif self.dtype in FLOAT_DTYPES:
            if isinstance(self.value, bool) or not isinstance(self.value, (int, float)):
                raise ValidationError(
                    f"Scalar value must be numeric for dtype '{self.dtype}'.",
                    code="dtype_value_mismatch",
                )
            if not math.isfinite(float(self.value)):
                raise ValidationError(
                    f"Scalar float value must be finite, got {self.value!r}.",
                    code="nonfinite_number",
                )
        elif self.dtype == "string":
            if not isinstance(self.value, str):
                raise ValidationError(
                    "Scalar value must be str for dtype 'string'.",
                    code="dtype_value_mismatch",
                )
        else:
            raise ValidationError(
                f"ScalarQuantity does not support dtype {self.dtype!r}.",
                code="unsupported_dtype",
            )


@dataclass(frozen=True, slots=True)
class ColumnDescriptor:
    """Typed column definition within a TabularDataset."""

    name: str
    dtype: str
    unit: UnitSpec | None = None
    nullable: bool = False

    def __post_init__(self) -> None:
        _require_nonempty_str(self.name, "column.name")
        _validate_dtype(self.dtype, field_name="column.dtype")


@dataclass(frozen=True, slots=True)
class TabularDataset:
    """Contract for a typed tabular engineering dataset."""

    columns: tuple[ColumnDescriptor, ...]
    row_count: int | None = None

    def __post_init__(self) -> None:
        if not self.columns:
            raise ValidationError(
                "TabularDataset must define at least one column.",
                code="empty_columns",
            )
        seen: set[str] = set()
        for col in self.columns:
            if col.name in seen:
                raise ValidationError(
                    f"Duplicate column name in TabularDataset: {col.name!r}.",
                    code="duplicate_column",
                )
            seen.add(col.name)
        if self.row_count is not None and (
            isinstance(self.row_count, bool)
            or not isinstance(self.row_count, int)
            or self.row_count < 0
        ):
            raise ValidationError(
                f"TabularDataset.row_count must be non-negative, got {self.row_count!r}.",
                code="invalid_row_count",
            )


@dataclass(frozen=True, slots=True)
class MultidimensionalArray:
    """Contract for a typed multidimensional array."""

    shape: tuple[int, ...]
    dtype: str
    axis_names: tuple[str, ...] | None = None
    unit: UnitSpec | None = None

    def __post_init__(self) -> None:
        _validate_shape(self.shape, allow_empty=False)
        _validate_dtype(self.dtype, field_name="array.dtype")
        if self.axis_names is not None:
            if len(self.axis_names) != len(self.shape):
                raise ValidationError(
                    "axis_names length must match array shape rank.",
                    code="inconsistent_axis_names",
                )
            for axis_name in self.axis_names:
                _require_nonempty_str(axis_name, "array.axis_names")


@dataclass(frozen=True, slots=True)
class StructuredMetadata:
    """Contract for bounded, structured engineering metadata."""

    schema_name: str
    entries: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_nonempty_str(self.schema_name, "structured_metadata.schema_name")
        if not isinstance(self.entries, dict):
            raise ValidationError(
                "StructuredMetadata.entries must be a mapping.",
                code="invalid_metadata_entries",
            )
        enforce_json_bounds(self.entries)


@dataclass(frozen=True, slots=True)
class MeshDescriptor:
    """Contract describing an engineering mesh without executing geometry ops."""

    topology: str
    dimension: int
    vertex_count: int
    cell_count: int
    coordinate_dtype: str = "float64"
    coordinate_unit: UnitSpec | None = None

    def __post_init__(self) -> None:
        if self.topology not in MESH_TOPOLOGIES:
            raise ValidationError(
                f"Unsupported mesh topology: {self.topology!r}.",
                code="unsupported_mesh_topology",
            )
        if isinstance(self.dimension, bool) or self.dimension not in (1, 2, 3):
            raise ValidationError(
                f"Mesh dimension must be 1, 2, or 3, got {self.dimension!r}.",
                code="invalid_mesh_dimension",
            )
        for name, val in (("vertex_count", self.vertex_count), ("cell_count", self.cell_count)):
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValidationError(
                    f"Mesh {name} must be a non-negative integer, got {val!r}.",
                    code="invalid_mesh_count",
                )
        if self.coordinate_dtype not in FLOAT_DTYPES:
            raise ValidationError(
                f"Mesh coordinate_dtype must be floating-point, got {self.coordinate_dtype!r}.",
                code="unsupported_dtype",
            )


@dataclass(frozen=True, slots=True)
class ScientificFieldDescriptor:
    """Contract describing a scientific field defined on a domain or mesh."""

    name: str
    location: str
    value_rank: int
    dtype: str
    shape: tuple[int, ...]
    unit: UnitSpec | None = None
    mesh_ref: str | None = None

    def __post_init__(self) -> None:
        _require_nonempty_str(self.name, "field.name")
        if self.location not in FIELD_LOCATIONS:
            raise ValidationError(
                f"Unsupported field location: {self.location!r}.",
                code="unsupported_field_location",
            )
        if (
            isinstance(self.value_rank, bool)
            or not isinstance(self.value_rank, int)
            or self.value_rank < 0
        ):
            raise ValidationError(
                f"Field value_rank must be non-negative, got {self.value_rank!r}.",
                code="invalid_field_rank",
            )
        _validate_dtype(self.dtype, field_name="field.dtype")
        _validate_shape(self.shape, allow_empty=False)
        if len(self.shape) < self.value_rank:
            raise ValidationError(
                "Field shape rank cannot be less than value_rank.",
                code="inconsistent_field_shape",
            )
        if self.mesh_ref is not None:
            _require_nonempty_str(self.mesh_ref, "field.mesh_ref")


ArtifactDescriptor = (
    ScalarQuantity
    | TabularDataset
    | MultidimensionalArray
    | StructuredMetadata
    | MeshDescriptor
    | ScientificFieldDescriptor
)

_KIND_TO_TYPE: dict[ArtifactKind, type[Any]] = {
    ArtifactKind.SCALAR_QUANTITY: ScalarQuantity,
    ArtifactKind.TABULAR_DATASET: TabularDataset,
    ArtifactKind.MULTIDIMENSIONAL_ARRAY: MultidimensionalArray,
    ArtifactKind.STRUCTURED_METADATA: StructuredMetadata,
    ArtifactKind.MESH_DESCRIPTOR: MeshDescriptor,
    ArtifactKind.SCIENTIFIC_FIELD: ScientificFieldDescriptor,
}


@dataclass(frozen=True, slots=True)
class ArtifactMetadata:
    """Canonical metadata envelope for any UEAB engineering artifact."""

    artifact_kind: ArtifactKind
    format_id: str
    format_version: str
    schema_version: str = SCHEMA_VERSION
    shape: tuple[int, ...] | None = None
    dtype: str | None = None
    unit: UnitSpec | None = None
    coordinate_reference: CoordinateReference | None = None
    source: SourceIdentity | None = None
    checksum: Checksum | None = None
    provenance: tuple[ProvenanceRecord, ...] = ()
    warnings: tuple[ValidationWarning, ...] = ()
    extensions: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.schema_version not in SUPPORTED_SCHEMA_VERSIONS:
            raise ValidationError(
                f"Unsupported schema_version: {self.schema_version!r}.",
                code="unsupported_schema_version",
                details={"schema_version": self.schema_version},
            )
        if not isinstance(self.artifact_kind, ArtifactKind):
            raise ValidationError(
                f"Invalid artifact_kind: {self.artifact_kind!r}.",
                code="invalid_artifact_kind",
            )
        _require_nonempty_str(self.format_id, "format_id")
        _require_nonempty_str(self.format_version, "format_version")
        if self.shape is not None:
            _validate_shape(self.shape, allow_empty=True)
        if self.dtype is not None:
            _validate_dtype(self.dtype, field_name="metadata.dtype")
        if not isinstance(self.extensions, dict):
            raise ValidationError(
                "ArtifactMetadata.extensions must be a mapping.",
                code="invalid_extensions",
            )
        enforce_json_bounds(self.extensions)


@dataclass(frozen=True, slots=True)
class ArtifactRecord:
    """Validated pairing of ArtifactMetadata and its typed ArtifactDescriptor."""

    metadata: ArtifactMetadata
    descriptor: ArtifactDescriptor
    data: Any = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        expected_type = _KIND_TO_TYPE[self.metadata.artifact_kind]
        if not isinstance(self.descriptor, expected_type):
            raise ValidationError(
                f"Descriptor type {type(self.descriptor).__name__} does not match "
                f"artifact_kind {self.metadata.artifact_kind.value!r}.",
                code="inconsistent_descriptor",
            )

        desc_dtype = getattr(self.descriptor, "dtype", None)
        if (
            self.metadata.dtype is not None
            and desc_dtype is not None
            and self.metadata.dtype != desc_dtype
        ):
            raise ValidationError(
                f"Metadata dtype {self.metadata.dtype!r} conflicts with descriptor dtype "
                f"{desc_dtype!r}.",
                code="inconsistent_descriptor",
            )

        desc_shape = getattr(self.descriptor, "shape", None)
        if (
            self.metadata.shape is not None
            and desc_shape is not None
            and self.metadata.shape != desc_shape
        ):
            raise ValidationError(
                f"Metadata shape {self.metadata.shape!r} conflicts with descriptor shape "
                f"{desc_shape!r}.",
                code="inconsistent_descriptor",
            )

        desc_unit = getattr(self.descriptor, "unit", None)
        if (
            self.metadata.unit is not None
            and desc_unit is not None
            and self.metadata.unit != desc_unit
        ):
            raise ValidationError(
                "Metadata unit conflicts with descriptor unit.",
                code="inconsistent_descriptor",
            )
