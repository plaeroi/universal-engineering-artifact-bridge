"""Strict JSON data adapter for tabular datasets, arrays, scalars, and structured metadata."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from ueab.adapters import AdapterCapabilities
from ueab.contracts import (
    ArtifactKind,
    ArtifactMetadata,
    ArtifactRecord,
    Checksum,
    ColumnDescriptor,
    MultidimensionalArray,
    ScalarQuantity,
    StructuredMetadata,
    TabularDataset,
    ValidationReport,
    ValidationStatus,
)
from ueab.exceptions import UEABError, ValidationError
from ueab.safety import (
    DEFAULT_LIMITS,
    SafetyLimits,
    atomic_write_bytes,
    parse_strict_json,
    read_bounded_bytes,
)
from ueab.serialization import canonical_json_bytes, sha256_hex


def _infer_primitive_dtype(values: list[Any]) -> str:
    if not values:
        return "string"
    if all(isinstance(v, bool) for v in values):
        return "bool"
    if all(isinstance(v, int) and not isinstance(v, bool) for v in values):
        return "int64"
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
        return "float64"
    if all(isinstance(v, str) for v in values):
        return "string"
    raise ValidationError(
        "JSON array contains mixed or unsupported element types.",
        code="heterogeneous_json_array",
    )


def _measure_rectangular_array(data: list[Any]) -> tuple[tuple[int, ...], list[Any]]:
    """Validate that a nested JSON list is rectangular and return (shape, flat_leaves)."""
    if not data:
        raise ValidationError("Empty JSON array has indeterminate shape.", code="empty_json_array")

    first_is_list = isinstance(data[0], list)
    for item in data:
        if isinstance(item, list) != first_is_list:
            raise ValidationError("Ragged JSON array is not permitted.", code="ragged_array")

    if not first_is_list:
        return (len(data),), list(data)

    sub_shapes: list[tuple[int, ...]] = []
    leaves: list[Any] = []
    for item in data:
        sub_shape, sub_leaves = _measure_rectangular_array(item)
        sub_shapes.append(sub_shape)
        leaves.extend(sub_leaves)

    expected = sub_shapes[0]
    for s in sub_shapes[1:]:
        if s != expected:
            raise ValidationError("Ragged JSON array is not permitted.", code="ragged_array")
    return (len(data), *expected), leaves


class JSONDataAdapter:
    """Adapter for schema-aware JSON datasets, arrays, scalars, and structured objects."""

    def __init__(self, *, limits: SafetyLimits = DEFAULT_LIMITS) -> None:
        self._limits = limits
        self._capabilities = AdapterCapabilities(
            format_id="json-data",
            format_version="1.0",
            extensions=(".json",),
            supported_kinds=frozenset(
                {
                    ArtifactKind.SCALAR_QUANTITY,
                    ArtifactKind.TABULAR_DATASET,
                    ArtifactKind.MULTIDIMENSIONAL_ARRAY,
                    ArtifactKind.STRUCTURED_METADATA,
                }
            ),
            can_inspect=True,
            can_validate=True,
            can_read=True,
            can_write=True,
            supports_streaming=False,
        )

    @property
    def capabilities(self) -> AdapterCapabilities:
        return self._capabilities

    def detect(self, path: Path, head_bytes: bytes | None = None) -> bool:
        if path.name.lower().endswith(".ueab.json"):
            return False
        if path.suffix.lower() != ".json":
            return False
        return not (head_bytes is not None and b'"ueab_manifest"' in head_bytes)

    def inspect(self, path: Path) -> ArtifactRecord:
        record = self.read(path)
        return ArtifactRecord(metadata=record.metadata, descriptor=record.descriptor)

    def validate(self, path: Path) -> ValidationReport:
        try:
            record = self.read(path)
        except UEABError as exc:
            return ValidationReport(
                status=ValidationStatus.INVALID,
                is_valid=False,
                content_verified=False,
                errors=(str(exc),),
            )
        return ValidationReport(
            status=ValidationStatus.VERIFIED,
            is_valid=True,
            content_verified=True,
            warnings=record.metadata.warnings,
        )

    def read(self, path: Path) -> ArtifactRecord:
        raw_bytes = read_bounded_bytes(path, limits=self._limits)
        digest = sha256_hex(raw_bytes)
        parsed = parse_strict_json(raw_bytes, limits=self._limits)
        checksum = Checksum(algorithm="sha256", digest=digest)

        if isinstance(parsed, dict):
            descriptor = StructuredMetadata(schema_name="json-object", entries=parsed)
            metadata = ArtifactMetadata(
                artifact_kind=ArtifactKind.STRUCTURED_METADATA,
                format_id="json-data",
                format_version="1.0",
                checksum=checksum,
            )
            return ArtifactRecord(metadata=metadata, descriptor=descriptor, data=parsed)

        if isinstance(parsed, list):
            if parsed and all(isinstance(row, dict) for row in parsed):
                return self._build_tabular_record(parsed, checksum)
            return self._build_array_record(parsed, checksum)

        if isinstance(parsed, bool):
            dtype = "bool"
        elif isinstance(parsed, int):
            dtype = "int64"
        elif isinstance(parsed, float):
            if not math.isfinite(parsed):
                raise ValidationError("Nonfinite JSON scalar.", code="nonfinite_number")
            dtype = "float64"
        elif isinstance(parsed, str):
            dtype = "string"
        else:
            raise ValidationError(
                f"Unsupported top-level JSON value type: {type(parsed).__name__}.",
                code="unsupported_json_root",
            )

        scalar_desc = ScalarQuantity(name="value", value=parsed, dtype=dtype)
        metadata = ArtifactMetadata(
            artifact_kind=ArtifactKind.SCALAR_QUANTITY,
            format_id="json-data",
            format_version="1.0",
            dtype=dtype,
            checksum=checksum,
        )
        return ArtifactRecord(metadata=metadata, descriptor=scalar_desc, data=parsed)

    def _build_tabular_record(
        self,
        rows: list[dict[str, Any]],
        checksum: Checksum,
    ) -> ArtifactRecord:
        first_keys = list(rows[0].keys())
        if not first_keys:
            raise ValidationError(
                "JSON tabular rows must have at least one column.", code="empty_columns"
            )
        expected_key_set = set(first_keys)
        for idx, row in enumerate(rows[1:], start=1):
            if set(row.keys()) != expected_key_set:
                raise ValidationError(
                    f"JSON tabular row {idx} has inconsistent keys.",
                    code="inconsistent_tabular_keys",
                )

        columns: list[ColumnDescriptor] = []
        for col_name in first_keys:
            vals = [row[col_name] for row in rows]
            nullable = any(v is None for v in vals)
            non_null = [v for v in vals if v is not None]
            dtype = _infer_primitive_dtype(non_null)
            columns.append(ColumnDescriptor(name=col_name, dtype=dtype, nullable=nullable))

        row_count = len(rows)
        descriptor = TabularDataset(columns=tuple(columns), row_count=row_count)
        metadata = ArtifactMetadata(
            artifact_kind=ArtifactKind.TABULAR_DATASET,
            format_id="json-data",
            format_version="1.0",
            shape=(row_count, len(columns)),
            checksum=checksum,
        )
        return ArtifactRecord(metadata=metadata, descriptor=descriptor, data=rows)

    def _build_array_record(self, arr: list[Any], checksum: Checksum) -> ArtifactRecord:
        shape, leaves = _measure_rectangular_array(arr)
        dtype = _infer_primitive_dtype(leaves)
        descriptor = MultidimensionalArray(shape=shape, dtype=dtype)
        metadata = ArtifactMetadata(
            artifact_kind=ArtifactKind.MULTIDIMENSIONAL_ARRAY,
            format_id="json-data",
            format_version="1.0",
            shape=shape,
            dtype=dtype,
            checksum=checksum,
        )
        return ArtifactRecord(metadata=metadata, descriptor=descriptor, data=arr)

    def write(self, record: ArtifactRecord, path: Path) -> None:
        if isinstance(record.descriptor, StructuredMetadata):
            payload: Any = record.data if record.data is not None else record.descriptor.entries
        elif isinstance(record.descriptor, ScalarQuantity):
            payload = record.data if record.data is not None else record.descriptor.value
        elif isinstance(record.descriptor, (TabularDataset, MultidimensionalArray)):
            if record.data is None:
                raise ValidationError(
                    (
                        f"JSONDataAdapter.write requires data for "
                        f"{record.metadata.artifact_kind.value}."
                    ),
                    code="missing_data",
                )
            payload = record.data
        else:
            raise ValidationError(
                f"JSONDataAdapter does not support writing {record.metadata.artifact_kind.value}.",
                code="unsupported_artifact_kind",
            )

        encoded = canonical_json_bytes(payload)
        atomic_write_bytes(path, encoded)
