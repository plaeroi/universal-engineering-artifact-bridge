"""Verified, fail-closed conversion execution engine for UEAB Phase 2."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ueab.adapters import FormatAdapter
from ueab.contracts import (
    FLOAT_DTYPES,
    INT_DTYPES,
    ArtifactKind,
    ArtifactMetadata,
    ArtifactRecord,
    CoordinateReference,
    MultidimensionalArray,
    ProvenanceRecord,
    TabularDataset,
    UnitSpec,
    ValidationReport,
)
from ueab.exceptions import UnsupportedConversionError, ValidationError
from ueab.planning import ConversionPlan, plan_conversion
from ueab.registry import AdapterRegistry
from ueab.safety import validate_safe_path


@dataclass(frozen=True, slots=True)
class ConversionResult:
    """Outcome of a verified artifact conversion."""

    plan: ConversionPlan
    output_path: Path
    source_record: ArtifactRecord
    output_record: ArtifactRecord
    validation_report: ValidationReport


def _resolve_adapter(
    registry: AdapterRegistry,
    path: Path,
    format_id: str | None,
) -> FormatAdapter:
    if format_id is not None:
        return registry.get(format_id)
    return registry.detect(path)


def _cast_nested_list(data: Any, target_dtype: str) -> Any:
    if isinstance(data, list):
        return [_cast_nested_list(item, target_dtype) for item in data]
    if target_dtype in FLOAT_DTYPES:
        val = float(data)
        if not math.isfinite(val):
            raise ValidationError("Nonfinite float during conversion.", code="nonfinite_number")
        return val
    if target_dtype in INT_DTYPES:
        return int(data)
    if target_dtype == "bool":
        return bool(data)
    return data


def _check_json_finite(data: Any) -> None:
    if isinstance(data, list):
        for item in data:
            _check_json_finite(item)
    elif isinstance(data, float) and not math.isfinite(data):
        raise UnsupportedConversionError(
            "Cannot convert array containing NaN or Infinity to JSON.",
            code="nonfinite_array_for_json",
        )


def convert_artifact(
    source_path: str | Path,
    destination_path: str | Path,
    registry: AdapterRegistry,
    *,
    source_format: str | None = None,
    destination_format: str | None = None,
    target_dtype: str | None = None,
    target_unit: UnitSpec | None = None,
    target_coordinate_reference: CoordinateReference | None = None,
    target_shape: tuple[int, ...] | None = None,
    approved_decisions: frozenset[str] = frozenset(),
    root: str | Path | None = None,
) -> ConversionResult:
    """Plan, validate, execute, and post-verify a supported artifact conversion."""
    # Constrain both paths before detection, reads, or writes, including when
    # callers explicitly select adapters and bypass registry detection.
    src_path = validate_safe_path(source_path, root=root, must_exist=True)
    dst_path = validate_safe_path(destination_path, root=root, must_exist=False)

    src_adapter = _resolve_adapter(registry, src_path, source_format)
    if destination_format is not None:
        dst_adapter = registry.get(destination_format)
    else:
        ext = dst_path.suffix.lower()
        dst_adapter = _adapter_for_extension(registry, dst_path, ext)

    # 1. Preflight validation of source artifact.
    src_validation = src_adapter.validate(src_path)
    if not src_validation.is_valid:
        raise UnsupportedConversionError(
            f"Source artifact failed preflight validation: {src_validation.errors}",
            code="preflight_validation_failed",
        )

    src_record = src_adapter.read(src_path)

    # 2. Explicit conversion plan.
    plan = plan_conversion(
        src_record,
        src_adapter,
        dst_adapter,
        target_dtype=target_dtype,
        target_unit=target_unit,
        target_coordinate_reference=target_coordinate_reference,
        target_shape=target_shape,
    )

    missing_approvals = [
        d.decision_id
        for d in plan.required_user_decisions
        if d.decision_id not in approved_decisions
    ]
    if missing_approvals:
        raise UnsupportedConversionError(
            f"Conversion requires explicit user approval for: {missing_approvals}",
            code="approval_required",
            details={"required_decisions": missing_approvals},
        )

    # Phase 2 does not implement physical unit scaling or coordinate-frame math.
    if target_unit is not None and target_unit != src_record.metadata.unit:
        raise UnsupportedConversionError(
            "Unit conversion execution is not implemented in Phase 2.",
            code="unit_conversion_not_implemented",
        )
    if (
        target_coordinate_reference is not None
        and target_coordinate_reference != src_record.metadata.coordinate_reference
    ):
        raise UnsupportedConversionError(
            "Coordinate-frame transformation execution is not implemented in Phase 2.",
            code="coordinate_transform_not_implemented",
        )

    # 3. Execute supported data-model conversion.
    out_record = _transform_record(
        src_record,
        src_format=src_adapter.capabilities.format_id,
        dst_format=dst_adapter.capabilities.format_id,
        target_dtype=target_dtype,
    )

    # 4. Atomic write via destination adapter.
    dst_adapter.write(out_record, dst_path)

    # 5. Post-conversion verification.
    post_report = dst_adapter.validate(dst_path)
    if not post_report.is_valid:
        raise UnsupportedConversionError(
            f"Post-conversion validation failed: {post_report.errors}",
            code="post_validation_failed",
        )
    verified_output = dst_adapter.read(dst_path)

    return ConversionResult(
        plan=plan,
        output_path=dst_path,
        source_record=src_record,
        output_record=verified_output,
        validation_report=post_report,
    )


def _adapter_for_extension(
    registry: AdapterRegistry,
    dst_path: Path,
    ext: str,
) -> FormatAdapter:
    for caps in registry.list_capabilities():
        if any(dst_path.name.lower().endswith(e) for e in caps.extensions):
            return registry.get(caps.format_id)
    raise UnsupportedConversionError(
        (
            f"Cannot infer destination format from extension "
            f"{ext!r}. Specify destination_format explicitly."
        ),
        code="unknown_destination_format",
    )


def _transform_record(
    src: ArtifactRecord,
    *,
    src_format: str,
    dst_format: str,
    target_dtype: str | None,
) -> ArtifactRecord:
    kind = src.metadata.artifact_kind
    provenance = (
        *src.metadata.provenance,
        ProvenanceRecord(
            step="convert",
            tool="ueab.converter",
            parameters={"from": src_format, "to": dst_format},
        ),
    )

    if kind == ArtifactKind.TABULAR_DATASET and {src_format, dst_format} <= {"csv", "json-data"}:
        assert isinstance(src.descriptor, TabularDataset)
        out_meta = ArtifactMetadata(
            artifact_kind=ArtifactKind.TABULAR_DATASET,
            format_id=dst_format,
            format_version="1.0",
            shape=src.metadata.shape,
            provenance=provenance,
        )
        return ArtifactRecord(metadata=out_meta, descriptor=src.descriptor, data=src.data)

    if kind == ArtifactKind.MULTIDIMENSIONAL_ARRAY and {src_format, dst_format} <= {
        "json-data",
        "numpy-npy",
    }:
        assert isinstance(src.descriptor, MultidimensionalArray)
        effective_dtype = target_dtype or src.descriptor.dtype
        if effective_dtype in ("complex64", "complex128") and dst_format == "json-data":
            raise UnsupportedConversionError(
                "Complex dtypes cannot be losslessly represented in JSON.",
                code="unsupported_complex_json",
            )

        data = src.data
        if src_format == "numpy-npy":
            # Convert numpy ndarray to nested Python lists for JSON or cast for npy.
            if target_dtype is not None:
                data = data.astype(target_dtype)
            if dst_format == "json-data":
                data = data.tolist()
                _check_json_finite(data)
        elif src_format == "json-data" and target_dtype is not None:
            data = _cast_nested_list(data, target_dtype)

        out_desc = MultidimensionalArray(
            shape=src.descriptor.shape,
            dtype=effective_dtype,
            axis_names=src.descriptor.axis_names,
            unit=src.descriptor.unit,
        )
        out_meta = ArtifactMetadata(
            artifact_kind=ArtifactKind.MULTIDIMENSIONAL_ARRAY,
            format_id=dst_format,
            format_version="1.0",
            shape=src.descriptor.shape,
            dtype=effective_dtype,
            unit=src.metadata.unit,
            coordinate_reference=src.metadata.coordinate_reference,
            provenance=provenance,
        )
        return ArtifactRecord(metadata=out_meta, descriptor=out_desc, data=data)

    raise UnsupportedConversionError(
        f"Conversion from '{src_format}' to '{dst_format}' for '{kind.value}' is not supported.",
        code="unsupported_conversion_pair",
    )
