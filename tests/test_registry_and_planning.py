"""Tests for AdapterRegistry and fail-closed ConversionPlan."""

from __future__ import annotations

from pathlib import Path

import pytest

from ueab.adapters import AdapterCapabilities
from ueab.contracts import (
    ArtifactKind,
    ArtifactMetadata,
    ArtifactRecord,
    CoordinateReference,
    MultidimensionalArray,
    UnitSpec,
    ValidationReport,
    ValidationStatus,
)
from ueab.exceptions import RegistryError, UnsupportedConversionError, UnsupportedFormatError
from ueab.manifest_adapter import ManifestAdapter
from ueab.planning import plan_conversion
from ueab.registry import AdapterRegistry


class _ReadOnlyAdapter:
    def __init__(self, format_id: str = "readonly-fmt") -> None:
        self._caps = AdapterCapabilities(
            format_id=format_id,
            format_version="1.0",
            extensions=(".ro",),
            supported_kinds=frozenset({ArtifactKind.MULTIDIMENSIONAL_ARRAY}),
            can_read=True,
            can_write=False,
        )

    @property
    def capabilities(self) -> AdapterCapabilities:
        return self._caps

    def detect(self, path: Path, head_bytes: bytes | None = None) -> bool:
        return path.suffix == ".ro"

    def inspect(self, path: Path) -> ArtifactRecord:
        raise NotImplementedError

    def validate(self, path: Path) -> ValidationReport:
        return ValidationReport(
            status=ValidationStatus.STRUCTURALLY_VALID,
            is_valid=True,
            content_verified=False,
        )

    def read(self, path: Path) -> ArtifactRecord:
        raise NotImplementedError

    def write(self, record: ArtifactRecord, path: Path) -> None:
        raise NotImplementedError


def test_registry_deterministic_order_and_duplicate_rejection() -> None:
    reg = AdapterRegistry()
    reg.register(ManifestAdapter())
    reg.register(_ReadOnlyAdapter("beta-fmt"))

    assert reg.format_ids() == ("ueab-manifest", "beta-fmt")

    with pytest.raises(RegistryError) as exc_info:
        reg.register(ManifestAdapter())
    assert exc_info.value.code == "duplicate_adapter"


def test_registry_rejects_non_adapter_and_unknown_format() -> None:
    reg = AdapterRegistry()
    with pytest.raises(RegistryError) as exc_info:
        reg.register(object())  # type: ignore[arg-type]
    assert exc_info.value.code == "invalid_adapter"

    with pytest.raises(UnsupportedFormatError) as exc_info2:
        reg.get("nonexistent-format")
    assert exc_info2.value.code == "unsupported_format"


def test_registry_detect_rejects_unsupported_file(tmp_path: Path) -> None:
    unknown_file = tmp_path / "data.bin"
    unknown_file.write_bytes(b"\x00\x01\x02\x03")

    reg = AdapterRegistry()
    reg.register(ManifestAdapter())
    with pytest.raises(UnsupportedFormatError) as exc_info:
        reg.detect(unknown_file)
    assert exc_info.value.code == "unsupported_format"


def _make_array_record(
    *,
    dtype: str = "float64",
    unit: UnitSpec | None = None,
    coord: CoordinateReference | None = None,
) -> ArtifactRecord:
    return ArtifactRecord(
        metadata=ArtifactMetadata(
            artifact_kind=ArtifactKind.MULTIDIMENSIONAL_ARRAY,
            format_id="ueab-manifest",
            format_version="1.0",
            shape=(10, 20),
            dtype=dtype,
            unit=unit,
            coordinate_reference=coord,
        ),
        descriptor=MultidimensionalArray(shape=(10, 20), dtype=dtype, unit=unit),
    )


def test_conversion_plan_rejects_unwritable_destination_and_implicit_reshape() -> None:
    src = ManifestAdapter()
    ro = _ReadOnlyAdapter()
    record = _make_array_record()

    with pytest.raises(UnsupportedConversionError) as exc_info:
        plan_conversion(record, src, ro)
    assert exc_info.value.code == "destination_not_writable"

    with pytest.raises(UnsupportedConversionError) as exc_info2:
        plan_conversion(record, src, src, target_shape=(20, 10))
    assert exc_info2.value.code == "unsupported_reshape"


def test_conversion_plan_rejects_unverified_unit_and_coordinate_changes() -> None:
    src = ManifestAdapter()
    record = _make_array_record(
        unit=UnitSpec("m", verified=False),
        coord=CoordinateReference(frame_id="ENU", verified=False),
    )

    with pytest.raises(UnsupportedConversionError) as exc_info:
        plan_conversion(record, src, src, target_unit=UnitSpec("mm", verified=True))
    assert exc_info.value.code == "unverified_source_unit"

    with pytest.raises(UnsupportedConversionError) as exc_info2:
        plan_conversion(
            record,
            src,
            src,
            target_coordinate_reference=CoordinateReference(frame_id="NED", verified=True),
        )
    assert exc_info2.value.code == "unverified_coordinate_reference"


def test_conversion_plan_records_lossy_precision_and_required_decisions() -> None:
    src = ManifestAdapter()
    record = _make_array_record(
        dtype="float64",
        unit=UnitSpec("m", verified=True),
        coord=CoordinateReference(frame_id="ENU", verified=True),
    )

    plan = plan_conversion(
        record,
        src,
        src,
        target_dtype="float32",
        target_unit=UnitSpec("mm", verified=True),
    )
    assert plan.can_proceed is False
    categories = {loss.category for loss in plan.potential_information_loss}
    assert "precision_loss" in categories
    assert "unit_conversion" in categories
    decision_ids = {d.decision_id for d in plan.required_user_decisions}
    assert "approve_lossy_dtype_cast" in decision_ids
    assert "approve_unit_conversion" in decision_ids
