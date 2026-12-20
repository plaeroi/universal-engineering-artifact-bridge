"""Tests for UEAB typed artifact contracts and strict validation."""

from __future__ import annotations

import math

import pytest

from ueab.contracts import (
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
)
from ueab.exceptions import ValidationError


def test_all_six_descriptor_contracts_construct_cleanly() -> None:
    unit_m = UnitSpec(symbol="m", verified=True, system="SI")
    scalar = ScalarQuantity(name="reynolds", value=1.5e6, dtype="float64")
    table = TabularDataset(
        columns=(
            ColumnDescriptor(name="time", dtype="float64", unit=UnitSpec("s", verified=True)),
            ColumnDescriptor(name="drag", dtype="float64", unit=UnitSpec("N", verified=True)),
        ),
        row_count=100,
    )
    array = MultidimensionalArray(
        shape=(4, 8, 8),
        dtype="float32",
        axis_names=("t", "x", "y"),
        unit=unit_m,
    )
    structured = StructuredMetadata(schema_name="solver-config", entries={"tol": 1e-6})
    mesh = MeshDescriptor(
        topology="unstructured",
        dimension=3,
        vertex_count=1024,
        cell_count=4096,
        coordinate_dtype="float64",
        coordinate_unit=unit_m,
    )
    field_desc = ScientificFieldDescriptor(
        name="velocity",
        location="cell",
        value_rank=1,
        dtype="float64",
        shape=(4096, 3),
        unit=UnitSpec("m/s", verified=True),
        mesh_ref="mesh-01",
    )

    assert scalar.name == "reynolds"
    assert len(table.columns) == 2
    assert array.shape == (4, 8, 8)
    assert structured.entries["tol"] == 1e-6
    assert mesh.cell_count == 4096
    assert field_desc.location == "cell"


@pytest.mark.parametrize("bad_version", ["0.9", "2.0", "", "latest"])
def test_unknown_schema_version_rejected(bad_version: str) -> None:
    with pytest.raises(ValidationError) as exc_info:
        ArtifactMetadata(
            schema_version=bad_version,
            artifact_kind=ArtifactKind.STRUCTURED_METADATA,
            format_id="ueab-manifest",
            format_version="1.0",
        )
    assert exc_info.value.code == "unsupported_schema_version"


@pytest.mark.parametrize("bad_dtype", ["float128", "object", "pickle", ""])
def test_unsupported_dtype_rejected(bad_dtype: str) -> None:
    with pytest.raises(ValidationError) as exc_info:
        MultidimensionalArray(shape=(2, 3), dtype=bad_dtype)
    assert exc_info.value.code == "unsupported_dtype"


@pytest.mark.parametrize("bad_unit", ["", "m / s", "kg\n", "invalid unit!", "a" * 65])
def test_malformed_unit_rejected(bad_unit: str) -> None:
    with pytest.raises(ValidationError) as exc_info:
        UnitSpec(symbol=bad_unit)
    assert exc_info.value.code == "malformed_unit"


@pytest.mark.parametrize("bad_shape", [(), (-1, 2), (True, 2), (1,) * 17])
def test_invalid_array_shape_rejected(bad_shape: tuple[int, ...]) -> None:
    with pytest.raises(ValidationError) as exc_info:
        MultidimensionalArray(shape=bad_shape, dtype="float64")
    assert exc_info.value.code == "invalid_shape"


@pytest.mark.parametrize("nonfinite", [math.nan, math.inf, -math.inf])
def test_nonfinite_numeric_metadata_rejected(nonfinite: float) -> None:
    with pytest.raises(ValidationError) as exc_info:
        ScalarQuantity(name="bad", value=nonfinite, dtype="float64")
    assert exc_info.value.code == "nonfinite_number"

    with pytest.raises(ValidationError) as exc_info2:
        StructuredMetadata(schema_name="cfg", entries={"bad": nonfinite})
    assert exc_info2.value.code == "nonfinite_number"


@pytest.mark.parametrize(
    ("algo", "digest"),
    [
        ("md5", "a" * 64),
        ("sha256", "not-hex"),
        ("sha256", "A" * 64),
        ("sha256", "a" * 63),
    ],
)
def test_invalid_checksum_rejected(algo: str, digest: str) -> None:
    with pytest.raises(ValidationError) as exc_info:
        Checksum(algorithm=algo, digest=digest)
    assert exc_info.value.code == "invalid_checksum"


def test_inconsistent_artifact_record_rejected() -> None:
    meta = ArtifactMetadata(
        artifact_kind=ArtifactKind.MULTIDIMENSIONAL_ARRAY,
        format_id="ueab-manifest",
        format_version="1.0",
        shape=(2, 2),
        dtype="float64",
    )
    wrong_kind_desc = ScalarQuantity(name="x", value=1.0, dtype="float64")
    with pytest.raises(ValidationError) as exc_info:
        ArtifactRecord(metadata=meta, descriptor=wrong_kind_desc)
    assert exc_info.value.code == "inconsistent_descriptor"

    mismatched_dtype_desc = MultidimensionalArray(shape=(2, 2), dtype="float32")
    with pytest.raises(ValidationError) as exc_info2:
        ArtifactRecord(metadata=meta, descriptor=mismatched_dtype_desc)
    assert exc_info2.value.code == "inconsistent_descriptor"


def test_validation_report_enforces_distinction_between_structural_and_verified() -> None:
    with pytest.raises(ValidationError):
        ValidationReport(
            status=ValidationStatus.STRUCTURALLY_VALID,
            is_valid=True,
            content_verified=True,
        )

    report = ValidationReport(
        status=ValidationStatus.STRUCTURALLY_VALID,
        is_valid=True,
        content_verified=False,
    )
    assert report.is_valid is True
    assert report.content_verified is False


def test_metadata_preserves_extensions_and_provenance() -> None:
    meta = ArtifactMetadata(
        artifact_kind=ArtifactKind.STRUCTURED_METADATA,
        format_id="ueab-manifest",
        format_version="1.0",
        coordinate_reference=CoordinateReference(frame_id="NED", dimensions=("x", "y", "z")),
        source=SourceIdentity(artifact_id="run-001", producer="solver-x"),
        checksum=Checksum(algorithm="sha256", digest="0" * 64),
        provenance=(ProvenanceRecord(step="export", tool="ueab", parameters={"v": 1}),),
        extensions={"domain_tag": "aero-cfd"},
    )
    assert meta.extensions["domain_tag"] == "aero-cfd"
