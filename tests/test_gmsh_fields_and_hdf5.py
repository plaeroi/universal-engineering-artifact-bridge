"""Tests for Gmsh 2.2 $NodeData/$ElementData fields, time steps, and HDF5 schema."""

from __future__ import annotations

from pathlib import Path

import pytest

from ueab.exceptions import UnsupportedFormatError, ValidationError
from ueab.gmsh_adapter import Gmsh22Adapter
from ueab.hdf5_adapter import HDF5_SCHEMA_VERSION, HDF5Adapter
from ueab.mesh_contracts import (
    FieldArray,
    FieldAssociation,
    FieldDataset,
    Mesh,
    MeshCell,
    MeshCellType,
    MeshGeometry,
    MeshPoint,
    MeshTopology,
    TimeStepMetadata,
)
from ueab.mesh_validation import validate_mesh


def test_gmsh_node_and_element_data_time_series_round_trip(tmp_path: Path) -> None:
    mesh = Mesh(
        geometry=MeshGeometry(
            spatial_dimension=3,
            points=(
                MeshPoint(10, (0.0, 0.0, 0.0)),
                MeshPoint(20, (1.0, 0.0, 0.0)),
                MeshPoint(30, (0.0, 1.0, 0.0)),
                MeshPoint(40, (0.0, 0.0, 1.0)),
            ),
        ),
        topology=MeshTopology(
            cells=(MeshCell(100, MeshCellType.TETRA, (10, 20, 30, 40), region_tag=1),),
            topological_dimension=3,
        ),
        fields=FieldDataset(
            fields=(
                FieldArray(
                    name="temperature",
                    association=FieldAssociation.POINT,
                    tensor_rank=0,
                    dtype="float64",
                    values=(300.0, 301.0, 302.0, 303.0),
                    time_step=TimeStepMetadata(step_index=0, time_value=0.0),
                ),
                FieldArray(
                    name="temperature",
                    association=FieldAssociation.POINT,
                    tensor_rank=0,
                    dtype="float64",
                    values=(310.0, 311.0, 312.0, 313.0),
                    time_step=TimeStepMetadata(step_index=1, time_value=0.5),
                ),
                FieldArray(
                    name="velocity",
                    association=FieldAssociation.CELL,
                    tensor_rank=1,
                    dtype="float64",
                    values=((1.0, 2.0, 3.0),),
                    time_step=TimeStepMetadata(step_index=0, time_value=0.0),
                ),
            )
        ),
    )

    msh_path = tmp_path / "transient.msh"
    adapter = Gmsh22Adapter()
    adapter.write_mesh(mesh, msh_path)

    reloaded = adapter.read_mesh(msh_path)
    assert validate_mesh(reloaded, file_integrity_verified=True).is_valid is True
    assert len(reloaded.fields.fields) == 3
    assert reloaded.fields.fields[0].time_step == TimeStepMetadata(step_index=0, time_value=0.0)
    assert reloaded.fields.fields[1].time_step == TimeStepMetadata(step_index=1, time_value=0.5)
    assert reloaded.fields.fields[1].values == (310.0, 311.0, 312.0, 313.0)
    assert reloaded.fields.fields[2].association == FieldAssociation.CELL
    assert reloaded.fields.fields[2].values == ((1.0, 2.0, 3.0),)


@pytest.mark.parametrize(
    ("section", "expected_code"),
    [
        (
            '$NodeData\n1\n"T"\n1\n0.0\n4\n0\n1\n4\n1\n1 1.0\n2 2.0\n3 3.0\n4 4.0\n$EndNodeData\n',
            "unsupported_gmsh_partitioned_field",
        ),
        (
            '$NodeData\n1\n"T"\n1\n0.0\n3\n0\n1\n2\n1 1.0\n2 2.0\n$EndNodeData\n',
            "sparse_gmsh_field",
        ),
        (
            '$NodeData\n1\n"T"\n1\n0.0\n3\n0\n1\n4\n1 1.0\n1 2.0\n3 3.0\n4 4.0\n$EndNodeData\n',
            "duplicate_entity_id",
        ),
        (
            '$NodeData\n1\n"T"\n1\n0.0\n3\n0\n1\n4\n1 1.0\n2 2.0\n3 3.0\n99 4.0\n$EndNodeData\n',
            "missing_entity_id",
        ),
    ],
)
def test_gmsh_rejects_partitioned_sparse_duplicate_and_missing_field_ids(
    tmp_path: Path,
    section: str,
    expected_code: str,
) -> None:
    base = (
        "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n"
        "$Nodes\n4\n1 0 0 0\n2 1 0 0\n3 0 1 0\n4 0 0 1\n$EndNodes\n"
        "$Elements\n1\n1 4 0 1 2 3 4\n$EndElements\n"
    )
    path = tmp_path / "bad_field.msh"
    path.write_text(base + section, encoding="ascii")

    with pytest.raises(ValidationError) as exc_info:
        Gmsh22Adapter().read_mesh(path)
    assert exc_info.value.code == expected_code


def test_hdf5_schema_layout_and_optional_dependency_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("ueab.hdf5_adapter._h5py", None)
    adapter = HDF5Adapter()
    assert adapter.layout.schema_version == HDF5_SCHEMA_VERSION
    assert adapter.layout.points_dataset == "/geometry/points"

    with pytest.raises(ValidationError):
        HDF5Adapter(compression="lz4_untrusted")

    h5_path = tmp_path / "sample.h5"
    h5_path.write_bytes(b"")
    with pytest.raises(UnsupportedFormatError) as exc_info:
        adapter.read_mesh(h5_path)
    assert exc_info.value.code == "optional_dependency_missing"
