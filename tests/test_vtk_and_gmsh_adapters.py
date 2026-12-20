"""Tests for VTKLegacyAdapter, Gmsh22Adapter, and HDF5Adapter."""

from __future__ import annotations

from pathlib import Path

import pytest

from ueab.exceptions import SecurityError, UnsupportedFormatError, ValidationError
from ueab.gmsh_adapter import Gmsh22Adapter
from ueab.hdf5_adapter import HDF5Adapter
from ueab.mesh_contracts import (
    FieldArray,
    FieldAssociation,
    FieldDataset,
    Mesh,
    MeshBoundaryGroup,
    MeshCell,
    MeshCellType,
    MeshGeometry,
    MeshPoint,
    MeshRegion,
    MeshTopology,
)
from ueab.vtk_adapter import VTKLegacyAdapter


def _sample_tet_mesh_with_fields() -> Mesh:
    return Mesh(
        geometry=MeshGeometry(
            spatial_dimension=3,
            points=(
                MeshPoint(0, (0.0, 0.0, 0.0)),
                MeshPoint(1, (1.0, 0.0, 0.0)),
                MeshPoint(2, (0.0, 1.0, 0.0)),
                MeshPoint(3, (0.0, 0.0, 1.0)),
            ),
            dtype="float64",
        ),
        topology=MeshTopology(
            cells=(MeshCell(0, MeshCellType.TETRA, (0, 1, 2, 3)),),
            topological_dimension=3,
        ),
        fields=FieldDataset(
            fields=(
                FieldArray(
                    name="temperature",
                    association=FieldAssociation.POINT,
                    tensor_rank=0,
                    dtype="float64",
                    values=(300.0, 305.0, 310.0, 315.0),
                ),
                FieldArray(
                    name="velocity",
                    association=FieldAssociation.POINT,
                    tensor_rank=1,
                    dtype="float64",
                    values=((1.0, 0.0, 0.0), (1.0, 0.1, 0.0), (1.0, 0.2, 0.0), (1.0, 0.3, 0.0)),
                ),
                FieldArray(
                    name="pressure",
                    association=FieldAssociation.CELL,
                    tensor_rank=0,
                    dtype="float64",
                    values=(101325.0,),
                ),
            )
        ),
    )


def test_vtk_legacy_ascii_round_trip_with_fields(tmp_path: Path) -> None:
    adapter = VTKLegacyAdapter()
    mesh = _sample_tet_mesh_with_fields()
    vtk_path = tmp_path / "tet.vtk"
    adapter.write_mesh(mesh, vtk_path)

    report = adapter.validate(vtk_path)
    assert report.is_valid is True
    assert report.content_verified is True

    reloaded = adapter.read_mesh(vtk_path)
    assert len(reloaded.geometry.points) == 4
    assert len(reloaded.topology.cells) == 1
    assert reloaded.topology.cells[0].cell_type == MeshCellType.TETRA
    assert len(reloaded.fields.fields) == 3
    assert reloaded.fields.fields[0].name == "temperature"
    assert reloaded.fields.fields[1].tensor_rank == 1
    assert reloaded.fields.fields[2].association == FieldAssociation.CELL


@pytest.mark.parametrize(
    ("content", "expected_code"),
    [
        (
            "# vtk DataFile Version 4.2\ntitle\nBINARY\nDATASET UNSTRUCTURED_GRID\n",
            "unsupported_vtk_mode",
        ),
        ("# vtk DataFile Version 4.2\ntitle\nASCII\nDATASET POLYDATA\n", "unsupported_vtk_dataset"),
        ("# vtk DataFile Version 4.2\ntitle\n", "truncated_vtk"),
        (
            "# vtk DataFile Version 4.2\ntitle\nASCII\nDATASET UNSTRUCTURED_GRID\n"
            "POINTS 1 double\n0 0 0\nCELLS 1 2\n1 0\nCELL_TYPES 1\n99\n",
            "unsupported_cell_type",
        ),
    ],
)
def test_vtk_rejects_binary_unsupported_and_truncated_files(
    tmp_path: Path,
    content: str,
    expected_code: str,
) -> None:
    path = tmp_path / "bad.vtk"
    path.write_text(content, encoding="ascii")
    adapter = VTKLegacyAdapter()
    with pytest.raises(ValidationError) as exc_info:
        adapter.read_mesh(path)
    assert exc_info.value.code == expected_code


def test_vtk_enforces_token_and_point_limits(tmp_path: Path) -> None:
    long_tok = "1." + ("0" * 200)
    path = tmp_path / "long_tok.vtk"
    path.write_text(
        f"# vtk DataFile Version 4.2\ntitle\nASCII\nDATASET UNSTRUCTURED_GRID\n"
        f"POINTS 1 double\n{long_tok} 0 0\nCELLS 1 2\n1 0\nCELL_TYPES 1\n3\n",
        encoding="ascii",
    )
    with pytest.raises(SecurityError) as exc_tok:
        VTKLegacyAdapter().read_mesh(path)
    assert exc_tok.value.code == "token_too_long"

    with pytest.raises(SecurityError) as exc_pts:
        VTKLegacyAdapter(max_points=0).read_mesh(path)
    assert exc_pts.value.code == "vtk_point_limit"


def test_gmsh22_round_trip_with_physical_groups(tmp_path: Path) -> None:
    mesh = Mesh(
        geometry=MeshGeometry(
            spatial_dimension=3,
            points=(
                MeshPoint(1, (0.0, 0.0, 0.0)),
                MeshPoint(2, (1.0, 0.0, 0.0)),
                MeshPoint(3, (0.0, 1.0, 0.0)),
                MeshPoint(4, (0.0, 0.0, 1.0)),
            ),
        ),
        topology=MeshTopology(
            cells=(
                MeshCell(1, MeshCellType.TRIANGLE, (1, 2, 3), region_tag=10),
                MeshCell(2, MeshCellType.TETRA, (1, 2, 3, 4), region_tag=20),
            ),
            topological_dimension=3,
        ),
        boundary_groups=(MeshBoundaryGroup(10, "inlet", 2, (1,), physical_tag=10),),
        regions=(MeshRegion(20, "fluid", 3, (2,), physical_tag=20),),
    )

    adapter = Gmsh22Adapter()
    msh_path = tmp_path / "domain.msh"
    adapter.write_mesh(mesh, msh_path)

    report = adapter.validate(msh_path)
    assert report.is_valid is True

    reloaded = adapter.read_mesh(msh_path)
    assert len(reloaded.boundary_groups) == 1
    assert reloaded.boundary_groups[0].name == "inlet"
    assert len(reloaded.regions) == 1
    assert reloaded.regions[0].name == "fluid"


@pytest.mark.parametrize(
    ("content", "expected_code"),
    [
        ("$MeshFormat\n4.1 0 8\n$EndMeshFormat\n", "unsupported_gmsh_version"),
        ("$MeshFormat\n2.2 1 8\n$EndMeshFormat\n", "unsupported_gmsh_binary"),
        (
            "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n"
            "$Nodes\n3\n1 0 0 0\n2 1 0 0\n3 0 1 0\n$EndNodes\n"
            "$Elements\n1\n1 9 0 1 2 3 1 2 3\n$EndElements\n",
            "unsupported_cell_type",
        ),
    ],
)
def test_gmsh_rejects_v4_binary_and_higher_order_elements(
    tmp_path: Path,
    content: str,
    expected_code: str,
) -> None:
    path = tmp_path / "bad.msh"
    path.write_text(content, encoding="ascii")
    adapter = Gmsh22Adapter()
    with pytest.raises(ValidationError) as exc_info:
        adapter.read_mesh(path)
    assert exc_info.value.code == expected_code


def test_hdf5_optional_dependency_interface(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("ueab.hdf5_adapter._h5py", None)
    h5_path = tmp_path / "field.h5"
    h5_path.write_bytes(b"")
    adapter = HDF5Adapter()
    assert adapter.detect(h5_path) is True
    with pytest.raises(UnsupportedFormatError) as exc_info:
        adapter.inspect(h5_path)
    assert exc_info.value.code == "optional_dependency_missing"


def test_hdf5_invalid_file_with_backend(tmp_path: Path) -> None:
    pytest.importorskip("h5py")
    path = tmp_path / "empty.h5"
    path.write_bytes(b"")
    with pytest.raises(ValidationError) as error:
        HDF5Adapter().inspect(path)
    assert error.value.code == "invalid_hdf5_file"
