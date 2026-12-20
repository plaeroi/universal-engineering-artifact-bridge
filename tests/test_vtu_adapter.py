"""Gate B tests: VTU XML UnstructuredGrid adapter, security, round-trips, and VTK cross-check."""

from __future__ import annotations

from pathlib import Path

import pytest

from ueab.exceptions import SecurityError, ValidationError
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
)
from ueab.mesh_interchange import convert_mesh_file, verify_mesh_equivalence
from ueab.vtu_adapter import VTUAdapter


def _mixed_mesh_with_fields() -> Mesh:
    return Mesh(
        geometry=MeshGeometry(
            spatial_dimension=3,
            points=(
                MeshPoint(0, (0.0, 0.0, 0.0)),
                MeshPoint(1, (1.0, 0.0, 0.0)),
                MeshPoint(2, (0.0, 1.0, 0.0)),
                MeshPoint(3, (0.0, 0.0, 1.0)),
                MeshPoint(4, (1.0, 1.0, 1.0)),
            ),
            dtype="float64",
        ),
        topology=MeshTopology(
            cells=(
                MeshCell(0, MeshCellType.TETRA, (0, 1, 2, 3)),
                MeshCell(1, MeshCellType.TRIANGLE, (0, 1, 2)),
            ),
            topological_dimension=3,
        ),
        fields=FieldDataset(
            fields=(
                FieldArray(
                    name="temperature",
                    association=FieldAssociation.POINT,
                    tensor_rank=0,
                    dtype="float64",
                    values=(300.0, 301.0, 302.0, 303.0, 304.0),
                ),
                FieldArray(
                    name="velocity",
                    association=FieldAssociation.CELL,
                    tensor_rank=1,
                    dtype="float64",
                    values=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
                ),
            )
        ),
    )


def test_vtu_round_trip_and_independent_vtk_reader_crosscheck(tmp_path: Path) -> None:
    adapter = VTUAdapter()
    mesh = _mixed_mesh_with_fields()
    vtu_path = tmp_path / "mixed.vtu"
    adapter.write_mesh(mesh, vtu_path)

    report = adapter.validate(vtu_path)
    assert report.is_valid is True
    assert report.content_verified is True

    reloaded = adapter.read_mesh(vtu_path)
    equiv = verify_mesh_equivalence(mesh, reloaded)
    assert equiv.is_equivalent is True
    assert equiv.exact_coordinates is True

    # Cross-check against independent vtk.vtkXMLUnstructuredGridReader if installed.
    vtk = pytest.importorskip("vtk")
    reader = vtk.vtkXMLUnstructuredGridReader()
    reader.SetFileName(str(vtu_path))
    reader.Update()
    grid = reader.GetOutput()
    assert grid.GetNumberOfPoints() == 5
    assert grid.GetNumberOfCells() == 2
    assert grid.GetPointData().GetArray("temperature").GetTuple1(2) == 302.0
    assert grid.GetCellData().GetArray("velocity").GetTuple3(0) == (1.0, 0.0, 0.0)


def test_vtu_interchange_with_vtk_legacy_and_gmsh(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    ex_vtu = repo_root / "examples" / "unit_tet.vtu"
    vtk_out = tmp_path / "out.vtk"
    msh_out = tmp_path / "out.msh"

    res1 = convert_mesh_file(ex_vtu, vtk_out)
    assert res1.equivalence_report.is_equivalent is True

    res2 = convert_mesh_file(
        ex_vtu,
        msh_out,
        approved_decisions=frozenset({"approve_id_renumbering"}),
    )
    assert res2.equivalence_report.is_equivalent is True


@pytest.mark.parametrize(
    ("xml_text", "expected_exc", "expected_code"),
    [
        (
            (
                '<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY '
                'xxe "bad">]><VTKFile type="UnstructuredGrid"/>'
            ),
            SecurityError,
            "unsafe_xml_construct",
        ),
        (
            (
                '<?xml version="1.0"?><VTKFile type="UnstructuredGrid" '
                'compressor="vtkZLibDataCompressor"/>'
            ),
            ValidationError,
            "unsupported_vtu_compression",
        ),
        (
            '<?xml version="1.0"?><VTKFile type="UnstructuredGrid"><UnstructuredGrid>'
            '<Piece NumberOfPoints="1" NumberOfCells="1">'
            '<Points><DataArray type="Float64" format="binary">AAAA</DataArray></Points>'
            '<Cells><DataArray Name="connectivity"/><DataArray '
            'Name="offsets"/><DataArray Name="types"/></Cells>'
            "</Piece></UnstructuredGrid></VTKFile>",
            ValidationError,
            "unsupported_vtu_format",
        ),
        (
            '<?xml version="1.0"?><VTKFile type="UnstructuredGrid"><UnstructuredGrid>'
            '<Piece NumberOfPoints="4" NumberOfCells="1">'
            '<Points><DataArray type="Float64" format="ascii">0 '
            "0 0 1 0 0 0 1 0 0 0 1</DataArray></Points>"
            '<Cells><DataArray Name="connectivity" format="ascii">0 1 2 3</DataArray>'
            '<DataArray Name="offsets" format="ascii">99</DataArray>'
            '<DataArray Name="types" format="ascii">10</DataArray></Cells>'
            "</Piece></UnstructuredGrid></VTKFile>",
            ValidationError,
            "invalid_vtu_offsets",
        ),
        (
            '<?xml version="1.0"?><VTKFile type="UnstructuredGrid"><UnstructuredGrid>',
            ValidationError,
            "malformed_vtu_xml",
        ),
    ],
)
def test_vtu_security_and_malformed_inputs(
    tmp_path: Path,
    xml_text: str,
    expected_exc: type[Exception],
    expected_code: str,
) -> None:
    bad_path = tmp_path / "bad.vtu"
    bad_path.write_text(xml_text, encoding="utf-8")
    with pytest.raises(expected_exc) as exc_info:
        VTUAdapter().read_mesh(bad_path)
    assert getattr(exc_info.value, "code", None) == expected_code
