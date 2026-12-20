"""Tests for mesh conversion planning, VTK<->Gmsh interchange, equivalence, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ueab.cli import main
from ueab.exceptions import UnsupportedConversionError
from ueab.gmsh_adapter import Gmsh22Adapter
from ueab.mesh_contracts import (
    FieldArray,
    FieldAssociation,
    FieldDataset,
    Mesh,
    MeshCell,
    MeshCellType,
    MeshGeometry,
    MeshPoint,
    MeshRegion,
    MeshTopology,
)
from ueab.mesh_interchange import convert_mesh_file, verify_mesh_equivalence
from ueab.vtk_adapter import VTKLegacyAdapter


def test_vtk_to_gmsh_to_vtk_round_trip_and_equivalence(tmp_path: Path) -> None:
    mesh = Mesh(
        geometry=MeshGeometry(
            spatial_dimension=3,
            points=(
                MeshPoint(0, (0.0, 0.0, 0.0)),
                MeshPoint(1, (1.0, 0.0, 0.0)),
                MeshPoint(2, (0.0, 1.0, 0.0)),
                MeshPoint(3, (0.0, 0.0, 1.0)),
            ),
        ),
        topology=MeshTopology(
            cells=(MeshCell(0, MeshCellType.TETRA, (0, 1, 2, 3)),),
            topological_dimension=3,
        ),
    )

    vtk_path = tmp_path / "orig.vtk"
    VTKLegacyAdapter().write_mesh(mesh, vtk_path)

    msh_path = tmp_path / "mid.msh"
    # 0-based VTK IDs require approval for 1-based Gmsh offset.
    with pytest.raises(UnsupportedConversionError) as exc_info:
        convert_mesh_file(vtk_path, msh_path)
    assert exc_info.value.code == "approval_required"

    res1 = convert_mesh_file(
        vtk_path,
        msh_path,
        approved_decisions=frozenset({"approve_id_renumbering"}),
    )
    assert res1.validation_report.is_valid is True

    # Gmsh -> VTK adds physical_3_0 region from default tag 0; approve drop + renumbering.
    vtk_out = tmp_path / "roundtrip.vtk"
    res2 = convert_mesh_file(
        msh_path,
        vtk_out,
        approved_decisions=frozenset({"approve_id_renumbering", "approve_physical_group_drop"}),
    )
    assert res2.validation_report.is_valid is True

    equiv = verify_mesh_equivalence(res1.source_mesh, res2.output_mesh)
    assert equiv.is_equivalent is True
    assert equiv.exact_coordinates is True
    assert equiv.connectivity_match is True
    assert equiv.orientation_match is True


def test_mesh_conversion_preserves_gmsh_fields_and_gates_metadata_loss(tmp_path: Path) -> None:
    mesh = Mesh(
        geometry=MeshGeometry(
            spatial_dimension=3,
            points=(
                MeshPoint(0, (0.0, 0.0, 0.0)),
                MeshPoint(1, (1.0, 0.0, 0.0)),
                MeshPoint(2, (0.0, 1.0, 0.0)),
                MeshPoint(3, (0.0, 0.0, 1.0)),
            ),
        ),
        topology=MeshTopology(
            cells=(MeshCell(0, MeshCellType.TETRA, (0, 1, 2, 3)),),
            topological_dimension=3,
        ),
        fields=FieldDataset(
            fields=(
                FieldArray(
                    name="p",
                    association=FieldAssociation.CELL,
                    tensor_rank=0,
                    dtype="float64",
                    values=(101325.0,),
                ),
            )
        ),
    )
    vtk_path = tmp_path / "with_field.vtk"
    VTKLegacyAdapter().write_mesh(mesh, vtk_path)
    msh_path = tmp_path / "with_field.msh"

    res = convert_mesh_file(
        vtk_path, msh_path, approved_decisions=frozenset({"approve_id_renumbering"})
    )
    assert len(res.output_mesh.fields.fields) == 1
    assert res.output_mesh.fields.fields[0].name == "p"
    assert res.output_mesh.fields.fields[0].values == (101325.0,)


def test_cli_mesh_subcommands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    mesh = Mesh(
        geometry=MeshGeometry(
            spatial_dimension=3,
            points=(
                MeshPoint(1, (0.0, 0.0, 0.0)),
                MeshPoint(2, (2.0, 0.0, 0.0)),
                MeshPoint(3, (0.0, 2.0, 0.0)),
                MeshPoint(4, (0.0, 0.0, 2.0)),
            ),
        ),
        topology=MeshTopology(
            cells=(MeshCell(1, MeshCellType.TETRA, (1, 2, 3, 4), region_tag=1),),
            topological_dimension=3,
        ),
        regions=(MeshRegion(1, "solid", 3, (1,), physical_tag=1),),
    )
    msh_path = tmp_path / "cli.msh"
    Gmsh22Adapter().write_mesh(mesh, msh_path)

    assert main(["mesh", "inspect", str(msh_path), "--json"]) == 0
    inspect_json = json.loads(capsys.readouterr().out)
    assert inspect_json["point_count"] == 4
    assert inspect_json["cell_count"] == 1

    assert main(["mesh", "validate", str(msh_path)]) == 0
    assert "structural=True" in capsys.readouterr().out

    assert main(["mesh", "quality", str(msh_path), "--json"]) == 0
    qual_json = json.loads(capsys.readouterr().out)
    assert qual_json["degenerate_cell_ids"] == []
    assert qual_json["inverted_cell_ids"] == []

    vtk_out = tmp_path / "cli_out.vtk"
    assert (
        main(
            [
                "mesh",
                "convert",
                str(msh_path),
                str(vtk_out),
                "--approve",
                "approve_id_renumbering",
                "--approve",
                "approve_physical_group_drop",
            ]
        )
        == 0
    )
    assert vtk_out.exists()
