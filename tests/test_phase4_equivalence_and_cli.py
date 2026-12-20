"""Tests for Phase 4 dimensionality gates, loss manifests, transactional writes, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ueab.cli import main
from ueab.exceptions import UnsupportedConversionError
from ueab.mesh_contracts import (
    Mesh,
    MeshCell,
    MeshCellType,
    MeshGeometry,
    MeshPoint,
    MeshTopology,
)
from ueab.mesh_interchange import (
    EquivalenceClass,
    convert_mesh_file,
    plan_mesh_conversion,
    verify_mesh_equivalence,
)


def test_dimensionality_padding_requires_explicit_approval() -> None:
    mesh_2d = Mesh(
        geometry=MeshGeometry(
            spatial_dimension=2,
            points=(
                MeshPoint(0, (0.0, 0.0)),
                MeshPoint(1, (1.0, 0.0)),
                MeshPoint(2, (0.0, 1.0)),
            ),
        ),
        topology=MeshTopology((MeshCell(0, MeshCellType.TRIANGLE, (0, 1, 2)),), 2),
    )
    plan = plan_mesh_conversion(mesh_2d, "ueab-mesh", "vtk-legacy-ascii")
    assert plan.dimensionality_preserved is False
    assert "spatial_dimension_2d_padded_to_3d" in plan.unsupported_attributes
    assert any(d.decision_id == "approve_dimensionality_padding" for d in plan.required_approvals)


def test_transactional_conversion_preserves_existing_output_on_failure(tmp_path: Path) -> None:
    src = tmp_path / "source.vtk"
    src.write_text(
        "# vtk DataFile Version 4.2\ntitle\nASCII\nDATASET UNSTRUCTURED_GRID\n"
        "POINTS 4 double\n0 0 0\n1 0 0\n0 1 0\n0 0 1\n"
        "CELLS 1 5\n4 0 1 2 3\nCELL_TYPES 1\n10\n",
        encoding="ascii",
    )
    dst = tmp_path / "existing.msh"
    dst.write_text("PRESERVED_VALID_OUTPUT", encoding="ascii")

    # Missing approve_id_renumbering -> fails before touching dst.
    with pytest.raises(UnsupportedConversionError) as exc_info:
        convert_mesh_file(src, dst)
    assert exc_info.value.code == "approval_required"
    assert dst.read_text(encoding="ascii") == "PRESERVED_VALID_OUTPUT"
    assert list(tmp_path.glob(".ueab_mesh_tmp_*")) == []

    # With approval -> succeeds and generates ConversionLossManifest.
    res = convert_mesh_file(src, dst, approved_decisions=frozenset({"approve_id_renumbering"}))
    assert res.loss_manifest.source_format == "vtk-legacy-ascii"
    assert res.loss_manifest.destination_format == "gmsh-msh2"
    assert "approve_id_renumbering" in res.loss_manifest.granted_approvals
    assert res.loss_manifest.verification_equivalent is True


def test_equivalence_classification_findings() -> None:
    m1 = Mesh(
        geometry=MeshGeometry(
            3,
            (
                MeshPoint(0, (0.0, 0.0, 0.0)),
                MeshPoint(1, (1.0, 0.0, 0.0)),
                MeshPoint(2, (0.0, 1.0, 0.0)),
                MeshPoint(3, (0.0, 0.0, 1.0)),
            ),
        ),
        topology=MeshTopology((MeshCell(0, MeshCellType.TETRA, (0, 1, 2, 3)),), 3),
    )
    m2 = Mesh(
        geometry=MeshGeometry(
            3,
            (
                MeshPoint(0, (0.0, 0.0, 0.0)),
                MeshPoint(1, (1.0 + 1e-11, 0.0, 0.0)),
                MeshPoint(2, (0.0, 1.0, 0.0)),
                MeshPoint(3, (0.0, 0.0, 1.0)),
            ),
        ),
        topology=m1.topology,
    )
    equiv = verify_mesh_equivalence(m1, m2, atol=1e-9, rtol=1e-9)
    assert equiv.is_equivalent is True
    assert equiv.exact_coordinates is False
    assert any(
        f.classification == EquivalenceClass.NUMERIC_WITHIN_TOLERANCE for f in equiv.findings
    )


def test_phase4_cli_and_example_files(capsys: pytest.CaptureFixture[str]) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    ex_vtk = repo_root / "examples" / "unit_tet.vtk"
    ex_msh = repo_root / "examples" / "unit_tet_with_fields.msh"

    assert main(["mesh", "validate", str(ex_vtk)]) == 0
    assert "structural=True" in capsys.readouterr().out

    assert main(["mesh", "quality", str(ex_vtk), "--jacobians", "--json"]) == 0
    q_data = json.loads(capsys.readouterr().out)
    assert q_data["jacobians"]["inverted_cell_ids"] == []

    assert main(["mesh", "fields", str(ex_msh), "--step", "0", "--json"]) == 0
    f_data = json.loads(capsys.readouterr().out)
    assert len(f_data) == 1
    assert f_data[0]["name"] == "temperature"

    assert main(["mesh", "compare", str(ex_vtk), str(ex_vtk), "--json"]) == 0
    same_data = json.loads(capsys.readouterr().out)
    assert same_data["is_equivalent"] is True

    # unit_tet_with_fields.msh has physical group "fluid" that unit_tet.vtk lacks -> exit 1
    assert main(["mesh", "compare", str(ex_vtk), str(ex_msh), "--json"]) == 1
    c_data = json.loads(capsys.readouterr().out)
    assert c_data["physical_groups_match"] is False
