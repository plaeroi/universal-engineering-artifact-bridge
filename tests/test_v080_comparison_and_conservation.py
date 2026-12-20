"""v0.8.0 tests: quantitative comparison, correspondence, conservation, and CLI."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from ueab.cli import main
from ueab.conservation import compare_conservation, integrate_scalar_field
from ueab.contracts import UnitSpec
from ueab.exceptions import UnsupportedConversionError
from ueab.mesh_comparison import CorrespondencePolicy, compare_meshes_quantitative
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
from ueab.mesh_interchange import EquivalenceClass
from ueab.vtu_adapter import VTUAdapter


def test_quantitative_comparison_correspondence_and_unit_conversion() -> None:
    pts_a = (
        MeshPoint(0, (0.0, 0.0, 0.0)),
        MeshPoint(1, (1.0, 0.0, 0.0)),
        MeshPoint(2, (0.0, 1.0, 0.0)),
        MeshPoint(3, (0.0, 0.0, 1.0)),
    )
    # Permuted point IDs in mesh B!
    pts_b = (
        MeshPoint(13, (0.0, 0.0, 1.0)),
        MeshPoint(10, (0.0, 0.0, 0.0)),
        MeshPoint(12, (0.0, 1.0, 0.0)),
        MeshPoint(11, (1.0, 0.0, 0.0)),
    )
    mesh_a = Mesh(
        geometry=MeshGeometry(3, pts_a),
        topology=MeshTopology((MeshCell(0, MeshCellType.TETRA, (0, 1, 2, 3)),), 3),
        fields=FieldDataset(
            (
                FieldArray(
                    "temp",
                    FieldAssociation.POINT,
                    0,
                    "float64",
                    (300.15, 301.15, 302.15, 303.15),
                    unit=UnitSpec("K", verified=True),
                ),
            )
        ),
    )
    mesh_b = Mesh(
        geometry=MeshGeometry(3, pts_b),
        topology=MeshTopology((MeshCell(5, MeshCellType.TETRA, (10, 11, 12, 13)),), 3),
        fields=FieldDataset(
            (
                FieldArray(
                    "temp",
                    FieldAssociation.POINT,
                    0,
                    "float64",
                    (30.0, 27.0, 29.0, 28.0),  # matching permuted order in degC!
                    unit=UnitSpec("degC", verified=True),
                ),
            )
        ),
    )

    # Without allow_unit_conversion -> fails closed!
    with pytest.raises(UnsupportedConversionError) as exc_u:
        compare_meshes_quantitative(
            mesh_a,
            mesh_b,
            correspondence=CorrespondencePolicy.COORDINATE_BIJECTION,
            allow_unit_conversion=False,
        )
    assert exc_u.value.code == "unit_mismatch"

    # With allow_unit_conversion -> converts degC -> K and matches within 1e-12!
    rep = compare_meshes_quantitative(
        mesh_a,
        mesh_b,
        correspondence=CorrespondencePolicy.COORDINATE_BIJECTION,
        allow_unit_conversion=True,
        atol=1e-9,
    )
    assert rep.fields_equivalent is True
    assert rep.field_metrics[0].max_abs_error < 1e-11
    assert rep.field_metrics[0].unit_converted_from == "degC"


def test_conservation_cell_and_p1_point_integrals() -> None:
    # Unit cube [0,1]^3 split into 6 tetrahedra of volume 1/6 each.
    pts = (
        MeshPoint(0, (0.0, 0.0, 0.0)),
        MeshPoint(1, (1.0, 0.0, 0.0)),
        MeshPoint(2, (1.0, 1.0, 0.0)),
        MeshPoint(3, (0.0, 1.0, 0.0)),
        MeshPoint(4, (0.0, 0.0, 1.0)),
        MeshPoint(5, (1.0, 0.0, 1.0)),
        MeshPoint(6, (1.0, 1.0, 1.0)),
        MeshPoint(7, (0.0, 1.0, 1.0)),
    )
    tets = (
        MeshCell(0, MeshCellType.TETRA, (0, 1, 2, 6)),
        MeshCell(1, MeshCellType.TETRA, (0, 2, 3, 6)),
        MeshCell(2, MeshCellType.TETRA, (0, 3, 7, 6)),
        MeshCell(3, MeshCellType.TETRA, (0, 7, 4, 6)),
        MeshCell(4, MeshCellType.TETRA, (0, 4, 5, 6)),
        MeshCell(5, MeshCellType.TETRA, (0, 5, 1, 6)),
    )
    # Linear scalar field f(x,y,z) = x + 2y + 3z; analytical integral over [0,1]^3 = 0.5 + 1.0 +
    # 1.5 = 3.0!
    f_pts = tuple(p.coordinates[0] + 2.0 * p.coordinates[1] + 3.0 * p.coordinates[2] for p in pts)
    mesh = Mesh(
        geometry=MeshGeometry(3, pts, coordinate_unit=UnitSpec("m", verified=True)),
        topology=MeshTopology(tets, 3),
        fields=FieldDataset(
            (
                FieldArray(
                    "phi_p",
                    FieldAssociation.POINT,
                    0,
                    "float64",
                    f_pts,
                    unit=UnitSpec("K", verified=True),
                ),
                FieldArray(
                    "density",
                    FieldAssociation.CELL,
                    0,
                    "float64",
                    (2.0,) * 6,
                    unit=UnitSpec("kg/m^3", verified=True),
                ),
            )
        ),
    )

    p1_int = integrate_scalar_field(mesh, "phi_p")
    assert math.isclose(p1_int.integral_value, 3.0, rel_tol=1e-12)

    cell_int = integrate_scalar_field(mesh, "density")
    assert math.isclose(cell_int.integral_value, 2.0, rel_tol=1e-12)

    cons = compare_conservation(mesh, mesh, "density")
    assert cons.classification == EquivalenceClass.EXACT_MATCH

    # Point-field integration on HEXAHEDRON must fail closed as unsupported_interpolation_basis.
    hex_mesh = Mesh(
        geometry=MeshGeometry(3, pts),
        topology=MeshTopology((MeshCell(0, MeshCellType.HEXAHEDRON, (0, 1, 2, 3, 4, 5, 6, 7)),), 3),
        fields=FieldDataset((FieldArray("phi_p", FieldAssociation.POINT, 0, "float64", f_pts),)),
    )
    with pytest.raises(UnsupportedConversionError) as exc_hex:
        integrate_scalar_field(hex_mesh, "phi_p")
    assert exc_hex.value.code == "unsupported_interpolation_basis"


def test_v080_cli_quality_diff_integrate_conservation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mesh = Mesh(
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
        fields=FieldDataset((FieldArray("density", FieldAssociation.CELL, 0, "float64", (6.0,)),)),
    )
    vtu_p = tmp_path / "tet.vtu"
    VTUAdapter().write_mesh(mesh, vtu_p)

    assert main(["mesh", "quality", str(vtu_p), "--histograms", "--topology", "--json"]) == 0
    q_out = json.loads(capsys.readouterr().out)
    assert q_out["topology"]["boundary_face_count"] == 4

    assert main(["mesh", "diff", str(vtu_p), str(vtu_p), "--json"]) == 0
    d_out = json.loads(capsys.readouterr().out)
    assert d_out["overall_classification"] == "exact_match"

    assert main(["mesh", "integrate", str(vtu_p), "--field", "density", "--json"]) == 0
    i_out = json.loads(capsys.readouterr().out)
    assert math.isclose(i_out["integral_value"], 1.0, rel_tol=1e-12)  # 6.0 * (1/6) = 1.0

    assert (
        main(["mesh", "conservation", str(vtu_p), str(vtu_p), "--field", "density", "--json"]) == 0
    )
    c_out = json.loads(capsys.readouterr().out)
    assert c_out["classification"] == "exact_match"
