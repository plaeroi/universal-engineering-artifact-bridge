"""Tests for mesh topology, structural/field validation, and analytical quality metrics."""

from __future__ import annotations

import math

from ueab.contracts import UnitSpec
from ueab.mesh_contracts import (
    FieldArray,
    FieldAssociation,
    FieldComponent,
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
from ueab.mesh_quality import analyze_mesh_quality
from ueab.mesh_validation import validate_mesh


def test_analytical_quality_all_seven_cell_types() -> None:
    # Unit cube [0,1]^3 + wedge + pyramid + tet + quad + tri + line
    # Test each cell type with exact analytical coordinates.
    # 1. Right triangle (0,0), (3,0), (0,4) -> area = 6.0, edges 3, 4, 5
    tri_mesh = Mesh(
        geometry=MeshGeometry(
            spatial_dimension=2,
            points=(
                MeshPoint(0, (0.0, 0.0)),
                MeshPoint(1, (3.0, 0.0)),
                MeshPoint(2, (0.0, 4.0)),
            ),
            coordinate_unit=UnitSpec("m", verified=True),
        ),
        topology=MeshTopology(
            cells=(MeshCell(0, MeshCellType.TRIANGLE, (0, 1, 2)),),
            topological_dimension=2,
        ),
    )
    tri_q = analyze_mesh_quality(tri_mesh)
    m_tri = tri_q.cell_metrics[0]
    assert math.isclose(m_tri.measure, 6.0, rel_tol=1e-12)
    assert math.isclose(m_tri.min_edge_length, 3.0, rel_tol=1e-12)
    assert math.isclose(m_tri.max_edge_length, 5.0, rel_tol=1e-12)
    assert m_tri.min_angle_deg is not None
    assert math.isclose(m_tri.min_angle_deg, math.degrees(math.atan2(3.0, 4.0)), rel_tol=1e-9)

    # 2. Unit square quad -> area = 1.0
    quad_mesh = Mesh(
        geometry=MeshGeometry(
            spatial_dimension=2,
            points=(
                MeshPoint(0, (0.0, 0.0)),
                MeshPoint(1, (1.0, 0.0)),
                MeshPoint(2, (1.0, 1.0)),
                MeshPoint(3, (0.0, 1.0)),
            ),
        ),
        topology=MeshTopology(
            cells=(MeshCell(0, MeshCellType.QUAD, (0, 1, 2, 3)),),
            topological_dimension=2,
        ),
    )
    assert math.isclose(analyze_mesh_quality(quad_mesh).cell_metrics[0].measure, 1.0, rel_tol=1e-12)

    # 3. Line segment length = 5.0
    line_mesh = Mesh(
        geometry=MeshGeometry(
            spatial_dimension=2,
            points=(MeshPoint(0, (0.0, 0.0)), MeshPoint(1, (3.0, 4.0))),
        ),
        topology=MeshTopology(
            cells=(MeshCell(0, MeshCellType.LINE, (0, 1)),), topological_dimension=1
        ),
    )
    assert math.isclose(analyze_mesh_quality(line_mesh).cell_metrics[0].measure, 5.0, rel_tol=1e-12)

    # 4. Orthogonal unit tetrahedron -> volume = 1/6
    tet_mesh = Mesh(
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
            cells=(MeshCell(0, MeshCellType.TETRA, (0, 1, 2, 3)),), topological_dimension=3
        ),
    )
    tet_m = analyze_mesh_quality(tet_mesh).cell_metrics[0]
    assert math.isclose(tet_m.measure, 1.0 / 6.0, rel_tol=1e-12)
    assert tet_m.is_inverted is False

    # 5. Unit cube hexahedron -> volume = 1.0
    hex_mesh = Mesh(
        geometry=MeshGeometry(
            spatial_dimension=3,
            points=(
                MeshPoint(0, (0.0, 0.0, 0.0)),
                MeshPoint(1, (1.0, 0.0, 0.0)),
                MeshPoint(2, (1.0, 1.0, 0.0)),
                MeshPoint(3, (0.0, 1.0, 0.0)),
                MeshPoint(4, (0.0, 0.0, 1.0)),
                MeshPoint(5, (1.0, 0.0, 1.0)),
                MeshPoint(6, (1.0, 1.0, 1.0)),
                MeshPoint(7, (0.0, 1.0, 1.0)),
            ),
        ),
        topology=MeshTopology(
            cells=(MeshCell(0, MeshCellType.HEXAHEDRON, (0, 1, 2, 3, 4, 5, 6, 7)),),
            topological_dimension=3,
        ),
    )
    hex_q = analyze_mesh_quality(hex_mesh)
    assert math.isclose(hex_q.cell_metrics[0].measure, 1.0, rel_tol=1e-12)
    assert len(hex_q.limitations) == 1

    # 6. Unit wedge -> volume = 0.5
    wedge_mesh = Mesh(
        geometry=MeshGeometry(
            spatial_dimension=3,
            points=(
                MeshPoint(0, (0.0, 0.0, 0.0)),
                MeshPoint(1, (1.0, 0.0, 0.0)),
                MeshPoint(2, (0.0, 1.0, 0.0)),
                MeshPoint(3, (0.0, 0.0, 1.0)),
                MeshPoint(4, (1.0, 0.0, 1.0)),
                MeshPoint(5, (0.0, 1.0, 1.0)),
            ),
        ),
        topology=MeshTopology(
            cells=(MeshCell(0, MeshCellType.WEDGE, (0, 1, 2, 3, 4, 5)),),
            topological_dimension=3,
        ),
    )
    assert math.isclose(
        analyze_mesh_quality(wedge_mesh).cell_metrics[0].measure, 0.5, rel_tol=1e-12
    )

    # 7. Unit pyramid (base 1x1, height 1) -> volume = 1/3
    pyr_mesh = Mesh(
        geometry=MeshGeometry(
            spatial_dimension=3,
            points=(
                MeshPoint(0, (0.0, 0.0, 0.0)),
                MeshPoint(1, (1.0, 0.0, 0.0)),
                MeshPoint(2, (1.0, 1.0, 0.0)),
                MeshPoint(3, (0.0, 1.0, 0.0)),
                MeshPoint(4, (0.5, 0.5, 1.0)),
            ),
        ),
        topology=MeshTopology(
            cells=(MeshCell(0, MeshCellType.PYRAMID, (0, 1, 2, 3, 4)),),
            topological_dimension=3,
        ),
    )
    assert math.isclose(
        analyze_mesh_quality(pyr_mesh).cell_metrics[0].measure, 1.0 / 3.0, rel_tol=1e-12
    )


def test_inverted_tetrahedron_and_degenerate_triangle_detected() -> None:
    inv_tet = Mesh(
        geometry=MeshGeometry(
            spatial_dimension=3,
            points=(
                MeshPoint(0, (0.0, 0.0, 0.0)),
                MeshPoint(1, (0.0, 1.0, 0.0)),  # swapped 1 and 2 -> negative signed volume
                MeshPoint(2, (1.0, 0.0, 0.0)),
                MeshPoint(3, (0.0, 0.0, 1.0)),
            ),
        ),
        topology=MeshTopology(
            cells=(MeshCell(0, MeshCellType.TETRA, (0, 1, 2, 3)),), topological_dimension=3
        ),
    )
    report = validate_mesh(inv_tet)
    assert report.structural_valid is True
    assert report.geometric_valid is False
    assert report.is_valid is False
    assert "Inverted cells" in report.errors[0]

    deg_tri = Mesh(
        geometry=MeshGeometry(
            spatial_dimension=2,
            points=(
                MeshPoint(0, (0.0, 0.0)),
                MeshPoint(1, (1.0, 0.0)),
                MeshPoint(2, (2.0, 0.0)),  # collinear
            ),
        ),
        topology=MeshTopology(
            cells=(MeshCell(0, MeshCellType.TRIANGLE, (0, 1, 2)),), topological_dimension=2
        ),
    )
    deg_report = validate_mesh(deg_tri)
    assert deg_report.structural_valid is True
    assert deg_report.geometric_valid is False


def test_structural_and_field_validation_errors() -> None:
    bad_mesh = Mesh(
        geometry=MeshGeometry(
            spatial_dimension=2,
            points=(
                MeshPoint(0, (0.0, 0.0)),
                MeshPoint(0, (1.0, 0.0)),  # duplicate point ID
                MeshPoint(2, (math.nan, 1.0)),  # nonfinite
            ),
        ),
        topology=MeshTopology(
            cells=(
                MeshCell(0, MeshCellType.TRIANGLE, (0, 0, 99)),  # dup vertex + missing vertex
            ),
            topological_dimension=2,
        ),
        boundary_groups=(MeshBoundaryGroup(1, "inlet", 1, (999,)),),
        regions=(MeshRegion(2, "fluid", 2, (888,)),),
        fields=FieldDataset(
            fields=(
                FieldArray(
                    name="pressure",
                    association=FieldAssociation.POINT,
                    tensor_rank=0,
                    dtype="float64",
                    values=(101325.0,),  # length 1 != 3 points
                ),
                FieldArray(
                    name="stress",
                    association=FieldAssociation.CELL,
                    tensor_rank=2,
                    dtype="float64",
                    components=(
                        FieldComponent("xx", 0),
                        FieldComponent("yy", 1),
                    ),  # invalid 2 comps
                    values=((1.0, 2.0),),
                ),
            )
        ),
    )
    report = validate_mesh(bad_mesh)
    assert report.structural_valid is False
    assert report.geometric_valid is False
    assert report.physical_metadata_valid is False
    assert report.file_integrity_verified is False
