"""v0.8.0 tests: reference elements, offset conditioning, topology, distributions, and policies."""

from __future__ import annotations

import json
import math
from pathlib import Path

from ueab.mesh_contracts import (
    Mesh,
    MeshCell,
    MeshCellType,
    MeshGeometry,
    MeshPoint,
    MeshTopology,
)
from ueab.mesh_jacobian import analyze_mesh_jacobians
from ueab.mesh_quality_policy import (
    MeshQualityPolicy,
    compute_metric_distribution,
    evaluate_mesh_quality,
    load_quality_policy,
)
from ueab.mesh_topology import analyze_mesh_topology
from ueab.reference_elements import (
    TETRA_REF_COORDS,
    map_reference_to_physical,
    shape_functions,
)


def test_reference_element_partition_of_unity_and_offset_conditioning() -> None:
    # Partition of unity: sum(N_i) == 1.0 for all supported reference elements
    for ctype in (MeshCellType.TETRA, MeshCellType.HEXAHEDRON, MeshCellType.WEDGE):
        vals = shape_functions(ctype, 0.2, 0.3, 0.1)
        assert math.isclose(sum(vals), 1.0, rel_tol=1e-14, abs_tol=1e-14)

    pts = [(0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (0.0, 3.0, 0.0), (0.0, 0.0, 4.0)]
    for corner, expected in zip(TETRA_REF_COORDS, pts, strict=True):
        mapped = map_reference_to_physical(MeshCellType.TETRA, pts, *corner)
        assert mapped == expected

    # Large coordinate offset (1e9) must not suffer catastrophic cancellation in det(J)
    offset = 1e9
    offset_tet = Mesh(
        geometry=MeshGeometry(
            3,
            (
                MeshPoint(0, (offset, offset, offset)),
                MeshPoint(1, (offset + 1.0, offset, offset)),
                MeshPoint(2, (offset, offset + 1.0, offset)),
                MeshPoint(3, (offset, offset, offset + 1.0)),
            ),
        ),
        topology=MeshTopology((MeshCell(0, MeshCellType.TETRA, (0, 1, 2, 3)),), 3),
    )
    rep = analyze_mesh_jacobians(offset_tet).cell_reports[0]
    assert math.isclose(rep.min_determinant or 0.0, 1.0, rel_tol=1e-6)
    assert rep.conditioning == "well_conditioned"


def test_topology_orphans_nonmanifold_orientation_and_components() -> None:
    # Two disconnected triangles + 1 orphaned point
    mesh = Mesh(
        geometry=MeshGeometry(
            2,
            (
                MeshPoint(0, (0.0, 0.0)),
                MeshPoint(1, (1.0, 0.0)),
                MeshPoint(2, (0.0, 1.0)),
                MeshPoint(3, (5.0, 0.0)),
                MeshPoint(4, (6.0, 0.0)),
                MeshPoint(5, (5.0, 1.0)),
                MeshPoint(99, (10.0, 10.0)),  # orphaned
            ),
        ),
        topology=MeshTopology(
            (
                MeshCell(0, MeshCellType.TRIANGLE, (0, 1, 2)),
                MeshCell(1, MeshCellType.TRIANGLE, (3, 4, 5)),
            ),
            2,
        ),
    )
    topo = analyze_mesh_topology(mesh)
    assert topo.orphaned_point_ids == (99,)
    assert topo.connected_component_count == 2
    assert topo.non_manifold_face_count == 0
    assert topo.is_topologically_valid is True

    # Two triangles sharing edge (0,1) with SAME winding -> orientation_inconsistent_face_count == 1
    inconsistent_mesh = Mesh(
        geometry=MeshGeometry(
            2,
            (
                MeshPoint(0, (0.0, 0.0)),
                MeshPoint(1, (1.0, 0.0)),
                MeshPoint(2, (0.5, 1.0)),
                MeshPoint(3, (0.5, -1.0)),
            ),
        ),
        topology=MeshTopology(
            (
                MeshCell(0, MeshCellType.TRIANGLE, (0, 1, 2)),
                MeshCell(1, MeshCellType.TRIANGLE, (0, 1, 3)),  # same edge direction (0,1)!
            ),
            2,
        ),
    )
    inc_topo = analyze_mesh_topology(inconsistent_mesh)
    assert inc_topo.interior_face_count == 1
    assert inc_topo.orientation_inconsistent_face_count == 1


def test_quality_distributions_histograms_and_policy(tmp_path: Path) -> None:
    dist = compute_metric_distribution("test", [1.0, 2.0, 3.0, 4.0, None], num_bins=2)
    assert dist.count == 4
    assert dist.excluded_count == 1
    assert math.isclose(dist.mean or 0.0, 2.5, rel_tol=1e-12)
    assert sum(b[2] for b in dist.histogram) == 4

    pol_path = tmp_path / "policy.json"
    pol_path.write_text(
        json.dumps({"max_aspect_ratio": 1.05, "max_inverted_cells": 0}), encoding="utf-8"
    )
    pol = load_quality_policy(pol_path)
    assert isinstance(pol, MeshQualityPolicy)

    # Right triangle (3,4,5) has aspect ratio > 1.05 -> policy fails
    tri = Mesh(
        geometry=MeshGeometry(
            2,
            (MeshPoint(0, (0.0, 0.0)), MeshPoint(1, (3.0, 0.0)), MeshPoint(2, (0.0, 4.0))),
        ),
        topology=MeshTopology((MeshCell(0, MeshCellType.TRIANGLE, (0, 1, 2)),), 2),
    )
    assess = evaluate_mesh_quality(tri, policy=pol, include_jacobians=False, include_topology=True)
    assert assess.policy_passed is False
    assert any(i.code == "aspect_ratio_exceeded" for i in assess.issues)
