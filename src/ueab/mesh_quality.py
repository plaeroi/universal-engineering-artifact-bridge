"""Analytical and decomposition-based geometric quality diagnostics for UEAB meshes."""

from __future__ import annotations

import math

from ueab.mesh_contracts import (
    CellQualityMetric,
    Mesh,
    MeshCellType,
    MeshQualityReport,
)

_Vec3 = tuple[float, float, float]


def _to_vec3(coords: tuple[float, ...]) -> _Vec3:
    if len(coords) == 2:
        return (coords[0], coords[1], 0.0)
    return (coords[0], coords[1], coords[2])


def _sub(a: _Vec3, b: _Vec3) -> _Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a: _Vec3, b: _Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: _Vec3, b: _Vec3) -> _Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _norm(a: _Vec3) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _dist(a: _Vec3, b: _Vec3) -> float:
    return _norm(_sub(a, b))


def _tet_signed_volume(p0: _Vec3, p1: _Vec3, p2: _Vec3, p3: _Vec3) -> float:
    return _dot(_sub(p1, p0), _cross(_sub(p2, p0), _sub(p3, p0))) / 6.0


def _triangle_2d_signed_area(p0: _Vec3, p1: _Vec3, p2: _Vec3) -> float:
    return 0.5 * ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]))


def _angle_deg(a: float, b: float, c: float) -> float:
    if a <= 0.0 or b <= 0.0:
        return 0.0
    cos_val = (a * a + b * b - c * c) / (2.0 * a * b)
    cos_val = max(-1.0, min(1.0, cos_val))
    return math.degrees(math.acos(cos_val))


def compute_bounding_box(mesh: Mesh) -> tuple[tuple[float, ...], tuple[float, ...]] | None:
    """Compute the axis-aligned bounding box of finite mesh coordinates."""
    if not mesh.geometry.points:
        return None
    dim = mesh.geometry.spatial_dimension
    mins = [math.inf] * dim
    maxs = [-math.inf] * dim
    for pt in mesh.geometry.points:
        for i in range(dim):
            v = pt.coordinates[i]
            if not math.isfinite(v):
                return None
            if v < mins[i]:
                mins[i] = v
            if v > maxs[i]:
                maxs[i] = v
    return (tuple(mins), tuple(maxs))


def analyze_mesh_quality(mesh: Mesh) -> MeshQualityReport:
    """Compute documented geometric quality metrics for all supported cells in ``mesh``."""
    point_map: dict[int, _Vec3] = {
        pt.point_id: _to_vec3(pt.coordinates) for pt in mesh.geometry.points
    }
    bbox = compute_bounding_box(mesh)
    scale = 1.0
    if bbox is not None:
        extents = [bbox[1][i] - bbox[0][i] for i in range(len(bbox[0]))]
        scale = max(max(extents, default=1.0), 1.0)

    len_tol = 1e-12 * scale
    area_tol = 1e-12 * (scale**2)
    vol_tol = 1e-12 * (scale**3)

    cell_type_counts: dict[str, int] = {}
    metrics: list[CellQualityMetric] = []
    degenerate_ids: list[int] = []
    inverted_ids: list[int] = []
    limitations: list[str] = []
    has_poly_decomp = False

    for cell in mesh.topology.cells:
        key = cell.cell_type.value
        cell_type_counts[key] = cell_type_counts.get(key, 0) + 1
        pts = [point_map[pid] for pid in cell.connectivity]
        metric = _analyze_cell(
            cell.cell_id,
            cell.cell_type,
            pts,
            spatial_dim=mesh.geometry.spatial_dimension,
            len_tol=len_tol,
            area_tol=area_tol,
            vol_tol=vol_tol,
        )
        if cell.cell_type in (MeshCellType.HEXAHEDRON, MeshCellType.WEDGE, MeshCellType.PYRAMID):
            has_poly_decomp = True
        metrics.append(metric)
        if metric.is_degenerate:
            degenerate_ids.append(cell.cell_id)
        if metric.is_inverted:
            inverted_ids.append(cell.cell_id)

    if has_poly_decomp:
        limitations.append(
            "Hexahedron, wedge, and pyramid volumes use tetrahedral decomposition; "
            "results are not a universal finite-element "
            "Jacobian metric for warped or nonconvex cells."
        )

    return MeshQualityReport(
        point_count=len(mesh.geometry.points),
        cell_count=len(mesh.topology.cells),
        cell_type_counts=cell_type_counts,
        bounding_box=bbox,
        degenerate_cell_ids=tuple(degenerate_ids),
        inverted_cell_ids=tuple(inverted_ids),
        cell_metrics=tuple(metrics),
        limitations=tuple(limitations),
    )


def _analyze_cell(
    cell_id: int,
    cell_type: MeshCellType,
    pts: list[_Vec3],
    *,
    spatial_dim: int,
    len_tol: float,
    area_tol: float,
    vol_tol: float,
) -> CellQualityMetric:
    if cell_type == MeshCellType.LINE:
        length = _dist(pts[0], pts[1])
        return CellQualityMetric(
            cell_id=cell_id,
            cell_type=cell_type,
            measure=length,
            signed_measure=None,
            min_edge_length=length,
            max_edge_length=length,
            aspect_ratio=1.0 if length > len_tol else None,
            min_angle_deg=None,
            is_degenerate=length <= len_tol,
            is_inverted=False,
            method_note="Euclidean edge length.",
        )

    if cell_type == MeshCellType.TRIANGLE:
        e01 = _dist(pts[0], pts[1])
        e12 = _dist(pts[1], pts[2])
        e20 = _dist(pts[2], pts[0])
        min_e = min(e01, e12, e20)
        max_e = max(e01, e12, e20)
        area = 0.5 * _norm(_cross(_sub(pts[1], pts[0]), _sub(pts[2], pts[0])))
        signed = _triangle_2d_signed_area(pts[0], pts[1], pts[2]) if spatial_dim == 2 else None
        is_deg = area <= area_tol or min_e <= len_tol
        is_inv = signed is not None and signed < -area_tol
        min_ang = min(
            _angle_deg(e01, e20, e12),
            _angle_deg(e01, e12, e20),
            _angle_deg(e12, e20, e01),
        )
        aspect = (max_e * (e01 + e12 + e20)) / (4.0 * math.sqrt(3.0) * area) if not is_deg else None
        return CellQualityMetric(
            cell_id=cell_id,
            cell_type=cell_type,
            measure=area,
            signed_measure=signed,
            min_edge_length=min_e,
            max_edge_length=max_e,
            aspect_ratio=aspect,
            min_angle_deg=min_ang,
            is_degenerate=is_deg,
            is_inverted=is_inv,
            method_note="Exact triangle area, law-of-cosines angles, normalized aspect ratio.",
        )

    if cell_type == MeshCellType.QUAD:
        edges = [
            _dist(pts[0], pts[1]),
            _dist(pts[1], pts[2]),
            _dist(pts[2], pts[3]),
            _dist(pts[3], pts[0]),
        ]
        min_e = min(edges)
        max_e = max(edges)
        a1 = 0.5 * _norm(_cross(_sub(pts[1], pts[0]), _sub(pts[2], pts[0])))
        a2 = 0.5 * _norm(_cross(_sub(pts[2], pts[0]), _sub(pts[3], pts[0])))
        area = a1 + a2
        signed = (
            _triangle_2d_signed_area(pts[0], pts[1], pts[2])
            + _triangle_2d_signed_area(pts[0], pts[2], pts[3])
            if spatial_dim == 2
            else None
        )
        is_deg = area <= area_tol or min_e <= len_tol
        is_inv = signed is not None and signed < -area_tol
        return CellQualityMetric(
            cell_id=cell_id,
            cell_type=cell_type,
            measure=area,
            signed_measure=signed,
            min_edge_length=min_e,
            max_edge_length=max_e,
            aspect_ratio=(max_e / min_e) if min_e > len_tol else None,
            min_angle_deg=None,
            is_degenerate=is_deg,
            is_inverted=is_inv,
            method_note="Diagonal-split quad area; 2D signed orientation via shoelace sum.",
        )

    if cell_type == MeshCellType.TETRA:
        edges = [
            _dist(pts[0], pts[1]),
            _dist(pts[1], pts[2]),
            _dist(pts[2], pts[0]),
            _dist(pts[0], pts[3]),
            _dist(pts[1], pts[3]),
            _dist(pts[2], pts[3]),
        ]
        min_e = min(edges)
        max_e = max(edges)
        signed_vol = _tet_signed_volume(pts[0], pts[1], pts[2], pts[3])
        abs_vol = abs(signed_vol)
        is_deg = abs_vol <= vol_tol or min_e <= len_tol
        is_inv = signed_vol < -vol_tol
        return CellQualityMetric(
            cell_id=cell_id,
            cell_type=cell_type,
            measure=abs_vol,
            signed_measure=signed_vol,
            min_edge_length=min_e,
            max_edge_length=max_e,
            aspect_ratio=(max_e / min_e) if min_e > len_tol else None,
            min_angle_deg=None,
            is_degenerate=is_deg,
            is_inverted=is_inv,
            method_note="Exact signed tetrahedron determinant volume.",
        )

    # Polyhedral decomposition for Pyramid, Wedge, Hexahedron.
    if cell_type == MeshCellType.PYRAMID:
        edge_pairs = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (1, 4), (2, 4), (3, 4)]
        tets = [(0, 1, 2, 4), (0, 2, 3, 4)]
    elif cell_type == MeshCellType.WEDGE:
        edge_pairs = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5)]
        tets = [(0, 1, 2, 3), (1, 2, 3, 4), (2, 3, 4, 5)]
    else:  # HEXAHEDRON
        edge_pairs = [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 0),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 4),
            (0, 4),
            (1, 5),
            (2, 6),
            (3, 7),
        ]
        tets = [(0, 1, 3, 4), (1, 2, 3, 6), (1, 4, 5, 6), (3, 4, 6, 7), (1, 3, 4, 6)]

    edges = [_dist(pts[i], pts[j]) for i, j in edge_pairs]
    min_e = min(edges)
    max_e = max(edges)
    tet_vols = [_tet_signed_volume(pts[a], pts[b], pts[c], pts[d]) for a, b, c, d in tets]
    signed_vol = sum(tet_vols)
    abs_vol = abs(signed_vol)
    is_deg = abs_vol <= vol_tol or min_e <= len_tol
    is_inv = signed_vol < -vol_tol or any(v < -vol_tol for v in tet_vols)
    return CellQualityMetric(
        cell_id=cell_id,
        cell_type=cell_type,
        measure=abs_vol,
        signed_measure=signed_vol,
        min_edge_length=min_e,
        max_edge_length=max_e,
        aspect_ratio=(max_e / min_e) if min_e > len_tol else None,
        min_angle_deg=None,
        is_degenerate=is_deg,
        is_inverted=is_inv,
        method_note=(
            "Decomposition-based signed volume; not a universal FEA Jacobian metric "
            "for warped or nonconvex cells."
        ),
    )
