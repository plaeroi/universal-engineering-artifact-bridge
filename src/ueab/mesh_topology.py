"""Topological incidence, manifoldness, orientation consistency, and component analysis."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from ueab.mesh_contracts import Mesh, MeshCell, MeshCellType


@dataclass(frozen=True, slots=True)
class MeshTopologyReport:
    """Detailed topological verification report for a computational mesh."""

    point_count: int
    cell_count: int
    orphaned_point_ids: tuple[int, ...]
    duplicate_connectivity_cell_ids: tuple[int, ...]
    boundary_face_count: int
    interior_face_count: int
    non_manifold_face_count: int
    orientation_inconsistent_face_count: int
    connected_component_count: int
    is_topologically_valid: bool
    notes: tuple[str, ...] = ()


def _cell_oriented_faces(cell: MeshCell) -> tuple[tuple[int, ...], ...]:
    """Return outward-oriented topological faces (or edges for 2D cells)."""
    c = cell.connectivity
    ct = cell.cell_type
    if ct == MeshCellType.LINE:
        return ((c[0],), (c[1],))
    if ct == MeshCellType.TRIANGLE:
        return ((c[0], c[1]), (c[1], c[2]), (c[2], c[0]))
    if ct == MeshCellType.QUAD:
        return ((c[0], c[1]), (c[1], c[2]), (c[2], c[3]), (c[3], c[0]))
    if ct == MeshCellType.TETRA:
        return (
            (c[0], c[2], c[1]),
            (c[0], c[1], c[3]),
            (c[1], c[2], c[3]),
            (c[2], c[0], c[3]),
        )
    if ct == MeshCellType.HEXAHEDRON:
        return (
            (c[0], c[3], c[2], c[1]),
            (c[4], c[5], c[6], c[7]),
            (c[0], c[1], c[5], c[4]),
            (c[1], c[2], c[6], c[5]),
            (c[2], c[3], c[7], c[6]),
            (c[3], c[0], c[4], c[7]),
        )
    if ct == MeshCellType.WEDGE:
        return (
            (c[0], c[2], c[1]),
            (c[3], c[4], c[5]),
            (c[0], c[1], c[4], c[3]),
            (c[1], c[2], c[5], c[4]),
            (c[2], c[0], c[3], c[5]),
        )
    # PYRAMID
    return (
        (c[0], c[3], c[2], c[1]),
        (c[0], c[1], c[4]),
        (c[1], c[2], c[4]),
        (c[2], c[3], c[4]),
        (c[3], c[0], c[4]),
    )


def _canonical_face_key(face: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(sorted(face))


def _faces_have_opposite_winding(f1: tuple[int, ...], f2: tuple[int, ...]) -> bool:
    if len(f1) != len(f2):
        return False
    if len(f1) == 1:
        return True
    if len(f1) == 2:
        return f1[0] == f2[1] and f1[1] == f2[0]
    rev = f2[::-1]
    n = len(f1)
    return any(all(f1[i] == rev[(i + shift) % n] for i in range(n)) for shift in range(n))


def analyze_mesh_topology(mesh: Mesh) -> MeshTopologyReport:
    """Analyze manifoldness, orphaned points, orientation consistency, and components."""
    used_points: set[int] = set()
    face_incidences: dict[tuple[int, ...], list[tuple[int, tuple[int, ...]]]] = {}
    conn_seen: dict[tuple[int, ...], int] = {}
    dup_conn_cells: list[int] = []
    vertex_to_cells: dict[int, list[int]] = {}

    for cell in mesh.topology.cells:
        used_points.update(cell.connectivity)
        for vid in cell.connectivity:
            vertex_to_cells.setdefault(vid, []).append(cell.cell_id)

        canon_cell = tuple(sorted(cell.connectivity))
        if canon_cell in conn_seen:
            dup_conn_cells.append(cell.cell_id)
        else:
            conn_seen[canon_cell] = cell.cell_id

        for face in _cell_oriented_faces(cell):
            key = _canonical_face_key(face)
            face_incidences.setdefault(key, []).append((cell.cell_id, face))

    orphaned = tuple(pt.point_id for pt in mesh.geometry.points if pt.point_id not in used_points)

    boundary_cnt = 0
    interior_cnt = 0
    non_manifold_cnt = 0
    inconsistent_orient_cnt = 0

    for entries in face_incidences.values():
        k = len(entries)
        if k == 1:
            boundary_cnt += 1
        elif k == 2:
            interior_cnt += 1
            if not _faces_have_opposite_winding(entries[0][1], entries[1][1]):
                inconsistent_orient_cnt += 1
        else:
            non_manifold_cnt += 1

    # Connected components over shared vertices (distinguishes disconnected components from errors).
    cell_by_id = {c.cell_id: c for c in mesh.topology.cells}
    visited: set[int] = set()
    comp_count = 0
    for cell in mesh.topology.cells:
        if cell.cell_id in visited:
            continue
        comp_count += 1
        queue: deque[int] = deque([cell.cell_id])
        visited.add(cell.cell_id)
        while queue:
            cid = queue.popleft()
            for vid in cell_by_id[cid].connectivity:
                for nbr_cid in vertex_to_cells.get(vid, ()):
                    if nbr_cid not in visited:
                        visited.add(nbr_cid)
                        queue.append(nbr_cid)

    is_valid = len(dup_conn_cells) == 0 and non_manifold_cnt == 0
    notes: list[str] = []
    if comp_count > 1:
        notes.append(f"Mesh contains {comp_count} disconnected topological components.")
    if orphaned:
        notes.append(f"{len(orphaned)} orphaned point(s) are not referenced by any cell.")

    return MeshTopologyReport(
        point_count=len(mesh.geometry.points),
        cell_count=len(mesh.topology.cells),
        orphaned_point_ids=orphaned,
        duplicate_connectivity_cell_ids=tuple(dup_conn_cells),
        boundary_face_count=boundary_cnt,
        interior_face_count=interior_cnt,
        non_manifold_face_count=non_manifold_cnt,
        orientation_inconsistent_face_count=inconsistent_orient_cnt,
        connected_component_count=comp_count,
        is_topologically_valid=is_valid,
        notes=tuple(notes),
    )
