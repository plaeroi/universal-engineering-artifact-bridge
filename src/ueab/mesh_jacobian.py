"""Isoparametric Jacobian quality diagnostics for 3D linear elements."""

from __future__ import annotations

from dataclasses import dataclass

from ueab.mesh_contracts import Mesh, MeshCellType
from ueab.mesh_quality import compute_bounding_box
from ueab.reference_elements import (
    REFERENCE_ELEMENTS,
    Vec3,
    det3,
    evaluate_jacobian_columns,
    norm3,
    scaled_jacobian,
)


@dataclass(frozen=True, slots=True)
class CellJacobianReport:
    """Isoparametric Jacobian diagnostics for a single 3D cell."""

    cell_id: int
    cell_type: MeshCellType
    jacobian_supported: bool
    sample_count: int
    min_determinant: float | None
    max_determinant: float | None
    min_scaled_jacobian: float | None
    sign_consistent: bool | None
    is_degenerate: bool | None
    is_inverted: bool | None
    sampling_strategy: str
    limitation_note: str
    negative_sample_count: int = 0
    near_zero_sample_count: int = 0
    conditioning: str = "well_conditioned"


@dataclass(frozen=True, slots=True)
class MeshJacobianReport:
    """Aggregate isoparametric Jacobian report for a 3D mesh."""

    cell_reports: tuple[CellJacobianReport, ...]
    degenerate_cell_ids: tuple[int, ...]
    inverted_cell_ids: tuple[int, ...]
    unsupported_cell_ids: tuple[int, ...]
    limitations: tuple[str, ...]
    ill_conditioned_cell_ids: tuple[int, ...] = ()


def _element_characteristic_length(pts: list[Vec3]) -> float:
    max_len = 0.0
    p0 = pts[0]
    for p in pts[1:]:
        d = norm3((p[0] - p0[0], p[1] - p0[1], p[2] - p0[2]))
        if d > max_len:
            max_len = d
    return max_len


def analyze_mesh_jacobians(mesh: Mesh) -> MeshJacobianReport:
    """Compute isoparametric Jacobian diagnostics for 3D linear elements."""
    point_map: dict[int, Vec3] = {
        pt.point_id: (pt.coordinates[0], pt.coordinates[1], pt.coordinates[2])
        if len(pt.coordinates) == 3
        else (pt.coordinates[0], pt.coordinates[1], 0.0)
        for pt in mesh.geometry.points
    }
    bbox = compute_bounding_box(mesh)
    global_scale = 1.0
    if bbox is not None:
        global_scale = max((bbox[1][i] - bbox[0][i] for i in range(len(bbox[0]))), default=1.0)
        global_scale = max(global_scale, 1e-30)

    reports: list[CellJacobianReport] = []
    deg_ids: list[int] = []
    inv_ids: list[int] = []
    ill_ids: list[int] = []
    unsup_ids: list[int] = []

    for cell in mesh.topology.cells:
        pts = [point_map[pid] for pid in cell.connectivity]
        ref = REFERENCE_ELEMENTS.get(cell.cell_type)
        if ref is None:
            rep = CellJacobianReport(
                cell_id=cell.cell_id,
                cell_type=cell.cell_type,
                jacobian_supported=False,
                sample_count=0,
                min_determinant=None,
                max_determinant=None,
                min_scaled_jacobian=None,
                sign_consistent=None,
                is_degenerate=None,
                is_inverted=None,
                sampling_strategy="unsupported",
                limitation_note=(
                    f"Isoparametric Jacobian analysis is not supported for {cell.cell_type.value}; "
                    "use tetrahedral-decomposition diagnostics in analyze_mesh_quality."
                ),
                conditioning="unsupported",
            )
            unsup_ids.append(cell.cell_id)
            reports.append(rep)
            continue

        elem_scale = max(_element_characteristic_length(pts), 1e-30)
        # Scale-aware determinant tolerance: relative to element's own characteristic volume!
        det_tol = 1e-12 * (elem_scale**3)

        dets: list[float] = []
        sjs: list[float] = []
        for xi, eta, zeta in ref.sample_points:
            c0, c1, c2 = evaluate_jacobian_columns(cell.cell_type, pts, xi, eta, zeta)
            d = det3(c0, c1, c2)
            dets.append(d)
            sj = scaled_jacobian(c0, c1, c2, d)
            if sj is not None:
                sjs.append(sj)

        min_d, max_d = min(dets), max(dets)
        min_sj = min(sjs) if sjs else None
        neg_cnt = sum(1 for d in dets if d < -det_tol)
        zero_cnt = sum(1 for d in dets if abs(d) <= det_tol)
        all_pos = neg_cnt == 0 and zero_cnt == 0
        all_neg = neg_cnt == len(dets)
        is_deg = zero_cnt > 0
        is_inv = neg_cnt > 0

        if is_deg or is_inv:
            cond = "geometrically_invalid"
        elif min_sj is not None and min_sj < 1e-3:
            cond = "ill_conditioned"
            ill_ids.append(cell.cell_id)
        else:
            cond = "well_conditioned"

        note = (
            "Constant Jacobian over linear tetrahedron."
            if cell.cell_type == MeshCellType.TETRA
            else (
                "Positive sampled determinants do not prove global "
                "injectivity for arbitrarily warped elements."
            )
        )
        rep = CellJacobianReport(
            cell_id=cell.cell_id,
            cell_type=cell.cell_type,
            jacobian_supported=True,
            sample_count=len(ref.sample_points),
            min_determinant=min_d,
            max_determinant=max_d,
            min_scaled_jacobian=min_sj,
            sign_consistent=all_pos or all_neg,
            is_degenerate=is_deg,
            is_inverted=is_inv,
            sampling_strategy=ref.sampling_method,
            limitation_note=note,
            negative_sample_count=neg_cnt,
            near_zero_sample_count=zero_cnt,
            conditioning=cond,
        )
        reports.append(rep)
        if is_deg:
            deg_ids.append(cell.cell_id)
        if is_inv:
            inv_ids.append(cell.cell_id)

    _ = global_scale
    return MeshJacobianReport(
        cell_reports=tuple(reports),
        degenerate_cell_ids=tuple(deg_ids),
        inverted_cell_ids=tuple(inv_ids),
        unsupported_cell_ids=tuple(unsup_ids),
        ill_conditioned_cell_ids=tuple(ill_ids),
        limitations=(
            "Sampled positive Jacobian determinants on trilinear hexahedra and wedges do not "
            "prove global validity for arbitrarily warped elements.",
        ),
    )
