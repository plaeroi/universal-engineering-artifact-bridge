"""Reference-element geometry, shape functions, derivatives, and Jacobian evaluation."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ueab.mesh_contracts import MeshCellType

Vec3 = tuple[float, float, float]

_G2 = 1.0 / math.sqrt(3.0)

TETRA_REF_COORDS: tuple[Vec3, ...] = (
    (0.0, 0.0, 0.0),
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
)
TETRA_REF_VOLUME = 1.0 / 6.0
TETRA_SAMPLE_POINTS: tuple[Vec3, ...] = ((0.25, 0.25, 0.25),)

HEX_REF_COORDS: tuple[Vec3, ...] = (
    (-1.0, -1.0, -1.0),
    (1.0, -1.0, -1.0),
    (1.0, 1.0, -1.0),
    (-1.0, 1.0, -1.0),
    (-1.0, -1.0, 1.0),
    (1.0, -1.0, 1.0),
    (1.0, 1.0, 1.0),
    (-1.0, 1.0, 1.0),
)
HEX_REF_VOLUME = 8.0
HEX_SAMPLE_POINTS: tuple[Vec3, ...] = (
    (-_G2, -_G2, -_G2),
    (_G2, -_G2, -_G2),
    (_G2, _G2, -_G2),
    (-_G2, _G2, -_G2),
    (-_G2, -_G2, _G2),
    (_G2, -_G2, _G2),
    (_G2, _G2, _G2),
    (-_G2, _G2, _G2),
    (0.0, 0.0, 0.0),
)

WEDGE_REF_VOLUME = 1.0
WEDGE_SAMPLE_POINTS: tuple[Vec3, ...] = (
    (1.0 / 6.0, 1.0 / 6.0, -_G2),
    (2.0 / 3.0, 1.0 / 6.0, -_G2),
    (1.0 / 6.0, 2.0 / 3.0, -_G2),
    (1.0 / 6.0, 1.0 / 6.0, _G2),
    (2.0 / 3.0, 1.0 / 6.0, _G2),
    (1.0 / 6.0, 2.0 / 3.0, _G2),
    (1.0 / 3.0, 1.0 / 3.0, 0.0),
)


@dataclass(frozen=True, slots=True)
class ReferenceElementSpec:
    """Reference-element domain and volume factor for isoparametric mapping."""

    cell_type: MeshCellType
    reference_volume: float
    sample_points: tuple[Vec3, ...]
    sampling_method: str


REFERENCE_ELEMENTS: dict[MeshCellType, ReferenceElementSpec] = {
    MeshCellType.TETRA: ReferenceElementSpec(
        cell_type=MeshCellType.TETRA,
        reference_volume=TETRA_REF_VOLUME,
        sample_points=TETRA_SAMPLE_POINTS,
        sampling_method="constant_linear_tet_centroid_(0.25,0.25,0.25)",
    ),
    MeshCellType.HEXAHEDRON: ReferenceElementSpec(
        cell_type=MeshCellType.HEXAHEDRON,
        reference_volume=HEX_REF_VOLUME,
        sample_points=HEX_SAMPLE_POINTS,
        sampling_method="2x2x2_gauss_plus_center",
    ),
    MeshCellType.WEDGE: ReferenceElementSpec(
        cell_type=MeshCellType.WEDGE,
        reference_volume=WEDGE_REF_VOLUME,
        sample_points=WEDGE_SAMPLE_POINTS,
        sampling_method="3pt_tri_x_2pt_gauss_plus_center",
    ),
}


def shape_functions(
    cell_type: MeshCellType, xi: float, eta: float, zeta: float
) -> tuple[float, ...]:
    """Evaluate isoparametric Lagrange shape functions at reference coordinates."""
    if cell_type == MeshCellType.TETRA:
        return (1.0 - xi - eta - zeta, xi, eta, zeta)
    if cell_type == MeshCellType.HEXAHEDRON:
        return tuple(
            0.125 * (1.0 + sx * xi) * (1.0 + sy * eta) * (1.0 + sz * zeta)
            for sx, sy, sz in HEX_REF_COORDS
        )
    if cell_type == MeshCellType.WEDGE:
        l_vals = (1.0 - xi - eta, xi, eta)
        return tuple(
            0.5 * l_vals[idx % 3] * (1.0 + (-1.0 if idx < 3 else 1.0) * zeta) for idx in range(6)
        )
    raise ValueError(f"Unsupported reference element for shape_functions: {cell_type!r}")


def shape_function_derivatives(
    cell_type: MeshCellType,
    xi: float,
    eta: float,
    zeta: float,
) -> tuple[Vec3, ...]:
    """Evaluate partial derivatives (dN/dxi, dN/deta, dN/dzeta) at reference coordinates."""
    if cell_type == MeshCellType.TETRA:
        return (
            (-1.0, -1.0, -1.0),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
        )
    if cell_type == MeshCellType.HEXAHEDRON:
        return tuple(
            (
                0.125 * sx * (1.0 + sy * eta) * (1.0 + sz * zeta),
                0.125 * sy * (1.0 + sx * xi) * (1.0 + sz * zeta),
                0.125 * sz * (1.0 + sx * xi) * (1.0 + sy * eta),
            )
            for sx, sy, sz in HEX_REF_COORDS
        )
    if cell_type == MeshCellType.WEDGE:
        l_vals = (1.0 - xi - eta, xi, eta)
        dl_dxi = (-1.0, 1.0, 0.0)
        dl_deta = (-1.0, 0.0, 1.0)
        out: list[Vec3] = []
        for idx in range(6):
            tri_i = idx % 3
            sz = -1.0 if idx < 3 else 1.0
            z_fac = 0.5 * (1.0 + sz * zeta)
            out.append((dl_dxi[tri_i] * z_fac, dl_deta[tri_i] * z_fac, l_vals[tri_i] * 0.5 * sz))
        return tuple(out)
    raise ValueError(f"Unsupported reference element for shape_function_derivatives: {cell_type!r}")


def map_reference_to_physical(
    cell_type: MeshCellType,
    pts: list[Vec3],
    xi: float,
    eta: float,
    zeta: float,
) -> Vec3:
    """Map reference coordinates (xi, eta, zeta) to physical space."""
    n_vals = shape_functions(cell_type, xi, eta, zeta)
    x = sum(p[0] * n for p, n in zip(pts, n_vals, strict=True))
    y = sum(p[1] * n for p, n in zip(pts, n_vals, strict=True))
    z = sum(p[2] * n for p, n in zip(pts, n_vals, strict=True))
    return (x, y, z)


def evaluate_jacobian_columns(
    cell_type: MeshCellType,
    pts: list[Vec3],
    xi: float,
    eta: float,
    zeta: float,
) -> tuple[Vec3, Vec3, Vec3]:
    """Evaluate Jacobian matrix columns (dx/dxi, dx/deta, dx/dzeta) with origin-shift
    conditioning.
    """
    # Shift by pts[0] so large coordinate offsets do not cause catastrophic cancellation
    # (sum(dN_i) == 0 for every Lagrange basis, so shifting pts by a constant is exact).
    ox, oy, oz = pts[0]
    shifted = [(px - ox, py - oy, pz - oz) for px, py, pz in pts]
    grads = shape_function_derivatives(cell_type, xi, eta, zeta)
    j_xi = [0.0, 0.0, 0.0]
    j_eta = [0.0, 0.0, 0.0]
    j_zeta = [0.0, 0.0, 0.0]
    for (sx, sy, sz), (g_xi, g_eta, g_zeta) in zip(shifted, grads, strict=True):
        j_xi[0] += sx * g_xi
        j_xi[1] += sy * g_xi
        j_xi[2] += sz * g_xi
        j_eta[0] += sx * g_eta
        j_eta[1] += sy * g_eta
        j_eta[2] += sz * g_eta
        j_zeta[0] += sx * g_zeta
        j_zeta[1] += sy * g_zeta
        j_zeta[2] += sz * g_zeta
    return (
        (j_xi[0], j_xi[1], j_xi[2]),
        (j_eta[0], j_eta[1], j_eta[2]),
        (j_zeta[0], j_zeta[1], j_zeta[2]),
    )


def det3(c0: Vec3, c1: Vec3, c2: Vec3) -> float:
    """Compute 3x3 determinant from three column vectors."""
    return (
        c0[0] * (c1[1] * c2[2] - c1[2] * c2[1])
        - c0[1] * (c1[0] * c2[2] - c1[2] * c2[0])
        + c0[2] * (c1[0] * c2[1] - c1[1] * c2[0])
    )


def norm3(v: Vec3) -> float:
    """Compute Euclidean norm of a 3D vector."""
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def scaled_jacobian(c0: Vec3, c1: Vec3, c2: Vec3, det: float) -> float | None:
    """Compute dimensionless scaled Jacobian det(J) / (||J_0|| ||J_1|| ||J_2||) in [-1, 1]."""
    denom = norm3(c0) * norm3(c1) * norm3(c2)
    if denom <= 0.0:
        return None
    return det / denom
