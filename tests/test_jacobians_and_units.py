"""Tests for isoparametric Jacobian quality diagnostics, unit registry, and CRS."""

from __future__ import annotations

import math

import pytest

from ueab.contracts import CoordinateReference, UnitSpec
from ueab.exceptions import UnsupportedConversionError, ValidationError
from ueab.mesh_contracts import (
    Mesh,
    MeshCell,
    MeshCellType,
    MeshGeometry,
    MeshPoint,
    MeshTopology,
)
from ueab.mesh_jacobian import analyze_mesh_jacobians
from ueab.units import are_units_compatible, convert_unit_value, validate_known_unit


def test_jacobian_unit_tet_inverted_tet_and_degenerate_tet() -> None:
    # Unit tet: J = I_3, det(J) = 1.0, scaled_jacobian = 1.0
    unit_tet = Mesh(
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
    rep = analyze_mesh_jacobians(unit_tet).cell_reports[0]
    assert math.isclose(rep.min_determinant or 0.0, 1.0, rel_tol=1e-12)
    assert math.isclose(rep.min_scaled_jacobian or 0.0, 1.0, rel_tol=1e-12)
    assert rep.is_inverted is False
    assert rep.is_degenerate is False

    # Inverted tet: swap vertices 1 and 2 -> det(J) = -1.0
    inv_tet = Mesh(
        geometry=unit_tet.geometry,
        topology=MeshTopology((MeshCell(0, MeshCellType.TETRA, (0, 2, 1, 3)),), 3),
    )
    inv_rep = analyze_mesh_jacobians(inv_tet).cell_reports[0]
    assert math.isclose(inv_rep.min_determinant or 0.0, -1.0, rel_tol=1e-12)
    assert inv_rep.is_inverted is True

    # Degenerate coplanar tet -> det(J) = 0.0
    deg_tet = Mesh(
        geometry=MeshGeometry(
            3,
            (
                MeshPoint(0, (0.0, 0.0, 0.0)),
                MeshPoint(1, (1.0, 0.0, 0.0)),
                MeshPoint(2, (0.0, 1.0, 0.0)),
                MeshPoint(3, (1.0, 1.0, 0.0)),
            ),
        ),
        topology=MeshTopology((MeshCell(0, MeshCellType.TETRA, (0, 1, 2, 3)),), 3),
    )
    deg_rep = analyze_mesh_jacobians(deg_tet).cell_reports[0]
    assert math.isclose(deg_rep.min_determinant or 0.0, 0.0, abs_tol=1e-12)
    assert deg_rep.is_degenerate is True


def test_jacobian_unit_hex_stretched_hex_warped_hex_wedge_and_pyramid() -> None:
    # Stretched hex [0,2] x [0,3] x [0,4]: det(J) = (2*3*4)/8 = 3.0, scaled_jacobian = 1.0
    stretched_hex = Mesh(
        geometry=MeshGeometry(
            3,
            (
                MeshPoint(0, (0.0, 0.0, 0.0)),
                MeshPoint(1, (2.0, 0.0, 0.0)),
                MeshPoint(2, (2.0, 3.0, 0.0)),
                MeshPoint(3, (0.0, 3.0, 0.0)),
                MeshPoint(4, (0.0, 0.0, 4.0)),
                MeshPoint(5, (2.0, 0.0, 4.0)),
                MeshPoint(6, (2.0, 3.0, 4.0)),
                MeshPoint(7, (0.0, 3.0, 4.0)),
            ),
        ),
        topology=MeshTopology((MeshCell(0, MeshCellType.HEXAHEDRON, (0, 1, 2, 3, 4, 5, 6, 7)),), 3),
    )
    hex_rep = analyze_mesh_jacobians(stretched_hex).cell_reports[0]
    assert hex_rep.sample_count == 9
    assert math.isclose(hex_rep.min_determinant or 0.0, 3.0, rel_tol=1e-12)
    assert math.isclose(hex_rep.max_determinant or 0.0, 3.0, rel_tol=1e-12)
    assert math.isclose(hex_rep.min_scaled_jacobian or 0.0, 1.0, rel_tol=1e-12)

    # Right triangular prism (WEDGE): unit right tri x [0,1] -> det(J) = 0.5
    wedge = Mesh(
        geometry=MeshGeometry(
            3,
            (
                MeshPoint(0, (0.0, 0.0, 0.0)),
                MeshPoint(1, (1.0, 0.0, 0.0)),
                MeshPoint(2, (0.0, 1.0, 0.0)),
                MeshPoint(3, (0.0, 0.0, 1.0)),
                MeshPoint(4, (1.0, 0.0, 1.0)),
                MeshPoint(5, (0.0, 1.0, 1.0)),
            ),
        ),
        topology=MeshTopology((MeshCell(0, MeshCellType.WEDGE, (0, 1, 2, 3, 4, 5)),), 3),
    )
    wedge_rep = analyze_mesh_jacobians(wedge).cell_reports[0]
    assert wedge_rep.sample_count == 7
    assert math.isclose(wedge_rep.min_determinant or 0.0, 0.5, rel_tol=1e-12)

    # Pyramid: Jacobian explicitly unsupported
    pyr = Mesh(
        geometry=MeshGeometry(
            3,
            (
                MeshPoint(0, (0.0, 0.0, 0.0)),
                MeshPoint(1, (1.0, 0.0, 0.0)),
                MeshPoint(2, (1.0, 1.0, 0.0)),
                MeshPoint(3, (0.0, 1.0, 0.0)),
                MeshPoint(4, (0.5, 0.5, 1.0)),
            ),
        ),
        topology=MeshTopology((MeshCell(0, MeshCellType.PYRAMID, (0, 1, 2, 3, 4)),), 3),
    )
    pyr_j = analyze_mesh_jacobians(pyr)
    assert pyr_j.unsupported_cell_ids == (0,)
    assert pyr_j.cell_reports[0].jacobian_supported is False


def test_unit_registry_and_coordinate_handedness() -> None:
    m = UnitSpec("m", verified=True)
    mm = UnitSpec("mm", verified=True)
    deg_c = UnitSpec("degC", verified=True)
    kelvin = UnitSpec("K", verified=True)

    assert are_units_compatible(m, mm) is True
    assert are_units_compatible(m, kelvin) is False
    assert math.isclose(convert_unit_value(1500.0, mm, m), 1.5, rel_tol=1e-12)
    assert math.isclose(convert_unit_value(0.0, deg_c, kelvin), 273.15, rel_tol=1e-12)
    assert math.isclose(convert_unit_value(300.15, kelvin, deg_c), 27.0, rel_tol=1e-12)

    with pytest.raises(ValidationError) as exc_log:
        validate_known_unit(UnitSpec("dB"))
    assert exc_log.value.code == "unsupported_logarithmic_unit"

    with pytest.raises(UnsupportedConversionError) as exc_unv:
        convert_unit_value(1.0, UnitSpec("mm", verified=False), m)
    assert exc_unv.value.code == "unverified_source_unit"

    with pytest.raises(ValidationError):
        CoordinateReference(frame_id="NED", handedness="arbitrary")
