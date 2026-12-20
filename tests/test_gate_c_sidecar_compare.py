"""Gate C tests: sidecar-aware mesh comparison CLI and SDK."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ueab.cli import main
from ueab.contracts import UnitSpec
from ueab.exceptions import IntegrityError
from ueab.mesh_contracts import (
    Mesh,
    MeshCell,
    MeshCellType,
    MeshGeometry,
    MeshPoint,
    MeshTopology,
)
from ueab.mesh_interchange import compare_mesh_files
from ueab.sidecar import create_sidecar
from ueab.vtk_adapter import VTKLegacyAdapter


def test_sidecar_aware_mesh_compare_and_stale_rejection(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mesh_with_unit = Mesh(
        geometry=MeshGeometry(
            spatial_dimension=3,
            points=(
                MeshPoint(0, (0.0, 0.0, 0.0)),
                MeshPoint(1, (1.0, 0.0, 0.0)),
                MeshPoint(2, (0.0, 1.0, 0.0)),
                MeshPoint(3, (0.0, 0.0, 1.0)),
            ),
            coordinate_unit=UnitSpec("m", verified=True),
        ),
        topology=MeshTopology((MeshCell(0, MeshCellType.TETRA, (0, 1, 2, 3)),), 3),
    )
    a_vtk = tmp_path / "a.vtk"
    b_vtk = tmp_path / "b.vtk"
    VTKLegacyAdapter().write_mesh(mesh_with_unit, a_vtk)
    VTKLegacyAdapter().write_mesh(mesh_with_unit, b_vtk)

    create_sidecar(a_vtk, artifact_format="vtk-legacy-ascii", mesh=mesh_with_unit)
    create_sidecar(b_vtk, artifact_format="vtk-legacy-ascii", mesh=mesh_with_unit)

    assert main(["mesh", "compare", str(a_vtk), str(b_vtk), "--sidecar-aware", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["is_equivalent"] is True
    assert any(f["aspect"] == "sidecar_metadata" for f in out["findings"])

    # Tamper b.vtk -> sidecar-aware compare must fail closed with IntegrityError!
    b_vtk.write_text("TAMPERED", encoding="ascii")
    with pytest.raises(IntegrityError) as exc_info:
        compare_mesh_files(a_vtk, b_vtk, sidecar_aware=True)
    assert exc_info.value.code == "stale_sidecar"
