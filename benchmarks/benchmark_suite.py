"""Reproducible benchmark harness for UEAB v0.8.0 (wall-clock & peak memory)."""

from __future__ import annotations

import json
import platform
import tempfile
import time
import tracemalloc
from pathlib import Path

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
from ueab.mesh_quality_policy import evaluate_mesh_quality
from ueab.mesh_validation import validate_mesh
from ueab.vtu_adapter import VTUAdapter


def _build_synthetic_tet_grid(nx: int, ny: int, nz: int) -> Mesh:
    points: list[MeshPoint] = []
    for k in range(nz + 1):
        for j in range(ny + 1):
            for i in range(nx + 1):
                pid = k * (ny + 1) * (nx + 1) + j * (nx + 1) + i
                points.append(MeshPoint(pid, (float(i), float(j), float(k))))

    def _vid(i: int, j: int, k: int) -> int:
        return k * (ny + 1) * (nx + 1) + j * (nx + 1) + i

    cells: list[MeshCell] = []
    cid = 0
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                v0 = _vid(i, j, k)
                v1 = _vid(i + 1, j, k)
                v2 = _vid(i + 1, j + 1, k)
                v3 = _vid(i, j + 1, k)
                v4 = _vid(i, j, k + 1)
                v5 = _vid(i + 1, j, k + 1)
                v6 = _vid(i + 1, j + 1, k + 1)
                v7 = _vid(i, j + 1, k + 1)
                cells.append(
                    MeshCell(cid, MeshCellType.HEXAHEDRON, (v0, v1, v2, v3, v4, v5, v6, v7))
                )
                cid += 1

    density = FieldArray(
        name="density",
        association=FieldAssociation.CELL,
        tensor_rank=0,
        dtype="float64",
        values=tuple(1.225 for _ in cells),
    )
    return Mesh(
        geometry=MeshGeometry(3, tuple(points)),
        topology=MeshTopology(tuple(cells), 3),
        fields=FieldDataset((density,)),
    )


def run_benchmark(nx: int = 6, ny: int = 6, nz: int = 6) -> dict[str, object]:
    mesh = _build_synthetic_tet_grid(nx, ny, nz)
    adapter = VTUAdapter()

    with tempfile.TemporaryDirectory() as tmp:
        vtu_path = Path(tmp) / "bench.vtu"
        tracemalloc.start()

        t0 = time.perf_counter()
        adapter.write_mesh(mesh, vtu_path)
        t_write = time.perf_counter() - t0

        t1 = time.perf_counter()
        loaded = adapter.read_mesh(vtu_path)
        t_read = time.perf_counter() - t1

        t2 = time.perf_counter()
        _ = validate_mesh(loaded)
        t_val = time.perf_counter() - t2

        t3 = time.perf_counter()
        _ = evaluate_mesh_quality(loaded, include_jacobians=True, include_topology=True)
        t_qual = time.perf_counter() - t3

        t4 = time.perf_counter()
        _ = compare_meshes_quantitative(
            loaded, loaded, correspondence=CorrespondencePolicy.INDEX_ORDER
        )
        t_cmp = time.perf_counter() - t4

        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        return {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "grid": f"{nx}x{ny}x{nz}",
            "point_count": len(mesh.geometry.points),
            "cell_count": len(mesh.topology.cells),
            "vtu_bytes": vtu_path.stat().st_size,
            "write_sec": round(t_write, 4),
            "read_sec": round(t_read, 4),
            "validate_sec": round(t_val, 4),
            "quality_sec": round(t_qual, 4),
            "compare_sec": round(t_cmp, 4),
            "peak_traced_kib": round(peak_bytes / 1024.0, 1),
        }


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
