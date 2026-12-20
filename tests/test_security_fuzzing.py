"""Gate C tests: deterministic bounded security fuzzing across UEAB parsers."""

from __future__ import annotations

import contextlib
import random
from pathlib import Path

from ueab.batch import load_batch_checkpoint, load_batch_job
from ueab.csv_adapter import CSVAdapter
from ueab.exceptions import UEABError
from ueab.gmsh_adapter import Gmsh22Adapter
from ueab.json_adapter import JSONDataAdapter
from ueab.sidecar import inspect_sidecar
from ueab.vtk_adapter import VTKLegacyAdapter
from ueab.vtu_adapter import VTUAdapter


def test_deterministic_fuzzing_parsers_fail_with_structured_ueab_errors(tmp_path: Path) -> None:
    rng = random.Random(20261213)
    samples = [
        b"",
        b"\x00\xff\xfe\xfd",
        b"NaN Infinity -Infinity",
        b'{"a": 1, "a": 2}',
        b"[" * 40 + b"1" + b"]" * 40,
        b"<!DOCTYPE foo><VTKFile/>",
        b"# vtk DataFile Version 4.2\ntitle\nBINARY\n",
        b"$MeshFormat\n4.1 0 8\n$EndMeshFormat\n",
    ]
    for _ in range(12):
        length = rng.randint(1, 256)
        samples.append(bytes(rng.randint(0, 255) for _ in range(length)))

    adapters_and_exts = [
        (VTKLegacyAdapter().read_mesh, ".vtk"),
        (VTUAdapter().read_mesh, ".vtu"),
        (Gmsh22Adapter().read_mesh, ".msh"),
        (CSVAdapter().read, ".csv"),
        (JSONDataAdapter().read, ".json"),
        (inspect_sidecar, ".ueab.json"),
        (load_batch_job, ".batch.json"),
        (load_batch_checkpoint, ".ckpt.json"),
    ]

    for idx, payload in enumerate(samples):
        for fn, ext in adapters_and_exts:
            p = tmp_path / f"fuzz_{idx}{ext}"
            p.write_bytes(payload)
            with contextlib.suppress(UEABError):
                fn(p)
