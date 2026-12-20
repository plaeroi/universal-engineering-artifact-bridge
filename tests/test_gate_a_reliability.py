"""Gate A verification: generation recovery, advisory locks, and sidecar-aware conversion."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from ueab.exceptions import IntegrityError
from ueab.mesh_interchange import convert_mesh_file
from ueab.publication import (
    PublicationState,
    advisory_file_lock,
    cleanup_orphaned_generations,
    generation_store_dir,
    recover_publication,
)
from ueab.sidecar import publish_coupled_artifact_and_sidecar, verify_sidecar


def test_generation_recovery_from_corrupted_current_and_cleanup(tmp_path: Path) -> None:
    art = tmp_path / "mesh.vtk"
    sc = tmp_path / "mesh.vtk.ueab.json"

    sc1 = publish_coupled_artifact_and_sidecar(
        art, sc, b"GEN1_VALID", artifact_format="vtk-legacy-ascii"
    )
    sc2 = publish_coupled_artifact_and_sidecar(
        art, sc, b"GEN2_VALID", artifact_format="vtk-legacy-ascii"
    )
    assert verify_sidecar(art, sc).is_valid is True

    # Corrupt live artifact AND delete gen2 immutable dir -> recovery must restore GEN1!
    art.write_bytes(b"CORRUPTED_BYTES")
    gen2_dir = generation_store_dir(art) / f"gen-{sc2.generation_id}"
    for child in gen2_dir.iterdir():
        child.unlink()
    gen2_dir.rmdir()

    rec = recover_publication(art, sc)
    assert rec.state == PublicationState.COMMITTED
    assert rec.recovered_from_fallback is True
    assert rec.restored_generation == sc1.generation_id
    assert art.read_bytes() == b"GEN1_VALID"
    assert verify_sidecar(art, sc).is_valid is True

    # Create an orphaned incomplete generation and verify cleanup removes only the orphan.
    orphan = generation_store_dir(art) / "gen-orphan123"
    orphan.mkdir(parents=True)
    (orphan / "artifact").write_bytes(b"PARTIAL")
    removed = cleanup_orphaned_generations(art)
    assert removed == ("gen-orphan123",)
    assert (generation_store_dir(art) / f"gen-{sc1.generation_id}").is_dir()


def test_advisory_lock_contends_across_subprocesses(tmp_path: Path) -> None:
    art = tmp_path / "locked.vtk"
    art.write_bytes(b"DATA")

    # Hold lock in parent, spawn subprocess trying to acquire the same lock with short timeout.
    repo_src = str(Path(__file__).resolve().parent.parent / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = repo_src

    code = (
        "from pathlib import Path; "
        "from ueab.publication import advisory_file_lock; "
        "from ueab.exceptions import SecurityError; "
        f"p = Path({str(art)!r}); "
        "import sys\n"
        "try:\n"
        "    with advisory_file_lock(p, timeout_seconds=0.15):\n"
        "        sys.exit(0)\n"
        "except SecurityError as e:\n"
        "    sys.exit(42 if e.code == 'lock_timeout' else 1)\n"
    )
    with advisory_file_lock(art, timeout_seconds=2.0):
        proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
        assert proc.returncode == 42


def test_sidecar_aware_mesh_conversion_and_stale_rejection(tmp_path: Path) -> None:
    src = tmp_path / "unit_tet.vtk"
    src.write_text(
        "# vtk DataFile Version 4.2\ntitle\nASCII\nDATASET UNSTRUCTURED_GRID\n"
        "POINTS 4 double\n0 0 0\n1 0 0\n0 1 0\n0 0 1\n"
        "CELLS 1 5\n4 0 1 2 3\nCELL_TYPES 1\n10\n",
        encoding="ascii",
    )
    dst = tmp_path / "out.msh"
    res = convert_mesh_file(
        src,
        dst,
        approved_decisions=frozenset({"approve_id_renumbering"}),
        with_sidecar=True,
    )
    assert res.sidecar_path is not None
    assert res.sidecar_path.exists()
    assert verify_sidecar(dst, res.sidecar_path).is_valid is True

    # Mutate dst -> sidecar-aware conversion from dst must fail closed!
    dst.write_text("TAMPERED", encoding="ascii")
    with pytest.raises(IntegrityError) as exc_info:
        convert_mesh_file(dst, tmp_path / "out2.vtk", with_sidecar=True)
    assert exc_info.value.code == "stale_sidecar"
