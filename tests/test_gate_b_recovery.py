"""Gate B tests: stale lock recovery and subprocess process-kill crash recovery."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from ueab.exceptions import SecurityError
from ueab.publication import (
    PublicationState,
    advisory_file_lock,
    cleanup_orphaned_generations,
    clear_stale_lock,
    generation_store_dir,
    lock_file_path,
    recover_publication,
)
from ueab.sidecar import publish_coupled_artifact_and_sidecar, verify_sidecar


def test_stale_lock_from_crashed_subprocess_is_recovered_safely(tmp_path: Path) -> None:
    art = tmp_path / "crash_lock.vtk"
    art.write_bytes(b"DATA")
    repo_src = str(Path(__file__).resolve().parent.parent / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = repo_src

    # Child process acquires lock and terminates abruptly via os._exit(1) without cleanup.
    crash_script = (
        "import os; from pathlib import Path; "
        "from ueab.publication import advisory_file_lock; "
        f"p = Path({str(art)!r}); "
        "cm = advisory_file_lock(p); cm.__enter__(); os._exit(1)"
    )
    proc = subprocess.run([sys.executable, "-c", crash_script], env=env, capture_output=True)
    assert proc.returncode == 1
    assert lock_file_path(art).exists()

    # Parent detects dead PID and acquires lock safely.
    with advisory_file_lock(art, timeout_seconds=1.0):
        assert lock_file_path(art).exists()
    assert not lock_file_path(art).exists()


def test_active_lock_cannot_be_cleared_without_force(tmp_path: Path) -> None:
    art = tmp_path / "active_lock.vtk"
    art.write_bytes(b"DATA")
    with advisory_file_lock(art, timeout_seconds=1.0):
        with pytest.raises(SecurityError) as exc_info:
            clear_stale_lock(art, force=False)
        assert exc_info.value.code == "active_lock_held"


def test_process_kill_during_generation_staging_preserves_valid_generation(tmp_path: Path) -> None:
    art = tmp_path / "mesh.vtk"
    sc = tmp_path / "mesh.vtk.ueab.json"
    sc1 = publish_coupled_artifact_and_sidecar(
        art, sc, b"GEN1_VALID", artifact_format="vtk-legacy-ascii"
    )

    # Simulate a crashed writer leaving a partial gen-crashed directory.
    crashed_dir = generation_store_dir(art) / "gen-crashed999"
    crashed_dir.mkdir(parents=True, exist_ok=True)
    (crashed_dir / "artifact").write_bytes(b"PARTIAL_GARBAGE")

    rec = recover_publication(art, sc)
    assert rec.state == PublicationState.COMMITTED
    assert rec.restored_generation == sc1.generation_id
    assert art.read_bytes() == b"GEN1_VALID"
    assert verify_sidecar(art, sc).is_valid is True

    removed = cleanup_orphaned_generations(art)
    assert removed == ("gen-crashed999",)
