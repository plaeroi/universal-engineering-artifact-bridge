"""Durable generation-based publication, recovery state machine, and advisory file locks."""

from __future__ import annotations

import ctypes
import os
import shutil
import socket
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from ueab._enums import StringEnum
from ueab.exceptions import IntegrityError, SecurityError, ValidationError
from ueab.safety import (
    DEFAULT_LIMITS,
    SafetyLimits,
    atomic_write_bytes,
    parse_strict_json,
    read_bounded_bytes,
    validate_safe_path,
)
from ueab.serialization import canonical_json_bytes, sha256_hex


class PublicationState(StringEnum):
    """Explicit lifecycle states for generation-based artifact publication."""

    PREPARING = "PREPARING"
    STAGED = "STAGED"
    VERIFIED = "VERIFIED"
    PUBLISHING = "PUBLISHING"
    COMMITTED = "COMMITTED"
    RECOVERY_REQUIRED = "RECOVERY_REQUIRED"
    FAILED = "FAILED"


@dataclass(frozen=True, slots=True)
class RecoveryReport:
    """Outcome of recovering or inspecting a generation-based publication."""

    state: PublicationState
    restored_generation: str | None
    previous_generation: str | None
    recovered_from_fallback: bool
    message: str


def generation_store_dir(artifact_path: Path) -> Path:
    """Return the immutable generation store directory for ``artifact_path``."""
    return artifact_path.parent / ".ueab_gens" / artifact_path.name


def lock_file_path(artifact_path: Path) -> Path:
    """Return the advisory cross-process lock file path for ``artifact_path``."""
    return Path(f"{artifact_path}.ueab.lock")


def _is_process_alive(pid: int) -> bool:
    """Check whether a local PID is currently alive (best-effort OS check)."""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        process_query_limited_info = 0x1000
        still_active = 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(process_query_limited_info, False, pid)
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return exit_code.value == still_active
            return False
        finally:
            kernel32.CloseHandle(handle)
    else:
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True


def clear_stale_lock(
    artifact_path: str | Path,
    *,
    force: bool = False,
    limits: SafetyLimits = DEFAULT_LIMITS,
) -> bool:
    """Clear a stale advisory lock if its owning local process is dead (or ``force=True``).

    Returns True if a lock file was removed, False if no lock existed.
    Raises SecurityError if the lock belongs to a live process or remote host
    without ``force=True``.
    """
    safe_art = validate_safe_path(artifact_path, must_exist=False)
    lpath = lock_file_path(safe_art)
    if not lpath.exists():
        return False
    if force:
        lpath.unlink(missing_ok=True)
        return True

    try:
        raw = read_bounded_bytes(lpath, limits=limits)
        info = parse_strict_json(raw, limits=limits)
    except (SecurityError, ValidationError, OSError) as exc:
        raise SecurityError(
            (
                f"Cannot safely inspect lock file {lpath.name}; "
                f"use force=True for administrative recovery."
            ),
            code="unreadable_lock_file",
        ) from exc

    if not isinstance(info, dict):
        raise SecurityError(
            f"Malformed lock file {lpath.name}; use force=True for administrative recovery.",
            code="malformed_lock_file",
        )

    owner_host = info.get("hostname")
    owner_pid = info.get("pid")
    if owner_host != socket.gethostname() or not isinstance(owner_pid, int):
        raise SecurityError(
            "Lock file belongs to another host or lacks a valid PID; use force=True if safe.",
            code="ambiguous_lock_owner",
        )
    if _is_process_alive(owner_pid):
        raise SecurityError(
            f"Lock file is held by active local PID {owner_pid}.",
            code="active_lock_held",
        )

    lpath.unlink(missing_ok=True)
    return True


@contextmanager
def advisory_file_lock(
    artifact_path: Path,
    *,
    timeout_seconds: float = 5.0,
    poll_interval: float = 0.02,
    steal_stale_locks: bool = True,
) -> Iterator[None]:
    """Acquire a conservative cross-process advisory lock using O_CREAT | O_EXCL.

    Limitation: Advisory lock only; cooperating UEAB processes respect it, while
    uncooperating external processes are not blocked by the OS kernel. PID reuse
    on the same host is a known OS-level limitation.
    """
    safe_art = validate_safe_path(artifact_path, must_exist=False)
    lpath = lock_file_path(safe_art)
    deadline = time.monotonic() + timeout_seconds
    fd: int | None = None
    attempted_stale_cleanup = False

    lock_token = f"{os.getpid()}-{time.monotonic_ns()}"
    lock_payload = canonical_json_bytes(
        {
            "pid": os.getpid(),
            "hostname": socket.gethostname(),
            "lock_token": lock_token,
            "created_at_utc": datetime.now(UTC).isoformat(),
        }
    )

    while True:
        try:
            fd = os.open(str(lpath), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, lock_payload)
            os.close(fd)
            fd = None
            break
        except FileExistsError as exc:
            if steal_stale_locks and not attempted_stale_cleanup:
                attempted_stale_cleanup = True
                try:
                    if clear_stale_lock(safe_art, force=False):
                        continue
                except SecurityError:
                    pass
            if time.monotonic() >= deadline:
                raise SecurityError(
                    f"Timed out waiting for advisory lock on {safe_art.name}.",
                    code="lock_timeout",
                    details={"lock_path": str(lpath)},
                ) from exc
            time.sleep(poll_interval)
        except OSError:
            if fd is not None:
                os.close(fd)
            raise

    try:
        yield
    finally:
        # Verify lock ownership token before releasing to prevent deleting another owner's lock.
        try:
            if lpath.is_file():
                current = parse_strict_json(read_bounded_bytes(lpath))
                if isinstance(current, dict) and current.get("lock_token") == lock_token:
                    lpath.unlink(missing_ok=True)
        except (SecurityError, ValidationError, OSError):
            pass


def _write_file_fsync(path: Path, content: bytes) -> None:
    fd, tmp_name = tempfile.mkstemp(prefix=".ueab_gen_", suffix=".part", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _verify_generation_dir(
    gen_dir: Path,
    *,
    expected_art_sha: str | None = None,
    expected_sc_sha: str | None = None,
    limits: SafetyLimits = DEFAULT_LIMITS,
) -> tuple[bool, bytes | None, bytes | None]:
    art_file = gen_dir / "artifact"
    sc_file = gen_dir / "sidecar.json"
    if not art_file.is_file() or not sc_file.is_file():
        return False, None, None
    art_bytes = read_bounded_bytes(art_file, limits=limits)
    sc_bytes = read_bounded_bytes(sc_file, limits=limits)
    art_sha = sha256_hex(art_bytes)
    sc_sha = sha256_hex(sc_bytes)
    if expected_art_sha is not None and art_sha != expected_art_sha:
        return False, None, None
    if expected_sc_sha is not None and sc_sha != expected_sc_sha:
        return False, None, None
    sc_parsed = parse_strict_json(sc_bytes, limits=limits)
    if not isinstance(sc_parsed, dict) or sc_parsed.get("artifact_sha256") != art_sha:
        return False, None, None
    return True, art_bytes, sc_bytes


def recover_publication(
    artifact_path: str | Path,
    sidecar_path: str | Path,
    *,
    limits: SafetyLimits = DEFAULT_LIMITS,
) -> RecoveryReport:
    """Recover a valid artifact/sidecar pair from the immutable generation store."""
    safe_art = validate_safe_path(artifact_path, must_exist=False)
    safe_sc = validate_safe_path(sidecar_path, must_exist=False)
    pub_path = Path(f"{safe_art}.ueab.pub.json")
    store_dir = generation_store_dir(safe_art)

    with advisory_file_lock(safe_art):
        if not pub_path.is_file():
            return RecoveryReport(
                state=PublicationState.FAILED,
                restored_generation=None,
                previous_generation=None,
                recovered_from_fallback=False,
                message="No publication pointer exists for recovery.",
            )

        pub_data = parse_strict_json(read_bounded_bytes(pub_path, limits=limits), limits=limits)
        if not isinstance(pub_data, dict):
            raise ValidationError(
                "Corrupted publication pointer.", code="invalid_publication_pointer"
            )

        cur_gen = pub_data.get("generation_id")
        prev_gen = pub_data.get("previous_generation")

        if isinstance(cur_gen, str):
            cur_dir = store_dir / f"gen-{cur_gen}"
            ok, art_bytes, sc_bytes = _verify_generation_dir(
                cur_dir,
                expected_art_sha=pub_data.get("artifact_sha256"),
                expected_sc_sha=pub_data.get("sidecar_sha256"),
                limits=limits,
            )
            if ok and art_bytes is not None and sc_bytes is not None:
                atomic_write_bytes(safe_art, art_bytes)
                atomic_write_bytes(safe_sc, sc_bytes)
                return RecoveryReport(
                    state=PublicationState.COMMITTED,
                    restored_generation=cur_gen,
                    previous_generation=prev_gen if isinstance(prev_gen, str) else None,
                    recovered_from_fallback=False,
                    message=f"Restored current generation {cur_gen}.",
                )

        if isinstance(prev_gen, str):
            prev_dir = store_dir / f"gen-{prev_gen}"
            ok, art_bytes, sc_bytes = _verify_generation_dir(prev_dir, limits=limits)
            if ok and art_bytes is not None and sc_bytes is not None:
                art_sha = sha256_hex(art_bytes)
                sc_sha = sha256_hex(sc_bytes)
                atomic_write_bytes(safe_art, art_bytes)
                atomic_write_bytes(safe_sc, sc_bytes)
                atomic_write_bytes(
                    pub_path,
                    canonical_json_bytes(
                        {
                            "schema_version": "1.0",
                            "generation_id": prev_gen,
                            "previous_generation": None,
                            "artifact_sha256": art_sha,
                            "sidecar_sha256": sc_sha,
                        }
                    ),
                )
                return RecoveryReport(
                    state=PublicationState.COMMITTED,
                    restored_generation=prev_gen,
                    previous_generation=None,
                    recovered_from_fallback=True,
                    message=f"Recovered previous valid generation {prev_gen}.",
                )

        raise IntegrityError(
            "Neither current nor previous generation could be verified for recovery.",
            code="recovery_failed",
        )


def cleanup_orphaned_generations(
    artifact_path: str | Path,
    *,
    limits: SafetyLimits = DEFAULT_LIMITS,
) -> tuple[str, ...]:
    """Remove unreferenced/incomplete generations without deleting referenced ones."""
    safe_art = validate_safe_path(artifact_path, must_exist=False)
    pub_path = Path(f"{safe_art}.ueab.pub.json")
    store_dir = generation_store_dir(safe_art)
    if not store_dir.is_dir():
        return ()

    protected: set[str] = set()
    if pub_path.is_file():
        pub_data = parse_strict_json(read_bounded_bytes(pub_path, limits=limits), limits=limits)
        if isinstance(pub_data, dict):
            for key in ("generation_id", "previous_generation"):
                val = pub_data.get(key)
                if isinstance(val, str):
                    protected.add(f"gen-{val}")

    removed: list[str] = []
    with advisory_file_lock(safe_art):
        for child in sorted(store_dir.iterdir()):
            if child.is_dir() and child.name not in protected:
                shutil.rmtree(child, ignore_errors=True)
                removed.append(child.name)
    return tuple(removed)
