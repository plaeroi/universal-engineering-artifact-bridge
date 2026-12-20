"""Bounded filesystem access and strict JSON parsing safeguards."""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ueab.exceptions import SecurityError, ValidationError


@dataclass(frozen=True, slots=True)
class SafetyLimits:
    """Resource bounds enforced when reading and parsing untrusted artifacts."""

    max_file_bytes: int = 10 * 1024 * 1024
    max_metadata_bytes: int = 1 * 1024 * 1024
    max_json_depth: int = 32
    max_string_length: int = 65_536
    max_collection_length: int = 10_000
    max_array_ndim: int = 16
    max_shape_dim: int = 1_000_000_000

    def __post_init__(self) -> None:
        for field_name in (
            "max_file_bytes",
            "max_metadata_bytes",
            "max_json_depth",
            "max_string_length",
            "max_collection_length",
            "max_array_ndim",
            "max_shape_dim",
        ):
            value = getattr(self, field_name)
            if value <= 0:
                raise ValidationError(
                    f"Safety limit '{field_name}' must be positive, got {value}.",
                    code="invalid_safety_limit",
                )


DEFAULT_LIMITS = SafetyLimits()


def validate_safe_path(
    path: str | Path,
    *,
    root: str | Path | None = None,
    must_exist: bool = True,
    allow_symlinks: bool = False,
) -> Path:
    """Validate a filesystem path against traversal, symlink, and type hazards."""
    raw_str = str(path)
    if not raw_str or not raw_str.strip():
        raise SecurityError("Path must not be empty.", code="empty_path")
    if "\x00" in raw_str:
        raise SecurityError("Path must not contain null bytes.", code="null_byte_path")

    candidate = Path(path)
    if ".." in candidate.parts and root is None:
        raise SecurityError(
            "Parent directory traversal ('..') is not allowed without an explicit root.",
            code="path_traversal",
            details={"path": raw_str},
        )

    if not allow_symlinks:
        _reject_symlinks(candidate, root=Path(root) if root is not None else None)

    resolved = candidate.resolve(strict=False)

    if root is not None:
        resolved_root = Path(root).resolve(strict=False)
        if not resolved.is_relative_to(resolved_root):
            raise SecurityError(
                "Path escapes the allowed root directory.",
                code="path_escape",
                details={"path": raw_str, "root": str(resolved_root)},
            )

    if must_exist:
        if not resolved.exists():
            raise SecurityError(
                f"Artifact path does not exist: {resolved}",
                code="path_not_found",
                details={"path": str(resolved)},
            )
        if not resolved.is_file():
            raise SecurityError(
                f"Artifact path is not a regular file: {resolved}",
                code="not_a_regular_file",
                details={"path": str(resolved)},
            )
    elif resolved.exists() and not resolved.is_file():
        raise SecurityError(
            f"Destination path exists and is not a regular file: {resolved}",
            code="not_a_regular_file",
            details={"path": str(resolved)},
        )

    return resolved


def _reject_symlinks(candidate: Path, *, root: Path | None) -> None:
    """Reject symlinks on the target or any intermediate component below root."""
    check_path = candidate if candidate.is_absolute() else (Path.cwd() / candidate)
    root_resolved = root.resolve(strict=False) if root is not None else None

    for current in [check_path, *check_path.parents]:
        if root_resolved is not None and current == root_resolved:
            break
        if current.is_symlink():
            raise SecurityError(
                f"Symlinks are not permitted: {current}",
                code="symlink_rejected",
                details={"path": str(current)},
            )


def read_bounded_bytes(
    path: str | Path,
    *,
    limits: SafetyLimits = DEFAULT_LIMITS,
    root: str | Path | None = None,
    allow_symlinks: bool = False,
) -> bytes:
    """Safely read a regular file up to ``limits.max_file_bytes``."""
    safe_path = validate_safe_path(
        path,
        root=root,
        must_exist=True,
        allow_symlinks=allow_symlinks,
    )
    file_size = safe_path.stat().st_size
    if file_size > limits.max_file_bytes:
        raise SecurityError(
            f"File size {file_size} bytes exceeds limit of {limits.max_file_bytes} bytes.",
            code="file_too_large",
            details={"size": file_size, "limit": limits.max_file_bytes},
        )

    with safe_path.open("rb") as handle:
        data = handle.read(limits.max_file_bytes + 1)

    if len(data) > limits.max_file_bytes:
        raise SecurityError(
            f"File grew beyond limit of {limits.max_file_bytes} bytes during read.",
            code="file_too_large",
            details={"limit": limits.max_file_bytes},
        )
    return data


def atomic_write_bytes(
    path: str | Path,
    content: bytes,
    *,
    root: str | Path | None = None,
    allow_symlinks: bool = False,
) -> Path:
    """Atomically write ``content`` to ``path`` using a sibling temp file and os.replace."""
    safe_path = validate_safe_path(
        path,
        root=root,
        must_exist=False,
        allow_symlinks=allow_symlinks,
    )
    if not safe_path.parent.exists():
        raise SecurityError(
            f"Destination parent directory does not exist: {safe_path.parent}",
            code="parent_not_found",
            details={"parent": str(safe_path.parent)},
        )

    fd, tmp_name = tempfile.mkstemp(
        prefix=".ueab_tmp_",
        suffix=".part",
        dir=str(safe_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, safe_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return safe_path


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """JSON object_pairs_hook that rejects duplicate object keys."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise SecurityError(
                f"Duplicate JSON key detected: {key!r}",
                code="duplicate_json_key",
                details={"key": key},
            )
        result[key] = value
    return result


def _reject_nonfinite_constant(token: str) -> Any:
    """JSON parse_constant hook that rejects NaN and Infinity literals."""
    raise ValidationError(
        f"Nonfinite JSON numeric constant is not permitted: {token}",
        code="nonfinite_number",
        details={"token": token},
    )


def parse_strict_json(
    raw: str | bytes,
    *,
    limits: SafetyLimits = DEFAULT_LIMITS,
) -> Any:
    """Parse JSON with bounded size, depth, collection length, and no duplicate keys."""
    if isinstance(raw, bytes):
        if len(raw) > limits.max_metadata_bytes:
            raise SecurityError(
                f"JSON payload size {len(raw)} bytes exceeds limit of {limits.max_metadata_bytes}.",
                code="metadata_too_large",
                details={"size": len(raw), "limit": limits.max_metadata_bytes},
            )
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValidationError(
                f"JSON payload is not valid UTF-8: {exc}",
                code="invalid_utf8",
            ) from exc
    else:
        encoded_len = len(raw.encode("utf-8"))
        if encoded_len > limits.max_metadata_bytes:
            raise SecurityError(
                f"JSON payload size {encoded_len} bytes exceeds limit of "
                f"{limits.max_metadata_bytes}.",
                code="metadata_too_large",
                details={"size": encoded_len, "limit": limits.max_metadata_bytes},
            )
        text = raw

    try:
        parsed = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonfinite_constant,
        )
    except (SecurityError, ValidationError):
        raise
    except RecursionError as exc:
        raise SecurityError(
            "JSON nesting depth exceeds Python recursion limit.",
            code="json_depth_exceeded",
        ) from exc
    except json.JSONDecodeError as exc:
        raise ValidationError(
            f"Malformed JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}",
            code="malformed_json",
            details={"line": exc.lineno, "column": exc.colno},
        ) from exc

    enforce_json_bounds(parsed, limits=limits)
    return parsed


def enforce_json_bounds(value: Any, *, limits: SafetyLimits = DEFAULT_LIMITS) -> None:
    """Iteratively validate depth, string lengths, collection sizes, and finite floats."""
    stack: list[tuple[Any, int]] = [(value, 1)]
    while stack:
        current, depth = stack.pop()
        if depth > limits.max_json_depth:
            raise SecurityError(
                f"JSON nesting depth {depth} exceeds limit of {limits.max_json_depth}.",
                code="json_depth_exceeded",
                details={"depth": depth, "limit": limits.max_json_depth},
            )

        if isinstance(current, dict):
            if len(current) > limits.max_collection_length:
                raise SecurityError(
                    f"JSON object length {len(current)} exceeds limit of "
                    f"{limits.max_collection_length}.",
                    code="collection_too_large",
                )
            for k, v in current.items():
                if not isinstance(k, str):
                    raise ValidationError(
                        f"JSON object keys must be strings, got {type(k).__name__}.",
                        code="invalid_json_key",
                    )
                if len(k) > limits.max_string_length:
                    raise SecurityError(
                        f"String length {len(k)} exceeds limit of {limits.max_string_length}.",
                        code="string_too_large",
                    )
                stack.append((v, depth + 1))
        elif isinstance(current, list):
            if len(current) > limits.max_collection_length:
                raise SecurityError(
                    f"JSON array length {len(current)} exceeds limit of "
                    f"{limits.max_collection_length}.",
                    code="collection_too_large",
                )
            for item in current:
                stack.append((item, depth + 1))
        elif isinstance(current, str):
            if len(current) > limits.max_string_length:
                raise SecurityError(
                    f"String length {len(current)} exceeds limit of {limits.max_string_length}.",
                    code="string_too_large",
                )
        elif isinstance(current, float) and not math.isfinite(current):
            raise ValidationError(
                f"Nonfinite float value is not permitted: {current}",
                code="nonfinite_number",
            )
