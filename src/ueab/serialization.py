"""Canonical JSON serialization and deterministic SHA-256 fingerprinting."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, is_dataclass
from enum import Enum
from typing import Any

from ueab.exceptions import SerializationError


def _normalize_value(value: Any) -> Any:
    """Convert supported Python values into deterministic JSON-serializable primitives."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise SerializationError(
                f"Cannot canonically serialize nonfinite float: {value}",
                code="nonfinite_number",
            )
        # Normalize -0.0 to 0.0 for canonical representation.
        return 0.0 if value == 0.0 else value
    if isinstance(value, Enum):
        return _normalize_value(value.value)
    if is_dataclass(value) and not isinstance(value, type):
        return _normalize_value(asdict(value))
    if isinstance(value, dict):
        normalized: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise SerializationError(
                    f"Canonical JSON keys must be strings, got {type(key).__name__}.",
                    code="non_string_key",
                )
            normalized[key] = _normalize_value(item)
        return normalized
    if isinstance(value, (list, tuple)):
        return [_normalize_value(item) for item in value]
    raise SerializationError(
        f"Unsupported type for canonical JSON serialization: {type(value).__name__}",
        code="unsupported_type",
    )


def canonical_json_str(value: Any) -> str:
    """Serialize ``value`` to a canonical, compact, key-sorted JSON string."""
    normalized = _normalize_value(value)
    try:
        return json.dumps(
            normalized,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise SerializationError(
            f"Canonical JSON serialization failed: {exc}",
            code="json_encode_error",
        ) from exc


def canonical_json_bytes(value: Any) -> bytes:
    """Serialize ``value`` to UTF-8 encoded canonical JSON bytes."""
    return canonical_json_str(value).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    """Return the lowercase hexadecimal SHA-256 digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def canonical_sha256(value: Any) -> str:
    """Return the deterministic SHA-256 hex digest of ``value``'s canonical JSON."""
    return sha256_hex(canonical_json_bytes(value))
