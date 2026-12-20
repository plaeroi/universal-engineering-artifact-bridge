"""Deterministic format adapter registry with duplicate detection."""

from __future__ import annotations

from pathlib import Path

from ueab.adapters import AdapterCapabilities, FormatAdapter
from ueab.exceptions import RegistryError, UnsupportedFormatError
from ueab.safety import DEFAULT_LIMITS, SafetyLimits, validate_safe_path

_DETECT_HEAD_BYTES = 4096


class AdapterRegistry:
    """Deterministic registry of UEAB format adapters."""

    def __init__(self, *, limits: SafetyLimits = DEFAULT_LIMITS) -> None:
        self._adapters: dict[str, FormatAdapter] = {}
        self._limits = limits

    def register(self, adapter: FormatAdapter) -> None:
        """Register an adapter, rejecting duplicates and invalid protocols."""
        if not isinstance(adapter, FormatAdapter):
            raise RegistryError(
                f"Object {type(adapter).__name__} does not implement FormatAdapter.",
                code="invalid_adapter",
            )
        caps = adapter.capabilities
        key = caps.format_id.strip().lower()
        if key in self._adapters:
            raise RegistryError(
                f"Adapter for format '{caps.format_id}' is already registered.",
                code="duplicate_adapter",
                details={"format_id": caps.format_id},
            )
        self._adapters[key] = adapter

    def get(self, format_id: str) -> FormatAdapter:
        """Return the registered adapter for ``format_id`` or raise UnsupportedFormatError."""
        key = format_id.strip().lower()
        if key not in self._adapters:
            available = ", ".join(self.format_ids()) or "(none)"
            raise UnsupportedFormatError(
                f"Unsupported format '{format_id}'. Available formats: {available}.",
                code="unsupported_format",
                details={"format_id": format_id, "available": list(self.format_ids())},
            )
        return self._adapters[key]

    def format_ids(self) -> tuple[str, ...]:
        """Return registered format identifiers in deterministic registration order."""
        return tuple(adapter.capabilities.format_id for adapter in self._adapters.values())

    def list_capabilities(self) -> tuple[AdapterCapabilities, ...]:
        """Return capability declarations for all registered adapters."""
        return tuple(adapter.capabilities for adapter in self._adapters.values())

    def detect(self, path: str | Path, *, root: str | Path | None = None) -> FormatAdapter:
        """Detect which registered adapter handles ``path``."""
        safe_path = validate_safe_path(path, root=root, must_exist=True)
        with safe_path.open("rb") as handle:
            head_bytes = handle.read(_DETECT_HEAD_BYTES)

        matches: list[FormatAdapter] = []
        for adapter in self._adapters.values():
            if adapter.detect(safe_path, head_bytes=head_bytes):
                matches.append(adapter)

        if not matches:
            available = ", ".join(self.format_ids()) or "(none)"
            raise UnsupportedFormatError(
                f"No registered adapter supports '{safe_path.name}'. "
                f"Available formats: {available}.",
                code="unsupported_format",
                details={"path": str(safe_path), "available": list(self.format_ids())},
            )
        if len(matches) > 1:
            matched_ids = [m.capabilities.format_id for m in matches]
            raise RegistryError(
                f"Multiple adapters matched '{safe_path.name}': {matched_ids}.",
                code="ambiguous_format",
                details={"matched_formats": matched_ids},
            )
        return matches[0]
