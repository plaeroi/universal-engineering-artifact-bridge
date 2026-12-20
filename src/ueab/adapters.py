"""Format adapter protocol and capability declarations for UEAB."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

from ueab.contracts import ArtifactKind, ArtifactRecord, ValidationReport
from ueab.exceptions import ValidationError


@dataclass(frozen=True, slots=True)
class AdapterCapabilities:
    """Explicit capability declaration for a format adapter."""

    format_id: str
    format_version: str
    extensions: tuple[str, ...]
    supported_kinds: frozenset[ArtifactKind]
    can_inspect: bool = True
    can_validate: bool = True
    can_read: bool = False
    can_write: bool = False
    supports_streaming: bool = False

    def __post_init__(self) -> None:
        if not self.format_id or not self.format_id.strip():
            raise ValidationError(
                "AdapterCapabilities.format_id must be non-empty.",
                code="invalid_adapter_capabilities",
            )
        if not self.format_version or not self.format_version.strip():
            raise ValidationError(
                "AdapterCapabilities.format_version must be non-empty.",
                code="invalid_adapter_capabilities",
            )
        if not self.supported_kinds:
            raise ValidationError(
                "AdapterCapabilities.supported_kinds must not be empty.",
                code="invalid_adapter_capabilities",
            )


@runtime_checkable
class FormatAdapter(Protocol):
    """Protocol implemented by all UEAB format adapters."""

    @property
    def capabilities(self) -> AdapterCapabilities:
        """Return the adapter's static capability declaration."""
        ...

    def detect(self, path: Path, head_bytes: bytes | None = None) -> bool:
        """Return True if this adapter recognizes the given file."""
        ...

    def inspect(self, path: Path) -> ArtifactRecord:
        """Inspect artifact metadata and descriptor without mutating data."""
        ...

    def validate(self, path: Path) -> ValidationReport:
        """Validate artifact structure and, where supported, content integrity."""
        ...

    def read(self, path: Path) -> ArtifactRecord:
        """Read an artifact record from disk."""
        ...

    def write(self, record: ArtifactRecord, path: Path) -> None:
        """Write an artifact record to disk."""
        ...
