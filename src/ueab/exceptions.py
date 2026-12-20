"""Structured exception hierarchy for Universal Engineering Artifact Bridge."""

from __future__ import annotations

from typing import Any


class UEABError(Exception):
    """Base exception for all UEAB errors."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "ueab_error",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.details: dict[str, Any] = dict(details) if details is not None else {}

    def __str__(self) -> str:
        if self.details:
            return f"[{self.code}] {self.message} ({self.details})"
        return f"[{self.code}] {self.message}"


class ValidationError(UEABError):
    """Raised when artifact metadata, schema, or descriptors are invalid."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "validation_error",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, details=details)


class IntegrityError(UEABError):
    """Raised when content checksum or integrity verification fails."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "integrity_error",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, details=details)


class SecurityError(UEABError):
    """Raised when a safety, path, or resource-bound check fails."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "security_error",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, details=details)


class RegistryError(UEABError):
    """Raised when adapter registration or lookup violates registry invariants."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "registry_error",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, details=details)


class UnsupportedFormatError(UEABError):
    """Raised when no registered adapter supports a requested format or file."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "unsupported_format",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, details=details)


class UnsupportedConversionError(UEABError):
    """Raised when a requested conversion cannot be safely planned."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "unsupported_conversion",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, details=details)


class SerializationError(UEABError):
    """Raised when canonical serialization fails."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "serialization_error",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, details=details)
