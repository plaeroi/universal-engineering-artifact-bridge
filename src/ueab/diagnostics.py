"""Structured machine-readable diagnostics for UEAB operations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ueab._enums import StringEnum
from ueab.exceptions import (
    IntegrityError,
    RegistryError,
    SecurityError,
    SerializationError,
    UEABError,
    UnsupportedConversionError,
    UnsupportedFormatError,
    ValidationError,
)


class ErrorCategory(StringEnum):
    """Stable error categories for automation and CLI consumers."""

    VALIDATION = "validation"
    INTEGRITY = "integrity"
    SECURITY = "security"
    CONVERSION = "conversion"
    FORMAT = "format"
    REGISTRY = "registry"
    SERIALIZATION = "serialization"
    IO = "io"
    INTERNAL = "internal"


class Recoverability(StringEnum):
    """Classification of whether an error is retryable or requires user action."""

    RETRYABLE = "retryable"
    USER_ACTION_REQUIRED = "user_action_required"
    FATAL = "fatal"


@dataclass(frozen=True, slots=True)
class StructuredDiagnostic:
    """Machine-readable diagnostic record without raw stack traces or secrets."""

    code: str
    category: ErrorCategory
    operation: str
    affected_artifact: str | None
    message: str
    recoverability: Recoverability
    context: dict[str, Any] = field(default_factory=dict)


def diagnostic_from_exception(
    exc: Exception,
    *,
    operation: str,
    affected_artifact: str | None = None,
) -> StructuredDiagnostic:
    """Convert an exception into a safe, structured diagnostic."""
    if isinstance(exc, ValidationError):
        return StructuredDiagnostic(
            code=exc.code,
            category=ErrorCategory.VALIDATION,
            operation=operation,
            affected_artifact=affected_artifact,
            message=exc.message,
            recoverability=Recoverability.USER_ACTION_REQUIRED,
            context=dict(exc.details),
        )
    if isinstance(exc, IntegrityError):
        return StructuredDiagnostic(
            code=exc.code,
            category=ErrorCategory.INTEGRITY,
            operation=operation,
            affected_artifact=affected_artifact,
            message=exc.message,
            recoverability=Recoverability.FATAL,
            context=dict(exc.details),
        )
    if isinstance(exc, SecurityError):
        return StructuredDiagnostic(
            code=exc.code,
            category=ErrorCategory.SECURITY,
            operation=operation,
            affected_artifact=affected_artifact,
            message=exc.message,
            recoverability=Recoverability.FATAL,
            context=dict(exc.details),
        )
    if isinstance(exc, UnsupportedConversionError):
        rec = (
            Recoverability.USER_ACTION_REQUIRED
            if exc.code == "approval_required"
            else Recoverability.FATAL
        )
        return StructuredDiagnostic(
            code=exc.code,
            category=ErrorCategory.CONVERSION,
            operation=operation,
            affected_artifact=affected_artifact,
            message=exc.message,
            recoverability=rec,
            context=dict(exc.details),
        )
    if isinstance(exc, UnsupportedFormatError):
        return StructuredDiagnostic(
            code=exc.code,
            category=ErrorCategory.FORMAT,
            operation=operation,
            affected_artifact=affected_artifact,
            message=exc.message,
            recoverability=Recoverability.USER_ACTION_REQUIRED,
            context=dict(exc.details),
        )
    if isinstance(exc, RegistryError):
        return StructuredDiagnostic(
            code=exc.code,
            category=ErrorCategory.REGISTRY,
            operation=operation,
            affected_artifact=affected_artifact,
            message=exc.message,
            recoverability=Recoverability.FATAL,
            context=dict(exc.details),
        )
    if isinstance(exc, SerializationError):
        return StructuredDiagnostic(
            code=exc.code,
            category=ErrorCategory.SERIALIZATION,
            operation=operation,
            affected_artifact=affected_artifact,
            message=exc.message,
            recoverability=Recoverability.FATAL,
            context=dict(exc.details),
        )
    if isinstance(exc, UEABError):
        return StructuredDiagnostic(
            code=exc.code,
            category=ErrorCategory.INTERNAL,
            operation=operation,
            affected_artifact=affected_artifact,
            message=exc.message,
            recoverability=Recoverability.FATAL,
            context=dict(exc.details),
        )
    if isinstance(exc, OSError):
        return StructuredDiagnostic(
            code="io_error",
            category=ErrorCategory.IO,
            operation=operation,
            affected_artifact=affected_artifact,
            message=str(exc),
            recoverability=Recoverability.RETRYABLE,
            context={},
        )
    return StructuredDiagnostic(
        code="unexpected_error",
        category=ErrorCategory.INTERNAL,
        operation=operation,
        affected_artifact=affected_artifact,
        message=f"{type(exc).__name__}: {exc}",
        recoverability=Recoverability.FATAL,
        context={},
    )
