"""Compatibility-preserving string enums for public artifact contracts."""

from enum import StrEnum


class StringEnum(StrEnum):
    """Retain the original ``str, Enum`` display and JSON value semantics."""

    def __str__(self) -> str:
        return f"{type(self).__name__}.{self.name}"

    def __format__(self, format_spec: str) -> str:
        return format(str(self), format_spec)
