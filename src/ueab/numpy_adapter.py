"""Safe NumPy (.npy) adapter with optional NumPy dependency and allow_pickle=False."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

from ueab.adapters import AdapterCapabilities
from ueab.contracts import (
    SUPPORTED_DTYPES,
    ArtifactKind,
    ArtifactMetadata,
    ArtifactRecord,
    Checksum,
    MultidimensionalArray,
    ValidationReport,
    ValidationStatus,
    ValidationWarning,
)
from ueab.exceptions import SecurityError, UEABError, UnsupportedFormatError, ValidationError
from ueab.safety import DEFAULT_LIMITS, SafetyLimits, atomic_write_bytes, read_bounded_bytes
from ueab.serialization import sha256_hex

try:
    import numpy as _np
except ImportError:  # pragma: no cover - tested via optional dependency path
    _np = None  # type: ignore[assignment]

_NPY_MAGIC = b"\x93NUMPY"
_DEFAULT_MAX_ELEMENTS = 10_000_000


def _require_numpy() -> Any:
    if _np is None:
        raise UnsupportedFormatError(
            "NumPy is not installed. Install optional support with: "
            "pip install 'universal-engineering-artifact-bridge[numpy]'",
            code="optional_dependency_missing",
        )
    return _np


def _map_numpy_dtype(dtype: Any) -> str:
    if dtype.hasobject or dtype.kind in ("O", "V") or dtype.names is not None:
        raise SecurityError(
            (
                f"Unsupported or unsafe NumPy dtype: {dtype!r}. "
                f"Object and structured dtypes are forbidden."
            ),
            code="unsafe_numpy_dtype",
        )
    # Normalize endianness prefix for UEAB canonical dtype name.
    base_name = dtype.newbyteorder("=").name
    if base_name not in SUPPORTED_DTYPES:
        raise ValidationError(
            f"Unsupported NumPy dtype '{base_name}'.",
            code="unsupported_dtype",
        )
    return str(base_name)


class NumPyAdapter:
    """Adapter for single-array ``.npy`` files (no ``.npz``, no pickle)."""

    def __init__(
        self,
        *,
        limits: SafetyLimits = DEFAULT_LIMITS,
        max_elements: int = _DEFAULT_MAX_ELEMENTS,
    ) -> None:
        self._limits = limits
        self._max_elements = max_elements
        self._capabilities = AdapterCapabilities(
            format_id="numpy-npy",
            format_version="1.0",
            extensions=(".npy",),
            supported_kinds=frozenset({ArtifactKind.MULTIDIMENSIONAL_ARRAY}),
            can_inspect=True,
            can_validate=True,
            can_read=True,
            can_write=True,
            supports_streaming=False,
        )

    @property
    def capabilities(self) -> AdapterCapabilities:
        return self._capabilities

    def detect(self, path: Path, head_bytes: bytes | None = None) -> bool:
        return path.suffix.lower() == ".npy"

    def inspect(self, path: Path) -> ArtifactRecord:
        record = self.read(path)
        return ArtifactRecord(metadata=record.metadata, descriptor=record.descriptor)

    def validate(self, path: Path) -> ValidationReport:
        try:
            record = self.read(path)
        except UEABError as exc:
            return ValidationReport(
                status=ValidationStatus.INVALID,
                is_valid=False,
                content_verified=False,
                errors=(str(exc),),
            )
        return ValidationReport(
            status=ValidationStatus.VERIFIED,
            is_valid=True,
            content_verified=True,
            warnings=record.metadata.warnings,
        )

    def read(self, path: Path) -> ArtifactRecord:
        np = _require_numpy()
        raw_bytes = read_bounded_bytes(path, limits=self._limits)
        if not raw_bytes.startswith(_NPY_MAGIC):
            raise ValidationError(
                "Invalid .npy header magic bytes.",
                code="invalid_npy_header",
            )
        digest = sha256_hex(raw_bytes)

        try:
            arr = np.load(io.BytesIO(raw_bytes), allow_pickle=False)
        except ValueError as exc:
            raise SecurityError(
                f"Rejected unsafe .npy payload: {exc}",
                code="unsafe_npy_payload",
            ) from exc
        except Exception as exc:
            raise ValidationError(
                f"Failed to parse .npy payload: {exc}",
                code="malformed_npy",
            ) from exc

        if arr.ndim == 0:
            raise ValidationError(
                "0-dimensional NumPy arrays are not supported as MultidimensionalArray.",
                code="invalid_shape",
            )
        if arr.ndim > self._limits.max_array_ndim:
            raise SecurityError(
                f"Array rank {arr.ndim} exceeds limit of {self._limits.max_array_ndim}.",
                code="array_rank_exceeded",
            )
        if arr.size > self._max_elements:
            raise SecurityError(
                f"Array element count {arr.size} exceeds limit of {self._max_elements}.",
                code="array_too_large",
            )
        if arr.nbytes > self._limits.max_file_bytes:
            raise SecurityError(
                f"Array memory size {arr.nbytes} exceeds limit of {self._limits.max_file_bytes}.",
                code="array_memory_exceeded",
            )

        canonical_dtype = _map_numpy_dtype(arr.dtype)
        shape = tuple(int(dim) for dim in arr.shape)
        warnings: list[ValidationWarning] = []
        if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
            warnings.append(
                ValidationWarning(
                    code="nonfinite_values",
                    message="NumPy array contains NaN or Inf values.",
                )
            )

        descriptor = MultidimensionalArray(shape=shape, dtype=canonical_dtype)
        metadata = ArtifactMetadata(
            artifact_kind=ArtifactKind.MULTIDIMENSIONAL_ARRAY,
            format_id="numpy-npy",
            format_version="1.0",
            shape=shape,
            dtype=canonical_dtype,
            checksum=Checksum(algorithm="sha256", digest=digest),
            warnings=tuple(warnings),
            extensions={"byte_order": str(arr.dtype.byteorder)},
        )
        return ArtifactRecord(metadata=metadata, descriptor=descriptor, data=arr)

    def write(self, record: ArtifactRecord, path: Path) -> None:
        np = _require_numpy()
        if not isinstance(record.descriptor, MultidimensionalArray):
            raise ValidationError(
                "NumPyAdapter.write requires a MultidimensionalArray descriptor.",
                code="invalid_descriptor_for_npy",
            )
        if record.data is None:
            raise ValidationError(
                "NumPyAdapter.write requires array data.",
                code="missing_array_data",
            )

        arr = np.asarray(record.data, dtype=record.descriptor.dtype)
        if tuple(int(d) for d in arr.shape) != record.descriptor.shape:
            raise ValidationError(
                f"Array data shape {arr.shape} does not match descriptor shape "
                f"{record.descriptor.shape}.",
                code="shape_mismatch",
            )
        if arr.size > self._max_elements:
            raise SecurityError(
                f"Array element count {arr.size} exceeds limit of {self._max_elements}.",
                code="array_too_large",
            )

        buf = io.BytesIO()
        np.save(buf, arr, allow_pickle=False)
        atomic_write_bytes(path, buf.getvalue())
