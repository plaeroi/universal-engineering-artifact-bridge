"""RFC 4180-compatible CSV adapter with explicit schema, unit, and missing-value policies."""

from __future__ import annotations

import csv
import hashlib
import io
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ueab.adapters import AdapterCapabilities
from ueab.contracts import (
    FLOAT_DTYPES,
    INT_DTYPES,
    ArtifactKind,
    ArtifactMetadata,
    ArtifactRecord,
    Checksum,
    ColumnDescriptor,
    TabularDataset,
    UnitSpec,
    ValidationReport,
    ValidationStatus,
)
from ueab.exceptions import SecurityError, UEABError, ValidationError
from ueab.safety import DEFAULT_LIMITS, SafetyLimits, atomic_write_bytes, validate_safe_path


@dataclass(frozen=True, slots=True)
class CSVOptions:
    """Explicit configuration for CSV parsing and serialization."""

    delimiter: str = ","
    encoding: str = "utf-8"
    missing_values: frozenset[str] = frozenset({"", "NA", "N/A", "null", "NULL"})
    missing_policy: str = "preserve_null"
    max_rows: int = 100_000
    max_columns: int = 1_000
    column_dtypes: dict[str, str] | None = None
    column_units: dict[str, UnitSpec] | None = None

    def __post_init__(self) -> None:
        if len(self.delimiter) != 1 or self.delimiter in ("\r", "\n", '"'):
            raise ValidationError(
                f"Invalid CSV delimiter: {self.delimiter!r}.",
                code="invalid_csv_delimiter",
            )
        if self.missing_policy not in ("preserve_null", "reject"):
            raise ValidationError(
                f"Invalid missing_policy: {self.missing_policy!r}.",
                code="invalid_missing_policy",
            )
        if self.max_rows <= 0 or self.max_columns <= 0:
            raise ValidationError(
                "CSV row and column limits must be positive.", code="invalid_limit"
            )


def _parse_cell(raw: str, dtype: str, col_name: str, row_idx: int) -> Any:
    if dtype == "bool":
        lowered = raw.lower()
        if lowered == "true":
            return True
        if lowered == "false":
            return False
        raise ValidationError(
            f"Column '{col_name}' row {row_idx}: expected bool, got {raw!r}.",
            code="csv_type_error",
        )
    if dtype in INT_DTYPES:
        try:
            return int(raw)
        except ValueError as exc:
            raise ValidationError(
                f"Column '{col_name}' row {row_idx}: expected {dtype}, got {raw!r}.",
                code="csv_type_error",
            ) from exc
    if dtype in FLOAT_DTYPES:
        try:
            val = float(raw)
        except ValueError as exc:
            raise ValidationError(
                f"Column '{col_name}' row {row_idx}: expected {dtype}, got {raw!r}.",
                code="csv_type_error",
            ) from exc
        if not math.isfinite(val):
            raise ValidationError(
                f"Column '{col_name}' row {row_idx}: nonfinite float {raw!r} is not permitted.",
                code="nonfinite_number",
            )
        return val
    if dtype == "string":
        return raw
    raise ValidationError(f"Unsupported CSV column dtype: {dtype!r}.", code="unsupported_dtype")


def _infer_column_dtype(raw_values: list[str]) -> str:
    """Determine the narrowest exact structural dtype from observed non-null strings."""
    if not raw_values:
        return "string"
    if all(v.lower() in ("true", "false") for v in raw_values):
        return "bool"

    all_int = True
    for v in raw_values:
        try:
            int(v)
        except ValueError:
            all_int = False
            break
    if all_int:
        return "int64"

    all_float = True
    for v in raw_values:
        try:
            f = float(v)
            if not math.isfinite(f):
                raise ValidationError(
                    f"Nonfinite float {v!r} is not permitted in CSV numeric data.",
                    code="nonfinite_number",
                )
        except ValueError:
            all_float = False
            break
    if all_float:
        return "float64"

    return "string"


class CSVAdapter:
    """RFC 4180-compatible CSV adapter for tabular engineering datasets."""

    def __init__(
        self,
        *,
        options: CSVOptions | None = None,
        limits: SafetyLimits = DEFAULT_LIMITS,
    ) -> None:
        self._options = options or CSVOptions()
        self._limits = limits
        self._capabilities = AdapterCapabilities(
            format_id="csv",
            format_version="1.0",
            extensions=(".csv",),
            supported_kinds=frozenset({ArtifactKind.TABULAR_DATASET}),
            can_inspect=True,
            can_validate=True,
            can_read=True,
            can_write=True,
            supports_streaming=True,
        )

    @property
    def capabilities(self) -> AdapterCapabilities:
        return self._capabilities

    def detect(self, path: Path, head_bytes: bytes | None = None) -> bool:
        return path.suffix.lower() == ".csv"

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
        opts = self._options
        safe_path = validate_safe_path(path, must_exist=True)
        file_size = safe_path.stat().st_size
        if file_size > self._limits.max_file_bytes:
            raise SecurityError(
                f"CSV file size {file_size} exceeds limit of {self._limits.max_file_bytes}.",
                code="file_too_large",
            )

        hasher = hashlib.sha256()
        with safe_path.open("rb") as raw_handle:
            while chunk := raw_handle.read(65_536):
                hasher.update(chunk)
        digest = hasher.hexdigest()

        raw_rows: list[list[str]] = []
        try:
            with safe_path.open("r", encoding=opts.encoding, newline="") as handle:
                reader = csv.reader(handle, delimiter=opts.delimiter, strict=True)
                try:
                    header = next(reader)
                except StopIteration as exc:
                    raise ValidationError("CSV file is empty.", code="empty_csv") from exc

                if not header:
                    raise ValidationError("CSV header row is empty.", code="empty_csv_header")
                if len(header) > opts.max_columns:
                    raise SecurityError(
                        f"CSV column count {len(header)} exceeds limit of {opts.max_columns}.",
                        code="csv_too_many_columns",
                    )

                seen_cols: set[str] = set()
                for col_name in header:
                    if not col_name.strip():
                        raise ValidationError(
                            "CSV header contains an empty column name.", code="empty_column_name"
                        )
                    if col_name in seen_cols:
                        raise ValidationError(
                            f"Duplicate CSV column name: {col_name!r}.",
                            code="duplicate_column",
                        )
                    seen_cols.add(col_name)

                for row_idx, row in enumerate(reader, start=1):
                    if row_idx > opts.max_rows:
                        raise SecurityError(
                            f"CSV row count exceeds limit of {opts.max_rows}.",
                            code="csv_too_many_rows",
                        )
                    if len(row) != len(header):
                        raise ValidationError(
                            f"CSV row {row_idx} has {len(row)} columns, expected {len(header)}.",
                            code="ragged_csv_row",
                        )
                    for cell in row:
                        if len(cell) > self._limits.max_string_length:
                            raise SecurityError(
                                "CSV cell exceeds maximum string length.",
                                code="string_too_large",
                            )
                    raw_rows.append(row)
        except UnicodeDecodeError as exc:
            raise ValidationError(
                f"CSV decoding failed with encoding {opts.encoding!r}: {exc}",
                code="csv_encoding_error",
            ) from exc
        except csv.Error as exc:
            raise ValidationError(f"Malformed CSV syntax: {exc}", code="malformed_csv") from exc

        col_count = len(header)
        col_raw_nonnull: list[list[str]] = [[] for _ in range(col_count)]
        col_has_null: list[bool] = [False] * col_count

        for row_idx, row in enumerate(raw_rows, start=1):
            for col_idx, cell in enumerate(row):
                if cell in opts.missing_values:
                    if opts.missing_policy == "reject":
                        raise ValidationError(
                            f"Missing value in column '{header[col_idx]}' row {row_idx}.",
                            code="missing_csv_value",
                        )
                    col_has_null[col_idx] = True
                else:
                    col_raw_nonnull[col_idx].append(cell)

        col_dtypes: list[str] = []
        for col_idx, col_name in enumerate(header):
            if opts.column_dtypes is not None and col_name in opts.column_dtypes:
                col_dtypes.append(opts.column_dtypes[col_name])
            else:
                col_dtypes.append(_infer_column_dtype(col_raw_nonnull[col_idx]))

        typed_rows: list[dict[str, Any]] = []
        for row_idx, row in enumerate(raw_rows, start=1):
            record_row: dict[str, Any] = {}
            for col_idx, cell in enumerate(row):
                col_name = header[col_idx]
                if cell in opts.missing_values:
                    record_row[col_name] = None
                else:
                    record_row[col_name] = _parse_cell(cell, col_dtypes[col_idx], col_name, row_idx)
            typed_rows.append(record_row)

        columns: list[ColumnDescriptor] = []
        for col_idx, col_name in enumerate(header):
            unit = opts.column_units.get(col_name) if opts.column_units else None
            columns.append(
                ColumnDescriptor(
                    name=col_name,
                    dtype=col_dtypes[col_idx],
                    unit=unit,
                    nullable=col_has_null[col_idx],
                )
            )

        row_count = len(typed_rows)
        descriptor = TabularDataset(columns=tuple(columns), row_count=row_count)
        metadata = ArtifactMetadata(
            artifact_kind=ArtifactKind.TABULAR_DATASET,
            format_id="csv",
            format_version="1.0",
            shape=(row_count, col_count),
            checksum=Checksum(algorithm="sha256", digest=digest),
            extensions={
                "delimiter": opts.delimiter,
                "encoding": opts.encoding,
            },
        )
        return ArtifactRecord(metadata=metadata, descriptor=descriptor, data=typed_rows)

    def write(self, record: ArtifactRecord, path: Path) -> None:
        if not isinstance(record.descriptor, TabularDataset):
            raise ValidationError(
                "CSVAdapter.write requires a TabularDataset descriptor.",
                code="invalid_descriptor_for_csv",
            )
        rows = record.data
        if rows is None or not isinstance(rows, (list, tuple)):
            raise ValidationError(
                "CSVAdapter.write requires tabular row data.",
                code="missing_tabular_data",
            )
        if len(rows) > self._options.max_rows:
            raise SecurityError("Row count exceeds CSV write limit.", code="csv_too_many_rows")

        col_names = [col.name for col in record.descriptor.columns]
        if len(col_names) > self._options.max_columns:
            raise SecurityError(
                "Column count exceeds CSV write limit.", code="csv_too_many_columns"
            )

        buf = io.StringIO()
        writer = csv.writer(
            buf,
            delimiter=self._options.delimiter,
            lineterminator="\n",
            quoting=csv.QUOTE_MINIMAL,
        )
        writer.writerow(col_names)
        for row in rows:
            if not isinstance(row, dict):
                raise ValidationError("Each CSV row must be a dict.", code="invalid_row_type")
            out_row: list[str] = []
            for col_name in col_names:
                val = row.get(col_name)
                if val is None:
                    out_row.append("")
                elif isinstance(val, bool):
                    out_row.append("true" if val else "false")
                elif isinstance(val, float):
                    if not math.isfinite(val):
                        raise ValidationError(
                            f"Cannot write nonfinite float {val!r} to CSV.",
                            code="nonfinite_number",
                        )
                    out_row.append(repr(0.0 if val == 0.0 else val))
                else:
                    out_row.append(str(val))
            writer.writerow(out_row)

        encoded = buf.getvalue().encode(self._options.encoding)
        atomic_write_bytes(path, encoded)
