"""Explicit, fail-closed conversion planning contracts for UEAB."""

from __future__ import annotations

from dataclasses import dataclass

from ueab.adapters import FormatAdapter
from ueab.contracts import (
    FLOAT_DTYPES,
    INT_DTYPES,
    ArtifactRecord,
    CoordinateReference,
    UnitSpec,
)
from ueab.exceptions import UnsupportedConversionError, ValidationError

_DTYPE_PRECISION_BITS: dict[str, int] = {
    "int8": 8,
    "uint8": 8,
    "int16": 16,
    "uint16": 16,
    "int32": 32,
    "uint32": 32,
    "int64": 64,
    "uint64": 64,
    "float16": 16,
    "float32": 32,
    "float64": 64,
}


@dataclass(frozen=True, slots=True)
class TransformationStep:
    """A single explicit transformation step in a conversion plan."""

    name: str
    description: str
    is_lossy: bool = False


@dataclass(frozen=True, slots=True)
class InformationLoss:
    """Explicit disclosure of potential or guaranteed information loss."""

    category: str
    severity: str
    description: str
    field: str | None = None

    def __post_init__(self) -> None:
        if self.severity not in ("warning", "critical"):
            raise ValidationError(
                f"InformationLoss.severity must be 'warning' or 'critical', got {self.severity!r}.",
                code="invalid_severity",
            )


@dataclass(frozen=True, slots=True)
class UserDecision:
    """Explicit decision required from a user before a conversion can execute."""

    decision_id: str
    prompt: str
    options: tuple[str, ...]
    default: str | None = None


@dataclass(frozen=True, slots=True)
class ConversionPlan:
    """Explicit contract describing a planned artifact conversion."""

    source_format: str
    destination_format: str
    supported_transformations: tuple[TransformationStep, ...]
    potential_information_loss: tuple[InformationLoss, ...]
    required_user_decisions: tuple[UserDecision, ...]
    can_proceed: bool
    blocking_reasons: tuple[str, ...] = ()


def plan_conversion(
    record: ArtifactRecord,
    source_adapter: FormatAdapter,
    destination_adapter: FormatAdapter,
    *,
    target_dtype: str | None = None,
    target_unit: UnitSpec | None = None,
    target_coordinate_reference: CoordinateReference | None = None,
    target_shape: tuple[int, ...] | None = None,
) -> ConversionPlan:
    """Build a fail-closed ConversionPlan without executing any conversion."""
    src_caps = source_adapter.capabilities
    dst_caps = destination_adapter.capabilities

    if not src_caps.can_read:
        raise UnsupportedConversionError(
            f"Source adapter '{src_caps.format_id}' does not support reading.",
            code="source_not_readable",
        )
    if not dst_caps.can_write:
        raise UnsupportedConversionError(
            f"Destination adapter '{dst_caps.format_id}' does not support writing.",
            code="destination_not_writable",
        )
    if record.metadata.artifact_kind not in dst_caps.supported_kinds:
        raise UnsupportedConversionError(
            f"Destination format '{dst_caps.format_id}' does not support artifact kind "
            f"'{record.metadata.artifact_kind.value}'.",
            code="unsupported_artifact_kind",
        )

    steps: list[TransformationStep] = [
        TransformationStep(
            name="format_repackaging",
            description=(
                f"Repackage {record.metadata.artifact_kind.value} from "
                f"'{src_caps.format_id}' to '{dst_caps.format_id}'."
            ),
            is_lossy=False,
        )
    ]
    losses: list[InformationLoss] = []
    decisions: list[UserDecision] = []
    blocking: list[str] = []

    if record.metadata.checksum is None:
        losses.append(
            InformationLoss(
                category="unverified_integrity",
                severity="warning",
                description=(
                    "Source artifact has no SHA-256 checksum; payload integrity is unverified."
                ),
                field="checksum",
            )
        )

    if target_shape is not None and target_shape != record.metadata.shape:
        raise UnsupportedConversionError(
            f"Implicit array reshaping from {record.metadata.shape} to {target_shape} is not "
            "supported without an explicit reshape operation.",
            code="unsupported_reshape",
        )

    if target_dtype is not None and target_dtype != record.metadata.dtype:
        _plan_dtype_change(
            source_dtype=record.metadata.dtype,
            target_dtype=target_dtype,
            steps=steps,
            losses=losses,
            decisions=decisions,
        )

    if target_unit is not None and target_unit != record.metadata.unit:
        if record.metadata.unit is None or not record.metadata.unit.verified:
            raise UnsupportedConversionError(
                "Cannot plan unit conversion when source unit is missing or unverified.",
                code="unverified_source_unit",
            )
        steps.append(
            TransformationStep(
                name="unit_conversion",
                description=(
                    f"Convert unit from '{record.metadata.unit.symbol}' to '{target_unit.symbol}'."
                ),
                is_lossy=True,
            )
        )
        losses.append(
            InformationLoss(
                category="unit_conversion",
                severity="warning",
                description=(
                    f"Numerical values will be scaled from '{record.metadata.unit.symbol}' "
                    f"to '{target_unit.symbol}'."
                ),
                field="unit",
            )
        )
        decisions.append(
            UserDecision(
                decision_id="approve_unit_conversion",
                prompt=(
                    f"Approve unit conversion from '{record.metadata.unit.symbol}' "
                    f"to '{target_unit.symbol}'?"
                ),
                options=("approve", "abort"),
            )
        )

    if (
        target_coordinate_reference is not None
        and target_coordinate_reference != record.metadata.coordinate_reference
    ):
        if (
            record.metadata.coordinate_reference is None
            or not record.metadata.coordinate_reference.verified
        ):
            raise UnsupportedConversionError(
                "Cannot plan coordinate frame change when source coordinate reference is missing "
                "or unverified.",
                code="unverified_coordinate_reference",
            )
        steps.append(
            TransformationStep(
                name="coordinate_frame_transform",
                description=(
                    f"Transform coordinate frame from "
                    f"'{record.metadata.coordinate_reference.frame_id}' to "
                    f"'{target_coordinate_reference.frame_id}'."
                ),
                is_lossy=True,
            )
        )
        losses.append(
            InformationLoss(
                category="coordinate_frame_change",
                severity="critical",
                description=(
                    f"Coordinate frame change from "
                    f"'{record.metadata.coordinate_reference.frame_id}' to "
                    f"'{target_coordinate_reference.frame_id}' alters spatial interpretation."
                ),
                field="coordinate_reference",
            )
        )
        decisions.append(
            UserDecision(
                decision_id="approve_coordinate_transform",
                prompt=(
                    f"Approve coordinate frame transformation to "
                    f"'{target_coordinate_reference.frame_id}'?"
                ),
                options=("approve", "abort"),
            )
        )

    if decisions:
        blocking.append("Conversion requires explicit user decisions before execution.")

    return ConversionPlan(
        source_format=src_caps.format_id,
        destination_format=dst_caps.format_id,
        supported_transformations=tuple(steps),
        potential_information_loss=tuple(losses),
        required_user_decisions=tuple(decisions),
        can_proceed=len(blocking) == 0,
        blocking_reasons=tuple(blocking),
    )


_FLOAT_SIGNIFICAND_BITS: dict[str, int] = {
    "float16": 11,
    "float32": 24,
    "float64": 53,
}


def _is_lossy_numeric_cast(source_dtype: str, target_dtype: str) -> bool:
    src_bits = _DTYPE_PRECISION_BITS[source_dtype]
    dst_bits = _DTYPE_PRECISION_BITS[target_dtype]
    if source_dtype in FLOAT_DTYPES and target_dtype in INT_DTYPES:
        return True
    if source_dtype in INT_DTYPES and target_dtype in FLOAT_DTYPES:
        return src_bits > _FLOAT_SIGNIFICAND_BITS[target_dtype]
    if source_dtype.startswith("int") and target_dtype.startswith("uint"):
        return True
    if source_dtype.startswith("uint") and target_dtype.startswith("int"):
        return dst_bits <= src_bits
    return dst_bits < src_bits


def _plan_dtype_change(
    *,
    source_dtype: str | None,
    target_dtype: str,
    steps: list[TransformationStep],
    losses: list[InformationLoss],
    decisions: list[UserDecision],
) -> None:
    if source_dtype is None:
        raise UnsupportedConversionError(
            "Cannot plan dtype cast when source dtype is unknown.",
            code="unknown_source_dtype",
        )
    src_is_num = source_dtype in FLOAT_DTYPES or source_dtype in INT_DTYPES
    dst_is_num = target_dtype in FLOAT_DTYPES or target_dtype in INT_DTYPES
    if not (src_is_num and dst_is_num):
        raise UnsupportedConversionError(
            f"Unsupported dtype conversion from '{source_dtype}' to '{target_dtype}'.",
            code="unsupported_dtype_conversion",
        )

    is_narrowing = _is_lossy_numeric_cast(source_dtype, target_dtype)

    steps.append(
        TransformationStep(
            name="dtype_cast",
            description=f"Cast dtype from '{source_dtype}' to '{target_dtype}'.",
            is_lossy=is_narrowing,
        )
    )
    if is_narrowing:
        losses.append(
            InformationLoss(
                category="precision_loss",
                severity="critical",
                description=(
                    f"Casting from '{source_dtype}' to '{target_dtype}' may lose numerical "
                    "precision or range."
                ),
                field="dtype",
            )
        )
        decisions.append(
            UserDecision(
                decision_id="approve_lossy_dtype_cast",
                prompt=f"Approve lossy dtype cast from '{source_dtype}' to '{target_dtype}'?",
                options=("approve", "abort"),
            )
        )
