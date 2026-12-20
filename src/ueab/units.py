"""Conservative SI unit registry, dimension vectors, and exact rational conversions."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from ueab.contracts import UnitSpec
from ueab.exceptions import UnsupportedConversionError, ValidationError

# Dimension vector: (length L, mass M, time T, temperature Theta, current I, amount N, luminous J)
DimensionVector = tuple[int, int, int, int, int, int, int]

_DIM_NONE: DimensionVector = (0, 0, 0, 0, 0, 0, 0)
_DIM_LENGTH: DimensionVector = (1, 0, 0, 0, 0, 0, 0)
_DIM_MASS: DimensionVector = (0, 1, 0, 0, 0, 0, 0)
_DIM_TIME: DimensionVector = (0, 0, 1, 0, 0, 0, 0)
_DIM_TEMP: DimensionVector = (0, 0, 0, 1, 0, 0, 0)
_DIM_VELOCITY: DimensionVector = (1, 0, -1, 0, 0, 0, 0)
_DIM_FORCE: DimensionVector = (1, 1, -2, 0, 0, 0, 0)
_DIM_PRESSURE: DimensionVector = (-1, 1, -2, 0, 0, 0, 0)
_DIM_ENERGY: DimensionVector = (2, 1, -2, 0, 0, 0, 0)
_DIM_DENSITY: DimensionVector = (-3, 1, 0, 0, 0, 0, 0)


@dataclass(frozen=True, slots=True)
class UnitDefinition:
    """Explicit physical unit definition relative to SI base units."""

    symbol: str
    dimension: DimensionVector
    scale_to_si: Fraction
    offset_to_si: Fraction = Fraction(0)
    is_affine: bool = False


_REJECTED_LOG_UNITS = frozenset({"dB", "dBm", "dBW", "Np", "B"})

UNIT_REGISTRY: dict[str, UnitDefinition] = {
    "1": UnitDefinition("1", _DIM_NONE, Fraction(1)),
    "dimensionless": UnitDefinition("dimensionless", _DIM_NONE, Fraction(1)),
    "m": UnitDefinition("m", _DIM_LENGTH, Fraction(1)),
    "cm": UnitDefinition("cm", _DIM_LENGTH, Fraction(1, 100)),
    "mm": UnitDefinition("mm", _DIM_LENGTH, Fraction(1, 1000)),
    "km": UnitDefinition("km", _DIM_LENGTH, Fraction(1000)),
    "kg": UnitDefinition("kg", _DIM_MASS, Fraction(1)),
    "g": UnitDefinition("g", _DIM_MASS, Fraction(1, 1000)),
    "s": UnitDefinition("s", _DIM_TIME, Fraction(1)),
    "ms": UnitDefinition("ms", _DIM_TIME, Fraction(1, 1000)),
    "K": UnitDefinition("K", _DIM_TEMP, Fraction(1), Fraction(0), is_affine=False),
    "degC": UnitDefinition("degC", _DIM_TEMP, Fraction(1), Fraction(5463, 20), is_affine=True),
    "m/s": UnitDefinition("m/s", _DIM_VELOCITY, Fraction(1)),
    "N": UnitDefinition("N", _DIM_FORCE, Fraction(1)),
    "Pa": UnitDefinition("Pa", _DIM_PRESSURE, Fraction(1)),
    "kPa": UnitDefinition("kPa", _DIM_PRESSURE, Fraction(1000)),
    "MPa": UnitDefinition("MPa", _DIM_PRESSURE, Fraction(1_000_000)),
    "bar": UnitDefinition("bar", _DIM_PRESSURE, Fraction(100_000)),
    "J": UnitDefinition("J", _DIM_ENERGY, Fraction(1)),
    "kg/m^3": UnitDefinition("kg/m^3", _DIM_DENSITY, Fraction(1)),
}


def validate_known_unit(unit: UnitSpec) -> UnitDefinition:
    """Resolve ``unit`` against the conservative SI unit registry."""
    if unit.symbol in _REJECTED_LOG_UNITS:
        raise ValidationError(
            f"Logarithmic unit {unit.symbol!r} is not supported for linear/affine interchange.",
            code="unsupported_logarithmic_unit",
        )
    defn = UNIT_REGISTRY.get(unit.symbol)
    if defn is None:
        raise ValidationError(
            f"Unknown or ambiguous unit symbol: {unit.symbol!r}.",
            code="unknown_unit_symbol",
        )
    return defn


def are_units_compatible(src: UnitSpec, dst: UnitSpec) -> bool:
    """Return True if ``src`` and ``dst`` share the same physical dimension vector."""
    src_def = validate_known_unit(src)
    dst_def = validate_known_unit(dst)
    return src_def.dimension == dst_def.dimension


def convert_unit_value(value: float, src: UnitSpec, dst: UnitSpec) -> float:
    """Convert a scalar value between verified compatible units (linear or affine)."""
    if not src.verified:
        raise UnsupportedConversionError(
            f"Cannot convert from unverified source unit {src.symbol!r}.",
            code="unverified_source_unit",
        )
    src_def = validate_known_unit(src)
    dst_def = validate_known_unit(dst)
    if src_def.dimension != dst_def.dimension:
        raise UnsupportedConversionError(
            f"Incompatible physical dimensions: {src.symbol!r} vs {dst.symbol!r}.",
            code="incompatible_unit_dimensions",
        )
    if src_def.symbol == dst_def.symbol:
        return value
    # Convert to SI base: v_si = value * scale + offset, then to dst: (v_si - dst_offset) /
    # dst_scale
    val_frac = Fraction(value)
    si_val = val_frac * src_def.scale_to_si + src_def.offset_to_si
    out_frac = (si_val - dst_def.offset_to_si) / dst_def.scale_to_si
    return float(out_frac)
