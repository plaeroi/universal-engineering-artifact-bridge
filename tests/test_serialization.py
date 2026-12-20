"""Tests for canonical JSON serialization and deterministic SHA-256 fingerprints."""

from __future__ import annotations

import math

import pytest

from ueab.contracts import ArtifactKind, ArtifactMetadata, UnitSpec
from ueab.exceptions import SerializationError
from ueab.serialization import canonical_json_str, canonical_sha256


def test_canonical_serialization_is_order_independent() -> None:
    a = {"b": 2, "a": {"y": 10, "x": 20}, "c": [1, 2, 3]}
    b = {"c": [1, 2, 3], "a": {"x": 20, "y": 10}, "b": 2}

    assert canonical_json_str(a) == canonical_json_str(b)
    assert canonical_sha256(a) == canonical_sha256(b)


def test_canonical_serialization_normalizes_negative_zero() -> None:
    assert canonical_json_str({"v": -0.0}) == '{"v":0.0}'
    assert canonical_sha256({"v": -0.0}) == canonical_sha256({"v": 0.0})


def test_canonical_serialization_supports_dataclasses_and_enums() -> None:
    meta = ArtifactMetadata(
        artifact_kind=ArtifactKind.SCALAR_QUANTITY,
        format_id="ueab-manifest",
        format_version="1.0",
        dtype="float64",
        unit=UnitSpec(symbol="K", verified=True, system="SI"),
    )
    digest_1 = canonical_sha256(meta)
    digest_2 = canonical_sha256(meta)
    assert digest_1 == digest_2
    assert len(digest_1) == 64


@pytest.mark.parametrize("bad_val", [math.nan, math.inf, -math.inf])
def test_canonical_serialization_rejects_nonfinite_floats(bad_val: float) -> None:
    with pytest.raises(SerializationError) as exc_info:
        canonical_json_str({"x": bad_val})
    assert exc_info.value.code == "nonfinite_number"


def test_canonical_serialization_rejects_arbitrary_objects() -> None:
    class CustomObj:
        pass

    with pytest.raises(SerializationError) as exc_info:
        canonical_json_str({"obj": CustomObj()})
    assert exc_info.value.code == "unsupported_type"
