"""Keep the original public enum display and serialized values stable."""

import json

import pytest

from ueab.batch import BatchStatus
from ueab.contracts import ArtifactKind, ValidationStatus


@pytest.mark.parametrize(
    ("member", "display", "json_value"),
    [
        (ArtifactKind.SCALAR_QUANTITY, "ArtifactKind.SCALAR_QUANTITY", '"scalar_quantity"'),
        (ValidationStatus.VERIFIED, "ValidationStatus.VERIFIED", '"verified"'),
        (BatchStatus.COMPLETED, "BatchStatus.COMPLETED", '"completed"'),
    ],
)
def test_enum_display_and_serialization_compatibility(
    member: object, display: str, json_value: str
) -> None:
    assert str(member) == display
    assert f"{member}" == display
    assert json.dumps(member) == json_value
