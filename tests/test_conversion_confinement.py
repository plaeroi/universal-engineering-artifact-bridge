"""The public converter must enforce confinement before adapter side effects."""

from pathlib import Path

import pytest

from ueab.converter import convert_artifact
from ueab.csv_adapter import CSVAdapter
from ueab.exceptions import SecurityError
from ueab.json_adapter import JSONDataAdapter
from ueab.registry import AdapterRegistry


def _registry() -> AdapterRegistry:
    registry = AdapterRegistry()
    registry.register(CSVAdapter())
    registry.register(JSONDataAdapter())
    return registry


@pytest.mark.parametrize("outside", ["source", "destination", "traversal"])
@pytest.mark.parametrize("explicit", [False, True])
def test_conversion_rejects_paths_outside_root(
    tmp_path: Path, outside: str, explicit: bool
) -> None:
    root = tmp_path / "allowed"
    root.mkdir()
    source = (tmp_path if outside == "source" else root) / "source.csv"
    source.write_text("x\n1\n", encoding="utf-8")
    destination = (root if outside == "source" else tmp_path) / "destination.json"
    if outside == "traversal":
        destination = root / ".." / "destination.json"
    destination.write_text("preserve existing content", encoding="utf-8")
    with pytest.raises(SecurityError):
        convert_artifact(
            source,
            destination,
            _registry(),
            root=root,
            source_format="csv" if explicit else None,
            destination_format="json-data" if explicit else None,
        )
    assert destination.read_text(encoding="utf-8") == "preserve existing content"


def test_conversion_within_root_still_succeeds(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    source.write_text("x\n1\n", encoding="utf-8")
    result = convert_artifact(source, tmp_path / "output.json", _registry(), root=tmp_path)
    assert result.validation_report.is_valid
    assert result.output_record.data == [{"x": 1}]


def test_conversion_rejects_symlink_escape(tmp_path: Path) -> None:
    root = tmp_path / "allowed"
    root.mkdir()
    source = root / "source.csv"
    source.write_text("x\n1\n", encoding="utf-8")
    link = root / "escape"
    try:
        link.symlink_to(tmp_path, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"Symlink creation unavailable: {exc}")
    with pytest.raises(SecurityError):
        convert_artifact(source, link / "output.json", _registry(), root=root)
    assert not (tmp_path / "output.json").exists()
