"""Typed scientific mesh, cell topology, and field dataset contracts for UEAB Phase 3."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from ueab._enums import StringEnum
from ueab.contracts import (
    SCHEMA_VERSION,
    SUPPORTED_DTYPES,
    SUPPORTED_SCHEMA_VERSIONS,
    Checksum,
    CoordinateReference,
    ProvenanceRecord,
    SourceIdentity,
    UnitSpec,
    ValidationWarning,
)
from ueab.exceptions import ValidationError
from ueab.safety import enforce_json_bounds


class MeshCellType(StringEnum):
    """Supported linear computational mesh cell types."""

    LINE = "line"
    TRIANGLE = "triangle"
    QUAD = "quad"
    TETRA = "tetra"
    HEXAHEDRON = "hexahedron"
    WEDGE = "wedge"
    PYRAMID = "pyramid"


@dataclass(frozen=True, slots=True)
class CellTopologySpec:
    """Reference topological specification for a MeshCellType."""

    cell_type: MeshCellType
    vertex_count: int
    topological_dimension: int
    reference_orientation: str
    vtk_legacy_type: int
    gmsh22_type: int
    ordering_convention: str


CELL_TOPOLOGY_SPECS: dict[MeshCellType, CellTopologySpec] = {
    MeshCellType.LINE: CellTopologySpec(
        cell_type=MeshCellType.LINE,
        vertex_count=2,
        topological_dimension=1,
        reference_orientation="directed_0_to_1",
        vtk_legacy_type=3,
        gmsh22_type=1,
        ordering_convention="v0 -> v1",
    ),
    MeshCellType.TRIANGLE: CellTopologySpec(
        cell_type=MeshCellType.TRIANGLE,
        vertex_count=3,
        topological_dimension=2,
        reference_orientation="ccw_right_hand",
        vtk_legacy_type=5,
        gmsh22_type=2,
        ordering_convention="(v0, v1, v2) counter-clockwise",
    ),
    MeshCellType.QUAD: CellTopologySpec(
        cell_type=MeshCellType.QUAD,
        vertex_count=4,
        topological_dimension=2,
        reference_orientation="ccw_right_hand",
        vtk_legacy_type=9,
        gmsh22_type=3,
        ordering_convention="(v0, v1, v2, v3) cyclic counter-clockwise",
    ),
    MeshCellType.TETRA: CellTopologySpec(
        cell_type=MeshCellType.TETRA,
        vertex_count=4,
        topological_dimension=3,
        reference_orientation="positive_signed_volume",
        vtk_legacy_type=10,
        gmsh22_type=4,
        ordering_convention="base (v0, v1, v2) right-hand normal toward apex v3",
    ),
    MeshCellType.HEXAHEDRON: CellTopologySpec(
        cell_type=MeshCellType.HEXAHEDRON,
        vertex_count=8,
        topological_dimension=3,
        reference_orientation="positive_base_to_top",
        vtk_legacy_type=12,
        gmsh22_type=5,
        ordering_convention="bottom (0,1,2,3) CCW, top (4,5,6,7) CCW",
    ),
    MeshCellType.WEDGE: CellTopologySpec(
        cell_type=MeshCellType.WEDGE,
        vertex_count=6,
        topological_dimension=3,
        reference_orientation="positive_base_to_top",
        vtk_legacy_type=13,
        gmsh22_type=6,
        ordering_convention="bottom tri (0,1,2), top tri (3,4,5)",
    ),
    MeshCellType.PYRAMID: CellTopologySpec(
        cell_type=MeshCellType.PYRAMID,
        vertex_count=5,
        topological_dimension=3,
        reference_orientation="positive_base_to_apex",
        vtk_legacy_type=14,
        gmsh22_type=7,
        ordering_convention="base quad (0,1,2,3) CCW toward apex v4",
    ),
}

VTK_TO_CELL_TYPE: dict[int, MeshCellType] = {
    spec.vtk_legacy_type: spec.cell_type for spec in CELL_TOPOLOGY_SPECS.values()
}
GMSH22_TO_CELL_TYPE: dict[int, MeshCellType] = {
    spec.gmsh22_type: spec.cell_type for spec in CELL_TOPOLOGY_SPECS.values()
}


@dataclass(frozen=True, slots=True)
class MeshPoint:
    """Single spatial vertex with explicit integer ID and 2D/3D coordinates."""

    point_id: int
    coordinates: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class MeshCell:
    """Single topological cell referencing MeshPoint IDs."""

    cell_id: int
    cell_type: MeshCellType
    connectivity: tuple[int, ...]
    region_tag: int | None = None


@dataclass(frozen=True, slots=True)
class MeshGeometry:
    """Spatial vertex coordinates and coordinate reference metadata."""

    spatial_dimension: int
    points: tuple[MeshPoint, ...]
    coordinate_unit: UnitSpec | None = None
    coordinate_reference: CoordinateReference | None = None
    dtype: str = "float64"
    stored_coordinate_dimension: int | None = None
    embedding_dimension: int | None = None

    def __post_init__(self) -> None:
        if self.spatial_dimension not in (2, 3):
            raise ValidationError(
                f"Mesh spatial_dimension must be 2 or 3, got {self.spatial_dimension!r}.",
                code="invalid_spatial_dimension",
            )
        if self.dtype not in ("float32", "float64"):
            raise ValidationError(
                f"Mesh coordinate dtype must be 'float32' or 'float64', got {self.dtype!r}.",
                code="unsupported_dtype",
            )
        if (
            self.stored_coordinate_dimension is not None
            and self.stored_coordinate_dimension not in (2, 3)
        ):
            raise ValidationError(
                "stored_coordinate_dimension must be 2 or 3.",
                code="invalid_spatial_dimension",
            )
        if self.embedding_dimension is not None and self.embedding_dimension not in (2, 3):
            raise ValidationError(
                "embedding_dimension must be 2 or 3.",
                code="invalid_spatial_dimension",
            )


@dataclass(frozen=True, slots=True)
class MeshTopology:
    """Cell connectivity and topological dimension."""

    cells: tuple[MeshCell, ...]
    topological_dimension: int

    def __post_init__(self) -> None:
        if self.topological_dimension not in (1, 2, 3):
            raise ValidationError(
                f"topological_dimension must be 1, 2, or 3, got {self.topological_dimension!r}.",
                code="invalid_topological_dimension",
            )


@dataclass(frozen=True, slots=True)
class MeshBoundaryGroup:
    """Named boundary entity group referencing cell IDs."""

    group_id: int
    name: str
    dimension: int
    cell_ids: tuple[int, ...]
    physical_tag: int | None = None


@dataclass(frozen=True, slots=True)
class MeshRegion:
    """Named volumetric or domain region referencing cell IDs."""

    region_id: int
    name: str
    dimension: int
    cell_ids: tuple[int, ...]
    physical_tag: int | None = None


@dataclass(frozen=True, slots=True)
class TimeStepMetadata:
    """Optional time-step descriptor for transient scientific fields."""

    step_index: int
    time_value: float | None = None
    time_unit: UnitSpec | None = None

    def __post_init__(self) -> None:
        if self.step_index < 0:
            raise ValidationError(
                "TimeStepMetadata.step_index must be >= 0.", code="invalid_timestep"
            )
        if self.time_value is not None and not math.isfinite(self.time_value):
            raise ValidationError(
                "TimeStepMetadata.time_value must be finite.", code="nonfinite_number"
            )


class FieldAssociation(StringEnum):
    """Domain entity to which a scientific field is associated."""

    POINT = "point"
    CELL = "cell"


@dataclass(frozen=True, slots=True)
class FieldComponent:
    """Explicit named component of a vector or tensor field."""

    name: str
    index: int


@dataclass(frozen=True, slots=True)
class FieldArray:
    """Scientific field array associated with mesh points or cells."""

    name: str
    association: FieldAssociation
    tensor_rank: int
    dtype: str
    values: tuple[tuple[float, ...], ...] | tuple[float, ...]
    components: tuple[FieldComponent, ...] = ()
    unit: UnitSpec | None = None
    time_step: TimeStepMetadata | None = None
    dataset_id: str | None = None
    provenance: tuple[ProvenanceRecord, ...] = ()
    extensions: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValidationError("FieldArray.name must be non-empty.", code="invalid_field_name")
        if not isinstance(self.association, FieldAssociation):
            raise ValidationError(
                f"Invalid field association: {self.association!r}.",
                code="invalid_field_association",
            )
        if self.tensor_rank not in (0, 1, 2):
            raise ValidationError(
                f"FieldArray.tensor_rank must be 0 (scalar), 1 (vector), or 2 (tensor), "
                f"got {self.tensor_rank!r}.",
                code="invalid_tensor_rank",
            )
        if self.dtype not in SUPPORTED_DTYPES:
            raise ValidationError(
                f"Unsupported field dtype: {self.dtype!r}.", code="unsupported_dtype"
            )
        enforce_json_bounds(self.extensions)


@dataclass(frozen=True, slots=True)
class FieldDataset:
    """Collection of named scientific fields on a mesh."""

    fields: tuple[FieldArray, ...] = ()


@dataclass(frozen=True, slots=True)
class MeshMetadata:
    """Provenance and format metadata for a Mesh."""

    schema_version: str = SCHEMA_VERSION
    format_id: str = "ueab-mesh"
    format_version: str = "1.0"
    source: SourceIdentity | None = None
    checksum: Checksum | None = None
    provenance: tuple[ProvenanceRecord, ...] = ()
    extensions: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.schema_version not in SUPPORTED_SCHEMA_VERSIONS:
            raise ValidationError(
                f"Unsupported mesh metadata schema_version: {self.schema_version!r}.",
                code="unsupported_schema_version",
            )
        enforce_json_bounds(self.extensions)


@dataclass(frozen=True, slots=True)
class Mesh:
    """Complete scientific mesh and associated field dataset."""

    geometry: MeshGeometry
    topology: MeshTopology
    metadata: MeshMetadata = field(default_factory=MeshMetadata)
    boundary_groups: tuple[MeshBoundaryGroup, ...] = ()
    regions: tuple[MeshRegion, ...] = ()
    fields: FieldDataset = field(default_factory=FieldDataset)


@dataclass(frozen=True, slots=True)
class MeshValidationReport:
    """Multi-axis validation report separating structure, geometry, physics, and integrity."""

    structural_valid: bool
    geometric_valid: bool
    physical_metadata_valid: bool
    file_integrity_verified: bool
    errors: tuple[str, ...] = ()
    warnings: tuple[ValidationWarning, ...] = ()

    @property
    def is_valid(self) -> bool:
        """True only when structural, geometric, and physical metadata checks all pass."""
        return self.structural_valid and self.geometric_valid and self.physical_metadata_valid


@dataclass(frozen=True, slots=True)
class CellQualityMetric:
    """Per-cell geometric quality diagnostics."""

    cell_id: int
    cell_type: MeshCellType
    measure: float
    signed_measure: float | None
    min_edge_length: float
    max_edge_length: float
    aspect_ratio: float | None
    min_angle_deg: float | None
    is_degenerate: bool
    is_inverted: bool
    method_note: str


@dataclass(frozen=True, slots=True)
class MeshQualityReport:
    """Aggregate geometric quality report for a computational mesh."""

    point_count: int
    cell_count: int
    cell_type_counts: dict[str, int]
    bounding_box: tuple[tuple[float, ...], tuple[float, ...]] | None
    degenerate_cell_ids: tuple[int, ...]
    inverted_cell_ids: tuple[int, ...]
    cell_metrics: tuple[CellQualityMetric, ...]
    limitations: tuple[str, ...]
