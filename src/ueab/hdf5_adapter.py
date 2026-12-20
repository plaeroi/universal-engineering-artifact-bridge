"""Optional HDF5 adapter foundation with versioned UEAB schema layout."""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ueab.adapters import AdapterCapabilities
from ueab.contracts import (
    ArtifactKind,
    ArtifactMetadata,
    ArtifactRecord,
    Checksum,
    MeshDescriptor,
    ValidationReport,
    ValidationStatus,
)
from ueab.exceptions import SecurityError, UnsupportedFormatError, ValidationError
from ueab.mesh_contracts import (
    Mesh,
    MeshCell,
    MeshCellType,
    MeshGeometry,
    MeshMetadata,
    MeshPoint,
    MeshTopology,
)
from ueab.mesh_validation import validate_mesh
from ueab.safety import DEFAULT_LIMITS, SafetyLimits, validate_safe_path
from ueab.serialization import sha256_hex

try:
    import h5py as _h5py  # type: ignore[import-not-found]
except ImportError:
    _h5py = None

HDF5_SCHEMA_VERSION = "1.0"
ALLOWED_HDF5_COMPRESSIONS: frozenset[str | None] = frozenset({None, "gzip", "lzf"})


@dataclass(frozen=True, slots=True)
class HDF5SchemaLayout:
    """Versioned group and dataset paths for UEAB HDF5 scientific artifacts."""

    schema_version: str = HDF5_SCHEMA_VERSION
    metadata_group: str = "/metadata"
    points_dataset: str = "/geometry/points"
    point_ids_dataset: str = "/geometry/point_ids"
    connectivity_dataset: str = "/topology/connectivity"
    cell_offsets_dataset: str = "/topology/cell_offsets"
    cell_types_dataset: str = "/topology/cell_types"
    cell_ids_dataset: str = "/topology/cell_ids"
    point_fields_group: str = "/fields/point"
    cell_fields_group: str = "/fields/cell"
    provenance_group: str = "/provenance"


DEFAULT_HDF5_LAYOUT = HDF5SchemaLayout()


def _require_h5py() -> Any:
    if _h5py is None:
        raise UnsupportedFormatError(
            "HDF5 support requires the optional 'h5py' package "
            "(pip install 'universal-engineering-artifact-bridge[hdf5]').",
            code="optional_dependency_missing",
        )
    return _h5py


def _validate_h5_dataset_security(
    dataset: Any,
    *,
    max_elements: int,
    max_file_bytes: int,
) -> None:
    if dataset.dtype.hasobject or dataset.dtype.kind in ("O", "V"):
        raise SecurityError(
            f"HDF5 dataset '{dataset.name}' uses forbidden object/void dtype {dataset.dtype!r}.",
            code="unsafe_hdf5_dtype",
        )
    if dataset.compression not in ALLOWED_HDF5_COMPRESSIONS:
        raise SecurityError(
            f"HDF5 dataset '{dataset.name}' uses unsupported compression {dataset.compression!r}.",
            code="unsupported_hdf5_compression",
        )
    if dataset.size > max_elements:
        raise SecurityError(
            (
                f"HDF5 dataset '{dataset.name}' element count "
                f"{dataset.size} exceeds limit {max_elements}."
            ),
            code="hdf5_dataset_too_large",
        )
    if dataset.nbytes > max_file_bytes:
        raise SecurityError(
            (
                f"HDF5 dataset '{dataset.name}' memory size "
                f"{dataset.nbytes} exceeds limit {max_file_bytes}."
            ),
            code="hdf5_memory_exceeded",
        )


class HDF5Adapter:
    """Optional HDF5 adapter for UEAB meshes and scientific fields (requires h5py)."""

    def __init__(
        self,
        *,
        limits: SafetyLimits = DEFAULT_LIMITS,
        max_elements: int = 10_000_000,
        compression: str | None = "gzip",
        layout: HDF5SchemaLayout = DEFAULT_HDF5_LAYOUT,
    ) -> None:
        if compression not in ALLOWED_HDF5_COMPRESSIONS:
            raise ValidationError(
                f"Unsupported HDF5 compression policy: {compression!r}.",
                code="unsupported_hdf5_compression",
            )
        self._limits = limits
        self._max_elements = max_elements
        self._compression = compression
        self._layout = layout
        self._capabilities = AdapterCapabilities(
            format_id="hdf5",
            format_version=HDF5_SCHEMA_VERSION,
            extensions=(".h5", ".hdf5"),
            supported_kinds=frozenset(
                {ArtifactKind.MULTIDIMENSIONAL_ARRAY, ArtifactKind.MESH_DESCRIPTOR}
            ),
            can_inspect=True,
            can_validate=True,
            can_read=_h5py is not None,
            can_write=_h5py is not None,
            supports_streaming=False,
        )

    @property
    def capabilities(self) -> AdapterCapabilities:
        return self._capabilities

    @property
    def layout(self) -> HDF5SchemaLayout:
        return self._layout

    def detect(self, path: Path, head_bytes: bytes | None = None) -> bool:
        return path.suffix.lower() in (".h5", ".hdf5")

    def inspect(self, path: Path) -> ArtifactRecord:
        mesh = self.read_mesh(path)
        desc = MeshDescriptor(
            topology="unstructured",
            dimension=mesh.topology.topological_dimension,
            vertex_count=len(mesh.geometry.points),
            cell_count=len(mesh.topology.cells),
            coordinate_dtype=mesh.geometry.dtype,
            coordinate_unit=mesh.geometry.coordinate_unit,
        )
        meta = ArtifactMetadata(
            artifact_kind=ArtifactKind.MESH_DESCRIPTOR,
            format_id="hdf5",
            format_version=HDF5_SCHEMA_VERSION,
            checksum=mesh.metadata.checksum,
        )
        return ArtifactRecord(metadata=meta, descriptor=desc)

    def validate(self, path: Path) -> ValidationReport:
        try:
            mesh = self.read_mesh(path)
        except (UnsupportedFormatError, SecurityError, ValidationError, OSError) as exc:
            return ValidationReport(
                status=ValidationStatus.INVALID,
                is_valid=False,
                content_verified=False,
                errors=(str(exc),),
            )
        mesh_report = validate_mesh(mesh, file_integrity_verified=True)
        return ValidationReport(
            status=ValidationStatus.VERIFIED if mesh_report.is_valid else ValidationStatus.INVALID,
            is_valid=mesh_report.is_valid,
            content_verified=mesh_report.is_valid,
            warnings=mesh_report.warnings,
            errors=mesh_report.errors,
        )

    def read(self, path: Path) -> ArtifactRecord:
        record = self.inspect(path)
        mesh = self.read_mesh(path)
        return ArtifactRecord(metadata=record.metadata, descriptor=record.descriptor, data=mesh)

    def write(self, record: ArtifactRecord, path: Path) -> None:
        if not isinstance(record.data, Mesh):
            raise ValidationError("HDF5Adapter.write requires ArtifactRecord.data to be a Mesh.")
        self.write_mesh(record.data, path)

    def read_mesh(self, path: Path) -> Mesh:
        h5py = _require_h5py()
        safe_path = validate_safe_path(path, must_exist=True)
        if safe_path.stat().st_size > self._limits.max_file_bytes:
            raise SecurityError("HDF5 file exceeds max_file_bytes.", code="file_too_large")

        with safe_path.open("rb") as fh:
            digest = sha256_hex(fh.read(self._limits.max_file_bytes))

        try:
            handle = h5py.File(safe_path, "r")
        except OSError as exc:
            if exc.errno is not None:
                raise
            raise ValidationError("Cannot open HDF5 data.", code="invalid_hdf5_file") from exc
        with handle as h5f:
            if self._layout.metadata_group not in h5f:
                raise ValidationError(
                    "Missing /metadata group in HDF5 artifact.", code="invalid_hdf5_schema"
                )
            meta_grp = h5f[self._layout.metadata_group]
            schema_ver = str(meta_grp.attrs.get("schema_version", ""))
            if schema_ver != HDF5_SCHEMA_VERSION:
                raise ValidationError(
                    f"Unsupported HDF5 schema_version {schema_ver!r}.",
                    code="unsupported_schema_version",
                )
            spatial_dim = int(meta_grp.attrs["spatial_dimension"])
            topo_dim = int(meta_grp.attrs["topological_dimension"])

            pts_ds = h5f[self._layout.points_dataset]
            pids_ds = h5f[self._layout.point_ids_dataset]
            conn_ds = h5f[self._layout.connectivity_dataset]
            offsets_ds = h5f[self._layout.cell_offsets_dataset]
            ctypes_ds = h5f[self._layout.cell_types_dataset]
            cids_ds = h5f[self._layout.cell_ids_dataset]
            for ds in (pts_ds, pids_ds, conn_ds, offsets_ds, ctypes_ds, cids_ds):
                _validate_h5_dataset_security(
                    ds, max_elements=self._max_elements, max_file_bytes=self._limits.max_file_bytes
                )

            pts_arr = pts_ds[...]
            pids_arr = pids_ds[...]
            conn_arr = conn_ds[...]
            offsets_arr = offsets_ds[...]
            ctypes_arr = ctypes_ds[...]
            cids_arr = cids_ds[...]

            points = tuple(
                MeshPoint(int(pid), tuple(float(c) for c in row))
                for pid, row in zip(pids_arr, pts_arr, strict=True)
            )
            cells: list[MeshCell] = []
            for idx, (cid, ctype_bytes) in enumerate(zip(cids_arr, ctypes_arr, strict=True)):
                ctype_str = (
                    ctype_bytes.decode("utf-8")
                    if isinstance(ctype_bytes, bytes)
                    else str(ctype_bytes)
                )
                start, end = int(offsets_arr[idx]), int(offsets_arr[idx + 1])
                cells.append(
                    MeshCell(
                        cell_id=int(cid),
                        cell_type=MeshCellType(ctype_str),
                        connectivity=tuple(int(v) for v in conn_arr[start:end]),
                    )
                )

        return Mesh(
            geometry=MeshGeometry(spatial_dimension=spatial_dim, points=points),
            topology=MeshTopology(cells=tuple(cells), topological_dimension=topo_dim),
            metadata=MeshMetadata(
                format_id="hdf5",
                format_version=HDF5_SCHEMA_VERSION,
                checksum=Checksum(algorithm="sha256", digest=digest),
            ),
        )

    def write_mesh(self, mesh: Mesh, path: Path) -> None:
        h5py = _require_h5py()
        safe_path = validate_safe_path(path, must_exist=False)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".ueab_h5_", suffix=".part", dir=str(safe_path.parent)
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            with h5py.File(tmp_path, "w") as h5f:
                meta = h5f.create_group(self._layout.metadata_group)
                meta.attrs["schema_version"] = HDF5_SCHEMA_VERSION
                meta.attrs["spatial_dimension"] = mesh.geometry.spatial_dimension
                meta.attrs["topological_dimension"] = mesh.topology.topological_dimension

                geom = h5f.create_group("/geometry")
                geom.create_dataset(
                    "points",
                    data=[list(pt.coordinates) for pt in mesh.geometry.points],
                    dtype=mesh.geometry.dtype,
                    compression=self._compression,
                )
                geom.create_dataset(
                    "point_ids",
                    data=[pt.point_id for pt in mesh.geometry.points],
                    dtype="int64",
                    compression=self._compression,
                )

                topo = h5f.create_group("/topology")
                flat_conn: list[int] = []
                offsets: list[int] = [0]
                for cell in mesh.topology.cells:
                    flat_conn.extend(cell.connectivity)
                    offsets.append(len(flat_conn))
                topo.create_dataset(
                    "connectivity", data=flat_conn, dtype="int64", compression=self._compression
                )
                topo.create_dataset(
                    "cell_offsets", data=offsets, dtype="int64", compression=self._compression
                )
                topo.create_dataset(
                    "cell_types",
                    data=[c.cell_type.value.encode("utf-8") for c in mesh.topology.cells],
                )
                topo.create_dataset(
                    "cell_ids",
                    data=[c.cell_id for c in mesh.topology.cells],
                    dtype="int64",
                    compression=self._compression,
                )
            os.replace(tmp_path, safe_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
