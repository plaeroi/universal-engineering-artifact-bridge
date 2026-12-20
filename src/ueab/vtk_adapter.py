"""Safe VTK Legacy ASCII (UNSTRUCTURED_GRID) adapter for UEAB Phase 3."""

from __future__ import annotations

import math
from pathlib import Path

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
from ueab.exceptions import SecurityError, UEABError, ValidationError
from ueab.mesh_contracts import (
    CELL_TOPOLOGY_SPECS,
    VTK_TO_CELL_TYPE,
    FieldArray,
    FieldAssociation,
    FieldDataset,
    Mesh,
    MeshCell,
    MeshGeometry,
    MeshMetadata,
    MeshPoint,
    MeshTopology,
)
from ueab.mesh_validation import validate_mesh
from ueab.safety import DEFAULT_LIMITS, SafetyLimits, atomic_write_bytes, read_bounded_bytes
from ueab.serialization import sha256_hex

_DEFAULT_MAX_POINTS = 1_000_000
_DEFAULT_MAX_CELLS = 2_000_000
_DEFAULT_MAX_TOKEN_LEN = 128

_VTK_DTYPE_MAP: dict[str, str] = {
    "float": "float32",
    "double": "float64",
    "int": "int32",
    "long": "int64",
    "unsigned_char": "uint8",
}
_DTYPE_TO_VTK: dict[str, str] = {
    "float32": "float",
    "float64": "double",
    "int32": "int",
    "int64": "long",
    "uint8": "unsigned_char",
}


def _parse_finite_float(token: str, *, max_token_len: int = _DEFAULT_MAX_TOKEN_LEN) -> float:
    if len(token) > max_token_len:
        raise SecurityError(
            f"Numeric token length {len(token)} exceeds limit of {max_token_len}.",
            code="token_too_long",
        )
    try:
        val = float(token)
    except ValueError as exc:
        raise ValidationError(
            f"Malformed numeric token: {token!r}.", code="malformed_number"
        ) from exc
    if not math.isfinite(val):
        raise ValidationError(f"Nonfinite numeric token: {token!r}.", code="nonfinite_number")
    return val


def _parse_int(token: str, *, max_token_len: int = _DEFAULT_MAX_TOKEN_LEN) -> int:
    if len(token) > max_token_len:
        raise SecurityError(
            f"Integer token length {len(token)} exceeds limit of {max_token_len}.",
            code="token_too_long",
        )
    try:
        return int(token)
    except ValueError as exc:
        raise ValidationError(
            f"Malformed integer token: {token!r}.", code="malformed_integer"
        ) from exc


class VTKLegacyAdapter:
    """Adapter for a safe, documented subset of VTK Legacy ASCII UNSTRUCTURED_GRID."""

    def __init__(
        self,
        *,
        limits: SafetyLimits = DEFAULT_LIMITS,
        max_points: int = _DEFAULT_MAX_POINTS,
        max_cells: int = _DEFAULT_MAX_CELLS,
    ) -> None:
        self._limits = limits
        self._max_points = max_points
        self._max_cells = max_cells
        self._capabilities = AdapterCapabilities(
            format_id="vtk-legacy-ascii",
            format_version="4.2",
            extensions=(".vtk",),
            supported_kinds=frozenset({ArtifactKind.MESH_DESCRIPTOR}),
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
        if path.suffix.lower() != ".vtk":
            return False
        if head_bytes is not None:
            return b"# vtk DataFile" in head_bytes
        return True

    def inspect(self, path: Path) -> ArtifactRecord:
        mesh = self.read_mesh(path)
        return self._mesh_to_record(mesh)

    def validate(self, path: Path) -> ValidationReport:
        try:
            mesh = self.read_mesh(path)
        except UEABError as exc:
            return ValidationReport(
                status=ValidationStatus.INVALID,
                is_valid=False,
                content_verified=False,
                errors=(str(exc),),
            )
        mesh_report = validate_mesh(mesh, file_integrity_verified=True)
        if not mesh_report.is_valid:
            return ValidationReport(
                status=ValidationStatus.INVALID,
                is_valid=False,
                content_verified=False,
                warnings=mesh_report.warnings,
                errors=mesh_report.errors,
            )
        return ValidationReport(
            status=ValidationStatus.VERIFIED,
            is_valid=True,
            content_verified=True,
            warnings=mesh_report.warnings,
        )

    def read(self, path: Path) -> ArtifactRecord:
        mesh = self.read_mesh(path)
        return self._mesh_to_record(mesh, include_data=True)

    def write(self, record: ArtifactRecord, path: Path) -> None:
        if not isinstance(record.data, Mesh):
            raise ValidationError(
                "VTKLegacyAdapter.write requires ArtifactRecord.data to be a Mesh.",
                code="missing_mesh_data",
            )
        self.write_mesh(record.data, path)

    def read_mesh(self, path: Path) -> Mesh:
        raw_bytes = read_bounded_bytes(path, limits=self._limits)
        digest = sha256_hex(raw_bytes)
        try:
            text = raw_bytes.decode("ascii")
        except UnicodeDecodeError as exc:
            raise ValidationError(
                "VTK Legacy ASCII files must be valid ASCII (binary payloads are unsupported).",
                code="invalid_vtk_encoding",
            ) from exc

        lines = text.splitlines()
        if len(lines) < 4:
            raise ValidationError("Truncated VTK Legacy file header.", code="truncated_vtk")

        if not lines[0].startswith("# vtk DataFile Version"):
            raise ValidationError("Invalid VTK Legacy header line.", code="invalid_vtk_header")

        mode = lines[2].strip().upper()
        if mode != "ASCII":
            raise ValidationError(
                f"Unsupported VTK format mode {mode!r}; only 'ASCII' is supported.",
                code="unsupported_vtk_mode",
            )

        idx = 3
        while idx < len(lines) and not lines[idx].strip():
            idx += 1
        if idx >= len(lines):
            raise ValidationError("Missing VTK DATASET declaration.", code="truncated_vtk")

        dataset_parts = lines[idx].strip().split()
        if len(dataset_parts) != 2 or dataset_parts[0].upper() != "DATASET":
            raise ValidationError("Malformed VTK DATASET line.", code="invalid_vtk_dataset")
        if dataset_parts[1].upper() != "UNSTRUCTURED_GRID":
            raise ValidationError(
                (
                    f"Unsupported VTK DATASET {dataset_parts[1]!r}; "
                    f"only UNSTRUCTURED_GRID is supported."
                ),
                code="unsupported_vtk_dataset",
            )
        idx += 1

        tokens = " ".join(lines[idx:]).split()
        pos = 0

        points: list[MeshPoint] = []
        point_dtype = "float64"
        raw_cells: list[tuple[int, ...]] = []
        cell_types_raw: list[int] = []
        fields: list[FieldArray] = []
        current_assoc: FieldAssociation | None = None
        expected_assoc_count = 0

        while pos < len(tokens):
            kw = tokens[pos].upper()
            pos += 1
            if kw == "POINTS":
                if pos + 2 > len(tokens):
                    raise ValidationError("Truncated POINTS header.", code="truncated_vtk")
                n_pts = _parse_int(tokens[pos])
                vtk_dtype = tokens[pos + 1].lower()
                pos += 2
                if n_pts <= 0 or n_pts > self._max_points:
                    raise SecurityError(
                        f"VTK point count {n_pts} out of bounds (1..{self._max_points}).",
                        code="vtk_point_limit",
                    )
                if vtk_dtype not in ("float", "double"):
                    raise ValidationError(
                        f"Unsupported VTK POINTS dtype {vtk_dtype!r}.",
                        code="unsupported_dtype",
                    )
                point_dtype = _VTK_DTYPE_MAP[vtk_dtype]
                needed = n_pts * 3
                if pos + needed > len(tokens):
                    raise ValidationError("Truncated VTK POINTS coordinates.", code="truncated_vtk")
                for pid in range(n_pts):
                    x = _parse_finite_float(tokens[pos])
                    y = _parse_finite_float(tokens[pos + 1])
                    z = _parse_finite_float(tokens[pos + 2])
                    pos += 3
                    points.append(MeshPoint(point_id=pid, coordinates=(x, y, z)))

            elif kw == "CELLS":
                if pos + 2 > len(tokens):
                    raise ValidationError("Truncated CELLS header.", code="truncated_vtk")
                n_cells = _parse_int(tokens[pos])
                total_size = _parse_int(tokens[pos + 1])
                pos += 2
                if n_cells <= 0 or n_cells > self._max_cells:
                    raise SecurityError(
                        f"VTK cell count {n_cells} out of bounds (1..{self._max_cells}).",
                        code="vtk_cell_limit",
                    )
                if total_size <= 0 or pos + total_size > len(tokens):
                    raise ValidationError(
                        "Truncated or invalid VTK CELLS block.", code="truncated_vtk"
                    )
                consumed = 0
                for _ in range(n_cells):
                    if consumed >= total_size:
                        raise ValidationError(
                            "VTK CELLS size mismatch.", code="malformed_vtk_cells"
                        )
                    k = _parse_int(tokens[pos])
                    pos += 1
                    consumed += 1
                    if k <= 0 or consumed + k > total_size:
                        raise ValidationError(
                            "Invalid VTK cell vertex count.", code="malformed_vtk_cells"
                        )
                    conn = tuple(_parse_int(tokens[pos + j]) for j in range(k))
                    pos += k
                    consumed += k
                    raw_cells.append(conn)
                if consumed != total_size:
                    raise ValidationError(
                        "VTK CELLS total size does not match entries.", code="malformed_vtk_cells"
                    )

            elif kw == "CELL_TYPES":
                if pos >= len(tokens):
                    raise ValidationError("Truncated CELL_TYPES header.", code="truncated_vtk")
                n_types = _parse_int(tokens[pos])
                pos += 1
                if n_types != len(raw_cells):
                    raise ValidationError(
                        (
                            f"VTK CELL_TYPES count {n_types} does "
                            f"not match CELLS count {len(raw_cells)}."
                        ),
                        code="vtk_cell_type_mismatch",
                    )
                if pos + n_types > len(tokens):
                    raise ValidationError("Truncated VTK CELL_TYPES entries.", code="truncated_vtk")
                for _ in range(n_types):
                    cell_types_raw.append(_parse_int(tokens[pos]))
                    pos += 1

            elif kw in ("POINT_DATA", "CELL_DATA"):
                if pos >= len(tokens):
                    raise ValidationError(f"Truncated {kw} header.", code="truncated_vtk")
                count = _parse_int(tokens[pos])
                pos += 1
                expected = len(points) if kw == "POINT_DATA" else len(raw_cells)
                if count != expected:
                    raise ValidationError(
                        f"VTK {kw} count {count} does not match mesh count {expected}.",
                        code="vtk_field_count_mismatch",
                    )
                current_assoc = (
                    FieldAssociation.POINT if kw == "POINT_DATA" else FieldAssociation.CELL
                )
                expected_assoc_count = count

            elif kw == "SCALARS":
                if current_assoc is None or pos + 2 > len(tokens):
                    raise ValidationError("Invalid VTK SCALARS block.", code="malformed_vtk_field")
                name = tokens[pos]
                vtk_dtype = tokens[pos + 1].lower()
                pos += 2
                num_comp = 1
                if pos < len(tokens) and tokens[pos].upper() != "LOOKUP_TABLE":
                    # Optional numComp integer
                    try:
                        num_comp = _parse_int(tokens[pos])
                        pos += 1
                    except ValidationError:
                        pass
                if pos + 2 <= len(tokens) and tokens[pos].upper() == "LOOKUP_TABLE":
                    pos += 2
                dtype = _VTK_DTYPE_MAP.get(vtk_dtype)
                if dtype is None:
                    raise ValidationError(
                        f"Unsupported VTK field dtype {vtk_dtype!r}.", code="unsupported_dtype"
                    )
                if num_comp != 1:
                    raise ValidationError(
                        "Multi-component SCALARS are unsupported; use VECTORS or TENSORS.",
                        code="unsupported_vtk_field",
                    )
                if pos + expected_assoc_count > len(tokens):
                    raise ValidationError("Truncated VTK SCALARS values.", code="truncated_vtk")
                vals = tuple(
                    _parse_finite_float(tokens[pos + j]) for j in range(expected_assoc_count)
                )
                pos += expected_assoc_count
                fields.append(
                    FieldArray(
                        name=name,
                        association=current_assoc,
                        tensor_rank=0,
                        dtype=dtype,
                        values=vals,
                    )
                )

            elif kw in ("VECTORS", "TENSORS"):
                if current_assoc is None or pos + 2 > len(tokens):
                    raise ValidationError(f"Invalid VTK {kw} block.", code="malformed_vtk_field")
                name = tokens[pos]
                vtk_dtype = tokens[pos + 1].lower()
                pos += 2
                dtype = _VTK_DTYPE_MAP.get(vtk_dtype)
                if dtype is None:
                    raise ValidationError(
                        f"Unsupported VTK field dtype {vtk_dtype!r}.", code="unsupported_dtype"
                    )
                width = 3 if kw == "VECTORS" else 9
                rank = 1 if kw == "VECTORS" else 2
                needed = expected_assoc_count * width
                if pos + needed > len(tokens):
                    raise ValidationError(f"Truncated VTK {kw} values.", code="truncated_vtk")
                vecs: list[tuple[float, ...]] = []
                for _ in range(expected_assoc_count):
                    vecs.append(tuple(_parse_finite_float(tokens[pos + j]) for j in range(width)))
                    pos += width
                fields.append(
                    FieldArray(
                        name=name,
                        association=current_assoc,
                        tensor_rank=rank,
                        dtype=dtype,
                        values=tuple(vecs),
                    )
                )

            else:
                raise ValidationError(
                    f"Unsupported or unexpected VTK keyword: {kw!r}.",
                    code="unsupported_vtk_keyword",
                )

        if not points or not raw_cells or len(cell_types_raw) != len(raw_cells):
            raise ValidationError(
                "VTK file must contain POINTS, CELLS, and matching CELL_TYPES.",
                code="incomplete_vtk_mesh",
            )

        cells: list[MeshCell] = []
        max_dim = 1
        for cid, (conn, vtk_type) in enumerate(zip(raw_cells, cell_types_raw, strict=True)):
            cell_type = VTK_TO_CELL_TYPE.get(vtk_type)
            if cell_type is None:
                raise ValidationError(
                    f"Unsupported VTK cell type ID: {vtk_type}.",
                    code="unsupported_cell_type",
                )
            spec = CELL_TOPOLOGY_SPECS[cell_type]
            if len(conn) != spec.vertex_count:
                raise ValidationError(
                    f"VTK cell {cid} ({cell_type.value}) has {len(conn)} vertices, "
                    f"expected {spec.vertex_count}.",
                    code="invalid_connectivity_length",
                )
            max_dim = max(max_dim, spec.topological_dimension)
            cells.append(MeshCell(cell_id=cid, cell_type=cell_type, connectivity=conn))

        return Mesh(
            geometry=MeshGeometry(spatial_dimension=3, points=tuple(points), dtype=point_dtype),
            topology=MeshTopology(cells=tuple(cells), topological_dimension=max_dim),
            metadata=MeshMetadata(
                format_id="vtk-legacy-ascii",
                format_version="4.2",
                checksum=Checksum(algorithm="sha256", digest=digest),
            ),
            fields=FieldDataset(fields=tuple(fields)),
        )

    def write_mesh(self, mesh: Mesh, path: Path) -> None:
        report = validate_mesh(mesh)
        if not report.structural_valid:
            raise ValidationError(
                f"Cannot write structurally invalid mesh to VTK: {report.errors}",
                code="invalid_mesh",
            )

        point_id_to_idx = {pt.point_id: idx for idx, pt in enumerate(mesh.geometry.points)}
        vtk_pt_dtype = _DTYPE_TO_VTK.get(mesh.geometry.dtype, "double")

        out: list[str] = [
            "# vtk DataFile Version 4.2",
            "UEAB Export",
            "ASCII",
            "DATASET UNSTRUCTURED_GRID",
            f"POINTS {len(mesh.geometry.points)} {vtk_pt_dtype}",
        ]
        for pt in mesh.geometry.points:
            x, y = pt.coordinates[0], pt.coordinates[1]
            z = pt.coordinates[2] if mesh.geometry.spatial_dimension == 3 else 0.0
            out.append(f"{x!r} {y!r} {z!r}")

        total_ints = sum(1 + len(c.connectivity) for c in mesh.topology.cells)
        out.append(f"CELLS {len(mesh.topology.cells)} {total_ints}")
        for cell in mesh.topology.cells:
            mapped = " ".join(str(point_id_to_idx[pid]) for pid in cell.connectivity)
            out.append(f"{len(cell.connectivity)} {mapped}")

        out.append(f"CELL_TYPES {len(mesh.topology.cells)}")
        for cell in mesh.topology.cells:
            out.append(str(CELL_TOPOLOGY_SPECS[cell.cell_type].vtk_legacy_type))

        point_fields = [f for f in mesh.fields.fields if f.association == FieldAssociation.POINT]
        cell_fields = [f for f in mesh.fields.fields if f.association == FieldAssociation.CELL]

        if point_fields:
            out.append(f"POINT_DATA {len(mesh.geometry.points)}")
            for fld in point_fields:
                _append_vtk_field(out, fld)

        if cell_fields:
            out.append(f"CELL_DATA {len(mesh.topology.cells)}")
            for fld in cell_fields:
                _append_vtk_field(out, fld)

        atomic_write_bytes(path, ("\n".join(out) + "\n").encode("ascii"))

    def _mesh_to_record(self, mesh: Mesh, *, include_data: bool = False) -> ArtifactRecord:
        primary_type = mesh.topology.cells[0].cell_type.value if mesh.topology.cells else "empty"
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
            format_id="vtk-legacy-ascii",
            format_version="4.2",
            checksum=mesh.metadata.checksum,
            extensions={"primary_cell_type": primary_type},
        )
        return ArtifactRecord(metadata=meta, descriptor=desc, data=mesh if include_data else None)


def _append_vtk_field(out: list[str], fld: FieldArray) -> None:
    vtk_dtype = _DTYPE_TO_VTK.get(fld.dtype, "double")
    if fld.tensor_rank == 0:
        out.append(f"SCALARS {fld.name} {vtk_dtype} 1")
        out.append("LOOKUP_TABLE default")
        for val in fld.values:
            out.append(f"{val!r}")
    elif fld.tensor_rank == 1:
        out.append(f"VECTORS {fld.name} {vtk_dtype}")
        for vec in fld.values:
            assert isinstance(vec, tuple)
            out.append(" ".join(repr(c) for c in vec))
    else:
        out.append(f"TENSORS {fld.name} {vtk_dtype}")
        for mat in fld.values:
            assert isinstance(mat, tuple)
            out.append(" ".join(repr(c) for c in mat))
