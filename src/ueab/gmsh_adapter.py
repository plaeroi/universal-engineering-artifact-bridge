"""Gmsh 2.2 ASCII (.msh) adapter for UEAB Phase 3."""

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
    GMSH22_TO_CELL_TYPE,
    FieldArray,
    FieldAssociation,
    FieldDataset,
    Mesh,
    MeshBoundaryGroup,
    MeshCell,
    MeshGeometry,
    MeshMetadata,
    MeshPoint,
    MeshRegion,
    MeshTopology,
    TimeStepMetadata,
)
from ueab.mesh_validation import validate_mesh
from ueab.safety import DEFAULT_LIMITS, SafetyLimits, atomic_write_bytes, read_bounded_bytes
from ueab.serialization import sha256_hex

_DEFAULT_MAX_POINTS = 1_000_000
_DEFAULT_MAX_CELLS = 2_000_000
_DEFAULT_MAX_TOKEN_LEN = 128


def _parse_finite_float(token: str) -> float:
    if len(token) > _DEFAULT_MAX_TOKEN_LEN:
        raise SecurityError("Numeric token exceeds maximum length.", code="token_too_long")
    try:
        val = float(token)
    except ValueError as exc:
        raise ValidationError(
            f"Malformed float token: {token!r}.", code="malformed_number"
        ) from exc
    if not math.isfinite(val):
        raise ValidationError(f"Nonfinite float token: {token!r}.", code="nonfinite_number")
    return val


def _parse_int(token: str) -> int:
    if len(token) > _DEFAULT_MAX_TOKEN_LEN:
        raise SecurityError("Integer token exceeds maximum length.", code="token_too_long")
    try:
        return int(token)
    except ValueError as exc:
        raise ValidationError(
            f"Malformed integer token: {token!r}.", code="malformed_integer"
        ) from exc


class Gmsh22Adapter:
    """Adapter for Gmsh 2.2 ASCII (.msh) linear meshes."""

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
            format_id="gmsh-msh2",
            format_version="2.2",
            extensions=(".msh",),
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
        if path.suffix.lower() != ".msh":
            return False
        if head_bytes is not None:
            return b"$MeshFormat" in head_bytes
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
                "Gmsh22Adapter.write requires ArtifactRecord.data to be a Mesh.",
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
                "Gmsh 2.2 ASCII files must be valid ASCII.",
                code="invalid_gmsh_encoding",
            ) from exc

        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        idx = 0
        format_verified = False
        physical_names: dict[tuple[int, int], str] = {}
        points: list[MeshPoint] = []
        cells: list[MeshCell] = []
        fields: list[FieldArray] = []
        tag_to_cells: dict[tuple[int, int], list[int]] = {}
        max_dim = 1

        while idx < len(lines):
            section = lines[idx]
            idx += 1

            if section == "$MeshFormat":
                if idx + 1 >= len(lines):
                    raise ValidationError("Truncated $MeshFormat section.", code="truncated_gmsh")
                parts = lines[idx].split()
                idx += 1
                if lines[idx] != "$EndMeshFormat":
                    raise ValidationError("Missing $EndMeshFormat.", code="malformed_gmsh")
                idx += 1
                if len(parts) != 3:
                    raise ValidationError("Malformed $MeshFormat header.", code="malformed_gmsh")
                version, file_type = parts[0], parts[1]
                if version != "2.2":
                    raise ValidationError(
                        f"Unsupported Gmsh version {version!r}; only '2.2' is supported.",
                        code="unsupported_gmsh_version",
                    )
                if file_type != "0":
                    raise ValidationError(
                        (
                            "Binary Gmsh files are not supported; "
                            "only ASCII (file_type=0) is supported."
                        ),
                        code="unsupported_gmsh_binary",
                    )
                format_verified = True

            elif section == "$PhysicalNames":
                if idx >= len(lines):
                    raise ValidationError(
                        "Truncated $PhysicalNames section.", code="truncated_gmsh"
                    )
                n_names = _parse_int(lines[idx])
                idx += 1
                if n_names < 0 or idx + n_names >= len(lines):
                    raise ValidationError(
                        "Truncated $PhysicalNames entries.", code="truncated_gmsh"
                    )
                for _ in range(n_names):
                    parts = lines[idx].split(maxsplit=2)
                    idx += 1
                    if len(parts) != 3:
                        raise ValidationError(
                            "Malformed $PhysicalNames line.", code="malformed_gmsh"
                        )
                    dim = _parse_int(parts[0])
                    tag = _parse_int(parts[1])
                    name = parts[2].strip('"')
                    physical_names[(dim, tag)] = name
                if lines[idx] != "$EndPhysicalNames":
                    raise ValidationError("Missing $EndPhysicalNames.", code="malformed_gmsh")
                idx += 1

            elif section == "$Nodes":
                if idx >= len(lines):
                    raise ValidationError("Truncated $Nodes section.", code="truncated_gmsh")
                n_nodes = _parse_int(lines[idx])
                idx += 1
                if n_nodes <= 0 or n_nodes > self._max_points:
                    raise SecurityError(
                        f"Gmsh node count {n_nodes} out of bounds (1..{self._max_points}).",
                        code="gmsh_node_limit",
                    )
                if idx + n_nodes >= len(lines):
                    raise ValidationError("Truncated $Nodes entries.", code="truncated_gmsh")
                for _ in range(n_nodes):
                    parts = lines[idx].split()
                    idx += 1
                    if len(parts) != 4:
                        raise ValidationError("Malformed $Nodes line.", code="malformed_gmsh")
                    pid = _parse_int(parts[0])
                    coords = (
                        _parse_finite_float(parts[1]),
                        _parse_finite_float(parts[2]),
                        _parse_finite_float(parts[3]),
                    )
                    points.append(MeshPoint(point_id=pid, coordinates=coords))
                if lines[idx] != "$EndNodes":
                    raise ValidationError("Missing $EndNodes.", code="malformed_gmsh")
                idx += 1

            elif section == "$Elements":
                if idx >= len(lines):
                    raise ValidationError("Truncated $Elements section.", code="truncated_gmsh")
                n_elems = _parse_int(lines[idx])
                idx += 1
                if n_elems <= 0 or n_elems > self._max_cells:
                    raise SecurityError(
                        f"Gmsh element count {n_elems} out of bounds (1..{self._max_cells}).",
                        code="gmsh_element_limit",
                    )
                if idx + n_elems >= len(lines):
                    raise ValidationError("Truncated $Elements entries.", code="truncated_gmsh")
                for _ in range(n_elems):
                    parts = lines[idx].split()
                    idx += 1
                    if len(parts) < 4:
                        raise ValidationError("Malformed $Elements line.", code="malformed_gmsh")
                    eid = _parse_int(parts[0])
                    etype = _parse_int(parts[1])
                    num_tags = _parse_int(parts[2])
                    if num_tags < 0 or len(parts) < 3 + num_tags:
                        raise ValidationError("Malformed Gmsh element tags.", code="malformed_gmsh")
                    cell_type = GMSH22_TO_CELL_TYPE.get(etype)
                    if cell_type is None:
                        raise ValidationError(
                            f"Unsupported Gmsh element type {etype} (higher-order or unknown "
                            "elements are rejected rather than truncated).",
                            code="unsupported_cell_type",
                        )
                    spec = CELL_TOPOLOGY_SPECS[cell_type]
                    conn_tokens = parts[3 + num_tags :]
                    if len(conn_tokens) != spec.vertex_count:
                        raise ValidationError(
                            f"Gmsh element {eid} ({cell_type.value}) has {len(conn_tokens)} "
                            f"nodes, expected {spec.vertex_count}.",
                            code="invalid_connectivity_length",
                        )
                    raw_phys = _parse_int(parts[3]) if num_tags >= 1 else 0
                    phys_tag = raw_phys if raw_phys != 0 else None
                    conn = tuple(_parse_int(tok) for tok in conn_tokens)
                    max_dim = max(max_dim, spec.topological_dimension)
                    cells.append(
                        MeshCell(
                            cell_id=eid,
                            cell_type=cell_type,
                            connectivity=conn,
                            region_tag=phys_tag,
                        )
                    )
                    if phys_tag is not None:
                        tag_to_cells.setdefault((spec.topological_dimension, phys_tag), []).append(
                            eid
                        )
                if lines[idx] != "$EndElements":
                    raise ValidationError("Missing $EndElements.", code="malformed_gmsh")
                idx += 1

            elif section in ("$NodeData", "$ElementData"):
                end_marker = "$EndNodeData" if section == "$NodeData" else "$EndElementData"
                assoc = FieldAssociation.POINT if section == "$NodeData" else FieldAssociation.CELL
                if not points or not cells:
                    raise ValidationError(
                        f"{section} must appear after $Nodes and $Elements.",
                        code="gmsh_field_before_mesh",
                    )
                fld, idx = _parse_gmsh_field_section(
                    lines,
                    idx,
                    end_marker=end_marker,
                    association=assoc,
                    point_ids=[pt.point_id for pt in points],
                    cell_ids=[c.cell_id for c in cells],
                )
                fields.append(fld)

            else:
                raise ValidationError(
                    f"Unsupported Gmsh section {section!r}.",
                    code="unsupported_gmsh_section",
                )

        if not format_verified or not points or not cells:
            raise ValidationError(
                "Gmsh 2.2 file must include $MeshFormat, $Nodes, and $Elements.",
                code="incomplete_gmsh_mesh",
            )

        boundary_groups: list[MeshBoundaryGroup] = []
        regions: list[MeshRegion] = []
        for (dim, tag), cids in sorted(tag_to_cells.items()):
            name = physical_names.get((dim, tag), f"physical_{dim}_{tag}")
            if dim < max_dim:
                boundary_groups.append(
                    MeshBoundaryGroup(
                        group_id=tag,
                        name=name,
                        dimension=dim,
                        cell_ids=tuple(cids),
                        physical_tag=tag,
                    )
                )
            else:
                regions.append(
                    MeshRegion(
                        region_id=tag,
                        name=name,
                        dimension=dim,
                        cell_ids=tuple(cids),
                        physical_tag=tag,
                    )
                )

        return Mesh(
            geometry=MeshGeometry(spatial_dimension=3, points=tuple(points), dtype="float64"),
            topology=MeshTopology(cells=tuple(cells), topological_dimension=max_dim),
            metadata=MeshMetadata(
                format_id="gmsh-msh2",
                format_version="2.2",
                checksum=Checksum(algorithm="sha256", digest=digest),
            ),
            boundary_groups=tuple(boundary_groups),
            regions=tuple(regions),
            fields=FieldDataset(fields=tuple(fields)),
        )

    def write_mesh(self, mesh: Mesh, path: Path) -> None:
        report = validate_mesh(mesh)
        if not report.structural_valid:
            raise ValidationError(
                f"Cannot write structurally invalid mesh to Gmsh 2.2: {report.errors}",
                code="invalid_mesh",
            )

        # Gmsh 2.2 uses positive 1-based IDs cleanly; preserve positive IDs or offset by +1 if
        # 0-based.
        id_offset = 1 if any(pt.point_id == 0 for pt in mesh.geometry.points) else 0
        cell_offset = 1 if any(c.cell_id == 0 for c in mesh.topology.cells) else 0

        out: list[str] = ["$MeshFormat", "2.2 0 8", "$EndMeshFormat"]

        phys_entries: list[tuple[int, int, str]] = []
        for grp in mesh.boundary_groups:
            tag = grp.physical_tag if grp.physical_tag is not None else grp.group_id
            phys_entries.append((grp.dimension, tag, grp.name))
        for reg in mesh.regions:
            tag = reg.physical_tag if reg.physical_tag is not None else reg.region_id
            phys_entries.append((reg.dimension, tag, reg.name))
        if phys_entries:
            out.append("$PhysicalNames")
            out.append(str(len(phys_entries)))
            for dim, tag, name in phys_entries:
                out.append(f'{dim} {tag} "{name}"')
            out.append("$EndPhysicalNames")

        out.append("$Nodes")
        out.append(str(len(mesh.geometry.points)))
        for pt in mesh.geometry.points:
            x, y = pt.coordinates[0], pt.coordinates[1]
            z = pt.coordinates[2] if mesh.geometry.spatial_dimension == 3 else 0.0
            out.append(f"{pt.point_id + id_offset} {x!r} {y!r} {z!r}")
        out.append("$EndNodes")

        out.append("$Elements")
        out.append(str(len(mesh.topology.cells)))
        for cell in mesh.topology.cells:
            gmsh_type = CELL_TOPOLOGY_SPECS[cell.cell_type].gmsh22_type
            phys = cell.region_tag if cell.region_tag is not None else 0
            nodes_str = " ".join(str(pid + id_offset) for pid in cell.connectivity)
            out.append(f"{cell.cell_id + cell_offset} {gmsh_type} 2 {phys} {phys} {nodes_str}")
        out.append("$EndElements")

        for fld in mesh.fields.fields:
            is_point = fld.association == FieldAssociation.POINT
            sec = "$NodeData" if is_point else "$ElementData"
            end_sec = "$EndNodeData" if is_point else "$EndElementData"
            num_comp = 1 if fld.tensor_rank == 0 else (3 if fld.tensor_rank == 1 else 9)
            step_idx = fld.time_step.step_index if fld.time_step is not None else 0
            time_val = (
                fld.time_step.time_value
                if fld.time_step is not None and fld.time_step.time_value is not None
                else 0.0
            )
            entities = (
                [pt.point_id + id_offset for pt in mesh.geometry.points]
                if is_point
                else [c.cell_id + cell_offset for c in mesh.topology.cells]
            )
            out.extend(
                [
                    sec,
                    "1",
                    f'"{fld.name}"',
                    "1",
                    repr(time_val),
                    "3",
                    str(step_idx),
                    str(num_comp),
                    str(len(entities)),
                ]
            )
            for eid, val in zip(entities, fld.values, strict=True):
                if num_comp == 1:
                    out.append(f"{eid} {val!r}")
                else:
                    assert isinstance(val, tuple)
                    vals_str = " ".join(repr(c) for c in val)
                    out.append(f"{eid} {vals_str}")
            out.append(end_sec)

        atomic_write_bytes(path, ("\n".join(out) + "\n").encode("ascii"))

    def _mesh_to_record(self, mesh: Mesh, *, include_data: bool = False) -> ArtifactRecord:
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
            format_id="gmsh-msh2",
            format_version="2.2",
            checksum=mesh.metadata.checksum,
        )
        return ArtifactRecord(metadata=meta, descriptor=desc, data=mesh if include_data else None)


def _parse_gmsh_field_section(
    lines: list[str],
    idx: int,
    *,
    end_marker: str,
    association: FieldAssociation,
    point_ids: list[int],
    cell_ids: list[int],
) -> tuple[FieldArray, int]:
    if idx >= len(lines):
        raise ValidationError("Truncated Gmsh field string tags.", code="truncated_gmsh")
    n_str = _parse_int(lines[idx])
    idx += 1
    if n_str < 1 or idx + n_str >= len(lines):
        raise ValidationError("Invalid Gmsh field string tags.", code="malformed_gmsh")
    str_tags = [lines[idx + i].strip('"') for i in range(n_str)]
    idx += n_str
    field_name = str_tags[0]

    n_real = _parse_int(lines[idx])
    idx += 1
    if n_real < 1 or idx + n_real >= len(lines):
        raise ValidationError("Invalid Gmsh field real tags.", code="malformed_gmsh")
    time_value = _parse_finite_float(lines[idx])
    idx += n_real

    n_int = _parse_int(lines[idx])
    idx += 1
    if n_int < 3 or idx + n_int >= len(lines):
        raise ValidationError("Invalid Gmsh field integer tags.", code="malformed_gmsh")
    int_tags = [_parse_int(lines[idx + i]) for i in range(n_int)]
    idx += n_int

    step_index, num_comp, num_entities = int_tags[0], int_tags[1], int_tags[2]
    if n_int >= 4 and int_tags[3] != 0:
        raise ValidationError(
            "Partitioned Gmsh field datasets are not supported.",
            code="unsupported_gmsh_partitioned_field",
        )
    if num_comp not in (1, 3, 9):
        raise ValidationError(
            f"Unsupported Gmsh field component count {num_comp}; expected 1, 3, or 9.",
            code="invalid_component_count",
        )

    id_list = point_ids if association == FieldAssociation.POINT else cell_ids
    id_to_pos = {eid: pos for pos, eid in enumerate(id_list)}
    if num_entities != len(id_list):
        raise ValidationError(
            f"Sparse Gmsh field '{field_name}' ({num_entities} entities) does not match "
            f"mesh count ({len(id_list)}).",
            code="sparse_gmsh_field",
        )

    if idx + num_entities >= len(lines):
        raise ValidationError(
            f"Truncated Gmsh field '{field_name}' entries.", code="truncated_gmsh"
        )

    ordered_vals: list[float | tuple[float, ...] | None] = [None] * len(id_list)
    seen_ids: set[int] = set()
    for _ in range(num_entities):
        parts = lines[idx].split()
        idx += 1
        if len(parts) != 1 + num_comp:
            raise ValidationError(
                f"Malformed entry in Gmsh field '{field_name}': expected {1 + num_comp} tokens.",
                code="malformed_gmsh",
            )
        eid = _parse_int(parts[0])
        if eid in seen_ids:
            raise ValidationError(
                f"Duplicate entity ID {eid} in Gmsh field '{field_name}'.",
                code="duplicate_entity_id",
            )
        pos = id_to_pos.get(eid)
        if pos is None:
            raise ValidationError(
                f"Gmsh field '{field_name}' references missing entity ID {eid}.",
                code="missing_entity_id",
            )
        seen_ids.add(eid)
        nums = tuple(_parse_finite_float(tok) for tok in parts[1:])
        ordered_vals[pos] = nums[0] if num_comp == 1 else nums

    if lines[idx] != end_marker:
        raise ValidationError(f"Missing {end_marker}.", code="malformed_gmsh")
    idx += 1

    tensor_rank = 0 if num_comp == 1 else (1 if num_comp == 3 else 2)
    final_vals = tuple(v for v in ordered_vals if v is not None)
    return (
        FieldArray(
            name=field_name,
            association=association,
            tensor_rank=tensor_rank,
            dtype="float64",
            values=final_vals,  # type: ignore[arg-type]
            time_step=TimeStepMetadata(
                step_index=step_index, time_value=time_value, time_unit=None
            ),
        ),
        idx,
    )
