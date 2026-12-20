"""Secure VTK XML UnstructuredGrid (.vtu) ASCII adapter for UEAB Phase 6."""

from __future__ import annotations

import math
import xml.parsers.expat as expat
from dataclasses import dataclass, field
from pathlib import Path
from xml.sax.saxutils import escape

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
_DEFAULT_MAX_XML_ELEMENTS = 10_000
_DEFAULT_MAX_XML_ATTRS = 64
_DEFAULT_MAX_TOKEN_LEN = 128

_VTU_DTYPE_MAP: dict[str, str] = {
    "Float32": "float32",
    "Float64": "float64",
    "Int32": "int32",
    "Int64": "int64",
    "UInt8": "uint8",
}
_DTYPE_TO_VTU: dict[str, str] = {
    "float32": "Float32",
    "float64": "Float64",
    "int32": "Int32",
    "int64": "Int64",
    "uint8": "UInt8",
}


@dataclass(slots=True)
class _XMLNode:
    tag: str
    attrs: dict[str, str]
    text_chunks: list[str] = field(default_factory=list)
    children: list[_XMLNode] = field(default_factory=list)


def _parse_bounded_xml(raw_bytes: bytes, *, limits: SafetyLimits) -> _XMLNode:
    """Parse XML with expat while blocking DTDs, entities, and resource exhaustion."""
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValidationError(
            f"VTU XML is not valid UTF-8: {exc}", code="invalid_vtu_encoding"
        ) from exc

    upper_head = text[:4096].upper()
    if "<!DOCTYPE" in upper_head or "<!ENTITY" in upper_head:
        raise SecurityError(
            "DTD and entity declarations are forbidden in untrusted VTU XML.",
            code="unsafe_xml_construct",
        )

    parser = expat.ParserCreate()
    stack: list[_XMLNode] = []
    root_node: _XMLNode | None = None
    element_count = 0

    def _reject_dtd(*_args: object) -> None:
        raise SecurityError(
            "DTD/entity constructs are forbidden in VTU XML.", code="unsafe_xml_construct"
        )

    def _start_elem(name: str, attrs: dict[str, str]) -> None:
        nonlocal element_count, root_node
        element_count += 1
        if element_count > _DEFAULT_MAX_XML_ELEMENTS:
            raise SecurityError("VTU XML element count exceeded limit.", code="xml_element_limit")
        if len(stack) + 1 > limits.max_json_depth:
            raise SecurityError("VTU XML nesting depth exceeded limit.", code="xml_depth_limit")
        if len(attrs) > _DEFAULT_MAX_XML_ATTRS:
            raise SecurityError("VTU XML attribute count exceeded limit.", code="xml_attr_limit")
        for k, v in attrs.items():
            if len(k) > limits.max_string_length or len(v) > limits.max_string_length:
                raise SecurityError(
                    "VTU XML attribute exceeds max_string_length.", code="string_too_large"
                )
        node = _XMLNode(tag=name, attrs=dict(attrs))
        if stack:
            stack[-1].children.append(node)
        else:
            root_node = node
        stack.append(node)

    def _end_elem(_name: str) -> None:
        if stack:
            stack.pop()

    def _char_data(data: str) -> None:
        if stack:
            stack[-1].text_chunks.append(data)

    parser.StartDoctypeDeclHandler = _reject_dtd
    parser.EntityDeclHandler = _reject_dtd
    parser.UnparsedEntityDeclHandler = _reject_dtd
    parser.ExternalEntityRefHandler = lambda *_a: 0
    parser.StartElementHandler = _start_elem
    parser.EndElementHandler = _end_elem
    parser.CharacterDataHandler = _char_data

    try:
        parser.Parse(text, True)
    except SecurityError:
        raise
    except expat.ExpatError as exc:
        raise ValidationError(f"Malformed VTU XML: {exc}", code="malformed_vtu_xml") from exc

    if root_node is None:
        raise ValidationError("Empty VTU XML document.", code="malformed_vtu_xml")
    return root_node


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


def _check_data_array_format(node: _XMLNode) -> None:
    fmt = node.attrs.get("format", "ascii").lower()
    if fmt != "ascii":
        raise ValidationError(
            f"Unsupported VTU DataArray format {fmt!r}; only 'ascii' is supported in v0.6.0.",
            code="unsupported_vtu_format",
        )


class VTUAdapter:
    """Adapter for a safe, documented ASCII subset of VTK XML UnstructuredGrid (.vtu)."""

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
            format_id="vtk-xml-vtu",
            format_version="0.1",
            extensions=(".vtu",),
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
        if path.suffix.lower() != ".vtu":
            return False
        if head_bytes is not None:
            return b"<VTKFile" in head_bytes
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
        return ValidationReport(
            status=ValidationStatus.VERIFIED if mesh_report.is_valid else ValidationStatus.INVALID,
            is_valid=mesh_report.is_valid,
            content_verified=mesh_report.is_valid,
            warnings=mesh_report.warnings,
            errors=mesh_report.errors,
        )

    def read(self, path: Path) -> ArtifactRecord:
        mesh = self.read_mesh(path)
        return self._mesh_to_record(mesh, include_data=True)

    def write(self, record: ArtifactRecord, path: Path) -> None:
        if not isinstance(record.data, Mesh):
            raise ValidationError("VTUAdapter.write requires ArtifactRecord.data to be a Mesh.")
        self.write_mesh(record.data, path)

    def read_mesh(self, path: Path) -> Mesh:
        raw_bytes = read_bounded_bytes(path, limits=self._limits)
        digest = sha256_hex(raw_bytes)
        root = _parse_bounded_xml(raw_bytes, limits=self._limits)

        if root.tag != "VTKFile":
            raise ValidationError(f"Expected <VTKFile>, got <{root.tag}>.", code="invalid_vtu_root")
        if root.attrs.get("type") != "UnstructuredGrid":
            raise ValidationError(
                (
                    f"Unsupported VTKFile type {root.attrs.get('type')!r}; "
                    f"only 'UnstructuredGrid' is supported."
                ),
                code="unsupported_vtu_type",
            )
        if "compressor" in root.attrs:
            raise ValidationError(
                f"Compressed VTU files ({root.attrs['compressor']!r}) are unsupported.",
                code="unsupported_vtu_compression",
            )

        ug_nodes = [c for c in root.children if c.tag == "UnstructuredGrid"]
        if len(ug_nodes) != 1:
            raise ValidationError(
                "VTU must contain exactly one <UnstructuredGrid>.", code="malformed_vtu_xml"
            )
        pieces = [c for c in ug_nodes[0].children if c.tag == "Piece"]
        if len(pieces) != 1:
            raise ValidationError(
                "VTU UnstructuredGrid must contain exactly one <Piece>.", code="malformed_vtu_xml"
            )
        piece = pieces[0]

        n_pts = _parse_int(piece.attrs.get("NumberOfPoints", "-1"))
        n_cells = _parse_int(piece.attrs.get("NumberOfCells", "-1"))
        if n_pts <= 0 or n_pts > self._max_points:
            raise SecurityError(
                f"VTU NumberOfPoints {n_pts} out of bounds.", code="vtu_point_limit"
            )
        if n_cells <= 0 or n_cells > self._max_cells:
            raise SecurityError(
                f"VTU NumberOfCells {n_cells} out of bounds.", code="vtu_cell_limit"
            )

        points_node = next((c for c in piece.children if c.tag == "Points"), None)
        cells_node = next((c for c in piece.children if c.tag == "Cells"), None)
        if points_node is None or cells_node is None:
            raise ValidationError(
                "VTU Piece must contain <Points> and <Cells>.", code="incomplete_vtu"
            )

        pt_arrays = [c for c in points_node.children if c.tag == "DataArray"]
        if len(pt_arrays) != 1:
            raise ValidationError(
                "VTU <Points> must contain one <DataArray>.", code="malformed_vtu_xml"
            )
        pt_arr = pt_arrays[0]
        _check_data_array_format(pt_arr)
        pt_dtype = _VTU_DTYPE_MAP.get(pt_arr.attrs.get("type", "Float64"))
        if pt_dtype not in ("float32", "float64"):
            raise ValidationError(
                "VTU Points dtype must be Float32 or Float64.", code="unsupported_dtype"
            )
        pt_tokens = "".join(pt_arr.text_chunks).split()
        if len(pt_tokens) != n_pts * 3:
            raise ValidationError(
                f"VTU Points token count {len(pt_tokens)} != {n_pts * 3}.",
                code="vtu_points_length_mismatch",
            )
        points = tuple(
            MeshPoint(
                pid,
                (
                    _parse_finite_float(pt_tokens[pid * 3]),
                    _parse_finite_float(pt_tokens[pid * 3 + 1]),
                    _parse_finite_float(pt_tokens[pid * 3 + 2]),
                ),
            )
            for pid in range(n_pts)
        )

        cell_arrays = {c.attrs.get("Name"): c for c in cells_node.children if c.tag == "DataArray"}
        for req in ("connectivity", "offsets", "types"):
            if req not in cell_arrays:
                raise ValidationError(
                    f"VTU <Cells> missing DataArray '{req}'.", code="incomplete_vtu"
                )
            _check_data_array_format(cell_arrays[req])

        conn_vals = [
            _parse_int(t) for t in "".join(cell_arrays["connectivity"].text_chunks).split()
        ]
        offset_vals = [_parse_int(t) for t in "".join(cell_arrays["offsets"].text_chunks).split()]
        type_vals = [_parse_int(t) for t in "".join(cell_arrays["types"].text_chunks).split()]

        if len(offset_vals) != n_cells or len(type_vals) != n_cells:
            raise ValidationError(
                "VTU offsets/types length mismatch with NumberOfCells.", code="vtu_cells_mismatch"
            )

        cells: list[MeshCell] = []
        max_dim = 1
        prev_off = 0
        for cid in range(n_cells):
            end_off = offset_vals[cid]
            if end_off <= prev_off or end_off > len(conn_vals):
                raise ValidationError(
                    f"Invalid VTU cell offset at cell {cid}: {end_off}.", code="invalid_vtu_offsets"
                )
            cell_type = VTK_TO_CELL_TYPE.get(type_vals[cid])
            if cell_type is None:
                raise ValidationError(
                    f"Unsupported VTU cell type {type_vals[cid]}.", code="unsupported_cell_type"
                )
            conn = tuple(conn_vals[prev_off:end_off])
            spec = CELL_TOPOLOGY_SPECS[cell_type]
            if len(conn) != spec.vertex_count:
                raise ValidationError(
                    (
                        f"VTU cell {cid} ({cell_type.value}) has "
                        f"{len(conn)} vertices, expected {spec.vertex_count}."
                    ),
                    code="invalid_connectivity_length",
                )
            max_dim = max(max_dim, spec.topological_dimension)
            cells.append(MeshCell(cell_id=cid, cell_type=cell_type, connectivity=conn))
            prev_off = end_off

        if prev_off != len(conn_vals):
            raise ValidationError(
                "VTU connectivity length does not match final offset.", code="invalid_vtu_offsets"
            )

        fields: list[FieldArray] = []
        for tag_name, assoc, expected_cnt in (
            ("PointData", FieldAssociation.POINT, n_pts),
            ("CellData", FieldAssociation.CELL, n_cells),
        ):
            sec = next((c for c in piece.children if c.tag == tag_name), None)
            if sec is None:
                continue
            for da in sec.children:
                if da.tag != "DataArray":
                    continue
                _check_data_array_format(da)
                name = da.attrs.get("Name", "")
                dtype = _VTU_DTYPE_MAP.get(da.attrs.get("type", "Float64"))
                if dtype is None:
                    raise ValidationError(
                        f"Unsupported VTU field dtype {da.attrs.get('type')!r}.",
                        code="unsupported_dtype",
                    )
                n_comp = _parse_int(da.attrs.get("NumberOfComponents", "1"))
                if n_comp not in (1, 3, 9):
                    raise ValidationError(
                        f"Unsupported VTU NumberOfComponents={n_comp}; expected 1, 3, or 9.",
                        code="invalid_component_count",
                    )
                toks = "".join(da.text_chunks).split()
                if len(toks) != expected_cnt * n_comp:
                    raise ValidationError(
                        f"VTU field '{name}' token count {len(toks)} != {expected_cnt * n_comp}.",
                        code="vtu_field_length_mismatch",
                    )
                if n_comp == 1:
                    vals: tuple[float, ...] | tuple[tuple[float, ...], ...] = tuple(
                        _parse_finite_float(t) for t in toks
                    )
                else:
                    vals = tuple(
                        tuple(_parse_finite_float(toks[i * n_comp + j]) for j in range(n_comp))
                        for i in range(expected_cnt)
                    )
                rank = 0 if n_comp == 1 else (1 if n_comp == 3 else 2)
                fields.append(
                    FieldArray(
                        name=name, association=assoc, tensor_rank=rank, dtype=dtype, values=vals
                    )
                )

        return Mesh(
            geometry=MeshGeometry(spatial_dimension=3, points=points, dtype=pt_dtype),
            topology=MeshTopology(cells=tuple(cells), topological_dimension=max_dim),
            metadata=MeshMetadata(
                format_id="vtk-xml-vtu",
                format_version="0.1",
                checksum=Checksum(algorithm="sha256", digest=digest),
            ),
            fields=FieldDataset(fields=tuple(fields)),
        )

    def write_mesh(self, mesh: Mesh, path: Path) -> None:
        report = validate_mesh(mesh)
        if not report.structural_valid:
            raise ValidationError(
                f"Cannot write structurally invalid mesh to VTU: {report.errors}",
                code="invalid_mesh",
            )

        pid_to_idx = {pt.point_id: idx for idx, pt in enumerate(mesh.geometry.points)}
        vtu_pt_type = _DTYPE_TO_VTU.get(mesh.geometry.dtype, "Float64")
        n_pts = len(mesh.geometry.points)
        n_cells = len(mesh.topology.cells)

        lines: list[str] = [
            '<?xml version="1.0" encoding="utf-8"?>',
            '<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">',
            "  <UnstructuredGrid>",
            f'    <Piece NumberOfPoints="{n_pts}" NumberOfCells="{n_cells}">',
            "      <Points>",
            f'        <DataArray type="{vtu_pt_type}" NumberOfComponents="3" format="ascii">',
        ]
        for pt in mesh.geometry.points:
            x, y = pt.coordinates[0], pt.coordinates[1]
            z = pt.coordinates[2] if mesh.geometry.spatial_dimension == 3 else 0.0
            lines.append(f"          {x!r} {y!r} {z!r}")
        lines.extend(["        </DataArray>", "      </Points>", "      <Cells>"])

        conn_tokens: list[str] = []
        offset_tokens: list[str] = []
        type_tokens: list[str] = []
        running = 0
        for cell in mesh.topology.cells:
            mapped = [str(pid_to_idx[pid]) for pid in cell.connectivity]
            conn_tokens.extend(mapped)
            running += len(mapped)
            offset_tokens.append(str(running))
            type_tokens.append(str(CELL_TOPOLOGY_SPECS[cell.cell_type].vtk_legacy_type))

        lines.append('        <DataArray type="Int64" Name="connectivity" format="ascii">')
        lines.append("          " + " ".join(conn_tokens))
        lines.append("        </DataArray>")
        lines.append('        <DataArray type="Int64" Name="offsets" format="ascii">')
        lines.append("          " + " ".join(offset_tokens))
        lines.append("        </DataArray>")
        lines.append('        <DataArray type="UInt8" Name="types" format="ascii">')
        lines.append("          " + " ".join(type_tokens))
        lines.append("        </DataArray>")
        lines.append("      </Cells>")

        for tag_name, assoc in (
            ("PointData", FieldAssociation.POINT),
            ("CellData", FieldAssociation.CELL),
        ):
            flds = [f for f in mesh.fields.fields if f.association == assoc]
            if not flds:
                continue
            lines.append(f"      <{tag_name}>")
            for fld in flds:
                vtu_t = _DTYPE_TO_VTU.get(fld.dtype, "Float64")
                n_comp = 1 if fld.tensor_rank == 0 else (3 if fld.tensor_rank == 1 else 9)
                lines.append(
                    f'        <DataArray type="{vtu_t}" Name="{escape(fld.name)}" '
                    f'NumberOfComponents="{n_comp}" format="ascii">'
                )
                if n_comp == 1:
                    lines.append("          " + " ".join(repr(v) for v in fld.values))
                else:
                    flat = [repr(c) for vec in fld.values for c in vec]  # type: ignore[union-attr]
                    lines.append("          " + " ".join(flat))
                lines.append("        </DataArray>")
            lines.append(f"      </{tag_name}>")

        lines.extend(["    </Piece>", "  </UnstructuredGrid>", "</VTKFile>"])
        atomic_write_bytes(path, ("\n".join(lines) + "\n").encode("utf-8"))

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
            format_id="vtk-xml-vtu",
            format_version="0.1",
            checksum=mesh.metadata.checksum,
        )
        return ArtifactRecord(metadata=meta, descriptor=desc, data=mesh if include_data else None)
