"""Mesh conversion planning, transactional execution, equivalence verification, and SDK helpers."""

from __future__ import annotations

import math
import os
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from ueab._enums import StringEnum
from ueab.contracts import CoordinateReference, UnitSpec
from ueab.exceptions import IntegrityError, UnsupportedConversionError, UnsupportedFormatError
from ueab.gmsh_adapter import Gmsh22Adapter
from ueab.hdf5_adapter import HDF5Adapter
from ueab.mesh_contracts import Mesh, MeshGeometry, MeshQualityReport, MeshValidationReport
from ueab.mesh_jacobian import MeshJacobianReport, analyze_mesh_jacobians
from ueab.mesh_quality import analyze_mesh_quality
from ueab.mesh_validation import validate_mesh
from ueab.planning import UserDecision
from ueab.safety import validate_safe_path
from ueab.serialization import sha256_hex
from ueab.sidecar import (
    ArtifactSidecar,
    default_sidecar_path,
    inspect_sidecar,
    publish_coupled_artifact_and_sidecar,
    verify_sidecar,
)
from ueab.vtk_adapter import VTKLegacyAdapter
from ueab.vtu_adapter import VTUAdapter

_SUPPORTED_MESH_FORMATS = frozenset(
    {"ueab-mesh", "vtk-legacy-ascii", "vtk-xml-vtu", "gmsh-msh2", "hdf5"}
)
_UEAB_VERSION = "0.6.0"


class EquivalenceClass(StringEnum):
    """Classification of differences in scientific equivalence verification."""

    EXACT_MATCH = "exact_match"
    NUMERIC_WITHIN_TOLERANCE = "numeric_within_tolerance"
    REPRESENTATION_ONLY = "representation_only"
    APPROVED_LOSS = "approved_loss"
    UNAPPROVED_LOSS = "unapproved_loss"
    VERIFICATION_FAILURE = "verification_failure"
    UNSUPPORTED_VERIFICATION = "unsupported_verification"


@dataclass(frozen=True, slots=True)
class EquivalenceFinding:
    """Single classified comparison result for an aspect of two meshes."""

    aspect: str
    classification: EquivalenceClass
    detail: str


@dataclass(frozen=True, slots=True)
class MeshConversionPlan:
    """Explicit conversion plan for computational meshes and scientific fields."""

    source_format: str
    destination_format: str
    geometry_preserved: bool
    connectivity_preserved: bool
    cell_ordering_changed: bool
    fields_preserved: bool
    boundary_regions_preserved: bool
    identifiers_preserved: bool
    units_preserved: bool
    coordinate_frame_preserved: bool
    dimensionality_preserved: bool
    unsupported_attributes: tuple[str, ...]
    required_approvals: tuple[UserDecision, ...]
    can_proceed: bool


@dataclass(frozen=True, slots=True)
class ConversionLossManifest:
    """Structured audit report of preserved, modified, and dropped attributes."""

    source_format: str
    source_version: str
    destination_format: str
    destination_version: str
    source_sha256: str | None
    destination_sha256: str | None
    preserved_attributes: tuple[str, ...]
    modified_attributes: tuple[str, ...]
    dropped_attributes: tuple[str, ...]
    required_approvals: tuple[str, ...]
    granted_approvals: tuple[str, ...]
    tolerance_policy: dict[str, float]
    verification_equivalent: bool
    timestamp_utc: str
    ueab_version: str = _UEAB_VERSION


@dataclass(frozen=True, slots=True)
class MeshEquivalenceReport:
    """Scientific equivalence report distinguishing exact, tolerance, and loss classes."""

    is_equivalent: bool
    exact_coordinates: bool
    coordinates_within_tolerance: bool
    connectivity_match: bool
    cell_types_match: bool
    orientation_match: bool
    fields_match: bool
    units_match: bool
    coordinate_frame_match: bool
    physical_groups_match: bool
    differences: tuple[str, ...] = ()
    findings: tuple[EquivalenceFinding, ...] = ()


@dataclass(frozen=True, slots=True)
class MeshConversionResult:
    """Result of a transactionally executed mesh conversion."""

    plan: MeshConversionPlan
    output_path: Path
    source_mesh: Mesh
    output_mesh: Mesh
    validation_report: MeshValidationReport
    equivalence_report: MeshEquivalenceReport
    loss_manifest: ConversionLossManifest
    sidecar_path: Path | None = None


def _get_mesh_adapter(
    path: Path,
    format_id: str | None = None,
) -> VTKLegacyAdapter | VTUAdapter | Gmsh22Adapter | HDF5Adapter:
    if format_id is not None:
        norm = format_id.strip().lower()
        if norm == "vtk-legacy-ascii":
            return VTKLegacyAdapter()
        if norm == "vtk-xml-vtu":
            return VTUAdapter()
        if norm == "gmsh-msh2":
            return Gmsh22Adapter()
        if norm == "hdf5":
            return HDF5Adapter()
        raise UnsupportedFormatError(
            (
                f"Unsupported mesh format '{format_id}'. Supported: "
                f"vtk-legacy-ascii, vtk-xml-vtu, gmsh-msh2, hdf5."
            ),
            code="unsupported_format",
        )
    ext = path.suffix.lower()
    if ext == ".vtk":
        return VTKLegacyAdapter()
    if ext == ".vtu":
        return VTUAdapter()
    if ext == ".msh":
        return Gmsh22Adapter()
    if ext in (".h5", ".hdf5"):
        return HDF5Adapter()
    raise UnsupportedFormatError(
        (
            f"Cannot detect mesh format for '{path.name}'. "
            f"Supported extensions: .vtk, .vtu, .msh, .h5, .hdf5."
        ),
        code="unsupported_format",
    )


def _verify_and_read_sidecar(mesh_path: Path) -> ArtifactSidecar | None:
    sc_path = default_sidecar_path(mesh_path)
    if not sc_path.exists():
        return None
    sc_rep = verify_sidecar(mesh_path, sc_path)
    if not sc_rep.is_valid:
        raise IntegrityError(
            f"Sidecar verification failed for '{mesh_path.name}': {sc_rep.errors}",
            code="stale_sidecar",
        )
    return inspect_sidecar(sc_path)


def _apply_verified_sidecar(mesh: Mesh, sc: ArtifactSidecar | None) -> tuple[Mesh, bool]:
    if sc is None:
        return mesh, False
    unit = (
        UnitSpec(**sc.coordinate_unit)
        if sc.coordinate_unit is not None and mesh.geometry.coordinate_unit is None
        else mesh.geometry.coordinate_unit
    )
    crs = (
        CoordinateReference(
            frame_id=sc.coordinate_reference["frame_id"],
            dimensions=tuple(sc.coordinate_reference.get("dimensions", ())),
            crs_authority=sc.coordinate_reference.get("crs_authority"),
            verified=bool(sc.coordinate_reference.get("verified", False)),
            handedness=sc.coordinate_reference.get("handedness"),
            origin_description=sc.coordinate_reference.get("origin_description"),
        )
        if sc.coordinate_reference is not None and mesh.geometry.coordinate_reference is None
        else mesh.geometry.coordinate_reference
    )
    enriched = Mesh(
        geometry=MeshGeometry(
            spatial_dimension=sc.spatial_dimension or mesh.geometry.spatial_dimension,
            points=mesh.geometry.points,
            coordinate_unit=unit,
            coordinate_reference=crs,
            dtype=mesh.geometry.dtype,
        ),
        topology=mesh.topology,
        metadata=mesh.metadata,
        boundary_groups=mesh.boundary_groups,
        regions=mesh.regions,
        fields=mesh.fields,
    )
    return enriched, True


def compare_mesh_files(
    path_a: str | Path,
    path_b: str | Path,
    *,
    atol: float = 1e-9,
    rtol: float = 1e-9,
    sidecar_aware: bool = False,
) -> MeshEquivalenceReport:
    """Compare two mesh files, optionally verifying and incorporating sidecar metadata."""
    safe_a = validate_safe_path(path_a, must_exist=True)
    safe_b = validate_safe_path(path_b, must_exist=True)

    sc_a = _verify_and_read_sidecar(safe_a) if sidecar_aware else None
    sc_b = _verify_and_read_sidecar(safe_b) if sidecar_aware else None

    mesh_a = load_mesh(safe_a)
    mesh_b = load_mesh(safe_b)

    mesh_a, used_sc_a = _apply_verified_sidecar(mesh_a, sc_a)
    mesh_b, used_sc_b = _apply_verified_sidecar(mesh_b, sc_b)

    rep = verify_mesh_equivalence(mesh_a, mesh_b, atol=atol, rtol=rtol)
    if sidecar_aware and (used_sc_a or used_sc_b):
        extra = EquivalenceFinding(
            "sidecar_metadata",
            EquivalenceClass.REPRESENTATION_ONLY,
            f"Evaluated with verified sidecar metadata (a={used_sc_a}, b={used_sc_b}).",
        )
        return MeshEquivalenceReport(
            is_equivalent=rep.is_equivalent,
            exact_coordinates=rep.exact_coordinates,
            coordinates_within_tolerance=rep.coordinates_within_tolerance,
            connectivity_match=rep.connectivity_match,
            cell_types_match=rep.cell_types_match,
            orientation_match=rep.orientation_match,
            fields_match=rep.fields_match,
            units_match=rep.units_match,
            coordinate_frame_match=rep.coordinate_frame_match,
            physical_groups_match=rep.physical_groups_match,
            differences=rep.differences,
            findings=(*rep.findings, extra),
        )
    return rep


def load_mesh(path: str | Path, *, format_id: str | None = None) -> Mesh:
    """SDK helper: load a supported mesh file into the typed Mesh contract."""
    safe_path = validate_safe_path(path, must_exist=True)
    adapter = _get_mesh_adapter(safe_path, format_id)
    return adapter.read_mesh(safe_path)


def validate_mesh_file(path: str | Path, *, format_id: str | None = None) -> MeshValidationReport:
    """SDK helper: load and validate a mesh file across all 4 validation axes."""
    mesh = load_mesh(path, format_id=format_id)
    return validate_mesh(mesh, file_integrity_verified=True)


def analyze_mesh_quality_file(
    path: str | Path, *, format_id: str | None = None
) -> MeshQualityReport:
    """SDK helper: compute geometric quality metrics for a supported mesh file."""
    mesh = load_mesh(path, format_id=format_id)
    report = validate_mesh(mesh, file_integrity_verified=True)
    if not report.structural_valid:
        raise UnsupportedConversionError(
            f"Cannot analyze quality of structurally invalid mesh: {report.errors}",
            code="invalid_mesh",
        )
    return analyze_mesh_quality(mesh)


def analyze_mesh_jacobians_file(
    path: str | Path, *, format_id: str | None = None
) -> MeshJacobianReport:
    """SDK helper: compute isoparametric Jacobian diagnostics for a supported mesh file."""
    mesh = load_mesh(path, format_id=format_id)
    report = validate_mesh(mesh, file_integrity_verified=True)
    if not report.structural_valid:
        raise UnsupportedConversionError(
            f"Cannot analyze Jacobians of structurally invalid mesh: {report.errors}",
            code="invalid_mesh",
        )
    return analyze_mesh_jacobians(mesh)


def plan_mesh_conversion(
    mesh: Mesh,
    source_format: str,
    destination_format: str,
) -> MeshConversionPlan:
    """Plan a mesh conversion and disclose every potential metadata, dimensionality, or field
    loss.
    """
    if source_format not in _SUPPORTED_MESH_FORMATS:
        raise UnsupportedConversionError(
            f"Unsupported source mesh format: {source_format!r}.",
            code="unsupported_format",
        )
    if destination_format not in _SUPPORTED_MESH_FORMATS:
        raise UnsupportedConversionError(
            f"Unsupported destination mesh format: {destination_format!r}.",
            code="unsupported_format",
        )

    unsupported: list[str] = []
    approvals: list[UserDecision] = []

    fields_preserved = True
    if destination_format == "gmsh-msh2" and any(
        f.unit is not None or f.components for f in mesh.fields.fields
    ):
        # Gmsh 2.2 NodeData/ElementData stores numeric values & time tags, not UEAB
        # units/component names.
        unsupported.append("field_units_and_component_names")
        approvals.append(
            UserDecision(
                decision_id="approve_metadata_loss",
                prompt="Gmsh 2.2 export drops field unit and component-name metadata. Approve?",
                options=("approve", "abort"),
            )
        )

    boundary_regions_preserved = True
    if destination_format in ("vtk-legacy-ascii", "vtk-xml-vtu") and (
        mesh.boundary_groups or mesh.regions
    ):
        boundary_regions_preserved = False
        unsupported.append("boundary_groups_and_regions")
        approvals.append(
            UserDecision(
                decision_id="approve_physical_group_drop",
                prompt=(
                    f"{destination_format} export will drop boundary groups and regions. Approve?"
                ),
                options=("approve", "abort"),
            )
        )

    identifiers_preserved = True
    expected_vtk_pids = tuple(range(len(mesh.geometry.points)))
    actual_pids = tuple(pt.point_id for pt in mesh.geometry.points)
    if (
        destination_format in ("vtk-legacy-ascii", "vtk-xml-vtu")
        and actual_pids != expected_vtk_pids
    ):
        identifiers_preserved = False
        approvals.append(
            UserDecision(
                decision_id="approve_id_renumbering",
                prompt=(
                    f"{destination_format} renumbers point/cell IDs to 0-based indices. Approve?"
                ),
                options=("approve", "abort"),
            )
        )
    elif destination_format == "gmsh-msh2" and any(pt.point_id == 0 for pt in mesh.geometry.points):
        identifiers_preserved = False
        approvals.append(
            UserDecision(
                decision_id="approve_id_renumbering",
                prompt="Gmsh 2.2 offsets 0-based IDs to 1-based IDs. Approve?",
                options=("approve", "abort"),
            )
        )

    dimensionality_preserved = True
    if mesh.geometry.spatial_dimension == 2 and destination_format in (
        "vtk-legacy-ascii",
        "vtk-xml-vtu",
        "gmsh-msh2",
    ):
        dimensionality_preserved = False
        unsupported.append("spatial_dimension_2d_padded_to_3d")
        approvals.append(
            UserDecision(
                decision_id="approve_dimensionality_padding",
                prompt="Target format stores 3D coordinates (padding 2D z=0.0). Approve?",
                options=("approve", "abort"),
            )
        )

    units_preserved = True
    if mesh.geometry.coordinate_unit is not None and destination_format in (
        "vtk-legacy-ascii",
        "vtk-xml-vtu",
        "gmsh-msh2",
    ):
        units_preserved = False
        unsupported.append("coordinate_unit")
    coordinate_frame_preserved = True
    if mesh.geometry.coordinate_reference is not None and destination_format in (
        "vtk-legacy-ascii",
        "vtk-xml-vtu",
        "gmsh-msh2",
    ):
        coordinate_frame_preserved = False
        unsupported.append("coordinate_reference")
    if (not units_preserved or not coordinate_frame_preserved) and not any(
        d.decision_id == "approve_metadata_loss" for d in approvals
    ):
        approvals.append(
            UserDecision(
                decision_id="approve_metadata_loss",
                prompt="Target format does not store coordinate units or CRS metadata. Approve?",
                options=("approve", "abort"),
            )
        )

    return MeshConversionPlan(
        source_format=source_format,
        destination_format=destination_format,
        geometry_preserved=True,
        connectivity_preserved=True,
        cell_ordering_changed=False,
        fields_preserved=fields_preserved,
        boundary_regions_preserved=boundary_regions_preserved,
        identifiers_preserved=identifiers_preserved,
        units_preserved=units_preserved,
        coordinate_frame_preserved=coordinate_frame_preserved,
        dimensionality_preserved=dimensionality_preserved,
        unsupported_attributes=tuple(unsupported),
        required_approvals=tuple(approvals),
        can_proceed=len(approvals) == 0,
    )


def convert_mesh_file(
    source_path: str | Path,
    destination_path: str | Path,
    *,
    source_format: str | None = None,
    target_format: str | None = None,
    approved_decisions: frozenset[str] = frozenset(),
    atol: float = 1e-9,
    rtol: float = 1e-9,
    with_sidecar: bool = False,
) -> MeshConversionResult:
    """Execute the 12-step transactional mesh conversion pipeline."""
    src_path = validate_safe_path(source_path, must_exist=True)
    dst_path = validate_safe_path(destination_path, must_exist=False)

    src_adapter = _get_mesh_adapter(src_path, source_format)
    dst_adapter = _get_mesh_adapter(dst_path, target_format)

    # 1-2. Verify sidecar (if present & requested), then inspect & validate source.
    src_sc_path = default_sidecar_path(src_path)
    verified_sc: ArtifactSidecar | None = None
    if with_sidecar and src_sc_path.exists():
        sc_rep = verify_sidecar(src_path, src_sc_path)
        if not sc_rep.is_valid:
            raise IntegrityError(
                f"Source sidecar verification failed: {sc_rep.errors}",
                code="stale_sidecar",
            )
        verified_sc = inspect_sidecar(src_sc_path)

    src_mesh = src_adapter.read_mesh(src_path)
    if verified_sc is not None:
        sc = verified_sc
        unit = (
            UnitSpec(**sc.coordinate_unit)
            if sc.coordinate_unit is not None and src_mesh.geometry.coordinate_unit is None
            else src_mesh.geometry.coordinate_unit
        )
        crs = (
            CoordinateReference(
                frame_id=sc.coordinate_reference["frame_id"],
                dimensions=tuple(sc.coordinate_reference.get("dimensions", ())),
                crs_authority=sc.coordinate_reference.get("crs_authority"),
                verified=bool(sc.coordinate_reference.get("verified", False)),
                handedness=sc.coordinate_reference.get("handedness"),
                origin_description=sc.coordinate_reference.get("origin_description"),
            )
            if sc.coordinate_reference is not None
            and src_mesh.geometry.coordinate_reference is None
            else src_mesh.geometry.coordinate_reference
        )
        src_mesh = Mesh(
            geometry=MeshGeometry(
                spatial_dimension=sc.spatial_dimension or src_mesh.geometry.spatial_dimension,
                points=src_mesh.geometry.points,
                coordinate_unit=unit,
                coordinate_reference=crs,
                dtype=src_mesh.geometry.dtype,
            ),
            topology=src_mesh.topology,
            metadata=src_mesh.metadata,
            boundary_groups=src_mesh.boundary_groups,
            regions=src_mesh.regions,
            fields=src_mesh.fields,
        )

    src_val = validate_mesh(src_mesh, file_integrity_verified=True)
    if not src_val.structural_valid:
        raise UnsupportedConversionError(
            f"Source mesh failed structural validation: {src_val.errors}",
            code="preflight_validation_failed",
        )

    # 3-5. Build plan & enforce explicit approvals.
    plan = plan_mesh_conversion(
        src_mesh,
        src_adapter.capabilities.format_id,
        dst_adapter.capabilities.format_id,
    )
    effective_approvals = set(approved_decisions)
    if with_sidecar:
        # Sidecar preserves unit, CRS, and dimensionality metadata alongside the artifact.
        effective_approvals.update({"approve_metadata_loss", "approve_dimensionality_padding"})

    required_ids = tuple(d.decision_id for d in plan.required_approvals)
    missing = [d_id for d_id in required_ids if d_id not in effective_approvals]
    if missing:
        raise UnsupportedConversionError(
            f"Mesh conversion requires explicit approval for: {missing}",
            code="approval_required",
            details={"required_decisions": missing},
        )

    # 6. Write to a sibling temporary destination so existing valid output is never clobbered.
    fd, tmp_name = tempfile.mkstemp(
        prefix=".ueab_mesh_tmp_",
        suffix=dst_path.suffix or ".tmp",
        dir=str(dst_path.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    out_sc_path: Path | None = None

    try:
        dst_adapter.write_mesh(src_mesh, tmp_path)

        # 7-8. Read back and validate the temporary artifact.
        out_mesh = dst_adapter.read_mesh(tmp_path)
        out_val = validate_mesh(out_mesh, file_integrity_verified=True)
        if not out_val.structural_valid:
            raise UnsupportedConversionError(
                f"Post-conversion mesh validation failed: {out_val.errors}",
                code="post_validation_failed",
            )

        # 9. Compare scientific content.
        equiv = verify_mesh_equivalence(
            src_mesh,
            out_mesh,
            atol=atol,
            rtol=rtol,
            approved_losses=frozenset(effective_approvals),
        )
        if not equiv.is_equivalent:
            raise UnsupportedConversionError(
                f"Converted mesh failed scientific equivalence check: {equiv.differences}",
                code="equivalence_failed",
            )

        # 10. Generate conversion loss manifest.
        src_sha = src_mesh.metadata.checksum.digest if src_mesh.metadata.checksum else None
        out_bytes = tmp_path.read_bytes()
        dst_sha = sha256_hex(out_bytes)
        preserved: list[str] = ["geometry", "connectivity", "cell_types"]
        modified: list[str] = []
        dropped: list[str] = []
        if plan.fields_preserved and src_mesh.fields.fields:
            preserved.append("fields")
        if not plan.identifiers_preserved:
            modified.append("entity_identifiers")
        if not plan.dimensionality_preserved:
            modified.append("spatial_dimension_padded_to_3d")
        if not plan.boundary_regions_preserved:
            dropped.append("boundary_groups_and_regions")
        if not plan.units_preserved:
            if with_sidecar:
                preserved.append("coordinate_unit (via sidecar)")
            else:
                dropped.append("coordinate_unit")
        if not plan.coordinate_frame_preserved:
            if with_sidecar:
                preserved.append("coordinate_reference (via sidecar)")
            else:
                dropped.append("coordinate_reference")

        manifest = ConversionLossManifest(
            source_format=src_adapter.capabilities.format_id,
            source_version=src_adapter.capabilities.format_version,
            destination_format=dst_adapter.capabilities.format_id,
            destination_version=dst_adapter.capabilities.format_version,
            source_sha256=src_sha,
            destination_sha256=dst_sha,
            preserved_attributes=tuple(preserved),
            modified_attributes=tuple(modified),
            dropped_attributes=tuple(dropped),
            required_approvals=required_ids,
            granted_approvals=tuple(sorted(effective_approvals & set(required_ids))),
            tolerance_policy={"atol": atol, "rtol": rtol},
            verification_equivalent=equiv.is_equivalent,
            timestamp_utc=datetime.now(UTC).isoformat(),
        )

        # 11. Atomically publish destination (coupled with sidecar if requested).
        if with_sidecar:
            out_sc_path = default_sidecar_path(dst_path)
            publish_coupled_artifact_and_sidecar(
                dst_path,
                out_sc_path,
                out_bytes,
                artifact_format=dst_adapter.capabilities.format_id,
                mesh=src_mesh,
                approved_losses=tuple(sorted(effective_approvals)),
            )
            tmp_path.unlink(missing_ok=True)
        else:
            os.replace(tmp_path, dst_path)
    except Exception:
        # 12. Clean temporary file on any failure.
        tmp_path.unlink(missing_ok=True)
        raise

    return MeshConversionResult(
        plan=plan,
        output_path=dst_path,
        source_mesh=src_mesh,
        output_mesh=out_mesh,
        validation_report=out_val,
        equivalence_report=equiv,
        loss_manifest=manifest,
        sidecar_path=out_sc_path,
    )


def verify_mesh_equivalence(
    mesh_a: Mesh,
    mesh_b: Mesh,
    *,
    atol: float = 1e-9,
    rtol: float = 1e-9,
    approved_losses: frozenset[str] = frozenset(),
) -> MeshEquivalenceReport:
    """Compare two meshes and classify all differences with explicit loss accounting."""
    diffs: list[str] = []
    findings: list[EquivalenceFinding] = []

    pts_a = mesh_a.geometry.points
    pts_b = mesh_b.geometry.points
    exact_coords = True
    tol_coords = True

    if len(pts_a) != len(pts_b):
        exact_coords = False
        tol_coords = False
        msg = f"Point count differs: {len(pts_a)} vs {len(pts_b)}."
        diffs.append(msg)
        findings.append(
            EquivalenceFinding("coordinates", EquivalenceClass.VERIFICATION_FAILURE, msg)
        )
    else:
        for pa, pb in zip(pts_a, pts_b, strict=True):
            coords_a = pa.coordinates if len(pa.coordinates) == 3 else (*pa.coordinates, 0.0)
            coords_b = pb.coordinates if len(pb.coordinates) == 3 else (*pb.coordinates, 0.0)
            if coords_a != coords_b:
                exact_coords = False
            if not all(
                math.isfinite(x)
                and math.isfinite(y)
                and math.isclose(x, y, rel_tol=rtol, abs_tol=atol)
                for x, y in zip(coords_a, coords_b, strict=True)
            ):
                tol_coords = False
                msg = f"Point {pa.point_id} coordinates differ beyond tolerance."
                diffs.append(msg)
                findings.append(
                    EquivalenceFinding("coordinates", EquivalenceClass.VERIFICATION_FAILURE, msg)
                )
                break
        if tol_coords:
            findings.append(
                EquivalenceFinding(
                    "coordinates",
                    EquivalenceClass.EXACT_MATCH
                    if exact_coords
                    else EquivalenceClass.NUMERIC_WITHIN_TOLERANCE,
                    "All coordinates match.",
                )
            )

    cells_a = mesh_a.topology.cells
    cells_b = mesh_b.topology.cells
    conn_match = True
    types_match = True

    if len(cells_a) != len(cells_b):
        conn_match = False
        types_match = False
        msg = f"Cell count differs: {len(cells_a)} vs {len(cells_b)}."
        diffs.append(msg)
        findings.append(EquivalenceFinding("topology", EquivalenceClass.VERIFICATION_FAILURE, msg))
    else:
        idx_map_a = {pt.point_id: i for i, pt in enumerate(pts_a)}
        idx_map_b = {pt.point_id: i for i, pt in enumerate(pts_b)}
        for ca, cb in zip(cells_a, cells_b, strict=True):
            if ca.cell_type != cb.cell_type:
                types_match = False
                msg = f"Cell {ca.cell_id} type differs: {ca.cell_type} vs {cb.cell_type}."
                diffs.append(msg)
                findings.append(
                    EquivalenceFinding("cell_types", EquivalenceClass.VERIFICATION_FAILURE, msg)
                )
                break
            norm_a = tuple(idx_map_a[pid] for pid in ca.connectivity)
            norm_b = tuple(idx_map_b[pid] for pid in cb.connectivity)
            if norm_a != norm_b:
                conn_match = False
                msg = f"Cell {ca.cell_id} connectivity differs."
                diffs.append(msg)
                findings.append(
                    EquivalenceFinding("connectivity", EquivalenceClass.VERIFICATION_FAILURE, msg)
                )
                break
        if conn_match and types_match:
            findings.append(
                EquivalenceFinding("topology", EquivalenceClass.EXACT_MATCH, "Topology matches.")
            )

    qual_a = analyze_mesh_quality(mesh_a)
    qual_b = analyze_mesh_quality(mesh_b)
    orient_match = qual_a.inverted_cell_ids == qual_b.inverted_cell_ids and len(
        qual_a.degenerate_cell_ids
    ) == len(qual_b.degenerate_cell_ids)
    if not orient_match:
        diffs.append("Cell orientation/degeneracy state differs.")
        findings.append(
            EquivalenceFinding(
                "orientation", EquivalenceClass.VERIFICATION_FAILURE, "Orientation differs."
            )
        )

    fields_match = True
    if len(mesh_a.fields.fields) != len(mesh_b.fields.fields):
        fields_match = False
        if "approve_field_drop" in approved_losses:
            findings.append(
                EquivalenceFinding("fields", EquivalenceClass.APPROVED_LOSS, "Field drop approved.")
            )
        else:
            diffs.append("Field count differs.")
            findings.append(
                EquivalenceFinding(
                    "fields", EquivalenceClass.UNAPPROVED_LOSS, "Field count differs."
                )
            )
    else:
        for fa, fb in zip(mesh_a.fields.fields, mesh_b.fields.fields, strict=True):
            if (
                fa.name != fb.name
                or fa.association != fb.association
                or fa.tensor_rank != fb.tensor_rank
            ):
                fields_match = False
                msg = f"Field metadata mismatch: {fa.name} vs {fb.name}."
                diffs.append(msg)
                findings.append(
                    EquivalenceFinding("fields", EquivalenceClass.VERIFICATION_FAILURE, msg)
                )
                break
            if len(fa.values) != len(fb.values):
                fields_match = False
                msg = f"Field '{fa.name}' length mismatch."
                diffs.append(msg)
                findings.append(
                    EquivalenceFinding("fields", EquivalenceClass.VERIFICATION_FAILURE, msg)
                )
                break

    units_match = mesh_a.geometry.coordinate_unit == mesh_b.geometry.coordinate_unit
    if not units_match:
        if "approve_metadata_loss" in approved_losses:
            findings.append(
                EquivalenceFinding(
                    "units", EquivalenceClass.APPROVED_LOSS, "Unit metadata loss approved."
                )
            )
        else:
            diffs.append("Coordinate units differ.")
            findings.append(
                EquivalenceFinding(
                    "units", EquivalenceClass.UNAPPROVED_LOSS, "Coordinate units differ."
                )
            )

    crs_match = mesh_a.geometry.coordinate_reference == mesh_b.geometry.coordinate_reference
    if not crs_match:
        if "approve_metadata_loss" in approved_losses:
            findings.append(
                EquivalenceFinding(
                    "coordinate_reference",
                    EquivalenceClass.APPROVED_LOSS,
                    "CRS metadata loss approved.",
                )
            )
        else:
            diffs.append("Coordinate reference metadata differs.")
            findings.append(
                EquivalenceFinding(
                    "coordinate_reference",
                    EquivalenceClass.UNAPPROVED_LOSS,
                    "Coordinate reference metadata differs.",
                )
            )

    groups_match = (len(mesh_a.boundary_groups) == len(mesh_b.boundary_groups)) and (
        len(mesh_a.regions) == len(mesh_b.regions)
    )
    if not groups_match:
        if "approve_physical_group_drop" in approved_losses:
            findings.append(
                EquivalenceFinding(
                    "physical_groups",
                    EquivalenceClass.APPROVED_LOSS,
                    "Physical group drop approved.",
                )
            )
        else:
            diffs.append("Boundary groups or regions count differs.")
            findings.append(
                EquivalenceFinding(
                    "physical_groups",
                    EquivalenceClass.UNAPPROVED_LOSS,
                    "Boundary groups or regions count differs.",
                )
            )

    has_unapproved_or_failure = any(
        f.classification
        in (EquivalenceClass.VERIFICATION_FAILURE, EquivalenceClass.UNAPPROVED_LOSS)
        for f in findings
    )

    return MeshEquivalenceReport(
        is_equivalent=not has_unapproved_or_failure,
        exact_coordinates=exact_coords,
        coordinates_within_tolerance=tol_coords,
        connectivity_match=conn_match,
        cell_types_match=types_match,
        orientation_match=orient_match,
        fields_match=fields_match,
        units_match=units_match,
        coordinate_frame_match=crs_match,
        physical_groups_match=groups_match,
        differences=tuple(diffs),
        findings=tuple(findings),
    )
