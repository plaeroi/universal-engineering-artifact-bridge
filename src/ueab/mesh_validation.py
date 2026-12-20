"""Structural, geometric, and physical-metadata validation for scientific meshes and fields."""

from __future__ import annotations

import math

from ueab.contracts import ValidationWarning
from ueab.mesh_contracts import (
    CELL_TOPOLOGY_SPECS,
    FieldAssociation,
    FieldDataset,
    Mesh,
    MeshValidationReport,
)
from ueab.mesh_quality import analyze_mesh_quality


def validate_field_dataset(
    fields: FieldDataset,
    point_count: int,
    cell_count: int,
    *,
    reject_nonfinite: bool = True,
) -> list[str]:
    """Validate all scientific fields against point/cell counts, ranks, and finiteness."""
    errors: list[str] = []
    seen_keys: set[tuple[str, str, int | None]] = set()

    for fld in fields.fields:
        step_idx = fld.time_step.step_index if fld.time_step is not None else None
        key = (fld.association.value, fld.name, step_idx)
        if key in seen_keys:
            errors.append(
                f"Duplicate field '{fld.name}' for association '{fld.association.value}' "
                f"and time step {step_idx}."
            )
        seen_keys.add(key)

        expected_len = point_count if fld.association == FieldAssociation.POINT else cell_count
        if len(fld.values) != expected_len:
            errors.append(
                f"Field '{fld.name}' ({fld.association.value}) length {len(fld.values)} "
                f"does not match expected count {expected_len}."
            )

        expected_comp_count = 1 if fld.tensor_rank == 0 else (len(fld.components) or None)
        if fld.tensor_rank == 0:
            if fld.components and len(fld.components) != 1:
                errors.append(f"Scalar field '{fld.name}' must have at most 1 component.")
            for idx, val in enumerate(fld.values):
                if isinstance(val, (tuple, list)):
                    errors.append(
                        f"Scalar field '{fld.name}' entry {idx} must be scalar, not sequence."
                    )
                    break
                if reject_nonfinite and isinstance(val, float) and not math.isfinite(val):
                    errors.append(f"Field '{fld.name}' contains nonfinite value at index {idx}.")
                    break
        else:
            expected_width = 3 if fld.tensor_rank == 1 else 9
            if fld.components and len(fld.components) != expected_width and fld.tensor_rank == 2:
                # Allow symmetric 6-component Voigt or 9-component full tensor if explicitly named.
                if len(fld.components) not in (4, 6, 9):
                    errors.append(
                        f"Tensor field '{fld.name}' has invalid "
                        f"component count {len(fld.components)}."
                    )
                expected_width = len(fld.components)
            elif fld.components:
                expected_width = len(fld.components)

            for idx, vec in enumerate(fld.values):
                if not isinstance(vec, (tuple, list)):
                    errors.append(
                        f"Field '{fld.name}' (rank {fld.tensor_rank}) entry {idx} must be a tuple."
                    )
                    break
                if len(vec) != expected_width:
                    errors.append(
                        f"Field '{fld.name}' entry {idx} has {len(vec)} components, "
                        f"expected {expected_width}."
                    )
                    break
                if reject_nonfinite and any(
                    isinstance(c, float) and not math.isfinite(c) for c in vec
                ):
                    errors.append(f"Field '{fld.name}' contains nonfinite value at index {idx}.")
                    break
        _ = expected_comp_count
    return errors


def validate_mesh(
    mesh: Mesh,
    *,
    file_integrity_verified: bool = False,
    reject_nonfinite_fields: bool = True,
) -> MeshValidationReport:
    """Validate mesh structure, geometry, and field/physical metadata independently."""
    struct_errors: list[str] = []
    geom_errors: list[str] = []
    phys_errors: list[str] = []
    warnings: list[ValidationWarning] = []

    if not mesh.geometry.points:
        struct_errors.append("Mesh has no points.")
    if not mesh.topology.cells:
        struct_errors.append("Mesh has no cells.")

    dim = mesh.geometry.spatial_dimension
    point_ids: set[int] = set()
    has_nonfinite_coords = False

    for pt in mesh.geometry.points:
        if pt.point_id < 0:
            struct_errors.append(f"Negative point_id {pt.point_id} is not permitted.")
        if pt.point_id in point_ids:
            struct_errors.append(f"Duplicate point_id {pt.point_id}.")
        point_ids.add(pt.point_id)
        if len(pt.coordinates) != dim:
            struct_errors.append(
                f"Point {pt.point_id} has {len(pt.coordinates)} coordinates, expected {dim}."
            )
        elif any(not math.isfinite(c) for c in pt.coordinates):
            has_nonfinite_coords = True
            geom_errors.append(f"Point {pt.point_id} has nonfinite coordinates.")

    cell_ids: set[int] = set()
    for cell in mesh.topology.cells:
        if cell.cell_id < 0:
            struct_errors.append(f"Negative cell_id {cell.cell_id} is not permitted.")
        if cell.cell_id in cell_ids:
            struct_errors.append(f"Duplicate cell_id {cell.cell_id}.")
        cell_ids.add(cell.cell_id)

        spec = CELL_TOPOLOGY_SPECS.get(cell.cell_type)
        if spec is None:
            struct_errors.append(f"Unsupported cell_type {cell.cell_type!r}.")
            continue
        if len(cell.connectivity) != spec.vertex_count:
            struct_errors.append(
                f"Cell {cell.cell_id} ({cell.cell_type.value}) has {len(cell.connectivity)} "
                f"vertices, expected {spec.vertex_count}."
            )
        if len(set(cell.connectivity)) != len(cell.connectivity):
            struct_errors.append(f"Cell {cell.cell_id} has duplicate vertex indices.")
        for vid in cell.connectivity:
            if vid < 0 or vid not in point_ids:
                struct_errors.append(
                    f"Cell {cell.cell_id} references invalid or missing point_id {vid}."
                )

    for grp in mesh.boundary_groups:
        for cid in grp.cell_ids:
            if cid not in cell_ids:
                struct_errors.append(
                    f"BoundaryGroup '{grp.name}' references missing cell_id {cid}."
                )

    for reg in mesh.regions:
        for cid in reg.cell_ids:
            if cid not in cell_ids:
                struct_errors.append(f"MeshRegion '{reg.name}' references missing cell_id {cid}.")

    structural_valid = len(struct_errors) == 0

    if structural_valid and not has_nonfinite_coords:
        quality = analyze_mesh_quality(mesh)
        if quality.degenerate_cell_ids:
            geom_errors.append(f"Degenerate cells detected: {list(quality.degenerate_cell_ids)}")
        if quality.inverted_cell_ids:
            geom_errors.append(f"Inverted cells detected: {list(quality.inverted_cell_ids)}")
        for lim in quality.limitations:
            warnings.append(ValidationWarning(code="quality_limitation", message=lim))

    geometric_valid = structural_valid and len(geom_errors) == 0

    phys_errors.extend(
        validate_field_dataset(
            mesh.fields,
            point_count=len(mesh.geometry.points),
            cell_count=len(mesh.topology.cells),
            reject_nonfinite=reject_nonfinite_fields,
        )
    )
    if mesh.geometry.coordinate_unit is None:
        warnings.append(
            ValidationWarning(
                code="unknown_coordinate_unit",
                message="Mesh coordinate unit is unspecified (not inferred).",
            )
        )

    physical_metadata_valid = len(phys_errors) == 0
    all_errors = tuple(struct_errors + geom_errors + phys_errors)

    return MeshValidationReport(
        structural_valid=structural_valid,
        geometric_valid=geometric_valid,
        physical_metadata_valid=physical_metadata_valid,
        file_integrity_verified=file_integrity_verified,
        errors=all_errors,
        warnings=tuple(warnings),
    )
