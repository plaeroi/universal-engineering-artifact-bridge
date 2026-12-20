"""Defensible domain integration and conservation comparison for scientific meshes."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ueab.exceptions import UnsupportedConversionError, ValidationError
from ueab.mesh_contracts import FieldArray, FieldAssociation, Mesh, MeshCellType
from ueab.mesh_interchange import EquivalenceClass
from ueab.mesh_quality import analyze_mesh_quality


@dataclass(frozen=True, slots=True)
class ScalarIntegralReport:
    """Result of integrating a scalar field over a mesh domain or region."""

    field_name: str
    association: str
    region: str
    integral_value: float
    field_unit: str | None
    coordinate_unit: str | None
    integration_method: str
    supported_cell_count: int
    excluded_cell_count: int


@dataclass(frozen=True, slots=True)
class ConservationComparisonReport:
    """Comparison of domain integrals between reference and candidate meshes."""

    field_name: str
    reference_integral: float
    candidate_integral: float
    absolute_difference: float
    relative_difference: float | None
    field_unit: str | None
    coordinate_unit: str | None
    integration_method: str
    supported_cell_count_ref: int
    supported_cell_count_cand: int
    excluded_cell_count_ref: int
    excluded_cell_count_cand: int
    classification: EquivalenceClass


def _find_scalar_field(mesh: Mesh, field_name: str, *, step_index: int | None) -> FieldArray:
    matches = [
        f
        for f in mesh.fields.fields
        if f.name == field_name
        and (
            step_index is None or (f.time_step is not None and f.time_step.step_index == step_index)
        )
    ]
    if not matches:
        raise ValidationError(
            f"Field {field_name!r} (step={step_index}) not found on mesh.",
            code="field_not_found",
        )
    if len(matches) > 1:
        raise ValidationError(
            f"Multiple time steps match field {field_name!r}; specify step_index.",
            code="ambiguous_field_step",
        )
    fld = matches[0]
    if fld.tensor_rank != 0:
        raise UnsupportedConversionError(
            f"Scalar integration requires rank-0 field, got tensor_rank={fld.tensor_rank}.",
            code="non_scalar_field",
        )
    return fld


def _select_region_cell_ids(mesh: Mesh, region: str) -> set[int] | None:
    if region == "all":
        return None
    for reg in mesh.regions:
        if reg.name == region:
            return set(reg.cell_ids)
    for grp in mesh.boundary_groups:
        if grp.name == region:
            return set(grp.cell_ids)
    raise ValidationError(
        f"Region or boundary group {region!r} not found.", code="region_not_found"
    )


def integrate_scalar_field(
    mesh: Mesh,
    field_name: str,
    *,
    region: str = "all",
    step_index: int | None = None,
) -> ScalarIntegralReport:
    """Integrate a cell-associated (piecewise-constant) or P1-simplex point-associated scalar
    field.
    """
    fld = _find_scalar_field(mesh, field_name, step_index=step_index)
    selected_cids = _select_region_cell_ids(mesh, region)
    quality = analyze_mesh_quality(mesh)
    metric_by_cid = {m.cell_id: m for m in quality.cell_metrics}

    if fld.association == FieldAssociation.POINT:
        # Only P1 simplices (TRIANGLE, TETRA) have a unique linear centroid quadrature exact for P1.
        pt_idx = {pt.point_id: idx for idx, pt in enumerate(mesh.geometry.points)}
        total = 0.0
        supported = 0
        excluded = 0
        for cell in mesh.topology.cells:
            if selected_cids is not None and cell.cell_id not in selected_cids:
                continue
            m = metric_by_cid[cell.cell_id]
            if m.is_degenerate or m.is_inverted:
                raise ValidationError(
                    f"Cannot integrate over degenerate or inverted cell {cell.cell_id}.",
                    code="invalid_geometry_for_integration",
                )
            if cell.cell_type not in (MeshCellType.TRIANGLE, MeshCellType.TETRA):
                raise UnsupportedConversionError(
                    f"Point-field integration is unsupported for {cell.cell_type.value} "
                    "(requires explicit interpolation basis).",
                    code="unsupported_interpolation_basis",
                )
            vals = [float(fld.values[pt_idx[pid]]) for pid in cell.connectivity]  # type: ignore[arg-type]
            if any(not math.isfinite(v) for v in vals):
                raise ValidationError(
                    f"Nonfinite value in field {field_name!r}.", code="nonfinite_number"
                )
            avg = math.fsum(vals) / len(vals)
            total += avg * m.measure
            supported += 1

        return ScalarIntegralReport(
            field_name=fld.name,
            association=fld.association.value,
            region=region,
            integral_value=total,
            field_unit=fld.unit.symbol if fld.unit else None,
            coordinate_unit=mesh.geometry.coordinate_unit.symbol
            if mesh.geometry.coordinate_unit
            else None,
            integration_method="p1_simplex_centroid_quadrature_exact_for_linear",
            supported_cell_count=supported,
            excluded_cell_count=excluded,
        )

    # Piecewise-constant CELL-associated scalar field: I = sum(f_c * measure_c)
    terms: list[float] = []
    supported = 0
    for idx, cell in enumerate(mesh.topology.cells):
        if selected_cids is not None and cell.cell_id not in selected_cids:
            continue
        m = metric_by_cid[cell.cell_id]
        if m.is_degenerate or m.is_inverted:
            raise ValidationError(
                f"Cannot integrate over degenerate or inverted cell {cell.cell_id}.",
                code="invalid_geometry_for_integration",
            )
        val = float(fld.values[idx])  # type: ignore[arg-type]
        if not math.isfinite(val):
            raise ValidationError(
                f"Nonfinite value in field {field_name!r}.", code="nonfinite_number"
            )
        terms.append(val * m.measure)
        supported += 1

    return ScalarIntegralReport(
        field_name=fld.name,
        association=fld.association.value,
        region=region,
        integral_value=math.fsum(terms),
        field_unit=fld.unit.symbol if fld.unit else None,
        coordinate_unit=mesh.geometry.coordinate_unit.symbol
        if mesh.geometry.coordinate_unit
        else None,
        integration_method="piecewise_constant_cell_measure",
        supported_cell_count=supported,
        excluded_cell_count=0,
    )


def compare_conservation(
    ref_mesh: Mesh,
    cand_mesh: Mesh,
    field_name: str,
    *,
    region: str = "all",
    step_index: int | None = None,
    atol: float = 1e-9,
    rtol: float = 1e-9,
) -> ConservationComparisonReport:
    """Compare domain scalar integrals between reference and candidate meshes."""
    ref_int = integrate_scalar_field(ref_mesh, field_name, region=region, step_index=step_index)
    cand_int = integrate_scalar_field(cand_mesh, field_name, region=region, step_index=step_index)

    if (
        ref_int.field_unit != cand_int.field_unit
        or ref_int.coordinate_unit != cand_int.coordinate_unit
    ):
        raise UnsupportedConversionError(
            (
                "Cannot compare conservation across differing field "
                "or coordinate units without explicit conversion."
            ),
            code="unit_mismatch",
        )

    abs_diff = abs(ref_int.integral_value - cand_int.integral_value)
    rel_diff = (
        abs_diff / abs(ref_int.integral_value) if abs(ref_int.integral_value) > 1e-15 else None
    )

    if abs_diff == 0.0:
        cls = EquivalenceClass.EXACT_MATCH
    elif math.isclose(ref_int.integral_value, cand_int.integral_value, rel_tol=rtol, abs_tol=atol):
        cls = EquivalenceClass.NUMERIC_WITHIN_TOLERANCE
    else:
        cls = EquivalenceClass.VERIFICATION_FAILURE

    return ConservationComparisonReport(
        field_name=field_name,
        reference_integral=ref_int.integral_value,
        candidate_integral=cand_int.integral_value,
        absolute_difference=abs_diff,
        relative_difference=rel_diff,
        field_unit=ref_int.field_unit,
        coordinate_unit=ref_int.coordinate_unit,
        integration_method=ref_int.integration_method,
        supported_cell_count_ref=ref_int.supported_cell_count,
        supported_cell_count_cand=cand_int.supported_cell_count,
        excluded_cell_count_ref=ref_int.excluded_cell_count,
        excluded_cell_count_cand=cand_int.excluded_cell_count,
        classification=cls,
    )
