"""Quantitative scientific artifact comparison with explicit correspondence and error norms."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import UTC, datetime

from ueab._enums import StringEnum
from ueab.exceptions import UnsupportedConversionError, ValidationError
from ueab.mesh_contracts import FieldArray, FieldAssociation, Mesh
from ueab.mesh_interchange import EquivalenceClass, EquivalenceFinding
from ueab.units import are_units_compatible, convert_unit_value


class CorrespondencePolicy(StringEnum):
    """Explicit entity correspondence strategy for comparing two meshes."""

    INDEX_ORDER = "index_order"
    ENTITY_ID = "entity_id"
    COORDINATE_BIJECTION = "coordinate_bijection"
    EXPLICIT_MAP = "explicit_map"


@dataclass(frozen=True, slots=True)
class FieldErrorMetrics:
    """Discrete unweighted numerical difference norms for a matched field."""

    field_name: str
    association: str
    step_index: int | None
    sample_count: int
    norm_type: str
    max_abs_error: float
    mean_abs_error: float
    rmse: float
    l1_norm: float
    l2_norm: float
    linf_norm: float
    relative_l2_error: float | None
    max_relative_error: float | None
    zero_reference_count: int
    unit_converted_from: str | None = None
    unit_converted_to: str | None = None


@dataclass(frozen=True, slots=True)
class ScientificComparisonReport:
    """Multi-axis quantitative comparison report separating byte, topology, geometry, and fields."""

    correspondence_method: CorrespondencePolicy
    tolerance_policy: dict[str, float]
    byte_equal: bool | None
    structurally_equivalent: bool
    topologically_equivalent: bool
    geometrically_equivalent: bool
    fields_equivalent: bool
    metadata_equivalent: bool
    overall_classification: EquivalenceClass
    field_metrics: tuple[FieldErrorMetrics, ...]
    findings: tuple[EquivalenceFinding, ...]
    compared_at_utc: str = field(default_factory=lambda: datetime.now(UTC).isoformat())


def _pad3(coords: tuple[float, ...]) -> tuple[float, float, float]:
    return (coords[0], coords[1], coords[2]) if len(coords) == 3 else (coords[0], coords[1], 0.0)


def _build_point_correspondence(
    mesh_a: Mesh,
    mesh_b: Mesh,
    policy: CorrespondencePolicy,
    *,
    atol: float,
    rtol: float,
    explicit_point_map: dict[int, int] | None,
) -> dict[int, int]:
    """Return mapping {point_id_a: point_id_b} or raise ValidationError on ambiguity."""
    pts_a = mesh_a.geometry.points
    pts_b = mesh_b.geometry.points
    if len(pts_a) != len(pts_b):
        raise ValidationError(
            f"Point count mismatch: {len(pts_a)} vs {len(pts_b)}.",
            code="correspondence_count_mismatch",
        )

    if policy == CorrespondencePolicy.INDEX_ORDER:
        return {pa.point_id: pb.point_id for pa, pb in zip(pts_a, pts_b, strict=True)}

    if policy == CorrespondencePolicy.ENTITY_ID:
        b_ids = {pb.point_id for pb in pts_b}
        mapping: dict[int, int] = {}
        for pa in pts_a:
            if pa.point_id not in b_ids:
                raise ValidationError(
                    f"Point ID {pa.point_id} missing in candidate mesh.",
                    code="missing_entity_id",
                )
            mapping[pa.point_id] = pa.point_id
        return mapping

    if policy == CorrespondencePolicy.EXPLICIT_MAP:
        if explicit_point_map is None:
            raise ValidationError(
                "EXPLICIT_MAP requires explicit_point_map.", code="missing_correspondence_map"
            )
        b_ids = {pb.point_id for pb in pts_b}
        if set(explicit_point_map.keys()) != {pa.point_id for pa in pts_a}:
            raise ValidationError(
                "explicit_point_map keys do not cover reference points.",
                code="invalid_correspondence_map",
            )
        if set(explicit_point_map.values()) != b_ids:
            raise ValidationError(
                "explicit_point_map is not a bijection onto candidate points.",
                code="non_bijective_map",
            )
        return dict(explicit_point_map)

    # COORDINATE_BIJECTION: require unique 1-to-1 coordinate match within tolerance.
    used_b: set[int] = set()
    mapping_cb: dict[int, int] = {}
    for pa in pts_a:
        ca = _pad3(pa.coordinates)
        matches: list[int] = []
        for pb in pts_b:
            cb = _pad3(pb.coordinates)
            if all(
                math.isclose(x, y, rel_tol=rtol, abs_tol=atol) for x, y in zip(ca, cb, strict=True)
            ):
                matches.append(pb.point_id)
        if len(matches) == 0:
            raise ValidationError(
                f"No coordinate match found for reference point {pa.point_id}.",
                code="unmatched_coordinate",
            )
        if len(matches) > 1:
            raise ValidationError(
                f"Ambiguous coordinate matches {matches} for reference point {pa.point_id}.",
                code="ambiguous_coordinate_match",
            )
        target_id = matches[0]
        if target_id in used_b:
            raise ValidationError(
                f"Candidate point {target_id} matched multiple reference points.",
                code="non_bijective_coordinate_match",
            )
        used_b.add(target_id)
        mapping_cb[pa.point_id] = target_id
    return mapping_cb


def _build_cell_correspondence(
    mesh_a: Mesh,
    mesh_b: Mesh,
    policy: CorrespondencePolicy,
    point_map: dict[int, int],
    *,
    explicit_cell_map: dict[int, int] | None,
) -> dict[int, int]:
    cells_a = mesh_a.topology.cells
    cells_b = mesh_b.topology.cells
    if len(cells_a) != len(cells_b):
        raise ValidationError(
            f"Cell count mismatch: {len(cells_a)} vs {len(cells_b)}.",
            code="correspondence_count_mismatch",
        )

    if policy == CorrespondencePolicy.INDEX_ORDER:
        return {ca.cell_id: cb.cell_id for ca, cb in zip(cells_a, cells_b, strict=True)}
    if policy == CorrespondencePolicy.ENTITY_ID:
        b_ids = {cb.cell_id for cb in cells_b}
        for ca in cells_a:
            if ca.cell_id not in b_ids:
                raise ValidationError(
                    f"Cell ID {ca.cell_id} missing in candidate.", code="missing_entity_id"
                )
        return {ca.cell_id: ca.cell_id for ca in cells_a}
    if policy == CorrespondencePolicy.EXPLICIT_MAP:
        if explicit_cell_map is None:
            raise ValidationError(
                "EXPLICIT_MAP requires explicit_cell_map.", code="missing_correspondence_map"
            )
        return dict(explicit_cell_map)

    # COORDINATE_BIJECTION: match cells by mapped connectivity tuple.
    b_by_conn: dict[tuple[int, ...], int] = {}
    for cb in cells_b:
        if cb.connectivity in b_by_conn:
            raise ValidationError(
                "Duplicate cell connectivity in candidate mesh.", code="ambiguous_cell_match"
            )
        b_by_conn[cb.connectivity] = cb.cell_id

    cell_map: dict[int, int] = {}
    for ca in cells_a:
        mapped_conn = tuple(point_map[pid] for pid in ca.connectivity)
        cb_id = b_by_conn.get(mapped_conn)
        if cb_id is None:
            raise ValidationError(
                (
                    f"Cell {ca.cell_id} connectivity {mapped_conn} "
                    f"has no exact oriented match in candidate."
                ),
                code="unmatched_cell_connectivity",
            )
        cell_map[ca.cell_id] = cb_id
    return cell_map


def _flatten_field_entry(val: float | tuple[float, ...]) -> tuple[float, ...]:
    return val if isinstance(val, tuple) else (val,)


def _compute_field_error(
    fa: FieldArray,
    fb: FieldArray,
    ordered_pairs: list[tuple[int, int]],
    *,
    allow_unit_conversion: bool,
) -> FieldErrorMetrics:
    if fa.association != fb.association or fa.tensor_rank != fb.tensor_rank:
        raise ValidationError(
            f"Field '{fa.name}' association or tensor_rank mismatch.",
            code="field_schema_mismatch",
        )

    unit_from: str | None = None
    unit_to: str | None = None
    if fa.unit != fb.unit:
        if fa.unit is None or fb.unit is None:
            raise UnsupportedConversionError(
                f"Field '{fa.name}' unit mismatch: {fa.unit} vs {fb.unit}.",
                code="unit_mismatch",
            )
        if not allow_unit_conversion:
            raise UnsupportedConversionError(
                f"Field '{fa.name}' units differ ({fa.unit.symbol} vs {fb.unit.symbol}) "
                "and allow_unit_conversion=False.",
                code="unit_mismatch",
            )
        if not are_units_compatible(fb.unit, fa.unit):
            raise UnsupportedConversionError(
                f"Field '{fa.name}' units are dimensionally incompatible: "
                f"{fb.unit.symbol} vs {fa.unit.symbol}.",
                code="incompatible_unit_dimensions",
            )
        unit_from = fb.unit.symbol
        unit_to = fa.unit.symbol

    abs_errs: list[float] = []
    ref_vals: list[float] = []
    rel_errs: list[float] = []
    zero_refs = 0
    denom_floor = 1e-15

    for idx_a, idx_b in ordered_pairs:
        va = _flatten_field_entry(fa.values[idx_a])
        vb = _flatten_field_entry(fb.values[idx_b])
        if len(va) != len(vb):
            raise ValidationError(
                f"Field '{fa.name}' component count mismatch.", code="component_mismatch"
            )
        for x_a, x_b in zip(va, vb, strict=True):
            if not (math.isfinite(x_a) and math.isfinite(x_b)):
                raise ValidationError(
                    f"Nonfinite value in field '{fa.name}'.", code="nonfinite_number"
                )
            if unit_from is not None and fb.unit is not None and fa.unit is not None:
                x_b = convert_unit_value(x_b, fb.unit, fa.unit)
            err = abs(x_a - x_b)
            abs_errs.append(err)
            ref_vals.append(x_a)
            if abs(x_a) <= denom_floor:
                zero_refs += 1
            else:
                rel_errs.append(err / abs(x_a))

    n = len(abs_errs)
    l1 = sum(abs_errs)
    l2 = math.sqrt(sum(e * e for e in abs_errs))
    linf = max(abs_errs, default=0.0)
    ref_l2 = math.sqrt(sum(r * r for r in ref_vals))
    rel_l2 = (l2 / ref_l2) if ref_l2 > denom_floor else None

    return FieldErrorMetrics(
        field_name=fa.name,
        association=fa.association.value,
        step_index=fa.time_step.step_index if fa.time_step else None,
        sample_count=n,
        norm_type="discrete_unweighted",
        max_abs_error=linf,
        mean_abs_error=(l1 / n) if n > 0 else 0.0,
        rmse=(l2 / math.sqrt(n)) if n > 0 else 0.0,
        l1_norm=l1,
        l2_norm=l2,
        linf_norm=linf,
        relative_l2_error=rel_l2,
        max_relative_error=max(rel_errs) if rel_errs else None,
        zero_reference_count=zero_refs,
        unit_converted_from=unit_from,
        unit_converted_to=unit_to,
    )


def compare_meshes_quantitative(
    mesh_a: Mesh,
    mesh_b: Mesh,
    *,
    correspondence: CorrespondencePolicy = CorrespondencePolicy.INDEX_ORDER,
    atol: float = 1e-9,
    rtol: float = 1e-9,
    allow_unit_conversion: bool = False,
    explicit_point_map: dict[int, int] | None = None,
    explicit_cell_map: dict[int, int] | None = None,
) -> ScientificComparisonReport:
    """Quantitatively compare two meshes across geometry, topology, fields, and metadata."""
    findings: list[EquivalenceFinding] = []

    if mesh_a.geometry.coordinate_reference != mesh_b.geometry.coordinate_reference:
        raise UnsupportedConversionError(
            "Coordinate reference frames differ; explicit validated transform is required.",
            code="coordinate_frame_mismatch",
        )

    pt_map = _build_point_correspondence(
        mesh_a,
        mesh_b,
        correspondence,
        atol=atol,
        rtol=rtol,
        explicit_point_map=explicit_point_map,
    )
    cell_map = _build_cell_correspondence(
        mesh_a,
        mesh_b,
        correspondence,
        pt_map,
        explicit_cell_map=explicit_cell_map,
    )

    pt_idx_a = {pt.point_id: i for i, pt in enumerate(mesh_a.geometry.points)}
    pt_idx_b = {pt.point_id: i for i, pt in enumerate(mesh_b.geometry.points)}
    cell_idx_a = {c.cell_id: i for i, c in enumerate(mesh_a.topology.cells)}
    cell_idx_b = {c.cell_id: i for i, c in enumerate(mesh_b.topology.cells)}

    exact_coords = True
    geom_ok = True
    for pa in mesh_a.geometry.points:
        pb = mesh_b.geometry.points[pt_idx_b[pt_map[pa.point_id]]]
        coords_a = _pad3(pa.coordinates)
        coords_b = _pad3(pb.coordinates)
        if coords_a != coords_b:
            exact_coords = False
        if not all(
            math.isclose(x, y, rel_tol=rtol, abs_tol=atol)
            for x, y in zip(coords_a, coords_b, strict=True)
        ):
            geom_ok = False
            findings.append(
                EquivalenceFinding(
                    "geometry",
                    EquivalenceClass.VERIFICATION_FAILURE,
                    f"Point {pa.point_id} exceeds coordinate tolerance.",
                )
            )
            break
    if geom_ok:
        findings.append(
            EquivalenceFinding(
                "geometry",
                EquivalenceClass.EXACT_MATCH
                if exact_coords
                else EquivalenceClass.NUMERIC_WITHIN_TOLERANCE,
                "Coordinates match under correspondence.",
            )
        )

    topo_ok = True
    for ca in mesh_a.topology.cells:
        cb = mesh_b.topology.cells[cell_idx_b[cell_map[ca.cell_id]]]
        if (
            ca.cell_type != cb.cell_type
            or tuple(pt_map[p] for p in ca.connectivity) != cb.connectivity
        ):
            topo_ok = False
            findings.append(
                EquivalenceFinding(
                    "topology",
                    EquivalenceClass.VERIFICATION_FAILURE,
                    f"Cell {ca.cell_id} type or mapped connectivity mismatch.",
                )
            )
            break
    if topo_ok:
        findings.append(
            EquivalenceFinding("topology", EquivalenceClass.EXACT_MATCH, "Topology matches.")
        )

    # Field comparisons
    fb_by_key = {
        (f.association.value, f.name, f.time_step.step_index if f.time_step else None): f
        for f in mesh_b.fields.fields
    }
    fa_by_key = {
        (f.association.value, f.name, f.time_step.step_index if f.time_step else None): f
        for f in mesh_a.fields.fields
    }

    field_metrics: list[FieldErrorMetrics] = []
    fields_ok = True
    if set(fa_by_key.keys()) != set(fb_by_key.keys()):
        fields_ok = False
        findings.append(
            EquivalenceFinding(
                "fields",
                EquivalenceClass.UNAPPROVED_LOSS,
                (
                    f"Field inventory differs: {sorted(fa_by_key.keys())} "
                    f"vs {sorted(fb_by_key.keys())}."
                ),
            )
        )
    else:
        pt_pairs = [(pt_idx_a[pid_a], pt_idx_b[pid_b]) for pid_a, pid_b in pt_map.items()]
        cell_pairs = [(cell_idx_a[cid_a], cell_idx_b[cid_b]) for cid_a, cid_b in cell_map.items()]
        for key, fa in sorted(fa_by_key.items()):
            fb = fb_by_key[key]
            pairs = pt_pairs if fa.association == FieldAssociation.POINT else cell_pairs
            err = _compute_field_error(fa, fb, pairs, allow_unit_conversion=allow_unit_conversion)
            field_metrics.append(err)
            if err.max_abs_error > atol and (
                err.relative_l2_error is None or err.relative_l2_error > rtol
            ):
                fields_ok = False
                findings.append(
                    EquivalenceFinding(
                        f"field:{fa.name}",
                        EquivalenceClass.VERIFICATION_FAILURE,
                        (
                            f"Field '{fa.name}' "
                            f"max_abs_error={err.max_abs_error:.3e} exceeds tolerance."
                        ),
                    )
                )
            else:
                cls = (
                    EquivalenceClass.EXACT_MATCH
                    if err.max_abs_error == 0.0
                    else EquivalenceClass.NUMERIC_WITHIN_TOLERANCE
                )
                findings.append(
                    EquivalenceFinding(
                        f"field:{fa.name}",
                        cls,
                        f"Field '{fa.name}' max_abs_error={err.max_abs_error:.3e}.",
                    )
                )

    meta_ok = mesh_a.geometry.coordinate_unit == mesh_b.geometry.coordinate_unit
    if not meta_ok:
        findings.append(
            EquivalenceFinding(
                "metadata", EquivalenceClass.UNAPPROVED_LOSS, "Coordinate units differ."
            )
        )

    if any(f.classification == EquivalenceClass.VERIFICATION_FAILURE for f in findings):
        overall = EquivalenceClass.VERIFICATION_FAILURE
    elif any(f.classification == EquivalenceClass.UNAPPROVED_LOSS for f in findings):
        overall = EquivalenceClass.UNAPPROVED_LOSS
    elif all(f.classification == EquivalenceClass.EXACT_MATCH for f in findings):
        overall = EquivalenceClass.EXACT_MATCH
    else:
        overall = EquivalenceClass.NUMERIC_WITHIN_TOLERANCE

    byte_eq = (
        mesh_a.metadata.checksum is not None
        and mesh_b.metadata.checksum is not None
        and mesh_a.metadata.checksum == mesh_b.metadata.checksum
    )

    return ScientificComparisonReport(
        correspondence_method=correspondence,
        tolerance_policy={"atol": atol, "rtol": rtol},
        byte_equal=byte_eq,
        structurally_equivalent=geom_ok and topo_ok,
        topologically_equivalent=topo_ok,
        geometrically_equivalent=geom_ok,
        fields_equivalent=fields_ok,
        metadata_equivalent=meta_ok,
        overall_classification=overall,
        field_metrics=tuple(field_metrics),
        findings=tuple(findings),
    )
