"""Quality distributions, histograms, and configurable mesh-quality policy engine."""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from pathlib import Path

from ueab.exceptions import ValidationError
from ueab.mesh_contracts import Mesh, MeshQualityReport
from ueab.mesh_jacobian import MeshJacobianReport, analyze_mesh_jacobians
from ueab.mesh_quality import analyze_mesh_quality
from ueab.mesh_topology import MeshTopologyReport, analyze_mesh_topology
from ueab.safety import DEFAULT_LIMITS, SafetyLimits, parse_strict_json, read_bounded_bytes


@dataclass(frozen=True, slots=True)
class MetricDistribution:
    """Statistical summary and histogram for a scalar quality metric."""

    metric_name: str
    count: int
    excluded_count: int
    min_value: float | None
    max_value: float | None
    mean: float | None
    median: float | None
    std_dev: float | None
    p10: float | None
    p90: float | None
    histogram: tuple[tuple[float, float, int], ...] = ()


@dataclass(frozen=True, slots=True)
class MeshQualityIssue:
    """Structured quality or policy finding."""

    severity: str
    code: str
    message: str
    cell_ids: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class MeshQualityPolicy:
    """User-configurable quality policy (no universal solver thresholds assumed)."""

    max_aspect_ratio: float | None = None
    min_scaled_jacobian: float | None = None
    max_degenerate_cells: int | None = None
    max_inverted_cells: int | None = None
    allowed_cell_types: tuple[str, ...] | None = None
    require_topological_validity: bool = False


@dataclass(frozen=True, slots=True)
class MeshQualityAssessment:
    """Complete quality, distribution, topology, and policy evaluation report."""

    quality: MeshQualityReport
    jacobians: MeshJacobianReport | None
    topology: MeshTopologyReport | None
    distributions: dict[str, MetricDistribution]
    policy_passed: bool
    issues: tuple[MeshQualityIssue, ...]


def _percentile(sorted_vals: list[float], q: float) -> float:
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = (len(sorted_vals) - 1) * q
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo)


def compute_metric_distribution(
    metric_name: str,
    values: list[float | None],
    *,
    num_bins: int = 8,
) -> MetricDistribution:
    """Compute exact descriptive statistics and histogram bins, reporting exclusions."""
    valid = sorted(v for v in values if v is not None and math.isfinite(v))
    excluded = len(values) - len(valid)
    if not valid:
        return MetricDistribution(
            metric_name=metric_name,
            count=0,
            excluded_count=excluded,
            min_value=None,
            max_value=None,
            mean=None,
            median=None,
            std_dev=None,
            p10=None,
            p90=None,
            histogram=(),
        )

    lo, hi = valid[0], valid[-1]
    bins: list[tuple[float, float, int]] = []
    if num_bins > 0:
        if hi == lo:
            bins.append((lo, hi, len(valid)))
        else:
            width = (hi - lo) / num_bins
            counts = [0] * num_bins
            for v in valid:
                b = min(int((v - lo) / width), num_bins - 1)
                counts[b] += 1
            for b_idx, cnt in enumerate(counts):
                bins.append((lo + b_idx * width, lo + (b_idx + 1) * width, cnt))

    return MetricDistribution(
        metric_name=metric_name,
        count=len(valid),
        excluded_count=excluded,
        min_value=lo,
        max_value=hi,
        mean=statistics.fmean(valid),
        median=statistics.median(valid),
        std_dev=statistics.pstdev(valid) if len(valid) > 1 else 0.0,
        p10=_percentile(valid, 0.10),
        p90=_percentile(valid, 0.90),
        histogram=tuple(bins),
    )


def load_quality_policy(
    path: str | Path,
    *,
    limits: SafetyLimits = DEFAULT_LIMITS,
) -> MeshQualityPolicy:
    """Load and validate a JSON MeshQualityPolicy configuration."""
    raw = read_bounded_bytes(path, limits=limits)
    parsed = parse_strict_json(raw, limits=limits)
    if not isinstance(parsed, dict):
        raise ValidationError("Quality policy must be a JSON object.", code="invalid_policy")
    allowed = {
        "max_aspect_ratio",
        "min_scaled_jacobian",
        "max_degenerate_cells",
        "max_inverted_cells",
        "allowed_cell_types",
        "require_topological_validity",
    }
    unknown = sorted(set(parsed.keys()) - allowed)
    if unknown:
        raise ValidationError(
            f"Unknown keys in quality policy: {unknown}.", code="unknown_policy_keys"
        )
    types_raw = parsed.get("allowed_cell_types")
    return MeshQualityPolicy(
        max_aspect_ratio=parsed.get("max_aspect_ratio"),
        min_scaled_jacobian=parsed.get("min_scaled_jacobian"),
        max_degenerate_cells=parsed.get("max_degenerate_cells"),
        max_inverted_cells=parsed.get("max_inverted_cells"),
        allowed_cell_types=tuple(types_raw) if types_raw is not None else None,
        require_topological_validity=bool(parsed.get("require_topological_validity", False)),
    )


def evaluate_mesh_quality(
    mesh: Mesh,
    *,
    policy: MeshQualityPolicy | None = None,
    include_jacobians: bool = True,
    include_topology: bool = False,
    num_bins: int = 8,
) -> MeshQualityAssessment:
    """Evaluate mesh quality metrics, distributions, topology, and optional policy."""
    q = analyze_mesh_quality(mesh)
    jac = analyze_mesh_jacobians(mesh) if include_jacobians else None
    topo = analyze_mesh_topology(mesh) if include_topology else None

    dists: dict[str, MetricDistribution] = {
        "aspect_ratio": compute_metric_distribution(
            "aspect_ratio", [m.aspect_ratio for m in q.cell_metrics], num_bins=num_bins
        ),
        "measure": compute_metric_distribution(
            "measure", [m.measure for m in q.cell_metrics], num_bins=num_bins
        ),
    }
    if jac is not None:
        dists["scaled_jacobian"] = compute_metric_distribution(
            "scaled_jacobian",
            [r.min_scaled_jacobian for r in jac.cell_reports],
            num_bins=num_bins,
        )

    issues: list[MeshQualityIssue] = []
    if policy is not None:
        if (
            policy.max_degenerate_cells is not None
            and len(q.degenerate_cell_ids) > policy.max_degenerate_cells
        ):
            issues.append(
                MeshQualityIssue(
                    severity="error",
                    code="degenerate_cells_exceeded",
                    message=(
                        f"Degenerate cell count {len(q.degenerate_cell_ids)} exceeds limit "
                        f"{policy.max_degenerate_cells}."
                    ),
                    cell_ids=q.degenerate_cell_ids,
                )
            )
        if (
            policy.max_inverted_cells is not None
            and len(q.inverted_cell_ids) > policy.max_inverted_cells
        ):
            issues.append(
                MeshQualityIssue(
                    severity="error",
                    code="inverted_cells_exceeded",
                    message=(
                        f"Inverted cell count {len(q.inverted_cell_ids)} exceeds limit "
                        f"{policy.max_inverted_cells}."
                    ),
                    cell_ids=q.inverted_cell_ids,
                )
            )
        if policy.max_aspect_ratio is not None:
            bad_ar = tuple(
                m.cell_id
                for m in q.cell_metrics
                if m.aspect_ratio is not None and m.aspect_ratio > policy.max_aspect_ratio
            )
            if bad_ar:
                issues.append(
                    MeshQualityIssue(
                        severity="error",
                        code="aspect_ratio_exceeded",
                        message=(
                            f"{len(bad_ar)} cell(s) exceed "
                            f"max_aspect_ratio {policy.max_aspect_ratio}."
                        ),
                        cell_ids=bad_ar,
                    )
                )
        if policy.min_scaled_jacobian is not None and jac is not None:
            bad_sj = tuple(
                r.cell_id
                for r in jac.cell_reports
                if r.min_scaled_jacobian is not None
                and r.min_scaled_jacobian < policy.min_scaled_jacobian
            )
            if bad_sj:
                issues.append(
                    MeshQualityIssue(
                        severity="error",
                        code="scaled_jacobian_below_min",
                        message=(
                            f"{len(bad_sj)} cell(s) fall below min_scaled_jacobian "
                            f"{policy.min_scaled_jacobian}."
                        ),
                        cell_ids=bad_sj,
                    )
                )
        if policy.allowed_cell_types is not None:
            disallowed = tuple(
                c.cell_id
                for c in mesh.topology.cells
                if c.cell_type.value not in policy.allowed_cell_types
            )
            if disallowed:
                issues.append(
                    MeshQualityIssue(
                        severity="error",
                        code="disallowed_cell_types",
                        message=f"{len(disallowed)} cell(s) use disallowed cell types.",
                        cell_ids=disallowed,
                    )
                )
        if (
            policy.require_topological_validity
            and topo is not None
            and not topo.is_topologically_valid
        ):
            issues.append(
                MeshQualityIssue(
                    severity="error",
                    code="invalid_topology",
                    message="Mesh failed topological validity checks.",
                )
            )

    return MeshQualityAssessment(
        quality=q,
        jacobians=jac,
        topology=topo,
        distributions=dists,
        policy_passed=not any(i.severity == "error" for i in issues),
        issues=tuple(issues),
    )
