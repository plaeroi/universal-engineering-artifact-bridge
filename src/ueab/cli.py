"""Minimal command-line interface for Universal Engineering Artifact Bridge."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from ueab.adapters import FormatAdapter
from ueab.batch import (
    BatchStatus,
    load_batch_checkpoint,
    load_batch_job,
    plan_batch,
    run_batch,
    verify_batch_checkpoint,
)
from ueab.conservation import compare_conservation, integrate_scalar_field
from ueab.converter import convert_artifact
from ueab.csv_adapter import CSVAdapter
from ueab.diagnostics import diagnostic_from_exception
from ueab.exceptions import UEABError
from ueab.gmsh_adapter import Gmsh22Adapter
from ueab.hdf5_adapter import HDF5Adapter
from ueab.json_adapter import JSONDataAdapter
from ueab.manifest_adapter import ManifestAdapter
from ueab.mesh_comparison import CorrespondencePolicy, compare_meshes_quantitative
from ueab.mesh_interchange import (
    analyze_mesh_jacobians_file,
    analyze_mesh_quality_file,
    compare_mesh_files,
    convert_mesh_file,
    load_mesh,
    validate_mesh_file,
)
from ueab.mesh_quality import compute_bounding_box
from ueab.mesh_quality_policy import evaluate_mesh_quality, load_quality_policy
from ueab.numpy_adapter import NumPyAdapter
from ueab.provenance import inspect_provenance_file, verify_provenance_record
from ueab.registry import AdapterRegistry
from ueab.serialization import canonical_json_str, canonical_sha256
from ueab.sidecar import create_sidecar, inspect_sidecar, verify_sidecar
from ueab.vtk_adapter import VTKLegacyAdapter
from ueab.vtu_adapter import VTUAdapter


def create_default_registry() -> AdapterRegistry:
    """Build the default Phase 6 adapter registry."""
    registry = AdapterRegistry()
    registry.register(ManifestAdapter())
    registry.register(CSVAdapter())
    registry.register(JSONDataAdapter())
    registry.register(NumPyAdapter())
    registry.register(VTKLegacyAdapter())
    registry.register(VTUAdapter())
    registry.register(Gmsh22Adapter())
    registry.register(HDF5Adapter())
    return registry


def _resolve_adapter(
    registry: AdapterRegistry,
    path: Path,
    format_id: str | None,
) -> FormatAdapter:
    if format_id is not None:
        return registry.get(format_id)
    return registry.detect(path)


def _cmd_formats(registry: AdapterRegistry, as_json: bool) -> int:
    caps = registry.list_capabilities()
    if as_json:
        payload = [
            {
                "format_id": c.format_id,
                "format_version": c.format_version,
                "extensions": list(c.extensions),
                "supported_kinds": sorted(k.value for k in c.supported_kinds),
                "can_inspect": c.can_inspect,
                "can_validate": c.can_validate,
                "can_read": c.can_read,
                "can_write": c.can_write,
            }
            for c in caps
        ]
        print(canonical_json_str(payload))
        return 0

    for c in caps:
        exts = ", ".join(c.extensions) or "(none)"
        print(
            f"{c.format_id} (v{c.format_version}) | extensions: {exts} | "
            f"inspect={c.can_inspect} validate={c.can_validate} "
            f"read={c.can_read} write={c.can_write}"
        )
    return 0


def _cmd_inspect(
    registry: AdapterRegistry,
    path: Path,
    format_id: str | None,
    as_json: bool,
) -> int:
    adapter = _resolve_adapter(registry, path, format_id)
    record = adapter.inspect(path)
    fingerprint = canonical_sha256(record.metadata)
    if as_json:
        print(
            canonical_json_str(
                {
                    "adapter": adapter.capabilities.format_id,
                    "metadata_sha256": fingerprint,
                    "record": record,
                }
            )
        )
        return 0

    meta = record.metadata
    print(f"Format: {meta.format_id} (v{meta.format_version})")
    print(f"Kind: {meta.artifact_kind.value}")
    print(f"Shape: {meta.shape}")
    print(f"Dtype: {meta.dtype}")
    print(f"Unit: {meta.unit.symbol if meta.unit else None}")
    print(f"Metadata SHA-256: {fingerprint}")
    return 0


def _cmd_validate(
    registry: AdapterRegistry,
    path: Path,
    format_id: str | None,
    as_json: bool,
) -> int:
    adapter = _resolve_adapter(registry, path, format_id)
    report = adapter.validate(path)
    if as_json:
        print(canonical_json_str(report))
    else:
        print(
            f"Status: {report.status.value} | is_valid={report.is_valid} | "
            f"content_verified={report.content_verified}"
        )
        for warning in report.warnings:
            print(f"WARNING [{warning.code}]: {warning.message}")
        for error in report.errors:
            print(f"ERROR: {error}", file=sys.stderr)
    return 0 if report.is_valid else 1


def _cmd_convert(
    registry: AdapterRegistry,
    source: Path,
    destination: Path,
    source_format: str | None,
    destination_format: str | None,
    target_dtype: str | None,
    approve: list[str],
    as_json: bool,
) -> int:
    result = convert_artifact(
        source,
        destination,
        registry,
        source_format=source_format,
        destination_format=destination_format,
        target_dtype=target_dtype,
        approved_decisions=frozenset(approve),
    )
    if as_json:
        print(
            canonical_json_str(
                {
                    "output_path": str(result.output_path),
                    "plan": result.plan,
                    "validation": result.validation_report,
                }
            )
        )
    else:
        print(
            f"Converted {result.plan.source_format} -> {result.plan.destination_format}: "
            f"{result.output_path} (status={result.validation_report.status.value})"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Create the UEAB CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="ueab",
        description="Universal Engineering Artifact Bridge CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    formats_parser = subparsers.add_parser("formats", help="List registered format adapters.")
    formats_parser.add_argument("--json", action="store_true", help="Output canonical JSON.")

    inspect_parser = subparsers.add_parser("inspect", help="Inspect an engineering artifact.")
    inspect_parser.add_argument("path", type=Path, help="Path to the artifact file.")
    inspect_parser.add_argument("--format", dest="format_id", help="Explicit format identifier.")
    inspect_parser.add_argument("--json", action="store_true", help="Output canonical JSON.")

    validate_parser = subparsers.add_parser("validate", help="Validate an engineering artifact.")
    validate_parser.add_argument("path", type=Path, help="Path to the artifact file.")
    validate_parser.add_argument("--format", dest="format_id", help="Explicit format identifier.")
    validate_parser.add_argument("--json", action="store_true", help="Output canonical JSON.")

    convert_parser = subparsers.add_parser("convert", help="Convert an engineering artifact.")
    convert_parser.add_argument("source", type=Path, help="Source artifact path.")
    convert_parser.add_argument("destination", type=Path, help="Destination artifact path.")
    convert_parser.add_argument("--from", dest="source_format", help="Source format ID.")
    convert_parser.add_argument("--to", dest="destination_format", help="Destination format ID.")
    convert_parser.add_argument("--dtype", dest="target_dtype", help="Target dtype.")
    convert_parser.add_argument(
        "--approve",
        action="append",
        default=[],
        help="Approve a required conversion decision ID.",
    )
    convert_parser.add_argument("--json", action="store_true", help="Output canonical JSON.")

    mesh_parser = subparsers.add_parser("mesh", help="Scientific mesh operations.")
    mesh_sub = mesh_parser.add_subparsers(dest="mesh_command", required=True)

    m_inspect = mesh_sub.add_parser("inspect", help="Inspect a mesh file.")
    m_inspect.add_argument("path", type=Path, help="Mesh file path.")
    m_inspect.add_argument("--format", dest="format_id", help="Explicit mesh format ID.")
    m_inspect.add_argument("--json", action="store_true", help="Output canonical JSON.")

    m_validate = mesh_sub.add_parser(
        "validate", help="Validate mesh structure, geometry, and fields."
    )
    m_validate.add_argument("path", type=Path, help="Mesh file path.")
    m_validate.add_argument("--format", dest="format_id", help="Explicit mesh format ID.")
    m_validate.add_argument("--json", action="store_true", help="Output canonical JSON.")

    m_quality = mesh_sub.add_parser("quality", help="Analyze mesh geometric quality metrics.")
    m_quality.add_argument("path", type=Path, help="Mesh file path.")
    m_quality.add_argument("--format", dest="format_id", help="Explicit mesh format ID.")
    m_quality.add_argument(
        "--jacobians", action="store_true", help="Include isoparametric Jacobians."
    )
    m_quality.add_argument(
        "--histograms", action="store_true", help="Include metric distributions and histograms."
    )
    m_quality.add_argument(
        "--topology", action="store_true", help="Include manifold/topology diagnostics."
    )
    m_quality.add_argument("--policy", type=Path, help="JSON quality policy configuration path.")
    m_quality.add_argument("--json", action="store_true", help="Output canonical JSON.")

    m_diff = mesh_sub.add_parser("diff", help="Quantitative scientific mesh and field comparison.")
    m_diff.add_argument("reference", type=Path, help="Reference mesh path.")
    m_diff.add_argument("candidate", type=Path, help="Candidate mesh path.")
    m_diff.add_argument(
        "--correspondence",
        choices=[c.value for c in CorrespondencePolicy],
        default=CorrespondencePolicy.INDEX_ORDER.value,
        help="Entity correspondence policy.",
    )
    m_diff.add_argument("--atol", type=float, default=1e-9, help="Absolute tolerance.")
    m_diff.add_argument("--rtol", type=float, default=1e-9, help="Relative tolerance.")
    m_diff.add_argument(
        "--allow-unit-conversion", action="store_true", help="Convert compatible units."
    )
    m_diff.add_argument("--json", action="store_true", help="Output canonical JSON.")

    m_integrate = mesh_sub.add_parser(
        "integrate", help="Integrate a scalar field over a mesh domain."
    )
    m_integrate.add_argument("path", type=Path, help="Mesh file path.")
    m_integrate.add_argument("--field", required=True, help="Scalar field name.")
    m_integrate.add_argument("--region", default="all", help="Region name or 'all'.")
    m_integrate.add_argument("--step", type=int, dest="step_index", help="Time-step index.")
    m_integrate.add_argument("--json", action="store_true", help="Output canonical JSON.")

    m_cons = mesh_sub.add_parser(
        "conservation", help="Compare domain scalar integrals between two meshes."
    )
    m_cons.add_argument("reference", type=Path, help="Reference mesh path.")
    m_cons.add_argument("candidate", type=Path, help="Candidate mesh path.")
    m_cons.add_argument("--field", required=True, help="Scalar field name.")
    m_cons.add_argument("--region", default="all", help="Region name or 'all'.")
    m_cons.add_argument("--step", type=int, dest="step_index", help="Time-step index.")
    m_cons.add_argument("--atol", type=float, default=1e-9, help="Absolute tolerance.")
    m_cons.add_argument("--rtol", type=float, default=1e-9, help="Relative tolerance.")
    m_cons.add_argument("--json", action="store_true", help="Output canonical JSON.")

    m_fields = mesh_sub.add_parser("fields", help="Inspect mesh scientific fields.")
    m_fields.add_argument("path", type=Path, help="Mesh file path.")
    m_fields.add_argument("--format", dest="format_id", help="Explicit mesh format ID.")
    m_fields.add_argument("--step", type=int, dest="step_index", help="Filter by time-step index.")
    m_fields.add_argument("--json", action="store_true", help="Output canonical JSON.")

    m_compare = mesh_sub.add_parser("compare", help="Verify scientific equivalence of two meshes.")
    m_compare.add_argument("mesh_a", type=Path, help="First mesh path.")
    m_compare.add_argument("mesh_b", type=Path, help="Second mesh path.")
    m_compare.add_argument("--atol", type=float, default=1e-9, help="Absolute tolerance.")
    m_compare.add_argument("--rtol", type=float, default=1e-9, help="Relative tolerance.")
    m_compare.add_argument(
        "--sidecar-aware",
        action="store_true",
        help="Verify and incorporate .ueab.json sidecar metadata during comparison.",
    )
    m_compare.add_argument("--json", action="store_true", help="Output canonical JSON.")

    m_convert = mesh_sub.add_parser("convert", help="Convert a mesh file.")
    m_convert.add_argument("source", type=Path, help="Source mesh path.")
    m_convert.add_argument("destination", type=Path, help="Destination mesh path.")
    m_convert.add_argument("--from", dest="source_format", help="Source mesh format ID.")
    m_convert.add_argument("--to", dest="target_format", help="Target mesh format ID.")
    m_convert.add_argument(
        "--approve",
        action="append",
        default=[],
        help="Approve a required mesh conversion decision ID.",
    )
    m_convert.add_argument(
        "--with-sidecar",
        action="store_true",
        help="Verify source sidecar (if present) and publish coupled output sidecar.",
    )
    m_convert.add_argument("--json", action="store_true", help="Output canonical JSON.")

    batch_parser = subparsers.add_parser("batch", help="Batch conversion automation.")
    batch_sub = batch_parser.add_subparsers(dest="batch_command", required=True)

    b_plan = batch_sub.add_parser("plan", help="Validate and plan a batch job.")
    b_plan.add_argument("config", type=Path, help="Batch JSON config path.")
    b_plan.add_argument("--json", action="store_true", help="Output canonical JSON.")

    b_run = batch_sub.add_parser("run", help="Execute a batch job.")
    b_run.add_argument("config", type=Path, help="Batch JSON config path.")
    b_run.add_argument("--dry-run", action="store_true", help="Plan only without writing outputs.")
    b_run.add_argument("--workers", type=int, help="Override bounded worker count.")
    b_run.add_argument(
        "--fail-fast", action="store_true", help="Stop scheduling after first error."
    )
    b_run.add_argument("--resume", type=Path, help="Checkpoint file to resume from.")
    b_run.add_argument("--json", action="store_true", help="Output canonical JSON.")

    b_status = batch_sub.add_parser("status", help="Inspect a batch checkpoint.")
    b_status.add_argument("checkpoint", type=Path, help="Checkpoint JSON path.")
    b_status.add_argument("--json", action="store_true", help="Output canonical JSON.")

    b_resume = batch_sub.add_parser("resume", help="Resume a batch job from a checkpoint.")
    b_resume.add_argument("config", type=Path, help="Batch JSON config path.")
    b_resume.add_argument("checkpoint", type=Path, help="Checkpoint JSON path.")
    b_resume.add_argument("--json", action="store_true", help="Output canonical JSON.")

    b_verify = batch_sub.add_parser("verify", help="Verify actual artifacts against a checkpoint.")
    b_verify.add_argument("checkpoint", type=Path, help="Checkpoint JSON path.")
    b_verify.add_argument("--json", action="store_true", help="Output canonical JSON.")

    sc_parser = subparsers.add_parser("sidecar", help="Verified metadata sidecar operations.")
    sc_sub = sc_parser.add_subparsers(dest="sidecar_command", required=True)

    sc_create = sc_sub.add_parser("create", help="Create a verified .ueab.json sidecar.")
    sc_create.add_argument("artifact", type=Path, help="Artifact file path.")
    sc_create.add_argument("--format", dest="format_id", help="Artifact format identifier.")
    sc_create.add_argument("--out", type=Path, help="Output sidecar path.")
    sc_create.add_argument("--json", action="store_true", help="Output canonical JSON.")

    sc_inspect = sc_sub.add_parser("inspect", help="Inspect a sidecar file.")
    sc_inspect.add_argument("sidecar", type=Path, help="Sidecar file path.")
    sc_inspect.add_argument("--json", action="store_true", help="Output canonical JSON.")

    sc_verify = sc_sub.add_parser("verify", help="Verify sidecar binding against an artifact.")
    sc_verify.add_argument("artifact", type=Path, help="Artifact file path.")
    sc_verify.add_argument("sidecar", type=Path, help="Sidecar file path.")
    sc_verify.add_argument("--json", action="store_true", help="Output canonical JSON.")

    prov_parser = subparsers.add_parser(
        "provenance", help="Provenance inspection and verification."
    )
    prov_sub = prov_parser.add_subparsers(dest="prov_command", required=True)

    p_inspect = prov_sub.add_parser("inspect", help="Inspect provenance metadata.")
    p_inspect.add_argument("path", type=Path, help="Provenance or sidecar JSON path.")
    p_inspect.add_argument("--json", action="store_true", help="Output canonical JSON.")

    p_verify = prov_sub.add_parser("verify", help="Verify provenance plan fingerprint.")
    p_verify.add_argument("path", type=Path, help="Provenance or sidecar JSON path.")
    p_verify.add_argument("--json", action="store_true", help="Output canonical JSON.")

    return parser


def _cmd_mesh(args: argparse.Namespace) -> int:
    if args.mesh_command == "inspect":
        mesh = load_mesh(args.path, format_id=args.format_id)
        bbox = compute_bounding_box(mesh)
        counts: dict[str, int] = {}
        for cell in mesh.topology.cells:
            counts[cell.cell_type.value] = counts.get(cell.cell_type.value, 0) + 1
        field_inv = [
            {
                "name": f.name,
                "association": f.association.value,
                "rank": f.tensor_rank,
                "dtype": f.dtype,
            }
            for f in mesh.fields.fields
        ]
        summary = {
            "format_id": mesh.metadata.format_id,
            "point_count": len(mesh.geometry.points),
            "cell_count": len(mesh.topology.cells),
            "cell_type_distribution": counts,
            "bounding_box": list(bbox) if bbox is not None else None,
            "coordinate_unit": mesh.geometry.coordinate_unit.symbol
            if mesh.geometry.coordinate_unit
            else None,
            "fields": field_inv,
        }
        if args.json:
            print(canonical_json_str(summary))
        else:
            print(
                f"Mesh ({summary['format_id']}): points={summary['point_count']}, "
                f"cells={summary['cell_count']}, types={counts}, bbox={bbox}"
            )
        return 0

    if args.mesh_command == "validate":
        report = validate_mesh_file(args.path, format_id=args.format_id)
        if args.json:
            print(canonical_json_str(report))
        else:
            print(
                f"structural={report.structural_valid} geometric={report.geometric_valid} "
                f"physical={report.physical_metadata_valid} "
                f"integrity={report.file_integrity_verified}"
            )
            for err in report.errors:
                print(f"ERROR: {err}", file=sys.stderr)
        return 0 if report.is_valid else 1

    if args.mesh_command == "quality":
        if args.histograms or args.topology or args.policy is not None:
            mesh = load_mesh(args.path, format_id=args.format_id)
            pol = load_quality_policy(args.policy) if args.policy is not None else None
            assess = evaluate_mesh_quality(
                mesh,
                policy=pol,
                include_jacobians=args.jacobians or pol is not None,
                include_topology=args.topology
                or (pol is not None and pol.require_topological_validity),
            )
            if args.json:
                print(canonical_json_str(assess))
            else:
                print(
                    f"Quality: points={assess.quality.point_count}, "
                    f"cells={assess.quality.cell_count}, "
                    f"policy_passed={assess.policy_passed}, issues={len(assess.issues)}"
                )
            return 0 if assess.policy_passed else 1

        q = analyze_mesh_quality_file(args.path, format_id=args.format_id)
        jac = (
            analyze_mesh_jacobians_file(args.path, format_id=args.format_id)
            if args.jacobians
            else None
        )
        if args.json:
            payload = {"quality": q, "jacobians": jac} if jac is not None else q
            print(canonical_json_str(payload))
        else:
            print(
                f"Quality: points={q.point_count}, cells={q.cell_count}, "
                f"degenerate={len(q.degenerate_cell_ids)}, inverted={len(q.inverted_cell_ids)}"
            )
            if jac is not None:
                print(
                    f"Jacobians: degenerate={len(jac.degenerate_cell_ids)}, "
                    f"inverted={len(jac.inverted_cell_ids)}, "
                    f"unsupported={len(jac.unsupported_cell_ids)}"
                )
            for lim in q.limitations:
                print(f"LIMITATION: {lim}")
        return 0

    if args.mesh_command == "diff":
        ref_m = load_mesh(args.reference)
        cand_m = load_mesh(args.candidate)
        rep = compare_meshes_quantitative(
            ref_m,
            cand_m,
            correspondence=CorrespondencePolicy(args.correspondence),
            atol=args.atol,
            rtol=args.rtol,
            allow_unit_conversion=args.allow_unit_conversion,
        )
        if args.json:
            print(canonical_json_str(rep))
        else:
            print(
                f"Diff: classification={rep.overall_classification.value}, "
                f"fields_eq={rep.fields_equivalent}, geom_eq={rep.geometrically_equivalent}"
            )
        return (
            0
            if rep.overall_classification.value in ("exact_match", "numeric_within_tolerance")
            else 1
        )

    if args.mesh_command == "integrate":
        mesh = load_mesh(args.path)
        irep = integrate_scalar_field(
            mesh, args.field, region=args.region, step_index=args.step_index
        )
        if args.json:
            print(canonical_json_str(irep))
        else:
            print(
                f"Integral({irep.field_name}, region={irep.region}): {irep.integral_value} "
                f"[{irep.integration_method}]"
            )
        return 0

    if args.mesh_command == "conservation":
        ref_m = load_mesh(args.reference)
        cand_m = load_mesh(args.candidate)
        crep = compare_conservation(
            ref_m,
            cand_m,
            args.field,
            region=args.region,
            step_index=args.step_index,
            atol=args.atol,
            rtol=args.rtol,
        )
        if args.json:
            print(canonical_json_str(crep))
        else:
            print(
                f"Conservation({crep.field_name}): ref={crep.reference_integral} "
                f"cand={crep.candidate_integral} diff={crep.absolute_difference} "
                f"({crep.classification.value})"
            )
        return 0 if crep.classification.value in ("exact_match", "numeric_within_tolerance") else 1

    if args.mesh_command == "fields":
        mesh = load_mesh(args.path, format_id=args.format_id)
        selected = [
            f
            for f in mesh.fields.fields
            if args.step_index is None
            or (f.time_step is not None and f.time_step.step_index == args.step_index)
        ]
        summary_fields = [
            {
                "name": f.name,
                "association": f.association.value,
                "tensor_rank": f.tensor_rank,
                "dtype": f.dtype,
                "count": len(f.values),
                "step_index": f.time_step.step_index if f.time_step else None,
                "time_value": f.time_step.time_value if f.time_step else None,
            }
            for f in selected
        ]
        if args.json:
            print(canonical_json_str(summary_fields))
        else:
            for item in summary_fields:
                print(
                    f"{item['name']} ({item['association']}, rank={item['tensor_rank']}, "
                    f"count={item['count']}, step={item['step_index']}, t={item['time_value']})"
                )
        return 0

    if args.mesh_command == "compare":
        equiv = compare_mesh_files(
            args.mesh_a,
            args.mesh_b,
            atol=args.atol,
            rtol=args.rtol,
            sidecar_aware=args.sidecar_aware,
        )
        if args.json:
            print(canonical_json_str(equiv))
        else:
            print(f"Equivalent={equiv.is_equivalent} exact_coords={equiv.exact_coordinates}")
            for diff in equiv.differences:
                print(f"DIFF: {diff}")
        return 0 if equiv.is_equivalent else 1

    if args.mesh_command == "convert":
        res = convert_mesh_file(
            args.source,
            args.destination,
            source_format=args.source_format,
            target_format=args.target_format,
            approved_decisions=frozenset(args.approve),
            with_sidecar=args.with_sidecar,
        )
        if args.json:
            print(
                canonical_json_str(
                    {
                        "output_path": str(res.output_path),
                        "plan": res.plan,
                        "validation": res.validation_report,
                        "loss_manifest": res.loss_manifest,
                    }
                )
            )
        else:
            print(
                f"Converted mesh {res.plan.source_format} -> {res.plan.destination_format}: "
                f"{res.output_path}"
            )
        return 0

    return 2


def _cmd_batch(args: argparse.Namespace) -> int:
    if args.batch_command == "plan":
        job = load_batch_job(args.config)
        plan = plan_batch(job)
        if args.json:
            print(canonical_json_str(plan))
        else:
            print(
                f"Batch Plan '{plan.batch_id}': items={len(plan.items)}, "
                f"fingerprint={plan.plan_fingerprint[:12]}..."
            )
        return 0

    if args.batch_command in ("run", "resume"):
        job = load_batch_job(args.config)
        if args.batch_command == "run":
            policy = job.policy
            if args.workers is not None:
                policy = replace(policy, max_workers=args.workers)
            if args.fail_fast:
                policy = replace(policy, fail_fast=True)
            job = replace(job, policy=policy)
            res = run_batch(
                job,
                dry_run=args.dry_run,
                resume_checkpoint_path=args.resume,
            )
        else:
            res = run_batch(job, resume_checkpoint_path=args.checkpoint)

        if args.json:
            print(canonical_json_str(res))
        else:
            print(
                f"Batch '{res.batch_id}': status={res.status.value}, "
                f"items={len(res.results)}, failures={len(res.failures)}"
            )
        return 0 if res.status in (BatchStatus.COMPLETED, BatchStatus.PLANNED) else 1

    if args.batch_command == "status":
        ckpt = load_batch_checkpoint(args.checkpoint)
        if args.json:
            print(canonical_json_str(ckpt))
        else:
            print(
                f"Checkpoint '{ckpt.batch_id}': "
                f"items={len(ckpt.items)}, updated={ckpt.updated_at_utc}"
            )
        return 0

    if args.batch_command == "verify":
        ok, errors = verify_batch_checkpoint(args.checkpoint)
        if args.json:
            print(canonical_json_str({"valid": ok, "errors": errors}))
        else:
            print(f"Checkpoint valid={ok}")
            for err in errors:
                print(f"ERROR: {err}", file=sys.stderr)
        return 0 if ok else 1

    return 2


def _cmd_sidecar(registry: AdapterRegistry, args: argparse.Namespace) -> int:
    if args.sidecar_command == "create":
        fmt = args.format_id or registry.detect(args.artifact).capabilities.format_id
        mesh = (
            load_mesh(args.artifact, format_id=fmt)
            if fmt in ("vtk-legacy-ascii", "gmsh-msh2")
            else None
        )
        out_path, sc = create_sidecar(args.artifact, args.out, artifact_format=fmt, mesh=mesh)
        if args.json:
            print(canonical_json_str({"sidecar_path": str(out_path), "sidecar": sc}))
        else:
            print(f"Created sidecar: {out_path} (sha256={sc.artifact_sha256[:12]}...)")
        return 0

    if args.sidecar_command == "inspect":
        sc = inspect_sidecar(args.sidecar)
        if args.json:
            print(canonical_json_str(sc))
        else:
            print(
                f"Sidecar v{sc.sidecar_schema_version}: artifact={sc.artifact_filename} "
                f"format={sc.artifact_format} gen={sc.generation_id}"
            )
        return 0

    if args.sidecar_command == "verify":
        rep = verify_sidecar(args.artifact, args.sidecar)
        if args.json:
            print(canonical_json_str(rep))
        else:
            print(
                f"Sidecar valid={rep.is_valid} sha256_match={rep.artifact_sha256_match} "
                f"gen_match={rep.generation_match}"
            )
            for err in rep.errors:
                print(f"ERROR: {err}", file=sys.stderr)
        return 0 if rep.is_valid else 1

    return 2


def _cmd_provenance(args: argparse.Namespace) -> int:
    rec = inspect_provenance_file(args.path)
    if args.prov_command == "inspect":
        if args.json:
            print(canonical_json_str(rec))
        else:
            print(
                f"Provenance: {rec.get('source_format')} -> {rec.get('destination_format')} "
                f"fp={str(rec.get('plan_fingerprint', ''))[:12]}..."
            )
        return 0

    if args.prov_command == "verify":
        ok, errors = verify_provenance_record(rec)
        if args.json:
            print(canonical_json_str({"valid": ok, "errors": errors}))
        else:
            print(f"Provenance valid={ok}")
            for err in errors:
                print(f"ERROR: {err}", file=sys.stderr)
        return 0 if ok else 1

    return 2


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning an integer exit code."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    registry = create_default_registry()

    try:
        if args.command == "formats":
            return _cmd_formats(registry, as_json=args.json)
        if args.command == "inspect":
            return _cmd_inspect(registry, args.path, args.format_id, as_json=args.json)
        if args.command == "validate":
            return _cmd_validate(registry, args.path, args.format_id, as_json=args.json)
        if args.command == "convert":
            return _cmd_convert(
                registry,
                args.source,
                args.destination,
                args.source_format,
                args.destination_format,
                args.target_dtype,
                args.approve,
                as_json=args.json,
            )
        if args.command == "mesh":
            return _cmd_mesh(args)
        if args.command == "batch":
            return _cmd_batch(args)
        if args.command == "sidecar":
            return _cmd_sidecar(registry, args)
        if args.command == "provenance":
            return _cmd_provenance(args)
    except UEABError as exc:
        if getattr(args, "json", False):
            diag = diagnostic_from_exception(exc, operation=str(args.command))
            print(canonical_json_str({"error": diag}))
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return 2

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
