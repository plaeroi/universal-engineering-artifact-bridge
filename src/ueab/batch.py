"""Batch conversion planning, bounded execution, durable checkpoints, and recovery."""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ueab._enums import StringEnum
from ueab.converter import convert_artifact
from ueab.csv_adapter import CSVAdapter
from ueab.diagnostics import StructuredDiagnostic, diagnostic_from_exception
from ueab.exceptions import SecurityError, UEABError, ValidationError
from ueab.json_adapter import JSONDataAdapter
from ueab.manifest_adapter import ManifestAdapter
from ueab.mesh_interchange import convert_mesh_file
from ueab.numpy_adapter import NumPyAdapter
from ueab.provenance import compute_plan_fingerprint
from ueab.registry import AdapterRegistry
from ueab.safety import (
    DEFAULT_LIMITS,
    SafetyLimits,
    atomic_write_bytes,
    parse_strict_json,
    read_bounded_bytes,
    validate_safe_path,
)
from ueab.serialization import canonical_json_bytes, canonical_sha256, sha256_hex
from ueab.sidecar import create_sidecar, default_sidecar_path

CHECKPOINT_SCHEMA_VERSION = "1.0"
_MAX_WORKERS_CAP = 16

_JOB_ALLOWED_KEYS = frozenset({"batch_id", "base_dir", "items", "policy", "checkpoint_path"})
_ITEM_ALLOWED_KEYS = frozenset(
    {
        "item_id",
        "source_path",
        "destination_path",
        "source_format",
        "destination_format",
        "kind",
        "target_dtype",
        "approved_decisions",
        "sidecar_path",
    }
)
_POLICY_ALLOWED_KEYS = frozenset(
    {"max_workers", "max_items", "fail_fast", "overwrite_policy", "sidecar_mode"}
)


class BatchStatus(StringEnum):
    """Lifecycle status of a batch job or item."""

    PLANNED = "planned"
    RUNNING = "running"
    COMPLETED = "completed"
    SKIPPED_UNCHANGED = "skipped_unchanged"
    PARTIAL_FAILURE = "partial_failure"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class BatchPolicy:
    """Execution, concurrency, overwrite, and sidecar policies for a batch job."""

    max_workers: int = 1
    max_items: int = 1000
    fail_fast: bool = False
    overwrite_policy: str = "fail_if_exists"
    sidecar_mode: str = "none"

    def __post_init__(self) -> None:
        if self.max_workers < 1 or self.max_workers > _MAX_WORKERS_CAP:
            raise ValidationError(
                f"BatchPolicy.max_workers must be between 1 and {_MAX_WORKERS_CAP}.",
                code="invalid_batch_policy",
            )
        if self.max_items < 1:
            raise ValidationError(
                "BatchPolicy.max_items must be >= 1.", code="invalid_batch_policy"
            )
        if self.overwrite_policy not in ("fail_if_exists", "overwrite", "skip_if_unchanged"):
            raise ValidationError(
                f"Invalid overwrite_policy: {self.overwrite_policy!r}.",
                code="invalid_batch_policy",
            )
        if self.sidecar_mode not in ("none", "create"):
            raise ValidationError(
                f"Invalid sidecar_mode: {self.sidecar_mode!r}.",
                code="invalid_batch_policy",
            )


@dataclass(frozen=True, slots=True)
class BatchItem:
    """Single independent conversion item inside a BatchJob."""

    item_id: str
    source_path: str
    destination_path: str
    source_format: str | None = None
    destination_format: str | None = None
    kind: str = "auto"
    target_dtype: str | None = None
    approved_decisions: tuple[str, ...] = ()
    sidecar_path: str | None = None

    def __post_init__(self) -> None:
        if not self.item_id or not self.item_id.strip():
            raise ValidationError("BatchItem.item_id must be non-empty.", code="invalid_batch_item")
        if self.kind not in ("auto", "artifact", "mesh"):
            raise ValidationError(
                f"Invalid BatchItem.kind: {self.kind!r}.", code="invalid_batch_item"
            )


@dataclass(frozen=True, slots=True)
class BatchJob:
    """Declarative batch conversion job."""

    batch_id: str
    items: tuple[BatchItem, ...]
    base_dir: str | None = None
    policy: BatchPolicy = field(default_factory=BatchPolicy)
    checkpoint_path: str | None = None

    def __post_init__(self) -> None:
        if not self.batch_id or not self.batch_id.strip():
            raise ValidationError("BatchJob.batch_id must be non-empty.", code="invalid_batch_job")
        if not self.items:
            raise ValidationError(
                "BatchJob must contain at least one item.", code="empty_batch_job"
            )


@dataclass(frozen=True, slots=True)
class BatchPlanItem:
    """Resolved preflight item plan."""

    item_id: str
    source_path: str
    destination_path: str
    kind: str
    item_fingerprint: str
    sidecar_path: str | None


@dataclass(frozen=True, slots=True)
class BatchPlan:
    """Machine-readable preflight batch plan."""

    batch_id: str
    plan_fingerprint: str
    items: tuple[BatchPlanItem, ...]
    total_bytes_estimated: int
    can_proceed: bool


@dataclass(frozen=True, slots=True)
class BatchFailure:
    """Structured failure record for a batch item."""

    item_id: str
    diagnostic: StructuredDiagnostic


@dataclass(frozen=True, slots=True)
class BatchProgress:
    """Progress snapshot delivered during batch execution."""

    completed: int
    total: int
    current_item_id: str
    status: BatchStatus


@dataclass(frozen=True, slots=True)
class BatchItemResult:
    """Outcome of executing or skipping a single batch item."""

    item_id: str
    status: BatchStatus
    source_path: str
    destination_path: str
    source_sha256: str | None
    destination_sha256: str | None
    item_fingerprint: str
    sidecar_path: str | None = None
    invalidation_reason: str | None = None
    failure: BatchFailure | None = None
    completed_at_utc: str = field(default_factory=lambda: datetime.now(UTC).isoformat())


@dataclass(frozen=True, slots=True)
class BatchCheckpoint:
    """Durable, versioned JSON checkpoint for resumable batch execution."""

    checkpoint_schema_version: str
    batch_id: str
    plan_fingerprint: str
    items: dict[str, dict[str, Any]]
    updated_at_utc: str


@dataclass(frozen=True, slots=True)
class BatchExecutionResult:
    """Aggregate outcome of a batch run or dry-run."""

    batch_id: str
    status: BatchStatus
    plan: BatchPlan
    results: tuple[BatchItemResult, ...]
    failures: tuple[BatchFailure, ...]
    checkpoint_path: str | None = None
    dry_run: bool = False


def load_batch_job(
    config_path: str | Path,
    *,
    limits: SafetyLimits = DEFAULT_LIMITS,
) -> BatchJob:
    """Load and strictly validate a declarative JSON batch configuration file."""
    safe_cfg = validate_safe_path(config_path, must_exist=True)
    raw = read_bounded_bytes(safe_cfg, limits=limits)
    parsed = parse_strict_json(raw, limits=limits)
    if not isinstance(parsed, dict):
        raise ValidationError("Batch config must be a JSON object.", code="invalid_batch_config")

    unknown = sorted(set(parsed.keys()) - _JOB_ALLOWED_KEYS)
    if unknown:
        raise ValidationError(
            f"Unknown keys in batch config: {unknown}.", code="unknown_config_keys"
        )

    base_dir = parsed.get("base_dir")
    if base_dir is None:
        base_dir = str(safe_cfg.parent)

    policy_raw = parsed.get("policy", {})
    if not isinstance(policy_raw, dict):
        raise ValidationError("Batch policy must be a JSON object.", code="invalid_batch_policy")
    unknown_pol = sorted(set(policy_raw.keys()) - _POLICY_ALLOWED_KEYS)
    if unknown_pol:
        raise ValidationError(f"Unknown policy keys: {unknown_pol}.", code="unknown_config_keys")
    policy = BatchPolicy(
        max_workers=policy_raw.get("max_workers", 1),
        max_items=policy_raw.get("max_items", 1000),
        fail_fast=bool(policy_raw.get("fail_fast", False)),
        overwrite_policy=policy_raw.get("overwrite_policy", "fail_if_exists"),
        sidecar_mode=policy_raw.get("sidecar_mode", "none"),
    )

    items_raw = parsed.get("items")
    if not isinstance(items_raw, list):
        raise ValidationError("Batch config 'items' must be a list.", code="invalid_batch_config")
    items: list[BatchItem] = []
    for idx, entry in enumerate(items_raw):
        if not isinstance(entry, dict):
            raise ValidationError(
                f"Batch item {idx} must be a JSON object.", code="invalid_batch_item"
            )
        unknown_item = sorted(set(entry.keys()) - _ITEM_ALLOWED_KEYS)
        if unknown_item:
            raise ValidationError(
                f"Unknown keys in batch item {idx}: {unknown_item}.",
                code="unknown_config_keys",
            )
        items.append(
            BatchItem(
                item_id=entry.get("item_id", ""),
                source_path=entry.get("source_path", ""),
                destination_path=entry.get("destination_path", ""),
                source_format=entry.get("source_format"),
                destination_format=entry.get("destination_format"),
                kind=entry.get("kind", "auto"),
                target_dtype=entry.get("target_dtype"),
                approved_decisions=tuple(entry.get("approved_decisions", ())),
                sidecar_path=entry.get("sidecar_path"),
            )
        )

    return BatchJob(
        batch_id=parsed.get("batch_id", ""),
        items=tuple(items),
        base_dir=base_dir,
        policy=policy,
        checkpoint_path=parsed.get("checkpoint_path"),
    )


def _resolve_item_path(raw_path: str, base_dir: Path | None, *, must_exist: bool) -> Path:
    p = Path(raw_path)
    if not p.is_absolute() and base_dir is not None:
        p = base_dir / p
    return validate_safe_path(p, root=base_dir, must_exist=must_exist)


def _infer_item_kind(src_path: Path, explicit_kind: str) -> str:
    if explicit_kind != "auto":
        return explicit_kind
    if src_path.suffix.lower() in (".vtk", ".msh", ".h5", ".hdf5"):
        return "mesh"
    return "artifact"


def plan_batch(job: BatchJob, *, limits: SafetyLimits = DEFAULT_LIMITS) -> BatchPlan:
    """Perform preflight validation, collision detection, and deterministic fingerprinting."""
    if len(job.items) > job.policy.max_items:
        raise SecurityError(
            f"Batch item count {len(job.items)} exceeds limit of {job.policy.max_items}.",
            code="batch_item_limit_exceeded",
        )

    base = Path(job.base_dir).resolve() if job.base_dir is not None else None
    seen_ids: set[str] = set()
    src_paths: set[Path] = set()
    dst_paths: set[Path] = set()
    sc_paths: set[Path] = set()
    plan_items: list[BatchPlanItem] = []
    total_bytes = 0

    for item in job.items:
        if item.item_id in seen_ids:
            raise ValidationError(
                f"Duplicate batch item_id: {item.item_id!r}.", code="duplicate_item_id"
            )
        seen_ids.add(item.item_id)

        src = _resolve_item_path(item.source_path, base, must_exist=True)
        dst = _resolve_item_path(item.destination_path, base, must_exist=False)

        if src == dst:
            raise ValidationError(
                f"Batch item '{item.item_id}' has identical source and destination: {src}",
                code="source_destination_collision",
            )
        if dst in dst_paths:
            raise ValidationError(
                f"Duplicate destination path across batch items: {dst}",
                code="duplicate_destination",
            )

        src_size = src.stat().st_size
        if src_size > limits.max_file_bytes:
            raise SecurityError(
                f"Batch item '{item.item_id}' source exceeds max_file_bytes.",
                code="file_too_large",
            )
        total_bytes += src_size

        resolved_sc: Path | None = None
        if job.policy.sidecar_mode == "create" or item.sidecar_path is not None:
            raw_sc = item.sidecar_path or str(default_sidecar_path(dst))
            resolved_sc = _resolve_item_path(raw_sc, base, must_exist=False)
            if resolved_sc in sc_paths or resolved_sc in dst_paths:
                raise ValidationError(
                    f"Conflicting sidecar path: {resolved_sc}",
                    code="sidecar_path_conflict",
                )
            sc_paths.add(resolved_sc)

        src_paths.add(src)
        dst_paths.add(dst)

        kind = _infer_item_kind(src, item.kind)
        item_fp = compute_plan_fingerprint(
            source_format=item.source_format or src.suffix.lower(),
            destination_format=item.destination_format or dst.suffix.lower(),
            options={
                "item_id": item.item_id,
                "kind": kind,
                "target_dtype": item.target_dtype,
                "sidecar_mode": job.policy.sidecar_mode,
            },
            approvals=item.approved_decisions,
        )
        plan_items.append(
            BatchPlanItem(
                item_id=item.item_id,
                source_path=str(src),
                destination_path=str(dst),
                kind=kind,
                item_fingerprint=item_fp,
                sidecar_path=str(resolved_sc) if resolved_sc is not None else None,
            )
        )

    overlaps = src_paths & dst_paths
    if overlaps:
        raise ValidationError(
            f"Source/destination overlap across batch items: {sorted(str(p) for p in overlaps)}",
            code="batch_path_overlap",
        )

    batch_fp = canonical_sha256(
        {
            "batch_id": job.batch_id,
            "items": [asdict(pi) for pi in plan_items],
        }
    )
    return BatchPlan(
        batch_id=job.batch_id,
        plan_fingerprint=batch_fp,
        items=tuple(plan_items),
        total_bytes_estimated=total_bytes,
        can_proceed=True,
    )


def load_batch_checkpoint(
    checkpoint_path: str | Path,
    *,
    limits: SafetyLimits = DEFAULT_LIMITS,
) -> BatchCheckpoint:
    """Load and strictly validate a durable batch checkpoint JSON file."""
    raw = read_bounded_bytes(checkpoint_path, limits=limits)
    parsed = parse_strict_json(raw, limits=limits)
    if not isinstance(parsed, dict):
        raise ValidationError("Checkpoint must be a JSON object.", code="invalid_checkpoint")
    if parsed.get("checkpoint_schema_version") != CHECKPOINT_SCHEMA_VERSION:
        raise ValidationError(
            f"Unsupported checkpoint_schema_version: {parsed.get('checkpoint_schema_version')!r}.",
            code="unsupported_checkpoint_version",
        )
    items = parsed.get("items")
    if not isinstance(items, dict):
        raise ValidationError(
            "Checkpoint 'items' must be a JSON object.", code="invalid_checkpoint"
        )
    return BatchCheckpoint(
        checkpoint_schema_version=parsed["checkpoint_schema_version"],
        batch_id=str(parsed.get("batch_id", "")),
        plan_fingerprint=str(parsed.get("plan_fingerprint", "")),
        items=items,
        updated_at_utc=str(parsed.get("updated_at_utc", "")),
    )


def verify_batch_checkpoint(
    checkpoint_path: str | Path,
    *,
    limits: SafetyLimits = DEFAULT_LIMITS,
) -> tuple[bool, list[str]]:
    """Verify actual source and destination files on disk against checkpoint digests."""
    ckpt = load_batch_checkpoint(checkpoint_path, limits=limits)
    errors: list[str] = []
    for item_id, entry in ckpt.items.items():
        if entry.get("status") not in (
            BatchStatus.COMPLETED.value,
            BatchStatus.SKIPPED_UNCHANGED.value,
        ):
            continue
        src_p = Path(entry["source_path"])
        dst_p = Path(entry["destination_path"])
        if not src_p.is_file():
            errors.append(f"Item '{item_id}' source missing: {src_p}")
            continue
        if not dst_p.is_file():
            errors.append(f"Item '{item_id}' destination missing: {dst_p}")
            continue
        actual_src = sha256_hex(read_bounded_bytes(src_p, limits=limits))
        actual_dst = sha256_hex(read_bounded_bytes(dst_p, limits=limits))
        if actual_src != entry.get("source_sha256"):
            errors.append(f"Item '{item_id}' source modified since checkpoint.")
        if actual_dst != entry.get("destination_sha256"):
            errors.append(f"Item '{item_id}' destination modified since checkpoint.")
    return (len(errors) == 0, errors)


def run_batch(
    job: BatchJob,
    *,
    cancel_event: threading.Event | None = None,
    progress_callback: Callable[[BatchProgress], None] | None = None,
    dry_run: bool = False,
    resume_checkpoint_path: str | Path | None = None,
    limits: SafetyLimits = DEFAULT_LIMITS,
) -> BatchExecutionResult:
    """Execute a batch job with bounded workers, checkpoints, recovery, and idempotency."""
    plan = plan_batch(job, limits=limits)
    if dry_run:
        dry_results = tuple(
            BatchItemResult(
                item_id=pi.item_id,
                status=BatchStatus.PLANNED,
                source_path=pi.source_path,
                destination_path=pi.destination_path,
                source_sha256=None,
                destination_sha256=None,
                item_fingerprint=pi.item_fingerprint,
                sidecar_path=pi.sidecar_path,
            )
            for pi in plan.items
        )
        return BatchExecutionResult(
            batch_id=job.batch_id,
            status=BatchStatus.PLANNED,
            plan=plan,
            results=dry_results,
            failures=(),
            checkpoint_path=job.checkpoint_path,
            dry_run=True,
        )

    ckpt_path_str = str(resume_checkpoint_path) if resume_checkpoint_path else job.checkpoint_path
    prior_ckpt: BatchCheckpoint | None = None
    if ckpt_path_str is not None and Path(ckpt_path_str).exists():
        prior_ckpt = load_batch_checkpoint(ckpt_path_str, limits=limits)

    item_map = {it.item_id: it for it in job.items}
    results_by_id: dict[str, BatchItemResult] = {}
    abort_flag = threading.Event()
    ckpt_lock = threading.Lock()
    checkpoint_state: dict[str, dict[str, Any]] = (
        dict(prior_ckpt.items) if prior_ckpt is not None else {}
    )

    def _save_checkpoint() -> None:
        if ckpt_path_str is None:
            return
        with ckpt_lock:
            payload = {
                "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
                "batch_id": job.batch_id,
                "plan_fingerprint": plan.plan_fingerprint,
                "items": checkpoint_state,
                "updated_at_utc": datetime.now(UTC).isoformat(),
            }
            atomic_write_bytes(Path(ckpt_path_str), canonical_json_bytes(payload))

    def _execute_one(pi: BatchPlanItem) -> BatchItemResult:
        if (cancel_event is not None and cancel_event.is_set()) or abort_flag.is_set():
            return BatchItemResult(
                item_id=pi.item_id,
                status=BatchStatus.CANCELLED,
                source_path=pi.source_path,
                destination_path=pi.destination_path,
                source_sha256=None,
                destination_sha256=None,
                item_fingerprint=pi.item_fingerprint,
            )

        src_p = Path(pi.source_path)
        dst_p = Path(pi.destination_path)
        src_sha = sha256_hex(read_bounded_bytes(src_p, limits=limits))
        item = item_map[pi.item_id]

        # Idempotency / recovery check against prior checkpoint.
        invalidation_reason: str | None = None
        if prior_ckpt is not None and pi.item_id in prior_ckpt.items:
            prev = prior_ckpt.items[pi.item_id]
            if prev.get("status") in (
                BatchStatus.COMPLETED.value,
                BatchStatus.SKIPPED_UNCHANGED.value,
            ):
                if prev.get("item_fingerprint") != pi.item_fingerprint:
                    invalidation_reason = "item_plan_changed"
                elif prev.get("source_sha256") != src_sha:
                    invalidation_reason = "source_modified"
                elif not dst_p.is_file():
                    invalidation_reason = "destination_missing"
                else:
                    actual_dst_sha = sha256_hex(read_bounded_bytes(dst_p, limits=limits))
                    if actual_dst_sha != prev.get("destination_sha256"):
                        invalidation_reason = "destination_modified"
                    else:
                        return BatchItemResult(
                            item_id=pi.item_id,
                            status=BatchStatus.SKIPPED_UNCHANGED,
                            source_path=pi.source_path,
                            destination_path=pi.destination_path,
                            source_sha256=src_sha,
                            destination_sha256=actual_dst_sha,
                            item_fingerprint=pi.item_fingerprint,
                            sidecar_path=pi.sidecar_path,
                        )

        if dst_p.exists() and job.policy.overwrite_policy == "fail_if_exists":
            exc = ValidationError(
                f"Destination already exists under overwrite_policy='fail_if_exists': {dst_p}",
                code="destination_exists",
            )
            diag = diagnostic_from_exception(
                exc, operation="batch_convert", affected_artifact=pi.item_id
            )
            return BatchItemResult(
                item_id=pi.item_id,
                status=BatchStatus.FAILED,
                source_path=pi.source_path,
                destination_path=pi.destination_path,
                source_sha256=src_sha,
                destination_sha256=None,
                item_fingerprint=pi.item_fingerprint,
                invalidation_reason=invalidation_reason,
                failure=BatchFailure(item_id=pi.item_id, diagnostic=diag),
            )

        try:
            approvals = frozenset(item.approved_decisions)
            out_mesh = None
            if pi.kind == "mesh":
                mesh_res = convert_mesh_file(
                    src_p,
                    dst_p,
                    source_format=item.source_format,
                    target_format=item.destination_format,
                    approved_decisions=approvals,
                )
                out_mesh = mesh_res.output_mesh
                fmt_id = mesh_res.loss_manifest.destination_format
            else:
                reg = AdapterRegistry()
                reg.register(ManifestAdapter())
                reg.register(CSVAdapter())
                reg.register(JSONDataAdapter())
                reg.register(NumPyAdapter())
                art_res = convert_artifact(
                    src_p,
                    dst_p,
                    reg,
                    source_format=item.source_format,
                    destination_format=item.destination_format,
                    target_dtype=item.target_dtype,
                    approved_decisions=approvals,
                )
                fmt_id = art_res.plan.destination_format

            dst_sha = sha256_hex(read_bounded_bytes(dst_p, limits=limits))
            if pi.sidecar_path is not None:
                create_sidecar(
                    dst_p,
                    pi.sidecar_path,
                    artifact_format=fmt_id,
                    mesh=out_mesh,
                    approved_losses=tuple(sorted(approvals)),
                    limits=limits,
                )

            res = BatchItemResult(
                item_id=pi.item_id,
                status=BatchStatus.COMPLETED,
                source_path=pi.source_path,
                destination_path=pi.destination_path,
                source_sha256=src_sha,
                destination_sha256=dst_sha,
                item_fingerprint=pi.item_fingerprint,
                sidecar_path=pi.sidecar_path,
                invalidation_reason=invalidation_reason,
            )
            with ckpt_lock:
                checkpoint_state[pi.item_id] = {
                    "status": res.status.value,
                    "source_path": res.source_path,
                    "destination_path": res.destination_path,
                    "source_sha256": res.source_sha256,
                    "destination_sha256": res.destination_sha256,
                    "item_fingerprint": res.item_fingerprint,
                    "completed_at_utc": res.completed_at_utc,
                }
            _save_checkpoint()
            return res
        except (UEABError, OSError, Exception) as exc:
            if job.policy.fail_fast:
                abort_flag.set()
            diag = diagnostic_from_exception(
                exc, operation="batch_convert", affected_artifact=pi.item_id
            )
            with ckpt_lock:
                checkpoint_state[pi.item_id] = {
                    "status": BatchStatus.FAILED.value,
                    "source_path": pi.source_path,
                    "destination_path": pi.destination_path,
                    "error_code": diag.code,
                }
            _save_checkpoint()
            return BatchItemResult(
                item_id=pi.item_id,
                status=BatchStatus.FAILED,
                source_path=pi.source_path,
                destination_path=pi.destination_path,
                source_sha256=src_sha,
                destination_sha256=None,
                item_fingerprint=pi.item_fingerprint,
                invalidation_reason=invalidation_reason,
                failure=BatchFailure(item_id=pi.item_id, diagnostic=diag),
            )

    total = len(plan.items)
    if job.policy.max_workers == 1:
        for idx, pi in enumerate(plan.items, start=1):
            res = _execute_one(pi)
            results_by_id[pi.item_id] = res
            if progress_callback is not None:
                progress_callback(BatchProgress(idx, total, pi.item_id, res.status))
    else:
        with ThreadPoolExecutor(max_workers=job.policy.max_workers) as pool:
            futures = {pool.submit(_execute_one, pi): pi for pi in plan.items}
            for done_count, (fut, pi) in enumerate(futures.items(), start=1):
                res = fut.result()
                results_by_id[pi.item_id] = res
                if progress_callback is not None:
                    progress_callback(BatchProgress(done_count, total, pi.item_id, res.status))

    ordered_results = tuple(results_by_id[pi.item_id] for pi in plan.items)
    failures = tuple(r.failure for r in ordered_results if r.failure is not None)

    if any(r.status == BatchStatus.CANCELLED for r in ordered_results):
        overall = BatchStatus.CANCELLED
    elif len(failures) == total:
        overall = BatchStatus.FAILED
    elif failures:
        overall = BatchStatus.PARTIAL_FAILURE
    else:
        overall = BatchStatus.COMPLETED

    return BatchExecutionResult(
        batch_id=job.batch_id,
        status=overall,
        plan=plan,
        results=ordered_results,
        failures=failures,
        checkpoint_path=ckpt_path_str,
        dry_run=False,
    )
