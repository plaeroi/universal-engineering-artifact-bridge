"""Tests for batch planning, bounded execution, checkpoints, recovery, and CLI."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from ueab.batch import (
    BatchItem,
    BatchJob,
    BatchPolicy,
    BatchStatus,
    load_batch_job,
    plan_batch,
    run_batch,
    verify_batch_checkpoint,
)
from ueab.cli import main
from ueab.exceptions import ValidationError


def test_batch_preflight_rejects_collisions_and_overlaps(tmp_path: Path) -> None:
    a = tmp_path / "a.csv"
    b = tmp_path / "b.csv"
    a.write_text("x\n1\n", encoding="utf-8")
    b.write_text("x\n2\n", encoding="utf-8")

    # Duplicate destination
    dup_dst_job = BatchJob(
        batch_id="dup-dst",
        base_dir=str(tmp_path),
        items=(
            BatchItem("i1", "a.csv", "out.json"),
            BatchItem("i2", "b.csv", "out.json"),
        ),
    )
    with pytest.raises(ValidationError) as exc_dup:
        plan_batch(dup_dst_job)
    assert exc_dup.value.code == "duplicate_destination"

    # Destination of i1 is source of i2
    overlap_job = BatchJob(
        batch_id="overlap",
        base_dir=str(tmp_path),
        items=(
            BatchItem("i1", "a.csv", "b.csv"),
            BatchItem("i2", "b.csv", "c.json"),
        ),
    )
    with pytest.raises(ValidationError) as exc_ov:
        plan_batch(overlap_job)
    assert exc_ov.value.code == "batch_path_overlap"


def test_batch_execution_dry_run_idempotency_and_invalidation(tmp_path: Path) -> None:
    src1 = tmp_path / "one.csv"
    src2 = tmp_path / "two.csv"
    src1.write_text("k,v\n1,2\n", encoding="utf-8")
    src2.write_text("k,v\n3,4\n", encoding="utf-8")
    ckpt = tmp_path / "batch.ckpt.json"

    job = BatchJob(
        batch_id="job-1",
        base_dir=str(tmp_path),
        checkpoint_path=str(ckpt),
        policy=BatchPolicy(
            max_workers=2, overwrite_policy="skip_if_unchanged", sidecar_mode="create"
        ),
        items=(
            BatchItem("item-1", "one.csv", "one.json"),
            BatchItem("item-2", "two.csv", "two.json"),
        ),
    )

    # Dry run creates no outputs or checkpoints.
    dry = run_batch(job, dry_run=True)
    assert dry.status == BatchStatus.PLANNED
    assert not (tmp_path / "one.json").exists()
    assert not ckpt.exists()

    # Real run completes both items and creates sidecars + checkpoint.
    res1 = run_batch(job)
    assert res1.status == BatchStatus.COMPLETED
    assert (tmp_path / "one.json.ueab.json").exists()
    assert verify_batch_checkpoint(ckpt)[0] is True

    # Re-run unchanged -> both items skipped_unchanged (idempotent).
    res2 = run_batch(job, resume_checkpoint_path=ckpt)
    assert all(r.status == BatchStatus.SKIPPED_UNCHANGED for r in res2.results)

    # Mutate one.csv -> item-1 invalidated & re-run, item-2 stays skipped_unchanged!
    src1.write_text("k,v\n1,99\n", encoding="utf-8")
    res3 = run_batch(job, resume_checkpoint_path=ckpt)
    assert res3.results[0].status == BatchStatus.COMPLETED
    assert res3.results[0].invalidation_reason == "source_modified"
    assert res3.results[1].status == BatchStatus.SKIPPED_UNCHANGED


def test_batch_cancellation_and_partial_failure_isolation(tmp_path: Path) -> None:
    good = tmp_path / "good.csv"
    bad = tmp_path / "bad.csv"
    good.write_text("a,b\n1,2\n", encoding="utf-8")
    bad.write_text("a,a\n1,2\n", encoding="utf-8")  # duplicate header -> fails

    job = BatchJob(
        batch_id="partial",
        base_dir=str(tmp_path),
        items=(
            BatchItem("good", "good.csv", "good.json"),
            BatchItem("bad", "bad.csv", "bad.json"),
        ),
    )
    res = run_batch(job)
    assert res.status == BatchStatus.PARTIAL_FAILURE
    assert res.results[0].status == BatchStatus.COMPLETED
    assert res.results[1].status == BatchStatus.FAILED
    assert not (tmp_path / "bad.json").exists()

    # Cooperative cancellation before start.
    cancel = threading.Event()
    cancel.set()
    res_cancel = run_batch(job, cancel_event=cancel)
    assert res_cancel.status == BatchStatus.CANCELLED


def test_phase5_cli_batch_sidecar_and_provenance(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    src = tmp_path / "in.csv"
    src.write_text("x,y\n10,20\n", encoding="utf-8")
    cfg = tmp_path / "job.json"
    ckpt = tmp_path / "ckpt.json"
    cfg.write_text(
        json.dumps(
            {
                "batch_id": "cli-batch",
                "checkpoint_path": str(ckpt),
                "policy": {"max_workers": 1, "sidecar_mode": "create"},
                "items": [
                    {"item_id": "c1", "source_path": "in.csv", "destination_path": "out.json"}
                ],
            }
        ),
        encoding="utf-8",
    )

    assert load_batch_job(cfg).batch_id == "cli-batch"
    assert main(["batch", "plan", str(cfg), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["batch_id"] == "cli-batch"

    assert main(["batch", "run", str(cfg), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "completed"

    assert main(["batch", "verify", str(ckpt), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["valid"] is True

    sc = tmp_path / "out.json.ueab.json"
    assert main(["sidecar", "verify", str(tmp_path / "out.json"), str(sc), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["is_valid"] is True

    assert main(["provenance", "inspect", str(sc), "--json"]) == 0
    _ = capsys.readouterr()
