# UEAB Phase 5 Architecture: Batch Automation, Sidecars & Recovery

## Coupled Artifact + Sidecar Publication

To prevent an interrupted write from leaving a mismatched artifact and sidecar pair, `publish_coupled_artifact_and_sidecar` uses a 3-phase local-filesystem protocol:

1. Stage artifact and sidecar (sharing `generation_id`) to sibling `.part` temporary files with `fsync`.
2. Atomically replace the artifact and sidecar via `os.replace`.
3. Atomically publish `<artifact>.ueab.pub.json` containing `{generation_id, artifact_sha256, sidecar_sha256}` via `os.replace`.

`verify_sidecar` checks the artifact size, artifact SHA-256, filename, and—when `<artifact>.ueab.pub.json` is present—the `generation_id` and `artifact_sha256` inside the pointer. Any crash between steps 2 and 3 is detected as a mixed generation.

## Batch Recovery & Idempotency

- `run_batch` persists item statuses, `item_fingerprint`, `source_sha256`, and `destination_sha256` to a versioned JSON checkpoint (`CHECKPOINT_SCHEMA_VERSION = "1.0"`) via `atomic_write_bytes`.
- On resume, each completed item is re-verified against disk: if `item_fingerprint`, `source_sha256`, or `destination_sha256` differs (or the destination is missing), the cached completion is invalidated with an explicit `invalidation_reason` and re-executed.
