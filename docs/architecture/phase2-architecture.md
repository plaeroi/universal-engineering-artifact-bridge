# UEAB Phase 2 Architecture: Scientific Data Adapters & Conversion Engine

## Overview

Phase 2 extends the UEAB Phase 1 foundation with concrete scientific data adapters (`csv`, `json-data`, `numpy-npy`) and a fail-closed conversion execution engine (`ueab.converter`).

## Conversion Pipeline

```text
Source File
   │
   ▼
[1. Preflight Validation] ──► source_adapter.validate() & read()
   │
   ▼
[2. Conversion Planning]  ──► plan_conversion() + required_user_decisions gate
   │
   ▼
[3. Verified Transform]   ──► CSV ↔ JSON (tabular) | JSON ↔ NumPy (array)
   │
   ▼
[4. Atomic Write]         ──► tempfile.mkstemp() + fsync() + os.replace()
   │
   ▼
[5. Post-Verification]    ──► destination_adapter.validate() & read()
```

## Safety & Optional Dependency Design

- **NumPy is optional:** `ueab.numpy_adapter` imports `numpy` lazily/optionally at module load; environments without `numpy` continue to run `ueab-manifest`, `csv`, and `json-data` without errors, raising `UnsupportedFormatError(code="optional_dependency_missing")` only if `.npy` operations are invoked.
- **No pickle or arbitrary binary deserialization:** `.npy` loading always passes `allow_pickle=False` and rejects `object` or structured/void dtypes. `.npz` archives are intentionally excluded in Phase 2.
- **Atomic writes:** `ueab.safety.atomic_write_bytes` writes to a sibling `.ueab_tmp_*.part` file, flushes and `fsync`s, and atomically replaces the destination via `os.replace`, cleaning up the temp file on any failure.
