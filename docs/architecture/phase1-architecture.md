# UEAB Phase 1 Architecture

## Overview

Universal Engineering Artifact Bridge (UEAB) is structured as a zero-runtime-dependency Python 3.11+ package under `src/ueab/`. Its design separates **data interchange contracts**, **safety boundaries**, **format adapters**, and **conversion planning** from any scientific computation.

## Module Map

```text
src/ueab/
├── __init__.py          # Public API exports
├── exceptions.py        # Structured exception hierarchy (UEABError)
├── safety.py            # Bounded parsing, path validation, strict JSON loader
├── serialization.py     # Canonical JSON serialization and SHA-256 fingerprinting
├── contracts.py         # Typed artifact descriptors, metadata, validation reports
├── adapters.py          # FormatAdapter protocol and AdapterCapabilities
├── registry.py          # Deterministic AdapterRegistry
├── planning.py          # ConversionPlan contract and fail-closed planner
├── manifest_adapter.py  # Built-in ueab-manifest (v1.0) reference adapter
└── cli.py               # Minimal CLI (formats, inspect, validate)
```

## Core Invariants

1. **Distinction Between Structural Validation and Content Verification**
   - `ValidationStatus.STRUCTURALLY_VALID`: Metadata and descriptor fields conform to UEAB's schema and invariants, but the underlying data payload was not independently checksum-verified.
   - `ValidationStatus.VERIFIED`: Both structural validation passed and the payload content checksum matched the declared SHA-256 digest.
   - `ValidationStatus.INVALID`: Structural or integrity checks failed.

2. **Explicit Extension Mechanism**
   - Unknown metadata fields are rejected at top-level contract boundaries unless placed in `ArtifactMetadata.extensions` (a bounded JSON-serializable mapping), preventing silent schema drift while preserving domain-specific metadata.

3. **Fail-Closed Conversion Planning**
   - `plan_conversion` inspects source and destination `AdapterCapabilities`, `ArtifactMetadata`, and requested options.
   - Any unsupported transformation, unverified unit conversion, coordinate-frame mismatch, or precision-reducing cast is either rejected with `UnsupportedConversionError` or recorded with explicit `InformationLoss` and `UserDecision` requirements.

4. **Bounded Resource Consumption**
   - `SafetyLimits` bounds file size, JSON depth, string length, collection length, and array rank/elements so untrusted inputs cannot exhaust memory or stack frames.
