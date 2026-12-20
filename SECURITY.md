# Security Policy

## Threat Model & Design Principles

Universal Engineering Artifact Bridge (UEAB) is designed to inspect and validate untrusted engineering artifacts locally without executing arbitrary code or silently altering scientific meaning.

Phase 1 enforces the following safeguards:

1. **No arbitrary code execution:** UEAB never uses `pickle`, `eval`, `exec`, or dynamic module imports driven by artifact metadata.
2. **Bounded parsing:** File reads, JSON nesting depth, metadata string/collection sizes, and array dimensions are strictly bounded by configurable safety limits (`ueab.safety.SafetyLimits`).
3. **Strict JSON parsing:** Duplicate JSON keys are rejected at parse time, and nonfinite numeric values (`NaN`, `Infinity`, `-Infinity`) are rejected in metadata.
4. **Safe filesystem access:** Path traversal (`..`), null bytes, non-regular files, and symlinks escaping a configured root directory are rejected when enforced.
5. **Fail-closed conversion planning:** Unsupported transformations, unverified units, and coordinate-frame mismatches fail closed or require explicit user decisions.
6. **Zero runtime network dependency:** UEAB Phase 1 performs no network I/O.

## Reporting a Vulnerability

If you discover a security vulnerability in UEAB, please report it privately to the maintainers with a minimal reproduction case and impact assessment. Do not open public issues for unpatched security vulnerabilities.

## Private disclosure on GitHub

Use **Security → Report a vulnerability** when available. If the option is unavailable, request a private contact without describing the issue publicly. Include affected versions, impact and a small synthetic reproduction. Remove credentials, local account names and proprietary model data.
