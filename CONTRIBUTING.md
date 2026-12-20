# Contributing to UEAB

Thank you for your interest in contributing to Universal Engineering Artifact Bridge (UEAB).

## Engineering & Scientific Standards

1. **No silent scientific changes:** Never infer physical units, change coordinate frames, reshape arrays, or coerce precision without explicit evidence and approval gates.
2. **Bounded untrusted input:** All parsers must enforce size, nesting, token, and count limits before large allocations.
3. **Zero mandatory runtime dependencies:** Keep the core `ueab` package dependency-free on Python 3.11+. Optional features (`numpy`, `h5py`) must fail cleanly when absent.

## Development Workflow

```bash
pip install -e ".[dev,numpy]"
ruff check .
mypy --strict src/ueab
pytest -v
```

## Pull Requests

- Include regression tests for bug fixes and analytical reference fixtures for numerical/geometric changes.
- Update `CHANGELOG.md` and relevant documentation under `docs/`.
