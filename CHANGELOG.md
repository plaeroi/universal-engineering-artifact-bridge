# Changelog

All notable changes to Universal Engineering Artifact Bridge (UEAB) will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.8.0] - 2026-12-13

### Added
- Separated reference-element shape functions, derivatives, and origin-shifted Jacobian evaluation (`ueab.reference_elements`) with `ElementConditioning` and sample-count diagnostics in `ueab.mesh_jacobian`.
- Topological manifoldness, orientation consistency, orphaned point, and connected-component diagnostics (`ueab.mesh_topology`).
- Quality metric distributions, histograms, and configurable `MeshQualityPolicy` (`ueab.mesh_quality_policy`).
- Quantitative comparison engine (`ueab.mesh_comparison`) with 4 `CorrespondencePolicy` modes, $L_1$/$L_2$/$L_\infty$/RMSE/relative error norms, and unit-aware comparison.
- Defensible domain scalar integration and conservation comparison (`ueab.conservation`).
- Lock-ownership `lock_token` release safeguard in `ueab.publication` and reproducible benchmark harness (`benchmarks/benchmark_suite.py`).
- CLI extensions: `ueab mesh quality --histograms --topology --policy`, `ueab mesh diff`, `ueab mesh integrate`, and `ueab mesh conservation`.

## [0.7.0-rc.1] - 2026-12-13

### Added
- Stale-lock recovery (`clear_stale_lock`), subprocess crash tests, `ueab mesh compare --sidecar-aware`, governance files, and hardened CI workflow.

## [0.6.0] - 2026-12-13

### Added
- Generation-based publication store, `VTUAdapter` (`vtk-xml-vtu`), and deterministic security fuzzing.

## [0.5.0] - 2026-12-13

### Added
- Verified `.ueab.json` sidecars, batch automation engine, durable checkpoints, provenance fingerprinting, and structured diagnostics.

## [0.4.0] - 2026-12-13

### Added
- Gmsh 2.2 `$NodeData`/`$ElementData` fields, isoparametric Jacobian diagnostics, SI unit registry, HDF5 schema layout, and transactional mesh conversion.

## [0.3.0] - 2026-12-13

### Added
- Mesh contracts, 4-axis validation, geometric quality metrics, `VTKLegacyAdapter`, `Gmsh22Adapter`, `HDF5Adapter` stub, and `ueab mesh` CLI.

## [0.2.0] - 2026-12-13

### Added
- `CSVAdapter`, `JSONDataAdapter`, `NumPyAdapter`, conversion engine, and `ueab convert` CLI.

## [0.1.0] - 2026-12-13

### Added
- Phase 1 foundation package, typed contracts, adapter registry, canonical JSON serialization, conversion planning, safety module, `ManifestAdapter`, and minimal CLI.
