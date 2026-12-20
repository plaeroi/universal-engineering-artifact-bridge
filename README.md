# Universal Engineering Artifact Bridge (UEAB)

Simulation teams moving files between tools can start with this **experimental preview**. Exchange meshes and engineering artifacts with checksums, manifests and format-specific validation.

[Release notes](RELEASE_NOTES.md) · [Wider ecosystem and tested integrations](ECOSYSTEM.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [MIT license](LICENSE)

## First run and checks

From a clean checkout with Python 3.14 in an activated virtual environment, run the following commands. Use a fresh working directory for examples that write results.

~~~shell
python -m pip install -e ".[dev,numpy,hdf5]"
ueab mesh quality examples/unit_tet.vtu --jacobians --histograms --topology --json
python -m pytest -q
~~~

Use bounded inputs from known sources. A checksum detects changed content but cannot prove its origin. Quality metrics depend on the supported element type.

**Local-first, typed foundation for trustworthy scientific and engineering artifact interchange.**

UEAB inspects, validates, normalizes, compares, integrates, and converts engineering artifacts, computational meshes, and scientific fields without silently changing physical units, coordinate frames, dtypes, dimensionality, or array shapes.

## Phase 8 Highlights (`v0.8.0`)

- **Reference Elements & Conditioning (`ueab.reference_elements`, `ueab.mesh_jacobian`):** Separated reference-element geometry, Lagrange shape functions, derivatives, and origin-shifted Jacobian evaluation (preventing catastrophic cancellation on large coordinate offsets) with scale-aware conditioning classification.
- **Topology & Quality Distributions (`ueab.mesh_topology`, `ueab.mesh_quality_policy`):** Orphaned point detection, non-manifold face detection, interior face orientation consistency, connected-component counting, descriptive statistics/histograms, and configurable `MeshQualityPolicy`.
- **Quantitative Comparison (`ueab.mesh_comparison`):** Explicit entity correspondence (`index_order`, `entity_id`, `coordinate_bijection`, `explicit_map`), discrete $L_1$/$L_2$/$L_\infty$/RMSE/relative norms, and unit-aware comparison (`allow_unit_conversion`).
- **Conservation Integration (`ueab.conservation`):** Defensible piecewise-constant cell scalar integration ($I = \sum f_c \mu_c$) and $P_1$-simplex centroid quadrature, rejecting inverted/degenerate cells and unsupported interpolation bases.
- **Lock Ownership Tokens (`ueab.publication`):** Advisory file locks record `lock_token`, `pid`, and `hostname` so release checks never delete another owner's lock.

## CLI Usage

```bash
ueab formats
ueab mesh quality examples/unit_tet.vtu --jacobians --histograms --topology --json
ueab mesh diff examples/unit_tet.vtu examples/unit_tet.vtu --correspondence coordinate_bijection --json
ueab mesh integrate examples/unit_tet.vtu --field temperature --json
ueab mesh conservation examples/unit_tet.vtu examples/unit_tet.vtu --field temperature --json
ueab mesh compare examples/unit_tet.vtk examples/unit_tet_with_fields.msh --sidecar-aware --json
```

## Installation

```bash
pip install -e .
pip install -e ".[numpy]"
pip install -e ".[dev,numpy,hdf5]"
```

## License

MIT — see [LICENSE](LICENSE).

## Public preview

Experimental local release. Release checks used Windows with Python 3.14. Other platforms depend on the tested configurations for each component. Format-specific adapters have separate dependencies. Mesh checks do not certify a solver.

After installing development dependencies, run `python -m pytest` from the repository root. See [license](LICENSE), [contributing](CONTRIBUTING.md) and [security reporting](SECURITY.md).
