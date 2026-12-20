# UEAB v0.8.0 Architecture: Numerical Accuracy, Quality, Comparison & Conservation

## Numerical Geometry & Conditioning

- `ueab.reference_elements` separates reference coordinates, Lagrange shape functions $N_i$, partial derivatives $\nabla_\xi N_i$, and physical mapping $x(\xi)$.
- `evaluate_jacobian_columns` shifts vertex coordinates by $p_0$ prior to contraction ($\sum \nabla_\xi N_i = 0$), eliminating catastrophic cancellation on large coordinate offsets (e.g., geocentric or UTM coordinates).
- Element-local determinant tolerances scale with $h_{\text{elem}}^3$.

## Topology, Quality Distributions & Policies

- `ueab.mesh_topology` extracts canonical sorted face keys for incidence counting (boundary=1, interior=2, non-manifold>2) while preserving oriented face winding to detect interior orientation mismatches.
- `ueab.mesh_quality_policy` computes exact descriptive statistics (excluding `None`/nonfinite values while reporting `excluded_count`) and evaluates user-supplied `MeshQualityPolicy` thresholds.

## Quantitative Comparison & Conservation

- `ueab.mesh_comparison` enforces explicit entity correspondence (`index_order`, `entity_id`, `coordinate_bijection`, `explicit_map`) and computes discrete unweighted norms ($L_1, L_2, L_\infty, \text{RMSE}$, relative $L_2$).
- `ueab.conservation` computes $I = \sum f_c \mu_c$ for cell-associated scalar fields and $P_1$ centroid quadrature for `TRIANGLE` and `TETRA` point fields, failing closed on inverted/degenerate cells or unsupported interpolation bases.
