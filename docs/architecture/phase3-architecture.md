# UEAB Phase 3 Architecture: Mesh Topology, Scientific Fields & Interchange

## Module Map

- `ueab.mesh_contracts`: Typed geometry, topology, boundary/region, field, validation, and quality contracts.
- `ueab.mesh_validation`: Four-axis validator (`structural_valid`, `geometric_valid`, `physical_metadata_valid`, `file_integrity_verified`).
- `ueab.mesh_quality`: Scale-aware analytical quality metrics and tetrahedral-decomposition volume diagnostics.
- `ueab.vtk_adapter`: Bounded VTK Legacy ASCII `UNSTRUCTURED_GRID` adapter.
- `ueab.gmsh_adapter`: Bounded Gmsh 2.2 ASCII adapter preserving `$PhysicalNames` and rejecting higher-order elements.
- `ueab.hdf5_adapter`: Optional `h5py` foundation interface.
- `ueab.mesh_interchange`: Conversion planning with explicit loss/renumbering approvals and `verify_mesh_equivalence`.

## Scientific & Security Guarantees

- **No silent fabrication:** Units and coordinate frames are never inferred; `NaN`/`Inf` coordinates and fields are rejected.
- **No silent truncation:** Unsupported higher-order Gmsh elements and binary VTK/Gmsh files are rejected.
- **Bounded parsing:** Token lengths, point counts, cell counts, and file sizes are bounded before large allocations.
- **Loss disclosure:** `MeshConversionPlan` gates field drops, physical-group drops, ID renumbering, and metadata loss behind explicit `UserDecision` approvals.
