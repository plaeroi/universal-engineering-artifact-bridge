# UEAB Phase 4 Architecture: Scientific Interoperability & Verification

## New & Extended Modules

- `ueab.mesh_jacobian`: Isoparametric Jacobian matrix, determinant, and scaled Jacobian evaluation for `TETRA` (1-pt), `HEXAHEDRON` (9-pt: $2\times 2\times 2$ Gauss + center), and `WEDGE` (7-pt: 3-pt tri $\times$ 2-pt Gauss + center). `PYRAMID` is explicitly reported as unsupported.
- `ueab.units`: Conservative SI `UNIT_REGISTRY` using `fractions.Fraction` for exact rational scaling and affine `degC` ↔ `K` offsets. Logarithmic units (`dB`, `Np`) and unverified units are rejected.
- `ueab.gmsh_adapter`: Supports `$NodeData` (POINT) and `$ElementData` (CELL) with explicit entity-ID mapping and time-step preservation.
- `ueab.hdf5_adapter`: Defines `HDF5SchemaLayout` (`v1.0`) with `/metadata`, `/geometry/points`, `/topology/*`, `/fields/*`, and `/provenance`. Requires optional `h5py`.
- `ueab.mesh_interchange`: Executes the 12-step transactional conversion pipeline (inspect → validate → plan → approve → write temp → read temp → validate temp → equivalence check → loss manifest → `os.replace` → cleanup on error).
