# UEAB Phase 6 Architecture: Generation Recovery & VTU Interoperability

## Gate A: Generation-Based Publication & Recovery

`publish_coupled_artifact_and_sidecar` stores immutable generations under `.ueab_gens/<artifact_name>/gen-<id>/` (`artifact`, `sidecar.json`, `status.json`) under an advisory cross-process lock (`<artifact>.ueab.lock`). The publication pointer (`<artifact>.ueab.pub.json`) records both `generation_id` and `previous_generation`.

- **Recovery:** `recover_publication` verifies `current_generation` in `.ueab_gens/`; if corrupted or missing, it falls back to `previous_generation` and restores the artifact, sidecar, and pointer.
- **Limitations:** Cross-process locking is advisory (`O_CREAT | O_EXCL`); uncooperating external processes or network filesystems without atomic `os.replace` are not protected.

## Gate B: VTU XML UnstructuredGrid Subset

`ueab.vtu_adapter.VTUAdapter` parses `.vtu` files using `xml.parsers.expat` with `StartDoctypeDeclHandler`, `EntityDeclHandler`, and `ExternalEntityRefHandler` disabled/blocked, bounding element count, nesting depth, attribute count, and token lengths. Only `UnstructuredGrid` with `format="ascii"` is accepted; `binary`, `appended`, and `compressor` attributes fail closed.
