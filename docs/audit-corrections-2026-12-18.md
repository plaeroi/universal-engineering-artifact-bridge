# Conversion confinement and compatibility corrections

convert_artifact now validates both source and destination against root before adapter selection, preflight reads or writes. Explicit format selection cannot bypass confinement. Rejected conversions leave existing destination bytes intact. Inside-root conversions retain their data behavior.

Regression cases cover outside source, outside destination, traversal, explicit/inferred formats, successful confined conversion and symlink escape. The symlink test is skipped when the Windows host does not permit link creation. Existing safe-path checks remain best-effort filesystem checks; they are not an operating-system sandbox against hostile same-user filesystem mutation.

Public enum display and JSON values are preserved. Type/lint corrections include distinct coordinate/cell local names, strict artifact_kind input validation, and portable process-liveness analysis. Adapter protocols, artifact kinds, schema versions, and numerical norm definitions are unchanged.

Full suite, lint, strict typing, packaging and real five-component solver/artifact/verification workflows are required for this local checkpoint. Shared remote storage and secure multi-tenancy are not qualified.
