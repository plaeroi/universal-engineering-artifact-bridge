# universal-engineering-artifact-bridge v0.8.0

Experimental preview for local use. Exchange meshes and engineering artifacts with checksums, manifests and format-specific validation.

## Try the release

Use Python 3.14 in an activated virtual environment. Start at the root of a fresh source checkout. The commands below target the core example. See the README for additional interfaces and platform requirements.

~~~shell
python -m pip install -e ".[dev,numpy,hdf5]"
ueab mesh quality examples/unit_tet.vtu --jacobians --histograms --topology --json
~~~

## Verification

150 passed and two skipped. The optional HDF5 check passed separately. These results come from local Windows verification. They exclude hosted CI for this release. No physical validation or security certification is claimed.

## Operating limits and security

Use bounded inputs from known sources. A checksum detects changed content but cannot prove its origin. Quality metrics depend on the supported element type. Follow the private reporting guidance in SECURITY.md. Remove credentials, local paths and proprietary inputs from reproductions.

## Further work

Extend coverage of optional formats and platform-specific paths.
