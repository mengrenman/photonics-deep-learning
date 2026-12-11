# Reusing a solved three-dimensional field

Subsequent FEM3D driver revisions save three additional files next to each
ordinary result: `.mesh.vol.gz`, `.field.sol`, and `.solution.json`. The native
Netgen mesh retains the curved geometry, material tags, and boundaries. The
native grid-function file retains the complete complex HCurl coefficients,
including the internal coefficients reconstructed after static condensation.
The metadata records the specification, source hashes, runtime version, file
hashes, space size, and reconstruction requirements. Existing archives are not
overwritten.

Use the recorded NGSolve environment and `load_solution_archive(metadata_path)`
from `fem3d.py`. The returned dictionary contains `mesh`, `fes`, `magnetic`,
`electric`, `epsilon`, `spec`, and `metadata`. `electric` is already `E/Z0` with
the saved `exp(-i omega t)` convention. The loader verifies the mesh and field
hashes, NGSolve version, material implementation hash, material/boundary labels,
and space size. It reapplies the spherical radial PML, recreates the same
complex HCurl space and essential boundaries, and loads the coefficients.
It does not remesh, re-curve, assemble, or factor a matrix.

For points in the full physical domain, use the existing `sample` helper with
`kind='E'` or `kind='H'` and the saved `mirror_symmetry` flag. This reconstructs
the correct polar/axial-vector mirror parities from the quarter-domain field.
Sampling a denser slice or a new vacuum collection surface is then inexpensive.
The source-support mask used for the figures should remain explicit. Future
driver defaults use 201 points on each slice axis. Resampling improves the
rendering resolution; it does not improve the underlying field accuracy.

The archive metadata itself is hashed in the ordinary result JSON. Native
coefficient serialization is exact in the control below; the native mesh text
serialization introduces very small geometry differences, so bitwise field
agreement is not claimed.

## Measured round-trip control

`fem3d_archive_control.json` and its companion data preserve a deterministic
random complex HCurl field on the quarter-domain four-layer N=2 corrugated
geometry. This is a storage test, not a Maxwell solution. It uses 18,456 degrees
of freedom, geometry order 5, and 252 sample points covering every material,
the PML, and reconstructed mirror quadrants.

- Relative electric-field difference: `1.8605293590253112e-9`.
- Relative magnetic-field difference: `1.1527691269221147e-8`.
- Maximum stored-coefficient difference: `0`.
- Largest material-volume change: `2.006527610731723e-9`.
- Declared storage-control target: `1e-6`; all checks passed.
- Measured elapsed time: `5.425465655978769` seconds; peak RSS: `1.0378570556640625` GiB.

The earlier vacuum and active Stage-1 p6/p7 snapshots remain unchanged and do
not contain these native archives. Their saved complex slices and surfaces are
still valid evidence. A later accepted refinement with the archive feature can
supply denser final device plots without repeating its factorization.
