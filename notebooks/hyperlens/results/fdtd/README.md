# Annular FDTD controls and retained attempts

These files are saved numerical evidence, not a set of uniformly validated devices.
Notebook 08 and `EXECUTION.md` distinguish each calculation's role.

- `radial_comparison_r{64,96,128}_finite_source.json` is the current independent
  continuum comparison. It integrates the actual bounded square Gaussian source,
  calibrates one common complex amplitude in vacuum, then predicts the device
  without another fit. The saved `*_v2` vacuum fields and `layers_2d_r64_yee` /
  `layers_2d_r{96,128}_v2` device fields supply these measurements.
- The older `radial_comparison_r*.json` receipts use a narrow-source point-Hankel
  approximation. They remain available. Correct finite-source integration changes
  the comparison very little and does not close the curved-interface accuracy gate.
- `extrusion_validation.json` compares `layers_extruded_r24` with
  `layers_2d_r24_yee`. It verifies dimensional and per-length power normalization
  for the same discrete grid; it does not establish continuum interface accuracy.
- `layers_finite_h1_r24_pilot` is a finite-height resource and field-storage pilot.
  It is explicitly not converged and supports no quantitative height or imaging claim.
- `vacuum_2d_r24` predates the correction to source-relative callback coordinates;
  `vacuum_2d_r24_sourcefix` records the corrected excitation. The first is an
  invalid attempt, not calibration evidence.
- `layers_2d_r24` predates the correction to material-loss measurement. The `*_yee`
  and `*_v2` cases integrate collocated Yee electric/displacement fields instead.

The independently validated material/slab campaign is stored one directory above
as `fdtd_material_control_reproduced.{json,npz}`. Its original receipt is preserved
as `fdtd_material_control.{json,npz}`. Neither planar result certifies the curved
device. The finite manifests and environment versions are in `../../campaigns/fdtd/`.
