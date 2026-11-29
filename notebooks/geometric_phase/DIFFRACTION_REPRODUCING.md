# Reproducing the polarization beam-splitter study

Notebook 05 uses Meep's C++ FDTD engine to solve three-dimensional periodic Maxwell problems.
The Python driver defines the geometry, sources, measurements, and evidence records. The separate
NumPy module projects the measured fields onto outgoing diffraction orders. This study does not
introduce a new native C++ solver. The earlier handwritten C++ FEM is a uniform-slab solver and
does not independently solve these patterned devices.

The canonical analysis source is [`_build/nb05.py`](_build/nb05.py), and the notebook basename is
`05_polarization_beam_splitter.ipynb`. Its generated analysis record is
`results/polarization_beam_splitter_checks.json`. The notebook reads saved numerical data and does
not launch the simulation campaigns described below.

## Environments and CPU ownership

Use the main `photonics-dl` environment for analysis, the lamellar FMM reference, and notebook
execution. The isolated serial environment is `~/anaconda3/envs/photonics-meep`; the isolated MPI
environment is `~/anaconda3/envs/photonics-meep-mpi`. Both Meep environments contain double-precision
Meep 1.35.1, Python 3.12.16, and NumPy 2.5.5. The MPI environment additionally contains MPICH 4.3.2,
mpi4py 4.1.2, and MPI-enabled HDF5/h5py. The exact package URLs are in
[`results/diffraction_mpi_environment/explicit.txt`](results/diffraction_mpi_environment/explicit.txt),
with the package inventory, installation commands, logs, and protected-environment metadata checks
in the same directory. Installation did not change the serial or JAX environment's Conda metadata.

For a separate new environment, the recorded package-selection command is:

```bash
conda create --yes --override-channels --strict-channel-priority -c conda-forge \
  --name photonics-meep-mpi-repeat \
  'python=3.12.16' 'numpy=2.5.5' 'pymeep=1.35.1=mpi_mpich_py312*' \
  mpi4py mpich 'h5py=*=mpi_mpich_*'
```

The explicit inventory pins transitive packages more tightly than this selection command. Use a
new environment name for a reconstruction. Meep documents its MPI Conda builds and recommends
launching Python through `-m mpi4py`, which aborts the MPI job on an unhandled rank exception.
[Installation](https://meep.readthedocs.io/en/stable/Installation/),
[Parallel Meep](https://meep.readthedocs.io/en/stable/Parallel_Meep/).

Run commands below from the topic worktree root. Establish paths without relying on the editable
installation, which points to the main checkout:

```bash
export PHOTONICS_DL_PYTHON="$HOME/anaconda3/envs/photonics-dl/bin/python"
export PHOTONICS_MEEP_PYTHON="$HOME/anaconda3/envs/photonics-meep/bin/python"
export PHOTONICS_MEEP_MPI="$HOME/anaconda3/envs/photonics-meep-mpi"
export PHOTONICS_WORKTREE="$PWD"
export PYTHONPATH="$PHOTONICS_WORKTREE/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
```

Read `~/work/RUNNING.md` and inspect current resource use before allocating cores. The user
confirmed RAM stability on November 29, 2026. The device campaign completed its first two grating
cases on eight cores, `0,4,8,12,16,20,24,28`, then continued the remaining fifteen cases on sixteen
cores, `0,4,8,12,16,20,24,28,32,36,40,44,48,52,56,60`, one core per L3 group. The main runner keeps
one MPI case active at a time. The earlier serial campaigns used two independent slots, `8,12`.
Lightweight checks used CPU `32` before the continuation and CPU `1` during it. These are historical
assignments, not permanent reservations or permission to overlap an active job.

## Numerical conventions and saved observables

The supercell periods are `(2.2,0.55)` and the vacuum wavelength is `1`. Normal incidence permits
five propagating orders: `(mx,my)=(-2,0),(-1,0),(0,0),(1,0),(2,0)`. The structure is periodic in x/y,
with PML in z. Materials are scalar, lossless, nondispersive dielectrics in vacuum. There is no
finite aperture, material dispersion, absorption, substrate, oblique input, or fabrication model.

[`diffraction.py`](diffraction.py) uses time dependence `exp(-i omega t)` and spatial dependence
`exp(+i k dot r)`. It integrates the complex Ex/Ey/Hx/Hy monitor fields against
`exp[-i(kx*x+ky*y)]` using the actual saved coordinates and quadrature weights. Dividing by the
quadrature weight sum gives field amplitudes. For the present xz diffraction plane, the outgoing
right-handed basis is `p=(kz/k0,0,-direction*kx/k0)`, `s=(0,direction,0)`. Thus reflected zero-order
output uses `(x,-y)`, while incident columns and transmitted zero-order output use `(x,y)`.

The driver subtracts the matched incident field only from the zero reflected order. It divides
reflection by the empty front reference and transmission by the empty back reference. With gap g
and bounding height h, the face factors are `exp[-i(kz+k0)g]` for reflection and
`exp[i*k0*h+i*(k0-kz)g]` for transmission. Multiplying transverse unit-vector electric amplitudes
by `sqrt(kz/k0)` makes squared amplitude norms outgoing power fractions. Using the same-output
empty reference cancels common numerical vacuum propagation; it does not remove order-dependent
Yee-grid dispersion.

Each JSON records all orders' complex R/T matrices, plane Fourier coefficients, reference fields,
independent native flux, timing, geometry, numerical settings, and source hashes. Complex values
are encoded as a final `[real,imag]` axis. R/T axes are `(order,output_p_s,input_x_y,real_or_imag)`.
The associated NPZ preserves unprocessed monitor fields, coordinates, and weights at every recording
window, with Ex/Ey/Hx/Hy as the last field axis. A captured near-field slice instead contains
Ex/Ey/Ez. The JSON stores the NPZ's SHA-256 digest and array metadata.

Both incident x/y simulations remain fully three-dimensional. Only the transversely uniform
vacuum reference is reduced exactly to one dimension; rotational symmetry supplies its second
polarization. Native reflected power is the matched incident flux minus total net front flux,
divided by matched incident flux: `R_flux=1-F_front,net/F_front,incident`.
The continuum E/H directional split is a separate diagnostic: finite-grid E/H
interpolation and numerical impedance can prevent exact agreement with native staggered-grid flux.
Intensity plots based on `|E|^2` are not Poynting-flux maps. Local helicity is defined in each
outgoing direction's transverse basis, rather than by reusing laboratory circular components.

## Frozen sources and tests

The maintained driver is [`fdtd_diffraction.py`](fdtd_diffraction.py). Historical campaigns select
the source snapshots explicitly in their saved plans:

| Source | Role | Driver SHA-256 prefix |
| --- | --- | --- |
| Initial pilot | Vacuum and monitor-coordinate pilot records retain their original import-time hash | `cf66dc398d02` |
| `campaigns/snapshots/diffraction_v1/` | Preserved, unexecuted snapshot | `0e7d4efbc511` |
| `campaigns/snapshots/diffraction_v2/` | Serial control and extension campaigns; adds precision/window/shape checks | `c06cb02b2d8c` |
| `campaigns/snapshots/diffraction_v3/` | MPI rank provenance, collective consistency checks, and master-only output | `ff3b04c5670a` |

The v1 snapshot did not generate the initial pilot. Each snapshot's `source_manifest.json` gives
the full hashes. The diffraction module has remained frozen at
`8f93c6d39b4ac6cf78c518f5d01edfef57c8813e97a9f28cdc0f3fd6589783c0` throughout these snapshots.
All MPI ranks execute Meep extraction and collectives; only rank zero writes JSON/NPZ. Rank records
contain CPU affinity, source hashes, and peak RSS. The sum of per-rank RSS peaks is an upper bound,
not a simultaneous total-memory measurement.

The original MPI dispatcher is archived separately as
[`campaigns/snapshots/diffraction_mpi_runner_v1.py`](campaigns/snapshots/diffraction_mpi_runner_v1.py),
SHA-256 prefix `dd6977ee518a`. Earlier MPI manifests, including the main campaign and partition
control, retain that source attribution. The maintained
[`campaigns/run_diffraction_mpi.py`](campaigns/run_diffraction_mpi.py), prefix `d3417dfae41d`, serializes
scalar arguments as `--option=value` so negative scientific notation reaches the driver's parser.
This launcher-only correction leaves the frozen numerical driver unchanged. Its four focused
parsing tests passed in the separate [launcher receipt](results/diffraction_launcher_tests.json);
they are additional to the 88 driver/projection tests below.

The focused tests run without a new 3D simulation:

```bash
taskset -c 32 "$PHOTONICS_MEEP_PYTHON" -B -m pytest --noconftest -q \
  tests/test_geometric_phase_fdtd_diffraction.py tests/test_geometric_phase_diffraction.py
```

`--noconftest` avoids importing JAX through the repository-wide fixture file. Synthetic tests cover
Fourier coordinates/weights, both directions, negative and nonzero-y orders, oblique power, face
phases, local helicity, and grazing rejection. Driver tests cover geometry, validation, exclusive
output creation, and master-only publishing. One tiny 1D vacuum test compares absolute fields,
flux, and time steps against saved 3D data. The earlier v2 receipt remains
[`results/diffraction_tests.json`](results/diffraction_tests.json); the v3 receipt records **88 passed**
in [`results/diffraction_tests_mpi.json`](results/diffraction_tests_mpi.json).

[`results/diffraction_mpi_environment/two_rank_check.json`](results/diffraction_mpi_environment/two_rank_check.json)
verifies two MPI ranks, double precision, parallel HDF5, and individual binding to CPUs 32 and 36.
The saved serial/MPI vacuum comparison covers both observation windows, every complex matrix,
Fourier coefficient, raw field array, coordinate, weight, and native flux. Its maximum differences
are all zero in
[`results/diffraction_mpi_checks/vacuum_equivalence.json`](results/diffraction_mpi_checks/vacuum_equivalence.json).
To repeat that read-only comparison with a fresh receipt name:

```bash
taskset -c 32 "$PHOTONICS_DL_PYTHON" -B \
  notebooks/geometric_phase/campaigns/validate_diffraction_mpi.py \
  --output notebooks/geometric_phase/results/diffraction_mpi_checks/vacuum_equivalence_repeat01.json
```

## Controls, references, and MPI selection

[`campaigns/diffraction_controls_plan.json`](campaigns/diffraction_controls_plan.json) records the
initial vacuum, slab, and lamellar-grating controls. Their execution evidence is in
[`results/diffraction_controls/manifest.json`](results/diffraction_controls/manifest.json).
The separate [extension plan](campaigns/diffraction_extension_plan.json) retains coarse four-fin
pilots and longer-window/narrower-source grating controls, with its own
[manifest](results/diffraction_extension/manifest.json). The initial broad-source grating result
remains unresolved; it was not silently replaced or relabeled as converged. The final device
plan selects relative source bandwidth 0.2 based on the independent lamellar calibration.

The homogeneous control here has epsilon 2.25 and height 0.2. Earlier notebook-04 slab data describe
a different geometry and cannot substitute. The exact transverse-invariant reduction in
[`campaigns/diffraction_slab_control.py`](campaigns/diffraction_slab_control.py) reproduces saved 3D
resolutions 20/40 and refines the 1D grid against Fresnel amplitudes. Its
[receipt](results/diffraction_slab_control.json) stops at resolution 80 with amplitude error
0.00127818 and maximum phase error 0.00246547 rad, passing the 0.002/0.01 targets. The finer result
is explicitly a 1D uniform-slab control. It does not establish patterned-device accuracy.

```bash
taskset -c 32 "$PHOTONICS_MEEP_PYTHON" -B \
  notebooks/geometric_phase/campaigns/diffraction_slab_control.py \
  --output notebooks/geometric_phase/results/diffraction_slab_control_repeat01.json
```

A separate homogeneous slab uses the fin's epsilon 6.25 and height 0.43 to check longitudinal
discretization without transverse corners. Its [bounded control source](campaigns/diffraction_fin_slab_control.py)
and [receipt](results/diffraction_fin_slab_control/receipt.json) cover r40/60/80/160, source bandwidth
0.2, windows 40/80, and r80 padding 0.4/0.40625/0.4125. The separately preserved
[extension source](campaigns/diffraction_fin_slab_extension.py) and
[extension receipt](results/diffraction_fin_slab_extension/receipt.json) add r240 without changing
the earlier source or outputs. Final-window Fresnel amplitude errors decrease from 0.04561376 at
r40 to 0.01026573 at r80 and 0.00291110 at r160. At r240 the amplitude error 0.00128426 and phase
error 0.00156912 rad meet the unchanged 0.002/0.01 targets. The largest 40-to-80 window change in
these saved slab controls is 8.41e-12. The earlier 3D/1D equivalence check used the lower-index,
thinner slab; this new geometry was simulated only through the exact homogeneous 1D reduction.

The two r80 padding changes alter the measured complex amplitudes by at most 2.03e-8. They do
**not** provide a different interior grid registration: the extension's initialization-only
inspection finds identical native Ex coordinates and inverse permittivity at all 49 sampled
points in `z=[-0.3,0.3]`. All coordinates are integer multiples of `1/80`, with zero modulo-grid
offset; a changed cell length or boundary origin does not imply a shifted interior Yee grid.
These are padding controls. The calibration demonstrates longitudinal error in this homogeneous
problem and cannot assign the patterned fins' error budget or certify their convergence.

Both slab scripts use CPU 63, one thread, a 2 GiB child address-space cap, and 120 seconds per
case. The extension's three grid inspections perform zero field steps. To replay into fresh
directories:

```bash
taskset -c 63 "$PHOTONICS_MEEP_PYTHON" -B \
  notebooks/geometric_phase/campaigns/diffraction_fin_slab_control.py \
  --output-dir notebooks/geometric_phase/results/diffraction_fin_slab_control_repeat01

taskset -c 63 "$PHOTONICS_MEEP_PYTHON" -B \
  notebooks/geometric_phase/campaigns/diffraction_fin_slab_extension.py \
  --output-dir notebooks/geometric_phase/results/diffraction_fin_slab_extension_repeat01
```

The extension intentionally binds the original control source hash and original receipt paths;
it does not silently substitute the newly replayed baseline directory.

The independent lamellar reference uses [`campaigns/diffraction_fmm_reference.py`](campaigns/diffraction_fmm_reference.py).
Its exact invariant-y scalar reduction, even/odd truncation ladders, alternate factorization,
crossed-solver reductions, vacuum/slab controls, and resource limits are stored in
[`results/diffraction_reference/reference.json`](results/diffraction_reference/reference.json).
The slower alternate formulation required further refinement, preserved separately in
[`extension.json`](results/diffraction_reference/extension.json). Do not discard the initial failed
cross-family target. Scalar and crossed formulations share scattering algebra, so they are not
wholly independent software implementations.

```bash
taskset -c 32 "$PHOTONICS_DL_PYTHON" -B \
  notebooks/geometric_phase/campaigns/diffraction_fmm_reference.py \
  --output-dir notebooks/geometric_phase/results/diffraction_reference_repeat01
```

The first reference command reproduces the original bounded ladders. The extra alternate cases
can be reproduced individually with `--case LI 192 0` and `--case LI 256 0`; those commands print
JSON to stdout and do not regenerate the extension summary automatically. Apply `timeout 120`
to each standalone command. Keep their outputs
separate and recompute the recorded comparisons before using a replacement reference. Every child
uses one BLAS thread, a 2 GiB address-space limit, and a 120-second limit in the parent campaign.

The [MPI benchmark plan](campaigns/diffraction_mpi_benchmark_plan.json) compares one, four, and eight
ranks on the same resolution-40 grating. The [saved validation](results/diffraction_mpi_benchmark/validation.json)
records device-driver elapsed times of 59.07, 10.04, and 6.40 seconds, respectively. Complex
matrices and Fourier coefficients are identical; maximum native-flux difference is 4.28e-15.
Those measurements selected eight ranks for this campaign. They do not predict speedup at other
grids, on other machines, or under concurrent load; outer launcher wall times are recorded separately.

A later [32-rank allocation probe](campaigns/diffraction_mpi_large_plan.json) repeated the
resolution-60 grating with the same bandwidth and recording windows. Its driver elapsed time was
393.98 seconds, versus 176.62 seconds for the earlier eight-rank case. The probe occupied CPUs
32–63 while the original eight-rank resolution-80 grating was running on distinct cores. These
timings therefore do not isolate rank scaling: both jobs could contend for shared resources, and
the original resolution-80 timing includes that overlap. The
[equivalence receipt](results/diffraction_mpi_large/equivalence.json) records identical complex
matrices, Fourier coefficients, and raw arrays; native flux differs by at most 1.38e-14. Its generic
`serial` input label denotes the eight-rank baseline in this comparison. The
[resource decision](results/diffraction_mpi_large/resource_decision.json) initially retained the
eight-rank campaign, preserving the slower probe and its logs. That decision remains a historical
record; the subsequent isolated allocation comparison below changed the remaining allocation.

The [recorded cache topology](results/diffraction_mpi_cache/topology.json) distinguishes sixteen
L3 groups. The original eight-rank layout used one core in each of eight groups; the contiguous
32-rank probe put four cores in each of eight groups. A separate isolated sixteen-rank probe used
one core in every group. It took 37.67 seconds inside the driver; a fresh isolated eight-rank
confirmation took 164.60 seconds on the same resolution-60 grating. Their corresponding launcher
wall times were 39.96 and 166.57 seconds. The
[full-array comparison](results/diffraction_mpi_confirm/equivalence.json) again found identical
complex amplitudes and fields, with native-flux differences at most 1.38e-14. The
[new allocation decision](results/diffraction_mpi_cache/allocation_decision.json) selects sixteen
ranks for the unstarted cases. Rank count, decomposition, and cache coverage all change together;
this supports the practical allocation choice without isolating a cache cause or guaranteeing
the same speedup for every workload.

## Running a fresh bounded campaign

The original [device plan](campaigns/diffraction_devices_plan.json) contains 17 physical cases: three orientation
patterns at resolutions 40/60/80, lamellar controls at 60/80, and six forward-pattern controls at
resolution 60. The six controls change PML thickness, outer air padding, monitor gap, Courant
factor, source bandwidth, and transverse grid registration. Baseline source bandwidth is 0.2;
the bandwidth control uses 0.15. Every case saves cumulative post-source windows 40 and 80.
These are durations after source shutoff, not absolute simulation times. All three resolution-60
device cases capture xy and xz near-field slices at the final window. The actual execution is split
between two manifests: [the original manifest](results/diffraction_devices/manifest.json) contains
the completed grating resolutions 60/80; [the continuation manifest](results/diffraction_devices_continuation/manifest.json)
records successful process completion for all fifteen remaining cases, ending at
2026-11-29 15:09:54 UTC. The [continuation plan](campaigns/diffraction_devices_continuation_plan.json)
preserves their physical and numerical settings while assigning sixteen ranks and placing the
resolution-60 controls before the finest device grids. The two completed original tags and fifteen
continuation tags cover the original 17 case tags exactly, without duplicate physical cases.
Thus all 17 main-campaign MPI children completed; this does not mean their scientific precision
targets passed. The separate field-diagnostic plans below are outside those 17 cases.

The [execution notes](results/diffraction_execution_notes.json) distinguish those successful MPI
children from their outer tool session: polling the completed continuation's tool parent returned
143, despite its finalized manifest and fifteen child return codes of zero. The cause was not
established, so this is not recorded as a clean parent exit. It is separate from the deliberate
retirement of the original dispatcher described below. The partition and corrected tiny-shift
tool sessions both exited zero; no owned simulation processes remained at the recorded check.

The original dispatcher was held between dispatches while its current grating continued. It was
retired only after that owned MPI child had exited with status zero; no running simulation was
interrupted. The [hold record](results/diffraction_devices/scheduler_hold.json),
[manifest before retirement](results/diffraction_devices/manifest_before_retirement.json), and
[retirement record](results/diffraction_devices/scheduler_retirement.json) preserve that history.
The original manifest's status is `continued_after_allocation_probe`, not a claim that all 17 cases
ran there. Its resolution-80 wrapper wall time is `null`: the driver records 1631.50 seconds,
including the overlapping 32-rank probe, but the wrapper duration was not recovered.

The continuation runner executes its fifteen jobs sequentially with sixteen ranks. Use a fresh
output directory:

```bash
taskset -c 0,4,8,12,16,20,24,28,32,36,40,44,48,52,56,60 "$PHOTONICS_DL_PYTHON" -B \
  notebooks/geometric_phase/campaigns/run_diffraction_mpi.py \
  --plan notebooks/geometric_phase/campaigns/diffraction_devices_continuation_plan.json \
  --output-dir notebooks/geometric_phase/results/diffraction_devices_continuation_repeat01 \
  --environment "$PHOTONICS_MEEP_MPI" --cpus 0,4,8,12,16,20,24,28,32,36,40,44,48,52,56,60
```

Each child command uses the environment's own `mpiexec -launcher fork`, explicit
`-bind-to user:0,4,8,12,16,20,24,28,32,36,40,44,48,52,56,60`, and `python -m mpi4py`. The runner verifies recorded source
hashes and actual per-rank CPU affinities. The plan's wall-time cap is 1,800 seconds per job.
On timeout it terminates only the process group it started. It preserves logs/results, stops
dispatch after the failed MPI job, and marks the manifest accordingly.

For a complete numerical replay, also repeat the two original grating commands from their manifest
with new output paths, or use the following sequential replay. Do not run the original 17-job plan
alongside the continuation, which would duplicate its fifteen device cases.

```bash
for PHOTONICS_RESOLUTION in 60 80; do
  taskset -c 0,4,8,12,16,20,24,28 "$PHOTONICS_MEEP_MPI/bin/mpiexec" \
    -launcher fork -n 8 -bind-to user:0,4,8,12,16,20,24,28 \
    "$PHOTONICS_MEEP_MPI/bin/python" -B -m mpi4py \
    notebooks/geometric_phase/campaigns/snapshots/diffraction_v3/fdtd_diffraction.py \
    --device grating --resolution "$PHOTONICS_RESOLUTION" --frequency-width 0.2 --windows 40 80 \
    --output "notebooks/geometric_phase/results/diffraction_gratings_repeat01/grating_r${PHOTONICS_RESOLUTION}.json" || break
done
```

These commands reproduce the numerical settings; they intentionally do not recreate contention
from the historical allocation probes. Their timing therefore need not match the original run.

To repeat the earlier serial control plan, use its original v2 snapshot and a fresh directory:

```bash
taskset -c 8,12 "$PHOTONICS_MEEP_PYTHON" -B \
  notebooks/geometric_phase/campaigns/run_diffraction.py \
  --plan notebooks/geometric_phase/campaigns/diffraction_controls_plan.json \
  --output-dir notebooks/geometric_phase/results/diffraction_controls_repeat01 \
  --python "$PHOTONICS_MEEP_PYTHON" --cpus 8,12
```

This serial runner can have two independent cases active; other submitted cases may continue
after one fails. The MPI runner instead has one multi-rank case active. Both require a new
campaign directory. Drivers create JSON and NPZ exclusively and refuse either existing filename,
including files created concurrently. A failure between artifact writes can leave an intact NPZ
without JSON; preserve it and its log, then choose a new output name. Do not remove evidence to
make a replay command succeed.

`status: complete` means the requested child processes completed successfully. Scientific
acceptance is separate: compare all complex order amplitudes across grids, recording windows,
and control settings; inspect phase only above the saved power threshold; and compare summed
order power with native flux. The plan retains targets 0.002 for complex amplitude, 0.01 rad for
phase above power 0.001, and 0.0002 for time/boundary controls. For a translated array, remove the
known order phase `exp[-i(kx*shift_x+ky*shift_y)]` before treating changes as grid-registration
error. A small energy defect alone cannot certify convergence or validate the local-fin model.

## Native material periodicity and field controls

The aligned four-fin array has primitive pitch 0.55. A diagnostic checks whether Meep's initialized
material representation retains that pitch before any field steps or Fourier projection.
[`campaigns/diffraction_material_periodicity.py`](campaigns/diffraction_material_periodicity.py)
samples all nine electric inverse-permittivity entries through `structure.get_chi1inv`, with each
Ex/Ey/Ez row at its own native Yee locations. These are material-update tensor entries, not the
scalar dielectric average returned by `get_epsilon_point` or a collocated tensor image. The
[validated receipt](results/diffraction_material_periodicity_owned/receipt.json) preserves seven
z planes per row, raw samples, ownership masks, geometry, settings, source hashes, and grid-mapping
checks at resolutions 40/60/80. Integer coordinates use half-grid units, `position=integer/(2*r)`;
the integer pitch shifts 44/66/88 correspond to physical displacement 0.55. Wrapped comparisons
use the equivalent periodic displacement. Both endpoints must satisfy `gv.owns`.

The [preserved first probe](results/diffraction_material_periodicity/receipt.json) omitted that
ownership mask. Its exact executed [source](results/diffraction_material_periodicity/source.py),
raw arrays, and logs remain available. The unmasked maximum 1.0 came from zero-valued native
queries at unowned boundary positions and is not a physical material discrepancy. Use the
`diffraction_material_periodicity_owned` receipt for material conclusions.

The validated sampled maximum differences at r40/r80 are 4.22e-15/1.10e-14. At r60 the Exx and
Eyy entries differ by as much as 0.12921447 and 0.32212174 near fin corners, respectively; Ezz
agrees to rounding and all sampled off-diagonal entries are zero. These differences are present
after serial initialization with zero field steps. They establish a sampled material discrepancy,
without assigning its scattering contribution or excluding additional MPI effects.

The separate [translation wrapper](campaigns/diffraction_material_translation.py) reuses the hashed
validated sampler and translates every fin by either -1e-9 or +1e-9 in x in process-local geometry
construction. It does not edit the frozen driver or the earlier sampler. Its
[receipt](results/diffraction_material_translation/receipt.json) records actual translated and
baseline geometries; both controls restore sampled r60 pitch periodicity to 5.63e-15. At identified
pixels, geometric filling fractions 0.81 and 0.16 reproduce the baseline pairs as the two mixing
limits `1/<epsilon>` and `<1/epsilon>`. The negative shift selects matching values near the first
limit and the positive shift near the second at those points. This supports a corner-normal or
mixing-selection interpretation, but does not trace an internal Meep branch. The corner pixels
are not planar interfaces, and these zero-step controls do not measure a scattering effect.

The independent [native material review](results/diffraction_reference/native_material_review.json)
recomputes the saved tensor differences and ownership masks, checks geometry translations,
hashes and zero-step records, and verifies the mixing-limit interpretation. It is a read-only
source/array review, not an independent electromagnetic solver or another simulation campaign.
All material probes used serial CPU 63, a 2 GiB child address-space limit, and a 120-second
per-case timeout. Their sampled planes do not certify every voxel. To repeat them in fresh
directories, after checking CPU availability:

```bash
taskset -c 63 "$PHOTONICS_MEEP_PYTHON" -B \
  notebooks/geometric_phase/campaigns/diffraction_material_periodicity.py \
  --output-dir notebooks/geometric_phase/results/diffraction_material_periodicity_owned_repeat01

taskset -c 63 "$PHOTONICS_MEEP_PYTHON" -B \
  notebooks/geometric_phase/campaigns/diffraction_material_translation.py \
  --output-dir notebooks/geometric_phase/results/diffraction_material_translation_repeat01
```

The translation wrapper intentionally compares its new samples with the original validated
baseline directory and verifies the original sampler hash. It does not silently select a newly
generated baseline. Repeating the initial unmasked attempt requires its preserved source, not
the maintained sampler with ownership checks.

The full-field followups ran separately from the completed main campaign. The partition control
and both tiny-translation retry processes completed successfully. Their scientific comparisons
are separate from process completion, and each manifest retains its own execution history:

| Plan | Intended output directory | Question and settings |
| --- | --- | --- |
| [Partition control](campaigns/diffraction_partition_plan.json) | `results/diffraction_partition_check/` | Repeat unchanged aligned r60 on eight MPI ranks; compare with the sixteen-rank baseline. Both windows 40/80 and field captures are retained; timeout 900 seconds. |
| [Tiny-translation field controls](campaigns/diffraction_corner_fields_plan.json) | `results/diffraction_corner_fields_retry/` | Aligned r60 with x shifts -1e-9 and +1e-9, sixteen ranks, both windows and field captures; timeout 600 seconds per case. The initial launcher failure remains in `results/diffraction_corner_fields/`. |

The [partition comparison](results/diffraction_partition_check/equivalence.json) finds identical
complex scattering matrices, Fourier coefficients, raw fields, and coordinates/weights between
the sixteen-rank baseline and eight-rank repeat. Maximum native-flux difference is 1.29e-14,
within the planned 2e-12 comparison tolerance. This result excludes a change from that rank-count
comparison as the explanation of the observed aligned-r60 leakage; it is not a general proof
about all decompositions or material grids.

The initial tiny-translation attempt failed in argument parsing before Meep initialization:
the old launcher passed `--shift-x -1e-09`, which the parser did not accept as a scalar value.
The [failed manifest](results/diffraction_corner_fields/manifest.json) and
[log](results/diffraction_corner_fields/aligned_r60_tiny_minus.log) retain return code 2 and the
original runner hash. It produced no numerical result. The corrected launcher passes
`--shift-x=-1e-09`; the [retry manifest](results/diffraction_corner_fields_retry/manifest.json)
uses the same physical plan and frozen numerical driver, with a new output directory and the
corrected runner hash. The failed attempt is preserved rather than overwritten.

The independent [device-scattering review](results/diffraction_reference/device_scattering_review.json)
compares both completed tiny-shift runs with the unshifted aligned-r60 baseline. The forbidden-order
power norm falls from 1.23135e-6 to below 4.89e-31, and the largest normalized raw-field pitch
difference falls below 3.83e-15. After removing the known translation phase, the maximum complex
R/T change is 0.000764966. Thus the targeted translation restores measured primitive-period
symmetry in this case. It does not resolve the main amplitude error: the zero-order FMM discrepancy
remains 0.00513050, above 0.002. The unshifted r80 aligned case also remains unresolved, with FMM
amplitude discrepancy 0.01093087 and converted-phase discrepancy 0.01135687 rad. These diagnostics
identify a numerical symmetry issue without turning the original grid ladder into a converged result.

The review's artifact and algebraic-identity checks are separate from its scientific gates. Likewise,
the [artifact audit](results/diffraction_artifact_audit.json) verifies 38 scattering NPZ files and
1,460 finite arrays; it is an integrity check, not a precision certificate. Preserve failed grid,
reference, monitor-gap, Courant, and transverse-registration targets alongside these successful
diagnostic checks.

The partition plan's comparison tolerance is 2e-12. Compare all complex amplitudes, raw fields,
coefficients, and native flux rather than only routing power. For the translated field controls,
remove the known phase `exp(-i*kx*shift_x)` before comparing each order with the unshifted case.
These controls preserve the primary campaign and cannot be relabeled as replacement convergence
results. Fresh replay commands, to be used sequentially when the cores are available, are:

```bash
taskset -c 0,4,8,12,16,20,24,28 "$PHOTONICS_DL_PYTHON" -B \
  notebooks/geometric_phase/campaigns/run_diffraction_mpi.py \
  --plan notebooks/geometric_phase/campaigns/diffraction_partition_plan.json \
  --output-dir notebooks/geometric_phase/results/diffraction_partition_check_repeat01 \
  --environment "$PHOTONICS_MEEP_MPI" --cpus 0,4,8,12,16,20,24,28

taskset -c 0,4,8,12,16,20,24,28,32,36,40,44,48,52,56,60 "$PHOTONICS_DL_PYTHON" -B \
  notebooks/geometric_phase/campaigns/run_diffraction_mpi.py \
  --plan notebooks/geometric_phase/campaigns/diffraction_corner_fields_plan.json \
  --output-dir notebooks/geometric_phase/results/diffraction_corner_fields_repeat01 \
  --environment "$PHOTONICS_MEEP_MPI" --cpus 0,4,8,12,16,20,24,28,32,36,40,44,48,52,56,60
```

## Rebuilding the analysis

After the required campaign records and references are present, execute only the saved-data
analysis from the topic directory:

```bash
cd notebooks/geometric_phase
taskset -c 52 "$PHOTONICS_DL_PYTHON" -B _build/build_nb.py \
  _build/nb05.py 05_polarization_beam_splitter.ipynb
```

The exported notebook embeds its figures and records source/input hashes in its analysis output.
The final scientific gate results belong to that output, rather than to the runner's process
status. Interpret the four-fin structure as an infinitely repeated, coupled periodic array.
Agreement or disagreement with the local single-fin phase model is evidence for this geometry
and numerical accuracy level, not a universal efficiency or phase-robustness claim.
