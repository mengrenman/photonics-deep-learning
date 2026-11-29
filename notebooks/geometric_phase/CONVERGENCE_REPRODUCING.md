# Reproducing the convergence study

This guide covers the measurement calibration and spatial-convergence campaign following Notebook 05. Read [DIFFRACTION_REPRODUCING.md](DIFFRACTION_REPRODUCING.md) for the original diffraction experiment and environments. The stored JSON/NPZ records, source hashes, and acceptance files are the numerical evidence; notebook prose and this guide summarize them.

## Status and scope

On November 30, 2026, the **13-case production-settings preflight completed and passed admission**: all 13,299 identity/provenance checks and all 275 numerical gates pass in the [production validation](results/convergence_production_preflight_v2/validation.json). Its [manifest](results/convergence_production_preflight_v2/manifest.json) records every successful process. The separate [continuum-phase validation](results/convergence_production_preflight_v2/continuum_validation.json) retains 27 failed plane-consistency gates; its 9,444 identity checks pass. No threshold was loosened. The earlier [provisional seven-case review](results/convergence_production_preflight_v2/provisional_r40_grating_review.json) remains a subset result that does not authorize production.

The persistent workflow was launched as `photonics-convergence-refinement-20261130-v1.service`, invocation `81b574f7748e46c496086801fe34c949`. The [stage specification](campaigns/convergence_stages_v1.json) binds the [production recipe](campaigns/convergence_production_recipe_v1.json), [scaling plan](campaigns/convergence_scaling_plan_v1.json), executable sources, and complete production approval. All four allocation trials passed [partition-equivalence review](results/convergence_campaign_v1/allocation_review.json). Their measured durations were 622.79, 779.10, 1132.52, and 1933.35 seconds for 16, 32, 64, and 128 ranks, respectively. The workflow selected 16 ranks on CPUs `0,4,...,60` and [started production](results/convergence_campaign_v1/events/004_production_started.json) at 2026-11-29 20:10:23 UTC (November 30 Singapore time). The immutable [resolved plan](results/convergence_campaign_v1/production_plan.json) contains 31 field cases. This is a launch observation, not a completed convergence result.

The [initial analysis snapshot](results/convergence_campaign_v1/analysis_launch_snapshot/analysis.json) preserves the exact observed manifest text. At that observation, no full device case was complete and all 168 analysis gates were unfinished. Its figures therefore make no device-convergence claim. Live progress and later terminal analysis remain separate from this dated notebook snapshot.

The [resource-planning record](results/convergence_resource_planning.json) preserves measured coarse runtimes and explicitly hypothetical scaling scenarios. The campaign may take several days, potentially a week or longer. Each production case has a 48-hour technical timeout, with a 48 GiB service limit, zero swap, and a 64 GiB host reserve. The timeout is a failure-containment ceiling, not an ETA. All measurement and source-integrity stops remain active.

This leg uses Meep's C++ FDTD engine with Python orchestration. Device simulations are three-dimensional; exact one-dimensional empty/slab reductions are controls. The scope is normal incidence on laterally periodic, nondispersive dielectric structures in vacuum. It does not establish finite-aperture behavior, broadband material response, fabrication robustness, or a general three-dimensional FEM comparison. The earlier one-dimensional C++ FEM examples do not validate these patterned devices.

## Frozen sources and evidence

Follow each receipt's complete SHA-256 inventory when reproducing it. Filenames alone do not identify executed code. The principal frozen numerical sources are:

| Source | Binding |
| --- | --- |
| [Original fixed-layout driver](campaigns/snapshots/convergence_v1/fdtd_convergence.py) | `434f453ccd53a0f16692a4ff4812b470d2d3f362b9b53edcdac0bd02cf7bd575`; [source manifest](campaigns/snapshots/convergence_v1/source_manifest.json) |
| [Production-settings driver](campaigns/snapshots/convergence_v2/fdtd_convergence_v2.py) | `d5bf5ef89f4151e26fa78dfcff30063703e97eeca7075655aacd37f935df9078`; [source manifest](campaigns/snapshots/convergence_v2/source_manifest.json) |
| [Original vacuum-order calibration](campaigns/snapshots/convergence_vacuum_v1/convergence_vacuum_orders.py) | `24f34fd7d45041b72d33fd2a63626b9cb6ade3e91ba40b814fb7089ffd7ce7e0` |
| [Explicit-PML-strength vacuum calibration](campaigns/snapshots/convergence_vacuum_v2/convergence_vacuum_orders_v2.py) | `8a3170b501eec6fbfa5958d9fb3468faeef1d4c09188a0ee1086b670be935562` |
| [Pure Yee exterior helper](yee_exterior.py) | `ab84687b925cb4321c13f46dd54d539bcdb4a069e86dc06d2ed97b0cc848e7ba` |

The fixed-layout drivers import the preserved [diffraction-v3 driver](campaigns/snapshots/diffraction_v3/fdtd_diffraction.py) and [diffraction helper](campaigns/snapshots/diffraction_v3/diffraction.py). Keep those dependencies at their bound hashes. Version 2 adds an explicit PML-strength factory shared by actual fields, empty references, and native initialization; it does not change scattering extraction.

## Rebuild location and relocation limits

The commands below deliberately use the original `polarization-geometric-phase` worktree. **A Notebook 06 rebuild from the main checkout or another location has not been verified.** Moving an executed notebook preserves its embedded outputs; viewing those outputs does not demonstrate successful reexecution.

Several stored source maps contain absolute paths under the original worktree. The notebook's preflight reader constructs expected paths from its working directory; the frozen validators, scaling reviewer, analyzer, and native reviewer also use module-derived `ROOT` or `TOPIC` paths. Consequently identical source bytes in main do not satisfy every existing path-identity check. Some earlier checks may continue reading the original absolute paths while that worktree exists, which is not verification of the relocated copies. Preserved manifest snapshots retain the observed experiment; they do not provide path relocation.

A future portable replay layer could retain the original run root as an immutable provenance identity while separately mapping declared relative paths into a chosen local root and verifying every source/artifact hash. That mapping must be explicit, one-to-one, and constrained to the declared roots, including nested native receipts and reviewer dependencies. Merely changing the notebook's expected source map would leave other checks inconsistent. No relocation adapter is implemented in this leg, and the frozen runtime checks and original provenance records are unchanged.

## What is measured, and why exterior phase needs calibration

Use time dependence `exp(-i omega t)`, outgoing spatial waves `exp(+i k·r)`, and Fourier projection `exp(-i G·r)`. For the open orders here, `qz = kz/k0 > 0` and propagation direction `d = ±1`, the right-handed output basis is

```text
p = (qz, 0, -d qx),       s = (0, d, 0).
```

Thus the reflected zero-order basis is `(x, -y)`, whereas the transmitted zero-order and incident bases are `(x, y)`. Local helicity vectors are `(1, ±i)/sqrt(2)` in each corresponding basis. Power-normalized coefficients include the vacuum longitudinal-flux factor; an oblique tangential circular projection is not itself helicity.

The fixed layout uses `layout_gap = 1` to place the source, cell boundary, and PML independently of the monitor list. Paired planes at gaps `0.6`, `0.8`, and `1.0` observe one unchanged simulation. Actual monitor coordinates are verified from saved metadata. A separate single-plane run checks that adding monitors does not change the fields. Independent empty runs use the same grid and source. Raw electric and magnetic fields, quadrature weights, coordinates, Fourier coefficients, reference fields, and original continuum face amplitudes remain saved.

On an isotropic Yee mesh with spacing `dx = 1/resolution` and actual time step `dt`, the vacuum dispersion relation is

```text
sin(omega dt/2)^2 / dt^2
  = [sin(kx dx/2)^2 + sin(ky dx/2)^2 + sin(kappa_z dx/2)^2] / dx^2.
```

The positive propagating branch predicts the numerical longitudinal wave number `kappa_z`; no device phase is fitted. Let `Delta_m = kappa_m - kz_m` and `Delta_0 = kappa_0 - k0`. The separately labeled corrected view applies

```text
R_corrected(m, g) = R_continuum(m, g) exp[-i (Delta_m + Delta_0) g]
T_corrected(m, g) = T_continuum(m, g) exp[+i (Delta_0 - Delta_m) g].
```

These factors follow from the existing same-output-plane empty normalization. They preserve its common transmission phase `exp(i k0 h)` and the zero-order vacuum identity. They have unit magnitude, so channel powers and scattering Gram matrices are unchanged. The helper rejects unsupported aliased, grazing, or nonpropagating cases. It does **not** correct numerical impedance, material-interface error, interior propagation, or residual PML reflection.

The independent vacuum experiment excites `cos(2 pi m x/Lx)` sheets for both source polarizations, `m = 1, 2`, at resolutions 40 and 60. All six observation planes lie above the source. Its own implementation predicts Yee propagation without importing the correction helper. Acceptance requires transfers across all six planes and within each three-plane side, final-window stability, and source-order leakage. A prescribed-wave-number forward/backward fit is a diagnosis, never a fitted acceptance correction.

## Preserved failures and completed calibration

| Evidence | Result and interpretation |
| --- | --- |
| [Notebook 05 device review](results/diffraction_reference/device_scattering_review.json) | The 15 unresolved main gates mix coarse-grid changes, setting controls, and aligned-fin reference discrepancies. They are not 15 independent software defects. Historical failures remain failures. |
| [Initial validator attempt](results/convergence_prerequisites_v1/validation.json) | A duplicated relative path prevented analysis; its [source](campaigns/snapshots/convergence_validator_initial_path_failure.py) and failed receipt are retained. No simulation failure is implied. |
| [Original numerical validation](results/convergence_prerequisites_v1/validation_numeric.json) | All 9,291 identity checks passed, but only 176/203 scientific gates passed. The 27 failures were monitor-plane consistency under continuum phase transport. |
| [First calibrated validation](results/convergence_prerequisites_v2/validation_vacuum_v1.json) | Historical corrected gates passed, but independent vacuum calibration failed: 247/275 total gates passed. Correction was not admitted from device agreement alone. |
| [Narrow-pulse/thickness controls](results/convergence_vacuum_boundary_v1/manifest.json) | Narrowing bandwidth removed the long transient; doubling PML thickness did not remove the transfer-error floor. Worst transfer changed from about `0.00128987` to `0.00128171`, still above `0.0002`. |
| [PML diagnosis](results/convergence_vacuum_strength_v1/review.json) | Saved E/H coefficients support a small backward wave. At fixed `R_asymptotic`, thickness and integrated attenuation are distinct. The approximate continuum round-trip estimate `R_asymptotic^(qz/2)` explains the grazing-order scale; it is not a discrete error bound or proof of an internal implementation cause. |
| [Strength controls](results/convergence_vacuum_strength_v1/manifest.json) | At thickness 2 and bandwidth `0.05`, `R_asymptotic = 1e-30` reduced the worst transfer error to `7.067654e-6`; the stronger `1e-45` control was also retained. An unrelated [initial systemd stdout-path failure](results/convergence_vacuum_strength_launch_failure.json) occurred before any simulation started. |
| [Final four-case vacuum calibration](results/convergence_vacuum_v2/manifest.json) | All required groups pass. Across the four cases, worst transfer is `6.5888391e-5`; maximum final-window change is `1.3898282e-8`. |
| [Method-only validation](results/convergence_prerequisites_v2/validation_method_v2.json) | All 13,041 identity checks and 275 gates pass. `method_prerequisites_passed` is true, but `approved_for_long_campaign` remains false: the new device settings require their own preflight. |

The [new slab receipt](results/convergence_slab_reference_v2/receipt.json) uses an exact one-dimensional homogeneous reduction, matching the fixed layout and references of the three-dimensional slab control. It also compares finer scalar results with independent Fresnel amplitudes. This validates a reduction and calibration case, not patterned-fin continuum accuracy. The earlier [high-index slab control](results/diffraction_fin_slab_control/receipt.json) and [extension](results/diffraction_fin_slab_extension/receipt.json) show that longitudinal discretization error can remain substantial; they do not determine the patterned-device error budget.

## Native registration is measured, not assumed

A primitive cell and a four-cell supercell can represent the same continuum device while sampling corners differently. Their nominal centers or integer cell counts are insufficient evidence. The probes compare actual Meep coordinates and all nine native inverse-permittivity entries at component-specific Yee locations, with ownership masks and periodic unwrapping.

The [original probe](results/convergence_registration_probe/receipt.json) retains the unshifted failures. The [shifted-family review](results/convergence_registration_shifted/review.json) corrects the comparison's periodic wrapping and verifies both uniform `±1e-9` translation families. At resolution 40 the primitive center offset is zero; at 60 the accepted candidate includes `+0.5/resolution` before the tiny translation. These candidates were selected by native-coordinate/material agreement, not proximity to FMM scattering.

The [exact version-2 coarse receipt](results/convergence_registration_preflight_v2/receipt.json) checks both signs at 40 and 60 under production settings. The [finer extension](results/convergence_registration_extension/receipt.json) checks 80, 100, 120, 140, 160, 200, and 240, both signs and all four corresponding fins. All 56 fine fin-pair comparisons pass; maximum material and coordinate differences are `7.2830630e-14` and `3.3306691e-16`.

Those finer samples ran version 1 with thickness 2, its default PML strength, and the earlier source bandwidth. They did **not** run version 2. The [native-reuse review](results/convergence_registration_extension/native_reuse_review.json) binds both source versions and receipts, checks the relevant material/grid functions for AST equivalence, and separates PML conductivity and unevolved source changes from native material construction. It approves only conditional native reuse. Each actual production case must still match the selected native case's geometry, layout, grid, artifact/source hashes, and all four fin-pair comparisons. Only the explicitly reviewed PML-strength and bandwidth differences are permitted.

The samples cover complete transverse owned-point grids on seven declared longitudinal planes. They are not a full-volume, MPI-partition, or scattering proof. Independent primitive/supercell field comparison remains required.

## Admission, execution, and interpretation

The [production acceptance file](campaigns/convergence_production_acceptance.json) preserves the original thresholds. Final calibration uses maximum complex-amplitude error `0.002`, qualified helicity-phase error `0.01` rad, and minimum power `0.001` in both compared channels. Plane/time and primitive/supercell amplitude changes must be at most `0.0002`. Forbidden-order power uses the operator norm of the summed scattering Gram matrix, with target `1e-12`. Native material/coordinate targets are `1e-12`; vacuum identity, monitor-list invariance, and exact slab reduction use `2e-12`. Undefined phase is not silently counted as a pass.

The [64-rank preflight plan](campaigns/convergence_production_preflight_plan_64.json) contains vacuum, slab, two gratings, both primitive/aligned translation families at 40/60, and the single-monitor control. It uses thickness 2, `R_asymptotic = 1e-30`, bandwidth `0.05`, padding `0.6`, Courant `0.5`, and post-source windows 80/160. The earlier [16-rank plan](campaigns/convergence_production_preflight_plan.json) remains unexecuted. Choosing 64 ranks for this preflight is not an optimal-scaling claim.

The [raw validator](campaigns/validate_convergence_preflight_v2.py) reconstructs saved Fourier coefficients and continuum face amplitudes before the [production validator](campaigns/validate_convergence_production.py) exposes the calibrated view and binds independent vacuum calibration. Identity/provenance checks and scientific gates are separate. Only the complete, passing production receipt can set `approved_for_long_campaign: true`.

The [runner](campaigns/run_convergence.py) requires fresh output paths, source-bound plans, and a dedicated `photonics-convergence-*.service`. Production requires a hash-bound approval receipt. One MPI case runs at a time; completed input/window JSON and NPZ artifacts survive failures. They are measurements, **not restart checkpoints**. The original runner's process-group RSS accounting missed MPICH ranks in separate sessions; the service memory limit still covered them. The current runner reads the dedicated service cgroup and restricts cleanup to its own service children.

The [stage supervisor](campaigns/run_convergence_stages.py) calls the runner in the same process under a dedicated 48 GiB, zero-swap cgroup. Its isolated 16/32/64/128-rank benchmark must pass [partition-equivalence review](campaigns/review_convergence_scaling.py) before selecting the fastest accepted allocation. These are logical-CPU allocations, with one thread per MPI rank. The short r80 benchmark uses bandwidth 0.5 and windows 10/20; it compares partitions and initial allocation performance, not device convergence or universally optimal finer-grid scaling. Only CPU/rank placeholders may change in the bound scientific recipe. The [per-case reviewer](campaigns/review_convergence_case.py) stops further launches when measurement stability or required native binding fails. Spatial refinement and independent-reference discrepancies remain scientific analysis outcomes, not reasons to erase completed cases.

The [analyzer](campaigns/analyze_convergence_campaign.py) removes only declared uniform translations using `exp(+i G·shift)` on both ports. It compares all open-order complex amplitudes and qualified helicity phases. Terminal convergence requires the declared consecutive fine-grid changes and passing per-case measurement reviews; coarse trajectory failures remain visible. A completed case with failed measurement retains its data and blocks terminal acceptance. Partial results stay provisional, incomplete selected windows stay unfinished, and successful file creation is distinct from successful workflow completion. Exact-text snapshots preserve the observed running-manifest state. Analysis failure has its own status and cannot replace a failed field status with success.

The [strengthened aligned-fin FMM plan](campaigns/convergence_aligned_fmm_plan.json) is a separate reference study: square, rectangular, and even/odd truncation families through order 21, with tighter amplitude/phase targets and a terminal comparison envelope. After the isolated allocation benchmark finished, it [started separately](results/convergence_aligned_fmm_v1_launch/launch_confirmed.json) as `photonics-convergence-aligned-fmm-20261130-v1.service`, invocation `25c98bc9a895480dbded476826a15798`. Its single numerical worker uses CPU 127, outside the FDTD allocation, with one BLAS thread, a 24 GiB service limit, zero swap, and the producer's existing 16 GiB address-space limit. The [launch wrapper](results/convergence_aligned_fmm_v1_launch/run.py) runs the validator automatically and preserves technical failure separately from unmet scientific targets. Outputs go to `results/convergence_aligned_fmm_v1/`; launch evidence is committed separately from unfinished outputs. Finite-family agreement is evidence of numerical stability, not a rigorous continuum bound. The notebook launch snapshot predates this separate launch, and current production analysis deliberately leaves final independent-reference accuracy unresolved.

## Command recipes

These commands document reproducible interfaces; they do not launch work merely by appearing here. Read `~/work/RUNNING.md`, check the current service, and select available CPUs before execution. Never overlap an isolated scaling benchmark. Existing outputs are preserved; use fresh destinations for repeats.

```bash
export PHOTONICS_WORKTREE=/home/mengren/research/photonics-deep-learning/.claude/worktrees/polarization-geometric-phase
export PHOTONICS_TOPIC="$PHOTONICS_WORKTREE/notebooks/geometric_phase"
export PHOTONICS_DL_PYTHON="$HOME/anaconda3/envs/photonics-dl/bin/python"
export PHOTONICS_MEEP_PYTHON="$HOME/anaconda3/envs/photonics-meep/bin/python"
export PHOTONICS_MEEP_MPI="$HOME/anaconda3/envs/photonics-meep-mpi"
export PYTHONPATH="$PHOTONICS_WORKTREE/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$PHOTONICS_TOPIC"
```

For a fresh replay of the existing preflight, after resource admission:

```bash
systemd-run --user --unit=photonics-convergence-preflight-repeat01 \
  --property=MemoryMax=48G --property=MemorySwapMax=0 \
  --working-directory="$PHOTONICS_TOPIC" \
  env PYTHONPATH="$PYTHONPATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  taskset -c 0-63 "$PHOTONICS_DL_PYTHON" -B campaigns/run_convergence.py \
  --plan campaigns/convergence_production_preflight_plan_64.json \
  --output-dir results/convergence_production_preflight_repeat01 \
  --environment "$PHOTONICS_MEEP_MPI"
```

After all original cases finish, set `PHOTONICS_ANALYSIS_CPU` to an available CPU and preserve separate raw and corrected receipts. Do not join these commands with `&&`: expected continuum scientific failures can produce a nonzero exit while preserving a valid raw receipt.

```bash
taskset -c "$PHOTONICS_ANALYSIS_CPU" "$PHOTONICS_DL_PYTHON" -B \
  campaigns/validate_convergence_preflight_v2.py \
  --acceptance campaigns/convergence_production_acceptance.json \
  --plan campaigns/convergence_production_preflight_plan_64.json \
  --manifest results/convergence_production_preflight_v2/manifest.json \
  --slab-reference results/convergence_slab_reference_v2/receipt.json \
  --output results/convergence_production_preflight_v2/continuum_validation_repeat01.json

taskset -c "$PHOTONICS_ANALYSIS_CPU" "$PHOTONICS_DL_PYTHON" -B \
  campaigns/validate_convergence_production.py \
  --acceptance campaigns/convergence_production_acceptance.json \
  --plan campaigns/convergence_production_preflight_plan_64.json \
  --manifest results/convergence_production_preflight_v2/manifest.json \
  --slab-reference results/convergence_slab_reference_v2/receipt.json \
  --continuum-validation results/convergence_production_preflight_v2/continuum_validation_repeat01.json \
  --vacuum-plan campaigns/convergence_vacuum_plan_v2.json \
  --vacuum-acceptance campaigns/convergence_vacuum_acceptance_v2.json \
  --vacuum-manifest results/convergence_vacuum_v2/manifest.json \
  --output results/convergence_production_preflight_v2/validation_repeat01.json
```

A fresh one-dimensional slab replay uses the same frozen production driver:

```bash
taskset -c "$PHOTONICS_ANALYSIS_CPU" "$PHOTONICS_MEEP_PYTHON" -B \
  campaigns/convergence_slab_reference_v2.py \
  --driver campaigns/snapshots/convergence_v2/fdtd_convergence_v2.py \
  --output-dir results/convergence_slab_reference_v2_repeat01 \
  --three-d-r40 results/convergence_production_preflight_v2/slab_r40.json
```

For a separately admitted repeat of the full workflow, preserve the existing service and output directory:

```bash
systemd-run --user --unit=photonics-convergence-refinement-repeat01 \
  --property=MemoryMax=48G --property=MemorySwapMax=0 \
  --working-directory="$PHOTONICS_TOPIC" \
  env PYTHONPATH="$PYTHONPATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  taskset -c 0-127 "$PHOTONICS_DL_PYTHON" -B campaigns/run_convergence_stages.py \
  --spec campaigns/convergence_stages_v1.json \
  --output-dir results/convergence_campaign_repeat01 \
  --environment "$PHOTONICS_MEEP_MPI"
```

The running workflow writes immutable numbered events, the allocation review, and a resolved `production_plan.json`; the production manifest is live until dispatch ends. Its terminal `analysis/analysis.json` and PNG/SVG figures are generated automatically for either completed or stopped production, with analysis failure recorded separately. A manual observation must use a different fresh directory, such as `analysis_launch_snapshot`, so it cannot occupy the terminal analysis destination. Notebook 06 reads stored reports and exact-text snapshots; rebuilding it never dispatches field simulations.
