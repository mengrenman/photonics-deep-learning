"""Resolve a high-index homogeneous slab with a small one-dimensional Meep grid.

This is the exact spatial reduction of the homogeneous normal-incidence control,
using the same Meep engine, longitudinal cell rounding, pulse, time step, monitor
planes, and normalization as fdtd.py. It is not an independent FDTD algorithm or
a replacement for convergence of the three-dimensional patterned geometries.
The independent continuum reference is the complex Fresnel slab solution.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import time

import meep as mp
import numpy as np


BASE = Path(__file__).resolve().parents[1]
DESTINATION = BASE / "results/fdtd_slab_control.json"
HEIGHT, INDEX, WAVELENGTH = 0.43, 2.5, 1.0
GAP, PADDING, PML = 0.4, 0.4, 0.6
AFTER_SOURCES = 40.0
AMPLITUDE_TARGET = 0.002


def encode(value):
    value = np.asarray(value, dtype=complex)
    return np.stack((value.real, value.imag), axis=-1).tolist()


def decode(value):
    value = np.asarray(value)
    return value[..., 0] + 1j * value[..., 1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fresnel_reference():
    rho = (1 - INDEX) / (1 + INDEX)
    propagation = np.exp(2j * np.pi * INDEX * HEIGHT / WAVELENGTH)
    denominator = 1 - rho**2 * propagation**2
    r = rho * (1 - propagation**2) / denominator
    t = (1 - rho**2) * propagation / denominator
    return r * np.eye(2), t * np.eye(2)


def column(resolution, courant, polarization, *, empty, minus_flux=None):
    """Advance one genuinely one-dimensional grid; no transverse mesh exists."""
    length = np.ceil((HEIGHT + 2 * (GAP + PADDING + PML)) * resolution) / resolution
    planes_z = (-HEIGHT / 2 - GAP, HEIGHT / 2 + GAP)
    source_z = planes_z[0] - 0.2
    frequency = 1 / WAVELENGTH
    objects = [] if empty else [mp.Block(size=mp.Vector3(mp.inf, mp.inf, HEIGHT),
                                          material=mp.Medium(epsilon=INDEX**2))]
    source = mp.Source(mp.GaussianSource(frequency, fwidth=0.5 * frequency),
                       component=(mp.Ex, mp.Ey)[polarization], center=mp.Vector3(z=source_z))
    sim = mp.Simulation(cell_size=mp.Vector3(z=length), dimensions=1,
                        resolution=resolution, Courant=courant,
                        boundary_layers=[mp.PML(PML, direction=mp.Z)],
                        k_point=mp.Vector3(), geometry=objects, sources=[source], eps_averaging=True)
    monitors, fluxes = [], []
    components = [mp.Ex, mp.Ey, mp.Hx, mp.Hy]
    start = time.perf_counter()
    for z in planes_z:
        monitors.append(sim.add_dft_fields(components, frequency, 0, 1,
                        center=mp.Vector3(z=z), size=mp.Vector3(), decimation_factor=1))
        fluxes.append(sim.add_flux(frequency, 0, 1,
                      mp.FluxRegion(center=mp.Vector3(z=z), direction=mp.Z), decimation_factor=1))
    if minus_flux is not None:
        sim.load_minus_flux_data(fluxes[0], minus_flux)
    sim.run(until_after_sources=AFTER_SOURCES)
    fields = []
    for monitor in monitors:
        weights = sim.get_array_metadata(dft_cell=monitor).w
        fields.append([np.sum(weights * sim.get_dft_array(monitor, c, 0)) / np.sum(weights)
                       for c in components])
    result = dict(fields=np.asarray(fields),
                  flux=np.asarray([mp.get_fluxes(f)[0] for f in fluxes]),
                  reflection_flux_data=sim.get_flux_data(fluxes[0]) if empty else None,
                  cell_length=float(length), monitor_z=list(planes_z), source_z=source_z,
                  final_time=sim.meep_time(), time_steps=sim.fields.t, dt=sim.fields.dt,
                  elapsed_seconds=time.perf_counter() - start)
    sim.reset_meep()
    return result


def simulate(resolution, courant=0.5):
    r, t = np.zeros((2, 2), dtype=complex), np.zeros((2, 2), dtype=complex)
    columns = []
    k0 = 2 * np.pi / WAVELENGTH
    # Meep's one-dimensional grid supports Ex/Hy. The second linear channel is
    # identical by the isotropy of this homogeneous slab, not an extra run.
    for j in range(1):
        reference = column(resolution, courant, j, empty=True)
        actual = column(resolution, courant, j, empty=False,
                        minus_flux=reference["reflection_flux_data"])
        e0, e = reference["fields"][:, :2], actual["fields"][:, :2]
        r[:, j] = (e[0] - e0[0]) / e0[0, j] * np.exp(-2j * k0 * GAP)
        t[:, j] = e[1] / e0[1, j] * np.exp(1j * k0 * HEIGHT)
        columns.append(dict(polarization=("Ex", "Ey")[j],
                            reference_fields=encode(reference["fields"]),
                            device_fields=encode(actual["fields"]),
                            reference_flux=reference["flux"].tolist(),
                            device_flux=actual["flux"].tolist(),
                            reflectance=float(-actual["flux"][0] / reference["flux"][0]),
                            transmittance=float(actual["flux"][1] / reference["flux"][1]),
                            cell_length=actual["cell_length"], monitor_z=actual["monitor_z"],
                            source_z=actual["source_z"], final_time=actual["final_time"],
                            time_steps=actual["time_steps"], dt=actual["dt"],
                            reference_seconds=reference["elapsed_seconds"],
                            device_seconds=actual["elapsed_seconds"]))
    r = r[0, 0] * np.eye(2)
    t = t[0, 0] * np.eye(2)
    ra, ta = fresnel_reference()
    error_r, error_t = float(np.max(np.abs(r - ra))), float(np.max(np.abs(t - ta)))
    return dict(resolution=resolution, courant=courant, reflection=encode(r), transmission=encode(t),
                reflection_error_max_entry=error_r, transmission_error_max_entry=error_t,
                max_complex_amplitude_error=max(error_r, error_t),
                target_passed=max(error_r, error_t) <= AMPLITUDE_TARGET,
                flux_matrix_defect=float(np.linalg.norm(r.conj().T @ r + t.conj().T @ t - np.eye(2))),
                columns=columns)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--append", action="store_true", help="Retain the previous result under prior_attempts.")
    args = parser.parse_args()
    previous = json.loads(DESTINATION.read_text()) if DESTINATION.exists() and args.append else None
    if DESTINATION.exists() and not args.append:
        raise FileExistsError(f"Preserve the existing record: {DESTINATION}")
    if mp.is_single_precision():
        raise RuntimeError("This control requires double-precision Meep.")
    mp.verbosity(0)
    start = time.perf_counter()
    ladder = []
    for resolution in (20, 40, 80, 160, 240):
        row = simulate(resolution)
        ladder.append(row)
        print(f"resolution={resolution}: max-entry amplitude error={row['max_complex_amplitude_error']:.8g}", flush=True)
    if not ladder[-1]["target_passed"]:
        row = simulate(320)
        ladder.append(row)
        print(f"resolution=320: max-entry amplitude error={row['max_complex_amplitude_error']:.8g}", flush=True)
    courant_control = simulate(160, 0.25)
    base160 = next(row for row in ladder if row["resolution"] == 160)
    courant_change = max(float(np.max(np.abs(decode(courant_control[key]) - decode(base160[key]))))
                         for key in ("reflection", "transmission"))
    comparisons = []
    for resolution in (20, 40):
        source = BASE / f"results/fdtd/slab_r{resolution}.json"
        saved = json.loads(source.read_text())
        one_d = next(row for row in ladder if row["resolution"] == resolution)
        error = max(float(np.max(np.abs(decode(one_d[key]) - decode(saved[key]))))
                    for key in ("reflection", "transmission"))
        comparisons.append(dict(source=str(source.relative_to(BASE)), sha256=digest(source),
                                source_provenance=saved["provenance"], source_settings=saved["settings"],
                                resolution=resolution, max_complex_amplitude_difference=error,
                                comparison_tolerance=1e-9, passed=error <= 1e-9))
    rates = [float(np.log(a["max_complex_amplitude_error"] / b["max_complex_amplitude_error"])
                   / np.log(b["resolution"] / a["resolution"])) for a, b in zip(ladder, ladder[1:])]
    ra, ta = fresnel_reference()
    record = dict(
        scope="One-dimensional homogeneous-slab reduction using the same Meep engine; independent analytic Fresnel reference.",
        limitation="This validates the longitudinal homogeneous control, not three-dimensional patterned-geometry convergence. Meep's 1D Ex/Hy channel is lifted to a diagonal 2x2 matrix by slab isotropy; the second polarization is not simulated independently here.",
        conventions=dict(time="exp(-i omega t)", phase_reference="physical slab faces",
                         normalization="empty-reference E-field subtraction for reflection; empty-exit division for transmission"),
        physical=dict(index=INDEX, thickness=HEIGHT, wavelength=WAVELENGTH, exterior_index=1.0),
        settings=dict(pml=PML, gap=GAP, padding=PADDING, after_sources=AFTER_SOURCES,
                      gaussian_frequency=1 / WAVELENGTH, gaussian_fwidth=0.5 / WAVELENGTH,
                      gaussian_cutoff=5.0, eps_averaging=True, dft_decimation_factor=1,
                      explicit_zero_bloch_vector=True,
                      length_rounding="ceil((height+2*(gap+padding+pml))*resolution)/resolution"),
        metric="Maximum absolute entrywise error across the complex reflection and transmission matrices.",
        planned_amplitude_target=AMPLITUDE_TARGET,
        analytic_reflection=encode(ra), analytic_transmission=encode(ta),
        refinement_ladder=ladder, observed_error_orders=rates,
        matched_3d_comparisons=comparisons,
        courant_control=dict(result=courant_control, max_complex_amplitude_change=courant_change,
                             comparison_resolution=160, comparison_courant=0.5,
                             note="The Courant change isolates a temporal-discretization contribution at fixed spatial grid."),
        acceptance=dict(final_fresnel_target_passed=ladder[-1]["target_passed"],
                        all_matched_3d_controls_passed=all(row["passed"] for row in comparisons),
                        all_errors_decrease=all(a["max_complex_amplitude_error"] > b["max_complex_amplitude_error"]
                                               for a, b in zip(ladder, ladder[1:]))),
        interpretation="The high-index slab accumulates longitudinal numerical phase error. Small flux defects do not establish complex-amplitude accuracy; finer dz is required than for the initial patterned-fin comparison.",
        provenance=dict(python=platform.python_version(), numpy=np.__version__, meep=mp.__version__,
                        single_precision=mp.is_single_precision(), script_sha256=digest(Path(__file__)),
                        fdtd_driver_sha256=digest(BASE / "fdtd.py"), cpu_affinity=sorted(os.sched_getaffinity(0)),
                        peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                        elapsed_seconds=time.perf_counter() - start))
    if previous is not None:
        history = previous.pop("prior_attempts", [])
        previous["superseded_reason"] = (
            "The first 1D construction omitted the explicit zero Bloch vector used by the 3D driver. "
            "Adding it matches the outer boundary specification used by the 3D driver and restores roundoff-level 1D/3D agreement. "
            "The original 1e-9 comparison tolerance is unchanged.")
        record["prior_attempts"] = history + [previous]
    DESTINATION.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(dict(output=str(DESTINATION), acceptance=record["acceptance"],
                          observed_error_orders=rates, courant_change=courant_change,
                          matches_3d=[row["max_complex_amplitude_difference"] for row in comparisons])), flush=True)
    if not all(record["acceptance"].values()):
        raise RuntimeError("The slab control did not pass; retain the numerical record for review.")


if __name__ == "__main__":
    main()
