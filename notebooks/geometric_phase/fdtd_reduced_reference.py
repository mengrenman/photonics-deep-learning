"""Retain 3D device FDTD while using its exact 1D empty-vacuum reduction.

Two full three-dimensional device runs reconstruct the Jones matrix. One small
one-dimensional vacuum run supplies both incident polarizations by rotational
symmetry. This changes neither the device geometry nor its FDTD discretization.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import resource
import time

import meep as mp
import numpy as np


BASE = Path(__file__).resolve().parent
SNAPSHOT = BASE / "campaigns/snapshots/fdtd_a006f39.py"
SOURCE_SHA256_AT_IMPORT = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
FROZEN_SOURCE_SHA256_AT_IMPORT = hashlib.sha256(SNAPSHOT.read_bytes()).hexdigest()
module_spec = importlib.util.spec_from_file_location("frozen_fdtd_reduced_reference", SNAPSHOT)
frozen = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(frozen)

DEFAULT_SETTINGS = dict(resolution=40, pml=0.6, gap=0.4, padding=0.4,
                        after_sources=40.0, courant=0.5, wavelength=1.0, frequency_width=0.5)


def empty_reference(spec, settings):
    """Run the Ex/Hy channel in vacuum with the same longitudinal grid and pulse."""
    frozen.validate(spec, settings)
    mp.verbosity(0)
    height = spec["height"]
    gap, pml, resolution = (settings[key] for key in ("gap", "pml", "resolution"))
    length = np.ceil((height + 2 * (gap + settings.get("padding", 0.4) + pml)) * resolution) / resolution
    positions = [-height / 2 - gap, height / 2 + gap]
    source_z = positions[0] - 0.2
    frequency = 1 / settings["wavelength"]
    source = mp.Source(mp.GaussianSource(frequency, fwidth=settings.get("frequency_width", 0.5) * frequency),
                       component=mp.Ex, center=mp.Vector3(z=source_z))
    sim = mp.Simulation(cell_size=mp.Vector3(z=length), dimensions=1, resolution=resolution,
                        Courant=settings["courant"], boundary_layers=[mp.PML(pml, direction=mp.Z)],
                        k_point=mp.Vector3(), geometry=[], sources=[source], eps_averaging=True)
    planes, fluxes = [], []
    start = time.perf_counter()
    for z in positions:
        planes.append(sim.add_dft_fields([mp.Ex, mp.Ey, mp.Hx, mp.Hy], frequency, 0, 1,
                      center=mp.Vector3(z=z), size=mp.Vector3(), decimation_factor=1))
        fluxes.append(sim.add_flux(frequency, 0, 1,
                      mp.FluxRegion(center=mp.Vector3(z=z), direction=mp.Z), decimation_factor=1))
    sim.run(until_after_sources=settings["after_sources"])
    fields = []
    for monitor in planes:
        weights = sim.get_array_metadata(dft_cell=monitor).w
        fields.append([np.sum(weights * sim.get_dft_array(monitor, component, 0)) / np.sum(weights)
                       for component in (mp.Ex, mp.Ey, mp.Hx, mp.Hy)])
    flux_per_area = np.array([mp.get_fluxes(monitor)[0] for monitor in fluxes])
    area = float(np.prod(spec["period"]))
    result = dict(fields=np.asarray(fields), flux=flux_per_area * area,
                  flux_per_unit_area=flux_per_area, area=area, seconds=time.perf_counter() - start,
                  time=sim.meep_time(), steps=sim.fields.t, dt=sim.fields.dt,
                  nominal_cell=[0.0, 0.0, float(length)], monitor_z=positions, source_z=source_z)
    sim.reset_meep()
    return result


def reference_polarization(fields, polarization):
    """Rotate the homogeneous Ex/Hy solution into the Ey/-Hx channel exactly."""
    if polarization == 0:
        return fields.copy()
    if polarization != 1:
        raise ValueError("Only laboratory x/y incident polarizations are supported.")
    rotation = np.array([[0, -1], [1, 0]])
    return np.column_stack((fields[:, :2] @ rotation.T, fields[:, 2:] @ rotation.T))


def run(spec, settings):
    frozen.validate(spec, settings)
    start = time.perf_counter()
    reference = empty_reference(spec, settings)
    r, t = np.zeros((2, 2), complex), np.zeros((2, 2), complex)
    columns = []
    k0 = 2 * np.pi / settings["wavelength"]
    for j in range(2):
        actual = frozen.simulate_column(spec, settings, j)
        ref_fields = reference_polarization(reference["fields"], j)
        ref_e, act_e = ref_fields[:, :2], actual["fields"][:, :2]
        r[:, j] = (act_e[0] - ref_e[0]) / ref_e[0, j] * np.exp(-2j * k0 * settings["gap"])
        t[:, j] = act_e[1] / ref_e[1, j] * np.exp(1j * k0 * spec["height"])
        # A 1D Fourier-flux object cannot be loaded into a 3D monitor. The
        # reflected scalar flux is instead net front flux minus incident flux.
        scattered_flux = np.array([actual["flux"][0] - reference["flux"][0], actual["flux"][1]])
        columns.append(dict(polarization=("Ex", "Ey")[j],
                            reference_fields=frozen.encode(ref_fields), device_fields=frozen.encode(actual["fields"]),
                            reference_flux=reference["flux"].tolist(),
                            reference_flux_per_unit_area=reference["flux_per_unit_area"].tolist(),
                            device_flux=scattered_flux.tolist(), device_net_flux=actual["flux"].tolist(),
                            reflectance=float(-scattered_flux[0] / reference["flux"][0]),
                            transmittance=float(scattered_flux[1] / reference["flux"][1]),
                            reference_seconds=reference["seconds"] if j == 0 else 0.0,
                            reference_reused=j == 1, device_seconds=actual["seconds"],
                            final_time=actual["time"], time_steps=actual["steps"], dt=actual["dt"],
                            nominal_cell=actual["nominal_cell"], monitor_z=actual["monitor_z"], source_z=actual["source_z"]))
    plus = np.array([1, 1j]) / np.sqrt(2)
    co, cross = np.vdot(plus, t @ plus), np.vdot(plus.conj(), t @ plus)
    return dict(
        device=spec, settings=settings, reflection=frozen.encode(r), transmission=frozen.encode(t),
        co_amplitude=frozen.encode(co), cross_amplitude=frozen.encode(cross),
        converted_power=float(abs(cross)**2), unconverted_power=float(abs(co)**2),
        flux_matrix_defect=float(np.linalg.norm(r.conj().T @ r + t.conj().T @ t - np.eye(2))),
        flux_vs_amplitude_error=float(max(max(abs(c["reflectance"] - np.linalg.norm(r[:, j])**2),
                                             abs(c["transmittance"] - np.linalg.norm(t[:, j])**2))
                                         for j, c in enumerate(columns))),
        columns=columns, elapsed_seconds=time.perf_counter() - start,
        peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        empty_reference=dict(dimensions=1, computed_polarization="Ex/Hy", derived_polarization="Ey/-Hx by exact vacuum rotation",
                             run_count=1, device_3d_run_count=2, area=reference["area"],
                             final_time=reference["time"], time_steps=reference["steps"], dt=reference["dt"],
                             nominal_cell=reference["nominal_cell"], seconds=reference["seconds"]),
        flux_method="Device front monitor stores total net flux. Incident flux is the 1D vacuum flux multiplied by transverse period area; subtracting it gives the signed reflected flux. No 1D Fourier-flux data are loaded into a 3D monitor.",
        provenance=dict(meep_version=mp.__version__, single_precision=mp.is_single_precision(),
                        python=platform.python_version(), numpy=np.__version__,
                        source_sha256=SOURCE_SHA256_AT_IMPORT, source_hash_capture="module import, before simulations",
                        frozen_3d_driver=str(SNAPSHOT.relative_to(BASE)),
                        frozen_3d_driver_sha256=FROZEN_SOURCE_SHA256_AT_IMPORT,
                        cpu_affinity=sorted(os.sched_getaffinity(0)),
                        engine="Meep C++ FDTD, serial conda-forge build",
                        time_convention="exp(-i omega t)", phase_reference="device bounding faces",
                        periodic_directions=["x", "y"], pml_direction="z",
                        material_model="lossless nondispersive scalar dielectric in vacuum",
                        limitation="The frozen 3D geometry retains its original floating-point cardinal axes; this optimization does not alter material initialization."))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["vacuum", "slab", "fin", "pair", "twisted"], default="fin")
    parser.add_argument("--angle", type=float, default=0.0)
    parser.add_argument("--shift-x", type=float, default=0.0)
    parser.add_argument("--shift-y", type=float, default=0.0)
    for key, value in DEFAULT_SETTINGS.items():
        parser.add_argument("--" + key.replace("_", "-"), type=int if key == "resolution" else float, default=value)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Preserve existing evidence: {args.output}")
    settings = {key: getattr(args, key) for key in DEFAULT_SETTINGS}
    spec = frozen.device(args.device, args.angle)
    for block in spec["blocks"]:
        block["center"][0] += args.shift_x
        block["center"][1] += args.shift_y
    record = run(spec, settings)
    text = json.dumps(record, indent=2, allow_nan=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(text)
    print(json.dumps(dict(output=str(args.output), seconds=record["elapsed_seconds"],
                          converted_power=record["converted_power"], flux_defect=record["flux_matrix_defect"],
                          flux_vs_amplitude_error=record["flux_vs_amplitude_error"])), flush=True)


if __name__ == "__main__":
    main()
