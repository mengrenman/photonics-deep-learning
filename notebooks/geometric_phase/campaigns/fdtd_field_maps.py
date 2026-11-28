"""Capture complex near fields from the actual periodic three-dimensional devices.

The two runs are an empty-cell reference and a circularly excited device, using
Meep's C++ engine. Saved maps are illustrative at their stated mesh and recording
window; far-field convergence does not certify pointwise fields at interfaces.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import sys
import time

import meep as mp
import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
import fdtd

CPLUS = np.array([1.0, 1j]) / np.sqrt(2)
CMINUS = CPLUS.conj()


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def slices_for(spec):
    px, py = spec["period"]
    xy = [("xy_bottom", -0.20), ("xy_top", 0.20)] if spec["name"] == "twisted" else [("xy", 0.0)]
    return [dict(name=name, center=[0.0, 0.0, z], size=[px, py, 0.0],
                 varying_axes=["x", "y"]) for name, z in xy] + [
        dict(name="xz", center=[0.0, 0.0, 0.0], size=[px, 0.0, spec["height"] + 0.8],
             varying_axes=["x", "z"])]


def simulate(spec, settings, slices, *, empty, minus_flux=None):
    height = spec["height"]
    px, py = spec["period"]
    frequency = 1 / settings["wavelength"]
    gap, padding, pml, resolution = (settings[key] for key in ("gap", "padding", "pml", "resolution"))
    length = np.ceil((height + 2 * (gap + padding + pml)) * resolution) / resolution
    front, back = -height / 2 - gap, height / 2 + gap
    source_z = front - 0.2
    sources = [mp.Source(mp.GaussianSource(frequency, fwidth=settings["frequency_width"] * frequency),
                         component=component, amplitude=amplitude,
                         center=mp.Vector3(z=source_z), size=mp.Vector3(px, py))
               for component, amplitude in zip((mp.Ex, mp.Ey), CPLUS)]
    sim = mp.Simulation(cell_size=mp.Vector3(px, py, length), dimensions=3,
                        resolution=resolution, Courant=settings["courant"],
                        boundary_layers=[mp.PML(pml, direction=mp.Z)], k_point=mp.Vector3(),
                        geometry=[] if empty else fdtd.geometry(spec), sources=sources, eps_averaging=True,
                        force_complex_fields=True)
    maps = {}
    components = [mp.Ex, mp.Ey, mp.Ez]
    for entry in slices:
        maps[entry["name"]] = sim.add_dft_fields(components, frequency, 0, 1,
                                center=mp.Vector3(*entry["center"]), size=mp.Vector3(*entry["size"]),
                                decimation_factor=1)
    ports, fluxes = [], []
    for z in (front, back):
        ports.append(sim.add_dft_fields(components, frequency, 0, 1,
                     center=mp.Vector3(z=z), size=mp.Vector3(px, py), decimation_factor=1))
        fluxes.append(sim.add_flux(frequency, 0, 1,
                      mp.FluxRegion(center=mp.Vector3(z=z), size=mp.Vector3(px, py)), decimation_factor=1))
    if minus_flux is not None:
        sim.load_minus_flux_data(fluxes[0], minus_flux)
    start = time.perf_counter()
    sim.run(until_after_sources=settings["after_sources"])
    values = {}
    for entry in slices:
        name = entry["name"]
        monitor = maps[name]
        metadata = sim.get_array_metadata(dft_cell=monitor)
        shape = np.asarray(metadata.w).shape
        fields = np.stack([np.broadcast_to(sim.get_dft_array(monitor, c, 0), shape) for c in components], axis=-1)
        epsilon = np.asarray(sim.get_array(component=mp.Dielectric, center=mp.Vector3(*entry["center"]),
                                          size=mp.Vector3(*entry["size"])))
        if epsilon.shape != shape:
            raise RuntimeError(f"Material and field slice shapes differ for {name}: {epsilon.shape} vs {shape}")
        if fields.dtype != np.complex128:
            raise RuntimeError(f"Expected complex128 fields; got {fields.dtype}")
        values[name] = dict(fields=fields, epsilon=epsilon,
                            axes={axis: np.asarray(getattr(metadata, axis)) for axis in ("x", "y", "z")},
                            weights=np.asarray(metadata.w))
    port_fields = []
    for port in ports:
        weights = sim.get_array_metadata(dft_cell=port).w
        port_fields.append([np.sum(weights * sim.get_dft_array(port, c, 0)) / np.sum(weights) for c in components])
    result = dict(slices=values, port_fields=np.asarray(port_fields),
                  flux=np.array([mp.get_fluxes(f)[0] for f in fluxes]),
                  reflection_flux_data=sim.get_flux_data(fluxes[0]) if empty else None,
                  nominal_cell=[px, py, float(length)], monitor_z=[front, back], source_z=source_z,
                  final_time=sim.meep_time(), time_steps=sim.fields.t, dt=sim.fields.dt,
                  elapsed_seconds=time.perf_counter() - start)
    sim.reset_meep()
    return result


def run(spec, settings):
    fdtd.validate(spec, settings)
    mp.verbosity(0)
    start = time.perf_counter()
    slices = slices_for(spec)
    reference = simulate(spec, settings, slices, empty=True)
    actual = simulate(spec, settings, slices, empty=False, minus_flux=reference["reflection_flux_data"])
    incident = reference["port_fields"][0]
    amplitude_front = np.vdot(CPLUS, incident[:2])
    amplitude_back = np.vdot(CPLUS, reference["port_fields"][1, :2])
    if not np.isfinite(amplitude_front) or abs(amplitude_front) < 1e-12:
        raise RuntimeError("The empty reference has no measurable incident circular amplitude.")
    polarization_error = float(np.linalg.norm(incident[:2] / amplitude_front - CPLUS))
    longitudinal_error = float(abs(incident[2] / amplitude_front))
    if max(polarization_error, longitudinal_error) > 1e-10:
        raise RuntimeError(f"The empty field is not the requested C+ state: {polarization_error}, {longitudinal_error}")
    k0 = 2 * np.pi / settings["wavelength"]
    amplitude_face = amplitude_front * np.exp(1j * k0 * settings["gap"])
    arrays, descriptions = {}, []
    for entry in slices:
        name = entry["name"]
        a, ref = actual["slices"][name], reference["slices"][name]
        for axis in ("x", "y", "z"):
            if not np.array_equal(a["axes"][axis], ref["axes"][axis]):
                raise RuntimeError("Reference and device slice grids differ.")
            arrays[f"{name}_{axis}"] = a["axes"][axis]
        e, e0 = a["fields"] / amplitude_face, ref["fields"] / amplitude_face
        arrays.update({f"{name}_E": e, f"{name}_E_empty": e0,
                       f"{name}_E_raw": a["fields"], f"{name}_E_empty_raw": ref["fields"],
                       f"{name}_intensity": np.sum(np.abs(e)**2, axis=-1),
                       f"{name}_intensity_empty": np.sum(np.abs(e0)**2, axis=-1),
                       f"{name}_epsilon_display": a["epsilon"], f"{name}_weights": a["weights"]})
        descriptions.append(dict(**entry, field_shape=list(e.shape), component_order=["Ex", "Ey", "Ez"],
                                 array_axis_order=entry["varying_axes"] + ["component"],
                                 coordinate_lengths={axis: int(len(a["axes"][axis])) for axis in ("x", "y", "z")},
                                 intensity_range=[float(np.min(arrays[f"{name}_intensity"])),
                                                  float(np.max(arrays[f"{name}_intensity"]))]))
    r = (actual["port_fields"][0, :2] - incident[:2]) / amplitude_front * np.exp(-2j * k0 * settings["gap"])
    t = actual["port_fields"][1, :2] / amplitude_back * np.exp(1j * k0 * spec["height"])
    co, cross = np.vdot(CPLUS, t), np.vdot(CMINUS, t)
    reflectance = float(-actual["flux"][0] / reference["flux"][0])
    transmittance = float(actual["flux"][1] / reference["flux"][1])
    if not all(np.all(np.isfinite(value)) for value in arrays.values()):
        raise RuntimeError("Nonfinite values appeared in the field data.")
    return arrays, dict(
        device=spec, settings=settings, slices=descriptions,
        source=dict(polarization="C+=(1,i,0)/sqrt(2), laboratory components; exp(-i omega t)",
                    current_components=["Ex", "Ey"], current_amplitudes=fdtd.encode(CPLUS),
                    gaussian_frequency=1 / settings["wavelength"],
                    gaussian_fwidth=settings["frequency_width"] / settings["wavelength"], gaussian_cutoff=5.0,
                    force_complex_fields=True,
                    empty_polarization_error=polarization_error, empty_longitudinal_fraction=longitudinal_error),
        normalization=dict(quantity="sum(|Ex|^2+|Ey|^2+|Ez|^2)/|E_inc|^2",
                           interpretation="Electric-field enhancement, not Poynting flux or local electromagnetic energy density.",
                           incident_amplitude_at_front_monitor=fdtd.encode(amplitude_front),
                           incident_amplitude_at_entrance_face=fdtd.encode(amplitude_face),
                           phase_reference="empty incident C+ amplitude at physical entrance face, using exp(+ik gap)",
                           empty_port_fields=fdtd.encode(reference["port_fields"]),
                           device_port_fields=fdtd.encode(actual["port_fields"])),
        circular_response=dict(reflection_vector=fdtd.encode(r), transmission_vector=fdtd.encode(t),
                               co_amplitude=fdtd.encode(co), cross_amplitude=fdtd.encode(cross),
                               converted_power=float(abs(cross)**2), unconverted_power=float(abs(co)**2),
                               reflectance=reflectance, transmittance=transmittance,
                               flux_balance_error=abs(reflectance + transmittance - 1),
                               flux_vs_amplitude_error=max(abs(reflectance - float(np.vdot(r, r).real)),
                                                           abs(transmittance - float(np.vdot(t, t).real)))),
        grid=dict(nominal_cell=actual["nominal_cell"], monitor_z=actual["monitor_z"], source_z=actual["source_z"],
                  final_time=actual["final_time"], time_steps=actual["time_steps"], dt=actual["dt"],
                  coordinate_source="Meep get_array_metadata(dft_cell=monitor); arrays are centered-grid samples.",
                  epsilon_display="Meep scalar dielectric display values on the matching centered grid; geometry is specified separately."),
        scope="Actual three-dimensional near fields from periodic devices illuminated by a circular plane-wave pulse.",
        limitation="Illustrative field maps at the stated grid and recording window. No pointwise convergence certificate, especially at sharp material interfaces; far-field convergence does not establish one.",
        provenance=dict(engine="Meep C++ FDTD, serial conda-forge build", meep=mp.__version__,
                        python=platform.python_version(), numpy=np.__version__, single_precision=mp.is_single_precision(),
                        script_sha256=sha256(Path(__file__)), fdtd_driver_sha256=sha256(BASE / "fdtd.py"),
                        cpu_affinity=sorted(os.sched_getaffinity(0)), reference_seconds=reference["elapsed_seconds"],
                        device_seconds=actual["elapsed_seconds"], elapsed_seconds=time.perf_counter() - start,
                        peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["vacuum", "fin", "pair", "twisted"], default="fin")
    parser.add_argument("--angle", type=float, default=30.0)
    parser.add_argument("--resolution", type=int, default=60)
    parser.add_argument("--after-sources", type=float)
    parser.add_argument("--output-stem", type=Path, required=True)
    args = parser.parse_args()
    destination_npz = args.output_stem.with_suffix(".npz")
    destination_json = args.output_stem.with_suffix(".json")
    if destination_npz.exists() or destination_json.exists():
        raise FileExistsError("Preserve existing field data; choose an unused output stem.")
    settings = dict(resolution=args.resolution, pml=0.6, gap=0.4, padding=0.4,
                    after_sources=args.after_sources if args.after_sources is not None else (80.0 if args.device == "pair" else 40.0),
                    courant=0.5, wavelength=1.0, frequency_width=0.5)
    spec = fdtd.device(args.device, args.angle)
    print(json.dumps(dict(status="starting", device=spec, settings=settings, cpu_affinity=sorted(os.sched_getaffinity(0)))), flush=True)
    arrays, metadata = run(spec, settings)
    destination_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination_npz, **arrays)
    metadata["artifact"] = dict(npz_filename=destination_npz.name, npz_sha256=sha256(destination_npz),
                                 array_keys=list(arrays))
    destination_json.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(dict(status="complete", output=str(destination_json),
                          circular_response=metadata["circular_response"], provenance=metadata["provenance"])), flush=True)


if __name__ == "__main__":
    main()
