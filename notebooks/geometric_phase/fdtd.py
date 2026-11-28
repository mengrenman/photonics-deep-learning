"""Three-dimensional periodic dielectric devices using Meep's C++ FDTD engine.

The Python layer defines geometry and measurements; it is not a new FDTD solver.
Only normal incidence, vacuum exteriors, and subwavelength periods are accepted.
Run this module in the separate photonics-meep environment.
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

SOURCE_SHA256_AT_IMPORT = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def rotation_components(angle_degrees):
    """Keep cardinal axes exact for Meep's interface-normal classification."""
    angle = float(angle_degrees) % 360.0
    quarter = round(angle / 90.0)
    if abs(angle - 90.0 * quarter) < 1e-12:
        return ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))[quarter % 4]
    radians = np.deg2rad(angle)
    return float(np.cos(radians)), float(np.sin(radians))


def encode(a):
    a = np.asarray(a, dtype=complex)
    return np.stack((a.real, a.imag), axis=-1).tolist()


def decode(a):
    a = np.asarray(a)
    return a[..., 0] + 1j * a[..., 1]


def device(name, angle=0.0):
    """Return physical dimensions in units of the reference vacuum wavelength."""
    fin = dict(size=[0.28, 0.18, 0.43], center=[0., 0., 0.], angle_deg=angle, epsilon=6.25)
    if name in ("fin", "vacuum", "slab"):
        return dict(name=name, period=[0.55, 0.55], height=0.43,
                    blocks=[] if name == "vacuum" else [fin],
                    uniform_slab=name == "slab")
    if name == "pair":
        return dict(name=name, period=[0.8, 0.8], height=0.43, blocks=[
            dict(size=[0.24, 0.10, 0.43], center=[-0.17, 0., 0.], angle_deg=20., epsilon=6.25),
            dict(size=[0.24, 0.10, 0.43], center=[0.17, 0., 0.], angle_deg=-20., epsilon=6.25)])
    if name == "twisted":
        return dict(name=name, period=[0.55, 0.55], height=0.65, blocks=[
            dict(size=[0.28, 0.18, 0.25], center=[0., 0., -0.20], angle_deg=0., epsilon=6.25),
            dict(size=[0.28, 0.18, 0.25], center=[0., 0., 0.20], angle_deg=40., epsilon=6.25)])
    raise ValueError(f"Unknown device: {name}")


def geometry(spec):
    blocks = []
    for b in spec["blocks"]:
        c, s = rotation_components(b["angle_deg"])
        size = list(b["size"])
        if spec.get("uniform_slab"):
            size[:2] = [mp.inf, mp.inf]
        blocks.append(mp.Block(size=mp.Vector3(*size), center=mp.Vector3(*b["center"]),
                               e1=mp.Vector3(c, s),
                               e2=mp.Vector3(-s, c),
                               material=mp.Medium(epsilon=b["epsilon"])))
    return blocks


def validate(spec, settings):
    if mp.is_single_precision():
        raise RuntimeError("This study requires double-precision Meep.")
    if not all(np.isfinite(x) for x in [*spec["period"], spec["height"], *settings.values()]):
        raise ValueError("All dimensions and numerical settings must be finite.")
    if len(spec["period"]) != 2 or min(spec["period"]) <= 0 or spec["height"] <= 0:
        raise ValueError("Positive periods and bounding height are required.")
    if max(spec["period"]) >= settings["wavelength"]:
        raise ValueError("This driver accounts for only the zero propagating order.")
    if min(settings[k] for k in ("resolution", "pml", "gap", "after_sources", "wavelength")) <= 0:
        raise ValueError("Positive grid, boundary, wavelength, and time parameters are required.")
    if not 0 < settings["courant"] <= 0.5:
        raise ValueError("Use a Courant factor in (0, 0.5].")
    if settings.get("padding", 0.4) <= 0.2:
        raise ValueError("The outer air padding must contain the source, 0.2 before the monitor.")
    if settings.get("frequency_width", 0.5) <= 0:
        raise ValueError("A positive relative pulse bandwidth is required.")
    if settings["resolution"] != int(settings["resolution"]):
        raise ValueError("Use an integer resolution.")
    if any(abs(p * settings["resolution"] - round(p * settings["resolution"])) > 1e-8
           for p in spec["period"]):
        raise ValueError("Choose a resolution preserving the physical transverse periods exactly.")
    for b in spec["blocks"]:
        if len(b["size"]) != 3 or len(b["center"]) != 3:
            raise ValueError("Block size and center must have three entries.")
        if not all(np.isfinite(x) for x in [*b["size"], *b["center"], b["angle_deg"], b["epsilon"]]):
            raise ValueError("Block dimensions and permittivity must be finite.")
        if min(b["size"]) <= 0 or b["epsilon"] < 1:
            raise ValueError("Only positive-size lossless dielectric blocks with epsilon >= 1 are supported.")
        if abs(b["center"][2]) + b["size"][2] / 2 > spec["height"] / 2 + 1e-12:
            raise ValueError("Blocks must lie within the declared bounding faces.")
        if not spec.get("uniform_slab"):
            c, s = rotation_components(b["angle_deg"])
            extent = np.abs([[c, -s], [s, c]]) @ np.array(b["size"][:2]) / 2
            if np.any(np.abs(b["center"][:2]) + extent > np.array(spec["period"]) / 2 + 1e-12):
                raise ValueError("Blocks crossing the periodic seam are not supported by this driver.")


def simulate_column(spec, settings, polarization, *, empty=False, minus_flux=None):
    """Run one source column and return plane-averaged fields and integrated flux."""
    mp.verbosity(0)
    height = spec["height"]
    px, py = spec["period"]
    gap, pml = settings["gap"], settings["pml"]
    z_front = -height / 2 - gap
    z_back = height / 2 + gap
    z_source = z_front - 0.2
    length = np.ceil((height + 2 * (gap + settings.get("padding", 0.4) + pml)) * settings["resolution"]) / settings["resolution"]
    frequency = 1 / settings["wavelength"]
    source = mp.Source(mp.GaussianSource(frequency, fwidth=settings.get("frequency_width", 0.5) * frequency),
                       component=(mp.Ex, mp.Ey)[polarization],
                       center=mp.Vector3(z=z_source), size=mp.Vector3(px, py))
    start = time.perf_counter()
    sim = mp.Simulation(cell_size=mp.Vector3(px, py, length), dimensions=3,
                        resolution=settings["resolution"], Courant=settings["courant"],
                        boundary_layers=[mp.PML(pml, direction=mp.Z)],
                        k_point=mp.Vector3(), geometry=[] if empty else geometry(spec),
                        sources=[source], eps_averaging=True)
    components = [mp.Ex, mp.Ey, mp.Hx, mp.Hy]
    planes, fluxes = [], []
    for z in (z_front, z_back):
        planes.append(sim.add_dft_fields(components, frequency, 0, 1,
                      center=mp.Vector3(z=z), size=mp.Vector3(px, py), decimation_factor=1))
        fluxes.append(sim.add_flux(frequency, 0, 1,
                      mp.FluxRegion(center=mp.Vector3(z=z), size=mp.Vector3(px, py)),
                      decimation_factor=1))
    if minus_flux is not None:
        sim.load_minus_flux_data(fluxes[0], minus_flux)
    sim.run(until_after_sources=settings["after_sources"])
    values = []
    for monitor in planes:
        weights = sim.get_array_metadata(dft_cell=monitor).w
        values.append([np.sum(weights * sim.get_dft_array(monitor, c, 0)) / np.sum(weights)
                       for c in components])
    result = dict(fields=np.asarray(values), flux=np.array([mp.get_fluxes(f)[0] for f in fluxes]),
                  reflection_flux_data=sim.get_flux_data(fluxes[0]) if empty else None,
                  time=sim.meep_time(), steps=sim.fields.t, dt=sim.fields.dt,
                  seconds=time.perf_counter() - start, nominal_cell=[px, py, length],
                  monitor_z=[z_front, z_back], source_z=z_source)
    sim.reset_meep()
    return result


def run(spec, settings):
    validate(spec, settings)
    start = time.perf_counter()
    r, t = np.zeros((2, 2), complex), np.zeros((2, 2), complex)
    columns = []
    k = 2 * np.pi / settings["wavelength"]
    # In the exp(-i omega t) convention, a forward vacuum wave is exp(+ikz).
    # Subtract the same-grid empty incident field at the reflection monitor.
    # Transmission is divided by the same-grid empty field at the exit monitor.
    # These ratios remove source amplitude/phase; the remaining factors move
    # both results to the physical bounding faces of the device.
    for j in range(2):
        reference = simulate_column(spec, settings, j, empty=True)
        actual = simulate_column(spec, settings, j,
                                 minus_flux=reference["reflection_flux_data"])
        ref_e, act_e = reference["fields"][:, :2], actual["fields"][:, :2]
        r[:, j] = (act_e[0] - ref_e[0]) / ref_e[0, j] * np.exp(-2j * k * settings["gap"])
        t[:, j] = act_e[1] / ref_e[1, j] * np.exp(1j * k * spec["height"])
        columns.append(dict(polarization=("Ex", "Ey")[j],
                            reference_fields=encode(reference["fields"]),
                            device_fields=encode(actual["fields"]),
                            reference_flux=reference["flux"].tolist(),
                            device_flux=actual["flux"].tolist(),
                            reflectance=float(-actual["flux"][0] / reference["flux"][0]),
                            transmittance=float(actual["flux"][1] / reference["flux"][1]),
                            reference_seconds=reference["seconds"], device_seconds=actual["seconds"],
                            final_time=actual["time"], time_steps=actual["steps"], dt=actual["dt"],
                            nominal_cell=actual["nominal_cell"], monitor_z=actual["monitor_z"],
                            source_z=actual["source_z"]))
    cplus = np.array([1., 1j]) / np.sqrt(2)
    cminus = cplus.conj()
    co, cross = np.vdot(cplus, t @ cplus), np.vdot(cminus, t @ cplus)
    return dict(device=spec, settings=settings, reflection=encode(r), transmission=encode(t),
                co_amplitude=encode(co), cross_amplitude=encode(cross),
                converted_power=float(abs(cross)**2), unconverted_power=float(abs(co)**2),
                flux_matrix_defect=float(np.linalg.norm(r.conj().T @ r + t.conj().T @ t - np.eye(2))),
                flux_vs_amplitude_error=max(max(abs(c["reflectance"] - np.linalg.norm(r[:, j])**2),
                                                abs(c["transmittance"] - np.linalg.norm(t[:, j])**2))
                                            for j, c in enumerate(columns)),
                columns=columns, elapsed_seconds=time.perf_counter() - start,
                peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                provenance=dict(meep_version=mp.__version__, single_precision=mp.is_single_precision(),
                                python=platform.python_version(), numpy=np.__version__,
                                source_sha256=SOURCE_SHA256_AT_IMPORT,
                                source_hash_capture="module import, before simulations",
                                cpu_affinity=sorted(os.sched_getaffinity(0)),
                                engine="Meep C++ FDTD, serial conda-forge build",
                                time_convention="exp(-i omega t)", phase_reference="device bounding faces",
                                periodic_directions=["x", "y"], pml_direction="z",
                                material_model="lossless nondispersive scalar dielectric in vacuum"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["vacuum", "slab", "fin", "pair", "twisted"], default="fin")
    parser.add_argument("--angle", type=float, default=0.)
    parser.add_argument("--shift-x", type=float, default=0.)
    parser.add_argument("--shift-y", type=float, default=0.)
    parser.add_argument("--resolution", type=int, default=40)
    parser.add_argument("--pml", type=float, default=0.6)
    parser.add_argument("--gap", type=float, default=0.4)
    parser.add_argument("--padding", type=float, default=0.4)
    parser.add_argument("--after-sources", type=float, default=40.)
    parser.add_argument("--courant", type=float, default=0.5)
    parser.add_argument("--wavelength", type=float, default=1.)
    parser.add_argument("--frequency-width", type=float, default=0.5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Keep previous evidence; choose a new output: {args.output}")
    settings = {k: getattr(args, k) for k in ("resolution", "pml", "gap", "padding", "after_sources", "courant", "wavelength", "frequency_width")}
    spec = device(args.device, args.angle)
    for block in spec["blocks"]:
        block["center"][0] += args.shift_x
        block["center"][1] += args.shift_y
    record = run(spec, settings)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(record, indent=2, allow_nan=False) + "\n"
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(serialized)
    print(json.dumps(dict(output=str(args.output), seconds=record["elapsed_seconds"],
                          converted_power=record["converted_power"],
                          flux_defect=record["flux_matrix_defect"],
                          flux_vs_amplitude_error=record["flux_vs_amplitude_error"])))


if __name__ == "__main__":
    main()
