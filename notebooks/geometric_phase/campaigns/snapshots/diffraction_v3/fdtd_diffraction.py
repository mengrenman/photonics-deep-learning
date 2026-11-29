"""Three-dimensional periodic FDTD with order-resolved vacuum scattering.

The Meep C++ engine advances the fields. This driver saves weighted Fourier
coefficients, unprocessed plane fields, fluxes, and optional near-field slices.
The NumPy diffraction module supplies explicit polarization and phase conventions.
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
import diffraction as df

SOURCE_HASH = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
DIFFRACTION_HASH = hashlib.sha256(Path(df.__file__).read_bytes()).hexdigest()
DEFAULTS = dict(resolution=40, wavelength=1.0, pml=1.0, gap=0.6,
                padding=0.4, courant=0.5, frequency_width=0.5)
COMPONENTS = (mp.Ex, mp.Ey, mp.Hx, mp.Hy)


def encode(value):
    array = np.asarray(value, dtype=complex)
    return np.stack((array.real, array.imag), axis=-1).tolist()


def axes(angle):
    reduced = float(angle) % 360
    quarter = round(reduced / 90)
    if abs(reduced - 90 * quarter) < 1e-12:
        return ((1., 0.), (0., 1.), (-1., 0.), (0., -1.))[quarter % 4]
    return float(np.cos(np.deg2rad(reduced))), float(np.sin(np.deg2rad(reduced)))


def device(name):
    period = [2.2, 0.55]
    if name in ("forward", "reverse", "aligned"):
        angles = {"forward": [0., 45., 90., 135.],
                  "reverse": [0., 135., 90., 45.], "aligned": [0.] * 4}[name]
        blocks = [dict(size=[0.28, 0.18, 0.43], center=[float(x), 0., 0.],
                       angle_deg=a, epsilon=6.25)
                  for x, a in zip(np.array([-1.5, -0.5, 0.5, 1.5]) * 0.55, angles)]
        return dict(name=name, period=period, height=0.43, blocks=blocks)
    if name == "grating":
        return dict(name=name, period=period, height=0.2, blocks=[
            dict(size=[0.7, 0.55, 0.2], center=[0., 0., 0.], angle_deg=0., epsilon=2.25,
                 infinite_y=True)])
    if name in ("vacuum", "slab"):
        return dict(name=name, period=period, height=0.2, blocks=[] if name == "vacuum" else [
            dict(size=[2.2, 0.55, 0.2], center=[0., 0., 0.], angle_deg=0., epsilon=2.25,
                 infinite_xy=True)])
    raise ValueError(f"Unknown device {name}")


def validate(spec, settings, windows):
    if mp.is_single_precision():
        raise ValueError("This study requires a double-precision Meep build.")
    if not windows:
        raise ValueError("At least one recording window is required.")
    if len(spec["period"]) != 2:
        raise ValueError("Specify exactly two transverse periods.")
    numeric = list(settings.values()) + list(windows) + spec["period"] + [spec["height"]]
    if not np.isfinite(numeric).all() or min(numeric) <= 0:
        raise ValueError("Geometry, numerical settings, and recording windows must be finite and positive.")
    if settings["resolution"] != int(settings["resolution"]) or settings["courant"] > 0.5:
        raise ValueError("Use an integer resolution and a Courant factor at most 0.5.")
    if settings["padding"] < 0.3:
        raise ValueError("The fixed source offset requires outer air padding at least 0.3.")
    if sorted(set(windows)) != list(windows):
        raise ValueError("Recording windows must be strictly increasing.")
    lengths = np.asarray(spec["period"]) * settings["resolution"]
    if not np.allclose(lengths, np.round(lengths), rtol=0, atol=1e-10):
        raise ValueError("Each transverse period must contain an integer number of grid cells.")
    df.propagating_orders(spec["period"], settings["wavelength"])
    for block in spec["blocks"]:
        if len(block["size"]) != 3 or len(block["center"]) != 3:
            raise ValueError("Each block size and center must have three coordinates.")
        if not np.isfinite(block["size"] + block["center"] + [block["angle_deg"], block["epsilon"]]).all():
            raise ValueError("Nonfinite block geometry.")
        if min(block["size"]) <= 0 or block["epsilon"] < 1:
            raise ValueError("Use positive block dimensions and relative permittivity at least one.")
        if abs(block["center"][2]) + block["size"][2]/2 > spec["height"]/2 + 1e-12:
            raise ValueError("Block extends beyond its declared bounding faces.")
        c, s = axes(block["angle_deg"])
        extent = np.abs([[c, -s], [s, c]]) @ np.array(block["size"][:2])/2
        if np.any(np.abs(block["center"][:2]) + extent > np.array(spec["period"])/2 + 1e-12):
            raise ValueError("Blocks crossing a periodic seam need explicit periodic copies.")


def geometry(spec):
    result = []
    for b in spec["blocks"]:
        size = list(b["size"])
        if b.get("infinite_y"):
            size[1] = mp.inf
        if b.get("infinite_xy"):
            size[:2] = [mp.inf, mp.inf]
        c, s = axes(b["angle_deg"])
        result.append(mp.Block(size=mp.Vector3(*size), center=mp.Vector3(*b["center"]),
                               e1=mp.Vector3(c, s), e2=mp.Vector3(-s, c),
                               material=mp.Medium(epsilon=b["epsilon"])))
    return result


def layout(spec, settings):
    h, gap = spec["height"], settings["gap"]
    length = np.ceil((h + 2*(gap + settings["padding"] + settings["pml"]))
                     * settings["resolution"]) / settings["resolution"]
    return float(length), [-h/2-gap, h/2+gap], -h/2-gap-0.2


def checkpoint_run(sim, windows, collect):
    results = []
    previous = 0.
    for index, window in enumerate(windows):
        if index == 0:
            sim.run(until_after_sources=window)
        else:
            sim.run(until=window-previous)
        results.append(collect(window))
        previous = window
    return results


def empty_reference(spec, settings, windows):
    """Exact uniform-transverse reduction with matched source, z grid, and time."""
    length, positions, source_z = layout(spec, settings)
    frequency = 1/settings["wavelength"]
    sim = mp.Simulation(cell_size=mp.Vector3(z=length), dimensions=1,
                        resolution=settings["resolution"], Courant=settings["courant"],
                        k_point=mp.Vector3(), boundary_layers=[mp.PML(settings["pml"], direction=mp.Z)],
                        sources=[mp.Source(mp.GaussianSource(frequency, fwidth=frequency*settings["frequency_width"]),
                                           component=mp.Ex, center=mp.Vector3(z=source_z))])
    planes, fluxes = [], []
    for z in positions:
        planes.append(sim.add_dft_fields(list(COMPONENTS), frequency, 0, 1,
                                        center=mp.Vector3(z=z), size=mp.Vector3(), decimation_factor=1))
        fluxes.append(sim.add_flux(frequency, 0, 1, mp.FluxRegion(center=mp.Vector3(z=z), direction=mp.Z),
                                  decimation_factor=1))
    area = float(np.prod(spec["period"]))
    start = time.perf_counter()

    def collect(window):
        raw = []
        for monitor, z in zip(planes, positions):
            metadata = sim.get_array_metadata(dft_cell=monitor)
            if len(metadata.z) != 1 or not np.isclose(metadata.z[0], z, rtol=0, atol=1e-12):
                raise ValueError("Reference monitor coordinates differ from the phase convention.")
            weights = metadata.w
            raw.append([np.sum(weights*sim.get_dft_array(monitor, c, 0))/np.sum(weights) for c in COMPONENTS])
        raw = np.asarray(raw)
        fields = np.stack((raw, raw[:, [1, 0, 3, 2]] * np.array([-1, 1, -1, 1])), axis=-1)
        return dict(after_sources=window, fields=fields,
                    flux=np.array([mp.get_fluxes(f)[0] for f in fluxes])*area,
                    final_time=sim.meep_time(), time_steps=sim.fields.t, dt=sim.fields.dt)

    records = checkpoint_run(sim, windows, collect)
    elapsed = time.perf_counter()-start
    sim.reset_meep()
    return records, elapsed


def simulate_column(spec, settings, windows, polarization, orders, *, capture=False, empty=False):
    length, positions, source_z = layout(spec, settings)
    px, py = spec["period"]
    frequency = 1/settings["wavelength"]
    sim = mp.Simulation(cell_size=mp.Vector3(px, py, length), dimensions=3,
                        resolution=settings["resolution"], Courant=settings["courant"],
                        k_point=mp.Vector3(), geometry=[] if empty else geometry(spec),
                        boundary_layers=[mp.PML(settings["pml"], direction=mp.Z)],
                        sources=[mp.Source(mp.GaussianSource(frequency, fwidth=frequency*settings["frequency_width"]),
                                           component=(mp.Ex, mp.Ey)[polarization], center=mp.Vector3(z=source_z),
                                           size=mp.Vector3(px, py))], eps_averaging=True)
    planes, fluxes = [], []
    for z in positions:
        planes.append(sim.add_dft_fields(list(COMPONENTS), frequency, 0, 1,
                                        center=mp.Vector3(z=z), size=mp.Vector3(px, py), decimation_factor=1))
        fluxes.append(sim.add_flux(frequency, 0, 1, mp.FluxRegion(center=mp.Vector3(z=z), size=mp.Vector3(px, py)),
                                  decimation_factor=1))
    slices = {}
    if capture:
        for name, size in (("xy", mp.Vector3(px, py)), ("xz", mp.Vector3(px, 0, spec["height"]+1.2))):
            slices[name] = sim.add_dft_fields([mp.Ex, mp.Ey, mp.Ez], frequency, 0, 1,
                                             center=mp.Vector3(), size=size, decimation_factor=1)
    arrays, plane_info = {}, []
    start = time.perf_counter()

    def collect(window):
        coefficients = []
        for side, monitor in zip(("front", "back"), planes):
            meta = sim.get_array_metadata(dft_cell=monitor)
            expected_z = positions[0 if side == "front" else 1]
            if len(meta.z) != 1 or not np.isclose(meta.z[0], expected_z, rtol=0, atol=1e-12):
                raise ValueError("Actual monitor z differs from the phase deembedding plane.")
            if not np.isclose(np.sum(meta.w), px*py, rtol=1e-12, atol=1e-12):
                raise ValueError("Monitor quadrature does not cover the declared periodic area.")
            fields = np.stack([sim.get_dft_array(monitor, c, 0) for c in COMPONENTS], axis=-1)
            coefficients.append(df.fourier_project(fields, meta.x, meta.y, meta.w, orders))
            key = f"input{polarization}_{side}_window{window:g}"
            arrays[key+"_fields"] = fields
            for axis in ("x", "y", "z", "w"):
                arrays[key+"_"+axis] = np.asarray(getattr(meta, axis))
            if len(plane_info) < 2:
                plane_info.append(dict(side=side, shape=list(fields.shape), weight_sum=float(np.sum(meta.w)),
                                       x_extent=[float(min(meta.x)), float(max(meta.x))],
                                       y_extent=[float(min(meta.y)), float(max(meta.y))], z=np.asarray(meta.z).tolist()))
        return dict(after_sources=window, coefficients=np.asarray(coefficients),
                    net_flux=np.array([mp.get_fluxes(f)[0] for f in fluxes]),
                    final_time=sim.meep_time(), time_steps=sim.fields.t, dt=sim.fields.dt)

    records = checkpoint_run(sim, windows, collect)
    for name, monitor in slices.items():
        meta = sim.get_array_metadata(dft_cell=monitor)
        arrays[f"input{polarization}_{name}_E"] = np.stack(
            [sim.get_dft_array(monitor, c, 0) for c in (mp.Ex, mp.Ey, mp.Ez)], axis=-1)
        for axis in ("x", "y", "z", "w"):
            arrays[f"input{polarization}_{name}_"+axis] = np.asarray(getattr(meta, axis))
    elapsed = time.perf_counter()-start
    sim.reset_meep()
    return records, arrays, dict(seconds=elapsed, plane_metadata=plane_info,
                                nominal_cell=[px, py, length], monitor_z=positions, source_z=source_z)


def run(spec, settings, windows, *, capture=False):
    validate(spec, settings, windows)
    mp.verbosity(0)
    start = time.perf_counter()
    orders = df.propagating_orders(spec["period"], settings["wavelength"])
    references, reference_seconds = empty_reference(spec, settings, windows)
    columns, arrays, execution = [], {}, []
    for j in range(2):
        values, saved, metadata = simulate_column(spec, settings, windows, j, orders, capture=capture)
        columns.append(values)
        arrays.update(saved)
        execution.append(metadata)
    checkpoints = []
    for i, window in enumerate(windows):
        coeff = np.stack([columns[j][i]["coefficients"] for j in range(2)], axis=-1)
        ref = references[i]
        if any(columns[j][i]["time_steps"] != ref["time_steps"] for j in range(2)):
            raise ValueError("Source columns and empty reference have different recording lengths.")
        r, t = df.face_scattering(coeff[0], coeff[1], ref["fields"], orders, spec["height"], settings["gap"])
        flux = np.stack([columns[j][i]["net_flux"] for j in range(2)], axis=-1)
        reflected_flux = 1-flux[0]/ref["flux"][0]
        transmitted_flux = flux[1]/ref["flux"][1]
        power_r, power_t = np.sum(abs(r)**2, axis=(0, 1)), np.sum(abs(t)**2, axis=(0, 1))
        gram = sum(matrix.conj().T @ matrix for matrix in r) + sum(matrix.conj().T @ matrix for matrix in t)
        checkpoints.append(dict(after_sources=window, reflection=encode(r), transmission=encode(t),
                                coefficients=encode(coeff), reference_fields=encode(ref["fields"]),
                                reference_flux=ref["flux"].tolist(), device_net_flux=flux.tolist(),
                                reflected_power_per_input=power_r.tolist(), transmitted_power_per_input=power_t.tolist(),
                                flux_reflected_power_per_input=reflected_flux.tolist(),
                                flux_transmitted_power_per_input=transmitted_flux.tolist(),
                                max_flux_amplitude_difference=float(max(np.max(abs(power_r-reflected_flux)),
                                                                       np.max(abs(power_t-transmitted_flux)))),
                                lossless_matrix_defect=float(np.linalg.norm(gram-np.eye(2), 2)),
                                time_records=[{k: columns[j][i][k] for k in ("final_time", "time_steps", "dt")} for j in range(2)]))
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise ValueError("Nonfinite field data cannot be published as a numerical record.")
    ranks = [dict(rank=mp.my_rank(), pid=os.getpid(), cpu_affinity=sorted(os.sched_getaffinity(0)),
                  peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                  driver_sha256=SOURCE_HASH, diffraction_sha256=DIFFRACTION_HASH)]
    if mp.count_processors() > 1:
        from mpi4py import MPI
        ranks = MPI.COMM_WORLD.allgather(ranks[0])
        if any(rank["driver_sha256"] != SOURCE_HASH or rank["diffraction_sha256"] != DIFFRACTION_HASH for rank in ranks):
            raise ValueError("MPI ranks loaded different numerical sources.")
    record = dict(device=spec, settings=settings, recording_windows=list(windows),
                  orders=[order._asdict() for order in orders], checkpoints=checkpoints,
                  execution=execution, empty_reference_seconds=reference_seconds,
                  elapsed_seconds=time.perf_counter()-start,
                  peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                  mpi_ranks=ranks,
                  sum_rank_peak_rss_upper_bound_bytes=sum(rank["peak_process_rss_bytes"] for rank in ranks),
                  field_slices_captured=capture,
                  provenance=dict(driver_sha256=SOURCE_HASH, diffraction_sha256=DIFFRACTION_HASH,
                                  source_hash_capture="module import before simulation", meep=mp.__version__,
                                  single_precision=mp.is_single_precision(), python=platform.python_version(),
                                  numpy=np.__version__, cpu_affinity=sorted(os.sched_getaffinity(0)),
                                  engine="Meep C++ FDTD", process_count=mp.count_processors(),
                                  time_convention="exp(-i omega t)",
                                  exterior="vacuum", output_basis="right-handed p,s for each propagation direction",
                                  input_basis="normal-incidence laboratory Ex,Ey",
                                  normalization="sqrt(kz/k0) times outgoing unit-vector electric amplitude / incident electric amplitude",
                                  phase_reference="physical bounding faces; transmission uses matched empty exit field",
                                  flux_diagnostic="front net flux minus matched incident flux; no Fourier-flux-field subtraction",
                                  scope="periodic x/y, PML z; all propagating normal-incidence vacuum orders; scalar lossless blocks"))
    return record, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["vacuum", "slab", "grating", "forward", "reverse", "aligned"], required=True)
    for key, default in DEFAULTS.items():
        parser.add_argument("--"+key.replace("_", "-"), type=int if key == "resolution" else float, default=default)
    parser.add_argument("--windows", type=float, nargs="+", default=[40.])
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--shift-x", type=float, default=0.)
    parser.add_argument("--shift-y", type=float, default=0.)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    arrays_path = args.output.with_suffix(".npz")
    if args.output.exists() or arrays_path.exists():
        raise FileExistsError("Preserve previous evidence and choose an unused output name.")
    spec = device(args.device)
    for block in spec["blocks"]:
        block["center"][0] += args.shift_x
        block["center"][1] += args.shift_y
    record, arrays = run(spec, {key: getattr(args, key) for key in DEFAULTS}, args.windows, capture=args.capture)
    # Field extraction and MPI collectives above run on every rank. Only rank
    # zero owns the result files; other ranks finish without competing writers.
    if not mp.am_master():
        return
    json.dumps(record, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with arrays_path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    record["artifact"] = dict(npz=arrays_path.name, sha256=hashlib.sha256(arrays_path.read_bytes()).hexdigest(),
                              arrays={key: dict(shape=list(value.shape), dtype=str(value.dtype)) for key, value in arrays.items()})
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(record, indent=2, allow_nan=False)+"\n")
    last = record["checkpoints"][-1]
    print(json.dumps(dict(output=str(args.output), seconds=record["elapsed_seconds"],
                          max_flux_amplitude_difference=last["max_flux_amplitude_difference"],
                          lossless_matrix_defect=last["lossless_matrix_defect"])), flush=True)


if __name__ == "__main__":
    main()
