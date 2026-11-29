"""Version 2 fixed-layout convergence driver with an explicit shared PML input.

The frozen notebook-05 numerical conventions are reused unchanged. Monitor gaps
do not move the source, PML, or cell. Completed input/window measurements are
published separately; they are evidence checkpoints, not FDTD restart files.
The asymptotic PML reflection parameter is shared by the 1D references,
3D devices, and material initialization. It is not a measured reflection bound.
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
import sys
import time

import meep as mp
import numpy as np


ROOT = next(parent for parent in Path(__file__).resolve().parents
            if (parent / "campaigns/snapshots/diffraction_v3/fdtd_diffraction.py").is_file())
SNAPSHOT = ROOT / "campaigns/snapshots/diffraction_v3"
sys.path.insert(0, str(SNAPSHOT))
_spec = importlib.util.spec_from_file_location("_convergence_frozen_base", SNAPSHOT / "fdtd_diffraction.py")
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)
df = base.df
DEFAULTS = {key: value for key, value in base.DEFAULTS.items() if key != "gap"}
DEFAULTS.update(padding=0.6, frequency_width=0.2, pml_reflection=1e-15)
SOURCE_PATHS = (Path(__file__).resolve(), Path(base.__file__).resolve(), Path(df.__file__).resolve())
SOURCE_HASHES = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in SOURCE_PATHS}
SOURCE_HASH = SOURCE_HASHES[str(Path(__file__).resolve())]
if base.SOURCE_HASH != "ff3b04c5670a649439b431c6701411cf1499ef67689ba3862a6fcfc8eb722d5f":
    raise RuntimeError("Unexpected frozen FDTD source")
if base.DIFFRACTION_HASH != "8f93c6d39b4ac6cf78c518f5d01edfef57c8813e97a9f28cdc0f3fd6589783c0":
    raise RuntimeError("Unexpected frozen diffraction conventions")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def device(name, shift_x=0.0, shift_y=0.0):
    """Build a geometry; primitive centering does not certify grid matching."""
    if not np.isfinite([shift_x, shift_y]).all():
        raise ValueError("Translations must be finite")
    if name == "primitive":
        spec = dict(name=name, period=[0.55, 0.55], height=0.43,
                    blocks=[dict(size=[0.28, 0.18, 0.43], center=[0., 0., 0.], angle_deg=0., epsilon=6.25)])
    else:
        spec = base.device(name)
    for block in spec["blocks"]:
        block["center"][0] += shift_x
        block["center"][1] += shift_y
    return spec


def validate(spec, settings, windows, gaps, layout_gap):
    """Check settings before constructing a simulation or output directory."""
    if set(settings) != set(DEFAULTS):
        raise ValueError("Settings must contain exactly the documented scalar options")
    validate_pml_reflection(settings["pml_reflection"])
    if not np.isfinite(layout_gap) or layout_gap <= 0:
        raise ValueError("layout_gap must be finite and positive")
    gaps = list(gaps)
    if not gaps or not np.isfinite(gaps).all() or min(gaps) <= 0:
        raise ValueError("Monitor gaps must be finite and positive")
    if gaps != sorted(set(gaps)):
        raise ValueError("Monitor gaps must be strictly increasing")
    if max(gaps) > layout_gap:
        raise ValueError("Monitor gaps cannot exceed the fixed layout gap")
    base.validate(spec, dict(settings, gap=layout_gap), list(windows))


def validate_pml_reflection(value):
    """Validate the design input, distinct from observed discrete reflection."""
    if isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or not 0 < value < 1:
        raise ValueError("pml_reflection must be finite and strictly between zero and one")
    return float(value)


def boundary_layers(settings):
    """Use this factory for every reference, device, and initialization path."""
    reflection = validate_pml_reflection(settings["pml_reflection"])
    return [mp.PML(settings["pml"], direction=mp.Z, R_asymptotic=reflection)]


def layout(spec, settings, layout_gap):
    """Fixed cell/source layout; deliberately has no monitor-gap argument."""
    length, _, source_z = base.layout(spec, dict(settings, gap=layout_gap))
    inner = length / 2 - settings["pml"]
    return dict(layout_gap=float(layout_gap), nominal_cell=[*spec["period"], length],
                source_z=source_z, physical_faces=[-spec["height"]/2, spec["height"]/2],
                nominal_pml_inner_z=[-inner, inner])


def plane_positions(height, gaps):
    return [[-height/2-gap, height/2+gap] for gap in gaps]


def _json_value(value):
    if isinstance(value, np.ndarray):
        return base.encode(value) if np.iscomplexobj(value) else value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def _comm():
    if mp.count_processors() > 1:
        from mpi4py import MPI
        return MPI.COMM_WORLD
    return None


def _master_call(action):
    """Broadcast publication errors so every MPI rank fails together."""
    packet = None
    if mp.am_master():
        try:
            packet = (True, action())
        except Exception as error:
            packet = (False, f"{type(error).__name__}: {error}")
    comm = _comm()
    if comm is not None:
        packet = comm.bcast(packet, root=0)
    if not packet[0]:
        raise RuntimeError(packet[1])
    return packet[1]


def prepare_output(output):
    output = Path(output)
    if output.suffix != ".json":
        raise ValueError("Final output must have a .json suffix")
    parts = output.with_suffix(".parts")

    def create():
        if output.exists() or parts.exists() or output.with_suffix(".npz").exists():
            raise FileExistsError("Preserve existing output and select an unused name")
        output.parent.mkdir(parents=True, exist_ok=True)
        parts.mkdir(exist_ok=False)
        return str(parts)

    return Path(_master_call(create))


def publish_part(parts, name, payload, arrays):
    """Exclusive checkpoint publication after collective field extraction."""
    def write():
        serialized = json.dumps(_json_value(payload), indent=2, allow_nan=False)
        if any(not np.isfinite(value).all() for value in arrays.values()):
            raise ValueError("Nonfinite checkpoint arrays")
        artifact = None
        if arrays:
            array_path = parts / f"{name}.npz"
            with array_path.open("xb") as stream:
                np.savez_compressed(stream, **arrays)
            artifact = dict(path=array_path.name, sha256=digest(array_path),
                            arrays={key: dict(shape=list(value.shape), dtype=str(value.dtype)) for key, value in arrays.items()})
        record = dict(json.loads(serialized), artifact=artifact)
        path = parts / f"{name}.json"
        with path.open("x", encoding="utf-8") as stream:
            json.dump(record, stream, indent=2, allow_nan=False)
            stream.write("\n")
        return dict(path=path.name, sha256=digest(path), artifact=artifact,
                    kind=payload["kind"], input=payload.get("input"), after_sources=payload["after_sources"])

    return _master_call(write)


def _make_simulation(spec, settings, layout_gap, polarization=0, *, empty=False):
    fixed = layout(spec, settings, layout_gap)
    frequency = 1/settings["wavelength"]
    return mp.Simulation(
        cell_size=mp.Vector3(z=fixed["nominal_cell"][2]) if empty else mp.Vector3(*fixed["nominal_cell"]),
        dimensions=1 if empty else 3, resolution=settings["resolution"], Courant=settings["courant"],
        k_point=mp.Vector3(), geometry=[] if empty else base.geometry(spec), eps_averaging=True,
        boundary_layers=boundary_layers(settings),
        sources=[mp.Source(mp.GaussianSource(frequency, fwidth=frequency*settings["frequency_width"]),
                           component=mp.Ex if empty else (mp.Ex, mp.Ey)[polarization],
                           center=mp.Vector3(z=fixed["source_z"]),
                           size=mp.Vector3() if empty else mp.Vector3(*spec["period"]))])


def native_grid_metadata(sim, spec, settings):
    """Record actual coordinates; nominal center phases are not a match proof."""
    gv = sim.fields.gv
    origin = [gv.get_origin().in_direction(d) for d in (mp.X, mp.Y, mp.Z)]
    rows = []
    for component in (mp.Ex, mp.Ey, mp.Ez):
        shift = [gv.iyee_shift(component).in_direction(d) for d in (mp.X, mp.Y, mp.Z)]
        rows.append(dict(component=mp.component_name(component), integer_yee_shift=shift,
                         physical_yee_shift=[gv.yee_shift(component).in_direction(d) for d in (mp.X, mp.Y, mp.Z)]))
    return dict(origin=origin, resolution=settings["resolution"], dimensions=3, rows=rows,
        native_grid_cells=[gv.num_direction(d) for d in (mp.X, mp.Y, mp.Z)],
        fin_center_offsets_in_grid_cells=[[(block["center"][j]-origin[j])*settings["resolution"] for j in range(3)]
                                         for block in spec["blocks"]],
        registration_verified=False,
        interpretation="Coordinates are evidence for a separate native material comparison; centered primitive and supercell grids are not declared equivalent.")


def initialize_material(spec, settings, layout_gap=1.0, *, max_points_per_row=1_000_000):
    """Serial, zero-step native tensor samples for independent registration checks.

    Return metadata plus arrays: all nine inverse-epsilon entries on seven
    native z planes per E row, each row's integer coordinates and ownership.
    This function performs no file writes and does not certify equivalence.
    """
    validate(spec, settings, [40.0], [layout_gap], layout_gap)
    if mp.count_processors() != 1:
        raise ValueError("Material inspection is a serial initialization-only API")
    if not isinstance(max_points_per_row, int) or max_points_per_row <= 0:
        raise ValueError("Specify a positive integer sampling cap")
    nx, ny = [round(value*settings["resolution"]) for value in spec["period"]]
    if nx*ny*7 > max_points_per_row:
        raise ValueError("Native material sampling exceeds the requested cap")
    sim = _make_simulation(spec, settings, layout_gap)
    arrays = {}
    try:
        sim.init_sim()
        gv, resolution = sim.fields.gv, settings["resolution"]
        metadata = native_grid_metadata(sim, spec, settings)
        origin = gv.round_vec(gv.get_origin())
        origin = np.array([origin.in_direction(d) for d in (mp.X, mp.Y, mp.Z)], int)
        for component in (mp.Ex, mp.Ey, mp.Ez):
            label = mp.component_name(component)
            shift = np.array([gv.iyee_shift(component).in_direction(d) for d in (mp.X, mp.Y, mp.Z)], int)
            start = origin + shift
            ix, iy = start[0]+2*np.arange(nx), start[1]+2*np.arange(ny)
            z_indices = {round(-start[2]/2)}
            for face in (-spec["height"]/2, spec["height"]/2):
                nearest = round((face-start[2]/(2*resolution))*resolution)
                z_indices.update((nearest-1, nearest, nearest+1))
            iz = start[2]+2*np.array(sorted(z_indices), int)
            values = np.empty((nx, ny, len(iz), 3), complex)
            owned = np.empty((nx, ny, len(iz)), bool)
            for i, x in enumerate(ix):
                for j, y in enumerate(iy):
                    for k, z in enumerate(iz):
                        point = mp.ivec(int(x), int(y), int(z))
                        owned[i, j, k] = gv.owns(point)
                        values[i, j, k] = [sim.structure.get_chi1inv(component, d, point) for d in (mp.X, mp.Y, mp.Z)]
            arrays[label+"_inverse_epsilon"] = values
            arrays[label+"_owned"] = owned
            for axis, value in zip(("ix", "iy", "iz"), (ix, iy, iz)):
                arrays[label+"_"+axis] = value
            first = mp.ivec(int(ix[0]), int(iy[0]), int(iz[0]))
            point = gv.loc(component, gv.index(component, first))
            np.testing.assert_allclose([point.in_direction(d) for d in (mp.X, mp.Y, mp.Z)],
                                       np.array([ix[0], iy[0], iz[0]])/(2*resolution), rtol=0, atol=1e-14)
        assert sim.fields.t == 0 and sim.meep_time() == 0
        metadata.update(time_steps=0, simulation_time=0., coordinate_formula="integer/(2*resolution)")
        return metadata, arrays
    finally:
        sim.reset_meep()


def _measure(spec, settings, windows, gaps, layout_gap, orders, parts, *, polarization=0, empty=False, capture=False):
    sim = _make_simulation(spec, settings, layout_gap, polarization, empty=empty)
    frequency = 1/settings["wavelength"]
    positions = plane_positions(spec["height"], gaps)
    monitors, fluxes = [], []
    size = mp.Vector3() if empty else mp.Vector3(*spec["period"])
    for pair in positions:
        for z in pair:
            monitors.append(sim.add_dft_fields(list(base.COMPONENTS), frequency, 0, 1,
                center=mp.Vector3(z=z), size=size, decimation_factor=1))
            fluxes.append(sim.add_flux(frequency, 0, 1, mp.FluxRegion(center=mp.Vector3(z=z), size=size, direction=mp.Z), decimation_factor=1))
    published, grid = [], None
    started = time.perf_counter()

    def collect(window):
        nonlocal grid
        if not empty and grid is None:
            grid = native_grid_metadata(sim, spec, settings)
        fields, arrays, plane_metadata = [], {}, []
        for plane_index, (monitor, z) in enumerate(zip(monitors, np.asarray(positions).ravel())):
            meta = sim.get_array_metadata(dft_cell=monitor)
            if len(meta.z) != 1 or not np.isclose(meta.z[0], z, atol=1e-12, rtol=0):
                raise ValueError("Actual monitor z differs from the requested phase plane")
            values = np.stack([sim.get_dft_array(monitor, c, 0) for c in base.COMPONENTS], axis=-1)
            if empty:
                fields.append(np.array([np.sum(meta.w*values[..., c])/np.sum(meta.w) for c in range(4)]))
            else:
                if not np.isclose(np.sum(meta.w), np.prod(spec["period"]), atol=1e-12, rtol=1e-12):
                    raise ValueError("Plane weights do not cover the periodic cell")
                fields.append(df.fourier_project(values, meta.x, meta.y, meta.w, orders))
            if capture:
                arrays[f"plane{plane_index}_fields"] = values
            for axis in ("x", "y", "z", "w"):
                arrays[f"plane{plane_index}_{axis}"] = np.asarray(getattr(meta, axis))
            plane_metadata.append(dict(gap=gaps[plane_index//2], side=("front", "back")[plane_index % 2],
                z=np.asarray(meta.z).tolist(), shape=list(values.shape), weight_sum=float(np.sum(meta.w))))
        fields = np.asarray(fields)
        net_flux = np.array([mp.get_fluxes(flux)[0] for flux in fluxes]).reshape(len(gaps), 2)
        if empty:
            fields = fields.reshape(len(gaps), 2, 4)
            fields = np.stack((fields, fields[:, :, [1, 0, 3, 2]]*[-1, 1, -1, 1]), axis=-1)
            net_flux *= np.prod(spec["period"])
        else:
            fields = fields.reshape(len(gaps), 2, len(orders), 4)
        row = dict(after_sources=window, fields=fields, net_flux=net_flux,
                   final_time=sim.meep_time(), time_steps=sim.fields.t, dt=sim.fields.dt,
                   plane_metadata=plane_metadata)
        payload = dict(kind="reference" if empty else "input", input=None if empty else polarization,
            device=spec, settings=settings, monitor_gaps=list(gaps), layout=layout(spec, settings, layout_gap),
            orders=[order._asdict() for order in orders], component_order=["Ex", "Ey", "Hx", "Hy"],
            driver_sha256=SOURCE_HASH, source_sha256=SOURCE_HASHES, native_grid=grid, **row)
        name = ("reference" if empty else f"input{polarization}")+f"_window{window:.17g}"
        published.append(publish_part(parts, name, payload, arrays))
        return row

    try:
        records = base.checkpoint_run(sim, windows, collect)
    finally:
        sim.reset_meep()
    return records, published, dict(seconds=time.perf_counter()-started, native_grid=grid)


def combine_checkpoints(spec, settings, windows, gaps, orders, references, columns):
    checkpoints = []
    for i, window in enumerate(windows):
        ref = references[i]
        if any(columns[j][i]["time_steps"] != ref["time_steps"] for j in range(2)):
            raise ValueError("Reference and both input columns must have identical time steps")
        planes = []
        for g, gap in enumerate(gaps):
            coeff = np.stack([columns[j][i]["fields"][g] for j in range(2)], axis=-1)
            r, t = df.face_scattering(coeff[0], coeff[1], ref["fields"][g], orders, spec["height"], gap)
            flux = np.stack([columns[j][i]["net_flux"][g] for j in range(2)], axis=-1)
            rf, tf = 1-flux[0]/ref["net_flux"][g, 0], flux[1]/ref["net_flux"][g, 1]
            pr, pt = np.sum(abs(r)**2, axis=(0, 1)), np.sum(abs(t)**2, axis=(0, 1))
            gram = sum(m.conj().T@m for m in r)+sum(m.conj().T@m for m in t)
            planes.append(dict(gap=gap, reflection=r, transmission=t, coefficients=coeff,
                reference_fields=ref["fields"][g], reference_flux=ref["net_flux"][g], device_net_flux=flux,
                reflected_power_per_input=pr, transmitted_power_per_input=pt,
                flux_reflected_power_per_input=rf, flux_transmitted_power_per_input=tf,
                max_flux_amplitude_difference=float(max(np.max(abs(pr-rf)), np.max(abs(pt-tf)))),
                lossless_matrix_defect=float(np.linalg.norm(gram-np.eye(2), 2))))
        checkpoints.append(dict(after_sources=window, planes=planes,
            time_records=[{key: columns[j][i][key] for key in ("final_time", "time_steps", "dt")} for j in range(2)]))
    return checkpoints


def run(spec, settings, windows, gaps, layout_gap, output, *, capture=False):
    validate(spec, settings, windows, gaps, layout_gap)
    parts = prepare_output(output)
    mp.verbosity(0)
    orders = df.propagating_orders(spec["period"], settings["wavelength"])
    started = time.perf_counter()
    references, artifacts, reference_execution = _measure(spec, settings, windows, gaps, layout_gap, orders, parts, empty=True, capture=capture)
    columns, execution = [], []
    for polarization in (0, 1):
        values, published, measured = _measure(spec, settings, windows, gaps, layout_gap, orders, parts,
                                               polarization=polarization, capture=capture)
        columns.append(values)
        artifacts.extend(published)
        execution.append(measured)
    checkpoints = combine_checkpoints(spec, settings, windows, gaps, orders, references, columns)
    rank = dict(rank=mp.my_rank(), cpu_affinity=sorted(os.sched_getaffinity(0)),
                peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                source_sha256=SOURCE_HASHES)
    comm = _comm()
    ranks = [rank] if comm is None else comm.allgather(rank)
    if any(item["source_sha256"] != SOURCE_HASHES for item in ranks):
        raise ValueError("MPI ranks loaded different sources")
    if SOURCE_HASHES != {str(path): digest(path) for path in SOURCE_PATHS}:
        raise RuntimeError("A numerical source changed during execution")
    record = dict(schema_version=1, device=spec, settings=settings, recording_windows=list(windows),
        monitor_gaps=list(gaps), layout=layout(spec, settings, layout_gap), orders=[order._asdict() for order in orders],
        checkpoints=checkpoints, reference_execution=reference_execution, execution=execution,
        partial_directory=parts.name, checkpoint_artifacts=artifacts, raw_plane_fields_captured=bool(capture),
        elapsed_seconds=time.perf_counter()-started, mpi_ranks=ranks,
        sum_rank_peak_rss_upper_bound_bytes=sum(item["peak_process_rss_bytes"] for item in ranks),
        provenance=dict(driver_sha256=SOURCE_HASH, source_sha256=SOURCE_HASHES, meep=mp.__version__, python=platform.python_version(),
            numpy=np.__version__, single_precision=mp.is_single_precision(),
            phase_reference="Existing continuum face_scattering separately at each plane pair; no numerical-dispersion correction.",
            checkpoints="Completed measurements only; not solver restart files.",
            registration="Explicit physical fin translations and actual native grid metadata; matching requires a separate material comparison."))

    def publish_final():
        serialized = json.dumps(_json_value(record), indent=2, allow_nan=False)
        with Path(output).open("x", encoding="utf-8") as stream:
            stream.write(serialized+"\n")
        return str(output)

    _master_call(publish_final)
    return _json_value(record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", choices=("primitive", "aligned", "forward", "reverse", "vacuum", "slab", "grating"), required=True)
    for key, default in DEFAULTS.items():
        parser.add_argument("--"+key.replace("_", "-"), type=int if key == "resolution" else float, default=default)
    parser.add_argument("--gaps", nargs="+", type=float, default=[0.6, 0.8, 1.0])
    parser.add_argument("--layout-gap", type=float, default=1.0)
    parser.add_argument("--windows", nargs="+", type=float, default=[40., 80.])
    parser.add_argument("--shift-x", type=float, default=0.)
    parser.add_argument("--shift-y", type=float, default=0.)
    parser.add_argument("--capture", action="store_true", help="Save raw monitor fields in the per-window NPZ files")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    record = run(device(args.geometry, args.shift_x, args.shift_y),
        {key: getattr(args, key) for key in DEFAULTS}, args.windows, args.gaps, args.layout_gap, args.output, capture=args.capture)
    if mp.am_master():
        print(json.dumps(dict(output=str(args.output), seconds=record["elapsed_seconds"],
                              completed_measurement_checkpoints=len(record["checkpoint_artifacts"]))))


if __name__ == "__main__":
    main()
