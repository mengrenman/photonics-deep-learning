"""Version 2 vacuum-order calibration with explicit PML reflection setting.

Both signs of one transverse order are excited in fully 3D vacuum. The source,
cell, and PML stay fixed while all six planes measure outgoing E/H and flux.
Yee wave numbers are derived from the discrete dispersion relation, never fit
to device data. Transfer checks do not certify modal normalization or interiors.
The asymptotic PML reflection setting is a design input, not a measured bound
on reflection from a finite discrete PML.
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

import numpy as np


ROOT = next(parent for parent in Path(__file__).resolve().parents
            if (parent/"campaigns/snapshots/diffraction_v3/fdtd_diffraction.py").is_file())
SOURCE_HASH = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
THRESHOLDS = dict(relative_component_amplitude=1e-6, absolute_channel_amplitude=1e-14,
                  undesired_coefficient_norm_ratio=1e-8, relative_complex_transfer=2e-4,
                  relative_complex_window_change=2e-4)


def vacuum_kz(k0, kx, ky, dx, dt):
    """Positive propagating Yee branch for vacuum c=1 on a cubic grid."""
    if not np.isfinite([k0, kx, ky, dx, dt]).all() or min(k0, dx, dt) <= 0:
        raise ValueError("Finite wave numbers and positive k0, dx, dt are required")
    if k0*dt >= np.pi or abs(kx)*dx >= np.pi or abs(ky)*dx >= np.pi:
        raise ValueError("Use unaliased fundamental temporal and transverse branches")
    temporal = np.sin(k0*dt/2)/dt
    radicand = temporal**2-(np.sin(kx*dx/2)/dx)**2-(np.sin(ky*dx/2)/dx)**2
    if radicand <= 0:
        raise ValueError("The specified order does not propagate on this Yee grid")
    argument = dx*np.sqrt(radicand)
    if not 0 < argument < 1:
        raise ValueError("The specified order is outside the positive propagating Yee branch")
    return float(2*np.arcsin(argument)/dx)


def transfer_analysis(values, z, derived_kz, continuum_kz):
    """Measure errors of prescribed transfers, using a nonzero anchor vector.

    values has axes (plane, Ex/Ey/Hx/Hy). The backward-wave fit holds k fixed;
    its residual can include interpolation and transient effects, not just PML.
    """
    values, z = np.asarray(values, complex), np.asarray(z, float)
    if values.shape != (len(z), 4) or len(z) < 3 or not np.isfinite(values).all() or not np.isfinite(z).all():
        raise ValueError("Use at least three finite four-component planes")
    sort = np.argsort(z)
    z, values = z[sort], values[sort]
    if np.any(np.diff(z) <= 0):
        raise ValueError("Distinct plane coordinates are required")
    anchor = values[0]
    norm = float(np.linalg.norm(anchor))
    if norm <= THRESHOLDS["absolute_channel_amplitude"]:
        raise ValueError("Desired order is too weak to calibrate transfer")
    mask = abs(anchor) >= THRESHOLDS["relative_component_amplitude"]*abs(anchor).max()
    dz = z-z[0]
    discrete_prediction = np.exp(1j*derived_kz*dz)[:, None]*anchor
    continuum_prediction = np.exp(1j*continuum_kz*dz)[:, None]*anchor
    ratios = values[:, mask]/anchor[mask]
    discrete_phase = abs(np.angle(ratios*np.exp(-1j*derived_kz*dz)[:, None]))
    continuum_phase = abs(np.angle(ratios*np.exp(-1j*continuum_kz*dz)[:, None]))
    modes = np.column_stack((np.exp(1j*derived_kz*dz), np.exp(-1j*derived_kz*dz)))
    coefficients, _, rank, singular_values = np.linalg.lstsq(modes, values, rcond=None)
    if rank != 2:
        raise ValueError("The selected planes cannot distinguish forward/backward transfer")
    fit_residual = float(np.linalg.norm(values-modes@coefficients)/np.linalg.norm(values))
    discrete_error = float(np.max(np.linalg.norm(values-discrete_prediction, axis=1)/norm))
    continuum_error = float(np.max(np.linalg.norm(values-continuum_prediction, axis=1)/norm))
    return dict(actual_z=z.tolist(), anchor_z=float(z[0]), anchor_norm=norm,
        component_mask=mask.tolist(), predicted_discrete_kz=float(derived_kz), continuum_kz=float(continuum_kz),
        max_discrete_relative_vector_error=discrete_error, max_continuum_relative_vector_error=continuum_error,
        discrete_transfer_target_passed=discrete_error <= THRESHOLDS["relative_complex_transfer"],
        continuum_transfer_target_passed=continuum_error <= THRESHOLDS["relative_complex_transfer"],
        max_discrete_phase_error_rad=float(discrete_phase.max()), max_continuum_phase_error_rad=float(continuum_phase.max()),
        max_relative_component_amplitude_change=float(np.max(abs(abs(ratios)-1))),
        fixed_k_forward_backward_fit=dict(coefficients=coefficients,
            backward_to_forward_norm=float(np.linalg.norm(coefficients[1])/max(np.linalg.norm(coefficients[0]), 1e-300)),
            relative_residual=fit_residual, matrix_condition=float(singular_values[0]/singular_values[-1]),
            interpretation="k is prescribed, not fitted. Backward amplitude/residual may include PML reflection, finite-window contamination, and collocation effects."))


def analyze_checkpoint(coefficients, flux, actual_z, orders, order_m, resolution, dt):
    """Analyze (gap,side,order,component,input) coefficients without E/H impedance assumptions."""
    coefficients, flux = np.asarray(coefficients, complex), np.asarray(flux, float)
    z = np.asarray(actual_z, float)
    desired = [i for i, order in enumerate(orders) if abs(order.mx) == order_m and order.my == 0]
    if len(desired) != 2 or coefficients.shape != (len(z), 2, len(orders), 4, 2):
        raise ValueError("The two desired propagating orders and expected coefficient axes are required")
    other = [i for i in range(len(orders)) if i not in desired]
    projections, leakage, flux_checks = [], [], []
    for polarization in (0, 1):
        column = coefficients[..., polarization]
        desired_norm = np.sqrt(np.sum(abs(np.take(column, desired, axis=2))**2, axis=(2, 3)))
        other_norm = np.sqrt(np.sum(abs(np.take(column, other, axis=2))**2, axis=(2, 3)))
        if np.any(desired_norm <= THRESHOLDS["absolute_channel_amplitude"]):
            raise ValueError("Desired cosine-source channels are unresolved")
        ratio = other_norm/desired_norm
        leakage.append(dict(input=polarization, max_undesired_coefficient_norm_ratio=float(ratio.max()),
            passed=bool(ratio.max() <= THRESHOLDS["undesired_coefficient_norm_ratio"]),
            interpretation="Norm ratio of saved E/H coefficients in other propagating orders; not a Poynting-power fraction and not an evanescent-order test."))
        plane_flux = flux[:, :, polarization].ravel()
        anchor_flux = plane_flux[np.argmin(z.ravel())]
        flux_checks.append(dict(input=polarization, native_flux=plane_flux.tolist(),
            relative_spread=float(np.max(abs(plane_flux-anchor_flux))/max(abs(anchor_flux), 1e-300))))
        for i in desired:
            order = orders[i]
            predicted = vacuum_kz(order.k0, order.kx, order.ky, 1/resolution, dt)
            values = coefficients[:, :, i, :, polarization]
            groups = {"all_planes": (values.reshape(-1, 4), z.ravel()),
                      "front_planes": (values[:, 0], z[:, 0]), "back_planes": (values[:, 1], z[:, 1])}
            projections.append(dict(input=polarization, order=order._asdict(),
                groups={name: transfer_analysis(fields, positions, predicted, order.kz)
                        for name, (fields, positions) in groups.items()}))
    return dict(transfer_predictions=projections, undesired_orders=leakage, native_flux=flux_checks,
                wave_number_definition="Derived from the analytic cubic-Yee dispersion relation using the actual saved dt; no field-phase fit determines kappa.")


def load_driver(path):
    spec = importlib.util.spec_from_file_location("_vacuum_order_convergence_driver", path)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    return driver


def validate_pml_reflection(value):
    """Return a finite target strictly between zero and one."""
    if isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or not 0 < value < 1:
        raise ValueError("pml_reflection must be finite and strictly between zero and one")
    return float(value)


def boundary_layers(mp, settings):
    """Expose the PML input explicitly rather than relying on a package default."""
    reflection = validate_pml_reflection(settings["pml_reflection"])
    return [mp.PML(settings["pml"], direction=mp.Z, R_asymptotic=reflection)]


def run(order_m, height, settings, gaps, layout_gap, windows, output, driver_path):
    import meep as mp
    driver = load_driver(driver_path)
    validate_pml_reflection(settings["pml_reflection"])
    original_settings = {key: value for key, value in settings.items() if key != "pml_reflection"}
    if order_m not in (1, 2) or not np.isfinite(height) or height <= 0:
        raise ValueError("Use source order 1 or 2 and a positive finite reference height")
    spec = dict(name=f"vacuum_cosine_order_{order_m}", period=[2.2, .55], height=height, blocks=[])
    driver.validate(spec, original_settings, windows, gaps, layout_gap)
    if len(gaps) < 3:
        raise ValueError("At least three gaps are required for independent same-side transfer checks")
    orders = driver.df.propagating_orders(spec["period"], settings["wavelength"])
    if sum(abs(order.mx) == order_m and order.my == 0 for order in orders) != 2:
        raise ValueError("Both requested cosine orders must propagate")
    fixed = driver.layout(spec, settings, layout_gap)
    positions = np.asarray(driver.plane_positions(height, gaps))
    if not fixed["source_z"] < positions.min():
        raise ValueError("All calibration planes must lie above the fixed source")
    source_hashes = dict(driver.SOURCE_HASHES, **{str(Path(__file__).resolve()): SOURCE_HASH})
    parts = driver.prepare_output(output)
    mp.verbosity(0)
    artifacts, columns, execution = [], [], []
    started = time.perf_counter()
    frequency, transverse_k = 1/settings["wavelength"], 2*np.pi*order_m/spec["period"][0]
    components = (*driver.base.COMPONENTS, mp.Ez, mp.Hz)
    component_names = ["Ex", "Ey", "Hx", "Hy", "Ez", "Hz"]
    for polarization in (0, 1):
        sim = mp.Simulation(cell_size=mp.Vector3(*fixed["nominal_cell"]), dimensions=3,
            resolution=settings["resolution"], Courant=settings["courant"], k_point=mp.Vector3(), geometry=[],
            boundary_layers=boundary_layers(mp, settings),
            sources=[mp.Source(mp.GaussianSource(frequency, fwidth=frequency*settings["frequency_width"]),
                component=(mp.Ex, mp.Ey)[polarization], center=mp.Vector3(z=fixed["source_z"]),
                size=mp.Vector3(*spec["period"]), amp_func=lambda point: np.cos(transverse_k*point.x))])
        monitors, fluxes = [], []
        for z in positions.ravel():
            monitors.append(sim.add_dft_fields(list(components), frequency, 0, 1,
                center=mp.Vector3(z=z), size=mp.Vector3(*spec["period"]), decimation_factor=1))
            fluxes.append(sim.add_flux(frequency, 0, 1, mp.FluxRegion(center=mp.Vector3(z=z),
                size=mp.Vector3(*spec["period"]), direction=mp.Z), decimation_factor=1))
        column_started = time.perf_counter()

        def collect(window):
            coefficients, metadata, arrays, measured_z = [], [], {}, []
            for i, (monitor, z) in enumerate(zip(monitors, positions.ravel())):
                meta = sim.get_array_metadata(dft_cell=monitor)
                if len(meta.z) != 1 or not np.isclose(meta.z[0], z, atol=1e-12, rtol=0):
                    raise ValueError("Actual plane coordinate differs from the requested plane")
                if not np.isclose(np.sum(meta.w), np.prod(spec["period"]), atol=1e-12, rtol=1e-12):
                    raise ValueError("Quadrature does not cover the periodic area")
                fields = np.stack([sim.get_dft_array(monitor, c, 0) for c in components], axis=-1)
                coefficients.append(driver.df.fourier_project(fields, meta.x, meta.y, meta.w, orders))
                arrays[f"plane{i}_fields"] = fields
                for axis in ("x", "y", "z", "w"):
                    arrays[f"plane{i}_{axis}"] = np.asarray(getattr(meta, axis))
                measured_z.append(float(meta.z[0]))
                metadata.append(dict(gap=gaps[i//2], side=("front", "back")[i%2], z=np.asarray(meta.z).tolist(),
                                     field_shape=list(fields.shape), weight_sum=float(np.sum(meta.w))))
            full_coefficients = np.asarray(coefficients).reshape(len(gaps), 2, len(orders), 6)
            row = dict(after_sources=window, coefficients=full_coefficients[..., :4], full_coefficients=full_coefficients,
                net_flux=np.asarray([mp.get_fluxes(f)[0] for f in fluxes]).reshape(len(gaps), 2),
                actual_z=np.asarray(measured_z).reshape(len(gaps), 2), plane_metadata=metadata,
                final_time=sim.meep_time(), time_steps=sim.fields.t, dt=sim.fields.dt)
            payload = dict(kind="vacuum_cosine_input", input=polarization, device=spec, settings=settings,
                source_order=order_m, source_profile="cos(2*pi*m*x/Lx)", layout=fixed, monitor_gaps=list(gaps),
                orders=[order._asdict() for order in orders], driver_sha256=SOURCE_HASH, source_sha256=source_hashes,
                native_grid=driver.native_grid_metadata(sim, spec, settings), component_order=component_names,
                primary_component_order=component_names[:4], **row)
            artifacts.append(driver.publish_part(parts, f"input{polarization}_window{window:.17g}", payload, arrays))
            return row

        try:
            records = driver.base.checkpoint_run(sim, windows, collect)
        finally:
            sim.reset_meep()
        columns.append(records)
        execution.append(dict(input=polarization, seconds=time.perf_counter()-column_started))
    checkpoints = []
    for i, window in enumerate(windows):
        if columns[0][i]["time_steps"] != columns[1][i]["time_steps"]:
            raise ValueError("The two source inputs used different recording lengths")
        if not np.array_equal(columns[0][i]["actual_z"], columns[1][i]["actual_z"]):
            raise ValueError("The two source inputs used different planes")
        coeff = np.stack([columns[j][i]["coefficients"] for j in (0, 1)], axis=-1)
        full_coeff = np.stack([columns[j][i]["full_coefficients"] for j in (0, 1)], axis=-1)
        flux = np.stack([columns[j][i]["net_flux"] for j in (0, 1)], axis=-1)
        dt, actual_z = columns[0][i]["dt"], columns[0][i]["actual_z"]
        checkpoints.append(dict(after_sources=window, coefficients=coeff, full_coefficients=full_coeff,
            device_net_flux=flux, actual_z=actual_z,
            analysis=analyze_checkpoint(coeff, flux, actual_z, orders, order_m, settings["resolution"], dt),
            time_records=[{key: columns[j][i][key] for key in ("final_time", "time_steps", "dt")} for j in (0, 1)]))
    temporal = []
    for earlier, later in zip(checkpoints, checkpoints[1:]):
        denom = np.linalg.norm(later["coefficients"].reshape(-1))
        channels = []
        for j in (0, 1):
            for i, order in enumerate(orders):
                if abs(order.mx) != order_m or order.my != 0:
                    continue
                a, b = earlier["coefficients"][:, :, i, :, j], later["coefficients"][:, :, i, :, j]
                scale = np.linalg.norm(b, axis=-1)
                if np.any(scale <= THRESHOLDS["absolute_channel_amplitude"]):
                    raise ValueError("Desired channel is too weak for a finite-window comparison")
                change = float(np.max(np.linalg.norm(a-b, axis=-1)/scale))
                channels.append(dict(input=j, mx=order.mx, my=order.my, maximum_relative_change=change))
        max_change = max(channel["maximum_relative_change"] for channel in channels)
        temporal.append(dict(earlier_window=earlier["after_sources"], later_window=later["after_sources"],
            relative_coefficient_change=float(np.linalg.norm((later["coefficients"]-earlier["coefficients"]).reshape(-1))/max(denom, 1e-300)),
            desired_channels=channels, max_relative_channel_change=max_change,
            target_passed=max_change <= THRESHOLDS["relative_complex_window_change"],
            max_native_flux_change=float(np.max(abs(later["device_net_flux"]-earlier["device_net_flux"])))))
    rank = dict(rank=mp.my_rank(), cpu_affinity=sorted(os.sched_getaffinity(0)), source_sha256=source_hashes,
                peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    comm = driver._comm()
    ranks = [rank] if comm is None else comm.allgather(rank)
    if any(item["source_sha256"] != source_hashes for item in ranks):
        raise ValueError("MPI ranks loaded different calibration sources")
    if source_hashes != {path: driver.digest(path) for path in source_hashes}:
        raise RuntimeError("A calibration source changed during execution")
    record = dict(schema_version=1, device=spec, settings=settings, monitor_gaps=list(gaps), layout=fixed,
        recording_windows=list(windows), source_order=order_m, source_profile="cos(2*pi*m*x/Lx)",
        orders=[order._asdict() for order in orders], thresholds=THRESHOLDS,
        component_order=component_names, primary_component_order=component_names[:4],
        checkpoints=checkpoints, temporal_changes=temporal, execution=execution,
        elapsed_seconds=time.perf_counter()-started, partial_directory=parts.name, checkpoint_artifacts=artifacts,
        mpi_ranks=ranks, sum_rank_peak_rss_upper_bound_bytes=sum(r["peak_process_rss_bytes"] for r in ranks),
        provenance=dict(driver_sha256=SOURCE_HASH, convergence_driver_sha256=driver.SOURCE_HASH, source_sha256=source_hashes,
            meep=mp.__version__, python=platform.python_version(), numpy=np.__version__, single_precision=mp.is_single_precision(),
            wave_number="Predicted from analytic Yee dispersion with actual dt; no fitted kappa.",
            normalization="Plane-transfer ratios to a measured nonzero channel anchor; absolute cosine-source strength cancels.",
            limits=["This calibrates vacuum exterior transfer, not dielectric interiors or power-normalized modal amplitudes.",
                    "Raw E/H and independent native flux are retained; continuum impedance is not imposed.",
                    "Backward fits include possible interpolation/transient effects and are not pure PML-reflection estimates.",
                    "R_asymptotic is the specified PML design parameter, not a guarantee of discrete grazing-incidence reflection.",
                    "Undesired-order checks cover propagating orders only."]))

    def publish():
        serialized = json.dumps(driver._json_value(record), indent=2, allow_nan=False)
        with Path(output).open("x", encoding="utf-8") as stream:
            stream.write(serialized+"\n")
        return str(output)

    driver._master_call(publish)
    return driver._json_value(record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--convergence-driver", type=Path, default=ROOT/"campaigns/snapshots/convergence_v1/fdtd_convergence.py")
    parser.add_argument("--order", type=int, choices=(1, 2), required=True)
    parser.add_argument("--height", type=float, default=.43)
    parser.add_argument("--output", type=Path, required=True)
    defaults = dict(resolution=40, wavelength=1., pml=1., padding=.6, courant=.5, frequency_width=.2,
                    pml_reflection=1e-15)
    for key, default in defaults.items():
        parser.add_argument("--"+key.replace("_", "-"), type=int if key == "resolution" else float, default=default)
    parser.add_argument("--gaps", nargs="+", type=float, default=[.6, .8, 1.])
    parser.add_argument("--layout-gap", type=float, default=1.)
    parser.add_argument("--windows", nargs="+", type=float, default=[40., 80., 160.])
    args = parser.parse_args()
    result = run(args.order, args.height, {key: getattr(args, key) for key in defaults}, args.gaps,
                 args.layout_gap, args.windows, args.output, args.convergence_driver)
    import meep as mp
    if mp.am_master():
        print(json.dumps(dict(output=str(args.output), seconds=result["elapsed_seconds"])))


if __name__ == "__main__":
    main()
