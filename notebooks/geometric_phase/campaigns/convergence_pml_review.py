"""Read-only diagnosis of preserved narrow-pulse vacuum PML controls.

The two-wave fit uses the analytically prescribed Yee wave number. It is a
diagnostic, never an alternative to the mandatory single-wave transfer gate.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parents[1]


def main():
    paths = [BASE/"results/convergence_vacuum_boundary_v1"/(name+".json") for name in
             ("vacuum_r40_m2_narrow_pml1", "vacuum_r40_m2_narrow_pml2")]
    paths += [BASE/"results/convergence_vacuum_strength_v1"/(name+".json") for name in
              ("vacuum_r40_m2_narrow_pml2_e30", "vacuum_r40_m2_narrow_pml2_e45")]
    inputs, cases, checks = {}, [], []
    def read(path):
        inputs[str(path.relative_to(BASE))] = hashlib.sha256(path.read_bytes()).hexdigest()
        return json.loads(path.read_text())
    for path in paths:
        record = read(path)
        cp = record["checkpoints"][-1]
        raw = np.asarray(cp["coefficients"])
        raw = raw[..., 0]+1j*raw[..., 1]
        z = np.asarray(cp["actual_z"])
        fitted = []
        for item in cp["analysis"]["transfer_predictions"]:
            j, order = item["input"], item["order"]
            oi = next(i for i, o in enumerate(record["orders"]) if o == order)
            for side, name in enumerate(("front_planes", "back_planes")):
                saved = item["groups"][name]
                kappa = saved["predicted_discrete_kz"]
                sorting = np.argsort(z[:, side])
                positions = z[:, side][sorting]
                values = raw[:, side, oi, :, j][sorting]
                dz = positions-positions[0]
                matrix = np.column_stack((np.exp(1j*kappa*dz), np.exp(-1j*kappa*dz)))
                coeff = np.linalg.lstsq(matrix, values, rcond=None)[0]
                residual = float(np.linalg.norm(values-matrix@coeff)/np.linalg.norm(values))
                norm_ratio = float(np.linalg.norm(coeff[1])/np.linalg.norm(coeff[0]))
                saved_fit = saved["fixed_k_forward_backward_fit"]
                errors = [abs(residual-saved_fit["relative_residual"]),
                          abs(norm_ratio-saved_fit["backward_to_forward_norm"])]
                checks.append(dict(name=f"{path.stem}/input{j}/m{order['mx']}/{name}",
                    max_fit_readback_error=max(errors), passed=max(errors) < 2e-12))
                electric, magnetic = ((0, 3) if j == 0 else (1, 2))
                ratios = coeff[1, [electric, magnetic]]/coeff[0, [electric, magnetic]]
                fitted.append(dict(input=j, mx=order["mx"], group=name, prescribed_kappa=kappa,
                    backward_to_forward_norm=norm_ratio, relative_fit_residual=residual,
                    electric_backward_ratio=[float(ratios[0].real), float(ratios[0].imag)],
                    magnetic_backward_ratio=[float(ratios[1].real), float(ratios[1].imag)],
                    opposite_sign_ratio_residual=float(abs(ratios.sum()))))
        order = next(o for o in record["orders"] if o["mx"] == 2)
        qz = order["kz"]/order["k0"]
        reflection = record["settings"].get("pml_reflection", 1e-15)
        cases.append(dict(path=str(path.relative_to(BASE)), settings=record["settings"],
            final_window=cp["after_sources"], qz=qz, continuum_round_trip_amplitude_estimate=reflection**(qz/2),
            maximum_single_wave_transfer_error=max(g["max_discrete_relative_vector_error"]
                for row in cp["analysis"]["transfer_predictions"] for g in row["groups"].values()),
            prescribed_k_fits=fitted))
    result = dict(created_utc=datetime.now(timezone.utc).isoformat(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        input_sha256=inputs, checks=checks, cases=cases,
        all_readback_checks_passed=all(row["passed"] for row in checks),
        upstream_sources=[dict(url="https://github.com/NanoComp/meep/blob/master/src/structure.cpp",
            inspected_function="structure_chunk::use_pml", inspected_date="2026-11-30",
            formula="prefac = -log(R_asymptotic)/(4*thickness*integral(profile)); sigma is proportional to prefac*profile",
            provenance_limit="Upstream implementation inspected independently; no claim of a rebuilt binary/source identity."),
            dict(url="https://meep.readthedocs.io/en/master/Python_User_Interface/#pml",
                 finding="The specified asymptotic reflection is distinct from discrete finite-PML reflection; excessive strength can increase discretization reflection.")],
        inference="For continuum stretching, one-way amplitude attenuation is exp(-qz*integral(sigma)); the end-wall round trip therefore estimates R_asymptotic**(qz/2). Holding R fixed holds integrated attenuation fixed when thickness changes. This approximation explains the default-strength floor and motivates separate strength controls.",
        limitations=["The analytical attenuation estimate is not a numerical reflection bound.",
            "Both sides' E/H opposite-sign fitted ratios support a counterpropagating wave; fits cannot replace transfer acceptance.",
            "No propagation wave number is fitted and no device data enter this diagnostic.",
            "A successful strength pilot is not full calibration or production admission."])
    destination = BASE/"results/convergence_vacuum_strength_v1/review.json"
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(path=str(destination), checks=len(checks), passed=result["all_readback_checks_passed"])))
    if not result["all_readback_checks_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
