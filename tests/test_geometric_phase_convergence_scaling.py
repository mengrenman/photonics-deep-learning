"""The MPI timing comparison must reject changed physics and corrupted fields."""
from copy import deepcopy
import importlib.util
from pathlib import Path
import numpy as np
import pytest

SOURCE = Path(__file__).resolve().parents[1] / "notebooks/geometric_phase/campaigns/review_convergence_scaling.py"
spec = importlib.util.spec_from_file_location("_convergence_scaling", SOURCE)
scaling = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scaling)


def record():
    matrix = np.zeros((5, 2, 2, 2)).tolist()
    plane = dict(gap=.8, reflection=matrix, transmission=deepcopy(matrix),
                 coefficients=np.zeros((2, 5, 4, 2, 2)).tolist(),
                 reference_fields=np.zeros((2, 4, 2, 2)).tolist(),
                 device_net_flux=[[1., 1.], [1., 1.]], reference_flux=[1., 1.],
                 reflected_power_per_input=[0., 0.], transmitted_power_per_input=[1., 1.],
                 flux_reflected_power_per_input=[0., 0.], flux_transmitted_power_per_input=[1., 1.],
                 max_flux_amplitude_difference=0., lossless_matrix_defect=0.)
    return dict(device={"name": "forward", "blocks": [{"center": [0., 0., 0.]}]},
                settings=dict(resolution=80, wavelength=1., pml=2., padding=.6, courant=.5,
                              frequency_width=.5, pml_reflection=1e-30),
                recording_windows=[80.], monitor_gaps=[.8], layout={"source_z": -1.415, "layout_gap": 1.},
                orders=list(range(5)), raw_plane_fields_captured=True,
                provenance=dict(driver_sha256="source", source_sha256={"driver.py": "source"}, single_precision=False),
                execution=[dict(native_grid={"origin": [-1.1, -.275, -2.825]}) for _ in range(2)],
                reference_execution=dict(native_grid=None),
                checkpoint_artifacts=[dict(kind=kind, input=column, after_sources=80.)
                                      for kind, column in (("reference", None), ("input", 0), ("input", 1))],
                checkpoints=[dict(after_sources=80., time_records=[{"dt": .00625}]*2, planes=[plane])])


@pytest.mark.parametrize("key,value", [("settings", {"resolution": 120}),
                                      ("layout", {"source_z": -1.4}),
                                      ("device", {"name": "reverse"})])
def test_speedup_cannot_hide_changed_physics(key, value):
    a, b = record(), record()
    b[key] = value
    with pytest.raises(ValueError):
        scaling.compare_records(a, b)


def test_phase_difference_is_not_replaced_by_power_difference():
    a, b = record(), record()
    a["checkpoints"][0]["planes"][0]["transmission"][0][0][0] = [1., 0.]
    b["checkpoints"][0]["planes"][0]["transmission"][0][0][0] = [np.cos(.01), np.sin(.01)]
    assert scaling.compare_records(a, b)["maximum_complex_amplitude_difference"] > .009


def test_invalid_or_shorter_record_cannot_win_runtime_comparison():
    a, b = record(), record()
    b["checkpoints"][0]["time_records"] = [{"dt": .0125}]
    with pytest.raises(ValueError, match="times"):
        scaling.compare_records(a, b)
    b = record()
    b["checkpoints"][0]["planes"][0]["reflection"][0][0][0][0] = float("nan")
    with pytest.raises(ValueError, match="Invalid"):
        scaling.compare_records(a, b)


@pytest.mark.parametrize("key", ["device_net_flux", "reference_flux", "reflected_power_per_input",
                                "transmitted_power_per_input", "flux_reflected_power_per_input",
                                "flux_transmitted_power_per_input", "max_flux_amplitude_difference",
                                "lossless_matrix_defect"])
def test_nonfinite_native_flux_and_power_diagnostics_are_rejected(key):
    a, b = record(), record()
    array = np.asarray(b["checkpoints"][0]["planes"][0][key])
    array.flat[0] = np.nan
    b["checkpoints"][0]["planes"][0][key] = array.tolist()
    with pytest.raises(ValueError, match="finite"):
        scaling.compare_records(a, b)


def test_reference_flux_and_native_normalized_power_are_compared():
    a, b = record(), record()
    b["checkpoints"][0]["planes"][0]["reference_flux"][0] = 2.
    assert scaling.compare_records(a, b)["maximum_native_flux_difference"] == 1.
    b = record()
    b["checkpoints"][0]["planes"][0]["flux_transmitted_power_per_input"][1] = .9
    assert scaling.compare_records(a, b)["maximum_derived_power_difference"] == pytest.approx(.1)


def test_native_flux_shapes_cannot_broadcast_to_hide_missing_input_column():
    a, b = record(), record()
    b["checkpoints"][0]["planes"][0]["device_net_flux"] = [1., 1.]
    with pytest.raises(ValueError, match="shape"):
        scaling.compare_records(a, b)


def test_actual_grid_change_is_rejected_even_with_same_nominal_settings():
    a, b = record(), record()
    b["execution"][0]["native_grid"]["origin"][0] += .01
    with pytest.raises(ValueError, match="native material grids"):
        scaling.compare_records(a, b)


@pytest.mark.parametrize("key", ["coefficients", "reference_fields"])
def test_saved_coefficient_phase_difference_is_compared(key):
    a, b = record(), record()
    values = np.asarray(b["checkpoints"][0]["planes"][0][key])
    values.flat[1] = .01
    b["checkpoints"][0]["planes"][0][key] = values.tolist()
    assert scaling.compare_records(a, b)["maximum_fourier_coefficient_difference"] == .01


def declared_job(tmp_path):
    actual = record()
    job = dict(arguments=dict(actual["settings"], geometry="forward", shift_x=0., shift_y=0.,
                              windows=[80.], gaps=[.8], layout_gap=1., capture=True))
    plan = dict(expected_device=deepcopy(actual["device"]), driver="driver.py", source_sha256={"driver.py": "source"})
    actual["provenance"]["source_sha256"] = {str(tmp_path/"driver.py"): "source"}
    return actual, job, plan


def test_declared_job_binds_translation_and_rejects_equally_wrong_records(tmp_path):
    actual, job, plan = declared_job(tmp_path)
    job["arguments"]["shift_x"] = 1e-9
    actual["device"]["blocks"][0]["center"][0] = 1e-9
    scaling.verify_job_record(actual, job, plan, tmp_path)
    actual["device"]["blocks"][0]["center"][0] = 0.
    # Comparing two equally wrong records alone would miss this plan violation.
    assert scaling.compare_records(actual, deepcopy(actual))["maximum_complex_amplitude_difference"] == 0.
    with pytest.raises(ValueError, match="shifted benchmark geometry"):
        scaling.verify_job_record(actual, job, plan, tmp_path)


@pytest.mark.parametrize("change", ["settings", "pml_reflection", "source", "capture", "windows"])
def test_declared_job_binds_settings_sources_capture_and_time(tmp_path, change):
    actual, job, plan = declared_job(tmp_path)
    if change == "settings":
        actual["settings"]["resolution"] = 60
    elif change == "pml_reflection":
        actual["settings"]["pml_reflection"] = 1e-15
    elif change == "source":
        actual["provenance"]["source_sha256"][str(tmp_path/"driver.py")] = "other"
    elif change == "capture":
        actual["raw_plane_fields_captured"] = False
    else:
        actual["recording_windows"] = [40.]
    with pytest.raises(ValueError):
        scaling.verify_job_record(actual, job, plan, tmp_path)


@pytest.mark.parametrize("missing", ["checkpoint", "monitor", "input_partial"])
def test_declared_job_rejects_incomplete_measurement_coverage(tmp_path, missing):
    actual, job, plan = declared_job(tmp_path)
    if missing == "checkpoint":
        actual["checkpoints"] = []
    elif missing == "monitor":
        actual["checkpoints"][0]["planes"] = []
    else:
        actual["checkpoint_artifacts"] = actual["checkpoint_artifacts"][:-1]
    with pytest.raises(ValueError, match="cover"):
        scaling.verify_job_record(actual, job, plan, tmp_path)


def artifact_record(directory, dtype, *, omit_back_plane=False, omit_coordinate=None):
    directory.mkdir()
    arrays = dict(plane0_fields=np.ones((2, 2, 4), dtype=dtype), plane1_fields=np.ones((2, 2, 4), dtype=dtype),
                  plane0_x=np.array([-.1, .1]), plane1_x=np.array([-.1, .1]))
    for index in range(2):
        arrays.update({f"plane{index}_y": np.array([-.1, .1]),
                       f"plane{index}_z": np.array([-.8 if index == 0 else .8]),
                       f"plane{index}_w": np.ones((2, 2))})
    if omit_back_plane:
        arrays.pop("plane1_fields")
    if omit_coordinate:
        arrays.pop(omit_coordinate)
    path = directory/"input.npz"
    np.savez(path, **arrays)
    artifact = dict(path=path.name, sha256=scaling.digest(path),
                    arrays={key: dict(shape=list(value.shape), dtype=str(value.dtype)) for key, value in arrays.items()})
    return dict(partial_directory=directory.name, monitor_gaps=[.8],
                checkpoint_artifacts=[dict(path="input.json", artifact=artifact)])


def test_raw_array_precision_change_is_rejected(tmp_path):
    left = artifact_record(tmp_path/"left", np.complex128)
    right = artifact_record(tmp_path/"right", np.complex64)
    with pytest.raises(ValueError, match="Saved array"):
        scaling.compare_artifacts(tmp_path, left, right)


def test_equal_incomplete_raw_inventories_do_not_count_as_full_field_agreement(tmp_path):
    left = artifact_record(tmp_path/"left", np.complex128, omit_back_plane=True)
    right = artifact_record(tmp_path/"right", np.complex128, omit_back_plane=True)
    with pytest.raises(ValueError, match="raw field array is missing"):
        scaling.compare_artifacts(tmp_path, left, right)


@pytest.mark.parametrize("axis", ["x", "y", "z", "w"])
def test_equal_missing_coordinates_or_weights_are_rejected(tmp_path, axis):
    left = artifact_record(tmp_path/"left", np.complex128, omit_coordinate=f"plane1_{axis}")
    right = artifact_record(tmp_path/"right", np.complex128, omit_coordinate=f"plane1_{axis}")
    with pytest.raises(ValueError, match="coordinate or weight array is missing"):
        scaling.compare_artifacts(tmp_path, left, right)
