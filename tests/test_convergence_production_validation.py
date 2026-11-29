"""Production admission and raw-versus-corrected evidence separation."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest

PATH = Path(__file__).resolve().parents[1]/"notebooks/geometric_phase/campaigns/validate_convergence_production.py"
SPEC = importlib.util.spec_from_file_location("production_validation", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def plane(gap=.8):
    value = np.ones((1, 2, 2), complex)*(1+.2j)
    encode = lambda a: np.stack((a.real, a.imag), axis=-1).tolist()
    return dict(gap=gap, reflection=encode(value), transmission=encode(.5*value))


def test_production_window_pair_is_required_exactly():
    review = MODULE.original.Review()
    review.required_windows = [80., 160.]
    record = dict(recording_windows=[80., 160.], checkpoints=[dict(planes=[plane()]), dict(planes=[plane()])])
    review.time_planes("valid", record, .0002)
    assert all(row["passed"] for row in review.gates)
    record["recording_windows"] = [40., 80.]
    with pytest.raises(ValueError, match="selected windows"):
        review.time_planes("old settings", record, .0002)


def test_a_temporal_failure_cannot_be_hidden_by_valid_window_names():
    review = MODULE.original.Review()
    review.required_windows = [80., 160.]
    first, last = plane(), plane()
    last["reflection"][0][0][0][0] += .001
    review.time_planes("not settled", dict(recording_windows=[80., 160.],
        checkpoints=[dict(planes=[first]), dict(planes=[last])]), .0002)
    assert not MODULE.original.approval(review.checks, review.gates)


def test_phase_view_stays_raw_until_identity_verification_registers_record():
    raw = MODULE.original.matrices
    view = MODULE.AmplitudeView(raw)
    sample = plane()
    before = [a.copy() for a in raw(sample)]
    for actual, expected in zip(view(sample), before):
        np.testing.assert_array_equal(actual, expected)
    order = dict(mx=0, my=0, kx=0., ky=0., kz=2*np.pi, k0=2*np.pi)
    record = dict(settings=dict(resolution=40, courant=.5), orders=[order],
        checkpoints=[dict(time_records=[dict(dt=.0125), dict(dt=.0125)], planes=[sample])])
    review = MODULE.original.Review()
    view.register(record, review, "verified")
    assert np.max(abs(view(sample)[0]-before[0])) > 1e-5
    for actual, expected in zip(raw(sample), before):
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(view(sample)[1], before[1])


def test_phase_view_rejects_inconsistent_actual_time_step():
    view = MODULE.AmplitudeView(MODULE.original.matrices)
    record = dict(settings=dict(resolution=40, courant=.5), orders=[],
        checkpoints=[dict(time_records=[dict(dt=.0125), dict(dt=.01)], planes=[])])
    with pytest.raises(ValueError, match="equal actual time"):
        view.register(record, MODULE.original.Review(), "inconsistent")
