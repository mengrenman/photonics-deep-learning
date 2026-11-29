"""Exercise campaign CLI parsing without launching Meep or MPI."""
import argparse
import importlib.util
from pathlib import Path

import pytest


SOURCE = (Path(__file__).resolve().parents[1] / "notebooks/geometric_phase/campaigns"
          / "run_diffraction_mpi.py")
SPEC = importlib.util.spec_from_file_location("diffraction_campaign", SOURCE)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


@pytest.mark.parametrize("shift", [-1e-9, 1e-9, -0.5])
def test_job_arguments_round_trip_scientific_notation(shift):
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", required=True)
    parser.add_argument("--shift-x", type=float)
    parser.add_argument("--windows", nargs="+", type=float)
    parser.add_argument("--capture", action="store_true")
    job = dict(tag="diagnostic", ranks=16, device="aligned", shift_x=shift,
               windows=[40, 80], capture=True)
    parsed = parser.parse_args(MODULE.job_arguments(job))
    assert vars(parsed) == dict(device="aligned", shift_x=shift,
                                windows=[40., 80.], capture=True)


def test_job_arguments_omit_false_flags_and_dispatch_metadata():
    assert MODULE.job_arguments(dict(tag="case", ranks=8, capture=False,
                                      device="vacuum")) == ["--device=vacuum"]
