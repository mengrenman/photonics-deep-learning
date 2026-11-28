"""Compare inexpensive 1D references with preserved full 3D vacuum runs."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

pytest.importorskip("meep", reason="Run optional reference checks in photonics-meep")
ROOT = Path(__file__).resolve().parents[1]
TOPIC = ROOT / "notebooks/geometric_phase"
sys.path.insert(0, str(TOPIC))
import fdtd_reduced_reference as reduced


@pytest.mark.parametrize("tag", ["slab_r20", "fin_r40", "pair_a0_r40", "twisted_a0_r40"])
def test_absolute_vacuum_fields_and_flux_match_saved_3d_reference(tag):
    path = TOPIC / "results/fdtd" / f"{tag}.json"
    if not path.exists():
        pytest.skip(f"Preserved 3D control not present: {path.name}")
    record = json.loads(path.read_text())
    settings = reduced.DEFAULT_SETTINGS | record["settings"]
    reference = reduced.empty_reference(record["device"], settings)
    for polarization, column in enumerate(record["columns"]):
        expected = reduced.frozen.decode(column["reference_fields"])
        fields = reduced.reference_polarization(reference["fields"], polarization)
        np.testing.assert_allclose(fields, expected, rtol=0, atol=1e-9)
        np.testing.assert_allclose(reference["flux"], column["reference_flux"], rtol=0, atol=1e-9)
        assert reference["time"] == column["final_time"]
        assert reference["steps"] == column["time_steps"]
        assert reference["nominal_cell"][2] == column["nominal_cell"][2]


def test_invalid_incident_polarization_is_rejected():
    with pytest.raises(ValueError, match="x/y"):
        reduced.reference_polarization(np.zeros((2, 4), complex), 2)
