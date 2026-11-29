"""Import-only MPI/Meep environment check; initializes no simulation grid."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform

from mpi4py import MPI
import mpi4py
import meep as mp
import numpy as np
import h5py


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
comm = MPI.COMM_WORLD
row = dict(rank=comm.rank, world_size=comm.size,
           meep_rank=mp.my_rank(), meep_processors=mp.count_processors(),
           master=mp.am_master(), cpu_affinity=sorted(os.sched_getaffinity(0)),
           meep=mp.__version__, single_precision=mp.is_single_precision(),
           python=platform.python_version(), numpy=np.__version__,
           mpi4py=mpi4py.__version__, h5py=h5py.__version__, h5py_mpi=h5py.get_config().mpi)
rows = comm.allgather(row)
expected_cpus = [32, 36]
passed = (comm.size == 2 and all(item["rank"] == item["meep_rank"]
          and item["meep_processors"] == comm.size and not item["single_precision"]
          and item["cpu_affinity"] == [expected_cpus[item["rank"]]]
          and item["h5py_mpi"] for item in rows))
if comm.rank == 0:
    record = dict(passed=passed, ranks=rows, mpi_library=MPI.Get_library_version(),
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  scope="Import and rank/binding check only; no grids or time stepping.")
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(record), flush=True)
assert passed, "MPI ranks, precision, parallel HDF5, or CPU binding did not match the plan"
