# Bounded 3D FEM solver performance control

One frozen p4 vacuum case; solver implementation and threading controls only; no geometry or physics change.

The case has 147,410 degrees of freedom. All new runs use CPU100–103, at most four active numerical threads, and a 16 GiB address-space limit. The physical source, mesh specification, PML, quadrature, static condensation, and observation points are unchanged. The production driver and installed packages were not edited.

| Configuration | Solve (s) | Driver total (s) | Peak RSS (GiB) | Largest complex-field difference |
|---|---:|---:|---:|---:|
| Earlier UMFPACK / one BLAS thread | 57.352 | 60.990 | 6.108 | Reference |
| Pardiso, outside task context | 142.417 | 146.453 | 4.650 | 6.177e-15 |
| Pardiso, four-thread task context | 70.026 | 74.710 | 4.681 | 5.306e-15 |
| UMFPACK, four OpenBLAS threads | 60.718 | 64.999 | 6.082 | 3.364e-15 |

Solve time includes factorization, backsolve, and static-condensation reconstruction. Driver total includes mesh generation, assembly, and sampled fields through the point where the original driver records its total; the separate outer wall time in summary.json also includes later vacuum-reference checks. Each raw receipt preserves both times.

No elapsed-time speedup was established against the historical baseline. Threaded Pardiso used less memory, but neither new threaded result justifies changing the production solver for speed. The earlier baseline had a different workstation workload; these are not repeated scaling measurements. No further backend sweep was run.

## Threading and installed libraries

NGSolve is built with UMFPACK and OpenBLAS; MKL/Pardiso/MUMPS are not enabled at compile time. The already installed Conda MKL library can nevertheless supply Pardiso through the shipped Python adapter. The isolated benchmark binds its existing ctypes entry points; it does not install MKL or modify NGSolve. The library and adapter hashes are in summary.json.

The first Pardiso receipt records a configured NGSolve count of four, but its inverse actually used one thread: GetNumThreads returns one outside a TaskManager block. The corrected snapshot places only the solve block inside TaskManager and records four immediately before inversion. The original diagnostic receipt is preserved unchanged. UMFPACK stops NGSolve workers during its factorization; its dense OpenBLAS kernels can instead use their own four-thread setting. BLAS is reset to one for the rest of the driver.

## Reproduction and interpretation

Use ../../_build/benchmark_fem3d_solver.py in the isolated photonics-fem3d environment, pinned to CPU100–103. The --task-manager switch is needed for the measured four-thread Pardiso configuration. Frozen source and driver copies are under ../../campaigns/fem3d/performance_snapshot*; existing outputs are protected. Raw JSON/NPZ files preserve field arrays and their comparison with the saved p4 result.

All complex-field and power comparisons pass the declared 1e-8 equivalence gate. This confirms solver equivalence for the same discrete problem. The p4 vacuum calculation itself does not meet the 1e-3 continuum field target, and these performance controls do not close that scientific gate. Larger orders and physical interfaces need their own validation; no p7 speedup or memory extrapolation is claimed.

Official implementation/documentation inspected:

- [howto_parallel.html](https://docu.ngsolve.org/latest/how_to/howto_parallel.html)
- [cmakeoptions.html](https://docu.ngsolve.org/latest/install/cmakeoptions.html)
- [umfpackinverse.cpp](https://raw.githubusercontent.com/NGSolve/ngsolve/v6.2.2608/linalg/umfpackinverse.cpp)
- [mkl_pardiso.py](https://raw.githubusercontent.com/NGSolve/ngsolve/v6.2.2608/python/solvers/mkl_pardiso.py)
