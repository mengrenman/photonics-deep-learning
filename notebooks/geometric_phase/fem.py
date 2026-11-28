"""Compile and run the independent C++ vector slab FEM used by notebook 03.

This is the normal-incidence Maxwell reduction for a laterally uniform nonmagnetic
stack whose permittivity has no transverse-longitudinal coupling. It is not a
three-dimensional patterned-device solver. All references are at the slab faces.
"""

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np


@dataclass(frozen=True)
class Layer:
    """Piecewise-constant transverse epsilon on a conforming one-dimensional mesh.

    ``grading`` changes the mesh to z/d = x + grading*(x*x-x); zero is uniform.
    It preserves the layer interfaces and is restricted to [-0.8, 0.8].
    """

    eps: np.ndarray
    thickness: float
    elements: int
    grading: float = 0.0


DIRECTORY = Path(__file__).resolve().parent / "cpp"
SOURCE = DIRECTORY / "vector_slab_fem.cpp"
FLAGS = ["-std=c++17", "-O3", "-Wall", "-Wextra", "-pedantic"]


def compiler_path(compiler=None):
    """Resolve an explicit compiler or CXX, followed by common C++ drivers."""
    requested = compiler or os.environ.get("CXX")
    candidates = [requested] if requested else ["g++", "clang++", "c++"]
    for candidate in candidates:
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
    raise RuntimeError("A C++17 compiler is required; install g++/clang++ or set CXX to its executable.")


def build_solver(compiler=None):
    """Build a content-addressed binary; existing builds are preserved, never deleted."""
    compiler = compiler_path(compiler)
    version_run = subprocess.run([compiler, "--version"], check=True, text=True, capture_output=True)
    version = version_run.stdout.splitlines()[0]
    source_hash = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    build_hash = hashlib.sha256(json.dumps([source_hash, compiler, version, FLAGS]).encode()).hexdigest()[:20]
    build_dir = DIRECTORY / "_build"
    build_dir.mkdir(exist_ok=True)
    binary = build_dir / f"vector_slab_fem-{build_hash}"
    manifest = dict(source_sha256=source_hash, compiler=compiler, compiler_version=version,
                    flags=FLAGS, binary=str(binary))
    if not binary.exists():
        # The notebook and test runner use one build process. Call this once before
        # dispatching a parallel campaign, then pass its binary to run_fem.
        started = time.perf_counter()
        command = [compiler, *FLAGS, str(SOURCE), "-o", str(binary)]
        result = subprocess.run(command, text=True, capture_output=True)
        if result.returncode:
            raise RuntimeError(f"C++ compilation failed:\n{result.stdout}\n{result.stderr}")
        manifest.update(compile_seconds=time.perf_counter() - started, compiler_stderr=result.stderr)
        binary.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    else:
        saved = binary.with_suffix(".json")
        if saved.exists():
            manifest = json.loads(saved.read_text(encoding="utf-8"))
    return binary, manifest


def _validate(layers, wavelength):
    if not np.isfinite(wavelength) or wavelength <= 0:
        raise ValueError("wavelength must be finite and positive")
    layers = list(layers)
    if not 1 <= len(layers) <= 10000:
        raise ValueError("Provide 1..10000 layers")
    validated = []
    total = 0
    for layer in layers:
        if not isinstance(layer, Layer):
            raise TypeError("Each layer must be fem.Layer(eps, thickness, elements, grading=0)")
        eps = np.asarray(layer.eps, dtype=np.complex128)
        if eps.shape != (2, 2) or not np.all(np.isfinite(eps)):
            raise ValueError("eps must be a finite complex 2x2 matrix")
        if np.linalg.norm(eps - eps.T) > 1e-12 * max(1.0, np.linalg.norm(eps)):
            raise ValueError("eps must be symmetric (transpose, not conjugate transpose)")
        if not np.isfinite(layer.thickness) or layer.thickness <= 0:
            raise ValueError("Layer thickness must be finite and positive")
        if isinstance(layer.elements, bool) or int(layer.elements) != layer.elements or layer.elements < 1:
            raise ValueError("Layer elements must be a positive integer")
        if not np.isfinite(layer.grading) or abs(layer.grading) > 0.8:
            raise ValueError("Layer grading must be finite and within [-0.8, 0.8]")
        total += int(layer.elements)
        if total > 200000:
            raise ValueError("Total element limit is 200000")
        validated.append(Layer(eps, float(layer.thickness), int(layer.elements), float(layer.grading)))
    return validated


def run_fem(layers, wavelength=1.0, *, binary=None, compiler=None, timeout=30):
    """Return complex laboratory-frame reflection/transmission matrices and diagnostics.

    Incident columns are unit E_x and E_y amplitudes in air. Returned ``r`` is at
    z=0 and ``t`` at z=sum(thickness); vacuum has r=0 and t=exp(i*k0*L)*I.
    ``relative_residual`` is ||A*X-B||_F/||B||_F of the assembled linear system;
    it is not a continuum discretization-error estimate.
    """
    layers = _validate(layers, wavelength)
    if binary is None:
        binary, manifest = build_solver(compiler)
    else:
        binary = Path(binary).resolve()
        manifest_path = binary.with_suffix(".json")
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"binary": str(binary)}
    tokens = [format(float(wavelength), ".17g"), str(len(layers))]
    for layer in layers:
        tokens += [format(layer.thickness, ".17g"), str(layer.elements), format(layer.grading, ".17g")]
        for value in layer.eps.flat:
            tokens.extend([format(value.real, ".17g"), format(value.imag, ".17g")])
    started = time.perf_counter()
    result = subprocess.run([str(binary)], input=" ".join(tokens) + "\n", text=True,
                            capture_output=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(f"C++ FEM failed: {result.stderr.strip()}")
    record = json.loads(result.stdout)
    for name in ("r", "t"):
        raw = np.asarray(record[name], dtype=np.float64)
        if raw.shape != (2, 2, 2) or not np.all(np.isfinite(raw)):
            raise RuntimeError(f"Invalid FEM {name} matrix")
        record[name] = raw[..., 0] + 1j * raw[..., 1]
    record["wall_seconds"] = time.perf_counter() - started
    record["build"] = manifest
    return record
