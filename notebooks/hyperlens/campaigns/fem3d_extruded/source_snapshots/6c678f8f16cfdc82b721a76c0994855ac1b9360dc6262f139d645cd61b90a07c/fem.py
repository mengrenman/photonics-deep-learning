"""Independent body-fitted C++ Q1/Q2 FEM for the two-dimensional H_z problem.

The source coefficients multiply H_|m|^(1)(k0*r) exp(i*m*phi) in the core,
exactly as in hyperlens.py. Results instead report Fourier coefficients of
the *field trace at outer_radius*, not coefficients of an unnormalized Hankel
function. Both vacuum boundaries use Fourier-Galerkin DtN operators. Their
finite angular cutoff is a numerical parameter requiring its own refinement.

The C++ program assembles and solves the two-dimensional weak problem using
Eigen SparseLU. Python handles the exact vacuum symbols, provenance, and field
evaluation. No radial shell solver is used in assembly or solution.
"""

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
from scipy.special import hankel1

ROOT = Path(__file__).resolve().parent
CPP_ENV = Path("/home/mengren/anaconda3/envs/photonics-cpp")


@dataclass(frozen=True)
class Region:
    """Constant cylindrical permittivities in one material region.

    Omit eps_phi for an isotropic material. Corrugation moves its boundaries;
    for anisotropic regions the tensor axes remain cylindrical, not normal to
    those deformed boundaries. elements counts radial elements, not nodes.
    """

    eps_r: complex
    eps_phi: complex | None = None
    elements: int = 8
    grading: float = 0.0

    def __post_init__(self):
        er = complex(self.eps_r)
        ep = er if self.eps_phi is None else complex(self.eps_phi)
        if not all(np.isfinite(x) and x != 0 and x.imag >= 0 for x in (er, ep)):
            raise ValueError("Permittivities must be finite, nonzero, and passive")
        if int(self.elements) != self.elements or self.elements < 1:
            raise ValueError("elements must be a positive integer")
        if not np.isfinite(self.grading) or abs(self.grading) > .8:
            raise ValueError("grading must be finite and in [-0.8, 0.8]")
        object.__setattr__(self, "eps_r", er)
        object.__setattr__(self, "eps_phi", ep)


def build_solver(compiler=None, eigen_include=None):
    """Build a content-addressed C++ executable; preserve earlier builds."""
    source = ROOT / "cpp" / "annular_fem.cpp"
    compiler = compiler or os.environ.get("CXX")
    if compiler is None:
        preferred = CPP_ENV / "bin" / "x86_64-conda-linux-gnu-g++"
        compiler = str(preferred) if preferred.exists() else shutil.which("g++")
    if not compiler:
        raise FileNotFoundError("A C++17 compiler is required")
    include = Path(eigen_include or os.environ.get("EIGEN_INCLUDE_DIR", CPP_ENV / "include" / "eigen3"))
    if not (include / "Eigen" / "SparseLU").is_file():
        raise FileNotFoundError("Eigen 3 headers are required; set EIGEN_INCLUDE_DIR")
    compiler_version = subprocess.check_output([compiler, "--version"], text=True).splitlines()[0]
    flags = ["-std=c++17", "-O2", "-DNDEBUG", "-DEIGEN_DONT_PARALLELIZE", "-I", str(include)]
    if CPP_ENV in Path(compiler).parents:
        flags += [f"-Wl,-rpath,{CPP_ENV / 'lib'}"]
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    eigen_macros = include / "Eigen" / "src" / "Core" / "util" / "Macros.h"
    record = {"source_sha256": source_hash, "compiler": str(compiler),
              "compiler_version": compiler_version, "flags": flags,
              "eigen_macros_sha256": hashlib.sha256(eigen_macros.read_bytes()).hexdigest()}
    key = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()[:20]
    directory = ROOT / "_build" / "cpp_fem" / key
    binary = directory / "annular_fem"
    if not binary.is_file():
        directory.mkdir(parents=True, exist_ok=True)
        ignore = directory.parent / ".gitignore"
        if not ignore.exists():
            ignore.write_text("*\n!.gitignore\n")
        subprocess.run([compiler, *flags, str(source), "-o", str(binary)], check=True,
                       capture_output=True, text=True)
        record["binary_sha256"] = hashlib.sha256(binary.read_bytes()).hexdigest()
        (directory / "build.json").write_text(json.dumps(record, indent=2) + "\n")
    return binary, json.loads((directory / "build.json").read_text())


def _hankel_symbols(k0, radius, maximum):
    """Scaled outgoing recurrence and Wronskian imaginary logarithmic derivative."""
    z = k0 * radius
    logs = np.empty(maximum + 1, complex)
    symbols = np.empty_like(logs)
    previous, current = complex(hankel1(0, z)), complex(hankel1(1, z))
    log_scale = 0.0
    for m in range(maximum + 1):
        if m == 0:
            h, hn = previous, current
        else:
            hn = (2 * m / z) * current - previous
            h = current
        log_abs = np.log(abs(h)) + log_scale
        logs[m] = log_abs + 1j * np.angle(h)
        imaginary = np.exp(-2 * log_abs) * 2 / (np.pi * radius)
        symbols[m] = (m / radius - k0 * hn / h).real + 1j * imaginary
        if m:
            previous, current = h, hn
        scale = max(abs(previous), abs(current))
        if scale > 1e80:
            previous /= scale
            current /= scale
            log_scale += np.log(scale)
    return logs, symbols


def _regular_symbols(k0, radius, maximum):
    """Miller continued fractions avoid underflow of high-order regular J_m."""
    z = k0 * radius
    extra = maximum + max(80, int(abs(z)) + 40)
    ratio = 0.0
    result = np.empty(maximum + 1)
    for m in range(extra, -1, -1):
        denominator = 2 * (m + 1) / z - ratio
        if denominator == 0:
            raise ValueError("Inner regular DtN encountered a Bessel pole; move inner_radius")
        ratio = 1 / denominator
        if m <= maximum:
            result[m] = m / radius - k0 * ratio
    if not np.all(np.isfinite(result)) or np.max(abs(result) * radius) > 1e10:
        raise ValueError("Inner regular DtN is too close to a Bessel pole; move inner_radius")
    return result


def _shape(order, x):
    x = np.asarray(x)
    if order == 1:
        return np.array([(1-x)/2, (1+x)/2]), np.broadcast_to(np.array([-.5, .5])[:, None], (2, x.size))
    return np.array([x*(x-1)/2, 1-x*x, x*(x+1)/2]), np.array([x-.5, -2*x, x+.5])


def _decode(value):
    if np.iscomplexobj(value):
        return np.asarray(value, dtype=np.complex128)
    a = np.asarray(value, dtype=float)
    return a[..., 0] + 1j * a[..., 1]


class FEMResult:
    """Nodal solution, exact exterior reconstruction, and separately named powers."""

    def __init__(self, data, config, build):
        self.data, self.config, self.build = data, config, build
        self.orders = np.arange(-config["dtn_cutoff"], config["dtn_cutoff"] + 1)
        self.inner_coefficients = _decode(data["inner_coefficients"])
        self.outer_coefficients = _decode(data["outer_coefficients"])
        self.nodal_fields = _decode(data["nodal_fields"])
        self.input_power = np.asarray(data["input_power"])
        self.output_power = np.asarray(data["output_power"])
        self.absorption_by_region = np.asarray(data["absorption_by_region"])
        self.absorbed_power = self.absorption_by_region.sum(axis=0)
        self.relative_residual = np.asarray(data["relative_residual"])
        self.relative_power_residual = abs(self.input_power-self.output_power-self.absorbed_power) / np.maximum(abs(self.input_power), 1e-300)
        self._ring_bounds, self._ring_amplitudes, self._ring_regions = [], [], []
        for j, region in enumerate(config["regions"]):
            s = np.linspace(0, 1, region.elements+1)
            s += region.grading*(s*s-s)
            means = config["bounds"][j] + s*np.diff(config["bounds"])[j]
            amps = config["amplitudes"][j] + s*np.diff(config["amplitudes"])[j]
            self._ring_bounds.extend(means[:-1])
            self._ring_amplitudes.extend(amps[:-1])
            self._ring_regions.extend([j] * region.elements)
        self._ring_bounds.append(config["bounds"][-1])
        self._ring_amplitudes.append(0.0)
        self._ring_bounds = np.asarray(self._ring_bounds)
        self._ring_amplitudes = np.asarray(self._ring_amplitudes)
        self._ring_regions = np.asarray(self._ring_regions)

    def save(self, path):
        """Save full numerical fields plus JSON configuration in one local NPZ."""
        config = {key: value for key, value in self.config.items()
                  if key not in ("regions", "source_coefficients", "source_orders", "bounds", "amplitudes")}
        config["regions"] = [{"eps_r": [r.eps_r.real, r.eps_r.imag],
                              "eps_phi": [r.eps_phi.real, r.eps_phi.imag],
                              "elements": r.elements, "grading": r.grading}
                             for r in self.config["regions"]]
        scalar_data = {key: self.data[key] for key in
                       ("schema", "nodes", "elements", "nonzeros", "assembly_seconds", "solve_seconds")}
        metadata = json.dumps({"config": config, "build": self.build, "data": scalar_data}, sort_keys=True)
        np.savez_compressed(path, metadata=np.asarray(metadata),
                            bounds=self.config["bounds"], amplitudes=self.config["amplitudes"],
                            source_orders=self.config["source_orders"],
                            source_coefficients=self.config["source_coefficients"],
                            orders=self.orders, inner_coefficients=self.inner_coefficients,
                            outer_coefficients=self.outer_coefficients, nodal_fields=self.nodal_fields,
                            input_power=self.input_power, output_power=self.output_power,
                            absorption_by_region=self.absorption_by_region,
                            relative_residual=self.relative_residual)

    @classmethod
    def load(cls, path):
        """Reload a saved case without pickle or an executable dependency."""
        with np.load(path, allow_pickle=False) as stored:
            metadata = json.loads(str(stored["metadata"]))
            config, data = metadata["config"], metadata["data"]
            config["regions"] = [Region(complex(*r["eps_r"]), complex(*r["eps_phi"]),
                                        r["elements"], r["grading"]) for r in config["regions"]]
            for key in ("bounds", "amplitudes", "source_orders", "source_coefficients"):
                config[key] = stored[key].copy()
            for key in ("inner_coefficients", "outer_coefficients", "nodal_fields", "input_power",
                        "output_power", "absorption_by_region", "relative_residual"):
                data[key] = stored[key].copy()
        return cls(data, config, metadata["build"])

    def fields(self, r, phi, rhs=0, side="outer"):
        """Return H_z, E_r/Z0, E_phi/Z0 on broadcast polar coordinates.

        Queries at element/material interfaces select the higher-radius trace
        by default; side='inner' selects the lower-radius element. Derivatives
        are local FE derivatives and generally jump on a finite mesh. Outside
        the circular outer boundary, use the outgoing modal reconstruction.
        """
        r, phi = np.broadcast_arrays(np.asarray(r, float), np.asarray(phi, float))
        if not np.all(np.isfinite(r)) or not np.all(np.isfinite(phi)):
            raise ValueError("Coordinates must be finite")
        if np.any(r < self.config["bounds"][0]) or side not in ("inner", "outer"):
            raise ValueError("Queries must lie outside inner_radius; side is inner/outer")
        shape = r.shape
        rr, pp = r.ravel(), np.mod(phi.ravel(), 2*np.pi)
        hz, er, ep = (np.empty(rr.size, complex) for _ in range(3))
        outside = rr > self.config["bounds"][-1]
        k0 = self.config["k0"]
        if np.any(outside):
            radius0 = self.config["bounds"][-1]
            log0, _ = _hankel_symbols(k0, radius0, self.config["dtn_cutoff"])
            for radius in np.unique(rr[outside]):
                mask = outside & (rr == radius)
                logr, tr = _hankel_symbols(k0, radius, self.config["dtn_cutoff"])
                order = abs(self.orders)
                amplitudes = self.outer_coefficients[:, rhs] * np.exp(logr[order]-log0[order])
                phases = np.exp(1j*self.orders[:, None]*pp[mask])
                hz[mask] = amplitudes @ phases
                er[mask] = (-self.orders/(k0*radius)*amplitudes) @ phases
                ep[mask] = (-1j/k0*tr[order]*amplitudes) @ phases
        interior_indices = np.flatnonzero(~outside)
        p, nt = self.config["order"], self.config["angular_elements"]
        na, dt = p*nt, 2*np.pi/nt
        nfold, angle = self.config["corrugation_order"], self.config["corrugation_angle"]
        regions = self.config["regions"]
        for start in range(0, len(interior_indices), 2048):
            indices = interior_indices[start:start+2048]
            radius, theta = rr[indices], pp[indices]
            c, s = np.cos(nfold*(theta-angle)), np.sin(nfold*(theta-angle))
            surfaces = self._ring_bounds[None, :] + c[:, None]*self._ring_amplitudes[None, :]
            comparison = radius[:, None] >= surfaces if side == "outer" else radius[:, None] > surfaces
            ring = np.clip(comparison.sum(axis=1)-1, 0, len(self._ring_regions)-1)
            lo = surfaces[np.arange(len(indices)), ring]
            hi = surfaces[np.arange(len(indices)), ring+1]
            t = (radius-lo)/(hi-lo)
            sector = np.minimum((theta/dt).astype(int), nt-1)
            x, y = 2*t-1, 2*(theta/dt-sector)-1
            nx, dx = _shape(p, x)
            ny, dy = _shape(p, y)
            rx, ty = (hi-lo)/2, dt/2
            ry = -nfold*(self._ring_amplitudes[ring]+t*(self._ring_amplitudes[ring+1]-self._ring_amplitudes[ring]))*s*ty
            value = np.zeros(len(indices), complex)
            hr, ht = np.zeros_like(value), np.zeros_like(value)
            for a in range(p+1):
                for b in range(p+1):
                    nodal = self.nodal_fields[(p*ring+a)*na+(p*sector+b)%na, rhs]
                    gr = dx[a]*ny[b]/rx
                    value += nodal*nx[a]*ny[b]
                    hr += nodal*gr
                    ht += nodal*(nx[a]*dy[b]-ry*gr)/(radius*ty)
            region_index = self._ring_regions[ring]
            eps_r = np.array([regions[j].eps_r for j in region_index])
            eps_p = np.array([regions[j].eps_phi for j in region_index])
            hz[indices], er[indices], ep[indices] = value, 1j*ht/(k0*eps_r), -1j*hr/(k0*eps_p)
        return tuple(a.reshape(shape) for a in (hz, er, ep))


def solve_fem(interfaces, regions, source_orders, source_coefficients, *,
              k0=2*np.pi, inner_radius=.9, outer_radius=3.2,
              angular_elements=64, order=2, buffer_elements=(4, 4),
              interface_amplitudes=None, corrugation_order=0, corrugation_angle=0.0,
              dtn_cutoff=None, quadrature=12, binary=None, timeout=180):
    """Solve an annular device for one or several core-source spectra.

    interfaces contains all material interfaces from a through b; regions has
    one Region between each adjacent pair. Vacuum buffers are added to the
    circular inner/outer DtN radii. Interface amplitudes are *absolute radial
    displacements* in r_j(phi)=interfaces[j]+amplitudes[j]*cos(N*(phi-angle)).
    source_coefficients has shape (n_orders,) or (n_orders,n_rhs).
    """
    interfaces = np.asarray(interfaces, float)
    if interfaces.ndim != 1 or len(interfaces) < 2 or not np.all(np.isfinite(interfaces)):
        raise ValueError("interfaces must be a finite radius vector")
    if len(regions) != len(interfaces)-1 or not all(isinstance(r, Region) for r in regions):
        raise ValueError("Supply one Region between each pair of interfaces")
    if not np.isfinite(k0) or k0 <= 0:
        raise ValueError("k0 must be positive and finite")
    amplitudes = np.zeros_like(interfaces) if interface_amplitudes is None else np.asarray(interface_amplitudes, float)
    if amplitudes.shape != interfaces.shape or not np.all(np.isfinite(amplitudes)):
        raise ValueError("interface_amplitudes must match interfaces")
    if int(corrugation_order) != corrugation_order or corrugation_order < 0:
        raise ValueError("corrugation_order must be a nonnegative integer")
    if np.any(amplitudes) and corrugation_order == 0:
        raise ValueError("Nonzero corrugation needs a positive angular order")
    bounds = np.r_[inner_radius, interfaces, outer_radius]
    full_amplitudes = np.r_[0, amplitudes, 0]
    if np.any(bounds <= abs(full_amplitudes)) or np.any(np.diff(bounds) <= abs(np.diff(full_amplitudes))):
        raise ValueError("Interfaces must not cross or touch the circular DtN boundaries")
    full_regions = [Region(1, elements=buffer_elements[0]), *regions, Region(1, elements=buffer_elements[1])]
    if order not in (1, 2) or angular_elements < 4 or int(angular_elements) != angular_elements:
        raise ValueError("Use order 1 or 2 and at least four angular elements")
    dtn_cutoff = int(order*angular_elements if dtn_cutoff is None else dtn_cutoff)
    if dtn_cutoff < 0:
        raise ValueError("dtn_cutoff must be nonnegative")
    raw_orders = np.asarray(source_orders)
    if raw_orders.ndim != 1 or np.iscomplexobj(raw_orders) or not np.all(np.isfinite(raw_orders)) or not np.all(raw_orders == np.rint(raw_orders)):
        raise ValueError("Source orders must be a finite integer vector")
    source_orders = raw_orders.astype(int)
    if len(set(source_orders)) != len(source_orders) or np.any(abs(source_orders) > dtn_cutoff):
        raise ValueError("Source orders must be distinct and inside the DtN cutoff")
    coefficients = np.asarray(source_coefficients, complex)
    if coefficients.ndim == 1:
        coefficients = coefficients[:, None]
    if coefficients.ndim != 2 or coefficients.shape[0] != len(source_orders) or not np.all(np.isfinite(coefficients)):
        raise ValueError("Source coefficients must have shape (orders,) or (orders,rhs)")
    n_rhs = coefficients.shape[1]
    orders = np.arange(-dtn_cutoff, dtn_cutoff+1)
    log_inner, h_inner = _hankel_symbols(k0, inner_radius, dtn_cutoff)
    _, h_outer = _hankel_symbols(k0, outer_radius, dtn_cutoff)
    regular = _regular_symbols(k0, inner_radius, dtn_cutoff)
    forcing = np.zeros((len(orders), n_rhs), complex)
    for m, s in zip(source_orders, coefficients):
        if np.any(s):
            with np.errstate(over="raise", invalid="raise"):
                forcing[m+dtn_cutoff] = s*np.exp(log_inner[abs(m)])*(h_inner[abs(m)]-regular[abs(m)])
    if binary is None:
        binary, build = build_solver()
    else:
        binary = Path(binary)
        build = json.loads((binary.parent / "build.json").read_text())
    rows = [f"annular-fem-v1 {order} {angular_elements} {len(full_regions)} {n_rhs} {dtn_cutoff} {quadrature} {k0:.17g} {corrugation_order} {corrugation_angle:.17g}"]
    rows += [f"{r:.17g} {a:.17g}" for r, a in zip(bounds, full_amplitudes)]
    rows += [f"{r.eps_r.real:.17g} {r.eps_r.imag:.17g} {r.eps_phi.real:.17g} {r.eps_phi.imag:.17g} {r.elements} {r.grading:.17g}" for r in full_regions]
    for index, m in enumerate(orders):
        values = [complex(regular[abs(m)]), h_outer[abs(m)], *forcing[index]]
        rows.append(" ".join(f"{x.real:.17g} {x.imag:.17g}" for x in values))
    environment = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    completed = subprocess.run([str(binary)], input="\n".join(rows)+"\n", capture_output=True,
                               text=True, check=True, timeout=timeout, env=environment)
    data = json.loads(completed.stdout)
    config = {"bounds": bounds, "amplitudes": full_amplitudes, "regions": full_regions,
              "k0": float(k0), "order": order, "angular_elements": angular_elements,
              "dtn_cutoff": dtn_cutoff, "quadrature": quadrature,
              "corrugation_order": corrugation_order, "corrugation_angle": corrugation_angle,
              "source_orders": source_orders, "source_coefficients": coefficients}
    return FEMResult(data, config, build)
