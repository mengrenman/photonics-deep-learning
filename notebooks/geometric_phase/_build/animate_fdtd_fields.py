"""Animate a harmonic cycle from saved, normalized three-dimensional FDTD phasors.

No Maxwell solve is launched. The displayed field is Re[(Ex/E_inc) exp(-i phi)]
on the recorded y=0 planes. This is a single-frequency phasor reconstruction, not
a movie of the finite Gaussian-pulse transient. Both devices use the same signed
color scale, exact saved coordinates, and sampled values without interpolation.
Run with one BLAS thread and caller-selected CPU affinity, for example CPU 52.
"""

import os
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.animation as animation
import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


TOPIC = Path(__file__).resolve().parents[1]
CASES = (("fin_a30_r60", "Rotated fin"), ("twisted_r60", "Twisted layers"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def xz_sections(spec, y):
    """Exact intersection of each specified rotated block with the saved y plane."""
    for block in spec["blocks"]:
        sx, sy, sz = block["size"]
        angle = np.deg2rad(block["angle_deg"])
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, -s], [s, c]])
        xy = np.array([[-sx, -sy], [sx, -sy], [sx, sy], [-sx, sy]])/2
        xy = xy @ rotation.T + np.asarray(block["center"][:2])
        intersections = []
        for a, b in zip(xy, np.roll(xy, -1, axis=0)):
            if abs(a[1]-b[1]) < 1e-12:
                if abs(a[1]-y) < 1e-12:
                    intersections.extend([a[0], b[0]])
            elif min(a[1], b[1])-1e-12 <= y <= max(a[1], b[1])+1e-12:
                fraction = (y-a[1])/(b[1]-a[1])
                intersections.append(a[0]+fraction*(b[0]-a[0]))
        if intersections:
            yield (min(intersections), block["center"][2]-sz/2,
                   max(intersections)-min(intersections), sz)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=TOPIC / "figures/04_field_phase_cycle.gif")
    parser.add_argument("--poster", type=Path, default=TOPIC / "figures/04_field_phase_cycle_poster.png")
    args = parser.parse_args()
    samples, provenance = [], {}
    for stem, title in CASES:
        metadata_path = TOPIC / "results/fdtd_fields" / (stem+".json")
        data_path = metadata_path.with_suffix(".npz")
        metadata = json.loads(metadata_path.read_text())
        if digest(data_path) != metadata["artifact"]["npz_sha256"]:
            raise ValueError(f"Field artifact hash mismatch: {stem}")
        with np.load(data_path, allow_pickle=False) as data:
            ex = data["xz_E"][..., 0].copy()
            x, y, z = (data["xz_"+axis].copy() for axis in ("x", "y", "z"))
            amplitude = np.asarray(metadata["normalization"]["incident_amplitude_at_entrance_face"])
            amplitude = amplitude[0] + 1j*amplitude[1]
            if not np.allclose(ex, data["xz_E_raw"][..., 0]/amplitude, rtol=0, atol=3e-12):
                raise ValueError(f"Incident-face normalization mismatch: {stem}")
        if ex.shape != (len(x), len(z)) or len(y) != 1 or not np.isfinite(ex).all():
            raise ValueError(f"Invalid field coordinates or samples: {stem}")
        samples.append(dict(title=title, ex=ex, x=x, y=float(y[0]), z=z, metadata=metadata))
        provenance[str(data_path.relative_to(TOPIC))] = digest(data_path)
    limit = max(float(np.max(abs(sample["ex"]))) for sample in samples)
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError("A nonzero finite field is required")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 5.5), layout="constrained",
                             gridspec_kw={"width_ratios": [np.ptp(s["x"])/np.ptp(s["z"]) for s in samples]})
    fig.suptitle("Harmonic phase cycle reconstructed\nfrom simulated complex fields",
                 fontsize=13, fontweight="bold")
    meshes = []
    for ax, sample in zip(axes, samples):
        mesh = ax.pcolormesh(sample["x"], sample["z"], sample["ex"].real.T,
                             shading="auto", cmap="RdBu_r", vmin=-limit, vmax=limit,
                             rasterized=True)
        meshes.append(mesh)
        for x, z, width, height in xz_sections(sample["metadata"]["device"], sample["y"]):
            patch = Rectangle((x, z), width, height, fill=False, edgecolor="white", linewidth=1.)
            patch.set_path_effects([effects.Stroke(linewidth=1.7, foreground="#333333"), effects.Normal()])
            ax.add_patch(patch)
        ax.set(xlabel=r"$x/\lambda_0$", ylabel=r"$z/\lambda_0$", aspect="equal",
               title=f"{sample['title']} · y = {sample['y']:g}")
    colorbar = fig.colorbar(meshes[0], ax=axes.tolist(), shrink=.80, pad=.025)
    colorbar.set_label(r"$\operatorname{Re}[(E_x/E_{\mathrm{inc}})\,e^{-i\phi}]$")
    phase_text = fig.supxlabel("", fontsize=10)
    frames, fps = 48, 12

    def update(frame):
        phase = 2*np.pi*frame/frames
        for mesh, sample in zip(meshes, samples):
            mesh.set_array(np.real(sample["ex"]*np.exp(-1j*phase)).T)
        phase_text.set_text(f"Phase {phase/np.pi:.2f}π  ·  t/T = {frame/frames:.3f}  ·  resolution 60")
        return [*meshes, phase_text]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.poster.parent.mkdir(parents=True, exist_ok=True)
    update(0)
    fig.savefig(args.poster, dpi=160, facecolor=fig.get_facecolor())
    movie = animation.FuncAnimation(fig, update, frames=frames, interval=1000/fps, blit=False)
    movie.save(args.output, writer=animation.PillowWriter(fps=fps), dpi=105)
    plt.close(fig)
    print(json.dumps(dict(gif=str(args.output), poster=str(args.poster), frames=frames, fps=fps,
                          symmetric_color_limit=limit, input_npz_sha256=provenance,
                          script_sha256=digest(Path(__file__)), gif_sha256=digest(args.output),
                          cpu_affinity=sorted(os.sched_getaffinity(0)),
                          normalization="saved electric fields divided by the empty incident C+ amplitude at the physical entrance face",
                          interpretation="single-frequency harmonic reconstruction, not a transient FDTD time sequence"), indent=2))


if __name__ == "__main__":
    main()
