"""Render the Notebook 02 spatial-rotation illustration as a standalone GIF."""

from pathlib import Path

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
import numpy as np
from PIL import Image


def build_rotation_animation(output_path, m=3, frames=32):
    """Save a looping GIF of two actively rotated angular fields.

    The two fields are exp[i*m*(phi-alpha)] and sqrt(2)*cos[m*(phi-alpha)].
    Their angular mean squared amplitudes are both one. Alpha samples one
    helical-field period [0, 2*pi/abs(m)), excluding its endpoint. It is an
    imposed spatial rotation, not elapsed physical time. Only ``output_path``
    is written; its parent directory must already exist.
    """
    order, frame_count = float(m), float(frames)
    if not np.isfinite(order) or order == 0 or order != np.rint(order):
        raise ValueError("m must be a nonzero integer")
    if (not np.isfinite(frame_count) or frame_count != np.rint(frame_count)
            or not 4 <= frame_count <= 40):
        raise ValueError("frames must be an integer from 4 through 40")
    m, frames = int(order), int(frame_count)
    output_path = Path(output_path)
    if not output_path.parent.is_dir():
        raise FileNotFoundError("The output directory must already exist")

    cream, ink = "#fbfaf7", "#243544"
    blue, orange, green = "#245b7c", "#de8a48", "#398677"
    grid = "#c9d0cc"
    width, height, frame_duration_ms = 1040, 660, 100
    angular_span = 2.0 * np.pi / abs(m)
    # Enough cells to keep the cyclic phase smooth at the default order.
    samples = max(720, 120 * abs(m))
    if samples > 12000:
        raise ValueError("The requested order is too large for this illustration")
    phi_edges = np.linspace(0.0, 2.0 * np.pi, samples + 1)
    phi_centers = 0.5 * (phi_edges[:-1] + phi_edges[1:])
    phi_line = phi_edges
    alpha_values = np.linspace(0.0, angular_span, frames, endpoint=False)

    style = {"font.family": "DejaVu Sans", "font.size": 11,
             "text.color": ink, "axes.labelcolor": ink,
             "xtick.color": ink, "ytick.color": ink,
             "mathtext.fontset": "dejavusans"}
    images = []
    with mpl.rc_context(style):
        fig = Figure(figsize=(width / 100, height / 100), dpi=100,
                     facecolor=cream, layout="none")
        canvas = FigureCanvasAgg(fig)
        axes = fig.subplots(1, 2, subplot_kw={"projection": "polar"},
                            gridspec_kw={"left": 0.055, "right": 0.945,
                                         "bottom": 0.245, "top": 0.715,
                                         "wspace": 0.26})
        ticks = [0.0, np.pi / 2, np.pi, 3 * np.pi / 2]
        tick_labels = ["0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$"]
        for ax in axes:
            ax.set_facecolor(cream)
            ax.set_theta_zero_location("E")
            ax.set_theta_direction(1)
            ax.set_xticks(ticks, tick_labels)
            ax.tick_params(axis="x", pad=6)
            ax.grid(color=grid, alpha=0.75, linewidth=0.8)
            ax.spines["polar"].set_color(grid)
            ax.spines["polar"].set_linewidth(0.8)

        fig.text(0.5, 0.955, "One rotation, two angular patterns",
                 ha="center", va="center", fontsize=23, weight="bold")
        fig.text(0.5, 0.905,
                 rf"Active rotation: $u_\alpha(\varphi)=u_0(\varphi-\alpha)$"
                 rf"     ·     $m={m}$",
                 ha="center", va="center", fontsize=13)
        angle_label = fig.text(0.5, 0.867, "", ha="center", va="center",
                              color=green, fontsize=13, weight="bold")

        left, right = axes
        left.set_title(r"Helical field   $e^{im(\varphi-\alpha)}$",
                       fontsize=14, pad=18)
        left.set_ylim(0, 1.22)
        left.set_yticks([])
        left.grid(False)
        # A thin fixed-radius annulus encodes phase only: its shape never changes.
        initial_phase = np.angle(np.exp(1j * m * phi_centers))
        phase_ring = left.pcolormesh(phi_edges, [0.83, 1.0],
                                    initial_phase[None, :], cmap="twilight",
                                    norm=Normalize(-np.pi, np.pi), shading="flat",
                                    rasterized=True, zorder=3)
        left.plot(phi_line, np.ones_like(phi_line), color=blue,
                  linewidth=0.8, alpha=0.75, zorder=4)
        left.plot(phi_line, np.full_like(phi_line, 0.83), color=blue,
                  linewidth=0.8, alpha=0.75, zorder=4)
        left.text(0.5, 0.54, r"$|u_\alpha|^2=1$", transform=left.transAxes,
                  ha="center", va="center", fontsize=23, color=blue)
        left.text(0.5, 0.425, "constant magnitude", transform=left.transAxes,
                  ha="center", va="center", fontsize=11, color=blue)
        left_ray, = left.plot([0, 0], [1.035, 1.17], color=green,
                             linewidth=3, solid_capstyle="round", zorder=5)

        right.set_title(r"Standing field   $\sqrt{2}\cos[m(\varphi-\alpha)]$",
                        fontsize=14, pad=18)
        right.set_ylim(0, 2.25)
        right.set_yticks([1, 2], ["1", "2"])
        right.set_rlabel_position(15)
        right.tick_params(axis="y", labelsize=9)
        right.plot(phi_line, np.ones_like(phi_line), color=green,
                   linewidth=1.5, linestyle=(0, (4, 3)), zorder=3)
        initial_intensity = 2 * np.cos(m * phi_line)**2
        fill = right.fill_between(phi_line, 0, initial_intensity,
                                  color=orange, alpha=0.40, zorder=2)
        intensity_line, = right.plot(phi_line, initial_intensity, color=blue,
                                     linewidth=2.1, zorder=4)
        right_ray, = right.plot([0, 0], [2.07, 2.22], color=green,
                               linewidth=3, solid_capstyle="round", zorder=5)

        color_axis = fig.add_axes([0.14, 0.174, 0.25, 0.019])
        colorbar = fig.colorbar(phase_ring, cax=color_axis, orientation="horizontal",
                               ticks=[-np.pi, 0, np.pi])
        colorbar.ax.set_xticklabels([r"$-\pi$", "0", r"$+\pi$"])
        colorbar.ax.tick_params(labelsize=10, length=3)
        colorbar.outline.set_edgecolor(grid)
        colorbar.set_label(r"Phase $\arg u_\alpha$  (cyclic colors)",
                           fontsize=11, labelpad=5)
        fig.text(0.735, 0.185, r"Radius: $|u_\alpha|^2=2\cos^2[m(\varphi-\alpha)]$",
                 ha="center", va="center", fontsize=12, color=blue)
        fig.text(0.735, 0.143, "Dashed circle: angular mean = 1",
                 ha="center", va="center", fontsize=11, color=green)
        fig.text(0.5, 0.047,
                 "Imposed spatial rotation  ·  no time propagation or FDTD",
                 ha="center", va="center", fontsize=11, color=ink,
                 bbox={"facecolor": "#f0f0e9", "edgecolor": "none",
                       "boxstyle": "round,pad=0.65"})

        for alpha in alpha_values:
            phase = np.angle(np.exp(1j * m * (phi_centers - alpha)))
            phase_ring.set_array(phase[None, :])
            intensity = 2 * np.cos(m * (phi_line - alpha))**2
            intensity_line.set_ydata(intensity)
            fill.remove()
            fill = right.fill_between(phi_line, 0, intensity,
                                      color=orange, alpha=0.40, zorder=2)
            left_ray.set_xdata([alpha, alpha])
            right_ray.set_xdata([alpha, alpha])
            angle_label.set_text(
                rf"$\alpha={alpha:.2f}$ rad   ·   {np.degrees(alpha):.1f}°")
            canvas.draw()
            images.append(Image.fromarray(np.asarray(canvas.buffer_rgba())[:, :, :3]
                                          .copy()))

    # One shared palette preserves the cyclic colors and avoids frame flicker.
    palette = images[0].quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    encoded = [image.quantize(palette=palette, dither=Image.Dither.NONE)
               for image in images]
    encoded[0].save(output_path, format="GIF", save_all=True,
                    append_images=encoded[1:], loop=0,
                    duration=frame_duration_ms, optimize=True, disposal=2)
    return {"m": m, "frame_count": frames,
            "angular_span_rad": float(angular_span), "endpoint_excluded": True,
            "frame_duration_ms": frame_duration_ms,
            "duration_seconds": frames * frame_duration_ms / 1000,
            "width_px": width, "height_px": height,
            "file_size_bytes": output_path.stat().st_size}
