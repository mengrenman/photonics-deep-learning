"""Render the stored causal-material slab control without rerunning FDTD."""
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter


ROOT = Path(__file__).resolve().parents[1]
summary = json.loads((ROOT/'results/fdtd_material_control.json').read_text())
if summary['status'] == 'in_progress':
    raise RuntimeError('The finite slab campaign has not finished.')
rows = summary['runs']
colors = {'silver':'#2467a6','alumina':'#d56b36'}
plt.rcParams.update({'figure.facecolor':'#fbfaf7','axes.facecolor':'#fbfaf7',
    'savefig.facecolor':'#fbfaf7','font.size':11,'axes.spines.top':False,
    'axes.spines.right':False,'figure.constrained_layout.use':True,
    'axes.grid':True,'grid.alpha':.15,'legend.frameon':False})
fig, axes = plt.subplots(2,2,figsize=(12,8.5))
for material in ('silver','alumina'):
    for thickness, marker, style in ((.2,'o','-'),(.4,'s','--')):
        subset = [r for r in rows if r['control']=='resolution' and
                  r['material']==material and r['thickness']==thickness]
        resolution = np.array([r['resolution'] for r in subset])
        label = f'{material.capitalize()}, d={thickness}'
        complex_error = [max(r['complex_t_error'],r['complex_r_error']) for r in subset]
        axes[0,0].loglog(resolution,complex_error,marker=marker,linestyle=style,
                        color=colors[material],label=label)
        axes[0,1].loglog(resolution,np.maximum([abs(r['energy_residual']) for r in subset],1e-13),
                        marker=marker,linestyle=style,color=colors[material],label=label)
        edge = [r for r in rows if r['control']=='boundary_on_node' and
                r['material']==material and r['thickness']==thickness]
        axes[1,1].loglog([r['resolution'] for r in edge],
                        [max(r['complex_t_error'],r['complex_r_error']) for r in edge],
                        marker=marker,linestyle=style,color=colors[material],label=label)
axes[0,0].axhline(summary['declared_gate'],color='#253444',linestyle=':',label='Declared gate')
axes[0,0].legend(fontsize=9)
axes[0,0].set(xlabel=r'Grid points per $L_0$',ylabel=r'$\max(|t-t_*|,|r-r_*|)$',
              title='Complex amplitudes converge to continuum optics')
axes[0,1].set(xlabel=r'Grid points per $L_0$',ylabel=r'$|1-R-T-A_{\rm volume}|$',
              title='Independent electric-displacement loss integral')
fine = [r for r in rows if r['control']=='resolution' and
        r['resolution']==summary['finest_resolution']]
x = np.arange(len(fine))
for key,bottom,color,label in [('R',np.zeros(len(x)),'#2467a6','Reflected'),
    ('T',np.array([r['R'] for r in fine]),'#168479','Transmitted'),
    ('A_volume',np.array([r['R']+r['T'] for r in fine]),'#d56b36','Absorbed')]:
    axes[1,0].bar(x,[max(r[key],0) for r in fine],bottom=bottom,color=color,label=label)
axes[1,0].set(xticks=x,xticklabels=[f"{r['material'].capitalize()}\nd={r['thickness']}" for r in fine],
              ylim=(0,1.06),ylabel='Fraction of incident power',title='One energy budget, two constituents')
axes[1,0].legend(fontsize=9,loc='center right')
axes[1,1].set(xlabel=r'Grid points per $L_0$',ylabel='Complex amplitude discrepancy',
              title='Boundary-on-node controls expose sampling bias')
for ax in (axes[0,0],axes[0,1],axes[1,1]):
    ax.set_xticks([40,80,160,320],['40','80','160','320'])
    ax.xaxis.set_minor_formatter(NullFormatter())
fig.suptitle('Causal material gate · exact slabs before curved devices',fontsize=16)
for extension in ('png','svg'):
    path=ROOT/f'figures/fdtd_material_control.{extension}'
    fig.savefig(path,dpi=170)
    if extension=='svg':
        path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')
plt.close(fig)

def table_row(row):
    return (f"| {row['material']} | {row['thickness']} | {row['complex_t_error']:.6g} | "
            f"{row['complex_r_error']:.6g} | {row['R']:.8f} | {row['T']:.8f} | "
            f"{row['A_volume']:.8f} | {row['energy_residual']:.6g} |")

material_error = max(r['relative_error'] for r in summary['material_checks'])
refinement_error = max(r['complex_difference'] for r in summary['refinements'])
total_seconds = sum(r['seconds'] for r in rows+summary['reference_runs'])
report = f"""# Causal constituent material gate

Status: **{summary['status']}** for the explicitly declared planar geometry.
The exact numerical record is `fdtd_material_control.json`; complex amplitudes
and powers are also saved in `fdtd_material_control.npz`.

The independent published formulas, normalized Meep media, and Meep's public
material library agree across frequencies 0.8, 1.0, and 1.2 to maximum relative
error {material_error:.6g}. These are reused Rakic silver and isotropic Horiba
alumina fits; sample-specific optical constants were not measured or refitted.

At frequency 1, the primary spatial sequence uses resolutions 40, 80, 160, and
320 and thicknesses 0.2 and 0.4 for each material. The slab center is half a grid
cell above zero, placing both interfaces between electric-field Yee points.
Each reflection is deembedded to its own actual front face. Transmission is
divided by a matched vacuum run, so the analytic amplitude includes the vacuum
phase factor exp(-i k d). There is no fitted thickness or fitted phase.

The finest grid's worst complex-amplitude discrepancy is
{summary['worst_complex_error']:.6g}, below the declared 0.001 gate. Its largest
power discrepancy is {summary['worst_power_error']:.6g}. Independent duration,
PML-thickness, and Courant-factor changes alter complex amplitudes by at most
{refinement_error:.6g}.

| Material | Thickness / L0 | Complex t error | Complex r error | R | T | Volume absorption | Energy residual |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(table_row(r) for r in fine)}

The positive absorbed-power calculation uses collocated Yee-grid DFT fields,
2*pi*f times the integral of Im(conj(E)*D), normalized by incident Meep flux.
Meep's DFT flux convention omits the phasor factor one-half; the loss formula
uses the matching convention. Its worst finest-grid energy residual is
{summary['worst_energy_residual']:.6g}. The lossless alumina controls independently
test zero absorption. This supports the same loss normalization in the annular
FDTD driver.

The boundary-on-node controls are retained as a separate geometry diagnostic.
Both endpoint electric-field points receive a susceptibility, producing a
coarser effective boundary placement. Their discrepancies are not hidden by
changing the analytic slab thickness. They decrease under refinement but do not
share the primary between-point geometry's accuracy at the same grid count.
This is a warning to check curved-interface discretization independently,
not evidence that the constituent formula itself is incorrect.

The {len(rows)} material runs and {len(summary['reference_runs'])} reference runs
took {total_seconds:.2f} seconds of measured simulation time on one pinned CPU.
This gate does **not** establish spatial convergence for annuli, finite-height
structures, or imaging. Those require separate geometry, PML, source, and
measurement controls. No 3D production campaign was launched by this control.

![Planar-slab convergence and energy accounting](../figures/fdtd_material_control.png)

Reproduction uses the separate `photonics-meep` environment and
`fdtd_material_control.py`. Figure/report generation reads stored outputs only
through `_build/fdtd_material_figures.py`.
"""
(ROOT/'results/fdtd_material_control.md').write_text(report)
print(f'Wrote planar-control figure and report; {len(rows)} material runs.')
