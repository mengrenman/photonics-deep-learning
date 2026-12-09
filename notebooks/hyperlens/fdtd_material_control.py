"""Independent causal-material FDTD controls against exact planar slabs.

Run in photonics-meep, with a single numerical thread. Lengths use L0=.365 um,
frequency uses c/L0, and phasors use exp(-i omega t). The measured complex
transmission is divided by a vacuum run at the same monitors. Therefore its
analytic reference is the face-to-face slab transmission times exp(-i k d).
Reflection is deembedded from the left monitor to the front face. The analytic
model is continuum Maxwell theory; no grid-dependent fitted thickness is used.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import meep as mp
import meep.materials as public_materials

from materials import LAMBDA_UM, constituents, meep_media, provenance


def analytic_slab(epsilon, thickness, frequency=1.):
    """Return vacuum-referenced complex t, front-face r, and R/T/A."""
    n = np.sqrt(complex(epsilon))
    if n.imag < 0 or (n.imag == 0 and n.real < 0):
        n = -n
    k = 2*np.pi*frequency
    phase = np.exp(1j*k*n*thickness)
    r01 = (1-n)/(1+n)
    denominator = 1-r01*r01*phase*phase
    reflection = r01*(1-phase*phase)/denominator
    transmission = (1-r01*r01)*phase/denominator*np.exp(-1j*k*thickness)
    reflected = abs(reflection)**2
    transmitted = abs(transmission)**2
    return dict(t=transmission, r=reflection, R=reflected, T=transmitted,
                A=1-reflected-transmitted)


def check_materials():
    """Compare independent formulas, normalized media, and public Meep fits."""
    rows = []
    media = meep_media(mp)
    for frequency in (.8, 1., 1.2):
        formula = constituents(frequency)
        for index, (name, builtin) in enumerate((('silver', public_materials.Ag),
                                                ('alumina', public_materials.Al2O3))):
            calculated = complex(np.asarray(media[index].epsilon(frequency))[0, 0])
            # The public material library uses a one-micrometer length unit.
            reference = complex(np.asarray(builtin.epsilon(frequency/LAMBDA_UM))[0, 0])
            target = complex(formula[index])
            rows.append(dict(material=name, frequency=frequency,
                formula=target, normalized_meep=calculated, public_meep=reference,
                relative_error=max(abs(calculated-target), abs(reference-target))/abs(target)))
    return rows


def run_slab(material, thickness, resolution, *, after_sources=120.,
             pml=1., courant=.35, center_offset_cells=.5, reference=None):
    """One bounded 1D pulse run; returns measurements and reusable vacuum data.

    Reference flux data are consumed only by a run with the same grid, cell,
    source, Courant factor, and monitor positions. Direct point fields supply
    complex amplitudes; subtracted Poynting monitors independently supply R/T.
    """
    if material not in {'vacuum', 'silver', 'alumina'}:
        raise ValueError('unknown material')
    if thickness <= 0 or resolution < 20:
        raise ValueError('positive thickness and resolution >=20 required')
    mp.verbosity(0)
    source_z, left_z, right_z = -3., -1., 1.
    center_z = center_offset_cells/resolution
    geometry = []
    if material != 'vacuum':
        media = meep_media(mp)
        medium = media[0 if material == 'silver' else 1]
        geometry = [mp.Block(size=mp.Vector3(mp.inf, mp.inf, thickness),
                             center=mp.Vector3(0, 0, center_z), material=medium)]
    sim = mp.Simulation(cell_size=mp.Vector3(0, 0, 8+2*pml), dimensions=1,
        resolution=resolution, Courant=courant, boundary_layers=[mp.PML(pml)],
        geometry=geometry, eps_averaging=True,
        sources=[mp.Source(mp.GaussianSource(1., fwidth=.3, cutoff=8), mp.Ex,
                           center=mp.Vector3(0, 0, source_z))])
    left = sim.add_flux(1., 0, 1, mp.FluxRegion(center=mp.Vector3(0, 0, left_z)),
                        decimation_factor=1)
    right = sim.add_flux(1., 0, 1, mp.FluxRegion(center=mp.Vector3(0, 0, right_z)),
                         decimation_factor=1)
    dl = sim.add_dft_fields([mp.Ex], 1., 0, 1, center=mp.Vector3(0, 0, left_z),
                            size=mp.Vector3(), decimation_factor=1)
    dr = sim.add_dft_fields([mp.Ex], 1., 0, 1, center=mp.Vector3(0, 0, right_z),
                            size=mp.Vector3(), decimation_factor=1)
    dv = sim.add_dft_fields([mp.Ex, mp.Dx], 1., 0, 1,
                            center=mp.Vector3(0, 0, center_z), size=mp.Vector3(0, 0, thickness+.4),
                            yee_grid=True, decimation_factor=1)
    if reference is not None:
        sim.load_minus_flux_data(left, reference['flux_data'])
    start = time.perf_counter()
    sim.run(until_after_sources=after_sources)
    field_left = complex(np.asarray(sim.get_dft_array(dl, mp.Ex, 0)).item())
    field_right = complex(np.asarray(sim.get_dft_array(dr, mp.Ex, 0)).item())
    electric = np.asarray(sim.get_dft_array(dv, mp.Ex, 0))
    displacement = np.asarray(sim.get_dft_array(dv, mp.Dx, 0))
    # Meep's DFT flux omits the phasor half, requiring omega rather than omega/2.
    volume_absorption = float(2*np.pi*np.sum(np.imag(np.conj(electric)*displacement))/resolution)
    flux_left, flux_right = float(mp.get_fluxes(left)[0]), float(mp.get_fluxes(right)[0])
    data = dict(flux_data=sim.get_flux_data(left), field_left=field_left,
                field_right=field_right, flux_left=flux_left, flux_right=flux_right)
    row = dict(material=material, thickness=float(thickness), resolution=int(resolution),
               after_sources=float(after_sources), pml=float(pml), courant=float(courant),
               center_offset_cells=float(center_offset_cells), center_z=float(center_z),
               seconds=time.perf_counter()-start, end_time=float(sim.meep_time()),
               steps=int(sim.fields.t), field_left=field_left, field_right=field_right,
               flux_left=flux_left, flux_right=flux_right, volume_absorption=volume_absorption)
    if reference is not None:
        transmission = field_right/reference['field_right']
        reflection = (field_left-reference['field_left'])/reference['field_left']
        reflection *= np.exp(-2j*2*np.pi*(center_z-thickness/2-left_z))
        reflected = -flux_left/reference['flux_left']
        transmitted = flux_right/reference['flux_right']
        absorbed = volume_absorption/reference['flux_left']
        epsilon = constituents()[0 if material == 'silver' else 1]
        analytic = analytic_slab(epsilon, thickness)
        row.update(t=transmission, r=reflection, R=reflected, T=transmitted,
                   A_flux=1-reflected-transmitted, A_volume=absorbed,
                   analytic=analytic,
                   complex_t_error=abs(transmission-analytic['t']),
                   complex_r_error=abs(reflection-analytic['r']),
                   power_error=max(abs(reflected-analytic['R']),abs(transmitted-analytic['T'])),
                   energy_residual=1-reflected-transmitted-absorbed,
                   amplitude_power_residual=max(abs(reflected-abs(reflection)**2),
                                                abs(transmitted-abs(transmission)**2)))
    if not all(np.all(np.isfinite(value)) for value in (electric, displacement, field_left, field_right)):
        raise FloatingPointError('nonfinite FDTD field')
    sim.reset_meep()
    return row, data


def json_safe(value):
    if isinstance(value, complex):
        return [value.real, value.imag]
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def evaluate_gates(result):
    """Evaluate all material, complex-field, power, and passive-loss controls."""
    rows = result['runs']
    quantities = [r[key] for r in rows for key in
                  ('R','T','A_flux','A_volume','energy_residual','amplitude_power_residual')]
    gates = dict(
        finite_powers=bool(np.all(np.isfinite(quantities))),
        passive_volume_absorption=bool(min(r['A_volume'] for r in rows) >= -1e-8),
        constituent_formula=bool(max(r['relative_error'] for r in result['material_checks'])<1e-12),
        continuum_complex_fields=bool(result['worst_complex_error']<1e-3),
        continuum_powers=bool(result['worst_power_error']<1e-3),
        volume_energy_balance=bool(result['worst_energy_residual']<1e-3),
        independent_complex_refinements=bool(max(r['complex_difference'] for r in result['refinements'])<1e-3),
        independent_power_refinements=bool(max(r['power_difference'] for r in result['refinements'])<1e-3),
        amplitude_and_flux=bool(max(r['amplitude_power_residual'] for r in rows)<1e-3))
    return gates


def validate_saved(output):
    """Add or update validation decisions without changing stored simulations."""
    output = Path(output).with_suffix('.json')
    result = json.loads(output.read_text())
    result['gates'] = evaluate_gates(result)
    result['status'] = 'passed' if all(result['gates'].values()) else 'accuracy_gate_unresolved'
    result['validation_source_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'status':result['status'],'gates':result['gates']},indent=2))
    return result


def run_campaign(output, resolutions=(40, 80, 160, 320)):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    checks = check_materials()
    rows, references = [], []
    # Half-cell centering places both interfaces between electric-field Yee
    # locations for these integer-cell thicknesses. A boundary placed exactly
    # on E points instead includes both endpoint susceptibility samples. This
    # is a geometry sampling effect, exposed below without fitting thickness.
    controls = [('resolution', resolution, 120., 1., .35, .5) for resolution in resolutions]
    # Independently change duration, absorber thickness, and integration time step.
    finest = max(resolutions)
    controls += [('duration', finest, 240., 1., .35, .5),
                 ('pml', finest, 120., 1.5, .35, .5),
                 ('courant', finest, 120., 1., .2, .5)]
    controls += [('boundary_on_node', resolution, 120., 1., .35, 0.)
                 for resolution in (min(resolutions), finest)]
    for kind, resolution, duration, pml, courant, offset in controls:
        refrow, refdata = run_slab('vacuum', .4, resolution, after_sources=duration,
                                  pml=pml, courant=courant)
        refrow['control'] = kind
        references.append(refrow)
        for material in ('silver', 'alumina'):
            for thickness in (.2, .4):
                row, _ = run_slab(material, thickness, resolution, after_sources=duration,
                                   pml=pml, courant=courant, center_offset_cells=offset,
                                   reference=refdata)
                row['control'] = kind
                rows.append(row)
                print(f"{kind} {material} d={thickness} res={resolution}: "
                      f"|dt|={row['complex_t_error']:.3e}, |dr|={row['complex_r_error']:.3e}, "
                      f"balance={row['energy_residual']:.3e}, {row['seconds']:.2f}s", flush=True)
                result = dict(schema='hyperlens-planar-fdtd-v1', status='in_progress',
                              material_checks=checks, reference_runs=references, runs=rows)
                output.with_suffix('.json').write_text(json.dumps(json_safe(result), indent=2)+'\n')
    finest_rows = [r for r in rows if r['control']=='resolution' and r['resolution']==finest]
    worst_complex = max(max(r['complex_t_error'],r['complex_r_error']) for r in finest_rows)
    worst_power = max(r['power_error'] for r in finest_rows)
    worst_balance = max(abs(r['energy_residual']) for r in finest_rows)
    refinements = []
    for row in rows:
        if row['control'] in {'resolution','boundary_on_node'}:
            continue
        base = next(r for r in finest_rows if (r['material'],r['thickness']) ==
                    (row['material'],row['thickness']))
        refinements.append(dict(control=row['control'], material=row['material'],
            thickness=row['thickness'], complex_difference=max(abs(row['t']-base['t']),
            abs(row['r']-base['r'])), power_difference=max(abs(row['R']-base['R']),
            abs(row['T']-base['T']),abs(row['A_volume']-base['A_volume']))))
    result.update(status='ready_for_validation',
        material_provenance=provenance(), meep_version=mp.__version__,
        finest_resolution=finest, declared_gate=1e-3,
        worst_complex_error=worst_complex, worst_power_error=worst_power,
        worst_energy_residual=worst_balance, refinements=refinements,
        conventions=dict(frequency=1.,length_unit_um=LAMBDA_UM,time='exp(-i omega t)',
            geometry='primary center=0.5/resolution; thickness unchanged, interfaces between Yee electric points',
            transmission='slab E_right divided by vacuum E_right; includes exp(-i k d)',
            reflection='front-face amplitude after deembedding vacuum monitor distance',
            absorption='2*pi*f integral Im(conj(E)*D), divided by incident Meep flux'),
        limitations=['The accuracy gate applies to the declared between-grid-point planar interfaces.',
            'Boundary-on-node controls retain unmodified continuum references and expose susceptibility endpoint sampling error.',
            'This material/normalization gate does not certify curved-interface or finite-height spatial convergence.'],
        source_sha256={p:hashlib.sha256((Path(__file__).parent/p).read_bytes()).hexdigest()
                       for p in ('fdtd_material_control.py','materials.py')})
    output.with_suffix('.json').write_text(json.dumps(json_safe(result),indent=2)+'\n')
    np.savez_compressed(output.with_suffix('.npz'),
        resolution=np.array([r['resolution'] for r in rows]),
        thickness=np.array([r['thickness'] for r in rows]),
        material=np.array([r['material'] for r in rows]),
        control=np.array([r['control'] for r in rows]),
        **{key:np.array([r[key] for r in rows]) for key in
           ('t','r','R','T','A_flux','A_volume','field_left','field_right')},
        **{'analytic_'+key:np.array([r['analytic'][key] for r in rows])
           for key in ('t','r','R','T','A')})
    result = validate_saved(output)
    print(json.dumps({k:result[k] for k in ('status','worst_complex_error',
                     'worst_power_error','worst_energy_residual')},indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--resolutions',type=int,nargs='+',default=[40,80,160,320])
    parser.add_argument('--validate-only',action='store_true',
                        help='evaluate saved outputs without repeating simulations')
    args = parser.parse_args()
    if args.validate_only:
        validate_saved(args.output)
    else:
        run_campaign(args.output,args.resolutions)
