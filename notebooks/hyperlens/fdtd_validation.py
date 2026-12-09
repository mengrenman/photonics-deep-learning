"""Independent cylindrical controls for the annular FDTD driver."""
import json
import hashlib
from pathlib import Path
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import hankel1, jv
from layers import make_bilayer_stack, solve_layered_mode
from materials import constituents


def bounded_source_spectrum(orders, spec, quadrature=32):
    """Exact declared square support, with unit integrated source strength.

    Graf's addition theorem gives each outgoing angular coefficient. The
    bounded Gaussian is not assumed rotationally symmetric about its center.
    Normalization is common to all orders and absorbed by vacuum calibration.
    """
    nodes, weights = leggauss(quadrature)
    x, y = np.meshgrid(nodes*spec['source_extent'], nodes*spec['source_extent'], indexing='ij')
    weight = np.outer(weights, weights)*spec['source_extent']**2
    weight *= np.exp(-(x*x+y*y)/(2*spec['source_sigma']**2))
    weight /= np.sum(weight)
    radius = np.hypot(x+spec['rho'], y).ravel()
    angle = np.arctan2(y, x+spec['rho']).ravel()
    orders = np.asarray(orders)
    return (jv(abs(orders[:,None]),2*np.pi*radius)*np.exp(-1j*orders[:,None]*angle))@weight.ravel()


def compare_radial(vacuum_prefix, device_prefix, *, finite_source=False):
    """Calibrate one complex drive from vacuum, then predict device without a fit."""
    vacuum_prefix,device_prefix=Path(vacuum_prefix),Path(device_prefix)
    v=np.load(vacuum_prefix.with_suffix('.npz'));d=np.load(device_prefix.with_suffix('.npz'))
    vm=json.loads(vacuum_prefix.with_suffix('.json').read_text())
    dm=json.loads(device_prefix.with_suffix('.json').read_text())
    spec=dm['spec'];k=2*np.pi;radius=spec['b']+.12;theta=d['circle_theta']
    if spec['delta']!=0 or spec['kind']!='2d':raise ValueError('circular 2D reference required')
    for key in ['resolution','rho','source_sigma','source_extent','kind']:
        if spec[key]!=vm['spec'][key]:raise ValueError(f'vacuum calibration mismatch: {key}')
    orders=np.arange(-40,41)
    source_spectrum = bounded_source_spectrum(orders,spec) if finite_source else jv(abs(orders),k*spec['rho'])
    angular_basis=np.exp(1j*np.outer(orders,theta))
    exact_vacuum=(source_spectrum*hankel1(abs(orders),k*radius))@angular_basis
    drive=np.vdot(exact_vacuum,v['circle_Hz'])/np.vdot(exact_vacuum,exact_vacuum)
    vacuum_error=np.linalg.norm(v['circle_Hz']-drive*exact_vacuum)/np.linalg.norm(v['circle_Hz'])
    ea,eb=constituents(damping_scale=spec['damping_scale'])
    edges,eps=make_bilayer_stack(spec['a'],spec['b'],spec['periods'],ea,eb)
    modes=[solve_layered_mode(m,k,edges,eps) for m in range(41)]
    s=drive*source_spectrum
    coefficients=np.array([modes[abs(m)].source_coefficients(sj)[0] for m,sj in zip(orders,s)])
    reflected=np.array([modes[abs(m)].source_coefficients(sj)[1] for m,sj in zip(orders,s)])
    radial_h=np.array([modes[abs(m)].profile(radius)[0] for m in orders])
    exact=(coefficients*radial_h)@np.exp(1j*np.outer(orders,theta))
    complex_error=np.linalg.norm(d['circle_Hz']-exact)/np.linalg.norm(exact)
    # Native Meep flux lacks the phasor half used by the radial notebooks.
    power=2*np.pi/k*np.sum(abs(coefficients)**2*np.array([modes[abs(m)].outer_current for m in orders]))
    work=4/k*np.sum(abs(s)**2+np.real(np.conj(s)*reflected))
    return dict(vacuum_field_error=float(vacuum_error),device_field_error=float(complex_error),
                radiation_error=float(abs(dm['radiation']-power)/power),
                source_work_error=float(abs(dm['source_work']-work)/work),
                expected_radiation=float(power),expected_source_work=float(work),
                complex_drive=[float(drive.real),float(drive.imag)],resolution=spec['resolution'],
                energy_residual=dm['energy_residual'],
                source_reference='bounded Gaussian quadrature' if finite_source else 'point-Hankel approximation',
                source_quadrature_difference=float(np.max(abs(source_spectrum-bounded_source_spectrum(orders,spec,48)))/np.max(abs(source_spectrum))) if finite_source else None,
                source_sha256={name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
                               for name in ('fdtd_validation.py','layers.py','materials.py')}),dict(theta=theta,reference=exact,fdtd=d['circle_Hz'])
