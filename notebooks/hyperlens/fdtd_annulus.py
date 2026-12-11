"""Bounded annular full-vector FDTD experiments using Meep's C++ engine.

Run with the separate photonics-meep or photonics-meep-mpi environment. This
driver does not approximate negative epsilon by a nondispersive constant.
Geometries are explicit nested material regions, with a finite, regularized
magnetic source. The 2D/extruded and finite-height source experiments are distinct.
"""
import argparse
import hashlib
import json
import resource
import time
from pathlib import Path
import numpy as np
from scipy.interpolate import RectBivariateSpline
import meep as mp
from materials import meep_media, constituents, provenance


def default_spec():
    return dict(a=.6,b=1.4,periods=2,rho=.45,resolution=24,courant=.35,
                pml=.8,gap=.5,after_sources=40.,frequency_width=.3,
                kind='2d',height=1.,extrusion_period=.25,delta=0.,N=2,
                polygon_vertices=256,empty=False,source_sigma=.025,
                source_extent=.1,source_zsigma=.08,source_zextent=.32,
                damping_scale=1.,symmetry=True)


def geometry(spec):
    if spec['empty']:return []
    ag,al=meep_media(mp,spec['damping_scale'])
    radii=np.linspace(spec['a'],spec['b'],2*spec['periods']+1)
    media=[mp.vacuum]+[ag if i%2==0 else al for i in range(2*spec['periods'])]
    height=spec['height'] if spec['kind']=='finite' else mp.inf
    objects=[]
    for radius,medium in reversed(list(zip(radii,media))):
        if spec['delta']==0:
            objects.append(mp.Cylinder(radius=radius,height=height,material=medium))
        else:
            angle=np.linspace(0,2*np.pi,spec['polygon_vertices'],endpoint=False)
            r=radius+spec['delta']*np.cos(spec['N']*angle)
            vertices=[mp.Vector3(float(x),float(y)) for x,y in zip(r*np.cos(angle),r*np.sin(angle))]
            objects.append(mp.Prism(vertices,height=height,material=medium,center=mp.Vector3()))
    return objects


def box_regions(center, size, dimensions, region_class):
    """Oriented closed-box flux surfaces, including finite-device end faces."""
    regions=[]
    axes=[mp.X,mp.Y] if dimensions==2 else [mp.X,mp.Y,mp.Z]
    for axis in axes:
        for sign in [-1,1]:
            c=list(center);s=list(size)
            c[axis]+=sign*s[axis]/2;s[axis]=0
            regions.append(region_class(center=mp.Vector3(*c),size=mp.Vector3(*s),
                                        direction=axis,weight=sign))
    return regions


def run_case(spec):
    spec={**default_spec(),**spec};mp.verbosity(0)
    if spec['kind'] not in {'2d','extruded','finite'}:raise ValueError('unknown dimensional control')
    if abs(spec['delta'])>=min((spec['b']-spec['a'])/(4*spec['periods']),spec['a']-spec['rho']-spec['source_extent']):
        raise ValueError('corrugation must preserve source clearance and noncrossing layers')
    finite=spec['kind']=='finite';dim=2 if spec['kind']=='2d' else 3
    length=2*(spec['b']+spec['gap']+spec['pml'])
    lz=0 if dim==2 else (spec['height']+2*(spec['gap']+spec['pml']) if finite else spec['extrusion_period'])
    pml=[mp.PML(spec['pml'])] if dim==2 or finite else [mp.PML(spec['pml'],direction=mp.X),mp.PML(spec['pml'],direction=mp.Y)]
    zsource=2*spec['source_zextent'] if finite else (lz if dim==3 else 0)
    def source_shape(point):
        # Meep passes coordinates relative to the source center to amp_func.
        value=np.exp(-(point.x**2+point.y**2)/(2*spec['source_sigma']**2))
        if finite:value*=np.exp(-point.z**2/(2*spec['source_zsigma']**2))
        return value
    source=mp.Source(mp.GaussianSource(1.,fwidth=spec['frequency_width']),mp.Hz,
                     center=mp.Vector3(spec['rho'],0,0),
                     size=mp.Vector3(2*spec['source_extent'],2*spec['source_extent'],zsource),
                     amp_func=source_shape)
    symmetries=[]
    if spec['symmetry']:
        # Magnetic Hz is axial: its scalar evenness under y reflection has
        # physical mirror eigenvalue -1. Under z reflection that eigenvalue is +1.
        symmetries=[mp.Mirror(mp.Y,phase=-1)]
        if finite:symmetries.append(mp.Mirror(mp.Z,phase=1))
    sim=mp.Simulation(cell_size=mp.Vector3(length,length,lz),dimensions=dim,
        resolution=spec['resolution'],Courant=spec['courant'],boundary_layers=pml,
        geometry=geometry(spec),sources=[source],symmetries=symmetries,
        k_point=mp.Vector3(),eps_averaging=True)
    outer_side=2*(spec['b']+.25)
    outer_size=[outer_side,outer_side,(spec['height']+.5 if finite else lz)]
    source_size=[.22,.22,(.8 if finite else lz)]
    # For a periodic extrusion, only transverse faces carry the per-period flux.
    surface_dim=3 if finite else 2
    outer_regions=box_regions([0,0,0],outer_size,surface_dim,mp.FluxRegion)
    inner_regions=box_regions([spec['rho'],0,0],source_size,surface_dim,mp.FluxRegion)
    outer=[sim.add_flux(1.,0,1,r,decimation_factor=1) for r in outer_regions]
    inner=sim.add_flux(1.,0,1,*inner_regions,decimation_factor=1)
    near=sim.add_near2far(1.,0,1,*box_regions([0,0,0],outer_size,surface_dim,mp.Near2FarRegion),decimation_factor=1)
    span=2*(spec['b']+.18)
    xy=sim.add_dft_fields([mp.Hz,mp.Ex,mp.Ey],1.,0,1,center=mp.Vector3(),size=mp.Vector3(span,span,0),decimation_factor=1)
    volume_size=mp.Vector3(2*(spec['b']+abs(spec['delta'])+.04),2*(spec['b']+abs(spec['delta'])+.04),
                          spec['height']+.08 if finite else lz)
    loss_pairs=[(mp.Ex,mp.Dx),(mp.Ey,mp.Dy)]+([(mp.Ez,mp.Dz)] if dim==3 else [])
    volume=sim.add_dft_fields([c for pair in loss_pairs for c in pair],1.,0,1,
                            center=mp.Vector3(),size=volume_size,decimation_factor=1,yee_grid=True)
    xz=None
    if finite:xz=sim.add_dft_fields([mp.Hz],1.,0,1,center=mp.Vector3(),size=mp.Vector3(span,0,spec['height']+.5),decimation_factor=1)
    start=time.perf_counter()
    sim.run(until_after_sources=spec['after_sources'])
    fields={name:sim.get_dft_array(xy,comp,0) for name,comp in [('Hz',mp.Hz),('Ex',mp.Ex),('Ey',mp.Ey)]}
    metadata=sim.get_array_metadata(dft_cell=xy)
    x,y=np.asarray(metadata.x),np.asarray(metadata.y)
    h=fields['Hz'];theta=np.linspace(-np.pi,np.pi,512,endpoint=False);radius=spec['b']+.12
    spline_r=RectBivariateSpline(x,y,h.real);spline_i=RectBivariateSpline(x,y,h.imag)
    circle=spline_r.ev(radius*np.cos(theta),radius*np.sin(theta))+1j*spline_i.ev(radius*np.cos(theta),radius*np.sin(theta))
    loss_integral=0.
    for ecomponent,dcomponent in loss_pairs:
        electric=sim.get_dft_array(volume,ecomponent,0)
        displacement=sim.get_dft_array(volume,dcomponent,0)
        density=np.imag(np.conj(electric)*displacement)
        if spec['kind']=='extruded':
            loss_integral+=float(np.sum(np.mean(density,axis=2))*lz/spec['resolution']**2)
        else:loss_integral+=float(np.sum(density)/spec['resolution']**dim)
    # Meep flux uses Re(E cross H*) without the phasor 1/2. Use the matching
    # 2*pi*f loss factor; the independent slab gate checks this normalization.
    # E and D share each component's Yee locations. This avoids multiplying a
    # centered interpolated E by an averaged scalar epsilon at a metal boundary.
    # The finite-height integration box ends in vacuum, where loss is zero.
    absorption=float(2*np.pi*loss_integral)
    faces=np.array([mp.get_fluxes(f)[0] for f in outer]);work=float(mp.get_fluxes(inner)[0])
    radiation=float(np.sum(faces))
    far_angles=np.linspace(-np.pi,np.pi,96,endpoint=False)
    far=[]
    # Equatorial pattern is a slice in 3D, not a total radiated-power integral.
    for angle in far_angles:
        far.append(sim.get_farfield(near,mp.Vector3(100*np.cos(angle),100*np.sin(angle),0)))
    far=np.asarray(far)
    arrays=dict(x=x,y=y,Hz=h,Ex=fields['Ex'],Ey=fields['Ey'],circle_theta=theta,circle_Hz=circle,
                far_angles=far_angles,far_fields=far,face_powers=faces)
    if xz is not None:
        mxz=sim.get_array_metadata(dft_cell=xz)
        arrays.update(xz_x=np.asarray(mxz.x),xz_z=np.asarray(mxz.z),xz_Hz=sim.get_dft_array(xz,mp.Hz,0))
    result=dict(status='computed_not_yet_converged',spec=spec,source_work=work,
                radiation=radiation,volume_absorption=absorption,
                energy_residual=(work-radiation-absorption)/max(abs(work),1e-300),
                end_face_power=float(np.sum(faces[4:])) if finite else 0.,
                seconds=time.perf_counter()-start,dt=sim.fields.dt,steps=sim.fields.t,
                peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
                meep_version=mp.__version__,material_provenance=provenance(),
                source_definition='regularized z-directed magnetic current; finite Gaussian in z only for finite-height cases',
                flux_convention='Meep Re(E cross H*), without phasor half',
                source_sha256={p:hashlib.sha256((Path(__file__).parent/p).read_bytes()).hexdigest() for p in ['fdtd_annulus.py','materials.py']})
    if not all(np.all(np.isfinite(v)) for v in arrays.values()) or not np.isfinite(work+absorption+radiation):
        raise FloatingPointError('nonfinite FDTD field or power')
    sim.reset_meep()
    return result,arrays


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args();spec=json.loads(args.spec.read_text())
    result,arrays=run_case(spec)
    if mp.am_master():
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.with_suffix('.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        np.savez_compressed(args.output.with_suffix('.npz'),**arrays)
        print(json.dumps({k:result[k] for k in ['seconds','source_work','radiation','volume_absorption','energy_residual','peak_rss_gib']},indent=2))


if __name__=='__main__':main()
