"""Periodic 3D HCurl control with an independently matched 2D source spectrum.

The C++ NGSolve engine discretizes a full three-component H field on tetrahedra.
Only the geometry, source, and Bloch phase are axially invariant; the FE unknown
is not reduced to H_z. Periodic top/bottom faces must have actual mesh node
identifications. The PML is radial in xy and identity in z.

Conventions: exp(-i omega t), curl(eps^-1 curl H)-k^2 H=i k M,
E/Z0=i curl H/(k eps), source work=-Re integral(M.H*)/2.
For a z-independent M_z, S_m=-k/4 integral M_z J_|m|(k rho) exp(-im phi)dA
multiplies the outgoing core Hankel function. This finite source is matched
exactly by quadrature, without a point-source amplitude fit.

APIs follow installed NGSolve 6.2.2608 and official documentation:
https://docu.ngsolve.org/latest/how_to/periodic.html
https://docu.ngsolve.org/latest/how_to/pml.html
"""

import argparse
import hashlib
import json
from pathlib import Path
import resource
import time

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import hankel1, h1vp, jv
import ngsolve as ng
from netgen.occ import Cylinder, Box, Glue, OCCGeometry, Pnt, Z, Y, Translation, IdentificationType

from materials import constituents, provenance
from layers import make_bilayer_stack, solve_layered_mode

SOURCE_HASHES={n:hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest()
               for n in ('fem3d_extruded.py','layers.py','materials.py')}


def default_spec():
    return dict(a=.6,b=1.4,periods=2,period_height=.6,rho=.45,frequency=1.,
                source_sigma=.025,source_extent=.1,source_h=.05,
                maxh=.25,layer_h=.25,order=2,curve_order=4,
                pml_start=1.9,pml_thickness=.8,pml_alpha=1.5,
                empty=True,quadrature_order=12,source_quadrature=32,source_cutoff=28,
                threads=2,max_dofs=180000,memory_limit_gib=8.,mirror_y=True,
                observation_radius=1.6,observation_angles=128,surface_zorder=12,
                condense=True,compare_cpp=False,damping_scale=1.,pml_implementation='tensor')


def source_spectrum(spec, order=None):
    """Independent Gaussian-box quadrature for the actual magnetic current."""
    t,w=leggauss(order or spec['source_quadrature'])
    e=spec['source_extent']; s=spec['source_sigma']; k=2*np.pi*spec['frequency']
    xx,yy=np.meshgrid(spec['rho']+e*t,e*t,indexing='ij')
    weights=np.outer(w,w)*e*e*np.exp(-((xx-spec['rho'])**2+yy**2)/(2*s*s))
    radius=np.hypot(xx,yy).ravel(); angle=np.arctan2(yy,xx).ravel()
    orders=np.arange(-spec['source_cutoff'],spec['source_cutoff']+1)
    coefficients=-k/4*np.sum(jv(abs(orders[:,None]),k*radius)*
                            np.exp(-1j*orders[:,None]*angle)*weights.ravel(),axis=1)
    return orders,coefficients


def reference(spec,orders,source,phi):
    """Outgoing fields and actual source/outgoing/Joule powers from radial ODEs."""
    k=2*np.pi*spec['frequency']; a,b=spec['a'],spec['b']; radius=spec['observation_radius']
    edges,eps=make_bilayer_stack(a,b,spec['periods'],*constituents(spec['frequency'],spec['damping_scale']))
    hz=np.empty(len(orders),complex); er=hz.copy(); ep=hz.copy()
    source_work=0.; output=0.; loss=0.
    for index,(m,s) in enumerate(zip(orders,source)):
        if spec['empty']:
            hz[index]=s*hankel1(abs(m),k*radius)
            er[index]=-m/(k*radius)*hz[index]
            ep[index]=-1j*s*h1vp(abs(m),k*radius)
            source_work+=2/k*abs(s)**2;output+=2/k*abs(s)**2
        else:
            mode=solve_layered_mode(int(m),k,edges,eps,rtol=2e-11,atol=2e-13)
            c,regular=mode.source_coefficients(s)
            hz[index],er[index],ep[index]=[complex(c*x) for x in mode.fields(radius)]
            budget=mode.power_balance(c)
            source_work+=2/k*(abs(s)**2+np.real(s*np.conj(regular)))
            output+=budget['output_power'];loss+=budget['absorbed_power']
    phases=np.exp(1j*orders[:,None]*phi)
    return (hz@phases,er@phases,ep@phases),dict(source_work=float(source_work),output_power=float(output),absorbed_power=float(loss))


def make_mesh(spec):
    """Pair final OCC faces individually; verify actual periodic mesh links.

    Identifying a list of multiple faces at once lost the identifications in
    the first pilot. Individual translated face pairs preserve them after Glue.
    """
    h=spec['period_height'];lo=-h/2;outer_radius=spec['pml_start']+spec['pml_thickness']
    def cylinder(radius):return Cylinder(Pnt(0,0,lo),Z,float(radius),h)
    outer=cylinder(outer_radius);outer.faces.name='outer';inner=cylinder(spec['pml_start'])
    source=Box(Pnt(spec['rho']-spec['source_extent'],-spec['source_extent'],lo),
               Pnt(spec['rho']+spec['source_extent'],spec['source_extent'],h/2))
    if spec['mirror_y']:
        half=Box(Pnt(-outer_radius,0,lo),Pnt(outer_radius,outer_radius,h/2))
        half.faces.Min(Y).name='sym_y'
        outer=outer*half;inner=inner*half;source=source*half
    source.mat('source');source.maxh=spec['source_h'];regions=[]
    if not spec['empty']:
        cylinders=[cylinder(r) for r in np.linspace(spec['a'],spec['b'],2*spec['periods']+1)]
        if spec['mirror_y']:cylinders=[c*half for c in cylinders]
        device=cylinders[-1]-cylinders[0];air=inner-device-source
        for index in range(2*spec['periods']):
            layer=cylinders[index+1]-cylinders[index]
            layer.mat(f"{'silver' if index%2==0 else 'alumina'}_{index}")
            layer.maxh=spec['layer_h'];regions.append(layer)
    else:air=inner-source
    air.mat('air');pml=outer-inner;pml.mat('pml');shape=Glue([source,air,*regions,pml])
    # OCC directional selectors have a geometric comparison tolerance. A
    # threshold only 1e-8 from a cap can select no faces; use a clear margin.
    top=list(shape.faces[Z>h/2-1e-5]);bottom=list(shape.faces[Z<lo+1e-5])
    if not top or len(top)!=len(bottom):raise RuntimeError('Periodic face counts are empty or differ')
    for index,face in enumerate(top):
        target=min(bottom,key=lambda other:np.linalg.norm(np.array(tuple(face.center))[:2]-np.array(tuple(other.center))[:2])+abs(face.mass-other.mass))
        if abs(face.mass-target.mass)>1e-9:raise RuntimeError('Periodic face areas differ')
        face.name='period_top';target.name='period_bottom'
        face.Identify(target,f'zperiodic{index}',IdentificationType.PERIODIC,Translation((0,0,-h)))
        bottom.remove(target)
    mesh=ng.Mesh(OCCGeometry(shape).GenerateMesh(maxh=spec['maxh'],curvaturesafety=1.5))
    if not mesh.ngmesh.GetIdentifications():
        raise RuntimeError('Periodic mesh has no identified nodes; stop before solving')
    mesh.Curve(spec['curve_order'])
    pml_map=ng.pml.Compound(
        ng.pml.Radial((0,0),rad=spec['pml_start'],alpha=1j*spec['pml_alpha']),
        ng.pml.Cartesian((lo,),(h/2,),alpha=0j),dims1=(1,2),dims2=(3,))
    if spec['pml_implementation']=='mapped':mesh.SetPML(pml_map,'pml')
    elif spec['pml_implementation']!='tensor':raise ValueError('PML implementation is mapped or tensor')
    return mesh


def sample(field,mesh,points,kind,mirror):
    points=np.asarray(points,float);mapped=points.copy()
    if mirror:mapped[:,1]=np.maximum(abs(mapped[:,1]),1e-12)
    values=np.asarray(field(mesh(mapped[:,0],mapped[:,1],mapped[:,2])),complex)
    if mirror:
        sign=np.where(points[:,1]<0,-1.,1.)
        parity=np.column_stack((np.ones_like(sign),sign,np.ones_like(sign))) if kind=='H' else np.column_stack((sign,np.ones_like(sign),sign))
        values*=parity
    return values


def run_case(spec):
    spec={**default_spec(),**spec}
    if spec['maxh']>=spec['period_height']/2:
        raise ValueError('Periodic direction requires more than one element')
    if np.hypot(spec['rho']+spec['source_extent'],spec['source_extent'])>=spec['a']:
        raise ValueError('Source box must lie strictly inside the vacuum core')
    if not spec['b']<spec['observation_radius']<spec['pml_start']:
        raise ValueError('Observation circle must be in physical vacuum')
    ng.SetNumThreads(spec['threads']);begin=time.perf_counter()
    mesh=make_mesh(spec);mesh_seconds=time.perf_counter()-begin
    fes=ng.Periodic(ng.HCurl(mesh,order=spec['order'],complex=True,dirichlet='outer'))
    if fes.ndof>spec['max_dofs']:
        raise MemoryError(f'{fes.ndof} degrees of freedom exceed cap {spec["max_dofs"]}')
    silver,alumina=map(complex,constituents(spec['frequency'],spec['damping_scale']))
    eps=mesh.MaterialCF({n:silver if n.startswith('silver') else alumina
                        for n in mesh.GetMaterials() if n.startswith(('silver','alumina'))},default=1.)
    gaussian=ng.exp(-((ng.x-spec['rho'])**2+ng.y**2)/(2*spec['source_sigma']**2))
    current=mesh.MaterialCF({'source':ng.CF((0,0,gaussian))},default=ng.CF((0,0,0)))
    k=2*np.pi*spec['frequency'];u,v=fes.TnT()
    form=ng.BilinearForm(fes,symmetric=True,condense=spec['condense'])
    if spec['pml_implementation']=='mapped':
        form+=(ng.curl(u)*ng.curl(v)/eps-k*k*u*v)*ng.dx
    else:
        # Independent transformation-optics realization of the same stretch.
        r=ng.sqrt(ng.x**2+ng.y**2);c=ng.x/r;s=ng.y/r
        sr=1+1j*spec['pml_alpha'];sp=1+1j*spec['pml_alpha']*(1-spec['pml_start']/r)
        def tensor(ar,ap,az):
            return ng.CF((ar*c*c+ap*s*s,(ar-ap)*c*s,0,
                          (ar-ap)*c*s,ar*s*s+ap*c*c,0,0,0,az),dims=(3,3))
        identity=ng.CF((1,0,0,0,1,0,0,0,1),dims=(3,3))
        mu=mesh.MaterialCF({'pml':tensor(sp/sr,sr/sp,sr*sp)},default=identity)
        inv=mesh.MaterialCF({'pml':tensor(sr/sp,sp/sr,1/(sr*sp))},default=identity)
        form+=((inv*ng.curl(u))*ng.curl(v)/eps-k*k*(mu*u)*v)*ng.dx
    rhs=ng.LinearForm(fes);rhs+=1j*k*current*v*ng.dx(bonus_intorder=spec['quadrature_order'])
    started=time.perf_counter()
    with ng.TaskManager():form.Assemble();rhs.Assemble()
    assembly_seconds=time.perf_counter()-started;started=time.perf_counter()
    magnetic=ng.GridFunction(fes)
    if spec['condense']:
        solved_rhs=rhs.vec.CreateVector();solved_rhs.data=rhs.vec+form.harmonic_extension_trans*rhs.vec
        magnetic.vec.data=form.mat.Inverse(fes.FreeDofs(coupling=True),inverse='umfpack')*solved_rhs
        magnetic.vec.data+=form.harmonic_extension*magnetic.vec+form.inner_solve*rhs.vec
    else:
        solved_rhs=rhs.vec
        magnetic.vec.data=form.mat.Inverse(fes.FreeDofs(),inverse='umfpack')*rhs.vec
    solve_seconds=time.perf_counter()-started
    residual=rhs.vec.CreateVector();residual.data=form.mat*magnetic.vec-solved_rhs
    free=np.asarray(fes.FreeDofs(coupling=spec['condense']),bool)
    linear_residual=float(np.linalg.norm(residual.FV().NumPy()[free])/np.linalg.norm(solved_rhs.FV().NumPy()[free]))
    electric=1j/(k*eps)*ng.curl(magnetic);mult=2 if spec['mirror_y'] else 1;h=spec['period_height']
    source_work=float(-.5*mult/h*ng.Integrate((current*ng.Conj(magnetic)).real,mesh,order=spec['quadrature_order']))
    absorption=float(.5*k*mult/h*ng.Integrate(eps.imag*(electric*ng.Conj(electric)).real,mesh,
                    definedon=mesh.Materials('silver_.*|alumina_.*'),order=spec['quadrature_order'])) if not spec['empty'] else 0.
    phi=np.linspace(.013,2*np.pi+.013,spec['observation_angles'],endpoint=False)
    z,wz=leggauss(spec['surface_zorder']);z*=h/2;wz/=2
    radius=spec['observation_radius'];cp,sp=np.cos(phi),np.sin(phi)
    points=np.column_stack((np.tile(radius*cp,len(z)),np.tile(radius*sp,len(z)),np.repeat(z,len(phi))))
    ef=sample(electric,mesh,points,'E',spec['mirror_y']).reshape(len(z),len(phi),3)
    hf=sample(magnetic,mesh,points,'H',spec['mirror_y']).reshape(len(z),len(phi),3)
    er=ef[:,:,0]*cp+ef[:,:,1]*sp;ep=-ef[:,:,0]*sp+ef[:,:,1]*cp
    poynting=.5*np.real(np.cross(ef,np.conj(hf)))
    radial_flux=poynting[:,:,0]*cp+poynting[:,:,1]*sp
    radiation=float(np.sum(wz[:,None]*radial_flux)*radius*2*np.pi/len(phi))
    actual=(np.sum(wz[:,None]*hf[:,:,2],axis=0),np.sum(wz[:,None]*er,axis=0),np.sum(wz[:,None]*ep,axis=0))
    orders,source=source_spectrum(spec);_,source_refined=source_spectrum(spec,order=spec['source_quadrature']+12)
    exact,budget=reference(spec,orders,source_refined,phi)
    component_errors=[float(np.linalg.norm(x-y)/np.linalg.norm(y)) for x,y in zip(actual,exact)]
    surface_errors=[float(np.sqrt(np.sum(wz[:,None]*abs(x-y)**2)/np.sum(abs(y)**2)))
                    for x,y in zip((hf[:,:,2],er,ep),exact)]
    axial_variation=float(max(np.linalg.norm(hf[:,:,2]-actual[0])/np.linalg.norm(hf[:,:,2]),
                              np.linalg.norm(er-actual[1])/np.linalg.norm(er),np.linalg.norm(ep-actual[2])/np.linalg.norm(ep)))
    arrays=dict(phi=phi,z=z,z_weights=wz,H=hf,E=ef,orders=orders,source=source_refined,
                averaged_Hz=actual[0],averaged_Er=actual[1],averaged_Ephi=actual[2],
                reference_Hz=exact[0],reference_Er=exact[1],reference_Ephi=exact[2])
    result=dict(schema='hyperlens-fem3d-extruded-v1',status='computed_not_yet_converged',spec=spec,
                ndof=fes.ndof,elements=mesh.ne,periodic_identifications=len(mesh.ngmesh.GetIdentifications()),
                material_names=list(mesh.GetMaterials()),mesh_seconds=mesh_seconds,assembly_seconds=assembly_seconds,
                solve_seconds=solve_seconds,total_seconds=time.perf_counter()-begin,
                peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
                linear_residual=linear_residual,source_work=source_work,output_power=radiation,absorbed_power=absorption,
                reference_power=budget,component_relative_error=component_errors,axial_variation=axial_variation,
                full_surface_component_relative_error=surface_errors,
                forbidden_vector_fraction=float(max(np.linalg.norm(hf[:,:,:2])/np.linalg.norm(hf[:,:,2]),np.linalg.norm(ef[:,:,2])/np.linalg.norm(ef[:,:,:2]))),
                energy_residual=abs(source_work-radiation-absorption)/abs(source_work),
                source_quadrature_change=float(np.max(abs(source-source_refined))/np.max(abs(source_refined))),
                ngsolve_version=ng.__version__,material_provenance=provenance(),
                source_hashes=SOURCE_HASHES)
    result['power_relative_error']={name:abs(result[name]-budget[name])/max(abs(budget[name]),1e-300)
                                    for name in ('source_work','output_power','absorbed_power')}
    if spec['compare_cpp']:
        from fem import Region,solve_fem
        edges,epsilon=make_bilayer_stack(spec['a'],spec['b'],spec['periods'],silver,alumina)
        cpp=solve_fem(edges,[Region(1 if spec['empty'] else e,elements=32) for e in epsilon],orders,source_refined,
                      inner_radius=.58,outer_radius=1.6,angular_elements=192,buffer_elements=(12,32))
        actual_cpp=cpp.fields(radius+1e-8,phi)
        exact_cpp,_=reference({**spec,'observation_radius':radius+1e-8},orders,source_refined,phi)
        arrays.update(cpp_Hz=actual_cpp[0],cpp_Er=actual_cpp[1],cpp_Ephi=actual_cpp[2])
        result['cpp_radial_component_error']=[float(np.linalg.norm(x-y)/np.linalg.norm(y)) for x,y in zip(actual_cpp,exact_cpp)]
        result['cpp_source_work']=float(cpp.input_power[0]);result['cpp_output_power']=float(cpp.output_power[0])
        result['cpp_absorbed_power']=float(cpp.absorbed_power[0])
    return result,arrays


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args();spec={**default_spec(),**json.loads(args.spec.read_text())}
    if args.output.with_suffix('.npz').exists() or args.output.with_suffix('.json').exists():
        raise FileExistsError('Preserve previous results; choose a new output stem')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    ceiling=int(spec['memory_limit_gib']*2**30);resource.setrlimit(resource.RLIMIT_AS,(ceiling,ceiling))
    started=time.perf_counter()
    try:
        result,arrays=run_case(spec)
        np.savez_compressed(args.output.with_suffix('.npz'),**arrays)
        args.output.with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps({k:result[k] for k in ('ndof','total_seconds','peak_rss_gib','component_relative_error',
                    'power_relative_error','axial_variation','energy_residual')},indent=2),flush=True)
    except Exception as error:
        args.output.with_suffix('.failure.json').write_text(json.dumps(dict(spec=spec,error=repr(error),elapsed_seconds=time.perf_counter()-started,source_hashes=SOURCE_HASHES),indent=2)+'\n')
        raise


if __name__=='__main__':main()
