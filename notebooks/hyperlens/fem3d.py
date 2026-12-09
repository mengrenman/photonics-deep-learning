"""Conforming curved-interface 3D Maxwell pilot using NGSolve's C++ engine.

The isolated environment is ~/.venvs/photonics-fem3d. Unknown H belongs to
complex HCurl; all gradient functions are retained. With exp(-i omega t),
curl(eps^-1 curl H)-k^2 H = i k M and E/Z0 = i curl H/(k eps).
M is a fixed, bounded Gaussian z-directed magnetic current. Geometry changes
do not renormalize it. Constituent values come from the same causal material
model as FDTD, evaluated at the specified monochromatic frequency.

The vacuum reference integrates the outgoing dyadic Green function only at
points outside the source support. Its singular interior/contact term is
therefore never approximated by ordinary quadrature.
"""
import argparse
import hashlib
import json
import math
import resource
import time
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
import ngsolve as ng
from netgen.occ import (Sphere, Cylinder, Box, Glue, OCCGeometry, Pnt, Vec,
                       Wire, Face, SplineInterpolation, Y, Z)

from materials import constituents, provenance

SOURCE_HASHES={p:hashlib.sha256((Path(__file__).parent/p).read_bytes()).hexdigest()
               for p in ('fem3d.py','materials.py')}


def default_spec():
    return dict(a=.6,b=1.4,periods=2,height=1.,rho=.45,frequency=1.,
                source_sigma=.025,source_zsigma=.08,source_extent=.1,
                source_zextent=.32,maxh=.65,layer_h=.3,source_h=.045,
                order=1,curve_order=3,gap=.5,pml=.6,pml_alpha=1.,
                empty=True,quadrature_order=12,surface_order=12,
                surface_angles=48,threads=2,max_dofs=150000,
                damping_scale=1.,memory_limit_gib=8.,mirror_symmetry=True,
                plot_points=201,condense=True,surface_refinement_factor=2,
                second_surface_clearance=.25,delta=0.,N=2,corrugation_knots=128,
                mesh_only=False,save_solution=True,end_edge_h=None)


def archive_paths(stem):
    stem=Path(stem)
    return dict(mesh=stem.with_name(stem.name+'.mesh.vol.gz'),
                field=stem.with_name(stem.name+'.field.sol'),
                metadata=stem.with_name(stem.name+'.solution.json'))


def material_epsilon(mesh,spec):
    epsilon_ag,epsilon_al=map(complex,constituents(spec['frequency'],spec['damping_scale']))
    return mesh.MaterialCF({name:(epsilon_ag if name.startswith('silver') else epsilon_al)
                            for name in mesh.GetMaterials() if name.startswith(('silver','alumina'))},default=1.)


def save_solution_archive(mesh,fes,magnetic,spec,stem):
    """Preserve the curved mesh and full complex coefficients for resampling.

    Netgen's native mesh includes curved geometry. Its text serialization can
    perturb sampled fields at approximately1e-8 in the separate round-trip
    control; bitwise geometric equality is not claimed. PML transformations
    and HCurl flags are reconstructed explicitly when loading.
    """
    paths=archive_paths(stem)
    if any(path.exists() for path in paths.values()):
        raise FileExistsError('Preserve existing solution archives; choose a new output stem')
    paths['metadata'].parent.mkdir(parents=True,exist_ok=True)
    mesh.ngmesh.Save(str(paths['mesh']))
    magnetic.Save(str(paths['field']))
    metadata=dict(schema='hyperlens-fem3d-solution-v1',spec=spec,
        ngsolve_version=ng.__version__,ndof=int(fes.ndof),elements=int(mesh.ne),
        materials=list(mesh.GetMaterials()),boundaries=list(mesh.GetBoundaries()),
        source_sha256=SOURCE_HASHES,
        files={name:dict(name=paths[name].name,size_bytes=paths[name].stat().st_size,
                        sha256=hashlib.sha256(paths[name].read_bytes()).hexdigest())
               for name in ('mesh','field')},
        reconstruction='Load the curved native Netgen mesh without remeshing or re-curving; '
                       'reapply the spherical radial PML; recreate complex HCurl with the same '
                       'order, all gradients, and outer/sym_z essential boundaries; load full '
                       'coefficients; derive E/Z0=i curl(H)/(k eps).',
        scope='Stored numerical solution; resampling does not improve its discretization accuracy.')
    with paths['metadata'].open('x') as stream:
        json.dump(metadata,stream,indent=2,allow_nan=False);stream.write('\n')
    return dict(metadata_path=str(paths['metadata']),
                metadata_sha256=hashlib.sha256(paths['metadata'].read_bytes()).hexdigest(),
                files=metadata['files'])


def load_solution_archive(metadata_path):
    """Load a trusted local numerical archive without rerunning its solve."""
    metadata_path=Path(metadata_path)
    metadata=json.loads(metadata_path.read_text())
    if metadata['schema']!='hyperlens-fem3d-solution-v1':
        raise ValueError('Unrecognized solution archive schema')
    if metadata['ngsolve_version']!=ng.__version__:
        raise RuntimeError('Use the recorded NGSolve version for solution reconstruction')
    if metadata['source_sha256']['materials.py']!=SOURCE_HASHES['materials.py']:
        raise RuntimeError('Material implementation differs from the saved solution')
    for entry in metadata['files'].values():
        path=metadata_path.parent/entry['name']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=entry['sha256']:
            raise ValueError(f'Solution archive hash mismatch: {path}')
    spec=metadata['spec']
    mesh=ng.Mesh(str(metadata_path.parent/metadata['files']['mesh']['name']))
    pml_start=np.hypot(spec['b'],spec['height']/2)+spec['gap']
    mesh.SetPML(ng.pml.Radial(origin=(0,0,0),rad=pml_start,
                             alpha=1j*spec['pml_alpha']),'pml')
    boundary='outer|sym_z' if spec['mirror_symmetry'] else 'outer'
    fes=ng.HCurl(mesh,order=spec['order'],complex=True,dirichlet=boundary)
    if (fes.ndof!=metadata['ndof'] or mesh.ne!=metadata['elements'] or
        list(mesh.GetMaterials())!=metadata['materials'] or
        list(mesh.GetBoundaries())!=metadata['boundaries']):
        raise RuntimeError('Reconstructed mesh or HCurl space differs from the saved solution')
    magnetic=ng.GridFunction(fes)
    magnetic.Load(str(metadata_path.parent/metadata['files']['field']['name']))
    epsilon=material_epsilon(mesh,spec)
    electric=1j/(2*np.pi*spec['frequency']*epsilon)*ng.curl(magnetic)
    return dict(mesh=mesh,fes=fes,magnetic=magnetic,electric=electric,
                epsilon=epsilon,spec=spec,metadata=metadata)


def source_integral(spec):
    s,sz=spec['source_sigma'],spec['source_zsigma']
    return ((2*np.pi)**1.5*s*s*sz*
            math.erf(spec['source_extent']/(np.sqrt(2)*s))**2*
            math.erf(spec['source_zextent']/(np.sqrt(2)*sz)))


def corrugated_prism(radius,height,delta,number,knots):
    """Periodic smooth spline approximation to r=radius+delta*cos(number*phi).

    A single shared solid is created at every interface, then reused in both
    adjacent layers. This preserves conforming material boundaries. The spline
    knot count and FE curved-geometry order are separate refinement parameters.
    """
    if delta==0:
        return Cylinder(Pnt(0,0,-height/2),Z,float(radius),height),None
    phi=np.linspace(0,2*np.pi,knots,endpoint=False)
    r=radius+delta*np.cos(number*phi)
    edge=SplineInterpolation([Pnt(float(x),float(y),-height/2)
        for x,y in zip(r*np.cos(phi),r*np.sin(phi))],periodic=True)
    solid=Face(Wire([edge])).Extrude(Vec(0,0,height))
    return solid,edge


def corrugation_shape_errors(spec,samples=4001):
    """Independent radial-distance check against the prescribed polar curve."""
    rows=[]
    for radius in np.linspace(spec['a'],spec['b'],2*spec['periods']+1):
        _,edge=corrugated_prism(radius,spec['height'],spec['delta'],spec['N'],
                                spec['corrugation_knots'])
        if edge is None:
            error=0.
        else:
            points=np.array([tuple(edge.Value(t)) for t in
                             np.linspace(*edge.parameter_interval,samples)])
            phi=np.arctan2(points[:,1],points[:,0])
            target=radius+spec['delta']*np.cos(spec['N']*phi)
            error=float(np.max(abs(np.hypot(points[:,0],points[:,1])-target)))
        rows.append(dict(mean_radius=float(radius),maximum_radial_error=error))
    return rows


def make_mesh(spec):
    """Disjoint OCC volumes share conforming, high-order curved interfaces."""
    a,b,h=spec['a'],spec['b'],spec['height']
    inner_radius=np.hypot(b,h/2)+spec['gap']
    outer=Sphere(Pnt(0,0,0),inner_radius+spec['pml'])
    outer.faces.name='outer'
    inner=Sphere(Pnt(0,0,0),inner_radius)
    inner.faces.name='pml_interface'
    source=Box(Pnt(spec['rho']-spec['source_extent'],-spec['source_extent'],-spec['source_zextent']),
               Pnt(spec['rho']+spec['source_extent'],spec['source_extent'],spec['source_zextent']))
    if spec['mirror_symmetry']:
        radius=inner_radius+spec['pml']
        quarter=Box(Pnt(-radius,0,0),Pnt(radius,radius,radius))
        quarter.faces.Min(Y).name='sym_y'
        quarter.faces.Min(Z).name='sym_z'
        outer=outer*quarter;inner=inner*quarter;source=source*quarter
    source.mat('source');source.maxh=spec['source_h']
    regions=[]
    if not spec['empty']:
        radii=np.linspace(a,b,2*spec['periods']+1)
        cylinders=[corrugated_prism(r,h,spec['delta'],spec['N'],spec['corrugation_knots'])[0]
                   for r in radii]
        if spec['mirror_symmetry']:
            cylinders=[c*quarter for c in cylinders]
        device=cylinders[-1]-cylinders[0]
        air=inner-device-source
        for index in range(len(radii)-1):
            layer=cylinders[index+1]-cylinders[index]
            layer.mat(f"{'silver' if index%2==0 else 'alumina'}_{index}")
            layer.maxh=spec['layer_h']
            regions.append(layer)
    else:
        air=inner-source
    air.mat('air')
    absorber=outer-inner;absorber.mat('pml')
    shape=Glue([air,source,*regions,absorber])
    if not spec['empty'] and spec.get('end_edge_h') is not None:
        # These are physical material end edges, including their intersections
        # with the mirror planes. Geometry and source parameters are unchanged.
        selected=0
        for edge in shape.edges:
            vertices=np.array([tuple(vertex.p) for vertex in edge.vertices])
            if (len(vertices)>0 and abs(abs(edge.center[2])-h/2)<1e-8 and
                np.all(abs(abs(vertices[:,2])-h/2)<1e-8) and
                np.all(np.hypot(vertices[:,0],vertices[:,1])>=a-abs(spec['delta'])-1e-8) and
                np.all(np.hypot(vertices[:,0],vertices[:,1])<=b+abs(spec['delta'])+1e-8)):
                edge.maxh=float(spec['end_edge_h'])
                selected+=1
        if not selected:
            raise RuntimeError('No physical material end edges selected for local refinement')
    mesh=ng.Mesh(OCCGeometry(shape).GenerateMesh(maxh=spec['maxh'],curvaturesafety=1.5))
    mesh.Curve(spec['curve_order'])
    mesh.SetPML(ng.pml.Radial(origin=(0,0,0),rad=inner_radius,
                             alpha=1j*spec['pml_alpha']),'pml')
    return mesh,inner_radius


def end_edge_segment_summary(mesh,spec):
    """Measure actual linear mesh-edge chords on the physical material ends."""
    if spec['empty']:
        return dict(count=0)
    coordinates=np.array([tuple(point.p) for point in mesh.ngmesh.Points()])
    lengths=[];interface_lengths=[]
    for edge in mesh.ngmesh.Elements1D():
        vertices=coordinates[[vertex.nr-1 for vertex in edge.vertices]]
        radius=np.hypot(vertices[:,0],vertices[:,1])
        if (len(vertices)>=2 and np.all(abs(abs(vertices[:,2])-spec['height']/2)<1e-8) and
            np.all(radius>=spec['a']-abs(spec['delta'])-1e-8) and
            np.all(radius<=spec['b']+abs(spec['delta'])+1e-8)):
            length=np.linalg.norm(vertices[1]-vertices[0])
            lengths.append(length)
            # Straight radial edges in a mirror plane are not physical
            # circular/corrugated material-interface end rims.
            cross=vertices[0,0]*vertices[1,1]-vertices[0,1]*vertices[1,0]
            if abs(cross)>1e-10:
                interface_lengths.append(length)
    if not lengths:
        raise RuntimeError('No physical material end-edge segments found in the mesh')
    return dict(count=len(lengths),minimum=float(np.min(lengths)),
                maximum=float(np.max(lengths)),median=float(np.median(lengths)),
                requested_maxh=spec.get('end_edge_h'),
                interface_rim_count=len(interface_lengths),
                maximum_interface_rim_chord=float(np.max(interface_lengths)))


def sample(cf,mesh,points,*,kind='H',mirror_symmetry=False):
    points=np.asarray(points,dtype=float)
    mapped=points.copy()
    if mirror_symmetry:
        mapped[:,1:]=np.maximum(abs(mapped[:,1:]),1e-12)
    values=np.asarray(cf(mesh(mapped[:,0],mapped[:,1],mapped[:,2])),dtype=complex)
    if mirror_symmetry:
        sy=np.where(points[:,1]<0,-1.,1.)
        sz=np.where(points[:,2]<0,-1.,1.)
        parity=np.column_stack((sz,sy*sz,np.ones_like(sy))) if kind=='H' else np.column_stack((sy,np.ones_like(sy),sy*sz))
        values*=parity
    return values


def vacuum_reference(points,spec,order=20):
    """Independent tensor-product Gauss integral outside the bounded source."""
    points=np.asarray(points,dtype=float)
    extent=np.array([spec['source_extent'],spec['source_extent'],spec['source_zextent']])
    center=np.array([spec['rho'],0.,0.])
    if np.any(np.all(abs(points-center)<=extent,axis=1)):
        raise ValueError('Green reference requires observation outside source support')
    t,w=leggauss(order)
    coordinates=np.stack(np.meshgrid(*(t*e for e in extent),indexing='ij'),axis=-1).reshape(-1,3)
    weights=np.prod(np.stack(np.meshgrid(*(w*e for e in extent),indexing='ij'),axis=-1),axis=-1).ravel()
    sigma=np.array([spec['source_sigma'],spec['source_sigma'],spec['source_zsigma']])
    weights*=np.exp(-.5*np.sum((coordinates/sigma)**2,axis=1))
    source_points=coordinates+center
    k=2*np.pi*spec['frequency']
    electric=np.zeros((len(points),3),dtype=complex)
    magnetic=np.zeros_like(electric)
    ez=np.array([0.,0.,1.])
    for first in range(0,len(points),16):
        delta=points[first:first+16,None,:]-source_points[None,:,:]
        radius=np.linalg.norm(delta,axis=-1)
        normal=delta/radius[...,None]
        green=np.exp(1j*k*radius)/(4*np.pi*radius)
        aa=1+1j/(k*radius)-1/(k*radius)**2
        bb=-1-3j/(k*radius)+3/(k*radius)**2
        hh=1j*k*green[...,None]*(aa[...,None]*ez+bb[...,None]*normal*normal[...,2,None])
        ee=-green[...,None]*(1j*k-1/radius)[...,None]*np.cross(normal,ez)
        magnetic[first:first+16]=np.einsum('bni,n->bi',hh,weights)
        electric[first:first+16]=np.einsum('bni,n->bi',ee,weights)
    return electric,magnetic


def cylinder_quadrature(radius,halfheight,order,angles):
    """Closed cylindrical surface in vacuum; side, bottom, and top separately."""
    nodes,weights=leggauss(order)
    phi=np.linspace(0,2*np.pi,angles,endpoint=False)
    cp,sp=np.cos(phi),np.sin(phi)
    z=halfheight*nodes
    side=np.column_stack((np.tile(radius*cp,order),np.tile(radius*sp,order),np.repeat(z,angles)))
    normals=np.column_stack((np.tile(cp,order),np.tile(sp,order),np.zeros(order*angles)))
    side_weights=np.repeat(weights*halfheight,angles)*radius*2*np.pi/angles
    radial=radius*(nodes+1)/2
    disk=np.column_stack((np.repeat(radial,angles)*np.tile(cp,order),
                          np.repeat(radial,angles)*np.tile(sp,order),np.zeros(order*angles)))
    disk_weights=np.repeat(weights*radius/2*radial,angles)*2*np.pi/angles
    points=[side];normal_list=[normals];weight_list=[side_weights]
    for sign in (-1,1):
        q=disk.copy();q[:,2]=sign*halfheight
        n=np.zeros_like(q);n[:,2]=sign
        points.append(q);normal_list.append(n);weight_list.append(disk_weights)
    return np.concatenate(points),np.concatenate(normal_list),np.concatenate(weight_list)


def vacuum_radiated_power(spec,order=32,angles=64):
    """Independent exact-source far-field Fourier integral over solid angle."""
    u,wu=leggauss(order)
    phi=np.linspace(0,2*np.pi,angles,endpoint=False)
    normals=np.column_stack((np.repeat(np.sqrt(1-u*u),angles)*np.tile(np.cos(phi),order),
                             np.repeat(np.sqrt(1-u*u),angles)*np.tile(np.sin(phi),order),
                             np.repeat(u,angles)))
    t,w=leggauss(32)
    transform=np.ones(len(normals),dtype=complex)
    k=2*np.pi*spec['frequency']
    for axis,(extent,sigma) in enumerate(zip(
        [spec['source_extent']]*2+[spec['source_zextent']],
        [spec['source_sigma']]*2+[spec['source_zsigma']])):
        coordinate=t*extent
        weights=w*extent*np.exp(-.5*(coordinate/sigma)**2)
        transform*=np.exp(-1j*k*normals[:,axis,None]*coordinate)@weights
    density=k*k/(32*np.pi*np.pi)*abs(transform)**2*(1-normals[:,2]**2)
    return float(np.sum(density*np.repeat(wu,angles))*2*np.pi/angles)


def run_case(spec,artifact_stem=None):
    spec={**default_spec(),**spec}
    if not(0<spec['a']<spec['b'] and spec['height']>2*spec['source_zextent']):
        raise ValueError('invalid annulus or source extending beyond device height')
    if spec['N']<1 or int(spec['N'])!=spec['N'] or spec['corrugation_knots']<16:
        raise ValueError('positive integer corrugation order and at least16 spline knots required')
    if spec.get('end_edge_h') is not None and not (np.isfinite(spec['end_edge_h']) and spec['end_edge_h']>0):
        raise ValueError('material end-edge mesh size must be finite and positive')
    if abs(spec['delta'])>=min(spec['a'],(spec['b']-spec['a'])/(4*spec['periods'])):
        raise ValueError('corrugation must preserve separated positive-radius layers')
    if np.hypot(spec['rho']+spec['source_extent'],spec['source_extent'])>=spec['a']-abs(spec['delta']):
        raise ValueError('source support must lie strictly inside the core')
    clearance=max(.15,spec['second_surface_clearance'])
    if np.hypot(spec['b']+clearance,spec['height']/2+clearance)>=np.hypot(spec['b'],spec['height']/2)+spec['gap']:
        raise ValueError('complete flux cylinder must lie inside PML onset')
    ng.SetNumThreads(spec['threads'])
    begin=time.perf_counter()
    mesh,inner_radius=make_mesh(spec)
    mesh_seconds=time.perf_counter()-begin
    # Mz is even as a component in y and z. Its physical mirror eigenvalues
    # are -1 in y and +1 in z because magnetic vectors are axial. Consequently
    # H has natural boundary conditions at y=0 and zero tangential H at z=0.
    boundary='outer|sym_z' if spec['mirror_symmetry'] else 'outer'
    fes=ng.HCurl(mesh,order=spec['order'],complex=True,dirichlet=boundary)
    if fes.ndof>spec['max_dofs'] and not spec['mesh_only']:
        raise MemoryError(f'{fes.ndof} degrees of freedom exceed pilot cap {spec["max_dofs"]}')
    material_volumes=[]
    if not spec['empty']:
        radii=np.linspace(spec['a'],spec['b'],2*spec['periods']+1)
        for index in range(2*spec['periods']):
            name=f"{'silver' if index%2==0 else 'alumina'}_{index}"
            volume=float(ng.Integrate(ng.CF(1),mesh,definedon=mesh.Materials(name),
                                      order=max(12,2*spec['curve_order']+2)))
            if spec['mirror_symmetry']:
                volume*=4
            # Equal corrugation at adjacent radii cancels the common delta² area.
            exact=np.pi*spec['height']*(radii[index+1]**2-radii[index]**2)
            material_volumes.append(dict(material=name,full_volume=volume,
                exact_volume=float(exact),relative_error=abs(volume/exact-1)))
    if spec['mesh_only']:
        return dict(schema='hyperlens-fem3d-mesh-v1',status='mesh_only_no_solve',spec=spec,
            elements=int(mesh.ne),ndof=int(fes.ndof),coupled_dofs=int(sum(fes.FreeDofs(coupling=True))),
            factorization_allowed_by_dof_guard=bool(fes.ndof<=spec['max_dofs']),
            materials=list(mesh.GetMaterials()),material_volumes=material_volumes,
            end_edge_segments=end_edge_segment_summary(mesh,spec),
            corrugation_shape_errors=corrugation_shape_errors(spec),mesh_seconds=mesh_seconds,
            peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
            source_sha256=SOURCE_HASHES),{}
    eps=material_epsilon(mesh,spec)
    gaussian=ng.exp(-((ng.x-spec['rho'])**2+ng.y**2)/(2*spec['source_sigma']**2)
                    -ng.z**2/(2*spec['source_zsigma']**2))
    current=mesh.MaterialCF({'source':ng.CF((0,0,gaussian))},default=ng.CF((0,0,0)))
    k=2*np.pi*spec['frequency']
    u,v=fes.TnT()
    form=ng.BilinearForm(fes,symmetric=True,condense=spec['condense'])
    form+=(1/eps*ng.curl(u)*ng.curl(v)-k*k*u*v)*ng.dx
    rhs=ng.LinearForm(fes)
    rhs+=1j*k*current*v*ng.dx(bonus_intorder=spec['quadrature_order'])
    started=time.perf_counter()
    with ng.TaskManager():
        form.Assemble();rhs.Assemble()
    assembly_seconds=time.perf_counter()-started
    started=time.perf_counter()
    magnetic=ng.GridFunction(fes)
    if spec['condense']:
        condensed_rhs=rhs.vec.CreateVector()
        condensed_rhs.data=rhs.vec+form.harmonic_extension_trans*rhs.vec
        magnetic.vec.data=form.mat.Inverse(fes.FreeDofs(coupling=True),inverse='umfpack')*condensed_rhs
        magnetic.vec.data+=form.harmonic_extension*magnetic.vec
        magnetic.vec.data+=form.inner_solve*rhs.vec
    else:
        magnetic.vec.data=form.mat.Inverse(fes.FreeDofs(),inverse='umfpack')*rhs.vec
    solve_seconds=time.perf_counter()-started
    residual=rhs.vec.CreateVector()
    # This algebraic diagnostic is on the solved Schur system when condensed;
    # reconstruction is checked independently against an uncondensed pilot.
    solved_rhs=condensed_rhs if spec['condense'] else rhs.vec
    residual.data=form.mat*magnetic.vec-solved_rhs
    free=np.asarray(fes.FreeDofs(coupling=spec['condense']),dtype=bool)
    residual_array=residual.FV().NumPy()
    linear_residual=float(np.linalg.norm(residual_array[free])/np.linalg.norm(solved_rhs.FV().NumPy()[free]))
    electric=1j/(k*eps)*ng.curl(magnetic)
    qorder=spec['quadrature_order']
    multiplicity=4 if spec['mirror_symmetry'] else 1
    current_integral=float(multiplicity*ng.Integrate(current[2],mesh,order=qorder))
    source_work=float(-.5*multiplicity*ng.Integrate((current*ng.Conj(magnetic)).real,mesh,order=qorder))
    absorption=float(.5*k*multiplicity*ng.Integrate(eps.imag*(electric*ng.Conj(electric)).real,
                                      mesh,definedon=mesh.Materials('silver_.*|alumina_.*'),order=qorder)) if not spec['empty'] else 0.
    source_work_refined=float(-.5*multiplicity*ng.Integrate((current*ng.Conj(magnetic)).real,mesh,order=qorder+8))
    absorption_refined=float(.5*k*multiplicity*ng.Integrate(eps.imag*(electric*ng.Conj(electric)).real,
        mesh,definedon=mesh.Materials('silver_.*|alumina_.*'),order=qorder+8)) if not spec['empty'] else 0.
    points,normals,weights=cylinder_quadrature(spec['b']+.15,spec['height']/2+.15,
                                             spec['surface_order'],spec['surface_angles'])
    def field_sample(field,points,kind):
        return sample(field,mesh,points,kind=kind,mirror_symmetry=spec['mirror_symmetry'])
    efield,hfield=field_sample(electric,points,'E'),field_sample(magnetic,points,'H')
    flux=.5*np.real(np.cross(efield,np.conj(hfield)))
    surface_density=np.sum(flux*normals,axis=1)
    chunks=np.split(surface_density*weights,3)
    face_powers=np.array([np.sum(c) for c in chunks])
    radiation=float(np.sum(face_powers))
    # Common equatorial probe circle supports field convergence and vacuum checks.
    angle=np.linspace(-np.pi,np.pi,96,endpoint=False)
    circle=np.column_stack(((spec['b']+.2)*np.cos(angle),(spec['b']+.2)*np.sin(angle),np.zeros_like(angle)))
    probe_e,probe_h=field_sample(electric,circle,'E'),field_sample(magnetic,circle,'H')
    arrays=dict(surface_points=points,surface_weights=weights,surface_normals=normals,
                surface_E=efield,surface_H=hfield,face_powers=face_powers,
                circle_points=circle,circle_theta=angle,circle_E=probe_e,circle_H=probe_h)
    surface_controls={}
    for prefix,factor,clearance in [('surface_refined',spec['surface_refinement_factor'],.15),
                                    ('surface_outer',1,spec['second_surface_clearance'])]:
        pp,nn,ww=cylinder_quadrature(spec['b']+clearance,spec['height']/2+clearance,
            spec['surface_order']*factor,spec['surface_angles']*factor)
        ee,hh=field_sample(electric,pp,'E'),field_sample(magnetic,pp,'H')
        density=.5*np.sum(np.real(np.cross(ee,np.conj(hh)))*nn,axis=1)
        powers=np.array([np.sum(c) for c in np.split(density*ww,3)])
        power=float(powers.sum())
        arrays.update({prefix+'_points':pp,prefix+'_normals':nn,prefix+'_weights':ww,
                       prefix+'_E':ee,prefix+'_H':hh,prefix+'_face_powers':powers})
        surface_controls[prefix]=dict(radius=spec['b']+clearance,
            halfheight=spec['height']/2+clearance,order=spec['surface_order']*factor,
            angles=spec['surface_angles']*factor,power=power,
            relative_output_change=abs(power-radiation)/max(abs(radiation),1e-300),
            change_per_source_work=abs(power-radiation)/max(abs(source_work),1e-300))
    costheta,_=leggauss(8);azimuth=np.linspace(0,2*np.pi,12,endpoint=False)
    sphere_radius=np.hypot(spec['b'],spec['height']/2)+.15
    sphere=sphere_radius*np.column_stack((np.repeat(np.sqrt(1-costheta*costheta),12)*np.tile(np.cos(azimuth),8),
        np.repeat(np.sqrt(1-costheta*costheta),12)*np.tile(np.sin(azimuth),8),np.repeat(costheta,12)))
    sphere_e,sphere_h=field_sample(electric,sphere,'E'),field_sample(magnetic,sphere,'H')
    arrays.update(sphere_points=sphere,sphere_E=sphere_e,sphere_H=sphere_h)
    xy=np.linspace(-spec['b']-.15,spec['b']+.15,spec['plot_points'])
    zz=np.linspace(-spec['height']/2-.15,spec['height']/2+.15,spec['plot_points'])
    for label,vertical in (('xy',xy),('xz',zz)):
        xx,vv=np.meshgrid(xy,vertical,indexing='ij')
        grid=np.column_stack((xx.ravel(),vv.ravel(),np.zeros(xx.size))) if label=='xy' else np.column_stack((xx.ravel(),np.zeros(xx.size),vv.ravel()))
        inside=np.linalg.norm(grid,axis=1)<inner_radius-.03
        in_source=(abs(grid[:,0]-spec['rho'])<=spec['source_extent'])&(abs(grid[:,1])<=spec['source_extent'])&(abs(grid[:,2])<=spec['source_zextent'])
        valid=inside&~in_source
        hg=np.zeros((len(grid),3),dtype=complex);eg=np.zeros_like(hg)
        hg[valid]=field_sample(magnetic,grid[valid],'H')
        eg[valid]=field_sample(electric,grid[valid],'E')
        arrays.update({f'{label}_x':xy,f'{label}_vertical':vertical,
                       f'{label}_valid':valid.reshape(xx.shape),
                       f'{label}_H':hg.reshape((*xx.shape,3)),
                       f'{label}_E':eg.reshape((*xx.shape,3))})
    result=dict(schema='hyperlens-fem3d-v1',status='computed_not_yet_converged',spec=spec,
        elements=int(mesh.ne),ndof=int(fes.ndof),materials=list(mesh.GetMaterials()),
        material_volumes=material_volumes,
        end_edge_segments=end_edge_segment_summary(mesh,spec),
        pml_start=inner_radius,mesh_seconds=mesh_seconds,assembly_seconds=assembly_seconds,
        solve_seconds=solve_seconds,total_seconds=time.perf_counter()-begin,
        peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
        source_integral=current_integral,source_integral_exact=source_integral(spec),
        source_integral_relative_error=abs(current_integral/source_integral(spec)-1),
        linear_residual=linear_residual,source_work=source_work,radiation=radiation,
        linear_residual_definition='free coupled Schur system' if spec['condense'] else 'full free system',
        volume_absorption=absorption,end_face_power=float(face_powers[1:].sum()),
        energy_residual=(source_work-radiation-absorption)/abs(source_work),
        surface_controls=surface_controls,
        volume_quadrature=dict(primary_order=qorder,refined_order=qorder+8,
            source_work_refined=source_work_refined,absorption_refined=absorption_refined,
            change_per_source_work=max(abs(source_work-source_work_refined),
                abs(absorption-absorption_refined))/abs(source_work)),
        ngsolve_version=ng.__version__,material_provenance=provenance(),
        convention='exp(-i omega t); phasor power includes one-half; H and E/Z0',
        power_unit='Z0 H_star^2 L0^2 (total finite-device power)',
        source_sha256=SOURCE_HASHES)
    if spec['empty']:
        reference_e,reference_h=vacuum_reference(circle,spec,20)
        refined_e,refined_h=vacuum_reference(circle,spec,28)
        arrays.update(reference_circle_E=refined_e,reference_circle_H=refined_h)
        result['vacuum_E_relative_error']=float(np.linalg.norm(probe_e-refined_e)/np.linalg.norm(refined_e))
        result['vacuum_H_relative_error']=float(np.linalg.norm(probe_h-refined_h)/np.linalg.norm(refined_h))
        result['green_quadrature_error']=float(max(np.linalg.norm(reference_e-refined_e)/np.linalg.norm(refined_e),
                                                   np.linalg.norm(reference_h-refined_h)/np.linalg.norm(refined_h)))
        sphere_ref_e,sphere_ref_h=vacuum_reference(sphere,spec,28)
        arrays.update(reference_sphere_E=sphere_ref_e,reference_sphere_H=sphere_ref_h)
        result['vacuum_sphere_E_relative_error']=float(np.linalg.norm(sphere_e-sphere_ref_e)/np.linalg.norm(sphere_ref_e))
        result['vacuum_sphere_H_relative_error']=float(np.linalg.norm(sphere_h-sphere_ref_h)/np.linalg.norm(sphere_ref_h))
        reference_power=vacuum_radiated_power(spec)
        result['vacuum_exact_power']=reference_power
        result['vacuum_source_work_relative_error']=abs(source_work/reference_power-1)
        result['vacuum_radiation_relative_error']=abs(radiation/reference_power-1)
    if not all(np.all(np.isfinite(v)) for v in arrays.values()):
        raise FloatingPointError('nonfinite FEM field')
    if spec['save_solution'] and artifact_stem is not None:
        result['solution_archive']=save_solution_archive(mesh,fes,magnetic,spec,artifact_stem)
    return result,arrays


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args()
    spec={**default_spec(),**json.loads(args.spec.read_text())}
    if args.output.with_suffix('.json').exists() or args.output.with_suffix('.npz').exists():
        raise FileExistsError('Preserve previous results; choose a new output stem')
    if spec['save_solution'] and not spec['mesh_only'] and any(
            path.exists() for path in archive_paths(args.output).values()):
        raise FileExistsError('Preserve existing solution archives; choose a new output stem')
    # This pilot cannot silently exceed the parent's bounded memory allocation.
    limit=int(spec['memory_limit_gib']*2**30)
    resource.setrlimit(resource.RLIMIT_AS,(limit,limit))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    try:
        result,arrays=run_case(spec,args.output)
    except Exception as error:
        args.output.with_suffix('.failure.json').write_text(json.dumps(dict(spec=spec,
            error=repr(error),elapsed_seconds=time.perf_counter()-start,
            source_sha256=SOURCE_HASHES),indent=2)+'\n')
        raise
    args.output.with_suffix('.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(args.output.with_suffix('.npz'),**arrays)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
