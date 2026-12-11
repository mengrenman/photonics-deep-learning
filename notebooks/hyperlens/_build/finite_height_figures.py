"""Scientific field views from saved finite-height cases; never launches a solver.

The producer's acceptance report governs quantitative claims. Field maps visualize
the stored solution; sampled exterior/power convergence is not pointwise certification
of singular metal edges. White source rectangles contain no plotted field values.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.animation import FuncAnimation,PillowWriter

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from finite_acceptance import verify_final_receipt
PAPER,INK='#fbfaf7','#253444'
OUTPUT_TAG=''
PILOT=False


def geometry_key(spec):
    delta=spec.get('delta',0.)
    return (spec.get('N',2) if delta else 0,delta)


def load_cases(prefixes):
    cases=[]
    for prefix in map(Path,prefixes):
        metadata=json.loads(prefix.with_suffix('.json').read_text())
        with np.load(prefix.with_suffix('.npz')) as saved:
            data={key:saved[key] for key in saved.files}
        extra_paths=[]
        views=prefix.with_name(prefix.name+'_views')
        if views.with_suffix('.json').exists():
            receipt=json.loads(views.with_suffix('.json').read_text())
            result_key=str(prefix.with_suffix('.json').resolve().relative_to(ROOT))
            if receipt['source_sha256'].get(result_key)!=hashlib.sha256(prefix.with_suffix('.json').read_bytes()).hexdigest():
                raise ValueError('Resampled views belong to another numerical result')
            if receipt['arrays_sha256']!=hashlib.sha256(views.with_suffix('.npz').read_bytes()).hexdigest():
                raise ValueError('Resampled view array hash differs')
            with np.load(views.with_suffix('.npz')) as saved:data.update({key:saved[key] for key in saved.files})
            extra_paths=[views.with_suffix('.json'),views.with_suffix('.npz')]
        cases.append(dict(prefix=str(prefix),metadata=metadata,data=data,extra_paths=extra_paths))
    cases.sort(key=lambda case:(geometry_key(case['metadata']['spec']),case['metadata']['spec']['height']))
    keys=[(geometry_key(case['metadata']['spec']),case['metadata']['spec']['height']) for case in cases]
    if len(set(keys))!=len(keys):raise ValueError('Select one numerical refinement for each geometry and height')
    source_keys=['a','b','periods','rho','frequency','source_sigma','source_zsigma',
                 'source_extent','source_zextent','damping_scale','empty']
    first=cases[0]['metadata']['spec']
    if any(case['metadata']['spec'][key]!=first[key] for case in cases for key in source_keys):
        raise ValueError('Common-scale comparison requires the same source and constituent geometry')
    return cases


def outline(ax,spec,plane):
    edges=np.linspace(spec['a'],spec['b'],2*spec['periods']+1)
    delta=spec.get('delta',0.)
    if plane=='xy':
        phi=np.linspace(0,2*np.pi,500)
        for edge in edges:
            r=edge+delta*np.cos(spec.get('N',2)*phi)
            ax.plot(r*np.cos(phi),r*np.sin(phi),color='white',lw=.55,alpha=.7)
    else:
        h=spec['height']/2
        for edge in edges:
            for sign in [-1,1]:
                shift=delta*np.cos(spec.get('N',2)*(np.pi if sign<0 else 0))
                ax.plot([sign*(edge+shift)]*2,[-h,h],color='white',lw=.65,alpha=.8)
        for z in [-h,h]:
            for sign in [-1,1]:
                shift=delta*np.cos(spec.get('N',2)*(np.pi if sign<0 else 0))
                ax.plot(sign*(edges[[0,-1]]+shift),[z,z],color='white',lw=.65,alpha=.8)


def save(fig,name):
    for ext in ['png','svg']:
        path=ROOT/'figures'/f'08_{OUTPUT_TAG}{name}.{ext}'
        fig.savefig(path,dpi=180,bbox_inches='tight')
        if ext=='svg':path.write_text('\n'.join(s.rstrip() for s in path.read_text().splitlines())+'\n')
    plt.close(fig)


def field_panels(cases,plane,component,name):
    heights=sorted({case['metadata']['spec']['height'] for case in cases})
    deformations=sorted({geometry_key(case['metadata']['spec']) for case in cases})
    fig,axes=plt.subplots(len(deformations),len(heights),figsize=(4.1*len(heights),3.8*len(deformations)),
                          squeeze=False,layout='constrained')
    fields=[]
    for case in cases:
        if component=='S':
            raw=.5*np.real(np.cross(case['data'][plane+'_E'],np.conj(case['data'][plane+'_H'])))
        else:raw=case['data'][plane+('_E' if component=='E' else '_H')]
        values=np.linalg.norm(raw,axis=-1) if component in ['E','S'] else abs(raw[...,2])
        fields.append(np.ma.masked_where(~case['data'][plane+'_valid'],values))
    maximum=max(float(field.max()) for field in fields)
    xlimits=(min(case['data'][plane+'_x'].min() for case in cases),
             max(case['data'][plane+'_x'].max() for case in cases))
    ylimits=(min(case['data'][plane+'_vertical'].min() for case in cases),
             max(case['data'][plane+'_vertical'].max() for case in cases))
    occupied=set()
    for case,values in zip(cases,fields):
        spec=case['metadata']['spec'];data=case['data']
        ax=axes[deformations.index(geometry_key(spec)),heights.index(spec['height'])]
        occupied.add(ax)
        image=ax.pcolormesh(data[plane+'_x'],data[plane+'_vertical'],values.T,
            shading='nearest',cmap='magma',norm=LogNorm(maximum*1e-4,maximum),rasterized=True)
        outline(ax,spec,plane)
        if component=='S':
            step=max(1,len(data[plane+'_x'])//18)
            flux=.5*np.real(np.cross(data[plane+'_E'],np.conj(data[plane+'_H'])))
            vertical_component=1 if plane=='xy' else 2
            qx,qv=flux[::step,::step,0],flux[::step,::step,vertical_component]
            qnorm=np.hypot(qx,qv)
            visible=data[plane+'_valid'][::step,::step]&(qnorm>maximum*1e-5)
            xx,vv=np.meshgrid(data[plane+'_x'][::step],data[plane+'_vertical'][::step],indexing='ij')
            arrow=.055*(xlimits[1]-xlimits[0])
            ax.quiver(xx[visible],vv[visible],arrow*qx[visible]/qnorm[visible],arrow*qv[visible]/qnorm[visible],
                      color='#dbe9ed',angles='xy',scale_units='xy',scale=1,width=.004,alpha=.85)
        ax.set(aspect='equal',xlabel=r'$x/L_0$',ylabel=r'$'+('y' if plane=='xy' else 'z')+'/L_0$',
               title=f"h = {spec['height']:g} · "+('circular' if spec.get('delta',0.)==0 else f"N={spec['N']}, δ={spec['delta']:g}"),
               xlim=xlimits,ylim=ylimits)
        ax.grid(False)
    for ax in axes.ravel():
        if ax not in occupied:ax.set_visible(False)
    labels={'E':r'$|\mathbf{E}|/(Z_0H_\star)$','Hz':r'$|H_z|/H_\star$',
            'S':r'$|\langle\mathbf{S}\rangle|/(Z_0H_\star^2)$'}
    fig.colorbar(image,ax=list(axes.ravel()),shrink=.8,label=labels[component])
    title='Energy-flow directions; color shows magnitude' if component=='S' else 'Same finite source · common amplitude scale'
    fig.suptitle(('PILOT · convergence unresolved\n' if PILOT else '')+title,fontsize=12.5)
    save(fig,name)


def phase_animation(cases):
    """Monochromatic phasor cycle, explicitly distinct from a pulse transient."""
    first=cases[0];first_spec=first['metadata']['spec']
    matched_height=[case for case in cases[1:] if case['metadata']['spec']['height']==first_spec['height']]
    matched_geometry=[case for case in cases[1:] if geometry_key(case['metadata']['spec'])==geometry_key(first_spec)]
    if not matched_height and not matched_geometry:
        raise ValueError('Animation requires a pair matched in either height or deformation')
    selected=[first,(matched_height or matched_geometry)[-1]]
    xlimits=(min(case['data']['xz_x'].min() for case in selected),max(case['data']['xz_x'].max() for case in selected))
    zlimits=(min(case['data']['xz_vertical'].min() for case in selected),max(case['data']['xz_vertical'].max() for case in selected))
    maximum=max(float(np.max(abs(case['data']['xz_E'][...,1][case['data']['xz_valid']]))) for case in selected)
    fig,axes=plt.subplots(1,2,figsize=(9.2,4.6),layout='constrained')
    images=[]
    for ax,case in zip(axes,selected):
        data=case['data'];spec=case['metadata']['spec']
        field=np.ma.masked_where(~data['xz_valid'],data['xz_E'][...,1])
        picture=ax.pcolormesh(data['xz_x'],data['xz_vertical'],field.real.T,
                              shading='nearest',cmap='RdBu_r',vmin=-maximum,vmax=maximum)
        images.append((picture,field))
        outline(ax,spec,'xz');ax.grid(False)
        ax.set(aspect='equal',xlabel=r'$x/L_0$',ylabel=r'$z/L_0$',
               title=f"h={spec['height']:g}, δ={spec.get('delta',0.):g}",xlim=xlimits,ylim=zlimits)
    caption=('PILOT · ' if PILOT else '')+'Harmonic phase'
    label=fig.suptitle(caption+' · not a pulse transient',fontsize=13)
    fig.colorbar(images[0][0],ax=list(axes),label=r'Re$(E_y e^{-i\omega t})/(Z_0H_\star)$',shrink=.8)
    def update(frame):
        phase=2*np.pi*frame/36
        for picture,field in images:picture.set_array((field*np.exp(-1j*phase)).real.T.ravel())
        label.set_text(f'{caption} ωt = {phase/np.pi:.2f}π · not a pulse transient')
        return [item[0] for item in images]+[label]
    animation=FuncAnimation(fig,update,frames=36,interval=85,blit=False)
    animation.save(ROOT/'figures'/f'08_{OUTPUT_TAG}finite_harmonic_phase.gif',writer=PillowWriter(fps=12),dpi=110)
    update(9);fig.savefig(ROOT/'figures'/f'08_{OUTPUT_TAG}finite_harmonic_phase_frame.png',dpi=170,bbox_inches='tight')
    plt.close(fig)


def main():
    global OUTPUT_TAG,PILOT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prefixes',nargs='+',type=Path)
    parser.add_argument('--animation',action='store_true')
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--acceptance',type=Path,help='Complete acceptance receipt with matching accepted_case_stems')
    mode.add_argument('--pilot',action='store_true',help='Watermark unaccepted data and use pilot output names')
    args=parser.parse_args()
    plt.rcParams.update({'font.size':10.5,'figure.facecolor':PAPER,'axes.facecolor':PAPER,
                         'savefig.facecolor':PAPER,'text.color':INK,'axes.labelcolor':INK,
                         'axes.spines.top':False,'axes.spines.right':False})
    cases=load_cases(args.prefixes)
    PILOT=args.pilot
    OUTPUT_TAG='pilot_' if PILOT else ''
    paths=[Path(__file__),ROOT/'finite_acceptance.py']
    for prefix in args.prefixes:paths.extend([prefix.with_suffix('.json'),prefix.with_suffix('.npz')])
    for case in cases:paths.extend(case['extra_paths'])
    if args.acceptance:
        verify_final_receipt(args.acceptance,[Path(case['prefix']).resolve() for case in cases])
        paths.append(args.acceptance)
    field_panels(cases,'xz','E','finite_axial_fields')
    field_panels(cases,'xy','Hz','finite_equatorial_fields')
    field_panels(cases,'xz','S','finite_energy_flow')
    if args.animation:phase_animation(cases)
    receipt=dict(schema='hyperlens-finite-field-figures-v1',pilot=PILOT,
                 inputs=[case['prefix'] for case in cases],
                 interpretation='Saved phasor fields; sampled exterior convergence does not certify singular edge fields pointwise',
                 normalization='One fixed finite source; common amplitude and physical coordinate scales',
                 interpolation='Nearest stored samples; no smoothing',
                 flow_arrows='Equal-length projected time-averaged Poynting directions, omitted below1e-5 of the shared maximum',
                 source_sha256={str(path.resolve().relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths})
    (ROOT/'results'/f'{OUTPUT_TAG}finite_field_figures.json').write_text(json.dumps(receipt,indent=2)+'\n')


if __name__=='__main__':main()
