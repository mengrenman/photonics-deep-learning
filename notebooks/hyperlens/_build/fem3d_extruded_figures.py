"""Plot only saved invariant-limit 3D FEM results; launch no simulations."""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

TOPIC=Path(__file__).resolve().parents[1]
DATA=TOPIC/'results/fem3d_extruded'
FIGURES=TOPIC/'figures'
PAPER,INK='#fbfaf7','#253444'
BLUE,ORANGE,GREEN,PURPLE='#2467a6','#d56b36','#168479','#8257a6'
plt.rcParams.update({'figure.dpi':110,'savefig.dpi':170,'font.size':10.5,
    'figure.constrained_layout.use':True,'figure.facecolor':PAPER,'axes.facecolor':PAPER,
    'savefig.facecolor':PAPER,'text.color':INK,'axes.labelcolor':INK,
    'xtick.color':INK,'ytick.color':INK,'axes.spines.top':False,'axes.spines.right':False,
    'axes.grid':True,'grid.alpha':.16,'legend.frameon':False})


def full_errors(name):
    a=np.load(DATA/(name+'.npz'));phi=a['phi'];c,s=np.cos(phi),np.sin(phi)
    values=(a['H'][:,:,2],a['E'][:,:,0]*c+a['E'][:,:,1]*s,-a['E'][:,:,0]*s+a['E'][:,:,1]*c)
    return [float(np.sqrt(np.sum(a['z_weights'][:,None]*abs(x-a['reference_'+k])**2)/np.sum(abs(a['reference_'+k])**2)))
            for x,k in zip(values,('Hz','Er','Ephi'))]


def save(fig,name):
    for extension in ('png','svg'):
        path=FIGURES/(name+'.'+extension);fig.savefig(path)
        if extension=='svg':path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')
    plt.close(fig)


def main():
    report=json.loads((DATA/'acceptance.json').read_text())
    fig,axes=plt.subplots(1,3,figsize=(12.4,4.2))
    for ax,prefix,title in zip(axes[:2],('vacuum','physical'),('Vacuum: exact source Green field','Four explicit silver/alumina layers')):
        for index,(label,color) in enumerate(zip((r'$H_z$',r'$E_r/Z_0$',r'$E_\phi/Z_0$'),(BLUE,ORANGE,GREEN))):
            errors=[full_errors(f'{prefix}_p{p}_tensor')[index] for p in (3,4,5)]
            ax.semilogy((3,4,5),errors,'o-',color=color,label=label)
        ax.axhline(1e-3,color=INK,ls='--',lw=1)
        ax.set(xlabel='HCurl polynomial order',ylabel='Full-surface complex relative error',title=title,xticks=(3,4,5),ylim=(1e-5,.1))
    axes[0].legend(fontsize=9)
    for prefix,color,label in [('vacuum',BLUE,'vacuum'),('physical',GREEN,'explicit layers')]:
        powers=[];axial=[]
        for order in (3,4,5):
            row=json.loads((DATA/f'{prefix}_p{order}_tensor.json').read_text())
            powers.append(max(row['power_relative_error'].values()));axial.append(row['axial_variation'])
        axes[2].semilogy((3,4,5),powers,'o-',color=color,label=label+': largest power error')
        axes[2].semilogy((3,4,5),axial,'s--',color=color,label=label+': axial variation')
    axes[2].axhline(1e-3,color=INK,ls='--',lw=1)
    axes[2].set(xlabel='HCurl polynomial order',ylabel='Normalized error',title='Power and axial invariance',xticks=(3,4,5))
    axes[2].legend(fontsize=8.3)
    save(fig,'08_periodic_3d_convergence')

    controls=report['physical_controls']
    labels=['primary','PML','period\nheight (p6)','mesh','integration','curved\ngeometry']
    fig,axes=plt.subplots(1,2,figsize=(11.3,4.3))
    x=np.arange(len(controls))
    for ax,keys,title in ((axes[0],('full_surface_error','reference_power_error'),'Against independent radial Maxwell solution'),
                          (axes[1],('primary_field_difference','primary_power_difference'),'Changes in axial averages and powers')):
        field=[max(c[keys[0]]) for c in controls];power=[max(c[keys[1]].values()) for c in controls]
        field_label='full-surface complex field' if ax is axes[0] else 'axially averaged field'
        ax.semilogy(x,np.maximum(field,1e-9),'o-',color=BLUE,label=field_label)
        ax.semilogy(x,np.maximum(power,1e-9),'s--',color=ORANGE,label='largest power error')
        ax.axhline(1e-3,color=INK,ls='--',lw=1,label='declared target')
        ax.set_xticks(x,labels);ax.set(ylabel='Normalized error',title=title,ylim=(1e-9,3e-3))
        ax.legend(fontsize=9)
    axes[1].text(.03,.06,'The primary case is identical to itself; zeros are shown at the plotting floor.',transform=axes[1].transAxes,fontsize=8,wrap=True)
    for key in ('preserved_failed_height_control','preserved_failed_height_refinement'):
        axes[0].scatter(2,max(report[key]['full_surface_component_relative_error']),marker='x',
                        color='#a43c39',s=55,zorder=5)
    axes[0].annotate('p5 controls failed',xy=(2,1.1e-3),xytext=(2.25,1.8e-3),color='#a43c39',
                     fontsize=8,arrowprops={'arrowstyle':'-','color':'#a43c39','lw':.7})
    save(fig,'08_periodic_3d_controls')
    print('Saved two periodic-control figure sets from stored outputs.')


if __name__=='__main__':main()
