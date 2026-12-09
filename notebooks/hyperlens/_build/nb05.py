# %% [markdown]
# # Where does a hyperlens become an effective medium?
#
# A small period compared with the vacuum wavelength is only one requirement.
# An angular harmonic varies over the shorter scale r/|m|, and an evanescent or
# oscillatory radial field has its own variation scale. Curvature also changes the
# geometry across each period. This notebook separates **numerical error in a
# specified stack** from **physical disagreement between that stack and a local tensor**.
#
# We retain H_z polarization, exp(-i omega t), vacuum core/exterior, a=1, b=3,
# and the source convention derived in Notebook 03. Length is measured in 365 nm.
# The silver and alumina coefficients are published dispersive models, not a fit
# to our device outputs. Doubling silver damping is a sensitivity experiment.
# The parameter and measurement choices were recorded before these sweeps in
# `EXPERIMENT_CONTRACT.md`. No private material is needed to execute this notebook.

# %%
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, FixedLocator, FixedFormatter
from scipy.special import jv
from presentation import NotebookRecord, COLORS
from materials import constituents, effective_tensor, provenance
from homogenization import layered_response, effective_response, pair_powers
record=NotebookRecord(5)
orders=np.arange(33)
periods=np.array([4,6,8,12,16,24,32,48])
dampings=[1.,2.]
terminations=['A','B']
response={}; effective={}
print(provenance())

# %% [markdown]
# ## 1. Constitutive averaging and the scales it discards
#
# Across a thin radial unit cell, tangential E and normal D are continuous to
# leading order. Averaging these boundary conditions gives
#
#     eps_phi = f eps_A + (1-f) eps_B,
#     1/eps_r = f/eps_A + (1-f)/eps_B.
#
# These are radial thickness fractions, not annular area fractions. The two
# terminations exchange the order of A/B while preserving radii, constituent
# radial thicknesses, and fill f=1/2. Their annular volumes differ because the
# area measure contains r dr. Their difference is a real
# finite-device effect. It is not evidence that an interface condition failed.
#
# Four useful dimensionless scales are d/lambda0, d/r, |m|d/r, and |k_r|d.
# Locally k_r^2=eps_phi*k0^2-(eps_phi/eps_r)*(m/r)^2. The last expression is
# a local diagnostic; the actual calculation solves the matched cylindrical
# Maxwell problem and does not substitute a local ray approximation.

# %%
for damping in dampings:
    effective[damping]=effective_response(damping,orders)
    ea,eb=constituents(damping_scale=damping)
    er,ep=effective_tensor(ea,eb)
    print(f'damping={damping:g}: eps_A={ea}, eps_B={eb}; eps_r={er}, eps_phi={ep}')

# %%
for n in periods[:4]:
    for damping in dampings:
        for termination in terminations:
            response[(int(n),damping,termination)]=layered_response(int(n),termination,damping,orders)
    print('completed periods',n)

# %%
for n in periods[4:]:
    for damping in dampings:
        for termination in terminations:
            response[(int(n),damping,termination)]=layered_response(int(n),termination,damping,orders)
    print('completed periods',n)

# %% [markdown]
# ## 2. Complex transfer: a map, not a yes/no material label
#
# C_m below includes both interfaces and all internal reflections. Before applying
# the amplitude floor, weight its unit-source transfer by J_|m|(k0*rho), the
# coefficient of one physical source at rho=0.85. Unit Hankel source amplitudes
# grow enormously with order at the inner interface and cannot set a common
# brightness floor. We compare the weighted complex value, not only its magnitude.
# The relative-error denominator has a declared floor of 1e-10 times the largest
# source-weighted reference channel; dark channels cannot define
# reliable relative phase. The 5% contour is an operational summary of these
# observables, not a theorem about all sources or all measurements.

# %%
errors={}; phase_errors={}
fig,axes=plt.subplots(2,2,figsize=(11.5,8),sharex=True,sharey=True)
for di,damping in enumerate(dampings):
    source_weight=jv(orders,2*np.pi*.85)
    ref=effective[damping]['C']*source_weight; floor=1e-10*np.max(abs(ref))
    for ti,termination in enumerate(terminations):
        c=np.array([response[(int(n),damping,termination)]['C']*source_weight for n in periods])
        error=abs(c-ref)/np.maximum(abs(ref),floor)
        errors[damping,termination]=error
        phase_errors[damping,termination]=np.where(abs(ref)>floor,np.angle(c*np.conj(ref)),np.nan)
        ax=axes[di,ti]
        im=ax.pcolormesh(orders,periods,np.log10(np.maximum(error,1e-8)),shading='nearest',cmap='magma',vmin=-3,vmax=1)
        if np.min(error)<.05<np.max(error):ax.contour(orders,periods,error,levels=[.05],colors=['#68e0c0'],linewidths=1.4)
        ax.set(title=f'{termination}-first; damping ×{damping:g}',ylabel='Radial periods',xlabel='Angular order |m|')
fig.colorbar(im,ax=axes.ravel().tolist(),label='log10 relative complex discrepancy')
record.figure(fig,'accuracy_map','Effective-medium complex-transfer discrepancies across layer counts, angular orders, terminations, and two loss levels.')

# %%
fig,axes=plt.subplots(1,3,figsize=(13,4))
families=[np.array([4,8,16,32]),np.array([6,12,24,48])]
for ax,m in zip(axes,[2,10,24]):
    for ti,termination in enumerate(terminations):
        for fi,family in enumerate(families):
            values=[errors[1.,termination][np.where(periods==n)[0][0],m] for n in family]
            ax.loglog(2/family,values,'o-' if fi==0 else 's--',color=COLORS[ti],label=f'{termination}, family {fi+1}')
    ax.axhline(.05,color='gray',ls=':',label='5% operational contour')
    ax.set(title=f'|m|={m}',xlabel='Period d / lambda0',ylabel='Complex discrepancy')
    ax.xaxis.set_major_locator(FixedLocator([.05,.1,.2,.5]))
    ax.xaxis.set_major_formatter(FixedFormatter(['0.05','0.1','0.2','0.5']))
    ax.xaxis.set_minor_formatter(NullFormatter())
axes[0].legend(fontsize=8)
record.figure(fig,'two_families','Two interleaved refinement sequences and both layer terminations, with identical material models.')

# %% [markdown]
# ## 3. Error depends on the observable
#
# A coherent source pair weights the channels by their excitation coefficients.
# A large error in a weakly excited high-order channel can coexist with a small
# error in integrated radiation. Conversely, matching total radiation cannot
# certify phase or spatial detail. We therefore retain the channel map and the
# source-work and radiation comparisons as separate measurements.

# %%
powers={}
fig,axes=plt.subplots(1,3,figsize=(13,4))
for ti,termination in enumerate(terminations):
    values=np.array([pair_powers(response[int(n),1.,termination],orders) for n in periods])
    powers[termination]=values
    for j,label in enumerate(['Radiated power','Source work']):
        axes[j].plot(periods,values[:,j],'o-',label=f'{termination}-first')
        axes[j].set(xlabel='Radial periods',ylabel=label)
    axes[2].plot(orders,phase_errors[1.,termination][-1],label=f'{termination}-first, 48 periods')
refpowers=pair_powers(effective[1.],orders)
for j in range(2):axes[j].axhline(refpowers[j],color=COLORS[2],ls='--',label='Effective medium')
axes[2].set(xlabel='Angular order |m|',ylabel='Phase discrepancy (rad)')
for ax in axes:ax.legend(fontsize=8)
record.figure(fig,'observables','Source work and radiated power compared separately from complex channel phase.')

# %% [markdown]
# ## 4. Numerical controls precede a physical interpretation
#
# We tighten tolerances and switch radial integration method for selected fine
# and coarse stacks, using three distinct angular regimes. This checks the finite
# stack itself. Comparing it with the effective tensor is a different experiment.
# Notebook 04 additionally checks interface matching, positive absorption, and
# independent high-precision Bessel bases.

# %%
numerical=[]
for n in [4,48]:
    for termination in terminations:
        indices=np.array([2,10,24,32])
        fine=layered_response(n,termination,1.,indices,rtol=2e-12,atol=2e-14,method='RK45',max_step=.01)
        base=response[n,1.,termination]['C'][indices]
        error=np.max(abs(fine['C']-base)/np.maximum(abs(fine['C']),1e-10))
        numerical.append(float(error))
        record.check(f'independent radial refinement N={n} {termination}',error,1e-6)
for termination in terminations:
    record.check(f'positive work and passive output {termination}',
                 max(0.,float(np.max(powers[termination][:,0]-powers[termination][:,1]))),1e-8)

# %% [markdown]
# ## 5. Curvature at fixed surface tangential wave number
#
# Changing a while keeping m fixed changes m/a as well as curvature. To avoid
# that confounding, use (a,m)=(0.5,4),(1,8),(2,16), so m/a=8, with shell thickness
# 0.5 fixed. The radial period and materials also stay fixed within each comparison.
# The tangential wave number still falls through the shell; that fall is exactly
# the curvature effect under investigation. This small matrix does not claim a
# universal collapse onto one dimensionless parameter.

# %%
curvature=[]
for a,m in [(.5,4),(1.,8),(2.,16)]:
    ref=effective_response(1.,[m],a=a,b=a+.5)
    for n in [8,16,24]:
        for term in terminations:
            layer=layered_response(n,term,1.,[m],a=a,b=a+.5)
            error=float(abs(layer['C'][0]-ref['C'][0])/abs(ref['C'][0]))
            curvature.append([a,m,n,0 if term=='A' else 1,error])
curvature=np.array(curvature)
fig,axes=plt.subplots(1,2,figsize=(11,4))
for ti,term in enumerate(terminations):
    for n in [8,16,24]:
        rows=curvature[(curvature[:,2]==n)&(curvature[:,3]==ti)]
        axes[ti].plot(1/rows[:,0],rows[:,-1],'o-',label=f'{n} periods')
    axes[ti].set(title=f'{term}-first',xlabel='Inner curvature 1/a',ylabel='Relative complex discrepancy')
    axes[ti].legend()
record.figure(fig,'curvature','Controlled curvature comparison at fixed m/a, thickness, material, and radial period.')

# %%
fig,axes=plt.subplots(1,3,figsize=(12,4))
ea,eb=constituents();er,ep=effective_tensor(ea,eb)
for n in periods:
    d=2/n; e=errors[1.,'A'][np.where(periods==n)[0][0]]
    kr=np.sqrt(ep*(2*np.pi)**2-ep/er*orders**2)
    for ax,x in zip(axes,[np.full_like(orders,d,dtype=float),orders*d,abs(kr)*d]):
        points=ax.scatter(x,e,s=13,alpha=.7,c=np.full(len(orders),n),cmap='viridis',vmin=4,vmax=48)
for ax,label in zip(axes,['d/a (a=1)','|m| d/a','|k_r(a)| d']):
    ax.set(xlabel=label,ylabel='Relative complex discrepancy',yscale='log')
fig.colorbar(points,ax=axes.tolist(),label='Radial periods',ticks=[4,16,32,48])
record.figure(fig,'local_scales','The same complex-transfer errors plotted against three local variation scales; no universal collapse is assumed.')

# %% [markdown]
# ## 6. What this establishes
#
# The arrays and maps report finite-stack errors and both termination families.
# Homogenization is assessed for a declared frequency, source convention, and
# observables. Numerical accuracy of a finite stack does not require convergence
# of that stack to a local medium. The high-loss published silver model is a
# legitimate physical limitation, not a reason to substitute a more favorable
# tensor. Imaging and distinguishability are evaluated separately in Notebook 06.

# %%
metrics={'maximum_selected_numerical_error':max(numerical),
         'effective_pair_radiated_power':refpowers[0],'effective_pair_source_work':refpowers[1],
         'material_provenance':provenance(),'period_sequences':[[4,8,16,32],[6,12,24,48]],
         'operational_ema_tolerance':.05,
         'fraction_channels_within_5percent_at_48_periods':{
             f'{d:g}_{t}':float(np.mean(errors[d,t][-1]<.05)) for d in dampings for t in terminations}}
arrays={'orders':orders,'periods':periods,'curvature':curvature}
for d in dampings:
    arrays[f'ema_C_{d:g}']=effective[d]['C']
    for t in terminations:
        arrays[f'layer_C_{d:g}_{t}']=np.array([response[int(n),d,t]['C'] for n in periods])
        arrays[f'error_{d:g}_{t}']=errors[d,t]
record.finish(metrics,arrays,['homogenization.py','materials.py','layers.py','hyperlens.py'])
