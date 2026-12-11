# %% [markdown]
# # From evanescent information to a measured image
#
# A large transmitted field is not yet an image. A measurement specifies which
# radiation is collected, how its phases are combined, and what the detector
# integrates. Here we construct that chain explicitly for the cylindrical sources
# and material models of Notebooks 03–05. We distinguish geometrical enlargement,
# photon collection, interference structure, and distinguishability.
#
# This is an ideal, noise-free collection system with a specified polarization
# response. It is not an optimized microscope or a prediction of a real camera's
# noise-limited resolution. The choices below were declared in
# `EXPERIMENT_CONTRACT.md` before the device comparisons.

# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import hankel1
from presentation import NotebookRecord, COLORS
from homogenization import layered_response, effective_response
from imaging import (source_spectrum, source_work, collection_operator,
                     best_single_source, refine_single_source, visual_resolution, fixed_work_scale)
from materials import provenance
record=NotebookRecord(6)
K0,A,B,RHO=2*np.pi,1.,3.,.85
M=64; orders=np.arange(-M,M+1); nonnegative=np.arange(M+1)
edges=np.linspace(-6,6,602); centers=(edges[:-1]+edges[1:])/2
models={'vacuum':{'C':hankel1(nonnegative,K0*B),'B':np.zeros(M+1,complex)},
        'effective':effective_response(1.,nonnegative),
        'layered':layered_response(48,'A',1.,nonnegative)}
for model in models.values():
    model['signed_C']=model['C'][abs(orders)]
    model['signed_B']=model['B'][abs(orders)]
operator=collection_operator(orders,K0,B,pixel_edges=edges)

# %% [markdown]
# ## 1. An energy-normalized collection operator
#
# Write the exterior field as a sum of outgoing cylindrical harmonics normalized
# at r=b. Their far-field amplitude is
#
# $$F(\theta)=\sum_m \frac{C_m e^{-i\pi |m|/2}}{H^{(1)}_{|m|}(k_0b)}e^{im\theta},
# \qquad \frac{dP}{d\theta}=\frac{|F(\theta)|^2}{\pi k_0}.$$
#
# A polarization-matching optic accepts the local transverse electric field;
# its norm equals the asymptotic magnetic-field norm in vacuum. Collect directions
# within 60 degrees of +x. The change s=sin(theta) requires
# g(s)=F(theta)/sqrt(cos(theta)) to preserve power. A fixed phase correction
# exp(+i k0 rho cos(theta)) focuses the on-axis source at x=rho. Then
#
# $$\psi(u)=\sqrt{\frac{k_0}{2\pi}}\int g(s)e^{ik_0u s}ds,
# \qquad P_j=\frac{1}{\pi k_0}\int_{\text{pixel }j}|\psi(u)|^2du.$$
#
# The transform is unitary on the full image line. Our finite window captures
# only part of that power, and we do not renormalize away its tails. Signed local
# radial Poynting flux is never clipped and used as a detector signal.

# %%
fig,axes=plt.subplots(1,2,figsize=(11.5,4))
theta=np.linspace(-np.pi,np.pi,400)
for r,color in [(A,COLORS[0]),(B,COLORS[1])]:axes[0].plot(r*np.cos(theta),r*np.sin(theta),color=color)
for ang in [-.25,.25]:axes[0].plot(RHO*np.cos(ang),RHO*np.sin(ang),'o',color=COLORS[2])
for ang in [-np.pi/3,np.pi/3]:axes[0].plot([B*np.cos(ang),4*np.cos(ang)],[B*np.sin(ang),4*np.sin(ang)],color=COLORS[3])
axes[0].set(aspect='equal',xlabel='x / lambda0',ylabel='y / lambda0',title='Sources, shell, and collected angular sector')
for i,key in enumerate(models):
    s=source_spectrum(orders,K0,RHO,[0])
    result=operator.measure(s*models[key]['signed_C'])
    axes[1].plot(centers,result['pixels']/np.diff(edges),label=key)
axes[1].set(xlim=(-2,2),xlabel='Image coordinate u / lambda0',ylabel='Detected power density',title='Single source, fixed source amplitude')
axes[1].legend()
record.figure(fig,'collection','The declared collection geometry and its three single-source responses on an absolute power scale.')

# %% [markdown]
# ## 2. Coherence changes the experiment
#
# For coherent emitters, the signal is |g1+exp(i delta)g2|^2. For mutually
# incoherent emitters it is |g1|^2+|g2|^2. The same distinction applies to source
# work: coherent emitters interact with each other and with their reflected
# fields. Rescaling both emitters by one common factor preserves coherence.
# Independently normalizing them would define a different source experiment.
#
# We use three source half-angles, two placements relative to the aperture,
# phases 0, pi/2, pi, and incoherent emission. The in-phase pair continues NB03.
# A phase-induced central null alone does not establish two resolved objects.

# %%
half_angles=[.13,.25,.45]; placements=[0.,.12]
phase_names=['in phase','quadrature','opposite phase','incoherent']
phases=[0.,np.pi/2,np.pi,None]
template_angles=np.linspace(-np.pi,np.pi,721,endpoint=False)
templates={}; rows=[]; image_arrays={}; calibrations={}
for key,model in models.items():
    cols=[]
    for angle in template_angles:
        s=source_spectrum(orders,K0,RHO,[angle])
        cols.append(operator.measure(s*model['signed_C'])['pixels'])
    templates[key]=np.array(cols).T
    for placement in placements:
        for half_angle in half_angles:
            source_angles=np.array([placement-half_angle,placement+half_angle])
            individual=[source_spectrum(orders,K0,RHO,[ang]) for ang in source_angles]
            individual_images=[operator.measure(s*model['signed_C']) for s in individual]
            expected=[float(centers[np.argmax(im['pixels'])]) for im in individual_images]
            calibrations[key,placement,half_angle]=expected
            for name,phase in zip(phase_names,phases):
                if phase is None:
                    pixels=sum(im['pixels'] for im in individual_images)
                    pupil=sum(im['pupil_power'] for im in individual_images)
                    work=sum(source_work(s,s*model['signed_B'],K0) for s in individual)
                else:
                    s=individual[0]+np.exp(1j*phase)*individual[1]
                    measured=operator.measure(s*model['signed_C'])
                    pixels,pupil=measured['pixels'],measured['pupil_power']
                    work=source_work(s,s*model['signed_B'],K0)
                scale=fixed_work_scale(work)
                fit=refine_single_source(pixels,templates[key],template_angles,
                    lambda angle:operator.measure(source_spectrum(orders,K0,RHO,[angle])*model['signed_C'])['pixels'],periodic=True)
                visual=visual_resolution(pixels,centers,expected)
                row=dict(model=key,placement=placement,half_angle=half_angle,coherence=name,
                         source_work=work,pupil_power=pupil,detector_power=float(np.sum(pixels)),
                         collection_efficiency=pupil/work,single_source_residual=fit['relative_residual'],
                         single_fit_grid_to_refined_change=fit['grid_to_refined_change'],
                         **visual)
                rows.append(row)
                image_arrays[f'{key}_{placement}_{half_angle}_{name}']=pixels
                image_arrays[f'{key}_{placement}_{half_angle}_{name}_unitwork']=pixels*scale**2
print(f'Computed {len(rows)} declared pair comparisons, plus independent single-source calibrations.')

# %%
fig,axes=plt.subplots(3,3,figsize=(12,9),sharex=True)
for i,key in enumerate(models):
    for j,half_angle in enumerate(half_angles):
        for c,name in enumerate(phase_names):
            im=image_arrays[f'{key}_0.0_{half_angle}_{name}']
            axes[i,j].plot(centers,im/np.diff(edges),label=name,color=COLORS[c])
        axes[i,j].set(xlim=(-2,2),title=f'{key}; source half-angle {half_angle:g}')
        if j==0:axes[i,j].set_ylabel('Power density; fixed source strengths')
        if i==2:axes[i,j].set_xlabel('Image coordinate u / lambda0')
axes[0,0].legend(fontsize=8)
record.figure(fig,'coherence','Nine comparisons with coherent phase and incoherent illumination; all curves retain their physical power normalization.')

# %% [markdown]
# ## 3. What counts as two distinguishable features?
#
# First calibrate the locations of isolated source responses through the same
# device and optics. If those locations coincide, a two-location criterion cannot
# pass. For distinct locations, require two peaks near the calibrated positions
# and a valley at least 20% below the weaker peak. Peak-position error must be
# below one-quarter of the calibrated separation.
#
# Separately fit the best single-source image, allowing its angle and nonnegative
# brightness to vary. The alternative source can lie anywhere on the same full
# circle, including its back side. A periodic grid locates angular minima and
# each bracket is minimized continuously, including the branch crossing ±pi.
# A residual larger than numerical error establishes a
# noise-free difference between models; it does not give a detection probability.
# Calibration, pixel sampling, and angular truncation are checked independently.

# %%
fig,axes=plt.subplots(1,3,figsize=(13,4))
for ki,key in enumerate(models):
    selected=[r for r in rows if r['model']==key and r['placement']==0 and r['coherence']=='in phase']
    x=[2*RHO*np.sin(r['half_angle']) for r in selected]
    axes[0].plot(x,[r['contrast'] for r in selected],'o-',label=key)
    axes[1].plot(x,[r['single_source_residual'] for r in selected],'o-',label=key)
    axes[2].plot(x,[r['collection_efficiency'] for r in selected],'o-',label=key)
for ax,y in zip(axes,['Valley contrast','Best single-source relative residual','Collected power / source work']):
    ax.set(xlabel='Physical source separation / lambda0',ylabel=y)
axes[0].axhline(.2,ls=':',color='gray');axes[0].legend()
axes[2].set_yscale('log')
record.figure(fig,'discrimination','Separate visual contrast, single-source distinguishability, and power efficiency for the primary in-phase experiment.')

# %%
fig,axes=plt.subplots(1,2,figsize=(11.5,4))
for key in models:
    for ax,suffix in zip(axes,['','_unitwork']):
        im=image_arrays[f'{key}_0.0_0.25_in phase{suffix}']
        ax.plot(centers,im/np.diff(edges),label=key)
for ax,title in zip(axes,['Fixed complex source strengths','Fixed total source work']):
    ax.set(xlim=(-2,2),title=title,xlabel='Image coordinate u / lambda0',ylabel='Detected power density');ax.legend(loc='upper left')
for ax,suffix in zip(axes,['','_unitwork']):
    inset=ax.inset_axes([.61,.36,.36,.37])
    for key,color in [('effective',COLORS[1]),('layered',COLORS[2])]:
        im=image_arrays[f'{key}_0.0_0.25_in phase{suffix}']
        inset.plot(centers,im/np.diff(edges),color=color)
    inset.set(xlim=(-1.4,1.4),title='Device responses: same units')
    inset.tick_params(labelsize=7);inset.title.set_fontsize(8)
    inset.ticklabel_format(axis='y',style='sci',scilimits=(0,0))
    inset.yaxis.get_offset_text().set_fontsize(7)
record.figure(fig,'power_budgets','Identical source coherence under fixed drive and fixed total work; device backaction is included.')

# %% [markdown]
# ## 4. Converge the measurement before interpreting the image
#
# We compare angular cutoffs 32, 48, and 64; double pupil quadrature; and halve
# pixel width while increasing within-pixel quadrature. Fine pixels are summed
# back onto the original detector. This checks the actual measurement rather than
# a more convenient integrated quantity. Separately, fitting templates are refined
# in source angle. None of these numerical changes alters the collection aperture.

# %%
fine_operator=collection_operator(orders,K0,B,pupil_order=512,pixel_order=5,
                                  pixel_edges=np.linspace(-6,6,1203))
numerical_errors=[]; cutoff_errors=[]; template_errors=[]
visual_refinements=[]
for key,model in models.items():
    for placement in placements:
        s=source_spectrum(orders,K0,RHO,[placement-.13,placement+.13])
        c=s*model['signed_C']
        base=operator.measure(c)['pixels']
        fine=fine_operator.measure(c)['pixels'].reshape(-1,2).sum(axis=1)
        error=float(np.linalg.norm(base-fine)/np.linalg.norm(fine))
        numerical_errors.append(error);record.check(f'detector refinement {key} placement {placement}',error,1e-6)
        for cutoff in [32,48]:
            truncated=np.where(abs(orders)<=cutoff,c,0)
            image=operator.measure(truncated)['pixels']
            error=float(np.linalg.norm(image-base)/np.linalg.norm(base))
            cutoff_errors.append(error);record.check(f'angular cutoff {cutoff} {key} placement {placement}',error,1e-6)
    for r in rows:
        if r['model']==key:
            record.check(f'passive collection {key} {r["placement"]} {r["half_angle"]} {r["coherence"]}',max(0,r['collection_efficiency']-1),1e-6)
            angles=[r['placement']-r['half_angle'],r['placement']+r['half_angle']]
            singles=[source_spectrum(orders,K0,RHO,[a]) for a in angles]
            fine_centers=(fine_operator.pixel_edges[:-1]+fine_operator.pixel_edges[1:])/2
            separate=[fine_operator.measure(s*model['signed_C'])['pixels'] for s in singles]
            expected=[float(fine_centers[np.argmax(v)]) for v in separate]
            if r['coherence']=='incoherent':fine_pixels=sum(separate)
            else:
                phase=phases[phase_names.index(r['coherence'])]
                fine_pixels=fine_operator.measure((singles[0]+np.exp(1j*phase)*singles[1])*model['signed_C'])['pixels']
            fine_visual=visual_resolution(fine_pixels,fine_centers,expected)
            r['visual_grid_agreement']=bool(r['resolved_visual']==fine_visual['resolved_visual'])
            r['fine_visual']=fine_visual
            visual_refinements.append(r['visual_grid_agreement'])
    for half_angle in half_angles:
        pixels=image_arrays[f'{key}_0.0_{half_angle}_in phase']
        coarse=best_single_source(pixels,templates[key][:,::2],template_angles[::2])
        fine=best_single_source(pixels,templates[key],template_angles)
        template_errors.append(abs(coarse['relative_residual']-fine['relative_residual']))

# %% [markdown]
# The initial in-phase scan contains a transition between half-angles 0.25 and
# 0.45 for the material devices. We refine that interval at 0.025-radian spacing,
# using the finer detector and independently calibrated single-source locations.
# A failed peak-position or contrast condition remains a failed visual criterion,
# even if a conspicuous central minimum is present.

# %%
transition_rows=[]
fig,axes=plt.subplots(1,2,figsize=(11,4))
for key,model in models.items():
    for placement in placements:
        local=[]
        for half in np.linspace(.25,.45,9):
            ss=[source_spectrum(orders,K0,RHO,[placement-half]),source_spectrum(orders,K0,RHO,[placement+half])]
            si=[fine_operator.measure(s*model['signed_C'])['pixels'] for s in ss]
            expected=[float(fine_centers[np.argmax(v)]) for v in si]
            pair=fine_operator.measure((ss[0]+ss[1])*model['signed_C'])['pixels']
            result=visual_resolution(pair,fine_centers,expected)
            transition_rows.append(dict(model=key,placement=placement,half_angle=float(half),**result))
            local.append(result)
        if placement==0:
            axes[0].plot(2*RHO*np.sin(np.linspace(.25,.45,9)),[r['contrast'] for r in local],'o-',label=key)
            axes[1].plot(2*RHO*np.sin(np.linspace(.25,.45,9)),[r['resolved_visual'] for r in local],'o-',label=key)
axes[0].axhline(.2,color='gray',ls=':')
axes[0].set(ylabel='Refined valley contrast',xlabel='Source separation / lambda0')
axes[1].set(ylabel='All visual conditions pass (1=yes)',xlabel='Source separation / lambda0',yticks=[0,1])
axes[0].legend()
record.figure(fig,'transition','Local separation refinement using the finer pixel grid; contrast and full visual criteria remain distinct.')

# %%
fig,axes=plt.subplots(1,2,figsize=(11,4))
for alpha in np.deg2rad([30,60,80]):
    op=collection_operator(orders,K0,B,half_aperture=alpha,pixel_edges=edges)
    s=source_spectrum(orders,K0,RHO,[-.25,.25])
    for ax,key in zip(axes,['vacuum','layered']):
        im=op.measure(s*models[key]['signed_C'])
        ax.plot(centers,im['pixels']/np.diff(edges),label=f'half-aperture {np.rad2deg(alpha):.0f}°')
        ax.set(xlim=(-2,2),title=key,xlabel='Image coordinate u / lambda0',ylabel='Detected power density')
for ax in axes:ax.legend()
record.figure(fig,'aperture','Aperture sensitivity at fixed source amplitudes and focusing convention.')

# %% [markdown]
# ## 5. Interpreting the outcome
#
# The table printed below reports the declared visual criterion and the single-
# source residual separately. A brighter detector, a narrower fringe, or a larger
# angular magnification does not substitute for these checks. The causal silver
# model includes substantial absorption at this frequency; that limitation is
# retained. Our conclusion concerns this specified device and measurement, not
# every hyperlens or every possible inverse method.
#
# These calculations are noise-free. Detector noise, parameter uncertainty,
# material roughness, and finite axial height have not been included here.
# Notebook 07 changes angular symmetry while retaining this measurement; Notebook
# 08 independently checks selected Maxwell solutions and then changes axial extent.

# %%
uncertainty=max(numerical_errors+cutoff_errors+template_errors+
                [r['single_fit_grid_to_refined_change'] for r in rows])
for r in rows:
    r['distinct_from_single_above_numerical_error']=bool(r['single_source_residual']>5*uncertainty)
    r['resolved_operational']=r['resolved_visual'] and r['fine_visual']['resolved_visual'] and r['visual_grid_agreement'] and r['distinct_from_single_above_numerical_error']
    if r['placement']==0 and r['coherence']=='in phase':
        print(r['model'],r['half_angle'],'visual:',r['resolved_visual'],
              'single-source residual:',f'{r["single_source_residual"]:.4g}',
              'collection efficiency:',f'{r["collection_efficiency"]:.4g}')
metrics={'comparisons':rows,'maximum_detector_refinement_error':max(numerical_errors),
         'maximum_cutoff_error':max(cutoff_errors),'maximum_template_refinement_change':max(template_errors),
         'conservative_distinguishability_uncertainty':uncertainty,
         'local_separation_refinement':transition_rows,'all_visual_grid_classifications_agree':all(visual_refinements),
         'material_provenance':provenance(),'noise_model':None,
         'resolved_primary_cases':sum(r['resolved_operational'] for r in rows if r['coherence']=='in phase'),
         'single_source_angle_grid':template_angles.tolist()}
arrays={'pixel_edges':edges,'orders':orders,**image_arrays}
for key,model in models.items():
    arrays[f'{key}_C']=model['signed_C'];arrays[f'{key}_B']=model['signed_B'];arrays[f'{key}_templates']=templates[key]
record.finish(metrics,arrays,['imaging.py','materials.py','homogenization.py','layers.py','hyperlens.py'])
