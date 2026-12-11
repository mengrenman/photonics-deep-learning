# Frozen comparison and measurement contract

Declared December 10, 2026, before new device-performance sweeps. The user approved
the NB01–08 plan. Numerical failures, homogenization errors, and imaging outcomes
are separate results; no image improvement is required for completion.

## Constituents and geometry

Use the published Rakic silver Lorentz–Drude coefficients and the isotropic Horiba
alumina Lorentz model distributed with Meep. `materials.py` implements their actual
frequency dependence and records provenance. This reuses published fits; it does
not fit a new sample or establish thin-film material accuracy. Length unit is
0.365 micrometers, frequency is one, and k0=2*pi. Equal radial filling is the
baseline. Multiplying silver damping by two is a sensitivity control, not a claim
about a second measured sample. Keep NB03's mathematical tensors as separate controls.

The primary radial comparison retains a=1, b=3 and source radius rho=0.85.
Use both terminations. NB05's interleaved period sequences are 4,8,16,32 and
6,12,24,48, with angular orders spanning 0–32. A compact device may be selected
for NB08 by computation cost and resolved physical differences, with its changed
geometry stated and revalidated using the radial solver.

## Imaging operator

The primary detector receives outgoing vacuum radiation around the +x direction,
with half-aperture 60 degrees (30 and 80 degrees are sensitivity controls). An
ideal polarization-matching optic maps its transverse field into one detector
channel, without changing its norm. Let the far-field harmonic amplitude be F(theta),
so dP/dtheta=|F|^2/(pi*k0). In s=sin(theta), the pupil amplitude is
g(s)=F(arcsin(s))/sqrt(cos(theta)). Apply the fixed focusing phase
exp(+i*k0*rho*cos(theta)), then the unitary Fourier imaging transform

    psi(u) = sqrt(k0/(2*pi)) integral g(s) exp(+i*k0*u*s) ds.

The pixel signal is integral_pixel |psi(u)|^2 du/(pi*k0). The detector window is
u in [-6,6], with at least 601 pixels and quadrature refined independently.
Pupil power and finite-window detector power are distinct; tails are not rescaled.
This defines a model collection system, not a design for a manufactured microscope.
Exterior-circle |H|^2 and signed radial flux remain diagnostics, not this image.

Use source half-angles 0.13,0.25,0.45 radians, centered at 0 and 0.12 radians.
The primary case is equal in-phase sources. Also evaluate relative phases pi/2,
pi, and mutually incoherent sources. Compare vacuum, the constituent-derived
effective medium, and a numerically converged finite layered device. Layer-count
convergence to EMA is a separate question from numerical convergence of that device.

Report valley contrast, peak locations, absolute collected power, collection
efficiency, and the least-squares discrepancy from a best-fitting single-source
image with free nonnegative brightness and source angle. Calibrate expected image
locations from separate single-source responses using the identical optics. If
the calibration does not yield distinct, identifiable locations, do not claim
two-source resolution. The proposed operational visual gate requires a valley at
least 20% below the weaker peak and peak errors below one-quarter of the calibrated
separation. Distinction from a single source must exceed numerical error. This
noise-free gate is not a statistical statement about a camera. No photon-noise
resolution claim is in the initial scope.

## Power and uncertainty

First keep complex source strengths fixed and report the actual total source work,
including mutual interference and backaction. Separately rescale the entire source
vector to unit total source work. For incoherent sources sum the separate work and
signals before normalization. Never normalize coherent emitters separately.

Target normalized complex numerical error 1e-6 in reduced radial calculations and
1e-3 in primary full-wave observables. Use a 1e-10 maximum-amplitude floor for
relative channel phase, absolute complex errors below that floor, and numerical
uncertainty below one-fifth of any claimed physical improvement. The 5% EMA contour
is an operational accuracy map. Independent refinements and cross-method checks
determine numerical uncertainty; disagreement with EMA is not a solver failure.

## Bounded computation

Read the shared running log before heavy work. Start with pinned, single-thread
pilots and record memory and throughput. Initial new work is limited to a few cores;
expand only from measured scaling and shared headroom, within the authorized
128-thread maximum. Use finite manifests, save completed outputs, and preserve
failed attempts. No other project's processes may be stopped.
