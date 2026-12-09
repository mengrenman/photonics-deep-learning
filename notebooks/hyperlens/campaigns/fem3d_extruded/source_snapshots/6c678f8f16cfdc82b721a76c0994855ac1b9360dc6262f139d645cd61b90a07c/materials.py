"""Passive constituent models shared by radial, FEM, and FDTD experiments.

Silver: Rakic et al., Applied Optics 37, 5271 (1998), Lorentz--Drude fit.
Alumina: isotropic single-pole Horiba Technical Note 08 parameterization,
as distributed in Meep's materials library. This is not crystalline sapphire's
uniaxial tensor and is not a new fit to a measured sample. Length unit: 0.365 um.
The published coefficients are reused, not optimized against device outputs.
"""
import numpy as np

LAMBDA_UM = 0.365
HC_EV_UM = 1.23984193
AG_PLASMA_EV = 9.01
AG_OSCILLATORS = ((.845, 0., .048), (.065, .816, 3.886),
                  (.124, 4.481, .452), (.011, 8.185, .065),
                  (.840, 9.083, .916), (5.646, 20.29, 2.419))
ALUMINA_POLE_UM = .101476668030774
ALUMINA_STRENGTH = 1.52


def constituents(frequency=1., damping_scale=1.):
    """Return Ag and isotropic Al2O3 epsilon at f=c/L0 units (not omega).

    A damping scale other than one is a causal sensitivity experiment, not
    another measured material. Frequencies must be positive and finite.
    """
    f = np.asarray(frequency, dtype=np.float64)
    if np.any(~np.isfinite(f)) or np.any(f <= 0):
        raise ValueError("frequency must be positive and finite")
    if not np.isfinite(damping_scale) or damping_scale <= 0:
        raise ValueError("damping_scale must be positive and finite")
    energy = HC_EV_UM * f / LAMBDA_UM
    silver = np.ones(f.shape, dtype=np.complex128)
    for strength, resonance, gamma in AG_OSCILLATORS:
        silver += strength * AG_PLASMA_EV**2 / (
            resonance**2 - energy**2 - 1j*damping_scale*gamma*energy)
    pole = LAMBDA_UM / ALUMINA_POLE_UM
    alumina = 1 + ALUMINA_STRENGTH*pole**2/(pole**2-f**2)
    if np.any(~np.isfinite(alumina)):
        raise ValueError("frequency lies on the undamped alumina pole")
    return silver, np.asarray(alumina, dtype=np.complex128)


def effective_tensor(eps_a, eps_b, fill_a=.5):
    """Leading local radial harmonic and tangential arithmetic averages."""
    if not 0 <= fill_a <= 1:
        raise ValueError("fill fraction must lie in [0,1]")
    return (1/(fill_a/eps_a+(1-fill_a)/eps_b),
            fill_a*eps_a+(1-fill_a)*eps_b)


def meep_media(mp, damping_scale=1.):
    """Construct precisely the same causal models in normalized Meep units."""
    if not np.isfinite(damping_scale) or damping_scale <= 0:
        raise ValueError("damping_scale must be positive and finite")
    unit = LAMBDA_UM / HC_EV_UM
    poles = []
    for i, (strength, resonance, gamma) in enumerate(AG_OSCILLATORS):
        frequency = resonance*unit if i else 1e-10
        sigma = strength*(AG_PLASMA_EV*unit/frequency)**2
        cls = mp.DrudeSusceptibility if i == 0 else mp.LorentzianSusceptibility
        poles.append(cls(frequency=frequency, gamma=gamma*unit*damping_scale,
                         sigma=sigma))
    silver = mp.Medium(epsilon=1., E_susceptibilities=poles)
    alumina = mp.Medium(epsilon=1., E_susceptibilities=[
        mp.LorentzianSusceptibility(frequency=LAMBDA_UM/ALUMINA_POLE_UM,
                                   gamma=0., sigma=ALUMINA_STRENGTH)])
    return silver, alumina


def provenance():
    return {"length_unit_um": LAMBDA_UM, "time_dependence": "exp(-i omega t)",
            "silver": "Rakic et al. (1998), published Lorentz-Drude coefficients",
            "silver_doi": "https://doi.org/10.1364/AO.37.005271",
            "alumina": "Horiba TN08 isotropic single-pole model, Meep Al2O3",
            "implementation_reference": "https://github.com/NanoComp/meep/blob/master/python/materials.py",
            "new_fit_performed": False,
            "sample_specific_accuracy_verified": False}
