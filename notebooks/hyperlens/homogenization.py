"""Bounded, constituent-matched radial comparisons for Notebook 05."""
import numpy as np
from scipy.special import jv
from layers import make_bilayer_stack, solve_layered_mode
from materials import constituents, effective_tensor
from hyperlens import solve_shell_mode


def layered_response(periods, termination, damping, orders, a=1., b=3., **solver):
    ea, eb = constituents(damping_scale=damping)
    edges, eps = make_bilayer_stack(a,b,periods,ea,eb,termination=termination)
    modes=[solve_layered_mode(int(m),2*np.pi,edges,eps,**solver) for m in orders]
    cb=[mode.source_coefficients(1.) for mode in modes]
    return dict(C=np.array([v[0] for v in cb]), B=np.array([v[1] for v in cb]),
                T=np.array([v.transfer_dirichlet for v in modes]),
                J=np.array([v.outer_current for v in modes]),
                conditioning=np.array([v.matching_condition for v in modes]))


def effective_response(damping, orders, a=1., b=3., **solver):
    ea, eb=constituents(damping_scale=damping)
    er,ep=effective_tensor(ea,eb)
    modes=[solve_shell_mode(int(m),2*np.pi,a,b,er,ep,**solver) for m in orders]
    cb=[mode.source_coefficients(1.) for mode in modes]
    return dict(C=np.array([v[0] for v in cb]),B=np.array([v[1] for v in cb]),
                T=np.array([v.transfer_dirichlet for v in modes]),
                J=np.array([v.outer_current for v in modes]))


def pair_powers(response, orders, rho=.85, half_angle=.13):
    m=np.asarray(orders)
    s=2*jv(abs(m),2*np.pi*rho)*np.cos(m*half_angle)
    multiplicity=np.where(m==0,1,2)
    output=np.sum(multiplicity*.5*abs(s*response['C'])**2*response['J'])
    work=np.sum(multiplicity/np.pi*(abs(s)**2+np.real(np.conj(s)*s*response['B'])))
    return float(output),float(work)
