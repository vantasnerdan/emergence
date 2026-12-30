"""P301 spin-flavor state on one resolved arm. All dimensions in sqrt(sigma)."""
from math import fsum, pi, sqrt

import numpy as np
from scipy.integrate import cumulative_simpson, simpson, solve_bvp

from rotor import ALPHA_EM, old
from frontier_inputs import DELTA_M_MEV

# String tension in MeV/fm times hbar*c. Quark source in the P299 convention.
UNIT = sqrt(950 * old.HBAR)
DM = DELTA_M_MEV


def asymmetry(g):
    return 2*g*(1-g)/(1+3*g*g)


def bounds():
    lam = 4 - sqrt(1 + 8/(3*pi))
    d = 5 - lam
    s = (d*d-1)/(d*d+1)
    ga = 5*(1+2*s)/9
    # Two-body hydrogen estimate in relative coordinates; see derivation.
    j = sqrt((lam + sqrt(1-s*s))/4)
    dem = -ALPHA_EM*UNIT*j/3
    delta = DM*s + dem
    assert lam <= 2.64028446 and s >= .6955052 and ga >= 1.328339
    assert j < 1.011 and dem > -1.065 and delta > .7238
    assert asymmetry(ga) <= -.1386
    # Independent B2 oscillator projection and oscillation estimate.
    t = 2.640285
    p = sqrt(1-8/(3*pi))
    f = 1/sqrt(1+(5-t)**2)
    u = (p*f*(9-t)+p)/((7-t)*(9-t)-1)
    v = (p+u)/(9-t)
    w = sqrt(u*u+v*v)
    J_ho = sqrt(2/pi)+w*(sqrt((t+1)/2)+2/sqrt(pi))
    assert u < .05065 and v < .06911 and w < .08570 and J_ho < 1.011
    return dict(E2_upper=lam, scalar_lower=s, axial_lower=ga, J_upper=j,
                B2_oscillator=dict(u=u,v=v,w=w,J_upper=J_ho),
                EM_lower_MeV=dem, delta_lower_MeV=delta, A_beta_upper=asymmetry(ga))


def dirac(m_mev=0., vector=0., radius=11., n=12000):
    m = m_mev/UNIT
    # Exclude the anti-confining/Klein regime.
    assert 0 <= vector < .5
    x = np.linspace(1.e-4, radius, 501)

    def ode(t, u, p):
        g, f = u
        e, = p
        return np.array([-(e+m+(1-2*vector)*t)*f, (e-m-t)*g - 2*f/t])

    def bc(a, b, p):
        return np.array([a[0]-1, a[1]-x[0]*(p[0]-m)/3+x[0]**2/4,
                         b[1]*sqrt(1-2*vector)-b[0]])

    init = np.exp(-x*x/2)
    sol = solve_bvp(ode, bc, x, np.array([init, x*init/2]), p=[1.63],
                    tol=2.e-10, max_nodes=30000)
    assert sol.success, sol.message
    e = sol.p[0]
    t = np.linspace(x[0], radius, n+1)
    g, f = sol.sol(t)
    assert min(g) > -1.e-12 and min(f) > -1.e-12

    def integral(y):
        return float(simpson(y, x=t))

    norm = integral(t*t*(g*g+f*f))
    rho = t*t*(g*g+f*f)/norm
    j = 2*t*t*g*f/norm
    s = integral(t*t*(g*g-f*f))/norm
    ga = 5*(1+2*s)/9
    coul = 2*integral(rho/t*cumulative_simpson(rho, x=t, initial=0))
    mag = (4/9)*integral(j/t**2*cumulative_simpson(t*j, x=t, initial=0))
    assert 0 < mag < coul
    de = ALPHA_EM * UNIT * (mag - coul)/3
    delta = fsum([DM*s, de])
    gp, fp = sol.sol(t, 1)
    p2 = integral(t*t*(gp*gp+fp*fp)+2*f*f)/norm
    if m_mev == vector == 0:
        r2 = integral(rho*t*t)
        assert abs(p2-r2) < 1.e-8
        assert abs(e*s-integral(rho*t)) < 1.e-8
        assert abs(e*e-(p2+r2-integral(j))) < 1.e-8
    return dict(m_MeV=m_mev, vector_fraction=vector, E_MeV=e*UNIT, E2=e*e,
                gS=s, gA=ga, A_beta=asymmetry(ga), J=coul, magnetic_kernel=mag,
                EM_MeV=de, delta_np_MeV=delta, three_E_MeV=3*e*UNIT,
                CM_subtracted_MeV=UNIT*sqrt(9*e*e-3*p2))


def check(me, profile):
    bound = bounds()
    arm = dirac()
    finer = dirac(radius=13., n=24000)
    assert max(abs(arm[k]-finer[k]) for k in arm) < 1.e-6
    eps = .2
    derivative = (dirac(eps)["E_MeV"]-dirac(-eps)["E_MeV"])/(2*eps)
    assert abs(derivative-arm["gS"]) < 1.e-6
    assert arm["E2"] < bound["E2_upper"] and arm["gS"] > bound["scalar_lower"]
    assert arm["J"] < bound["J_upper"] and arm["delta_np_MeV"] > bound["delta_lower_MeV"]
    assert arm["CM_subtracted_MeV"] > 938.92
    scale = (me-arm["EM_MeV"])/(DM*arm["gS"])
    assert 0 < scale < 1
    # Charge sharing at an excision sphere. No independent B=1 core can
    # coexist with the entire exterior field. Continuous partitions alone
    # do not give a boundary matching condition.
    cuts = []
    for R in (.2, .4, .6):
        F = profile["sol_fn"](R)[0]
        exterior = (F-.5*np.sin(2*F))/pi
        cuts.append(dict(radius_fpi_inv=R, exterior=exterior, required_core=1-exterior,
                         full_core_mutant=1+exterior))
    assert all(0 < x["required_core"] < 1 < x["full_core_mutant"] for x in cuts)
    return dict(bounds=bound, arm=arm, box_change=finer, FH_derivative=derivative,
                sensitivities=[dirac(m,v) for m,v in ((3.5,0.), (10.,0.), (0.,.2), (0.,.4))],
                ZS_threshold=scale, ZS_half_delta_MeV=.5*DM*arm["gS"]+arm["EM_MeV"],
                charge_partitions=cuts)
