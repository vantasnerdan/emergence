"""Infinite-domain alpha + N test using the row 16 interaction and row 17 core."""
import math
import os

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import numpy as np
from scipy.special import gammainc

import omega
import verify_p300 as p

HC = p.HBAR_C
C = HC**2 / (1.6 * p.M_N_PDG_MEV)
VECTOR = p.G_OMEGA_P282**2 / (4 * math.pi)
SIGMA = 550 / HC
CUTOFF = 1800 / HC


def folded(r, centers, weights, mass):
    """Angular average of four regularized Yukawas. Return r V(r) in MeV fm."""
    def primitive(d):
        lam = CUTOFF
        b = (lam**2 - mass**2) / (2*lam**2)
        return np.exp(-mass*d)/mass - np.exp(-lam*d)*(1/lam + b*(d + 1/lam))
    values = primitive(abs(r[:, None]-centers)) - primitive(r[:, None]+centers)
    return 2 * HC * (values @ (weights/centers))


def core_density(r, F, h):
    # Enclosed normalized winding, exact for a monotone profile.
    edges = np.arange(round(8/h)+1)*h
    f = np.interp(edges, r*p.FM_PER_U, F)
    weights = -np.diff(f - np.sin(2*f)/2)/math.pi
    assert min(weights) > -1e-10 and abs(math.fsum(weights)-1) < 1e-7
    weights = np.maximum(weights, 0)
    return edges[:-1] + h/2, weights/math.fsum(weights)


def bounds(edges, h, density, attraction, error, tail, ceiling):
    # Enclose r V_minus cellwise, using a second-derivative bound on r V.
    lo, hi = edges[:-1], edges[1:]
    upper = np.maximum(0., np.maximum(attraction[:-1], attraction[1:]) + error)
    # Use the maximum of the regularized scalar Yukawa at the origin.
    W = upper[1:] / lo[1:]
    W = np.r_[ceiling, W] * (h/C)
    # Piecewise constant occupied reduced wave. G_0=min(r,s).
    occ = np.zeros_like(lo)
    occ[:len(density)] = np.sqrt(density/h)
    mids = lo + h/2
    left = np.cumsum(h*mids*occ)
    right = np.cumsum((h*occ)[::-1])[::-1]
    a = np.r_[0., left + hi*np.r_[right[1:], 0.]]
    # Integral of min(r,s) within a diagonal cell is h^2 (mid - h/6).
    D = math.fsum(h*occ*(np.r_[0., left[:-1]] + mids*right - h*h*occ/6))
    assert D > 0 and min(np.diff(a)) > -1e-12
    gmin, gmax = np.minimum.outer(lo, lo), np.minimum.outer(hi, hi)
    lower = gmin - np.outer(a[1:], a[1:])/D
    upper = gmax - np.outer(a[:-1], a[:-1])/D
    q = np.maximum(abs(lower), abs(upper))
    g1 = (gmax / 3) * np.minimum(1., gmax / np.maximum(np.maximum.outer(lo, lo), h))
    def hs(kernel):
        return math.sqrt(math.fsum(W * ((kernel**2) @ W))) + tail
    return hs(q), hs(g1)


def evaluate(r, F, strength, h, radius):
    centers, weights = core_density(r, F, h)
    edges = np.arange(round(radius/h)+1)*h
    panels = 4
    nodes = (np.arange(len(weights)*panels) + .5)*(h/panels)
    mass = np.repeat(weights/panels, panels)
    scalar = strength*folded(edges, nodes, mass, SIGMA)
    vector = VECTOR*folded(edges, nodes, mass, p.M_RHO_MEV/HC)
    attraction = scalar - vector
    # For interpolation in r use the full second-derivative bound.
    curvature = 4 * HC * (strength + VECTOR) * 16
    # For both masses |(tY)''| <= 16 fm^-2, and averaging x^2 gives 1/3.
    for m in (SIGMA, p.M_RHO_MEV/HC):
        assert max(m*m, (CUTOFF**2-m*m)/(2*math.e)) < 16
    quadrature = 4*HC*(strength + VECTOR)*(16/3)*(h/panels)**2/24
    error = curvature*h*h/8 + quadrature
    tail = (4*HC*strength*radius/(C*SIGMA*(radius-8))
            * math.fsum(weights*np.exp(-SIGMA*(radius-centers-h/2))))
    ceiling = 4*HC*strength*(CUTOFF-SIGMA)**2/(2*CUTOFF)
    s, higher = bounds(edges, h, weights, attraction, error, tail, ceiling)
    # Independent variational controls using u = r^(l+1) exp(-b r).
    def trial(ell, b, multiplier):
        norm = math.factorial(2*ell+2) / (2*b)**(2*ell+3)
        moment = math.factorial(2*ell+1) / (2*b)**(2*ell+2)
        cells = moment * np.diff(gammainc(2*ell+2, 2*b*edges))
        potential = vector-multiplier*scalar
        vmax = np.maximum(potential[:-1], potential[1:]) + multiplier*error
        exterior = 4*HC*VECTOR*math.exp(-p.M_RHO_MEV*(radius-8)/HC)/(radius-8)
        return C*b*b + math.fsum(cells*vmax)/norm + exterior
    return dict(h_fm=h, radius_fm=radius, rms_fm=math.sqrt(math.fsum(weights*centers**2) + h*h/12),
                tail_norm_upper=tail, projected_s_upper=s, p_and_higher_upper=higher,
                unprojected_s_trial_upper_MeV=trial(0, 0.95, 1),
                enhanced_p_trial_upper_MeV=trial(1, 1.6, 1.5))


def check(row16):
    report = {}
    for label, k in (("p282", p.KAPPA4_P282), ("p298", p.KAPPA4_P298)):
        strength = row16["conditional_observables"][label+"_gA"]["g_sigma_sq_4pi_fitted"]
        rows = []
        for grid, h, radius in ((3000, .01, 10.), (6000, .008, 12.)):
            r, F = omega.solve_core(k, grid=grid)
            rows.append(evaluate(r, F, strength, h, radius))
            row = rows[-1]
            assert 0 < row["tail_norm_upper"] < 1e-7
            assert 0 < row["projected_s_upper"] < .95
            assert 0 < row["p_and_higher_upper"] < .95
            assert row["unprojected_s_trial_upper_MeV"] < 0
            assert row["enhanced_p_trial_upper_MeV"] < 0
        assert abs(rows[0]["rms_fm"]-rows[1]["rms_fm"]) < 1e-4
        report[label] = rows
    return report
