"""P306. Boundary currents and shadow freeze-in on the P303–305 branch."""
import os

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

import json
import math
import sys
from math import exp, fsum, hypot, log, pi, sqrt
from pathlib import Path

import numpy as np
from scipy.integrate import quad, simpson, solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import k1, k1e, roots_genlaguerre, roots_legendre

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
from frontier_inputs import (ALPHA_Z_INV, B_CHI, G2, GY, M, M_CHI_GEV, MZ_GEV, baseline,
                             SIN2_W, S_STAR, U_MEV, V_EW)
from feedback import feedback

P299 = ROOT / "proposals/P299-running-coupling-weak-decays/attempts"
sys.path.insert(0, str(P299 / "0002"))
from verify_p299_v2 import old, rate

U = U_MEV / 1000
EXPANSION = 2.742e8 * M_CHI_GEV  # Omega h² / asymptotic particle yield
TARGET = .12
TC, TR = 160., 200.


def receipt(pid, key):
    [path] = (ROOT / "proposals").glob(pid + "-*/attempts/0001/results.json")
    return json.loads(path.read_text())[key]


def old_tower():
    """Count all open charged partners of one P290 electron through the Z pole."""
    length = quad(lambda s: 1 / old.a_warp(s), -S_STAR, S_STAR)[0]
    masses = old.solve_kk_tower_prufer(96, M, length) * U
    assert np.all(np.diff(masses) > 0) and masses[-1] > MZ_GEV / 2
    assert abs(masses[1] - 1.077661) < 1e-6
    heavy = masses[1:]
    gamma0 = (G2**2 + GY**2) * MZ_GEV * SIN2_W**2 / (12*pi)
    assert 70 < 1000 * gamma0 < 72

    def delta_R(energy):
        r = (heavy/energy)**2
        return fsum((1 + 2*r) * np.sqrt(np.maximum(0., 1 - 4*r)))

    table = {str(E): delta_R(E) for E in [2., 3., 5., 10., MZ_GEV]}
    assert table["2.0"] == 0 and table["5.0"] > 2
    beta = np.sqrt(np.maximum(0., 1 - 4*(heavy/MZ_GEV)**2))
    floor = gamma0 / 2 * fsum(beta**3)
    assert floor > 1.0
    residues = receipt("P299", "row_24_weak_muon_decay")["wronskian_endpoint_residues"]
    raw = [r["b2_wronskian"] / (1+r["lam_n"]**2)**2 for r in residues]
    assert .9999034 < raw[0]/fsum(raw) < .99990351
    return {"first_partner_GeV": masses[1], "open_at_Z": int(np.count_nonzero(beta)),
            "Lambda_U_five_mode_light_upper_bound": raw[0]/fsum(raw),
            "Delta_R_photon_only": table, "massless_vector_singlet_MeV": 1e3*gamma0,
            "pure_singlets_width_GeV": gamma0 * delta_R(MZ_GEV),
            "arbitrary_left_mixing_floor_GeV": floor}


def strip(v, m_ref, modes=512):
    """Flat strip with opposite endpoint projectors and one subgap root."""
    y = brentq(lambda z: v*z/math.sinh(z) - m_ref, 1., 20., xtol=1e-14)
    x = y / math.tanh(y)
    assert 7.6 < x < 7.7 and abs(x*x - y*y - (m_ref/v)**2) < 3e-14

    def root(n, sign):
        a = (n + .5)*pi
        # k = (n+1/2)pi - atan(sign*x/k) avoids the poles of cot(k).
        return brentq(lambda k: k-a + math.atan(sign*x/k),
                      n*pi if n else pi/2, (n+1)*pi, xtol=1e-14)

    k = np.array([root(n, 1) for n in range(1, modes)])
    masses = np.r_[m_ref, v*np.hypot(k, x)]
    b2 = np.r_[2*y*y/(x-(m_ref/v)**2), 2*k*k/(k*k + x*x - x)]
    for z, b in zip([y, *k[:5]], b2[:6], strict=True):
        f = math.sinh if z == y else math.sin
        integral = quad(lambda t: (f(z*t) / f(z))**2, 0, 1, epsabs=1e-13)[0]
        assert abs(integral*b - 1) < 1e-12
    negative = [v*hypot(x, root(n, -1)) for n in range(modes)]
    log_ratio = fsum(log(a/b) for a, b in zip(negative, masses, strict=True))
    corrected = log_ratio + 2*x/(pi*pi*modes)
    assert abs(corrected - x) < 1e-7 and masses[1] > 1e3
    return masses, b2, {"x": x, "ell_W": U/v, "m_ref_GeV": m_ref,
                        "partner_GeV": masses[1], "light_b2": b2[0],
                        "area_per_parent_tower": 2*x/(3*pi),
                        "KK_area_with_tail": 2*corrected/(3*pi),
                        "KK_area_raw": 2*log_ratio/(3*pi), "KK_modes": modes,
                        "Delta_R_at_Z": 0.0 if masses[1] > MZ_GEV/2 else 1.0}


def channel(masses, b2, scale):
    """Choose the real mode phases to make the endpoint values positive."""
    h = np.sqrt(b2) / (1 + (masses/scale)**2)
    return np.kron(np.eye(3), (h / sqrt(fsum(h*h)))[:, None])


def strip_location(v):
    warp = old.a_warp

    def outer(inner):
        return .4 * math.acosh((10*warp(inner))**2.5)

    def length(inner):
        return quad(lambda s: 1/warp(s), inner, outer(inner), epsabs=1e-15)[0]

    start = brentq(lambda s: length(s) - U/v, S_STAR, 15)
    assert abs(length(start)*v/U-1) < 1e-12
    return {"s_inner": start, "s_outer": outer(start),
            "a_inner": warp(start), "a_outer": warp(outer(start))}


def mass_split(A, masses, light, v):
    """Split a diagonal Dirac mass in the mass basis, using the LH isometry."""
    diagonal = np.concatenate([np.r_[m, masses[1:]] for m in light])
    yukawa = sqrt(2)/v * A.conj().T * diagonal
    chiral = A @ yukawa * (v/sqrt(2))
    bare = np.diag(diagonal) - chiral
    assert np.max(abs(A.conj().T @ bare)) < 1e-10
    assert np.max(abs(bare+chiral-np.diag(diagonal))) < 1e-10
    # A bare mass for the whole tower is forbidden by the same projection.
    bad = np.linalg.norm(A.conj().T * diagonal)
    assert bad > 1
    return {"bare_projection_below_GeV": 1e-10, "all_bare_defect_GeV": bad,
            "yukawa_frobenius": np.linalg.norm(yukawa)}


def pole_widths(mw, charged, neutrinos, E0, N0, higgs):
    """All accessible tree-level fermion channels with P305 quark masses and CKM."""
    def phase_w(first, second):
        r, t = (first[:, None]/mw)**2, (second[None, :]/mw)**2
        assert max(first) + max(second) < mw
        return np.sqrt((1-r-t)**2-4*r*t)*(1-(r+t)/2-(r-t)**2/2)

    currents = E0 @ N0.conj().T
    pe = E0 @ E0.conj().T
    pn = N0 @ N0.conj().T
    assert max(abs(pe - np.diag(pe.diagonal())).flat) < 1e-12
    w0 = G2**2 * mw / (48*pi)
    z0 = (G2**2+GY**2)*MZ_GEV / (24*pi)
    w = w0 * abs(currents)**2 * phase_w(charged, neutrinos)
    znu = z0 * fsum((abs(pn/2)**2).flat)
    left, right = SIN2_W - pe.diagonal().real/2, SIN2_W
    r = (charged/MZ_GEV)**2
    ze = z0*np.sqrt(1-4*r)*((left**2+right**2)*(1-r)+6*r*left*right)
    _, up, down = np.array(higgs["charged_u_d_GeV"])
    assert up[-1] > MZ_GEV
    up = up[:2]
    wq = 3*w0*np.array(higgs["ckm_abs"])[:2]**2*phase_w(up, down)
    zq = []
    for masses, t3, q in [(up, .5, 2/3), (down, -.5, -1/3)]:
        r = (masses/MZ_GEV)**2
        left, right = t3-q*SIN2_W, -q*SIN2_W
        zq.extend(3*z0*np.sqrt(1-4*r)*((left**2+right**2)*(1-r)+6*r*left*right))
    assert 0 < fsum(w.flat) < 3*w0 and 0 < znu < 3*z0/4
    return {"W_leptons_GeV": w.tolist(), "Z_charged_GeV": ze.tolist(),
            "W_quarks_GeV": wq.tolist(), "Z_quarks_GeV": zq,
            "Z_invisible_GeV": znu, "W_total_free_quarks_GeV": fsum(w.flat)+fsum(wq.flat),
            "Z_total_free_quarks_GeV": fsum(ze)+znu+fsum(zq)}


def algebra(E, N):
    """Evaluate the block products for T+, T-, 2T3 and Y."""
    T = N @ E.conj().T
    P, R = N @ N.conj().T, E @ E.conj().T
    # Y_neutral = -P/2, Y_charged = -I + R/2
    residuals = (P@P-P, R@R-R, T@T.conj().T-P, T.conj().T@T-R,
                 P@T+T@R-2*T, -P@T/2 + T - T@R/2)
    return max(float(np.max(np.abs(a))) for a in residuals)


def ward(mw, cases):
    """Test both spin polarizations using positive-energy on-shell projectors."""
    eye = np.eye(2)
    sx = np.array([[0, 1], [1, 0]])
    sy = np.array([[0, -1j], [1j, 0]])
    sz = np.diag([1, -1])
    g0 = np.diag([1, 1, -1, -1])
    spatial = [np.kron(1j*sy, s) for s in (sx, sy, sz)]
    g5 = 1j*g0 @ spatial[0] @ spatial[1] @ spatial[2]
    left, right = (np.eye(4)-g5)/2, (np.eye(4)+g5)/2

    def slash(m, vec):
        return hypot(m, *vec)*g0 - sum(p*g for p, g in zip(vec, spatial, strict=True))

    errors, mutations = [], []
    for mi, mo, amp in cases:
        p = slash(mi, [.3*mi, -.4*mi, .7*mi])
        q = slash(mo, [-.1*mi, .8*mi, .2*mi])
        out, inc = q + mo*np.eye(4), p + mi*np.eye(4)
        lhs = G2/sqrt(2) * amp * out @ (p-q) @ left @ inc
        gold = sqrt(2)/V_EW * amp * out @ (mi*right - mo*left) @ inc
        wrong = sqrt(2)/V_EW * amp * out @ (mi*left - mo*right) @ inc
        size = np.linalg.norm(lhs)
        assert size > 0
        errors.append(np.linalg.norm(lhs - mw*gold)/size)
        mutations.append(np.linalg.norm(lhs - mw*wrong)/size)
    assert max(errors) < 2e-13 and min(mutations) > 0.1
    return {"transitions": len(cases), "relative_error_below": 2e-13,
            "swapped_chirality_min_error": min(mutations)}


def thresholds(branches, masses_MeV, weights, gmax, strip_me, vud):
    """P299 rates, rescaled at the amplitude level with one lepton vertex."""
    assert set(branches) == {"P282", "P298", "core"}
    samples = {}
    for label, branch in branches.items():
        for name, me in [("P304", branch["m_e_MeV"]), ("strip", strip_me)]:
            delta, ga = branch["delta_np_MeV"], branch["gA"]
            out = rate(me, delta, ga, masses_MeV, weights)
            for spin in ("singlet_s_inv", "triplet_s_inv"):
                out[spin] *= (gmax*1e-6 / old.G_MU_PHYS)**2 * vud**2/old.V_UD_SQ_ILLUST
            out.update(m_e_MeV=me, A_beta=2*ga*(1-ga)/(1+3*ga*ga))
            assert all(out["H_capture"]) == (label != "core")
            assert all(out["free_beta_minus"]) == (label == "core")
            samples[f"{label}_{name}"] = out
    split = strip_me + (masses_MeV[0] + masses_MeV[1])/2
    one = rate(strip_me, split, 1., masses_MeV, weights)["free_beta_minus"]
    assert one == [True, False, False]
    return {"branches": samples, "single_neutrino_control": one}


def weak(higgs, branches):
    v = higgs["v_GeV"]
    mw, gmax = G2*v/2, 1/(sqrt(2)*v*v)
    assert abs(mw-79.95338) < 1e-5 and abs(1e5*gmax-1.174615) < 1e-6
    charged = np.array(higgs["charged_u_d_GeV"][0])
    assert np.max(abs(charged/charged[0] - higgs["charged_ratios"])) < 1e-9
    assert abs(charged[0]*1000 - baseline("P295")["matched"]["mass_MeV"]) < 1e-8
    neutrinos = np.array(higgs["neutrino_eV"])*1e-9
    pmns = np.array(higgs["pmns_re"]) + 1j*np.array(higgs["pmns_im"])
    assert np.max(abs(pmns@pmns.conj().T - np.eye(3))) < 1e-10
    assert np.max(abs(abs(pmns)**2 - higgs["pmns_abs2"])) < 1e-10
    masses, b2, result = strip(v, max(charged))
    E = channel(masses, b2, v)
    N = E @ pmns.conj().T
    n = len(masses)
    err = max(np.max(abs(A.conj().T @ A - np.eye(3))) for A in (N, E))
    # Cut down the matrices only for an independent direct block multiplication.
    e = channel(masses[:24], b2[:24], v)
    nu = e @ pmns.conj().T
    assert err < 1e-12 and algebra(e, nu) < 1e-12
    mutated = [algebra(1.05*e, nu), algebra(e, .90*nu)]
    assert min(mutated) > .09
    bad_w = fsum((abs(1.05*e @ nu.conj().T)**2).flat)
    assert bad_w > 3.3

    T_light = N[::n] @ E[::n].T
    population = [fsum(abs(row)**2) for row in T_light.T]
    gmu = gmax*sqrt(population[0]*population[1])
    leakage = 1-population[0]*population[1]
    # b_n² < 2 and k_n > nπ. Bound the discarded weight of each normalized leg.
    tail = 2*(1+(max(charged)/v)**2)**2/(3*pi**4*b2[0]*(n-1)**3)
    assert 0 < leakage + 4*tail < 7.2e-5
    assert 0 < gmu < gmax
    bound = (1+(masses[0]/v)**2)**2/(2*b2[0]*(1+result["x"]**2)**1.5)
    assert 1-E[0, 0]**2 + tail < bound < 7.2e-5
    broad = channel(masses, b2, 10*v)
    assert 1-broad[0, 0]**2 > .01
    # Every tested light and first-heavy charged transition, in both directions.
    cases = []
    for j in range(3):
        for i in range(3):
            for a, b in [(0, 0), (0, 1), (1, 0), (1, 1)]:
                cases.append((masses[a] if a else charged[j],
                              masses[b] if b else neutrinos[i],
                              N[n*i+b] @ E[n*j+a]))
    weights = abs(T_light[:, 0])**2
    assert min(weights) > 0 and np.all(np.diff(neutrinos) > 0)
    widths = gmu**2*charged[1]**5 * old.muon_f((charged[0]/charged[1])**2)/(192*pi**3)
    result.update(charged_GeV=charged.tolist(), M_W_GeV=mw, G_max_GeV_m2=gmax,
                  G_mu_tree_GeV_m2=gmu, tree_muon_lifetime_us=1e3*old.HBAR_MEV_S/widths,
                  Lambda_b_GeV=v, light_probabilities=population, rate_leakage=leakage,
                  per_leg_bound=bound, omitted_per_leg_bound=tail,
                  per_leg_leakage=1-E[0, 0]**2, broad_filter_loss=1-broad[0, 0]**2,
                  electron_neutrino_weights=weights.tolist(), unnormalized_errors=mutated,
                  unnormalized_W_weight=bad_w, location=strip_location(v),
                  charged_mass=mass_split(e, masses[:24], charged, v),
                  neutral_Dirac_EFT=mass_split(nu, masses[:24], neutrinos, v),
                  pole_widths=pole_widths(mw, charged, neutrinos, E[::n], N[::n], higgs),
                  ward=ward(mw, cases), isometry_and_algebra_error_below=1e-12,
                  P299=thresholds(branches, (neutrinos*1000).tolist(), weights, gmax,
                                  float(charged[0]*1000), higgs["ckm_abs"][0][0]))
    return result, masses


def transmission(gravity):
    """Independent winding sum and static transmission on the transferred interval."""
    L, b = gravity["L_chi"], B_CHI
    h = exp(-b*L/2)
    ode = solve_ivp(lambda z, y: -b*y, (0, L/2), [1.], method="DOP853",
                    rtol=1e-12, atol=1e-27)
    assert ode.success and abs(ode.y[0, -1]/h-1) < 1e-10
    terms = []
    for k in range(1, 12, 2):
        u = 1/(2*k*L)
        terms.append(h**(4*k)/k*(2*b*b*u*u + 6*b*u**3 + 6*u**4))
    vacuum = U**4/(4*pi*pi)*fsum(terms)
    assert abs(vacuum/gravity["V_swap_GeV4"]-1) < 1e-10
    # At r=1 the normalized light eigenvector has equal X and Z content.
    gap = 2e4
    mass = M_CHI_GEV**2*np.eye(2) + gap**2*np.array([[1., -1.], [-1., 1.]])
    m2, modes = np.linalg.eigh(mass)
    assert abs(m2[0]/M_CHI_GEV**2-1) < 1e-8 and sqrt(m2[1]) > 100*TR
    assert abs(modes[1, 0]**2 - .5) < 1e-14
    for n in range(1, 8):
        assert abs(quad(lambda z: math.cos(n*pi*z/L), 0, L)[0]) < 1e-13
    return h, {"h_b": h, "V_swap_GeV4": vacuum, "heavy_pole_GeV": sqrt(m2[1]),
               "r": 1., "mediator_fraction": modes[1, 0]**2,
               "thermal_Boltzmann_factor": exp(-sqrt(m2[1])/TR)}


def width(m, trilinear):
    if m <= 2*M_CHI_GEV:
        return 0.
    return 3*trilinear**2*sqrt(1-(2*M_CHI_GEV/m)**2)/(32*pi*m)


def reference(grav, higgs, h):
    """Constant radiation bath, one aligned Higgs and Maxwell-Boltzmann statistics."""
    m = higgs["masses_GeV"][0]
    v, dof = higgs["v_GeV"], 106.75
    H = sqrt(pi*pi*dof/(90*grav["D_GeV2"]))*m*m
    gamma = width(m, v*h)
    assert width(2*M_CHI_GEV, v*h) == 0
    y = 135*gamma/(4*pi**3*dof*H)
    integral = quad(lambda x: x**3*k1(x), 0, math.inf, epsrel=1e-11, epsabs=1e-12)[0]
    numeric = 45*gamma*integral/(2*pi**4*dof*H)
    omega = EXPANSION*y
    assert abs(numeric/y-1) < 1e-11
    assert abs(omega/(.40073*(v/246.22)**2)-1) < 1e-5
    old_length = baseline("P290", "0001")["pillar1_warped_dirac_electron"]["Z_tot"]
    old_omega = omega*exp(-B_CHI*(old_length-grav["L_chi"]))
    return {"Omega_h2_c1": omega, "Omega_h2_original_length": old_omega,
            "Omega_h2_246_22_reference": omega*(246.22/v)**2,
            "target_Y": TARGET/EXPANSION, "c_matched": sqrt(TARGET/omega),
            "width_over_H_matched": gamma/H*TARGET/omega, "K1_moment": integral}


def scalar_data(higgs):
    v, vevs = higgs["v_GeV"], np.asarray(higgs["vevs_GeV"])
    R = np.asarray(higgs["mixing"])
    assert abs(v/V_EW - 1) < 1e-12 and abs(fsum(vevs**2)/v**2 - 1) < 1e-12
    assert R.shape == (len(vevs), len(vevs))
    assert np.max(abs(R.T@R-np.eye(len(vevs)))) < 1e-10
    projection = np.array([abs(fsum(column*vevs)/v) for column in R.T])
    assert abs(fsum(projection**2)-1) < 1e-10
    even, odd = (np.asarray(higgs[k]) for k in ("masses_GeV", "odd_charged_masses_GeV"))
    assert len(odd)+1 == len(even) == len(vevs)
    assert even[4:].min() > 50*TR and odd[3:].min() > 50*TR
    assert higgs["non_doublet_alignment_GeV"] > 50*TR
    assert max(even[:4]) < 2*min(even[0], min(odd[:3]))
    return projection, np.r_[even[:4], odd[:3]]


class Bath:
    """Ideal gas EOS with vacuum pole masses. Derivatives at fixed masses."""
    def __init__(self, higgs, scalars, tower):
        charged, up, down = higgs["charged_u_d_GeV"]
        # photon and gluons, W and Z, projected scalars, neutrinos, charged fermions, KK.
        kk = tower[1:][tower[1:] <= 50*TR]
        masses = np.r_[0., G2*higgs["v_GeV"]/2, MZ_GEV, scalars,
                       0., charged, up, down, kk]
        self.g = np.r_[18, 6, 3, [1]*4, [3]*3, 6, [4]*3, [12]*6, [24]*len(kk)]
        self.sign = np.where(np.arange(len(masses)) < 10, 1., -1.)[:, None]
        u, weights = roots_legendre(96)
        self.u = 25*(1+u)
        self.measure = 25*weights*self.u**2
        self.masses = masses[:, None]

    def __call__(self, T):
        z = self.masses/T
        e = np.hypot(z, self.u)
        a = np.exp(-e)
        f = a/(1-self.sign*a)
        rho = 15/pi**4*fsum(self.g*((e*f)@self.measure))
        gs = 45/(4*pi**4)*fsum(self.g*(((e+self.u**2/(3*e))*f)@self.measure))
        derivative = 45/(4*pi**4)*fsum(self.g*((z*z*f*(1+self.sign*f))@self.measure))
        return gs, rho, 1+derivative/(3*gs)


def bose_decay(z):
    """First inverse-energy moment of an equilibrium parent."""
    return fsum(k1(n*z)/n for n in range(1, 1+int(46/z)))


class Scatter:
    """HH† collision density divided by 3 lambda² T⁴/(64 pi).

    Expanding both incoming Bose factors and rescaling each four-momentum
    gives a sum of one-dimensional invariant-mass integrals. See derivation.
    """
    def __init__(self, order):
        self.t, self.weights = roots_genlaguerre(order, .5)

    def pair(self, i, j, z, proj, strength, threshold):
        a, b = z[i], z[j]
        n = np.arange(1, int(42/a)+1)
        m = np.arange(1, int(42/b)+1)
        boost = np.add.outer(n*a, m*b)
        keep = boost <= 42
        if not np.any(keep):
            return 0.
        base = boost[keep, None]
        nm = np.multiply.outer(n, m)[keep, None]
        d = self.t*(2*base+self.t)/nm
        s = d+(a+b)**2
        phase = np.sqrt((d/self.t)*(d+4*a*b)*(1-threshold/s))
        # Symmetric quartic approximation. No s-channel pole lies on this cut.
        if i == j:
            amplitude = 1.
            if strength > 0:
                for k, r in enumerate(proj):
                    amplitude += strength*r*r*(1+2*(i == k))/(s-z[k]**2)
        else:
            amplitude = strength*proj[i]*proj[j]*(1/(s-z[i]**2)+1/(s-z[j]**2))
        integrand = phase*k1e(base+self.t)*amplitude**2
        return fsum((integrand @ self.weights)*np.exp(-base[:, 0])/nm[:, 0])/(8*pi**4)

    def __call__(self, z, proj, strength, threshold, restored):
        values = []
        for i in range(len(z)):
            # One radial + three real Goldstones above Tc, odd/charged triplets.
            count = 3 if i >= 4 else 1 + 3*int(i == 0 and restored)
            values.append(count*self.pair(i, i, z, proj, strength, threshold))
            if i < 4 and strength > 0:
                for j in range(i):
                    values.append(2*self.pair(i, j, z, proj, strength, threshold))
        return fsum(values)


def collision_checks():
    """Independent BE phase-space checks in the massless-daughter limit."""
    calc = Scatter(48)
    for z in [.9, 2.5, 6.]:
        moment = quad(lambda u: u*u/(hypot(u,z)*math.expm1(hypot(u,z))),
                      0, 60, epsabs=1e-13)[0]
        assert abs(z*bose_decay(z)/moment-1) < 1e-11
        pair = calc.pair(0, 0, [z], [1], 0, 0)
        assert abs(pair/(moment/(2*pi*pi))**2-1) < 1e-8


def thermal_history(grav, higgs, tower, h, resolution):
    """Forward evolution in log(TR/T) for c=1. Scale state by Omega/Y."""
    projection, scalars = scalar_data(higgs)
    bath = Bath(higgs, scalars, tower)
    scatter = Scatter(24*resolution)
    D, L = grav["D_GeV2"], grav["L_chi"]
    v, mh = higgs["v_GeV"], scalars[0]
    # Local-portal control. Count a fixed subset kinematically open at all T.
    nmax = int(sqrt((mh/2)**2-M_CHI_GEV**2)*L/(pi*U))
    kk = np.hypot(M_CHI_GEV, np.arange(nmax+1)*pi*U/L)
    assert kk[-1] < mh/2 < hypot(M_CHI_GEV, (nmax+1)*pi*U/L)
    eos = {}
    for T in (5., 20., 60., TC, TR):
        gs, rho, jac = bath(T)
        step = 1e-4
        fd = log(bath(T*exp(step))[0]/bath(T*exp(-step))[0])/(6*step)
        assert abs(jac - (1+fd)) < 1e-8 and jac > 1
        eos[str(T)] = [gs, rho, jac]

    def source(T, symmetric):
        gs, rho, jac = bath(T)
        H = sqrt((pi**2*rho*T**4/30+grav["V_swap_GeV4"])/(3*D))
        entropy = 2*pi**2*gs*T**3/45
        fraction = 0. if symmetric else max(0., 1-(T/TC)**2)
        vT = v*sqrt(fraction)
        poles = np.sqrt(scalars**2+.4*T*T)
        z = poles/T
        decay = []
        for mass, ratio, overlap in zip(poles[:4], z[:4], projection[:4], strict=True):
            density = mass**2*T/pi**2 * bose_decay(ratio)
            decay.append(density*width(mass, vT*h*overlap))
        full = fsum(decay)
        local = decay[0]*fsum(np.sqrt(1-(2*kk/poles[0])**2))/sqrt(1-(2*M_CHI_GEV/poles[0])**2)
        scattering = 3*h*h*T**4/(64*pi)*scatter(
            z, projection[:4], (mh/T)**2*fraction, (2*M_CHI_GEV/T)**2, symmetric)
        factor = EXPANSION*jac/(entropy*H)
        return factor*np.array([decay[0], fsum(decay[1:]), scattering,
                                (full+scattering)/jac, local])

    # The particle count has a prescribed step at TC. No interpolation across it.
    total = np.zeros(5)
    independent = np.zeros(5)
    windows = {}
    max_slope = 0.
    for high, low, symmetric, n in [(TR, TC, True, 16), (TC, 2., False, 112)]:
        u = np.linspace(0., log(high/low), n*resolution+1)
        table = np.array([source(high*exp(-x), symmetric) for x in u])
        assert np.min(table) >= 0
        max_slope = max(max_slope, np.max(np.sum(table[:, :3], axis=1)))
        independent += simpson(table, x=u, axis=0)
        spline = CubicSpline(u, table)
        sol = solve_ivp(lambda t, y: spline(t), (0., u[-1]), total, dense_output=True,
                        method="DOP853", rtol=1e-10, atol=1e-14, max_step=u[1])
        assert sol.success
        total = sol.y[:, -1]
        for T in (TR, TC, 60., 20., 5.):
            if low < T <= high:
                windows[T] = fsum(sol.sol(log(high/T))[:3])
    omega = fsum(total[:3])
    assert abs(fsum(independent[:3])/omega-1) < 1e-5
    assert total[4] > 50*omega > 0 and 0 < total[3] < omega
    assert total[1] > 0 and 0 < total[2] < total[0]
    finite = {str(T): omega-w for T, w in windows.items()}
    assert all(x > y for x, y in zip(list(finite.values()), list(finite.values())[1:]))
    return {"Omega_h2_c1": omega, "decays_125": total[0], "decays_extra": total[1],
            "HH_scatter": total[2], "without_entropy_derivative": total[3],
            "local_open_NN_levels": nmax+1, "local_number_Omega_lower_bound": total[4],
            "finite_TR_c1": finite, "peak_dY_dlog_TR_over_T": max_slope/EXPANSION,
            "eos_gs_grho_jacobian": eos, "simpson_c1": fsum(independent[:3])}


def relic(grav, higgs, tower):
    h, portal = transmission(grav)
    benchmark = reference(grav, higgs, h)
    collision_checks()
    coarse = thermal_history(grav, higgs, tower, h, 1)
    thermal = thermal_history(grav, higgs, tower, h, 2)
    for key in ("Omega_h2_c1", "HH_scatter", "decays_125", "decays_extra"):
        assert abs(coarse[key]/thermal[key]-1) < 2e-5, (key, coarse[key], thermal[key])
    omega = thermal["Omega_h2_c1"]
    c = sqrt(TARGET/omega)
    assert .3 < c < .8 and abs(c*c*omega-TARGET) < 1e-14
    assert thermal["peak_dY_dlog_TR_over_T"]*c*c < 1e-8
    # Residual nonrelativistic parents. Count one stable daughter per decay.
    initial, residual = .25*TARGET/EXPANSION, 1.2*TARGET/EXPANSION
    decay = solve_ivp(lambda t, y: [-y[0], y[0]], (0., 40.), [residual, initial],
                      method="DOP853", atol=1e-25, rtol=1e-11)
    assert decay.success and abs(decay.y[1, -1]/(initial+residual)-1) < 1e-12
    assert residual*EXPANSION > TARGET and initial*EXPANSION+omega*c*c > TARGET
    return {"portal": portal, "constant_gstar": benchmark, "thermal": thermal,
            "coarse_c1": coarse["Omega_h2_c1"], "c_matched": c, "lambda_matched": c*h,
            "Omega_h2_at_half": omega/4, "c0_at_r1": 2*c,
            "initial_shadow_Y": initial, "c_with_initial": sqrt((TARGET-initial*EXPANSION)/omega),
            "initial_mediator_Y": residual,
            "Omega_min_from_mediator": residual*EXPANSION,
            "Omega_h2_with_both_at_match": decay.y[1, -1]*EXPANSION+c*c*omega}


def evaluate():
    gravity = receipt("P303", "transfer")
    baryons = receipt("P304", "weak_inputs")
    higgs = receipt("P305", "transfer")
    flavor = receipt("P305", "flavor")
    higgs.update({k: flavor[k] for k in ("charged_u_d_GeV", "ckm_abs")})
    strip_result, tower = weak(higgs, baryons)
    relic_result = relic(gravity, higgs, tower)
    transfer = {k: value for k, value in higgs.items() if k != "mixing"}
    transfer["projection"] = scalar_data(higgs)[0].tolist()
    return {"upstream": {"P303": gravity, "P304": baryons, "P305": transfer},
            "inputs": {"U_MeV": U_MEV, "S": S_STAR, "M": M, "b": B_CHI,
                       "m_chi_GeV": M_CHI_GEV, "g2": G2, "gY": GY, "M_Z_GeV": MZ_GEV,
                       "alpha_Z_inv": ALPHA_Z_INV, "sin2_W": SIN2_W, "Tc_GeV": TC, "TR_GeV": TR},
            "P290": old_tower(), "W3": strip_result, "relic": relic_result,
            "feedback": feedback(relic_result["c_matched"], strip_result["charged_GeV"][0]*1000)}


if __name__ == "__main__":
    result = evaluate()
    (HERE / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print("[PASS] P306 isometric currents, thermal relic, portal feedback")
