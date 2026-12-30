"""P303. Locked high strip and shifted shadow interval. All energies in GeV."""
import argparse
import json
import os
from math import exp, expm1, fsum, hypot, isclose, log, pi, sqrt, tanh
from pathlib import Path
import sys

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import mpmath as mp
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.linalg import eigh
from scipy.optimize import brentq
from scipy.special import zeta

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "scripts"))
from frontier_inputs import U_MEV, S_STAR, M, B_CHI, M_CHI_GEV, V_EW, baseline

# Reuse the integrated transfer, odd-winding kernels and Prüfer root. No
# historical main() or historical stationary-point assumption is invoked.
for attempt in ("P293-two-face-cosmology/attempts/0001",
                "P294-shadow-dark-matter/attempts/0002"):
    sys.path.insert(0, str(ROOT / "proposals" / attempt))
import verify_p293 as ir
from verify_p294_v2 import pole

U = U_MEV * 1e-3
D_TARGET = (2.435e18)**2
H0 = 1.44e-42
OMEGA = 0.685
HC = 1.973269804e-16  # GeV m
WIDTH = log(10)
A = U**2 / (48 * pi**2)
F0 = 7 * zeta(3) / 4
STIFFNESS = 1000 * V_EW  # additional matched scale, varied below


def integral(f, a, b):
    return quad(f, a, b, epsabs=0., epsrel=2e-12)[0]


def ell(y, d):
    return integral(lambda t: 1 / ir.warp(y+t), 0, d)


def swap(length, b=B_CHI):
    winding = ir.shadow_odd_winding(length, b)
    return U**4 * winding["J_b"] / (32*pi**2)


def sky(length, D):
    w = ir.shadow_odd_winding(length, B_CHI)
    f, j = ir.shadow_direct_q_quadrature(length, B_CHI)
    assert isclose(f, w["F_b"], rel_tol=1e-11) and isclose(j, w["J_b"], rel_tol=1e-11)
    H = sqrt(swap(length) / (3*D))
    gap = U_MEV * (hypot(B_CHI, pi/(2*length)) - B_CHI)
    return {"L": length, "V_GeV4": swap(length), "H_GeV": H,
            "H_inverse_Gpc": HC/H/3.08567758149e25, "Omega": (H/H0)**2,
            "mixed_minus_RR_MeV": gap}


def strip(y, d, f_vis, length, lift=0.):
    l = ell(y, d)
    # Optional common lift removes even the neutral RR zero pole.
    # F(x) = F(0) - int_0^x 2t log(coth^2 t) dt, x=M*l.
    x = lift*l
    loss = x*x * integral(lambda u: -4*u*log(tanh(u*x)), 0, 1) if x else 0.
    f = F0 - loss
    uv = A*f/l**2
    sh = ir.shadow_odd_winding(length, B_CHI)
    D = fsum((uv, A*f_vis[0], A*sh["F_b"]))
    dinv = 1/ir.warp(y+d)
    de = np.array([0, dinv-1/ir.warp(y), dinv, 0]) / l
    correction = 4*x*x*log(tanh(x))/f if x else 0.
    dlog = uv/D * (-2 + correction) * de
    dlog[0] = A*f_vis[1]/D
    dlog[3] = A*sh["dF_dL"]/D
    return D, l, dlog, loss/F0


def solve():
    L = ir.conformal_length(S_STAR)
    assert isclose(F0/L**2, baseline("P292")["ceiling"], rel_tol=1e-13)
    assert B_CHI == baseline("P293")["root_b_at_fixed_S"]
    fvis = ir.visible_transfer_F_and_deriv(S_STAR, M)
    assert isclose(ir.warp(S_STAR), 10) and fvis[1] < 0
    target = 3 * D_TARGET * H0**2 * OMEGA
    length = brentq(lambda z: log(swap(z)/target), 0.8*L, L, xtol=1e-15)
    y = brentq(lambda z: log(strip(z, WIDTH, fvis, length)[0]/D_TARGET), 35., 55.)
    eps = WIDTH/y
    D, l, dlog, _ = strip(y, WIDTH, fvis, length)
    D_lift, _, _, loss = strip(y, WIDTH, fvis, length, lift=M)
    assert isclose(D, D_TARGET, rel_tol=1e-11) and 0 < loss < 1e-35
    assert isclose(D_lift, D) and isclose(l, 2**0.4*exp(-y)*(-expm1(-WIDTH)))
    # Independent rescaled Euclidean integral. Avoid cancellation at infinity.
    def kernel(p):
        return 2*p * ir.g_twist_exact(p, pi/2)
    measured = integral(kernel, 0, 1) + integral(kernel, 1, 60)
    assert isclose(measured, F0, rel_tol=1e-11)
    fd = []
    h = 2e-5
    for dy, dd in ((h, 0), (0, h)):
        a, b = [strip(y+s*dy, WIDTH+s*dd, fvis, length)[0] for s in (1, -1)]
        fd.append(log(a/b)/(2*h))
    assert np.allclose(fd, dlog[1:3], rtol=1e-8)
    for i, (f, deriv) in enumerate((
        (lambda s: ir.visible_transfer_F_and_deriv(s, M)[0], fvis[1]),
        (lambda z: ir.shadow_odd_winding(z, B_CHI)["F_b"],
         ir.shadow_odd_winding(length, B_CHI)["dF_dL"]),
    )):
        z = (S_STAR, length)[i]
        assert isclose((f(z+h)-f(z-h))/(2*h), deriv, rel_tol=1e-6)
    sensitivity = -y*dlog[1]/2
    d_plus, d_minus = [strip(y*exp(-s*h), WIDTH, fvis, length)[0] for s in (1, -1)]
    assert isclose(log(d_plus/d_minus)/(4*h), sensitivity, rel_tol=1e-8)
    round_D = strip(WIDTH/0.05, WIDTH, fvis, length)[0]
    old_D = A*(fvis[0] + ir.shadow_odd_winding(L, B_CHI)["F_b"])
    old_shadow = ir.shadow_odd_winding(L, B_CHI)
    Lp = ir.conformal_length_deriv(S_STAR)
    old_grad = A*(fvis[1] + old_shadow["dF_dL"]*Lp)/old_D
    old_pressure = old_shadow["dJ_dL"]*Lp/old_shadow["J_b"] - 2*old_grad
    new_pressure = old_shadow["dJ_dL"]*Lp/old_shadow["J_b"] - 2*old_grad*old_D/D
    original = baseline("P294")
    assert isclose(old_grad, original["dlnD_dS"], rel_tol=1e-12)
    assert abs(old_pressure) < 1e-10 and new_pressure < -10.
    chi_e = 1 + 2*(-old_grad/2)*(original["dln_electron_mass_dS"]-old_grad/2)/(1.5*old_grad**2)
    assert 0 < chi_e < 1 and isclose(chi_e, original["K0_chi_e"], rel_tol=1e-12)
    old, new = sky(L, D), sky(length, D)
    assert isclose(old["Omega"], 6.68454e-6, rel_tol=1e-5)
    assert isclose(new["Omega"], OMEGA) and isclose(length, 2.08158035, abs_tol=1e-7)
    assert isclose(eps, .04994697425, abs_tol=1e-10)
    assert isclose(sqrt(round_D), 2.319e18, rel_tol=5e-4)
    rounded_L = brentq(lambda z: log(swap(z, 25.0764)/target), .8*L, L)
    assert 5e-8 < rounded_L-length < 6e-8
    # Replacing U by U/l on both sides of the *original* problem
    # rescales both masses, leaving the original strong-gravity ratio.
    rescaled = (M_CHI_GEV/l)**2 / (8*pi*(old_D/l**2))
    assert isclose(rescaled, M_CHI_GEV**2/(8*pi*old_D)) and rescaled > 1
    assert sqrt(old_D) < U*sqrt(F0/(48*pi**2))/L < 0.012
    results = {
        "transfer": {"D_GeV2": D, "L_chi": length, "V_swap_GeV4": swap(length)},
        "geometry": {"U_MeV": U_MEV, "S": S_STAR, "M": M, "b": B_CHI,
                     "m_chi_GeV": M_CHI_GEV, "Y": y, "d": WIDTH, "epsilon": eps,
                     "ell": l, "UV_mixed_min_GeV": pi*U/(2*l),
                     "F_scaled": measured, "c_squared": F0/(48*pi**2),
                     "M_red_GeV": sqrt(D), "dlnD": dlog.tolist(), "dlnM_dlnEps": sensitivity,
                     "round_M_red_GeV": sqrt(round_D), "round_fraction_error": sqrt(round_D/D)-1},
        "cosmology": {"G_m_chi_sq": M_CHI_GEV**2/(8*pi*D), "H0_GeV": H0,
                      "original": old, "matched": new, "L_chi_over_L": length/L,
                      "V_ratio_at_0.9L": swap(.9*L)/target},
        "controls": {"no_strip_M_red_MeV": 1e3*sqrt(old_D),
                     "K0_chi_e_no_strip": chi_e, "L_chi_at_rounded_b": rounded_L,
                     "optional_RR_lift_GeV": M*U, "UV_fraction_lost": loss,
                     "old_dlnD_dS": old_grad, "old_dln_V_over_D2_dS": old_pressure,
                     "UV_with_original_interval_dln_V_over_D2_dS": new_pressure,
                     "per_flat_visible_quartet_ceiling_MeV": U_MEV*sqrt(F0/(48*pi**2))/L,
                     "rescaled_both_G_m_chi_sq": rescaled,
                     "UV_plus_visible_rescaled_G_m_chi_sq": (M_CHI_GEV/l)**2/(8*pi*D)},
    }
    assert results["controls"]["UV_plus_visible_rescaled_G_m_chi_sq"] > 1
    return results, np.array([S_STAR, y, WIDTH, length]), dlog


def pressure_residual(x, dx, logD, V):
    """Check the shifted point against the nonlinear Einstein potential.

    Endpoint shifts are <1e-60. Keep D_IR to first order locally, with
    absolute errors quadratic in those shifts and suppressed by D_IR/D.
    """
    with mp.workdps(100):
        s0 = mp.asinh(mp.sqrt(99999))*2/5
        y0, d0, l0 = mp.mpf(x[1]), mp.log(10), mp.mpf(x[3])
        eps = d0/y0
        def primitive(s, power):
            return mp.betainc(mp.mpf(".5"), -mp.mpf(power)/5, 0, mp.tanh(5*s/2)**2)/5

        def optical(y, d):
            # q = exp(-5s), integrating a^-1 exactly.
            return mp.betainc(mp.mpf(".2"), mp.mpf(".2"), mp.exp(-5*(y+d))/(1+mp.exp(-5*(y+d))),
                              mp.exp(-5*y)/(1+mp.exp(-5*y))) * mp.power(2, mp.mpf(".4"))/5

        def winding(l):
            b = mp.mpf(B_CHI)
            w = 1/(2*l)
            # k=3 is already suppressed by exp(-4*b*l) < 1e-90.
            return mp.exp(-2*b*l)*(2*b*b*w**2+6*b*w**3+6*w**4)

        def normalized(s, y, d, l):
            lock = (mp.cosh(5*s/2)**mp.mpf(".4")-10)**2/primitive(s, 2)
            lock += 2*eps*(mp.exp(eps*y)-10)**2/mp.expm1(2*eps*y)
            lock += 2*(mp.exp(d)-10)**2/mp.expm1(2*d)
            lock += (l-l0*primitive(s, -1)/primitive(s0, -1))**2
            ratio = (optical(y0, d0)/optical(y, d))**2
            ratio += (s-s0)*logD[0] + (l-l0)*logD[3]
            return (winding(l)/winding(l0) + lock*STIFFNESS**4/(2*V))/ratio**2

        point = tuple(z+dz for z, dz in zip((s0, y0, d0, l0), dx, strict=True))
        return max(abs(float(mp.diff(normalized, point, tuple(row))))
                   for row in np.eye(4, dtype=int).tolist())


def lock_system(x, logD, transfer):
    S, Y, d, z = x
    ratio = z/ir.conformal_length(S)
    eps = WIDTH/Y
    Is = integral(lambda t: ir.warp(t)**2, 0, S)
    Iy = expm1(2*eps*Y)/(2*eps)
    Id = expm1(2*d)/2
    # Residuals after minimizing the three transport fields at fixed ends.
    def residuals(t):
        s, y, width, length = t
        return np.array([(ir.warp(s)-10)/sqrt(integral(lambda v: ir.warp(v)**2, 0, s)),
                         (exp(eps*y)-10)/sqrt(expm1(2*eps*y)/(2*eps)),
                         (exp(width)-10)/sqrt(expm1(2*width)/2),
                         length-ratio*ir.conformal_length(s)])
    J = np.diag([10*tanh(2.5*S)/sqrt(Is), 10*eps/sqrt(Iy), 10/sqrt(Id), 1.])
    J[3, 0] = -ratio*ir.conformal_length_deriv(S)
    h = 1e-5
    fd = np.column_stack([(residuals(x+v)-residuals(x-v))/(2*h) for v in h*np.eye(4)])
    assert np.max(abs(residuals(x))) < 1e-14 and np.allclose(J, fd, rtol=1e-8)
    C0 = J.T @ J
    F = ir.shadow_odd_winding(z, B_CHI)
    p = np.array([0, 0, 0, F["dJ_dL"]/F["J_b"]]) - 2*logD
    # Linearized stationarity at order V/Lambda^4. Keep shifts separate
    # because they are far smaller than one ulp of any endpoint.
    V = transfer["V_swap_GeV4"]
    dx = np.linalg.solve(C0, -p)*V/STIFFNESS**4
    assert np.linalg.norm(C0 @ dx * STIFFNESS**4/V + p) < 1e-12
    assert np.max(abs(dx)) < 1e-60
    residual = pressure_residual(x, dx, logD, V)
    assert residual < 1e-11
    # The unlocked direction keeps L_chi/L(S) fixed.
    tangent = np.array([1, 0, 0, -J[3, 0]])
    assert np.linalg.norm(J[1:] @ tangent) < 1e-14 and tangent @ p < -9
    # Matched kinetic terms for paired +/-S, Y, Y+d, and paired +/-L_chi/2.
    E = np.array([[1,0,0,0], [-1,0,0,0], [0,1,0,0], [0,1,1,0],
                  [0,0,0,.5], [0,0,0,-.5]])
    KoverD = E.T @ E
    outer = np.outer(logD, logD)
    Z = KoverD + 1.5*outer
    # Indefinite Jordan K and still healthy, then singular, then a ghost.
    def kinetic_min(a):
        return np.linalg.eigvalsh(KoverD + a*outer)[0]
    critical = -1/(logD @ np.linalg.solve(KoverD, logD))
    assert kinetic_min(-1) < 0 < kinetic_min(.5)
    assert abs(kinetic_min(critical)) < 1e-12 and kinetic_min(critical-.1) < 0
    D = transfer["D_GeV2"]
    # The visible gradient of ln D is ~1e-44. Double-precision modes
    # reproduce the masses but would fake a ~1e-17 visible component.
    with mp.workdps(112):
        linv = mp.cholesky(mp.matrix(Z.tolist()))**-1
        eigvals, eigvecs = mp.eigsy(linv * mp.matrix(C0.tolist()) * linv.T)
        ev = np.array([float(e) for e in eigvals])
        modes = np.array((linv.T * eigvecs).tolist(), dtype=float)
    assert np.allclose(ev, eigh(C0, Z, eigvals_only=True), rtol=1e-10, atol=0.)
    assert 0 < abs(modes[0,0]) < 1e-42
    modes *= np.sign(modes[np.argmax(abs(modes), axis=0), np.arange(4)])
    m = STIFFNESS**2*np.sqrt(ev/D)
    assert ev[0] > 0 and np.allclose(modes.T @ Z @ modes, np.eye(4), atol=1e-12)
    Cv = STIFFNESS**4 * C0 @ modes
    assert np.linalg.norm(Cv - D*(Z @ modes)*m**2)/np.linalg.norm(Cv) < 1e-12
    return {
        "Lambda_GeV": STIFFNESS, "pressure_over_V": p.tolist(),
        "shifted_max_pressure_over_V": residual,
        "Dirichlet_transport_mass_floor_GeV": STIFFNESS*pi/Y,
        "displacement_first_order": dx.tolist(), "C_over_Lambda4": C0.tolist(),
        "K_over_D": KoverD.tolist(), "Z": Z.tolist(),
        "columns_v": modes.tolist(), "masses_GeV": m.tolist(),
        "ranges_m": (HC/m).tolist(), "ranges_if_Lambda_v_m": (HC/m*1e6).tolist(),
        "no_S_lock_log_slope": tangent @ p,
        "negative_K_min": kinetic_min(-1), "rescued_Z_min": kinetic_min(.5),
        "critical_rank_one_update": critical - 1.5,
    }, m, modes, Z


def matter(independent_strip=False):
    s = S_STAR
    lam = pole(s, M)
    def rhs(t, state):
        l, r, _ = state
        a = ir.warp(t)
        return [-M*l+lam*r/a, M*r-lam*l/a, (l*l+r*r)/a]
    sol = solve_ivp(rhs, (-s,s), [1.,0.,0.], method="DOP853", rtol=1e-12, atol=1e-15)
    left, right, norm = sol.y[:, -1]
    assert sol.success and abs(left) < 1e-9 and isclose(right**2, 1, rel_tol=1e-9)
    b2 = -baseline("P294")["dln_electron_mass_dS"]
    assert isclose(b2, 2/(ir.warp(s)*norm), rel_tol=1e-12)
    def v(t):
        return integral(lambda u: 1/ir.warp(u)**2, 0, t)
    v0 = v(s)
    # Conditional matching: fixed g5, face kinetic term and dimensionless
    # nuclear coefficients. Coulomb cost scales with alpha * f_pi.
    probe = baseline("P282", "0001")["benchmark_r_uv_10"]
    assert s == probe["S_proper_half_length"]
    g5sq = 2*s/probe["bulk_inv_e2"]
    e2 = 1/(probe["bulk_inv_e2"] + probe["required_face_delta_inv_e2"])
    dlstrong = -1/(2*ir.warp(s)**2*v0)
    dlalpha = -2*e2/g5sq
    me = baseline("P290","0001")["pillar1_warped_dirac_electron"]["zero_fit_M_rho"]["m0_exact_MeV"]
    assert isclose(me, lam*U_MEV, rel_tol=1e-10)
    h = 1e-4
    factors = [(sqrt(v0/v(t)), 1/(1 + 2*(t-s)*e2/g5sq), pole(t,M)/lam)
               for t in (s+h,s-h)]
    assert isclose(log(factors[0][2]/factors[1][2])/(2*h), -b2, rel_tol=1e-6)
    electron = 0. if independent_strip else -b2
    slopes = {"electron": electron, "chi": 0.}
    contributions = {}
    for name, A_n, Z_n, binding_per in (("H",1,1,0), ("Fe",56,26,8.79),
                                      ("Ti",48,22,8.72), ("Pt",195,78,7.91)):
        N = Z_n*938.272 + (A_n-Z_n)*939.565
        B = binding_per*A_n
        E = Z_n*me
        coulomb = .71*Z_n*(Z_n-1)/A_n**(1/3)
        dB = B*dlstrong-coulomb*dlalpha
        rest = fsum((N,E,-B))
        slopes[name] = fsum((N*dlstrong,electron*E,-dB))/rest
        contributions[name] = {"mass_MeV": rest, "d_nucleons": N*dlstrong,
                               "d_electrons": electron*E, "d_binding": dB}
        plus, minus = [((N-B)+coulomb*(a-1))*f+E*(1 if independent_strip else e)
                       for f,a,e in factors]
        assert isclose(log(plus/minus)/(2*h), slopes[name], rel_tol=1e-6)
    if independent_strip:
        assert 1e-8 < abs(slopes["Pt"] - slopes["Ti"]) < 1e-5
    else:
        assert abs(slopes["Pt"] - slopes["Ti"]) > 1e-5
    return {"P290_me_MeV": me, "b_e_left_squared": b2, "dln_alpha": dlalpha,
            "dln_f_pi": dlstrong, "rest_minus_binding": contributions,
            "dln_mJ_dS": slopes}


def exchange(slopes, logD, m, modes, Z):
    beta = {k: np.array([s,0,0,0]) - logD/2 for k,s in slopes.items()}
    charges = {k: b @ modes for k,b in beta.items()}

    def eta(a, b, r):
        u = m*r/HC
        weights = 2*charges[a]*charges[b]*np.exp(-u)
        return {"potential": fsum(weights), "force": fsum(weights*(1+u))}
    short = eta("Ti", "Fe", 0)
    check = 2*beta["Fe"] @ np.linalg.solve(Z,beta["Ti"])
    assert isclose(short["potential"], check)
    solar = eta("H","Fe",1.495978707e11)
    # Conservative envelope for extended sources. Use the minimum distance
    # to any source element, then sum absolute mode coefficients.
    def bound(a, b, r):
        t = m[0]*r/HC
        coeff = 2*fsum(abs(charges[a]*charges[b]))
        return (log(coeff)+log(1+t)-t)/log(10)
    sun_bound = bound("H","Fe",1e11)
    earth_bound = max(bound("Fe",b,6e5) for b in ("Ti","Pt"))
    assert sun_bound < -10 and earth_bound < -20
    # Removing the Y lock leaves the normalized coordinate direction e_Y.
    # V tilts it on Hubble scales. Treat it as massless over 1 AU.
    light = 2*beta["Fe"][1]*beta["H"][1]/Z[1,1]
    delta_gamma = -2*light/(1+light)
    assert abs(delta_gamma) > 2.3e-5 and abs(solar["force"]) < 1e-6
    sample = {}
    for r in (0., 1e-8, 1e-6, 1e-4, 6e5):
        ti, pt = (eta(k,"Fe",r) for k in ("Ti","Pt"))
        # Subtract charge covectors analytically before projection.
        u = m*r/HC
        diff = (slopes["Ti"]-slopes["Pt"]) * modes[0]
        delta = 2*fsum(charges["Fe"]*diff*(1+u)*np.exp(-u))
        sample[str(r)] = {"Ti_Fe": ti, "Pt_Fe": pt,
                          "Eotvos": 2*delta/(2+ti["force"]+pt["force"])}
    assert abs(sample["0.0"]["Eotvos"]) > 1e-12
    return {"mode_charges": {k:v.tolist() for k,v in charges.items()},
            "point_pair_by_distance_m": sample, "H_Fe_one_AU": solar,
            "solar_log10_force_bound": sun_bound, "earth_log10_force_bound": earth_bound,
            "light_Y_eta": light, "light_Y_delta_gamma": delta_gamma}


def check():
    result, x, dlog = solve()
    result["endpoints"], m, modes, Z = lock_system(x, dlog, result["transfer"])
    result["matter"] = matter()
    result["exchange"] = exchange(result["matter"]["dln_mJ_dS"], dlog, m, modes, Z)
    alt = matter(independent_strip=True)
    result["fixed_electron_control"] = {
        "matter": alt, "exchange": exchange(alt["dln_mJ_dS"], dlog, m, modes, Z)}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("results.json"))
    args = parser.parse_args()
    report = check()
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print("[PASS] P303", report["transfer"])
