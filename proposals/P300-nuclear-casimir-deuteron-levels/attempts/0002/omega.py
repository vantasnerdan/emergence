"""Classical rational maps with angular omega exchange and radial profile relaxation."""
from functools import lru_cache
import math
import os
from pathlib import Path
import sys

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import numpy as np
from scipy.linalg import cholesky_banded, solve_banded, solveh_banded
from scipy.optimize import minimize
from scipy.special import lpmv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "0001"))
import verify_p300 as original


@lru_cache(maxsize=8)
def _angular(B, n=96):
    """Degree, angular moment and powers from the same maps as attempt 0001."""
    x, weights = np.polynomial.legendre.leggauss(n)
    z = np.sqrt((1-x)/(1+x))[:, None] * np.exp(1j*np.pi*np.arange(2*n)/n)
    if B == 1:
        p, q, dp, dq = z, 1., 1., 0.
    elif B == 4:
        c = 2j*math.sqrt(3)
        p, q = z**4 + c*z**2 + 1, z**4 - c*z**2 + 1
        dp, dq = 4*z**3 + 2*c*z, 4*z**3 - 2*c*z
    elif B == 5:
        a, b = 3.065960, 3.933399
        p, q = z*(z**4 + b*z**2 + a), a*z**4 - b*z**2 + 1
        dp, dq = 5*z**4 + 3*b*z**2 + a, 4*a*z**3 - 2*b*z
    else:
        raise ValueError("Only the 1, 4 and 5 maps enter this channel")
    jac = (((1 + abs(z)**2)*abs(dp*q - p*dq))/(abs(p)**2 + abs(q)**2))**2
    moment = .5 * math.fsum(weights * np.mean(jac**2, axis=1))
    fourier = np.fft.rfft(jac, axis=1) / jac.shape[1]
    assert abs(.5*math.fsum(weights * fourier[:, 0].real) - B) < 1e-10

    def power(ell, m):
        # The azimuthal rFFT is an angular average. Combine ±m by reality.
        norm2 = (2*ell + 1)*math.factorial(ell-m)/math.factorial(ell+m)
        amplitude = (weights*lpmv(m, ell, x)) @ fourier[:, m]
        return (2 if m else 1) * .25*norm2*abs(amplitude)**2

    powers = np.array([math.fsum(power(ell, m) for m in range(ell+1))
                       for ell in range(29)])
    assert abs(powers[0] - B**2) < 1e-10
    return moment, powers


@lru_cache(maxsize=16)
def _seed(B, kappa):
    moment, _ = _angular(B)
    return original.solve_rmap_bvp(B, moment, kappa, return_sol=True)


def _relax(kappa, grid, B, L, R, g_omega):
    """Midpoint pion action with the positive screened Green operator eliminated."""
    moment, powers = _angular(B)
    if not 0 <= L < len(powers):
        raise ValueError("omega cutoff must be 0 through 28")
    h = R/grid
    nodes = np.arange(grid+1)*h
    r = (nodes[:-1] + nodes[1:])/2
    u = nodes[1:-1]
    c = g_omega/(2*math.pi**2)
    unit = 4*math.pi*original.F_PI_MEV
    operators = {}
    for ell in range(L+1):
        if powers[ell] > 1e-15:
            diag = 2/h + h*(original.M_V_U**2 + ell*(ell+1)/u**2)
            operators[ell] = np.array([diag, np.full_like(u, -1/h)])

    def energy(F, report=False):
        a, b = (F[1:] + F[:-1])/2, np.diff(F)/h
        s = np.sin(a)**2
        j = -c*s*b/r
        source = h*(j[1:] + j[:-1])/2
        W = np.zeros_like(F)
        exchange = {}
        for ell, matrix in operators.items():
            y = solveh_banded(matrix, source, lower=True, check_finite=False)
            W[1:-1] += powers[ell]*y
            exchange[ell] = .5*powers[ell]*(source @ y)
        P = r**2 + 2*kappa*B*s
        density = (.5*P*b**2 + B*s + .5*kappa*moment*s**2/r**2
                   + original.M_PI_U**2*r**2*(1 - np.cos(a)))
        total = h*math.fsum(density) + math.fsum(exchange.values())
        if report:
            omitted = moment - math.fsum(powers[ell] for ell in operators)
            assert omitted > -1e-10
            return {"energy_MeV": total*unit,
                    "angular_MeV": unit*math.fsum(v for ell, v in exchange.items() if ell),
                    "tail_bound_MeV": unit*exchange[0]*(max(omitted, 0) + 1e-10)/B**2}
        # Variation of 1/2 source^T H^{-1} source uses the full field.
        wm = (W[1:] + W[:-1])/(2*r)
        da = .5*h*((kappa*B*b**2 + B + kappa*moment*s/r**2 - c*wm*b)*np.sin(2*a)
                   + original.M_PI_U**2*r**2*np.sin(a))
        db = P*b - c*wm*s
        return total, da[1:] + da[:-1] + db[:-1] - db[1:]

    baseline, sol = _seed(B, kappa)
    seed = np.r_[math.pi, sol.sol(np.clip(u, .001, 10))[0], 0.]
    seed[1:-1][u > 10] = 0.
    # Precondition with a constant Cholesky coordinate change. No physical
    # term is added to the energy. Endpoints stay fixed at pi and zero.
    scale = (r**2 + 2*kappa*B*np.sin((seed[:-1] + seed[1:])/2)**2)/h
    diag = scale[1:] + scale[:-1] + h*(2*B + original.M_PI_U**2*u**2)
    ch = cholesky_banded(np.array([diag, np.r_[-scale[1:-1], 0.]]), lower=True)
    ct = np.array([np.r_[0., ch[1, :-1]], ch[0]])

    def profile(z):
        return seed + np.r_[0., solve_banded((0, 1), ct, z), 0.]

    def cost(z):
        value, grad = energy(profile(z))
        return value, solve_banded((1, 0), ch, grad)

    start = np.zeros_like(u)
    direction = np.sin(u)
    fd = (cost(1e-6*direction)[0] - cost(-1e-6*direction)[0])/2e-6
    assert abs(fd - cost(start)[1] @ direction) < 1e-5
    opt = minimize(cost, start, jac=True, method="L-BFGS-B",
                   options={"ftol": 1e-14, "gtol": 1e-9, "maxiter": 400})
    F = profile(opt.x)
    frozen, relaxed = energy(seed, True), energy(F, True)
    norm = float(np.linalg.norm(opt.jac))
    assert norm < 2e-6 and relaxed["energy_MeV"] <= frozen["energy_MeV"] + 1e-7
    return nodes, F, {"seed_monopole_MeV": baseline["E_MeV"], "frozen": frozen,
                      "relaxed": relaxed, "scaled_gradient_norm": norm}


def solve_core(kappa, grid=3000, B=4, L=24, R=10., g_omega=original.G_OMEGA_P282):
    """Return (r,F) samples including endpoints. Length is in 1/f_pi units."""
    return _relax(kappa, grid, B, L, R, g_omega)[:2]


def _channel(kappa, grid, L, R=10., g_omega=original.G_OMEGA_P282):
    maps = {str(B): _relax(kappa, grid, B, L, R, g_omega)[2] for B in (1, 4, 5)}

    def separation(state):
        return math.fsum(sign*maps[key][state]["energy_MeV"]
                         for key, sign in (("1", 1), ("4", 1), ("5", -1)))

    return {"kappa4": kappa, "g_omega": g_omega, "R": R, "intervals": grid,
            "L_max": L, "frozen_S5_MeV": separation("frozen"),
            "relaxed_S5_MeV": separation("relaxed"), "maps": maps}


def check():
    """Return JSON-ready evidence including independent box, mesh and cutoff checks."""
    historical = original.compute_rational_map_integrals()
    for B in (1, 4, 5):
        moment, powers = _angular(B)
        moment2, powers2 = _angular(B, 128)
        assert abs(moment - historical[str(B)]["I_B"]) < 1e-9
        assert abs(moment - moment2) < 1e-10 and max(abs(powers - powers2)) < 1e-10
    results = {}
    for name, kappa in [("P282", original.KAPPA4_P282), ("P298", original.KAPPA4_P298)]:
        runs = {
            "monopole": _channel(kappa, 6000, 0),
            "cutoff16": _channel(kappa, 3000, 16),
            "coarse": _channel(kappa, 3000, 24),
            "wide": _channel(kappa, 3600, 24, 12.),
            "fine": _channel(kappa, 6000, 24),
            "cutoff28": _channel(kappa, 6000, 28),
        }
        s = {key: value["relaxed_S5_MeV"] for key, value in runs.items()}
        assert 50 < s["fine"] < 65 and s["monopole"] - s["fine"] > 75
        assert abs(s["coarse"] - s["cutoff16"]) < .001
        assert abs(s["coarse"] - s["wide"]) < .001
        assert abs(s["fine"] - s["coarse"]) < .03
        assert abs(s["fine"] - s["cutoff28"]) < 1e-5
        for key, row in runs["fine"]["maps"].items():
            assert row["relaxed"]["tail_bound_MeV"] < 2e-6
            mono = runs["monopole"]["maps"][key]
            assert abs(mono["relaxed"]["energy_MeV"] - mono["seed_monopole_MeV"]) < .05
            if key != "1":
                assert row["frozen"]["angular_MeV"] > 80
                assert row["relaxed"]["energy_MeV"] > mono["relaxed"]["energy_MeV"]
        results[name] = runs
    # These are distinct external parameter choices, not a change to the
    # primary P300 comparison or an inference from the deuteron calibration.
    sensitivity = {"P282_archived": _channel(.018927108854669254, 6000, 24, g_omega=8.68835379952968),
                   "P289_rounded": _channel(.0189270, 6000, 24, g_omega=8.68840)}
    for row in sensitivity.values():
        assert abs(row["relaxed_S5_MeV"] - results["P282"]["fine"]["relaxed_S5_MeV"]) < .02
    results["parameter_sensitivity"] = sensitivity
    return results
