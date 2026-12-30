"""Conditional global vacuum constraint. See global_response.md for assumptions."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

import json
from math import asinh, exp, isclose, sqrt
from pathlib import Path

import sympy as sp
from scipy.integrate import quad
from scipy.optimize import brentq

from frontier_inputs import B_CHI


def affine_symmetry():
    """One component of the global pressure multiplier, arbitrary matter potential."""
    t, C, vol = sp.symbols("t C V", positive=True)
    x, y, P, L, a, b = sp.symbols("x y P L a b", real=True)
    f = sp.Function("F")
    q = x-y
    action = -vol*(L + P*q + t**4*f(q)) + C*L/t**4
    shift = action.subs({L: L-a*t**4, P: P-b*t**4, f(q): f(q)+a+b*q},
                        simultaneous=True) - action
    assert sp.simplify(shift + C*a) == 0
    # A regulator held fixed in the external metric can leave t^4 log t
    # terms. The corresponding action difference then depends on t.
    anomaly = sp.diff(-C*a*sp.log(t), t)
    assert sp.simplify(t*anomaly) == -C*a
    stationary = {vol: C/t**4, P: -t**4*sp.diff(f(q), x), L: -t**4*f(q)}
    for var in (t, L, P, y, x, vol):
        assert sp.simplify(sp.diff(action, var).subs(stationary).subs(x, y)) == 0
    # In the fixed sector the volume variation sees the entire swap density.
    # Moving it into the scaled sector also shifts the trace multiplier.
    swap = sp.Symbol("swap", positive=True)
    def residual(extra, shift):
        solution = stationary | {L: stationary[L] + shift}
        return sp.simplify(-sp.diff(action + extra, vol).subs(solution).subs(x, y))
    assert residual(-vol*swap, 0) == swap
    assert residual(-vol*t**4*swap, -t**4*swap) == 0
    # Two equal four-volume cells. Only the average pressure is removed.
    d, k = sp.symbols("d k")
    force = sp.diff(a+b*x+k*x**2/2, x)
    pair = [force.subs(x, z) for z in (d, -d)]
    assert sp.expand(pair[0] - sum(pair)/2) == k*d


def dust(end, omega):
    """Solve the trace constraint for an illustrative finite flat dust history."""
    m = 1-omega

    def offset(k):
        X = sqrt(k/m)*end**1.5
        return k*asinh(X)/(2*(X*sqrt(1+X*X)-asinh(X)))

    effective = brentq(lambda k: k+offset(k)-omega, 0.01, omega, xtol=1e-15)
    def weighted(a, n):
        return a**(n+0.5)/sqrt(m+effective*a**3)
    i0, i3 = (quad(weighted, 0., end, args=(n,), epsabs=1e-12, epsrel=2e-11)[0]
              for n in (0, 3))
    assert isclose(m*i0/(4*i3), offset(effective), rel_tol=1e-9)
    return {"a_end": end, "effective_over_reference_critical": effective,
            "historic_trace_subtraction": offset(effective)}


def global_check(result):
    affine_symmetry()
    p, = Path(__file__).resolve().parents[3].glob("P303-*/attempts/0002/results.json")
    gravity = json.loads(p.read_text())
    band = gravity["dynamic_portal"]
    higgs = result["upstream"]["P305"]
    assert isclose(band["higgs_mass_GeV"], higgs["masses_GeV"][0], rel_tol=1e-10)
    # Use the *new* projected light scalar and paired thermal match.
    projection = higgs["projection"][0]
    c = result["paired"]["c_matched"]
    value = band["band_per_c2_GeV4"]*(c*projection/band["radial_overlap"])**2
    target = gravity["transfer"]["V_swap_GeV4"]
    assert value > 1e12*target > 0
    pressure = -B_CHI*value
    # Displace L_chi in two equal cells. Force difference survives.
    u = 1.e-4
    force_difference = pressure*(exp(-B_CHI*u)-exp(B_CHI*u))
    local_hessian = force_difference/(2*u)
    assert isclose(local_hessian, B_CHI**2*value, rel_tol=2e-6)
    lock = gravity["endpoints"]
    ratio = local_hessian/(lock["C_over_Lambda4"][3][3]*lock["Lambda_GeV"]**4)
    assert 0 < ratio < 1e-25
    histories = [dust(end, gravity["cosmology"]["matched"]["Omega"])
                 for end in (1., 10., 100.)]
    offsets = [h["historic_trace_subtraction"] for h in histories]
    assert offsets[0] > 0.2 > offsets[1] > offsets[2] > 0
    return {"paired_c": c, "band_GeV4": value, "band_over_swap": value/target,
            "uncancelled_pressure_without_multiplier_GeV4": pressure,
            "two_cell_band_to_lock_curvature": ratio, "dust_histories": histories}
