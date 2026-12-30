"""Replay the selected P294 correction. See derivation.md for scope."""
import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import json
from pathlib import Path
import math
import sys

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / "0001"

sys.path.insert(0, str(ORIGINAL))
import verify_p294 as shadow


def force(x, d, left, right):
    z = x + 1.5 * d**2
    if z <= 0:
        raise ValueError("singular or negative canonical kinetic term")
    return 1 + 2 * (left - d / 2) * (right - d / 2) / z


def pole(s, mass):
    def end(lam):
        def rhs(t, theta):
            return lam / shadow.warp(t) + mass * np.sin(2 * theta)
        sol = solve_ivp(rhs, (-s, s), [0.0], method="DOP853", rtol=1e-12, atol=1e-14)
        assert sol.success
        return sol.y[0, -1] - math.pi / 2
    return brentq(end, 0.0, 0.01, xtol=1e-15)


def check():
    bg = shadow.solve_p293_background()
    s, mass, d = bg["S_star"], bg["M_rho"], bg["dlnD_dS"]
    lam = pole(s, mass)

    def rhs(t, state):
        left, right, _ = state
        a = shadow.warp(t)
        return [-mass * left + lam * right / a, mass * right - lam * left / a,
                (left**2 + right**2) / a]

    sol = solve_ivp(rhs, (-s, s), [1., 0., 0.], method="DOP853", rtol=1e-12, atol=1e-15)
    left, right, norm = sol.y[:, -1]
    assert sol.success and abs(left) < 1e-9 and abs(right**2 - 1) < 1e-8
    slope = float(-2 / (shadow.warp(s) * norm))
    for h in (1e-3, 1e-4, 1e-5):
        fd = math.log(pole(s + h, mass) / pole(s - h, mass)) / (2 * h)
        assert abs(fd - slope) < 1e-6
    assert math.isclose(force(0, d, 0, 0), 4/3)
    mixed, ee = force(0, d, 0, slope), force(0, d, slope, slope)
    assert 0 < mixed < 1 < ee < 4/3
    assert math.isclose(force(-0.5 * d**2, d, 0, 0), 1.5)
    for x in (-1.5 * d**2, -2 * d**2):
        try:
            force(x, d, 0, 0)
        except ValueError:
            continue
        raise AssertionError("nonpositive kinetic term accepted")
    return {"dlnD_dS": d, "dln_electron_mass_dS": slope,
            "K0_chi_e": mixed, "K0_e_e": ee, "K0_chi_chi": force(0, d, 0, 0)}


if __name__ == "__main__":
    result = check()
    (HERE / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("[PASS] P294", result)
