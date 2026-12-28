#!/usr/bin/env python3
"""Row 22. Separate the force asymptote, finite-window fits and box spectra."""
import json
import math
import os
import sys
from pathlib import Path

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import minimize_scalar

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "0001"))
import verify_p286 as original


def relative_norm(error, reference):
    return math.sqrt(math.fsum(error**2) / math.fsum(reference**2))


def fit_profile(x, y, train, fixed=None):
    """Eliminate linear coefficients at each trial exponent, then score omitted rows."""
    def design(m):
        second = m if fixed is None else fixed
        return np.column_stack((-np.exp(-m*x)/x, x, np.ones_like(x), np.exp(-second*x)))

    def fit(m):
        a = design(m)[train]
        return np.linalg.lstsq(a, y[train], rcond=None)[0]

    def error(m):
        return relative_norm(design(m)[train] @ fit(m) - y[train], y[train])

    opt = minimize_scalar(error, bounds=(1., 4.), method="bounded", options={"xatol": 1e-11})
    assert opt.success and 1. < opt.x < 4.
    result = {"fixed_second_exponent": fixed, "mu": float(opt.x), "train_relative_rms": opt.fun}
    if np.any(~train):
        result["holdout_relative_rms"] = relative_norm(
            design(opt.x)[~train] @ fit(opt.x) - y[~train], y[~train])
    return result


def screening():
    sweep = original.verify_ads6_wilson_sweep()
    x, y, force = np.array([(row["L_hat"], row["V_reg_hat"], row["F_beltrami"])
                            for row in sweep["cigar_sweep"]]).T
    ir = x > 4.
    asymptote = -float(np.polyfit(x[ir], np.log(force[ir] - 1), 1)[0])
    all_rows = np.ones_like(x, dtype=bool)
    shared = fit_profile(x, y, all_rows)
    split = fit_profile(x, y, np.arange(len(x)) % 3 != 1)
    controls = [fit_profile(x, y, all_rows, fixed=m) for m in (1.9, 2.1)]
    assert abs(asymptote - math.sqrt(5)) < .002
    assert 2.29 < shared["mu"] < 2.31 and shared["train_relative_rms"] < .001
    assert split["holdout_relative_rms"] < .01
    assert all(abs(t["mu"] - t["fixed_second_exponent"]) < 1e-4 for t in controls)
    return {"force_decay_rate_L_gt_4": asymptote, "shared_rate": shared,
            "holdout_indices_1_mod_3": split, "fixed_rate_mutations": controls}


def spectrum(n, h, tension):
    mu = .66  # GeV
    r = np.arange(1, n) * h
    diag = 1 / (mu*h*h) - .48/r + tension*r
    levels = eigh_tridiagonal(diag, np.full(n-2, -.5/(mu*h*h)), select="i",
                              select_range=(0, 1), eigvals_only=True) * 1000
    return {"R_GeV_inv": n*h, "h_GeV_inv": h, "levels_minus_2mc_MeV": levels.tolist(),
            "gap_MeV": float(levels[1] - levels[0])}


def charmonium():
    h = 18 / 1201
    scan = [spectrum(1201*i, h, 0) for i in (1, 2, 4, 8)]
    fine = spectrum(19216, h/2, 0)
    # Compare levels individually. A positive 2S eigenvalue is a box state here.
    target = -1000 * .66 * .48**2 / (2 * np.array([1., 4.]))
    assert scan[0]["levels_minus_2mc_MeV"][1] > 0
    for row in [*scan[-2:], fine]:
        assert max(row["levels_minus_2mc_MeV"]) < 0
        assert np.max(np.abs(row["levels_minus_2mc_MeV"] - target)) < .001
    assert abs(fine["gap_MeV"] - 57.024) < .0002
    sigma = math.pi * (original.M_RHO_GEV_P282 / original.G_MAG_DUAL)**2
    cornell = [spectrum(1201, h, sigma), spectrum(4804, h/2, sigma)]
    assert abs(cornell[0]["gap_MeV"] - cornell[1]["gap_MeV"]) < .05
    assert 619 < cornell[1]["gap_MeV"] < 620
    return {"sigma_matched_GeV2": sigma, "cornell": cornell, "coulomb_scan": scan,
            "coulomb_fine": fine, "coulomb_exact_levels_MeV": target.tolist()}


if __name__ == "__main__":
    out = {"proposal": "P286", "attempt": "0002", "screening": screening(),
           "charmonium": charmonium()}
    (HERE / "results.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print("[PASS] P286 force asymptote, fit sensitivity, Coulomb and Cornell box checks")
