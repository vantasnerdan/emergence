#!/usr/bin/env python3
"""
P293 Post-Numeric Symbolic Law Discovery via PySR 2.7.3 (remote on conner).

Blindly discovers the asymptotic vacuum-energy scaling law for
  y(x) = ln(J_b(L, b) * L^2 / b^2)   as a function of   x = b * L
across x in [10, 60] (matching P293's stationarity regime b* L* = 57.86)
using only numerically integrated data from direct q-quadrature (no analytic
ansatz supplied to PySR).

Expected analytic law:
  y(x) = ln(4) - 2 x + ln(1 + 3/(2 x) + 3/(4 x^2)) + O(exp(-4 x))
       ~ -2 x + 1.38629436 + 1.5 / x + ...
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import sympy as sp
from pysr import PySRRegressor
from scipy.integrate import quad

L_STAR = 2.307461080446968


def g_swap_exact(z: float) -> float:
    """Overflow-safe log coth^2(z) = log1p(4 exp(-2 z) / (1 - exp(-2 z))^2)."""
    e2 = math.exp(-2.0 * z)
    return math.log1p(4.0 * e2 / ((1.0 - e2) ** 2))


def compute_log_scaled_J_quad(x: float, L: float = L_STAR) -> float:
    """
    Direct numerical quadrature of y(x) = ln(J_b L^2 / b^2) without using the
    odd-winding formula, keeping the PySR dataset strictly independent of the
    analytic asymptotic expansion.
    Using q = b + t/L, x = b L:
      J_b L^2 / b^2 = (2 / x^2) int_0^inf dt (x + t) t (2 x + t) g_swap(x + t)
      Factor out exp(-2 x) strictly inside quadrature only to avoid float64 underflow
      for x up to 60 (exact identity: g(x+t) = exp(-2x) * [exp(2x) g(x+t)]):
      Wait — for x in [10, 60], exp(-2*60) = 7.67e-53 > float64 min normal 2.2e-308,
      so direct quadrature without even factoring exp(-2x) has zero underflow!
    """
    b = x / L

    def integrand(t: float) -> float:
        q = b + t / L
        return 2.0 * (q / L) * (q * q - b * b) * g_swap_exact(x + t)

    J1, _ = quad(integrand, 0.0, 40.0, epsabs=0.0, epsrel=1e-13, limit=200)
    J2, _ = quad(integrand, 40.0, np.inf, epsabs=0.0, epsrel=1e-13, limit=200)
    J_val = J1 + J2
    return math.log(J_val * (L * L) / (b * b))


def fit_regime(
    name: str, x_min: float, x_max: float, n_pts: int, unary_ops: list[str]
) -> dict:
    xs = np.linspace(x_min, x_max, n_pts)
    ys = np.array([compute_log_scaled_J_quad(float(xv)) for xv in xs], dtype=np.float64)
    X = xs.reshape(-1, 1)

    with tempfile.TemporaryDirectory() as tmpdir:
        model = PySRRegressor(
            niterations=80,
            populations=16,
            population_size=40,
            binary_operators=["+", "-", "*", "/"],
            unary_operators=unary_ops,
            maxsize=14,
            parsimony=1e-4,
            precision=64,
            elementwise_loss="loss(prediction, target) = (prediction - target)^2",
            random_state=42,
            deterministic=True,
            parallelism="serial",
            progress=False,
            verbosity=0,
            temp_equation_file=True,
            tempdir=tmpdir,
            delete_tempfiles=True,
        )
        t0 = time.perf_counter()
        model.fit(X, ys, variable_names=["x"])
        dt = time.perf_counter() - t0

        eqs = model.equations_
        pareto = []
        for _, row in eqs.iterrows():
            expr = row["sympy_format"]
            pareto.append(
                {
                    "complexity": int(row["complexity"]),
                    "loss_mse": float(row["loss"]),
                    "rmse": math.sqrt(max(0.0, float(row["loss"]))),
                    "equation": str(row["equation"]),
                    "sympy_simplified": str(sp.simplify(expr)),
                }
            )

        best_row = model.get_best()
        best_sym = sp.simplify(best_row["sympy_format"])

        # Extract linear slope & intercept by expanding around x -> oo (series in 1/x)
        x_sym = sp.Symbol("x", positive=True)
        # Inspect Pareto rows to extract leading affine law (complexity <= 5) and best NLO law
        affine_rows = [r for r in pareto if r["complexity"] <= 5 and "x" in r["equation"]]
        nlo_rows = [r for r in pareto if r["complexity"] >= 7 and r["rmse"] < 1e-2]

        # Extract exact polynomial/Laurent coefficients of the highest-accuracy clean law
        best_clean_expr = sp.sympify(pareto[-1]["sympy_simplified"], locals={"x": x_sym})
        try:
            s_inf = sp.series(best_clean_expr, x_sym, sp.oo, 3).removeO()
            slope_best = float(sp.N(s_inf.coeff(x_sym, 1)))
            intercept_best = float(sp.N(s_inf.coeff(x_sym, 0)))
            inv_x_best = float(sp.N(s_inf.coeff(x_sym, -1)))
        except Exception:
            slope_best = float("nan")
            intercept_best = float("nan")
            inv_x_best = float("nan")

        # Also extract affine (complexity 5) slope/intercept
        slope_affine = float("nan")
        intercept_affine = float("nan")
        if affine_rows:
            aff_expr = sp.expand(sp.sympify(affine_rows[-1]["sympy_simplified"], locals={"x": x_sym}))
            if aff_expr.is_polynomial(x_sym) and sp.Poly(aff_expr, x_sym).degree() == 1:
                poly = sp.Poly(aff_expr, x_sym)
                slope_affine = float(sp.N(poly.nth(1)))
                intercept_affine = float(sp.N(poly.nth(0)))

        return {
            "regime": name,
            "x_range": [x_min, x_max],
            "n_points": n_pts,
            "unary_operators": unary_ops,
            "fit_runtime_sec": round(dt, 3),
            "pareto_frontier": pareto,
            "pysr_get_best": {
                "complexity": int(best_row["complexity"]),
                "loss_mse": float(best_row["loss"]),
                "rmse": math.sqrt(max(0.0, float(best_row["loss"]))),
                "equation": str(best_row["equation"]),
                "sympy_simplified": str(best_sym),
            },
            "extracted_affine_law": {
                "equation": affine_rows[-1]["sympy_simplified"] if affine_rows else None,
                "slope": slope_affine,
                "intercept": intercept_affine,
                "slope_err_vs_minus2": abs(slope_affine - (-2.0)),
                "intercept_err_vs_ln4": abs(intercept_affine - math.log(4.0)),
            },
            "extracted_asymptotic_from_top_pareto": {
                "equation": pareto[-1]["sympy_simplified"],
                "rmse": pareto[-1]["rmse"],
                "slope": slope_best,
                "intercept": intercept_best,
                "inv_x_coeff": inv_x_best,
                "slope_err_vs_minus2": abs(slope_best - (-2.0)),
                "intercept_err_vs_ln4": abs(intercept_best - math.log(4.0)),
                "inv_x_err_vs_1p5": abs(inv_x_best - 1.5),
            },
            "nlo_candidates_count": len(nlo_rows),
        }


def main() -> None:
    t_total = time.perf_counter()
    # Primary blind run over x = b L in [10, 60] (including stationarity point b* L* = 57.86)
    res_primary = fit_regime("primary_bL_10_to_60", 10.0, 60.0, 51, unary_ops=["log"])
    # Secondary pure-asymptotic window x = b L in [30, 120] to confirm convergence of affine law to -2x + ln 4
    res_asymp = fit_regime("asymptotic_bL_30_to_120", 30.0, 120.0, 61, unary_ops=[])

    out = {
        "proposal": "P293",
        "node": "row-28-cosmology-lambda",
        "tool": "PySR 2.7.3",
        "analytic_target": {
            "exact_asymptotic": "ln(4) - 2*x + ln(1 + 3/(2*x) + 3/(4*x^2)) + O(exp(-4*x))",
            "leading_slope": -2.0,
            "leading_intercept_ln4": math.log(4.0),
            "nlo_inv_x_coeff": 1.5,
        },
        "total_runtime_sec": round(time.perf_counter() - t_total, 3),
        "runs": {
            "primary_bL_10_to_60": res_primary,
            "asymptotic_bL_30_to_120": res_asymp,
        },
    }

    out_path = Path(__file__).resolve().parent / "p293_pysr_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
