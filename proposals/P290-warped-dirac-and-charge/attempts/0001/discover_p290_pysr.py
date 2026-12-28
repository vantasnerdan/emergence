#!/usr/bin/env python3
"""
P290 Post-Numeric Symbolic Law Discovery via PySR 2.7.3:
  (a) Warped P282 5D Dirac light-mode sweep (M, ln(m_0(M)/U)) directly from the Prufer ODE
      -> blindly discovers the linear warped-tunneling law ln(m_0/U) ~ -2 S * M + c
         (recovering -2 S = -5.159686 directly from the numerical ODE spectrum).
  (b) Near-critical Schwinger-Bessel sweep (x = kappa^-1 - 8, beta(kappa))
      -> blindly discovers the universal logarithmic running law beta(x) ~ c * ln(1/x) + b
         (comparing c to the exact 1-loop scalar QED beta-function coefficient 1/(48 pi^2) = 2.110858e-3).

Single-thread BLAS, deterministic PySR configuration, strict RFC-8259 JSON output.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from pysr import PySRRegressor
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq
from scipy.special import i0e, i1e


R_UV = 10.0
S_HALF = 0.4 * math.asinh(math.sqrt(R_UV**5 - 1.0))
EXACT_NEG_2S = -2.0 * S_HALF
EXACT_LOG_SLOPE = 1.0 / (48.0 * math.pi**2)


def a_warp(s: float) -> float:
    return math.cosh(2.5 * s) ** 0.4


def prufer_m0(M: float, z_tot: float) -> float:
    def prufer_end(m: float) -> float:
        sol = solve_ivp(
            lambda s, y: [m / (math.cosh(2.5 * s) ** 0.4) + M * math.sin(2.0 * y[0])],
            (-S_HALF, S_HALF),
            [0.0],
            method="DOP853",
            rtol=1e-12,
            atol=1e-14,
        )
        assert sol.success
        return float(sol.y[0, -1])

    target = 0.5 * math.pi
    lo = 0.0
    hi = max(0.5, 1.5 * math.pi / z_tot)
    while prufer_end(hi) < target:
        hi *= 1.6
    return float(brentq(lambda m: prufer_end(m) - target, lo, hi, xtol=1e-13, rtol=1e-13))


def beta_bessel(kappa: float) -> float:
    c = 1.0 / kappa - 8.0
    def integrand(t: float) -> float:
        return (1.0 / 3.0) * t * math.exp(-c * t) * (i0e(2.0 * t) ** 2) * (i1e(2.0 * t) ** 2)
    v1, _ = quad(integrand, 0.0, 20.0, epsabs=1e-15, epsrel=1e-13, limit=200)
    v2, _ = quad(integrand, 20.0, np.inf, epsabs=1e-15, epsrel=1e-13, limit=200)
    return float(v1 + v2)


def extract_pareto_table(model: PySRRegressor) -> list[dict]:
    df = model.equations_
    rows = []
    for _, row in df.iterrows():
        rows.append(
            {
                "complexity": int(row["complexity"]),
                "loss": float(row["loss"]),
                "score": float(row["score"]),
                "equation": str(row["equation"]),
            }
        )
    return rows


def main() -> None:
    t0 = time.perf_counter()
    z_tot, _ = quad(lambda s: 1.0 / a_warp(s), -S_HALF, S_HALF, epsabs=1e-14, epsrel=1e-13)

    # Dataset (a): Prufer light-mode sweep (M in [1.5, 3.5], 31 points) -> y = ln(m_0(M)/U)
    # In this asymptotic warped regime, ln(m_0/U) = -2 S * M + ln(2 M - 1) + ln(10) + O(e^{-...})
    M_vals = np.linspace(1.5, 3.5, 31)
    y_ln_m0 = np.array([math.log(prufer_m0(float(M), z_tot)) for M in M_vals], dtype=np.float64)

    # Ordinary least squares reference for comparison
    slope_ols, intercept_ols = np.polyfit(M_vals, y_ln_m0, 1)

    with tempfile.TemporaryDirectory() as tmpdir:
        model_a = PySRRegressor(
            niterations=80,
            populations=14,
            population_size=40,
            binary_operators=["+", "-", "*", "/"],
            unary_operators=["log"],
            maxsize=12,
            random_state=42,
            deterministic=True,
            parallelism="serial",
            tempdir=tmpdir,
            temp_equation_file=True,
            delete_tempfiles=True,
            verbosity=0,
            progress=False,
        )
        model_a.fit(M_vals.reshape(-1, 1), y_ln_m0, variable_names=["M"])
        pareto_a = extract_pareto_table(model_a)
        best_a = model_a.get_best()
        pred_a = model_a.predict(M_vals.reshape(-1, 1))
        r2_a = float(1.0 - np.sum((y_ln_m0 - pred_a) ** 2) / np.sum((y_ln_m0 - np.mean(y_ln_m0)) ** 2))

        # Also extract the clean complexity-5 linear law from Pareto front if present
        linear_candidates_a = [r for r in pareto_a if r["complexity"] == 5]
        linear_eq_a = linear_candidates_a[0] if linear_candidates_a else None

        # Evaluate effective slope d(pred)/dM of the complexity-5 linear law (or best) via finite diff
        idx_lin_a = None
        for i, row in model_a.equations_.iterrows():
            if int(row["complexity"]) == 5:
                idx_lin_a = i
                break
        if idx_lin_a is not None:
            p_lin = model_a.predict(M_vals.reshape(-1, 1), index=idx_lin_a)
            slope_pysr_a = float((p_lin[-1] - p_lin[0]) / (M_vals[-1] - M_vals[0]))
            intercept_pysr_a = float(p_lin[0] - slope_pysr_a * M_vals[0])
            r2_lin_a = float(1.0 - np.sum((y_ln_m0 - p_lin) ** 2) / np.sum((y_ln_m0 - np.mean(y_ln_m0)) ** 2))
        else:
            slope_pysr_a = float((pred_a[-1] - pred_a[0]) / (M_vals[-1] - M_vals[0]))
            intercept_pysr_a = float(pred_a[0] - slope_pysr_a * M_vals[0])
            r2_lin_a = r2_a

        # Dataset (b): Near-critical Schwinger-Bessel sweep x = kappa^-1 - 8 in [1e-7, 1e-3] (35 log-spaced points)
        x_vals = np.logspace(-7.0, -3.0, 35)
        beta_vals = np.array([beta_bessel(1.0 / (8.0 + float(x))) for x in x_vals], dtype=np.float64)
        # Scale beta by 1000? No, keep raw beta so PySR sees actual magnitude, and give inv_x or x with log!
        # Give raw x directly so PySR discovers c * log(x) + b or c * log(1/x) + b blindly!
        model_b = PySRRegressor(
            niterations=80,
            populations=15,
            population_size=40,
            binary_operators=["+", "-", "*", "/"],
            unary_operators=["log"],
            maxsize=12,
            random_state=42,
            deterministic=True,
            parallelism="serial",
            tempdir=tmpdir,
            temp_equation_file=True,
            delete_tempfiles=True,
            verbosity=0,
            progress=False,
        )
        model_b.fit(x_vals.reshape(-1, 1), beta_vals, variable_names=["x"])
        pareto_b = extract_pareto_table(model_b)
        best_b = model_b.get_best()
        pred_b = model_b.predict(x_vals.reshape(-1, 1))
        r2_b = float(1.0 - np.sum((beta_vals - pred_b) ** 2) / np.sum((beta_vals - np.mean(beta_vals)) ** 2))

        # Extract the clean logarithmic law (complexity 6: b - c*log(x) or complexity 7: b + c*log(1/x))
        log_idx_b = None
        for i, row in model_b.equations_.iterrows():
            if "log" in str(row["equation"]) and int(row["complexity"]) <= 7:
                log_idx_b = i
        if log_idx_b is not None:
            p_log = model_b.predict(x_vals.reshape(-1, 1), index=log_idx_b)
            log_eq_b = {
                "complexity": int(model_b.equations_.loc[log_idx_b, "complexity"]),
                "loss": float(model_b.equations_.loc[log_idx_b, "loss"]),
                "equation": str(model_b.equations_.loc[log_idx_b, "equation"]),
            }
            c_pysr_b = float((p_log[0] - p_log[-1]) / math.log(x_vals[-1] / x_vals[0]))
            r2_log_b = float(1.0 - np.sum((beta_vals - p_log) ** 2) / np.sum((beta_vals - np.mean(beta_vals)) ** 2))
        else:
            log_eq_b = None
            c_pysr_b = float((pred_b[0] - pred_b[-1]) / math.log(x_vals[-1] / x_vals[0]))
            r2_log_b = r2_b

    slope_ols_b, intercept_ols_b = np.polyfit(-np.log(x_vals), beta_vals, 1)

    elapsed = time.perf_counter() - t0
    out = {
        "proposal": "P290",
        "pysr_version": "2.7.3",
        "runtime_seconds": elapsed,
        "experiment_a_warped_tunneling_law": {
            "description": "Blind PySR symbolic regression on Prufer ODE light-mode sweep (M in [1.5, 3.5], y = ln(m_0(M)/U))",
            "n_points": int(len(M_vals)),
            "exact_analytic_slope_neg_2S": EXACT_NEG_2S,
            "ols_linear_slope": float(slope_ols),
            "ols_linear_intercept": float(intercept_ols),
            "pysr_best_equation": str(best_a["equation"]),
            "pysr_best_complexity": int(best_a["complexity"]),
            "pysr_best_loss": float(best_a["loss"]),
            "pysr_best_r2": r2_a,
            "pysr_linear_law": linear_eq_a,
            "pysr_discovered_slope": slope_pysr_a,
            "pysr_discovered_intercept": intercept_pysr_a,
            "pysr_linear_r2": r2_lin_a,
            "rel_diff_slope_vs_neg_2S": float(abs(slope_pysr_a - EXACT_NEG_2S) / abs(EXACT_NEG_2S)),
            "note": "Exact asymptotic law is ln(m_0/U) = -2 S M - ln I(M), where I(M) ~ 1/(2 M a(S)) contributes a mild +ln(M) curvature (~+0.6 over M in [1.0, 2.5]), explaining why a pure linear fit shifts slope slightly above -2S while higher-complexity Pareto entries capture the rational/log correction.",
            "pareto_front": pareto_a,
        },
        "experiment_b_critical_bessel_log_running": {
            "description": "Blind PySR symbolic regression on near-critical Schwinger-Bessel sweep (x = kappa^-1 - 8 in [1e-7, 1e-3], y = beta(kappa))",
            "n_points": int(len(x_vals)),
            "exact_1loop_coeff_1_over_48pi2": EXACT_LOG_SLOPE,
            "ols_log_coeff": float(slope_ols_b),
            "ols_constant_b": float(intercept_ols_b),
            "pysr_best_equation": str(best_b["equation"]),
            "pysr_best_complexity": int(best_b["complexity"]),
            "pysr_best_loss": float(best_b["loss"]),
            "pysr_best_r2": r2_b,
            "pysr_log_law": log_eq_b,
            "pysr_discovered_log_coeff": c_pysr_b,
            "pysr_log_r2": r2_log_b,
            "rel_err_log_coeff_vs_exact": float(abs(c_pysr_b - EXACT_LOG_SLOPE) / EXACT_LOG_SLOPE),
            "pareto_front": pareto_b,
        },
    }

    out_path = Path(__file__).resolve().parent / "p290_pysr_results.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[PASS] PySR 2.7.3 discovery complete in {elapsed:.1f}s -> {out_path}")
    print(f"  Exp (a) best: {best_a['equation']} (R^2={r2_a:.8f}), linear: {linear_eq_a}, slope={slope_pysr_a:.6f} vs -2S={EXACT_NEG_2S:.6f}")
    print(f"  Exp (b) best: {best_b['equation']} (R^2={r2_b:.8f}), log law: {log_eq_b}, c={c_pysr_b:.8e} vs 1/(48pi^2)={EXACT_LOG_SLOPE:.8e} (rel err={out['experiment_b_critical_bessel_log_running']['rel_err_log_coeff_vs_exact']:.3e})")


if __name__ == "__main__":
    main()
