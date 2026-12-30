#!/usr/bin/env python3
"""
Post-numeric symbolic law discovery for P291 using PySR 2.7.3.

Reads the exact finite-N permutation-invariant quantum Lindblad outputs from
results.json and runs blind symbolic regression (deterministic, single-thread) on:
  (A) Exact finite-N steady collective intensity <J_+ J_->/N^2 vs pump ratio
      x = w/Gamma at N = 80 across the ordered superradiant interior x in [0.05, 0.70]
      to blindly discover the parabolic superradiant law (1/2) * x * (1 - x).
  (B) Exact finite-N integrated rotating-frame coherence time Gamma * tau_c(N) vs N
      at w/Gamma = 0.5 across the superradiant regime N in [24, 80] (and full
      N in [8, 80]) to blindly discover linear superradiant scaling Gamma*tau_c ~ c * N
      and measure the exact prefactor.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from pysr import PySRRegressor


def extract_pareto_rows(model: PySRRegressor) -> list[dict]:
    df = model.equations_
    rows = []
    for _, r in df.iterrows():
        rows.append({
            "complexity": int(r["complexity"]),
            "loss": float(r["loss"]),
            "score": float(r["score"]),
            "equation": str(r["equation"]),
            "sympy_format": str(r["sympy_format"]),
        })
    return rows


def main() -> None:
    t0 = time.perf_counter()
    here = Path(__file__).resolve().parent
    data = json.loads((here / "results.json").read_text(encoding="utf-8"))

    # --- Task A: Blind discovery of parabolic intensity law I(x) = (1/2) x (1 - x) ---
    sweep_x = data["quantum_collective_clock"]["intensity_gain_sweep_N80"]
    # Ordered interior x in [0.05, 0.70] (avoids finite-N critical rounding near x -> 1)
    pts_a = [r for r in sweep_x if r["w_over_Gamma"] <= 0.70 + 1e-9]
    X_a = np.array([[r["w_over_Gamma"]] for r in pts_a], dtype=np.float64)
    y_a = np.array([r["intensity_over_N2"] for r in pts_a], dtype=np.float64)
    y_a_mf = np.array([r["mean_field_law"] for r in pts_a], dtype=np.float64)

    # --- Task B: Blind discovery of linear superradiant coherence-time scaling Gamma*tau_c(N) ---
    sweep_n = data["quantum_collective_clock"]["finite_N_sweep"]
    X_b_all = np.array([[float(r["N"])] for r in sweep_n], dtype=np.float64)
    y_b_all = np.array([float(r["Gamma_tau_c"]) for r in sweep_n], dtype=np.float64)

    pts_b_ord = [r for r in sweep_n if r["N"] >= 32]
    X_b_ord = np.array([[float(r["N"])] for r in pts_b_ord], dtype=np.float64)
    y_b_ord = np.array([float(r["Gamma_tau_c"]) for r in pts_b_ord], dtype=np.float64)

    with tempfile.TemporaryDirectory() as tmpdir:
        # Task A: intensity vs x = w/Gamma
        model_a = PySRRegressor(
            niterations=50,
            populations=16,
            population_size=40,
            binary_operators=["+", "-", "*"],
            unary_operators=[],
            maxsize=9,
            parsimony=1e-5,
            random_state=291,
            deterministic=True,
            parallelism="serial",
            progress=False,
            verbosity=0,
            tempdir=tmpdir,
            delete_tempfiles=True,
        )
        model_a.fit(X_a, y_a, variable_names=["x"])
        pareto_a = extract_pareto_rows(model_a)
        best_a = model_a.get_best()
        pred_a = model_a.predict(X_a)
        rmse_a = float(np.sqrt(np.mean((pred_a - y_a) ** 2)))
        r2_a = float(1.0 - np.sum((pred_a - y_a) ** 2) / np.sum((y_a - np.mean(y_a)) ** 2))
        rmse_a_vs_mf = float(np.sqrt(np.mean((pred_a - y_a_mf) ** 2)))

        # Task B1: coherence time vs N across full sweep N = 8..80
        model_b_all = PySRRegressor(
            niterations=50,
            populations=16,
            population_size=40,
            binary_operators=["+", "-", "*"],
            unary_operators=[],
            maxsize=7,
            parsimony=1e-3,
            random_state=291,
            deterministic=True,
            parallelism="serial",
            progress=False,
            verbosity=0,
            tempdir=tmpdir,
            delete_tempfiles=True,
        )
        model_b_all.fit(X_b_all, y_b_all, variable_names=["n_emit"])
        pareto_b_all = extract_pareto_rows(model_b_all)
        best_b_all = model_b_all.get_best()
        pred_b_all = model_b_all.predict(X_b_all)
        r2_b_all = float(1.0 - np.sum((pred_b_all - y_b_all) ** 2) / np.sum((y_b_all - np.mean(y_b_all)) ** 2))

        # Task B2: coherence time vs N in superradiant linear regime N = 32..80
        model_b_ord = PySRRegressor(
            niterations=50,
            populations=16,
            population_size=40,
            binary_operators=["+", "-", "*"],
            unary_operators=[],
            maxsize=7,
            parsimony=1e-2,
            random_state=291,
            deterministic=True,
            parallelism="serial",
            progress=False,
            verbosity=0,
            tempdir=tmpdir,
            delete_tempfiles=True,
        )
        model_b_ord.fit(X_b_ord, y_b_ord, variable_names=["n_emit"])
        pareto_b_ord = extract_pareto_rows(model_b_ord)
        best_b_ord = model_b_ord.get_best()
        pred_b_ord = model_b_ord.predict(X_b_ord)
        r2_b_ord = float(1.0 - np.sum((pred_b_ord - y_b_ord) ** 2) / np.sum((y_b_ord - np.mean(y_b_ord)) ** 2))

    # Exact OLS reference slopes for transparent comparison
    slope_all, intercept_all = [float(v) for v in np.polyfit(X_b_all[:, 0], y_b_all, 1)]
    slope_ord, intercept_ord = [float(v) for v in np.polyfit(X_b_ord[:, 0], y_b_ord, 1)]
    # Quadratic fit on Task A for transparent comparison vs (1/2) x - (1/2) x^2
    c2_a, c1_a, c0_a = [float(v) for v in np.polyfit(X_a[:, 0], y_a, 2)]

    dt = time.perf_counter() - t0
    out = {
        "proposal": "P291",
        "pysr_version": "2.7.3",
        "runtime_seconds": dt,
        "task_A_steady_intensity_N80": {
            "description": "Blind PySR discovery of <J_+ J_->/N^2 vs x = w/Gamma on exact N=80 ordered window x in [0.05, 0.70]",
            "n_points": len(pts_a),
            "x_range": [float(X_a[0, 0]), float(X_a[-1, 0])],
            "analytic_thermodynamic_law": "0.5 * x * (1 - x) = 0.5*x - 0.5*x^2",
            "best_equation": str(best_a["equation"]),
            "best_sympy": str(best_a["sympy_format"]),
            "best_complexity": int(best_a["complexity"]),
            "best_loss": float(best_a["loss"]),
            "rmse_vs_N80_data": rmse_a,
            "rmse_vs_mean_field": rmse_a_vs_mf,
            "r2": r2_a,
            "ols_quadratic_fit": {"c2": c2_a, "c1": c1_a, "c0": c0_a},
            "pareto_frontier": pareto_a,
        },
        "task_B1_coherence_time_full_N8_80": {
            "description": "Blind PySR discovery of Gamma*tau_c(N) vs N at w/Gamma=0.5 across full exact sweep N in [8, 80]",
            "n_points": len(sweep_n),
            "N_range": [int(X_b_all[0, 0]), int(X_b_all[-1, 0])],
            "best_equation": str(best_b_all["equation"]),
            "best_sympy": str(best_b_all["sympy_format"]),
            "best_complexity": int(best_b_all["complexity"]),
            "best_loss": float(best_b_all["loss"]),
            "r2": r2_b_all,
            "ols_linear_fit": {"slope": slope_all, "intercept": intercept_all},
            "pareto_frontier": pareto_b_all,
        },
        "task_B2_coherence_time_superradiant_N32_80": {
            "description": "Blind PySR discovery of linear superradiant scaling Gamma*tau_c(N) ~ a*N + b on N in [32, 80]",
            "n_points": len(pts_b_ord),
            "N_range": [int(X_b_ord[0, 0]), int(X_b_ord[-1, 0])],
            "best_equation": str(best_b_ord["equation"]),
            "best_sympy": str(best_b_ord["sympy_format"]),
            "best_complexity": int(best_b_ord["complexity"]),
            "best_loss": float(best_b_ord["loss"]),
            "r2": r2_b_ord,
            "ols_linear_fit": {"slope": slope_ord, "intercept": intercept_ord},
            "pareto_frontier": pareto_b_ord,
        },
    }

    out_path = here / "p291_pysr_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print(f"[PASS] P291 PySR 2.7.3 discovery completed in {dt:.2f}s")
    print(f"  Task A  (intensity vs x, N=80):  best = {out['task_A_steady_intensity_N80']['best_sympy']} (R^2={r2_a:.6f})")
    print(f"  Task B1 (Gamma*tau_c, N=8..80):  best = {out['task_B1_coherence_time_full_N8_80']['best_sympy']} (R^2={r2_b_all:.6f})")
    print(f"  Task B2 (Gamma*tau_c, N=32..80): best = {out['task_B2_coherence_time_superradiant_N32_80']['best_sympy']} (R^2={r2_b_ord:.6f})")


if __name__ == "__main__":
    main()
