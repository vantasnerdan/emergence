#!/usr/bin/env python3
"""
Post-numeric symbolic discovery for P288 using PySR 2.7.3.

Reads the 4D Brillouin-torus numerical results from p288_hessian_results.json and runs
blind symbolic regression on:
  (A1) Raw emergent Maxwell stiffness beta_eff(kappa)/N vs kappa under exact relative-L2
       loss ((pred - target)/target)^2 across kappa in [0.002, 0.030] (4.5 decades)
       to blindly discover 2 * kappa^4 and 2 * kappa^4 + 120 * kappa^6.
  (A2) Reduced stiffness (beta_eff(kappa)/N) / kappa^4 vs kappa on kappa <= 0.015
       to blindly discover the exact leading constant 2 and subleading 120 * kappa^2.
  (B)  Extracted two-polarization Euclidean pole energy E vs (|k|, c_gamma = kappa_s/kappa_0)
       in the long-wavelength regime across isotropic and anisotropic hoppings to blindly
       discover E = c_gamma * |k|.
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
    data = json.loads((here / "p288_hessian_results.json").read_text(encoding="utf-8"))

    sweep = data["kappa_sweep"]
    kappas_all = np.array([r["kappa"] for r in sweep], dtype=np.float64)
    beta_all = np.array([r["beta_exact_over_N"] for r in sweep], dtype=np.float64)

    with tempfile.TemporaryDirectory() as tmpdir:
        # --- Task A1: Blind discovery of raw beta_eff(kappa)/N vs kappa via relative-L2 loss ---
        mask_a1 = kappas_all <= 0.030
        X_a1 = kappas_all[mask_a1].reshape(-1, 1)
        y_a1 = beta_all[mask_a1]

        model_a1 = PySRRegressor(
            niterations=45,
            populations=16,
            population_size=40,
            binary_operators=["+", "-", "*"],
            unary_operators=["square"],
            elementwise_loss="rel_l2(prediction, target) = ((prediction - target) / target)^2",
            maxsize=12,
            parsimony=1e-4,
            random_state=288,
            deterministic=True,
            parallelism="serial",
            progress=False,
            verbosity=0,
            tempdir=tmpdir,
            delete_tempfiles=True,
        )
        model_a1.fit(X_a1, y_a1, variable_names=["kappa"])
        pareto_a1 = extract_pareto_rows(model_a1)
        best_a1 = model_a1.get_best()
        y_pred_a1 = model_a1.predict(X_a1)
        rel_err_a1 = float(np.max(np.abs((y_pred_a1 - y_a1) / y_a1)))

        # --- Task A2: Blind discovery of reduced stiffness (beta_eff/N)/kappa^4 = 2 + 120*kappa^2 ---
        mask_a2 = kappas_all <= 0.015
        X_a2 = kappas_all[mask_a2].reshape(-1, 1)
        y_a2 = beta_all[mask_a2] / (kappas_all[mask_a2] ** 4)

        model_a2 = PySRRegressor(
            niterations=45,
            populations=16,
            population_size=40,
            binary_operators=["+", "-", "*"],
            unary_operators=["square"],
            maxsize=10,
            parsimony=1e-4,
            random_state=288,
            deterministic=True,
            parallelism="serial",
            progress=False,
            verbosity=0,
            tempdir=tmpdir,
            delete_tempfiles=True,
        )
        model_a2.fit(X_a2, y_a2, variable_names=["kappa"])
        pareto_a2 = extract_pareto_rows(model_a2)
        best_a2 = model_a2.get_best()
        y_pred_a2 = model_a2.predict(X_a2)
        rel_err_a2 = float(np.max(np.abs((y_pred_a2 - y_a2) / y_a2)))

        # --- Task B: Blind discovery of long-wavelength dispersion E = c_gamma * k ---
        disp = data["pysr_dispersion_table"]
        # Long-wavelength modes (|k| <= 0.35: (1,0,0), (1,1,0), (1,1,1)) across all 7 speeds (21 pts)
        disp_lw = [r for r in disp if r["k_norm_cont"] <= 0.35]
        X_b = np.array([[r["k_norm_cont"], r["c_gamma_leading"]] for r in disp_lw], dtype=np.float64)
        y_b = np.array([r["E_extracted"] for r in disp_lw], dtype=np.float64)

        model_b = PySRRegressor(
            niterations=45,
            populations=16,
            population_size=40,
            binary_operators=["+", "-", "*", "/"],
            unary_operators=[],
            maxsize=8,
            parsimony=1e-3,
            random_state=288,
            deterministic=True,
            parallelism="serial",
            progress=False,
            verbosity=0,
            tempdir=tmpdir,
            delete_tempfiles=True,
        )
        model_b.fit(X_b, y_b, variable_names=["k", "c_gamma"])
        pareto_b = extract_pareto_rows(model_b)
        best_b = model_b.get_best()
        y_pred_b = model_b.predict(X_b)
        rel_err_b = float(np.max(np.abs((y_pred_b - y_b) / y_b)))

    print("=== PySR Task A1: raw beta_eff(kappa)/N vs kappa (relative-L2 loss) ===")
    for row in pareto_a1:
        print(f"  c={row['complexity']:2d}  loss={row['loss']:.3e}  eq={row['sympy_format']}")
    print(f"  BEST: {best_a1['sympy_format']}  (max rel err = {rel_err_a1:.3e})")

    print("\n=== PySR Task A2: (beta_eff/N)/kappa^4 vs kappa (kappa <= 0.015) ===")
    for row in pareto_a2:
        print(f"  c={row['complexity']:2d}  loss={row['loss']:.3e}  eq={row['sympy_format']}")
    print(f"  BEST: {best_a2['sympy_format']}  (max rel err = {rel_err_a2:.3e})")

    print("\n=== PySR Task B: E vs (k, c_gamma) (long-wavelength |k| <= 0.35) ===")
    for row in pareto_b:
        print(f"  c={row['complexity']:2d}  loss={row['loss']:.3e}  eq={row['sympy_format']}")
    print(f"  BEST: {best_b['sympy_format']}  (max rel err = {rel_err_b:.3e})")

    payload = {
        "proposal": "P288",
        "pysr_version": __import__("pysr").__version__,
        "runtime_seconds": time.perf_counter() - t0,
        "task_A1_beta_eff_vs_kappa": {
            "n_points": int(len(y_a1)),
            "kappa_range": [float(X_a1.min()), float(X_a1.max())],
            "best_complexity": int(best_a1["complexity"]),
            "best_equation": str(best_a1["equation"]),
            "best_sympy": str(best_a1["sympy_format"]),
            "best_loss": float(best_a1["loss"]),
            "max_rel_err": rel_err_a1,
            "pareto_front": pareto_a1,
        },
        "task_A2_reduced_stiffness_vs_kappa": {
            "n_points": int(len(y_a2)),
            "kappa_range": [float(X_a2.min()), float(X_a2.max())],
            "best_complexity": int(best_a2["complexity"]),
            "best_equation": str(best_a2["equation"]),
            "best_sympy": str(best_a2["sympy_format"]),
            "best_loss": float(best_a2["loss"]),
            "max_rel_err": rel_err_a2,
            "pareto_front": pareto_a2,
        },
        "task_B_dispersion_E_vs_k_cgamma": {
            "n_points": int(len(y_b)),
            "k_range": [float(X_b[:, 0].min()), float(X_b[:, 0].max())],
            "c_gamma_range": [float(X_b[:, 1].min()), float(X_b[:, 1].max())],
            "best_complexity": int(best_b["complexity"]),
            "best_equation": str(best_b["equation"]),
            "best_sympy": str(best_b["sympy_format"]),
            "best_loss": float(best_b["loss"]),
            "max_rel_err": rel_err_b,
            "pareto_front": pareto_b,
        },
    }

    out_path = here / "p288_pysr_results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Wrote {out_path} in {payload['runtime_seconds']:.2f}s")


if __name__ == "__main__":
    main()
