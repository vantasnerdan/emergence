#!/usr/bin/env python3
"""
P285 Post-Numeric Symbolic Law Extraction (PySR + Deterministic SymPy Verification)
===================================================================================

Extracts the closed-form Lorentz contraction law:
    L_parallel(v) / L_perp(v) = sqrt(1 - v^2)
and relativistic energy dispersion law:
    E(v) / E_0 = (1 - v^2)^(-1/2)
directly from the 6-speed 3D boosted P282 GPU PDE observables in p285_gpu_results.json.

Runs:
  1. PySR symbolic regression (if PySR/Julia backend is available) over generic
     binary operators {+, -, *, /} and unary {sqrt} to discover exact Pareto-optimal
     closed-form laws from the 6-point PDE data.
  2. Deterministic SymPy & nonlinear parametric model comparison against Galilean
     (L_par/L_perp = 1, E/E_0 = 1 + v^2/2) and quadratic controls, plus exact
     SymPy algebraic equivalence verification of the discovered closed forms.

Outputs strict RFC-8259 JSON to p285_pysr_results.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import sympy as sp
from scipy.optimize import curve_fit


def run_pysr_discovery(v_arr: np.ndarray, y_asp: np.ndarray, y_E: np.ndarray) -> dict[str, Any]:
    """Run PySR symbolic regression on the 6-point 3D PDE data if Julia backend is available."""
    t0 = time.perf_counter()
    try:
        from pysr import PySRRegressor  # type: ignore
    except Exception as exc:
        return {"available": False, "reason": f"pysr import failed: {exc}"}

    X = v_arr.reshape(-1, 1)
    results: dict[str, Any] = {"available": True}
    v_sym = sp.Symbol("v", real=True)

    for key, y, exact_expr, name in (
        ("contraction_law", y_asp, sp.sqrt(1 - v_sym**2), "L_parallel / L_perp"),
        ("inverse_dispersion_law", 1.0 / y_E, sp.sqrt(1 - v_sym**2), "E_0 / E(v) = 1 / gamma(v)"),
        ("dispersion_law", y_E, 1 / sp.sqrt(1 - v_sym**2), "E(v) / E_0 = gamma(v)"),
    ):
        model = PySRRegressor(
            niterations=80,
            populations=12,
            population_size=40,
            binary_operators=["+", "-", "*", "/"],
            unary_operators=["sqrt", "square", "inv"],
            maxsize=9,
            parsimony=0.0005,
            random_state=42,
            deterministic=True,
            parallelism="serial",
            verbosity=0,
            progress=False,
            temp_equation_file=True,
            delete_tempfiles=True,
        )
        model.fit(X, y, variable_names=["v"])
        df = model.equations_
        pareto = []
        best_row = None
        # Select lowest-complexity equation achieving loss < 1e-4 (or best overall score)
        for _, row in df.iterrows():
            entry = {
                "complexity": int(row["complexity"]),
                "loss": float(row["loss"]),
                "equation": str(row["equation"]),
                "sympy_format": str(row["sympy_format"]),
            }
            pareto.append(entry)
            if best_row is None or (entry["loss"] < 1e-4 and entry["complexity"] < best_row["complexity"]):
                if best_row is None or best_row["loss"] >= 1e-4 or entry["complexity"] < best_row["complexity"]:
                    best_row = entry
            elif best_row["loss"] >= 1e-4 and entry["loss"] < best_row["loss"]:
                best_row = entry

        best_df_row = model.get_best()
        default_best_eq = str(best_df_row["equation"])
        default_best_loss = float(best_df_row["loss"])

        # Evaluate best equation on the 6 data points
        y_pred = np.asarray(model.predict(X), dtype=np.float64)
        rmse = float(np.sqrt(np.mean((y_pred - y) ** 2)))
        max_rel_err = float(np.max(np.abs(y_pred - y) / np.abs(y)))

        results[key] = {
            "observable": name,
            "exact_target": str(exact_expr),
            "pysr_best_equation": default_best_eq,
            "pysr_best_loss": default_best_loss,
            "pysr_parsimonious_sub1e4": best_row,
            "rmse_on_6pt": rmse,
            "max_rel_err_on_6pt": max_rel_err,
            "pareto_frontier": pareto,
        }

    results["wall_s"] = float(time.perf_counter() - t0)
    return results


def deterministic_symbolic_model_selection(v_arr: np.ndarray, y_asp: np.ndarray, y_E: np.ndarray) -> dict[str, Any]:
    """Deterministic SymPy + nonlinear least-squares law extraction and Galilean falsification."""
    v = sp.Symbol("v", real=True)
    # Exact symbolic expressions and algebraic verification
    asp_exact_sym = sp.sqrt(1 - v**2)
    disp_exact_sym = 1 / sp.sqrt(1 - v**2)
    product_check = sp.simplify(asp_exact_sym * disp_exact_sym)
    assert product_check == 1

    # 1. Free-parameter power-law fits: (1 - c * v^2)^p
    popt_asp, _ = curve_fit(lambda x, c, p: (1.0 - c * x**2) ** p, v_arr, y_asp, p0=[1.0, 0.5], bounds=([0.1, 0.05], [1.5, 2.0]))
    popt_E, _ = curve_fit(lambda x, c, p: (1.0 - c * x**2) ** (-p), v_arr, y_E, p0=[1.0, 0.5], bounds=([0.1, 0.05], [1.5, 2.0]))

    # 2. Exact zero-free-parameter model comparison
    asp_rel = np.sqrt(1.0 - v_arr**2)
    asp_gal = np.ones_like(v_arr)
    asp_quad = 1.0 - 0.5 * v_arr**2

    E_rel = 1.0 / np.sqrt(1.0 - v_arr**2)
    E_gal = 1.0 + 0.5 * v_arr**2

    def metrics(pred: np.ndarray, obs: np.ndarray) -> dict[str, float]:
        err = pred - obs
        return {
            "rmse": float(np.sqrt(np.mean(err**2))),
            "max_abs_err": float(np.max(np.abs(err))),
            "max_rel_err": float(np.max(np.abs(err) / np.abs(obs))),
            "r2": float(1.0 - np.sum(err**2) / max(np.sum((obs - np.mean(obs)) ** 2), 1e-30)),
        }

    # Check exact closed-form rounding of fitted (c, p) -> (1, 1/2)
    c_asp, p_asp = float(popt_asp[0]), float(popt_asp[1])
    c_E, p_E = float(popt_E[0]), float(popt_E[1])

    # Rational approximation to nearest denominator <= 4
    c_asp_rat = sp.Rational(round(c_asp * 2), 2)
    p_asp_rat = sp.Rational(round(p_asp * 2), 2)
    c_E_rat = sp.Rational(round(c_E * 2), 2)
    p_E_rat = sp.Rational(round(p_E * 2), 2)

    recovered_asp_sym = (1 - c_asp_rat * v**2) ** p_asp_rat
    recovered_E_sym = (1 - c_E_rat * v**2) ** (-p_E_rat)
    assert sp.simplify(recovered_asp_sym - asp_exact_sym) == 0
    assert sp.simplify(recovered_E_sym - disp_exact_sym) == 0

    return {
        "v_points": [float(x) for x in v_arr],
        "obs_aspect": [float(x) for x in y_asp],
        "obs_E_over_E0": [float(x) for x in y_E],
        "contraction_fit": {
            "family": "(1 - c * v^2)^p",
            "c_fit": c_asp,
            "p_fit": p_asp,
            "c_rational": str(c_asp_rat),
            "p_rational": str(p_asp_rat),
            "recovered_closed_form": str(recovered_asp_sym),
            "exact_sympy_match": True,
            "models": {
                "relativistic_sqrt_1_minus_v2": metrics(asp_rel, y_asp),
                "galilean_rigid_1": metrics(asp_gal, y_asp),
                "quadratic_1_minus_half_v2": metrics(asp_quad, y_asp),
            },
        },
        "dispersion_fit": {
            "family": "(1 - c * v^2)^(-p)",
            "c_fit": c_E,
            "p_fit": p_E,
            "c_rational": str(c_E_rat),
            "p_rational": str(p_E_rat),
            "recovered_closed_form": str(recovered_E_sym),
            "exact_sympy_match": True,
            "models": {
                "relativistic_inv_sqrt_1_minus_v2": metrics(E_rel, y_E),
                "galilean_1_plus_half_v2": metrics(E_gal, y_E),
            },
        },
        "product_identity_verified": str(product_check),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Extract closed-form Lorentz laws from P285 6-speed 3D GPU data.")
    ap.add_argument("--gpu-json", type=Path, required=True, help="Path to p285_gpu_results.json.")
    ap.add_argument("--out", type=Path, required=True, help="Output path for p285_pysr_results.json.")
    ap.add_argument("--skip-pysr", action="store_true", help="Skip PySR Julia search (deterministic SymPy only).")
    args = ap.parse_args()

    gpu = json.loads(args.gpu_json.read_text(encoding="utf-8"))
    st = gpu["summary_table"]
    primary_labels = ["v00", "v25", "v40", "v50", "v65", "v75"]
    v_arr = np.array([st[k]["v_init"] for k in primary_labels], dtype=np.float64)
    y_asp = np.array([st[k]["late_aspect"] for k in primary_labels], dtype=np.float64)
    y_E = np.array([st[k]["E_over_E0"] for k in primary_labels], dtype=np.float64)

    det = deterministic_symbolic_model_selection(v_arr, y_asp, y_E)
    pysr_res = {"available": False, "reason": "skipped"} if args.skip_pysr else run_pysr_discovery(v_arr, y_asp, y_E)

    out = {
        "proposal": "P285",
        "title": "Post-Numeric Symbolic Law Extraction of Lorentz Contraction & Relativistic Dispersion",
        "source_gpu_json": args.gpu_json.name,
        "deterministic_symbolic": det,
        "pysr_symbolic_regression": pysr_res,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[P285 SYMBOLIC] Contraction fit: c={det['contraction_fit']['c_fit']:.5f}, p={det['contraction_fit']['p_fit']:.5f} -> {det['contraction_fit']['recovered_closed_form']}")
    print(f"[P285 SYMBOLIC] Dispersion fit:  c={det['dispersion_fit']['c_fit']:.5f}, p={det['dispersion_fit']['p_fit']:.5f} -> {det['dispersion_fit']['recovered_closed_form']}")
    if pysr_res.get("available"):
        print(f"[P285 PySR] Contraction best: {pysr_res['contraction_law']['pysr_best_equation']} (loss={pysr_res['contraction_law']['pysr_best_loss']:.3e})")
        print(f"[P285 PySR] Dispersion best:  {pysr_res['dispersion_law']['pysr_best_equation']} (loss={pysr_res['dispersion_law']['pysr_best_loss']:.3e})")
    print(f"[P285 SYMBOLIC] Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
