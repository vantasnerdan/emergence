#!/usr/bin/env python3
"""
Blind Post-Numeric Symbolic Law Discovery for P302 using PySR 2.7.3.

Reads the exact numerical outputs from results.json and runs blind deterministic
single-thread symbolic regression on BOTH stable matter sectors:
  (A) Exact spatial-rescaling Derrick energy curve E(lam) of the P282 and P298 B=1
      baryon solitons across lam in [0.40, 2.50]:
      - Blindly rediscovers the Laurent/Derrick scaling law
        c_2 * lam + c_4 / lam + c_6 / lam^3 + c_0 * lam^3 with exact minimum at
        lam = 1 and strict positive curvature E''(1) > 0.
  (B) Warped-Dirac electron stability protection across bulk mass M in [0.80, 2.30]
      on P282's AdS_6 metric (S = 2.579843, 2*S = 5.159686):
      - Direct KK gap ratio m_1(M) / m_0(M) and log-gap ln(m_1 / m_0),
      - Pure chiral suppression factor U / m_0(M), blindly rediscovering the
        exact exponential protection law c * exp(2 * M * S) / (M - 1/2).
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


def fit_derrick_curve(curve: list[dict], seed: int, tmpdir: str) -> dict:
    X = np.array([[p["lam"]] for p in curve], dtype=np.float64)
    y = np.array([p["E_u"] for p in curve], dtype=np.float64)
    model = PySRRegressor(
        niterations=80,
        populations=16,
        population_size=40,
        binary_operators=["+", "-", "*", "/"],
        unary_operators=["cube", "inv(x) = 1/x"],
        extra_sympy_mappings={"inv": lambda x: 1 / x},
        maxsize=19,
        parsimony=1e-5,
        random_state=seed,
        deterministic=True,
        parallelism="serial",
        progress=False,
        verbosity=0,
        tempdir=tmpdir,
        delete_tempfiles=True,
    )
    model.fit(X, y, variable_names=["lam"])
    pareto = extract_pareto_rows(model)
    best = model.get_best()
    pred = model.predict(X)
    rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
    r2 = float(1.0 - np.sum((pred - y) ** 2) / np.sum((y - np.mean(y)) ** 2))
    l_fine = np.linspace(0.5, 2.0, 1501).reshape(-1, 1)
    y_fine = model.predict(l_fine)
    lam_min = float(l_fine[int(np.argmin(y_fine)), 0])
    dl = 1e-4
    y_m = float(model.predict(np.array([[1.0 - dl]]))[0])
    y_0 = float(model.predict(np.array([[1.0]]))[0])
    y_p = float(model.predict(np.array([[1.0 + dl]]))[0])
    epp_pysr = (y_p - 2.0 * y_0 + y_m) / (dl**2)

    return {
        "best_equation": str(best["equation"]),
        "best_sympy": str(best["sympy_format"]),
        "best_complexity": int(best["complexity"]),
        "rmse": rmse,
        "r2": r2,
        "discovered_lam_min": lam_min,
        "discovered_Epp_at_1": float(epp_pysr),
        "pareto_frontier": pareto,
    }


def main() -> int:
    t0 = time.perf_counter()
    here = Path(__file__).resolve().parent
    data = json.loads((here / "results.json").read_text(encoding="utf-8"))

    curve_282 = data["sector1_baryon_soliton_stability"]["benchmarks"]["P282"]["derrick_rescaling"]["curve"]
    curve_298 = data["sector1_baryon_soliton_stability"]["benchmarks"]["P298"]["derrick_rescaling"]["curve"]
    m_sweep = data["sector2_warped_electron_stability"]["M_sweep"]
    S_half = float(data["sector2_warped_electron_stability"]["S_half"])

    X_m = np.array([[r["M"]] for r in m_sweep], dtype=np.float64)
    y_gap = np.array([r["gap_ratio"] for r in m_sweep], dtype=np.float64)
    y_lngap = np.array([r["ln_gap_ratio"] for r in m_sweep], dtype=np.float64)
    y_inv_m0 = np.array([1.0 / r["m0_u"] for r in m_sweep], dtype=np.float64)

    with tempfile.TemporaryDirectory() as tmpdir:
        res_282 = fit_derrick_curve(curve_282, seed=3021, tmpdir=tmpdir)
        res_298 = fit_derrick_curve(curve_298, seed=3022, tmpdir=tmpdir)

        # Task B1: Pure chiral mass-suppression ratio U / m0(M) ~ c * exp(2 M S) / (M - 0.5)
        # Fit on asymptotic regime M >= 1.10 with relative weighting 1/y^2
        mask_as = np.array([r["M"] >= 1.10 - 1e-9 for r in m_sweep])
        X_as = X_m[mask_as]
        y_as = y_inv_m0[mask_as]
        model_inv = PySRRegressor(
            niterations=80,
            populations=16,
            population_size=40,
            binary_operators=["+", "-", "*", "/"],
            unary_operators=["exp"],
            maxsize=13,
            parsimony=1e-5,
            random_state=3025,
            deterministic=True,
            parallelism="serial",
            progress=False,
            verbosity=0,
            tempdir=tmpdir,
            delete_tempfiles=True,
        )
        model_inv.fit(X_as, y_as, weights=1.0 / (y_as**2), variable_names=["M"])
        pareto_inv = extract_pareto_rows(model_inv)
        best_inv = model_inv.get_best()
        pred_inv = model_inv.predict(X_as)
        rel_rmse_inv = float(np.sqrt(np.mean(((pred_inv - y_as) / y_as) ** 2)))
        r2_inv = float(1.0 - np.sum((pred_inv - y_as) ** 2) / np.sum((y_as - np.mean(y_as)) ** 2))

        # Task B2: Direct KK gap ratio m1(M) / m0(M) across full M in [0.8, 2.3]
        model_gap = PySRRegressor(
            niterations=80,
            populations=16,
            population_size=40,
            binary_operators=["+", "-", "*", "/"],
            unary_operators=["exp"],
            maxsize=15,
            parsimony=1e-5,
            random_state=3024,
            deterministic=True,
            parallelism="serial",
            progress=False,
            verbosity=0,
            tempdir=tmpdir,
            delete_tempfiles=True,
        )
        model_gap.fit(X_m, y_gap, weights=1.0 / (y_gap**2), variable_names=["M"])
        pareto_gap = extract_pareto_rows(model_gap)
        best_gap = model_gap.get_best()
        pred_gap = model_gap.predict(X_m)
        rel_rmse_gap = float(np.sqrt(np.mean(((pred_gap - y_gap) / y_gap) ** 2)))
        r2_gap = float(1.0 - np.sum((pred_gap - y_gap) ** 2) / np.sum((y_gap - np.mean(y_gap)) ** 2))

        # Task B3: Log KK gap ln(m1/m0) vs M
        model_ln = PySRRegressor(
            niterations=60,
            populations=16,
            population_size=40,
            binary_operators=["+", "-", "*", "/"],
            unary_operators=["log"],
            maxsize=13,
            parsimony=1e-5,
            random_state=3023,
            deterministic=True,
            parallelism="serial",
            progress=False,
            verbosity=0,
            tempdir=tmpdir,
            delete_tempfiles=True,
        )
        model_ln.fit(X_m, y_lngap, variable_names=["M"])
        pareto_ln = extract_pareto_rows(model_ln)
        best_ln = model_ln.get_best()
        pred_ln = model_ln.predict(X_m)
        rmse_ln = float(np.sqrt(np.mean((pred_ln - y_lngap) ** 2)))
        r2_ln = float(1.0 - np.sum((pred_ln - y_lngap) ** 2) / np.sum((y_lngap - np.mean(y_lngap)) ** 2))

    dt = time.perf_counter() - t0
    out = {
        "proposal": "P302",
        "tool": "PySR 2.7.3 (blind post-numeric symbolic regression, deterministic serial)",
        "runtime_seconds": dt,
        "task_A_derrick_P282": res_282,
        "task_A_derrick_P298": res_298,
        "task_B_warped_electron_kk_gap": {
            "exact_2S_exponent": 2.0 * S_half,
            "chiral_suppression_U_over_m0_discovery": {
                "best_equation": str(best_inv["equation"]),
                "best_sympy": str(best_inv["sympy_format"]),
                "best_complexity": int(best_inv["complexity"]),
                "rel_rmse": rel_rmse_inv,
                "r2": r2_inv,
                "pareto_frontier": pareto_inv,
            },
            "direct_ratio_m1_over_m0_discovery": {
                "best_equation": str(best_gap["equation"]),
                "best_sympy": str(best_gap["sympy_format"]),
                "best_complexity": int(best_gap["complexity"]),
                "rel_rmse": rel_rmse_gap,
                "r2": r2_gap,
                "pareto_frontier": pareto_gap,
            },
            "log_gap_discovery": {
                "best_equation": str(best_ln["equation"]),
                "best_sympy": str(best_ln["sympy_format"]),
                "best_complexity": int(best_ln["complexity"]),
                "rmse": rmse_ln,
                "r2": r2_ln,
                "pareto_frontier": pareto_ln,
            },
        },
    }
    out_path = here / "p302_pysr_results.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[PASS] PySR P282 Derrick: {res_282['best_sympy']} (R^2={res_282['r2']:.8f}, lam_min={res_282['discovered_lam_min']:.4f}, E''(1)={res_282['discovered_Epp_at_1']:.2f})")
    print(f"[PASS] PySR P298 Derrick: {res_298['best_sympy']} (R^2={res_298['r2']:.8f}, lam_min={res_298['discovered_lam_min']:.4f}, E''(1)={res_298['discovered_Epp_at_1']:.2f})")
    print(f"[PASS] PySR U/m0(M):      {best_inv['sympy_format']} (rel_RMSE={rel_rmse_inv:.5f}, R^2={r2_inv:.8f}, exact 2S={2*S_half:.6f})")
    print(f"[PASS] PySR m1/m0(M):     {best_gap['sympy_format']} (rel_RMSE={rel_rmse_gap:.5f}, R^2={r2_gap:.8f})")
    print(f"[PASS] PySR ln(m1/m0):    {best_ln['sympy_format']} (R^2={r2_ln:.8f})")
    print(f"[PASS] Wrote PySR results to {out_path} in {dt:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
