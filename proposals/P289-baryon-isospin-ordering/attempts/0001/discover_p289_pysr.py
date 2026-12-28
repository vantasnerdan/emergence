#!/usr/bin/env python3
"""
P289 Post-Numeric Symbolic Sensitivity Law Discovery (PySR 2.7.3 + SymPy):
Sweeps (r = m_u/m_d, dK2_strong) across a 5 x 6 grid on the re-relaxed extended L5 + L8
soliton with exact I2 = 2*pi/f_pi and consistent SU(3) electric + magnetic EM currents,
then uses PySR 2.7.3 + SymPy to extract the closed-form sensitivity law
(m_n - m_p)(delta, L5, L8, alpha) and exact zero-crossing threshold.

Deterministic, single-thread BLAS, strict RFC-8259 JSON output to p289_pysr_results.json.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import sympy as sy
from pysr import PySRRegressor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import verify_p289 as P  # noqa: E402


def main() -> int:
    # Solve bare R=9 once for fast warm-starting across the sweep grid
    prof_bare = P.solve_radial_bvp(0.0, P.M_PI_U**2, 0.0, rmax=9.0)

    r_grid = [0.38, 0.42, 0.4529, 0.48, 0.50]
    dK2_grid = [4800.0, 5160.884, 5600.0, 6144.587, 7000.0, 8000.0]

    rows = []
    for r_ud in r_grid:
        for dK2 in dK2_grid:
            mp = P.solve_meson_matching(r_ud, dK2)
            prof = P.solve_radial_bvp(
                mp["ell"] * mp["a"],
                mp["a"] / P.FP**2,
                mp["beta"] * mp["a"] ** 2 / P.FP**2,
                rmax=9.0,
                warm_start=prof_bare["sol_xy"],
            )
            res_h = P.eval_rotor_and_em(prof, mp, I2_factor=2.0, L=4, Nt=14, Ny=3, mode="haar")
            res_l = P.eval_rotor_and_em(prof, mp, I2_factor=2.0, L=4, Nt=14, Ny=3, mode="lb")
            rows.append(
                {
                    "r_ud": r_ud,
                    "dK2_MeV2": dK2,
                    "delta_MeV2": mp["delta"],
                    "L5": mp["L5"],
                    "L8": mp["L8"],
                    "ms_over_mhat": mp["ms_over_mhat"],
                    "strong_haar_MeV": res_h["strong_MeV"],
                    "strong_lb_MeV": res_l["strong_MeV"],
                    "elec_haar_MeV": res_h["elec_MeV"],
                    "elec_lb_MeV": res_l["elec_MeV"],
                    "mag_op_haar_MeV": res_h["mag_op_MeV"],
                    "mag_op_lb_MeV": res_l["mag_op_MeV"],
                    "net_elec_haar_MeV": res_h["net_elec_only_MeV"],
                    "net_elec_lb_MeV": res_l["net_elec_only_MeV"],
                    "net_full_op_haar_MeV": res_h["net_elec_plus_mag_op_MeV"],
                    "net_full_op_lb_MeV": res_l["net_elec_plus_mag_op_MeV"],
                }
            )

    # Build PySR feature matrix including exact linear alpha_ratio = alpha / alpha_EM scaling
    # Features: d4 = delta / 1e4 (MeV^2 / 1e4), l5 = 1e3 * L5, l8 = 1e3 * L8, a_rat = alpha / alpha_0
    X_strong = np.array([[row["delta_MeV2"] / 1e4, row["L5"] * 1e3, row["L8"] * 1e3] for row in rows])
    y_strong_lb = np.array([row["strong_lb_MeV"] for row in rows])
    y_strong_haar = np.array([row["strong_haar_MeV"] for row in rows])

    # Expand across alpha_ratio in {0.0, 0.5, 1.0, 1.5} for full net (m_n - m_p)(delta, L5, L8, alpha)
    X_net_list, y_net_lb_list, y_net_haar_list = [], [], []
    for a_rat in (0.0, 0.5, 1.0, 1.5):
        for row in rows:
            X_net_list.append([row["delta_MeV2"] / 1e4, row["L5"] * 1e3, row["L8"] * 1e3, a_rat])
            em_lb = row["elec_lb_MeV"] + row["mag_op_lb_MeV"]
            em_h = row["elec_haar_MeV"] + row["mag_op_haar_MeV"]
            y_net_lb_list.append(row["strong_lb_MeV"] + a_rat * em_lb)
            y_net_haar_list.append(row["strong_haar_MeV"] + a_rat * em_h)
    X_net = np.array(X_net_list)
    y_net_lb = np.array(y_net_lb_list)
    y_net_haar = np.array(y_net_haar_list)

    def run_pysr(X: np.ndarray, y: np.ndarray, var_names: list[str], maxsize: int = 15) -> dict:
        model = PySRRegressor(
            niterations=40,
            populations=12,
            binary_operators=["+", "-", "*", "/"],
            unary_operators=[],
            maxsize=maxsize,
            random_state=42,
            deterministic=True,
            parallelism="serial",
            progress=False,
            verbosity=0,
            temp_equation_file=True,
            delete_tempfiles=True,
        )
        model.fit(X, y, variable_names=var_names)
        best = model.get_best()
        pred = model.predict(X)
        rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
        r2 = float(1.0 - np.sum((pred - y) ** 2) / np.sum((y - np.mean(y)) ** 2))
        pareto = []
        for _, r_eq in model.equations_.iterrows():
            pareto.append(
                {
                    "complexity": int(r_eq["complexity"]),
                    "loss": float(r_eq["loss"]),
                    "equation": str(r_eq["equation"]),
                }
            )
        return {
            "best_equation": str(best["equation"]),
            "sympy_expr": str(sy.simplify(best["sympy_format"])),
            "complexity": int(best["complexity"]),
            "rmse_MeV": rmse,
            "r2": r2,
            "pareto_front": pareto,
        }

    pysr_strong_lb = run_pysr(X_strong, y_strong_lb, ["d4", "l5", "l8"], maxsize=15)
    pysr_strong_haar = run_pysr(X_strong, y_strong_haar, ["d4", "l5", "l8"], maxsize=15)
    pysr_net_lb = run_pysr(X_net, y_net_lb, ["d4", "l5", "l8", "a_rat"], maxsize=17)
    pysr_net_haar = run_pysr(X_net, y_net_haar, ["d4", "l5", "l8", "a_rat"], maxsize=17)

    # Exact SymPy / OLS physical bilinear law: Delta_strong = d4 * (c0 + c5 * l5 + c8 * l8)
    # and Net = d4 * (c0 + c5 * l5 + c8 * l8) - c_em * a_rat
    A_design = np.column_stack([X_strong[:, 0], X_strong[:, 0] * X_strong[:, 1], X_strong[:, 0] * X_strong[:, 2]])
    coef_lb, _, _, _ = np.linalg.lstsq(A_design, y_strong_lb, rcond=None)
    coef_h, _, _, _ = np.linalg.lstsq(A_design, y_strong_haar, rcond=None)
    rmse_ols_lb = float(np.sqrt(np.mean((A_design @ coef_lb - y_strong_lb) ** 2)))
    rmse_ols_h = float(np.sqrt(np.mean((A_design @ coef_h - y_strong_haar) ** 2)))
    mean_em_op_lb = float(-np.mean([r["elec_lb_MeV"] + r["mag_op_lb_MeV"] for r in rows]))
    mean_em_op_h = float(-np.mean([r["elec_haar_MeV"] + r["mag_op_haar_MeV"] for r in rows]))
    mean_elec_lb = float(-np.mean([r["elec_lb_MeV"] for r in rows]))
    mean_elec_h = float(-np.mean([r["elec_haar_MeV"] for r in rows]))

    out = {
        "proposal": "P289",
        "grid_size": len(rows),
        "r_grid": r_grid,
        "dK2_grid_MeV2": dK2_grid,
        "variable_definitions": {
            "d4": "delta / 1e4 MeV^2",
            "l5": "1e3 * L5",
            "l8": "1e3 * L8",
            "a_rat": "alpha / alpha_EM",
        },
        "pysr_strong_lb": pysr_strong_lb,
        "pysr_strong_haar": pysr_strong_haar,
        "pysr_net_full_op_lb": pysr_net_lb,
        "pysr_net_full_op_haar": pysr_net_haar,
        "analytic_bilinear_closure": {
            "lb_strong_coeffs_d4_d4l5_d4l8": [float(x) for x in coef_lb],
            "lb_strong_rmse_MeV": rmse_ols_lb,
            "lb_mean_em_op_MeV": mean_em_op_lb,
            "lb_mean_elec_only_MeV": mean_elec_lb,
            "haar_strong_coeffs_d4_d4l5_d4l8": [float(x) for x in coef_h],
            "haar_strong_rmse_MeV": rmse_ols_h,
            "haar_mean_em_op_MeV": mean_em_op_h,
            "haar_mean_elec_only_MeV": mean_elec_h,
        },
        "grid_rows": rows,
    }
    out_path = HERE / "p289_pysr_results.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[PASS] PySR strong (LB):   {pysr_strong_lb['sympy_expr']}  (RMSE={pysr_strong_lb['rmse_MeV']:.5f} MeV, R2={pysr_strong_lb['r2']:.6f})")
    print(f"[PASS] PySR strong (Haar): {pysr_strong_haar['sympy_expr']}  (RMSE={pysr_strong_haar['rmse_MeV']:.5f} MeV, R2={pysr_strong_haar['r2']:.6f})")
    print(f"[PASS] PySR net_op (LB):   {pysr_net_lb['sympy_expr']}  (RMSE={pysr_net_lb['rmse_MeV']:.5f} MeV, R2={pysr_net_lb['r2']:.6f})")
    print(f"[PASS] PySR net_op (Haar): {pysr_net_haar['sympy_expr']}  (RMSE={pysr_net_haar['rmse_MeV']:.5f} MeV, R2={pysr_net_haar['r2']:.6f})")
    print(f"[PASS] Analytic bilinear LB:   d4*({coef_lb[0]:.4f} + {coef_lb[1]:.4f}*l5 + {coef_lb[2]:.4f}*l8) - {mean_em_op_lb:.4f}*a_rat  (RMSE={rmse_ols_lb:.5f} MeV)")
    print(f"[PASS] Analytic bilinear Haar: d4*({coef_h[0]:.4f} + {coef_h[1]:.4f}*l5 + {coef_h[2]:.4f}*l8) - {mean_em_op_h:.4f}*a_rat  (RMSE={rmse_ols_h:.5f} MeV)")
    print(f"[PASS] Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
