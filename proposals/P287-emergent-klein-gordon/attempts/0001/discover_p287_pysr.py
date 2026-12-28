#!/usr/bin/env python3
"""
P287 Post-Numeric Symbolic Discovery (PySR 2.7.3 + PySINDy 2.1.0).

Consumes ONLY the raw dynamical measurements saved by run_p287_nonlinear_wall.py
in p287_nonlinear_wall_results.json (from full 4+1D nonlinear phi^4 wall PDE
evolution with NO installed mass m and NO linearized operator L):

  1. PySR 2.7.3 Blind 1D Dispersion Discovery (w = 1.0):
     - Training set ONLY: 6 modes (0,0,0), (1,0,0), (2,0,0), (1,2,0), (2,2,2), (4,0,0).
     - Input feature k_eff = dynamically measured Goldstone omega_0(n).
     - STRICTLY HELD OUT: oblique mode (3,1,2) — evaluated blindly post-search!
     - Discovers omega_1 = sqrt(k_eff^2 + 3) (and omega_1^2 = k_eff^2 + 3).

  2. PySR 2.7.3 Blind 2D Dispersion + Width-Scaling Discovery (k_eff, w) -> omega_1:
     - Training set ONLY: 6 modes at w = 1.0 + 3 modes at w = 1.5 (9 points).
     - STRICTLY HELD OUT (NEVER SEEN BY PySR):
         (a) oblique mode (3,1,2) at w = 1.0, AND
         (b) ALL 4 modes at second width w = 0.5 (m_1 = 2 sqrt(3), pure OOD extrapolation!).
     - Discovers omega_1 = sqrt(k_eff^2 + 3 / w^2) and verifies blind holdout error < 1e-3!

  3. PySINDy 2.1.0 Nonlinear Self-Coupling ODE Discovery (Marvin entry_1545 & entry_1557):
     - (3A) Exact sign-even +-eps transient ODE:
            g''(tau) = -3 g(tau) - c_2 cos^2(sqrt(3) tau)
            recovers c_2 = 9 pi / 16 = 1.76715 (vs linear KG control = 0!).
     - (3B) Exact initial-kick polynomial a''(0) = -3 a - c_2 a^2 - c_3 a^3 across eps-sweep:
            recovers c_1 = 3, c_2 = 9 pi / 16, c_3 = 12 / 35 = 0.34286!
     - (3C) Multi-amplitude finite-time 4+1D PDE trajectories a(tau):
            recovers c_1 ~ 3 and c_2 ~ 9 pi / 16 while honestly quantifying the
            O(eps^3) shift of c_3^eff away from bare 12/35 due to orthogonal odd
            continuum modes driven at O(eps^2) feeding back at O(eps^3) (entry_1557).

Outputs: proposals/P287-emergent-klein-gordon/attempts/0001/p287_pysr_results.json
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
import pysindy as ps
from pysr import PySRRegressor


def select_best_pareto(model: PySRRegressor, max_loss: float = 1e-4) -> tuple[int, str, float]:
    """
    Pick the simplest Pareto-frontier equation achieving loss <= max_loss
    (or PySR's default best if none meets max_loss). This avoids overfitting
    tiny O(1e-4) lattice discretization noise with bloated high-complexity trees.
    """
    eqs = model.equations_
    good = eqs[eqs["loss"] <= max_loss]
    if len(good) > 0:
        row = good.sort_values("complexity").iloc[0]
        idx = int(row.name)
    else:
        best = model.get_best()
        idx = int(best.name)
        row = best
    return idx, str(row["equation"]), float(row["loss"])


def run_pysr_1d_dispersion(wall: dict) -> dict:
    """Blind PySR discovery of omega_1(k_eff) at w=1.0 with oblique mode (3,1,2) strictly held out."""
    rows_w1 = wall["dispersion_w1"]
    train = [r for r in rows_w1 if r["split"] == "train"]
    held = [r for r in rows_w1 if r["split"] == "heldout_oblique"]
    assert len(train) == 6 and len(held) == 1

    # Dynamically measured Goldstone k_eff = omega_0(n) — NO analytic khat formula!
    X_train = np.array([[r["omega_0_e005"]] for r in train], dtype=np.float64)
    y_train = np.array([r["omega_1_e005"] for r in train], dtype=np.float64)
    y_sq_train = y_train**2

    X_held = np.array([[r["omega_0_e005"]] for r in held], dtype=np.float64)
    y_held = np.array([r["omega_1_e005"] for r in held], dtype=np.float64)

    with tempfile.TemporaryDirectory() as tmp:
        # 1a. Discover omega_1 = sqrt(k_eff^2 + 3)
        model_om = PySRRegressor(
            niterations=60,
            populations=20,
            population_size=33,
            maxsize=12,
            binary_operators=["+", "-", "*", "/"],
            unary_operators=["sqrt", "square"],
            nested_constraints={"sqrt": {"sqrt": 0}, "square": {"square": 0}},
            precision=64,
            deterministic=True,
            parallelism="serial",
            random_state=42,
            verbosity=0,
            progress=False,
            output_directory=tmp,
            delete_tempfiles=True,
        )
        model_om.fit(X_train, y_train, variable_names=["k_eff"])
        idx_om, eq_om, loss_om = select_best_pareto(model_om, max_loss=1e-5)
        pred_train_om = np.asarray(model_om.predict(X_train, index=idx_om), dtype=np.float64)
        pred_held_om = float(np.asarray(model_om.predict(X_held, index=idx_om), dtype=np.float64)[0])
        held_rel_err = abs(pred_held_om - float(y_held[0])) / float(y_held[0])
        train_max_rel_err = float(np.max(np.abs(pred_train_om - y_train) / y_train))
        sympy_om = str(model_om.sympy(index=idx_om))

        # 1b. Companion squared dispersion omega_1^2 = k_eff^2 + 3
        model_sq = PySRRegressor(
            niterations=50,
            populations=16,
            population_size=33,
            maxsize=10,
            binary_operators=["+", "-", "*", "/"],
            unary_operators=["square"],
            nested_constraints={"square": {"square": 0}},
            precision=64,
            deterministic=True,
            parallelism="serial",
            random_state=42,
            verbosity=0,
            progress=False,
            output_directory=tmp,
            delete_tempfiles=True,
        )
        model_sq.fit(X_train, y_sq_train, variable_names=["k_eff"])
        idx_sq, eq_sq, loss_sq = select_best_pareto(model_sq, max_loss=1e-5)
        pred_held_sq = float(np.asarray(model_sq.predict(X_held, index=idx_sq), dtype=np.float64)[0])
        held_sq_rel_err = abs(pred_held_sq - float(y_held[0] ** 2)) / float(y_held[0] ** 2)
        sympy_sq = str(model_sq.sympy(index=idx_sq))

    pareto_rows = [
        {"complexity": int(r["complexity"]), "loss": float(r["loss"]), "equation": str(r["equation"])}
        for _, r in model_om.equations_.iterrows()
    ]
    assert held_rel_err < 1e-3, f"PySR 1D held-out (3,1,2) rel err too large: {held_rel_err}"

    return {
        "train_modes": [r["n_vec"] for r in train],
        "heldout_mode": held[0]["n_vec"],
        "best_equation": eq_om,
        "sympy_expression": sympy_om,
        "train_mse_loss": loss_om,
        "train_max_rel_err": train_max_rel_err,
        "heldout_oblique_312_k_eff": float(X_held[0, 0]),
        "heldout_oblique_312_true_omega1": float(y_held[0]),
        "heldout_oblique_312_pred_omega1": pred_held_om,
        "heldout_oblique_312_rel_err": held_rel_err,
        "squared_dispersion_equation": eq_sq,
        "squared_dispersion_sympy": sympy_sq,
        "squared_heldout_312_rel_err": held_sq_rel_err,
        "pareto_frontier": pareto_rows,
    }


def run_pysr_2d_dispersion_width(wall: dict) -> dict:
    """
    Blind 2D PySR discovery of omega_1(k_eff, w) using ONLY w=1.0 (6 train modes)
    and w=1.5 (3 train modes), leaving BOTH oblique (3,1,2) at w=1.0 AND the
    ENTIRE second width w=0.5 (m_1 = 2 sqrt(3)) STRICTLY HELD OUT!
    """
    train_pts = []
    for r in wall["dispersion_w1"]:
        if r["split"] == "train":
            train_pts.append((r["omega_0_e005"], 1.0, r["omega_1_e005"], r["n_vec"]))
    for r in wall["dispersion_multi_w"]:
        if r["split"] == "train_width":
            train_pts.append((r["omega_0"], r["w"], r["omega_1"], r["n_vec"]))

    held_312_w1 = [
        (r["omega_0_e005"], 1.0, r["omega_1_e005"], r["n_vec"])
        for r in wall["dispersion_w1"]
        if r["split"] == "heldout_oblique"
    ]
    held_w05 = [
        (r["omega_0"], r["w"], r["omega_1"], r["n_vec"])
        for r in wall["dispersion_multi_w"]
        if r["split"] == "heldout_width"
    ]
    assert len(train_pts) == 9 and len(held_312_w1) == 1 and len(held_w05) == 4

    X_train = np.array([[p[0], p[1]] for p in train_pts], dtype=np.float64)
    y_train = np.array([p[2] for p in train_pts], dtype=np.float64)
    X_held_312 = np.array([[p[0], p[1]] for p in held_312_w1], dtype=np.float64)
    y_held_312 = np.array([p[2] for p in held_312_w1], dtype=np.float64)
    X_held_w05 = np.array([[p[0], p[1]] for p in held_w05], dtype=np.float64)
    y_held_w05 = np.array([p[2] for p in held_w05], dtype=np.float64)

    with tempfile.TemporaryDirectory() as tmp:
        model = PySRRegressor(
            niterations=80,
            populations=24,
            population_size=33,
            maxsize=14,
            binary_operators=["+", "-", "*", "/"],
            unary_operators=["sqrt", "square"],
            nested_constraints={"sqrt": {"sqrt": 0}, "square": {"square": 0}},
            precision=64,
            deterministic=True,
            parallelism="serial",
            random_state=42,
            verbosity=0,
            progress=False,
            output_directory=tmp,
            delete_tempfiles=True,
        )
        model.fit(X_train, y_train, variable_names=["k_eff", "w"])
        idx, eq, loss = select_best_pareto(model, max_loss=1e-5)
        sympy_expr = str(model.sympy(index=idx))
        pred_train = np.asarray(model.predict(X_train, index=idx), dtype=np.float64)
        pred_312 = float(np.asarray(model.predict(X_held_312, index=idx), dtype=np.float64)[0])
        pred_w05 = np.asarray(model.predict(X_held_w05, index=idx), dtype=np.float64)

    err_312 = abs(pred_312 - float(y_held_312[0])) / float(y_held_312[0])
    errs_w05 = [abs(float(p) - float(y)) / float(y) for p, y in zip(pred_w05, y_held_w05)]
    max_err_w05 = max(errs_w05)
    assert err_312 < 1e-3, f"PySR 2D held-out (3,1,2) err too large: {err_312}"
    assert max_err_w05 < 1e-3, f"PySR 2D held-out w=0.5 max err too large: {max_err_w05}"

    pareto_rows = [
        {"complexity": int(r["complexity"]), "loss": float(r["loss"]), "equation": str(r["equation"])}
        for _, r in model.equations_.iterrows()
    ]
    return {
        "n_train": len(train_pts),
        "train_widths": [1.0, 1.5],
        "heldout_width": 0.5,
        "best_equation": eq,
        "sympy_expression": sympy_expr,
        "train_mse_loss": loss,
        "train_max_rel_err": float(np.max(np.abs(pred_train - y_train) / y_train)),
        "heldout_oblique_312_w1_true": float(y_held_312[0]),
        "heldout_oblique_312_w1_pred": pred_312,
        "heldout_oblique_312_w1_rel_err": err_312,
        "heldout_width_05_eval": [
            {
                "n_vec": held_w05[i][3],
                "k_eff": float(X_held_w05[i, 0]),
                "true_omega1": float(y_held_w05[i]),
                "pred_omega1": float(pred_w05[i]),
                "rel_err": float(errs_w05[i]),
            }
            for i in range(len(held_w05))
        ],
        "heldout_width_05_max_rel_err": float(max_err_w05),
        "pareto_frontier": pareto_rows,
    }


def run_pysindy_nonlinear_discovery(wall: dict) -> dict:
    """
    PySINDy 2.1.0 nonlinear self-coupling discovery on raw 4+1D nonlinear wall trajectories:
      (A) Exact sign-even +-eps transient ODE: g''(tau) = -3 g(tau) - c2 cos^2(sqrt(3) tau)
          (vs linear KG control giving identically 0!).
      (B) Exact initial-kick polynomial a''(0) = -3 a - c2 a^2 - c3 a^3 via sparse SINDy.
      (C) Full finite-time multi-amplitude PDE trajectories a(tau), transparently
          documenting exact c1 ~ 3, c2 ~ 9 pi / 16, and the honest O(eps^3) shift
          of c3^eff away from bare 12/35 caused by orthogonal odd continuum feedback
          (Marvin entry_1557).
    """
    c2_exact = 9.0 * math.pi / 16.0
    c3_exact = 12.0 / 35.0
    s3 = math.sqrt(3.0)

    # --- 3A: Exact sign-even transient ODE g'' = -c1 * g - c2 * cos^2(sqrt(3) tau) ---
    ser_005 = wall["nonlinear_discriminator"]["series_eps_0.005"]
    tau = np.array(ser_005["tau"], dtype=np.float64)
    g = np.array(ser_005["g_meas"], dtype=np.float64)
    dt = float(tau[1] - tau[0])
    # 4th-order central finite difference for g' and g'' on interior points
    fd = ps.FiniteDifference(order=4)
    gp = fd._differentiate(g, tau)
    gpp = fd._differentiate(gp, tau)
    # Trim 4 boundary points on each end where 4th-order stencil is one-sided
    sl = slice(4, -4)
    X_g = np.column_stack((g[sl], gp[sl]))
    Xdot_g = np.column_stack((gp[sl], gpp[sl]))
    U_drive = (np.cos(s3 * tau[sl]) ** 2)[:, None]

    model_g = ps.SINDy(
        optimizer=ps.STLSQ(threshold=0.05, alpha=1e-12),
        feature_library=ps.PolynomialLibrary(degree=1, include_bias=False),
    )
    model_g.fit(X_g, t=dt, x_dot=Xdot_g, u=U_drive, feature_names=["g", "gp", "cos2"])
    coefs_g = model_g.coefficients()
    # Row 1 is g'' = coef[1,0]*g + coef[1,1]*gp + coef[1,2]*cos^2(sqrt(3) tau)
    c1_g = float(-coefs_g[1, 0])
    c2_g = float(-coefs_g[1, 2])
    c1_g_err = abs(c1_g - 3.0) / 3.0
    c2_g_err = abs(c2_g - c2_exact) / c2_exact
    eq_g = model_g.equations(precision=5)[1]

    # Linear KG control for 3A
    tr = wall["pysindy_trajectories"]
    t_lin = np.array(tr["w1_h1_0_0_0_e0.01_linear_ctrl_pos"]["t"], dtype=np.float64)
    ap_lin = np.array(tr["w1_h1_0_0_0_e0.01_linear_ctrl_pos"]["a"], dtype=np.float64)
    am_lin = np.array(tr["w1_h1_0_0_0_e0.01_linear_ctrl_neg"]["a"], dtype=np.float64)
    m_lin = t_lin <= 15.0 + 1e-12
    g_lin = (ap_lin[m_lin] + am_lin[m_lin]) / (2.0 * (0.01**2))
    gp_lin = fd._differentiate(g_lin, t_lin[m_lin])
    gpp_lin = fd._differentiate(gp_lin, t_lin[m_lin])
    model_glin = ps.SINDy(
        optimizer=ps.STLSQ(threshold=0.05, alpha=1e-12),
        feature_library=ps.PolynomialLibrary(degree=1, include_bias=False),
    )
    model_glin.fit(
        np.column_stack((g_lin[sl], gp_lin[sl])),
        t=dt,
        x_dot=np.column_stack((gp_lin[sl], gpp_lin[sl])),
        u=(np.cos(s3 * t_lin[m_lin][sl]) ** 2)[:, None],
        feature_names=["g", "gp", "cos2"],
    )
    c2_lin_ctrl = float(-model_glin.coefficients()[1, 2])
    assert abs(c2_lin_ctrl) < 1e-10

    # --- 3B: Exact initial-kick polynomial a''(0) = -c1 a - c2 a^2 - c3 a^3 via PySINDy ---
    ks = wall["initial_kick_sweep"]
    a0_vec = np.array(ks["eps_list"], dtype=np.float64)[:, None]
    add0_vec = np.array(ks["a_dd_0_measured"], dtype=np.float64)[:, None]
    model_kick = ps.SINDy(
        optimizer=ps.STLSQ(threshold=0.05, alpha=1e-12),
        feature_library=ps.PolynomialLibrary(degree=3, include_bias=False),
    )
    model_kick.fit(a0_vec, t=1.0, x_dot=add0_vec, feature_names=["a"])
    ck = model_kick.coefficients()[0]  # [a, a^2, a^3]
    c1_k, c2_k, c3_k = float(-ck[0]), float(-ck[1]), float(-ck[2])
    eq_kick = model_kick.equations(precision=5)[0]

    # --- 3C: Full finite-time multi-amplitude 4+1D PDE trajectories a(tau) ---
    def fit_multi_amp_window(tau_max: float) -> dict:
        X_list, Xdot_list = [], []
        for tag in (
            "w1_h1_0_0_0_e0.01_pos", "w1_h1_0_0_0_e0.01_neg",
            "w1_h1_0_0_0_e0.02_pos", "w1_h1_0_0_0_e0.02_neg",
            "w1_h1_0_0_0_e0.04_pos", "w1_h1_0_0_0_e0.04_neg",
        ):
            t_arr = np.array(tr[tag]["t"], dtype=np.float64)
            a_arr = np.array(tr[tag]["a"], dtype=np.float64)
            mm = t_arr <= tau_max + 1e-12
            tm = t_arr[mm]
            am = a_arr[mm]
            ap_d = fd._differentiate(am, tm)
            app_d = fd._differentiate(ap_d, tm)
            X_list.append(am[4:-4, None])
            Xdot_list.append(app_d[4:-4, None])

        X_cat = np.vstack(X_list)
        Xdot_cat = np.vstack(Xdot_list)
        m_ode = ps.SINDy(
            optimizer=ps.STLSQ(threshold=0.05, alpha=1e-12),
            feature_library=ps.PolynomialLibrary(degree=3, include_bias=False),
        )
        m_ode.fit(X_cat, t=dt, x_dot=Xdot_cat, feature_names=["a"])
        cc = m_ode.coefficients()[0]
        return {
            "tau_max": tau_max,
            "equation": m_ode.equations(precision=5)[0],
            "c1": float(-cc[0]),
            "c2": float(-cc[1]),
            "c3_eff": float(-cc[2]),
            "c1_rel_err_vs_3": abs(-float(cc[0]) - 3.0) / 3.0,
            "c2_rel_err_vs_9pi_16": abs(-float(cc[1]) - c2_exact) / c2_exact,
            "c3_eff_minus_bare_12_35": float(-cc[2]) - c3_exact,
        }

    fit_early = fit_multi_amp_window(4.0)
    fit_full = fit_multi_amp_window(15.0)

    assert c1_g_err < 1e-3 and c2_g_err < 1e-2
    assert abs(c1_k - 3.0) / 3.0 < 2e-4
    assert abs(c2_k - c2_exact) / c2_exact < 2e-4
    assert abs(c3_k - c3_exact) / c3_exact < 2e-4
    assert fit_early["c1_rel_err_vs_3"] < 2e-3 and fit_early["c2_rel_err_vs_9pi_16"] < 1e-2

    return {
        "exact_reference": {
            "c1": 3.0,
            "c2_9pi_over_16": c2_exact,
            "c3_bare_12_over_35": c3_exact,
        },
        "sign_even_transient_ode": {
            "discovered_equation_g_ddot": eq_g,
            "c1_extracted": c1_g,
            "c2_extracted": c2_g,
            "c1_rel_err_vs_3": c1_g_err,
            "c2_rel_err_vs_9pi_16": c2_g_err,
            "linear_kg_control_c2": c2_lin_ctrl,
        },
        "initial_kick_polynomial": {
            "discovered_equation_a_ddot_0": eq_kick,
            "c1": c1_k, "c2": c2_k, "c3": c3_k,
            "c1_rel_err": abs(c1_k - 3.0) / 3.0,
            "c2_rel_err": abs(c2_k - c2_exact) / c2_exact,
            "c3_rel_err": abs(c3_k - c3_exact) / c3_exact,
        },
        "finite_time_trajectory_continuum_feedback_diagnostic": {
            "note": (
                "Per Marvin entry_1557, 12/35 is exact at the initial pure-shape kick, NOT a closed "
                "1-mode cubic ODE for arbitrary tau: orthogonal odd continuum modes (carrying 8.92% "
                "of the quadratic forcing norm) are driven at O(eps^2) and feed back into a''(tau) "
                "at O(eps^3), shifting c3_eff away from 12/35 while leaving c1=3 and c2=9pi/16 intact."
            ),
            "early_window_tau_0_to_4": fit_early,
            "full_window_tau_0_to_15": fit_full,
        },
    }


def main() -> int:
    t0 = time.perf_counter()
    here = Path(__file__).resolve().parent
    wall_path = here / "p287_nonlinear_wall_results.json"
    wall = json.loads(wall_path.read_text(encoding="utf-8"))

    print("[INFO] Running PySR 2.7.3 blind 1D dispersion discovery (w=1.0, (3,1,2) strictly held out)...")
    res_1d = run_pysr_1d_dispersion(wall)
    print(
        f"[PASS] PySR 1D: eq = '{res_1d['best_equation']}' (sympy: {res_1d['sympy_expression']}), "
        f"train max rel err = {res_1d['train_max_rel_err']:.3e}, "
        f"BLIND held-out (3,1,2) pred={res_1d['heldout_oblique_312_pred_omega1']:.6f} vs "
        f"true={res_1d['heldout_oblique_312_true_omega1']:.6f} (rel err={res_1d['heldout_oblique_312_rel_err']:.3e})"
    )
    print(f"       PySR 1D squared: eq = '{res_1d['squared_dispersion_equation']}' (held-out rel err={res_1d['squared_heldout_312_rel_err']:.3e})")

    print("[INFO] Running PySR 2.7.3 blind 2D dispersion+width discovery ((3,1,2) & w=0.5 strictly held out)...")
    res_2d = run_pysr_2d_dispersion_width(wall)
    print(
        f"[PASS] PySR 2D: eq = '{res_2d['best_equation']}' (sympy: {res_2d['sympy_expression']}), "
        f"train max rel err = {res_2d['train_max_rel_err']:.3e}, "
        f"BLIND held-out (3,1,2)@w=1 rel err = {res_2d['heldout_oblique_312_w1_rel_err']:.3e}, "
        f"BLIND held-out w=0.5 max rel err = {res_2d['heldout_width_05_max_rel_err']:.3e}"
    )

    print("[INFO] Running PySINDy 2.1.0 nonlinear self-coupling ODE discovery...")
    res_sindy = run_pysindy_nonlinear_discovery(wall)
    se = res_sindy["sign_even_transient_ode"]
    ik = res_sindy["initial_kick_polynomial"]
    ft = res_sindy["finite_time_trajectory_continuum_feedback_diagnostic"]
    print(
        f"[PASS] PySINDy sign-even transient: g'' = {se['discovered_equation_g_ddot']} "
        f"(c1={se['c1_extracted']:.5f}, c2={se['c2_extracted']:.5f} vs 9pi/16=1.76715, err={se['c2_rel_err_vs_9pi_16']:.3e}; "
        f"linKG ctrl c2={se['linear_kg_control_c2']:.2e})"
    )
    print(
        f"[PASS] PySINDy initial-kick poly: a''(0) = {ik['discovered_equation_a_ddot_0']} "
        f"(c1={ik['c1']:.5f}, c2={ik['c2']:.5f}, c3={ik['c3']:.5f} vs 12/35=0.34286)"
    )
    print(
        f"[PASS] PySINDy finite-time (tau<=4):  a'' = {ft['early_window_tau_0_to_4']['equation']} "
        f"(c2 err={ft['early_window_tau_0_to_4']['c2_rel_err_vs_9pi_16']:.3e}, c3_eff={ft['early_window_tau_0_to_4']['c3_eff']:.4f})"
    )
    print(
        f"[PASS] PySINDy finite-time (tau<=15): a'' = {ft['full_window_tau_0_to_15']['equation']} "
        f"(c2 err={ft['full_window_tau_0_to_15']['c2_rel_err_vs_9pi_16']:.3e}, c3_eff={ft['full_window_tau_0_to_15']['c3_eff']:.4f} [continuum feedback!])"
    )

    out = {
        "proposal": "P287",
        "title": "Blind Post-Numeric Symbolic Discovery (PySR 2.7.3 & PySINDy 2.1.0)",
        "runtime_seconds": time.perf_counter() - t0,
        "pysr_1d_w1": res_1d,
        "pysr_2d_kw": res_2d,
        "pysindy_nonlinear_ode": res_sindy,
    }
    out_path = here / "p287_pysr_results.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[PASS] Wrote symbolic discovery results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
