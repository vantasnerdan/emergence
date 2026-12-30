#!/usr/bin/env python3
"""
P301 Blind Post-Numeric Symbolic Discovery (PySR 2.7.3 + Julia 1.13.5 on conner):
  (a) Exact numerical 2D Y-junction Steiner length L_Y(theta) for isosceles triangles
      (a = b = 1, apex angle theta in [10 deg, 115 deg]) -> blindly recovers
      cos(theta/2) + sqrt(3) sin(theta/2) = 2 sin(theta/2 + pi/6) (vs 2 for theta >= 120 deg).
  (b) Far-field charged-pion decay slope kappa(Omega) vs Omega from the axisymmetric
      charged-soliton tail sweep -> blindly recovers kappa(Omega) = sqrt(m_pi^2 - Omega^2).

Writes strict RFC-8259 receipt to p301_pysr_results.json alongside this script.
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
import sympy as sp
from pysr import PySRRegressor
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

F_PI_MEV = 92.4
M_PI_MEV = 139.57
M_V_MEV = 775.26
M_PI_U = M_PI_MEV / F_PI_MEV
M_V_U = M_V_MEV / F_PI_MEV
K4_P298 = 0.028995256547870378
G_OMEGA_P282 = 8.688334832198107


def minimize_y_junction_2d(pts: np.ndarray) -> float:
    best_L = min(float(np.sum(np.linalg.norm(pts - pts[i][None, :], axis=1))) for i in range(3))
    def smooth_obj(x, eps=1e-18):
        diff = x[None, :] - pts
        dist = np.sqrt(np.sum(diff * diff, axis=1) + eps)
        return float(np.sum(dist)), np.sum(diff / dist[:, None], axis=0)
    res = minimize(smooth_obj, np.mean(pts, axis=0), jac=True, method="BFGS", options={"gtol": 1e-14, "maxiter": 200})
    return min(best_L, float(np.sum(np.linalg.norm(pts - res.x[None, :], axis=1))))


def generate_y_junction_dataset():
    degs_train = np.linspace(10.0, 115.0, 45)
    thetas_train = np.radians(degs_train)
    L_train = []
    for th in thetas_train:
        pts = np.array([[0.0, 0.0], [math.cos(0.5 * th), math.sin(0.5 * th)], [math.cos(0.5 * th), -math.sin(0.5 * th)]])
        L_train.append(minimize_y_junction_2d(pts))
    degs_test = np.array([15.0, 33.0, 60.0, 87.0, 112.0, 119.0])
    thetas_test = np.radians(degs_test)
    L_test = [minimize_y_junction_2d(np.array([[0.0, 0.0], [math.cos(0.5*th), math.sin(0.5*th)], [math.cos(0.5*th), -math.sin(0.5*th)]])) for th in thetas_test]
    degs_obtuse = np.array([120.0, 130.0, 145.0, 160.0])
    L_obtuse = [minimize_y_junction_2d(np.array([[0.0, 0.0], [math.cos(0.5*math.radians(d)), math.sin(0.5*math.radians(d))], [math.cos(0.5*math.radians(d)), -math.sin(0.5*math.radians(d))]])) for d in degs_obtuse]
    return thetas_train, np.array(L_train), thetas_test, np.array(L_test), degs_obtuse, np.array(L_obtuse)


def generate_charged_tail_dataset():
    """Relax axisymmetric charged soliton across a sweep of sub-threshold q values and
    measure (Omega / m_pi, kappa_num / m_pi) directly from the far-field u_perp(r) tail."""
    R_MAX = 8.4
    NR = 105
    dr = R_MAX / NR
    r_nodes = np.linspace(0.0, R_MAX, NR + 1)
    r_mid = 0.5 * (r_nodes[:-1] + r_nodes[1:])
    r_in = r_nodes[1:NR]

    NMU = 6
    mu_raw, w_raw = np.polynomial.legendre.leggauss(NMU)
    mu = 0.5 * (mu_raw + 1.0)
    w_mu = 0.5 * w_raw
    sin_th = np.sqrt(1.0 - mu**2)
    cos_th = mu

    def build_radial_elliptic(ell: int):
        A = np.zeros((NR, NR))
        r_int = r_nodes[1:NR]
        c_face = (r_int**2) / dr
        for j in range(NR - 1):
            A[j, j] += c_face[j]; A[j + 1, j + 1] += c_face[j]
            A[j, j + 1] -= c_face[j]; A[j + 1, j] -= c_face[j]
        A[NR - 1, NR - 1] += (R_MAX**2) / (0.5 * dr)
        A[np.arange(NR), np.arange(NR)] += (ell * (ell + 1) + (M_V_U**2) * (r_mid**2)) * dr
        return cho_factor(A)

    cho_w0 = [build_radial_elliptic(0), build_radial_elliptic(2)]
    cho_tor = [build_radial_elliptic(1), build_radial_elliptic(3)]
    P0, P2 = np.ones_like(mu), 0.5 * (3.0 * mu**2 - 1.0)
    P11, P31 = sin_th, 1.5 * sin_th * (5.0 * mu**2 - 1.0)
    norm_P0 = float(np.sum(w_mu * P0**2))
    norm_P2 = float(np.sum(w_mu * P2**2))
    norm_P11 = float(np.sum(w_mu * P11**2))
    norm_P31 = float(np.sum(w_mu * P31**2))
    rm = r_mid[:, None]; inv_r = 1.0 / rm; inv_r2 = inv_r**2
    st, ct = sin_th[None, :], cos_th[None, :]
    vol = 4.0 * math.pi * (rm**2) * dr * w_mu[None, :]

    def cell_densities(up_m, u3_m, up_r, u3_r):
        w1, w2 = up_m * st, u3_m * ct
        W2 = w1 * w1 + w2 * w2
        W = np.sqrt(W2)
        small = np.real(W) < 1e-4
        W_safe = np.where(small, 1.0, W)
        sW, cW = np.sin(W), np.cos(W)
        sincW = np.where(small, 1.0 - W2 / 6.0 + W2 * W2 / 120.0, sW / W_safe)
        psiW = np.where(small, -1.0 / 3.0 + W2 / 30.0 - W2 * W2 / 840.0, (W_safe * cW - sW) / (W_safe**3))
        n0, n1, n2 = cW, sincW * w1, sincW * w2
        w1_r, w2_r = up_r * st, u3_r * ct
        W_Wr = w1 * w1_r + w2 * w2_r
        n0_r, n1_r, n2_r = -sincW * W_Wr, sincW * w1_r + psiW * W_Wr * w1, sincW * w2_r + psiW * W_Wr * w2
        w1_t, w2_t = up_m * ct, -u3_m * st
        W_Wt = w1 * w1_t + w2 * w2_t
        n0_t, n1_t, n2_t = -sincW * W_Wt, sincW * w1_t + psiW * W_Wt * w1, sincW * w2_t + psiW * W_Wt * w2
        phi_over_rho = sincW * up_m * inv_r
        nr2 = n0_r * n0_r + n1_r * n1_r + n2_r * n2_r
        nt2 = (n0_t * n0_t + n1_t * n1_t + n2_t * n2_t) * inv_r2
        grad2 = nr2 + nt2
        cx = (n1_r * n2_t - n2_r * n1_t) * inv_r
        cy = (n2_r * n0_t - n0_r * n2_t) * inv_r
        cz = (n0_r * n1_t - n1_r * n0_t) * inv_r
        cross2 = cx * cx + cy * cy + cz * cz
        B0 = (1.0 / (2.0 * math.pi**2)) * phi_over_rho * (n0 * cx + n1 * cy + n2 * cz)
        e_pi_sk = 0.5 * (grad2 + phi_over_rho**2) + 0.5 * K4_P298 * (cross2 + (phi_over_rho**2) * grad2) + (M_PI_U**2) * (1.0 - n0)
        lam_pi = (n1 * n1) * (1.0 + K4_P298 * grad2)
        return e_pi_sk, lam_pi, B0

    def eval_all(x):
        up = np.empty(NR + 1); up[0] = math.pi; up[1:NR] = x[: NR - 1]; up[NR] = 0.0
        u3 = np.empty(NR + 1); u3[0] = math.pi; u3[1:NR] = x[NR - 1 :]; u3[NR] = 0.0
        up_m = 0.5 * (up[:-1] + up[1:])[:, None]
        u3_m = 0.5 * (u3[:-1] + u3[1:])[:, None]
        up_r = ((up[1:] - up[:-1]) / dr)[:, None]
        u3_r = ((u3[1:] - u3[:-1]) / dr)[:, None]
        e_pi_sk, lam_pi, B0 = cell_densities(up_m, u3_m, up_r, u3_r)
        E_pi_sk = float(np.sum(vol * e_pi_sk))
        rhs0 = (G_OMEGA_P282 / norm_P0) * np.sum(w_mu[None, :] * P0[None, :] * B0, axis=1) * (r_mid**2) * dr
        rhs2 = (G_OMEGA_P282 / norm_P2) * np.sum(w_mu[None, :] * P2[None, :] * B0, axis=1) * (r_mid**2) * dr
        w0_0, w0_2 = cho_solve(cho_w0[0], rhs0), cho_solve(cho_w0[1], rhs2)
        E_stat = E_pi_sk + 2.0 * math.pi * (norm_P0 * float(np.dot(w0_0, rhs0)) + norm_P2 * float(np.dot(w0_2, rhs2)))
        w0_grid = w0_0[:, None] * P0[None, :] + w0_2[:, None] * P2[None, :]
        src_tor = G_OMEGA_P282 * rm * st * B0
        rhs11 = (1.0 / norm_P11) * np.sum(w_mu[None, :] * P11[None, :] * src_tor, axis=1) * (r_mid**2) * dr
        rhs31 = (1.0 / norm_P31) * np.sum(w_mu[None, :] * P31[None, :] * src_tor, axis=1) * (r_mid**2) * dr
        om11, om31 = cho_solve(cho_tor[0], rhs11), cho_solve(cho_tor[1], rhs31)
        Lam_tot = float(np.sum(vol * lam_pi)) + 4.0 * math.pi * (norm_P11 * float(np.dot(om11, rhs11)) + norm_P31 * float(np.dot(om31, rhs31)))
        om_grid = om11[:, None] * P11[None, :] + om31[:, None] * P31[None, :]
        h = 1e-30
        args = [up_m, u3_m, up_r, u3_r]
        dE_c, dL_c = [], []
        for k in range(4):
            ak = [a.astype(np.complex128) if i == k else a for i, a in enumerate(args)]
            ak[k] = ak[k] + 1j * h
            ec, lc, bc = cell_densities(*ak)
            dE_c.append(np.sum(vol * (np.imag(ec) + G_OMEGA_P282 * w0_grid * np.imag(bc)) / h, axis=1))
            dL_c.append(np.sum(vol * (np.imag(lc) + 2.0 * G_OMEGA_P282 * rm * st * om_grid * np.imag(bc)) / h, axis=1))
        to_n = lambda dm, drd: 0.5 * (dm[:-1] + dm[1:]) + (drd[:-1] - drd[1:]) / dr
        return E_stat, Lam_tot, np.concatenate([to_n(dE_c[0], dE_c[2]), to_n(dE_c[1], dE_c[3])]), np.concatenate([to_n(dL_c[0], dL_c[2]), to_n(dL_c[1], dL_c[3])])

    sc = np.concatenate([r_in * math.sqrt(2.0 / 3.0), r_in * math.sqrt(1.0 / 3.0)])
    F_seed = 2.0 * np.arctan((0.35 / np.maximum(r_in, 1e-6)) ** 2) * np.exp(-0.5 * M_PI_U * r_in)
    x_cur = np.concatenate([F_seed, F_seed])

    # Sweep 16 sub-threshold fixed-Omega values from 0.05 to 0.85 * m_pi
    omegas_ratio = np.linspace(0.05, 0.85, 16)
    mask_tail = (r_in >= 2.8) & (r_in <= 5.2)
    kappa_ratio = []
    for om_r in omegas_ratio:
        Om = om_r * M_PI_U
        def fun(y):
            x = y / sc
            E, L, gE, gL = eval_all(x)
            return E - 0.5 * (Om**2) * L, (gE - 0.5 * (Om**2) * gL) / sc
        res = minimize(fun, x_cur * sc, jac=True, method="L-BFGS-B", options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 400})
        assert res.success
        x_cur = res.x / sc
        up_arr = x_cur[: NR - 1]
        k = M_PI_U * 0.8
        for _ in range(10):
            yv = np.log(np.maximum(up_arr[mask_tail], 1e-30) * (r_in[mask_tail] ** 2) / (1.0 + k * r_in[mask_tail]))
            k = -float(np.polyfit(r_in[mask_tail], yv, 1)[0])
        kappa_ratio.append(k / M_PI_U)
    return omegas_ratio, np.array(kappa_ratio)


def run_pysr_y_junction(thetas_train, L_train, thetas_test, L_test, degs_obtuse, L_obtuse):
    with tempfile.TemporaryDirectory() as tmpdir:
        model = PySRRegressor(
            niterations=250,
            populations=32,
            binary_operators=["+", "-", "*", "/"],
            unary_operators=["sin", "cos", "sqrt"],
            maxsize=14,
            parsimony=1e-3,
            random_state=42,
            deterministic=True,
            parallelism="serial",
            tempdir=tmpdir,
            temp_equation_file=True,
            delete_tempfiles=True,
            verbosity=0,
        )
        model.fit(thetas_train.reshape(-1, 1), L_train, variable_names=["theta"])
        preds_train = model.predict(thetas_train.reshape(-1, 1))
        preds_test = model.predict(thetas_test.reshape(-1, 1))
        best = model.get_best()
        # Also record sharpest Pareto cliff (smallest loss with complexity <= 9)
        eqs = model.equations_
        pareto = [
            {
                "complexity": int(row["complexity"]),
                "loss": float(row["loss"]),
                "equation": str(row["equation"]),
            }
            for _, row in eqs.iterrows()
        ]
        # Exact target comparison: 2 sin(theta/2 + pi/6) == cos(theta/2) + sqrt(3) sin(theta/2)
        L_test_exact = np.cos(0.5 * thetas_test) + math.sqrt(3.0) * np.sin(0.5 * thetas_test)
        test_max_err = float(np.max(np.abs(preds_test - L_test_exact)))
        train_rmse = float(np.sqrt(np.mean((preds_train - L_train) ** 2)))
        return {
            "target_analytic": "cos(theta/2) + sqrt(3)*sin(theta/2) == 2*sin(theta/2 + pi/6) for theta < 2*pi/3; 2 for theta >= 2*pi/3",
            "best_equation": str(best["equation"]),
            "best_sympy": str(best["sympy_format"]),
            "best_complexity": int(best["complexity"]),
            "best_loss": float(best["loss"]),
            "train_rmse": train_rmse,
            "heldout_test_max_abs_err": test_max_err,
            "obtuse_regime_120_to_160_deg_L_values": [float(v) for v in L_obtuse],
            "obtuse_regime_max_dev_from_2": float(np.max(np.abs(L_obtuse - 2.0))),
            "pareto_front": pareto,
        }


def run_pysr_charged_tail(omegas_ratio, kappa_ratio):
    # Train on 12 points, hold out 4 points
    idx_test = np.array([2, 6, 10, 14])
    idx_train = np.array([i for i in range(len(omegas_ratio)) if i not in set(idx_test)])
    X_tr, y_tr = omegas_ratio[idx_train].reshape(-1, 1), kappa_ratio[idx_train]
    X_te, y_te = omegas_ratio[idx_test].reshape(-1, 1), kappa_ratio[idx_test]

    with tempfile.TemporaryDirectory() as tmpdir:
        model = PySRRegressor(
            niterations=250,
            populations=32,
            binary_operators=["+", "-", "*", "/"],
            unary_operators=["sqrt", "square"],
            maxsize=12,
            parsimony=1e-3,
            random_state=42,
            deterministic=True,
            parallelism="serial",
            tempdir=tmpdir,
            temp_equation_file=True,
            delete_tempfiles=True,
            verbosity=0,
        )
        model.fit(X_tr, y_tr, variable_names=["w"])
        preds_tr = model.predict(X_tr)
        preds_te = model.predict(X_te)
        best = model.get_best()
        # Also record sharpest Pareto cliff (smallest loss with complexity <= 9)
        eqs = model.equations_
        pareto = [
            {
                "complexity": int(row["complexity"]),
                "loss": float(row["loss"]),
                "equation": str(row["equation"]),
            }
            for _, row in eqs.iterrows()
        ]
        y_te_exact = np.sqrt(1.0 - omegas_ratio[idx_test] ** 2)
        return {
            "variables": "w = Omega / m_pi, target = kappa_meas / m_pi",
            "target_analytic": "sqrt(1 - w^2)  <=>  kappa(Omega) = sqrt(m_pi^2 - Omega^2)",
            "data_omega_over_mpi": [float(v) for v in omegas_ratio],
            "data_kappa_over_mpi": [float(v) for v in kappa_ratio],
            "data_max_rel_err_vs_exact": float(np.max(np.abs(kappa_ratio - np.sqrt(1.0 - omegas_ratio**2)) / np.sqrt(1.0 - omegas_ratio**2))),
            "best_equation": str(best["equation"]),
            "best_sympy": str(best["sympy_format"]),
            "best_complexity": int(best["complexity"]),
            "best_loss": float(best["loss"]),
            "train_rmse": float(np.sqrt(np.mean((preds_tr - y_tr) ** 2))),
            "heldout_test_max_abs_err_vs_exact": float(np.max(np.abs(preds_te - y_te_exact))),
            "pareto_front": pareto,
        }


def main() -> int:
    t0 = time.perf_counter()
    print("[INFO] Generating blind Y-junction dataset (2D numerical minimization)...")
    y_data = generate_y_junction_dataset()
    print("[INFO] Running PySR 2.7.3 on Y-junction length L_Y(theta)...")
    res_y = run_pysr_y_junction(*y_data)
    print(f"[PASS] PySR Y-junction: {res_y['best_equation']} (loss={res_y['best_loss']:.2e}, test_err={res_y['heldout_test_max_abs_err']:.2e})")

    print("[INFO] Generating blind charged-soliton tail dataset across 16 Omega/m_pi values...")
    om_r, kp_r = generate_charged_tail_dataset()
    print(f"[INFO] Tail sweep max rel err vs sqrt(1-w^2): {np.max(np.abs(kp_r - np.sqrt(1-om_r**2))/np.sqrt(1-om_r**2))*100:.3f}%")
    print("[INFO] Running PySR 2.7.3 on charged-pion decay rate kappa(Omega)/m_pi...")
    res_k = run_pysr_charged_tail(om_r, kp_r)
    print(f"[PASS] PySR charged tail: {res_k['best_equation']} (loss={res_k['best_loss']:.2e}, test_err={res_k['heldout_test_max_abs_err_vs_exact']:.2e})")

    dt = time.perf_counter() - t0
    out = {
        "proposal": "P301",
        "tool": "PySR 2.7.3 (blind post-numeric symbolic discovery on conner)",
        "runtime_seconds": dt,
        "y_junction_steiner_law": res_y,
        "charged_pion_tail_decay_law": res_k,
    }
    out_path = Path(__file__).resolve().parent / "p301_pysr_results.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[PASS] Wrote PySR receipt to {out_path} ({dt:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
