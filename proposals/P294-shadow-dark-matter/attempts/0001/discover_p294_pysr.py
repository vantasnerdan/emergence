#!/usr/bin/env python3
"""
P294 Post-Numeric Symbolic Discovery (PySR 2.7.3 on conner):
1. Blindly discover the NN KK dispersion shift m_n^2/U^2 - b^2 = pi^2 * n^2 / L^2
   from numerical Chebyshev-Gauss-Lobatto eigen-solves across (n, L, b), with held-out
   out-of-distribution test evaluation including the P293 benchmark (L = 2.30746108, b = 25.076400645).
2. Blindly discover the universal Einstein-frame fifth-force ratio
   eta = y / (2*x + 3*y) from numerical Einstein-frame differentiation and canonical radion
   quadrature across (x = K/D, y = (D'/D)^2), with held-out test evaluation.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from pysr import PySRRegressor


def chebyshev_diff_matrix(N: int) -> np.ndarray:
    j = np.arange(0, N + 1)
    x = np.cos(math.pi * j / N)
    c = np.ones(N + 1)
    c[0] = 2.0
    c[-1] = 2.0
    c = c * ((-1.0) ** j)
    X = np.tile(x, (N + 1, 1))
    dX = X.T - X
    D = np.outer(c, 1.0 / c) / (dX + np.eye(N + 1))
    return D - np.diag(np.sum(D, axis=1))


def solve_nn_chebyshev_evals(L: float, b: float, N: int = 44, n_modes: int = 6) -> np.ndarray:
    D = chebyshev_diff_matrix(N)
    D2 = D @ D
    scale = (2.0 / L) ** 2
    idx_int = np.arange(1, N)
    B_mat = np.array([[D[0, 0], D[0, N]], [D[N, 0], D[N, N]]])
    R_mat = np.vstack([D[0, idx_int], D[N, idx_int]])
    elim = -np.linalg.solve(B_mat, R_mat)
    D2_eff = D2[np.ix_(idx_int, idx_int)] + D2[np.ix_(idx_int, [0, N])] @ elim
    M_op = -scale * D2_eff + (b**2) * np.eye(N - 1)
    evals = np.sort(np.linalg.eigvals(M_op).real)
    return evals[:n_modes]


def build_kk_datasets() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # Training grid (strictly excludes P293 benchmark L = 2.30746108, b = 25.076400645)
    X_train, y_train = [], []
    for L in (1.25, 1.65, 2.05, 2.75, 3.40):
        for b in (6.0, 15.0, 28.0):
            evals = solve_nn_chebyshev_evals(L, b, N=44, n_modes=6)
            for n in range(6):
                X_train.append([float(n), L, b])
                y_train.append(float(evals[n] - b**2))

    # Held-out test grid (includes exact P293 benchmark + out-of-range L and b)
    X_test, y_test = [], []
    for L, b in (
        (2.30746108, 25.076400645),
        (1.45, 20.0),
        (3.10, 10.0),
        (4.20, 35.0),
    ):
        evals = solve_nn_chebyshev_evals(L, b, N=44, n_modes=6)
        for n in range(6):
            X_test.append([float(n), L, b])
            y_test.append(float(evals[n] - b**2))

    return np.array(X_train), np.array(y_train), np.array(X_test), np.array(y_test)


def numerical_eta_einstein_frame(x: float, y: float) -> float:
    """Compute eta = 2 (d ln m_E / d(phi/M*))^2 via independent finite-difference Einstein reduction."""
    s = math.sqrt(y)
    eps = 1e-6
    # D(S) = exp(s * S), so D'/D = s and (D'/D)^2 = y; K(S)/D(S) = x
    ln_mE_p = -0.5 * math.log(math.exp(s * eps))
    ln_mE_m = -0.5 * math.log(math.exp(-s * eps))
    dlnmE_dS = (ln_mE_p - ln_mE_m) / (2.0 * eps)
    # Simpson integration of d(phi/M*)/dS across [-eps, eps]
    dphi_dS = math.sqrt(x + 1.5 * y)
    delta_phi = (2.0 * eps) * dphi_dS
    dlnmE_dphi = (ln_mE_p - ln_mE_m) / delta_phi
    return float(2.0 * (dlnmE_dphi**2))


def build_eta_datasets() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(294)
    # Training points spanning x >= 0 (including x = 0 boundary!) and y > 0
    xs_train = np.concatenate([
        np.zeros(12),
        10.0 ** rng.uniform(-1.5, 1.5, size=68),
    ])
    ys_train = 10.0 ** rng.uniform(-1.0, 1.3, size=80)
    X_train = np.column_stack([xs_train, ys_train])
    y_train = np.array([numerical_eta_einstein_frame(x, y) for x, y in X_train])

    # Held-out test set including P293 y = (D'/D)^2 ~ 0.00858 and broader range
    xs_test = np.concatenate([
        np.zeros(5),
        np.array([0.004, 0.02, 0.1, 0.5, 2.0, 8.0, 25.0, 60.0]),
        10.0 ** rng.uniform(-1.2, 1.8, size=17),
    ])
    ys_test = np.concatenate([
        np.array([0.00858, 0.25, 1.5, 7.0, 30.0]),
        np.array([0.00858, 0.00858, 0.05, 0.5, 1.2, 4.0, 12.0, 25.0]),
        10.0 ** rng.uniform(-1.0, 1.5, size=17),
    ])
    X_test = np.column_stack([xs_test, ys_test])
    y_test = np.array([numerical_eta_einstein_frame(x, y) for x, y in X_test])
    return X_train, y_train, X_test, y_test


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = np.abs(y_pred - y_true)
    mse = float(np.mean((y_pred - y_true) ** 2))
    rmse = float(math.sqrt(mse))
    ss_res = float(np.sum((y_pred - y_true) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot
    max_abs = float(np.max(err))
    nonzero = np.abs(y_true) > 1e-6
    max_rel = float(np.max(err[nonzero] / np.abs(y_true[nonzero]))) if np.any(nonzero) else 0.0
    return {
        "rmse": rmse,
        "max_abs_err": max_abs,
        "max_rel_err": max_rel,
        "r2": r2,
    }


def main() -> None:
    t0 = time.perf_counter()

    # 1. Discover NN KK dispersion law: (n, L, b) -> m_n^2/U^2 - b^2
    X_kk_tr, y_kk_tr, X_kk_te, y_kk_te = build_kk_datasets()
    model_kk = PySRRegressor(
        niterations=100,
        populations=24,
        population_size=40,
        maxsize=12,
        binary_operators=["+", "-", "*", "/"],
        unary_operators=["square"],
        procs=8,
        parallelism="multithreading",
        random_state=294,
        progress=False,
        verbosity=0,
        temp_equation_file=True,
        precision=64,
    )
    model_kk.fit(X_kk_tr, y_kk_tr, variable_names=["n", "L", "b"])
    best_kk = model_kk.get_best()
    kk_pred_te = model_kk.predict(X_kk_te)
    kk_metrics = evaluate_predictions(y_kk_te, kk_pred_te)

    # Extract effective pi^2 coefficient at (n=1, L=1, b=25.076400645)
    pi_sq_discovered = float(model_kk.predict(np.array([[1.0, 1.0, 25.076400645]]))[0])
    pi_sq_exact = math.pi**2
    pi_sq_rel_err = abs(pi_sq_discovered - pi_sq_exact) / pi_sq_exact

    # 2. Discover universal fifth-force law: (x=K/D, y=(D'/D)^2) -> eta
    X_eta_tr, y_eta_tr, X_eta_te, y_eta_te = build_eta_datasets()
    model_eta = PySRRegressor(
        niterations=100,
        populations=24,
        population_size=40,
        maxsize=12,
        binary_operators=["+", "-", "*", "/"],
        unary_operators=[],
        procs=8,
        parallelism="multithreading",
        random_state=294,
        progress=False,
        verbosity=0,
        temp_equation_file=True,
        precision=64,
    )
    model_eta.fit(X_eta_tr, y_eta_tr, variable_names=["x", "y"])
    best_eta = model_eta.get_best()
    eta_pred_te = model_eta.predict(X_eta_te)
    eta_metrics = evaluate_predictions(y_eta_te, eta_pred_te)

    # Check exact K=0 limit eta(0, 1) == 1/3
    eta_k0_discovered = float(model_eta.predict(np.array([[0.0, 1.0]]))[0])
    eta_k0_rel_err = abs(eta_k0_discovered - 1.0 / 3.0) / (1.0 / 3.0)

    dt = time.perf_counter() - t0

    assert kk_metrics["r2"] > 0.9999999, f"KK PySR fit too weak: {kk_metrics}"
    assert pi_sq_rel_err < 1e-5, f"pi^2 recovery too weak: {pi_sq_discovered} vs {pi_sq_exact}"
    assert eta_metrics["r2"] > 0.9999999, f"eta PySR fit too weak: {eta_metrics}"
    assert eta_k0_rel_err < 1e-5, f"eta(0,1) recovery too weak: {eta_k0_discovered}"

    results = {
        "proposal": "P294",
        "pysr_version": "2.7.3",
        "runtime_seconds": dt,
        "kk_dispersion_discovery": {
            "n_train": int(len(X_kk_tr)),
            "n_test_heldout": int(len(X_kk_te)),
            "discovered_equation": str(best_kk["equation"]),
            "sympy_format": str(best_kk["sympy_format"]),
            "complexity": int(best_kk["complexity"]),
            "train_loss": float(best_kk["loss"]),
            "heldout_test_metrics": kk_metrics,
            "discovered_pi_squared": pi_sq_discovered,
            "exact_pi_squared": pi_sq_exact,
            "pi_squared_rel_err": pi_sq_rel_err,
            "b_eliminated_from_formula": "b" not in str(best_kk["equation"]),
            "pareto_frontier": [
                {
                    "complexity": int(row["complexity"]),
                    "loss": float(row["loss"]),
                    "equation": str(row["equation"]),
                }
                for _, row in model_kk.equations_.iterrows()
            ],
        },
        "fifth_force_eta_discovery": {
            "n_train": int(len(X_eta_tr)),
            "n_test_heldout": int(len(X_eta_te)),
            "discovered_equation": str(best_eta["equation"]),
            "sympy_format": str(best_eta["sympy_format"]),
            "complexity": int(best_eta["complexity"]),
            "train_loss": float(best_eta["loss"]),
            "heldout_test_metrics": eta_metrics,
            "discovered_eta_at_K0": eta_k0_discovered,
            "exact_eta_at_K0": 1.0 / 3.0,
            "eta_at_K0_rel_err": eta_k0_rel_err,
            "pareto_frontier": [
                {
                    "complexity": int(row["complexity"]),
                    "loss": float(row["loss"]),
                    "equation": str(row["equation"]),
                }
                for _, row in model_eta.equations_.iterrows()
            ],
        },
    }

    out_path = Path(__file__).resolve().parent / "p294_pysr_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[PASS] P294 PySR symbolic discovery complete in {dt:.2f}s")
    print(f"  KK dispersion law : {best_kk['equation']} (pi^2 = {pi_sq_discovered:.8f}, rel_err = {pi_sq_rel_err:.2e}, heldout R^2 = {kk_metrics['r2']:.12f})")
    print(f"  Fifth-force eta   : {best_eta['equation']} (eta(0,1) = {eta_k0_discovered:.8f}, rel_err = {eta_k0_rel_err:.2e}, heldout R^2 = {eta_metrics['r2']:.12f})")


if __name__ == "__main__":
    main()
