#!/usr/bin/env python3
"""
P287 Fast Deterministic CPU Verification Oracle — Emergent Klein-Gordon Dispersion
and Nonlinear Self-Coupling Discriminator from One Nonlinear Phi^4 Wall Field
(advancing Fleet node row-30-klein-gordon; Marvin entries 1544, 1545, 1557).

Checks:
  1. Exact SymPy symbolic proofs:
     - Static kink f_0(u) = tanh(u) ODEs f_0' = 1 - f_0^2 and f_0'' + 2 f_0 (1 - f_0^2) = 0;
     - Exact Darboux factorization D_2^dag D_2 = L = -d_u^2 + 4 - 6 sech^2(u) and
       D_2 D_2^dag = D_1^dag D_1 + 3;
     - Exact bound eigenmodes L h_0 = 0 (h_0 = sech^2 u) and L h_1 = 3 h_1 (h_1 = sech u tanh u);
     - Exact z = tanh u integrals: <h_1, h_1> = 2/3, c_2 = 9 pi / 16, c_3 = 12 / 35,
       and orthogonal continuum leakage 16/7 - 27 pi^2 / 128 > 0 (8.92% of quadratic forcing norm);
     - Exact second-harmonic inhomogeneous ODE g'' + 3 g = -(9 pi / 16) cos^2(sqrt(3) tau)
       for g(tau) = (pi/32)[cos(2 sqrt(3) tau) + 2 cos(sqrt(3) tau) - 3] with g(0)=g'(0)=0.
  2. Static discrete odd wall f_* Hessian convergence across du in {0.10, 0.05, 0.025}
     and domain check Y in {12w, 16w}, separating bound states (lam0 = 0, lam1 -> 3 at O(du^2))
     from the continuum box floor (lam2 = 4 + O(1/Y^2)).
  3. Fast 1+1D (k=0 normal-direction symmetry reduction of the 4+1D parent PDE,
     explicitly labeled!) nonlinear wall evolution f_tt = f_uu + 2 f (1 - f^2)
     with NO L and NO installed mass m:
     - Continuous VarPro measurement of omega_1(0) = sqrt(3) and uniform bulk vacuum
       omega_bulk(0) = 2, verifying zero-parameter ratio omega_1^2 / omega_bulk^2 = 3/4;
     - Exact +-eps nonlinear self-coupling discriminator [a(+eps)+a(-eps)]/(2 eps^2)
       matching (pi/32)[cos(2 sqrt(3) tau) + 2 cos(sqrt(3) tau) - 3];
     - Exposing linear Klein-Gordon mutation control giving identically 0 (< 1e-13);
     - Exact initial-kick polynomial a''(0) = -3 eps - (9 pi/16) eps^2 - (12/35) eps^3.
  4. When run in-repo alongside archived 4+1D nonlinear PDE (p287_nonlinear_wall_results.json)
     and PySR/PySINDy (p287_pysr_results.json) artifacts, validates their full assertions too.

Single-thread BLAS, deterministic, < 15s runtime, strict RFC-8259 JSON output.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import sympy as sp
from scipy.linalg import eigh_tridiagonal, solve_banded
from scipy.optimize import minimize_scalar


def verify_sympy_identities() -> dict:
    """Exact SymPy verification of Darboux factorization, eigenmodes, z=tanh(u) integrals, and 2nd-harmonic ODE."""
    u, z, tau = sp.symbols("u z tau", real=True)
    f0 = sp.tanh(u)
    h0 = sp.sech(u) ** 2
    h1 = sp.sech(u) * sp.tanh(u)
    psi1 = sp.sech(u)

    # 1. Static kink ODEs
    assert sp.simplify(sp.diff(f0, u) - (1 - f0**2)) == 0
    assert sp.simplify(sp.diff(f0, u, 2) + 2 * f0 * (1 - f0**2)) == 0

    # 2. Darboux factorization & intertwining on generic smooth function psi(u)
    psi = sp.Function("psi")(u)
    D2 = lambda fn: sp.diff(fn, u) + 2 * sp.tanh(u) * fn
    D2dag = lambda fn: -sp.diff(fn, u) + 2 * sp.tanh(u) * fn
    D1 = lambda fn: sp.diff(fn, u) + sp.tanh(u) * fn
    D1dag = lambda fn: -sp.diff(fn, u) + sp.tanh(u) * fn
    L = lambda fn: -sp.diff(fn, u, 2) + (4 - 6 * sp.sech(u) ** 2) * fn

    assert sp.simplify((D2dag(D2(psi)) - L(psi)).rewrite(sp.cosh)) == 0
    assert sp.simplify((D2(D2dag(psi)) - (D1dag(D1(psi)) + 3 * psi)).rewrite(sp.cosh)) == 0

    # 3. Exact bound eigenmodes & raising construction
    assert sp.simplify(L(h0).rewrite(sp.cosh)) == 0
    assert sp.simplify((L(h1) - 3 * h1).rewrite(sp.cosh)) == 0
    assert sp.simplify(D1(psi1).rewrite(sp.cosh)) == 0
    assert sp.simplify((D2dag(psi1) / 3 - h1).rewrite(sp.cosh)) == 0

    # 4. Exact z = tanh(u) integrals (du = dz / (1 - z^2), sech(u) = sqrt(1 - z^2))
    norm_h0 = sp.integrate((1 - z**2), (z, -1, 1))
    norm_h1 = sp.integrate(z**2, (z, -1, 1))
    overlap_h0_h1 = sp.integrate(z * sp.sqrt(1 - z**2), (z, -1, 1))
    num_c2 = 6 * sp.integrate(z**4 * sp.sqrt(1 - z**2), (z, -1, 1))
    num_c3 = 2 * sp.integrate(z**4 * (1 - z**2), (z, -1, 1))
    c2 = sp.simplify(num_c2 / norm_h1)
    c3 = sp.simplify(num_c3 / norm_h1)

    assert norm_h0 == sp.Rational(4, 3)
    assert norm_h1 == sp.Rational(2, 3)
    assert overlap_h0_h1 == 0
    assert c2 == 9 * sp.pi / 16
    assert c3 == sp.Rational(12, 35)

    # Parseval / Bessel continuum leakage of quadratic forcing -6 f_0 h_1^2
    quad_total_norm_sq = 36 * sp.integrate(z**6 * (1 - z**2), (z, -1, 1))
    quad_h1_proj_sq = sp.simplify(num_c2**2 / norm_h1)
    bound_fraction = sp.simplify(quad_h1_proj_sq / quad_total_norm_sq)
    assert quad_total_norm_sq == sp.Rational(16, 7)
    assert quad_h1_proj_sq == 27 * sp.pi**2 / 128
    assert float(quad_total_norm_sq - quad_h1_proj_sq) > 0.0

    # 5. Exact second-harmonic inhomogeneous ODE for nonlinear discriminator
    s3 = sp.sqrt(3)
    g = (sp.pi / 32) * (sp.cos(2 * s3 * tau) + 2 * sp.cos(s3 * tau) - 3)
    assert sp.simplify(g.subs(tau, 0)) == 0
    assert sp.simplify(sp.diff(g, tau).subs(tau, 0)) == 0
    ode_res = sp.simplify(sp.trigsimp(sp.diff(g, tau, 2) + 3 * g + (9 * sp.pi / 16) * sp.cos(s3 * tau) ** 2))
    assert ode_res == 0

    return {
        "kink_ode_exact": True,
        "darboux_factorization_exact": True,
        "eigenmodes_L_h0_0_L_h1_3_exact": True,
        "norm_h0": str(norm_h0),
        "norm_h1": str(norm_h1),
        "c2_exact": str(c2),
        "c2_float": float(c2),
        "c3_exact": str(c3),
        "c3_float": float(c3),
        "quadratic_forcing_total_norm_sq": str(quad_total_norm_sq),
        "quadratic_forcing_h1_proj_sq": str(quad_h1_proj_sq),
        "quadratic_forcing_bound_fraction": float(bound_fraction),
        "quadratic_forcing_continuum_leakage_fraction": float(1 - bound_fraction),
        "second_harmonic_ode_exact": True,
    }


def relax_discrete_odd_wall(Y: float, du: float) -> tuple[np.ndarray, np.ndarray, float]:
    N = int(round(2.0 * Y / du)) + 1
    u = np.linspace(-Y, Y, N)
    du_e = float(u[1] - u[0])
    f = np.tanh(u).copy()
    for _ in range(40):
        fi = f[1:-1]
        res = (f[2:] - 2.0 * fi + f[:-2]) / (du_e**2) + 2.0 * fi * (1.0 - fi**2)
        if float(np.max(np.abs(res))) < 1e-14:
            break
        ab = np.zeros((3, N - 2))
        ab[0, 1:] = 1.0 / (du_e**2)
        ab[1, :] = -2.0 / (du_e**2) + (2.0 - 6.0 * fi**2)
        ab[2, :-1] = 1.0 / (du_e**2)
        f[1:-1] += solve_banded((1, 1), ab, -res)
        f = 0.5 * (f - f[::-1])
    fi = f[1:-1]
    res_final = float(np.max(np.abs((f[2:] - 2.0 * fi + f[:-2]) / (du_e**2) + 2.0 * fi * (1.0 - fi**2))))
    assert res_final < 1e-12
    return u, f, res_final


def verify_static_hessian_convergence() -> dict:
    """Verify O(du^2) convergence of discrete Hessian bound states and separation from continuum box floor."""
    rows = []
    for Y in (12.0, 16.0):
        for du in (0.10, 0.05, 0.025):
            u, f, res = relax_discrete_odd_wall(Y, du)
            du_e = float(u[1] - u[0])
            fi = f[1:-1]
            diag = 2.0 / (du_e**2) - (2.0 - 6.0 * fi**2)
            off = -np.ones(len(fi) - 1) / (du_e**2)
            ev = eigh_tridiagonal(diag, off, eigvals_only=True, select="i", select_range=(0, 3))
            rows.append({
                "Y_over_w": Y, "du": du_e, "Ny": len(u), "wall_res": res,
                "lam0": float(ev[0]), "lam1": float(ev[1]), "lam1_err": float(ev[1] - 3.0),
                "lam2_continuum_floor": float(ev[2]),
            })

    # Verify O(du^2) convergence ratios at Y = 12
    r12 = [r for r in rows if r["Y_over_w"] == 12.0]
    r16 = [r for r in rows if r["Y_over_w"] == 16.0]
    ratio_1 = abs(r12[0]["lam1_err"] / r12[1]["lam1_err"])
    ratio_2 = abs(r12[1]["lam1_err"] / r12[2]["lam1_err"])
    assert 3.95 < ratio_1 < 4.05 and 3.95 < ratio_2 < 4.05
    assert all(abs(r["lam0"]) < 1e-11 for r in rows)
    # Bound state invariant under Y=12 -> Y=16 while continuum floor drops cleanly toward 4
    bound_y_diff = abs(r12[1]["lam1"] - r16[1]["lam1"])
    floor_drop = r12[1]["lam2_continuum_floor"] - r16[1]["lam2_continuum_floor"]
    assert bound_y_diff < 1e-7
    assert floor_drop > 0.008 and r16[1]["lam2_continuum_floor"] > 4.0

    return {
        "scan": rows,
        "convergence_ratio_010_to_005": ratio_1,
        "convergence_ratio_005_to_0025": ratio_2,
        "bound_state_Y12_vs_Y16_diff": bound_y_diff,
        "continuum_floor_drop_Y12_to_Y16": floor_drop,
    }


def measure_freq_varpro(t: np.ndarray, y: np.ndarray) -> float:
    y0 = y - np.mean(y)
    dt_s = float(t[1] - t[0])
    win = np.hanning(len(t))
    nfft = 1 << 14
    spec = np.abs(np.fft.rfft(y0 * win, n=nfft))
    freqs = 2.0 * math.pi * np.fft.rfftfreq(nfft, d=dt_s)
    spec[0] = 0.0
    w_fft = float(freqs[int(np.argmax(spec))])
    ones = np.ones_like(t)

    def loss(om: float) -> float:
        X = np.column_stack((np.cos(om * t), np.sin(om * t), ones))
        c, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        r = y - X @ c
        return float(np.dot(r, r))

    grid = np.linspace(max(1e-3, w_fft - 0.15), w_fft + 0.15, 61)
    vals = [loss(float(g)) for g in grid]
    i = int(np.argmin(vals))
    res = minimize_scalar(loss, bounds=(float(grid[max(0, i - 1)]), float(grid[min(len(grid) - 1, i + 1)])),
                          method="bounded", options={"xatol": 1e-12})
    return float(res.x)


def verify_1p1d_nonlinear_evolution_and_discriminator() -> dict:
    """
    Fast 1+1D (k=0 normal-direction reduction of the 4+1D parent field) nonlinear evolution:
      f_tautau = f_uu + 2 f (1 - f^2)   [NO L, NO installed mass m]
    Verifies emergent omega_1(0) = sqrt(3), bulk ratio 3/4, exact +-eps nonlinear
    discriminator vs linear KG control (= 0), and exact initial-kick polynomial a''(0).
    """
    Y, du = 12.0, 0.05
    u, f_star, _ = relax_discrete_odd_wall(Y, du)
    du_e = float(u[1] - u[0])
    h1 = np.tanh(u) / np.cosh(u)
    wy = np.ones_like(u)
    wy[0] = 0.5
    wy[-1] = 0.5
    denom = float(np.sum(wy * (h1**2)))
    inv_du2 = 1.0 / (du_e**2)

    dt = 0.01
    T_max = 25.0
    n_steps = int(round(T_max / dt))
    sample_every = 5
    t_out = np.arange(n_steps // sample_every + 1, dtype=np.float64) * (sample_every * dt)

    def evolve_nl(eps: float) -> np.ndarray:
        f = f_star + eps * h1
        f[0], f[-1] = f_star[0], f_star[-1]
        v = np.zeros_like(f)
        acc = np.zeros_like(f)
        out = np.zeros(len(t_out), dtype=np.float64)

        def rhs(arr: np.ndarray, dst: np.ndarray) -> None:
            fi = arr[1:-1]
            dst[1:-1] = (arr[2:] - 2.0 * fi + arr[:-2]) * inv_du2 + 2.0 * fi * (1.0 - fi**2)

        rhs(f, acc)
        idx = 0
        for step in range(n_steps + 1):
            if step % sample_every == 0:
                out[idx] = float(np.sum(wy * h1 * (f - f_star)) / denom)
                idx += 1
            if step == n_steps:
                break
            v[1:-1] += 0.5 * dt * acc[1:-1]
            f[1:-1] += dt * v[1:-1]
            rhs(f, acc)
            v[1:-1] += 0.5 * dt * acc[1:-1]
        return out

    def evolve_lin_kg(eps: float) -> np.ndarray:
        eta = eps * h1
        eta[0], eta[-1] = 0.0, 0.0
        v = np.zeros_like(eta)
        acc = np.zeros_like(eta)
        curv = 2.0 - 6.0 * (f_star[1:-1] ** 2)
        out = np.zeros(len(t_out), dtype=np.float64)

        def rhs(arr: np.ndarray, dst: np.ndarray) -> None:
            ei = arr[1:-1]
            dst[1:-1] = (arr[2:] - 2.0 * ei + arr[:-2]) * inv_du2 + curv * ei

        rhs(eta, acc)
        idx = 0
        for step in range(n_steps + 1):
            if step % sample_every == 0:
                out[idx] = float(np.sum(wy * h1 * eta) / denom)
                idx += 1
            if step == n_steps:
                break
            v[1:-1] += 0.5 * dt * acc[1:-1]
            eta[1:-1] += dt * v[1:-1]
            rhs(eta, acc)
            v[1:-1] += 0.5 * dt * acc[1:-1]
        return out

    def evolve_bulk(eps: float) -> np.ndarray:
        # Uniform bulk vacuum phase f(0) = 1 + eps, exact same nonlinear potential 2 f (1 - f^2)
        f = 1.0 + eps
        v = 0.0
        acc = 2.0 * f * (1.0 - f * f)
        out = np.zeros(len(t_out), dtype=np.float64)
        idx = 0
        for step in range(n_steps + 1):
            if step % sample_every == 0:
                out[idx] = f - 1.0
                idx += 1
            if step == n_steps:
                break
            v += 0.5 * dt * acc
            f += dt * v
            acc = 2.0 * f * (1.0 - f * f)
            v += 0.5 * dt * acc
        return out

    ap_005 = evolve_nl(+0.005)
    am_005 = evolve_nl(-0.005)
    ap_010 = evolve_nl(+0.01)
    am_010 = evolve_nl(-0.01)
    lp_010 = evolve_lin_kg(+0.01)
    lm_010 = evolve_lin_kg(-0.01)
    bp_005 = evolve_bulk(+0.005)
    bm_005 = evolve_bulk(-0.005)

    om1 = measure_freq_varpro(t_out, 0.5 * (ap_005 - am_005))
    om_bulk = measure_freq_varpro(t_out, 0.5 * (bp_005 - bm_005))
    ratio_34 = (om1**2) / (om_bulk**2)
    assert abs(om1 - math.sqrt(3.0)) / math.sqrt(3.0) < 3e-4
    assert abs(om_bulk - 2.0) / 2.0 < 3e-4
    assert abs(ratio_34 - 0.75) / 0.75 < 5e-4

    # Nonlinear discriminator on tau in [0, 15]
    m15 = t_out <= 15.0 + 1e-12
    tm = t_out[m15]
    s3 = math.sqrt(3.0)
    g_exact = (math.pi / 32.0) * (np.cos(2.0 * s3 * tm) + 2.0 * np.cos(s3 * tm) - 3.0)
    g_005 = (ap_005[m15] + am_005[m15]) / (2.0 * (0.005**2))
    g_010 = (ap_010[m15] + am_010[m15]) / (2.0 * (0.01**2))
    g_lin = (lp_010[m15] + lm_010[m15]) / (2.0 * (0.01**2))

    rms_exact = float(np.sqrt(np.mean(g_exact**2)))
    rel_rms_005 = float(np.sqrt(np.mean((g_005 - g_exact) ** 2)) / rms_exact)
    rel_rms_010 = float(np.sqrt(np.mean((g_010 - g_exact) ** 2)) / rms_exact)
    max_lin = float(np.max(np.abs(g_lin)))
    assert rel_rms_005 < 5e-3
    assert rel_rms_010 < 5e-3
    assert max_lin < 1e-13

    # Exact initial-kick acceleration sweep at du = 0.025
    u_f, f_f, _ = relax_discrete_odd_wall(12.0, 0.025)
    du_f = float(u_f[1] - u_f[0])
    h1_f = np.tanh(u_f) / np.cosh(u_f)
    wy_f = np.ones_like(u_f)
    wy_f[0] = 0.5
    wy_f[-1] = 0.5
    denom_f = float(np.sum(wy_f * (h1_f**2)))
    eps_vals = np.array([-0.04, -0.02, -0.01, -0.005, 0.005, 0.01, 0.02, 0.04])
    acc0 = []
    for e in eps_vals:
        f0 = f_f + e * h1_f
        f0[0], f0[-1] = f_f[0], f_f[-1]
        rhs0 = np.zeros_like(f0)
        fi = f0[1:-1]
        rhs0[1:-1] = (f0[2:] - 2.0 * fi + f0[:-2]) / (du_f**2) + 2.0 * fi * (1.0 - fi**2)
        acc0.append(float(np.sum(wy_f * h1_f * rhs0) / denom_f))
    coefs, _, _, _ = np.linalg.lstsq(np.column_stack((eps_vals, eps_vals**2, eps_vals**3)), np.array(acc0), rcond=None)
    c1_m, c2_m, c3_m = float(-coefs[0]), float(-coefs[1]), float(-coefs[2])
    c2_ex, c3_ex = 9.0 * math.pi / 16.0, 12.0 / 35.0
    assert abs(c1_m - 3.0) / 3.0 < 2e-4
    assert abs(c2_m - c2_ex) / c2_ex < 2e-4
    assert abs(c3_m - c3_ex) / c3_ex < 2e-4

    return {
        "symmetry_reduction": "1+1D k=0 normal-direction reduction of 4+1D parent nonlinear wall PDE",
        "omega_1_0": om1,
        "omega_1_0_rel_err_vs_sqrt3": abs(om1 - s3) / s3,
        "omega_bulk_0": om_bulk,
        "omega_bulk_0_rel_err_vs_2": abs(om_bulk - 2.0) / 2.0,
        "ratio_omega1_sq_over_bulk_sq": ratio_34,
        "ratio_rel_err_vs_3_over_4": abs(ratio_34 - 0.75) / 0.75,
        "discriminator_rel_rms_e005": rel_rms_005,
        "discriminator_rel_rms_e010": rel_rms_010,
        "linear_kg_control_max_abs": max_lin,
        "initial_kick_fit": {
            "c1": c1_m, "c2": c2_m, "c3": c3_m,
            "rel_err_c1": abs(c1_m - 3.0) / 3.0,
            "rel_err_c2": abs(c2_m - c2_ex) / c2_ex,
            "rel_err_c3": abs(c3_m - c3_ex) / c3_ex,
        },
    }


def verify_archived_4p1d_and_pysr() -> dict:
    """Validate archived 4+1D nonlinear PDE and PySR/PySINDy artifacts when running in-repo."""
    here = Path(__file__).resolve().parent
    wall_path = here / "p287_nonlinear_wall_results.json"
    pysr_path = here / "p287_pysr_results.json"
    if not (wall_path.is_file() and pysr_path.is_file()):
        return {"mode": "standalone_tmpdir_replay", "checked_archived_files": False}

    wall = json.loads(wall_path.read_text(encoding="utf-8"))
    pysr_res = json.loads(pysr_path.read_text(encoding="utf-8"))

    max_w1_err = max(r["mass_sq_gap_rel_err_e005"] for r in wall["dispersion_w1"])
    max_mw_err = max(r["mass_sq_gap_rel_err"] for r in wall["dispersion_multi_w"])
    assert max_w1_err < 1e-3
    assert max_mw_err < 1e-3
    assert wall["bulk_vacuum_control"]["w1_ratio_rel_err_vs_3_over_4"] < 1e-3
    assert wall["nonlinear_discriminator"]["linear_kg_control"]["max_abs_signal"] < 1e-12
    assert wall["nonlinear_discriminator"]["eps_0.005"]["rms_rel_err"] < 5e-3

    # Verify strict blind holdout generalization from PySR
    assert pysr_res["pysr_1d_w1"]["heldout_oblique_312_rel_err"] < 1e-3
    assert pysr_res["pysr_2d_kw"]["heldout_width_05_max_rel_err"] < 1e-3
    assert pysr_res["pysr_2d_kw"]["heldout_oblique_312_w1_rel_err"] < 1e-3
    assert pysr_res["pysindy_nonlinear_ode"]["sign_even_transient_ode"]["c2_rel_err_vs_9pi_16"] < 1e-2

    return {
        "mode": "in_repo_full_audit",
        "checked_archived_files": True,
        "full_4p1d_max_gap_rel_err_w1": max_w1_err,
        "full_4p1d_max_gap_rel_err_multi_w": max_mw_err,
        "pysr_1d_equation": pysr_res["pysr_1d_w1"]["best_equation"],
        "pysr_1d_heldout_312_rel_err": pysr_res["pysr_1d_w1"]["heldout_oblique_312_rel_err"],
        "pysr_2d_equation": pysr_res["pysr_2d_kw"]["best_equation"],
        "pysr_2d_heldout_w05_max_rel_err": pysr_res["pysr_2d_kw"]["heldout_width_05_max_rel_err"],
        "pysindy_transient_c2_rel_err": pysr_res["pysindy_nonlinear_ode"]["sign_even_transient_ode"]["c2_rel_err_vs_9pi_16"],
    }


def main() -> int:
    t0 = time.perf_counter()
    sym = verify_sympy_identities()
    hess = verify_static_hessian_convergence()
    evo = verify_1p1d_nonlinear_evolution_and_discriminator()
    arch = verify_archived_4p1d_and_pysr()
    dt = time.perf_counter() - t0

    print(
        f"[PASS] P287 (Emergent Klein-Gordon & Nonlinear Discriminator, {dt:.2f}s): "
        f"SymPy Darboux + c2={sym['c2_exact']} + c3={sym['c3_exact']} exact; "
        f"Hessian O(du^2) ratios=({hess['convergence_ratio_010_to_005']:.3f}, {hess['convergence_ratio_005_to_0025']:.3f}); "
        f"1+1D NL omega1(0)={evo['omega_1_0']:.6f} (sqrt3 err={evo['omega_1_0_rel_err_vs_sqrt3']:.2e}), "
        f"omega1^2/bulk^2={evo['ratio_omega1_sq_over_bulk_sq']:.6f} (3/4 err={evo['ratio_rel_err_vs_3_over_4']:.2e}), "
        f"disc relRMS={evo['discriminator_rel_rms_e005']:.3e} (linKG ctrl={evo['linear_kg_control_max_abs']:.2e}), "
        f"archive={arch['mode']}"
    )

    out = {
        "proposal": "P287",
        "title": "Emergent Klein-Gordon Dispersion & Nonlinear Self-Coupling Discriminator from One Nonlinear Phi^4 Wall Field",
        "runtime_seconds": dt,
        "sympy_exact": sym,
        "static_hessian_convergence": hess,
        "nonlinear_1p1d_evolution_and_discriminator": evo,
        "archived_4p1d_and_pysr_audit": arch,
    }
    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[PASS] Wrote strict RFC-8259 results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
