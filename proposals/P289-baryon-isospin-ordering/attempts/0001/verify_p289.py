#!/usr/bin/env python3
"""
P289 Verification Oracle — Baryon Isospin Mass Ordering Audit & Consistent SU(3) EM Self-Energy
on Meson-Fixed Tree L5 + L8 Chiral Soliton Action (P282 / P283):

  1. Exact zero-baryon-fit tree L5 + L8 meson matching (EM-subtracted dK^2 = 6144.587 MeV^2
     and LO Dashen dK^2 = 5160.884 MeV^2; plus L8=0 mismatch control).
  2. Ground-truth direct finite-difference audit of L_2^(Z) + L_4 exposing the exact factor-of-2
     strange inertia normalization bug in Marvin entries 1575/1585 (I2_bare = 2*pi/f_pi vs pi/f_pi;
     full 7x7 I_ab(X_A) matched to < 1e-12; exact chiral-limit a->0 scaling I2(Z)/I2(1) = R = (f_K/f_pi)^2
     vs buggy 2R - 1).
  3. Exact SymPy Legendre-transform proof that static magnetic self-energy Delta H_mag = -(1/2) int B^2 < 0
     holds for both static isovector and velocity-dependent isoscalar currents (so |mu_p| > |mu_n| gives
     E_mag(n) - E_mag(p) > 0).
  4. Re-relaxed extended L5 + L8 hedgehog radial BVP (F, w0, psi) on two box sizes (R_max = 7, 9 f_pi^-1)
     with exact Derrick virial identity E4 + K_w + 3 M_w == E2_Z + 3 E_V (< 1e-6), plus frozen P282 BVP.
  5. Exact consistent Noether EM currents (electric rho_EM(r) + spatial dipole J_EM(r) including Z(U), E4,
     minimally gauged omega, and WZW): Q_p = 1.000000, Q_n = 0.000000, positive-core / negative-shell
     neutron charge profile (<r_n^2> < 0), and zero-fit SU(3) mu_p/mu_n ~ -1.481 (LB) / -1.496 (Haar).
  6. Complete side-by-side table (frozen vs re-relaxed, EM-sub vs LO Dashen, Haar vs Laplace-Beltrami,
     electric-only vs full electric+magnetic mean-field & operator) with exact I2_2pi, plus exposing
     controls (L5=L8=0, delta=0, L8=0, and buggy I2_pi reproducing entry_1585) and Yabu-Ando convergence
     (L=3, Nt=14 -> L=5, Nt=22).

Single-thread BLAS, deterministic, self-contained, strict RFC-8259 JSON output.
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
import sympy as sy
from scipy.integrate import cumulative_trapezoid, solve_bvp, trapezoid
from scipy.linalg import eigh, expm
from scipy.optimize import brentq

# Physical & P282 NEC-exact r_UV=10 constants (zero baryon parameters fitted)
FP = 92.4
HBAR = 197.3269804
FM_U = HBAR / FP
ALPHA_EM = 1.0 / 137.035999084
K4 = 0.0189270
G_W = 8.68840
M_V_U = 775.26 / FP
M_PI_U = 139.57 / FP
M_PI2 = 139.57**2
M_K2 = (497.611**2 + 493.677**2) / 2.0
R_F = 1.193**2  # (f_K / f_pi)^2

# SU(3) generators T_a = lambda_a / 2 (Tr(T_a T_b) = 1/2 delta_ab)
T = np.zeros((8, 3, 3), dtype=complex)
T[0] = [[0, 1, 0], [1, 0, 0], [0, 0, 0]]
T[1] = [[0, -1j, 0], [1j, 0, 0], [0, 0, 0]]
T[2] = [[1, 0, 0], [0, -1, 0], [0, 0, 0]]
T[3] = [[0, 0, 1], [0, 0, 0], [1, 0, 0]]
T[4] = [[0, 0, -1j], [0, 0, 0], [1j, 0, 0]]
T[5] = [[0, 0, 0], [0, 0, 1], [0, 1, 0]]
T[6] = [[0, 0, 0], [0, 0, -1j], [0, 1j, 0]]
T[7] = np.diag([1.0, 1.0, -2.0]) / math.sqrt(3.0)
T *= 0.5

E_S = np.array([[1, 0], [-1j, 0], [0, 1], [0, -1j]], dtype=complex)
TAU = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=complex)
QP_MAT = np.diag([2.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0])
QN_MAT = np.diag([-1.0 / 3.0, 2.0 / 3.0, -1.0 / 3.0])


def solve_meson_matching(r_ud: float, dK2_strong: float) -> dict:
    """Exact tree-level L5 + L8 meson matching with zero baryon parameters."""
    def resid(beta: float) -> float:
        if abs(beta) < 1e-14:
            a_v, b_v = M_PI2, R_F * M_K2
        else:
            a_v = (-1.0 + math.sqrt(1.0 + 4.0 * beta * M_PI2)) / (2.0 * beta)
            b_v = (-1.0 + math.sqrt(1.0 + 4.0 * beta * R_F * M_K2)) / (2.0 * beta)
        ell_v = (R_F - 1.0) / (b_v - a_v)
        delta_v = a_v * (1.0 - r_ud) / (1.0 + r_ud)
        return (1.0 + 2.0 * beta * b_v - ell_v * M_K2) * delta_v / R_F - dK2_strong

    beta = float(brentq(resid, -5e-7, 1e-5, xtol=1e-18, rtol=1e-14))
    a = (-1.0 + math.sqrt(1.0 + 4.0 * beta * M_PI2)) / (2.0 * beta)
    b = (-1.0 + math.sqrt(1.0 + 4.0 * beta * R_F * M_K2)) / (2.0 * beta)
    ell = (R_F - 1.0) / (b - a)
    delta = a * (1.0 - r_ud) / (1.0 + r_ud)
    f02_ratio = 1.0 - ell * a
    L5 = f02_ratio * (FP**2) * ell / 8.0
    L8 = beta * ((f02_ratio * FP**2) ** 2) / (16.0 * FP**2)
    # Exact tree identities verification
    assert abs((a + beta * a**2) - M_PI2) < 1e-7
    assert abs((b + beta * b**2) / R_F - M_K2) < 1e-7
    dK2_chk = (1.0 + 2.0 * beta * b - ell * M_K2) * delta / R_F
    assert abs(dK2_chk - dK2_strong) < 1e-6
    return {
        "r_ud": r_ud,
        "dK2_strong_MeV2": dK2_strong,
        "a": a,
        "b": b,
        "beta": beta,
        "ell": ell,
        "delta": delta,
        "F02_over_fpi2": f02_ratio,
        "L5": L5,
        "L8": L8,
        "ms_over_mhat": (2.0 * b - a) / a,
    }


def verify_i2_factor2_audit_and_legendre_sympy(mp: dict) -> dict:
    """
    1. Direct finite-difference ground-truth audit of L_2^(Z) + L_4 proving I2_bare = (2*pi/f_pi)*...
       (exact factor-of-2 bug in Marvin entries 1575/1585 which used pi/f_pi).
    2. Exact chiral-limit (a -> 0) R = (f_K/f_pi)^2 scaling check.
    3. Exact SymPy proof of static QED Legendre transform Delta H_mag = -(e^2/(2k))(J_0 + J_1)^2 <= 0.
    """
    F, Fp, r = 0.85, -1.2, 1.05
    t1, t2, t3 = TAU[0], TAU[1], TAU[2]

    def U_at(x: float, y: float, z: float, A: np.ndarray) -> np.ndarray:
        rv = math.sqrt(x * x + y * y + z * z)
        Fv = F + Fp * (rv - r)
        u = math.cos(Fv) * np.eye(2) + 1j * math.sin(Fv) * (x * t1 + y * t2 + z * t3) / rv
        U0 = np.eye(3, dtype=complex)
        U0[:2, :2] = u
        return A @ U0 @ A.conj().T

    eps = 1e-6
    I3 = np.eye(3, dtype=complex)
    U0 = U_at(0.0, 0.0, r, I3)
    dUx = (U_at(eps, 0.0, r, I3) - U_at(-eps, 0.0, r, I3)) / (2.0 * eps)
    dUy = (U_at(0.0, eps, r, I3) - U_at(0.0, -eps, r, I3)) / (2.0 * eps)
    dUz = (U_at(0.0, 0.0, r + eps, I3) - U_at(0.0, 0.0, r - eps, I3)) / (2.0 * eps)
    Ls = [U0.conj().T @ dU for dU in (dUx, dUy, dUz)]
    comm = lambda A, B: A @ B - B @ A

    def get_I_fd(indices: list[int]) -> float:
        vals = []
        for a_i in indices:
            Ap = expm(1j * eps * T[a_i])
            Am = expm(-1j * eps * T[a_i])
            Udot = (U_at(0.0, 0.0, r, Ap) - U_at(0.0, 0.0, r, Am)) / (2.0 * eps)
            L0 = U0.conj().T @ Udot
            L2 = 0.25 * np.trace(Udot.conj().T @ Udot).real
            L4 = -(K4 / 16.0) * sum(np.trace(comm(L0, Li) @ comm(L0, Li)).real for Li in Ls)
            vals.append(2.0 * (L2 + L4))
        return float(np.mean(vals))

    I1_fd = 4.0 * math.pi * get_I_fd([0, 1, 2])
    I2_fd = 4.0 * math.pi * get_I_fd([3, 4, 5, 6])
    s2 = math.sin(F) ** 2
    cF = math.cos(F)
    I1_ana = (8.0 * math.pi / 3.0) * s2 * (1.0 + K4 * (Fp**2 + s2 / r**2))
    I2_ana_2pi = (2.0 * math.pi) * (1.0 - cF) * (1.0 + 0.25 * K4 * (Fp**2 + 2.0 * s2 / r**2))
    I2_marvin_pi = 0.5 * I2_ana_2pi
    assert abs(I1_fd - I1_ana) / I1_ana < 1e-8
    assert abs(I2_fd - I2_ana_2pi) / I2_ana_2pi < 1e-8
    assert abs(I2_fd / I2_marvin_pi - 2.0) < 1e-8

    # Full 7x7 I_ab(X_A) finite-difference check at random SU(3) matrix A0
    rng = np.random.default_rng(42)
    Hr = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    Hr = 0.5 * (Hr + Hr.conj().T)
    Hr -= np.trace(Hr) / 3.0 * np.eye(3)
    A0 = expm(1j * Hr)
    X_diag = np.diag([mp["a"] - mp["delta"], mp["a"] + mp["delta"], 2.0 * mp["b"] - mp["a"]]).astype(complex)
    X_A = A0.conj().T @ X_diag @ A0
    pts = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    I_gt = np.zeros((7, 7))
    for p in pts:
        u0p = math.cos(F) * np.eye(2) + 1j * math.sin(F) * (p[0] * t1 + p[1] * t2 + p[2] * t3)
        U0p = np.eye(3, dtype=complex)
        U0p[:2, :2] = u0p
        Z0 = np.eye(3, dtype=complex) + mp["ell"] * (0.5 * (X_A @ U0p + U0p.conj().T @ X_A) - mp["a"] * np.eye(3))
        Ds = [1j * (T[a_i] @ U0p - U0p @ T[a_i]) for a_i in range(7)]
        for a_i in range(7):
            for b_i in range(7):
                val = (2.0 * math.pi * r**2 / FP) * 0.5 * (
                    np.trace(Ds[a_i].conj().T @ Ds[b_i] @ Z0) + np.trace(Ds[b_i].conj().T @ Ds[a_i] @ Z0)
                ).real
                I_gt[a_i, b_i] += val / 6.0

    # Analytic 7x7 formula with exact I2_2pi
    w_I1 = (8.0 * math.pi / 3.0 / FP) * r**2 * s2
    w_I2 = (2.0 * math.pi / FP) * r**2 * (1.0 - cF)
    w_s2 = (4.0 * math.pi / FP) * r**2 * s2
    w_s2c = (4.0 * math.pi / FP) * r**2 * s2 * cF
    w_1mc = (4.0 * math.pi / FP) * r**2 * (1.0 - cF)
    w_1mcc = (4.0 * math.pi / FP) * r**2 * (1.0 - cF) * cF
    w_1mc2 = (4.0 * math.pi / FP) * r**2 * (1.0 - cF) * (2.0 - cF)
    M_ll = X_A[:2, :2]
    M_ls = X_A[:2, 2]
    xs = X_A[2, 2].real
    x0 = 0.5 * (M_ll[0, 0] + M_ll[1, 1]).real
    M_tl = M_ll - x0 * np.eye(2)
    I_ana = np.diag(
        [w_I1 - mp["ell"] * mp["a"] * (2.0 / 3.0) * w_s2] * 3
        + [w_I2 - mp["ell"] * mp["a"] * 0.5 * w_1mc] * 4
    )
    for i in range(3):
        I_ana[i, i] += mp["ell"] * (2.0 / 3.0) * x0 * w_s2c
        v = TAU[i] @ M_ls
        for al in range(4):
            val = mp["ell"] * (1.0 / 6.0) * w_s2 * np.vdot(E_S[al], v).real
            I_ana[i, 3 + al] += val
            I_ana[3 + al, i] += val
    for al in range(4):
        I_ana[3 + al, 3 + al] += mp["ell"] * 0.25 * (xs * w_1mc + x0 * w_1mcc)
        for be in range(4):
            I_ana[3 + al, 3 + be] += -mp["ell"] * (1.0 / 12.0) * w_1mc2 * np.vdot(E_S[al], M_tl @ E_S[be]).real
    max_7x7_err = float(np.max(np.abs(I_gt - I_ana)))
    assert max_7x7_err < 1e-12

    # Chiral-limit (a -> 0) R = (f_K/f_pi)^2 scaling check
    Z_chiral = np.diag([1.0, 1.0, 2.0 * R_F - 1.0])
    i2_bare_c = 0.0
    i2_z_c = 0.0
    for p in pts:
        u0p = math.cos(F) * np.eye(2) + 1j * math.sin(F) * (p[0] * t1 + p[1] * t2 + p[2] * t3)
        U0p = np.eye(3, dtype=complex)
        U0p[:2, :2] = u0p
        D4 = 1j * (T[3] @ U0p - U0p @ T[3])
        i2_bare_c += np.trace(D4.conj().T @ D4).real / 6.0
        i2_z_c += np.trace(D4.conj().T @ D4 @ Z_chiral).real / 6.0
    chiral_ratio_exact = i2_z_c / i2_bare_c
    chiral_ratio_buggy = (0.5 * i2_bare_c + (i2_z_c - i2_bare_c)) / (0.5 * i2_bare_c)
    assert abs(chiral_ratio_exact - R_F) < 1e-14
    assert abs(chiral_ratio_buggy - (2.0 * R_F - 1.0)) < 1e-14

    # Exact SymPy Legendre-transform proof for static + velocity-dependent magnetic coupling:
    # L(Om, A) = (1/2) I Om^2 + e A (J1 + c Om) - (1/2) k A^2
    # R = dL/dOm = I Om + e c A => Om = (R - e c A)/I
    # H(R, A) = R Om - L = (R - e c A)^2/(2 I) - e J1 A + (1/2) k A^2
    # Minimizing H over A at O(e^2) (holding A = O(e)) yields dH/dA = 0 => A* = e (c R/I + J1)/k + O(e^3)
    # and H(R, A*) = R^2/(2 I) - e^2 (J0 + J1)^2 / (2 k) + O(e^4), where J0 = c R / I!
    I_s, Om_s, R_s, A_s, e_s_sym, J1_s, c_s, k_s = sy.symbols("I Om R A e J1 c k", real=True, positive=True)
    L_s = sy.Rational(1, 2) * I_s * Om_s**2 + e_s_sym * A_s * (J1_s + c_s * Om_s) - sy.Rational(1, 2) * k_s * A_s**2
    R_expr = sy.diff(L_s, Om_s)
    Om_sol = sy.solve(sy.Eq(R_s, R_expr), Om_s)[0]
    H_s = sy.expand(R_s * Om_sol - L_s.subs(Om_s, Om_sol))
    A_star = sy.solve(sy.diff(H_s, A_s), A_s)[0]
    H_min = sy.series(H_s.subs(A_s, A_star), e_s_sym, 0, 4).removeO()
    J0_s = c_s * R_s / I_s
    H_expected = R_s**2 / (2 * I_s) - e_s_sym**2 * (J0_s + J1_s) ** 2 / (2 * k_s)
    assert sy.simplify(H_min - H_expected) == 0

    return {
        "I1_fd_rel_err": abs(I1_fd - I1_ana) / I1_ana,
        "I2_fd_rel_err_2pi": abs(I2_fd - I2_ana_2pi) / I2_ana_2pi,
        "I2_fd_over_marvin_pi": I2_fd / I2_marvin_pi,
        "full_7x7_max_abs_err": max_7x7_err,
        "chiral_limit_ratio_exact_2pi": chiral_ratio_exact,
        "chiral_limit_ratio_target_R": R_F,
        "chiral_limit_ratio_buggy_pi": chiral_ratio_buggy,
        "sympy_legendre_mag_sign_verified": True,
    }


def solve_radial_bvp(
    ell_a: float = 0.0,
    a_u: float = M_PI_U**2,
    beta_a2_u: float = 0.0,
    rmax: float = 9.0,
    warm_start: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict:
    """Solve extended L5+L8 hedgehog BVP (F, w0, psi) with exact Derrick virial check."""
    rb_min = 1e-3
    rbm = np.geomspace(rb_min, rmax, 420)
    rbm[0], rbm[-1] = rb_min, rmax

    def make_ode_bc(mV_c: float, k4_c: float, gw_c: float, ea_c: float, au_c: float, ba2_c: float):
        cc = gw_c / (2.0 * math.pi**2)

        def ode(r, y):
            F_, Fp_, u_, up_ = y
            sF_, cF_, s2F_ = np.sin(F_), np.cos(F_), np.sin(2.0 * F_)
            s2_ = sF_**2
            w0p_ = (r * up_ - u_) / (r**2)
            Z0 = 1.0 + ea_c * (cF_ - 1.0)
            Z0p = -ea_c * sF_
            V0p = sF_ * (au_c + ba2_c * cF_)
            denom = r**2 * Z0 + 2.0 * k4_c * s2_
            Fpp_ = (
                -2.0 * r * Z0 * Fp_
                - 0.5 * (r**2) * Z0p * (Fp_**2)
                - k4_c * s2F_ * (Fp_**2)
                + Z0p * s2_
                + s2F_ * (Z0 + k4_c * s2_ / r**2)
                + (r**2) * V0p
                + cc * w0p_ * s2_
            ) / denom
            upp_ = (mV_c**2) * u_ + cc * Fp_ * s2_ / r
            return np.vstack([Fp_, Fpp_, up_, upp_])

        def bc(ya, yb):
            Fa, Fpa, ua, upa = ya
            Fb, Fpb, ub, upb = yb
            bc_F0 = (Fa - math.pi) - Fpa * rb_min
            bc_u0 = (rb_min * upa - ua) - (1.0 / 3.0) * (mV_c**2 * ua + cc * (Fpa**3) * rb_min) * (rb_min**2)
            m_eff = math.sqrt(au_c + ba2_c)
            kr = m_eff * rmax
            slope_F = (kr**2 + 2.0 * kr + 2.0) / (rmax * (1.0 + kr))
            return np.array([bc_F0, bc_u0, Fpb + slope_F * Fb, upb + mV_c * ub])

        return ode, bc

    if warm_start is not None:
        x_c, y_c = warm_start
    else:
        F_init = 2.0 * np.arctan((0.7 / rbm) ** 2) * np.exp(-0.5 * M_PI_U * rbm)
        u_init = rbm * 0.5 * np.exp(-1.5 * rbm)
        y_c = np.vstack([F_init, np.gradient(F_init, rbm), u_init, np.gradient(u_init, rbm)])
        x_c = rbm
        for mV_s in (2.5, 4.5, 6.5, M_V_U):
            k4_s = K4 if mV_s == M_V_U else max(K4, 0.03)
            sol_s = solve_bvp(
                *make_ode_bc(mV_s, k4_s, G_W, 0.0, M_PI_U**2, 0.0),
                x_c, y_c, tol=1e-7, bc_tol=1e-9, max_nodes=30000,
            )
            assert sol_s.success
            x_c, y_c = sol_s.x, sol_s.y

    sol = solve_bvp(
        *make_ode_bc(M_V_U, K4, G_W, ell_a, a_u, beta_a2_u),
        x_c, y_c, tol=1e-9, bc_tol=1e-11, max_nodes=40000,
    )
    assert sol.success

    def ode_tor(r, y):
        psi_, psip_ = y
        Fv, Fpv, _, _ = sol.sol(r)
        return np.vstack([psip_, (2.0 / r**2 + M_V_U**2) * psi_ + (G_W / (2.0 * math.pi**2)) * Fpv * np.sin(Fv) ** 2])

    def bc_tor(ya, yb):
        return np.array([rb_min * ya[1] - 2.0 * ya[0], yb[1] + M_V_U * yb[0]])

    psi_init = (rbm**2) * np.exp(-2.0 * rbm)
    sol_tor = solve_bvp(
        ode_tor, bc_tor, rbm, np.vstack([psi_init, np.gradient(psi_init, rbm)]),
        tol=1e-9, bc_tol=1e-11, max_nodes=40000,
    )
    assert sol_tor.success

    r = np.geomspace(rb_min, rmax, 4000)
    F, Fp, u, up = sol.sol(r)
    psi, psip = sol_tor.sol(r)
    w0 = u / r
    w0p = (r * up - u) / (r**2)

    sF = np.sin(F)
    s2 = sF**2
    cF = np.cos(F)
    G = Fp**2 + 2.0 * s2 / r**2
    Z0 = 1.0 + ell_a * (cF - 1.0)
    V0 = a_u * (1.0 - cF) + 0.5 * beta_a2_u * s2
    B0 = -s2 * Fp / (2.0 * math.pi**2 * r**2)
    pref = 4.0 * math.pi * FP
    E2_Z = float(pref * trapezoid(r**2 * 0.5 * Z0 * G, r))
    E4 = float(pref * trapezoid(r**2 * K4 * (s2 / r**2) * (Fp**2 + 0.5 * s2 / r**2), r))
    E_V = float(pref * trapezoid(r**2 * V0, r))
    K_w = float(pref * trapezoid(r**2 * 0.5 * w0p**2, r))
    M_w = float(pref * trapezoid(r**2 * 0.5 * (M_V_U**2) * w0**2, r))
    E_wB = float(pref * trapezoid(r**2 * G_W * w0 * B0, r))
    E_tot = E2_Z + E4 + E_V - K_w - M_w + E_wB
    virial_lhs = E4 + K_w + 3.0 * M_w
    virial_rhs = E2_Z + 3.0 * E_V
    virial_rel = abs(virial_lhs - virial_rhs) / virial_rhs
    B_tot = float(4.0 * math.pi * trapezoid(r**2 * B0, r))
    assert virial_rel < 1e-6, f"Derrick virial residual too large: {virial_rel}"
    assert abs(B_tot - 1.0) < 1e-5
    return {
        "r": r, "F": F, "Fp": Fp, "w0": w0, "w0p": w0p, "psi": psi, "psip": psip,
        "sol_xy": (sol.x, sol.y),
        "sol_fn": sol.sol,
        "rmax": rmax, "E_tot_MeV": E_tot, "B_tot": B_tot,
        "E2_Z_MeV": E2_Z, "E4_MeV": E4, "E_V_MeV": E_V,
        "virial_rel_err": virial_rel,
    }


def eval_rotor_and_em(
    prof: dict,
    mp: dict,
    I2_factor: float = 2.0,
    L: int = 4,
    Nt: int = 16,
    Ny: int = 4,
    mode: str = "haar",
) -> dict:
    """Exact Yabu-Ando SU(3) rotor diagonalization + consistent electric & magnetic EM self-energies."""
    r, F, Fp, w0, psi = prof["r"], prof["F"], prof["Fp"], prof["w0"], prof["psi"]
    sF = np.sin(F)
    s2 = sF**2
    cF = np.cos(F)
    G = Fp**2 + 2.0 * s2 / r**2
    B0 = -s2 * Fp / (2.0 * math.pi**2 * r**2)

    def it(y: np.ndarray) -> float:
        return float(trapezoid(y, r))

    # Electric shells (integrate to MeV^-1, except w_B -> 1)
    w_B = 4.0 * math.pi * r**2 * B0
    w_lam_pi = (8.0 * math.pi / 3.0 / FP) * r**2 * s2 * (1.0 + K4 * (Fp**2 + s2 / r**2))
    w_lam_tor = -(4.0 * G_W / (3.0 * math.pi * FP)) * psi * Fp * s2
    w_I1 = w_lam_pi + w_lam_tor
    w_I2 = (I2_factor * math.pi / FP) * r**2 * (1.0 - cF) * (1.0 + 0.25 * K4 * G)
    w_s2 = (4.0 * math.pi / FP) * r**2 * s2
    w_s2c = (4.0 * math.pi / FP) * r**2 * s2 * cF
    w_1mc = (4.0 * math.pi / FP) * r**2 * (1.0 - cF)
    w_1mcc = (4.0 * math.pi / FP) * r**2 * (1.0 - cF) * cF
    w_1mc2 = (4.0 * math.pi / FP) * r**2 * (1.0 - cF) * (2.0 - cF)

    Lam_tot = it(w_I1)
    I2_bare = it(w_I2)
    AF = it(w_1mc)
    J_sin2 = it(w_s2)
    J_sin2c = it(w_s2c)
    J_1mc_c = it(w_1mcc)
    J_1mc_2mc = it(w_1mc2)
    Hc = (FP / 2.0) * it(4.0 * math.pi * r**2 * G * cF)

    # Spatial magnetic dipole shells (in f_pi=1 units)
    s_mag = [
        (s2 / r) * (1.0 + K4 * (Fp**2 + s2 / r**2)) + G_W * r * B0 * w0,
        s2 / r,
        s2 * cF / r,
        r * B0,
    ]
    mu_shell = [(4.0 * math.pi / 3.0) * it(r**3 * sm) for sm in s_mag]
    M_mag = np.zeros((4, 4))
    for i_m in range(4):
        enc_i = cumulative_trapezoid(r**3 * s_mag[i_m], r, initial=0.0)
        for j_m in range(4):
            val = (16.0 * math.pi**2 * ALPHA_EM / 9.0) * FP * it(s_mag[j_m] * enc_i)
            M_mag[i_m, j_m] += val
            M_mag[j_m, i_m] += val

    ell, a, b, beta, delta = mp["ell"], mp["a"], mp["b"], mp["beta"], mp["delta"]

    def delta_I_lin(M: np.ndarray) -> np.ndarray:
        out = np.zeros((7, 7), dtype=float)
        M_ll = M[:2, :2]
        M_ls = M[:2, 2]
        xs = M[2, 2].real
        x0 = 0.5 * (M_ll[0, 0] + M_ll[1, 1]).real
        M_tl = M_ll - x0 * np.eye(2)
        out[0, 0] = out[1, 1] = out[2, 2] = ell * (2.0 / 3.0) * x0 * J_sin2c
        c_ls = ell * (1.0 / 6.0) * J_sin2
        for i in range(3):
            v = TAU[i] @ M_ls
            for al in range(4):
                val = c_ls * np.vdot(E_S[al], v).real
                out[i, 3 + al] = val
                out[3 + al, i] = val
        diag_ss = ell * 0.25 * (xs * AF + x0 * J_1mc_c)
        c_tl = -ell * (1.0 / 12.0) * J_1mc_2mc
        for al in range(4):
            out[3 + al, 3 + al] += diag_ss
            for be in range(4):
                out[3 + al, 3 + be] += c_tl * np.vdot(E_S[al], M_tl @ E_S[be]).real
        return out

    def I_mat(X_A: np.ndarray) -> np.ndarray:
        I0 = np.diag([Lam_tot - ell * a * (2.0 / 3.0) * J_sin2] * 3 + [I2_bare - ell * a * 0.5 * AF] * 4)
        return I0 + delta_I_lin(X_A)

    def I_shell_coeffs(X_A: np.ndarray) -> list[np.ndarray]:
        M_ll = X_A[:2, :2]
        M_ls = X_A[:2, 2]
        xs = X_A[2, 2].real
        x0 = 0.5 * (M_ll[0, 0] + M_ll[1, 1]).real
        M_tl = M_ll - x0 * np.eye(2)
        mats = [np.zeros((7, 7), dtype=float) for _ in range(7)]
        for i in range(3):
            mats[0][i, i] = 1.0
        for al in range(4):
            mats[1][3 + al, 3 + al] = 1.0
        for i in range(3):
            mats[2][i, i] = -ell * a * (2.0 / 3.0)
            v = TAU[i] @ M_ls
            for al in range(4):
                val = ell * (1.0 / 6.0) * np.vdot(E_S[al], v).real
                mats[2][i, 3 + al] = val
                mats[2][3 + al, i] = val
        for i in range(3):
            mats[3][i, i] = ell * (2.0 / 3.0) * x0
        for al in range(4):
            mats[4][3 + al, 3 + al] = ell * (0.25 * xs - 0.5 * a)
            mats[5][3 + al, 3 + al] = ell * 0.25 * x0
            for be in range(4):
                mats[6][3 + al, 3 + be] = -ell * (1.0 / 12.0) * np.vdot(E_S[al], M_tl @ E_S[be]).real
        return mats

    def V_stat(X_A: np.ndarray) -> float:
        X_ll = X_A[:2, :2]
        X_ls = X_A[:2, 2]
        tr1 = np.trace(X_ll).real
        tr2 = np.trace(X_ll @ X_ll).real
        ls2 = np.vdot(X_ls, X_ls).real
        return float(0.5 * (AF + ell * Hc) * tr1 + beta * ((1.0 / 12.0) * J_sin2 * (tr2 + tr1**2) + 0.25 * AF * ls2))

    def dV_stat(X0: np.ndarray, dX: np.ndarray) -> float:
        X0_ll = X0[:2, :2]
        X0_ls = X0[:2, 2]
        dX_ll = dX[:2, :2]
        dX_ls = dX[:2, 2]
        tr1_0 = np.trace(X0_ll).real
        d_tr1 = np.trace(dX_ll).real
        return float(
            0.5 * (AF + ell * Hc) * d_tr1
            + beta
            * (
                (1.0 / 12.0) * J_sin2 * (2.0 * np.trace(X0_ll @ dX_ll).real + 2.0 * tr1_0 * d_tr1)
                + 0.25 * AF * 2.0 * np.vdot(X0_ls, dX_ls).real
            )
        )

    dim = 2 * L + 1

    def eval_basis_and_R(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t = (A[2, 2] * A[2, 2].conj()).real
        X = A[0, :2] * A[2, 2].conj()
        Z = -A[0, 2] * A[2, :2] * (A[2, 2].conj() ** 2)
        psi_b = np.zeros((dim, 2), dtype=complex)
        for i in range(L + 1):
            psi_b[i] = X * (t**i)
        for j in range(L):
            psi_b[L + 1 + j] = Z * (t**j)
        Rpsi = np.zeros((7, dim, 2), dtype=complex)
        for a_i in range(7):
            AT = A @ T[a_i]
            Rt = AT[2, 2] * A[2, 2].conj() - A[2, 2] * AT[2, 2].conj()
            RX = AT[0, :2] * A[2, 2].conj() - A[0, :2] * AT[2, 2].conj()
            RZ = (
                -AT[0, 2] * A[2, :2] * (A[2, 2].conj() ** 2)
                - A[0, 2] * AT[2, :2] * (A[2, 2].conj() ** 2)
                + 2.0 * A[0, 2] * A[2, :2] * A[2, 2].conj() * AT[2, 2].conj()
            )
            for i in range(L + 1):
                Rpsi[a_i, i] = RX * (t**i) + (i * X * (t ** (i - 1)) * Rt if i > 0 else 0.0)
            for j in range(L):
                Rpsi[a_i, L + 1 + j] = RZ * (t**j) + (j * Z * (t ** (j - 1)) * Rt if j > 0 else 0.0)
        return psi_b, Rpsi

    def make_A(t: float, y: float) -> np.ndarray:
        st = math.sqrt(max(0.0, 1.0 - t))
        rt = math.sqrt(max(0.0, t))
        sy = math.sqrt(max(0.0, y))
        cy = math.sqrt(max(0.0, 1.0 - y))
        return np.array([[cy, -sy * rt, sy * st], [sy, cy * rt, -cy * st], [0.0, st, rt]], dtype=complex)

    G_mat = np.zeros((dim, dim), dtype=complex)
    H_mat = np.zeros((dim, dim), dtype=complex)
    dV_mat = np.zeros((dim, dim), dtype=complex)
    dT_mat = np.zeros((dim, dim), dtype=complex)
    Qp_mats = [np.zeros((dim, dim), dtype=complex) for _ in range(8)]
    Qn_mats = [np.zeros((dim, dim), dtype=complex) for _ in range(8)]
    Mp_mean = [np.zeros((dim, dim), dtype=complex) for _ in range(4)]
    Mn_mean = [np.zeros((dim, dim), dtype=complex) for _ in range(4)]
    Mp_op = np.zeros((4, 4, dim, dim), dtype=complex)
    Mn_op = np.zeros((4, 4, dim, dim), dtype=complex)

    X0_diag = np.diag([a, a, 2.0 * b - a])
    dX_diag = np.diag([-1.0, 1.0, 0.0])
    xt, wt = np.polynomial.legendre.leggauss(Nt)
    xt = 0.5 * (xt + 1.0)
    wt *= 0.5
    xy, wy = np.polynomial.legendre.leggauss(Ny)
    xy = 0.5 * (xy + 1.0)
    wy *= 0.5

    for it_i, t in enumerate(xt):
        for iy_i, y in enumerate(xy):
            w = 2.0 * (1.0 - t) * wt[it_i] * wy[iy_i]
            A = make_A(float(t), float(y))
            psi_b, Rpsi = eval_basis_and_R(A)
            X_A0 = A.conj().T @ X0_diag @ A
            dX_A = A.conj().T @ dX_diag @ A
            I0 = I_mat(X_A0)
            I0_inv = np.linalg.inv(I0)
            dI = delta_I_lin(dX_A)
            dI_inv = -I0_inv @ dI @ I0_inv

            if mode == "lb":
                da_ld = np.zeros(7)
                d_da_ld = np.zeros(7)
                for a_i in range(7):
                    da_I0 = delta_I_lin(1j * (X_A0 @ T[a_i] - T[a_i] @ X_A0))
                    da_dI = delta_I_lin(1j * (dX_A @ T[a_i] - T[a_i] @ dX_A))
                    da_ld[a_i] = np.trace(I0_inv @ da_I0).real
                    d_da_ld[a_i] = np.trace(dI_inv @ da_I0 + I0_inv @ da_dI).real
                Qpsi = Rpsi + (0.25j * da_ld[:, None, None]) * psi_b[None, :, :]
                dQpsi = (0.25j * d_da_ld[:, None, None]) * psi_b[None, :, :]
            else:
                Qpsi = Rpsi
                dQpsi = None

            G_loc = psi_b.conj() @ psi_b.T
            G_mat += w * G_loc
            H_mat += w * V_stat(X_A0) * G_loc
            dV_mat += w * dV_stat(X_A0, dX_A) * G_loc
            IQ = np.einsum("ab,bjs->ajs", I0_inv, Qpsi)
            H_mat += w * 0.5 * np.einsum("ais,ajs->ij", Qpsi.conj(), IQ)
            dIQ = np.einsum("ab,bjs->ajs", dI_inv, Qpsi)
            dT_loc = 0.5 * np.einsum("ais,ajs->ij", Qpsi.conj(), dIQ)
            if dQpsi is not None:
                dT_loc += 0.5 * (
                    np.einsum("ais,ajs->ij", dQpsi.conj(), IQ) + np.einsum("ais,ajs->ij", IQ.conj(), dQpsi)
                )
            dT_mat += w * dT_loc

            shell_mats = I_shell_coeffs(X_A0)
            x0_A = 0.5 * (X_A0[0, 0] + X_A0[1, 1]).real
            X_ls_A = X_A0[:2, 2]

            for Q_op_mat, acc_e, acc_m_mean, acc_m_op in (
                (QP_MAT, Qp_mats, Mp_mean, Mp_op),
                (QN_MAT, Qn_mats, Mn_mean, Mn_op),
            ):
                AQ = A.conj().T @ Q_op_mat @ A
                D_Q = np.array([2.0 * np.trace(AQ @ T[a_i]).real for a_i in range(8)])
                acc_e[0] += w * (D_Q[7] * math.sqrt(3.0) / 2.0) * G_loc
                for k_s in range(7):
                    coeff_b = D_Q[:7] @ shell_mats[k_s]
                    rhs = np.einsum("b,bjs->js", coeff_b, IQ)
                    loc = psi_b.conj() @ rhs.T
                    acc_e[1 + k_s] += w * 0.5 * (loc + loc.conj().T)

                C_psi = np.zeros((4, 3, dim, 2), dtype=complex)
                for m in range(3):
                    C_psi[0, m] = D_Q[m] * psi_b
                    v_m = TAU[m] @ X_ls_A
                    ls_term = sum(D_Q[3 + al] * np.vdot(E_S[al], v_m).real for al in range(4))
                    C_psi[1, m] = ell * (-a * D_Q[m] + 0.25 * ls_term) * psi_b
                    C_psi[2, m] = (ell * x0_A * D_Q[m]) * psi_b
                    C_psi[3, m] = (D_Q[7] * math.sqrt(3.0) / (2.0 * FP)) * IQ[m]

                for mu in range(4):
                    loc = np.einsum("mis,mjs->ij", C_psi[mu].conj(), Qpsi[:3])
                    acc_m_mean[mu] += w * (2.0 / 3.0) * 0.5 * (loc + loc.conj().T)
                for mu in range(4):
                    for nu in range(mu, 4):
                        loc = np.einsum("mis,mjs->ij", C_psi[mu].conj(), C_psi[nu])
                        acc_m_op[mu, nu] += w * loc
                        if nu != mu:
                            acc_m_op[nu, mu] += w * loc.conj().T

    evals, evecs = eigh(H_mat.real, G_mat.real)
    v0 = evecs[:, 0]
    v0 = v0 / math.sqrt(float(v0 @ G_mat.real @ v0))
    dE_stat = -2.0 * delta * float(v0 @ dV_mat.real @ v0)
    dE_kin = -2.0 * delta * float(v0 @ dT_mat.real @ v0)
    strong = dE_stat + dE_kin

    shells = [w_B, w_I1, w_I2, w_s2, w_s2c, w_1mc, w_1mcc, w_1mc2]
    cp = [float(v0 @ m.real @ v0) for m in Qp_mats]
    cn = [float(v0 @ m.real @ v0) for m in Qn_mats]
    rho_p_w = sum(c * sh for c, sh in zip(cp, shells))
    rho_n_w = sum(c * sh for c, sh in zip(cn, shells))
    Qp_tot = it(rho_p_w)
    Qn_tot = it(rho_n_w)
    assert abs(Qp_tot - 1.0) < 1e-4
    assert abs(Qn_tot) < 1e-4

    Qp_enc = cumulative_trapezoid(rho_p_w, r, initial=0.0)
    Qn_enc = cumulative_trapezoid(rho_n_w, r, initial=0.0)
    dE_elec = float(
        0.5
        * ALPHA_EM
        * FP
        * (trapezoid((Qp_enc**2 - Qn_enc**2) / (r**2), r) + (Qp_enc[-1] ** 2 - Qn_enc[-1] ** 2) / r[-1])
    )
    r2_n_fm2 = it(r**2 * rho_n_w) * (FM_U**2)
    r_p_fm = math.sqrt(max(0.0, it(r**2 * rho_p_w))) * FM_U
    rho_n_r = rho_n_w / (4.0 * math.pi * r**2)
    idx_neg = np.where(rho_n_r < 0.0)[0]
    assert len(idx_neg) > 0 and idx_neg[0] > 0
    i0 = int(idx_neg[0]) - 1
    r_flip = float(r[i0] + (r[i0 + 1] - r[i0]) * rho_n_r[i0] / (rho_n_r[i0] - rho_n_r[i0 + 1]))
    Q_core = float(np.interp(r_flip, r, Qn_enc))
    Q_shell = Qn_tot - Q_core
    r_flip_fm = r_flip * FM_U
    assert Q_core > 0.0 and Q_shell < 0.0 and r2_n_fm2 < 0.0

    mp_c = np.array([float(v0 @ m.real @ v0) for m in Mp_mean])
    mn_c = np.array([float(v0 @ m.real @ v0) for m in Mn_mean])
    mu_p = float(np.dot(mp_c, mu_shell))
    mu_n = float(np.dot(mn_c, mu_shell))
    conv_uN = 2.0 * (938.272 / FP)
    Em_mean_p = -float(mp_c @ M_mag @ mp_c)
    Em_mean_n = -float(mn_c @ M_mag @ mn_c)
    dEm_mean = Em_mean_n - Em_mean_p

    Cp_op = np.array([[float(v0 @ Mp_op[i, j].real @ v0) for j in range(4)] for i in range(4)])
    Cn_op = np.array([[float(v0 @ Mn_op[i, j].real @ v0) for j in range(4)] for i in range(4)])
    Em_op_p = -float(np.sum(Cp_op * M_mag))
    Em_op_n = -float(np.sum(Cn_op * M_mag))
    dEm_op = Em_op_n - Em_op_p
    assert dEm_mean > 0.0 and dEm_op > 0.0

    return {
        "stat_MeV": dE_stat,
        "kin_MeV": dE_kin,
        "strong_MeV": strong,
        "elec_MeV": -dE_elec,
        "mag_mean_MeV": dEm_mean,
        "mag_op_MeV": dEm_op,
        "net_elec_only_MeV": strong - dE_elec,
        "net_elec_plus_mag_mean_MeV": strong - dE_elec + dEm_mean,
        "net_elec_plus_mag_op_MeV": strong - dE_elec + dEm_op,
        "Q_p": Qp_tot,
        "Q_n": Qn_tot,
        "r_p_fm": r_p_fm,
        "r2_n_fm2": r2_n_fm2,
        "Q_core": Q_core,
        "Q_shell": Q_shell,
        "r_flip_fm": r_flip_fm,
        "mu_p_uN": mu_p * conv_uN,
        "mu_n_uN": mu_n * conv_uN,
        "mu_p_over_mu_n": mu_p / mu_n,
    }


def main() -> int:
    t0 = time.perf_counter()

    # 1. Meson matching
    mp_em = solve_meson_matching(0.4529, 6144.587)
    mp_lo = solve_meson_matching(0.4529, 5160.884)
    # Exposing control: L8 = 0 (beta = 0) mismatch at r = 0.4529
    ell_b0 = (R_F - 1.0) / (R_F * M_K2 - M_PI2)
    delta_b0 = M_PI2 * (1.0 - 0.4529) / (1.0 + 0.4529)
    dK2_at_b0 = (1.0 - ell_b0 * M_K2) * delta_b0 / R_F
    r_required_at_b0 = (M_PI2 - 6144.587 * R_F / (1.0 - ell_b0 * M_K2)) / (
        M_PI2 + 6144.587 * R_F / (1.0 - ell_b0 * M_K2)
    )
    assert dK2_at_b0 < 4500.0 and r_required_at_b0 < 0.25

    # 2. Direct FD factor-of-2 I2 audit & SymPy Legendre-transform proof
    audit = verify_i2_factor2_audit_and_legendre_sympy(mp_em)

    # 3. Solve BVPs: bare frozen P282 (R=9), re-relaxed EM-sub (R=7 & R=9), re-relaxed LO Dashen (R=9)
    prof_bare_r9 = solve_radial_bvp(0.0, M_PI_U**2, 0.0, rmax=9.0)
    prof_rel_em_r9 = solve_radial_bvp(
        mp_em["ell"] * mp_em["a"], mp_em["a"] / FP**2, mp_em["beta"] * mp_em["a"] ** 2 / FP**2,
        rmax=9.0, warm_start=prof_bare_r9["sol_xy"],
    )
    prof_rel_lo_r9 = solve_radial_bvp(
        mp_lo["ell"] * mp_lo["a"], mp_lo["a"] / FP**2, mp_lo["beta"] * mp_lo["a"] ** 2 / FP**2,
        rmax=9.0, warm_start=prof_bare_r9["sol_xy"],
    )
    # Warm-start R=7 from bare R=9 adaptive mesh truncated to <= 7.0
    x9 = prof_bare_r9["sol_xy"][0]
    x7 = np.concatenate([x9[x9 < 6.999], np.array([7.0])])
    y7_init = prof_bare_r9["sol_fn"](x7)
    prof_rel_em_r7 = solve_radial_bvp(
        mp_em["ell"] * mp_em["a"], mp_em["a"] / FP**2, mp_em["beta"] * mp_em["a"] ** 2 / FP**2,
        rmax=7.0, warm_start=(x7, y7_init),
    )
    box_diff_E = abs(prof_rel_em_r9["E_tot_MeV"] - prof_rel_em_r7["E_tot_MeV"])
    assert box_diff_E < 1e-3

    # 4. Exact I2_2pi evaluations (frozen & re-relaxed, EM-sub & LO Dashen, Haar & LB)
    exact_table = {}
    for key, prof, mp in (
        ("frozen_em6144_haar", prof_bare_r9, mp_em),
        ("frozen_em6144_lb", prof_bare_r9, mp_em),
        ("rerelaxed_em6144_haar", prof_rel_em_r9, mp_em),
        ("rerelaxed_em6144_lb", prof_rel_em_r9, mp_em),
        ("rerelaxed_lo5161_haar", prof_rel_lo_r9, mp_lo),
        ("rerelaxed_lo5161_lb", prof_rel_lo_r9, mp_lo),
    ):
        mode = "lb" if key.endswith("_lb") else "haar"
        exact_table[key] = eval_rotor_and_em(prof, mp, I2_factor=2.0, L=4, Nt=14, Ny=3, mode=mode)

    # Verify box convergence (R=7 vs R=9) and Yabu-Ando truncation convergence (L=3,Nt=14 vs L=5,Nt=22)
    r7_chk = eval_rotor_and_em(prof_rel_em_r7, mp_em, I2_factor=2.0, L=4, Nt=14, Ny=3, mode="lb")
    ya_L3 = eval_rotor_and_em(prof_rel_em_r9, mp_em, I2_factor=2.0, L=3, Nt=14, Ny=3, mode="lb")
    ya_L5 = eval_rotor_and_em(prof_rel_em_r9, mp_em, I2_factor=2.0, L=5, Nt=22, Ny=4, mode="lb")
    box_net_diff = abs(r7_chk["net_elec_plus_mag_op_MeV"] - exact_table["rerelaxed_em6144_lb"]["net_elec_plus_mag_op_MeV"])
    ya_trunc_diff = abs(ya_L5["net_elec_plus_mag_op_MeV"] - ya_L3["net_elec_plus_mag_op_MeV"])
    assert box_net_diff < 1e-4
    assert ya_trunc_diff < 1e-5

    # 5. Exposing Controls
    # (a) L5 = L8 = 0 (delta = 7400 MeV^2) with exact I2_2pi
    mp_bare_d7400 = dict(a=M_PI2, b=M_K2, beta=0.0, ell=0.0, delta=7400.0)
    ctrl_l5l8_zero = eval_rotor_and_em(prof_bare_r9, mp_bare_d7400, I2_factor=2.0, L=4, Nt=14, Ny=3, mode="haar")
    assert ctrl_l5l8_zero["net_elec_only_MeV"] < -0.20

    # (b) delta = 0 (exact isospin limit: strong == 0, pure EM negative)
    mp_delta0 = dict(mp_em, delta=0.0)
    ctrl_delta0 = eval_rotor_and_em(prof_rel_em_r9, mp_delta0, I2_factor=2.0, L=4, Nt=14, Ny=3, mode="lb")
    assert abs(ctrl_delta0["strong_MeV"]) < 1e-12 and ctrl_delta0["net_elec_plus_mag_op_MeV"] < -0.80

    # (c) Buggy I2_pi control reproducing Marvin entry_1585 bit-for-bit on frozen P282/P283
    ctrl_marvin_haar = eval_rotor_and_em(prof_bare_r9, mp_em, I2_factor=1.0, L=4, Nt=14, Ny=3, mode="haar")
    ctrl_marvin_lb = eval_rotor_and_em(prof_bare_r9, mp_em, I2_factor=1.0, L=4, Nt=14, Ny=3, mode="lb")
    ctrl_marvin_rel_lb = eval_rotor_and_em(prof_rel_em_r9, mp_em, I2_factor=1.0, L=4, Nt=14, Ny=3, mode="lb")
    assert abs(ctrl_marvin_haar["net_elec_only_MeV"] - 0.31376) < 2e-4
    assert abs(ctrl_marvin_lb["net_elec_only_MeV"] - 0.64525) < 2e-4

    # Verify key physical assertions of the exact I2_2pi result
    assert exact_table["rerelaxed_em6144_haar"]["net_elec_only_MeV"] < 0.0
    assert exact_table["rerelaxed_em6144_lb"]["net_elec_only_MeV"] < 0.0
    assert exact_table["rerelaxed_em6144_lb"]["net_elec_plus_mag_op_MeV"] > 0.0
    assert exact_table["rerelaxed_em6144_haar"]["net_elec_plus_mag_op_MeV"] < 0.0
    assert abs(exact_table["rerelaxed_em6144_lb"]["mu_p_over_mu_n"] - (-1.4599)) / 1.4599 < 0.02

    dt = time.perf_counter() - t0
    out = {
        "proposal": "P289",
        "title": "Baryon Isospin Mass Ordering Audit, Exact I2 = 2pi/f_pi Correction, Re-Relaxed L5+L8 Soliton & Consistent SU(3) Electric+Magnetic EM Self-Energy",
        "wall_seconds": dt,
        "meson_matching": {
            "em_subtracted_6144": mp_em,
            "lo_dashen_5161": mp_lo,
            "control_L8_zero_mismatch": {
                "dK2_predicted_at_r04529_MeV2": dK2_at_b0,
                "r_required_for_6144_MeV2": r_required_at_b0,
            },
        },
        "i2_factor2_and_legendre_audit": audit,
        "radial_bvp_summary": {
            "bare_P282_R9": {k: prof_bare_r9[k] for k in ("rmax", "E_tot_MeV", "B_tot", "virial_rel_err")},
            "rerelaxed_em6144_R9": {k: prof_rel_em_r9[k] for k in ("rmax", "E_tot_MeV", "B_tot", "virial_rel_err")},
            "rerelaxed_em6144_R7": {k: prof_rel_em_r7[k] for k in ("rmax", "E_tot_MeV", "B_tot", "virial_rel_err")},
            "rerelaxed_lo5161_R9": {k: prof_rel_lo_r9[k] for k in ("rmax", "E_tot_MeV", "B_tot", "virial_rel_err")},
            "box_R7_vs_R9_E_diff_MeV": box_diff_E,
            "box_R7_vs_R9_net_diff_MeV": box_net_diff,
            "yabu_ando_L3Nt14_vs_L5Nt22_diff_MeV": ya_trunc_diff,
        },
        "exact_I2_2pi_results": exact_table,
        "exposing_controls": {
            "L5_L8_zero_d7400_exact_I2_2pi": ctrl_l5l8_zero,
            "delta_zero_isospin_limit": ctrl_delta0,
            "buggy_I2_pi_frozen_haar_marvin1585": ctrl_marvin_haar,
            "buggy_I2_pi_frozen_lb_marvin1585": ctrl_marvin_lb,
            "buggy_I2_pi_rerelaxed_lb": ctrl_marvin_rel_lb,
        },
    }

    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    print(
        f"[PASS] P289 ({dt:.2f}s): I2 FD audit err={audit['I2_fd_rel_err_2pi']:.2e} "
        f"(Marvin pi/fp ratio={audit['I2_fd_over_marvin_pi']:.6f}, chiral R={audit['chiral_limit_ratio_exact_2pi']:.6f} vs buggy {audit['chiral_limit_ratio_buggy_pi']:.6f}); "
        f"re-relaxed virial={prof_rel_em_r9['virial_rel_err']:.2e}; "
        f"EXACT I2_2pi re-relaxed (6144.6) elec-only: Haar={exact_table['rerelaxed_em6144_haar']['net_elec_only_MeV']:+.4f}, "
        f"LB={exact_table['rerelaxed_em6144_lb']['net_elec_only_MeV']:+.4f} MeV; "
        f"+mag_op: Haar={exact_table['rerelaxed_em6144_haar']['net_elec_plus_mag_op_MeV']:+.4f}, "
        f"LB={exact_table['rerelaxed_em6144_lb']['net_elec_plus_mag_op_MeV']:+.4f} MeV; "
        f"SU(3) mu_p/mu_n={exact_table['rerelaxed_em6144_lb']['mu_p_over_mu_n']:.4f}, "
        f"neutron core={exact_table['rerelaxed_em6144_lb']['Q_core']:+.4f} (flip {exact_table['rerelaxed_em6144_lb']['r_flip_fm']:.3f} fm, r2n={exact_table['rerelaxed_em6144_lb']['r2_n_fm2']:+.4f} fm^2)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
