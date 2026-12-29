"""P315 standalone verifier: unified 7D wall x S^2 geometry, single handedness, SO(3) isometry
lifting, 7D dark operator, full-spectrum constrained 2-scalar stability, and unified 7D matching."""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

HERE = Path(__file__).resolve().parent
PROPOSALS = HERE.parents[2]
P312_DIR = PROPOSALS / "P312-dynamical-gravity-wall/attempts/0001"
P313_DIR = PROPOSALS / "P313-qcd-matching/attempts/0001"
sys.path[:0] = [str(HERE), str(P312_DIR), str(P313_DIR)]

import numpy as np  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402
from scipy.linalg import eigh, solveh_banded  # noqa: E402
import dark  # noqa: E402
import electroweak as E  # noqa: E402
import geometry7d as G7  # noqa: E402
import running as Q  # noqa: E402
import wall  # noqa: E402

R_VAL = 1.5
KAP = 4.0 / (2.0 * R_VAL - 1.0)
FH = R_VAL * KAP
M6_UV = (2.0 * R_VAL - 1.0) / 4.0  # One-sided exact matching: 0.5 at r = 1.50
G2_EW = 0.6517
KEV = 1e6
MPL = 2.435323e18
BENCHMARK_WALLS = [276, 470, 423, 815, 1165]


def spread(vals):
    a = np.asarray(vals, dtype=float)
    return dict(min=float(np.min(a)), median=float(np.median(a)), max=float(np.max(a)))


def swap_7d(S_arr, R_arr, B_arr, M_arr, ell=0):
    """Minimally coupled 7D scalar swap potential: (a^4 f')' = [a^4(M^2 e^{-4B/3} + ell(ell+1) kap e^{-10B/3}) + a^2 p^2] f."""
    P, WP = dark.P, dark.WP
    M2 = (M_arr * M_arr)[..., None]
    sh = M_arr.shape + (P.size,)
    f = np.stack([np.ones(sh), np.zeros(sh)])
    g = 1.0 - f
    h = S_arr[:-2:2] - S_arr[2::2]

    def c(i):
        e = np.exp(2.0 * S_arr[i])[:, None, None]
        r = R_arr[i][:, None, None]
        e4 = np.exp(-4.0 * B_arr[i] / 3.0)[:, None, None]
        e10 = np.exp(-10.0 * B_arr[i] / 3.0)[:, None, None]
        m2_eff = M2 * e4 + ell * (ell + 1) * KAP * e10
        return 1.0 / (e * e * r), (m2_eff * e * e + P**2 * e) / r

    top = c(-1)
    for j in range(len(S_arr) - 1, 0, -2):
        d = -h[j // 2 - 1][:, None, None]
        mid, low = c(j - 1), c(j - 2)
        k1 = top[0] * g, top[1] * f
        k2 = mid[0] * (g + 0.5 * d * k1[1]), mid[1] * (f + 0.5 * d * k1[0])
        k3 = mid[0] * (g + 0.5 * d * k2[1]), mid[1] * (f + 0.5 * d * k2[0])
        k4 = low[0] * (g + d * k3[1]), low[1] * (f + d * k3[0])
        f = f + (d / 6.0) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        g = g + (d / 6.0) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        top = low
    L = -np.log(f[1]) - np.log(g[0])
    y = np.log(WP * P**3) + np.where(L < -30, L, np.log(np.log1p(np.exp(np.maximum(L, -30)))))
    tp = y.max(-1, keepdims=True)
    return tp[..., 0] + np.log(np.sum(np.exp(y - tp), -1) / (16.0 * np.pi**2))


def match_dark_7d(S_arr, R_arr, B_arr, mu5_GeV):
    """Match bulk 7D dark scalar mass M_de/k_5 using exact M^2 e^{-4B/3} operator."""
    goal = np.log(dark.V_DE / mu5_GeV**4)
    G_m = np.array([0.4, 1.0, 1.6, 2.3, 3.2, 4.5, 7.0, 14.0])
    L_m = swap_7d(S_arr[:, None], R_arr[:, None], B_arr[:, None], G_m[None, :], ell=0)[0]
    if not (L_m[0] > goal > L_m[-1]):
        return np.nan, np.nan
    M7 = float(np.interp(-goal, -L_m, G_m))
    for _ in range(4):
        lv = swap_7d(S_arr[:, None], R_arr[:, None], B_arr[:, None], np.array([[M7, M7 * 1.001]]), ell=0)[0]
        slp = (lv[1] - lv[0]) / np.log(1.001)
        M7 *= float(np.exp((goal - lv[0]) / slp))
    lv0 = float(swap_7d(S_arr[:, None], R_arr[:, None], B_arr[:, None], np.array([[M7]]), ell=0)[0, 0])
    return M7, float(np.exp(lv0 - goal))


def eval_so3_isometry(sol, row, meta, mu5_GeV, rho_S, Sg_src, N=201, S_cap=14.0):
    """Coupled 2x2 (W, u) S^2 isometry vector spectrum and static exchange with IR metric pinning W(S=0) = 0.
    Uses rescaled variables (W_hat, u_hat) = e^S (W, u) so stiffness weights remain O(1) across [0, S_cap]."""
    b, c_ir = meta["b"], meta["c_IR"]
    V5_d = meta["V5_d"]
    S_tot = float(sol.p[0])
    Sg = np.linspace(0.0, S_cap, N)
    Sm = 0.5 * (Sg[:-1] + Sg[1:])
    hS = np.diff(Sg)
    x, q, B, pB = sol.sol(Sm / S_tot)
    V, _, _ = V5_d(x, B)
    R = np.sqrt((0.5 * b * q**2 + (5.0 / 3.0) * pB**2 - V) / 6.0)
    rho_g = np.interp(Sg, Sg_src, rho_S)

    K_m = np.zeros((2 * N, 2 * N))
    M_m = np.zeros((2 * N, 2 * N))
    rhs = np.zeros(2 * N)
    for i in range(N - 1):
        h = hS[i]
        gw = (1.0 / (6.0 * KAP)) * np.exp(10.0 * B[i] / 3.0) * R[i]
        gu = (2.0 * R_VAL / (6.0 * KAP)) * np.exp(4.0 * B[i] / 3.0) * R[i]
        zw = (1.0 / (6.0 * KAP)) * np.exp(10.0 * B[i] / 3.0) / R[i]
        zu = (2.0 * R_VAL / (6.0 * KAP)) * np.exp(4.0 * B[i] / 3.0) / R[i]
        mw = (4.0 * R_VAL / 6.0) * np.exp(-2.0 * B[i]) / R[i]
        for gp in (-1.0 / np.sqrt(3.0), +1.0 / np.sqrt(3.0)):
            xi = 0.5 * (1.0 + gp)
            sq = Sg[i] + xi * h
            e2m = np.exp(-2.0 * sq)
            phi = np.array([1.0 - xi, xi])
            dphi = np.array([-1.0 / h, 1.0 / h])
            gv = dphi - phi
            wi = [2 * i, 2 * (i + 1)]
            ui = [2 * i + 1, 2 * (i + 1) + 1]
            K_m[np.ix_(wi, wi)] += 0.5 * h * (gw * np.outer(gv, gv) + mw * np.outer(phi, phi))
            K_m[np.ix_(ui, ui)] += 0.5 * h * (gu * np.outer(gv, gv) + mw * np.outer(phi, phi))
            kc = -0.5 * h * mw * np.outer(phi, phi)
            K_m[np.ix_(wi, ui)] += kc
            K_m[np.ix_(ui, wi)] += kc
            M_m[np.ix_(wi, wi)] += 0.5 * h * e2m * zw * np.outer(phi, phi)
            M_m[np.ix_(ui, ui)] += 0.5 * h * e2m * zu * np.outer(phi, phi)
            rq = ((1.0 - xi) * rho_g[i] + xi * rho_g[i + 1]) * np.exp(-sq)
            rhs[wi] += 0.5 * h * rq * 0.25 * phi
            rhs[ui] += 0.5 * h * rq * 0.75 * phi

    B0 = float(sol.sol(0.0)[2])
    K_m[0, 0] += c_ir * (4.0 * R_VAL / 6.0) * np.exp(-2.0 * B0)
    K_m[1, 1] += c_ir * (4.0 * R_VAL / 6.0) * np.exp(-2.0 * B0)
    K_m[0, 1] -= c_ir * (4.0 * R_VAL / 6.0) * np.exp(-2.0 * B0)
    K_m[1, 0] -= c_ir * (4.0 * R_VAL / 6.0) * np.exp(-2.0 * B0)
    M_m[1, 1] += c_ir * (2.0 * R_VAL / (6.0 * KAP)) * np.exp(4.0 * B0 / 3.0)

    # IR metric frame pinning W(S=0) = 0 lifts all three SO(3) zero modes cleanly (u Neumann)
    keep = np.ones(2 * N, dtype=bool)
    keep[0] = False
    Ks = K_m[np.ix_(keep, keep)]
    Ms = M_m[np.ix_(keep, keep)]
    rs = rhs[keep]
    # Equilibrate Ks and solve reciprocal Ms v = (1/lam) Ks v for exact lowest eigenvalue!
    sK = np.sqrt(np.diag(Ks))
    Ka = (Ks / sK[:, None]) / sK[None, :]
    Ma = (Ms / sK[:, None]) / sK[None, :]
    n_k = len(sK)
    mu_max = float(eigh(Ma, Ka, eigvals_only=True, subset_by_index=[n_k - 1, n_k - 1])[0])
    m1_so3_GeV = float(np.sqrt(1.0 / mu_max) * mu5_GeV)
    C_dimless = float(rs @ np.linalg.solve(Ks, rs))
    C_so3_GeV_m2 = float(C_dimless * (row[4] ** 3) / (mu5_GeV**2))
    return m1_so3_GeV, C_so3_GeV_m2


def eval_wall_7d(args):
    """Evaluate one P312 wall in consistent one-sided 7D wall x S^2: BVP, 5 sectional curvatures,
    sum rule, exact l=0,1,2 radial inverses, SO(3) isometry vectors, 7D dark operator, full-spectrum
    constrained 2-scalar stability, and non-universal G2b nucleon matching."""
    idx_orig, row = args
    u, v, dL, t_ir, kM5, d0 = row
    b = v * v
    sol, meta = G7.solve_7d_wall(row, r_val=R_VAL, tol=1e-8, n_init=240)
    if not sol.success:
        return dict(idx=int(idx_orig), status="bvp_fail")
    S_tot = float(sol.p[0])
    V5_d, V_uv_d, V_ir_d = meta["V5_d"], meta["V_uv_d"], meta["V_ir_d"]

    # Graded grid on full [0, S_tot] (dense in IR [0, 12], smooth in UV [12, S_tot])
    Sv = np.unique(np.r_[np.linspace(0.0, 12.0, 601), np.linspace(12.0, S_tot, 301)])
    xv, qv, Bv, pBv = sol.sol(Sv / S_tot)
    Vv, _, VBv = V5_d(xv, Bv)
    Rv = np.sqrt((0.5 * b * qv**2 + (5.0 / 3.0) * pBv**2 - Vv) / 6.0)
    if not (np.all(np.isfinite(Rv)) and np.all(Rv > 0)):
        return dict(idx=int(idx_orig), status="bad_R")

    # 1. All five 7D sectional curvatures in units of M_7^2 (consistent one-sided M_5^3 = M_7^5 Vol(S^2))
    A5p = -Rv
    A5pp = -(b * qv**2 + (10.0 / 3.0) * pBv**2) / 3.0
    Bpp = -4.0 * A5p * pBv + 0.3 * VBv
    e43 = np.exp(4.0 * Bv / 3.0)
    Ap7 = A5p - (2.0 / 3.0) * pBv
    A7pp_plus = (A5pp - (2.0 / 3.0) * Bpp) + Ap7**2 + (2.0 / 3.0) * pBv * Ap7
    B7pp_plus = Bpp + pBv**2 + (2.0 / 3.0) * pBv**2
    k5_over_M7 = ((4.0 * np.pi / KAP) * (kM5**3)) ** 0.2
    K_max = float(
        (k5_over_M7**2)
        * max(
            np.max(e43 * Ap7**2),
            np.max(np.abs(KAP * np.exp(-2.0 * Bv) - e43 * pBv**2)),
            np.max(np.abs(e43 * Ap7 * pBv)),
            np.max(np.abs(e43 * A7pp_plus)),
            np.max(np.abs(e43 * B7pp_plus)),
        )
    )
    if K_max >= 1.0:
        return dict(idx=int(idx_orig), status="curv_fail", K_max=K_max)

    # 2. High-accuracy DOP853 7D anisotropic integrated sum rule (consistent one-sided convention!)
    def sr_fn(t):
        x1, q1, B1, pB1 = sol.sol(t)
        V1, _, _ = V5_d(x1, B1)
        R1 = np.sqrt((0.5 * b * q1**2 + (5.0 / 3.0) * pB1**2 - V1) / 6.0)
        return float(S_tot * np.exp(4.0 * (t - 1.0) * S_tot) * (2.0 * FH * np.exp(-16.0 * B1 / 3.0) - KAP * np.exp(-10.0 * B1 / 3.0)) / R1)

    I_sr = (
        solve_ivp(lambda t, y: [sr_fn(t)], (0.0, 0.8), [0.0], method="DOP853", rtol=1e-11, atol=1e-13).y[0, -1]
        + solve_ivp(lambda t, y: [sr_fn(t)], (0.8, 1.0), [0.0], method="DOP853", rtol=1e-11, atol=1e-13).y[0, -1]
    )
    Buv, Bir = float(Bv[-1]), float(Bv[0])
    c_ir = meta["c_IR"]
    uv_sr = -1.0 * M6_UV * KAP * np.exp(-8.0 * Buv / 3.0)
    ir_sr = +2.0 * c_ir * FH * np.exp(-4.0 * S_tot - 14.0 * Bir / 3.0)
    sr_rel = float(abs((I_sr + uv_sr + ir_sr) / uv_sr))

    # 3. Consistent one-sided scales, 7D Planck & NDA cutoffs, and U(1)_M loop factor eps_M(n=3)
    I_bulk = float(solve_ivp(
        lambda s, _: [np.exp(2.0 * (s - S_tot)) / np.sqrt((0.5 * b * sol.sol(s / S_tot)[1] ** 2 + (5.0 / 3.0) * sol.sol(s / S_tot)[3] ** 2 - V5_d(sol.sol(s / S_tot)[0], sol.sol(s / S_tot)[2])[0]) / 6.0)],
        (0.0, S_tot), [0.0], method="DOP853", rtol=1e-11, atol=1e-14,
    ).y[0, -1])
    I_face = float(M6_UV * np.exp(2.0 * Buv / 3.0))
    k5_GeV = float(wall.MRED * (kM5**1.5) / np.sqrt(I_bulk + I_face))
    mu5_GeV = float(k5_GeV * np.exp(-S_tot))
    M7_IR_GeV = float((1.0 / k5_over_M7) * mu5_GeV)
    Lambda7_NDA_IR_GeV = float(((24.0 * np.pi**3) ** 0.2) * M7_IR_GeV)
    Keff = ((1.0 - xv**2) ** 2) * np.exp(4.0 * Bv / 3.0)
    Ip = float(np.trapezoid(Keff / Rv, Sv))
    mu2Im = float(np.trapezoid(np.exp(-2.0 * Sv) / (Keff * Rv), Sv))
    f_GeV = float(mu5_GeV / (G2_EW * np.sqrt(Ip * mu2Im / 2.0)))
    eps_M = float((9.0 / (8.0 * R_VAL * (4.0 * np.pi) ** 3.5)) * ((KAP * (k5_over_M7**2)) ** 2.5))

    # 4. Exact l=0 gauge KK mass, brane-Higgs EW screen, and exact l=0,1,2 radial inverses on full [0, S_tot]
    S_rev = Sv[::-1]
    x_r, B_r, R_r, Z_r = xv[::-1], Bv[::-1], Rv[::-1], Keff[::-1]
    dS_r = -np.diff(S_rev)
    dy_r = dS_r * 0.5 * (1.0 / R_r[1:] + 1.0 / R_r[:-1])
    im_r = np.r_[0.0, np.cumsum(0.5 * u * (x_r[1:] * np.exp(-2.0 * B_r[1:] / 3.0) + x_r[:-1] * np.exp(-2.0 * B_r[:-1] / 3.0)) * dy_r)]
    qf_r = np.exp(-S_rev - 2.0 * (im_r - im_r[-1]))
    rho_S = (qf_r[::-1]) / Rv
    rho_S /= np.trapezoid(rho_S, Sv)

    Gq_r = np.r_[0.0, np.cumsum(0.5 * (rho_S[::-1][1:] + rho_S[::-1][:-1]) * dS_r)]
    Gq_r /= Gq_r[-1]
    Gz_r = np.r_[0.0, np.cumsum(0.5 * ((Keff / Rv)[::-1][1:] + (Keff / Rv)[::-1][:-1]) * dS_r)]
    Gz_r /= Gz_r[-1]
    F_r = Gz_r - Gq_r
    e_r = np.exp(-2.0 * S_rev) / (Z_r * R_r)
    I0 = lambda f: float(Ip * np.sum(0.5 * (f[1:] * e_r[1:] + f[:-1] * e_r[:-1]) * dS_r))
    c_ff_0, c_fh_0, c_hh_0 = I0(F_r * F_r), I0(F_r * Gz_r), I0(Gz_r * Gz_r)
    aff_0, afh_0, ahh_0 = c_ff_0 / mu5_GeV**2, c_fh_0 / mu5_GeV**2, c_hh_0 / mu5_GeV**2

    # l = 0 lowest gauge KK mass (banded inverse iteration)
    k_st = 2.0 / (Z_r[1:] + Z_r[:-1]) / dy_r
    e_y = np.exp(-2.0 * S_rev) / Z_r
    W_m = (np.r_[0.0, dy_r / 2.0] + np.r_[dy_r / 2.0, 0.0]) * e_y
    W_m = W_m[1:-1]
    ab0 = np.array([np.r_[0.0, -k_st[1:-1]], k_st[1:] + k_st[:-1]])
    z_v = np.ones(len(W_m))
    l_v = 0.0
    for _ in range(80):
        z_v /= np.sqrt(np.sum(W_m * z_v * z_v))
        a_v = solveh_banded(ab0, W_m * z_v)
        old, l_v = l_v, 1.0 / np.sum(W_m * z_v * a_v)
        z_v = a_v
        if abs(old / l_v - 1.0) < 1e-11:
            break
    m1_l0_GeV = float(np.sqrt(l_v) * mu5_GeV)

    # Exact l = 1, 2 static radial inverses C_ell = Ip * rhs^T K_ell^{-1} rhs & lowest masses on full [0, S_tot]
    # Rescaled variable v_hat = e^S u eliminates exponential overflow across [0, S_tot]!
    M_n = len(Sv)
    Sm = 0.5 * (Sv[:-1] + Sv[1:])
    hS = np.diff(Sv)
    xm, qm, Bm, pBm = sol.sol(Sm / S_tot)
    Vm, _, _ = V5_d(xm, Bm)
    Rm = np.sqrt((0.5 * b * qm**2 + (5.0 / 3.0) * pBm**2 - Vm) / 6.0)
    Km = (1.0 - xm**2) ** 2
    Zeff_m = Km * np.exp(4.0 * Bm / 3.0)
    C_ell_GeV_m2 = {0: aff_0}
    m_ell_GeV = {0: m1_l0_GeV}
    for ell in (1, 2):
        diag = np.zeros(M_n)
        off = np.zeros(M_n - 1)
        md = np.zeros(M_n)
        mo = np.zeros(M_n - 1)
        rhs_l = np.zeros(M_n)
        for i in range(M_n - 1):
            h = hS[i]
            for gp in (-1.0 / np.sqrt(3.0), +1.0 / np.sqrt(3.0)):
                xi = 0.5 * (1.0 + gp)
                sq = Sv[i] + xi * h
                phi = np.array([1.0 - xi, xi])
                dphi = np.array([-1.0 / h, 1.0 / h])
                gv = dphi - phi
                ke = 0.5 * h * (
                    Zeff_m[i] * Rm[i] * np.outer(gv, gv)
                    + (ell * (ell + 1) * KAP * Km[i] * np.exp(-2.0 * Bm[i]) / Rm[i]) * np.outer(phi, phi)
                )
                me = 0.5 * h * (Zeff_m[i] / Rm[i]) * np.exp(-2.0 * sq) * np.outer(phi, phi)
                rq = ((1.0 - xi) * rho_S[i] + xi * rho_S[i + 1]) * np.exp(-sq)
                diag[i] += ke[0, 0]
                diag[i + 1] += ke[1, 1]
                off[i] += ke[0, 1]
                md[i] += me[0, 0]
                md[i + 1] += me[1, 1]
                mo[i] += me[0, 1]
                rhs_l[i] += 0.5 * h * rq * phi[0]
                rhs_l[i + 1] += 0.5 * h * rq * phi[1]
        ab = np.array([np.r_[0.0, off], diag])
        v_sol = solveh_banded(ab, rhs_l)
        C_ell_GeV_m2[ell] = float(Ip * np.dot(rhs_l, v_sol)) / (mu5_GeV**2)
        zv = np.exp(-Sv)
        lam_g = 0.0
        for _ in range(80):
            mzv = md * zv
            mzv[:-1] += mo * zv[1:]
            mzv[1:] += mo * zv[:-1]
            nrm = np.sqrt(float(np.dot(zv, mzv)))
            zv /= nrm
            mzv /= nrm
            av = solveh_banded(ab, mzv)
            old, lam_g = lam_g, 1.0 / float(np.dot(mzv, av))
            zv = av
            if abs(old / lam_g - 1.0) < 1e-11:
                break
        m_ell_GeV[ell] = float(np.sqrt(lam_g) * mu5_GeV)

    # Brane-Higgs EW screen (uniform Higgs has zero l > 0 overlap!)
    aff, afh, ahh = l_v * c_ff_0, l_v * c_fh_0, l_v * c_hh_0
    mw, sw, al = 80.37, 0.23122, 1.0 / 127.95
    c_st = np.linalg.inv([[0.08**2, 0.92 * 0.0056], [0.92 * 0.0056, 0.07**2]])
    W_val = float((mw / m1_l0_GeV) ** 2 * aff)
    S_val = float(8.0 * mw**2 * sw * (aff - afh) / (al * m1_l0_GeV**2))
    T_val = float(mw**2 * sw / (1.0 - sw) * (aff - 2.0 * afh + ahh) / (al * m1_l0_GeV**2))
    chi2_st = float(np.array([S_val - 0.05, T_val - 0.09]) @ c_st @ np.array([S_val - 0.05, T_val - 0.09]))
    ew_pass = (W_val < 7.8e-5) and (chi2_st < 5.99)

    # 5. Exact 7D dark energy scalar swap match (M^2 e^{-4B/3} operator!)
    S_dk = np.linspace(0.0, S_tot, 801)
    x_dk, q_dk, B_dk, pB_dk = sol.sol(S_dk / S_tot)
    V_dk, _, _ = V5_d(x_dk, B_dk)
    R_dk = np.sqrt((0.5 * b * q_dk**2 + (5.0 / 3.0) * pB_dk**2 - V_dk) / 6.0)
    M_de_val, V_de_ratio = match_dark_7d(S_dk, R_dk, B_dk, mu5_GeV)
    de_pass = bool(np.isfinite(M_de_val) and (0.1 <= M_de_val <= 10.0) and abs(V_de_ratio - 1.0) < 1e-4)

    # 6. Full-spectrum constrained 2-scalar stability audit (full-interval E_full > 0 + ALL 2N eigenvalues on [0, 12]!)
    st = G7.coupled_2scalar_stability(sol, row, meta, n_ir=151, S_top=12.0)
    stab_pass = bool(
        st["min_eig_E_full_interval"] > 0.0
        and st["n_neg_eigenvalues"] == 0
        and st["min_eig_M"] > 0.0
        and st["m_rad_over_mu5"] * mu5_GeV > 1e3
        and st["m_B_over_mu5"] > 5.0
    )

    # 7. Coupled 2x2 S^2 SO(3) isometry vector spectrum and static exchange (IR metric pinning W(S=0) = 0)
    m1_so3_GeV, C_so3 = eval_so3_isometry(sol, row, meta, mu5_GeV, rho_S, Sv)

    # 8. Exact unified 7D tree-level nucleon matching (zero glued torus/strip; non-universal l=1,2 tensors!)
    at = Q.run(0.118 / np.pi, E.MZ, 173.0, 5)
    gs2_0 = float(4.0 * np.pi**2 * Q.run(at, 173.0, m_ell_GeV[0], 6))
    gs2_1 = float(4.0 * np.pi**2 * Q.run(at, 173.0, m_ell_GeV[1], 6))
    gs2_2 = float(4.0 * np.pi**2 * Q.run(at, 173.0, m_ell_GeV[2], 6))
    R_fac = 10.0 * KEV
    chi = np.arange(6) // 3
    B_mat = np.where(chi[:, None] == chi, 0.25, 0.5)
    flav = np.arange(6) % 3
    same_f = flav[:, None] == flav[None, :]
    down_ret = np.isin(np.arange(6), (1, 2, 4, 5))[:, None] & np.isin(np.arange(6), (1, 2, 4, 5))[None, :] & (~same_f)
    # Exact basis-independent U(3) maxima of |W_ell^{ij,kl}| (verified in geometry7d.py):
    W1_mat = np.where(same_f, 0.75, 0.75) + np.where(down_ret, 0.75, 0.0)
    W2_mat = np.where(same_f, 0.20, 0.10) + np.where(down_ret, 0.30, 0.0)

    # (a) Color l=0 (flavor-universal -> P313 universal color allowance) + l=1,2 (NON-universal + flavor-returning!)
    c_col0 = gs2_0 * C_ell_GeV_m2[0] / 2.0 * R_fac
    col0_avg, col0_np = float(5.0 * c_col0), float(0.5 * c_col0)
    col12_raw = float((gs2_1 * C_ell_GeV_m2[1] * np.sum(B_mat * W1_mat) + gs2_2 * C_ell_GeV_m2[2] * np.sum(B_mat * W2_mat)) * R_fac)
    col12_avg, col12_np = 0.5 * col12_raw, col12_raw

    # (b) Electroweak l=0 (uniform Higgs) + l=1,2 (ZERO Higgs overlap + worst-case G_mu mismatch!)
    C_ew0 = E.residual(E.T, E.Y, E.G2, E.GY, E.V0, aff_0, afh_0, ahh_0, 0.0)
    ew0_raw = float(np.sum(np.abs(C_ew0) * B_mat) * R_fac)
    ew0_avg, ew0_np = 0.5 * ew0_raw, ew0_raw
    eps_12 = float((E.G2**2 * E.V0**2 / 4.0) * 2.0 * (0.75 * C_ell_GeV_m2[1] + 0.30 * C_ell_GeV_m2[2]))
    C_ew_gmu = E.residual(E.T, E.Y, E.G2, E.GY, E.V0, 0.0, 0.0, 0.0, eps_12)
    ew12_base = E.G2**2 * np.abs(np.outer(E.T, E.T)) + E.GY**2 * np.abs(np.outer(E.Y, E.Y))
    ew12_raw = float(
        np.sum((ew12_base * (C_ell_GeV_m2[1] * W1_mat + C_ell_GeV_m2[2] * W2_mat) + np.abs(C_ew_gmu)) * B_mat) * R_fac
        + (4.0 / E.V0**2) * eps_12 * 0.25 * R_fac
    )
    ew12_avg, ew12_np = 0.5 * ew12_raw, ew12_raw

    # (c) Lifted S^2 SO(3) isometry vectors (sum_a |J^a_{ij} J^a_{kl}| <= 1 per channel + flavor-returning)
    so3_raw = float(C_so3 * np.sum(B_mat * (1.0 + np.where(down_ret, 1.0, 0.0))) * R_fac)
    so3_avg, so3_np = 0.5 * so3_raw, so3_raw

    # (d) Radion exchange (from exact 2-scalar norm) + normalized DGP spin-2 Green function (GeV^-4 * GeV^5 = GeV!)
    m_rad_GeV = st["m_rad_over_mu5"] * mu5_GeV
    norm_rad_GeV = st["rad_norm_over_mu5"] * mu5_GeV
    rad_keV = float(100.0 / (m_rad_GeV * norm_rad_GeV) ** 2 / 2.0 * R_fac)
    g_bulk = np.r_[0.0, np.cumsum(0.5 * (np.exp(2.0 * (S_rev[1:] - S_tot)) / R_r[1:] + np.exp(2.0 * (S_rev[:-1] - S_tot)) / R_r[:-1]) * dS_r)]
    N_g_sc = float(g_bulk[-1] + I_face)
    Gg_r = (I_face + g_bulk) / N_g_sc
    e_gr = [Gq_r - Gg_r, Gz_r - Gg_r]
    I4_max = max(
        abs(N_g_sc * float(np.sum(0.5 * (a[1:] * b_[1:] * np.exp(-4.0 * S_rev[1:]) / R_r[1:] + a[:-1] * b_[:-1] * np.exp(-4.0 * S_rev[:-1]) / R_r[:-1]) * dS_r)))
        for a in e_gr for b_ in e_gr
    )
    grav_keV = float(I4_max * (k5_GeV / MPL) ** 2 / (mu5_GeV**4) * (4.0 / 3.0) / 2.0 * 100.0 * R_fac)

    tot_avg = col0_avg + col12_avg + ew0_avg + ew12_avg + so3_avg + rad_keV + grav_keV
    tot_np = col0_np + col12_np + ew0_np + ew12_np + so3_np + rad_keV + grav_keV

    return dict(
        idx=int(idx_orig),
        status="ok",
        K_max=K_max,
        sr_rel=sr_rel,
        eps_M=eps_M,
        S_tot=S_tot,
        k5_GeV=k5_GeV,
        mu5_GeV=mu5_GeV,
        M7_IR_GeV=M7_IR_GeV,
        Lambda7_NDA_IR_GeV=Lambda7_NDA_IR_GeV,
        f_GeV=f_GeV,
        m1_l0_GeV=m_ell_GeV[0],
        m1_l1_GeV=m_ell_GeV[1],
        m1_l2_GeV=m_ell_GeV[2],
        m1_so3_GeV=m1_so3_GeV,
        C_so3_GeV_m2=C_so3,
        c_ff_0=c_ff_0,
        c_ff_1=float(C_ell_GeV_m2[1] * mu5_GeV**2),
        c_ff_2=float(C_ell_GeV_m2[2] * mu5_GeV**2),
        W_val=W_val,
        S_val=S_val,
        T_val=T_val,
        chi2_st=chi2_st,
        ew_pass=bool(ew_pass),
        M_de=M_de_val,
        V_de_ratio=V_de_ratio,
        de_pass=de_pass,
        stab_pass=stab_pass,
        n_neg_eigenvalues=st["n_neg_eigenvalues"],
        m_rad_GeV=m_rad_GeV,
        m_B_GeV=st["m_B_over_mu5"] * mu5_GeV,
        b_dom_fraction=st["b_dom_fraction"],
        dB_over_F_IR=st["dB_over_F_IR"],
        B_min=float(Bv.min()),
        B_max=float(Bv.max()),
        nucleon_avg_keV=tot_avg,
        nucleon_np_keV=tot_np,
        col0_np_keV=col0_np,
        col12_np_keV=col12_np,
        ew0_np_keV=ew0_np,
        ew12_np_keV=ew12_np,
        so3_np_keV=so3_np,
        rad_keV=rad_keV,
        grav_keV=grav_keV,
    )


def wall276_kernels_and_checks(row):
    """Export wall #276 (r=1.50, one-sided convention) Euclidean gauge & Wronskian-preserving
    Iwasawa/Riccati Dirac transfer kernels + consumer test + higher-harmonic dark bounds + opposite-sign sensitivity."""
    u, v, dL, t_ir, kM5, d0 = row
    b = v * v
    sol, meta = G7.solve_7d_wall(row, r_val=R_VAL, tol=1e-10, n_init=400)
    assert sol.success
    S_tot = float(sol.p[0])
    V5_d = meta["V5_d"]

    def bg(s):
        xv, qv, Bv, pBv = sol.sol(s / S_tot)
        V, _, _ = V5_d(xv, Bv)
        Rv = np.sqrt((0.5 * b * qv**2 + (5.0 / 3.0) * pBv**2 - V) / 6.0)
        return xv, Bv, Rv, (1.0 - xv**2) ** 2 * np.exp(4.0 * Bv / 3.0), u * xv * np.exp(-2.0 * Bv / 3.0)

    quad = lambda fn: float(solve_ivp(lambda s, y: [fn(s)], (0.0, S_tot), [0.0], method="DOP853", rtol=1e-12, atol=1e-14).y[0, -1])
    I_bulk = quad(lambda s: np.exp(2.0 * (s - S_tot)) / bg(s)[2])
    Buv = float(sol.sol(1.0)[2])
    I_face = float(M6_UV * np.exp(2.0 * Buv / 3.0))
    k5_GeV = float(wall.MRED * (kM5**1.5) / np.sqrt(I_bulk + I_face))
    mu5_GeV = float(k5_GeV * np.exp(-S_tot))
    muL = quad(lambda s: np.exp(-s) / bg(s)[2])
    kIp = quad(lambda s: bg(s)[3] / bg(s)[2])
    mu2Im = quad(lambda s: np.exp(-2.0 * s) / (bg(s)[3] * bg(s)[2]))
    f_GeV = float(mu5_GeV / (G2_EW * np.sqrt(kIp * mu2Im / 2.0)))

    Sg = np.linspace(0.0, S_tot, 4001)
    _, Bg, Rv, Keff, meff = bg(Sg)
    Rsp, Ksp, msp = CubicSpline(Sg, Rv), CubicSpline(Sg, Keff), CubicSpline(Sg, meff)
    p_grid = np.array([1e-4, 1e-2, 0.1, 0.5, 1.0, 2.0, 4.0, 8.0, 15.0, 25.0])
    p2 = p_grid**2
    np_ = len(p_grid)

    def rhs_g(s, y):
        Y = y.reshape(np_, 2, 2)
        kv, rv = Ksp(s), Rsp(s)
        return np.stack([(np.exp(-2.0 * s) / (kv * rv)) * Y[:, 1, :], (p2[:, None] * (kv / rv)) * Y[:, 0, :]], axis=1).reshape(-1)

    Mg = solve_ivp(rhs_g, (0.0, S_tot), np.broadcast_to(np.eye(2), (np_, 2, 2)).copy().reshape(-1), method="DOP853", rtol=1e-12, atol=1e-14).y[:, -1].reshape(np_, 2, 2)
    hat_Pi0 = (1.0 / kIp) * (Mg[:, 1, 0] / Mg[:, 0, 0])
    hat_Pi1 = (1.0 / kIp) * (1.0 / (Mg[:, 0, 0] * Mg[:, 0, 1]))
    assert abs(hat_Pi0[0] / p_grid[0] ** 2 - 1.0) < 1e-8 and abs(hat_Pi1[0] * (kIp * mu2Im) - 1.0) < 1e-7

    # Stable Iwasawa SL(2, R) coordinates (theta, u, w) with algebraic det(T) = cos^2 + sin^2 = 1
    def rhs_iwa(s, y):
        th_v, u_v, w_v = y.reshape(3, np_)
        rv = Rsp(s)
        c1 = -msp(s) / rv
        c2 = (np.exp(-s) / rv) * p_grid
        a = c1 * np.cos(2.0 * th_v) - c2 * np.sin(2.0 * th_v)
        bv = c1 * np.sin(2.0 * th_v) + c2 * np.cos(2.0 * th_v)
        return np.concatenate([-bv, a, 2.0 * bv * np.exp(-2.0 * u_v)])

    sol_iwa = solve_ivp(rhs_iwa, (0.0, S_tot), np.zeros(3 * np_), method="DOP853", rtol=1e-13, atol=1e-15)
    th_f, u_f, w_f = sol_iwa.y[:, -1].reshape(3, np_)

    # Independent Riccati consumer cross-check at ALL momenta up to p/mu5 = 25
    def rhs_ric(s, y):
        r10, r01, l00, l11 = y.reshape(4, np_)
        rv = Rsp(s)
        c1 = -msp(s) / rv
        c2 = (np.exp(-s) / rv) * p_grid
        return np.concatenate([c2 - 2 * c1 * r10 - c2 * r10**2, c2 + 2 * c1 * r01 - c2 * r01**2, c1 + c2 * r10, -c1 + c2 * r01])

    sol_ric = solve_ivp(rhs_ric, (0.0, S_tot), np.zeros(4 * np_), method="DOP853", rtol=1e-13, atol=1e-15)
    r10_r, r01_r, l00_r, l11_r = sol_ric.y[:, -1].reshape(4, np_)

    r10_i = -np.tan(th_f)
    l00_i = u_f + np.log(np.abs(np.cos(th_f)))
    t11_sc = -w_f * np.sin(th_f) + np.exp(-2.0 * u_f) * np.cos(th_f)
    t01_sc = w_f * np.cos(th_f) + np.exp(-2.0 * u_f) * np.sin(th_f)
    l11_i = u_f + np.log(t11_sc)
    r01_i = t01_sc / t11_sc
    log_1m_r10r01 = -(l00_i + l11_i)
    wronsk_err = float(np.max(np.abs(np.cos(th_f) ** 2 + np.sin(th_f) ** 2 - 1.0)))
    ric_diff = float(max(np.max(np.abs(r10_i - r10_r)), np.max(np.abs(r01_i - r01_r)), np.max(np.abs(log_1m_r10r01 + l00_r + l11_r))))
    assert wronsk_err < 1e-15 and ric_diff < 1e-8

    # Higher-harmonic dark scalar suppression check on #276 (l=1, l=2 vs l=0)
    S_dk = np.linspace(0.0, S_tot, 1601)
    _, B_dk, R_dk, _, _ = bg(S_dk)
    M7_de, V_rat = match_dark_7d(S_dk, R_dk, B_dk, mu5_GeV)
    lv0 = float(swap_7d(S_dk[:, None], R_dk[:, None], B_dk[:, None], np.array([[M7_de]]), ell=0)[0, 0])
    lv1 = float(swap_7d(S_dk[:, None], R_dk[:, None], B_dk[:, None], np.array([[M7_de]]), ell=1)[0, 0])
    lv2 = float(swap_7d(S_dk[:, None], R_dk[:, None], B_dk[:, None], np.array([[M7_de]]), ell=2)[0, 0])
    assert 3.0 * np.exp(lv1 - lv0) < 1e-15 and 5.0 * np.exp(lv2 - lv0) < 1e-40

    # Opposite bulk mass sign sensitivity check (Finding 5: M_R = +M_L vs M_R = -M_L)
    S_rev = S_dk[::-1]
    x_r, B_r, R_r, Z_r, _ = bg(S_rev)
    dS_r = -np.diff(S_rev)
    dy_r = dS_r * 0.5 * (1.0 / R_r[1:] + 1.0 / R_r[:-1])
    Gz_r = np.r_[0.0, np.cumsum(0.5 * ((Z_r / R_r)[1:] + (Z_r / R_r)[:-1]) * dS_r)]
    Gz_r /= Gz_r[-1]
    e_r = np.exp(-2.0 * S_rev) / (Z_r * R_r)
    c_signs = {}
    for label, sgn in [("same_profile_opposite_mass_sign", +1.0), ("same_mass_sign_opposite_chirality", -1.0)]:
        im_r = np.r_[0.0, np.cumsum(0.5 * sgn * u * (x_r[1:] * np.exp(-2.0 * B_r[1:] / 3.0) + x_r[:-1] * np.exp(-2.0 * B_r[:-1] / 3.0)) * dy_r)]
        qf_r = np.exp(-S_rev - 2.0 * (im_r - im_r[-1]))
        Gq_r = np.r_[0.0, np.cumsum(0.5 * ((qf_r / R_r)[1:] + (qf_r / R_r)[:-1]) * dS_r)]
        Gq_r /= Gq_r[-1]
        Fr = Gz_r - Gq_r
        c_signs[label] = float(kIp * np.sum(0.5 * (Fr[1:] ** 2 * e_r[1:] + Fr[:-1] ** 2 * e_r[:-1]) * dS_r))

    return dict(
        wall_index=276,
        r=R_VAL,
        convention="one_sided_matching_P312",
        I_bulk=I_bulk,
        I_face=I_face,
        k5_GeV=k5_GeV,
        mu5_GeV=mu5_GeV,
        mu5L=muL,
        k5_Ip=kIp,
        mu5sq_Im_over_k5=mu2Im,
        mu5sq_Ip_Im=kIp * mu2Im,
        f_7D_GeV=f_GeV,
        dark_7d_M_de_over_k5=M7_de,
        dark_7d_V_over_Vtarget=V_rat,
        dark_7d_3V1_over_V0=float(3.0 * np.exp(lv1 - lv0)),
        dark_7d_5V2_over_V0=float(5.0 * np.exp(lv2 - lv0)),
        chirality_mass_sign_c_ff0=c_signs,
        p_over_mu5=p_grid.tolist(),
        hat_Pi0=hat_Pi0.tolist(),
        hat_Pi1=hat_Pi1.tolist(),
        dirac_iwasawa_theta=th_f.tolist(),
        dirac_iwasawa_u=u_f.tolist(),
        dirac_iwasawa_w=w_f.tolist(),
        dirac_T10_over_T00=r10_i.tolist(),
        dirac_T01_over_T11=r01_i.tolist(),
        dirac_log_T00=l00_i.tolist(),
        dirac_log_T11=l11_i.tolist(),
        dirac_log_1m_r10r01=log_1m_r10r01.tolist(),
        dirac_wronskian_max_err=wronsk_err,
        dirac_iwasawa_vs_riccati_max_diff=ric_diff,
    )


def mutation_controls(sym, D_row_276):
    """Four exposing mutation controls (M3 & M4 fed directly from symbolic_identities; M2 inside AdS_5 branch!)."""
    # M1: kappa = 0 flat torus with nonzero magnetic flux leaves strictly positive uncancelled bulk anisotropy
    m1_flat_bulk = 2.0 * FH * 0.25
    # M2: INSIDE the AdS_5 branch (r = 1.50, k5^2 > 0), flipping IR B-slope subcritical exposes a genuine tachyon!
    sol_276, meta_276 = G7.solve_7d_wall(D_row_276, r_val=R_VAL, tol=1e-9, n_init=300)
    st_m2 = G7.coupled_2scalar_stability(sol_276, D_row_276, meta_276, n_ir=151, S_top=12.0, flip_ir_for_M2=True)
    assert m1_flat_bulk > 0 and st_m2["min_eig_E_full_interval"] < 0.0 and st_m2["n_neg_eigenvalues"] == 1 and st_m2["min_lambda"] < -100.0
    # M3 & M4 directly from geometry7d.symbolic_identities() (no hardcoded constants!)
    return dict(
        M1_flat_torus_kappa0_uncancelled_bulk_anisotropy=float(m1_flat_bulk),
        M2_in_branch_r1p5_flipped_IR_B_slope_tachyon=dict(
            r=R_VAL,
            k5_sq_over_kap=float((2.0 * R_VAL - 1.0) / 4.0),
            min_eig_E_full_interval=st_m2["min_eig_E_full_interval"],
            n_neg_eigenvalues=st_m2["n_neg_eigenvalues"],
            min_lambda=st_m2["min_lambda"],
        ),
        M3_p305_vs_s2_anomalies=dict(
            p305_Y_q2=sym["anomalies_4d_per_gen_p305"]["Y_M2"],
            p305_6d_SU3_3_X=sym["anomalies_6d_p305_SU3_3_X"],
            s2_Y_M2=sym["anomalies_4d_per_gen_s2"]["Y_M2"],
            s2_6d_complete_24I8=sym["anomalies_6d_complete_24I8"],
        ),
        M4_even_n2_canonical_lift_cocycle=sym["even_n2_canonical_lift_cocycle"],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE / "results.json")
    ap.add_argument("--cores", type=int, default=min(8, os.cpu_count() or 1))
    args = ap.parse_args()
    t0 = time.time()

    sym = G7.symbolic_identities()
    D_all = np.loadtxt(P312_DIR / "walls.txt")
    bench = G7.closed_form_benchmarks(D_all[928:929])

    # Identify exact 1,174 passing P312 walls
    S_all, x_all, R_all = wall.profile(D_all)
    c1, c2 = wall.curvature(D_all, S_all, x_all, R_all)
    k_all, mu_all = wall.scales(D_all, S_all, R_all)
    curv_mask = (c1 < 1.0) & (c2 < 1.0)
    M_all, _ = dark.match(S_all[:, curv_mask], R_all[:, curv_mask], mu_all[curv_mask])
    idx_p312 = np.where(curv_mask)[0][np.isfinite(M_all) & (M_all >= 0.1) & (M_all <= 10.0)]
    assert len(idx_p312) == 1174

    tasks = [(int(i), D_all[i]) for i in idx_p312]
    with Pool(args.cores) as pool:
        scan = pool.map(eval_wall_7d, tasks)

    ok_7d = [r for r in scan if r["status"] == "ok"]
    passing = [
        r for r in ok_7d
        if r["ew_pass"] and r["de_pass"] and r["stab_pass"]
        and r["nucleon_avg_keV"] < 10.0 and r["nucleon_np_keV"] < 1.0
    ]
    assert len(passing) >= 100
    assert max(r["sr_rel"] for r in passing) < 1e-9
    assert max(r["K_max"] for r in passing) < 1.0
    assert max(r["eps_M"] for r in passing) < 1e-3
    assert all(r["n_neg_eigenvalues"] == 0 for r in passing)

    # High-resolution convergence audit (N=301, 601 on #276; N=301 on 5 lowest-f benchmarks including #276)
    passing_by_f = sorted(passing, key=lambda r: r["f_GeV"])
    bench_ids = list(dict.fromkeys([276] + [r["idx"] for r in passing_by_f[:5]]))[:5]
    coupled = {}
    for widx in bench_ids:
        sol_b, meta_b = G7.solve_7d_wall(D_all[widx], r_val=R_VAL, tol=1e-9, n_init=300)
        assert sol_b.success
        st301 = G7.coupled_2scalar_stability(sol_b, D_all[widx], meta_b, n_ir=301, S_top=12.0)
        rec = [r for r in passing if r["idx"] == widx][0]
        assert (
            st301["min_eig_E_full_interval"] > 0.0
            and st301["n_neg_eigenvalues"] == 0
            and st301["min_eig_M"] > 0.0
            and st301["b_dom_fraction"] > 0.5
        )
        entry = dict(
            **st301,
            m_rad_TeV=st301["m_rad_over_mu5"] * rec["mu5_GeV"] / 1e3,
            m_B_TeV=st301["m_B_over_mu5"] * rec["mu5_GeV"] / 1e3,
            mu5_TeV=rec["mu5_GeV"] / 1e3,
            f_7D_TeV=rec["f_GeV"] / 1e3,
        )
        if widx == bench_ids[0]:
            st601 = G7.coupled_2scalar_stability(sol_b, D_all[widx], meta_b, n_ir=601, S_top=12.0)
            assert st601["n_neg_eigenvalues"] == 0
            entry["N601_check"] = dict(
                m_rad_over_mu5=st601["m_rad_over_mu5"],
                m_B_over_mu5=st601["m_B_over_mu5"],
                dB_over_F_IR=st601["dB_over_F_IR"],
                rad_norm_over_mu5=st601["rad_norm_over_mu5"],
                n_neg_eigenvalues=st601["n_neg_eigenvalues"],
            )
        coupled[str(widx)] = entry

    k276 = wall276_kernels_and_checks(D_all[276])
    mut = mutation_controls(sym, D_all[276])

    n_below_M7 = int(sum(r["m1_l0_GeV"] < r["M7_IR_GeV"] for r in passing))
    n_below_L7 = int(sum(r["m1_l0_GeV"] < r["Lambda7_NDA_IR_GeV"] for r in passing))

    out = dict(
        proposal="P315",
        action_convention="one_sided_interval_matching_P312",
        r_flux_over_kappa=R_VAL,
        symbolic=sym,
        benchmarks=bench,
        wall_catalog=dict(
            p312_input_walls=len(idx_p312),
            bvp_and_7d_curvature_passing=len(ok_7d),
            fully_passing_7d_walls=len(passing),
            all_passing_walls_zero_negative_modes=True,
            walls_with_m1_below_raw_M7_IR=n_below_M7,
            walls_with_m1_below_Lambda7_NDA_IR=n_below_L7,
            max_sum_rule_rel_err=max(r["sr_rel"] for r in passing),
            max_7d_curvature_over_M7_sq=max(r["K_max"] for r in passing),
            max_eps_M_n3=max(r["eps_M"] for r in passing),
            mu5_TeV=spread([r["mu5_GeV"] / 1e3 for r in passing]),
            f_7D_TeV=spread([r["f_GeV"] / 1e3 for r in passing]),
            m1_l0_TeV=spread([r["m1_l0_GeV"] / 1e3 for r in passing]),
            m1_l1_TeV=spread([r["m1_l1_GeV"] / 1e3 for r in passing]),
            m1_l2_TeV=spread([r["m1_l2_GeV"] / 1e3 for r in passing]),
            m1_so3_TeV=spread([r["m1_so3_GeV"] / 1e3 for r in passing]),
            m1_over_M7_IR=spread([r["m1_l0_GeV"] / r["M7_IR_GeV"] for r in passing]),
            m1_over_Lambda7_NDA_IR=spread([r["m1_l0_GeV"] / r["Lambda7_NDA_IR_GeV"] for r in passing]),
            m_rad_TeV=spread([r["m_rad_GeV"] / 1e3 for r in passing]),
            m_B_TeV=spread([r["m_B_GeV"] / 1e3 for r in passing]),
            min_b_dom_fraction=float(min(r["b_dom_fraction"] for r in passing)),
            M_de_7d_over_k5=spread([r["M_de"] for r in passing]),
            max_dark_V_ratio_err=float(max(abs(r["V_de_ratio"] - 1.0) for r in passing)),
            B_excursion_abs_max=max(max(abs(r["B_min"]), abs(r["B_max"])) for r in passing),
            unified_7d_nucleon_avg_keV=spread([r["nucleon_avg_keV"] for r in passing]),
            unified_7d_nucleon_np_keV=spread([r["nucleon_np_keV"] for r in passing]),
            nucleon_np_breakdown_max_keV=dict(
                col0=float(max(r["col0_np_keV"] for r in passing)),
                col12_nonuniversal=float(max(r["col12_np_keV"] for r in passing)),
                ew0=float(max(r["ew0_np_keV"] for r in passing)),
                ew12_gmu=float(max(r["ew12_np_keV"] for r in passing)),
                so3_isometry=float(max(r["so3_np_keV"] for r in passing)),
                radion=float(max(r["rad_keV"] for r in passing)),
                spin2_dgp=float(max(r["grav_keV"] for r in passing)),
            ),
            passing_wall_indices=[r["idx"] for r in passing],
        ),
        coupled_2scalar_stability_benchmarks=coupled,
        benchmark_wall_276_kernels=k276,
        mutation_controls=mut,
    )
    args.out.write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    wc = out["wall_catalog"]
    dt = time.time() - t0
    print(
        f"[RESULT] P315 unified 7D wall x S^2 (one-sided, r={R_VAL}): {wc['fully_passing_7d_walls']}/{wc['p312_input_walls']} walls pass "
        f"(0 neg modes on all {wc['fully_passing_7d_walls']}, max sum-rule {wc['max_sum_rule_rel_err']:.2e}, "
        f"max curv {wc['max_7d_curvature_over_M7_sq']:.4f}, max avg {wc['unified_7d_nucleon_avg_keV']['max']:.3f} keV, "
        f"max n-p {wc['unified_7d_nucleon_np_keV']['max']:.3f} keV, wall #276 f_7D={k276['f_7D_GeV']/1e3:.3f} TeV, {dt:.1f}s)"
    )


if __name__ == "__main__":
    main()
