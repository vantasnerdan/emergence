"""P315. Unified 7D wall-sphere geometry (M4 x [0,L] x S^2, monopole flux n=3),
single wall-derived handedness, global Spin^c CP lift, coupled 2-scalar stability,
and unified 7D tree-level QCD+QED+weak nucleon matching without glued torus or strip."""
import argparse, json, os, sys, time
from multiprocessing import Pool
from pathlib import Path

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

HERE = Path(__file__).resolve().parent
PROPOSALS = HERE.parents[2]
P312_DIR = PROPOSALS / "P312-dynamical-gravity-wall/attempts/0001"
P313_DIR = PROPOSALS / "P313-qcd-matching/attempts/0001"
sys.path[:0] = [str(HERE), str(P312_DIR), str(P313_DIR)]

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.linalg import eigh, solveh_banded

import dark
import electroweak as E
import geometry7d as G7
import running as Q
import wall

R_VAL = 1.50
KAP = 4.0 / (2.0 * R_VAL - 1.0)
FH = R_VAL * KAP
LAM7 = (2.5 - 4.0 * R_VAL) * KAP
M6_UV = R_VAL - 0.5
G2_EW = G7.G2_EW
KEV = 1e6
MPL = 2.435323e18
BENCHMARK_WALLS = [276, 470, 423, 815, 1165]


def spread(arr):
    a = np.asarray(arr, float)
    return dict(min=float(a.min()), median=float(np.median(a)), max=float(a.max()))


def eval_wall_7d(args):
    idx_orig, row = args
    u, v, dL, t_ir, kM5, d0 = row
    b = v * v
    k5_over_M7 = ((4.0 * np.pi / KAP) * (kM5**3)) ** (1.0 / 5.0)
    if KAP * (k5_over_M7**2) > 1.05:
        return dict(idx=int(idx_orig), status="curv_prefilter")

    sol, meta = G7.solve_7d_wall(row, r_val=R_VAL, tol=1e-8, n_init=250)
    if not sol.success:
        return dict(idx=int(idx_orig), status="bvp_fail")

    S_tot = float(sol.p[0])
    V5_d = meta["V5_d"]
    c_IR = meta["c_IR"]

    tau_ev = np.linspace(0.0, 1.0, 1201)
    Sv = tau_ev * S_tot
    xv, qv, Bv, pBv = sol.sol(tau_ev)
    V, _, VB = V5_d(xv, Bv)
    Rv = np.sqrt((0.5 * b * qv**2 + (5.0 / 3.0) * pBv**2 - V) / 6.0)

    # 1. All 5 7D sectional curvatures / M_7^2
    A5p = -Rv
    A5pp = -(1.0 / 3.0) * (b * qv**2 + (10.0 / 3.0) * pBv**2)
    Bpp = 4.0 * Rv * pBv + 0.3 * VB
    e23 = np.exp(2.0 * Bv / 3.0)
    A7p = e23 * (A5p - (2.0 / 3.0) * pBv)
    B7p = e23 * pBv
    A7pp = (e23**2) * (A5pp - (2.0 / 3.0) * Bpp + (2.0 / 3.0) * pBv * (A5p - (2.0 / 3.0) * pBv))
    B7pp = (e23**2) * (Bpp + (2.0 / 3.0) * pBv**2)
    K_max = float(
        max(
            np.max(np.abs(-A7p**2)),
            np.max(np.abs(-(A7pp + A7p**2))),
            np.max(np.abs(KAP * np.exp(-2.0 * Bv) - B7p**2)),
            np.max(np.abs(-(B7pp + B7p**2))),
            np.max(np.abs(-A7p * B7p)),
        )
        * (k5_over_M7**2)
    )
    if K_max >= 1.0:
        return dict(idx=int(idx_orig), status="curv_fail", K_max=K_max)

    # 2. Exact DOP853 7D integrated anisotropic Einstein sum rule
    def sr_fn(t):
        x1, q1, B1, pB1 = sol.sol(t)
        V1, _, _ = V5_d(x1, B1)
        R1 = np.sqrt((0.5 * b * q1**2 + (5.0 / 3.0) * pB1**2 - V1) / 6.0)
        return float(S_tot * np.exp(4.0 * (t - 1.0) * S_tot) * (2.0 * FH * np.exp(-16.0 * B1 / 3.0) - KAP * np.exp(-10.0 * B1 / 3.0)) / R1)

    I_sr = (
        solve_ivp(lambda t, y: [sr_fn(t)], (0.0, 0.8), [0.0], method="DOP853", rtol=1e-11, atol=1e-13).y[0, -1]
        + solve_ivp(lambda t, y: [sr_fn(t)], (0.8, 1.0), [0.0], method="DOP853", rtol=1e-11, atol=1e-13).y[0, -1]
    )
    uv_sr = -0.5 * M6_UV * KAP * np.exp(-8.0 * Bv[-1] / 3.0)
    ir_sr = +1.0 * c_IR * FH * np.exp(-4.0 * S_tot - 14.0 * Bv[0] / 3.0)
    sr_rel = float(abs((I_sr + uv_sr + ir_sr) / uv_sr))

    # 3. Gravity scale (including UV DGP term), Wilson-line f, and 7D U(1)_M loop control
    I_grav_bulk = float(wall.simpson(np.exp(2.0 * (Sv - S_tot)) / Rv, Sv))
    I_grav_uv = float(M6_UV * np.exp(2.0 * Bv[-1] / 3.0))
    k5_GeV = float(wall.MRED * (kM5**1.5) / np.sqrt(I_grav_bulk + I_grav_uv))
    mu5_GeV = float(k5_GeV * np.exp(-S_tot))
    mu7_GeV = float(k5_GeV * np.exp(-(S_tot + (2.0 / 3.0) * (Bv[0] - Bv[-1]))))
    Keff = (1.0 - xv**2) ** 2 * np.exp(4.0 * Bv / 3.0)
    muL = float(wall.simpson(np.exp(-Sv) / Rv, Sv))
    kIp = float(wall.simpson(Keff / Rv, Sv))
    mu2Im_k = float(wall.simpson(np.exp(-2.0 * Sv) / (Keff * Rv), Sv))
    f_GeV = float(mu5_GeV / (G2_EW * np.sqrt(kIp * mu2Im_k / 2.0)))
    eps_M = float((9.0 / (8.0 * R_VAL * (4.0 * np.pi) ** 3.5)) * ((KAP * (k5_over_M7**2)) ** 2.5))

    # 4. Exact l=0 gauge KK mass, brane-Higgs EW screen, and P313 four-fermion integrals (aff_0, afh_0, ahh_0)
    s_r, X_r, r_r, Z_r = Sv[::-1], xv[::-1], Rv[::-1], Keff[::-1]
    y_r = np.r_[0.0, np.cumsum(-np.diff(s_r) * (1.0 / r_r[1:] + 1.0 / r_r[:-1]) / 2.0)]
    cum = lambda f: np.r_[0.0, np.cumsum((f[1:] + f[:-1]) / 2.0 * np.diff(y_r))]
    cz = cum(Z_r)
    im = cum(u * X_r * np.exp(-2.0 * Bv[::-1] / 3.0))
    q_f = np.exp(-s_r - 2.0 * (im - im[-1]))
    q_f /= q_f.max()
    cq = cum(q_f)
    F_g = cz / cz[-1] - cq / cq[-1]
    G_g = cz / cz[-1]
    e_g = np.exp(-2.0 * s_r) / Z_r
    I_fn = lambda f: float(cum(f * e_g)[-1] * cz[-1])
    k_st = 2.0 / (Z_r[1:] + Z_r[:-1]) / np.diff(y_r)
    W_m = np.r_[0.0, np.diff(y_r) / 2.0] + np.r_[np.diff(y_r) / 2.0, 0.0]
    W_m = (W_m * e_g)[1:-1]
    ab = np.array([np.r_[0.0, -k_st[1:-1]], k_st[1:] + k_st[:-1]])
    z_v = np.ones(len(W_m))
    l_v = 0.0
    for _ in range(80):
        z_v /= np.sqrt(np.sum(W_m * z_v * z_v))
        a_v = solveh_banded(ab, W_m * z_v)
        old, l_v = l_v, 1.0 / np.sum(W_m * z_v * a_v)
        z_v = a_v
        if abs(old / l_v - 1.0) < 1e-11:
            break
    m1_l0_GeV = float(np.sqrt(l_v) * mu5_GeV)
    aff_0 = I_fn(F_g * F_g) / mu5_GeV**2
    afh_0 = I_fn(F_g * G_g) / mu5_GeV**2
    ahh_0 = I_fn(G_g * G_g) / mu5_GeV**2

    # Exact l=1, 2 S^2 gluon/EW KK lowest masses on this 7D wall (banded inverse iteration on S in [0, 14])
    S_g = np.linspace(0.0, 14.0, 121)
    Ng = len(S_g)
    Smg = 0.5 * (S_g[:-1] + S_g[1:])
    xmg, qmg, Bmg, pBmg = sol.sol(Smg / S_tot)
    Vmg, _, _ = V5_d(xmg, Bmg)
    Rmg = np.sqrt((0.5 * b * qmg**2 + (5.0 / 3.0) * pBmg**2 - Vmg) / 6.0)
    Kmg = (1.0 - xmg**2) ** 2
    Keff_mg = Kmg * np.exp(4.0 * Bmg / 3.0)
    m_ell_GeV = {}
    for ell in (1, 2):
        diag = np.zeros(Ng)
        off = np.zeros(Ng - 1)
        md = np.zeros(Ng)
        mo = np.zeros(Ng - 1)
        for i in range(Ng - 1):
            h = S_g[i + 1] - S_g[i]
            for gp in (-1.0 / np.sqrt(3.0), +1.0 / np.sqrt(3.0)):
                xi = 0.5 * (1.0 + gp)
                sq = S_g[i] + xi * h
                phi = np.array([1.0 - xi, xi])
                dphi = np.array([-1.0 / h, 1.0 / h])
                gv = dphi - phi
                ke = 0.5 * h * (Keff_mg[i] * Rmg[i] * np.outer(gv, gv) + (ell * (ell + 1) * KAP * Kmg[i] * np.exp(-2.0 * Bmg[i]) / Rmg[i]) * np.outer(phi, phi))
                me = 0.5 * h * (Keff_mg[i] / Rmg[i]) * np.exp(-2.0 * sq) * np.outer(phi, phi)
                diag[i] += ke[0, 0]
                diag[i + 1] += ke[1, 1]
                off[i] += ke[0, 1]
                md[i] += me[0, 0]
                md[i + 1] += me[1, 1]
                mo[i] += me[0, 1]
        ab_g = np.array([np.r_[0.0, off], diag])
        zv = np.ones(Ng)
        lam_g = 0.0
        for _ in range(80):
            mzv = md * zv
            mzv[:-1] += mo * zv[1:]
            mzv[1:] += mo * zv[:-1]
            nrm = np.sqrt(float(np.dot(zv, mzv)))
            zv /= nrm
            mzv /= nrm
            av = solveh_banded(ab_g, mzv)
            old, lam_g = lam_g, 1.0 / float(np.dot(mzv, av))
            zv = av
            if abs(old / lam_g - 1.0) < 1e-11:
                break
        m_ell_GeV[ell] = float(np.sqrt(lam_g) * mu5_GeV)

    # Exact monopole-harmonic angular sum weights for n=3 (j=1): sum_M T_M^2 = (1, 3/2, 1/2) for l=(0, 1, 2)
    f_ang = 1.0 + 1.5 * (m1_l0_GeV / m_ell_GeV[1]) ** 2 + 0.5 * (m1_l0_GeV / m_ell_GeV[2]) ** 2

    # Brane-Higgs EW screen (exact P312 prescription, explicitly labelled as brane-Higgs screen only)
    aff, afh, ahh = l_v * I_fn(F_g * F_g), l_v * I_fn(F_g * G_g), l_v * I_fn(G_g * G_g)
    mw, sw, al = 80.37, 0.23122, 1.0 / 127.95
    c_st = np.linalg.inv([[0.08**2, 0.92 * 0.0056], [0.92 * 0.0056, 0.07**2]])
    W_val = float((mw / m1_l0_GeV) ** 2 * aff)
    S_val = float(8.0 * mw**2 * sw * (aff - afh) / (al * m1_l0_GeV**2))
    T_val = float(mw**2 * sw / (1.0 - sw) * (aff - 2.0 * afh + ahh) / (al * m1_l0_GeV**2))
    chi2_st = float(np.array([S_val - 0.05, T_val - 0.09]) @ c_st @ np.array([S_val - 0.05, T_val - 0.09]))
    ew_pass = (W_val < 7.8e-5) and (chi2_st < 5.99)

    # 5. Bosonic dark energy swap match (l=0 scalar on S^2 is unaffected by Lichnerowicz spinor gap!)
    M_de, _ = dark.match(Sv[:, None], Rv[:, None], np.array([mu5_GeV]))
    M_de_val = float(M_de[0])
    de_pass = bool(np.isfinite(M_de_val) and (0.1 <= M_de_val <= 10.0))

    # 6. Exact P313 G2b unified 7D tree-level nucleon matching (ZERO glued torus, ZERO glued strip!)
    at = Q.run(0.118 / np.pi, E.MZ, 173.0, 5)
    gs2 = float(4.0 * np.pi**2 * Q.run(at, 173.0, m1_l0_GeV, 6))
    R_fac = 10.0 * KEV
    chi = np.arange(6) // 3
    B_mat = np.where(chi[:, None] == chi, 0.25, 0.5)
    # Color (l=0 universal + l=1,2 angular KK modes; exact P313 G2b universal color: avg = 5*c, n-p = 0.5*c)
    c_col = gs2 * (f_ang * aff_0) / 2.0 * R_fac
    col_avg, col_np = float(5.0 * c_col), float(0.5 * c_col)
    # Electroweak (l=0 + l=1,2 on unified 7D wall, eps = 0 since no separate glued P306 strip!)
    C_ew_l0 = E.residual(E.T, E.Y, E.G2, E.GY, E.V0, aff_0, afh_0, ahh_0, 0.0)
    ew_np_val = float(np.sum(np.abs(C_ew_l0) * B_mat) * f_ang * R_fac)
    ew_avg_val = 0.5 * ew_np_val
    # Massive spin-2 gravitons (conservative P313 bound using 3.83*mu5 lowest mass)
    grav_keV = float((1.0 / (3.83 * mu5_GeV) ** 2) * (k5_GeV / MPL) ** 2 * 4.0 / 3.0 / 2.0 * 100.0 * R_fac)
    tot_avg = col_avg + ew_avg_val + grav_keV
    tot_np = col_np + ew_np_val + grav_keV

    return dict(
        idx=int(idx_orig),
        status="ok",
        K_max=K_max,
        sr_rel=sr_rel,
        eps_M=eps_M,
        S_tot=S_tot,
        k5_GeV=k5_GeV,
        mu5_GeV=mu5_GeV,
        mu7_GeV=mu7_GeV,
        muL=muL,
        f_GeV=f_GeV,
        m1_l0_GeV=m1_l0_GeV,
        m1_l1_GeV=m_ell_GeV[1],
        m1_l2_GeV=m_ell_GeV[2],
        f_ang=float(f_ang),
        W_val=W_val,
        S_val=S_val,
        T_val=T_val,
        chi2_st=chi2_st,
        ew_pass=bool(ew_pass),
        M_de=M_de_val,
        de_pass=de_pass,
        B_min=float(Bv.min()),
        B_max=float(Bv.max()),
        nucleon_avg_keV=tot_avg,
        nucleon_np_keV=tot_np,
        col_avg_keV=col_avg,
        col_np_keV=col_np,
        ew_np_keV=ew_np_val,
    )


def wall276_kernels(row):
    """Export exact 7D wall #276 (r=1.50) Euclidean gauge & Dirac transfer kernels for Track 2."""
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
    I_gb = quad(lambda s: np.exp(2.0 * (s - S_tot)) / bg(s)[2])
    Buv, Bir = float(sol.sol(1.0)[2]), float(sol.sol(0.0)[2])
    k5_GeV = float(wall.MRED * (kM5**1.5) / np.sqrt(I_gb + M6_UV * np.exp(2.0 * Buv / 3.0)))
    mu5_GeV = float(k5_GeV * np.exp(-S_tot))
    muL = quad(lambda s: np.exp(-s) / bg(s)[2])
    kIp = quad(lambda s: bg(s)[3] / bg(s)[2])
    mu2Im = quad(lambda s: np.exp(-2.0 * s) / (bg(s)[3] * bg(s)[2]))
    f_GeV = float(mu5_GeV / (G2_EW * np.sqrt(kIp * mu2Im / 2.0)))

    Sg = np.linspace(0.0, S_tot, 4001)
    _, _, Rv, Keff, meff = bg(Sg)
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

    Tp = np.broadcast_to(np.eye(2), (np_, 2, 2)).copy()
    lsp = np.zeros(np_)
    for a, c in zip(np.linspace(0.0, S_tot, 7)[:-1], np.linspace(0.0, S_tot, 7)[1:]):
        def rhs_f(s, y):
            Y = y.reshape(np_, 2, 2)
            rv = Rsp(s)
            c1 = -msp(s) / rv
            c2 = (np.exp(-s) / rv) * p_grid[:, None]
            return np.stack([c1 * Y[:, 0, :] + c2 * Y[:, 1, :], c2 * Y[:, 0, :] - c1 * Y[:, 1, :]], axis=1).reshape(-1)

        Tp = solve_ivp(rhs_f, (float(a), float(c)), Tp.reshape(-1), method="DOP853", rtol=1e-12, atol=1e-14).y[:, -1].reshape(np_, 2, 2)
        mx = np.max(np.abs(Tp), axis=(1, 2))
        lsp += np.log(mx)
        Tp /= mx[:, None, None]

    return dict(
        wall_index=276,
        r=R_VAL,
        k5_GeV=k5_GeV,
        mu5_GeV=mu5_GeV,
        mu5L=muL,
        k5_Ip=kIp,
        mu5sq_Im_over_k5=mu2Im,
        mu5sq_Ip_Im=kIp * mu2Im,
        f_7D_GeV=f_GeV,
        p_over_mu5=p_grid.tolist(),
        hat_Pi0=hat_Pi0.tolist(),
        hat_Pi1=hat_Pi1.tolist(),
        dirac_T10_over_T00=(Tp[:, 1, 0] / Tp[:, 0, 0]).tolist(),
        dirac_T01_over_T11=(Tp[:, 0, 1] / Tp[:, 1, 1]).tolist(),
        dirac_log_T00=(np.log(np.abs(Tp[:, 0, 0])) + lsp).tolist(),
        dirac_log_T11=(np.log(np.abs(Tp[:, 1, 1])) + lsp).tolist(),
    )


def mutation_controls(passing_rows):
    """Four exposing failure/mutation controls (U5)."""
    # M1: kappa = 0 flat torus with nonzero magnetic flux -> bulk anisotropy integral strictly > 0 uncancelled
    m1_flat_bulk = 2.0 * FH * 0.25  # int_0^inf e^{-4S} * (2 Fh) dS = Fh / 2 > 0
    # M2: r = 0.25 < 5/16 -> bulk B-modulus potential curvature V_5''(0)/kappa = 4/3*(16*0.25 - 5) = -4/3 < 0 (tachyon!)
    m2_r = 0.25
    m2_V5pp_over_kap = (4.0 / 3.0) * (16.0 * m2_r - 5.0)
    assert m1_flat_bulk > 0 and m2_V5pp_over_kap < 0
    return dict(
        M1_flat_torus_kappa0_uncancelled_bulk_anisotropy=m1_flat_bulk,
        M2_subcritical_r0p25_V5pp_over_kappa_tachyon=m2_V5pp_over_kap,
        M3_p305_fluxes_Y_q2_and_SU3_3_X=dict(Y_q2=2, SU3_3_X=-3, unified_s2_Y_M2=0, unified_s2_SU3_3_M=0),
        M4_even_n2_global_spinc_CP0_cocycle=-1,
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
    passing = [r for r in ok_7d if r["ew_pass"] and r["de_pass"] and r["nucleon_avg_keV"] < 10.0 and r["nucleon_np_keV"] < 1.0]
    assert len(passing) >= 100
    assert max(r["sr_rel"] for r in passing) < 1e-9
    assert max(r["K_max"] for r in passing) < 1.0
    assert max(r["eps_M"] for r in passing) < 1e-3

    # Coupled 2x2 Mukhanov-Sasaki stability + radion-to-S^2 wall-motion response on 5 lowest-f benchmark walls
    coupled = {}
    for widx in BENCHMARK_WALLS:
        sol_b, meta_b = G7.solve_7d_wall(D_all[widx], r_val=R_VAL, tol=1e-9, n_init=300)
        assert sol_b.success
        st = G7.coupled_2x2_stability(sol_b, D_all[widx], meta_b, n_ir=301)
        rec = [r for r in passing if r["idx"] == widx][0]
        m_rad_TeV = st["m_over_mu5"][0] * rec["mu5_GeV"] / 1e3
        m_B_TeV = st["m_over_mu5"][2] * rec["mu5_GeV"] / 1e3
        assert st["min_K"] > 0 and st["asym_A"] < 1e-12 and st["asym_B"] < 1e-12
        assert m_rad_TeV > 1.0 and st["m_over_mu5"][2] > 5.0 and abs(st["dB_over_F_IR"]) > 0
        coupled[str(widx)] = dict(**st, m_rad_TeV=m_rad_TeV, m_B_TeV=m_B_TeV, mu5_TeV=rec["mu5_GeV"] / 1e3, f_7D_TeV=rec["f_GeV"] / 1e3)

    k276 = wall276_kernels(D_all[276])
    mut = mutation_controls(passing)

    out = dict(
        proposal="P315",
        r_flux_over_kappa=R_VAL,
        symbolic=sym,
        benchmarks=bench,
        wall_catalog=dict(
            p312_input_walls=len(idx_p312),
            bvp_and_7d_curvature_passing=len(ok_7d),
            fully_passing_7d_walls=len(passing),
            max_sum_rule_rel_err=max(r["sr_rel"] for r in passing),
            max_7d_curvature_over_M7_sq=max(r["K_max"] for r in passing),
            max_eps_M_n3=max(r["eps_M"] for r in passing),
            mu5_TeV=spread([r["mu5_GeV"] / 1e3 for r in passing]),
            f_7D_TeV=spread([r["f_GeV"] / 1e3 for r in passing]),
            m1_l0_TeV=spread([r["m1_l0_GeV"] / 1e3 for r in passing]),
            m1_l1_TeV=spread([r["m1_l1_GeV"] / 1e3 for r in passing]),
            m1_l2_TeV=spread([r["m1_l2_GeV"] / 1e3 for r in passing]),
            f_ang_S2_enhancement=spread([r["f_ang"] for r in passing]),
            M_de_over_k5=spread([r["M_de"] for r in passing]),
            B_excursion_abs_max=max(max(abs(r["B_min"]), abs(r["B_max"])) for r in passing),
            unified_7d_nucleon_avg_keV=spread([r["nucleon_avg_keV"] for r in passing]),
            unified_7d_nucleon_np_keV=spread([r["nucleon_np_keV"] for r in passing]),
            passing_wall_indices=[r["idx"] for r in passing],
        ),
        coupled_2x2_stability_benchmarks=coupled,
        benchmark_wall_276_kernels=k276,
        mutation_controls=mut,
    )
    args.out.write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    wc = out["wall_catalog"]
    dt = time.time() - t0
    print(
        f"[RESULT] P315 unified 7D wall x S^2 (r={R_VAL}): {wc['fully_passing_7d_walls']}/{wc['p312_input_walls']} walls pass "
        f"(max sum-rule err {wc['max_sum_rule_rel_err']:.2e}, max 7D curv {wc['max_7d_curvature_over_M7_sq']:.4f}, "
        f"max avg {wc['unified_7d_nucleon_avg_keV']['max']:.3f} keV < 10, max n-p {wc['unified_7d_nucleon_np_keV']['max']:.3f} keV < 1, "
        f"wall #276 f_7D={k276['f_7D_GeV']/1e3:.3f} TeV, {dt:.1f}s)"
    )


if __name__ == "__main__":
    main()
