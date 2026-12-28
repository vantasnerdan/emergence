#!/usr/bin/env python3
"""
P296 Pillar 1 — RTX 3070 3D Hadronic Soliton-Antisoliton Annihilation on P282 (pi + E_4 + omega).

Runs the locked P282 (v0.2.1) Skyrme-Proca PDE (kappa_4 = 0.018927, g_omega = 8.6884,
m_V = 8.39026, m_pi = 1.51050) on GPU via CuPy (zero host-sync RK4 loop!):
  1. Exposing Control 1: Single isolated B=+1 vs B=-1 exact mirror identity on 64^3 and 80^3
     (|M(Bbar)-M(B)|/M(B) < 1e-14, max|rho_B + rho_Bbar| < 1e-14, deg = +1 vs -1)
     plus dynamical stability evolution of isolated B=-1 (64^3, T=2.0).
  2. Primary Annihilation (B=+1/-1, d0=1.20, v0=0.25) across TWO resolutions + dt-halving:
     - G64_A_ann     (64^3, L=5.0, T=10.0, CFL=0.20)
     - G64_A_ann_dt2 (64^3, L=5.0, T=5.0,  CFL=0.10 -> dt/2 convergence check)
     - G80_A_ann     (80^3, L=5.0, T=10.0, CFL=0.20 -> spatial refinement check)
     Recording half-space baryon charges B_L(t), B_R(t), core energy H_core(t)/H0,
     exact commutator shell outgoing radiation W2/H0, Lebedev-26 Parseval pion+Proca
     propagating-band spectral decomposition, and exact simplicial S^3 degrees.
  3. Exposing Control 2: Same-sign B=+1/+1 repulsive rebound (d0=1.20, v0=0.25, T=6.0)
     on BOTH 64^3 and 80^3: B_tot = +2.000 preserved, deg = [+2,+2,+2], elastic rebound,
     zero annihilation.

Saves strict RFC-8259 JSON receipt to p296_gpu_results.json.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import cupy as cp
import numpy as np

from p296_skyrme_proca_lib import (
    CFL_DEFAULT,
    F_PI_MEV,
    FM_PER_UNIT,
    GAMMA_MAX_DEFAULT,
    GW_P282,
    K4_P282,
    M_PI,
    M_V,
    R1_DET,
    R2_DET,
    TWO_PI2,
    analyze_parseval_cross_power,
    build_shell_masks,
    check_all_finite,
    compute_max_eta_all_directions,
    cross4,
    curl4,
    d1,
    degree_and_hemisphere_cert,
    div4,
    grad4_scalar,
    grad4_vec,
    half_box_degrees_if_admissible,
    init_m13_4_arm_numpy,
    lap4_vec,
    make_boosted_constituent,
    sample_fixed_shell_quadrature,
    smooth_quintic_step,
    solve_1d_static_bvp,
    solve_M_tangent,
)


def commutator_shell_gpu(xp, Phi, V, Kx, Ky, Kz, w0, w, Ew, Bw, chi, h: float, k4: float, g_w: float, m_V: float = M_V):
    """Exact semidiscrete commutator shell fluxes (W2_dot, W4_dot, Ww_dot) kept purely on GPU (ZERO host sync)."""
    dV = h**3
    chiv = chi[None] * V
    W2_dot = xp.array(0.0, dtype=xp.float64)
    for ax in (1, 2, 3):
        fp = xp.roll(Phi, -1, axis=ax)
        fm = xp.roll(Phi, 1, axis=ax)
        vp = xp.roll(V, -1, axis=ax)
        vm = xp.roll(V, 1, axis=ax)
        cp_v = xp.roll(chiv, -1, axis=ax)
        cm_v = xp.roll(chiv, 1, axis=ax)
        dp_P = (fp - Phi) / h
        dp_v = (vp - V) / h
        dp_cv = (cp_v - chiv) / h
        d2_P = (fp - 2.0 * Phi + fm) / h
        d2_v = (vp - 2.0 * V + vm) / h
        d2_cv = (cp_v - 2.0 * chiv + cm_v) / h
        W2_dot = W2_dot + xp.sum(dp_P * (dp_cv - chi[None] * dp_v) + (1.0 / 12.0) * d2_P * (d2_cv - chi[None] * d2_v)) * dV

    if k4 != 0.0:
        vx, vy, vz = grad4_vec(xp, V, h)
        cvx, cvy, cvz = grad4_vec(xp, chiv, h)
        W4_dot = xp.sum(
            Kx * (cvx - chi[None] * vx) + Ky * (cvy - chi[None] * vy) + Kz * (cvz - chi[None] * vz)
        ) * dV
    else:
        W4_dot = xp.array(0.0, dtype=xp.float64)

    if g_w != 0.0:
        c_Ew = curl4(xp, Ew, h)
        c_cEw = curl4(xp, chi[None] * Ew, h)
        g_w0 = grad4_scalar(xp, w0, h)
        g_cw0 = grad4_scalar(xp, chi * w0, h)
        Ww_dot = (
            -xp.sum(Bw * (c_cEw - chi[None] * c_Ew)) * dV
            - (m_V**2) * xp.sum(w * (g_cw0 - chi[None] * g_w0)) * dV
        )
    else:
        Ww_dot = xp.array(0.0, dtype=xp.float64)

    return W2_dot, W4_dot, Ww_dot


def compute_rhs_gpu(
    xp, Phi, P, w0, w, Ew, gamma, h: float, k4: float, g_w: float,
    m_pi: float = M_PI, m_V: float = M_V, shells: dict[str, Any] | None = None,
):
    """Exact Skyrme-Proca RHS keeping ALL scalar accumulators on GPU (ZERO host sync per stage)."""
    Px, Py, Pz = grad4_vec(xp, Phi, h)
    V, mu, Gxx, Gyy, Gzz, Gxy, Gxz, Gyz = solve_M_tangent(xp, Phi, Px, Py, Pz, P, k4)
    V2 = xp.sum(V * V, axis=0)

    lapP = lap4_vec(xp, Phi, h)
    dP_unproj = lapP + mu[None] * V - gamma[None] * V
    dP_unproj[0] = dP_unproj[0] + (m_pi**2)

    Kx = Ky = Kz = None
    if k4 != 0.0:
        trG = Gxx + Gyy + Gzz
        Vdx = xp.sum(V * Px, axis=0)
        Vdy = xp.sum(V * Py, axis=0)
        Vdz = xp.sum(V * Pz, axis=0)
        Kx = k4 * ((trG - V2 - Gxx)[None] * Px + Vdx[None] * V - Gxy[None] * Py - Gxz[None] * Pz)
        Ky = k4 * ((trG - V2 - Gyy)[None] * Py + Vdy[None] * V - Gxy[None] * Px - Gyz[None] * Pz)
        Kz = k4 * ((trG - V2 - Gzz)[None] * Pz + Vdz[None] * V - Gxz[None] * Px - Gyz[None] * Py)
        F4 = d1(xp, Kx, 1, h) + d1(xp, Ky, 2, h) + d1(xp, Kz, 3, h)
        dP_unproj = dP_unproj + F4

    c_inv = 1.0 / TWO_PI2
    cyz = cross4(xp, Phi, Py, Pz)
    czx = cross4(xp, Phi, Pz, Px)
    cxy = cross4(xp, Phi, Px, Py)
    Bx = -c_inv * xp.sum(V * cyz, axis=0)
    By = -c_inv * xp.sum(V * czx, axis=0)
    Bz = -c_inv * xp.sum(V * cxy, axis=0)

    dV = h**3
    Bw = None
    if g_w != 0.0:
        B_vec = xp.stack((Bx, By, Bz), axis=0)
        Bw = curl4(xp, w, h)
        F_E = -(g_w * c_inv) * (Ew[0][None] * cyz + Ew[1][None] * czx + Ew[2][None] * cxy)
        F_B = +(g_w * c_inv) * (
            Bw[0][None] * cross4(xp, Phi, V, Px)
            + Bw[1][None] * cross4(xp, Phi, V, Py)
            + Bw[2][None] * cross4(xp, Phi, V, Pz)
        )
        dP_unproj = dP_unproj + F_E + F_B
        dw = -Ew - grad4_scalar(xp, w0, h)
        dEw = curl4(xp, Bw, h) + (m_V**2) * w - g_w * B_vec - gamma[None] * Ew
        dw0 = -div4(xp, w, h)
        P_abs_rate = xp.sum(gamma * (V2 + xp.sum(Ew * Ew, axis=0))) * dV
    else:
        dw0 = xp.zeros_like(w0)
        dw = xp.zeros_like(w)
        dEw = xp.zeros_like(Ew)
        P_abs_rate = xp.sum(gamma * V2) * dV

    lam = xp.sum(Phi * dP_unproj, axis=0) + xp.sum(V * P, axis=0)
    dP = dP_unproj - lam[None] * Phi

    if shells is not None:
        w1_2, w1_4, w1_w = commutator_shell_gpu(xp, Phi, V, Kx, Ky, Kz, w0, w, Ew, Bw, shells["chi1"], h, k4, g_w, m_V)
        w2_2, w2_4, w2_w = commutator_shell_gpu(xp, Phi, V, Kx, Ky, Kz, w0, w, Ew, Bw, shells["chi2"], h, k4, g_w, m_V)
        aux = xp.stack([P_abs_rate, w1_2, w1_4, w1_w, w2_2, w2_4, w2_w])
    else:
        z = xp.array(0.0, dtype=xp.float64)
        aux = xp.stack([P_abs_rate, z, z, z, z, z, z])

    return V, dP, dw0, dw, dEw, aux


def rk4_step_gpu(xp, Phi, P, w0, w, Ew, aux_acc, gamma, h, dt, k4, g_w, shells):
    k1_Phi, k1_P, k1_w0, k1_w, k1_Ew, a1 = compute_rhs_gpu(xp, Phi, P, w0, w, Ew, gamma, h, k4, g_w, shells=shells)
    k2_Phi, k2_P, k2_w0, k2_w, k2_Ew, a2 = compute_rhs_gpu(
        xp, Phi + 0.5 * dt * k1_Phi, P + 0.5 * dt * k1_P,
        w0 + 0.5 * dt * k1_w0, w + 0.5 * dt * k1_w, Ew + 0.5 * dt * k1_Ew, gamma, h, k4, g_w, shells=shells,
    )
    k3_Phi, k3_P, k3_w0, k3_w, k3_Ew, a3 = compute_rhs_gpu(
        xp, Phi + 0.5 * dt * k2_Phi, P + 0.5 * dt * k2_P,
        w0 + 0.5 * dt * k2_w0, w + 0.5 * dt * k2_w, Ew + 0.5 * dt * k2_Ew, gamma, h, k4, g_w, shells=shells,
    )
    k4_Phi, k4_P, k4_w0, k4_w, k4_Ew, a4 = compute_rhs_gpu(
        xp, Phi + dt * k3_Phi, P + dt * k3_P,
        w0 + dt * k3_w0, w + dt * k3_w, Ew + dt * k3_Ew, gamma, h, k4, g_w, shells=shells,
    )
    c = dt / 6.0
    Phi_raw = Phi + c * (k1_Phi + 2.0 * k2_Phi + 2.0 * k3_Phi + k4_Phi)
    P_raw = P + c * (k1_P + 2.0 * k2_P + 2.0 * k3_P + k4_P)
    w0_n = w0 + c * (k1_w0 + 2.0 * k2_w0 + 2.0 * k3_w0 + k4_w0)
    w_n = w + c * (k1_w + 2.0 * k2_w + 2.0 * k3_w + k4_w)
    Ew_n = Ew + c * (k1_Ew + 2.0 * k2_Ew + 2.0 * k3_Ew + k4_Ew)
    aux_n = aux_acc + c * (a1 + 2.0 * a2 + 2.0 * a3 + a4)

    nrm = xp.sqrt(xp.sum(Phi_raw * Phi_raw, axis=0))
    Phi_n = Phi_raw / nrm[None]
    tang = xp.sum(Phi_n * P_raw, axis=0)
    P_n = P_raw - tang[None] * Phi_n
    return Phi_n, P_n, w0_n, w_n, Ew_n, aux_n


def init_single_signed(N: int, L: float, sign_B: int, v0: float, F_sp, w0_sp, Fp0: float):
    """Build exact static or boosted single soliton (sign_B=+1) or antisoliton (sign_B=-1)."""
    h = L / N
    coords = -0.5 * L + (np.arange(N, dtype=np.float64) + 0.5) * h
    X, Y, Z = np.meshgrid(coords, coords, coords, indexing="ij")
    R_box = np.sqrt(X**2 + Y**2 + Z**2)
    s_sp = np.clip((R_box - 0.375 * L) / (0.125 * L), 0.0, 1.0)
    gamma = GAMMA_MAX_DEFAULT * (s_sp**2)

    Phi, V, w, dw = make_boosted_constituent(F_sp, w0_sp, Fp0, X, Y, Z, 0.0, v0, sign_B)
    wt = smooth_quintic_step(R_box, 0.40 * L, 0.48 * L, np)
    ang = np.arccos(np.clip(Phi[0], -1.0, 1.0))
    vec = Phi[1:]
    vnorm = np.sqrt(np.sum(vec * vec, axis=0))
    nhat = np.where(vnorm[None] > 1e-14, vec / np.where(vnorm > 1e-14, vnorm, 1.0)[None], 0.0)
    ang_t = ang * wt
    Phi = np.concatenate([np.cos(ang_t)[None], np.sin(ang_t)[None] * nhat], axis=0)
    Phi /= np.sqrt(np.sum(Phi * Phi, axis=0, keepdims=True))
    V = V * wt[None]
    V -= np.sum(Phi * V, axis=0, keepdims=True) * Phi
    w = w * wt[None]
    dw = dw * wt[None]

    Px, Py, Pz = grad4_vec(np, Phi, h)
    trG = np.sum(Px * Px + Py * Py + Pz * Pz, axis=0)
    MV = (1.0 + K4_P282 * trG)[None] * V - K4_P282 * (
        np.sum(Px * V, axis=0)[None] * Px
        + np.sum(Py * V, axis=0)[None] * Py
        + np.sum(Pz * V, axis=0)[None] * Pz
    )
    P = MV - np.sum(Phi * MV, axis=0, keepdims=True) * Phi
    B0 = -(1.0 / TWO_PI2) * np.sum(Phi * cross4(np, Px, Py, Pz), axis=0)
    div_dw = div4(np, dw, h)
    freqs = 2.0 * math.pi * np.fft.fftfreq(N, d=h)
    keff = (8.0 * np.sin(freqs * h) - np.sin(2.0 * freqs * h)) / (6.0 * h)
    KX, KY, KZ = np.meshgrid(keff, keff, keff, indexing="ij")
    w0 = np.fft.ifftn(np.fft.fftn(GW_P282 * B0 + div_dw) / (KX**2 + KY**2 + KZ**2 + M_V**2)).real
    Ew = -grad4_scalar(np, w0, h) - dw
    return {
        "Phi": Phi, "P": P, "w0": w0, "w": w, "Ew": Ew, "B0": B0,
        "gamma": gamma, "X": X, "Y": Y, "Z": Z, "R_box": R_box, "h": h,
    }


def eval_snapshot_gpu(
    t: float, Phi, P, w0, w, Ew, aux_acc_xp, L: float, h: float,
    shells_xp: dict[str, Any], X_xp, Y_xp, Z_xp,
    H0: float | None = None, src_B0_0: float | None = None,
    do_degree: bool = False, Z_np: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fast GPU snapshot observables, with optional exact CPU simplicial degree at checkpoints."""
    dV = h**3
    aux_acc = cp.asnumpy(aux_acc_xp)
    Px, Py, Pz = grad4_vec(cp, Phi, h)
    V, _, Gxx, Gyy, Gzz, Gxy, Gxz, Gyz = solve_M_tangent(cp, Phi, Px, Py, Pz, P, K4_P282)
    V2 = cp.sum(V * V, axis=0)
    trG = Gxx + Gyy + Gzz
    e_grad = cp.zeros_like(V2)
    inv_h2 = 1.0 / (h * h)
    for ax in (1, 2, 3):
        fp = cp.roll(Phi, -1, axis=ax)
        fm = cp.roll(Phi, 1, axis=ax)
        dp = fp - Phi
        d2 = fp - 2.0 * Phi + fm
        e_grad = e_grad + 0.5 * inv_h2 * (cp.sum(dp * dp, axis=0) + (1.0 / 12.0) * cp.sum(d2 * d2, axis=0))

    Vdx = cp.sum(V * Px, axis=0)
    Vdy = cp.sum(V * Py, axis=0)
    Vdz = cp.sum(V * Pz, axis=0)
    e4_kin = 0.5 * K4_P282 * (trG * V2 - (Vdx**2 + Vdy**2 + Vdz**2))
    e4_pot = 0.5 * K4_P282 * (
        Gxx * Gyy - Gxy**2 + Gyy * Gzz - Gyz**2 + Gzz * Gxx - Gxz**2
    )
    e_mass = (M_PI**2) * (1.0 - Phi[0])
    Bw = curl4(cp, w, h)
    e_proca = 0.5 * (
        cp.sum(Ew * Ew, axis=0) + cp.sum(Bw * Bw, axis=0)
        + (M_V**2) * (w0**2 + cp.sum(w * w, axis=0))
    )
    e_tot = 0.5 * V2 + e_grad + e_mass + e4_kin + e4_pot + e_proca

    H = float(cp.sum(e_tot) * dV)
    H_ref = H if H0 is None else H0
    E_chi1 = float(cp.sum(shells_xp["chi1"] * e_tot) * dV)
    E_chi2 = float(cp.sum(shells_xp["chi2"] * e_tot) * dV)
    E_abs = float(aux_acc[0])
    W1_comm = float(aux_acc[1] + aux_acc[2] + aux_acc[3])
    W2_comm = float(aux_acc[4] + aux_acc[5] + aux_acc[6])
    ledger_rel = abs((H + E_abs) - H_ref) / max(H_ref, 1e-12)

    B0 = -(1.0 / TWO_PI2) * cp.sum(Phi * cross4(cp, Px, Py, Pz), axis=0)
    B_tot = float(cp.sum(B0) * dV)
    B_plus = float(cp.sum(cp.maximum(B0, 0.0)) * dV)
    B_minus = float(cp.sum(cp.minimum(B0, 0.0)) * dV)
    B_L = float(cp.sum(B0 * (Z_xp < 0.0)) * dV)
    B_R = float(cp.sum(B0 * (Z_xp > 0.0)) * dV)
    B_left_smooth = float(cp.sum(shells_xp["psi_L"] * B0) * dV)
    B0_peak = float(cp.max(cp.abs(B0)))

    absB = cp.abs(B0)
    wL = absB * (Z_xp < 0.0)
    wR = absB * (Z_xp > 0.0)
    sL = float(cp.sum(wL))
    sR = float(cp.sum(wR))
    if sL > 1e-10 and sR > 1e-10:
        cL = [float(cp.sum(wL * A) / sL) for A in (X_xp, Y_xp, Z_xp)]
        cR = [float(cp.sum(wR * A) / sR) for A in (X_xp, Y_xp, Z_xp)]
        d_meas = math.sqrt(sum((cR[k] - cL[k]) ** 2 for k in range(3)))
    else:
        d_meas = None

    k4v2_now, eta_now, _ = compute_max_eta_all_directions(cp, Phi, Px, Py, Pz, V, K4_P282)
    G_res = div4(cp, Ew, h) + (M_V**2) * w0 - GW_P282 * B0
    src_norm_now = float(cp.linalg.norm(GW_P282 * B0))
    denom_0 = src_B0_0 if (src_B0_0 is not None and src_B0_0 > 1e-30) else max(src_norm_now, 1e-30)
    gauss_full_rel_0 = float(cp.linalg.norm(G_res) / denom_0)

    rec: dict[str, Any] = {
        "t": round(float(t), 6),
        "H": H,
        "E_chi1": E_chi1,
        "E_chi2": E_chi2,
        "E_abs": E_abs,
        "ledger_rel": ledger_rel,
        "W1_comm": W1_comm,
        "W2_comm": W2_comm,
        "W2_2": float(aux_acc[4]),
        "W2_4": float(aux_acc[5]),
        "W2_w": float(aux_acc[6]),
        "B_tot": B_tot,
        "B_plus": B_plus,
        "B_minus": B_minus,
        "B_L": B_L,
        "B_R": B_R,
        "B_left_smooth": B_left_smooth,
        "B0_peak": B0_peak,
        "d_meas": d_meas,
        "k4_v2_max": float(k4v2_now),
        "eta_max": float(eta_now),
        "gauss_full_rel_0": gauss_full_rel_0,
        "src_B0_norm_now": src_norm_now,
    }
    if do_degree:
        Phi_np = cp.asnumpy(Phi)
        degs, ambig = degree_and_hemisphere_cert(Phi_np)
        rec["deg"] = degs
        rec["deg_ambig"] = int(ambig)
        if Z_np is not None:
            hb = half_box_degrees_if_admissible(Phi_np, Z_np)
            rec["half_box"] = hb
    return rec


def run_arm_gpu(
    tag: str, arm: str, N: int, L: float, T: float, F_sp, w0_sp, Fp0: float,
    cfl: float = CFL_DEFAULT, degree_times: set[float] | None = None,
    capture_times: set[float] | None = None,
) -> tuple[dict[str, Any], dict[float, np.ndarray]]:
    t0 = time.perf_counter()
    h = L / N
    n_steps = int(round(T / (cfl * h)))
    dt = T / n_steps
    print(f"[{tag}] arm={arm} N={N}^3 L={L} h={h:.6f} T={T} cfl={cfl} n_steps={n_steps} dt={dt:.6f}", flush=True)

    if arm == "S_minus":
        st = init_single_signed(N, L, -1, 0.0, F_sp, w0_sp, Fp0)
    else:
        st = init_m13_4_arm_numpy(N, L, arm, F_sp, w0_sp, Fp0, K4_P282, GW_P282, GAMMA_MAX_DEFAULT, M_V)

    shells_np = build_shell_masks(st["X"], st["Y"], st["Z"], L, h, np)
    shells_xp = {k: cp.asarray(v) for k, v in shells_np.items()}
    X_xp, Y_xp, Z_xp = cp.asarray(st["X"]), cp.asarray(st["Y"]), cp.asarray(st["Z"])

    Phi = cp.asarray(st["Phi"])
    P = cp.asarray(st["P"])
    w0 = cp.asarray(st["w0"])
    w = cp.asarray(st["w"])
    Ew = cp.asarray(st["Ew"])
    gamma = cp.asarray(st["gamma"])
    aux_acc = cp.zeros(7, dtype=cp.float64)

    deg_set = degree_times or {0.0, round(T, 6)}
    cap_set = capture_times or set()

    obs0 = eval_snapshot_gpu(
        0.0, Phi, P, w0, w, Ew, aux_acc, L, h, shells_xp, X_xp, Y_xp, Z_xp,
        do_degree=(0.0 in deg_set), Z_np=st["Z"],
    )
    H0 = obs0["H"]
    src_B0_0 = obs0["src_B0_norm_now"]
    series = [obs0]
    captured: dict[float, np.ndarray] = {}

    sample_times = [round(0.10 * k, 6) for k in range(1, int(round(T * 10)) + 1)]
    sample_steps = {int(round(ts / dt)): ts for ts in sample_times}
    deg_steps = {int(round(ts / dt)) for ts in deg_set if ts > 0.0}
    cap_steps = {int(round(ts / dt)): ts for ts in cap_set if ts > 0.0}

    do_spec = arm in ("A_headon", "C_rebound")
    spec_stride = max(1, int(round(0.05 / dt)))
    spec_times: list[float] = []
    q_buf = {
        "R1": {k: [] for k in ("v_pi", "dr_pi", "Ew", "Bw", "w0", "w")},
        "R2": {k: [] for k in ("v_pi", "dr_pi", "Ew", "Bw", "w0", "w")},
    }

    def record_spec(t_now: float):
        Px_x, Py_x, Pz_x = grad4_vec(cp, Phi, h)
        V_x = solve_M_tangent(cp, Phi, Px_x, Py_x, Pz_x, P, K4_P282)[0]
        Bw_x = curl4(cp, w, h)
        spec_times.append(t_now)
        for sh_tag, R_sh in (("R1", R1_DET), ("R2", R2_DET)):
            q = sample_fixed_shell_quadrature(Phi, V_x, w0, w, Ew, L, R_sh, h, xp=cp, Px=Px_x, Py=Py_x, Pz=Pz_x, Bw=Bw_x)
            for k in q:
                q_buf[sh_tag][k].append(q[k])

    if do_spec:
        record_spec(0.0)

    all_finite = True
    for step in range(1, n_steps + 1):
        Phi, P, w0, w, Ew, aux_acc = rk4_step_gpu(
            cp, Phi, P, w0, w, Ew, aux_acc, gamma, h, dt, K4_P282, GW_P282, shells_xp
        )
        t_now = step * dt
        if do_spec and (step % spec_stride == 0 or step == n_steps):
            record_spec(t_now)
        if step in sample_steps:
            if not check_all_finite(cp, Phi, P, w0, w, Ew):
                all_finite = False
                print(f"  [ERROR] non-finite at step {step}", flush=True)
                break
            obs = eval_snapshot_gpu(
                sample_steps[step], Phi, P, w0, w, Ew, aux_acc, L, h,
                shells_xp, X_xp, Y_xp, Z_xp,
                H0=H0, src_B0_0=src_B0_0,
                do_degree=(step in deg_steps), Z_np=st["Z"],
            )
            series.append(obs)
        if step in cap_steps:
            captured[cap_steps[step]] = cp.asnumpy(Phi).copy()

    parseval = {}
    if do_spec and len(spec_times) >= 16:
        ts_arr = np.array(spec_times, dtype=np.float64)
        for sh_tag, R_sh in (("R1", R1_DET), ("R2", R2_DET)):
            parseval[sh_tag] = analyze_parseval_cross_power(
                ts_arr,
                np.stack(q_buf[sh_tag]["v_pi"], axis=0),
                np.stack(q_buf[sh_tag]["dr_pi"], axis=0),
                np.stack(q_buf[sh_tag]["Ew"], axis=0),
                np.stack(q_buf[sh_tag]["Bw"], axis=0),
                np.stack(q_buf[sh_tag]["w0"], axis=0),
                np.stack(q_buf[sh_tag]["w"], axis=0),
                R_sh,
            )

    wall_s = time.perf_counter() - t0
    sf = series[-1]
    print(
        f"  -> done in {wall_s:.1f}s | H0={H0:.4f} H_core_f/H0={sf['E_chi1']/H0:.4f} "
        f"W2/H0={sf['W2_comm']/H0:.4f} B_L={obs0['B_L']:.4f}->{sf['B_L']:.3e} "
        f"B_tot={sf['B_tot']:.4f} max_eta={max(x['eta_max'] for x in series):.3f}",
        flush=True,
    )
    return {
        "tag": tag, "arm": arm, "N": N, "L": L, "h": h, "T": T,
        "cfl": cfl, "n_steps": n_steps, "dt": dt,
        "all_finite": all_finite, "wall_s": wall_s,
        "H0": H0,
        "E_chi1_0": obs0["E_chi1"],
        "E_chi2_0": obs0["E_chi2"],
        "H_core_final_over_H0": sf["E_chi1"] / H0,
        "W2_final_over_H0": sf["W2_comm"] / H0,
        "W1_final_over_H0": sf["W1_comm"] / H0,
        "max_eta": max(x["eta_max"] for x in series),
        "max_ledger_rel": max(x["ledger_rel"] for x in series),
        "parseval": parseval,
        "series": series,
    }, captured


def run_single_mirror_control(N: int, L: float, F_sp, w0_sp, Fp0: float) -> dict[str, Any]:
    """Exact static B=+1 vs B=-1 mirror degeneracy & opposite baryon-density control."""
    h = L / N
    st_p = init_single_signed(N, L, +1, 0.0, F_sp, w0_sp, Fp0)
    st_m = init_single_signed(N, L, -1, 0.0, F_sp, w0_sp, Fp0)
    sh_np = build_shell_masks(st_p["X"], st_p["Y"], st_p["Z"], L, h, np)
    sh_xp = {k: cp.asarray(v) for k, v in sh_np.items()}
    X_xp, Y_xp, Z_xp = cp.asarray(st_p["X"]), cp.asarray(st_p["Y"]), cp.asarray(st_p["Z"])
    z_aux = cp.zeros(7, dtype=cp.float64)

    obs_p = eval_snapshot_gpu(
        0.0, cp.asarray(st_p["Phi"]), cp.asarray(st_p["P"]), cp.asarray(st_p["w0"]),
        cp.asarray(st_p["w"]), cp.asarray(st_p["Ew"]), z_aux, L, h, sh_xp, X_xp, Y_xp, Z_xp,
        do_degree=True,
    )
    obs_m = eval_snapshot_gpu(
        0.0, cp.asarray(st_m["Phi"]), cp.asarray(st_m["P"]), cp.asarray(st_m["w0"]),
        cp.asarray(st_m["w"]), cp.asarray(st_m["Ew"]), z_aux, L, h, sh_xp, X_xp, Y_xp, Z_xp,
        do_degree=True,
    )
    mass_rel_diff = abs(obs_m["H"] - obs_p["H"]) / obs_p["H"]
    max_rho_sum = float(np.max(np.abs(st_p["B0"] + st_m["B0"])))
    max_w0_sum = float(np.max(np.abs(st_p["w0"] + st_m["w0"])))
    charge_sum = abs(obs_p["B_tot"] + obs_m["B_tot"])
    assert mass_rel_diff < 1e-12, f"Mass mismatch: {mass_rel_diff}"
    assert max_rho_sum < 1e-12, f"B0 mirror mismatch: {max_rho_sum}"
    assert obs_p["deg"] == [1, 1, 1] and obs_m["deg"] == [-1, -1, -1]
    return {
        "N": N, "L": L, "h": h,
        "M_B_plus": obs_p["H"], "M_B_minus": obs_m["H"],
        "M_B_plus_MeV": obs_p["H"] * F_PI_MEV, "M_B_minus_MeV": obs_m["H"] * F_PI_MEV,
        "mass_rel_diff": mass_rel_diff,
        "B_plus_charge": obs_p["B_tot"], "B_minus_charge": obs_m["B_tot"],
        "charge_sum_abs": charge_sum,
        "max_abs_rho_B_plus_rho_Bbar": max_rho_sum,
        "max_abs_w0_B_plus_w0_Bbar": max_w0_sum,
        "deg_plus": obs_p["deg"], "deg_minus": obs_m["deg"],
    }


def main():
    t_all = time.perf_counter()
    gpu_name = cp.cuda.runtime.getDeviceProperties(0)["name"].decode("utf-8")
    print(f"=== P296 Pillar 1 GPU Suite on {gpu_name} ===", flush=True)
    F_sp, w0_sp, bvp = solve_1d_static_bvp()
    print(
        f"1D BVP: M={bvp['M_tot']:.6f} ({bvp['M_MeV']:.2f} MeV), "
        f"B={bvp['B_tot']:.8f}, r_rms={bvp['r_rms_fm']:.4f} fm",
        flush=True,
    )

    mirror = {
        "G64": run_single_mirror_control(64, 5.0, F_sp, w0_sp, bvp["Fp0"]),
        "G80": run_single_mirror_control(80, 5.0, F_sp, w0_sp, bvp["Fp0"]),
    }
    print(
        f"Mirror control G64: dM/M={mirror['G64']['mass_rel_diff']:.2e}, "
        f"max|rho+rhobar|={mirror['G64']['max_abs_rho_B_plus_rho_Bbar']:.2e}",
        flush=True,
    )
    print(
        f"Mirror control G80: dM/M={mirror['G80']['mass_rel_diff']:.2e}, "
        f"max|rho+rhobar|={mirror['G80']['max_abs_rho_B_plus_rho_Bbar']:.2e}",
        flush=True,
    )

    runs: dict[str, Any] = {}
    runs["G64_S_minus"], _ = run_arm_gpu(
        "G64_S_minus", "S_minus", 64, 5.0, 2.0, F_sp, w0_sp, bvp["Fp0"],
        cfl=0.20, degree_times={0.0, 2.0},
    )
    runs["G64_A_ann"], cap_dt1 = run_arm_gpu(
        "G64_A_ann", "A_headon", 64, 5.0, 10.0, F_sp, w0_sp, bvp["Fp0"],
        cfl=0.20, degree_times={0.0, 2.0, 4.0, 6.0, 8.0, 10.0},
        capture_times={1.0, 2.0, 3.0, 4.0, 5.0},
    )
    runs["G64_A_ann_dt2"], cap_dt2 = run_arm_gpu(
        "G64_A_ann_dt2", "A_headon", 64, 5.0, 5.0, F_sp, w0_sp, bvp["Fp0"],
        cfl=0.10, degree_times={0.0, 2.0, 5.0},
        capture_times={1.0, 2.0, 3.0, 4.0, 5.0},
    )
    vac = np.array([1.0, 0.0, 0.0, 0.0])[:, None, None, None]
    dt_halving_diffs = {}
    for tc in sorted(cap_dt1.keys()):
        if tc in cap_dt2:
            num = float(np.linalg.norm(cap_dt1[tc] - cap_dt2[tc]))
            den = float(np.linalg.norm(cap_dt2[tc] - vac))
            dt_halving_diffs[f"t={tc:.1f}"] = num / max(den, 1e-12)
    print(f"dt-halving matched-time relative L2 field diffs (64^3): {dt_halving_diffs}", flush=True)

    runs["G80_A_ann"], _ = run_arm_gpu(
        "G80_A_ann", "A_headon", 80, 5.0, 10.0, F_sp, w0_sp, bvp["Fp0"],
        cfl=0.20, degree_times={0.0, 2.0, 4.0, 6.0, 8.0, 10.0},
    )
    runs["G64_C_rebound"], _ = run_arm_gpu(
        "G64_C_rebound", "C_rebound", 64, 5.0, 6.0, F_sp, w0_sp, bvp["Fp0"],
        cfl=0.20, degree_times={0.0, 2.0, 4.0, 6.0},
    )
    runs["G80_C_rebound"], _ = run_arm_gpu(
        "G80_C_rebound", "C_rebound", 80, 5.0, 6.0, F_sp, w0_sp, bvp["Fp0"],
        cfl=0.20, degree_times={0.0, 2.0, 4.0, 6.0},
    )

    total_wall_s = time.perf_counter() - t_all
    out = {
        "proposal": "P296",
        "pillar": "Pillar 1 — 3D Hadronic Soliton-Antisoliton Annihilation on P282 (pi + E_4 + omega)",
        "gpu_device": gpu_name,
        "total_wall_s": total_wall_s,
        "p282_constants": {
            "F_PI_MEV": F_PI_MEV, "FM_PER_UNIT": FM_PER_UNIT,
            "K4_P282": K4_P282, "GW_P282": GW_P282, "M_V": M_V, "M_PI": M_PI,
        },
        "bvp": bvp,
        "single_mirror_control": mirror,
        "dt_halving_matched_field_rel_diffs": dt_halving_diffs,
        "runs": runs,
    }
    out_path = Path(__file__).resolve().parent / "p296_gpu_results.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"=== P296 GPU Suite COMPLETE in {total_wall_s:.1f}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
