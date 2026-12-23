#!/usr/bin/env python3
"""
M13.3 (B=+1/B=-1 pair annihilation + B=+1/+1 control) & M13.4 (boosted Lorentz covariance)
3D Adkins-Nappi physics module (extends pinned v0.1.0 / M13.2 D4 + RK4 solver).

Uses exact discrete Helmholtz-Gauss initialization (-D4.D4 + m_V^2) w0 = g_w B_h^0 + D4.dw_dt,
exact SU(2) boosted product ansatz U = U1 U2 with tangent dU = dU1 U2 + U1 dU2,
periodic circular-mean centroids for M13.4, and Belinfante momentum P_z.
"""

from __future__ import annotations

import math
import numpy as np

from m13_2_physics import (
    baryon_density,
    compute_interaction_force,
    compute_rhs,
    curl_4th,
    d1_4th,
    div_4th,
    grad_4th,
    lap_4th,
    rk4_step,
    solve_static_hedgehog_bvp,
    verify_magnetic_force_p268,
)


def su2_mul(p1, p2, xp):
    """SU(2) matrix product for 4-vector fields U = a0 + i a.tau."""
    a0, a1, a2, a3 = p1[0], p1[1], p1[2], p1[3]
    b0, b1, b2, b3 = p2[0], p2[1], p2[2], p2[3]
    return xp.stack(
        (
            a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
            a0 * b1 + a1 * b0 - a2 * b3 + a3 * b2,
            a0 * b2 + a2 * b0 - a3 * b1 + a1 * b3,
            a0 * b3 + a3 * b0 - a1 * b2 + a2 * b1,
        ),
        axis=0,
    )


def make_boosted_hedgehog_np(
    sol,
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    z0: float,
    v: float,
    sign_B: int = +1,
    iso_rot_x_pi: bool = False,
    L_periodic: float | None = None,
):
    """Exact Lorentz-boosted B=+1 or B=-1 hedgehog centered at (0, 0, z0) moving at velocity v along +z."""
    gam = 1.0 / math.sqrt(1.0 - v * v)
    dz = Z - z0
    if L_periodic is not None:
        dz = ((dz + 0.5 * L_periodic) % L_periodic) - 0.5 * L_periodic
    Zp = gam * dz
    R = np.sqrt(X * X + Y * Y + Zp * Zp)
    R_safe = np.where(R > 1e-12, R, 1.0)

    r_max = float(sol.x[-1])
    R_eval = np.clip(R, 0.0, r_max)
    y_eval = sol.sol(R_eval)
    outside = R > r_max
    F = np.where(outside, 0.0, y_eval[0])
    Fp = np.where(outside, 0.0, y_eval[1])
    w0_s = np.where(outside, 0.0, y_eval[2])
    w0p_s = np.where(outside, 0.0, y_eval[3])

    sinF = np.sin(F)
    cosF = np.cos(F)
    nx, ny, nz = X / R_safe, Y / R_safe, Zp / R_safe

    s = float(sign_B)
    Phi = np.stack([cosF, s * sinF * nx, s * sinF * ny, s * sinF * nz], axis=0)
    Phi[:, R <= 1e-12] = np.array([-1.0, 0.0, 0.0, 0.0])[:, None]

    dPhi_dzp = np.zeros_like(Phi)
    dPhi_dzp[0] = -sinF * Fp * nz
    fac = (cosF * Fp - sinF / R_safe) * nz
    dPhi_dzp[1] = s * fac * nx
    dPhi_dzp[2] = s * fac * ny
    dPhi_dzp[3] = s * (fac * nz + sinF / R_safe)
    Fp0 = float(sol.y[1, 0])
    dPhi_dzp[0, R <= 1e-12] = 0.0
    dPhi_dzp[1, R <= 1e-12] = 0.0
    dPhi_dzp[2, R <= 1e-12] = 0.0
    dPhi_dzp[3, R <= 1e-12] = -s * Fp0

    if iso_rot_x_pi:
        Phi[2] = -Phi[2]
        Phi[3] = -Phi[3]
        dPhi_dzp[2] = -dPhi_dzp[2]
        dPhi_dzp[3] = -dPhi_dzp[3]

    dPhi = -v * gam * dPhi_dzp
    # Enforce exact machine-precision tangency and unit norm
    Phi /= np.sqrt(np.sum(Phi * Phi, axis=0, keepdims=True))
    dPhi -= np.sum(Phi * dPhi, axis=0, keepdims=True) * Phi

    w_vec = np.zeros((3,) + X.shape, dtype=np.float64)
    w_vec[2] = s * gam * v * w0_s
    dw_vec_dt = np.zeros_like(w_vec)
    dw_vec_dt[2] = -s * (gam**2) * (v**2) * w0p_s * nz
    dw_vec_dt[2, R <= 1e-12] = 0.0
    return Phi, dPhi, w_vec, dw_vec_dt


def solve_helmholtz_gauss_np(B0_np: np.ndarray, dw_vec_dt_np: np.ndarray, h: float, mV: float, g_w: float):
    """Solve (-D4.D4 + m_V^2) w0 = g_w B0 + D4.dw_vec_dt to machine precision via 3D FFT."""
    N = B0_np.shape[0]
    div_dw = div_4th(dw_vec_dt_np, h, np)
    rhs = g_w * B0_np + div_dw
    k1d = 2.0 * np.pi * np.fft.fftfreq(N, d=h)
    keff = (8.0 * np.sin(k1d * h) - np.sin(2.0 * k1d * h)) / (6.0 * h)
    KX, KY, KZ = np.meshgrid(keff, keff, keff, indexing="ij")
    w0 = np.fft.ifftn(np.fft.fftn(rhs) / (KX * KX + KY * KY + KZ * KZ + mV * mV)).real
    E_vec = -grad_4th(w0, h, np) - dw_vec_dt_np
    return w0, E_vec


def build_grid_and_sponge(N: int, L: float, gamma_max: float):
    h = L / N
    c1 = -0.5 * L + (np.arange(N) + 0.5) * h
    X, Y, Z = np.meshgrid(c1, c1, c1, indexing="ij")
    R = np.sqrt(X * X + Y * Y + Z * Z)
    r_in = 0.75 * 0.5 * L
    r_out = 0.5 * L
    if gamma_max > 0.0:
        s = np.clip((R - r_in) / (r_out - r_in), 0.0, 1.0)
        gamma = gamma_max * s * s
    else:
        gamma = np.zeros_like(R)
    interior_mask = R < r_in
    return h, X, Y, Z, gamma, interior_mask


def init_pair_3d(
    sol,
    N: int,
    L: float,
    d: float,
    v0: float,
    sign_B2: int,
    mV: float,
    g_w: float,
    gamma_max: float,
    xp,
    iso_rot_x_pi: bool = False,
):
    """Initialize B=+1 at z=-d/2 moving +v0 and B=sign_B2 at z=+d/2 moving -v0."""
    h, X, Y, Z, gamma_np, interior_mask_np = build_grid_and_sponge(N, L, gamma_max)
    P1, dP1, w1, dw1 = make_boosted_hedgehog_np(sol, X, Y, Z, -0.5 * d, +v0, sign_B=+1, L_periodic=L)
    P2, dP2, w2, dw2 = make_boosted_hedgehog_np(
        sol, X, Y, Z, +0.5 * d, -v0, sign_B=sign_B2, iso_rot_x_pi=iso_rot_x_pi, L_periodic=L
    )
    Phi_np = su2_mul(P1, P2, np)
    dPhi_np = su2_mul(dP1, P2, np) + su2_mul(P1, dP2, np)
    Phi_np /= np.sqrt(np.sum(Phi_np * Phi_np, axis=0, keepdims=True))
    dPhi_np -= np.sum(Phi_np * dPhi_np, axis=0, keepdims=True) * Phi_np

    w_vec_np = w1 + w2
    dw_vec_dt_np = dw1 + dw2
    dxP = d1_4th(Phi_np, -3, h, np)
    dyP = d1_4th(Phi_np, -2, h, np)
    dzP = d1_4th(Phi_np, -1, h, np)
    B0_np = baryon_density(Phi_np, dxP, dyP, dzP, np)
    w0_np, E_vec_np = solve_helmholtz_gauss_np(B0_np, dw_vec_dt_np, h, mV, g_w)

    return (
        xp.asarray(Phi_np),
        xp.asarray(dPhi_np),
        xp.asarray(w0_np),
        xp.asarray(w_vec_np),
        xp.asarray(E_vec_np),
        xp.asarray(gamma_np),
        (xp.asarray(X), xp.asarray(Y), xp.asarray(Z), xp.asarray(interior_mask_np)),
    )


def init_boosted_single_3d(
    sol,
    N: int,
    L: float,
    v: float,
    mV: float,
    g_w: float,
    xp,
    gamma_max: float = 0.0,
    z0: float = 0.0,
):
    """Initialize a single Lorentz-boosted B=+1 hedgehog moving at +v along z."""
    h, X, Y, Z, gamma_np, interior_mask_np = build_grid_and_sponge(N, L, gamma_max)
    Phi_np, dPhi_np, w_vec_np, dw_vec_dt_np = make_boosted_hedgehog_np(
        sol, X, Y, Z, z0, v, sign_B=+1, L_periodic=L
    )
    dxP = d1_4th(Phi_np, -3, h, np)
    dyP = d1_4th(Phi_np, -2, h, np)
    dzP = d1_4th(Phi_np, -1, h, np)
    B0_np = baryon_density(Phi_np, dxP, dyP, dzP, np)
    w0_np, E_vec_np = solve_helmholtz_gauss_np(B0_np, dw_vec_dt_np, h, mV, g_w)

    return (
        xp.asarray(Phi_np),
        xp.asarray(dPhi_np),
        xp.asarray(w0_np),
        xp.asarray(w_vec_np),
        xp.asarray(E_vec_np),
        xp.asarray(gamma_np),
        (xp.asarray(X), xp.asarray(Y), xp.asarray(Z), xp.asarray(interior_mask_np)),
    )


def measure_pair_and_boost_observables(Phi, dPhi, w0, w_vec, E_vec, h: float, L: float, m_pi: float, mV: float, g_w: float, coords_xp, xp):
    """Measure energy, Belinfante P_z, signed B_+/B_-, centroids/separation, periodic anisotropy (r_x, r_y, r_z), and Gauss."""
    X, Y, Z, interior_mask = coords_xp
    dV = h**3

    dxPhi = d1_4th(Phi, -3, h, xp)
    dyPhi = d1_4th(Phi, -2, h, xp)
    dzPhi = d1_4th(Phi, -1, h, xp)
    lapPhi = lap_4th(Phi, h, xp)
    B_w = curl_4th(w_vec, h, xp)
    B0 = baryon_density(Phi, dxPhi, dyPhi, dzPhi, xp)

    # Energy (exact semidiscrete ledger matching m13_2_physics.py)
    e_pi_kin = 0.5 * xp.sum(dPhi * dPhi, axis=0)
    e_pi_grad = -0.5 * xp.sum(Phi * lapPhi, axis=0)
    e_pi_mass = (m_pi**2) * (1.0 - Phi[0])
    e_proca = 0.5 * (
        xp.sum(E_vec * E_vec, axis=0)
        + xp.sum(B_w * B_w, axis=0)
        + (mV**2) * (w0 * w0 + xp.sum(w_vec * w_vec, axis=0))
    )
    H_tot = float(xp.sum(e_pi_kin + e_pi_grad + e_pi_mass + e_proca) * dV)
    H_interior = float(xp.sum((e_pi_kin + e_pi_grad + e_pi_mass + e_proca) * interior_mask) * dV)

    # Belinfante momentum P_z
    ExB_z = E_vec[0] * B_w[1] - E_vec[1] * B_w[0]
    Pz = float(xp.sum(-xp.sum(dPhi * dzPhi, axis=0) + ExB_z + (mV**2) * w0 * w_vec[2]) * dV)

    # Signed baryon charges
    B_tot = float(xp.sum(B0) * dV)
    B_pos_arr = xp.maximum(B0, 0.0)
    B_neg_arr = xp.minimum(B0, 0.0)
    B_pos = float(xp.sum(B_pos_arr) * dV)
    B_neg = float(xp.sum(B_neg_arr) * dV)

    # Half-space charges (z < 0 vs z > 0) for tracking pair separation / bounce
    B_left = float(xp.sum(B0 * (Z < 0.0)) * dV)
    B_right = float(xp.sum(B0 * (Z > 0.0)) * dV)

    # Centroid of B_pos and B_neg along z (non-periodic for pairs)
    z_pos = float(xp.sum(B_pos_arr * Z) * dV / B_pos) if B_pos > 1e-8 else None
    z_neg = float(xp.sum((-B_neg_arr) * Z) * dV / (-B_neg)) if (-B_neg) > 1e-8 else None
    # For B=+1/+1 pair: half-space B_pos centroids on z<0 and z>0
    B_pos_L = float(xp.sum(B_pos_arr * (Z < 0.0)) * dV)
    B_pos_R = float(xp.sum(B_pos_arr * (Z > 0.0)) * dV)
    z_L = float(xp.sum(B_pos_arr * (Z < 0.0) * Z) * dV / B_pos_L) if B_pos_L > 1e-8 else None
    z_R = float(xp.sum(B_pos_arr * (Z > 0.0) * Z) * dV / B_pos_R) if B_pos_R > 1e-8 else None

    # Periodic circular mean & Lorentz-contraction widths for single soliton (B_pos)
    if B_pos > 1e-8:
        ang = (2.0 * math.pi / L) * Z
        cz = float(xp.sum(B_pos_arr * xp.cos(ang)) * dV)
        sz = float(xp.sum(B_pos_arr * xp.sin(ang)) * dV)
        z_cm_per = (L / (2.0 * math.pi)) * math.atan2(sz, cz)
        dz_per = ((Z - z_cm_per + 0.5 * L) % L) - 0.5 * L
        x_cm = float(xp.sum(B_pos_arr * X) * dV / B_pos)
        y_cm = float(xp.sum(B_pos_arr * Y) * dV / B_pos)
        rx = math.sqrt(max(float(xp.sum(B_pos_arr * (X - x_cm) ** 2) * dV / B_pos), 0.0))
        ry = math.sqrt(max(float(xp.sum(B_pos_arr * (Y - y_cm) ** 2) * dV / B_pos), 0.0))
        rz = math.sqrt(max(float(xp.sum(B_pos_arr * (dz_per**2)) * dV / B_pos), 0.0))
    else:
        z_cm_per = rx = ry = rz = None

    phi0_min = float(xp.min(Phi[0]))
    phi0_max_dev = float(xp.max(xp.abs(1.0 - Phi[0])))

    # Gauss constraint
    if g_w != 0.0:
        G = div_4th(E_vec, h, xp) + (mV**2) * w0 - g_w * B0
        denom_g = math.sqrt(float(xp.sum((g_w * B0) ** 2) * dV))
        denom_c = math.sqrt(float(xp.sum(((g_w * B0) ** 2) * interior_mask) * dV))
        g_glob = math.sqrt(float(xp.sum(G * G) * dV)) / max(denom_g, 1e-12)
        g_core = math.sqrt(float(xp.sum((G * G) * interior_mask) * dV)) / max(denom_c, 1e-12)
    else:
        g_glob = g_core = None

    return {
        "H_tot": H_tot,
        "H_interior": H_interior,
        "Pz": Pz,
        "B_tot": B_tot,
        "B_pos": B_pos,
        "B_neg": B_neg,
        "B_left": B_left,
        "B_right": B_right,
        "z_pos": z_pos,
        "z_neg": z_neg,
        "z_L": z_L,
        "z_R": z_R,
        "z_cm_per": z_cm_per,
        "rx": rx,
        "ry": ry,
        "rz": rz,
        "phi0_min": phi0_min,
        "phi0_max_dev": phi0_max_dev,
        "gauss_rel_core": g_core,
        "gauss_rel_global": g_glob,
    }
