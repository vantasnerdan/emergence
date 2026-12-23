#!/usr/bin/env python3
"""
M13.5 / P271 Independent 3D GPU Dynamical Verification of Marvin's Non-Rigid
Rotating Adkins-Nappi Soliton (p271_upper.npz, Omega = 0.935047 < m_pi = 1).

Implements Marvin's exact entry_591/603/604/614 contract:
  - Smooth interpolation of (pi_rho/rho, omega_phi/rho, sigma, pi_z) with regular
    axis/origin limits and smoothstep blending (r in [8, 10]) to exact Yukawa tails.
  - Nearest periodic translated Yukawa images for smooth periodic box wrapping.
  - Discrete Helmholtz-Gauss solve (-D4.D4 + m_V^2) for w0 (and optional w_vec).
  - Canonical isospin charge Q = int [dPhi.TPhi + g w.j] d^3x with discrete j = B_cur(Phi, TPhi).
  - Unwrapped phase tracking arg int (X0 - i Y0)(X + i Y) vs -Omega * t.
  - Co-rotating deformation norm separating phase drift from shape distortion.
  - Controls: m=2 volume-preserving shear u_delta(x) = u(diag(e^-d, e^d, 1) x) checking
    exact lower bound Delta(H - Omega Q) >= (cosh(2d) - 1) * 6.93425, and toroidal
    sign reversal (Delta H = 0, Delta Q = -2 Omega Lambda_tor).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import RectBivariateSpline

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m13_2_physics import (
    baryon_density,
    compute_interaction_force,
    curl_4th,
    d1_4th,
    div_4th,
    grad_4th,
    lap_4th,
    rk4_step,
)


def _D_yukawa(r: np.ndarray, m: float) -> np.ndarray:
    rs = np.maximum(r, 1e-12)
    return (1.0 + m * rs) * np.exp(-m * rs) / (rs * rs)


def _smoothstep(r: np.ndarray, r0: float = 8.0, r1: float = 10.0) -> np.ndarray:
    u = np.clip((r - r0) / (r1 - r0), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


class AxialProfileEvaluator:
    """Smooth regular evaluator for Marvin's p271_upper.npz with r in [8, 10] tail blending."""

    KAPPA = 0.3545232518445426
    A_RHO = 0.30604
    A_Z = 0.33200
    A_WPHI = 0.0745

    def __init__(self, npz_path: Path):
        d = np.load(npz_path, allow_pickle=False)
        self.Omega = float(d["Omega"])
        self.J_ref = float(d["J"])
        self.E_ref = float(d["E"])

        r_open = d["r"]  # (nr,)
        mu_open = d["mu"]  # (nmu,)
        nr, nmu = len(r_open), len(mu_open)

        sigma = d["sigma"]
        pi_rho = d["pi_rho"]
        pi_z = d["pi_z"]
        omega_phi = d["omega_phi"]

        # Build regular ratios pi_rho / rho and omega_phi / rho on interior open grid
        R2 = r_open[:, None]
        MU2 = mu_open[None, :]
        SIN2 = np.sqrt(np.maximum(1.0 - MU2 * MU2, 0.0))
        RHO2 = R2 * SIN2
        pr_over_rho = pi_rho / RHO2
        wp_over_rho = omega_phi / RHO2

        # Augment mu with -1 and +1 using axis arrays (axis_mu = [-1, +1])
        # On axis: sigma and pi_z are given by axis_q[:, :, 0] and axis_q[:, :, 2];
        # pi_rho/rho -> pi_rho_theta / r at mu=+1 (theta=0) and -pi_rho_theta / r at mu=-1 (theta=pi)?
        # Note: sin(theta) = sqrt(1 - mu^2), d/dtheta (sin theta) = cos(theta) = mu (+1 at mu=+1, -1 at mu=-1).
        # So lim_{sin->0} pi_rho / (r sin theta) = (pi_rho_theta / r) / mu = mu * pi_rho_theta / r!
        # Verify sign: at theta -> 0 (mu=+1), pi_rho ~ a_rho * r * theta => pi_rho_theta = +a_rho * r => ratio = +a_rho.
        # At theta -> pi (mu=-1), pi_rho ~ a_rho * r * (pi - theta) => pi_rho_theta = -a_rho * r => mu * pi_rho_theta / r = +a_rho!
        axis_q = d["axis_q"]  # (nr, 2, 3) -> [sigma, pi_rho, pi_z] at mu=[-1, +1]
        axis_q_th = d["axis_q_theta"]  # (nr, 2, 3)
        axis_wp_th = d["axis_omega_phi_theta"]  # (nr, 2)
        axis_mu = d["axis_mu"]  # [-1, +1]

        def _pad_mu(arr_open, col_minus, col_plus):
            return np.concatenate([col_minus[:, None], arr_open, col_plus[:, None]], axis=1)

        mu_aug = np.concatenate([[-1.0], mu_open, [1.0]])
        sig_m = _pad_mu(sigma, axis_q[:, 0, 0], axis_q[:, 1, 0])
        pz_m = _pad_mu(pi_z, axis_q[:, 0, 2], axis_q[:, 1, 2])
        prr_m = _pad_mu(pr_over_rho, axis_mu[0] * axis_q_th[:, 0, 1] / r_open, axis_mu[1] * axis_q_th[:, 1, 1] / r_open)
        wpr_m = _pad_mu(wp_over_rho, axis_mu[0] * axis_wp_th[:, 0] / r_open, axis_mu[1] * axis_wp_th[:, 1] / r_open)

        # Augment r with r = 0 using exact origin limits:
        # sigma(0) = -1, pi_z(0) = 0, (pi_rho/rho)(0) = origin_pion_cartesian_slopes[0],
        # (omega_phi/rho)(0): extrapolate smoothly (even in r -> quadratic from first 2 points)
        slope_rho = float(d["origin_pion_cartesian_slopes"][0])
        slope_z = float(d["origin_pion_cartesian_slopes"][1])
        r_aug = np.concatenate([[0.0], r_open])
        # Quadratic even extrapolation at r=0 for wpr_m (since omega_phi/rho is smooth and even in r at r=0)
        r0_wpr = (r_open[1] ** 2 * wpr_m[0] - r_open[0] ** 2 * wpr_m[1]) / (r_open[1] ** 2 - r_open[0] ** 2)

        def _pad_r0(arr_m, row0):
            return np.concatenate([row0[None, :], arr_m], axis=0)

        sig_full = _pad_r0(sig_m, np.full(nmu + 2, -1.0))
        pz_full = _pad_r0(pz_m, np.zeros(nmu + 2))
        prr_full = _pad_r0(prr_m, np.full(nmu + 2, slope_rho))
        wpr_full = _pad_r0(wpr_m, r0_wpr)

        self.spl_sig = RectBivariateSpline(r_aug, mu_aug, sig_full, kx=3, ky=3)
        self.spl_pz = RectBivariateSpline(r_aug, mu_aug, pz_full, kx=3, ky=3)
        self.spl_prr = RectBivariateSpline(r_aug, mu_aug, prr_full, kx=3, ky=3)
        self.spl_wpr = RectBivariateSpline(r_aug, mu_aug, wpr_full, kx=3, ky=3)
        self.r_max_tab = float(r_open[-1])
        self.slope_z = slope_z

    def eval_cartesian(self, X: np.ndarray, Y: np.ndarray, Z: np.ndarray):
        """Evaluate smooth (pi_x, pi_y, pi_z, sigma, wx, wy) at arbitrary 3D points (X, Y, Z)."""
        R = np.sqrt(X * X + Y * Y + Z * Z)
        R_safe = np.where(R > 1e-12, R, 1.0)
        MU = np.where(R > 1e-12, Z / R_safe, 1.0)
        MU = np.clip(MU, -1.0, 1.0)

        R_tab = np.minimum(R, self.r_max_tab)
        sig_i = self.spl_sig.ev(R_tab, MU)
        pz_i = self.spl_pz.ev(R_tab, MU)
        prr_i = self.spl_prr.ev(R_tab, MU)
        wpr_i = self.spl_wpr.ev(R_tab, MU)

        # Tail formulas (entry_614): pi_rho/rho = A_RHO * D_kappa(r) / r, pi_z = A_Z * (z/r) * D_1(r)
        Dk = _D_yukawa(R_safe, self.KAPPA)
        D1 = _D_yukawa(R_safe, 1.0)
        DmV = _D_yukawa(R_safe, math.sqrt(3.0))

        prr_t = self.A_RHO * Dk / R_safe
        pz_t = self.A_Z * MU * D1
        wpr_t = self.A_WPHI * DmV / R_safe
        pr_t = prr_t * np.sqrt(X * X + Y * Y)
        sig_t = np.sqrt(np.maximum(1.0 - pr_t * pr_t - pz_t * pz_t, 0.0))

        w_blend = _smoothstep(R, 8.0, 10.0)
        prr = (1.0 - w_blend) * prr_i + w_blend * prr_t
        pz = (1.0 - w_blend) * pz_i + w_blend * pz_t
        sig = (1.0 - w_blend) * sig_i + w_blend * sig_t
        wpr = (1.0 - w_blend) * wpr_i + w_blend * wpr_t

        px = prr * X
        py = prr * Y
        wx = -wpr * Y
        wy = wpr * X
        return sig, px, py, pz, wx, wy


def solve_discrete_helmholtz_3d(rhs, h: float, mV: float, xp):
    """Solve (-D4.D4 + mV^2) f = rhs via 3D FFT using exact D4 symbol."""
    N = rhs.shape[-1]
    k1d = 2.0 * np.pi * np.fft.fftfreq(N, d=h)
    keff = (8.0 * np.sin(k1d * h) - np.sin(2.0 * k1d * h)) / (6.0 * h)
    KX, KY, KZ = np.meshgrid(keff, keff, keff, indexing="ij")
    denom = xp.asarray(KX * KX + KY * KY + KZ * KZ + mV * mV)
    if rhs.ndim == 3:
        return xp.fft.ifftn(xp.fft.fftn(rhs) / denom).real
    # Exact discrete Proca vector inverse: (curl4(curl4(w)) + mV^2 w) = rhs
    # In D4 Fourier space: ((k^2 + mV^2) I - k k^T) w_hat = rhs_hat
    # => w_hat = (rhs_hat + k (k . rhs_hat) / mV^2) / (k^2 + mV^2)
    kx, ky, kz = xp.asarray(KX), xp.asarray(KY), xp.asarray(KZ)
    rx = xp.fft.fftn(rhs[0])
    ry = xp.fft.fftn(rhs[1])
    rz = xp.fft.fftn(rhs[2])
    kdotr = (kx * rx + ky * ry + kz * rz) / (mV * mV)
    out = xp.empty_like(rhs)
    out[0] = xp.fft.ifftn((rx + kx * kdotr) / denom).real
    out[1] = xp.fft.ifftn((ry + ky * kdotr) / denom).real
    out[2] = xp.fft.ifftn((rz + kz * kdotr) / denom).real
    return out


def init_p271_3d(
    ev: AxialProfileEvaluator,
    N: int,
    L: float,
    gamma_max: float,
    xp,
    delta_shear: float = 0.0,
    tor_sign: float = 1.0,
    add_periodic_images: bool = True,
    re_equilibrate_wvec: bool = True,
):
    """Build 3D rotating soliton initial state on periodic [-L/2, L/2)^3."""
    mV, g_w = math.sqrt(3.0), 15.0
    h = L / N
    c1 = -0.5 * L + (np.arange(N) + 0.5) * h
    X, Y, Z = np.meshgrid(c1, c1, c1, indexing="ij")
    R = np.sqrt(X * X + Y * Y + Z * Z)
    r_in = 0.75 * 0.5 * L
    r_out = 0.5 * L
    if gamma_max > 0.0:
        s = np.clip((R - r_in) / (r_out - r_in), 0.0, 1.0)
        gamma_np = gamma_max * s * s
    else:
        gamma_np = np.zeros_like(R)
    mask_np = R < r_in

    # Apply volume-preserving m=2 shear u_delta(x) = u(diag(e^-delta, e^delta, 1) x)
    ex = math.exp(-delta_shear)
    ey = math.exp(+delta_shear)
    sig, px, py, pz, wx, wy = ev.eval_cartesian(ex * X, ey * Y, Z)

    # Add nearest periodic Yukawa images (26 neighbors) to pion vector & w_phi for smooth periodic faces
    if add_periodic_images:
        for ix in (-1, 0, 1):
            for iy in (-1, 0, 1):
                for iz in (-1, 0, 1):
                    if ix == 0 and iy == 0 and iz == 0:
                        continue
                    Xs = ex * (X - ix * L)
                    Ys = ey * (Y - iy * L)
                    Zs = Z - iz * L
                    Rs = np.sqrt(Xs * Xs + Ys * Ys + Zs * Zs)
                    Dk = _D_yukawa(Rs, ev.KAPPA)
                    D1 = _D_yukawa(Rs, 1.0)
                    DmV = _D_yukawa(Rs, mV)
                    prr_im = ev.A_RHO * Dk / Rs
                    px += prr_im * Xs
                    py += prr_im * Ys
                    pz += ev.A_Z * (Zs / Rs) * D1
                    wpr_im = ev.A_WPHI * DmV / Rs
                    wx += -wpr_im * Ys
                    wy += wpr_im * Xs

    Phi_np = np.stack([sig, px, py, pz], axis=0)
    Phi_np /= np.sqrt(np.sum(Phi_np * Phi_np, axis=0, keepdims=True))
    Omega = ev.Omega
    # T Phi = (0, Y, -X, 0), dPhi = Omega * T Phi
    TPhi_np = np.stack([np.zeros_like(sig), Phi_np[2], -Phi_np[1], np.zeros_like(sig)], axis=0)
    dPhi_np = Omega * TPhi_np

    Phi = xp.asarray(Phi_np)
    dPhi = xp.asarray(dPhi_np)
    dxP = d1_4th(Phi, -3, h, xp)
    dyP = d1_4th(Phi, -2, h, xp)
    dzP = d1_4th(Phi, -1, h, xp)
    B0 = baryon_density(Phi, dxP, dyP, dzP, xp)
    w0 = solve_discrete_helmholtz_3d(g_w * B0, h, mV, xp)
    E_vec = -grad_4th(w0, h, xp)

    if re_equilibrate_wvec:
        # Discrete stationary vector (-D4.D4 + mV^2) w_vec = g_w * B_cur(Phi, dPhi)
        zero3 = xp.zeros((3, N, N, N), dtype=xp.float64)
        B_cur, _ = compute_interaction_force(Phi, dPhi, dxP, dyP, dzP, E_vec, zero3, g_w, xp)
        w_vec = tor_sign * solve_discrete_helmholtz_3d(g_w * B_cur, h, mV, xp)
    else:
        w_vec = xp.asarray(np.stack([tor_sign * wx, tor_sign * wy, np.zeros_like(wx)], axis=0))

    return (
        Phi,
        dPhi,
        w0,
        w_vec,
        E_vec,
        xp.asarray(gamma_np),
        (xp.asarray(X), xp.asarray(Y), xp.asarray(Z), xp.asarray(mask_np)),
    )


def measure_p271_observables(Phi, dPhi, w0, w_vec, E_vec, Phi0, Omega: float, h: float, m_pi: float, mV: float, g_w: float, coords_xp, xp, src0_norm: float | None = None):
    """Measure H, canonical Q, R=H-Omega Q, B, phase arg int (X0-iY0)(X+iY), co-rotating shape error, m=2 quad, Gauss & H_defect."""
    X, Y, Z, mask = coords_xp
    dV = h**3

    dxP = d1_4th(Phi, -3, h, xp)
    dyP = d1_4th(Phi, -2, h, xp)
    dzP = d1_4th(Phi, -1, h, xp)
    lapP = lap_4th(Phi, h, xp)
    B_w = curl_4th(w_vec, h, xp)
    B0 = baryon_density(Phi, dxP, dyP, dzP, xp)

    e_pi_kin = 0.5 * xp.sum(dPhi * dPhi, axis=0)
    e_pi_grad = -0.5 * xp.sum(Phi * lapP, axis=0)
    e_pi_mass = (m_pi**2) * (1.0 - Phi[0])
    e_proca = 0.5 * (
        xp.sum(E_vec * E_vec, axis=0)
        + xp.sum(B_w * B_w, axis=0)
        + (mV**2) * (w0 * w0 + xp.sum(w_vec * w_vec, axis=0))
    )
    H_tot = float(xp.sum(e_pi_kin + e_pi_grad + e_pi_mass + e_proca) * dV)

    # Canonical isospin charge Q = int [dPhi . TPhi + g_w w_vec . j] d^3x with discrete j = B_cur(Phi, TPhi)
    TPhi = xp.stack((xp.zeros_like(Phi[0]), Phi[2], -Phi[1], xp.zeros_like(Phi[0])), axis=0)
    j_cur, _ = compute_interaction_force(Phi, TPhi, dxP, dyP, dzP, E_vec, B_w, g_w, xp)
    Q_pi = float(xp.sum(xp.sum(dPhi * TPhi, axis=0)) * dV)
    Q_tor = float(xp.sum(g_w * xp.sum(w_vec * j_cur, axis=0)) * dV)
    Q_tot = Q_pi + Q_tor
    R_routh = H_tot - Omega * Q_tot

    B_tot = float(xp.sum(B0) * dV)
    # Phase via arg int (X0 - i Y0)(X + i Y) d^3x
    re_ph = float(xp.sum(Phi0[1] * Phi[1] + Phi0[2] * Phi[2]) * dV)
    im_ph = float(xp.sum(Phi0[1] * Phi[2] - Phi0[2] * Phi[1]) * dV)
    phase = math.atan2(im_ph, re_ph)

    # Co-rotating shape residual relative to rotating Phi0 by measured phase:
    # X_rot = cos(phase) X0 - sin(phase) Y0, Y_rot = sin(phase) X0 + cos(phase) Y0
    cp_v, sp_v = math.cos(phase), math.sin(phase)
    d0 = Phi[0] - Phi0[0]
    d1 = Phi[1] - (cp_v * Phi0[1] - sp_v * Phi0[2])
    d2 = Phi[2] - (sp_v * Phi0[1] + cp_v * Phi0[2])
    d3 = Phi[3] - Phi0[3]
    shape_l2 = math.sqrt(float(xp.sum(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3) * dV))

    # Rotation-invariant m=2 azimuthal quadrupole amplitude of |pi_perp|^2 = Phi_1^2 + Phi_2^2
    pi_p2 = Phi[1] * Phi[1] + Phi[2] * Phi[2]
    rho2 = X * X + Y * Y + 1e-30
    c2phi = (X * X - Y * Y) / rho2
    s2phi = (2.0 * X * Y) / rho2
    p2_tot = float(xp.sum(pi_p2) * dV)
    m2_re = float(xp.sum(pi_p2 * c2phi) * dV)
    m2_im = float(xp.sum(pi_p2 * s2phi) * dV)
    m2_quad_norm = math.hypot(m2_re, m2_im) / max(p2_tot, 1e-12)

    # Gauss + exact discrete quadratic defect energy H_defect = <G, (mV^2 - D4.D4)^{-1} G> / 2 (Marvin entry_656)
    G = div_4th(E_vec, h, xp) + (mV**2) * w0 - g_w * B0
    g_l2 = math.sqrt(float(xp.sum(G * G) * dV))
    denom_g = math.sqrt(float(xp.sum((g_w * B0) ** 2) * dV))
    denom_c = math.sqrt(float(xp.sum(((g_w * B0) ** 2) * mask) * dV))
    denom_0 = src0_norm if src0_norm is not None else denom_g
    g_glob = g_l2 / max(denom_g, 1e-12)
    g_abs0 = g_l2 / max(denom_0, 1e-12)
    g_core = math.sqrt(float(xp.sum((G * G) * mask) * dV)) / max(denom_c, 1e-12)
    chi = solve_discrete_helmholtz_3d(G, h, mV, xp)
    H_defect = 0.5 * float(xp.sum(G * chi) * dV)

    return {
        "H_tot": H_tot,
        "Q_pi": Q_pi,
        "Q_tor": Q_tor,
        "Q_tot": Q_tot,
        "R_routh": R_routh,
        "B_tot": B_tot,
        "phase": phase,
        "shape_l2": shape_l2,
        "m2_quad_norm": m2_quad_norm,
        "phi0_min": float(xp.min(Phi[0])),
        "gauss_rel_core": g_core,
        "gauss_rel_global": g_glob,
        "gauss_abs_rel0": g_abs0,
        "H_defect": H_defect,
        "H_defect_rel": H_defect / max(abs(H_tot), 1e-30),
        "src0_norm": denom_0,
    }


def run_p271_arm(ev, label: str, N: int, L: float, T: float, cfl: float, gamma_max: float, xp, delta_shear: float = 0.0, tor_sign: float = 1.0, sample_dt: float = 0.5):
    m_pi, mV, g_w = 1.0, math.sqrt(3.0), 15.0
    h = L / N
    n_steps = int(round(T / (cfl * h)))
    dt = T / n_steps
    sample_every = max(1, int(round(sample_dt / dt)))

    t0_wall = time.perf_counter()
    Phi, dPhi, w0, w_vec, E_vec, gamma, coords_xp = init_p271_3d(
        ev, N=N, L=L, gamma_max=gamma_max, xp=xp, delta_shear=delta_shear, tor_sign=tor_sign
    )
    Phi0 = Phi.copy()
    obs0 = measure_p271_observables(Phi, dPhi, w0, w_vec, E_vec, Phi0, ev.Omega, h, m_pi, mV, g_w, coords_xp, xp)
    src0_norm = obs0["src0_norm"]
    H0 = obs0["H_tot"]
    Q0 = obs0["Q_tot"]
    B0 = obs0["B_tot"]
    obs0["t"] = 0.0
    obs0["E_abs"] = 0.0
    obs0["ledger_rel"] = 0.0
    obs0["phase_unwrapped"] = obs0["phase"]
    obs0["phase_err"] = 0.0
    series = [obs0]

    E_abs = 0.0
    ph_prev = obs0["phase"]
    ph_unwrap = ph_prev
    max_pn = max_pt = 0.0
    nonfinite_at = None

    for step in range(1, n_steps + 1):
        Phi, dPhi, w0, w_vec, E_vec, dE_abs, pn, pt = rk4_step(
            Phi, dPhi, w0, w_vec, E_vec, gamma, dt, h, m_pi, mV, g_w, xp
        )
        E_abs += dE_abs
        if pn > max_pn:
            max_pn = pn
        if pt > max_pt:
            max_pt = pt
        if step % sample_every == 0 or step == n_steps:
            t_cur = step * dt
            obs = measure_p271_observables(Phi, dPhi, w0, w_vec, E_vec, Phi0, ev.Omega, h, m_pi, mV, g_w, coords_xp, xp, src0_norm=src0_norm)
            if not math.isfinite(obs["H_tot"]) or not math.isfinite(obs["Q_tot"]):
                nonfinite_at = t_cur
                break
            dph = obs["phase"] - ph_prev
            if dph > math.pi:
                dph -= 2.0 * math.pi
            elif dph < -math.pi:
                dph += 2.0 * math.pi
            ph_unwrap += dph
            ph_prev = obs["phase"]
            obs["t"] = t_cur
            obs["E_abs"] = E_abs
            obs["ledger_rel"] = abs(obs["H_tot"] + E_abs - H0) / max(abs(H0), 1e-30)
            obs["phase_unwrapped"] = ph_unwrap
            obs["phase_err"] = ph_unwrap - (-ev.Omega * t_cur)
            series.append(obs)

    if hasattr(xp, "cuda"):
        xp.cuda.Stream.null.synchronize()
    wall_s = time.perf_counter() - t0_wall
    complete = (nonfinite_at is None) and (abs(series[-1]["t"] - T) <= 1e-9)
    ts = np.array([s["t"] for s in series])
    phs = np.array([s["phase_unwrapped"] for s in series])
    omega_fit = -float(np.polyfit(ts, phs, 1)[0]) if len(ts) >= 2 else None
    summary = {
        "label": label,
        "N": N,
        "L": L,
        "h": h,
        "T": T,
        "cfl": cfl,
        "gamma_max": gamma_max,
        "delta_shear": delta_shear,
        "tor_sign": tor_sign,
        "wall_s": wall_s,
        "complete": complete,
        "nonfinite_at": nonfinite_at,
        "H0": H0,
        "Q0": Q0,
        "Q0_pi": obs0["Q_pi"],
        "Q0_tor": obs0["Q_tor"],
        "R0": obs0["R_routh"],
        "B0": B0,
        "Omega_ref": ev.Omega,
        "Omega_fit": omega_fit,
        "Omega_rel_err": abs(omega_fit - ev.Omega) / ev.Omega if omega_fit is not None else None,
        "max_phase_err": max(abs(s["phase_err"]) for s in series),
        "max_shape_l2": max(s["shape_l2"] for s in series),
        "m2_quad_t0": obs0["m2_quad_norm"],
        "max_m2_quad": max(s["m2_quad_norm"] for s in series),
        "max_Q_rel": max(abs(s["Q_tot"] - Q0) / max(abs(Q0), 1e-12) for s in series),
        "max_B_rel": max(abs(s["B_tot"] - B0) / max(abs(B0), 1e-12) for s in series),
        "max_ledger_rel": max(s["ledger_rel"] for s in series),
        "abs_frac": E_abs / H0 if H0 > 0 else None,
        "max_gauss_rel_core": max(s["gauss_rel_core"] for s in series),
        "max_gauss_rel_global": max(s["gauss_rel_global"] for s in series),
        "max_gauss_abs_rel0": max(s["gauss_abs_rel0"] for s in series),
        "final_gauss_abs_rel0": series[-1]["gauss_abs_rel0"],
        "max_H_defect": max(s["H_defect"] for s in series),
        "final_H_defect": series[-1]["H_defect"],
        "max_H_defect_rel": max(s["H_defect"] for s in series) / max(abs(H0), 1e-30),
        "final_H_defect_rel": series[-1]["H_defect"] / max(abs(H0), 1e-30),
        "max_pre_norm_err": max_pn,
        "max_pre_tang_err": max_pt,
    }
    om_s = f"{omega_fit:.5f}" if omega_fit is not None else "None"
    err_s = f"{summary['Omega_rel_err']*100:.3f}%" if summary["Omega_rel_err"] is not None else "None"
    print(
        f"[{label}] ok={complete} H0={H0:.4f} Q0={Q0:.4f} (pi={obs0['Q_pi']:.4f}, tor={obs0['Q_tor']:.4f}) R0={obs0['R_routh']:.4f} "
        f"B0={B0:.5f} Om_fit={om_s} (err={err_s}) shape={summary['max_shape_l2']:.4f} m2={summary['m2_quad_t0']:.4f}->{summary['max_m2_quad']:.4f} "
        f"dQ={summary['max_Q_rel']:.3e} ledg={summary['max_ledger_rel']:.2e} G0={summary['max_gauss_abs_rel0']:.3e}(end={summary['final_gauss_abs_rel0']:.3e}) Hd/H0={summary['max_H_defect_rel']:.2e} ({wall_s:.1f}s)",
        flush=True,
    )
    return {"summary": summary, "series": series}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("m13_5_p271_results.json"))
    ap.add_argument("--cpu-init-only", action="store_true")
    ap.add_argument("--cfl", type=float, default=0.18)
    args = ap.parse_args()

    ev = AxialProfileEvaluator(args.npz)
    print(f"Loaded p271_upper.npz: Omega={ev.Omega:.8f}, J_ref={ev.J_ref:.6f}, E_ref={ev.E_ref:.6f}", flush=True)

    if args.cpu_init_only:
        # Fast t=0 CPU invariant check (N=64, L=12) + m=2 shear bound + toroidal reversal
        N, L = 64, 12.0
        h = L / N
        st0 = init_p271_3d(ev, N, L, 0.0, np, delta_shear=0.0, tor_sign=1.0)
        o0 = measure_p271_observables(st0[0], st0[1], st0[2], st0[3], st0[4], st0[0], ev.Omega, h, 1.0, math.sqrt(3.0), 15.0, st0[6], np)
        st_sh = init_p271_3d(ev, N, L, 0.0, np, delta_shear=0.05, tor_sign=1.0)
        o_sh = measure_p271_observables(st_sh[0], st_sh[1], st_sh[2], st_sh[3], st_sh[4], st_sh[0], ev.Omega, h, 1.0, math.sqrt(3.0), 15.0, st_sh[6], np)
        st_rev = init_p271_3d(ev, N, L, 0.0, np, delta_shear=0.0, tor_sign=-1.0)
        o_rev = measure_p271_observables(st_rev[0], st_rev[1], st_rev[2], st_rev[3], st_rev[4], st_rev[0], ev.Omega, h, 1.0, math.sqrt(3.0), 15.0, st_rev[6], np)
        dR = o_sh["R_routh"] - o0["R_routh"]
        lb = (math.cosh(0.10) - 1.0) * 6.93425
        print(f"CPU t=0 (N={N}, L={L}): H={o0['H_tot']:.5f} (ref {ev.E_ref:.5f}), Q={o0['Q_tot']:.5f} (ref {ev.J_ref:.5f}), Q_pi={o0['Q_pi']:.5f}, Q_tor={o0['Q_tor']:.5f}, B={o0['B_tot']:.5f}, Gg={o0['gauss_rel_global']:.2e}")
        print(f"  m=2 shear (delta=0.05): Delta R = {dR:.6f} vs Marvin lower bound {lb:.6f} (ratio={dR/lb:.4f})")
        print(f"  Toroidal reversal: Delta H = {o_rev['H_tot'] - o0['H_tot']:.3e}, Delta Q = {o_rev['Q_tot'] - o0['Q_tot']:.5f} vs -2 Q_tor = {-2*o0['Q_tor']:.5f}")
        return

    import cupy as cp
    dev = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    backend = f"cupy-{cp.__version__} ({dev})"
    print(f"M13.5 / P271 GPU Suite on {backend}, cfl={args.cfl}", flush=True)

    # ~4 full rotations: 4 * 2*pi / 0.935047 = 26.88 -> T = 27.0!
    runs = {}
    # 1. Baseline L=16, N=128 (h=0.125): unsponged periodic AND sponged
    runs["L16_N128_per"] = run_p271_arm(ev, "L16_N128_per", 128, 16.0, T=27.0, cfl=args.cfl, gamma_max=0.0, xp=cp)
    runs["L16_N128_spg"] = run_p271_arm(ev, "L16_N128_spg", 128, 16.0, T=27.0, cfl=args.cfl, gamma_max=1.5, xp=cp)
    # 2. m=2 shear perturbation (delta=0.05) on L=16, N=128 (periodic)
    runs["L16_N128_shear005"] = run_p271_arm(ev, "L16_N128_shear005", 128, 16.0, T=27.0, cfl=args.cfl, gamma_max=0.0, xp=cp, delta_shear=0.05)
    # 3. Toroidal sign-reversal control on L=16, N=128 (periodic)
    runs["L16_N128_tor_rev"] = run_p271_arm(ev, "L16_N128_tor_rev", 128, 16.0, T=27.0, cfl=args.cfl, gamma_max=0.0, xp=cp, tor_sign=-1.0)
    # 4. Larger box isolation L=20, N=160 (h=0.125, periodic)
    runs["L20_N160_per"] = run_p271_arm(ev, "L20_N160_per", 160, 20.0, T=27.0, cfl=args.cfl, gamma_max=0.0, xp=cp)
    # 5. Grid refinement L=16, N=160 (h=0.100, periodic)
    runs["L16_N160_per"] = run_p271_arm(ev, "L16_N160_per", 160, 16.0, T=27.0, cfl=args.cfl, gamma_max=0.0, xp=cp)

    payload = {
        "task": "M13.5 / P271 3D GPU Dynamics",
        "backend": backend,
        "npz_sha256": "837c66aba378543bd2b375daabf7f1d2f30d61909b70034c8114304fc7b146a6",
        "Omega_ref": ev.Omega,
        "J_ref": ev.J_ref,
        "E_ref": ev.E_ref,
        "runs": runs,
    }
    args.out.write_text(json.dumps(payload, indent=2, allow_nan=False))
    print(f"Saved strict RFC-8259 JSON to {args.out}", flush=True)


if __name__ == "__main__":
    main()
