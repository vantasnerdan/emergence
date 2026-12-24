#!/usr/bin/env python3
"""
M13.7 Exact Continuum 3D Finite-Distance Maxwell Electric Dipole Reference (PR #840 § 4.5).

Computes the exact 3D continuum Maxwell fields of the compact conserved electric dipole source
  P(t, x) = e_y * f(t) * g(r),  J = d_t P,  rho_J = -div P,
  f(t) = sin^4(pi * t / t_off) * 1_{(0, t_off)}(t),  t_off = 1.0,
  g(r) = exp(-r^2 / (2 * sigma^2)) * chi_{C^2}(r / b),  sigma = 0.40, b = 1.40 (taper [1.05, 1.40]),
on the node-centered continuum periodic spectral Fourier limit (exact k-space evolution with zero
grid dispersion), evaluating:
  - Equatorial receivers at r_1 = 1.75 (gate [1.0, 4.5]) and r_2 = 3.50 (gate [2.5, 6.2]) along +x:
    E_co = E_y, B_co = B_z, RMS impedance |E_co|_rms / |B_co|_rms, and 3-point parabolic peak delay.
  - On-axis longitudinal diagnostic along +y at r_1 = 1.75 and r_2 = 3.50 (ratio |E_y|_rms / |E_eq|_rms).

Zero 5D P282 evolution — pure 3D continuum Maxwell analytic reference.
"""
from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

SIGMA_S = 0.40
B_SUPP = 1.40
R_TAP_IN = 1.05
T_OFF = 1.0
R1_REC = 1.75
R2_REC = 3.50
GATE1 = (1.0, 4.5)
GATE2 = (2.5, 6.2)


def smooth_quintic_taper(r: np.ndarray, r_in: float = R_TAP_IN, r_out: float = B_SUPP) -> np.ndarray:
    s = np.clip((r - r_in) / (r_out - r_in), 0.0, 1.0)
    return 1.0 - 10.0 * (s**3) + 15.0 * (s**4) - 6.0 * (s**5)


def source_spatial_profile(r: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * (r / SIGMA_S) ** 2) * smooth_quintic_taper(r)


def f_env(t: np.ndarray) -> np.ndarray:
    t = np.asarray(t, dtype=np.float64)
    m = (t > 0.0) & (t < T_OFF)
    out = np.zeros_like(t)
    out[m] = np.sin(math.pi * t[m] / T_OFF) ** 4
    return out


def fp_env(t: np.ndarray) -> np.ndarray:
    t = np.asarray(t, dtype=np.float64)
    m = (t > 0.0) & (t < T_OFF)
    out = np.zeros_like(t)
    s = np.sin(math.pi * t[m] / T_OFF)
    c = np.cos(math.pi * t[m] / T_OFF)
    out[m] = 4.0 * (math.pi / T_OFF) * (s**3) * c
    return out


def parabolic_peak_time(times: np.ndarray, vals: np.ndarray, t_lo: float, t_hi: float) -> tuple[float, float]:
    """Time of largest |vals| inside [t_lo, t_hi], refined by 3-point parabola around the discrete max."""
    mask = (times >= t_lo - 1e-9) & (times <= t_hi + 1e-9)
    tg = times[mask]
    vg = np.abs(vals[mask])
    i = int(np.argmax(vg))
    if 0 < i < len(tg) - 1:
        y0, y1, y2 = float(vg[i - 1]), float(vg[i]), float(vg[i + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-30:
            delta = 0.5 * (y0 - y2) / denom
            delta = max(-1.0, min(1.0, delta))
            dt = float(tg[i + 1] - tg[i])
            return float(tg[i] + delta * dt), float(y1 - 0.25 * (y0 - y2) * delta)
    return float(tg[i]), float(vg[i])


def compute_continuum_dipole_reference(dt_rec: float = 0.02, T_end: float = 7.0, nk: int = 800, k_max: float = 40.0) -> dict[str, Any]:
    """
    Exact 3D continuum Maxwell solution via spherical Bessel / radial Fourier-Hankel quadrature
    for the spherically symmetric compact dipole density g(r) (zero periodic box error, zero grid dispersion!).

    In k-space, for P = e_y * f(t) * g(r) with radial Fourier transform G(k) = int d^3x e^{-ik.x} g(r)
      = 4*pi * int_0^b r^2 g(r) sin(kr)/(kr) dr:
      - Transverse electric field: E_T(k, t) = -(I - k_hat k_hat^T) e_y * G(k) * I_E(k, t)
        where I_E(k, t) = int_0^{min(t, T_OFF)} cos(k*(t - s)) f'(s) ds
      - Longitudinal electric field: E_L(k, t) = -(k_hat k_hat^T) e_y * G(k) * f(t)   (= 0 for t >= T_OFF!)
      - Magnetic field: B(k, t) = (i k x e_y / k) * G(k) * I_B(k, t)
        where I_B(k, t) = int_0^{min(t, T_OFF)} sin(k*(t - s)) f'(s) ds
    Inverse 3D Fourier transform at r*e_x (equator, y=z=0) and r*e_y (dipole axis, x=z=0):
      Using spherical averages over solid angle:
        int dOmega/(4*pi) e^{i k r cos th} = j_0(kr)
        int dOmega/(4*pi) cos^2(th) e^{i k r cos th} = j_0(kr) - 2 j_1(kr)/(kr)
        int dOmega/(4*pi) sin^2(th) cos^2(phi) e^{i k r cos th} = j_1(kr)/(kr)
      Wait: for equatorial point x = (r, 0, 0), k_hat_y^2 = sin^2(th) cos^2(phi), so:
        (1 - k_hat_y^2) -> j_0(kr) - j_1(kr)/(kr)
        (i k_x / k)     -> -j_1(kr)  (since int dOmega/(4*pi) i cos(th) e^{i k r cos th} = -j_1(kr))
      And for axial point y = (0, r, 0), k_hat_y^2 = cos^2(th), so:
        (1 - k_hat_y^2) -> 2 j_1(kr)/(kr)
    """
    # 1. High-accuracy radial transform G(k) on [0, B_SUPP] via Gauss-Legendre quadrature
    u_r, w_r = np.polynomial.legendre.leggauss(256)
    r_q = 0.5 * B_SUPP * (u_r + 1.0)
    wr_q = 0.5 * B_SUPP * w_r
    g_q = source_spatial_profile(r_q)

    ks = np.linspace(k_max / nk, k_max, nk)
    dk = ks[1] - ks[0]
    kr_q = ks[:, None] * r_q[None, :]
    sinc_kr = np.sin(kr_q) / kr_q
    G_k = 4.0 * math.pi * np.sum(wr_q[None, :] * (r_q[None, :] ** 2) * g_q[None, :] * sinc_kr, axis=1)

    # 2. Exact time convolution I_E(k, t), I_B(k, t) via Gauss-Legendre on [0, min(t, T_OFF)]
    u_s, w_s = np.polynomial.legendre.leggauss(96)
    times = np.arange(0.0, T_end + 1e-9, dt_rec)
    nt = len(times)
    I_E = np.zeros((nt, nk), dtype=np.float64)
    I_B = np.zeros((nt, nk), dtype=np.float64)
    for it, t in enumerate(times):
        t_hi = min(float(t), T_OFF)
        if t_hi <= 0.0:
            continue
        s_q = 0.5 * t_hi * (u_s + 1.0)
        ws_q = 0.5 * t_hi * w_s
        fp_q = fp_env(s_q)
        arg = ks[:, None] * (t - s_q[None, :])
        I_E[it] = np.sum(ws_q[None, :] * np.cos(arg) * fp_q[None, :], axis=1)
        I_B[it] = np.sum(ws_q[None, :] * np.sin(arg) * fp_q[None, :], axis=1)

    def eval_at_r(R: float) -> dict[str, np.ndarray]:
        x = ks * R
        j0 = np.sin(x) / x
        j1 = (np.sin(x) / x - np.cos(x)) / x
        # Inverse 3D FT factor: 4*pi / (2*pi)^3 * k^2 dk = k^2 dk / (2*pi^2)
        wt = (ks**2) * dk / (2.0 * math.pi**2) * G_k
        # Equatorial E_y (t >= T_OFF: E_L == 0, and even for t < T_OFF include E_L = -f(t) * int k_y^2 ...)
        f_t = f_env(times)
        E_eq = -(I_E @ (wt * (j0 - j1 / x))) - f_t * float(np.sum(wt * (j1 / x)))
        # Magnetic B_z = d_x A_y: in k-space (i k_x) A_y, with int dOmega/(4*pi) (i cos th) e^{i k r cos th} = -j_1(kr),
        # and A_y(k, t) = +I_B/k * G(k) -> B_eq = -(I_B @ (wt * j1)), giving E_eq * B_eq > 0 (outward +x Poynting)!
        B_eq = -(I_B @ (wt * j1))
        # Axial E_y at (0, R, 0)
        E_ax = -(I_E @ (wt * (2.0 * j1 / x))) - f_t * float(np.sum(wt * (j0 - 2.0 * j1 / x)))
        return {"E_eq": E_eq, "B_eq": B_eq, "E_ax": E_ax}

    tr1 = eval_at_r(R1_REC)
    tr2 = eval_at_r(R2_REC)

    def gate_rms(vals: np.ndarray, g: tuple[float, float]) -> float:
        m = (times >= g[0] - 1e-9) & (times <= g[1] + 1e-9)
        return float(np.sqrt(np.mean(vals[m] ** 2)))

    eb_r1 = gate_rms(tr1["E_eq"], GATE1) / gate_rms(tr1["B_eq"], GATE1)
    eb_r2 = gate_rms(tr2["E_eq"], GATE2) / gate_rms(tr2["B_eq"], GATE2)
    ax_r1 = gate_rms(tr1["E_ax"], GATE1) / gate_rms(tr1["E_eq"], GATE1)
    ax_r2 = gate_rms(tr2["E_ax"], GATE2) / gate_rms(tr2["E_eq"], GATE2)
    tp1, pk1 = parabolic_peak_time(times, tr1["E_eq"], *GATE1)
    tp2, pk2 = parabolic_peak_time(times, tr2["E_eq"], *GATE2)
    # Check Poynting sign at r2 peak
    i_pk2 = int(np.argmin(np.abs(times - tp2)))
    poynt_sign = 1.0 if (tr2["E_eq"][i_pk2] * tr2["B_eq"][i_pk2]) > 0.0 else -1.0

    return {
        "r1": R1_REC, "r2": R2_REC, "gate1": list(GATE1), "gate2": list(GATE2),
        "E_over_B_r1": eb_r1, "E_over_B_r2": eb_r2,
        "t_peak_r1": tp1, "t_peak_r2": tp2, "peak_delay": tp2 - tp1,
        "poynting_sign_r2_peak": poynt_sign,
        "axial_over_eq_rms_r1": ax_r1, "axial_over_eq_rms_r2": ax_r2,
    }


if __name__ == "__main__":
    ref = compute_continuum_dipole_reference()
    print(json.dumps(ref, indent=2))
