#!/usr/bin/env python3
"""
M13.2 auditable physics module: (3+1)D Adkins-Nappi massive-vector chiral soliton.

Implements the exact pinned v0.1.0 (e627fb6) Adkins-Nappi action in units
f_pi = hbar = c = 1, spacetime signature (+,-,-,-), Euclidean internal eps_{abcd}
(eps_{0123} = +1), U = phi_0 + i phi_vec . tau (Phi in S^3 subset R^4, Phi.Phi = 1),
and massive Proca 4-vector omega_mu = (w0, -w_vec):

    L = (1/2) (d_mu Phi . d^mu Phi) - m_pi^2 (1 - phi_0)
        - (1/4) Omega_{mu nu} Omega^{mu nu} + (1/2) m_V^2 omega_mu omega^mu
        - g_omega omega_mu B^mu

    B^mu = -(1 / (12 pi^2)) eps^{mu nu rho sig} eps_{a b c d}
           Phi_a d_nu Phi_b d_rho Phi_c d_sig Phi_d

    Box Phi_a = m_pi^2 delta_{a0} + F_int_a - lambda Phi_a
    F_int_a = -(g_omega / (2 pi^2)) [
        E_x (Phi x dy x dz) + E_y (Phi x dz x dx) + E_z (Phi x dx x dy)
        - B_x (Phi x dt x dx) - B_y (Phi x dt x dy) - B_z (Phi x dt x dz)
    ]_a
    lambda = Phi . (Delta_4 Phi + m_pi^2 e_0) + |d_t Phi|^2   (Phi . F_int == 0)

    d_t w_vec = -E_vec - D_4(w0)
    d_t E_vec = D_4 x (D_4 x w_vec) + m_V^2 w_vec - g_omega B_cur - gamma E_vec
    d_t w0    = -D_4 . w_vec

Discretization:
  - Cell-centered periodic grid x_i = -L/2 + (i + 1/2) h.
  - D_4: 4th-order skew-symmetric central first derivative (used for grad, div, curl, B^mu, F_int).
  - Delta_4: 5-point 4th-order symmetric negative-definite Laplacian (distinct from D_4 . D_4).
  - Off-constraint positive energy ledger uses -(1/2) Phi . Delta_4 Phi for pion gradients so
    semidiscrete dH/dt = -int gamma (|d_t Phi|^2 + |E_vec|^2) d^3x even if G != 0.
  - Because ledger closure does not clear Gauss drift (and dG/dt = -D_4.(gamma E) - g_w(d_t B^0 + D_4.B)),
    both interior-core (r < 0.75 L/2, where gamma == 0) and full-volume Gauss residuals are reported.

Works transparently with NumPy (CPU) or CuPy (GPU) via the `xp` array module.
"""

from __future__ import annotations

import math
import numpy as np
import scipy.integrate as spi


def solve_static_hedgehog_bvp(
    mV: float = math.sqrt(3.0),
    g_w: float = 15.0,
    m_pi: float = 1.0,
    R_max: float = 16.0,
    tol: float = 1e-9,
):
    """Solve the static B=1 Adkins-Nappi radial BVP (Set A certified in M13.1)."""
    c_coup = g_w / (2.0 * math.pi**2)
    r_min = 1e-3
    r_mesh = np.unique(np.concatenate([np.geomspace(r_min, 2.0, 180), np.linspace(2.0, R_max, 180)]))

    def ode(r, y):
        F, Fp, w, wp = y
        sF = np.sin(F)
        s2F = np.sin(2.0 * F)
        Fpp = -2.0 * Fp / r + s2F / (r**2) + (m_pi**2) * sF + c_coup * wp * (sF**2) / (r**2)
        wpp = -2.0 * wp / r + (mV**2) * w + c_coup * Fp * (sF**2) / (r**2)
        return np.vstack([Fp, Fpp, wp, wpp])

    def bc(ya, yb):
        Fa, Fpa, wa, wpa = ya
        Fb, Fpb, wb, wpb = yb
        bc_F0 = (Fa - math.pi) - Fpa * r_min
        bc_w0 = wpa - (1.0 / 3.0) * (mV**2 * wa + c_coup * (Fpa**3)) * r_min
        kr = m_pi * R_max
        slope_F = (kr**2 + 2.0 * kr + 2.0) / (R_max * (1.0 + kr))
        return np.array([bc_F0, bc_w0, Fpb + slope_F * Fb, wpb + (mV + 1.0 / R_max) * wb])

    F0 = 2.0 * np.arctan((0.8 / r_mesh) ** 2) * np.exp(-0.4 * m_pi * r_mesh)
    w0 = 0.8 * np.exp(-0.5 * mV * r_mesh) / (1.0 + r_mesh**2)
    y0 = np.vstack([F0, np.gradient(F0, r_mesh), w0, np.gradient(w0, r_mesh)])
    sol = spi.solve_bvp(ode, bc, r_mesh, y0, tol=tol, bc_tol=1e-11, max_nodes=30000)
    if not sol.success:
        raise RuntimeError(f"Static BVP failed: {sol.message}")
    return sol


def d1_4th(f, axis: int, h: float, xp):
    """4th-order skew-symmetric periodic central first derivative D_4 along `axis`."""
    return (
        -xp.roll(f, -2, axis=axis)
        + 8.0 * xp.roll(f, -1, axis=axis)
        - 8.0 * xp.roll(f, 1, axis=axis)
        + xp.roll(f, 2, axis=axis)
    ) / (12.0 * h)


def lap_4th(f, h: float, xp):
    """5-point 4th-order symmetric negative-definite periodic 3D Laplacian Delta_4."""
    inv = 1.0 / (12.0 * h * h)
    out = -90.0 * f
    for ax in (-3, -2, -1):
        out = out + (
            -xp.roll(f, -2, axis=ax)
            + 16.0 * xp.roll(f, -1, axis=ax)
            + 16.0 * xp.roll(f, 1, axis=ax)
            - xp.roll(f, 2, axis=ax)
        )
    return out * inv


def curl_4th(v, h: float, xp):
    """4th-order periodic curl using D_4 on shape (3, N, N, N)."""
    vx, vy, vz = v[0], v[1], v[2]
    cx = d1_4th(vz, -2, h, xp) - d1_4th(vy, -1, h, xp)
    cy = d1_4th(vx, -1, h, xp) - d1_4th(vz, -3, h, xp)
    cz = d1_4th(vy, -3, h, xp) - d1_4th(vx, -2, h, xp)
    return xp.stack((cx, cy, cz), axis=0)


def div_4th(v, h: float, xp):
    """4th-order periodic divergence using D_4 on shape (3, N, N, N)."""
    return d1_4th(v[0], -3, h, xp) + d1_4th(v[1], -2, h, xp) + d1_4th(v[2], -1, h, xp)


def grad_4th(s, h: float, xp):
    """4th-order periodic gradient using D_4 on shape (N, N, N)."""
    return xp.stack((d1_4th(s, -3, h, xp), d1_4th(s, -2, h, xp), d1_4th(s, -1, h, xp)), axis=0)


def cross4(u, v, w, xp):
    """4D Euclidean Hodge cross product C_a = eps_{a b c d} u_b v_c w_d for shape (4, ...)."""
    u0, u1, u2, u3 = u[0], u[1], u[2], u[3]
    v0, v1, v2, v3 = v[0], v[1], v[2], v[3]
    w0, w1, w2, w3 = w[0], w[1], w[2], w[3]
    m01 = v0 * w1 - v1 * w0
    m02 = v0 * w2 - v2 * w0
    m03 = v0 * w3 - v3 * w0
    m12 = v1 * w2 - v2 * w1
    m13 = v1 * w3 - v3 * w1
    m23 = v2 * w3 - v3 * w2
    c0 = u1 * m23 - u2 * m13 + u3 * m12
    c1 = -(u0 * m23 - u2 * m03 + u3 * m02)
    c2 = u0 * m13 - u1 * m03 + u3 * m01
    c3 = -(u0 * m12 - u1 * m02 + u2 * m01)
    return xp.stack((c0, c1, c2, c3), axis=0)


def baryon_density(Phi, dxPhi, dyPhi, dzPhi, xp):
    """Discrete B^0 = -(1/(2 pi^2)) det(Phi, dxPhi, dyPhi, dzPhi)."""
    c = cross4(dxPhi, dyPhi, dzPhi, xp)
    return -xp.sum(Phi * c, axis=0) / (2.0 * math.pi**2)


def compute_interaction_force(Phi, dPhi, dxPhi, dyPhi, dzPhi, E_vec, B_vec, g_w: float, xp, mag_sign: float = 1.0):
    """
    Compute exact topological baryon spatial current B_cur and Lorentz-like force F_int.
    `mag_sign` is 1.0 for the physical action; 0.0 or -1.0 are exposing mutation controls.
    """
    inv_2pi2 = 1.0 / (2.0 * math.pi**2)
    c_yz = cross4(Phi, dyPhi, dzPhi, xp)
    c_zx = cross4(Phi, dzPhi, dxPhi, xp)
    c_xy = cross4(Phi, dxPhi, dyPhi, xp)
    c_tx = cross4(Phi, dPhi, dxPhi, xp)
    c_ty = cross4(Phi, dPhi, dyPhi, xp)
    c_tz = cross4(Phi, dPhi, dzPhi, xp)

    Bx_cur = -xp.sum(dPhi * c_yz, axis=0) * inv_2pi2
    By_cur = -xp.sum(dPhi * c_zx, axis=0) * inv_2pi2
    Bz_cur = -xp.sum(dPhi * c_xy, axis=0) * inv_2pi2
    B_cur = xp.stack((Bx_cur, By_cur, Bz_cur), axis=0)

    F_int = (-g_w * inv_2pi2) * (
        E_vec[0] * c_yz + E_vec[1] * c_zx + E_vec[2] * c_xy
        - mag_sign * (B_vec[0] * c_tx + B_vec[1] * c_ty + B_vec[2] * c_tz)
    )
    return B_cur, F_int


def verify_magnetic_force_p268() -> dict:
    """
    Nonzero magnetic-force unit test (per Gate G2): energy conservation and tangency
    hold even if B_vec is dropped or sign-flipped, so we directly check F_int against
    P268's exact rotating toroidal backreaction at equatorial point (r, 0, 0).
    """
    r = 0.7
    F = 1.3
    Fp = -1.9
    wp = -0.8
    psip = 0.45
    Om = 0.4
    g_w = 15.0

    Phi = np.array([math.cos(F), math.sin(F), 0.0, 0.0]).reshape(4, 1)
    dPhi = np.array([0.0, 0.0, -Om * math.sin(F), 0.0]).reshape(4, 1)
    dxPhi = np.array([-math.sin(F) * Fp, math.cos(F) * Fp, 0.0, 0.0]).reshape(4, 1)
    dyPhi = np.array([0.0, 0.0, math.sin(F) / r, 0.0]).reshape(4, 1)
    dzPhi = np.array([0.0, 0.0, 0.0, math.sin(F) / r]).reshape(4, 1)
    E_vec = np.array([-wp, 0.0, 0.0]).reshape(3, 1)
    B_vec = np.array([0.0, 0.0, Om * psip / r]).reshape(3, 1)
    eF = np.array([-math.sin(F), math.cos(F), 0.0, 0.0])

    # Exact P268 equatorial projection: (g_w/(2 pi^2)) * (Om^2 * psip - wp) * sin^2(F) / r^2
    expected_F_proj = (g_w / (2.0 * math.pi**2)) * (Om**2 * psip - wp) * (math.sin(F) ** 2) / (r**2)
    expected_By = -Om * (Fp * (math.sin(F) ** 2)) / (2.0 * math.pi**2 * r)

    B_cur, F_phys = compute_interaction_force(Phi, dPhi, dxPhi, dyPhi, dzPhi, E_vec, B_vec, g_w, np, mag_sign=1.0)
    _, F_drop = compute_interaction_force(Phi, dPhi, dxPhi, dyPhi, dzPhi, E_vec, B_vec, g_w, np, mag_sign=0.0)
    _, F_flip = compute_interaction_force(Phi, dPhi, dxPhi, dyPhi, dzPhi, E_vec, B_vec, g_w, np, mag_sign=-1.0)

    proj_phys = float(np.dot(F_phys[:, 0], eF))
    proj_drop = float(np.dot(F_drop[:, 0], eF))
    proj_flip = float(np.dot(F_flip[:, 0], eF))
    err_phys = abs(proj_phys - expected_F_proj)
    err_By = abs(float(B_cur[1, 0]) - expected_By)
    err_drop = abs(proj_drop - expected_F_proj)
    err_flip = abs(proj_flip - expected_F_proj)
    ok = (err_phys < 1e-12) and (err_By < 1e-12) and (err_drop > 1e-2) and (err_flip > 1e-2)
    return {
        "pass": ok,
        "expected_F_proj": expected_F_proj,
        "computed_F_proj": proj_phys,
        "err_phys": err_phys,
        "err_By": err_By,
        "mutation_drop_err": err_drop,
        "mutation_flip_err": err_flip,
    }


def solve_discrete_gauss_w0(B0, h: float, mV: float, g_w: float, xp):
    """Solve (-D_4 . D_4(w0) + mV^2 w0) = g_w B0 to machine precision via 3D FFT."""
    if g_w == 0.0:
        return xp.zeros_like(B0)
    N = B0.shape[0]
    k1d = 2.0 * math.pi * xp.fft.fftfreq(N, d=h)
    keff = (8.0 * xp.sin(k1d * h) - xp.sin(2.0 * k1d * h)) / (6.0 * h)
    keff_r = keff[: N // 2 + 1]
    denom = keff[:, None, None] ** 2 + keff[None, :, None] ** 2 + keff_r[None, None, :] ** 2 + mV**2
    rhs_hat = xp.fft.rfftn(g_w * B0)
    return xp.fft.irfftn(rhs_hat / denom, s=(N, N, N))


def init_3d_soliton(
    sol,
    N: int,
    L: float,
    arm: str,
    mV: float,
    g_w: float,
    gamma_max: float,
    xp,
):
    """Initialize cell-centered 3D Cartesian soliton for arms A0, A1, A2, or C0."""
    h = L / N
    coords = -0.5 * L + (np.arange(N, dtype=np.float64) + 0.5) * h
    X, Y, Z = np.meshgrid(coords, coords, coords, indexing="ij")

    if arm in ("A0", "C0"):
        Xp, Yp, Zp = X, Y, Z
    elif arm == "A1":
        Xp, Yp, Zp = 1.05 * X, 1.05 * Y, 1.05 * Z
    elif arm == "A2":
        Xp, Yp, Zp = math.exp(0.05) * X, math.exp(-0.05) * Y, Z
    else:
        raise ValueError(f"Unknown arm: {arm}")

    rp = np.sqrt(Xp**2 + Yp**2 + Zp**2)
    r_max_bvp = float(sol.x[-1])
    F = np.zeros_like(rp)
    mask_in = rp <= r_max_bvp
    mask_core = rp < float(sol.x[0])
    F_core_slope = float(sol.sol(float(sol.x[0]))[1])
    F[mask_in] = sol.sol(np.clip(rp[mask_in], float(sol.x[0]), r_max_bvp))[0]
    F[mask_core] = math.pi + F_core_slope * rp[mask_core]

    sF = np.sin(F)
    inv_r = 1.0 / np.maximum(rp, 1e-30)
    Phi_np = np.stack((np.cos(F), sF * Xp * inv_r, sF * Yp * inv_r, sF * Zp * inv_r), axis=0)
    Phi_np /= np.sqrt(np.sum(Phi_np**2, axis=0, keepdims=True))

    R_grid = np.sqrt(X**2 + Y**2 + Z**2)
    r_sponge = 0.75 * 0.5 * L
    s_sp = np.clip((R_grid - r_sponge) / (0.25 * 0.5 * L), 0.0, 1.0)
    gamma_np = gamma_max * (s_sp**2)
    interior_mask_np = R_grid < r_sponge

    Phi = xp.asarray(Phi_np, dtype=xp.float64)
    dPhi = xp.zeros_like(Phi)
    w_vec = xp.zeros((3, N, N, N), dtype=xp.float64)
    dxPhi = d1_4th(Phi, -3, h, xp)
    dyPhi = d1_4th(Phi, -2, h, xp)
    dzPhi = d1_4th(Phi, -1, h, xp)
    B0 = baryon_density(Phi, dxPhi, dyPhi, dzPhi, xp)
    g_eff = 0.0 if arm == "C0" else g_w
    w0 = solve_discrete_gauss_w0(B0, h, mV, g_eff, xp)
    E_vec = -grad_4th(w0, h, xp)
    gamma = xp.asarray(gamma_np, dtype=xp.float64)
    coords_xp = (xp.asarray(X), xp.asarray(Y), xp.asarray(Z), xp.asarray(interior_mask_np))
    return Phi, dPhi, w0, w_vec, E_vec, gamma, coords_xp


def compute_rhs(Phi, dPhi, w0, w_vec, E_vec, gamma, h: float, m_pi: float, mV: float, g_w: float, xp):
    """Evaluate exact (3+1)D Adkins-Nappi RHS and instantaneous sponge dissipation rate."""
    dxPhi = d1_4th(Phi, -3, h, xp)
    dyPhi = d1_4th(Phi, -2, h, xp)
    dzPhi = d1_4th(Phi, -1, h, xp)
    lapPhi = lap_4th(Phi, h, xp)

    if g_w != 0.0:
        B_vec = curl_4th(w_vec, h, xp)
        curlB = curl_4th(B_vec, h, xp)
        B_cur, F_int = compute_interaction_force(Phi, dPhi, dxPhi, dyPhi, dzPhi, E_vec, B_vec, g_w, xp)
        dw_vec = -E_vec - grad_4th(w0, h, xp)
        dE_vec = curlB + (mV**2) * w_vec - g_w * B_cur - gamma * E_vec
        dw0 = -div_4th(w_vec, h, xp)
    else:
        F_int = 0.0
        dw_vec = xp.zeros_like(w_vec)
        dE_vec = xp.zeros_like(E_vec)
        dw0 = xp.zeros_like(w0)

    lam = xp.sum(Phi * lapPhi, axis=0) + (m_pi**2) * Phi[0] + xp.sum(dPhi * dPhi, axis=0)
    ddPhi = lapPhi + F_int - lam * Phi - gamma * dPhi
    ddPhi[0] = ddPhi[0] + (m_pi**2)

    p_abs = float((h**3) * xp.sum(gamma * (xp.sum(dPhi * dPhi, axis=0) + xp.sum(E_vec * E_vec, axis=0))))
    return dPhi, ddPhi, dw0, dw_vec, dE_vec, p_abs


def rk4_step(Phi, dPhi, w0, w_vec, E_vec, gamma, dt: float, h: float, m_pi: float, mV: float, g_w: float, xp):
    """One classical RK4 step returning pre-projection norm & tangency defects before TS^3 projection."""
    k1 = compute_rhs(Phi, dPhi, w0, w_vec, E_vec, gamma, h, m_pi, mV, g_w, xp)
    k2 = compute_rhs(
        Phi + 0.5 * dt * k1[0],
        dPhi + 0.5 * dt * k1[1],
        w0 + 0.5 * dt * k1[2],
        w_vec + 0.5 * dt * k1[3],
        E_vec + 0.5 * dt * k1[4],
        gamma, h, m_pi, mV, g_w, xp,
    )
    k3 = compute_rhs(
        Phi + 0.5 * dt * k2[0],
        dPhi + 0.5 * dt * k2[1],
        w0 + 0.5 * dt * k2[2],
        w_vec + 0.5 * dt * k2[3],
        E_vec + 0.5 * dt * k2[4],
        gamma, h, m_pi, mV, g_w, xp,
    )
    k4 = compute_rhs(
        Phi + dt * k3[0],
        dPhi + dt * k3[1],
        w0 + dt * k3[2],
        w_vec + dt * k3[3],
        E_vec + dt * k3[4],
        gamma, h, m_pi, mV, g_w, xp,
    )

    c = dt / 6.0
    Phi = Phi + c * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
    dPhi = dPhi + c * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
    w0 = w0 + c * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
    w_vec = w_vec + c * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3])
    E_vec = E_vec + c * (k1[4] + 2.0 * k2[4] + 2.0 * k3[4] + k4[4])
    dE_abs = c * (k1[5] + 2.0 * k2[5] + 2.0 * k3[5] + k4[5])

    # Record pre-projection norm & tangency defects (post-projection norm alone is tautological)
    norm = xp.sqrt(xp.sum(Phi * Phi, axis=0, keepdims=True))
    pre_norm_err = float(xp.max(xp.abs(norm - 1.0)))
    Phi = Phi / norm
    tang = xp.sum(Phi * dPhi, axis=0, keepdims=True)
    pre_tang_err = float(xp.max(xp.abs(tang)))
    dPhi = dPhi - tang * Phi
    return Phi, dPhi, w0, w_vec, E_vec, dE_abs, pre_norm_err, pre_tang_err


def measure_observables(
    Phi,
    dPhi,
    w0,
    w_vec,
    E_vec,
    h: float,
    m_pi: float,
    mV: float,
    g_w: float,
    coords_xp,
    r0_ref: float | None,
    xp,
):
    """Compute positive energy ledger, signed baryon parts, core localization, matched r_rms_E, and core/global Gauss."""
    X, Y, Z, interior_mask = coords_xp
    dxPhi = d1_4th(Phi, -3, h, xp)
    dyPhi = d1_4th(Phi, -2, h, xp)
    dzPhi = d1_4th(Phi, -1, h, xp)
    B0 = baryon_density(Phi, dxPhi, dyPhi, dzPhi, xp)

    h_kin = 0.5 * xp.sum(dPhi * dPhi, axis=0)
    # Exact discrete gradient energy matching Delta_4 in the off-constraint positive ledger
    h_grad_sym = -0.5 * xp.sum(Phi * lap_4th(Phi, h, xp), axis=0)
    # Strictly nonnegative pointwise gradient density for matched-measure r_rms_E
    h_grad_pos = 0.5 * (xp.sum(dxPhi * dxPhi, axis=0) + xp.sum(dyPhi * dyPhi, axis=0) + xp.sum(dzPhi * dzPhi, axis=0))
    h_mpi = (m_pi**2) * (1.0 - Phi[0])

    if g_w != 0.0:
        B_vec = curl_4th(w_vec, h, xp)
        h_vec = 0.5 * (
            xp.sum(E_vec * E_vec, axis=0)
            + xp.sum(B_vec * B_vec, axis=0)
            + (mV**2) * (w0 * w0 + xp.sum(w_vec * w_vec, axis=0))
        )
        gauss = div_4th(E_vec, h, xp) + (mV**2) * w0 - g_w * B0
        src = g_w * B0
        src_l2 = float(xp.sqrt(xp.sum(src * src)))
        if src_l2 > 1e-30:
            gauss_rel_global = float(xp.sqrt(xp.sum(gauss * gauss))) / src_l2
        else:
            gauss_rel_global = None
        src_int = src * interior_mask
        src_int_l2 = float(xp.sqrt(xp.sum(src_int * src_int)))
        if src_int_l2 > 1e-30:
            gauss_int = gauss * interior_mask
            gauss_rel_core = float(xp.sqrt(xp.sum(gauss_int * gauss_int))) / src_int_l2
        else:
            gauss_rel_core = None
    else:
        h_vec = 0.0
        gauss_rel_global = None
        gauss_rel_core = None

    dV = h**3
    H_tot = float(dV * xp.sum(h_kin + h_grad_sym + h_mpi + h_vec))
    h_pos_dens = h_kin + h_grad_pos + h_mpi + h_vec
    H_pos_tot = float(dV * xp.sum(h_pos_dens))

    B_tot = float(dV * xp.sum(B0))
    B0_pos = xp.maximum(B0, 0.0)
    B0_neg = xp.minimum(B0, 0.0)
    B_pos = float(dV * xp.sum(B0_pos))
    B_neg = float(dV * xp.sum(B0_neg))

    if B_pos > 1e-12:
        xc = float(dV * xp.sum(X * B0_pos)) / B_pos
        yc = float(dV * xp.sum(Y * B0_pos)) / B_pos
        zc = float(dV * xp.sum(Z * B0_pos)) / B_pos
        r2 = (X - xc) ** 2 + (Y - yc) ** 2 + (Z - zc) ** 2
        r_rms_B = math.sqrt(float(dV * xp.sum(r2 * B0_pos)) / B_pos)
        r_cut = 2.0 * (r0_ref if r0_ref is not None else r_rms_B)
        f_core = float(dV * xp.sum(B0_pos * (r2 <= r_cut**2))) / B_pos
        r_rms_E = math.sqrt(float(dV * xp.sum(r2 * h_pos_dens)) / H_pos_tot) if H_pos_tot > 1e-30 else None
        # Peak |B^0| offset from centroid
        idx_pk = int(xp.argmax(xp.abs(B0)))
        r_peak = math.sqrt(float(r2.ravel()[idx_pk]))
    else:
        r_rms_B = None
        r_rms_E = None
        f_core = None
        r_peak = None

    phi0_min = float(xp.min(Phi[0]))
    return {
        "H_tot": H_tot,
        "H_pos_tot": H_pos_tot,
        "B_tot": B_tot,
        "B_pos": B_pos,
        "B_neg": B_neg,
        "r_rms_B": r_rms_B,
        "r_rms_E": r_rms_E,
        "r_rms_B_in_h": (r_rms_B / h) if r_rms_B is not None else None,
        "f_core": f_core,
        "r_peak": r_peak,
        "phi0_min": phi0_min,
        "gauss_rel_core": gauss_rel_core,
        "gauss_rel_global": gauss_rel_global,
    }
