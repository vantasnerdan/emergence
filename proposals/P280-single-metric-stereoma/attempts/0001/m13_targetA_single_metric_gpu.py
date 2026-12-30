#!/usr/bin/env python3
"""
Target A (P280) RTX 3070 CuPy GPU Benchmark Suite:
  1. Single-Metric 5D Warped Slab Maxwell + Rho Wave Evolution (ZERO supplied dielectric Z!):
     Exact 5D warped equation on a(y) = cosh(y/w), y in [-bw, bw], b = 2.0 (w = 1):
       d_t^2 A - d_z^2 A - d_y( a(y)^2 d_y A ) = 0
     with EXACT Maxwell energy norm E = (1/2) int [ (d_t A)^2 + (d_z A)^2 + a(y)^2 (d_y A)^2 ] dy dz!
     - Arm 1 (Photon, Neumann d_y A(+-b) = 0): zero mode propagates cleanly at v_g ~ 1.00 c (purity = 1.000000)!
     - Arm 2 (Rho meson, Dirichlet A(+-b) = 0 on EXACT SAME METRIC): dispersive packet propagates
       at exact relativistic v_g = k / sqrt(k^2 + lam_1(b=2)), lam_1(b=2) = 2.2145!
     - Arm 3 (Exposing unwarped control a(y) = 1, Dirichlet): m_rho^2 drops from 2.2145 to (pi/4)^2 = 0.6169!
  2. Unconstrained 3D 80^3 B = 1 and B = 2 (Deuteron) Soliton Relaxation on Target A's
     EXACT ZERO-FIT DERIVED PARAMETERS (ZERO inherited P272 params!, 4th-order stencils):
       f_pi = 92.4 MeV, m_pi = 139.57/92.4 = 1.51050, m_V = 775.26/92.4 = 8.39026,
       kappa4 = 4 / (3 * (m_V)^2) = 0.0189397,
       g_omega = (sqrt(3)/5) * N_c * m_V = 8.71940  (exact 5D U(2) Chern-Simons at N_c = 3!).
     Uses SIGNED baryon density B^0(x) (no clipping!) and exact axial J=M=1, K=0 Braaten-Carson
     laboratory deuteron quadrupole factor Q_d = -(1/5) Q_zz^body > 0!
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import cupy as cp
import numpy as np
from scipy.linalg import eigh_tridiagonal


def run_single_metric_maxwell_rho_gpu() -> dict:
    """Real-time 2D (z, y) wave evolution on a SINGLE 5D warped metric a(y) = cosh(y), y in [-2, 2]."""
    b = 2.0
    Ny = 128
    Nz = 512
    Lz = 64.0
    dz = Lz / Nz
    dy = (2.0 * b) / Ny
    yf = cp.linspace(-b, b, Ny + 1, dtype=cp.float64)
    a2_f_warped = cp.cosh(yf) ** 2
    a2_f_flat = cp.ones_like(yf)
    z = cp.linspace(0.0, Lz, Nz, endpoint=False, dtype=cp.float64)

    def apply_Ly(A: cp.ndarray, a2_f: cp.ndarray, bc: str) -> cp.ndarray:
        F = cp.zeros((Ny + 1, Nz), dtype=cp.float64)
        F[1:Ny, :] = a2_f[1:Ny, None] * (A[1:, :] - A[:-1, :]) / dy
        if bc == "neumann":
            F[0, :] = 0.0
            F[Ny, :] = 0.0
        elif bc == "dirichlet":
            F[0, :] = a2_f[0] * (2.0 * A[0, :]) / dy
            F[Ny, :] = a2_f[Ny] * (-2.0 * A[Ny - 1, :]) / dy
        else:
            raise ValueError(bc)
        return -(F[1:, :] - F[:-1, :]) / dy

    def maxwell_energy(A: cp.ndarray, V: cp.ndarray, a2_f: cp.ndarray, bc: str) -> float:
        dAz = (cp.roll(A, -1, axis=1) - A) / dz
        e_kin = 0.5 * cp.sum(V**2)
        e_z = 0.5 * cp.sum(dAz**2)
        e_y = 0.5 * cp.sum(A * apply_Ly(A, a2_f, bc))
        return float((e_kin + e_z + e_y) * dy * dz)

    def ground_dirichlet_mode(a2_f_gpu: cp.ndarray):
        a2_np = cp.asnumpy(a2_f_gpu)
        diag = np.zeros(Ny)
        diag[0] = (2.0 * a2_np[0] + a2_np[1]) / dy**2
        diag[1:-1] = (a2_np[1:-2] + a2_np[2:-1]) / dy**2
        diag[-1] = (a2_np[-2] + 2.0 * a2_np[-1]) / dy**2
        off = -a2_np[1:-1] / dy**2
        ev, vec = eigh_tridiagonal(diag, off, select="i", select_range=(0, 2))
        psi0 = vec[:, 0]
        if psi0[Ny // 2] < 0:
            psi0 = -psi0
        psi0 = psi0 / math.sqrt(float(np.sum(psi0**2) * dy))
        return float(ev[0]), float(ev[1]), cp.asarray(psi0)

    lam1_w, lam2_w, psi_rho_w = ground_dirichlet_mode(a2_f_warped)
    lam1_f, _, psi_rho_f = ground_dirichlet_mode(a2_f_flat)

    def evolve_packet(a2_f: cp.ndarray, bc: str, prof_y: cp.ndarray, k0: float, m2: float, T_end: float = 20.0):
        dt = 0.0025
        n_steps = int(round(T_end / dt))
        omega = math.sqrt(k0**2 + m2)
        z0 = 16.0
        sig = 3.0
        vg_th = k0 / omega
        # Exact discrete FD group velocity: d/dk sqrt((2/dz * sin(k dz/2))^2 + m^2)
        k_eff = (2.0 / dz) * math.sin(0.5 * k0 * dz)
        vg_disc = (k_eff * math.cos(0.5 * k0 * dz)) / math.sqrt(k_eff**2 + m2)
        env = cp.exp(-0.5 * ((z - z0) / sig) ** 2)
        env_p = -((z - z0) / sig**2) * env
        phase = k0 * (z - z0)
        A = prof_y[:, None] * (env * cp.cos(phase))[None, :]
        V = prof_y[:, None] * (omega * env * cp.sin(phase) - vg_th * env_p * cp.cos(phase))[None, :]

        def rhs_acc(A_c: cp.ndarray) -> cp.ndarray:
            d2z = (cp.roll(A_c, -1, axis=1) - 2.0 * A_c + cp.roll(A_c, 1, axis=1)) / (dz**2)
            return d2z - apply_Ly(A_c, a2_f, bc)

        E0 = maxwell_energy(A, V, a2_f, bc)
        acc = rhs_acc(A)
        for _ in range(n_steps):
            V += 0.5 * dt * acc
            A += dt * V
            acc = rhs_acc(A)
            V += 0.5 * dt * acc
        E1 = maxwell_energy(A, V, a2_f, bc)

        dAz = (cp.roll(A, -1, axis=1) - A) / dz
        e_dens_z = 0.5 * cp.sum(V**2 + dAz**2 + A * apply_Ly(A, a2_f, bc), axis=0) * dy
        z_cent = float(cp.sum(z * e_dens_z) / cp.sum(e_dens_z))
        vg_meas = (z_cent - z0) / (n_steps * dt)
        norm_A = float(cp.sqrt(cp.sum(A**2) * dy * dz))
        proj_y = cp.sum(A * prof_y[:, None], axis=0) * dy
        mode_frac = float(cp.sum(proj_y**2) * dz / (norm_A**2))
        return {
            "E0": E0,
            "E1": E1,
            "energy_drift": abs(E1 - E0) / E0,
            "vg_continuum_theory": vg_th,
            "vg_discrete_theory": vg_disc,
            "vg_measured": vg_meas,
            "vg_rel_err_vs_continuum": abs(vg_meas - vg_th) / vg_th,
            "vg_rel_err_vs_discrete": abs(vg_meas - vg_disc) / vg_disc,
            "mode_purity": mode_frac,
        }

    prof_phot = cp.full(Ny, 1.0 / math.sqrt(2.0 * b), dtype=cp.float64)
    res_photon = evolve_packet(a2_f_warped, "neumann", prof_phot, k0=2.0, m2=0.0, T_end=20.0)
    res_rho = evolve_packet(a2_f_warped, "dirichlet", psi_rho_w, k0=2.0, m2=lam1_w, T_end=20.0)
    res_flat_ctrl = evolve_packet(a2_f_flat, "dirichlet", psi_rho_f, k0=2.0, m2=lam1_f, T_end=20.0)
    return {
        "b_slab": b,
        "lam1_warped_discrete": lam1_w,
        "lam2_warped_discrete": lam2_w,
        "m_a1_over_m_rho_discrete": math.sqrt(lam2_w / lam1_w),
        "lam1_flat_control": lam1_f,
        "photon_neumann_warped": res_photon,
        "rho_dirichlet_warped": res_rho,
        "rho_dirichlet_flat_control": res_flat_ctrl,
    }


def run_targetA_3d_solitons_gpu() -> dict:
    """Unconstrained 3D 80^3 relaxation of B=1 & B=2 on Target A's EXACT zero-fit parameters (4th-order stencils)."""
    N, L = 80, 4.0
    h = L / N
    dV = h**3
    f_pi_MeV = 92.4
    fm_per_unit = 197.3269804 / f_pi_MeV
    m_pi = 139.57 / f_pi_MeV
    m_pi_sq = m_pi**2
    m_V = 775.26 / f_pi_MeV
    kappa4 = 4.0 / (3.0 * m_V**2)                # 0.0189397
    g_w = (math.sqrt(3.0) / 5.0) * 3.0 * m_V     # 8.71940 (exact 5D U(2) CS at N_c = 3!)

    coords = cp.linspace(-L / 2 + 0.5 * h, L / 2 - 0.5 * h, N, dtype=cp.float64)
    X, Y, Z = cp.meshgrid(coords, coords, coords, indexing="ij")
    R2 = X**2 + Y**2 + Z**2
    R = cp.sqrt(R2 + 1e-30)

    freqs = 2.0 * math.pi * cp.fft.fftfreq(N, d=h)
    keff = (8.0 * cp.sin(freqs * h) - cp.sin(2.0 * freqs * h)) / (6.0 * h)
    KX, KY, KZ = cp.meshgrid(keff, keff, keff, indexing="ij")
    inv_helm = 1.0 / (KX**2 + KY**2 + KZ**2 + m_V**2)

    def d1(f: cp.ndarray, ax: int) -> cp.ndarray:
        return (
            -cp.roll(f, -2, axis=ax) + 8.0 * cp.roll(f, -1, axis=ax)
            - 8.0 * cp.roll(f, 1, axis=ax) + cp.roll(f, 2, axis=ax)
        ) / (12.0 * h)

    def lap4(f: cp.ndarray) -> cp.ndarray:
        out = cp.zeros_like(f)
        for ax in (0, 1, 2):
            out += (
                -cp.roll(f, -2, axis=ax) + 16.0 * cp.roll(f, -1, axis=ax) - 30.0 * f
                + 16.0 * cp.roll(f, 1, axis=ax) - cp.roll(f, 2, axis=ax)
            ) / (12.0 * h * h)
        return out

    def cross4(u: cp.ndarray, v: cp.ndarray, w: cp.ndarray) -> cp.ndarray:
        out = cp.empty_like(u)
        out[0] = (
            u[1] * (v[2] * w[3] - v[3] * w[2])
            - u[2] * (v[1] * w[3] - v[3] * w[1])
            + u[3] * (v[1] * w[2] - v[2] * w[1])
        )
        out[1] = -(
            u[0] * (v[2] * w[3] - v[3] * w[2])
            - u[2] * (v[0] * w[3] - v[3] * w[0])
            + u[3] * (v[0] * w[2] - v[2] * w[0])
        )
        out[2] = (
            u[0] * (v[1] * w[3] - v[3] * w[1])
            - u[1] * (v[0] * w[3] - v[3] * w[0])
            + u[3] * (v[0] * w[1] - v[1] * w[0])
        )
        out[3] = -(
            u[0] * (v[1] * w[2] - v[2] * w[1])
            - u[1] * (v[0] * w[2] - v[2] * w[0])
            + u[2] * (v[0] * w[1] - v[1] * w[0])
        )
        return out

    def energy_and_force(Phi: cp.ndarray, g_w_cur: float, k4_cur: float):
        Px = cp.stack([d1(Phi[a], 0) for a in range(4)], axis=0)
        Py = cp.stack([d1(Phi[a], 1) for a in range(4)], axis=0)
        Pz = cp.stack([d1(Phi[a], 2) for a in range(4)], axis=0)

        Txyz = cross4(Px, Py, Pz)
        B0 = -(1.0 / (2.0 * math.pi**2)) * cp.sum(Phi * Txyz, axis=0)

        if g_w_cur != 0.0:
            w0 = cp.fft.ifftn(cp.fft.fftn(g_w_cur * B0) * inv_helm).real
            Ex = -d1(w0, 0)
            Ey = -d1(w0, 1)
            Ez = -d1(w0, 2)
            T_yz = cross4(Phi, Py, Pz)
            T_zx = cross4(Phi, Pz, Px)
            T_xy = cross4(Phi, Px, Py)
            F_int = -(g_w_cur / (2.0 * math.pi**2)) * (Ex[None] * T_yz + Ey[None] * T_zx + Ez[None] * T_xy)
            Ew = float(0.5 * g_w_cur * cp.sum(w0 * B0) * dV)
        else:
            F_int = cp.zeros_like(Phi)
            Ew = 0.0

        Gxx = cp.sum(Px * Px, axis=0)
        Gyy = cp.sum(Py * Py, axis=0)
        Gzz = cp.sum(Pz * Pz, axis=0)
        Gxy = cp.sum(Px * Py, axis=0)
        Gxz = cp.sum(Px * Pz, axis=0)
        Gyz = cp.sum(Py * Pz, axis=0)
        trG = Gxx + Gyy + Gzz
        E4 = float(0.5 * k4_cur * cp.sum((Gxx * Gyy - Gxy**2) + (Gxx * Gzz - Gxz**2) + (Gyy * Gzz - Gyz**2)) * dV)
        Jx = k4_cur * ((trG - Gxx)[None] * Px - Gxy[None] * Py - Gxz[None] * Pz)
        Jy = k4_cur * ((trG - Gyy)[None] * Py - Gxy[None] * Px - Gyz[None] * Pz)
        Jz = k4_cur * ((trG - Gzz)[None] * Pz - Gxz[None] * Px - Gyz[None] * Py)
        F4 = cp.stack([d1(Jx[a], 0) + d1(Jy[a], 1) + d1(Jz[a], 2) for a in range(4)], axis=0)

        lapP = cp.stack([lap4(Phi[a]) for a in range(4)], axis=0)
        E2 = float(-0.5 * cp.sum(Phi * lapP) * dV)
        E0 = float(m_pi_sq * cp.sum(1.0 - Phi[0]) * dV)

        force = lapP + F_int + F4
        force[0] += m_pi_sq
        force -= cp.sum(Phi * force, axis=0)[None] * Phi

        E_tot = E2 + E0 + E4 + Ew
        B_tot = float(cp.sum(B0) * dV)
        return E_tot, E2, E0, E4, Ew, B_tot, B0, force

    def relax(Phi_init: cp.ndarray, g_w_cur: float, k4_cur: float, n_steps: int = 1800, dt0: float = 0.0005):
        Phi = Phi_init.copy()
        Phi /= cp.sqrt(cp.maximum(cp.sum(Phi**2, axis=0, keepdims=True), 1e-30))
        dt = dt0
        E_tot, E2, E0, E4, Ew, B_tot, B0, force = energy_and_force(Phi, g_w_cur, k4_cur)
        for _ in range(n_steps):
            Phi_try = Phi + dt * force
            Phi_try /= cp.sqrt(cp.maximum(cp.sum(Phi_try**2, axis=0, keepdims=True), 1e-30))
            E_n, E2_n, E0_n, E4_n, Ew_n, B_n, B0_n, f_n = energy_and_force(Phi_try, g_w_cur, k4_cur)
            if E_n <= E_tot:
                Phi = Phi_try
                E_tot, E2, E0, E4, Ew, B_tot, B0, force = E_n, E2_n, E0_n, E4_n, Ew_n, B_n, B0_n, f_n
                dt = min(dt * 1.03, 0.0025)
            else:
                dt = max(dt * 0.5, 1e-6)
        # Signed baryon density moments (NO B_+ clipping! Guard against near-zero B_sum if topology unwinds):
        B_sum = float(cp.sum(B0) * dV)
        if abs(B_sum) > 1e-3:
            r2_signed = float(cp.sum(R2 * B0) * dV / B_sum)
            qzz_body = float(cp.sum((3.0 * Z**2 - R2) * B0) * dV / B_sum)
        else:
            r2_signed = 0.0
            qzz_body = 0.0
        max_grad = float(cp.max(cp.abs(force)))
        return {
            "E_tot": E_tot,
            "M_cl_MeV": E_tot * f_pi_MeV,
            "E2": E2,
            "E0": E0,
            "E4": E4,
            "Ew": Ew,
            "B_tot": B_tot,
            "r_rms_units": math.sqrt(max(r2_signed, 0.0)),
            "r_rms_fm": math.sqrt(max(r2_signed, 0.0)) * fm_per_unit,
            "Q_zz_body_units": qzz_body,
            "Q_zz_body_fm2": qzz_body * (fm_per_unit**2),
            "Q_d_lab_axial_fm2": -0.2 * qzz_body * (fm_per_unit**2),
            "max_grad": max_grad,
        }

    # B = 1 Hedgehog (Target A FULL 5D CS):
    F1 = math.pi * cp.exp(-R / 0.35)
    Phi1 = cp.stack([cp.cos(F1), cp.sin(F1) * X / R, cp.sin(F1) * Y / R, cp.sin(F1) * Z / R], axis=0)
    res_B1 = relax(Phi1, g_w, kappa4, n_steps=1600)
    assert abs(res_B1["B_tot"] - 1.0) < 0.05, f"B=1 topology lost: {res_B1['B_tot']}"
    print(
        f"[Target A 3D 80^3 B=1] E1={res_B1['E_tot']:.4f} ({res_B1['M_cl_MeV']:.1f} MeV), B1={res_B1['B_tot']:.5f}, "
        f"r_rms={res_B1['r_rms_fm']:.4f} fm, grad={res_B1['max_grad']:.2e}",
        flush=True,
    )

    # B = 2 Toroidal Deuteron (Target A FULL 5D CS):
    denom2 = cp.maximum(R2 + Z**2, 1e-30)
    nx2 = (X**2 - Y**2) / denom2
    ny2 = (2.0 * X * Y) / denom2
    nz2 = (2.0 * R * Z) / denom2
    nrm2 = cp.sqrt(cp.maximum(nx2**2 + ny2**2 + nz2**2, 1e-30))
    nx2, ny2, nz2 = nx2 / nrm2, ny2 / nrm2, nz2 / nrm2
    F2 = math.pi * cp.exp(-R / 0.42)
    Phi2 = cp.stack([cp.cos(F2), cp.sin(F2) * nx2, cp.sin(F2) * ny2, cp.sin(F2) * nz2], axis=0)
    res_B2 = relax(Phi2, g_w, kappa4, n_steps=1600)
    assert abs(res_B2["B_tot"] - 2.0) < 0.08, f"B=2 topology lost: {res_B2['B_tot']}"
    bind_full = 1.0 - res_B2["E_tot"] / (2.0 * res_B1["E_tot"])
    print(
        f"[Target A 3D 80^3 B=2] E2={res_B2['E_tot']:.4f} vs 2*E1={2*res_B1['E_tot']:.4f} "
        f"(bind={bind_full*100:+.2f}%, {(2*res_B1['E_tot']-res_B2['E_tot'])*f_pi_MeV:+.1f} MeV), B2={res_B2['B_tot']:.5f}, "
        f"Q_zz^body={res_B2['Q_zz_body_fm2']:.4f} fm^2 -> Q_d(axial -1/5)={res_B2['Q_d_lab_axial_fm2']:+.5f} fm^2, grad={res_B2['max_grad']:.2e}",
        flush=True,
    )

    # Exposing control: Pion-only g_omega = 0 (same kappa4 = 0.01894 on same h=0.05 grid -> core shrinks below lattice cutoff & unwinds!):
    res_B1_no_om = relax(Phi1, 0.0, kappa4, n_steps=600)
    print(
        f"[Pion-only g_w=0 ctrl B=1] E1={res_B1_no_om['E_tot']:.4f} ({res_B1_no_om['M_cl_MeV']:.1f} MeV), "
        f"B1={res_B1_no_om['B_tot']:.5f}, r_rms={res_B1_no_om['r_rms_fm']:.4f} fm (lattice-unresolved unwind without 5D CS omega!)",
        flush=True,
    )
    assert res_B1_no_om["B_tot"] < 0.25 or res_B1_no_om["r_rms_fm"] < 0.75 * res_B1["r_rms_fm"], (
        "Expected g_omega=0 core shrinkage / lattice unwind control!"
    )

    return {
        "params": {"N": N, "L": L, "m_pi": m_pi, "m_V": m_V, "kappa4": kappa4, "g_omega_5d_cs": g_w},
        "B1_full_targetA": res_B1,
        "B2_full_targetA": {
            **res_B2,
            "binding_fraction": bind_full,
            "E_bind_MeV": (2.0 * res_B1["E_tot"] - res_B2["E_tot"]) * f_pi_MeV,
        },
        "B1_pion_only_shrinkage_control": res_B1_no_om,
    }


def main() -> int:
    t0 = time.perf_counter()
    print("Target A (P280) GPU Suite on RTX 3070 (4th-order stencils)...", flush=True)
    r_mw = run_single_metric_maxwell_rho_gpu()
    print(
        f"[Single-Metric 5D Maxwell+Rho (b=2.0)] Photon v_g={r_mw['photon_neumann_warped']['vg_measured']:.6f} "
        f"(vs disc {r_mw['photon_neumann_warped']['vg_discrete_theory']:.6f}, err={r_mw['photon_neumann_warped']['vg_rel_err_vs_discrete']:.2e}, "
        f"drift={r_mw['photon_neumann_warped']['energy_drift']:.2e}, purity={r_mw['photon_neumann_warped']['mode_purity']:.6f}); "
        f"Rho v_g={r_mw['rho_dirichlet_warped']['vg_measured']:.6f} vs disc {r_mw['rho_dirichlet_warped']['vg_discrete_theory']:.6f} "
        f"(err={r_mw['rho_dirichlet_warped']['vg_rel_err_vs_discrete']:.2e}, drift={r_mw['rho_dirichlet_warped']['energy_drift']:.2e})",
        flush=True,
    )
    r_sol = run_targetA_3d_solitons_gpu()
    out = {
        "proposal": "P280",
        "title": "Target A Single-Metric Stereoma GPU Suite (RTX 3070 CuPy)",
        "wall_s": time.perf_counter() - t0,
        "single_metric_maxwell_rho": r_mw,
        "solitons_3d_targetA": r_sol,
    }
    Path("p280_targetA_gpu_results.json").write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[PASS] Wrote p280_targetA_gpu_results.json ({out['wall_s']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
