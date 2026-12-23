"""
Independent Solver 2: (1+1)D Spherical Radial PDE Evolution to T = 100 f_pi^-1.
Derived and implemented completely from scratch for OpenWave M13.2 Gate G6 audit.

Set A parameters: f_pi = 1, m_pi = 1, m_V = sqrt(3), g_omega = 15.
"""
import json
import os
import time
import numpy as np
from scipy.integrate import solve_bvp
from scipy.linalg import solve_banded

# Pin single-threaded BLAS
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

M_PI = 1.0
M_V = np.sqrt(3.0)
G_OMEGA = 15.0


def solve_static_bvp(r_min=1e-3, r_max=14.0, n_init=500):
    """Independently solve the static Adkins-Nappi B=1 hedgehog BVP from scratch."""
    s = np.linspace(0.0, 1.0, n_init)
    r_mesh = r_min + (r_max - r_min) * s**2.5

    # Smooth initial guess with correct r->0 linear slope and exponential Yukawa tail
    R0 = 0.5
    F_guess = 2.0 * np.arctan(R0 / r_mesh) * np.exp(-0.2 * r_mesh)
    Fp_guess = np.gradient(F_guess, r_mesh)
    w0_guess = 2.3 * np.exp(-M_V * r_mesh)
    w0p_guess = -M_V * w0_guess
    y_guess = np.vstack([F_guess, Fp_guess, w0_guess, w0p_guess])

    def ode(r, y):
        F, Fp, w0, w0p = y
        sinF = np.sin(F)
        sin2F = np.sin(2.0 * F)
        Fpp = (-2.0 / r * Fp
               + sin2F / r**2
               + M_PI**2 * sinF
               + (G_OMEGA / (2.0 * np.pi**2 * r**2)) * w0p * sinF**2)
        w0pp = (-2.0 / r * w0p
                + M_V**2 * w0
                + (G_OMEGA / (2.0 * np.pi**2 * r**2)) * Fp * sinF**2)
        return np.vstack([Fp, Fpp, w0p, w0pp])

    def bc(ya, yb):
        # Exact O(r^3) BC at r_min: F(r) = pi + a*r + O(r^3), w0'(r) = c2*r + O(r^3)
        c2 = (M_V**2 * ya[2] + (G_OMEGA / (2.0 * np.pi**2)) * ya[1]**3) / 3.0
        bc_F_far = yb[1] + (M_PI + 1.0 / r_max) * yb[0]
        bc_w_far = yb[3] + (M_V + 1.0 / r_max) * yb[2]
        return np.array([
            ya[0] - (np.pi + ya[1] * r_min),
            ya[3] - c2 * r_min,
            bc_F_far,
            bc_w_far,
        ])

    sol = solve_bvp(ode, bc, r_mesh, y_guess, tol=1e-9, max_nodes=25000)
    if not sol.success:
        raise RuntimeError(f"Static BVP failed: {sol.message}")

    # Compute high-accuracy static observables on dense grid
    r_eval = np.concatenate([
        np.linspace(r_min, 1.0, 2000, endpoint=False),
        np.linspace(1.0, 5.0, 2000, endpoint=False),
        np.linspace(5.0, r_max, 2000),
    ])
    F, Fp, w0, w0p = sol.sol(r_eval)
    sinF = np.sin(F)

    trapz = getattr(np, "trapezoid", np.trapz)
    E_grad = 4.0 * np.pi * trapz(r_eval**2 * (0.5 * Fp**2 + sinF**2 / r_eval**2), r_eval)
    E_mass = 4.0 * np.pi * trapz(r_eval**2 * M_PI**2 * (1.0 - np.cos(F)), r_eval)
    E_E = 4.0 * np.pi * trapz(r_eval**2 * 0.5 * w0p**2, r_eval)
    E_mV = 4.0 * np.pi * trapz(r_eval**2 * 0.5 * M_V**2 * w0**2, r_eval)
    M0 = E_grad + E_mass + E_E + E_mV

    # Baryon number and RMS radius: B^0 = -sin^2(F) F' / (2 pi^2 r^2)
    b0_r2 = -(sinF**2 * Fp) / (2.0 * np.pi**2)
    B_tot = 4.0 * np.pi * trapz(b0_r2, r_eval)
    r2_mean = 4.0 * np.pi * trapz(r_eval**2 * b0_r2, r_eval) / B_tot
    r_rms = np.sqrt(r2_mean)

    # Exact Derrick virial identity: E_grad + 3 E_mass - E_E - 3 E_mV == 0
    virial_res = (E_grad + 3.0 * E_mass - E_E - 3.0 * E_mV) / M0

    return sol, {
        "M0": float(M0),
        "E_grad": float(E_grad),
        "E_mass": float(E_mass),
        "E_E": float(E_E),
        "E_mV": float(E_mV),
        "B_tot": float(B_tot),
        "r_rms": float(r_rms),
        "F_prime_0": float(Fp[0]),
        "w0_0": float(w0[0]),
        "virial_rel_residual": float(virial_res),
    }


def Q_baryon(F):
    """Exact antiderivative of sin^2(F) / (2 pi^2)."""
    return (0.5 * F - 0.25 * np.sin(2.0 * F)) / (2.0 * np.pi**2)


def solve_discrete_gauss_1d(B0, r_c, r_f, dr, m_V):
    """
    Solve (-Delta_r + m_V^2) w0 = g_w * B0 (passed in as rhs = g_w * B0)
    on cell-centered grid r_c[j] = (j + 0.5) dr with face radii r_f[j] = (j + 1) dr.
    Boundary conditions: inner flux at r_{-1/2} = 0 is zero; outer ghost w0[N] = 0.
    """
    N = len(r_c)
    inv_dr2 = 1.0 / (dr * dr)
    r_f_left = np.concatenate([[0.0], r_f[:-1]])
    r_f_right = r_f
    r2_c = r_c**2

    # (-Delta_r w0)_j = - [ r_{j+1/2}^2 (w0_{j+1} - w0_j) - r_{j-1/2}^2 (w0_j - w0_{j-1}) ] / (r_j^2 dr^2)
    a_left = (r_f_left**2 / r2_c) * inv_dr2   # subdiagonal (negated)
    a_right = (r_f_right**2 / r2_c) * inv_dr2  # superdiagonal (negated)

    ab = np.zeros((3, N))
    ab[0, 1:] = -a_right[:-1]          # superdiagonal
    ab[1, :] = a_left + a_right + m_V**2  # main diagonal
    ab[2, :-1] = -a_left[1:]           # subdiagonal

    w0 = solve_banded((1, 1), ab, B0)
    return w0


def run_radial_evolution(
    sol_bvp,
    arm_name,
    g_omega,
    T_end=100.0,
    R_max=16.0,
    dr=0.01,
    dt=0.0025,
    gamma_max=1.5,
    scale_r=1.0,
    sample_dt=0.5,
):
    """
    Conservative staggered (cell-centered F, Ft, w0; face-centered Er, wr) radial PDE solver
    with classical RK4 time integration.
    """
    N = int(round(R_max / dr))
    dr = R_max / N
    r_c = (np.arange(N) + 0.5) * dr     # cell centers j = 0 .. N-1
    r_f = (np.arange(N) + 1.0) * dr     # cell faces j+1/2 = 1 .. N (outermost face at R_max)
    r_f_left = np.concatenate([[0.0], r_f[:-1]])
    r2_c = r_c**2
    r2_f = r_f**2
    r2_f_left = r_f_left**2
    inv_dr = 1.0 / dr
    inv_dr2 = inv_dr * inv_dr

    # Sponge profile: gamma = 0 identically for r < 0.75 * R_max
    r_sp_start = 0.75 * R_max
    s_c = np.clip((r_c - r_sp_start) / (0.25 * R_max), 0.0, 1.0)
    s_f = np.clip((r_f - r_sp_start) / (0.25 * R_max), 0.0, 1.0)
    gamma_c = gamma_max * s_c**2
    gamma_f = gamma_max * s_f**2

    # Initial F(r, 0) from BVP with optional radial compression r -> scale_r * r
    r_bvp_max = float(sol_bvp.x[-1])
    r_scaled = scale_r * r_c
    r_query = np.clip(r_scaled, 1e-3, r_bvp_max)
    F = sol_bvp.sol(r_query)[0].copy()
    # Exact linear Taylor continuation inside r_min=1e-3 if needed
    Fp0 = float(sol_bvp.sol(1e-3)[1])
    inner = r_scaled < 1e-3
    if np.any(inner):
        F[inner] = np.pi + Fp0 * r_scaled[inner]
    # Exponential Yukawa tail continuation beyond r_bvp_max
    outer = r_scaled > r_bvp_max
    if np.any(outer):
        F_end = float(sol_bvp.sol(r_bvp_max)[0])
        F[outer] = F_end * (r_bvp_max / r_scaled[outer]) * np.exp(-M_PI * (r_scaled[outer] - r_bvp_max))
    Ft = np.zeros(N)
    wr = np.zeros(N)

    # Exact discrete face-averaged F_{j+1/2} (outer face F_N = 0, inner face F_{-1/2} = pi)
    def compute_B0_cons(F_arr):
        F_face = np.empty(N + 1)
        F_face[0] = np.pi
        F_face[1:N] = 0.5 * (F_arr[:-1] + F_arr[1:])
        F_face[N] = 0.0
        Q = Q_baryon(F_face)
        return -(Q[1:] - Q[:-1]) / (r2_c * dr)

    B0_init = compute_B0_cons(F)
    if g_omega != 0.0:
        w0 = solve_discrete_gauss_1d(g_omega * B0_init, r_c, r_f, dr, M_V)
    else:
        w0 = np.zeros(N)

    # E_r(0) = -grad_r w0 (outer ghost w0_N = 0)
    w0_ext_R = np.concatenate([w0, [0.0]])
    Er = -(w0_ext_R[1:] - w0_ext_R[:-1]) * inv_dr

    def diagnostics(F_arr, Ft_arr, w0_arr, wr_arr, Er_arr):
        # Cell-face F values
        F_face = np.empty(N + 1)
        F_face[0] = np.pi
        F_face[1:N] = 0.5 * (F_arr[:-1] + F_arr[1:])
        F_face[N] = 0.0

        # Gradient energy matching discrete Laplacian: sum r_{j+1/2}^2 ((F_{j+1}-F_j)/dr)^2
        # Plus inner half-step at j=0? Wait: r_{-1/2} = 0 so inner flux is 0!
        F_ext = np.concatenate([F_arr, [0.0]])
        dF_face = (F_ext[1:] - F_ext[:-1]) * inv_dr
        E_kin_F = 4.0 * np.pi * np.sum(r2_c * 0.5 * Ft_arr**2) * dr
        E_grad_F = 4.0 * np.pi * (
            np.sum(r2_f * 0.5 * dF_face**2) * dr
            + np.sum(r2_c * (np.sin(F_arr)**2 / r2_c)) * dr
        )
        E_mass_F = 4.0 * np.pi * np.sum(r2_c * M_PI**2 * (1.0 - np.cos(F_arr))) * dr
        E_Er = 4.0 * np.pi * np.sum(r2_f * 0.5 * Er_arr**2) * dr
        E_w0 = 4.0 * np.pi * np.sum(r2_c * 0.5 * M_V**2 * w0_arr**2) * dr
        E_wr = 4.0 * np.pi * np.sum(r2_f * 0.5 * M_V**2 * wr_arr**2) * dr
        H = E_kin_F + E_grad_F + E_mass_F + E_Er + E_w0 + E_wr

        # Baryon number (both conservative telescoping and direct FD integral)
        B0_cons = compute_B0_cons(F_arr)
        B_cons = 4.0 * np.pi * np.sum(r2_c * B0_cons) * dr

        # Direct central FD B0 = -sin^2(F) F_r / (2 pi^2 r^2) with odd parity F_{-1} = 2 pi - F_0
        F_pad = np.empty(N + 2)
        F_pad[0] = 2.0 * np.pi - F_arr[0]
        F_pad[1:N+1] = F_arr
        F_pad[N+1] = 0.0
        Fr_fd = (F_pad[2:] - F_pad[:-2]) * (0.5 * inv_dr)
        B0_fd = -(np.sin(F_arr)**2 * Fr_fd) / (2.0 * np.pi**2 * r2_c)
        B_fd = 4.0 * np.pi * np.sum(r2_c * B0_fd) * dr

        # Baryon RMS radius using conservative B0 (positive weighted; use total B0)
        r2_num = 4.0 * np.pi * np.sum(r2_c * r2_c * B0_cons) * dr
        r_rms = float(np.sqrt(max(r2_num / B_cons, 0.0))) if B_cons > 0 else float("nan")
        r2_num_fd = 4.0 * np.pi * np.sum(r2_c * r2_c * B0_fd) * dr
        r_rms_fd = float(np.sqrt(max(r2_num_fd / B_fd, 0.0))) if B_fd > 0 else float("nan")

        # Gauss residual: div_r(Er) + m_V^2 w0 - g_w B0
        Er_left = np.concatenate([[0.0], Er_arr[:-1]])
        div_Er = (r2_f * Er_arr - r2_f_left * Er_left) / (r2_c * dr)
        G_cons = div_Er + M_V**2 * w0_arr - g_omega * B0_cons
        G_fd = div_Er + M_V**2 * w0_arr - g_omega * B0_fd

        # L2 norms weighted by r^2 dr
        if g_omega != 0.0:
            denom_c = np.sqrt(np.sum(r2_c * (g_omega * B0_cons)**2) * dr)
            denom_f = np.sqrt(np.sum(r2_c * (g_omega * B0_fd)**2) * dr)
            g_rel_cons = float(np.sqrt(np.sum(r2_c * G_cons**2) * dr) / max(denom_c, 1e-30))
            g_rel_fd = float(np.sqrt(np.sum(r2_c * G_fd**2) * dr) / max(denom_f, 1e-30))
        else:
            g_rel_cons = float(np.sqrt(np.sum(r2_c * G_cons**2) * dr))
            g_rel_fd = float(np.sqrt(np.sum(r2_c * G_fd**2) * dr))

        # Core slope |F'(0)| = (pi - F_0) / (dr/2)
        core_slope = float((np.pi - F_arr[0]) / (0.5 * dr))
        # Core phi_0 = cos(F_0)
        core_phi0 = float(np.cos(F_arr[0]))

        return {
            "H": float(H),
            "B_cons": float(B_cons),
            "B_fd": float(B_fd),
            "r_rms": r_rms,
            "r_rms_fd": r_rms_fd,
            "gauss_rel_cons": g_rel_cons,
            "gauss_rel_fd": g_rel_fd,
            "core_slope": core_slope,
            "core_phi0": core_phi0,
            "w0_core": float(w0_arr[0]),
            "max_abs_Er": float(np.max(np.abs(Er_arr))),
        }

    def rhs(F_arr, Ft_arr, w0_arr, wr_arr, Er_arr):
        # F_ext with outer Dirichlet F_N = 0
        F_ext = np.empty(N + 1)
        F_ext[:N] = F_arr
        F_ext[N] = 0.0

        # Conservative radial Laplacian: (r_{j+1/2}^2 (F_{j+1}-F_j) - r_{j-1/2}^2 (F_j-F_{j-1})) / (r_j^2 dr^2)
        dF_right = F_ext[1:] - F_ext[:-1]  # length N (at faces 1..N)
        dF_left = np.empty(N)
        dF_left[0] = 0.0  # multiplied by r_{-1/2}^2 = 0
        dF_left[1:] = dF_right[:-1]
        lap_F = (r2_f * dF_right - r2_f_left * dF_left) * (inv_dr2 / r2_c)

        # Face values of F and Ft for exact energy-conserving coupling
        F_f = np.empty(N)
        F_f[:-1] = 0.5 * (F_arr[:-1] + F_arr[1:])
        F_f[-1] = 0.0  # outer boundary face
        Ft_f = np.empty(N)
        Ft_f[:-1] = 0.5 * (Ft_arr[:-1] + Ft_arr[1:])
        Ft_f[-1] = 0.0

        sin2_f = np.sin(F_f)**2
        # Coupling term on cell j: (g_w / (2 pi^2 r_j^2)) * 0.5 * (Er_{j+1/2} sin^2 F_{j+1/2} + Er_{j-1/2} sin^2 F_{j-1/2})
        if g_omega != 0.0:
            flux_Er = Er_arr * sin2_f
            flux_Er_left = np.empty(N)
            flux_Er_left[0] = 0.0  # Er_{-1/2} = 0
            flux_Er_left[1:] = flux_Er[:-1]
            F_int = (g_omega / (4.0 * np.pi**2 * r2_c)) * (flux_Er + flux_Er_left)
            Br_f = (sin2_f * Ft_f) / (2.0 * np.pi**2 * r2_f)
        else:
            F_int = 0.0
            Br_f = 0.0

        dFt = (lap_F
               - np.sin(2.0 * F_arr) / r2_c
               - M_PI**2 * np.sin(F_arr)
               + F_int
               - gamma_c * Ft_arr)

        # Proca equations
        w0_ext = np.empty(N + 1)
        w0_ext[:N] = w0_arr
        w0_ext[N] = 0.0
        grad_w0 = (w0_ext[1:] - w0_ext[:-1]) * inv_dr

        wr_left = np.empty(N)
        wr_left[0] = 0.0
        wr_left[1:] = wr_arr[:-1]
        div_wr = (r2_f * wr_arr - r2_f_left * wr_left) * (inv_dr / r2_c)

        dwr = -Er_arr - grad_w0
        dEr = M_V**2 * wr_arr - g_omega * Br_f - gamma_f * Er_arr
        dw0 = -div_wr

        # Instantaneous power absorbed by sponge
        P_abs = 4.0 * np.pi * (
            np.sum(r2_c * gamma_c * Ft_arr**2) * dr
            + np.sum(r2_f * gamma_f * Er_arr**2) * dr
        )
        return Ft_arr, dFt, dw0, dwr, dEr, P_abs

    n_steps = int(round(T_end / dt))
    sample_every = max(1, int(round(sample_dt / dt)))

    t0_wall = time.time()
    d0 = diagnostics(F, Ft, w0, wr, Er)
    E_abs = 0.0
    history = [{"t": 0.0, "E_abs": 0.0, **d0}]

    collapsed_early = False
    blown_up = False
    collapse_time = None

    for step in range(1, n_steps + 1):
        k1 = rhs(F, Ft, w0, wr, Er)
        k2 = rhs(F + 0.5*dt*k1[0], Ft + 0.5*dt*k1[1], w0 + 0.5*dt*k1[2], wr + 0.5*dt*k1[3], Er + 0.5*dt*k1[4])
        k3 = rhs(F + 0.5*dt*k2[0], Ft + 0.5*dt*k2[1], w0 + 0.5*dt*k2[2], wr + 0.5*dt*k2[3], Er + 0.5*dt*k2[4])
        k4 = rhs(F + dt*k3[0], Ft + dt*k3[1], w0 + dt*k3[2], wr + dt*k3[3], Er + dt*k3[4])

        F  += (dt / 6.0) * (k1[0] + 2*k2[0] + 2*k3[0] + k4[0])
        Ft += (dt / 6.0) * (k1[1] + 2*k2[1] + 2*k3[1] + k4[1])
        w0 += (dt / 6.0) * (k1[2] + 2*k2[2] + 2*k3[2] + k4[2])
        wr += (dt / 6.0) * (k1[3] + 2*k2[3] + 2*k3[3] + k4[3])
        Er += (dt / 6.0) * (k1[4] + 2*k2[4] + 2*k3[4] + k4[4])
        E_abs += (dt / 6.0) * (k1[5] + 2*k2[5] + 2*k3[5] + k4[5])

        if not np.all(np.isfinite(F)):
            blown_up = True
            t_now = step * dt
            print(f"  [{arm_name}] NaN/Inf encountered at t = {t_now:.4f}")
            break

        if step % sample_every == 0 or step == n_steps:
            t_now = step * dt
            diag = diagnostics(F, Ft, w0, wr, Er)
            history.append({"t": float(t_now), "E_abs": float(E_abs), **diag})
            if collapse_time is None and diag["r_rms"] < 0.5 * d0["r_rms"]:
                collapse_time = float(t_now)

    elapsed = time.time() - t0_wall

    # Compute summary metrics
    H0 = d0["H"]
    r0 = d0["r_rms"]
    ts = np.array([h["t"] for h in history])
    Hs = np.array([h["H"] for h in history])
    Eabs_s = np.array([h["E_abs"] for h in history])
    rs = np.array([h["r_rms"] for h in history])
    B_fd_s = np.array([h["B_fd"] for h in history])
    g_c_s = np.array([h["gauss_rel_cons"] for h in history])
    g_f_s = np.array([h["gauss_rel_fd"] for h in history])
    slopes = np.array([h["core_slope"] for h in history])

    ledger_drift = np.abs(Hs + Eabs_s - H0) / H0
    # Late-time drift check: linear trend of r_rms over t in [20, T_end] and [50, T_end]
    late_mask_20 = ts >= 20.0
    late_mask_50 = ts >= 50.0
    r_slope_20_100 = float(np.polyfit(ts[late_mask_20], rs[late_mask_20], 1)[0]) if np.sum(late_mask_20) > 5 else None
    r_slope_50_100 = float(np.polyfit(ts[late_mask_50], rs[late_mask_50], 1)[0]) if np.sum(late_mask_50) > 5 else None
    r_mean_15_30 = float(np.mean(rs[(ts >= 15.0) & (ts <= 30.0)])) if np.any((ts >= 15.0) & (ts <= 30.0)) else None
    r_mean_50_100 = float(np.mean(rs[late_mask_50])) if np.any(late_mask_50) else None
    r_std_50_100 = float(np.std(rs[late_mask_50])) if np.any(late_mask_50) else None

    summary = {
        "arm": arm_name,
        "g_omega": g_omega,
        "R_max": R_max,
        "dr": dr,
        "dt": dt,
        "T_target": T_end,
        "T_reached": float(ts[-1]),
        "blown_up": blown_up,
        "wall_seconds": round(elapsed, 2),
        "H0": float(H0),
        "H_final": float(Hs[-1]),
        "E_abs_final": float(Eabs_s[-1]),
        "E_abs_frac": float(Eabs_s[-1] / H0),
        "max_ledger_drift_rel": float(np.max(ledger_drift)),
        "r_rms_0": float(r0),
        "r_rms_min": float(np.min(rs)),
        "r_rms_max": float(np.max(rs)),
        "r_rms_final": float(rs[-1]),
        "r_rms_min_ratio": float(np.min(rs) / r0),
        "r_rms_max_ratio": float(np.max(rs) / r0),
        "r_mean_15_30": r_mean_15_30,
        "r_mean_50_100": r_mean_50_100,
        "r_std_50_100": r_std_50_100,
        "r_linear_drift_20_100": r_slope_20_100,
        "r_linear_drift_50_100": r_slope_50_100,
        "collapse_time_half_r0": collapse_time,
        "max_B_fd_rel_err": float(np.max(np.abs(B_fd_s - B_fd_s[0]) / max(abs(B_fd_s[0]), 1e-12))),
        "B_fd_0": float(B_fd_s[0]),
        "B_fd_final": float(B_fd_s[-1]),
        "max_gauss_rel_cons": float(np.max(g_c_s)),
        "max_gauss_rel_fd": float(np.max(g_f_s)),
        "core_slope_0": float(slopes[0]),
        "core_slope_max": float(np.max(slopes)),
        "core_slope_final": float(slopes[-1]),
    }
    return summary, history


def main():
    print("=" * 72)
    print("INDEPENDENT SOLVER 2: Static BVP + (1+1)D Radial PDE Audit (T=100)")
    print("=" * 72)
    sol_bvp, static_info = solve_static_bvp()
    print("Static BVP (Set A: f_pi=1, m_pi=1, m_V=sqrt(3), g_omega=15):")
    for k, v in static_info.items():
        print(f"  {k:22s} = {v:.10g}")

    results = {"static_bvp": static_info, "runs": {}}

    # 1. Unsponged short conservation check (gamma_max = 0, T = 5) with dt and dt/2
    print("\n--- Conservation check (A0, gamma_max=0, T=5) ---")
    s_cons_1, _ = run_radial_evolution(sol_bvp, "A0_unsponged_dt004", G_OMEGA, T_end=5.0, R_max=16.0, dr=0.01, dt=0.004, gamma_max=0.0, sample_dt=0.5)
    s_cons_2, _ = run_radial_evolution(sol_bvp, "A0_unsponged_dt002", G_OMEGA, T_end=5.0, R_max=16.0, dr=0.01, dt=0.002, gamma_max=0.0, sample_dt=0.5)
    order_dt = np.log2(s_cons_1["max_ledger_drift_rel"] / max(s_cons_2["max_ledger_drift_rel"], 1e-18))
    print(f"  dt=0.004 max |dH|/H0 = {s_cons_1['max_ledger_drift_rel']:.3e}, gauss_cons = {s_cons_1['max_gauss_rel_cons']:.3e}")
    print(f"  dt=0.002 max |dH|/H0 = {s_cons_2['max_ledger_drift_rel']:.3e}, gauss_cons = {s_cons_2['max_gauss_rel_cons']:.3e}")
    print(f"  Empirical dt convergence order p = {order_dt:.2f}")
    results["conservation_check"] = {
        "dt_004": s_cons_1,
        "dt_002": s_cons_2,
        "empirical_order_p": float(order_dt),
    }

    # 2. Primary long-time runs to T = 100 on R=16, dr=0.01, dt=0.0025
    arms = [
        ("A0_dr001", G_OMEGA, 100.0, 16.0, 0.01, 0.0025, 1.5, 1.0, 0.5),
        ("A1_dr001", G_OMEGA, 100.0, 16.0, 0.01, 0.0025, 1.5, 1.05, 0.5),
        ("C0_dr001", 0.0,     100.0, 16.0, 0.01, 0.0025, 1.5, 1.0, 0.05),
        # Fine-grid cross-check on A1 (dr=0.005, dt=0.00125) to T=100
        ("A1_dr0005", G_OMEGA, 100.0, 16.0, 0.005, 0.00125, 1.5, 1.05, 1.0),
        # Fine-grid cross-check on C0 (dr=0.005, dt=0.00125) to T=15
        ("C0_dr0005", 0.0,     15.0,  16.0, 0.005, 0.00125, 1.5, 1.0, 0.05),
    ]

    for name, gw, Tend, Rmax, dr, dt, gmax, scale_r, sdt in arms:
        print(f"\n--- Running {name} (g_w={gw}, scale_r={scale_r}, dr={dr}, dt={dt}, T={Tend}) ---")
        summ, hist = run_radial_evolution(
            sol_bvp, name, gw, T_end=Tend, R_max=Rmax, dr=dr, dt=dt,
            gamma_max=gmax, scale_r=scale_r, sample_dt=sdt
        )
        print(f"  T_reached={summ['T_reached']:.2f} ({summ['wall_seconds']}s) | "
              f"H0={summ['H0']:.5f}, E_abs/H0={summ['E_abs_frac']:.4e}, ledger_drift={summ['max_ledger_drift_rel']:.3e}")
        print(f"  r_rms: init={summ['r_rms_0']:.5f}, min={summ['r_rms_min']:.5f} ({summ['r_rms_min_ratio']:.3f} r0), "
              f"max={summ['r_rms_max']:.5f} ({summ['r_rms_max_ratio']:.3f} r0), final={summ['r_rms_final']:.5f}")
        print(f"  r_drift(50..100)={summ['r_linear_drift_50_100']} | "
              f"collapse_t(<0.5 r0)={summ['collapse_time_half_r0']} | "
              f"core_slope: {summ['core_slope_0']:.2f} -> max {summ['core_slope_max']:.2f}")
        print(f"  gauss_cons={summ['max_gauss_rel_cons']:.3e}, gauss_fd={summ['max_gauss_rel_fd']:.3e}, "
              f"B_fd_err={summ['max_B_fd_rel_err']:.3e}")
        results["runs"][name] = {"summary": summ, "history": hist}

    out_path = "/home/dan/.gemini/antigravity-cli/brain/137be9d8-4c8c-4616-909b-669128dd856a/scratch/m13_2_audit/radial_1d_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved radial audit results to {out_path}")


if __name__ == "__main__":
    main()
