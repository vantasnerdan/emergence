"""
Independent Solver 1: 3D Cartesian 2nd-Order Central FD + 2nd-Order Geodesic Velocity-Verlet.
Implemented completely from scratch on CuPy (GPU) for OpenWave M13.2 Gate G6 audit.

Differences from primary M13.2 solver:
  - Spatial derivatives & Laplacian: 2nd-order central FD (NOT 4th-order)
  - Time integrator: 2nd-order geodesic Velocity-Verlet (NOT RK4)
  - Boundary conditions: Dirichlet vacuum ghost layer + matrix-free CG discrete Gauss solve
  - Static initial profile: independently solved via scipy.integrate.solve_bvp

Set A parameters: f_pi = 1, m_pi = 1, m_V = sqrt(3), g_omega = 15.
"""
import json
import os
import time
import numpy as np
import cupy as cp
from scipy.integrate import solve_bvp

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

M_PI = 1.0
M_V = np.sqrt(3.0)
G_OMEGA = 15.0


def solve_static_bvp(r_min=1e-3, r_max=14.0, n_init=500):
    """Independently solve the static Adkins-Nappi B=1 hedgehog BVP."""
    s = np.linspace(0.0, 1.0, n_init)
    r_mesh = r_min + (r_max - r_min) * s**2.5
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
        c2 = (M_V**2 * ya[2] + (G_OMEGA / (2.0 * np.pi**2)) * ya[1]**3) / 3.0
        return np.array([
            ya[0] - (np.pi + ya[1] * r_min),
            ya[3] - c2 * r_min,
            yb[1] + (M_PI + 1.0 / r_max) * yb[0],
            yb[3] + (M_V + 1.0 / r_max) * yb[2],
        ])

    sol = solve_bvp(ode, bc, r_mesh, y_guess, tol=1e-9, max_nodes=25000)
    if not sol.success:
        raise RuntimeError(f"Static BVP failed: {sol.message}")
    return sol


def eval_F_profile(sol_bvp, r_np):
    r_min = float(sol_bvp.x[0])
    r_max = float(sol_bvp.x[-1])
    Fp0 = float(sol_bvp.sol(r_min)[1])
    F_end = float(sol_bvp.sol(r_max)[0])

    r_clamped = np.clip(r_np, r_min, r_max)
    F = sol_bvp.sol(r_clamped)[0]
    inner = r_np < r_min
    if np.any(inner):
        F[inner] = np.pi + Fp0 * r_np[inner]
    outer = r_np > r_max
    if np.any(outer):
        F[outer] = F_end * (r_max / r_np[outer]) * np.exp(-M_PI * (r_np[outer] - r_max))
    return F


# --- 2nd-order central finite-difference operators with Dirichlet vacuum BCs ---

def d_central(f, axis, h, ghost_val=0.0):
    """2nd-order central first derivative along `axis` with constant Dirichlet ghost value."""
    inv_2h = 0.5 / h
    out = cp.empty_like(f)
    if axis == 0:
        out[1:-1, :, :] = (f[2:, :, :] - f[:-2, :, :]) * inv_2h
        out[0, :, :] = (f[1, :, :] - ghost_val) * inv_2h
        out[-1, :, :] = (ghost_val - f[-2, :, :]) * inv_2h
    elif axis == 1:
        out[:, 1:-1, :] = (f[:, 2:, :] - f[:, :-2, :]) * inv_2h
        out[:, 0, :] = (f[:, 1, :] - ghost_val) * inv_2h
        out[:, -1, :] = (ghost_val - f[:, -2, :]) * inv_2h
    elif axis == 2:
        out[:, :, 1:-1] = (f[:, :, 2:] - f[:, :, :-2]) * inv_2h
        out[:, :, 0] = (f[:, :, 1] - ghost_val) * inv_2h
        out[:, :, -1] = (ghost_val - f[:, :, -2]) * inv_2h
    return out


def laplacian_7pt(f, h, ghost_val=0.0):
    """2nd-order 7-point 3D Laplacian with constant Dirichlet ghost value."""
    inv_h2 = 1.0 / (h * h)
    out = -6.0 * f
    # x
    out[1:, :, :] += f[:-1, :, :]
    out[:-1, :, :] += f[1:, :, :]
    if ghost_val != 0.0:
        out[0, :, :] += ghost_val
        out[-1, :, :] += ghost_val
    # y
    out[:, 1:, :] += f[:, :-1, :]
    out[:, :-1, :] += f[:, 1:, :]
    if ghost_val != 0.0:
        out[:, 0, :] += ghost_val
        out[:, -1, :] += ghost_val
    # z
    out[:, :, 1:] += f[:, :, :-1]
    out[:, :, :-1] += f[:, :, 1:]
    if ghost_val != 0.0:
        out[:, :, 0] += ghost_val
        out[:, :, -1] += ghost_val
    out *= inv_h2
    return out


def grad_scalar(f, h, ghost_val=0.0):
    return (
        d_central(f, 0, h, ghost_val),
        d_central(f, 1, h, ghost_val),
        d_central(f, 2, h, ghost_val),
    )


def div_vec(vx, vy, vz, h):
    return d_central(vx, 0, h, 0.0) + d_central(vy, 1, h, 0.0) + d_central(vz, 2, h, 0.0)


def curl_vec(vx, vy, vz, h):
    cx = d_central(vz, 1, h, 0.0) - d_central(vy, 2, h, 0.0)
    cy = d_central(vx, 2, h, 0.0) - d_central(vz, 0, h, 0.0)
    cz = d_central(vy, 0, h, 0.0) - d_central(vx, 1, h, 0.0)
    return cx, cy, cz


def triple4(u, v, w):
    """
    Exact 4D triple cross product T(u, v, w)_a = eps_{abcd} u_b v_c w_d.
    u, v, w are tuples/lists of 4 CuPy arrays (shape N,N,N).
    Verified symbolically in verify_sympy.py.
    """
    u0, u1, u2, u3 = u
    v0, v1, v2, v3 = v
    w0, w1, w2, w3 = w

    # 2x2 minors of (v, w)
    m01 = v0 * w1 - v1 * w0
    m02 = v0 * w2 - v2 * w0
    m03 = v0 * w3 - v3 * w0
    m12 = v1 * w2 - v2 * w1
    m13 = v1 * w3 - v3 * w1
    m23 = v2 * w3 - v3 * w2

    t0 = +(u1 * m23 - u2 * m13 + u3 * m12)
    t1 = -(u0 * m23 - u2 * m03 + u3 * m02)
    t2 = +(u0 * m13 - u1 * m03 + u3 * m01)
    t3 = -(u0 * m12 - u1 * m02 + u2 * m01)
    return (t0, t1, t2, t3)


def dot4(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2] + a[3]*b[3]


def solve_discrete_gauss_3d_cg(rhs, h, m_V, tol=1e-13, max_iter=400):
    """
    Solve (-div_h(grad_h(w0)) + m_V^2 w0) = rhs using matrix-free Conjugate Gradient.
    Exact SPD discrete operator matching E_w(0) = -grad_h(w0) and G = div_h(E_w) + m_V^2 w0 - rhs.
    """
    m2 = m_V * m_V

    def apply_A(x):
        gx, gy, gz = grad_scalar(x, h, 0.0)
        return -div_vec(gx, gy, gz, h) + m2 * x

    x = cp.zeros_like(rhs)
    r = rhs.copy()
    p = r.copy()
    rs_old = float(cp.sum(r * r))
    rhs_norm = float(cp.sqrt(rs_old))
    if rhs_norm < 1e-30:
        return x, 0, 0.0

    for it in range(1, max_iter + 1):
        Ap = apply_A(p)
        pAp = float(cp.sum(p * Ap))
        alpha = rs_old / pAp
        x += alpha * p
        r -= alpha * Ap
        rs_new = float(cp.sum(r * r))
        rel = np.sqrt(rs_new) / rhs_norm
        if rel < tol:
            return x, it, rel
        p = r + (rs_new / rs_old) * p
        rs_old = rs_new

    return x, max_iter, float(np.sqrt(rs_old) / rhs_norm)


def run_3d_arm(
    sol_bvp,
    arm_name,
    g_omega,
    N=64,
    L=8.0,
    T_end=30.0,
    dt=0.01,
    gamma_max=1.5,
    shear_eps=0.0,
    radial_scale=1.0,
    sample_dt=0.5,
):
    h = L / N
    dV = h**3

    # Cell-centered Cartesian grid on [-L/2, L/2]^3
    coords_1d = -0.5 * L + (np.arange(N) + 0.5) * h
    X, Y, Z = np.meshgrid(coords_1d, coords_1d, coords_1d, indexing="ij")
    R_grid = np.sqrt(X**2 + Y**2 + Z**2)

    # Sponge damping: gamma = 0 identically for r < 0.75 * (L/2)
    r_half = 0.5 * L
    s_np = np.clip((R_grid - 0.75 * r_half) / (0.25 * r_half), 0.0, 1.0)
    gamma = cp.asarray(gamma_max * s_np**2, dtype=cp.float64)
    R2_gpu = cp.asarray(R_grid**2, dtype=cp.float64)

    # Initial profile with optional radial compression or volume-preserving shear
    if shear_eps != 0.0:
        Xp = np.exp(shear_eps) * X
        Yp = np.exp(-shear_eps) * Y
        Zp = Z
    else:
        Xp = radial_scale * X
        Yp = radial_scale * Y
        Zp = radial_scale * Z

    Rp = np.sqrt(Xp**2 + Yp**2 + Zp**2)
    F_init = eval_F_profile(sol_bvp, Rp)
    sinF = np.sin(F_init)
    cosF = np.cos(F_init)

    # Volume-preserving coordinate map on full hedgehog field Phi(x')
    Phi0_np = cosF
    Phi1_np = sinF * (Xp / Rp)
    Phi2_np = sinF * (Yp / Rp)
    Phi3_np = sinF * (Zp / Rp)

    Phi = [
        cp.asarray(Phi0_np, dtype=cp.float64),
        cp.asarray(Phi1_np, dtype=cp.float64),
        cp.asarray(Phi2_np, dtype=cp.float64),
        cp.asarray(Phi3_np, dtype=cp.float64),
    ]
    # Enforce exact unit norm
    norm_Phi = cp.sqrt(dot4(Phi, Phi))
    Phi = [p / norm_Phi for p in Phi]

    Vel = [cp.zeros((N, N, N), dtype=cp.float64) for _ in range(4)]
    wx = cp.zeros((N, N, N), dtype=cp.float64)
    wy = cp.zeros((N, N, N), dtype=cp.float64)
    wz = cp.zeros((N, N, N), dtype=cp.float64)

    # Compute initial spatial derivatives and B^0
    def spatial_cache(Phi_c, wx_c, wy_c, wz_c):
        # Dirichlet vacuum ghost: Phi = (1, 0, 0, 0)
        ghosts = (1.0, 0.0, 0.0, 0.0)
        dPx = [d_central(Phi_c[a], 0, h, ghosts[a]) for a in range(4)]
        dPy = [d_central(Phi_c[a], 1, h, ghosts[a]) for a in range(4)]
        dPz = [d_central(Phi_c[a], 2, h, ghosts[a]) for a in range(4)]
        lapP = [laplacian_7pt(Phi_c[a], h, ghosts[a]) for a in range(4)]

        T_yz = triple4(Phi_c, dPy, dPz)
        T_zx = triple4(Phi_c, dPz, dPx)
        T_xy = triple4(Phi_c, dPx, dPy)

        B0 = (1.0 / (2.0 * np.pi**2)) * dot4(dPx, T_yz)

        Bx_w, By_w, Bz_w = curl_vec(wx_c, wy_c, wz_c, h)
        ccx, ccy, ccz = curl_vec(Bx_w, By_w, Bz_w, h)
        div_w = div_vec(wx_c, wy_c, wz_c, h)
        return {
            "dPx": dPx, "dPy": dPy, "dPz": dPz, "lapP": lapP,
            "T_yz": T_yz, "T_zx": T_zx, "T_xy": T_xy, "B0": B0,
            "Bw": (Bx_w, By_w, Bz_w), "curlB": (ccx, ccy, ccz), "div_w": div_w,
        }

    cache = spatial_cache(Phi, wx, wy, wz)

    if g_omega != 0.0:
        w0, cg_iters, cg_rel = solve_discrete_gauss_3d_cg(g_omega * cache["B0"], h, M_V)
    else:
        w0 = cp.zeros((N, N, N), dtype=cp.float64)
        cg_iters, cg_rel = 0, 0.0

    gw0x, gw0y, gw0z = grad_scalar(w0, h, 0.0)
    Ex = -gw0x
    Ey = -gw0y
    Ez = -gw0z

    # Exact tangential acceleration for (Vel, E) at fixed spatial configuration (Phi, w, cache)
    inv_2pi2 = 1.0 / (2.0 * np.pi**2)
    m2_pi = M_PI * M_PI
    m2_V = M_V * M_V

    def compute_accel(Phi_c, Vel_c, wx_c, wy_c, wz_c, Ex_c, Ey_c, Ez_c, sc, check_work=False):
        if g_omega != 0.0:
            T_yz, T_zx, T_xy = sc["T_yz"], sc["T_zx"], sc["T_xy"]
            Bx_w, By_w, Bz_w = sc["Bw"]

            # B^i = -(1 / (2 pi^2)) * (Vel . T_{jk})
            Bcur_x = -inv_2pi2 * dot4(Vel_c, T_yz)
            Bcur_y = -inv_2pi2 * dot4(Vel_c, T_zx)
            Bcur_z = -inv_2pi2 * dot4(Vel_c, T_xy)

            # Magnetic triple products T(Phi, Vel, d_i Phi)
            T_tx = triple4(Phi_c, Vel_c, sc["dPx"])
            T_ty = triple4(Phi_c, Vel_c, sc["dPy"])
            T_tz = triple4(Phi_c, Vel_c, sc["dPz"])

            pref = -g_omega * inv_2pi2
            F_int = [
                pref * (
                    Ex_c * T_yz[a] + Ey_c * T_zx[a] + Ez_c * T_xy[a]
                    - Bx_w * T_tx[a] - By_w * T_ty[a] - Bz_w * T_tz[a]
                )
                for a in range(4)
            ]

            if check_work:
                # Verify exact pointwise energy exchange identity: Vel . F_int == g_w * E . B_cur
                lhs = dot4(Vel_c, F_int)
                rhs = g_omega * (Ex_c * Bcur_x + Ey_c * Bcur_y + Ez_c * Bcur_z)
                err_work = float(cp.max(cp.abs(lhs - rhs)))
                assert err_work < 1e-11, f"Work balance violation: {err_work}"
        else:
            Bcur_x = Bcur_y = Bcur_z = 0.0
            F_int = (0.0, 0.0, 0.0, 0.0)

        # Raw force on Phi (without centripetal -|v|^2 Phi, which geodesic drift handles exactly)
        raw = [
            sc["lapP"][0] + m2_pi + F_int[0],
            sc["lapP"][1] + F_int[1],
            sc["lapP"][2] + F_int[2],
            sc["lapP"][3] + F_int[3],
        ]
        # Project tangent to S^3: a_v = raw - (Phi . raw) Phi - gamma * Vel
        proj = dot4(Phi_c, raw)
        av = [raw[a] - proj * Phi_c[a] - gamma * Vel_c[a] for a in range(4)]

        ccx, ccy, ccz = sc["curlB"]
        aEx = ccx + m2_V * wx_c - g_omega * Bcur_x - gamma * Ex_c
        aEy = ccy + m2_V * wy_c - g_omega * Bcur_y - gamma * Ey_c
        aEz = ccz + m2_V * wz_c - g_omega * Bcur_z - gamma * Ez_c
        return av, (aEx, aEy, aEz)

    def project_tangent(Phi_c, Vel_c):
        d = dot4(Phi_c, Vel_c)
        return [Vel_c[a] - d * Phi_c[a] for a in range(4)]

    def geodesic_drift(Phi_c, Vel_c, dt_step):
        """Exact geodesic flow on TS^3 for H_kin = (1/2)|v|^2."""
        v2 = dot4(Vel_c, Vel_c)
        v_norm = cp.sqrt(v2)
        theta = v_norm * dt_step
        cos_t = cp.cos(theta)
        # sinc_t = sin(theta) / v_norm = dt_step * (sin(theta)/theta)
        sin_over_v = cp.where(theta > 1e-6, cp.sin(theta) / cp.where(theta > 1e-6, v_norm, 1.0), dt_step * (1.0 - theta**2 / 6.0))
        v_sin = v_norm * cp.sin(theta)

        Phi_new = [cos_t * Phi_c[a] + sin_over_v * Vel_c[a] for a in range(4)]
        Vel_new = [-v_sin * Phi_c[a] + cos_t * Vel_c[a] for a in range(4)]

        # Re-normalize to eliminate float64 drift (< 1e-15)
        nrm = cp.sqrt(dot4(Phi_new, Phi_new))
        Phi_new = [p / nrm for p in Phi_new]
        Vel_new = project_tangent(Phi_new, Vel_new)
        return Phi_new, Vel_new

    def diagnostics(Phi_c, Vel_c, w0_c, wx_c, wy_c, wz_c, Ex_c, Ey_c, Ez_c, sc):
        # Energies using 2nd-order central gradient (matching discrete Hamiltonian)
        kin_P = 0.5 * dot4(Vel_c, Vel_c)
        grad_P = 0.5 * (dot4(sc["dPx"], sc["dPx"]) + dot4(sc["dPy"], sc["dPy"]) + dot4(sc["dPz"], sc["dPz"]))
        # Also compute 1-sided/7pt consistent gradient energy: -0.5 * sum_a (Phi_a - ghost_a) lap_7pt(Phi_a)
        # Wait: standard 7-pt gradient energy is 0.5 * sum_i ((Phi_{i+1} - Phi_i)/h)^2, which equals -0.5 * Phi . lap_7pt(Phi) on Dirichlet!
        ghosts = (1.0, 0.0, 0.0, 0.0)
        grad_P_7pt = -0.5 * sum((Phi_c[a] - ghosts[a]) * sc["lapP"][a] for a in range(4))
        mass_P = m2_pi * (1.0 - Phi_c[0])

        Bx_w, By_w, Bz_w = sc["Bw"]
        E_em = 0.5 * (Ex_c**2 + Ey_c**2 + Ez_c**2) + 0.5 * (Bx_w**2 + By_w**2 + Bz_w**2)
        E_proca_m = 0.5 * m2_V * (w0_c**2 + wx_c**2 + wy_c**2 + wz_c**2)

        H_7pt = float(cp.sum(kin_P + grad_P_7pt + mass_P + E_em + E_proca_m) * dV)
        H_cent = float(cp.sum(kin_P + grad_P + mass_P + E_em + E_proca_m) * dV)

        B0 = sc["B0"]
        B_tot = float(cp.sum(B0) * dV)
        r2_num = float(cp.sum(R2_gpu * B0) * dV)
        r_rms = float(np.sqrt(max(r2_num / B_tot, 0.0))) if B_tot > 1e-12 else float("nan")

        # Also check positive-part r_rms in case B0 oscillates during C0 unwinding
        B0_abs = cp.abs(B0)
        B_abs_tot = float(cp.sum(B0_abs) * dV)

        phi0_min = float(cp.min(Phi_c[0]))
        norm_err = float(cp.max(cp.abs(cp.sqrt(dot4(Phi_c, Phi_c)) - 1.0)))

        # Proca Gauss constraint G = div_h(E) + m_V^2 w0 - g_w B0
        G_field = div_vec(Ex_c, Ey_c, Ez_c, h) + m2_V * w0_c - g_omega * B0
        G_l2 = float(cp.sqrt(cp.sum(G_field**2) * dV))
        if g_omega != 0.0:
            src_l2 = float(cp.sqrt(cp.sum((g_omega * B0)**2) * dV))
            gauss_rel = G_l2 / max(src_l2, 1e-30)
        else:
            gauss_rel = G_l2

        return {
            "H": H_7pt,
            "H_cent": H_cent,
            "B": B_tot,
            "B_abs": B_abs_tot,
            "r_rms": r_rms,
            "phi0_min": phi0_min,
            "norm_err": norm_err,
            "gauss_rel": gauss_rel,
            "w0_max": float(cp.max(w0_c)),
        }

    # Verify work balance identity on a random non-zero velocity probe before starting
    if g_omega != 0.0:
        rng = cp.random.default_rng(42)
        v_probe = [rng.standard_normal((N, N, N)) * 0.01 for _ in range(4)]
        v_probe = project_tangent(Phi, v_probe)
        compute_accel(Phi, v_probe, wx, wy, wz, Ex, Ey, Ez, cache, check_work=True)

    d0 = diagnostics(Phi, Vel, w0, wx, wy, wz, Ex, Ey, Ez, cache)
    E_abs = 0.0
    history = [{"t": 0.0, "E_abs": 0.0, **d0}]

    n_steps = int(round(T_end / dt))
    sample_every = max(1, int(round(sample_dt / dt)))

    t0_wall = time.time()
    blown_up = False
    collapse_time_r = None
    unwind_time_B = None

    for step in range(1, n_steps + 1):
        # --- 2nd-order Geodesic Velocity-Verlet ---
        # 1. Half-kick p^n -> p^{n+1/2} (midpoint predictor-corrector for velocity-dependent forces)
        w0_half = w0 - 0.5 * dt * cache["div_w"]

        av0, (aEx0, aEy0, aEz0) = compute_accel(Phi, Vel, wx, wy, wz, Ex, Ey, Ez, cache)
        v_mid = project_tangent(Phi, [Vel[a] + 0.25 * dt * av0[a] for a in range(4)])
        Ex_mid = Ex + 0.25 * dt * aEx0
        Ey_mid = Ey + 0.25 * dt * aEy0
        Ez_mid = Ez + 0.25 * dt * aEz0

        av1, (aEx1, aEy1, aEz1) = compute_accel(Phi, v_mid, wx, wy, wz, Ex_mid, Ey_mid, Ez_mid, cache)
        Vel_half = project_tangent(Phi, [Vel[a] + 0.5 * dt * av1[a] for a in range(4)])
        Ex_half = Ex + 0.5 * dt * aEx1
        Ey_half = Ey + 0.5 * dt * aEy1
        Ez_half = Ez + 0.5 * dt * aEz1

        # Midpoint sponge power quadrature
        P_abs = float(cp.sum(gamma * (dot4(Vel_half, Vel_half) + Ex_half**2 + Ey_half**2 + Ez_half**2)) * dV)
        E_abs += dt * P_abs

        # 2. Full drift q^n -> q^{n+1}
        Phi, Vel_par = geodesic_drift(Phi, Vel_half, dt)
        gw0x, gw0y, gw0z = grad_scalar(w0_half, h, 0.0)
        wx = wx - dt * (Ex_half + gw0x)
        wy = wy - dt * (Ey_half + gw0y)
        wz = wz - dt * (Ez_half + gw0z)

        # 3. Recompute spatial derivatives at q^{n+1}
        cache = spatial_cache(Phi, wx, wy, wz)

        # 4. Second half-kick p^{n+1/2} -> p^{n+1}
        w0 = w0_half - 0.5 * dt * cache["div_w"]

        av0, (aEx0, aEy0, aEz0) = compute_accel(Phi, Vel_par, wx, wy, wz, Ex_half, Ey_half, Ez_half, cache)
        v_mid = project_tangent(Phi, [Vel_par[a] + 0.25 * dt * av0[a] for a in range(4)])
        Ex_mid = Ex_half + 0.25 * dt * aEx0
        Ey_mid = Ey_half + 0.25 * dt * aEy0
        Ez_mid = Ez_half + 0.25 * dt * aEz0

        av1, (aEx1, aEy1, aEz1) = compute_accel(Phi, v_mid, wx, wy, wz, Ex_mid, Ey_mid, Ez_mid, cache)
        Vel = project_tangent(Phi, [Vel_par[a] + 0.5 * dt * av1[a] for a in range(4)])
        Ex = Ex_half + 0.5 * dt * aEx1
        Ey = Ey_half + 0.5 * dt * aEy1
        Ez = Ez_half + 0.5 * dt * aEz1

        if step % sample_every == 0 or step == n_steps:
            t_now = step * dt
            if not bool(cp.all(cp.isfinite(Phi[0]))):
                blown_up = True
                print(f"  [{arm_name}] NaN/Inf at t = {t_now:.4f}")
                break
            diag = diagnostics(Phi, Vel, w0, wx, wy, wz, Ex, Ey, Ez, cache)
            history.append({"t": float(t_now), "E_abs": float(E_abs), **diag})
            if collapse_time_r is None and diag["r_rms"] < 0.5 * d0["r_rms"]:
                collapse_time_r = float(t_now)
            if unwind_time_B is None and abs(diag["B"] - d0["B"]) / max(abs(d0["B"]), 1e-12) > 0.15:
                unwind_time_B = float(t_now)

    cp.cuda.Stream.null.synchronize()
    elapsed = time.time() - t0_wall

    H0 = d0["H"]
    B0_val = d0["B"]
    r0 = d0["r_rms"]
    ts = np.array([x["t"] for x in history])
    Hs = np.array([x["H"] for x in history])
    Eabs_s = np.array([x["E_abs"] for x in history])
    Bs = np.array([x["B"] for x in history])
    rs = np.array([x["r_rms"] for x in history])
    phi0s = np.array([x["phi0_min"] for x in history])
    norms = np.array([x["norm_err"] for x in history])
    gauss_s = np.array([x["gauss_rel"] for x in history])

    ledger_drift = np.abs(Hs + Eabs_s - H0) / H0
    B_rel_err = np.abs(Bs - B0_val) / max(abs(B0_val), 1e-12)
    late_mask = (ts >= 15.0) & (ts <= 30.0)
    r_mean_15_30 = float(np.mean(rs[late_mask])) if np.any(late_mask) else None

    # Check G1 conditions
    g1_B = float(np.max(B_rel_err)) < 0.05
    g1_r = (float(np.min(rs)) >= 0.65 * r0) and (float(np.max(rs)) <= 1.50 * r0)
    g1_core = float(np.max(phi0s)) < -0.90
    g1_abs = float(Eabs_s[-1] / H0) < 0.10
    g1_pass = bool((not blown_up) and g1_B and g1_r and g1_core and g1_abs)

    summary = {
        "arm": arm_name,
        "N": N, "L": L, "h": h, "dt": dt, "g_omega": g_omega,
        "shear_eps": shear_eps, "radial_scale": radial_scale,
        "gamma_max": gamma_max,
        "T_target": T_end, "T_reached": float(ts[-1]),
        "wall_seconds": round(elapsed, 2),
        "cg_iters": cg_iters, "cg_rel": float(cg_rel),
        "blown_up": blown_up,
        "H0": float(H0),
        "H0_cent": float(d0["H_cent"]),
        "H_final": float(Hs[-1]),
        "E_abs_final": float(Eabs_s[-1]),
        "E_abs_frac": float(Eabs_s[-1] / H0),
        "max_ledger_drift_rel": float(np.max(ledger_drift)),
        "B0": float(B0_val),
        "B_final": float(Bs[-1]),
        "B_min": float(np.min(Bs)),
        "max_B_rel_err": float(np.max(B_rel_err)),
        "r_rms_0": float(r0),
        "r_rms_min": float(np.min(rs)),
        "r_rms_max": float(np.max(rs)),
        "r_rms_final": float(rs[-1]),
        "r_rms_min_ratio": float(np.min(rs) / r0),
        "r_rms_max_ratio": float(np.max(rs) / r0),
        "r_mean_15_30": r_mean_15_30,
        "phi0_min_initial": float(phi0s[0]),
        "phi0_min_worst": float(np.max(phi0s)),
        "max_norm_err": float(np.max(norms)),
        "max_gauss_rel": float(np.max(gauss_s)),
        "collapse_time_half_r0": collapse_time_r,
        "unwind_time_15pct_B": unwind_time_B,
        "G1_checks": {
            "B_within_5pct": g1_B,
            "r_rms_in_065_150": g1_r,
            "core_phi0_lt_neg090": g1_core,
            "E_abs_lt_10pct": g1_abs,
            "G1_pass": g1_pass,
        },
    }
    return summary, history


def main():
    print("=" * 72)
    print("INDEPENDENT SOLVER 1: 3D 2nd-order FD + Geodesic Velocity-Verlet (GPU)")
    print("=" * 72)
    sol_bvp = solve_static_bvp()
    print("Independent static BVP solved successfully.")

    results = {"solver": "3D_2nd_order_central_FD_geodesic_velocity_verlet", "runs": {}}

    # 1. Unsponged dt-halving conservation check (R1, A0, gamma_max=0, T=4.0)
    print("\n--- Unsponged dt-halving conservation check (R1, A0, gamma=0, T=4) ---")
    s_dt1, _ = run_3d_arm(sol_bvp, "A0_unsponged_dt010", G_OMEGA, N=64, L=8.0, T_end=4.0, dt=0.01, gamma_max=0.0, sample_dt=0.2)
    s_dt2, _ = run_3d_arm(sol_bvp, "A0_unsponged_dt005", G_OMEGA, N=64, L=8.0, T_end=4.0, dt=0.005, gamma_max=0.0, sample_dt=0.2)
    p_order = np.log2(s_dt1["max_ledger_drift_rel"] / max(s_dt2["max_ledger_drift_rel"], 1e-18))
    print(f"  dt=0.010: max |dH|/H0 = {s_dt1['max_ledger_drift_rel']:.3e}, gauss={s_dt1['max_gauss_rel']:.3e}, norm={s_dt1['max_norm_err']:.3e} ({s_dt1['wall_seconds']}s)")
    print(f"  dt=0.005: max |dH|/H0 = {s_dt2['max_ledger_drift_rel']:.3e}, gauss={s_dt2['max_gauss_rel']:.3e}, norm={s_dt2['max_norm_err']:.3e} ({s_dt2['wall_seconds']}s)")
    print(f"  Empirical temporal order p = {p_order:.2f}")
    results["conservation_check"] = {
        "dt_010": s_dt1,
        "dt_005": s_dt2,
        "empirical_order_p": float(p_order),
    }

    # 2. Primary audit runs on R1 (N=64, L=8.0, h=0.125)
    configs = [
        ("R1_A0", G_OMEGA, 64, 8.0, 30.0, 0.01, 1.5, 0.0,  1.0, 0.5),
        ("R1_A2", G_OMEGA, 64, 8.0, 30.0, 0.01, 1.5, 0.05, 1.0, 0.5),
        ("R1_C0", 0.0,     64, 8.0, 15.0, 0.01, 1.5, 0.0,  1.0, 0.1),
    ]

    for name, gw, N, L, Tend, dt, gmax, shear, rscale, sdt in configs:
        print(f"\n--- Running {name} (N={N}, L={L}, g_w={gw}, shear={shear}, T={Tend}, dt={dt}) ---")
        summ, hist = run_3d_arm(
            sol_bvp, name, gw, N=N, L=L, T_end=Tend, dt=dt,
            gamma_max=gmax, shear_eps=shear, radial_scale=rscale, sample_dt=sdt
        )
        print(f"  Done in {summ['wall_seconds']}s | H0={summ['H0']:.4f} (cent {summ['H0_cent']:.4f}), "
              f"E_abs/H0={summ['E_abs_frac']:.4e}, ledger_drift={summ['max_ledger_drift_rel']:.3e}")
        print(f"  B: {summ['B0']:.5f} -> {summ['B_final']:.5f} (min {summ['B_min']:.5f}, max_err={summ['max_B_rel_err']:.4f})")
        print(f"  r_rms: {summ['r_rms_0']:.5f} -> [{summ['r_rms_min']:.5f} ({summ['r_rms_min_ratio']:.3f}), "
              f"{summ['r_rms_max']:.5f} ({summ['r_rms_max_ratio']:.3f})], final={summ['r_rms_final']:.5f}, "
              f"mean[15,30]={summ['r_mean_15_30']}")
        print(f"  phi0_min: init={summ['phi0_min_initial']:.5f}, worst={summ['phi0_min_worst']:.5f} | "
              f"gauss_rel={summ['max_gauss_rel']:.3e}, norm_err={summ['max_norm_err']:.3e}")
        print(f"  collapse_t(<0.5 r0)={summ['collapse_time_half_r0']}, unwind_t(>15% B)={summ['unwind_time_15pct_B']}")
        print(f"  G1_checks = {summ['G1_checks']}")
        results["runs"][name] = {"summary": summ, "history": hist}

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cartesian_3d_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved 3D audit results to {out_path}")


if __name__ == "__main__":
    main()
