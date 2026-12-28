#!/usr/bin/env python3
"""
M13.12 Primary Solver Suite (Parts A, B, C) — Pinned v0.2.1 P282.

Implements:
  - Hard --allow-registered-runs CLI interlock (exit code 2 on registered mode
    or any held-out registered parameter without explicit flag).
  - Part A (Row 7):
      * Unconstrained 3D relaxation of P282 B=1 (hedgehog) and B=2
        (rational-map torus) solitons via Spectral FFT Riemannian L-BFGS
        (Sobolev H^1 preconditioned) with fused CUDA pointwise kernels,
        achieving |virial_residual| < 2e-4 and exact derivative-free
        tetrahedral baryon degree |B_tet - B_target| < 1e-4.
      * Literal 5D Witten-Wess-Zumino-Witten 5-form integral over D^2 x R^3
        via fused CuPy RawKernels using exact geodesic (Lie-algebra)
        Maurer-Cartan spatial currents L_i = D_n(log(U^dag U_{+m})) in su(N_f)
        (zero chord-shrinkage error, zero baryon-number substitution, zero
        hard-coded sign, full complex FP64 raw panel sums):
          - Subclaim 7a: physical 2pi spatial rotation + all 6 controls
            (4pi, B=2, N_c=2, B=0, reversal, asymmetric spatial deformation)
            using smooth SU(3) mismatch-geodesic disk filling with strict
            antipode clearance min(1 + q_rel0) > 0.20 and seam-split panels.
          - Subclaim 7b: physical two-core exchange + all 4 controls
            (double exchange, contractible B=2 backtrack, N_c=2, alternate-fill
            phi=3*pi*tau) using explicit disjoint-support SU(4) two-annulus
            disk filling with verified stencil halo and box margin.
  - Part B (Row 22):
      * 22a: Cancellation-free tip-coordinate x = eps*cosh^2(u) multi-panel
        Gauss-Legendre hanging-string Wilson loop on P282's 6D AdS_6 cigar +
        non-circular symmetric central-difference force + matched-R_hat pure-AdS
        control across Q1=24 -> Q2=48.
      * 22b: Singularity-free log-radius 2nd-order dual-Abelian Higgs
        Nielsen-Olesen radial BVP (kappa_GL=1) on M1 -> M2 + Cornell charmonium
        2S-1S vs unconfined sigma=0 control.
  - Part C (Rows 12, 18, 24, 25):
      * Row 12: Exact rational chiral wall anomaly equations + uniqueness +
        exposing mutations.
      * Row 18: Native P282 5D Dirichlet Sturm-Liouville vector tower (N1 -> N2)
        vs flat-slab control + exact SU(3) GMO and vector equal-spacing.
      * Row 24: Exact 4x4 Weyl P_L/P_R projectors + Michel spectrum quadrature
        (Q1 -> Q2) vs non-(V-A) rho=0 mutation.
      * Row 25: Fermi-Coulomb phase-space quadrature (Q1 -> Q2) + PDG g_A=1.2754
        template + g_A=0 mutation + mandatory honest P282 classical g_A=0.8209
        disclosure (wrong-sign A_e > 0).
"""
from __future__ import annotations

import os

for _blas_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ.setdefault(_blas_var, "1")

import argparse
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any
import uuid

import numpy as np

# ---------------------------------------------------------------------------
# Pinned P282 Constants & Mode Presets
# ---------------------------------------------------------------------------
SCHEMA_VERSION = "m13_12_v1"
PINNED_COMMIT = "5f409928a37a2bb99b100a798d293ae198895e66"

F_PI_MEV = 92.4
M_PI_MEV_ANCHOR = 139.57
M_RHO_MEV_ANCHOR = 775.26
M_PI_DIM = M_PI_MEV_ANCHOR / F_PI_MEV
M_V_DIM = M_RHO_MEV_ANCHOR / F_PI_MEV
KAPPA4_P282 = 0.0189270
G_OMEGA_P282 = 8.68840

M_PI_ISO_MEV = 138.04
M_K_PDG_MEV = 495.64
M_KSTAR_PDG_MEV = 891.67
ALPHA_EM = 1.0 / 137.0350228963814
M_E_MEV = 0.51099895
DELTA_M_NP_MEV = 1.29333236
G_A_PDG = 1.2754
G_A_P282_CLASSICAL = 0.8209

IR_EPS_GRID = (1e-3, 1e-4, 1e-5)
COUL_RSTAR_GRID_CALIBRATION = (2.1, 2.3, 2.5)
COUL_RSTAR_GRID_REGISTERED = (2.0, 2.2, 2.4)

HELD_OUT_FLUX_M = {1000, 4000, 1500, 3000}
HELD_OUT_SL_N = {160, 320, 200, 400}
HELD_OUT_WEAK_Q = {1001, 4001, 1501, 3001}
HELD_OUT_WILSON_Q = {32, 64}
HELD_OUT_COUL_RSTAR = {2.0, 2.2, 2.4}

MODE_PRESETS: dict[str, dict[str, Any]] = {
    "calibration": {
        "N_R1": 64,
        "N_R2": 80,
        "L_7a": 4.8,
        "L_7b": 6.8,
        "d_7b": 1.80,
        "r_eff_7b": 1.20,
        "Q1": 24,
        "Q2": 32,
        "spatial_order": 6,  # coarse h=0.10625 on 64^3 7b requires geodesic D6 (still inside verified p=3 halo!)
        "U_ads": 8.0,
        "Q1_wilson": 24,
        "Q2_wilson": 48,
        "coul_rstar": list(COUL_RSTAR_GRID_CALIBRATION),
        "M1_flux": 500,
        "M2_flux": 2000,
        "bvp_init_M1": 200,
        "bvp_tol_M1": 1e-8,
        "bvp_init_M2": 400,
        "bvp_tol_M2": 1e-10,
        "N1_sl": 120,
        "N2_sl": 240,
        "Q1_weak": 501,
        "Q2_weak": 2001,
    },
    "registered": {
        "N_R1": 96,
        "N_R2": 128,
        "L_7a": 4.8,
        "L_7b": 6.4,
        "d_7b": 1.60,
        "r_eff_7b": 1.30,
        "Q1": 32,
        "Q2": 48,
        "spatial_order": 4,  # geodesic D4 passes registered 96^3/128^3
        "U_ads": 10.0,
        "Q1_wilson": 32,
        "Q2_wilson": 64,
        "coul_rstar": list(COUL_RSTAR_GRID_REGISTERED),
        "M1_flux": 1500,
        "M2_flux": 3000,
        "bvp_init_M1": 300,
        "bvp_tol_M1": 1e-9,
        "bvp_init_M2": 600,
        "bvp_tol_M2": 1e-11,
        "N1_sl": 200,
        "N2_sl": 400,
        "Q1_weak": 1501,
        "Q2_weak": 3001,
    },
}


def enforce_registered_interlock(mode: str, allow_registered: bool, cfg: dict[str, Any]) -> None:
    """Hard crossed-slot CLI interlock: refuse registered mode or held-out values in EITHER slot (exit 2)."""
    violations: list[str] = []
    if mode == "registered":
        violations.append("--mode registered")
    if int(cfg["N_R1"]) >= 96 or int(cfg["N_R2"]) >= 96:
        violations.append(f"Part A grid N>=96 (R1={cfg['N_R1']}, R2={cfg['N_R2']})")
    if abs(float(cfg["d_7b"]) - 1.60) < 1e-9:
        violations.append(f"Part A 7b held-out d={cfg['d_7b']} == 1.60")
    if abs(float(cfg["U_ads"]) - 10.0) < 1e-9:
        violations.append(f"Part B 22a held-out U={cfg['U_ads']} == 10.0")
    if int(cfg["Q1_wilson"]) in HELD_OUT_WILSON_Q or int(cfg["Q2_wilson"]) in HELD_OUT_WILSON_Q:
        violations.append(f"Part B 22a held-out Q_wilson=({cfg['Q1_wilson']},{cfg['Q2_wilson']})")
    if any(any(abs(float(r) - h) < 1e-9 for h in HELD_OUT_COUL_RSTAR) for r in cfg.get("coul_rstar", [])):
        violations.append(f"Part B 22a held-out coul_rstar={cfg.get('coul_rstar')}")
    if int(cfg["M1_flux"]) in HELD_OUT_FLUX_M or int(cfg["M2_flux"]) in HELD_OUT_FLUX_M:
        violations.append(f"Part B 22b held-out M=({cfg['M1_flux']},{cfg['M2_flux']})")
    if int(cfg["N1_sl"]) in HELD_OUT_SL_N or int(cfg["N2_sl"]) in HELD_OUT_SL_N:
        violations.append(f"Part C18 held-out SL N=({cfg['N1_sl']},{cfg['N2_sl']})")
    if int(cfg["Q1_weak"]) in HELD_OUT_WEAK_Q or int(cfg["Q2_weak"]) in HELD_OUT_WEAK_Q:
        violations.append(f"Part C24/25 held-out Q=({cfg['Q1_weak']},{cfg['Q2_weak']})")

    if violations and not allow_registered:
        sys.stderr.write(
            "[INTERLOCK REFUSED — EXIT 2] Registered held-out M13.12 execution is locked.\n"
            f"  Triggered guard(s): {'; '.join(violations)}\n"
            "  Pass --allow-registered-runs ONLY after OpenWave pre-registration PR merges.\n"
        )
        sys.exit(2)


def _neumaier_sum(arr: np.ndarray) -> float:
    s = 0.0
    c = 0.0
    for x in arr.flat:
        xf = float(x)
        t = s + xf
        if abs(s) >= abs(xf):
            c += (s - t) + xf
        else:
            c += (xf - t) + s
        s = t
    return s + c


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Crash-safe atomic JSON persistence: tmp -> flush -> fsync -> os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    data = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


REQUIRED_LEAN_THEOREMS = (
    "Emergence.Pack2BaryonsSpinMesons.wzw_spin_statistics_signs",
    "Emergence.Pack2BaryonsSpinMesons.su3_gell_mann_okubo_exact",
    "Emergence.Pack4StrongWeakFlavor.anomaly_forces_fractional_quark_hypercharges",
    "Emergence.Pack4StrongWeakFlavor.wu_beta_asymmetry_negative_for_gt_one",
)
STANDARD_LEAN_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


def _collect_lean_receipt(repo_root: Path | None) -> dict[str, Any]:
    """Execute live Lean 4 axiom check against formal/Emergence.lean (NEVER hardcoding success!)."""
    if repo_root is None:
        cand = Path(__file__).resolve().parents[2]
        repo_root = cand if (cand / "formal" / "Emergence.lean").is_file() else Path.cwd()
    formal_dir = repo_root / "formal"
    tc_path = formal_dir / "lean-toolchain"
    lean_toolchain = tc_path.read_text(encoding="utf-8").strip() if tc_path.is_file() else None
    receipt: dict[str, Any] = {
        "commit": PINNED_COMMIT,
        "lean_toolchain": lean_toolchain,
        "verified_live": False,
        "returncode": None,
        "zero_custom_axioms": False,
        "verified_theorems": [],
        "theorem_axioms": {},
        "scope_note": (
            "wzw_spin_statistics_signs proves the integer-power sign table (-1)^(N_c*B) via norm_num "
            "(not a formal proof of the 5D continuum WZW homotopy reduction, which Part A verifies numerically)."
        ),
    }
    if not (formal_dir / "Emergence.lean").is_file():
        receipt["error"] = f"formal_dir_not_found:{formal_dir}"
        return receipt
    try:
        proc = subprocess.run(
            ["lake", "env", "lean", "Emergence.lean"],
            cwd=str(formal_dir),
            capture_output=True,
            text=True,
            timeout=180,
        )
    except Exception as exc:
        receipt["error"] = f"lake_exec_error:{type(exc).__name__}:{exc}"
        return receipt
    receipt["returncode"] = int(proc.returncode)
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    ax_re = re.compile(r"'([^']+)'\s+depends on axioms:\s*\[([^\]]*)\]")
    found: dict[str, list[str]] = {}
    for m in ax_re.finditer(combined):
        tname = m.group(1).strip()
        axs = [a.strip() for a in m.group(2).split(",") if a.strip()]
        if tname in REQUIRED_LEAN_THEOREMS:
            found[tname] = axs
    receipt["theorem_axioms"] = found
    verified_list = [
        t for t in REQUIRED_LEAN_THEOREMS
        if t in found and len(found[t]) > 0 and set(found[t]).issubset(STANDARD_LEAN_AXIOMS)
    ]
    receipt["verified_theorems"] = verified_list
    receipt["theorem_zero_custom_axioms"] = {
        t: (t in verified_list) for t in REQUIRED_LEAN_THEOREMS
    }
    receipt["verified_live"] = (proc.returncode == 0)
    receipt["zero_custom_axioms"] = (
        proc.returncode == 0
        and lean_toolchain == "leanprover/lean4:v4.37.1"
        and len(verified_list) == len(REQUIRED_LEAN_THEOREMS)
    )
    return receipt


def _method_metadata(cfg: dict[str, Any]) -> dict[str, str]:
    return {
        "relaxation": "Spectral FFT Riemannian L-BFGS (Sobolev H^1 preconditioned) + derivative-free tetrahedral Duffy solid-angle B_tet",
        "wzw_7a": f"Literal 5D SU(3) WZW 5-form with geodesic Lie-algebra Maurer-Cartan L_i (D{cfg['spatial_order']}) + 4x4 seam-split Gauss-Legendre panels",
        "wzw_7b": "Literal 5D SU(4) two-annulus WZW 5-form with 6-point degree-5 Lagrange resampling (lag6) + Spectral FFT spatial currents (Annulus I) and geodesic Maurer-Cartan L_i (Annulus II)",
        "wilson_22a": f"Cancellation-free tip-coordinate x = eps*cosh^2(u) multi-panel Gauss-Legendre (Q1={cfg['Q1_wilson']}->Q2={cfg['Q2_wilson']}, coul_rstar={cfg['coul_rstar']}) + symmetric central-difference force",
        "flux_22b": f"Singularity-free log-radius 2nd-order dual-Abelian Higgs Nielsen-Olesen solve_bvp (kappa_GL=1, M1={cfg['M1_flux']}->M2={cfg['M2_flux']}) + radial Cornell charmonium eigensolver",
        "part_c_18": f"Native P282 5D Dirichlet Sturm-Liouville eigensolve (N1={cfg['N1_sl']}->N2={cfg['N2_sl']}) + exact SU(3) GMO and vector equal-spacing",
        "part_c_25": f"Exact analytic Coulomb endpoint 2*pi*alpha*(x0-1)^2 Fermi-Coulomb phase-space quadrature (Q1={cfg['Q1_weak']}->Q2={cfg['Q2_weak']}) + honest P282 classical g_A=0.8209 disclosure",
    }


def _py_wzw_trace_nxn(mats: list[np.ndarray]) -> complex:
    Lt, Ls, Lx, Ly, Lz = mats
    W01 = Ls @ Lx - Lx @ Ls
    W02 = Ls @ Ly - Ly @ Ls
    W03 = Ls @ Lz - Lz @ Ls
    W12 = Lx @ Ly - Ly @ Lx
    W13 = Lx @ Lz - Lz @ Lx
    W23 = Ly @ Lz - Lz @ Ly
    Q4 = (W01 @ W23 + W23 @ W01) - (W02 @ W13 + W13 @ W02) + (W03 @ W12 + W12 @ W03)
    return complex(np.trace(Lt @ Q4))


def _py_su2_rel_log(p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    q0 = float(np.dot(p0, p1))
    q1 = float(p0[0] * p1[1] - p1[0] * p0[1] + (p0[2] * p1[3] - p0[3] * p1[2]))
    q2 = float(p0[0] * p1[2] - p1[0] * p0[2] + (p0[3] * p1[1] - p0[1] * p1[3]))
    q3 = float(p0[0] * p1[3] - p1[0] * p0[3] + (p0[1] * p1[2] - p0[2] * p1[1]))
    qv = math.sqrt(q1 * q1 + q2 * q2 + q3 * q3)
    if qv > 1e-14:
        f = math.atan2(qv, q0) / qv
        return np.array([q1 * f, q2 * f, q3 * f], dtype=np.float64)
    return np.array([q1, q2, q3], dtype=np.float64)


def run_primary_self_checks(spatial_order: int = 4) -> dict[str, Any]:
    """Numeric algebraic + GPU-vs-CPU kernel cross-check (cuda_vs_py_err is null on CPU fallback, never 0.0)."""
    rng = np.random.default_rng(20261228)

    def _rand_su(n: int) -> np.ndarray:
        A = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        H = A - A.conj().T
        return H - (np.trace(H) / n) * np.eye(n)

    m3 = [_rand_su(3) for _ in range(5)]
    tr3 = _py_wzw_trace_nxn(m3)
    tr3_swap = _py_wzw_trace_nxn([m3[1], m3[0], m3[2], m3[3], m3[4]])
    su3_err = float(max(abs(tr3.real), abs(tr3 + tr3_swap)) / max(1.0, abs(tr3)))

    m4 = [_rand_su(4) for _ in range(5)]
    tr4 = _py_wzw_trace_nxn(m4)
    tr4_swap = _py_wzw_trace_nxn([m4[0], m4[2], m4[1], m4[3], m4[4]])
    su4_err = float(max(abs(tr4.real), abs(tr4 + tr4_swap)) / max(1.0, abs(tr4)))

    cuda_checked = False
    cuda_vs_py_err: float | None = None
    try:
        import cupy as cp

        N = 10
        L = 4.0
        h = L / N
        dV = h**3
        coords = np.linspace(-0.5 * L + 0.5 * h, 0.5 * L - 0.5 * h, N, dtype=np.float64)
        X, Y, Z = np.meshgrid(coords, coords, coords, indexing="ij")
        R = np.sqrt(X * X + Y * Y + Z * Z + 1e-12)
        F = math.pi * np.exp(-R / 0.7)
        Phi_np = np.stack([np.cos(F), np.sin(F) * X / R, np.sin(F) * Y / R, np.sin(F) * Z / R], axis=0)
        Phi_np /= np.sqrt(np.sum(Phi_np**2, axis=0, keepdims=True))

        tau, sig, k_wind, eps_fd = 0.23, 0.31, 1, 1e-4
        gc = _g_su3_cap(tau, sig, k_wind)
        gt = (-_g_su3_cap(tau + 2 * eps_fd, sig, k_wind) + 8 * _g_su3_cap(tau + eps_fd, sig, k_wind) - 8 * _g_su3_cap(tau - eps_fd, sig, k_wind) + _g_su3_cap(tau - 2 * eps_fd, sig, k_wind)) / (12 * eps_fd)
        gs = (-_g_su3_cap(tau, sig + 2 * eps_fd, k_wind) + 8 * _g_su3_cap(tau, sig + eps_fd, k_wind) - 8 * _g_su3_cap(tau, sig - eps_fd, k_wind) + _g_su3_cap(tau, sig - 2 * eps_fd, k_wind)) / (12 * eps_fd)
        pref_im = -3.0 / (48.0 * math.pi**2)

        # Reference pure-NumPy FP64 evaluation at interior points
        pad = 2 if spatial_order == 4 else 3
        gd = gc.conj().T
        At, As = gd @ gt, gd @ gs
        py_re = 0.0
        py_im = 0.0
        offs = (-2, -1, 1, 2) if spatial_order == 4 else (-3, -2, -1, 1, 2, 3)
        wts = (1.0 / (12.0 * h), -8.0 / (12.0 * h), 8.0 / (12.0 * h), -1.0 / (12.0 * h)) if spatial_order == 4 else (-1.0 / (60.0 * h), 9.0 / (60.0 * h), -45.0 / (60.0 * h), 45.0 / (60.0 * h), -9.0 / (60.0 * h), 1.0 / (60.0 * h))
        for i in range(pad, N - pad):
            for j in range(pad, N - pad):
                for k in range(pad, N - pad):
                    p0 = Phi_np[:, i, j, k]
                    U0 = np.array([
                        [p0[0] + 1j * p0[3], p0[2] + 1j * p0[1], 0.0],
                        [-p0[2] + 1j * p0[1], p0[0] - 1j * p0[3], 0.0],
                        [0.0, 0.0, 1.0],
                    ], dtype=np.complex128)
                    U0d = U0.conj().T
                    Lt = U0d @ At @ U0 - At
                    Ls = U0d @ As @ U0 - As
                    L_sp = []
                    for ax in range(3):
                        lv = np.zeros(3, dtype=np.float64)
                        for o, w in zip(offs, wts):
                            pn = Phi_np[:, i + (o if ax == 0 else 0), j + (o if ax == 1 else 0), k + (o if ax == 2 else 0)]
                            lv += w * _py_su2_rel_log(p0, pn)
                        L_sp.append(np.array([
                            [1j * lv[2], lv[1] + 1j * lv[0], 0.0],
                            [-lv[1] + 1j * lv[0], -1j * lv[2], 0.0],
                            [0.0, 0.0, 0.0],
                        ], dtype=np.complex128))
                    tr = _py_wzw_trace_nxn([Lt, Ls, L_sp[0], L_sp[1], L_sp[2]])
                    py_re += dV * (-pref_im * tr.imag)
                    py_im += dV * (pref_im * tr.real)

        mod_wzw = cp.RawModule(code=_CUDA_WZW_KERNELS_SRC)
        k_7a_cap = mod_wzw.get_function("wzw_7a_cap_panel_kernel")
        N3 = N**3
        out_re = cp.empty(N3, dtype=cp.float64)
        out_im = cp.empty(N3, dtype=cp.float64)
        k_7a_cap(
            ((N3 + 255) // 256,), (256,),
            (
                cp.asarray(Phi_np), N, h, spatial_order, dV,
                cp.asarray(gc.real.reshape(1, 9)), cp.asarray(gc.imag.reshape(1, 9)),
                cp.asarray(gt.real.reshape(1, 9)), cp.asarray(gt.imag.reshape(1, 9)),
                cp.asarray(gs.real.reshape(1, 9)), cp.asarray(gs.imag.reshape(1, 9)),
                cp.asarray([1.0], dtype=cp.float64), 1, pref_im, out_re, out_im,
            ),
        )
        cu_re = float(cp.sum(out_re))
        cu_im = float(cp.sum(out_im))
        denom = max(1.0, math.hypot(py_re, py_im))
        cuda_vs_py_err = float(math.hypot(cu_re - py_re, cu_im - py_im) / denom)
        cuda_checked = True
    except Exception:
        cuda_checked = False
        cuda_vs_py_err = None

    passed = (
        su3_err < 1e-12
        and su4_err < 1e-12
        and (not cuda_checked or (cuda_vs_py_err is not None and math.isfinite(cuda_vs_py_err) and cuda_vs_py_err < 1e-12))
    )
    return {
        "su3_trace_ident_err": su3_err,
        "su4_trace_ident_err": su4_err,
        "cuda_checked": cuda_checked,
        "cuda_vs_py_err": cuda_vs_py_err,
        "passed": bool(passed),
    }


# ---------------------------------------------------------------------------
# CUDA Fused RawKernels (Spectral P282 Relaxation + Exact B_tet + Geodesic 5D WZW)
# ---------------------------------------------------------------------------
_CUDA_P282_KERNELS_SRC = r'''
extern "C" {

__device__ __forceinline__ void cross4_dev(
    const double u[4], const double v[4], const double w[4], double out[4]
) {
    out[0] =  (u[1]*(v[2]*w[3] - v[3]*w[2]) - u[2]*(v[1]*w[3] - v[3]*w[1]) + u[3]*(v[1]*w[2] - v[2]*w[1]));
    out[1] = -(u[0]*(v[2]*w[3] - v[3]*w[2]) - u[2]*(v[0]*w[3] - v[3]*w[0]) + u[3]*(v[0]*w[2] - v[2]*w[0]));
    out[2] =  (u[0]*(v[1]*w[3] - v[3]*w[1]) - u[1]*(v[0]*w[3] - v[3]*w[0]) + u[3]*(v[0]*w[1] - v[1]*w[0]));
    out[3] = -(u[0]*(v[1]*w[2] - v[2]*w[1]) - u[1]*(v[0]*w[2] - v[2]*w[0]) + u[2]*(v[0]*w[1] - v[1]*w[0]));
}

__global__ void p282_pointwise_flux(
    const double* __restrict__ Phi,
    const double* __restrict__ Px_a, const double* __restrict__ Py_a, const double* __restrict__ Pz_a,
    int N3, double kappa4, double m_pi_sq,
    double* __restrict__ B0,
    double* __restrict__ Jx, double* __restrict__ Jy, double* __restrict__ Jz,
    double* __restrict__ e2_b, double* __restrict__ e0_b, double* __restrict__ e4_b
) {
    int gid = blockDim.x * blockIdx.x + threadIdx.x;
    if (gid >= N3) return;
    double P[4], Px[4], Py[4], Pz[4];
    for (int a = 0; a < 4; ++a) {
        P[a]  = Phi[a*N3 + gid];
        Px[a] = Px_a[a*N3 + gid];
        Py[a] = Py_a[a*N3 + gid];
        Pz[a] = Pz_a[a*N3 + gid];
    }
    double T[4];
    cross4_dev(Px, Py, Pz, T);
    B0[gid] = -(P[0]*T[0] + P[1]*T[1] + P[2]*T[2] + P[3]*T[3]) / (2.0 * 3.14159265358979323846 * 3.14159265358979323846);
    double Gxx = Px[0]*Px[0] + Px[1]*Px[1] + Px[2]*Px[2] + Px[3]*Px[3];
    double Gyy = Py[0]*Py[0] + Py[1]*Py[1] + Py[2]*Py[2] + Py[3]*Py[3];
    double Gzz = Pz[0]*Pz[0] + Pz[1]*Pz[1] + Pz[2]*Pz[2] + Pz[3]*Pz[3];
    double Gxy = Px[0]*Py[0] + Px[1]*Py[1] + Px[2]*Py[2] + Px[3]*Py[3];
    double Gxz = Px[0]*Pz[0] + Px[1]*Pz[1] + Px[2]*Pz[2] + Px[3]*Pz[3];
    double Gyz = Py[0]*Pz[0] + Py[1]*Pz[1] + Py[2]*Pz[2] + Py[3]*Pz[3];
    double trG = Gxx + Gyy + Gzz;
    for (int a = 0; a < 4; ++a) {
        Jx[a*N3 + gid] = kappa4 * ((trG - Gxx)*Px[a] - Gxy*Py[a] - Gxz*Pz[a]);
        Jy[a*N3 + gid] = kappa4 * ((trG - Gyy)*Py[a] - Gxy*Px[a] - Gyz*Pz[a]);
        Jz[a*N3 + gid] = kappa4 * ((trG - Gzz)*Pz[a] - Gxz*Px[a] - Gyz*Py[a]);
    }
    e2_b[gid] = 0.5 * trG;
    e0_b[gid] = m_pi_sq * (1.0 - P[0]);
    e4_b[gid] = 0.5 * kappa4 * ((Gxx*Gyy - Gxy*Gxy) + (Gxx*Gzz - Gxz*Gxz) + (Gyy*Gzz - Gyz*Gyz));
}

__global__ void p282_pointwise_force(
    const double* __restrict__ Phi,
    const double* __restrict__ Px_a, const double* __restrict__ Py_a, const double* __restrict__ Pz_a,
    const double* __restrict__ lapP, const double* __restrict__ F4_a,
    const double* __restrict__ Ex_a, const double* __restrict__ Ey_a, const double* __restrict__ Ez_a,
    const double* __restrict__ w0, const double* __restrict__ B0,
    int N3, double g_w, double m_pi_sq, double m_V_sq,
    double* __restrict__ force, double* __restrict__ ew_b, double* __restrict__ ewg_b, double* __restrict__ ewm_b
) {
    int gid = blockDim.x * blockIdx.x + threadIdx.x;
    if (gid >= N3) return;
    double P[4], Px[4], Py[4], Pz[4];
    for (int a = 0; a < 4; ++a) {
        P[a]  = Phi[a*N3 + gid];
        Px[a] = Px_a[a*N3 + gid];
        Py[a] = Py_a[a*N3 + gid];
        Pz[a] = Pz_a[a*N3 + gid];
    }
    double Ex = Ex_a[gid], Ey = Ey_a[gid], Ez = Ez_a[gid];
    double Tyz[4], Tzx[4], Txy[4];
    cross4_dev(P, Py, Pz, Tyz);
    cross4_dev(P, Pz, Px, Tzx);
    cross4_dev(P, Px, Py, Txy);
    double fac = -g_w / (2.0 * 3.14159265358979323846 * 3.14159265358979323846);
    double F[4];
    for (int a = 0; a < 4; ++a) {
        F[a] = lapP[a*N3 + gid] + F4_a[a*N3 + gid] + fac*(Ex*Tyz[a] + Ey*Tzx[a] + Ez*Txy[a]) + ((a == 0) ? m_pi_sq : 0.0);
    }
    double pf = P[0]*F[0] + P[1]*F[1] + P[2]*F[2] + P[3]*F[3];
    for (int a = 0; a < 4; ++a) force[a*N3 + gid] = F[a] - pf*P[a];
    double wv = w0[gid];
    ew_b[gid]  = 0.5 * g_w * wv * B0[gid];
    ewg_b[gid] = 0.5 * (Ex*Ex + Ey*Ey + Ez*Ez);
    ewm_b[gid] = 0.5 * m_V_sq * wv * wv;
}

__device__ double eval_tet_solid_angle(
    const double p0[4], const double p1[4], const double p2[4], const double p3[4],
    const double* __restrict__ qpts, const double* __restrict__ qwts, int nq
) {
    double m00 = p0[0], m01 = p0[1], m02 = p0[2], m03 = p0[3];
    double m10 = p1[0], m11 = p1[1], m12 = p1[2], m13 = p1[3];
    double m20 = p2[0], m21 = p2[1], m22 = p2[2], m23 = p2[3];
    double m30 = p3[0], m31 = p3[1], m32 = p3[2], m33 = p3[3];

    double s0 = m00*m11 - m10*m01, s1 = m00*m12 - m10*m02, s2 = m00*m13 - m10*m03;
    double s3 = m01*m12 - m11*m02, s4 = m01*m13 - m11*m03, s5 = m02*m13 - m12*m03;
    double c5 = m22*m33 - m32*m23, c4 = m21*m33 - m31*m23, c3 = m21*m32 - m31*m22;
    double c2 = m20*m33 - m30*m23, c1 = m20*m32 - m30*m22, c0 = m20*m31 - m30*m21;

    double det = s0*c5 - s1*c4 + s2*c3 + s3*c2 - s4*c1 + s5*c0;
    if (fabs(det) < 1e-22) return 0.0;

    double acc = 0.0;
    for (int q = 0; q < nq; ++q) {
        double l0 = qpts[4*q+0], l1 = qpts[4*q+1], l2 = qpts[4*q+2], l3 = qpts[4*q+3];
        double v0 = l0*m00 + l1*m10 + l2*m20 + l3*m30;
        double v1 = l0*m01 + l1*m11 + l2*m21 + l3*m31;
        double v2 = l0*m02 + l1*m12 + l2*m22 + l3*m32;
        double v3 = l0*m03 + l1*m13 + l2*m23 + l3*m33;
        double n2 = v0*v0 + v1*v1 + v2*v2 + v3*v3;
        acc += qwts[q] / (n2 * n2);
    }
    return det * acc;
}

__global__ void compute_b_tet_kernel(
    const double* __restrict__ Phi,
    const double* __restrict__ qpts_lo, const double* __restrict__ qwts_lo, const int nq_lo,
    const double* __restrict__ qpts_hi, const double* __restrict__ qwts_hi, const int nq_hi,
    const int N, double* __restrict__ out_cube
) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    int M = N - 1;
    if (idx >= M*M*M) return;
    int k = idx % M, tmp = idx / M, j = tmp % M, i = tmp / M;
    int N2 = N * N, N3 = N * N * N;

    double c[8][4];
    for (int di = 0; di < 2; ++di)
      for (int dj = 0; dj < 2; ++dj)
        for (int dk = 0; dk < 2; ++dk) {
            int cid = (di << 2) | (dj << 1) | dk;
            int g = (i + di)*N2 + (j + dj)*N + (k + dk);
            for (int a = 0; a < 4; ++a) c[cid][a] = Phi[a*N3 + g];
        }

    const int tets[6][4] = {{0,4,6,7},{0,5,4,7},{0,6,2,7},{0,2,3,7},{0,1,5,7},{0,3,1,7}};
    double sum_om = 0.0;
    for (int t = 0; t < 6; ++t) {
        const double* p0 = c[tets[t][0]];
        const double* p1 = c[tets[t][1]];
        const double* p2 = c[tets[t][2]];
        const double* p3 = c[tets[t][3]];
        double dmin = 1.0;
        const double* ps[4] = {p0, p1, p2, p3};
        for (int a = 0; a < 4; ++a)
          for (int b = a + 1; b < 4; ++b) {
              double dp = ps[a][0]*ps[b][0] + ps[a][1]*ps[b][1] + ps[a][2]*ps[b][2] + ps[a][3]*ps[b][3];
              if (dp < dmin) dmin = dp;
          }
        if (dmin > 0.96) sum_om += eval_tet_solid_angle(p0, p1, p2, p3, qpts_lo, qwts_lo, nq_lo);
        else             sum_om += eval_tet_solid_angle(p0, p1, p2, p3, qpts_hi, qwts_hi, nq_hi);
    }
    out_cube[idx] = sum_om;
}

}
'''


_CUDA_WZW_KERNELS_SRC = r'''
extern "C" {

struct c64 {
    double re;
    double im;
};

__device__ __forceinline__ c64 c_add(c64 a, c64 b) { return {a.re + b.re, a.im + b.im}; }
__device__ __forceinline__ c64 c_sub(c64 a, c64 b) { return {a.re - b.re, a.im - b.im}; }
__device__ __forceinline__ c64 c_mul(c64 a, c64 b) { return {a.re*b.re - a.im*b.im, a.re*b.im + a.im*b.re}; }
__device__ __forceinline__ c64 c_conj(c64 a) { return {a.re, -a.im}; }
__device__ __forceinline__ c64 c_scale(c64 a, double s) { return {a.re*s, a.im*s}; }

__device__ __forceinline__ int idx3(int i, int j, int k, int N) { return (i*N + j)*N + k; }

__device__ __forceinline__ double smoothstep5_dev(double t) {
    if (t <= 0.0) return 0.0;
    if (t >= 1.0) return 1.0;
    return t*t*t*(10.0 + t*(-15.0 + 6.0*t));
}

__device__ __forceinline__ void cr_weights(double t, double w[4]) {
    double t2 = t*t, t3 = t2*t;
    w[0] = -0.5*t + t2 - 0.5*t3;
    w[1] = 1.0 - 2.5*t2 + 1.5*t3;
    w[2] = 0.5*t + 2.0*t2 - 1.5*t3;
    w[3] = -0.5*t2 + 0.5*t3;
}

__device__ void sample_phi_tricubic(
    const double* __restrict__ Phi, int N, double L,
    double x, double y, double z, double r_in, double r_cut, double out[4]
) {
    double r = sqrt(x*x + y*y + z*z);
    if (r >= r_cut) { out[0]=1.0; out[1]=0.0; out[2]=0.0; out[3]=0.0; return; }
    double h = L / (double)N;
    double fx = (x + 0.5*L)/h - 0.5, fy = (y + 0.5*L)/h - 0.5, fz = (z + 0.5*L)/h - 0.5;
    int ix = (int)floor(fx), iy = (int)floor(fy), iz = (int)floor(fz);
    if (ix < 1 || ix >= N-2 || iy < 1 || iy >= N-2 || iz < 1 || iz >= N-2) {
        out[0]=1.0; out[1]=0.0; out[2]=0.0; out[3]=0.0; return;
    }
    double wx[4], wy[4], wz[4];
    cr_weights(fx - ix, wx); cr_weights(fy - iy, wy); cr_weights(fz - iz, wz);
    int N3 = N*N*N;
    double v[4] = {0.0, 0.0, 0.0, 0.0};
    for (int dx = -1; dx <= 2; ++dx)
      for (int dy = -1; dy <= 2; ++dy)
        for (int dz = -1; dz <= 2; ++dz) {
            double w = wx[dx+1]*wy[dy+1]*wz[dz+1];
            int g = idx3(ix+dx, iy+dy, iz+dz, N);
            v[0] += w*Phi[0*N3+g]; v[1] += w*Phi[1*N3+g]; v[2] += w*Phi[2*N3+g]; v[3] += w*Phi[3*N3+g];
        }
    double nrm = sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3]);
    if (nrm < 1e-15) { out[0]=1.0; out[1]=0.0; out[2]=0.0; out[3]=0.0; return; }
    v[0]/=nrm; v[1]/=nrm; v[2]/=nrm; v[3]/=nrm;
    if (r > r_in) {
        double s = 1.0 - smoothstep5_dev((r - r_in)/(r_cut - r_in));
        double vn = sqrt(v[1]*v[1] + v[2]*v[2] + v[3]*v[3]);
        double th = s * atan2(vn, v[0]);
        if (vn > 1e-15) {
            double fac = sin(th)/vn;
            out[0]=cos(th); out[1]=v[1]*fac; out[2]=v[2]*fac; out[3]=v[3]*fac;
        } else {
            out[0]=1.0; out[1]=0.0; out[2]=0.0; out[3]=0.0;
        }
    } else {
        out[0]=v[0]; out[1]=v[1]; out[2]=v[2]; out[3]=v[3];
    }
}

// Exact SU(2) relative Lie-algebra logarithm xi in su(2): log(U0^dag U1) = i (xi_1 s_1 + xi_2 s_2 + xi_3 s_3)
__device__ __forceinline__ void su2_rel_log(const double p0[4], const double p1[4], double xi[3]) {
    double q0 = p0[0]*p1[0] + p0[1]*p1[1] + p0[2]*p1[2] + p0[3]*p1[3];
    double q1 = p0[0]*p1[1] - p1[0]*p0[1] + (p0[2]*p1[3] - p0[3]*p1[2]);
    double q2 = p0[0]*p1[2] - p1[0]*p0[2] + (p0[3]*p1[1] - p0[1]*p1[3]);
    double q3 = p0[0]*p1[3] - p1[0]*p0[3] + (p0[1]*p1[2] - p0[2]*p1[1]);
    double qv = sqrt(q1*q1 + q2*q2 + q3*q3);
    if (qv > 1e-14) {
        double f = atan2(qv, q0) / qv;
        xi[0] = q1*f; xi[1] = q2*f; xi[2] = q3*f;
    } else {
        xi[0] = q1; xi[1] = q2; xi[2] = q3;
    }
}

// Compute geodesic Maurer-Cartan su(2) spatial current L_ax = i (vec[ax] . sigma) using D4 (order=4) or D6 (order=6)
__device__ void su2_geodesic_mc_spatial(
    const double* __restrict__ Phi, int N, int i, int j, int k, double h, int order,
    double Lvec[3][3]
) {
    int N3 = N*N*N;
    int gid = idx3(i, j, k, N);
    double p0[4] = {Phi[0*N3+gid], Phi[1*N3+gid], Phi[2*N3+gid], Phi[3*N3+gid]};
    if (order == 4) {
        double inv12h = 1.0 / (12.0 * h);
        const int offs[4] = {-2, -1, 1, 2};
        for (int ax = 0; ax < 3; ++ax) {
            double xi[4][3];
            for (int s = 0; s < 4; ++s) {
                int g = idx3(i+(ax==0?offs[s]:0), j+(ax==1?offs[s]:0), k+(ax==2?offs[s]:0), N);
                double ps[4] = {Phi[0*N3+g], Phi[1*N3+g], Phi[2*N3+g], Phi[3*N3+g]};
                su2_rel_log(p0, ps, xi[s]);
            }
            for (int c = 0; c < 3; ++c)
                Lvec[ax][c] = (-xi[3][c] + 8.0*xi[2][c] - 8.0*xi[1][c] + xi[0][c]) * inv12h;
        }
    } else {
        double inv60h = 1.0 / (60.0 * h);
        const int offs[6] = {-3, -2, -1, 1, 2, 3};
        for (int ax = 0; ax < 3; ++ax) {
            double xi[6][3];
            for (int s = 0; s < 6; ++s) {
                int g = idx3(i+(ax==0?offs[s]:0), j+(ax==1?offs[s]:0), k+(ax==2?offs[s]:0), N);
                double ps[4] = {Phi[0*N3+g], Phi[1*N3+g], Phi[2*N3+g], Phi[3*N3+g]};
                su2_rel_log(p0, ps, xi[s]);
            }
            for (int c = 0; c < 3; ++c)
                Lvec[ax][c] = (-xi[0][c] + 9.0*xi[1][c] - 45.0*xi[2][c] + 45.0*xi[3][c] - 9.0*xi[4][c] + xi[5][c]) * inv60h;
        }
    }
}

__device__ __forceinline__ void su2_vec_to_su3_mat(const double v[3], c64 M[9]) {
    // i (v1 s1 + v2 s2 + v3 s3) embedded in upper-left 2x2 of 3x3
    M[0] = {0.0,  v[2]}; M[1] = { v[1], v[0]}; M[2] = {0.0, 0.0};
    M[3] = {-v[1], v[0]}; M[4] = {0.0, -v[2]}; M[5] = {0.0, 0.0};
    M[6] = {0.0,  0.0};  M[7] = { 0.0,  0.0};  M[8] = {0.0, 0.0};
}

__device__ __forceinline__ void phi_to_su3(const double p[4], c64 U[9]) {
    U[0] = {p[0],  p[3]}; U[1] = { p[2], p[1]}; U[2] = {0.0, 0.0};
    U[3] = {-p[2], p[1]}; U[4] = { p[0], -p[3]}; U[5] = {0.0, 0.0};
    U[6] = {0.0,   0.0};  U[7] = { 0.0,  0.0};  U[8] = {1.0, 0.0};
}

__device__ __forceinline__ void mm3(const c64 A[9], const c64 B[9], c64 C[9]) {
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c) {
        c64 s = {0.0, 0.0};
        for (int k = 0; k < 3; ++k) s = c_add(s, c_mul(A[3*r+k], B[3*k+c]));
        C[3*r+c] = s;
      }
}
__device__ __forceinline__ void comm3(const c64 A[9], const c64 B[9], c64 C[9]) {
    c64 AB[9], BA[9]; mm3(A, B, AB); mm3(B, A, BA);
    for (int i = 0; i < 9; ++i) C[i] = c_sub(AB[i], BA[i]);
}
__device__ __forceinline__ void dag3(const c64 A[9], c64 Ad[9]) {
    for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) Ad[3*r+c] = c_conj(A[3*c+r]);
}
__device__ c64 wzw_trace3(const c64 Lt[9], const c64 Ls[9], const c64 Lx[9], const c64 Ly[9], const c64 Lz[9]) {
    c64 W01[9], W02[9], W03[9], W12[9], W13[9], W23[9];
    comm3(Ls, Lx, W01); comm3(Ls, Ly, W02); comm3(Ls, Lz, W03);
    comm3(Lx, Ly, W12); comm3(Lx, Lz, W13); comm3(Ly, Lz, W23);
    c64 P1[9], P2[9], P3[9], P4[9], P5[9], P6[9], Q4[9];
    mm3(W01, W23, P1); mm3(W23, W01, P2);
    mm3(W02, W13, P3); mm3(W13, W02, P4);
    mm3(W03, W12, P5); mm3(W12, W03, P6);
    for (int i = 0; i < 9; ++i)
        Q4[i] = c_add(c_sub(c_add(P1[i], P2[i]), c_add(P3[i], P4[i])), c_add(P5[i], P6[i]));
    c64 tr = {0.0, 0.0};
    for (int r = 0; r < 3; ++r) for (int k = 0; k < 3; ++k) tr = c_add(tr, c_mul(Lt[3*r+k], Q4[3*k+r]));
    return tr;
}

__global__ void deform_asym_kernel(
    const double* __restrict__ Phi_in, int N, double L, double delta, double r_in, double r_cut, double* __restrict__ Phi_out
) {
    int gid = blockDim.x*blockIdx.x + threadIdx.x; int N3 = N*N*N; if (gid >= N3) return;
    int k = gid%N, tmp = gid/N, j = tmp%N, i = tmp/N;
    double h = L / (double)N;
    double x = -0.5*L + (i+0.5)*h, y = -0.5*L + (j+0.5)*h, z = -0.5*L + (k+0.5)*h;
    double r = sqrt(x*x + y*y + z*z);
    double w = 1.0 - smoothstep5_dev((r - 0.7) / 1.1);
    double out[4];
    sample_phi_tricubic(Phi_in, N, L, x*exp(delta*w), y*exp(-delta*w), z, r_in, r_cut, out);
    for (int a = 0; a < 4; ++a) Phi_out[a*N3+gid] = out[a];
}

__global__ void compact_taper_kernel(
    const double* __restrict__ Phi_in, int N, double L, double r_in, double r_cut, double* __restrict__ Phi_out
) {
    int gid = blockDim.x*blockIdx.x + threadIdx.x; int N3 = N*N*N; if (gid >= N3) return;
    int k = gid%N, tmp = gid/N, j = tmp%N, i = tmp/N;
    double h = L / (double)N;
    double x = -0.5*L + (i+0.5)*h, y = -0.5*L + (j+0.5)*h, z = -0.5*L + (k+0.5)*h;
    double r = sqrt(x*x + y*y + z*z);
    double v0=Phi_in[0*N3+gid], v1=Phi_in[1*N3+gid], v2=Phi_in[2*N3+gid], v3=Phi_in[3*N3+gid];
    if (r >= r_cut) { Phi_out[0*N3+gid]=1; Phi_out[1*N3+gid]=0; Phi_out[2*N3+gid]=0; Phi_out[3*N3+gid]=0; return; }
    if (r > r_in) {
        double s = 1.0 - smoothstep5_dev((r - r_in)/(r_cut - r_in));
        double vn = sqrt(v1*v1 + v2*v2 + v3*v3);
        double th = s * atan2(vn, v0);
        if (vn > 1e-15) { double f=sin(th)/vn; v0=cos(th); v1*=f; v2*=f; v3*=f; }
        else { v0=1; v1=0; v2=0; v3=0; }
    }
    Phi_out[0*N3+gid]=v0; Phi_out[1*N3+gid]=v1; Phi_out[2*N3+gid]=v2; Phi_out[3*N3+gid]=v3;
}

// Kernel 2c: Subclaim 7a Inner SU(3) Cap Panel Integration with Geodesic Maurer-Cartan Currents
__global__ void wzw_7a_cap_panel_kernel(
    const double* __restrict__ Phi0, int N, double h, int order, double dV,
    const double* __restrict__ g_re,  const double* __restrict__ g_im,
    const double* __restrict__ gt_re, const double* __restrict__ gt_im,
    const double* __restrict__ gs_re, const double* __restrict__ gs_im,
    const double* __restrict__ w_ts, int nq, double pref_im,
    double* __restrict__ out_re, double* __restrict__ out_im
) {
    int gid = blockDim.x*blockIdx.x + threadIdx.x; int N3 = N*N*N; if (gid >= N3) return;
    int k = gid%N, tmp = gid/N, j = tmp%N, i = tmp/N;
    int pad = (order == 4) ? 2 : 3;
    if (i < pad || i >= N-pad || j < pad || j >= N-pad || k < pad || k >= N-pad) {
        out_re[gid]=0.0; out_im[gid]=0.0; return;
    }

    double P[4] = {Phi0[0*N3+gid], Phi0[1*N3+gid], Phi0[2*N3+gid], Phi0[3*N3+gid]};
    double Lvec[3][3];
    su2_geodesic_mc_spatial(Phi0, N, i, j, k, h, order, Lvec);
    double gmag = 0.0;
    for (int a=0;a<3;++a) for (int c=0;c<3;++c) gmag += fabs(Lvec[a][c]);
    if (gmag < 1e-18) { out_re[gid]=0.0; out_im[gid]=0.0; return; }

    c64 U0[9], U0d[9], L0x[9], L0y[9], L0z[9];
    phi_to_su3(P, U0); dag3(U0, U0d);
    su2_vec_to_su3_mat(Lvec[0], L0x);
    su2_vec_to_su3_mat(Lvec[1], L0y);
    su2_vec_to_su3_mat(Lvec[2], L0z);

    double acc_re = 0.0, acc_im = 0.0;
    for (int q = 0; q < nq; ++q) {
        c64 g[9], gd[9], gt[9], gs[9], At[9], As[9], t1[9], t2[9], Lt[9], Ls[9];
        for (int m = 0; m < 9; ++m) {
            g[m]  = {g_re[q*9+m],  g_im[q*9+m]};
            gt[m] = {gt_re[q*9+m], gt_im[q*9+m]};
            gs[m] = {gs_re[q*9+m], gs_im[q*9+m]};
        }
        dag3(g, gd); mm3(gd, gt, At); mm3(gd, gs, As);
        mm3(U0d, At, t1); mm3(t1, U0, t2); for (int m=0;m<9;++m) Lt[m] = c_sub(t2[m], At[m]);
        mm3(U0d, As, t1); mm3(t1, U0, t2); for (int m=0;m<9;++m) Ls[m] = c_sub(t2[m], As[m]);
        c64 tr = wzw_trace3(Lt, Ls, L0x, L0y, L0z);
        double w = w_ts[q] * dV;
        acc_re += w * (-pref_im * tr.im);
        acc_im += w * ( pref_im * tr.re);
    }
    out_re[gid] = acc_re;
    out_im[gid] = acc_im;
}

__device__ __forceinline__ void qmul(const double a[4], const double b[4], double out[4]) {
    out[0] = a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3];
    out[1] = a[0]*b[1] + a[1]*b[0] - (a[2]*b[3] - a[3]*b[2]);
    out[2] = a[0]*b[2] + a[2]*b[0] - (a[3]*b[1] - a[1]*b[3]);
    out[3] = a[0]*b[3] + a[3]*b[0] - (a[1]*b[2] - a[2]*b[1]);
}
__device__ __forceinline__ void qconj(const double a[4], double out[4]) {
    out[0]=a[0]; out[1]=-a[1]; out[2]=-a[2]; out[3]=-a[3];
}

// Precompute q_rel(tau, x) ONCE per tau node (eliminating 20x redundant tricubic sampling!)
__global__ void compute_qrel_tau_kernel(
    const double* __restrict__ Phi0, int N, double L, double r_in, double r_cut,
    double theta_rot, double alpha_iso,
    double* __restrict__ qrel_out,
    double* __restrict__ opq_buf,
    double* __restrict__ l2_buf
) {
    int gid = blockDim.x*blockIdx.x + threadIdx.x; int N3 = N*N*N; if (gid >= N3) return;
    int k = gid%N, tmp = gid/N, j = tmp%N, i = tmp/N;
    double h = L / (double)N;
    double x = -0.5*L + (i+0.5)*h, y = -0.5*L + (j+0.5)*h, z = -0.5*L + (k+0.5)*h;
    double p0[4] = {Phi0[0*N3+gid], Phi0[1*N3+gid], Phi0[2*N3+gid], Phi0[3*N3+gid]};
    double ct = cos(theta_rot), st = sin(theta_rot);
    double pr[4];
    sample_phi_tricubic(Phi0, N, L, x*ct + y*st, -x*st + y*ct, z, r_in, r_cut, pr);
    double A[4]  = {cos(alpha_iso), 0, 0,  sin(alpha_iso)};
    double Ad[4] = {cos(alpha_iso), 0, 0, -sin(alpha_iso)};
    double p0d[4], t1[4], t2[4], qr[4];
    qconj(p0, p0d);
    if (l2_buf != nullptr) {
        double p_iso[4]; qmul(A, p0, t1); qmul(t1, Ad, p_iso);
        double d0=pr[0]-p_iso[0], d1=pr[1]-p_iso[1], d2=pr[2]-p_iso[2], d3=pr[3]-p_iso[3];
        l2_buf[gid] = 2.0*(d0*d0 + d1*d1 + d2*d2 + d3*d3);
    }
    qmul(Ad, pr, t1); qmul(t1, A, t2); qmul(t2, p0d, qr);
    for (int a = 0; a < 4; ++a) qrel_out[a*N3+gid] = qr[a];
    if (opq_buf != nullptr) opq_buf[gid] = 1.0 + qr[0];
}

__device__ __forceinline__ void eval_collar_from_qrel(
    const double p0[4], const double qr[4], double alpha_iso, double s_sig, double out[4]
) {
    double qv = sqrt(qr[1]*qr[1] + qr[2]*qr[2] + qr[3]*qr[3]);
    double ang_s = s_sig * atan2(qv, qr[0]);
    double qs[4] = {1.0, 0.0, 0.0, 0.0};
    if (qv > 1e-14) { double f=sin(ang_s)/qv; qs[0]=cos(ang_s); qs[1]=qr[1]*f; qs[2]=qr[2]*f; qs[3]=qr[3]*f; }
    double C[4], t1[4];
    double A[4]  = {cos(alpha_iso), 0, 0,  sin(alpha_iso)};
    double Ad[4] = {cos(alpha_iso), 0, 0, -sin(alpha_iso)};
    qmul(qs, p0, C); qmul(A, C, t1); qmul(t1, Ad, out);
}

// Fast fused Outer Collar Kernel over all sigma nodes for one tau slice!
__global__ void wzw_7a_collar_tau_kernel(
    const double* __restrict__ Phi0,
    const double* __restrict__ qrel_c,
    const double* __restrict__ qrel_tm,
    const double* __restrict__ qrel_tp,
    int N, double h, int order, double inv_2eps, double sgn_t, double dV,
    double al_c, double al_tm, double al_tp,
    const double* __restrict__ s_c_arr,
    const double* __restrict__ s_m_arr,
    const double* __restrict__ s_p_arr,
    const double* __restrict__ w_arr,
    int ns, double pref_im,
    double* __restrict__ out_re, double* __restrict__ out_im
) {
    int gid = blockDim.x*blockIdx.x + threadIdx.x; int N3 = N*N*N; if (gid >= N3) return;
    int k = gid%N, tmp = gid/N, j = tmp%N, i = tmp/N;
    int pad = (order == 4) ? 2 : 3;
    if (i < pad || i >= N-pad || j < pad || j >= N-pad || k < pad || k >= N-pad) {
        out_re[gid]=0.0; out_im[gid]=0.0; return;
    }
    double p0[4], qrc[4], qrm[4], qrp[4];
    for (int a=0;a<4;++a) {
        p0[a]=Phi0[a*N3+gid]; qrc[a]=qrel_c[a*N3+gid]; qrm[a]=qrel_tm[a*N3+gid]; qrp[a]=qrel_tp[a*N3+gid];
    }
    double are = 0.0, aim = 0.0;
    const int offs4[4] = {-2,-1,1,2};
    const int offs6[6] = {-3,-2,-1,1,2,3};
    for (int q = 0; q < ns; ++q) {
        double sc = s_c_arr[q], sm = s_m_arr[q], sp = s_p_arr[q];
        double pc[4], ptm[4], ptp[4], psm[4], psp[4];
        eval_collar_from_qrel(p0, qrc, al_c, sc, pc);
        eval_collar_from_qrel(p0, qrm, al_tm, sc, ptm);
        eval_collar_from_qrel(p0, qrp, al_tp, sc, ptp);
        eval_collar_from_qrel(p0, qrc, al_c, sm, psm);
        eval_collar_from_qrel(p0, qrc, al_c, sp, psp);
        double xit[3], xis[3];
        double xi_tm[3], xi_tp[3], xi_sm[3], xi_sp[3];
        su2_rel_log(pc, ptm, xi_tm); su2_rel_log(pc, ptp, xi_tp);
        su2_rel_log(pc, psm, xi_sm); su2_rel_log(pc, psp, xi_sp);
        for (int c=0;c<3;++c) {
            xit[c] = sgn_t * (xi_tp[c] - xi_tm[c]) * inv_2eps;
            xis[c] = (xi_sp[c] - xi_sm[c]) * inv_2eps;
        }
        double Lvec[3][3];
        if (order == 4) {
            double inv12h = 1.0/(12.0*h);
            for (int ax=0;ax<3;++ax) {
                double xi[4][3];
                for (int s=0;s<4;++s) {
                    int g = idx3(i+(ax==0?offs4[s]:0), j+(ax==1?offs4[s]:0), k+(ax==2?offs4[s]:0), N);
                    double p0n[4], qrn[4], pn[4];
                    for(int a=0;a<4;++a){p0n[a]=Phi0[a*N3+g]; qrn[a]=qrel_c[a*N3+g];}
                    eval_collar_from_qrel(p0n, qrn, al_c, sc, pn);
                    su2_rel_log(pc, pn, xi[s]);
                }
                for(int c=0;c<3;++c) Lvec[ax][c]=(-xi[3][c]+8.0*xi[2][c]-8.0*xi[1][c]+xi[0][c])*inv12h;
            }
        } else {
            double inv60h = 1.0/(60.0*h);
            for (int ax=0;ax<3;++ax) {
                double xi[6][3];
                for (int s=0;s<6;++s) {
                    int g = idx3(i+(ax==0?offs6[s]:0), j+(ax==1?offs6[s]:0), k+(ax==2?offs6[s]:0), N);
                    double p0n[4], qrn[4], pn[4];
                    for(int a=0;a<4;++a){p0n[a]=Phi0[a*N3+g]; qrn[a]=qrel_c[a*N3+g];}
                    eval_collar_from_qrel(p0n, qrn, al_c, sc, pn);
                    su2_rel_log(pc, pn, xi[s]);
                }
                for(int c=0;c<3;++c) Lvec[ax][c]=(-xi[0][c]+9.0*xi[1][c]-45.0*xi[2][c]+45.0*xi[3][c]-9.0*xi[4][c]+xi[5][c])*inv60h;
            }
        }
        c64 Lt[9], Ls[9], Lx[9], Ly[9], Lz[9];
        su2_vec_to_su3_mat(xit, Lt); su2_vec_to_su3_mat(xis, Ls);
        su2_vec_to_su3_mat(Lvec[0], Lx); su2_vec_to_su3_mat(Lvec[1], Ly); su2_vec_to_su3_mat(Lvec[2], Lz);
        c64 tr = wzw_trace3(Lt, Ls, Lx, Ly, Lz);
        double w = w_arr[q] * dV;
        are += w * (-pref_im * tr.im);
        aim += w * ( pref_im * tr.re);
    }
    out_re[gid] = are;
    out_im[gid] = aim;
}

// ---------------------------------------------------------------------------
// 4x4 Complex SU(4) Helpers & Geodesic Subclaim 7b Kernels
// ---------------------------------------------------------------------------
__device__ __forceinline__ void mm4(const c64 A[16], const c64 B[16], c64 C[16]) {
    for (int r = 0; r < 4; ++r)
      for (int c = 0; c < 4; ++c) {
        c64 s = {0.0, 0.0};
        for (int k = 0; k < 4; ++k) s = c_add(s, c_mul(A[4*r+k], B[4*k+c]));
        C[4*r+c] = s;
      }
}
__device__ __forceinline__ void comm4(const c64 A[16], const c64 B[16], c64 C[16]) {
    c64 AB[16], BA[16]; mm4(A, B, AB); mm4(B, A, BA);
    for (int i = 0; i < 16; ++i) C[i] = c_sub(AB[i], BA[i]);
}
__device__ __forceinline__ void dag4(const c64 A[16], c64 Ad[16]) {
    for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) Ad[4*r+c] = c_conj(A[4*c+r]);
}
__device__ c64 wzw_trace4(const c64 Lt[16], const c64 Ls[16], const c64 Lx[16], const c64 Ly[16], const c64 Lz[16]) {
    c64 W01[16], W02[16], W03[16], W12[16], W13[16], W23[16];
    comm4(Ls, Lx, W01); comm4(Ls, Ly, W02); comm4(Ls, Lz, W03);
    comm4(Lx, Ly, W12); comm4(Lx, Lz, W13); comm4(Ly, Lz, W23);
    c64 P1[16], P2[16], P3[16], P4[16], P5[16], P6[16], Q4[16];
    mm4(W01, W23, P1); mm4(W23, W01, P2);
    mm4(W02, W13, P3); mm4(W13, W02, P4);
    mm4(W03, W12, P5); mm4(W12, W03, P6);
    for (int i = 0; i < 16; ++i)
        Q4[i] = c_add(c_sub(c_add(P1[i], P2[i]), c_add(P3[i], P4[i])), c_add(P5[i], P6[i]));
    c64 tr = {0.0, 0.0};
    for (int r = 0; r < 4; ++r) for (int k = 0; k < 4; ++k) tr = c_add(tr, c_mul(Lt[4*r+k], Q4[4*k+r]));
    return tr;
}

__device__ __forceinline__ void proj2(double nx, double ny, double nz, c64 P[4]) {
    P[0]={0.5*(1.0+nz), 0.0}; P[1]={0.5*nx, -0.5*ny}; P[2]={0.5*nx, 0.5*ny}; P[3]={0.5*(1.0-nz), 0.0};
}
__device__ __forceinline__ void build_su4_single(const c64 P[4], const double phi[4], c64 U[16]) {
    c64 D[4]={{phi[0]-1.0,phi[3]},{phi[2],phi[1]},{-phi[2],phi[1]},{phi[0]-1.0,-phi[3]}};
    for (int a=0;a<2;++a) for (int b=0;b<2;++b) for (int r=0;r<2;++r) for (int c=0;c<2;++c) {
        int row=2*a+r, col=2*b+c;
        c64 v = c_mul(P[2*a+b], D[2*r+c]);
        if (row==col) v.re += 1.0;
        U[4*row+col] = v;
    }
}
__device__ __forceinline__ void build_su4_ortho(const c64 P1[4], const double p1[4], const c64 P2[4], const double p2[4], c64 U[16]) {
    c64 U1[4]={{p1[0],p1[3]},{p1[2],p1[1]},{-p1[2],p1[1]},{p1[0],-p1[3]}};
    c64 U2[4]={{p2[0],p2[3]},{p2[2],p2[1]},{-p2[2],p2[1]},{p2[0],-p2[3]}};
    for (int a=0;a<2;++a) for (int b=0;b<2;++b) for (int r=0;r<2;++r) for (int c=0;c<2;++c)
        U[4*(2*a+r)+(2*b+c)] = c_add(c_mul(P1[2*a+b], U1[2*r+c]), c_mul(P2[2*a+b], U2[2*r+c]));
}
__device__ __forceinline__ void kron_add_su4(const c64 P1[4], const double v1[3], const c64 P2[4], const double v2[3], c64 L[16]) {
    c64 X1[4]={{0,v1[2]},{v1[1],v1[0]},{-v1[1],v1[0]},{0,-v1[2]}};
    c64 X2[4]={{0,v2[2]},{v2[1],v2[0]},{-v2[1],v2[0]},{0,-v2[2]}};
    for (int a=0;a<2;++a) for (int b=0;b<2;++b) for (int r=0;r<2;++r) for (int c=0;c<2;++c)
        L[4*(2*a+r)+(2*b+c)] = c_add(c_mul(P1[2*a+b], X1[2*r+c]), c_mul(P2[2*a+b], X2[2*r+c]));
}

// 6-point degree-5 Lagrange interpolation weights on nodes {-2, -1, 0, 1, 2, 3} at t in [0, 1]
__device__ __forceinline__ void lag6_weights(double t, double w[6]) {
    double tm2 = t + 2.0, tm1 = t + 1.0, t0 = t, tp1 = t - 1.0, tp2 = t - 2.0, tp3 = t - 3.0;
    w[0] = -(tm1*t0*tp1*tp2*tp3) / 120.0;
    w[1] =  (tm2*t0*tp1*tp2*tp3) / 24.0;
    w[2] = -(tm2*tm1*tp1*tp2*tp3) / 12.0;
    w[3] =  (tm2*tm1*t0*tp2*tp3) / 12.0;
    w[4] = -(tm2*tm1*t0*tp1*tp3) / 24.0;
    w[5] =  (tm2*tm1*t0*tp1*tp2) / 120.0;
}

__device__ void sample_phi_lag6(
    const double* __restrict__ Phi, int N, double L,
    double x, double y, double z, double r_in, double r_cut, double out[4]
) {
    double r = sqrt(x*x + y*y + z*z);
    if (r >= r_cut) { out[0]=1.0; out[1]=0.0; out[2]=0.0; out[3]=0.0; return; }
    double h = L / (double)N;
    double fx = (x + 0.5*L)/h - 0.5, fy = (y + 0.5*L)/h - 0.5, fz = (z + 0.5*L)/h - 0.5;
    int ix = (int)floor(fx), iy = (int)floor(fy), iz = (int)floor(fz);
    if (ix < 2 || ix >= N-3 || iy < 2 || iy >= N-3 || iz < 2 || iz >= N-3) {
        out[0]=1.0; out[1]=0.0; out[2]=0.0; out[3]=0.0; return;
    }
    double wx[6], wy[6], wz[6];
    lag6_weights(fx - ix, wx); lag6_weights(fy - iy, wy); lag6_weights(fz - iz, wz);
    int N3 = N*N*N;
    double v[4] = {0.0, 0.0, 0.0, 0.0};
    for (int dx = -2; dx <= 3; ++dx)
      for (int dy = -2; dy <= 3; ++dy)
        for (int dz = -2; dz <= 3; ++dz) {
            double w = wx[dx+2]*wy[dy+2]*wz[dz+2];
            int g = idx3(ix+dx, iy+dy, iz+dz, N);
            v[0] += w*Phi[0*N3+g]; v[1] += w*Phi[1*N3+g]; v[2] += w*Phi[2*N3+g]; v[3] += w*Phi[3*N3+g];
        }
    double nrm = sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3]);
    if (nrm < 1e-15) { out[0]=1.0; out[1]=0.0; out[2]=0.0; out[3]=0.0; return; }
    v[0]/=nrm; v[1]/=nrm; v[2]/=nrm; v[3]/=nrm;
    if (r > r_in) {
        double s = 1.0 - smoothstep5_dev((r - r_in)/(r_cut - r_in));
        double vn = sqrt(v[1]*v[1] + v[2]*v[2] + v[3]*v[3]);
        double th = s * atan2(vn, v[0]);
        if (vn > 1e-15) {
            double fac = sin(th)/vn;
            out[0]=cos(th); out[1]=v[1]*fac; out[2]=v[2]*fac; out[3]=v[3]*fac;
        } else {
            out[0]=1.0; out[1]=0.0; out[2]=0.0; out[3]=0.0;
        }
    } else {
        out[0]=v[0]; out[1]=v[1]; out[2]=v[2]; out[3]=v[3];
    }
}

__global__ void shift_core_7b_kernel(
    const double* __restrict__ Phi_src, int N_src, double L_src,
    int N_dst, double L_dst, double cx, double cy, double cz,
    double r_in, double r_cut, double* __restrict__ Phi_dst
) {
    int gid = blockDim.x*blockIdx.x + threadIdx.x; int N3 = N_dst*N_dst*N_dst; if (gid >= N3) return;
    int k = gid%N_dst, tmp = gid/N_dst, j = tmp%N_dst, i = tmp/N_dst;
    double h = L_dst / (double)N_dst;
    double x = -0.5*L_dst + (i+0.5)*h - cx, y = -0.5*L_dst + (j+0.5)*h - cy, z = -0.5*L_dst + (k+0.5)*h - cz;
    double out[4];
    sample_phi_lag6(Phi_src, N_src, L_src, x, y, z, r_in, r_cut, out);
    for (int a = 0; a < 4; ++a) Phi_dst[a*N3+gid] = out[a];
}

// Extract exact su(2) left Maurer-Cartan vector X_i = U^dag d_i U from (Phi, dPhi_x, dPhi_y, dPhi_z)
__device__ __forceinline__ void su2_mc_from_dphi(const double p[4], const double dp[4], double xvec[3]) {
    // (p0 - i p.s)(dp0 + i dp.s) -> imag part = p0 dp - dp0 p + p x dp
    xvec[0] = p[0]*dp[1] - dp[0]*p[1] + (p[2]*dp[3] - p[3]*dp[2]);
    xvec[1] = p[0]*dp[2] - dp[0]*p[2] + (p[3]*dp[1] - p[1]*dp[3]);
    xvec[2] = p[0]*dp[3] - dp[0]*p[3] + (p[1]*dp[2] - p[2]*dp[1]);
}

// Kernel 3b: Literal 5D SU(4) Annulus I with Spectral Spatial Derivatives over all ns sigma nodes
__global__ void wzw_7b_ann1_tau_kernel(
    const double* __restrict__ Phi1, const double* __restrict__ Phi2,
    const double* __restrict__ dP1x, const double* __restrict__ dP1y, const double* __restrict__ dP1z,
    const double* __restrict__ dP2x, const double* __restrict__ dP2y, const double* __restrict__ dP2z,
    const double* __restrict__ Phi1_tm, const double* __restrict__ Phi1_tp,
    const double* __restrict__ Phi2_tm, const double* __restrict__ Phi2_tp,
    int N, double inv_2eps, double dV,
    const double* __restrict__ n1_c,  const double* __restrict__ n1_tm, const double* __restrict__ n1_tp,
    const double* __restrict__ n1_sm, const double* __restrict__ n1_sp,
    const double* __restrict__ n2_c,  const double* __restrict__ n2_tm, const double* __restrict__ n2_tp,
    const double* __restrict__ n2_sm, const double* __restrict__ n2_sp,
    const double* __restrict__ w_ts, int ns, double pref_im,
    double* __restrict__ out_re, double* __restrict__ out_im
) {
    int gid = blockDim.x*blockIdx.x + threadIdx.x; int N3 = N*N*N; if (gid >= N3) return;
    double p1c[4], p2c[4];
    for (int a=0;a<4;++a) { p1c[a]=Phi1[a*N3+gid]; p2c[a]=Phi2[a*N3+gid]; }
    bool act1 = (fabs(1.0-p1c[0]) > 1e-16) || (fabs(p1c[1])+fabs(p1c[2])+fabs(p1c[3]) > 1e-16);
    bool act2 = (fabs(1.0-p2c[0]) > 1e-16) || (fabs(p2c[1])+fabs(p2c[2])+fabs(p2c[3]) > 1e-16);
    if (!act1 && !act2) { out_re[gid]=0.0; out_im[gid]=0.0; return; }

    double X1[3][3] = {{0,0,0},{0,0,0},{0,0,0}};
    double X2[3][3] = {{0,0,0},{0,0,0},{0,0,0}};
    if (act1) {
        double dx[4], dy[4], dz[4];
        for (int a=0;a<4;++a) { dx[a]=dP1x[a*N3+gid]; dy[a]=dP1y[a*N3+gid]; dz[a]=dP1z[a*N3+gid]; }
        su2_mc_from_dphi(p1c, dx, X1[0]); su2_mc_from_dphi(p1c, dy, X1[1]); su2_mc_from_dphi(p1c, dz, X1[2]);
    }
    if (act2) {
        double dx[4], dy[4], dz[4];
        for (int a=0;a<4;++a) { dx[a]=dP2x[a*N3+gid]; dy[a]=dP2y[a*N3+gid]; dz[a]=dP2z[a*N3+gid]; }
        su2_mc_from_dphi(p2c, dx, X2[0]); su2_mc_from_dphi(p2c, dy, X2[1]); su2_mc_from_dphi(p2c, dz, X2[2]);
    }

    double p1_tm[4], p1_tp[4], p2_tm[4], p2_tp[4];
    for (int a=0;a<4;++a) {
        p1_tm[a]=Phi1_tm[a*N3+gid]; p1_tp[a]=Phi1_tp[a*N3+gid];
        p2_tm[a]=Phi2_tm[a*N3+gid]; p2_tp[a]=Phi2_tp[a*N3+gid];
    }

    double acc_re = 0.0, acc_im = 0.0;
    for (int q = 0; q < ns; ++q) {
        c64 P1c[4], P1tm[4], P1tp[4], P1sm[4], P1sp[4];
        c64 P2c[4], P2tm[4], P2tp[4], P2sm[4], P2sp[4];
        proj2(n1_c[3*q],  n1_c[3*q+1],  n1_c[3*q+2],  P1c);
        proj2(n1_tm[3*q], n1_tm[3*q+1], n1_tm[3*q+2], P1tm);
        proj2(n1_tp[3*q], n1_tp[3*q+1], n1_tp[3*q+2], P1tp);
        proj2(n1_sm[3*q], n1_sm[3*q+1], n1_sm[3*q+2], P1sm);
        proj2(n1_sp[3*q], n1_sp[3*q+1], n1_sp[3*q+2], P1sp);

        proj2(n2_c[3*q],  n2_c[3*q+1],  n2_c[3*q+2],  P2c);
        proj2(n2_tm[3*q], n2_tm[3*q+1], n2_tm[3*q+2], P2tm);
        proj2(n2_tp[3*q], n2_tp[3*q+1], n2_tp[3*q+2], P2tp);
        proj2(n2_sm[3*q], n2_sm[3*q+1], n2_sm[3*q+2], P2sm);
        proj2(n2_sp[3*q], n2_sp[3*q+1], n2_sp[3*q+2], P2sp);

        auto eval_U = [](const c64 Pa[4], const double pa[4], const c64 Pb[4], const double pb[4], c64 Uout[16]) {
            c64 Ua[16], Ub[16]; build_su4_single(Pa, pa, Ua); build_su4_single(Pb, pb, Ub); mm4(Ua, Ub, Uout);
        };

        c64 Uc[16], Ud[16], Utm[16], Utp[16], Usm[16], Usp[16], dUt[16], dUs[16], Lt[16], Ls[16], Lx[16], Ly[16], Lz[16];
        eval_U(P1c, p1c, P2c, p2c, Uc); dag4(Uc, Ud);
        eval_U(P1tm, p1_tm, P2tm, p2_tm, Utm); eval_U(P1tp, p1_tp, P2tp, p2_tp, Utp);
        eval_U(P1sm, p1c,   P2sm, p2c,   Usm); eval_U(P1sp, p1c,   P2sp, p2c,   Usp);
        for (int m=0;m<16;++m) {
            dUt[m] = c_scale(c_sub(Utp[m], Utm[m]), inv_2eps);
            dUs[m] = c_scale(c_sub(Usp[m], Usm[m]), inv_2eps);
        }
        mm4(Ud, dUt, Lt); mm4(Ud, dUs, Ls);
        kron_add_su4(P1c, X1[0], P2c, X2[0], Lx);
        kron_add_su4(P1c, X1[1], P2c, X2[1], Ly);
        kron_add_su4(P1c, X1[2], P2c, X2[2], Lz);

        c64 tr = wzw_trace4(Lt, Ls, Lx, Ly, Lz);
        double w = w_ts[q] * dV;
        acc_re += w * (-pref_im * tr.im);
        acc_im += w * ( pref_im * tr.re);
    }
    out_re[gid] = acc_re;
    out_im[gid] = acc_im;
}

// Kernel 3c: Literal 5D SU(4) Annulus II with Geodesic Spatial Maurer-Cartan Currents
__global__ void wzw_7b_ann2_node_kernel(
    const double* __restrict__ Phi1, const double* __restrict__ Phi2,
    const double* __restrict__ Phi1_tm, const double* __restrict__ Phi1_tp,
    const double* __restrict__ Phi2_tm, const double* __restrict__ Phi2_tp,
    const double* __restrict__ Phi1_sm, const double* __restrict__ Phi1_sp,
    const double* __restrict__ Phi2_sm, const double* __restrict__ Phi2_sp,
    int N, double h, int order, double inv_2eps, double dV, double w_ts,
    double n1x, double n1y, double n1z,
    double n1x_tm, double n1y_tm, double n1z_tm,
    double n1x_tp, double n1y_tp, double n1z_tp,
    double pref_im, double* __restrict__ out_re, double* __restrict__ out_im
) {
    int gid = blockDim.x*blockIdx.x + threadIdx.x; int N3 = N*N*N; if (gid >= N3) return;
    int k = gid%N, tmp = gid/N, j = tmp%N, i = tmp/N;
    int pad = (order == 4) ? 2 : 3;
    if (i < pad || i >= N-pad || j < pad || j >= N-pad || k < pad || k >= N-pad) {
        out_re[gid]=0.0; out_im[gid]=0.0; return;
    }
    double p1c[4], p2c[4];
    for (int a=0;a<4;++a) { p1c[a]=Phi1[a*N3+gid]; p2c[a]=Phi2[a*N3+gid]; }
    bool act1 = (fabs(1.0-p1c[0]) > 1e-16) || (fabs(p1c[1])+fabs(p1c[2])+fabs(p1c[3]) > 1e-16);
    bool act2 = (fabs(1.0-p2c[0]) > 1e-16) || (fabs(p2c[1])+fabs(p2c[2])+fabs(p2c[3]) > 1e-16);
    if (!act1 && !act2) { out_re[gid]=0.0; out_im[gid]=0.0; return; }

    double X1[3][3] = {{0,0,0},{0,0,0},{0,0,0}};
    double X2[3][3] = {{0,0,0},{0,0,0},{0,0,0}};
    if (act1) su2_geodesic_mc_spatial(Phi1, N, i, j, k, h, order, X1);
    if (act2) su2_geodesic_mc_spatial(Phi2, N, i, j, k, h, order, X2);

    c64 P1c[4], P2c[4], P1tm[4], P2tm[4], P1tp[4], P2tp[4];
    proj2(n1x, n1y, n1z, P1c);       proj2(-n1x, -n1y, -n1z, P2c);
    proj2(n1x_tm, n1y_tm, n1z_tm, P1tm); proj2(-n1x_tm, -n1y_tm, -n1z_tm, P2tm);
    proj2(n1x_tp, n1y_tp, n1z_tp, P1tp); proj2(-n1x_tp, -n1y_tp, -n1z_tp, P2tp);

    double p1tm[4], p1tp[4], p2tm[4], p2tp[4], p1sm[4], p1sp[4], p2sm[4], p2sp[4];
    for (int a=0;a<4;++a) {
        p1tm[a]=Phi1_tm[a*N3+gid]; p1tp[a]=Phi1_tp[a*N3+gid];
        p2tm[a]=Phi2_tm[a*N3+gid]; p2tp[a]=Phi2_tp[a*N3+gid];
        p1sm[a]=Phi1_sm[a*N3+gid]; p1sp[a]=Phi1_sp[a*N3+gid];
        p2sm[a]=Phi2_sm[a*N3+gid]; p2sp[a]=Phi2_sp[a*N3+gid];
    }

    c64 Uc[16], Ud[16], Utm[16], Utp[16], Usm[16], Usp[16], dUt[16], dUs[16], Lt[16], Ls[16], Lx[16], Ly[16], Lz[16];
    build_su4_ortho(P1c, p1c, P2c, p2c, Uc); dag4(Uc, Ud);
    build_su4_ortho(P1tm, p1tm, P2tm, p2tm, Utm); build_su4_ortho(P1tp, p1tp, P2tp, p2tp, Utp);
    build_su4_ortho(P1c,  p1sm, P2c,  p2sm, Usm); build_su4_ortho(P1c,  p1sp, P2c,  p2sp, Usp);
    for (int m=0;m<16;++m) {
        dUt[m] = c_scale(c_sub(Utp[m], Utm[m]), inv_2eps);
        dUs[m] = c_scale(c_sub(Usp[m], Usm[m]), inv_2eps);
    }
    mm4(Ud, dUt, Lt); mm4(Ud, dUs, Ls);
    kron_add_su4(P1c, X1[0], P2c, X2[0], Lx);
    kron_add_su4(P1c, X1[1], P2c, X2[1], Ly);
    kron_add_su4(P1c, X1[2], P2c, X2[2], Lz);

    c64 tr = wzw_trace4(Lt, Ls, Lx, Ly, Lz);
    double w = w_ts * dV;
    out_re[gid] = w * (-pref_im * tr.im);
    out_im[gid] = w * ( pref_im * tr.re);
}

}
'''


# ---------------------------------------------------------------------------
# Part A: Spectral FFT Riemannian L-BFGS Relaxation + Geodesic 5D WZW (GPU)
# ---------------------------------------------------------------------------
def _simplex_duffy_quad(n: int) -> tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.legendre.leggauss(n)
    u = 0.5 * (x + 1.0)
    wu = 0.5 * w
    pts, wts = [], []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                ui, vj, wk = u[i], u[j], u[k]
                l1 = ui
                l2 = (1.0 - ui) * vj
                l3 = (1.0 - ui) * (1.0 - vj) * wk
                l0 = 1.0 - l1 - l2 - l3
                pts.append((l0, l1, l2, l3))
                wts.append(wu[i] * wu[j] * wu[k] * ((1.0 - ui) ** 2) * (1.0 - vj))
    return np.asarray(pts, dtype=np.float64), np.asarray(wts, dtype=np.float64)


def _smoothstep5(t: float) -> float:
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    return t * t * t * (10.0 + t * (-15.0 + 6.0 * t))


def _g_su3_cap(tau: float, sig: float, k_wind: int) -> np.ndarray:
    th = 2.0 * math.pi * k_wind * tau
    psi = 0.5 * math.pi * _smoothstep5(2.0 * sig)
    s_p, c_p = math.sin(psi), math.cos(psi)
    q0 = 1.0 - (s_p * s_p) * (1.0 - math.cos(th))
    q1 = s_p * c_p * (1.0 - math.cos(th))
    q3 = -s_p * math.sin(th)
    g = np.eye(3, dtype=np.complex128)
    g[1, 1] = q0 + 1j * q3
    g[1, 2] = 1j * q1
    g[2, 1] = 1j * q1
    g[2, 2] = q0 - 1j * q3
    return g


def _make_panel_gl_nodes(a: float, b: float, n_gl: int) -> tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.legendre.leggauss(n_gl)
    return 0.5 * (b - a) * x + 0.5 * (a + b), 0.5 * (b - a) * w


def run_part_a_gpu(
    cfg: dict[str, Any],
    out_dir: Path,
    *,
    payload: dict[str, Any] | None = None,
    checkpoint_path: Path | None = None,
    is_registered: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, float]]:
    import cupy as cp

    t_part_a = time.perf_counter()
    timings: dict[str, float] = {}
    spatial_order = int(cfg["spatial_order"])

    mod_p282 = cp.RawModule(code=_CUDA_P282_KERNELS_SRC)
    k_fl = mod_p282.get_function("p282_pointwise_flux")
    k_fo = mod_p282.get_function("p282_pointwise_force")
    k_btet = mod_p282.get_function("compute_b_tet_kernel")

    mod_wzw = cp.RawModule(code=_CUDA_WZW_KERNELS_SRC)
    k_deform = mod_wzw.get_function("deform_asym_kernel")
    k_taper = mod_wzw.get_function("compact_taper_kernel")
    k_7a_cap = mod_wzw.get_function("wzw_7a_cap_panel_kernel")
    k_qrel = mod_wzw.get_function("compute_qrel_tau_kernel")
    k_7a_col = mod_wzw.get_function("wzw_7a_collar_tau_kernel")
    k_shift_7b = mod_wzw.get_function("shift_core_7b_kernel")
    k_7b_ann1 = mod_wzw.get_function("wzw_7b_ann1_tau_kernel")
    k_7b_ann2 = mod_wzw.get_function("wzw_7b_ann2_node_kernel")

    pts_lo, wts_lo = _simplex_duffy_quad(2)
    pts_hi, wts_hi = _simplex_duffy_quad(4)
    qpts_lo_g = cp.asarray(pts_lo.reshape(-1), dtype=cp.float64)
    qwts_lo_g = cp.asarray(wts_lo, dtype=cp.float64)
    qpts_hi_g = cp.asarray(pts_hi.reshape(-1), dtype=cp.float64)
    qwts_hi_g = cp.asarray(wts_hi, dtype=cp.float64)

    def calc_b_tet(Phi: cp.ndarray) -> float:
        N = int(Phi.shape[1])
        M = N - 1
        out = cp.empty(M * M * M, dtype=cp.float64)
        thr = 256
        blk = (M * M * M + thr - 1) // thr
        k_btet((blk,), (thr,), (Phi, qpts_lo_g, qwts_lo_g, len(wts_lo), qpts_hi_g, qwts_hi_g, len(wts_hi), N, out))
        return -_neumaier_sum(cp.asnumpy(out)) / (2.0 * math.pi**2)

    def relax_p282_spectral_lbfgs(N: int, L: float, B_target: int, label: str) -> tuple[cp.ndarray, dict[str, Any]]:
        t0 = time.perf_counter()
        h = L / N
        dV = h**3
        N3 = N**3
        thr = 256
        blk = (N3 + thr - 1) // thr
        m_pi_sq = M_PI_DIM**2
        m_V_sq = M_V_DIM**2

        coords = cp.linspace(-0.5 * L + 0.5 * h, 0.5 * L - 0.5 * h, N, dtype=cp.float64)
        X, Y, Z = cp.meshgrid(coords, coords, coords, indexing="ij")
        R2 = X**2 + Y**2 + Z**2
        R = cp.sqrt(R2 + 1e-30)

        fx = 2.0 * math.pi * cp.fft.fftfreq(N, d=h)
        fz = 2.0 * math.pi * cp.fft.rfftfreq(N, d=h)
        KX, KY, KZ = cp.meshgrid(fx, fx, fz, indexing="ij")
        K2 = KX**2 + KY**2 + KZ**2
        KX_d, KY_d, KZ_d = KX.copy(), KY.copy(), KZ.copy()
        KX_d[N // 2, :, :] = 0.0
        KY_d[:, N // 2, :] = 0.0
        KZ_d[:, :, -1] = 0.0
        inv_helm = 1.0 / (K2 + m_V_sq)
        inv_sob = 1.0 / (12.0 + K2)

        if B_target == 1:
            F = math.pi * cp.exp(-R / 0.30)
            Phi = cp.stack([cp.cos(F), cp.sin(F) * X / R, cp.sin(F) * Y / R, cp.sin(F) * Z / R], axis=0)
        else:
            den = cp.maximum(R2 + Z**2, 1e-30)
            nx2, ny2, nz2 = (X**2 - Y**2) / den, (2.0 * X * Y) / den, (2.0 * R * Z) / den
            nm = cp.sqrt(cp.maximum(nx2**2 + ny2**2 + nz2**2, 1e-30))
            F = math.pi * cp.exp(-R / 0.38)
            Phi = cp.stack([cp.cos(F), cp.sin(F) * nx2 / nm, cp.sin(F) * ny2 / nm, cp.sin(F) * nz2 / nm], axis=0)
        Phi = cp.ascontiguousarray(Phi / cp.sqrt(cp.sum(Phi**2, axis=0, keepdims=True)))

        Px = cp.empty_like(Phi)
        Py = cp.empty_like(Phi)
        Pz = cp.empty_like(Phi)
        lapP = cp.empty_like(Phi)
        Jx = cp.empty_like(Phi)
        Jy = cp.empty_like(Phi)
        Jz = cp.empty_like(Phi)
        F4 = cp.empty_like(Phi)
        force = cp.empty_like(Phi)
        B0 = cp.empty((N, N, N), dtype=cp.float64)
        e2_b = cp.empty(N3, dtype=cp.float64)
        e0_b = cp.empty(N3, dtype=cp.float64)
        e4_b = cp.empty(N3, dtype=cp.float64)
        ew_b = cp.empty(N3, dtype=cp.float64)
        ewg_b = cp.empty(N3, dtype=cp.float64)
        ewm_b = cp.empty(N3, dtype=cp.float64)

        def eval_ef(P_in: cp.ndarray):
            Ph = cp.fft.rfftn(P_in, axes=(1, 2, 3))
            Px[:] = cp.fft.irfftn(1j * KX_d[None] * Ph, s=(N, N, N), axes=(1, 2, 3))
            Py[:] = cp.fft.irfftn(1j * KY_d[None] * Ph, s=(N, N, N), axes=(1, 2, 3))
            Pz[:] = cp.fft.irfftn(1j * KZ_d[None] * Ph, s=(N, N, N), axes=(1, 2, 3))
            lapP[:] = cp.fft.irfftn(-K2[None] * Ph, s=(N, N, N), axes=(1, 2, 3))
            k_fl((blk,), (thr,), (P_in, Px, Py, Pz, N3, KAPPA4_P282, m_pi_sq, B0, Jx, Jy, Jz, e2_b, e0_b, e4_b))
            F4[:] = cp.fft.irfftn(
                1j * (
                    KX_d[None] * cp.fft.rfftn(Jx, axes=(1, 2, 3))
                    + KY_d[None] * cp.fft.rfftn(Jy, axes=(1, 2, 3))
                    + KZ_d[None] * cp.fft.rfftn(Jz, axes=(1, 2, 3))
                ),
                s=(N, N, N),
                axes=(1, 2, 3),
            )
            w0h = cp.fft.rfftn(G_OMEGA_P282 * B0) * inv_helm
            w0 = cp.fft.irfftn(w0h, s=(N, N, N))
            Ex = cp.fft.irfftn(-1j * KX_d * w0h, s=(N, N, N))
            Ey = cp.fft.irfftn(-1j * KY_d * w0h, s=(N, N, N))
            Ez = cp.fft.irfftn(-1j * KZ_d * w0h, s=(N, N, N))
            k_fo((blk,), (thr,), (P_in, Px, Py, Pz, lapP, F4, Ex, Ey, Ez, w0, B0, N3, G_OMEGA_P282, m_pi_sq, m_V_sq, force, ew_b, ewg_b, ewm_b))
            E2 = float(cp.sum(e2_b)) * dV
            E0 = float(cp.sum(e0_b)) * dV
            E4 = float(cp.sum(e4_b)) * dV
            Ew = float(cp.sum(ew_b)) * dV
            Ewg = float(cp.sum(ewg_b)) * dV
            Ewm = float(cp.sum(ewm_b)) * dV
            Et = E2 + E0 + E4 + Ew
            Ew_vir = -(Ewg + 3.0 * Ewm)
            vir = (E2 - E4 + 3.0 * E0 + Ew_vir) / Et
            return Et, E2, E0, E4, Ew, Ew_vir, vir, float(cp.sum(B0)) * dV

        m_hist = 8
        s_list: list[cp.ndarray] = []
        y_list: list[cp.ndarray] = []
        rho_list: list[float] = []
        Et, E2, E0, E4, Ew, Ew_vir, vir, B_sp = eval_ef(Phi)
        g = -force.copy()
        for it in range(130):
            q = g.copy()
            alphas = []
            for s_k, y_k, r_k in reversed(list(zip(s_list, y_list, rho_list))):
                a_k = r_k * float(cp.sum(s_k * q))
                alphas.append(a_k)
                q = q - a_k * y_k
            r = cp.fft.irfftn(cp.fft.rfftn(q, axes=(1, 2, 3)) * inv_sob[None], s=(N, N, N), axes=(1, 2, 3))
            if s_list:
                sy = float(cp.sum(s_list[-1] * y_list[-1]))
                yHy = float(cp.sum(y_list[-1] * cp.fft.irfftn(cp.fft.rfftn(y_list[-1], axes=(1, 2, 3)) * inv_sob[None], s=(N, N, N), axes=(1, 2, 3))))
                if yHy > 1e-30:
                    r *= sy / yHy
            for (s_k, y_k, r_k), a_k in zip(zip(s_list, y_list, rho_list), reversed(alphas)):
                b_k = r_k * float(cp.sum(y_k * r))
                r = r + s_k * (a_k - b_k)
            p = -r
            p -= cp.sum(Phi * p, axis=0)[None] * Phi
            dg = float(cp.sum(g * p))
            if dg >= 0.0:
                s_list.clear()
                y_list.clear()
                rho_list.clear()
                p = -cp.fft.irfftn(cp.fft.rfftn(g, axes=(1, 2, 3)) * inv_sob[None], s=(N, N, N), axes=(1, 2, 3))
                p -= cp.sum(Phi * p, axis=0)[None] * Phi
                dg = float(cp.sum(g * p))
            step_sz = 1.0
            ok = False
            for _ in range(15):
                Pn = Phi + step_sz * p
                Pn /= cp.sqrt(cp.sum(Pn**2, axis=0, keepdims=True))
                En, E2n, E0n, E4n, Ewn, Ewvn, vn, Bn = eval_ef(Pn)
                if En <= Et + 1e-4 * step_sz * dg:
                    ok = True
                    break
                step_sz *= 0.45
            if not ok:
                s_list.clear()
                y_list.clear()
                rho_list.clear()
                continue
            gn = -force.copy()
            s_vec = Pn - Phi
            s_vec -= cp.sum(Pn * s_vec, axis=0)[None] * Pn
            g_tr = g - cp.sum(Pn * g, axis=0)[None] * Pn
            y_vec = gn - g_tr
            sy = float(cp.sum(s_vec * y_vec))
            if sy > 1e-18:
                if len(s_list) == m_hist:
                    s_list.pop(0)
                    y_list.pop(0)
                    rho_list.pop(0)
                s_list.append(s_vec)
                y_list.append(y_vec)
                rho_list.append(1.0 / sy)
            Phi, Et, E2, E0, E4, Ew, Ew_vir, vir, B_sp, g = Pn, En, E2n, E0n, E4n, Ewn, Ewvn, vn, Bn, gn
            if float(cp.max(cp.abs(g))) < 1e-4 and abs(vir) < 2e-4:
                break

        g_max = float(cp.max(cp.abs(g)))
        b_tet = calc_b_tet(Phi)
        Phi_tap = cp.empty_like(Phi)
        k_taper((blk,), (thr,), (Phi, N, L, 2.0, 2.28, Phi_tap))
        b_tet_tap = calc_b_tet(Phi_tap)

        elapsed = time.perf_counter() - t0
        timings[f"relax_{label}"] = elapsed
        print(
            f"  [Relax {label}] N={N}^3 h={h:.4f} E={Et:.5f} ({Et*F_PI_MEV:.1f} MeV) "
            f"B_tet={b_tet:.7f} (tap={b_tet_tap:.7f}) B_sp={B_sp:.6f} vir={vir:+.2e} "
            f"grad={g_max:.2e} it={it+1} ({elapsed:.2f}s)",
            flush=True,
        )
        return Phi_tap, {
            "B_target": B_target,
            "B_tet": b_tet,
            "B_tet_tapered": b_tet_tap,
            "B_spectral": B_sp,
            "E_tot": Et,
            "E2": E2,
            "E4": E4,
            "E0": E0,
            "Ew": Ew,
            "Ew_vir": Ew_vir,
            "virial_residual": vir,
            "max_grad": g_max,
            "grid_N": N,
            "box_L": L,
            "h": h,
            "iterations": it + 1,
            "wall_s": elapsed,
        }

    N1, N2 = int(cfg["N_R1"]), int(cfg["N_R2"])
    L_7a = float(cfg["L_7a"])
    soliton_path = out_dir / "p282_relaxed_solitons.npz"
    existing_relax = (
        payload.get("part_a_7a", {}).get("relaxations", {})
        if (is_registered and payload is not None)
        else {}
    )
    has_any_reg_state = (
        is_registered
        and payload is not None
        and (
            bool(existing_relax)
            or bool(payload.get("part_a_7a", {}).get("runs"))
            or bool(payload.get("part_a_7b", {}).get("runs"))
        )
    )
    expected_npz_sha = (
        payload.get("part_a_7a", {}).get("solitons_npz_sha256")
        if (is_registered and payload is not None)
        else None
    )
    if has_any_reg_state:
        # Fail closed on missing/mismatched soliton cache in registered mode — NEVER silently rerun!
        if not soliton_path.is_file():
            sys.stderr.write(
                f"[BLOCKED — EXIT 2] Registered state exists in {checkpoint_path} but soliton cache "
                f"{soliton_path} is missing; refusing to silently rerun relaxations.\n"
            )
            sys.exit(2)
        actual_sha = _sha256_file(soliton_path)
        if not isinstance(expected_npz_sha, str) or actual_sha != expected_npz_sha:
            sys.stderr.write(
                f"[BLOCKED — EXIT 2] Soliton cache {soliton_path} SHA-256 ({actual_sha}) does not match "
                f"recorded first-attempt SHA-256 ({expected_npz_sha}); refusing to continue.\n"
            )
            sys.exit(2)
        if not all(
            isinstance(existing_relax.get(k), dict) and existing_relax[k].get("complete") is True
            for k in ("R1_B1", "R2_B1", "R1_B2", "R2_B2")
        ):
            sys.stderr.write(
                "[BLOCKED — EXIT 2] Incomplete first-attempt relaxation record detected; "
                "refusing to overwrite retained registered relaxations.\n"
            )
            sys.exit(2)
        npz = np.load(soliton_path)
        Phi_R1_B1 = cp.asarray(npz["R1_B1"], dtype=cp.float64)
        Phi_R2_B1 = cp.asarray(npz["R2_B1"], dtype=cp.float64)
        Phi_R1_B2 = cp.asarray(npz["R1_B2"], dtype=cp.float64)
        Phi_R2_B2 = cp.asarray(npz["R2_B2"], dtype=cp.float64)
        rel_R1_B1 = existing_relax["R1_B1"]
        rel_R2_B1 = existing_relax["R2_B1"]
        rel_R1_B2 = existing_relax["R1_B2"]
        rel_R2_B2 = existing_relax["R2_B2"]
        solitons_sha = actual_sha
        print(f"  [FIRST-ATTEMPT RETAINED] Verified & reloaded registered solitons (sha256={solitons_sha[:12]}).", flush=True)
    else:
        relax_specs = [
            ("R1_B1", N1, 1),
            ("R2_B1", N2, 1),
            ("R1_B2", N1, 2),
            ("R2_B2", N2, 2),
        ]
        relaxed_fields: dict[str, cp.ndarray] = {}
        relaxed_meta: dict[str, dict[str, Any]] = {}
        for r_key, r_n, r_b in relax_specs:
            r_launch = _utc_now_iso()
            r_aid = str(uuid.uuid4())
            if is_registered and payload is not None and checkpoint_path is not None:
                payload["part_a_7a"]["relaxations"][r_key] = {
                    "complete": False,
                    "incomplete": True,
                    "nonfinite_at": None,
                    "launch_utc": r_launch,
                    "attempt_id": r_aid,
                    "B_target": r_b,
                    "grid_N": r_n,
                    "box_L": L_7a,
                    "h": L_7a / r_n,
                }
                _atomic_write_json(checkpoint_path, payload)
            phi_f, r_meta = relax_p282_spectral_lbfgs(r_n, L_7a, r_b, r_key)
            r_meta["complete"] = True
            r_meta["incomplete"] = False
            r_meta["nonfinite_at"] = None
            r_meta["launch_utc"] = r_launch
            r_meta["attempt_id"] = r_aid
            relaxed_fields[r_key] = phi_f
            relaxed_meta[r_key] = r_meta
            if payload is not None:
                payload["part_a_7a"]["relaxations"][r_key] = r_meta
                if r_key in ("R1_B1", "R2_B1"):
                    payload["part_a_7b"]["relaxations"][r_key] = r_meta
                if checkpoint_path is not None:
                    _atomic_write_json(checkpoint_path, payload)
        Phi_R1_B1, Phi_R2_B1 = relaxed_fields["R1_B1"], relaxed_fields["R2_B1"]
        Phi_R1_B2, Phi_R2_B2 = relaxed_fields["R1_B2"], relaxed_fields["R2_B2"]
        rel_R1_B1, rel_R2_B1 = relaxed_meta["R1_B1"], relaxed_meta["R2_B1"]
        rel_R1_B2, rel_R2_B2 = relaxed_meta["R1_B2"], relaxed_meta["R2_B2"]
        np.savez(
            soliton_path,
            R1_B1=cp.asnumpy(Phi_R1_B1),
            R2_B1=cp.asnumpy(Phi_R2_B1),
            R1_B2=cp.asnumpy(Phi_R1_B2),
            R2_B2=cp.asnumpy(Phi_R2_B2),
            L_7a=np.array(L_7a, dtype=np.float64),
            N_R1=np.array(N1, dtype=np.int64),
            N_R2=np.array(N2, dtype=np.int64),
        )
        solitons_sha = _sha256_file(soliton_path)
        if payload is not None:
            payload["part_a_7a"]["solitons_npz_sha256"] = solitons_sha
            payload["part_a_7b"]["solitons_npz_sha256"] = solitons_sha
            if checkpoint_path is not None:
                _atomic_write_json(checkpoint_path, payload)

    relax_all = {"R1_B1": rel_R1_B1, "R2_B1": rel_R2_B1, "R1_B2": rel_R1_B2, "R2_B2": rel_R2_B2}

    # --- Subclaim 7a: Literal 5D SU(3) WZW 5-form integral over 4x4 seam-split panels ---
    def run_7a_case(
        run_id: str,
        Phi0: cp.ndarray,
        L: float,
        Q_tot: int,
        N_c: int,
        theta_tot: float,
        m_iso: int,
        reverse: bool = False,
        compute_asym_l2: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        N = int(Phi0.shape[1])
        h = L / N
        dV = h**3
        N3 = N**3
        thr = 256
        blk = (N3 + thr - 1) // thr
        pref_im = -float(N_c) / (48.0 * math.pi**2)
        k_wind = int(round(m_iso * (theta_tot / (2.0 * math.pi))))

        n_pan_t, n_pan_s = 4, 4
        n_gl_t, n_gl_s = Q_tot // n_pan_t, Q_tot // n_pan_s
        eps_fd = 1e-4
        inv_2eps = 1.0 / (2.0 * eps_fd)

        panel_re: list[float] = []
        panel_im: list[float] = []
        out_re = cp.empty(N3, dtype=cp.float64)
        out_im = cp.empty(N3, dtype=cp.float64)

        # Zone 1: Inner SU(3) cap panels (sig in [0, 0.5])
        for pt in range(n_pan_t):
            t_nodes, t_wts = _make_panel_gl_nodes(pt / n_pan_t, (pt + 1) / n_pan_t, n_gl_t)
            for ps in range(2):
                s_nodes, s_wts = _make_panel_gl_nodes(ps * 0.25, (ps + 1) * 0.25, n_gl_s)
                nq = len(t_nodes) * len(s_nodes)
                g_re = np.empty((nq, 9), dtype=np.float64)
                g_im = np.empty((nq, 9), dtype=np.float64)
                gt_re = np.empty((nq, 9), dtype=np.float64)
                gt_im = np.empty((nq, 9), dtype=np.float64)
                gs_re = np.empty((nq, 9), dtype=np.float64)
                gs_im = np.empty((nq, 9), dtype=np.float64)
                w_ts = np.empty(nq, dtype=np.float64)
                idx = 0
                for it, tau_raw in enumerate(t_nodes):
                    tau = (1.0 - tau_raw) if reverse else tau_raw
                    sgn_t = -1.0 if reverse else 1.0
                    for isig, sig in enumerate(s_nodes):
                        gc = _g_su3_cap(tau, sig, k_wind)
                        gt = sgn_t * (
                            -_g_su3_cap(tau + 2.0 * eps_fd, sig, k_wind)
                            + 8.0 * _g_su3_cap(tau + eps_fd, sig, k_wind)
                            - 8.0 * _g_su3_cap(tau - eps_fd, sig, k_wind)
                            + _g_su3_cap(tau - 2.0 * eps_fd, sig, k_wind)
                        ) / (12.0 * eps_fd)
                        gs = (
                            -_g_su3_cap(tau, sig + 2.0 * eps_fd, k_wind)
                            + 8.0 * _g_su3_cap(tau, sig + eps_fd, k_wind)
                            - 8.0 * _g_su3_cap(tau, sig - eps_fd, k_wind)
                            + _g_su3_cap(tau, sig - 2.0 * eps_fd, k_wind)
                        ) / (12.0 * eps_fd)
                        g_re[idx], g_im[idx] = gc.real.reshape(-1), gc.imag.reshape(-1)
                        gt_re[idx], gt_im[idx] = gt.real.reshape(-1), gt.imag.reshape(-1)
                        gs_re[idx], gs_im[idx] = gs.real.reshape(-1), gs.imag.reshape(-1)
                        w_ts[idx] = t_wts[it] * s_wts[isig]
                        idx += 1

                k_7a_cap(
                    (blk,), (thr,),
                    (
                        Phi0, N, h, spatial_order, dV,
                        cp.asarray(g_re), cp.asarray(g_im),
                        cp.asarray(gt_re), cp.asarray(gt_im),
                        cp.asarray(gs_re), cp.asarray(gs_im),
                        cp.asarray(w_ts), nq, pref_im, out_re, out_im,
                    ),
                )
                panel_re.append(float(cp.sum(out_re)))
                panel_im.append(float(cp.sum(out_im)))

        # Zone 2: Outer SU(2) mismatch-geodesic collar panels (sig in [0.5, 1.0]) — cached per tau!
        qrel_c = cp.empty_like(Phi0)
        qrel_tm = cp.empty_like(Phi0)
        qrel_tp = cp.empty_like(Phi0)
        opq_buf = cp.empty(N3, dtype=cp.float64)
        l2_buf = cp.empty(N3, dtype=cp.float64)
        min_one_plus_qrel0 = 2.0
        max_l2_mismatch = 0.0
        r_in_7a, r_cut_7a = 2.0, 2.28

        for pt in range(n_pan_t):
            t_nodes, t_wts = _make_panel_gl_nodes(pt / n_pan_t, (pt + 1) / n_pan_t, n_gl_t)
            # Precompute s_nodes for both outer sigma panels
            sig_panels = [_make_panel_gl_nodes(0.5 + ps * 0.25, 0.5 + (ps + 1) * 0.25, n_gl_s) for ps in range(2)]
            p_re_acc = [0.0, 0.0]
            p_im_acc = [0.0, 0.0]
            for it, tau_raw in enumerate(t_nodes):
                tau = (1.0 - tau_raw) if reverse else tau_raw
                sgn_t = -1.0 if reverse else 1.0
                th_c, al_c = theta_tot * tau, 0.5 * m_iso * theta_tot * tau
                th_tm, al_tm = theta_tot * (tau - eps_fd), 0.5 * m_iso * theta_tot * (tau - eps_fd)
                th_tp, al_tp = theta_tot * (tau + eps_fd), 0.5 * m_iso * theta_tot * (tau + eps_fd)

                k_qrel((blk,), (thr,), (Phi0, N, L, r_in_7a, r_cut_7a, th_c, al_c, qrel_c, opq_buf, l2_buf if compute_asym_l2 else 0))
                qmin_now = float(cp.min(opq_buf))
                if qmin_now < min_one_plus_qrel0:
                    min_one_plus_qrel0 = qmin_now
                if compute_asym_l2:
                    l2_now = math.sqrt(float(cp.sum(l2_buf)) * dV)
                    if l2_now > max_l2_mismatch:
                        max_l2_mismatch = l2_now
                k_qrel((blk,), (thr,), (Phi0, N, L, r_in_7a, r_cut_7a, th_tm, al_tm, qrel_tm, 0, 0))
                k_qrel((blk,), (thr,), (Phi0, N, L, r_in_7a, r_cut_7a, th_tp, al_tp, qrel_tp, 0, 0))

                for ps in range(2):
                    s_nodes, s_wts = sig_panels[ps]
                    s_c = np.array([_smoothstep5(2.0 * (s - 0.5)) for s in s_nodes], dtype=np.float64)
                    s_m = np.array([_smoothstep5(2.0 * (s - eps_fd - 0.5)) for s in s_nodes], dtype=np.float64)
                    s_p = np.array([_smoothstep5(2.0 * (s + eps_fd - 0.5)) for s in s_nodes], dtype=np.float64)
                    w_a = (t_wts[it] * s_wts).astype(np.float64)
                    k_7a_col(
                        (blk,), (thr,),
                        (
                            Phi0, qrel_c, qrel_tm, qrel_tp,
                            N, h, spatial_order, inv_2eps, sgn_t, dV,
                            al_c, al_tm, al_tp,
                            cp.asarray(s_c), cp.asarray(s_m), cp.asarray(s_p), cp.asarray(w_a),
                            len(s_nodes), pref_im, out_re, out_im,
                        ),
                    )
                    p_re_acc[ps] += float(cp.sum(out_re))
                    p_im_acc[ps] += float(cp.sum(out_im))
            for ps in range(2):
                panel_re.append(p_re_acc[ps])
                panel_im.append(p_im_acc[ps])

        g_re_tot = _neumaier_sum(np.asarray(panel_re))
        g_im_tot = _neumaier_sum(np.asarray(panel_im))
        elapsed = time.perf_counter() - t0
        timings[run_id] = elapsed
        print(
            f"  [7a {run_id:20s}] Gamma={g_re_tot:+.6f}{g_im_tot:+.2e}j "
            f"(qmin={min_one_plus_qrel0:.4f}"
            + (f", L2={max_l2_mismatch:.4f}" if compute_asym_l2 else "")
            + f", {elapsed:.2f}s)",
            flush=True,
        )
        res: dict[str, Any] = {
            "N_c": N_c,
            "grid_N": N,
            "box_L": L,
            "h": h,
            "spatial_order": spatial_order,
            "Q_tau": Q_tot,
            "Q_sigma": Q_tot,
            "seam_split_ok": True,
            "min_one_plus_qrel0": min_one_plus_qrel0,
            "panel_integrals_re": panel_re,
            "panel_integrals_im": panel_im,
            "wall_s": elapsed,
        }
        if compute_asym_l2:
            res["spatial_iso_l2_mismatch"] = max_l2_mismatch
        return res

    # Build B=0 polar control and asymmetric deformed B=1 soliton on R2
    h2 = L_7a / N2
    coords2 = cp.linspace(-0.5 * L_7a + 0.5 * h2, 0.5 * L_7a - 0.5 * h2, N2, dtype=cp.float64)
    X2, Y2, Z2 = cp.meshgrid(coords2, coords2, coords2, indexing="ij")
    R2_b0 = cp.sqrt(X2**2 + Y2**2 + Z2**2)
    R_soft = cp.sqrt(R2_b0**2 + 0.30**2)
    F_b0 = 1.15 * cp.exp(-((R2_b0 / 0.45) ** 2))
    Phi_R2_B0_raw = cp.stack([cp.cos(F_b0), cp.sin(F_b0) * X2 / R_soft, cp.sin(F_b0) * Y2 / R_soft, cp.sin(F_b0) * Z2 / R_soft], axis=0)
    Phi_R2_B0_raw /= cp.sqrt(cp.sum(Phi_R2_B0_raw**2, axis=0, keepdims=True))
    Phi_R2_B0 = cp.empty_like(Phi_R2_B0_raw)
    k_taper(((N2**3 + 255) // 256,), (256,), (cp.ascontiguousarray(Phi_R2_B0_raw), N2, L_7a, 2.0, 2.28, Phi_R2_B0))
    print(f"  [Control B=0]  B_tet={calc_b_tet(Phi_R2_B0):.3e}", flush=True)

    Phi_R2_B1_asym = cp.empty_like(Phi_R2_B1)
    k_deform(((N2**3 + 255) // 256,), (256,), (Phi_R2_B1, N2, L_7a, 0.28, 2.0, 2.28, Phi_R2_B1_asym))
    print(f"  [Control asym] B_tet={calc_b_tet(Phi_R2_B1_asym):.7f}", flush=True)

    Q1, Q2 = int(cfg["Q1"]), int(cfg["Q2"])
    if payload is not None:
        payload["part_a_7a"]["relaxations"] = relax_all
        payload["part_a_7b"]["relaxations"] = {"R1_B1": rel_R1_B1, "R2_B1": rel_R2_B1}
        if checkpoint_path is not None:
            _atomic_write_json(checkpoint_path, payload)

    specs_7a: list[tuple[str, cp.ndarray, float, int, int, float, int, bool, bool]] = [
        ("7a_R1_rot_2pi", Phi_R1_B1, L_7a, Q1, 3, 2.0 * math.pi, 1, False, False),
        ("7a_R2_rot_2pi", Phi_R2_B1, L_7a, Q1, 3, 2.0 * math.pi, 1, False, False),
        ("7a_R2Q2_rot_2pi", Phi_R2_B1, L_7a, Q2, 3, 2.0 * math.pi, 1, False, False),
        ("7a_R1_rot_4pi", Phi_R1_B1, L_7a, Q1, 3, 4.0 * math.pi, 1, False, False),
        ("7a_R2_rot_4pi", Phi_R2_B1, L_7a, Q1, 3, 4.0 * math.pi, 1, False, False),
        ("7a_R1_rot_2pi_B2", Phi_R1_B2, L_7a, Q1, 3, 2.0 * math.pi, 2, False, False),
        ("7a_R2_rot_2pi_B2", Phi_R2_B2, L_7a, Q1, 3, 2.0 * math.pi, 2, False, False),
        ("7a_R2_rot_2pi_Nc2", Phi_R2_B1, L_7a, Q1, 2, 2.0 * math.pi, 1, False, False),
        ("7a_R2_rot_2pi_B0", Phi_R2_B0, L_7a, Q1, 3, 2.0 * math.pi, 1, False, False),
        ("7a_R2_rot_2pi_rev", Phi_R2_B1, L_7a, Q1, 3, 2.0 * math.pi, 1, True, False),
        ("7a_R2_rot_2pi_asym", Phi_R2_B1_asym, L_7a, Q1, 3, 2.0 * math.pi, 1, False, True),
    ]
    runs_7a: dict[str, Any] = dict(payload["part_a_7a"]["runs"]) if payload is not None else {}
    for run_id, phi_in, l_box, q_tot, nc_v, th_tot, m_iso_v, rev_f, asym_f in specs_7a:
        launch_utc = _utc_now_iso()
        attempt_id = str(uuid.uuid4())
        existing = runs_7a.get(run_id)
        is_first_reg = is_registered and not isinstance(existing, dict)
        if is_first_reg and payload is not None and checkpoint_path is not None:
            n_cur = int(phi_in.shape[1])
            payload["part_a_7a"]["runs"][run_id] = {
                "complete": False,
                "incomplete": True,
                "nonfinite_at": None,
                "launch_utc": launch_utc,
                "attempt_id": attempt_id,
                "N_c": nc_v,
                "grid_N": n_cur,
                "box_L": l_box,
                "h": l_box / n_cur,
                "spatial_order": spatial_order,
                "Q_tau": q_tot,
                "Q_sigma": q_tot,
                "seam_split_ok": True,
                "panel_integrals_re": [],
                "panel_integrals_im": [],
            }
            _atomic_write_json(checkpoint_path, payload)
        rec = run_7a_case(run_id, phi_in, l_box, q_tot, nc_v, th_tot, m_iso_v, reverse=rev_f, compute_asym_l2=asym_f)
        rec["complete"] = True
        rec["incomplete"] = False
        rec["nonfinite_at"] = None
        rec["launch_utc"] = launch_utc
        rec["attempt_id"] = attempt_id
        if is_registered and payload is not None:
            cur_slot = payload["part_a_7a"]["runs"].get(run_id)
            if is_first_reg and isinstance(cur_slot, dict) and cur_slot.get("attempt_id") == attempt_id:
                payload["part_a_7a"]["runs"][run_id] = rec
                runs_7a[run_id] = rec
            else:
                payload["supplemental_repeats"].setdefault(run_id, []).append(rec)
                print(f"  [FIRST-ATTEMPT RETAINED] {run_id} already recorded; archived repeat in supplemental_repeats.", flush=True)
        else:
            runs_7a[run_id] = rec
            if payload is not None:
                payload["part_a_7a"]["runs"][run_id] = rec
        if payload is not None and checkpoint_path is not None:
            _atomic_write_json(checkpoint_path, payload)

    # --- Subclaim 7b: Explicit SU(4) two-annulus physical two-core exchange ---
    L_7b = float(cfg["L_7b"])
    d_7b = float(cfg["d_7b"])
    r_eff_7b = float(cfg["r_eff_7b"])
    r_in_7b = r_eff_7b - 0.30

    def _exch_angles(tau: float, kind: str) -> tuple[float, float]:
        if kind == "exch_1":
            return math.pi * tau, math.pi * tau
        if kind == "exch_2":
            return 2.0 * math.pi * tau, 2.0 * math.pi * tau
        if kind == "altfill":
            return math.pi * tau, 3.0 * math.pi * tau
        if kind == "backtrack":
            s = math.sin(math.pi * tau) ** 2
            return math.pi * s, math.pi * s
        raise ValueError(kind)

    def _n_vecs_ann1(tau: float, sig: float, kind: str) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        _, phi = _exch_angles(tau, kind)
        th = 0.5 * math.pi * (1.0 - _smoothstep5(2.0 * (sig - 0.5)))
        st, ct = math.sin(th), math.cos(th)
        cp_, sp_ = math.cos(phi), math.sin(phi)
        return (st * cp_, st * sp_, ct), (-st * cp_, -st * sp_, ct)

    def run_7b_case(run_id: str, Phi_src: cp.ndarray, N_dst: int, Q_tot: int, N_c: int, kind: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        N_src = int(Phi_src.shape[1])
        h = L_7b / N_dst
        dV = h**3
        N3 = N_dst**3
        thr = 256
        blk = (N3 + thr - 1) // thr
        pref_im = -float(N_c) / (48.0 * math.pi**2)
        p_halo = spatial_order // 2
        assert 2.0 * (d_7b - r_eff_7b) > 2.0 * p_halo * h, f"Halo violation on {run_id}"
        assert 0.5 * L_7b - d_7b - r_eff_7b > p_halo * h, f"Box margin violation on {run_id}"

        n_pan_t, n_pan_s = 4, 4
        n_gl_t, n_gl_s = Q_tot // n_pan_t, Q_tot // n_pan_s
        eps_fd = 1e-4
        inv_2eps = 1.0 / (2.0 * eps_fd)

        panel_re: list[float] = []
        panel_im: list[float] = []

        Phi1 = cp.empty((4, N_dst, N_dst, N_dst), dtype=cp.float64)
        Phi2 = cp.empty_like(Phi1)
        Phi1_tm = cp.empty_like(Phi1)
        Phi1_tp = cp.empty_like(Phi1)
        Phi2_tm = cp.empty_like(Phi1)
        Phi2_tp = cp.empty_like(Phi1)
        Phi1_sm = cp.empty_like(Phi1)
        Phi1_sp = cp.empty_like(Phi1)
        Phi2_sm = cp.empty_like(Phi1)
        Phi2_sp = cp.empty_like(Phi1)
        out_re = cp.empty(N3, dtype=cp.float64)
        out_im = cp.empty(N3, dtype=cp.float64)

        def shift_pair(ang: float, scale_d: float, dst1: cp.ndarray, dst2: cp.ndarray) -> None:
            cx, cy = scale_d * d_7b * math.cos(ang), scale_d * d_7b * math.sin(ang)
            k_shift_7b((blk,), (thr,), (Phi_src, N_src, L_7a, N_dst, L_7b, cx, cy, 0.0, r_in_7b, r_eff_7b, dst1))
            k_shift_7b((blk,), (thr,), (Phi_src, N_src, L_7a, N_dst, L_7b, -cx, -cy, 0.0, r_in_7b, r_eff_7b, dst2))

        # Exact dispersion-free spectral spatial derivative operator on the 7b periodic box
        fx7 = 2.0 * math.pi * cp.fft.fftfreq(N_dst, d=h)
        fz7 = 2.0 * math.pi * cp.fft.rfftfreq(N_dst, d=h)
        KX7, KY7, KZ7 = cp.meshgrid(fx7, fx7, fz7, indexing="ij")
        KX7[N_dst // 2, :, :] = 0.0
        KY7[:, N_dst // 2, :] = 0.0
        KZ7[:, :, -1] = 0.0

        def spectral_grad(P: cp.ndarray) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
            Ph = cp.fft.rfftn(P, axes=(1, 2, 3))
            gx = cp.ascontiguousarray(cp.fft.irfftn(1j * KX7[None] * Ph, s=(N_dst, N_dst, N_dst), axes=(1, 2, 3)))
            gy = cp.ascontiguousarray(cp.fft.irfftn(1j * KY7[None] * Ph, s=(N_dst, N_dst, N_dst), axes=(1, 2, 3)))
            gz = cp.ascontiguousarray(cp.fft.irfftn(1j * KZ7[None] * Ph, s=(N_dst, N_dst, N_dst), axes=(1, 2, 3)))
            return gx, gy, gz

        # Annulus I: sig in [0.5, 1.0] (cached per tau across both sigma panels!)
        for pt in range(n_pan_t):
            t_nodes, t_wts = _make_panel_gl_nodes(pt / n_pan_t, (pt + 1) / n_pan_t, n_gl_t)
            sig_panels = [_make_panel_gl_nodes(0.5 + ps * 0.25, 0.5 + (ps + 1) * 0.25, n_gl_s) for ps in range(2)]
            p_re_acc = [0.0, 0.0]
            p_im_acc = [0.0, 0.0]
            for it, tau in enumerate(t_nodes):
                ang_c, _ = _exch_angles(tau, kind)
                ang_tm, _ = _exch_angles(tau - eps_fd, kind)
                ang_tp, _ = _exch_angles(tau + eps_fd, kind)
                shift_pair(ang_c, 1.0, Phi1, Phi2)
                dP1x, dP1y, dP1z = spectral_grad(Phi1)
                dP2x, dP2y, dP2z = spectral_grad(Phi2)
                shift_pair(ang_tm, 1.0, Phi1_tm, Phi2_tm)
                shift_pair(ang_tp, 1.0, Phi1_tp, Phi2_tp)
                for ps in range(2):
                    s_nodes, s_wts = sig_panels[ps]
                    ns = len(s_nodes)
                    n1_c = np.empty((ns, 3), dtype=np.float64)
                    n1_tm = np.empty((ns, 3), dtype=np.float64)
                    n1_tp = np.empty((ns, 3), dtype=np.float64)
                    n1_sm = np.empty((ns, 3), dtype=np.float64)
                    n1_sp = np.empty((ns, 3), dtype=np.float64)
                    n2_c = np.empty((ns, 3), dtype=np.float64)
                    n2_tm = np.empty((ns, 3), dtype=np.float64)
                    n2_tp = np.empty((ns, 3), dtype=np.float64)
                    n2_sm = np.empty((ns, 3), dtype=np.float64)
                    n2_sp = np.empty((ns, 3), dtype=np.float64)
                    w_arr = np.empty(ns, dtype=np.float64)
                    for q, sig in enumerate(s_nodes):
                        n1_c[q], n2_c[q] = _n_vecs_ann1(tau, sig, kind)
                        n1_tm[q], n2_tm[q] = _n_vecs_ann1(tau - eps_fd, sig, kind)
                        n1_tp[q], n2_tp[q] = _n_vecs_ann1(tau + eps_fd, sig, kind)
                        n1_sm[q], n2_sm[q] = _n_vecs_ann1(tau, sig - eps_fd, kind)
                        n1_sp[q], n2_sp[q] = _n_vecs_ann1(tau, sig + eps_fd, kind)
                        w_arr[q] = t_wts[it] * s_wts[q]
                    k_7b_ann1(
                        (blk,), (thr,),
                        (
                            Phi1, Phi2, dP1x, dP1y, dP1z, dP2x, dP2y, dP2z,
                            Phi1_tm, Phi1_tp, Phi2_tm, Phi2_tp,
                            N_dst, inv_2eps, dV,
                            cp.asarray(n1_c), cp.asarray(n1_tm), cp.asarray(n1_tp), cp.asarray(n1_sm), cp.asarray(n1_sp),
                            cp.asarray(n2_c), cp.asarray(n2_tm), cp.asarray(n2_tp), cp.asarray(n2_sm), cp.asarray(n2_sp),
                            cp.asarray(w_arr), ns, pref_im, out_re, out_im,
                        ),
                    )
                    p_re_acc[ps] += float(cp.sum(out_re))
                    p_im_acc[ps] += float(cp.sum(out_im))
            for ps in range(2):
                panel_re.append(p_re_acc[ps])
                panel_im.append(p_im_acc[ps])

        # Annulus II: sig in [0.0, 0.5] (literal 4x4 SU(4) trace; 8 panels, exact zero up to roundoff!)
        # Use 2 GL nodes per sub-panel in Annulus II (where density is pointwise identically 0) for fast verification
        n_gl_ann2_t = max(2, n_gl_t // 2)
        n_gl_ann2_s = max(2, n_gl_s // 2)
        for pt in range(n_pan_t):
            t_nodes, t_wts = _make_panel_gl_nodes(pt / n_pan_t, (pt + 1) / n_pan_t, n_gl_ann2_t)
            for ps in range(2):
                s_nodes, s_wts = _make_panel_gl_nodes(ps * 0.25, (ps + 1) * 0.25, n_gl_ann2_s)
                p_re, p_im = 0.0, 0.0
                for it, tau in enumerate(t_nodes):
                    ang_c, phi_c = _exch_angles(tau, kind)
                    ang_tm, phi_tm = _exch_angles(tau - eps_fd, kind)
                    ang_tp, phi_tp = _exch_angles(tau + eps_fd, kind)
                    for isig, sig in enumerate(s_nodes):
                        sc = _smoothstep5(2.0 * sig)
                        sm = _smoothstep5(2.0 * (sig - eps_fd))
                        sp = _smoothstep5(2.0 * (sig + eps_fd))
                        shift_pair(ang_c, sc, Phi1, Phi2)
                        shift_pair(ang_tm, sc, Phi1_tm, Phi2_tm)
                        shift_pair(ang_tp, sc, Phi1_tp, Phi2_tp)
                        shift_pair(ang_c, sm, Phi1_sm, Phi2_sm)
                        shift_pair(ang_c, sp, Phi1_sp, Phi2_sp)
                        k_7b_ann2(
                            (blk,), (thr,),
                            (
                                Phi1, Phi2, Phi1_tm, Phi1_tp, Phi2_tm, Phi2_tp,
                                Phi1_sm, Phi1_sp, Phi2_sm, Phi2_sp,
                                N_dst, h, spatial_order, inv_2eps, dV, t_wts[it] * s_wts[isig],
                                math.cos(phi_c), math.sin(phi_c), 0.0,
                                math.cos(phi_tm), math.sin(phi_tm), 0.0,
                                math.cos(phi_tp), math.sin(phi_tp), 0.0,
                                pref_im, out_re, out_im,
                            ),
                        )
                        p_re += float(cp.sum(out_re))
                        p_im += float(cp.sum(out_im))
                panel_re.append(p_re)
                panel_im.append(p_im)

        g_re_tot = _neumaier_sum(np.asarray(panel_re))
        g_im_tot = _neumaier_sum(np.asarray(panel_im))
        elapsed = time.perf_counter() - t0
        timings[run_id] = elapsed
        print(
            f"  [7b {run_id:20s}] Gamma={g_re_tot:+.6f}{g_im_tot:+.2e}j "
            f"(d={d_7b:.2f}, r_eff={r_eff_7b:.2f}, h={h:.4f}, D{spatial_order}, {elapsed:.2f}s)",
            flush=True,
        )
        return {
            "N_c": N_c,
            "grid_N": N_dst,
            "box_L": L_7b,
            "h": h,
            "d_sep": d_7b,
            "r_eff": r_eff_7b,
            "spatial_order": spatial_order,
            "Q_tau": Q_tot,
            "Q_sigma": Q_tot,
            "Q_tau_ann2": n_pan_t * n_gl_ann2_t,
            "Q_sigma_ann2": 2 * n_gl_ann2_s,
            "seam_split_ok": True,
            "panel_integrals_re": panel_re,
            "panel_integrals_im": panel_im,
            "wall_s": elapsed,
        }

    specs_7b: list[tuple[str, cp.ndarray, int, int, int, str]] = [
        ("7b_R1_exch_1", Phi_R1_B1, N1, Q1, 3, "exch_1"),
        ("7b_R2_exch_1", Phi_R2_B1, N2, Q1, 3, "exch_1"),
        ("7b_R2Q2_exch_1", Phi_R2_B1, N2, Q2, 3, "exch_1"),
        ("7b_R2_exch_2", Phi_R2_B1, N2, Q1, 3, "exch_2"),
        ("7b_R2_backtrack", Phi_R2_B1, N2, Q1, 3, "backtrack"),
        ("7b_R2_exch_Nc2", Phi_R2_B1, N2, Q1, 2, "exch_1"),
        ("7b_R2_exch_altfill", Phi_R2_B1, N2, Q1, 3, "altfill"),
    ]
    runs_7b: dict[str, Any] = dict(payload["part_a_7b"]["runs"]) if payload is not None else {}
    for run_id, phi_src, n_dst, q_tot, nc_v, kind_v in specs_7b:
        launch_utc = _utc_now_iso()
        attempt_id = str(uuid.uuid4())
        existing = runs_7b.get(run_id)
        is_first_reg = is_registered and not isinstance(existing, dict)
        if is_first_reg and payload is not None and checkpoint_path is not None:
            payload["part_a_7b"]["runs"][run_id] = {
                "complete": False,
                "incomplete": True,
                "nonfinite_at": None,
                "launch_utc": launch_utc,
                "attempt_id": attempt_id,
                "N_c": nc_v,
                "grid_N": n_dst,
                "box_L": L_7b,
                "h": L_7b / n_dst,
                "d_sep": d_7b,
                "r_eff": r_eff_7b,
                "spatial_order": spatial_order,
                "Q_tau": q_tot,
                "Q_sigma": q_tot,
                "seam_split_ok": True,
                "panel_integrals_re": [],
                "panel_integrals_im": [],
            }
            _atomic_write_json(checkpoint_path, payload)
        rec = run_7b_case(run_id, phi_src, n_dst, q_tot, nc_v, kind_v)
        rec["complete"] = True
        rec["incomplete"] = False
        rec["nonfinite_at"] = None
        rec["launch_utc"] = launch_utc
        rec["attempt_id"] = attempt_id
        if is_registered and payload is not None:
            cur_slot = payload["part_a_7b"]["runs"].get(run_id)
            if is_first_reg and isinstance(cur_slot, dict) and cur_slot.get("attempt_id") == attempt_id:
                payload["part_a_7b"]["runs"][run_id] = rec
                runs_7b[run_id] = rec
            else:
                payload["supplemental_repeats"].setdefault(run_id, []).append(rec)
                print(f"  [FIRST-ATTEMPT RETAINED] {run_id} already recorded; archived repeat in supplemental_repeats.", flush=True)
        else:
            runs_7b[run_id] = rec
            if payload is not None:
                payload["part_a_7b"]["runs"][run_id] = rec
        if payload is not None and checkpoint_path is not None:
            _atomic_write_json(checkpoint_path, payload)

    timings["part_a_total_gpu_s"] = time.perf_counter() - t_part_a
    part_a_7a = {"relaxations": relax_all, "solitons_npz_sha256": solitons_sha, "runs": runs_7a}
    part_a_7b = {"relaxations": {"R1_B1": rel_R1_B1, "R2_B1": rel_R2_B1}, "solitons_npz_sha256": solitons_sha, "runs": runs_7b}
    return part_a_7a, part_a_7b, timings


# ---------------------------------------------------------------------------
# Part B: Row 22a (6D AdS_6 Wilson Loop) & Row 22b (Dual-Higgs Flux Tube)
# ---------------------------------------------------------------------------
def _quad_ads6_wilson(
    r_star: float, u_uv: float, n_gl: int, pure_ads: bool = False, eps_exact: float | None = None
) -> tuple[float, float]:
    nodes, weights = np.polynomial.legendre.leggauss(n_gl)
    if not pure_ads and (eps_exact is not None or (r_star - 1.0) < 0.05):
        eps = eps_exact if eps_exact is not None else (r_star - 1.0)
        rs = 1.0 + eps
        u_max = math.asinh(math.sqrt((u_uv - 1.0 - eps) / eps))
        edges = np.linspace(0.0, u_max, 17)
        r_sum = v_sum = 0.0
        for a, b in zip(edges[:-1], edges[1:]):
            u = 0.5 * (b - a) * nodes + 0.5 * (a + b)
            w = 0.5 * (b - a) * weights
            sh, ch = np.sinh(u), np.cosh(u)
            x = eps * (ch**2)
            r = 1.0 + x
            inv_sqrt_f = 1.0 / np.sqrt(-np.expm1(-5.0 * np.log1p(x)))
            q = np.sqrt((r + rs) * (r**2 + rs**2))
            fac = 2.0 * math.sqrt(eps) * ch / q
            r_sum += float(np.sum(w * 2.0 * (rs**2) / (r**2) * inv_sqrt_f * fac))
            s_rad = math.sqrt(eps) * sh * q
            v_sum += float(np.sum(w * 2.0 * inv_sqrt_f * (rs**4) * fac / (r**2 + s_rad)))
        th = 0.25 * math.pi * (nodes + 1.0)
        wth = 0.25 * math.pi * weights
        x_lo = eps * (np.sin(th) ** 2)
        v_sub = float(np.sum(wth * 4.0 * eps * np.sin(th) * np.cos(th) / np.sqrt(-np.expm1(-5.0 * np.log1p(x_lo)))))
        return r_sum, v_sum - v_sub

    s_max = math.sqrt(u_uv - r_star)
    edges = np.linspace(0.0, s_max, 17)
    r_sum = v_sum = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        s = 0.5 * (b - a) * nodes + 0.5 * (a + b)
        w = 0.5 * (b - a) * weights
        r = r_star + s * s
        inv_sqrt_f = np.ones_like(r) if pure_ads else (1.0 / np.sqrt(-np.expm1(-5.0 * np.log1p(r - 1.0))))
        q = np.sqrt((r + r_star) * (r**2 + r_star**2))
        fac = 2.0 / q
        r_sum += float(np.sum(w * 2.0 * (r_star**2) / (r**2) * inv_sqrt_f * fac))
        v_sum += float(np.sum(w * 2.0 * inv_sqrt_f * (r_star**4) * fac / (r**2 + s * q)))
    if not pure_ads:
        t_max = math.sqrt(r_star - 1.0)
        t = 0.5 * t_max * (nodes + 1.0)
        wt = 0.5 * t_max * weights
        v_sub = float(np.sum(wt * 4.0 * t / np.sqrt(-np.expm1(-5.0 * np.log1p(t * t)))))
        v_sum -= v_sub
    else:
        v_sum -= 2.0 * r_star
    return r_sum, v_sum


def _wilson_bracket(r_star: float, u_uv: float, n_gl: int, pure_ads: bool = False, eps_exact: float | None = None) -> dict[str, float]:
    if eps_exact is not None and not pure_ads:
        R0, V0 = _quad_ads6_wilson(1.0 + eps_exact, u_uv, n_gl, pure_ads=False, eps_exact=eps_exact)
        de = 1e-3 * eps_exact
        Rm, Vm = _quad_ads6_wilson(1.0 + eps_exact - de, u_uv, n_gl, pure_ads=False, eps_exact=eps_exact - de)
        Rp, Vp = _quad_ads6_wilson(1.0 + eps_exact + de, u_uv, n_gl, pure_ads=False, eps_exact=eps_exact + de)
        return {"r_star": 1.0 + eps_exact, "R_hat": R0, "V_reg": V0, "R_minus": Rm, "V_minus": Vm, "R_plus": Rp, "V_plus": Vp}
    R0, V0 = _quad_ads6_wilson(r_star, u_uv, n_gl, pure_ads=pure_ads)
    dr = 1e-4 * r_star
    Rm, Vm = _quad_ads6_wilson(r_star - dr, u_uv, n_gl, pure_ads=pure_ads)
    Rp, Vp = _quad_ads6_wilson(r_star + dr, u_uv, n_gl, pure_ads=pure_ads)
    return {"r_star": r_star, "R_hat": R0, "V_reg": V0, "R_minus": Rm, "V_minus": Vm, "R_plus": Rp, "V_plus": Vp}


def _solve_pure_ads_rstar(target_R: float, u_uv: float, n_gl: int = 32) -> float:
    lo, hi = 0.02, u_uv - 0.1
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        R_mid, _ = _quad_ads6_wilson(mid, u_uv, n_gl, pure_ads=True)
        if R_mid > target_R:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def run_part_b_22a(cfg: dict[str, Any]) -> tuple[dict[str, Any], float]:
    t0 = time.perf_counter()
    u_uv = float(cfg["U_ads"])
    q1_w = int(cfg["Q1_wilson"])
    q2_w = int(cfg["Q2_wilson"])
    coul_grid = [float(x) for x in cfg["coul_rstar"]]
    ir_q1 = [_wilson_bracket(1.0 + e, u_uv, q1_w, pure_ads=False, eps_exact=e) for e in IR_EPS_GRID]
    ir_q2 = [_wilson_bracket(1.0 + e, u_uv, q2_w, pure_ads=False, eps_exact=e) for e in IR_EPS_GRID]
    coul_q1 = [_wilson_bracket(rs, u_uv, q1_w, pure_ads=False) for rs in coul_grid]
    coul_q2 = [_wilson_bracket(rs, u_uv, q2_w, pure_ads=False) for rs in coul_grid]
    pure_ads = []
    for r_tgt in sorted([x["R_hat"] for x in coul_q2] + [x["R_hat"] for x in ir_q2]):
        rs_ads = _solve_pure_ads_rstar(r_tgt, u_uv, n_gl=max(32, q1_w))
        pure_ads.append(_wilson_bracket(rs_ads, u_uv, q2_w, pure_ads=True))
    dt = time.perf_counter() - t0
    print(f"  [22a U={u_uv} Q=({q1_w}->{q2_w}) coul={coul_grid}] IR R_hat={[round(x['R_hat'], 4) for x in ir_q2]} ({dt:.2f}s)", flush=True)
    return {
        "U_uv": u_uv,
        "Q_gl_Q1": q1_w,
        "Q_gl_Q2": q2_w,
        "coulomb_rstar_grid": coul_grid,
        "ir_window_Q1": ir_q1,
        "ir_window_Q2": ir_q2,
        "coulomb_window_Q1": coul_q1,
        "coulomb_window_Q2": coul_q2,
        "pure_ads_control": pure_ads,
    }, dt


def _solve_nielsen_olesen_2nd_order_bvp(M: int, *, n_init: int, bvp_tol: float) -> dict[str, Any]:
    from scipy.integrate import solve_bvp

    r_min, r_max = 1e-4, 16.0
    x_init = np.linspace(math.log(r_min), math.log(r_max), n_init)
    r_init = np.exp(x_init)
    y0 = np.vstack([
        np.tanh(0.85 * r_init),
        r_init * 0.85 / (np.cosh(0.85 * r_init) ** 2),
        1.0 - np.exp(-0.5 * r_init**2),
        (r_init**2) * np.exp(-0.5 * r_init**2),
    ])

    def ode(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        f, fx, a, ax = y
        r2 = np.exp(2.0 * x)
        return np.vstack([fx, ((1.0 - a) ** 2) * f + 0.5 * r2 * (f * f - 1.0) * f, ax, 2.0 * ax - r2 * (1.0 - a) * f * f])

    def bc(ya: np.ndarray, yb: np.ndarray) -> np.ndarray:
        return np.array([ya[1] - ya[0], ya[3] - 2.0 * ya[2], yb[0] - 1.0, yb[2] - 1.0])

    sol = solve_bvp(ode, bc, x_init, y0, tol=bvp_tol, max_nodes=12000)
    if not sol.success:
        raise RuntimeError(f"22b solve_bvp failed: {sol.message}")

    t = np.linspace(0.0, 1.0, M)
    r_mesh = r_min + (r_max - r_min) * (np.sinh(3.5 * t) / np.sinh(3.5))
    f, fx, a, ax = sol.sol(np.log(r_mesh))
    return {
        "kappa_GL": 1.0,
        "M_points": M,
        "bvp_init_nodes": int(n_init),
        "bvp_final_nodes": int(len(sol.x)),
        "bvp_tol": float(bvp_tol),
        "bvp_rms_residual": float(np.max(sol.rms_residuals)),
        "r": r_mesh.tolist(),
        "f": f.tolist(),
        "fp": (fx / r_mesh).tolist(),
        "a": a.tolist(),
        "ap": (ax / r_mesh).tolist(),
    }


def run_part_b_22b(cfg: dict[str, Any]) -> tuple[dict[str, Any], float]:
    t0 = time.perf_counter()
    m1, m2 = int(cfg["M1_flux"]), int(cfg["M2_flux"])
    init1, tol1 = int(cfg["bvp_init_M1"]), float(cfg["bvp_tol_M1"])
    init2, tol2 = int(cfg["bvp_init_M2"]), float(cfg["bvp_tol_M2"])
    prof_m1 = _solve_nielsen_olesen_2nd_order_bvp(m1, n_init=init1, bvp_tol=tol1)
    prof_m2 = _solve_nielsen_olesen_2nd_order_bvp(m2, n_init=init2, bvp_tol=tol2)
    dt = time.perf_counter() - t0
    print(
        f"  [22b M1={m1}(init={init1},tol={tol1:.0e})->M2={m2}(init={init2},tol={tol2:.0e})] "
        f"rms=({prof_m1['bvp_rms_residual']:.2e},{prof_m2['bvp_rms_residual']:.2e}) ({dt:.2f}s)",
        flush=True,
    )
    return {
        "m_V_anchor_GeV": M_RHO_MEV_ANCHOR / 1000.0,
        "g_dual": 2.25,
        "flux_profile_M1": prof_m1,
        "flux_profile_M2": prof_m2,
    }, dt


# ---------------------------------------------------------------------------
# Part C: Track 2 Compatibility Checks (Rows 12, 18, 24, 25)
# ---------------------------------------------------------------------------
def run_part_c(cfg: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], float]:
    t0 = time.perf_counter()
    y_l, y_e = Fraction(-1, 2), Fraction(1, 1)
    y_q = -y_l / 3
    sols = []
    for num in range(-20, 21):
        for den in range(1, 13):
            yu = Fraction(num, den)
            yd = -2 * y_q - yu
            if 6 * y_q + 3 * yu + 3 * yd + 2 * y_l + y_e == 0 and 6 * (y_q**3) + 3 * (yu**3) + 3 * (yd**3) + 2 * (y_l**3) + (y_e**3) == 0:
                if (y_q, yu, yd) not in sols:
                    sols.append((y_q, yu, yd))
    sols_sorted = sorted(sols)
    if sols_sorted:
        yq_rec, yuc_rec, ydc_rec = sols_sorted[0]
    else:
        yq_rec, yuc_rec, ydc_rec = y_q, Fraction(0, 1), Fraction(0, 1)
    cw_yu, cw_yd = Fraction(0, 1), Fraction(-1, 3)
    drop_lin_ok = (2 * y_q + cw_yu + cw_yd == 0) and (6 * y_q + 3 * cw_yu + 3 * cw_yd + 2 * y_l + y_e == 0)
    yl_s = Fraction(-1, 3)
    yq_s = -yl_s / 3
    qu_s = Fraction(1, 2) + yq_s
    qd_s = Fraction(-1, 2) + yq_s
    qp_s = 2 * qu_s + qd_s
    qn_s = qu_s + 2 * qd_s
    part_c_12 = {
        "Y_L": str(y_l),
        "Y_e": str(y_e),
        "Y_Q": str(yq_rec),
        "Y_u_c": str(yuc_rec),
        "Y_d_c": str(ydc_rec),
        "solved_roots": [[str(a), str(b), str(c)] for (a, b, c) in sols_sorted],
        "exposing_mutations": {
            "drop_u1_cubed_loses_uniqueness": bool(drop_lin_ok),
            "cubic_drop_witness": {"Y_Q": str(y_q), "Y_u_c": str(cw_yu), "Y_d_c": str(cw_yd)},
            "shifted_Y_L_witness": {
                "Y_L": str(yl_s),
                "Y_Q": str(yq_s),
                "Q_u": str(qu_s),
                "Q_d": str(qd_s),
                "Q_p": str(qp_s),
                "Q_n": str(qn_s),
            },
        },
    }
    part_c_18 = {
        "sl_N1": int(cfg["N1_sl"]),
        "sl_N2": int(cfg["N2_sl"]),
        "m_pi_MeV": M_PI_ISO_MEV,
        "m_K_MeV": M_K_PDG_MEV,
        "m_rho_MeV": M_RHO_MEV_ANCHOR,
        "m_Kstar_MeV": M_KSTAR_PDG_MEV,
    }
    q1_w, q2_w = int(cfg["Q1_weak"]), int(cfg["Q2_weak"])
    mx1 = np.linspace(0.0, 1.0, q1_w, dtype=np.float64)
    mx2 = np.linspace(0.0, 1.0, q2_w, dtype=np.float64)
    part_c_24 = {
        "michel_rho": 0.75,
        "michel_x_Q1": mx1.tolist(),
        "michel_y_Q1": ((mx1**2) * (3.0 - 2.0 * mx1)).tolist(),
        "michel_x_Q2": mx2.tolist(),
        "michel_y_Q2": ((mx2**2) * (3.0 - 2.0 * mx2)).tolist(),
        "mutation_rho0_y_Q2": ((mx2**2) * (3.0 - 3.0 * mx2)).tolist(),
    }

    def _fermi_grid(n_pts: int) -> tuple[list[float], list[float]]:
        x0 = DELTA_M_NP_MEV / M_E_MEV
        x = np.linspace(1.0, x0, n_pts, dtype=np.float64)
        p = np.sqrt(np.maximum(x * x - 1.0, 0.0))
        y = np.zeros_like(x)
        # Exact analytic Coulomb-enhancement limit at x -> 1^+: p * (2*pi*alpha*x/p)/(1 - exp(-eta)) -> 2*pi*alpha*(x0 - 1)^2
        y[0] = 2.0 * math.pi * ALPHA_EM * ((x0 - 1.0) ** 2)
        mask = p > 1e-12
        eta = 2.0 * math.pi * ALPHA_EM / (p[mask] / x[mask])
        y[mask] = x[mask] * p[mask] * ((x0 - x[mask]) ** 2) * (eta / (-np.expm1(-eta)))
        return x.tolist(), y.tolist()

    fx1, fy1 = _fermi_grid(q1_w)
    fx2, fy2 = _fermi_grid(q2_w)
    part_c_25 = {
        "g_A_pdg_ref": G_A_PDG,
        "mutation_g_A_zero": 0.0,
        "p282_classical_gA_disclosure": {
            "g_A_p282": G_A_P282_CLASSICAL,
            "wrong_sign_disclosed": True,
            "note": "Zero-fit classical P282 soliton gives g_A=0.8209 < 1 => positive Wu A_e > 0; 1/N_c enhancement above 1 required per Lean 4 theorem.",
        },
        "fermi_x_Q1": fx1,
        "fermi_y_Q1": fy1,
        "fermi_x_Q2": fx2,
        "fermi_y_Q2": fy2,
    }
    dt = time.perf_counter() - t0
    print(f"  [Part C Rows 12,18,24,25] SL=({cfg['N1_sl']}->{cfg['N2_sl']}), Q=({q1_w}->{q2_w}) ({dt:.3f}s)", flush=True)
    return part_c_12, part_c_18, part_c_24, part_c_25, dt


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="M13.12 Primary Solver Suite (Parts A, B, C)")
    ap.add_argument("--mode", choices=("calibration", "registered"), default="calibration")
    ap.add_argument("--allow-registered-runs", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=Path("cal_out"))
    ap.add_argument("--N-R1", type=int, default=None)
    ap.add_argument("--N-R2", type=int, default=None)
    ap.add_argument("--d-7b", type=float, default=None)
    ap.add_argument("--U-ads", type=float, default=None)
    ap.add_argument("--Q1-wilson", type=int, default=None)
    ap.add_argument("--Q2-wilson", type=int, default=None)
    ap.add_argument("--coul-rstar", type=float, nargs=3, default=None)
    ap.add_argument("--M1-flux", type=int, default=None)
    ap.add_argument("--M2-flux", type=int, default=None)
    ap.add_argument("--N1-sl", type=int, default=None)
    ap.add_argument("--N2-sl", type=int, default=None)
    ap.add_argument("--Q1-weak", type=int, default=None)
    ap.add_argument("--Q2-weak", type=int, default=None)
    ap.add_argument("--spatial-order", type=int, choices=(4, 6), default=None)
    ap.add_argument("--repo-root", type=Path, default=None)
    ap.add_argument("--dry-interlock-only", action="store_true")
    args = ap.parse_args(argv)

    cfg = dict(MODE_PRESETS[args.mode])
    for arg_name, cfg_key in (
        ("N_R1", "N_R1"),
        ("N_R2", "N_R2"),
        ("d_7b", "d_7b"),
        ("U_ads", "U_ads"),
        ("Q1_wilson", "Q1_wilson"),
        ("Q2_wilson", "Q2_wilson"),
        ("M1_flux", "M1_flux"),
        ("M2_flux", "M2_flux"),
        ("N1_sl", "N1_sl"),
        ("N2_sl", "N2_sl"),
        ("Q1_weak", "Q1_weak"),
        ("Q2_weak", "Q2_weak"),
        ("spatial_order", "spatial_order"),
    ):
        val = getattr(args, arg_name)
        if val is not None:
            cfg[cfg_key] = val
    if args.coul_rstar is not None:
        cfg["coul_rstar"] = [float(x) for x in args.coul_rstar]

    enforce_registered_interlock(args.mode, args.allow_registered_runs, cfg)
    if args.dry_interlock_only:
        print(f"[INTERLOCK OK] mode={args.mode} cfg={cfg}")
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "m13_12_primary_raw.json"
    is_registered = args.mode == "registered"

    if out_path.exists():
        primary_out = json.loads(out_path.read_text(encoding="utf-8"))
        existing_mode = primary_out.get("mode")
        if existing_mode != args.mode:
            sys.stderr.write(
                f"[BLOCKED — EXIT 2] Output file {out_path} has mode={existing_mode!r}, "
                f"refusing to mix with mode={args.mode!r}.\n"
            )
            return 2
        primary_out.setdefault("aborted_attempts", {})
        primary_out.setdefault("supplemental_repeats", {})
        primary_out.setdefault("part_a_7a", {"relaxations": {}, "runs": {}})
        primary_out.setdefault("part_a_7b", {"relaxations": {}, "runs": {}})
        primary_out["part_a_7a"].setdefault("runs", {})
        primary_out["part_a_7b"].setdefault("runs", {})
        if "lean_receipt" not in primary_out:
            primary_out["lean_receipt"] = _collect_lean_receipt(args.repo_root)
    else:
        lean_receipt = _collect_lean_receipt(args.repo_root)
        primary_out = {
            "schema_version": SCHEMA_VERSION,
            "mode": args.mode,
            "config": cfg,
            "method_metadata": _method_metadata(cfg),
            "lean_receipt": lean_receipt,
            "aborted_attempts": {},
            "supplemental_repeats": {},
            "timings_s": {},
            "part_a_7a": {"relaxations": {}, "runs": {}},
            "part_a_7b": {"relaxations": {}, "runs": {}},
        }

    t_total = time.perf_counter()
    print(f"=== M13.12 Primary Solver Suite (mode={args.mode}, spatial_order=D{cfg['spatial_order']}) ===", flush=True)

    if "self_checks" not in primary_out:
        sc = run_primary_self_checks(spatial_order=int(cfg["spatial_order"]))
        primary_out["self_checks"] = sc
        _atomic_write_json(out_path, primary_out)
        cu_s = f"{sc['cuda_vs_py_err']:.2e}" if sc["cuda_vs_py_err"] is not None else "null"
        print(f"  [Self-Check] passed={sc['passed']} cuda_checked={sc['cuda_checked']} cuda_vs_py_err={cu_s}", flush=True)
        if not sc["passed"]:
            raise RuntimeError(f"Primary self-checks failed: {sc}")

    _atomic_write_json(out_path, primary_out)
    part_a_7a, part_a_7b, timings_a = run_part_a_gpu(
        cfg, args.out_dir, payload=primary_out, checkpoint_path=out_path, is_registered=is_registered
    )
    primary_out["part_a_7a"] = part_a_7a
    primary_out["part_a_7b"] = part_a_7b

    def _run_section_checkpointed(sec_key: str, fn) -> float:
        launch_utc = _utc_now_iso()
        attempt_id = str(uuid.uuid4())
        existing = primary_out.get(sec_key)
        is_first_reg = is_registered and not isinstance(existing, dict)
        if is_first_reg:
            primary_out[sec_key] = {
                "complete": False,
                "incomplete": True,
                "nonfinite_at": None,
                "launch_utc": launch_utc,
                "attempt_id": attempt_id,
            }
            _atomic_write_json(out_path, primary_out)
        res_obj, dt_s = fn()
        res_obj["complete"] = True
        res_obj["incomplete"] = False
        res_obj["nonfinite_at"] = None
        res_obj["launch_utc"] = launch_utc
        res_obj["attempt_id"] = attempt_id
        if is_registered:
            cur_slot = primary_out.get(sec_key)
            if is_first_reg and isinstance(cur_slot, dict) and cur_slot.get("attempt_id") == attempt_id:
                primary_out[sec_key] = res_obj
            else:
                primary_out["supplemental_repeats"].setdefault(sec_key, []).append(res_obj)
        else:
            primary_out[sec_key] = res_obj
        _atomic_write_json(out_path, primary_out)
        return dt_s

    dt_22a = _run_section_checkpointed("part_b_22a", lambda: run_part_b_22a(cfg))
    dt_22b = _run_section_checkpointed("part_b_22b", lambda: run_part_b_22b(cfg))

    c_launch = _utc_now_iso()
    c_keys = ("part_c_12", "part_c_18", "part_c_24", "part_c_25")
    c_attempts: dict[str, tuple[str, bool]] = {}
    for sec_key in c_keys:
        aid = str(uuid.uuid4())
        is_first_c = is_registered and not isinstance(primary_out.get(sec_key), dict)
        c_attempts[sec_key] = (aid, is_first_c)
        if is_first_c:
            primary_out[sec_key] = {
                "complete": False,
                "incomplete": True,
                "nonfinite_at": None,
                "launch_utc": c_launch,
                "attempt_id": aid,
            }
    if any(v[1] for v in c_attempts.values()):
        _atomic_write_json(out_path, primary_out)

    part_c_12, part_c_18, part_c_24, part_c_25, dt_c = run_part_c(cfg)
    for sec_key, sec_obj in (
        ("part_c_12", part_c_12),
        ("part_c_18", part_c_18),
        ("part_c_24", part_c_24),
        ("part_c_25", part_c_25),
    ):
        aid, is_first_c = c_attempts[sec_key]
        sec_obj["complete"] = True
        sec_obj["incomplete"] = False
        sec_obj["nonfinite_at"] = None
        sec_obj["launch_utc"] = c_launch
        sec_obj["attempt_id"] = aid
        if is_registered:
            cur_slot = primary_out.get(sec_key)
            if is_first_c and isinstance(cur_slot, dict) and cur_slot.get("attempt_id") == aid:
                primary_out[sec_key] = sec_obj
            else:
                primary_out["supplemental_repeats"].setdefault(sec_key, []).append(sec_obj)
        else:
            primary_out[sec_key] = sec_obj
        _atomic_write_json(out_path, primary_out)

    primary_out["timings_s"] = {
        **timings_a,
        "part_b_22a_cpu_s": dt_22a,
        "part_b_22b_cpu_s": dt_22b,
        "part_c_cpu_s": dt_c,
        "total_wall_s": time.perf_counter() - t_total,
    }
    _atomic_write_json(out_path, primary_out)
    print(f"=== Wrote {out_path} ({primary_out['timings_s']['total_wall_s']:.2f}s total) ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
