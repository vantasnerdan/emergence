#!/usr/bin/env python3
"""
Direct solver-call magnetic-force unit test addressing PR #830 review § 5.5.

Isolates F_B DIRECTLY from m13_3_p282_physics.compute_rhs (zero duplicated formula):
  At fixed (Phi, P) with Ew = 0, w0 = 0, gamma = 0, the difference
    F_B_solver = compute_rhs(..., w=w)[1] - compute_rhs(..., w=0)[1]
  extracts the exact tangent-projected magnetic force (I - Phi Phi^T) F_B produced by
  compute_rhs itself (since V, F4, lapP, F_E, and mu*V are identical at w=w and w=0,
  and Phi . F_B == 0 identically!).

Verifies O(h^4) convergence against the continuum action variation of
  S_mag = g_w int dt int d^3x w . B(Phi, V)
across N = 12, 24, 48, plus exposing drop (0) and sign-flip (-F_B) mutations.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m13_3_p282_physics import GW_P282, K4_P282, TWO_PI2, compute_rhs, cross4, grad4_vec


def run_direct_compute_rhs_fb_test() -> dict:
    L = 3.0
    k = 2.0 * math.pi / L
    c_inv = 1.0 / TWO_PI2
    errs: dict[str, float] = {}
    drop_err = 0.0
    flip_err = 0.0

    for N in (12, 24, 48):
        h = L / N
        dV = h**3
        c = np.linspace(0.0, L, N, endpoint=False)
        X, Y, Z = np.meshgrid(c, c, c, indexing="ij")
        Phi_base = np.stack([
            np.sqrt(1.5 + 0.3 * np.cos(k * (X + Y - Z))),
            0.45 * np.sin(k * X + 0.3) * np.cos(k * Y - 0.2),
            0.35 * np.cos(k * X - 0.5) * np.sin(k * Z + 0.4),
            0.40 * np.sin(k * Y + 0.7) * np.sin(k * Z - 0.1),
        ], axis=0)
        V0 = np.stack([
            0.10 * np.sin(k * (X - Y)),
            0.15 * np.cos(k * (Y + Z)),
            -0.12 * np.sin(k * (Z - X)),
            0.09 * np.cos(k * X),
        ], axis=0)
        w_vec = np.stack([
            0.25 * np.cos(k * Y + 0.3),
            -0.20 * np.sin(k * Z - 0.5),
            0.15 * np.sin(k * (X + Y)),
        ], axis=0)
        eta = np.stack([
            0.30 * np.cos(k * X + 0.1),
            -0.20 * np.sin(k * Y - 0.3),
            0.40 * np.cos(k * Zm if False else k * Z + 0.5),
            -0.15 * np.sin(k * (X + Z)),
        ], axis=0)
        w0_z = np.zeros((N, N, N), dtype=np.float64)
        w_z = np.zeros((3, N, N, N), dtype=np.float64)
        Ew_z = np.zeros((3, N, N, N), dtype=np.float64)
        gam_z = np.zeros((N, N, N), dtype=np.float64)

        def L_mag(Pc, Vc):
            Px, Py, Pz = grad4_vec(np, Pc, h)
            Bx = c_inv * np.sum(Pc * cross4(np, Vc, Py, Pz), axis=0)
            By = c_inv * np.sum(Pc * cross4(np, Vc, Pz, Px), axis=0)
            Bz = c_inv * np.sum(Pc * cross4(np, Vc, Px, Py), axis=0)
            return float(GW_P282 * np.sum(w_vec[0] * Bx + w_vec[1] * By + w_vec[2] * Bz) * dV)

        def eval_PV(t_, e_arg):
            bt, bpt = 1.0 - math.cos(t_), math.sin(t_)
            R_ = Phi_base + V0 * math.sin(t_) + e_arg * bt * eta
            Rp_ = V0 * math.cos(t_) + e_arg * bpt * eta
            nrm = np.sqrt(np.sum(R_ * R_, axis=0, keepdims=True))
            Ps = R_ / nrm
            Vs = (Rp_ - np.sum(Ps * Rp_, axis=0, keepdims=True) * Ps) / nrm
            return Ps, Vs, bt / nrm

        ts = np.linspace(0.0, 2.0 * math.pi, 32, endpoint=False)
        dtq = 2.0 * math.pi / 32.0
        dS_num, dS_rhs = 0.0, 0.0
        ev = 1e-6
        for t_ in ts:
            Pp, Vp, _ = eval_PV(t_, +ev)
            Pm, Vm, _ = eval_PV(t_, -ev)
            dS_num += ((L_mag(Pp, Vp) - L_mag(Pm, Vm)) / (2.0 * ev)) * dtq

            Pt, Vt, sc = eval_PV(t_, 0.0)
            dPhi = sc * (eta - np.sum(Pt * eta, axis=0, keepdims=True) * Pt)
            # Construct mechanical momentum P = (I - Phi Phi^T) M(grad Phi) Vt so compute_rhs recovers Vt exactly!
            Px, Py, Pz = grad4_vec(np, Pt, h)
            trG = np.sum(Px * Px + Py * Py + Pz * Pz, axis=0)
            MV = (1.0 + K4_P282 * trG)[None] * Vt - K4_P282 * (
                np.sum(Px * Vt, axis=0)[None] * Px
                + np.sum(Py * Vt, axis=0)[None] * Py
                + np.sum(Pz * Vt, axis=0)[None] * Pz
            )
            P_t = MV - np.sum(Pt * MV, axis=0, keepdims=True) * Pt

            # Call compute_rhs DIRECTLY at w=w_vec vs w=0 (Ew=0, w0=0, gamma=0) to isolate F_B:
            V_check, dP_w, *_ = compute_rhs(np, Pt, P_t, w0_z, w_vec, Ew_z, gam_z, h, K4_P282, GW_P282)
            _, dP_0, *_ = compute_rhs(np, Pt, P_t, w0_z, w_z, Ew_z, gam_z, h, K4_P282, GW_P282)
            assert float(np.max(np.abs(V_check - Vt))) < 1e-13
            F_B_from_rhs = dP_w - dP_0
            dS_rhs += float(np.sum(dPhi * F_B_from_rhs) * dV) * dtq

        errs[str(N)] = abs(dS_num - dS_rhs) / abs(dS_rhs)
        if N == 48:
            drop_err = abs(dS_num - 0.0) / abs(dS_rhs)
            flip_err = abs(dS_num - (-dS_rhs)) / abs(dS_rhs)

    order_24_48 = math.log2(errs["24"] / errs["48"])
    return {
        "passed": bool(order_24_48 > 3.8 and errs["48"] < 2e-4 and drop_err > 0.99 and flip_err > 1.99),
        "method": "direct_compute_rhs_difference_at_Ew0_w0_0",
        "rel_err_by_N": errs,
        "order_24_48": order_24_48,
        "drop_mutation_rel_err": drop_err,
        "flip_mutation_rel_err": flip_err,
    }


if __name__ == "__main__":
    out = run_direct_compute_rhs_fb_test()
    print(json.dumps(out, indent=2, allow_nan=False))
    if not out["passed"]:
        raise SystemExit(1)
    print("[PASS] Direct compute_rhs F_B action-variation & mutation check passed!")
