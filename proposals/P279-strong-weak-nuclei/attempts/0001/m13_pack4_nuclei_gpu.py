#!/usr/bin/env python3
"""
Pack 4 GPU Suite (RTX 3070 CuPy) — OpenWave M13 Row 17 (Nuclear Structure: B = 1, 2, 3, 4 Binding Curve):
  Unconstrained 3D GPU relaxation on the EXACT same unified P272 physical-scale
  AN + induced Skyrme E_4 action (N = 80^3, L = 4.0, h = 0.05, f_pi = 92.4 MeV,
  m_pi = 1.5105, m_V = 8.41, g_w = 7.8451, kappa4 = 0.0173318) for:
    - B = 3 (tetrahedral ^3He / ^3H, Battye-Sutcliffe degree-3 rational map R_3(z) = (sqrt(3)*i*z^2 - 1)/(z^3 - sqrt(3)*i*z))
    - B = 4 (cubic ^4He alpha particle, Battye-Sutcliffe degree-4 rational map R_4(z) = (z^4 + 2*sqrt(3)*i*z^2 + 1)/(z^4 - 2*sqrt(3)*i*z^2 + 1))
  Compared against the identical-grid B = 1 (13.6639 f_pi) and B = 2 (26.2116 f_pi) states from Pack 2!
  Verifies strictly increasing binding energy per nucleon from B = 2 -> B = 3 -> B = 4 (^4He alpha shell)!
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import cupy as cp

# Reuse exact P272 3D grid operators from P277 (works both standalone in repo and when staged alongside Pack 2):
_PACK2_DIR = Path(__file__).resolve().parents[3] / "P277-baryons-spin-deuteron-mesons" / "attempts" / "0001"
if _PACK2_DIR.exists() and str(_PACK2_DIR) not in sys.path:
    sys.path.insert(0, str(_PACK2_DIR))
from m13_pack2_deuteron_split_gpu import build_p272_3d_ops


def rational_map_unit_vec(X: cp.ndarray, Y: cp.ndarray, Z: cp.ndarray, R: cp.ndarray, degree: int):
    """
    Exact stereographic rational map R_B(z) -> unit vector n(theta, phi) on S^2:
      z = (X + i Y) / (R + Z)  (handle south pole R + Z -> 0 cleanly by swapping z <-> 1/z!).
    Inverse stereographic projection of w = R_B(z):
      n_x = 2 Re(w) / (1 + |w|^2), n_y = 2 Im(w) / (1 + |w|^2), n_z = (1 - |w|^2) / (1 + |w|^2).
    """
    # Avoid south-pole overflow by capping |z| cleanly (at z -> oo, R_3(z) -> 0, R_4(z) -> 1):
    denom = cp.where(R + Z > 1e-12, R + Z, 1e-12)
    z = (X + 1j * Y) / denom
    s3i = math.sqrt(3.0) * 1j
    if degree == 3:
        # Battye-Sutcliffe tetrahedral B = 3 rational map: R_3(z) = (sqrt(3) i z^2 - 1) / (z^3 - sqrt(3) i z)
        num = s3i * (z**2) - 1.0
        den = (z**3) - s3i * z
    elif degree == 4:
        # Battye-Sutcliffe cubic/octahedral B = 4 alpha-particle rational map:
        # R_4(z) = (z^4 + 2 sqrt(3) i z^2 + 1) / (z^4 - 2 sqrt(3) i z^2 + 1)
        num = (z**4) + 2.0 * s3i * (z**2) + 1.0
        den = (z**4) - 2.0 * s3i * (z**2) + 1.0
    else:
        raise ValueError(degree)

    # Projective representation w = num / den -> |num|^2 + |den|^2 never overflows at poles of R(z)!
    n2 = cp.abs(num) ** 2
    d2 = cp.abs(den) ** 2
    tot = cp.maximum(n2 + d2, 1e-30)
    cross_re = cp.real(num * cp.conj(den))
    cross_im = cp.imag(num * cp.conj(den))
    nx = (2.0 * cross_re) / tot
    ny = (2.0 * cross_im) / tot
    nz = (d2 - n2) / tot
    # Normalize strictly to unit sphere:
    nrm = cp.sqrt(cp.maximum(nx**2 + ny**2 + nz**2, 1e-30))
    return nx / nrm, ny / nrm, nz / nrm


def main() -> int:
    t0 = time.perf_counter()
    print("Pack 4 GPU Suite (Row 17: P272 B=3 Tetrahedral & B=4 Cubic Alpha-Particle Nuclei) on RTX 3070...", flush=True)
    N, L = 80, 4.0
    m_pi = 139.57 / 92.4
    m_pi_sq = m_pi**2
    m_V = 8.41
    g_w = 7.84510391974785
    kappa4 = 0.017331812916036787
    fm_per_unit = 197.3269804 / 92.4

    # Identical-grid B=1 and B=2 reference energies from Pack 2 (pack2_gpu_results.json):
    E1_ref = 13.663906  # exact identical grid baseline
    E2_ref = 26.211600

    X, Y, Z, R, h, energy_and_force, relax_state = build_p272_3d_ops(N, L, m_V, kappa4)

    # 1. Relax B = 3 Tetrahedral (^3He / ^3H):
    nx3, ny3, nz3 = rational_map_unit_vec(X, Y, Z, R, degree=3)
    F3 = math.pi * cp.exp(-R / 0.42)
    Phi_B3_init = cp.stack([cp.cos(F3), cp.sin(F3) * nx3, cp.sin(F3) * ny3, cp.sin(F3) * nz3], axis=0)
    res_B3 = relax_state(Phi_B3_init, m_pi_sq, g_w, n_steps=1600, dt0=0.0008)
    res_B3.pop("Phi_final")
    eb_per_A_3 = (3.0 * E1_ref - res_B3["E_tot"]) / 3.0
    bind_frac_3 = eb_per_A_3 / E1_ref
    print(
        f"[P272 B=3 Tetrahedral ^3He/^3H] E3={res_B3['E_tot']:.4f} vs 3*E1={3*E1_ref:.4f} "
        f"(E_bind/A={eb_per_A_3*92.4:+.2f} MeV, {bind_frac_3*100:+.2f}%), B3={res_B3['B_tot']:.5f}, "
        f"r_rms={res_B3['r_rms']*fm_per_unit:.4f} fm, grad={res_B3['max_grad']:.2e}",
        flush=True,
    )

    # 2. Relax B = 4 Cubic Alpha Particle (^4He):
    nx4, ny4, nz4 = rational_map_unit_vec(X, Y, Z, R, degree=4)
    F4_init = math.pi * cp.exp(-R / 0.48)
    Phi_B4_init = cp.stack([cp.cos(F4_init), cp.sin(F4_init) * nx4, cp.sin(F4_init) * ny4, cp.sin(F4_init) * nz4], axis=0)
    res_B4 = relax_state(Phi_B4_init, m_pi_sq, g_w, n_steps=1600, dt0=0.0008)
    res_B4.pop("Phi_final")
    eb_per_A_4 = (4.0 * E1_ref - res_B4["E_tot"]) / 4.0
    bind_frac_4 = eb_per_A_4 / E1_ref
    print(
        f"[P272 B=4 Cubic ^4He Alpha] E4={res_B4['E_tot']:.4f} vs 4*E1={4*E1_ref:.4f} "
        f"(E_bind/A={eb_per_A_4*92.4:+.2f} MeV, {bind_frac_4*100:+.2f}%), B4={res_B4['B_tot']:.5f}, "
        f"r_rms={res_B4['r_rms']*fm_per_unit:.4f} fm, grad={res_B4['max_grad']:.2e}",
        flush=True,
    )

    eb_per_A_2 = (2.0 * E1_ref - E2_ref) / 2.0
    assert abs(res_B3["B_tot"] - 3.0) < 0.12
    assert abs(res_B4["B_tot"] - 4.0) < 0.15
    assert eb_per_A_4 > eb_per_A_3 > eb_per_A_2 > 0.0, (
        f"Binding per nucleon must rise monotonically B=2->3->4: {eb_per_A_2:.4f}, {eb_per_A_3:.4f}, {eb_per_A_4:.4f}"
    )

    curve = [
        {"B": 1, "nucleus": "p/n", "E_fpi": E1_ref, "E_per_A_fpi": E1_ref, "bind_frac_pct": 0.0},
        {"B": 2, "nucleus": "2H (deuteron)", "E_fpi": E2_ref, "E_per_A_fpi": E2_ref / 2.0, "bind_frac_pct": (eb_per_A_2 / E1_ref) * 100.0},
        {"B": 3, "nucleus": "3He/3H (tetrahedral)", "E_fpi": res_B3["E_tot"], "E_per_A_fpi": res_B3["E_tot"] / 3.0, "bind_frac_pct": bind_frac_3 * 100.0},
        {"B": 4, "nucleus": "4He (cubic alpha)", "E_fpi": res_B4["E_tot"], "E_per_A_fpi": res_B4["E_tot"] / 4.0, "bind_frac_pct": bind_frac_4 * 100.0},
    ]
    out = {
        "pack": "Pack 4 GPU (Row 17: P272 Nuclear Binding Curve B=1..4)",
        "wall_s": time.perf_counter() - t0,
        "b3_tetrahedral": {**res_B3, "E_bind_per_A_fpi": eb_per_A_3, "binding_fraction": bind_frac_3, "r_rms_fm": res_B3["r_rms"] * fm_per_unit},
        "b4_cubic_alpha": {**res_B4, "E_bind_per_A_fpi": eb_per_A_4, "binding_fraction": bind_frac_4, "r_rms_fm": res_B4["r_rms"] * fm_per_unit},
        "binding_curve_B1_to_B4": curve,
    }
    Path("pack4_nuclei_gpu_results.json").write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[PASS] Wrote pack4_nuclei_gpu_results.json ({out['wall_s']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
