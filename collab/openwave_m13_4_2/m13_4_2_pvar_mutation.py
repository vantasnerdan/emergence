#!/usr/bin/env python3
"""Runnable P_var sensitivity & non-tautology mutation control for M13.4.2.

Pinned directly in the M13.4.2 solver tree (closing the M13.4.1 review note that
the mutation driver was not in the pinned tree). Runs strictly on the calibration
arm A_close (v = +/-0.25, d0 = 1.20) on an 84x168x24 grid to T = 6.0 f_pi^-1:
  1. baseline: exact unmutated PDE -> bal_var << 5e-4
  2. noang: omitting the angular (l, phi) variational flux block -> bal_var >> 0.05
  3. pde_damp: injecting 0.05%/step velocity damping (P_var untouched) -> bal_var >> 0.05
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
import cupy as cp

from m13_4b_gpu_engine import M134bGPUEngine
from m13_4b_seed import StaticCoreProfile, build_lattice_seed, F_CIGAR, M_CIGAR, KAPPA, NC
from m13_4b_observables import M134bObservables


def run_case(prof, mode: str, nr: int = 84, nz: int = 168, ny: int = 24, R: float = 31.5, dt_fpi: float = 0.0025, T_fpi: float = 6.0):
    d_close = 1.20 / F_CIGAR
    specs = [(-0.5 * d_close, +0.25, +1), (+0.5 * d_close, -0.25, -1)]
    sd = build_lattice_seed(prof, nr, nz, ny, R, specs, w_sign=-1.0)
    eng = M134bGPUEngine(nr, nz, ny, sd["h"], sd["dy"], sd["a_node"], sd["a_mid"], KAPPA, F_CIGAR, M_CIGAR, NC)
    eng.load_state_from_cpu(
        sd["u"], sd["b"], sd["X"], sd["chi"], sd["a3_z"], sd["a3_y"], sd["Ustar"],
        sd["vu"], sd["bt"], sd["xv"], sd["hv"],
    )
    p0 = eng.project_gauss(eng.base, rtol=1e-11, use_warm=False)
    _, _, _, H0 = eng.compute_energy(eng.base)
    q_floor = 1e-2 * max(float(p0["q_norm"]), 1e-30)
    obs = M134bObservables(nr, nz, ny, R, delta_fpi=0.05)

    dt_cig = dt_fpi / F_CIGAR
    n_steps = int(round(T_fpi / dt_fpi))
    st0 = obs.step_observables_gpu(eng, "A_close", 0.0, H0)
    H1_0, H2_0 = st0["H_chi1"], st0["H_chi2"]
    P1_prev, P2_prev = st0["P1_var"], st0["P2_var"]
    P1b_prev, P2b_prev = st0["P1_band"], st0["P2_band"]
    W1 = W2 = W1b = W2b = 0.0
    max_b1 = max_b2 = max_b1b = max_b2b = 0.0

    # For noang: zero out angular flux terms in variational flux by subtracting angular part
    # (computed directly by evaluating P_var with xv=0, hv=0 on a temporary read-only copy)
    def eval_pvar_noang():
        xv_sav = eng.base["xv"].copy()
        hv_sav = eng.base["hv"].copy()
        eng.base["xv"].fill(0.0)
        eng.base["hv"].fill(0.0)
        stn = obs.step_observables_gpu(eng, "A_close", 0.0, H0)
        eng.base["xv"][:] = xv_sav
        eng.base["hv"][:] = hv_sav
        return stn["P1_var"], stn["P2_var"]

    if mode == "noang":
        P1_prev, P2_prev = eval_pvar_noang()

    for step in range(1, n_steps + 1):
        eng.step_rkmk4(dt_cig, project=True, rtol=1e-6, atol_q=1e-11, q_ref_floor=q_floor)
        if mode == "pde_damp":
            eng.base["vu"][0] *= 0.9995
            eng.base["vu"][1] *= 0.9995
            eng.base["vu"][2] *= 0.9995
        st = obs.step_observables_gpu(eng, "A_close", step * dt_fpi, H0)
        p1v, p2v = (eval_pvar_noang() if mode == "noang" else (st["P1_var"], st["P2_var"]))
        W1 += 0.5 * dt_cig * (P1_prev + p1v)
        W2 += 0.5 * dt_cig * (P2_prev + p2v)
        W1b += 0.5 * dt_cig * (P1b_prev + st["P1_band"])
        W2b += 0.5 * dt_cig * (P2b_prev + st["P2_band"])
        P1_prev, P2_prev = p1v, p2v
        P1b_prev, P2b_prev = st["P1_band"], st["P2_band"]
        max_b1 = max(max_b1, abs(st["H_chi1"] + W1 - H1_0) / H0)
        max_b2 = max(max_b2, abs(st["H_chi2"] + W2 - H2_0) / H0)
        max_b1b = max(max_b1b, abs(st["H_chi1"] + W1b - H1_0) / H0)
        max_b2b = max(max_b2b, abs(st["H_chi2"] + W2b - H2_0) / H0)

    res = {
        "mode": mode,
        "H0": float(H0),
        "H1_end_frac": float(st["H_chi1"] / H0),
        "W2_var_frac": float(W2 / H0),
        "bal1_var": float(max_b1),
        "bal2_var": float(max_b2),
        "bal1_band": float(max_b1b),
        "bal2_band": float(max_b2b),
    }
    del eng, obs
    cp.get_default_memory_pool().free_all_blocks()
    return res


def main():
    ap = argparse.ArgumentParser(description="Runnable M13.4.2 P_var sensitivity mutation control.")
    ap.add_argument("--e1040-dir", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()

    t0 = time.time()
    prof = StaticCoreProfile(args.e1040_dir)
    base = run_case(prof, "baseline")
    noang = run_case(prof, "noang")
    damp = run_case(prof, "pde_damp")
    out = {
        "schema_version": "m13_4_2_v1",
        "arm": "A_close_calibration_only",
        "grid": [84, 168, 24],
        "dt_fpi": 0.0025,
        "T_fpi": 6.0,
        "taper_halfwidth_fpi": 0.05,
        "elapsed_s": round(time.time() - t0, 2),
        "baseline": base,
        "noang_mut": noang,
        "pde_damp_mut": damp,
        "mutation_ok": bool(
            base["bal1_var"] < 5e-4 and base["bal2_var"] < 5e-4
            and noang["bal1_var"] > 0.05 and noang["bal2_var"] > 0.05
            and damp["bal1_var"] > 0.05 and damp["bal2_var"] > 0.05
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2, allow_nan=False))
    return 0 if out["mutation_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
