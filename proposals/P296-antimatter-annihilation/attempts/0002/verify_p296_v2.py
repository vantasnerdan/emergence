"""Replay the selected P296 correction. See derivation.md for scope."""
import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import json
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import solve_ivp

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / "0001"

sys.path.insert(0, str(ORIGINAL))
import verify_p296 as model


def radial():
    s = model.S_HALF
    mass = model.M_BULK_RHO
    lam = model.solve_warped_mode(0, mass, 2.31)

    def rhs(t, state):
        left, right = state
        w = lam / model.a_warp(t)
        return [-mass*left + w*right, mass*right - w*left]

    sol = solve_ivp(rhs, (-s, s), [1., 0.], dense_output=True,
                    method="DOP853", rtol=1e-12, atol=1e-15)
    assert sol.success
    t = np.linspace(-s, s, 401)
    pair = sol.sol(t)
    reflected = pair[::-1, ::-1]
    assert abs(reflected[1, 0]) < 1e-9 and reflected[0, -1] == 0
    assert abs(reflected[0, 0]) > 0.99
    h = 1e-5
    derivative = (sol.sol(-t-h)[::-1] - sol.sol(-t+h)[::-1]) / (2*h)
    expected = np.array([rhs(x, y) for x, y in zip(t, reflected.T)]).T
    residual = float(np.max(abs(derivative - expected)))
    assert residual < 1e-7
    wrong = np.array([rhs(x, y) for x, y in zip(t, reflected[::-1].T)]).T
    assert np.max(abs(derivative[::-1] - wrong)) > 1
    return residual


def diagnostics(run, degree, n_deg):
    series = run["series"]
    assert run["all_finite"] and len(series) == round(10*run["T"]) + 1
    measured = [p for p in series if "deg" in p]
    assert len(measured) == n_deg
    assert all(p["deg"] == [degree]*3 and p["deg_ambig"] == 0 for p in measured)
    last = series[-1]
    energy = series[0]["H"]
    eta = max(p["eta_max"] for p in series)
    assert eta == run["max_eta"]
    assert max(abs(p["ledger_rel"]) for p in series) < 0.005
    assert last["E_chi1"]/energy == run["H_core_final_over_H0"]
    work = last["W2_comm"]/energy
    assert work == run["W2_final_over_H0"]
    if degree == 2:
        assert eta < 1 and last["d_meas"] > 2 and last["E_abs"]/energy < 0.002
        assert min(p["d_meas"] for p in series) < 0.6
    else:
        assert eta > 1
        if run["T"] == 10:
            assert work > 0.95 and last["E_chi1"]/energy < 0.02
            assert max(abs(last[key]) for key in ("B_L", "B_R")) < 1e-5
            spectrum = run["parseval"]["R2"]
            assert spectrum["valid"] and spectrum["prop_band_frac"] > 0.99
            assert spectrum["parseval_rel_err"] < 1e-14
    return {"sampled_max_eta": eta, "shell_work_over_initial": work}


def check():
    runs = json.loads((ORIGINAL / "p296_gpu_results.json").read_text())["runs"]
    report = {"radial_residual": radial()}
    for prefix in ("G64", "G80"):
        for suffix, degree, count in (("_A_ann", 0, 6), ("_C_rebound", 2, 4)):
            name = prefix + suffix
            report[name] = diagnostics(runs[name], degree, count)
    report["G64_A_ann_dt2"] = diagnostics(runs["G64_A_ann_dt2"], 0, 3)
    bad = runs["G80_A_ann"]
    bad["series"][-1]["B_L"] = 1.
    try:
        diagnostics(bad, 0, 6)
    except AssertionError:
        return report
    raise AssertionError("accepted corrupted half-charge")


if __name__ == "__main__":
    result = check()
    (HERE / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("[PASS] P296", result)
