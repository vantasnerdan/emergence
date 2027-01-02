#!/usr/bin/env python3
"""P271 / attempt 0002: CPU check of the recorded unrestricted 3D evolution of both axial branches (rerun v2).

The evolution itself (six production runs and four supplementary ones, about three GPU hours) is not
repeated here. This file recomputes, on one CPU core, everything that can be recomputed from the receipt
(`evolution.json` and `evolution_monitors.json`) and from the run script `run_p271_3d_gpu.py`:

  a  integrity: SHA-256 of the run script, of the two receipt files and of the two axial profiles; the
     script hash cited by every recorded output is the hash of the file in this attempt
  s  the self-tests of the run script replayed with NumPy (`selftest`, about 7 s), and the two tests of
     the review redone with code written here on the script's grid operators: the absorbed power of the
     damped vacuum state (165.366809 with the integrand E.(E + D w0), 124.025107 with the version-1
     integrand E.E) and the Proca inverse of a longitudinal cos x source (residual 0.5 with the
     version-1 sign, rounding with the corrected sign)
  b  Stage 1 (reconstruction of the rotor on the 3D grid) replayed on the two coarse grids for both
     branches and compared entry by entry with the recorded GPU numbers; vector stationarity on those
     grids; the version-1 Proca sign as a mutation control of the vector-stationarity gate
  e  Stage 1 gates on the production and refined grids (B, Q, H, Q_tor and the vector stationarity
     gate E_t, w_t < 1e-8); refinement N = 81 -> 105 -> 135
  c  runs r1-r6 from the stored series with code written here (not the script's `analyse`): conditions
     (a), (b), (d); energy drift from H + E_abs with the corrected integrand, with the version-1
     integrand series as a labelled mutation control; norm and tangent projection defects separately
  g  condition (c): the monitors fixed in advance; the raw monitor `shape_vs_equilibrium`, reported as
     it is (it GROWS in run r4 and does not pass); its measured decomposition into the part along the
     three translation generators and the Gram-projected rest
  h  the three-point time-step series of the first turn: energy budget, order of the projection loss,
     the time-step-converged drift, and its extrapolation to eight turns
  f  mutation controls of this checker

Runner convention (scripts/verify_all.py): the whole `proposals/` tree is copied and this file is run
there with no arguments. The files listed in FILES are located relative to this file; if one is missing
the run stops with a message. Nothing is written except `evolution_check.json` beside this file. No check
is a bare `assert`, so the result does not depend on `python -O`. Every failed check is collected,
written to the output and makes the exit status nonzero. No threshold below was adjusted to the data.

The receipt is the recorded 4.1 MB file split in two with unused series dropped (block `reduction` in
`evolution.json`): no number is rounded or resampled, so recomputed values are compared with the
recorded summaries to RECORD_TOL.
"""
from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import hashlib
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True  # importing the run script must not leave files beside it

import numpy as np

HERE = Path(__file__).resolve().parent
FILES = {
    "run_p271_3d_gpu.py": HERE / "run_p271_3d_gpu.py",
    "evolution.json": HERE / "evolution.json",
    "evolution_monitors.json": HERE / "evolution_monitors.json",
    "p271_lower.npz": HERE / "p271_lower.npz",
    "../0001/p271_upper.npz": HERE.parent / "0001" / "p271_upper.npz",
}
PROFILE_FILE = {"upper": "../0001/p271_upper.npz", "lower": "p271_lower.npz"}
SHA256 = {
    "run_p271_3d_gpu.py": "b05c5b63cc2c09a909c70a09819be50d70c1bfe357354f7b931ab340d9792bda",
    "evolution.json": "52ffc8ca047538872c180ba0130f47ab597327af8fd3184c3e9a023b881437f2",
    "evolution_monitors.json": "5213ac3115aa81057a46fe3390f4708982942f1ad128ec6843e03006709735d2",
    "p271_lower.npz": "9952c0e5b775fb2fd13aab413c1aabca1bbc3675375669e5615c5d6dc9f765d7",
    "../0001/p271_upper.npz": "837c66aba378543bd2b375daabf7f1d2f30d61909b70034c8114304fc7b146a6",
    "full evolution.json": "95968352d8ccfc54fd771805879980aaf62991140a173617a4419a19007d6a4d",
}
FULL_BYTES = 4102877
MAX_FILE_BYTES = 1_000_000  # the repository keeps no file above 1 MB under proposals/

# ---- targets fixed in advance --------------------------------------------------------------------
LN2 = math.log(2.0)
# Stage 1 (targets B, Q, H_rot, Qtor are read from the receipt and compared with the run script)
VECTOR_STATIONARITY_GATE = 1e-8  # E_t and w_t, relative L2, production and refined grids
COARSE_GRIDS = ((45, 0.3, 4.0), (63, 0.253968254, 0.0))  # N, h_min, beta: the two CPU-sized Stage 1 grids
REPLAY_TOL = 1e-10               # CPU replay against the recorded GPU entry, |new - old| / max(1, |old|)
RECORD_TOL = 1e-9                # recomputed from the series against the recorded summary, relative
MUTATION_RESIDUAL_FACTOR = 10.0
# refinement on the stretched grid: the single steps that are not an improvement, as recorded in v2
NON_MONOTONE_AS_RECORDED = {("upper", "B", "81->105"), ("upper", "Q", "81->105"), ("lower", "H", "105->135")}
# self-tests (review items 1 and 2)
VACUUM_ABSORBED_POWER = 165.366809       # -dH/dt and int gamma E.(E + D w0), reviewer's vacuum test
VACUUM_V1_INTEGRAND = 124.025107         # int gamma E.E, the version-1 integrand
VACUUM_TOL = 1e-5
PROCA_WRONG_SIGN_RESIDUAL = 0.5          # max |A w - s| with the version-1 sign, cos x source
PROCA_CORRECT_RESIDUAL_LIMIT = 1e-12     # measured about 5e-15
SELFTEST_REPLAY_TOL = 1e-6               # replayed self-test value against the recorded one, / max(1, |old|)
# conditions (a), (b), (d)
DRIFT_LIMIT = 1e-2           # (a): corrected charge and energy drift
RATE_LIMIT = 1e-2            # (b): fitted rate against Omega_ref
PHASE_LIMIT = 0.02           # (b): refinement phase error, rad
REVERSAL_H0_TOL = 1e-10      # (d)
REVERSAL_DQ_TOL = 1e-2       # (d)
# corrected absorbed accounting, seeded runs: max |H + E_abs - H(0)| / (E - M)
ENERGY_DRIFT_CORRECTED = {"r3": (2.2e-5, 0.05e-5), "r4": (7.0e-5, 0.05e-5)}     # value, half a unit of the last digit
ENERGY_DRIFT_V1_INTEGRAND = {"r3": (3.3e-4, 0.05e-4), "r4": (1.7e-3, 0.05e-3)}  # mutation control: must differ
V1_INTEGRAND_FACTOR = 10.0   # the version-1 integrand drift exceeds the corrected one by at least this factor
TANGENT_PROJECTION_MAX_R1_R4 = (3.4e-6, 0.05e-6)
# condition (c)
BRIEF_MONITORS = ("harm_m1", "harm_m2", "harm_m3", "harm_m4", "harm_zodd_m2", "harm_zodd_m3", "harm_zodd_m4",
                  "tilt", "zasym", "shape_own")
RAW_MONITOR = "shape_vs_equilibrium"
RAW_MONITOR_R4_GAMMA_T8 = (1.31, 0.005)
SEEDED, FREE = ("r3", "r4", "r6"), ("r1", "r2")
PYTHAGORAS_TOL = 1e-12               # dev_perp against sqrt(raw^2 - a.G.a), absolute (norms are of order 1e-2)
DISPLACEMENT_RESIDUAL_LIMIT = 0.01   # rms residual of the straight-line fit / final displacement
DISPLACEMENT_HALVES_LIMIT = 0.02     # first-half against second-half velocity
DISPLACEMENT_CENTROID_LIMIT = 0.01   # fitted displacement velocity against centroid velocity
DISPLACEMENT_REFINEMENT_LIMIT = 0.10  # r3 against its refinement r6 (as in the v1 checker)
DISPLACEMENT_FREE_FACTOR = 10.0      # unseeded runs at least this much slower (as in the v1 checker)
# (iv) is not given a number in the brief; the three limits below were set in this file
TRANSLATION_MODEL_RMS_LIMIT = 0.01   # per-turn rms of sqrt(perp^2 + model^2) against the raw monitor
TRANSLATION_MODEL_RATE_LIMIT = 0.01  # gamma T8 of the same against the raw monitor, and model against measured
TRANSLATION_SHARE_R4 = (1.0, 0.10)   # share of the growth of the mean-square raw deviation, run r4
# time-step series (first turn, upper branch, 136 / 272 / 544 steps)
DT_SERIES = ("sup_dt_upper_free_1turn_cfl0500", "sup_dt_upper_free_1turn_cfl0250", "sup_dt_upper_free_1turn_cfl0125")
DT_STEPS = (136, 272, 544)
PROJECTION_ORDER = (5.0, 0.25)       # log2 of the ratio of the projection loss per halving: 32 = 2^5
DT_CONVERGED_DRIFT = (5.4e-5, 0.05e-5)
DT_DEFECT_MATCH = 0.01               # converged drift against the continuity defect, relative
BUDGET_CLOSURE_TOL = 1e-12           # recomputed budget terms against the recorded ones, in units of E - M

CHECKS: dict[str, dict] = {"checks": {}, "controls": {}}
FAILURES: list[str] = []


def require(section: str, name: str, ok, value=None, target=None, tol=None, note=None) -> bool:
    """Record one check. A failure is collected; the run continues, then exits nonzero."""
    rec = {"pass": bool(ok)}
    for key, item in (("value", value), ("target", target), ("tolerance", tol), ("note", note)):
        if item is not None:
            rec[key] = item
    if name in CHECKS[section] or name in CHECKS["controls" if section == "checks" else "checks"]:
        raise RuntimeError(f"duplicate check name {name}")
    CHECKS[section][name] = rec
    if not ok:
        FAILURES.append(f"{section}: {name}: {json.dumps(rec, default=plain)}")
    return bool(ok)


def close(section: str, name: str, value: float, target: float, tol: float, note=None) -> bool:
    return require(section, name, math.isfinite(value) and abs(value - target) <= tol, value, target, tol, note)


def plain(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(type(obj).__name__)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_run_script():
    spec = importlib.util.spec_from_file_location("run_p271_3d_gpu", FILES["run_p271_3d_gpu.py"])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def leaves(obj, prefix=""):
    if isinstance(obj, dict):
        for key, item in obj.items():
            yield from leaves(item, f"{prefix}/{key}")
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            yield from leaves(item, f"{prefix}[{i}]")
    else:
        yield prefix, obj


def rel_diff(new: float, old: float) -> float:
    return abs(new - old) / max(abs(old), 1e-300)


class Worst:
    """Largest relative difference over a set of recomputed-against-recorded numbers."""

    def __init__(self):
        self.value, self.key, self.n = 0.0, None, 0

    def add(self, key, new, old, floor=1e-18):
        for i, (a, b) in enumerate(zip(np.ravel(new), np.ravel(old))):
            self.n += 1
            d = 0.0 if abs(a - b) <= floor else rel_diff(float(a), float(b))
            if not d <= self.value:
                self.value, self.key = d, key if np.ndim(new) == 0 else f"{key}[{i}]"


# =================================================================================================
# least squares and reductions with compensated sums
# =================================================================================================
def linear_fit(t, y):
    """slope, intercept of y = slope * t + intercept (centred normal equations, math.fsum)."""
    t, y = np.asarray(t, dtype=float), np.asarray(y, dtype=float)
    n = len(t)
    tm, ym = math.fsum(t) / n, math.fsum(y) / n
    slope = math.fsum((t - tm) * (y - ym)) / math.fsum((t - tm) ** 2)
    return slope, ym - slope * tm


def rms(values) -> float:
    values = np.asarray(values, dtype=float)
    return math.sqrt(math.fsum(values * values) / values.size)


def vector_rms(a) -> float:
    a = np.asarray(a, dtype=float)
    return math.sqrt(math.fsum((a * a).sum(axis=1)) / len(a))


def per_turn_rms(t, y, turns=8):
    edges = np.linspace(0.0, float(t[-1]), turns + 1)
    return [rms(y[(t >= edges[i]) & (t <= edges[i + 1])]) for i in range(turns)]


def growth(t, amp, T, turns):
    """Condition (c) for one amplitude, as worded in `pass_conditions`."""
    t = np.asarray(t, dtype=float)
    amp = np.abs(np.asarray(amp, dtype=float))
    t_start = T * 2.0 / turns                      # the fit uses the last six of eight turns
    late = t >= t_start
    floor = max(float(amp.max()) * 1e-12, 1e-300)
    gamma, _ = linear_fit(t[late], np.log(amp[late] + floor))
    envelope = float(amp[t <= t_start].max())      # first two turns
    late_max = float(amp[late].max())
    turn_rms = per_turn_rms(t, amp)
    monotone = all(turn_rms[i + 1] > turn_rms[i] for i in range(2, 7))
    rate_ok = abs(gamma) * T < LN2
    bounded_ok = late_max <= 2.0 * envelope and not monotone
    return {"gamma_T8": gamma * T, "env_first2turns": envelope, "max_last6turns": late_max,
            "per_turn_rms": turn_rms, "monotone_growth_last6": bool(monotone), "pass_rate": bool(rate_ok),
            "pass_bounded": bool(bounded_ok), "passed": bool(rate_ok or bounded_ok)}


GROWTH_FLAGS = ("pass_rate", "pass_bounded", "passed", "monotone_growth_last6")


def decreases_every_turn(turn_rms) -> bool:
    return all(turn_rms[i + 1] < turn_rms[i] for i in range(len(turn_rms) - 1))


# =================================================================================================
# c. one run, from its stored series
# =================================================================================================
def analyse_series(run, s, reference, m_static, omega_ref=None, absorbed="corrected"):
    """absorbed: 'corrected' (E_abs, integrand v.v + E.(E + D w0)), 'v1_integrand' (E_abs_v1_integrand,
    integrand v.v + E.E) or 'dropped' (no absorbed terms)."""
    cfg = run["config"]
    ref = reference[cfg["branch"]]
    rot = ref["E"] - m_static
    omega_ref = ref["Omega"] if omega_ref is None else omega_ref
    t = np.array(s["t"])
    T = cfg["T"]
    H, Q, B = np.array(s["H"]), np.array(s["Q"]), np.array(s["B"])
    absorbed_E = {"corrected": np.array(s["E_abs"]), "v1_integrand": np.array(s["E_abs_v1_integrand"]),
                  "dropped": np.zeros_like(H)}[absorbed]
    absorbed_Q = np.zeros_like(Q) if absorbed == "dropped" else np.array(s["Q_abs"])
    phase = np.unwrap(np.array(s["phase"]))
    slope, _ = linear_fit(t, phase)
    dq, dh = (Q + absorbed_Q - Q[0]) / Q[0], (H + absorbed_E - H[0]) / rot
    out = {
        "complete": bool(run["blown_up_at"] is None and abs(t[-1] - T) < 1e-6),
        "n_samples": len(t),
        "phase_already_unwrapped": bool(np.array_equal(phase, np.array(s["phase"]))),
        "H0": float(H[0]), "Q0": float(Q[0]),
        "Omega_fit": -slope,
        "Omega_rel_err": (-slope - omega_ref) / omega_ref,
        "max_phase_err": float(np.max(np.abs(phase + omega_ref * t))),
        "corrected_dQ_rel_max": float(np.max(np.abs(dq))), "corrected_dQ_rel_final": float(dq[-1]),
        "corrected_dH_rot_max": float(np.max(np.abs(dh))), "corrected_dH_rot_final": float(dh[-1]),
        "raw_dH_rot_final": float((H[-1] - H[0]) / rot), "raw_dQ_rel_final": float((Q[-1] - Q[0]) / Q[0]),
        "absorbed_E_over_rot": float(absorbed_E[-1] / rot),
        "absorbed_Q_over_Q0": float(np.array(s["Q_abs"])[-1] / Q[0]),
        "max_B_err": float(np.max(np.abs(B - 1.0))),
        "max_shape": float(np.max(s["shape"])),
    }
    if "proj_norm" in s:
        out["max_proj_norm"], out["max_proj_tan"] = float(np.max(s["proj_norm"])), float(np.max(s["proj_tan"]))
    out["pass_a"] = bool(out["complete"] and out["corrected_dQ_rel_max"] < DRIFT_LIMIT
                         and out["corrected_dH_rot_max"] < DRIFT_LIMIT)
    out["pass_b_rate"] = bool(out["complete"] and abs(out["Omega_rel_err"]) < RATE_LIMIT)
    return out


def gate_a_b(summary) -> bool:
    return bool(summary["pass_a"] and summary["pass_b_rate"])


# =================================================================================================
# g. condition (c) and the decomposition of the raw monitor
# =================================================================================================
def monitor_growth(run, s):
    cfg = run["config"]
    t, T, turns = np.array(s["t"]), cfg["T"], cfg["turns"]
    amps = {f"harm_m{k}": np.hypot(s[f"h{k}_re"], s[f"h{k}_im"]) for k in range(1, 5)}
    amps.update({f"harm_zodd_m{k}": np.hypot(s[f"hz{k}_re"], s[f"hz{k}_im"]) for k in range(2, 5)})
    amps["tilt"] = np.hypot(s["tilt_x"], s["tilt_y"])
    amps["zasym"] = np.abs(s["zasym"])
    amps["shape_own"] = np.array(s["shape"])
    amps[RAW_MONITOR] = np.array(s["shape_eq"])
    out = {name: growth(t, amp, T, turns) for name, amp in amps.items()}
    return out


def displacement_fit(t, a, T):
    """Straight-line fit a(t) = a0 + v t of a three-component displacement over the whole run."""
    fits = [linear_fit(t, a[:, i]) for i in range(3)]
    v, a0 = np.array([f[0] for f in fits]), np.array([f[1] for f in fits])
    line = a0[None, :] + t[:, None] * v[None, :]
    first = t < 0.5 * T
    v1 = np.array([linear_fit(t[first], a[first, i])[0] for i in range(3)])
    v2 = np.array([linear_fit(t[~first], a[~first, i])[0] for i in range(3)])
    speed = float(np.linalg.norm(v))
    resid = vector_rms(a - line)
    final, accumulated = float(np.linalg.norm(a[-1])), float(np.linalg.norm(a[-1] - a[0]))
    return {
        "velocity": [float(x) for x in v], "speed": speed, "intercept": [float(x) for x in a0],
        "initial": [float(x) for x in a[0]], "final": [float(x) for x in a[-1]],
        "final_norm": final, "accumulated_norm": accumulated,
        "rms_residual": resid,
        "rms_residual_over_final_norm": resid / final,
        "rms_residual_over_accumulated_norm": resid / accumulated,
        "speed_first_half": float(np.linalg.norm(v1)), "speed_second_half": float(np.linalg.norm(v2)),
        "half_speed_rel_difference": abs(float(np.linalg.norm(v1)) - float(np.linalg.norm(v2))) / speed,
        "half_velocity_vector_rel_difference": float(np.linalg.norm(v1 - v2)) / speed,
    }, line


def linearity_ok(fit) -> bool:
    return bool(max(fit["rms_residual_over_final_norm"], fit["rms_residual_over_accumulated_norm"])
                < DISPLACEMENT_RESIDUAL_LIMIT
                and max(fit["half_speed_rel_difference"], fit["half_velocity_vector_rel_difference"])
                < DISPLACEMENT_HALVES_LIMIT)


def decomposition(run, s):
    """raw^2 = perp^2 + a.G.a: the deviation from the phase-aligned unseeded rotor, its part along the
    three translation generators (fitted displacement a, Gram matrix G) and the Gram-projected rest."""
    cfg = run["config"]
    t, T, turns = np.array(s["t"]), cfg["T"], cfg["turns"]
    gram = np.array(cfg["translation_gram_over_vacnorm2"])
    raw, perp = np.array(s["dev_raw"]), np.array(s["dev_perp"])
    a = np.stack([s["tr_ax"], s["tr_ay"], s["tr_az"]], axis=1)
    cen = np.stack([s["cx"], s["cy"], s["cz"]], axis=1)
    along2 = np.einsum("ti,ij,tj->t", a, gram, a)
    along = np.sqrt(along2)                                   # translation part, from the fitted displacement
    fit, line = displacement_fit(t, a, T)
    cfit, _ = displacement_fit(t, cen, T)
    model = np.sqrt(np.einsum("ti,ij,tj->t", line, gram, line))  # constant-velocity displacement alone
    rebuilt = np.sqrt(perp**2 + model**2)                     # measured projected part + constant-velocity model
    fit["centroid_velocity"] = cfit["velocity"]
    fit["velocity_minus_centroid_velocity_rel"] = float(
        np.linalg.norm(np.array(fit["velocity"]) - np.array(cfit["velocity"]))) / fit["speed"]
    g = {name: growth(t, y, T, turns) for name, y in (("raw", raw), ("projected", perp), ("translation", along),
                                                      ("constant_velocity_model", model),
                                                      ("projected_plus_constant_velocity_model", rebuilt))}
    g["centroid_norm"] = growth(t, np.linalg.norm(cen, axis=1), T, turns)
    raw_turns, model_turns = g["raw"]["per_turn_rms"], g["constant_velocity_model"]["per_turn_rms"]
    k0 = int(np.argmin(raw_turns))                            # turn with the smallest raw deviation
    ms = lambda turns_, i: turns_[i] ** 2
    share = lambda turns_: (ms(turns_, 7) - ms(turns_, k0)) / (ms(raw_turns, 7) - ms(raw_turns, k0))
    rebuilt_turns = g["projected_plus_constant_velocity_model"]["per_turn_rms"]
    return {
        "reference": cfg["translation_reference"],
        "gram_over_vacnorm2_diagonal": [float(gram[i, i]) for i in range(3)],
        "growth": g,
        "raw_minus_shape_vs_equilibrium_max": float(np.max(np.abs(raw - np.array(s["shape_eq"])))),
        "projected_minus_recorded_pythagoras_max": float(np.max(np.abs(perp - np.array(s["dev_perp_pythagoras"])))),
        "projected_minus_sqrt_raw2_minus_aGa_max": float(np.max(np.abs(
            perp - np.sqrt(np.maximum(raw**2 - along2, 0.0))))),
        "projected_decreases_every_turn": decreases_every_turn(g["projected"]["per_turn_rms"]),
        "raw_decreases_every_turn": decreases_every_turn(raw_turns),
        "displacement": fit,
        "last_turn_translation_over_raw": g["translation"]["per_turn_rms"][7] / raw_turns[7],
        "turn_of_smallest_raw": k0 + 1,
        "share_of_mean_square_raw_growth_measured_translation": share(g["translation"]["per_turn_rms"]),
        "share_of_mean_square_raw_growth_constant_velocity_model": share(model_turns),
        "share_of_mean_square_raw_growth_projected": share(g["projected"]["per_turn_rms"]),
        "rebuilt_over_raw_per_turn_rms": [rebuilt_turns[i] / raw_turns[i] for i in range(8)],
        "rebuilt_per_turn_rms_max_rel_difference": max(abs(rebuilt_turns[i] / raw_turns[i] - 1.0) for i in range(8)),
    }


# =================================================================================================
# b, e. Stage 1
# =================================================================================================
def compare_entry(replayed, recorded):
    """Every leaf of a recorded Stage 1 entry against the CPU replay."""
    new, worst, worst_key, n_float, cg_diff, other = dict(leaves(replayed)), 0.0, None, 0, 0, []
    for key, old in leaves(recorded):
        if key == "/seconds" or key.startswith("/sponge_par"):
            continue  # wall time; the sponge parameters are an argument of the replay
        if key not in new:
            other.append(f"missing {key}")
        elif "cg_iters" in key:
            cg_diff = max(cg_diff, abs(int(new[key]) - int(old)))
        elif isinstance(old, (bool, str)) or old is None or isinstance(old, int):
            if new[key] != old:
                other.append(f"{key}: {new[key]!r} != {old!r}")
        else:
            n_float += 1
            diff = abs(float(new[key]) - old) / max(1.0, abs(old))
            if not diff <= worst:
                worst, worst_key = diff, key
    return {"float_leaves": n_float, "max_difference": worst, "worst_key": worst_key,
            "max_cg_iteration_count_difference": cg_diff, "other_differences": other}


def find_entry(entries, N, beta):
    hits = [e for e in entries if e["grid"]["N"] == N and abs(e["grid"]["beta"] - beta) < 1e-12]
    if len(hits) != 1:
        raise RuntimeError(f"Stage 1 entry N={N} beta={beta}: {len(hits)} matches")
    return hits[0]


def stage1_errors(rec, ref, m_static):
    rot = ref["E"] - m_static
    return {"B": rec["B"] - 1.0, "Q": (rec["Q"] - ref["J"]) / ref["J"], "H": (rec["H"] - ref["E"]) / rot,
            "Qtor": (rec["Q_tor"] - ref["Omega"] * ref["Ltor"]) / (ref["Omega"] * ref["Ltor"])}


def stage1_flags(p, ref, m_static, targets):
    err, st = stage1_errors(p, ref, m_static), p["stationarity"]
    return {"B": abs(err["B"]) < targets["B"], "Q": abs(err["Q"]) < targets["Q"],
            "H": abs(err["H"]) < targets["H_rot"], "Qtor": abs(err["Qtor"]) < targets["Qtor"],
            "vector_stationarity": bool(st["E_t"] < VECTOR_STATIONARITY_GATE and st["w_t"] < VECTOR_STATIONARITY_GATE)}


# =================================================================================================
# s. the two tests of the review, with code written here on the script's grid operators
# =================================================================================================
def curl(ops, w):
    d = [ops.D(w, axis) for axis in range(3)]  # d[axis][component]
    return np.stack((d[1][2] - d[2][1], d[2][0] - d[0][2], d[0][1] - d[1][0]))


def review_tests(run3d):
    """Vacuum u, v = w = 0, E = (cos x, 0, 0), unit damping on the 21^3 box of side 2 pi (review item 1);
    Proca inverse of the longitudinal source (cos x, 0, 0) (review item 2)."""
    ops = run3d.Ops(np, 21, 2.0 * math.pi / 21, 0.0)
    mv2 = run3d.MV2
    cosx = np.cos(ops.x[0] + 0.0 * ops.x[1] + 0.0 * ops.x[2])
    # Gauss with vanishing baryon density: w0 = -D.E / m_V^2; H_E = int (E.E + m_V^2 w0^2) / 2, so under
    # E_t = -E the energy falls at the rate int (E.E + (D.E)^2 / m_V^2) = int E.(E + D w0) after one
    # integration by parts (D is skew in the weighted sum).
    div_e = ops.D(cosx, 0)
    w0 = -div_e / mv2
    grad_w0_x = ops.D(w0, 0)
    item1 = {
        "minus_dH_dt": ops.wsum(cosx * cosx + div_e * div_e / mv2),
        "absorbed_corrected_integrand": ops.wsum(cosx * (cosx + grad_w0_x)),
        "absorbed_v1_integrand": ops.wsum(cosx * cosx),
        "analytic_corrected": (4.0 / 3.0) * (2.0 * math.pi) ** 3 / 2.0,
        "analytic_v1_integrand": (2.0 * math.pi) ** 3 / 2.0,
    }
    source = np.zeros((3, 21, 21, 21))
    source[0] = cosx
    item2 = {}
    for sign, tag, exact in ((-1.0, "corrected", 1.0 / 3.0), (1.0, "v1_sign", 1.0 / 6.0)):
        w, _ = run3d.proca_inverse(ops, source, sign)
        applied = curl(ops, curl(ops, w)) + mv2 * w       # (D x D x + m_V^2) w with the curl written here
        expected = np.zeros_like(w)
        expected[0] = exact * cosx                         # longitudinal: D x w = 0, so w = s / m_V^2 = cos x / 3
        item2[tag] = {"residual": float(np.abs(applied - source).max()),
                      "w_minus_cosx_times": exact, "w_difference": float(np.abs(w - expected).max())}
    return item1, item2


# =================================================================================================
def main() -> int:
    t0 = time.perf_counter()
    timing = {}
    missing = [label for label, path in FILES.items() if not path.is_file()]
    if missing:
        raise SystemExit("verify_p271_evolution.py needs run_p271_3d_gpu.py, evolution.json, evolution_monitors.json "
                         "and p271_lower.npz beside it and ../0001/p271_upper.npz (the repository runner copies "
                         f"the whole proposals/ tree). Missing: {missing}")
    rec = json.loads(FILES["evolution.json"].read_text(encoding="utf-8"))
    mon = json.loads(FILES["evolution_monitors.json"].read_text(encoding="utf-8"))
    run3d = load_run_script()
    reference, m_static = rec["model"]["reference"], rec["model"]["M_static"]
    targets = rec["stage1_targets"]
    runs, summaries, pf = rec["runs"], rec["summaries"], rec["pass_fail"]
    series = {name: {**runs[name]["series"], **mon["runs"][name]["series"]} for name in runs}

    # ------------------------------------------------------------------------------------------ a
    digests = {label: sha256(path) for label, path in FILES.items()}
    for label in FILES:
        require("checks", f"a_sha256_{label}", digests[label] == SHA256[label], digests[label], SHA256[label])
    cited = {"script.sha256": rec["script"]["sha256"], "self_tests.gpu": rec["self_tests"]["gpu"]["script_sha256"],
             "self_tests.cpu": rec["self_tests"]["cpu"]["script_sha256"],
             "evolution_monitors.json": mon["script"]}
    cited.update({f"script.sha256_recorded_by_each_output.{k}": v
                  for k, v in rec["script"]["sha256_recorded_by_each_output"].items()})
    cited.update({f"stage1.{b}": rec["stage1"][b]["script_sha256"] for b in ("upper", "lower")})
    cited.update({f"runs.{k}.config": r["config"]["script_sha256"] for k, r in runs.items()})
    cited.update({f"supplementary.{k}.config": r["config"]["script_sha256"] for k, r in rec["supplementary"].items()})
    cited.update({f"notes.prefreeze_vector_stationarity.{b}": v["script_sha256"]
                  for b, v in rec["notes"]["prefreeze_vector_stationarity"].items()})
    cited["SCRIPT_SHA256 computed by the imported script from its own file"] = run3d.SCRIPT_SHA256
    differing = sorted(k for k, v in cited.items() if v != digests["run_p271_3d_gpu.py"])
    require("checks", "a_every_script_sha256_cited_by_the_receipt_is_the_file_in_this_attempt",
            not differing and pf["one_script_version"] is True, {"citations": len(cited), "differing": differing},
            digests["run_p271_3d_gpu.py"],
            note="recorded under the script's original name " + rec["script"]["name"] + "; self-tests, Stage 1, "
            "runs, supplementary runs, prefreeze values and the script's own hash of its file")
    for branch, label in PROFILE_FILE.items():
        recorded = {rec["stage1"][branch]["npz_sha256"]} | {
            r["config"]["npz_sha256"] for r in list(runs.values()) + list(rec["supplementary"].values())
            if r["config"]["branch"] == branch}
        require("checks", f"a_{branch}_profile_sha256_as_recorded_in_stage1_and_runs", recorded == {digests[label]},
                sorted(recorded), digests[label])
    full = rec["reduction"]["full_file"]
    require("checks", "a_full_receipt_sha256_recorded", full["sha256"] == SHA256["full evolution.json"]
            and full["bytes"] == FULL_BYTES and mon["full_file"] == full, full["sha256"], SHA256["full evolution.json"],
            note="SHA-256 and size of the 4.1 MB file the two receipt files were split from; that file is not in "
            "the repository")
    sizes = {label: FILES[label].stat().st_size for label in ("evolution.json", "evolution_monitors.json")}
    require("checks", "a_receipt_files_below_1MB", max(sizes.values()) < MAX_FILE_BYTES, sizes, MAX_FILE_BYTES)
    lengths_ok = all(len(col) == len(series[name]["t"]) for name in runs for col in series[name].values()) and all(
        mon["runs"][name]["n_samples"] == len(runs[name]["series"]["t"]) == summaries[name]["n_samples"]
        for name in runs)
    require("checks", "a_series_lengths_consistent_between_the_two_receipt_files", lengths_ok,
            {name: len(series[name]["t"]) for name in runs})
    script_reference = json.loads(json.dumps(run3d._clean(run3d.REF)))
    require("checks", "a_reference_scalars_targets_and_gate_match_run_script",
            script_reference == reference and run3d.M_STATIC == m_static and dict(run3d.TARGETS) == targets
            and run3d.VEC_GATE == VECTOR_STATIONARITY_GATE == rec["vector_stationarity_gate"],
            note="REF, M_STATIC, TARGETS, VEC_GATE of run_p271_3d_gpu.py against model.reference, M_static, "
            "stage1_targets, vector_stationarity_gate and the gate fixed in this file")
    profiles = {branch: run3d.Profile(str(FILES[label]), branch) for branch, label in PROFILE_FILE.items()}
    for branch, prof in profiles.items():
        worst = max(abs(x) for x in prof.scalar_check.values())
        require("checks", f"a_{branch}_profile_scalars_vs_reference", worst <= 5e-9, worst, 0.0, 5e-9,
                note="Omega, J, E stored in the profile against the reference values")
    timing["a_integrity"] = time.perf_counter() - t0

    # ------------------------------------------------------------------------------------------ s
    t = time.perf_counter()
    st_new = json.loads(json.dumps(run3d._clean(run3d.selftest(np))))
    st_compare = {}
    for backend in ("cpu", "gpu"):
        old = rec["self_tests"][backend]["selftest"]
        new_leaves, worst, worst_key, n, other = dict(leaves(st_new)), 0.0, None, 0, []
        for key, value in leaves(old):
            if key == "/kernel_vs_array":
                continue  # GPU only: element-wise kernels against array code
            if key not in new_leaves:
                other.append(f"missing {key}")
            elif isinstance(value, bool):
                if new_leaves[key] != value:
                    other.append(f"{key}: {new_leaves[key]!r} != {value!r}")
            else:
                n += 1
                d = abs(float(new_leaves[key]) - value) / max(1.0, abs(value))
                if not d <= worst:
                    worst, worst_key = d, key
        st_compare[backend] = {"numbers": n, "max_difference": worst, "worst_key": worst_key, "other": other}
        require("checks", f"s_selftest_replay_vs_recorded_{backend}", worst <= SELFTEST_REPLAY_TOL and not other,
                worst, 0.0, SELFTEST_REPLAY_TOL, note=f"{n} numbers, |new - old| / max(1, |old|); worst {worst_key}"
                + ("; kernel_vs_array is GPU only and is not replayed" if backend == "gpu" else ""))
    require("checks", "s_selftest_flags", st_new["pass"] is True and st_new["pass_review_items"] is True
            and all(rec["self_tests"][b]["selftest"][k] is True for b in ("cpu", "gpu")
                    for k in ("pass", "pass_review_items")) and pf["self_tests"] == {"gpu": True, "cpu": True},
            note="`pass` and `pass_review_items` of the replay here, of the recorded CPU and GPU self-tests, and "
            "pass_fail.self_tests")
    close("checks", "s_review1_vacuum_minus_dHdt_by_central_difference", st_new["review1_vacuum_minus_dHdt_fd"],
          VACUUM_ABSORBED_POWER, VACUUM_TOL, note="script self-test replayed: -dH/dt of the damped vacuum state")
    close("checks", "s_review1_vacuum_absorbed_power_corrected_integrand", st_new["review1_vacuum_P_absorbed"],
          VACUUM_ABSORBED_POWER, VACUUM_TOL, note="script self-test replayed: int gamma [v.v + E.(E + D w0)]")
    close("controls", "s_review1_vacuum_v1_integrand_misses_the_energy_rate", st_new["review1_vacuum_P_v1_integrand"],
          VACUUM_V1_INTEGRAND, VACUUM_TOL, note="mutation control: int gamma (v.v + E.E) is 3/4 of -dH/dt")
    require("checks", "s_damped_energy_identity", st_new["damped_energy_identity_err_over_P"] < 1e-6,
            st_new["damped_energy_identity_err_over_P"], 0.0, 1e-6,
            note="non-trivial state with the sponge over the fields: |dH/dt + P_absorbed - defect rate| / P")
    require("controls", "s_damped_energy_identity_fails_with_v1_integrand",
            st_new["damped_energy_identity_err_v1_integrand_over_P"] > 1e-3,
            st_new["damped_energy_identity_err_v1_integrand_over_P"], note="mutation control, must exceed 1e-3")
    require("checks", "s_damped_charge_identity", st_new["damped_charge_identity_err_over_Qabs"] < 1e-6,
            st_new["damped_charge_identity_err_over_Qabs"], 0.0, 1e-6)
    require("checks", "s_damped_time_integrated_identity", st_new["damped_time_identity_rel_finest"] < 1e-5
            and all(3.5 < o < 6.5 for o in st_new["damped_time_identity_order"]),
            {"rel_finest": st_new["damped_time_identity_rel_finest"], "orders": st_new["damped_time_identity_order"]},
            note="H(T) + E_abs - H(0) - defect integral - projection jumps -> 0 at the Runge-Kutta order")
    require("controls", "s_damped_time_integrated_identity_fails_with_v1_integrand",
            st_new["damped_time_identity_v1_integrand_rel_finest"] > 1e-3,
            st_new["damped_time_identity_v1_integrand_rel_finest"], note="mutation control, must exceed 1e-3")
    require("checks", "s_review2_proca_inverse_corrected_sign",
            st_new["review2_cosx_residual_corrected"] < PROCA_CORRECT_RESIDUAL_LIMIT
            and st_new["proca_inverse_stretched_rel_residual_corrected"] < 1e-8,
            {"cos_x": st_new["review2_cosx_residual_corrected"],
             "stretched_grid_generic_source": st_new["proca_inverse_stretched_rel_residual_corrected"]},
            0.0, PROCA_CORRECT_RESIDUAL_LIMIT, note="script self-test replayed: max |A w - s|")
    require("controls", "s_review2_proca_inverse_v1_sign_exposed",
            abs(st_new["review2_cosx_residual_v1_sign_mutation"] - PROCA_WRONG_SIGN_RESIDUAL) < 1e-12
            and st_new["proca_inverse_stretched_rel_residual_v1_sign_mutation"] > 1e-3,
            {"cos_x": st_new["review2_cosx_residual_v1_sign_mutation"],
             "stretched_grid_generic_source": st_new["proca_inverse_stretched_rel_residual_v1_sign_mutation"]},
            PROCA_WRONG_SIGN_RESIDUAL, 1e-12, note="mutation control: the version-1 sign")
    require("checks", "s_translation_projection_selftest", st_new["translation_fit_rel_err"] < 0.05
            and st_new["translation_perp_over_raw"] < 0.1 and st_new["translation_direct_minus_pythagoras"] < 1e-9,
            {k: st_new[k] for k in ("translation_fit_rel_err", "translation_perp_over_raw",
                                    "translation_direct_minus_pythagoras")},
            note="a known displacement of 0.02 of a localized field: recovered to 0.3 %, projected rest 1 % of raw")
    item1, item2 = review_tests(run3d)
    close("checks", "s_own_code_vacuum_minus_dHdt", item1["minus_dH_dt"], VACUUM_ABSORBED_POWER, VACUUM_TOL,
          note="written here from H_E = int (E.E + (D.E)^2 / m_V^2) / 2, using only the script's D and weights")
    close("checks", "s_own_code_vacuum_absorbed_power_corrected_integrand", item1["absorbed_corrected_integrand"],
          VACUUM_ABSORBED_POWER, VACUUM_TOL)
    close("checks", "s_own_code_vacuum_equals_analytic_value", item1["absorbed_corrected_integrand"],
          item1["analytic_corrected"], 1e-9, note="(4/3) (2 pi)^3 / 2")
    close("controls", "s_own_code_vacuum_v1_integrand", item1["absorbed_v1_integrand"], VACUUM_V1_INTEGRAND,
          VACUUM_TOL, note="mutation control: (2 pi)^3 / 2, three quarters of the energy rate")
    close("controls", "s_own_code_v1_integrand_over_energy_rate", item1["absorbed_v1_integrand"] / item1["minus_dH_dt"],
          0.75, 1e-12, note="mutation control: the version-1 integrand misses a quarter of the absorbed energy here")
    require("checks", "s_own_code_proca_inverse_corrected_sign",
            item2["corrected"]["residual"] < PROCA_CORRECT_RESIDUAL_LIMIT
            and item2["corrected"]["w_difference"] < PROCA_CORRECT_RESIDUAL_LIMIT, item2["corrected"], 0.0,
            PROCA_CORRECT_RESIDUAL_LIMIT, note="curl-curl written here; exact solution w = (cos x / 3, 0, 0)")
    require("controls", "s_own_code_proca_inverse_v1_sign_residual_one_half",
            abs(item2["v1_sign"]["residual"] - PROCA_WRONG_SIGN_RESIDUAL) < 1e-12
            and item2["v1_sign"]["w_difference"] < 1e-12, item2["v1_sign"], PROCA_WRONG_SIGN_RESIDUAL, 1e-12,
            note="mutation control: the version-1 sign returns w = (cos x / 6, 0, 0)")
    self_tests = {"replayed": st_new, "replay_vs_recorded": st_compare, "review_item_1_own_code": item1,
                  "review_item_2_own_code": item2}
    timing["s_self_tests"] = time.perf_counter() - t

    # ------------------------------------------------------------------------------------------ b
    t = time.perf_counter()
    replay_out = {}
    for branch, prof in profiles.items():
        rows = []
        for N, h_min, beta in COARSE_GRIDS:
            recorded = find_entry(rec["stage1"][branch]["entries"], N, beta)
            tag = f"{branch}_N{N}"
            close("checks", f"b_{tag}_grid_is_the_recorded_one", recorded["grid"]["h_min"], h_min, 0.0)
            entry = json.loads(json.dumps(run3d._clean(
                run3d.stage1_entry(np, prof, N, h_min, beta, resid=True, sponge_par=tuple(recorded["sponge_par"])))))
            cmp = compare_entry(entry, recorded)
            require("checks", f"b_{tag}_replay_vs_recorded", cmp["max_difference"] <= REPLAY_TOL
                    and not cmp["other_differences"], cmp["max_difference"], 0.0, REPLAY_TOL,
                    note=f"{cmp['float_leaves']} recorded floats, |new - old| / max(1, |old|); worst {cmp['worst_key']}")
            require("controls", f"b_{tag}_cg_iteration_counts", cmp["max_cg_iteration_count_difference"] <= 2,
                    cmp["max_cg_iteration_count_difference"], 0, 2,
                    note="integer iteration counts of the conjugate-gradient solves, CPU against GPU; not a float")
            prod = entry["production"]
            rev, stat = prod["reversal"], prod["stationarity"]
            require("checks", f"b_{tag}_vector_stationarity", stat["E_t"] < VECTOR_STATIONARITY_GATE
                    and stat["w_t"] < VECTOR_STATIONARITY_GATE, {"E_t": stat["E_t"], "w_t": stat["w_t"]}, 0.0,
                    VECTOR_STATIONARITY_GATE, note="recomputed here on CPU: the Proca field built by the exact "
                    "discrete inverse is stationary on any grid, also where the pion field is not resolved")
            require("checks", f"b_{tag}_reversal_H_unchanged_exactly", rev["dH_rel"] == 0.0, rev["dH_rel"], 0.0, 0.0,
                    note="H after reversing the spatial Proca field, relative change; H is even in it")
            close("checks", f"b_{tag}_reversal_dQ_equals_minus_2_Q_tor", rev["dQ"], -2.0 * prod["Q_tor"], 1e-12,
                  note="exact on the grid: the toroidal charge is odd under the reversal")
            rows.append({
                "grid": {"N": N, "h_min": h_min, "beta": beta}, "comparison": cmp,
                "replayed": {k: prod[k] for k in ("B", "Q", "Q_tor", "H", "errB", "errQ", "errH_rot", "errQtor")},
                "stationarity": stat, "reversal": rev,
                "magnetic_force_mutations": {
                    "stationarity_residual": stat["pion"], "sign_flipped": prod["stationarity_mag_flip"],
                    "dropped": prod["stationarity_mag_drop"],
                    "note": "the unmutated pion residual on this grid is discretization error of order one, so "
                            "this mutation is exposed on the production grid (section e), not here",
                },
            })
        replay_out[branch] = rows
    # mutation control of the vector-stationarity gate: the version-1 sign in the Proca inverse
    wrong_sign = {}
    original_inverse = run3d.proca_inverse
    run3d.proca_inverse = lambda ops, s, sign=-1.0: original_inverse(ops, s, 1.0)
    try:
        for branch, prof in profiles.items():
            N, h_min, beta = COARSE_GRIDS[0]
            ops = run3d.Ops(np, N, h_min, beta)
            state, _ = run3d.make_initial(ops, prof, apply_filter=False)
            stat = run3d.stationarity(ops, state, prof.Omega)
            wrong_sign[branch] = {"grid": {"N": N, "h_min": h_min, "beta": beta}, "E_t": stat["E_t"], "w_t": stat["w_t"],
                                  "E_t_corrected_sign": replay_out[branch][0]["stationarity"]["E_t"]}
            del state, ops
    finally:
        run3d.proca_inverse = original_inverse
    for branch, w in wrong_sign.items():
        require("controls", f"b_{branch}_vector_stationarity_gate_rejects_v1_proca_sign",
                w["E_t"] > 1e3 * VECTOR_STATIONARITY_GATE, w["E_t"], None, VECTOR_STATIONARITY_GATE,
                note=f"Stage 1 state rebuilt here with the version-1 sign on N = {w['grid']['N']}: E_t against "
                f"{w['E_t_corrected_sign']:.1e} with the corrected sign")
    v1_recorded = rec["notes"]["review_item_2_proca_inverse_sign"]["vector_stationarity_E_t_production_grid"]
    require("controls", "b_vector_stationarity_gate_rejects_recorded_v1_production_values",
            min(v1_recorded["v1_upper"], v1_recorded["v1_lower"]) > 1e3 * VECTOR_STATIONARITY_GATE, v1_recorded, None,
            VECTOR_STATIONARITY_GATE, note="E_t of the version-1 runs on the production grid, as recorded in notes")
    timing["b_stage1_replay"] = time.perf_counter() - t

    # ------------------------------------------------------------------------------------------ e
    t = time.perf_counter()
    tables = {}
    recomputed_flags, recorded_flags = [], []
    for branch in ("upper", "lower"):
        ref = reference[branch]
        entries = rec["stage1"][branch]["entries"]
        for e in entries:
            p = e["production"]
            flags = stage1_flags(p, ref, m_static, targets)
            recomputed_flags.append(all(flags.values()))
            recorded_flags.append(p["pass_all"])
            if flags != p["pass"]:
                FAILURES.append(f"stage1 {branch} N={e['grid']['N']}: recomputed gate flags differ from the record")
        out = {}
        for name, label, (N, beta) in (("production_N135", "production", (135, 4.0)),
                                       ("refined_N165", "refined", (165, 3.737))):
            p = find_entry(entries, N, beta)["production"]
            err, st = stage1_errors(p, ref, m_static), p["stationarity"]
            for key, recorded_key, target_key in (("B", "errB", "B"), ("Q", "errQ", "Q"), ("H", "errH_rot", "H_rot"),
                                                  ("Qtor", "errQtor", "Qtor")):
                close("checks", f"e_{branch}_{name}_{key}_error_vs_recorded", err[key], p[recorded_key], 1e-12)
                require("checks", f"e_{branch}_{name}_{key}_within_target", abs(err[key]) < targets[target_key],
                        err[key], 0.0, targets[target_key])
            for key in ("E_t", "w_t"):
                require("checks", f"e_{branch}_{name}_vector_stationarity_{key}", st[key] < VECTOR_STATIONARITY_GATE,
                        st[key], 0.0, VECTOR_STATIONARITY_GATE, note="recorded table (GPU); relative L2 residual of "
                        "the " + ("Ampere" if key == "E_t" else "w_t = -(E + D w0)") + " equation on the rotor")
            recorded_pass = pf["stage1"][f"{branch} {label}"]
            require("checks", f"e_{branch}_{name}_gate_flags_as_recorded",
                    stage1_flags(p, ref, m_static, targets) == {k: recorded_pass[k] for k in p["pass"]}
                    and recorded_pass["pass_all"] is True and p["pass_all"] is True, recorded_pass)
            stat = st["pion"]
            require("controls", f"e_{branch}_{name}_magnetic_force_mutations_exposed",
                    min(p["stationarity_mag_flip"], p["stationarity_mag_drop"]) > MUTATION_RESIDUAL_FACTOR * stat,
                    {"unmutated": stat, "sign_flipped": p["stationarity_mag_flip"], "dropped": p["stationarity_mag_drop"]},
                    note=f"pion stationarity residual with the magnetic force flipped or dropped exceeds "
                    f"{MUTATION_RESIDUAL_FACTOR:g} x the unmutated one (recorded table)")
            require("checks", f"e_{branch}_{name}_reversal_H_unchanged_exactly", p["reversal"]["dH_rel"] == 0.0,
                    p["reversal"]["dH_rel"], 0.0, 0.0)
            close("checks", f"e_{branch}_{name}_reversal_dQ_over_minus_2_Omega_Lambda_tor",
                  p["reversal"]["dQ"] / (-2.0 * ref["Omega"] * ref["Ltor"]), 1.0, REVERSAL_DQ_TOL)
            out[name] = {"grid": {k: find_entry(entries, N, beta)["grid"][k] for k in ("N", "h_min", "beta")},
                         "errors": err, "vector_stationarity": {"E_t": st["E_t"], "w_t": st["w_t"]},
                         "pion_stationarity": stat, "mag_flip": p["stationarity_mag_flip"],
                         "mag_drop": p["stationarity_mag_drop"], "continuity_defect": p["cont_rel"],
                         "reversal_dQ_ratio": p["reversal"]["dQ"] / (-2.0 * ref["Omega"] * ref["Ltor"])}
        ladder = [find_entry(entries, N, 4.0)["production"] for N in (81, 105, 135)]
        errs = [stage1_errors(p, ref, m_static) for p in ladder]
        sequence = {key: [abs(e[key]) for e in errs] for key in ("B", "Q", "H", "Qtor")}
        sequence["continuity_defect"] = [p["cont_rel"] for p in ladder]
        sequence["stationarity"] = [p["stationarity"]["pion"] for p in ladder]
        steps = {key: {"81->105": seq[1] < seq[0], "105->135": seq[2] < seq[1], "81->135": seq[2] < seq[0]}
                 for key, seq in sequence.items()}
        out["refinement_N81_N105_N135_stretched"] = {"abs_errors": sequence, "improves": steps}
        for key, seq in sequence.items():
            require("checks", f"e_{branch}_refinement_{key}_N135_better_than_N81", seq[2] < seq[0],
                    [seq[0], seq[2]], note="|error| at N = 81 and at N = 135, stretched grid")
        tables[branch] = out
    non_monotone = {(branch, key, step) for branch in tables
                    for key, st in tables[branch]["refinement_N81_N105_N135_stretched"]["improves"].items()
                    for step in ("81->105", "105->135") if not st[step]}
    require("checks", "e_refinement_non_monotone_steps_are_the_three_recorded", non_monotone == NON_MONOTONE_AS_RECORDED,
            sorted(map(list, non_monotone)), sorted(map(list, NON_MONOTONE_AS_RECORDED)),
            note="24 single refinement steps (2 branches, 6 quantities, 2 steps); 21 improve. The three that do not "
            "are errors far below their targets: upper |B-1| 6.0e-6 -> 1.1e-5 (target 1e-3), upper |dQ|/J "
            "1.6e-5 -> 1.9e-5 (target 2e-3), lower |dH|/(E-M) 3.1e-5 -> 4.9e-5 (target 1e-2)")
    stage1_exceptions = []
    for branch, key, step in sorted(non_monotone):
        seq = tables[branch]["refinement_N81_N105_N135_stretched"]["abs_errors"][key]
        target = targets["H_rot" if key == "H" else key] if key in ("B", "Q", "H", "Qtor") else None
        pair = seq[:2] if step == "81->105" else seq[1:]
        stage1_exceptions.append({"branch": branch, "quantity": key, "step": step, "abs_error": pair,
                                  "target": target, "target_over_larger_error": None if target is None
                                  else target / max(pair)})
    require("controls", "e_recomputed_gate_flags_equal_recorded_for_all_entries",
            recomputed_flags == recorded_flags and not all(recomputed_flags),
            {"entries": len(recomputed_flags), "failing_the_gates": recomputed_flags.count(False)},
            note="the gate is not vacuous: the coarse entries fail it, here and in the record")
    prefreeze = rec["notes"]["prefreeze_vector_stationarity"]
    prefreeze_max, prefreeze_equal = 0.0, True
    for branch in ("upper", "lower"):
        for row in prefreeze[branch]["entries"]:
            st = [e for e in rec["stage1"][branch]["entries"] if e["grid"]["N"] == row["N"]
                  and e["grid"]["h_min"] == row["h_min"]][0]["production"]["stationarity"]
            prefreeze_equal = prefreeze_equal and st["E_t"] == row["E_t"] and st["w_t"] == row["w_t"]
            prefreeze_max = max(prefreeze_max, row["E_t"], row["w_t"])
    require("checks", "e_vector_stationarity_gate_was_set_from_prefreeze_values", prefreeze_equal
            and prefreeze_max < VECTOR_STATIONARITY_GATE, prefreeze_max, 0.0, VECTOR_STATIONARITY_GATE,
            note="the values measured with the frozen script before the recorded runs equal the recorded Stage 1 "
            f"values exactly; the largest is {VECTOR_STATIONARITY_GATE / prefreeze_max:.0f} times below the gate")
    timing["e_stage1_tables"] = time.perf_counter() - t

    # ------------------------------------------------------------------------------------------ c
    t = time.perf_counter()
    recomputed = {name: analyse_series(run, series[name], reference, m_static) for name, run in runs.items()}
    v1_integrand = {name: analyse_series(run, series[name], reference, m_static, absorbed="v1_integrand")
                    for name, run in runs.items()}
    no_absorbed = {name: analyse_series(run, series[name], reference, m_static, absorbed="dropped")
                   for name, run in runs.items()}
    run_out = {}
    compared = ("Omega_fit", "Omega_rel_err", "max_phase_err", "corrected_dQ_rel_max", "corrected_dQ_rel_final",
                "corrected_dH_rot_max", "corrected_dH_rot_final", "raw_dH_rot_final", "raw_dQ_rel_final",
                "absorbed_E_over_rot", "absorbed_Q_over_Q0", "max_B_err", "max_shape", "max_proj_norm", "max_proj_tan",
                "H0", "Q0")
    for name, new in recomputed.items():
        old, worst = summaries[name], Worst()
        for key in compared:
            worst.add(key, new[key], old[key])
        for key in ("absorbed_E_over_rot", "corrected_dH_rot_max", "corrected_dH_rot_final"):
            worst.add("v1_integrand." + key, v1_integrand[name][key], old["v1_integrand"][key])
        require("checks", f"c_{name}_summary_numbers_vs_recorded", worst.value <= RECORD_TOL, worst.value, 0.0,
                RECORD_TOL, note=f"{worst.n} numbers recomputed from the series, relative difference; worst {worst.key}")
        require("checks", f"c_{name}_flags_vs_recorded", all(new[key] == old[key] for key in (
            "complete", "pass_a", "pass_b_rate", "n_samples")), {k: new[k] for k in ("complete", "pass_a", "pass_b_rate")})
        require("controls", f"c_{name}_phase_stored_unwrapped", new["phase_already_unwrapped"],
                note="np.unwrap leaves the stored overlap phase unchanged")
        entry = {k: new[k] for k in compared + ("complete", "pass_a", "pass_b_rate")}
        entry["role"] = rec["roles"][name]
        entry["grid"] = {k: runs[name]["config"]["grid"][k] for k in ("N", "h_min", "beta")}
        entry["dt"], entry["nsteps"] = runs[name]["config"]["dt"], runs[name]["config"]["nsteps"]
        entry["v1_integrand"] = {k: v1_integrand[name][k] for k in (
            "absorbed_E_over_rot", "corrected_dH_rot_max", "corrected_dH_rot_final")}
        entry["absorbed_terms_dropped"] = {"dH_rot_max": no_absorbed[name]["corrected_dH_rot_max"],
                                           "dQ_rel_max": no_absorbed[name]["corrected_dQ_rel_max"]}
        entry["max_recomputed_vs_recorded_rel_difference"] = worst.value
        run_out[name] = entry

    conditions = {"a": {}, "b": {}, "c": {}, "d": {}}
    for name in ("r1", "r2", "r3", "r4", "r6"):
        new = recomputed[name]
        in_condition = name != "r6"
        require("checks", f"pass_a_{name}", new["pass_a"] and pf[name]["a"] is True,
                {"dQ_rel_max": new["corrected_dQ_rel_max"], "dH_rot_max": new["corrected_dH_rot_max"]}, 0.0,
                DRIFT_LIMIT, note="energy drift from H + E_abs with the corrected integrand"
                + ("" if in_condition else "; r6 is the refinement of r3, (a) is worded for runs 1-4"))
        require("checks", f"pass_b_rate_{name}", new["pass_b_rate"] and pf[name]["b_rate"] is True,
                new["Omega_rel_err"], 0.0, RATE_LIMIT)
        conditions["a"][name] = new["pass_a"]
        conditions["b"][name] = new["pass_b_rate"]
    e3, e6 = recomputed["r3"]["max_phase_err"], recomputed["r6"]["max_phase_err"]
    refinement = bool(e6 < e3 or (e3 < PHASE_LIMIT and e6 < PHASE_LIMIT))
    require("checks", "pass_b_refinement", refinement and pf["b_refinement"]["passed"] is True
            and pf["b_refinement"]["phase_err_r3"] == summaries["r3"]["max_phase_err"]
            and pf["b_refinement"]["phase_err_r6"] == summaries["r6"]["max_phase_err"],
            {"max_phase_err_r3": e3, "max_phase_err_r6": e6}, 0.0, PHASE_LIMIT,
            note="phase error smaller on r6 than on r3, or both below 0.02 rad; here both hold")
    conditions["b"]["refinement"] = {"max_phase_err_r3": e3, "max_phase_err_r6": e6, "smaller_on_r6": bool(e6 < e3),
                                     "both_below_0.02": bool(e3 < PHASE_LIMIT and e6 < PHASE_LIMIT),
                                     "passed": refinement}
    # corrected absorbed accounting against the version-1 integrand
    accounting = {}
    for name in runs:
        new, old_integrand = recomputed[name], v1_integrand[name]
        accounting[name] = {
            "energy_drift_corrected_integrand": new["corrected_dH_rot_max"],
            "energy_drift_v1_integrand": old_integrand["corrected_dH_rot_max"],
            "v1_over_corrected": old_integrand["corrected_dH_rot_max"] / new["corrected_dH_rot_max"],
            "absorbed_E_over_rot_corrected_integrand": new["absorbed_E_over_rot"],
            "absorbed_E_over_rot_v1_integrand": old_integrand["absorbed_E_over_rot"],
            "gate_a_with_v1_integrand": old_integrand["pass_a"],
        }
    for name in ("r3", "r4"):
        value, tol = ENERGY_DRIFT_CORRECTED[name]
        close("checks", f"c_{name}_energy_drift_corrected_integrand", recomputed[name]["corrected_dH_rot_max"], value, tol,
              note="max |H + E_abs - H(0)| / (E - M), integrand v.v + E.(E + D w0)")
        value, tol = ENERGY_DRIFT_V1_INTEGRAND[name]
        close("controls", f"c_{name}_energy_drift_v1_integrand", v1_integrand[name]["corrected_dH_rot_max"], value, tol,
              note="mutation control: the same with the series E_abs_v1_integrand (integrand v.v + E.E)")
    for name in SEEDED:
        require("controls", f"c_{name}_v1_integrand_drift_differs_from_corrected",
                accounting[name]["v1_over_corrected"] > V1_INTEGRAND_FACTOR, accounting[name]["v1_over_corrected"],
                None, V1_INTEGRAND_FACTOR, note="mutation control: the version-1 integrand leaves an energy drift "
                f"more than {V1_INTEGRAND_FACTOR:g} times the corrected one in the runs that radiate into the sponge")
    # projection defects, norm and tangent separately
    projection = {name: {"max_proj_norm": recomputed[name]["max_proj_norm"],
                         "max_proj_tan": recomputed[name]["max_proj_tan"]} for name in runs}
    tan_max = max(projection[name]["max_proj_tan"] for name in ("r1", "r2", "r3", "r4"))
    norm_max = max(projection[name]["max_proj_norm"] for name in ("r1", "r2", "r3", "r4"))
    close("checks", "c_tangent_projection_max_runs_1_to_4", tan_max, *TANGENT_PROJECTION_MAX_R1_R4,
          note="max |u.v| before the tangent projection; reported separately from the norm projection")
    require("checks", "c_norm_projection_max_runs_1_to_4_below_tangent", norm_max < tan_max,
            {"max_proj_norm": norm_max, "max_proj_tan": tan_max},
            note="max ||u| - 1| before renormalization; the tangent defect is the larger of the two in every run")
    projection["max_runs_1_to_4"] = {"max_proj_norm": norm_max, "max_proj_tan": tan_max}
    # (d)
    r1, r5, upper = recomputed["r1"], recomputed["r5"], reference["upper"]
    dh0 = (r5["H0"] - r1["H0"]) / r1["H0"]
    dq0, dq0_target = r5["Q0"] - r1["Q0"], -2.0 * upper["Omega"] * upper["Ltor"]
    require("checks", "pass_d_H0_equal", abs(dh0) < REVERSAL_H0_TOL and pf["d"]["H0_equal"] is True, dh0, 0.0,
            REVERSAL_H0_TOL, note="first stored H of r5 and of r1")
    require("checks", "pass_d_dQ0", abs(dq0 / dq0_target - 1.0) < REVERSAL_DQ_TOL and pf["d"]["dQ0_within_1pct"] is True
            and dq0 == pf["d"]["dQ0"], dq0, dq0_target, REVERSAL_DQ_TOL, note="relative tolerance; target "
            "-2 Omega Lambda_tor")
    require("checks", "pass_d_reversed_run_is_not_the_same_rotor", not gate_a_b(r5)
            and pf["d"]["passes_as_same_rotor"] is False and pf["d"]["passed"] is True,
            {"pass_a": r5["pass_a"], "pass_b_rate": r5["pass_b_rate"], "Omega_rel_err": r5["Omega_rel_err"],
             "corrected_dH_rot_max": r5["corrected_dH_rot_max"], "max_shape": r5["max_shape"],
             "max_phase_err": r5["max_phase_err"]},
            note="r5 (spatial Proca field reversed) must fail (a)-(b)")
    conditions["d"] = {"H0_rel_diff": dh0, "dQ0": dq0, "dQ0_target": dq0_target, "dQ0_over_target": dq0 / dq0_target,
                       "r5_pass_a": r5["pass_a"], "r5_pass_b_rate": r5["pass_b_rate"],
                       "r5_Omega_rel_err": r5["Omega_rel_err"], "passes_as_same_rotor": gate_a_b(r5),
                       "passed": bool(abs(dh0) < REVERSAL_H0_TOL and abs(dq0 / dq0_target - 1.0) < REVERSAL_DQ_TOL
                                      and not gate_a_b(r5))}
    timing["c_series"] = time.perf_counter() - t

    # ------------------------------------------------------------------------------------------ g
    t = time.perf_counter()
    monitors, decomp = {}, {}
    for name in SEEDED:
        old = summaries[name]
        g = monitor_growth(runs[name], series[name])
        worst, flags_equal = Worst(), True
        for monitor, new_g in g.items():
            old_g = old["growth"][monitor]
            worst.add(monitor + ".gamma_T8", new_g["gamma_T8"], old_g["gamma_T8"])
            worst.add(monitor + ".per_turn_rms", new_g["per_turn_rms"], old_g["per_turn_rms"])
            flags_equal = flags_equal and all(new_g[k] == old_g[k] for k in GROWTH_FLAGS)
        brief_ok = all(g[m]["passed"] for m in BRIEF_MONITORS)
        failed = [m for m, x in g.items() if not x["passed"]]
        require("checks", f"g_{name}_monitor_fits_vs_recorded", worst.value <= RECORD_TOL and flags_equal
                and brief_ok == old["pass_c_brief_monitors"] and failed == old["c_failed_monitors"],
                worst.value, 0.0, RECORD_TOL, note=f"{len(g)} monitored amplitudes: gamma T8 and per-turn rms "
                f"({worst.n} numbers, relative difference; worst {worst.key}) and the four flags of each")
        require("checks", f"pass_c_{name}_monitors_fixed_in_advance", brief_ok and pf[name]["c_brief_monitors"] is True,
                {m: g[m]["gamma_T8"] for m in BRIEF_MONITORS},
                note="each: |gamma| T8 < ln 2 on the last six turns, or below twice the first-two-turn envelope "
                "without monotone per-turn growth")
        monitors[name] = {"growth": {m: {k: x[k] for k in ("gamma_T8", "pass_rate", "pass_bounded", "passed")}
                                     for m, x in g.items()},
                          "pass_c_monitors_fixed_in_advance": brief_ok, "failed_monitors": failed,
                          "raw_monitor_per_turn_rms": g[RAW_MONITOR]["per_turn_rms"]}
        conditions["c"][name] = {"monitors_fixed_in_advance": brief_ok,
                                 "raw_monitor_shape_vs_equilibrium": g[RAW_MONITOR]["passed"],
                                 "all_monitors_including_raw": not failed, "failed_monitors": failed}
        require("checks", f"g_{name}_all_monitor_flags_as_recorded_in_pass_fail",
                pf[name]["c_all_monitors"] is (not failed) and pf[name]["c_failed_monitors"] == failed, failed,
                pf[name]["c_failed_monitors"])
    # the raw monitor of r4: reported as it is
    g4 = monitor_growth(runs["r4"], series["r4"])[RAW_MONITOR]
    require("checks", "g_r4_raw_monitor_GROWS_and_does_not_pass_as_recorded",
            abs(g4["gamma_T8"] - RAW_MONITOR_R4_GAMMA_T8[0]) <= RAW_MONITOR_R4_GAMMA_T8[1] and g4["gamma_T8"] > LN2
            and g4["monotone_growth_last6"] and not g4["pass_rate"] and not g4["pass_bounded"] and not g4["passed"]
            and conditions["c"]["r4"]["failed_monitors"] == [RAW_MONITOR] and pf["r4"]["c_all_monitors"] is False,
            g4["gamma_T8"], RAW_MONITOR_R4_GAMMA_T8[0], RAW_MONITOR_R4_GAMMA_T8[1],
            note="NOT a pass of the monitor. This check confirms that the recomputed raw monitor "
            "shape_vs_equilibrium of run r4 fails condition (c) exactly as recorded: gamma T8 above ln 2, "
            "per-turn rms rising monotonically over the last six turns")
    for name in SEEDED:
        d = decomp[name] = decomposition(runs[name], series[name])
        old = summaries[name]["translation_projected"]
        worst = Worst()
        for key, label in (("growth_projected", "projected"), ("growth_raw", "raw"),
                           ("growth_translation_component", "translation")):
            worst.add(key + ".gamma_T8", d["growth"][label]["gamma_T8"], old[key]["gamma_T8"])
            worst.add(key + ".per_turn_rms", d["growth"][label]["per_turn_rms"], old[key]["per_turn_rms"])
        worst.add("displacement_velocity_fit", d["displacement"]["velocity"], old["displacement_velocity_fit"])
        worst.add("displacement_initial", d["displacement"]["initial"], old["displacement_initial"])
        worst.add("displacement_final", d["displacement"]["final"], old["displacement_final"])
        worst.add("centroid_velocity_fit", d["displacement"]["centroid_velocity"], summaries[name]["centroid_velocity_fit"])
        worst.add("centroid_growth.gamma_T8", d["growth"]["centroid_norm"]["gamma_T8"],
                  summaries[name]["centroid_growth"]["gamma_T8"])
        require("checks", f"g_{name}_decomposition_vs_recorded", worst.value <= RECORD_TOL
                and abs(d["growth"]["projected"]["gamma_T8"] - pf[name]["translation_projected_deviation"]["gamma_T8"])
                <= RECORD_TOL * abs(d["growth"]["projected"]["gamma_T8"]), worst.value, 0.0, RECORD_TOL,
                note=f"{worst.n} numbers, relative difference; worst {worst.key}. The translation part is "
                "formed here as sqrt(a.G.a) from the fitted displacement and the Gram matrix; the record takes "
                "sqrt(raw^2 - perp^2)")
        close("checks", f"g_{name}_raw_deviation_is_the_raw_monitor", d["raw_minus_shape_vs_equilibrium_max"], 0.0,
              PYTHAGORAS_TOL, note="dev_raw against shape_vs_equilibrium, every sample: the decomposed quantity is "
              "the raw monitor")
        require("checks", f"g_{name}_i_projected_deviation_decreases_every_turn", d["projected_decreases_every_turn"],
                d["growth"]["projected"]["per_turn_rms"], note="(i) per-turn rms of dev_perp, eight turns, each "
                "smaller than the one before")
        require("checks", f"g_{name}_ii_pythagoras_identity",
                max(d["projected_minus_recorded_pythagoras_max"], d["projected_minus_sqrt_raw2_minus_aGa_max"])
                <= PYTHAGORAS_TOL, {"direct_minus_recorded_pythagoras": d["projected_minus_recorded_pythagoras_max"],
                                    "direct_minus_sqrt_raw2_minus_aGa_here": d["projected_minus_sqrt_raw2_minus_aGa_max"]},
                0.0, PYTHAGORAS_TOL, note="(ii) dev_perp computed from the projected field against the recorded "
                "sqrt(raw^2 - o.G^-1.o) and against sqrt(raw^2 - a.G.a) formed here from the fitted displacement")
        f = d["displacement"]
        require("checks", f"g_{name}_iii_displacement_straight_line_residual",
                max(f["rms_residual_over_final_norm"], f["rms_residual_over_accumulated_norm"])
                < DISPLACEMENT_RESIDUAL_LIMIT, {"over_final_displacement": f["rms_residual_over_final_norm"],
                                                "over_displacement_gained_in_the_run": f["rms_residual_over_accumulated_norm"]},
                0.0, DISPLACEMENT_RESIDUAL_LIMIT, note="(iii) rms residual of a(t) = a0 + v t fitted over the whole "
                "run, three components")
        require("checks", f"g_{name}_iii_displacement_first_and_second_half_speeds",
                max(f["half_speed_rel_difference"], f["half_velocity_vector_rel_difference"]) < DISPLACEMENT_HALVES_LIMIT,
                {"speed_first_half": f["speed_first_half"], "speed_second_half": f["speed_second_half"],
                 "speed_rel_difference": f["half_speed_rel_difference"],
                 "velocity_vector_rel_difference": f["half_velocity_vector_rel_difference"]}, 0.0,
                DISPLACEMENT_HALVES_LIMIT, note="(iii) separate fits on t < T/2 and t >= T/2")
        require("checks", f"g_{name}_iii_displacement_velocity_equals_centroid_velocity",
                f["velocity_minus_centroid_velocity_rel"] < DISPLACEMENT_CENTROID_LIMIT,
                f["velocity_minus_centroid_velocity_rel"], 0.0, DISPLACEMENT_CENTROID_LIMIT,
                note="(iii) |v_displacement - v_centroid| / |v_displacement|, whole-run fits")
        gm = d["growth"]
        require("checks", f"g_{name}_iv_constant_velocity_displacement_reproduces_raw_monitor",
                d["rebuilt_per_turn_rms_max_rel_difference"] < TRANSLATION_MODEL_RMS_LIMIT
                and abs(gm["projected_plus_constant_velocity_model"]["gamma_T8"] - gm["raw"]["gamma_T8"])
                < TRANSLATION_MODEL_RATE_LIMIT,
                {"per_turn_rms_max_rel_difference": d["rebuilt_per_turn_rms_max_rel_difference"],
                 "gamma_T8_rebuilt": gm["projected_plus_constant_velocity_model"]["gamma_T8"],
                 "gamma_T8_raw": gm["raw"]["gamma_T8"]}, 0.0, TRANSLATION_MODEL_RMS_LIMIT,
                note="(iv) sqrt(dev_perp^2 + a_line.G.a_line) with the straight-line displacement a_line(t) against "
                "the raw monitor: per-turn rms and gamma T8")
        require("checks", f"g_{name}_iv_translation_alone_carries_the_raw_growth",
                d["share_of_mean_square_raw_growth_constant_velocity_model"] >= 1.0
                and abs(gm["constant_velocity_model"]["gamma_T8"] - gm["translation"]["gamma_T8"])
                < TRANSLATION_MODEL_RATE_LIMIT and gm["translation"]["gamma_T8"] > LN2,
                {"share_constant_velocity_model": d["share_of_mean_square_raw_growth_constant_velocity_model"],
                 "share_measured_translation": d["share_of_mean_square_raw_growth_measured_translation"],
                 "share_projected": d["share_of_mean_square_raw_growth_projected"],
                 "from_turn": d["turn_of_smallest_raw"], "gamma_T8_translation": gm["translation"]["gamma_T8"],
                 "gamma_T8_constant_velocity_model": gm["constant_velocity_model"]["gamma_T8"]}, 1.0,
                note="(iv) growth of the per-turn mean-square raw deviation from its smallest turn to the last "
                "turn: the constant-velocity displacement alone gives at least all of it (the projected part "
                "contributes a decrease); the log fit of the translation part alone exceeds ln 2 and equals that of "
                "a constant-velocity displacement")
    close("checks", "g_r4_iv_translation_share_of_raw_growth",
          decomp["r4"]["share_of_mean_square_raw_growth_constant_velocity_model"], *TRANSLATION_SHARE_R4,
          note="(iv) run r4, turn 3 to turn 8: share of the growth of the mean-square raw deviation given by the "
          "constant-velocity displacement alone")
    v3, v6 = np.array(decomp["r3"]["displacement"]["velocity"]), np.array(decomp["r6"]["displacement"]["velocity"])
    refinement_diff = float(np.linalg.norm(v6 - v3) / np.linalg.norm(v3))
    require("checks", "g_displacement_velocity_r3_vs_refinement_r6", refinement_diff < DISPLACEMENT_REFINEMENT_LIMIT,
            refinement_diff, 0.0, DISPLACEMENT_REFINEMENT_LIMIT, note="|v_r6 - v_r3| / |v_r3|, vector difference")
    free_speed = {name: float(np.linalg.norm(summaries[name]["translation_projected"]["displacement_velocity_fit"]))
                  for name in ("r1", "r2", "r5")}
    seeded_min = min(decomp[name]["displacement"]["speed"] for name in SEEDED)
    require("checks", "g_displacement_unseeded_runs_at_least_10x_slower",
            DISPLACEMENT_FREE_FACTOR * max(free_speed.values()) <= seeded_min,
            {"unseeded_speeds_recorded": free_speed, "seeded_min_speed": seeded_min}, None, DISPLACEMENT_FREE_FACTOR,
            note="unseeded speeds are the recorded summary values (their series are not in the receipt): "
            "rounding level. The drift comes with the seed, not with the rotor or the grid")
    raw_monitor = {
        "monitor": RAW_MONITOR,
        "definition": "||u(t) - phase-aligned unseeded rotor|| / ||u - vacuum||; added to the monitors named in the "
                      "brief; identical to dev_raw in the seeded runs",
        "statement": "The raw monitor GROWS in run r4 and does NOT pass condition (c): gamma T8 = %+.4f > ln 2 = %.4f, "
                     "per-turn rms rising monotonically over the last six turns. It is not counted as passing." % (
                         g4["gamma_T8"], LN2),
        "what_the_growth_is": "a displacement of the soliton at constant velocity: the deviation splits exactly as "
                              "raw^2 = projected^2 + a.G.a; the projected part falls every turn in r3, r4 and r6; "
                              "the fitted displacement a(t) is a straight line in time with the velocity of the "
                              "centroid; the straight-line displacement with the measured projected part "
                              "reproduces the raw monitor",
        "r4": {"passed": g4["passed"], "pass_rate": g4["pass_rate"], "pass_bounded": g4["pass_bounded"],
               "gamma_T8": g4["gamma_T8"], "ln2": LN2, "monotone_growth_last6": g4["monotone_growth_last6"],
               "per_turn_rms": g4["per_turn_rms"]},
        "r3_r6": {name: {"passed": monitors[name]["growth"][RAW_MONITOR]["passed"],
                         "gamma_T8": monitors[name]["growth"][RAW_MONITOR]["gamma_T8"],
                         "per_turn_rms": monitors[name]["raw_monitor_per_turn_rms"],
                         "note": "passes by the wording of (c), but the per-turn rms rises again over the last "
                                 "three turns as the displacement overtakes the decaying projected part"}
                  for name in ("r3", "r6")},
        "monitors_fixed_in_advance_pass_in_r4": monitors["r4"]["pass_c_monitors_fixed_in_advance"],
        "decomposition": decomp,
        "displacement_velocity_r3_vs_r6_rel_difference": refinement_diff,
        "unseeded_displacement_speeds_recorded": free_speed,
    }
    timing["g_condition_c"] = time.perf_counter() - t

    # ------------------------------------------------------------------------------------------ h
    t = time.perf_counter()
    rot_upper = reference["upper"]["E"] - m_static
    dt_rows = []
    for label, steps in zip(DT_SERIES, DT_STEPS):
        run = rec["supplementary"][label]
        cfg, s, old = run["config"], run["series"], run["summary"]
        tt = np.array(s["t"])
        H, Q = np.array(s["H"]), np.array(s["Q"])
        corrected = (H + np.array(s["E_abs"]) - H[0]) / rot_upper
        defect, proj = np.array(s["bud_defect_H"]) / rot_upper, np.array(s["bud_proj_H"]) / rot_upper
        remainder = corrected - defect - proj
        cq = (Q + np.array(s["Q_abs"]) - Q[0]) / Q[0]
        pq = np.array(s["bud_proj_Q"]) / Q[0]
        v1 = (H + np.array(s["E_abs_v1_integrand"]) - H[0]) / rot_upper
        row = {"label": label, "nsteps": cfg["nsteps"], "dt": cfg["dt"], "t": tt,
               "corrected_final": float(corrected[-1]), "corrected_max": float(np.max(np.abs(corrected))),
               "continuity_defect_final": float(defect[-1]), "projection_final": float(proj[-1]),
               "remainder_final": float(remainder[-1]),
               "remainder_without_projection_term": float(corrected[-1] - defect[-1]),
               "v1_integrand_corrected_final": float(v1[-1]),
               "charge_corrected_final": float(cq[-1]), "charge_projection_final": float(pq[-1]),
               "charge_remainder_final": float(cq[-1] - pq[-1]),
               "max_proj_norm": float(np.max(s["proj_norm"])), "max_proj_tan": float(np.max(s["proj_tan"])),
               "projection_series": proj}
        budget, charge = old["energy_budget_over_rot"], old["charge_budget_rel"]
        worst = max(abs(row[k] - budget[k]) for k in ("corrected_final", "continuity_defect_final", "projection_final",
                                                      "remainder_final", "v1_integrand_corrected_final"))
        worst = max(worst, abs(row["charge_corrected_final"] - charge["corrected_final"]),
                    abs(row["charge_projection_final"] - charge["projection_final"]),
                    abs(row["charge_remainder_final"] - charge["remainder_final"]))
        closure = abs(budget["corrected_final"] - (budget["continuity_defect_final"] + budget["projection_final"]
                                                   + budget["remainder_final"]))
        require("checks", f"h_{steps}_steps_budget_identity", worst <= BUDGET_CLOSURE_TOL and closure <= BUDGET_CLOSURE_TOL
                and cfg["nsteps"] == steps and cfg["budget"] is True and cfg["branch"] == "upper"
                and old["complete"] is True, {"recomputed_minus_recorded_max": worst, "recorded_terms_closure": closure},
                0.0, BUDGET_CLOSURE_TOL, note="corrected = continuity defect + projection + remainder, in units of "
                "E - M: each term recomputed from the series (remainder = the rest) equals the recorded one, and the "
                "recorded terms add up; also the charge budget")
        dt_rows.append(row)
    same_times = all(np.array_equal(dt_rows[0]["t"], r["t"]) for r in dt_rows[1:])
    require("checks", "h_time_step_series_same_sampling_times_and_halved_steps", same_times
            and all(abs(dt_rows[i]["dt"] / dt_rows[i + 1]["dt"] - 2.0) < 1e-12 for i in range(2)),
            [r["dt"] for r in dt_rows], note="first turn of the upper unseeded rotor at 136, 272, 544 steps")
    orders = [math.log2(dt_rows[i]["projection_final"] / dt_rows[i + 1]["projection_final"]) for i in range(2)]
    ratios = [dt_rows[i]["projection_final"] / dt_rows[i + 1]["projection_final"] for i in range(2)]
    require("checks", "h_projection_loss_falls_by_32_per_halving",
            all(abs(o - PROJECTION_ORDER[0]) <= PROJECTION_ORDER[1] for o in orders),
            {"ratios": ratios, "log2": orders, "projection_final": [r["projection_final"] for r in dt_rows]},
            PROJECTION_ORDER[0], PROJECTION_ORDER[1], note="energy removed by the constraint projection over the first "
            "turn, in units of E - M; fifth order in the time step")
    sample_ratio = [dt_rows[i]["projection_series"][1:] / dt_rows[i + 1]["projection_series"][1:] for i in range(2)]
    require("checks", "h_projection_loss_ratio_at_every_sample",
            all(abs(math.log2(x) - PROJECTION_ORDER[0]) <= PROJECTION_ORDER[1] for r in sample_ratio for x in r),
            {"min": float(min(r.min() for r in sample_ratio)), "max": float(max(r.max() for r in sample_ratio))},
            PROJECTION_ORDER[0], PROJECTION_ORDER[1], note="the same ratio at each of the 68 sampling times, both halvings")
    finest, middle, coarse = dt_rows[2], dt_rows[1], dt_rows[0]
    close("checks", "h_time_step_converged_first_turn_drift", finest["corrected_final"], *DT_CONVERGED_DRIFT,
          note="corrected energy drift of the first turn at the smallest step, in units of E - M")
    defect_match = abs(finest["corrected_final"] - finest["continuity_defect_final"]) / finest["continuity_defect_final"]
    defect_change = abs(finest["continuity_defect_final"] - middle["continuity_defect_final"]) / finest[
        "continuity_defect_final"]
    require("checks", "h_time_step_converged_drift_is_the_continuity_defect", defect_match < DT_DEFECT_MATCH
            and defect_change < DT_DEFECT_MATCH, {"drift_minus_defect_rel": defect_match,
                                                  "defect_change_between_two_smallest_steps_rel": defect_change,
                                                  "drift": finest["corrected_final"],
                                                  "continuity_defect": finest["continuity_defect_final"]}, 0.0,
            DT_DEFECT_MATCH, note="at the smallest step the drift equals the integrated discrete continuity defect, "
            "which no longer depends on the step")
    require("checks", "h_remainder_shrinks_with_the_step",
            abs(finest["remainder_final"]) < abs(middle["remainder_final"]) < abs(coarse["remainder_final"])
            and abs(finest["remainder_final"]) < DT_DEFECT_MATCH * finest["continuity_defect_final"],
            [r["remainder_final"] for r in dt_rows], note="time-truncation remainder of the budget; it changes sign "
            "between the first two steps, so no clean order is claimed")
    per_turn = max(abs(finest["corrected_final"]), abs(finest["continuity_defect_final"]))
    extrapolated = 8.0 * per_turn
    require("checks", "h_EXTRAPOLATION_from_one_turn_8x_converged_drift_below_gate_upper_branch",
            extrapolated < DRIFT_LIMIT, extrapolated, 0.0, DRIFT_LIMIT,
            note="an extrapolation, not a measurement: 8 x the time-step-converged drift of the first turn of the "
            "upper unseeded rotor (the larger of the drift at the smallest step and its continuity defect). No "
            "eight-turn run at the smaller steps exists")
    # production run r1 itself (1076 steps over eight turns, dt 0.04996), turn by turn at interpolated turn
    # boundaries. It is a different run from the supplementary 136-step turn (dt 0.04941) of the series above.
    s1, cfg1 = series["r1"], runs["r1"]["config"]
    t1 = np.array(s1["t"])
    drift1 = (np.array(s1["H"]) + np.array(s1["E_abs"]) - s1["H"][0]) / rot_upper
    at_turns = np.interp(np.arange(9) * cfg1["T"] / 8.0, t1, drift1)
    r1_increments = [float(x) for x in np.diff(at_turns)]
    require("controls", "h_production_step_drift_is_a_cancellation",
            abs(coarse["corrected_final"]) < 0.01 * abs(coarse["continuity_defect_final"])
            and abs(coarse["remainder_without_projection_term"]) > 5.0 * abs(coarse["remainder_final"]),
            {"corrected": coarse["corrected_final"], "continuity_defect": coarse["continuity_defect_final"],
             "projection": coarse["projection_final"], "remainder": coarse["remainder_final"]},
            note="supplementary one-turn run with 136 steps (dt 0.04941, within 1.1% of the production step 0.04996; "
            "not production run r1): the small first-turn drift is the continuity defect plus the time-truncation "
            "remainder "
            "cancelled by the projection loss; without the projection term the budget would not close. The "
            "production-step drift is therefore not the converged one")
    require("controls", "h_absorbed_accounting_plays_no_role_in_the_first_turn",
            max(abs(r["corrected_final"] - r["v1_integrand_corrected_final"]) for r in dt_rows) < 1e-7,
            [r["corrected_final"] - r["v1_integrand_corrected_final"] for r in dt_rows], 0.0, 1e-7,
            note="unseeded first turn: corrected and version-1 integrands differ by less than 1e-7 of E - M")
    time_step_series = {
        "runs": [{k: v for k, v in r.items() if k not in ("t", "projection_series")} for r in dt_rows],
        "projection_ratio_per_halving": ratios, "projection_order_log2": orders,
        "tangent_projection_ratio_per_halving": [dt_rows[i]["max_proj_tan"] / dt_rows[i + 1]["max_proj_tan"]
                                                 for i in range(2)],
        "converged_first_turn_drift": finest["corrected_final"],
        "converged_drift_minus_continuity_defect_rel": defect_match,
        "extrapolation_8_turns": {"per_turn_drift_used": per_turn, "value": extrapolated, "gate": DRIFT_LIMIT,
                                  "gate_over_value": DRIFT_LIMIT / extrapolated,
                                  "label": "extrapolation from one turn, upper branch, unseeded"},
        "production_run_r1_corrected_drift_8_turns": recomputed["r1"]["corrected_dH_rot_final"],
        "production_run_r1_corrected_drift_per_turn": r1_increments,
        "production_run_r1_per_turn_spread": max(r1_increments) - min(r1_increments),
        "production_run_r1_per_turn_note": "increments of (H + E_abs - H(0)) / (E - M) over each of the eight turns "
                                           "of production run r1 (1076 steps over eight turns; interpolated to the "
                                           "turn boundaries; not the supplementary 136-step turn). In r1 the "
                                           "first turn is not representative of the later ones in relative terms; "
                                           "the spread of the increments is to be compared with the converged "
                                           "drift per turn used in the extrapolation",
        "reading": "at a step within 1.1% of the production one (supplementary run, 136 steps in one turn) the drift "
                   "is smaller than the time-step-converged drift because the projection loss cancels the continuity "
                   "defect and the remainder; production run r1 (1076 steps over eight turns) shows first-turn and "
                   "later-turn increments of the same small size. The converged value is from one upper turn only",
    }
    timing["h_time_step_series"] = time.perf_counter() - t

    # ------------------------------------------------------------------------------------------ f
    t = time.perf_counter()
    mutations = {}
    require("controls", "f_reversed_run_r5_fails_gate_a_b", not gate_a_b(recomputed["r5"]),
            {"pass_a": recomputed["r5"]["pass_a"], "pass_b_rate": recomputed["r5"]["pass_b_rate"]},
            note="feeding r5 through the (a)/(b) gate used for r1-r4")
    mutations["r5_through_gate_a_b"] = {"passes": gate_a_b(recomputed["r5"]), "pass_a": recomputed["r5"]["pass_a"],
                                        "pass_b_rate": recomputed["r5"]["pass_b_rate"]}
    mutations["absorbed_terms_dropped"] = {}
    for name in SEEDED:
        with_abs, without = recomputed[name]["corrected_dH_rot_max"], no_absorbed[name]["corrected_dH_rot_max"]
        require("controls", f"f_{name}_energy_drift_changes_without_absorbed_terms", without > 10.0 * with_abs,
                {"with_absorbed": with_abs, "absorbed_dropped": without, "ratio": without / with_abs},
                note="max |H + E_abs - H(0)| / (E - M) against max |H - H(0)| / (E - M)")
        mutations["absorbed_terms_dropped"][name] = {
            "energy_drift_with_absorbed": with_abs, "energy_drift_absorbed_dropped": without,
            "charge_drift_with_absorbed": recomputed[name]["corrected_dQ_rel_max"],
            "charge_drift_absorbed_dropped": no_absorbed[name]["corrected_dQ_rel_max"],
            "gate_a_still_passes_without_absorbed": no_absorbed[name]["pass_a"]}
    require("controls", "f_r4_gate_a_fails_without_absorbed_terms", not no_absorbed["r4"]["pass_a"],
            no_absorbed["r4"]["corrected_dH_rot_max"], 0.0, DRIFT_LIMIT,
            note="lower seeded run: the sponge absorbs 3.5 % of the rotational energy (the seed's radiation)")
    shifted = {name: analyse_series(runs[name], series[name], reference, m_static,
                                    omega_ref=1.02 * reference[runs[name]["config"]["branch"]]["Omega"])
               for name in ("r1", "r2", "r3", "r4")}
    require("controls", "f_rate_gate_fails_for_reference_rate_shifted_2_percent",
            not any(x["pass_b_rate"] for x in shifted.values()), {k: x["Omega_rel_err"] for k, x in shifted.items()},
            0.0, RATE_LIMIT)
    mutations["reference_rate_shifted_2_percent"] = {k: {"Omega_rel_err": x["Omega_rel_err"],
                                                         "pass_b_rate": x["pass_b_rate"]} for k, x in shifted.items()}
    tt = np.linspace(0.0, 50.0, 501)
    synthetic = {"gamma_T_1.0": growth(tt, 1e-3 * np.exp(1.0 * tt / 50.0), 50.0, 8.0),
                 "gamma_T_0.5": growth(tt, 1e-3 * np.exp(0.5 * tt / 50.0), 50.0, 8.0)}
    require("controls", "f_growth_fit_recovers_synthetic_rates",
            abs(synthetic["gamma_T_1.0"]["gamma_T8"] - 1.0) < 1e-9 and not synthetic["gamma_T_1.0"]["passed"]
            and abs(synthetic["gamma_T_0.5"]["gamma_T8"] - 0.5) < 1e-9 and synthetic["gamma_T_0.5"]["pass_rate"],
            [synthetic["gamma_T_1.0"]["gamma_T8"], synthetic["gamma_T_0.5"]["gamma_T8"]],
            note="exp(gamma t): gamma T = 1.0 fails condition (c) (above ln 2, monotone), gamma T = 0.5 passes")
    mutations["synthetic_growth"] = {k: {a: g[a] for a in ("gamma_T8", "pass_rate", "pass_bounded", "passed")}
                                     for k, g in synthetic.items()}
    require("controls", "f_decrease_test_rejects_the_raw_monitor_of_r4", not decomp["r4"]["raw_decreases_every_turn"],
            decomp["r4"]["growth"]["raw"]["per_turn_rms"], note="the test of (i) applied to the raw deviation of r4 "
            "instead of the projected one must fail")
    # a displacement growing exponentially at the rate the log fit reports must fail the tests of (iii)
    cfg4 = runs["r4"]["config"]
    t4 = np.array(series["r4"]["t"])
    rate = decomp["r4"]["growth"]["translation"]["gamma_T8"] / cfg4["T"]
    a_exp = np.outer(np.exp(rate * t4), np.array(decomp["r4"]["displacement"]["velocity"]) / rate)
    exp_fit, _ = displacement_fit(t4, a_exp, cfg4["T"])
    require("controls", "f_linearity_tests_reject_an_exponential_displacement", not linearity_ok(exp_fit)
            and max(exp_fit["rms_residual_over_final_norm"], exp_fit["rms_residual_over_accumulated_norm"])
            > DISPLACEMENT_RESIDUAL_LIMIT and exp_fit["half_speed_rel_difference"] > DISPLACEMENT_HALVES_LIMIT,
            {"rms_residual_over_final_norm": exp_fit["rms_residual_over_final_norm"],
             "rms_residual_over_accumulated_norm": exp_fit["rms_residual_over_accumulated_norm"],
             "half_speed_rel_difference": exp_fit["half_speed_rel_difference"]},
            note="a(t) proportional to exp(gamma t) with the gamma T8 = %.2f of the log fit, on the sampling times "
            "of r4" % decomp["r4"]["growth"]["translation"]["gamma_T8"])
    require("controls", "f_linearity_tests_accept_the_measured_displacements",
            all(linearity_ok(decomp[name]["displacement"]) for name in SEEDED),
            note="the same function applied to r3, r4, r6")
    mutations["exponential_displacement"] = {k: exp_fit[k] for k in (
        "rms_residual_over_final_norm", "rms_residual_over_accumulated_norm", "half_speed_rel_difference",
        "half_velocity_vector_rel_difference")}
    mutations["v1_proca_sign_in_stage1"] = wrong_sign
    timing["f_mutations"] = time.perf_counter() - t

    # ------------------------------------------------------------------------------------------ out
    timing["seconds"] = time.perf_counter() - t0
    families = {}
    for section in ("checks", "controls"):
        for name in CHECKS[section]:
            key = name.split("_")[0] if not name.startswith("pass_") else "pass_" + name.split("_")[1]
            families.setdefault(key, {"checks": 0, "controls": 0})[section] += 1
    result = {
        "attempt": "P271-nonrigid-rotating-clock/attempts/0002",
        "status": "FAIL" if FAILURES else "PASS",
        "status_means": "PASS: every recomputation agrees with the record and every gate listed under `checks` "
                        "holds. It does not mean that every monitor passes: the raw monitor shape_vs_equilibrium of "
                        "run r4 grows and does not pass condition (c); see `raw_monitor`",
        "failures": FAILURES,
        "what_this_is": "CPU check of the recorded GPU evolution (rerun v2) from evolution.json and "
                        "evolution_monitors.json; the evolution is not rerun",
        "files_sha256": digests,
        "receipt": {"full_file": full, "bytes": sizes, "numbers": rec["reduction"]["numbers"],
                    "gpu_run_versions": runs["r1"]["versions"], "run_script_name_in_receipt": rec["script"]["name"]},
        "targets_fixed_in_this_file": {
            "stage1": dict(targets, vector_stationarity_E_t_and_w_t=VECTOR_STATIONARITY_GATE),
            "a_drift": DRIFT_LIMIT, "b_rate": RATE_LIMIT, "b_phase_rad": PHASE_LIMIT, "c_gamma_T8": LN2,
            "d_H0": REVERSAL_H0_TOL, "d_dQ0": REVERSAL_DQ_TOL,
            "energy_drift_corrected": ENERGY_DRIFT_CORRECTED, "energy_drift_v1_integrand": ENERGY_DRIFT_V1_INTEGRAND,
            "vacuum_absorbed_power": VACUUM_ABSORBED_POWER, "vacuum_v1_integrand": VACUUM_V1_INTEGRAND,
            "proca_wrong_sign_residual": PROCA_WRONG_SIGN_RESIDUAL, "proca_correct_residual_limit": PROCA_CORRECT_RESIDUAL_LIMIT,
            "raw_monitor_r4_gamma_T8": RAW_MONITOR_R4_GAMMA_T8, "pythagoras": PYTHAGORAS_TOL,
            "displacement_residual": DISPLACEMENT_RESIDUAL_LIMIT, "displacement_halves": DISPLACEMENT_HALVES_LIMIT,
            "displacement_vs_centroid": DISPLACEMENT_CENTROID_LIMIT,
            "set_in_this_file_not_in_the_brief": {"translation_model_per_turn_rms": TRANSLATION_MODEL_RMS_LIMIT,
                                                  "translation_model_gamma_T8": TRANSLATION_MODEL_RATE_LIMIT,
                                                  "translation_share_r4": TRANSLATION_SHARE_R4},
            "projection_order_log2": PROJECTION_ORDER, "time_step_converged_drift": DT_CONVERGED_DRIFT,
            "drift_vs_continuity_defect": DT_DEFECT_MATCH, "tangent_projection_max_runs_1_to_4": TANGENT_PROJECTION_MAX_R1_R4,
            "record_tolerance": RECORD_TOL, "stage1_replay_tolerance": REPLAY_TOL,
            "selftest_replay_tolerance": SELFTEST_REPLAY_TOL},
        "pass_conditions_as_recorded": rec["pass_conditions"],
        "pass_conditions": conditions,
        "check_counts_by_family": families,
        "checks": CHECKS["checks"],
        "controls": CHECKS["controls"],
        "self_tests": self_tests,
        "stage1_replay_cpu": replay_out,
        "stage1_tables": tables,
        "stage1_refinement_exceptions": stage1_exceptions,
        "runs": run_out,
        "absorbed_accounting": accounting,
        "projection_defects": projection,
        "condition_c_monitors": monitors,
        "raw_monitor": raw_monitor,
        "time_step_series": time_step_series,
        "checker_mutations": mutations,
        "not_recomputed": [
            "the time evolution itself (GPU, about three hours for the six runs and the supplementary ones)",
            "Stage 1 on the production and refined grids (N = 135, 165, 175): recorded tables only; the vector "
            "stationarity there is the recorded GPU value, recomputed on CPU on N = 45 and 63 only",
            "the GPU-only self-test kernel_vs_array",
            "condition (c) amplitudes, displacement and centroid of the unseeded runs r1, r2, r5 (series not in the "
            "receipt; recorded in summaries)",
            "spectral peaks, continuity defect, Gauss residual, overlap moduli, filter terms (recorded in summaries)",
            "the supplementary filter run (summary only)",
        ],
        "timing": timing,
    }
    (HERE / "evolution_check.json").write_text(json.dumps(result, indent=2, allow_nan=False, default=plain) + "\n",
                                               encoding="utf-8")

    n_checks = sum(len(v) for v in CHECKS.values())
    n_failed = sum(not c["pass"] for v in CHECKS.values() for c in v.values())
    print("P271/0002 3D evolution receipt (v2): %d checks (%d checks, %d controls), %d failed"
          % (n_checks, len(CHECKS["checks"]), len(CHECKS["controls"]), n_failed))
    print(f"s  self-tests replayed: vacuum -dH/dt {st_new['review1_vacuum_minus_dHdt_fd']:.6f}, absorbed "
          f"{st_new['review1_vacuum_P_absorbed']:.6f}, version-1 integrand {st_new['review1_vacuum_P_v1_integrand']:.6f}; "
          f"Proca inverse residual {st_new['review2_cosx_residual_corrected']:.1e}, version-1 sign "
          f"{st_new['review2_cosx_residual_v1_sign_mutation']:.3f}")
    print(f"   own code: {item1['minus_dH_dt']:.6f}, {item1['absorbed_corrected_integrand']:.6f}, "
          f"{item1['absorbed_v1_integrand']:.6f}; Proca {item2['corrected']['residual']:.1e}, "
          f"{item2['v1_sign']['residual']:.3f}")
    for branch, rows in replay_out.items():
        print(f"b  Stage 1 CPU replay {branch}: " + "; ".join(
            f"N={r['grid']['N']} max diff {r['comparison']['max_difference']:.1e} over "
            f"{r['comparison']['float_leaves']} floats, E_t {r['stationarity']['E_t']:.1e} w_t {r['stationarity']['w_t']:.1e}"
            for r in rows) + f"; version-1 Proca sign E_t {wrong_sign[branch]['E_t']:.1e}")
    for branch in tables:
        for name in ("production_N135", "refined_N165"):
            p = tables[branch][name]
            print(f"e  Stage 1 {branch} {name}: B-1 {p['errors']['B']:+.2e} dQ/J {p['errors']['Q']:+.2e} dH/rot "
                  f"{p['errors']['H']:+.2e} dQtor {p['errors']['Qtor']:+.2e} E_t {p['vector_stationarity']['E_t']:.1e} "
                  f"w_t {p['vector_stationarity']['w_t']:.1e} pion residual {p['pion_stationarity']:.2e}")
    n_steps = sum(2 * len(tables[b]["refinement_N81_N105_N135_stretched"]["improves"]) for b in tables)
    print(f"   refinement 81->105->135: {n_steps - len(stage1_exceptions)} of {n_steps} single steps improve; not: " + "; ".join(
        f"{x['branch']} {x['quantity']} {x['step']} ({x['abs_error'][0]:.1e} -> {x['abs_error'][1]:.1e}, "
        f"target {x['target']:g})" for x in stage1_exceptions))
    print("c  run  rate err   max phase  dQ corr   dH corr   dH v1-int  abs E     abs Q     max|B-1|  proj norm proj tan  (a) (b)")
    for name, e in run_out.items():
        print(f"   {name}   {e['Omega_rel_err']:+.2e}  {e['max_phase_err']:.3e}  {e['corrected_dQ_rel_max']:.2e}  "
              f"{e['corrected_dH_rot_max']:.2e}  {e['v1_integrand']['corrected_dH_rot_max']:.2e}   "
              f"{e['absorbed_E_over_rot']:.2e}  {e['absorbed_Q_over_Q0']:.2e}  {e['max_B_err']:.2e}  "
              f"{e['max_proj_norm']:.2e}  {e['max_proj_tan']:.2e}  {'pass' if e['pass_a'] else 'FAIL'} "
              f"{'pass' if e['pass_b_rate'] else 'FAIL'}")
    print(f"   (b) refinement: max phase error r3 {e3:.6f}, r6 {e6:.6f} rad -> {'pass' if refinement else 'FAIL'}")
    print(f"   (d) reversal: dH0/H0 = {dh0:.1e}, dQ0/(-2 Omega Lambda_tor) = {dq0 / dq0_target:.7f}, "
          f"r5 rate error {r5['Omega_rel_err']:+.3f}, passes as same rotor: {gate_a_b(r5)}")
    for name in SEEDED:
        g = monitors[name]["growth"]
        print(f"g  (c) {name}: monitors fixed in advance {'pass' if monitors[name]['pass_c_monitors_fixed_in_advance'] else 'FAIL'}"
              f"; largest gamma T8 among them {max(g[m]['gamma_T8'] for m in BRIEF_MONITORS):+.3f}"
              f"; raw monitor gamma T8 {g[RAW_MONITOR]['gamma_T8']:+.3f} "
              f"{'passes' if g[RAW_MONITOR]['passed'] else 'DOES NOT PASS'}")
    print("   " + raw_monitor["statement"])
    print("   The growth is a displacement at constant velocity (an exact symmetry direction):")
    for name in SEEDED:
        d, f = decomp[name], decomp[name]["displacement"]
        print(f"   {name}: projected per-turn rms " + " ".join(f"{x:.2e}" for x in d["growth"]["projected"]["per_turn_rms"])
              + f" (decreases every turn: {d['projected_decreases_every_turn']})")
        print(f"       |v| = {f['speed']:.4e}, line residual {max(f['rms_residual_over_final_norm'], f['rms_residual_over_accumulated_norm']):.2e}"
              f" of the final displacement, halves differ {f['half_velocity_vector_rel_difference']:.2e}, "
              f"v - v_centroid {f['velocity_minus_centroid_velocity_rel']:.2e}; rebuilt raw per-turn rms within "
              f"{d['rebuilt_per_turn_rms_max_rel_difference']:.1e}; share of raw growth {d['share_of_mean_square_raw_growth_constant_velocity_model']:.3f}")
    print("h  steps  corrected   defect      projection  remainder   (first turn, upper, units of E - M)")
    for r in time_step_series["runs"]:
        print(f"   {r['nsteps']:4d}   {r['corrected_final']:+.3e}  {r['continuity_defect_final']:+.3e}  "
              f"{r['projection_final']:+.3e}  {r['remainder_final']:+.3e}")
    print(f"   projection loss ratio per halving {ratios[0]:.2f}, {ratios[1]:.2f}; converged drift "
          f"{finest['corrected_final']:.3e} = continuity defect {finest['continuity_defect_final']:.3e} within "
          f"{defect_match:.1e}; EXTRAPOLATION from one turn: 8 x {per_turn:.3e} = {extrapolated:.2e} < {DRIFT_LIMIT:g}")
    print("   production run r1, drift per turn: " + " ".join(f"{x:+.2e}" for x in r1_increments))
    m = mutations["absorbed_terms_dropped"]
    print("f  energy drift with / without absorbed terms: " + ", ".join(
        f"{k} {v['energy_drift_with_absorbed']:.2e} / {v['energy_drift_absorbed_dropped']:.2e}" for k, v in m.items())
        + f"; r5 through gate (a)/(b): {'passes' if mutations['r5_through_gate_a_b']['passes'] else 'fails'}")
    print(f"wrote {HERE / 'evolution_check.json'} in {timing['seconds']:.1f} s")
    if FAILURES:
        print("FAILED:", file=sys.stderr)
        for line in FAILURES:
            print("  " + line, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
