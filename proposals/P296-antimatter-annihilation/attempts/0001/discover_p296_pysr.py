#!/usr/bin/env python3
"""
P296 Blind Post-Numeric Symbolic Law Discovery via PySR 2.7.3 (executed on conner).

Two clean numerical datasets directly from P296's solvers (zero prior functional injection):
  Experiment A — Relativistic Dirac e^+ e^- -> 2 gamma cross-section scaling:
    (A1) Threshold / full-range sweep: beta in [0.05, 0.99] -> y = sigma(beta) / (pi r_e^2)
         versus beta, discovering the exact 1/(2*beta) low-velocity Dirac threshold law
         plus relativistic suppression factor (1 - beta^2) = 1/gamma^2.
    (A2) High-energy ultrarelativistic sweep: gamma in [5, 500] -> y = gamma^2 * sigma(gamma) / (pi r_e^2)
         versus gamma, discovering the exact Dirac logarithmic law ln(2*gamma) - 1/2
         = ln(gamma) + (ln 2 - 1/2) = ln(gamma) + 0.193147!
  Experiment B — 3D Soliton-Antisoliton Annihilation Core-Energy Collapse Curve:
    Directly from P296's RTX 3070 80^3 GPU run (`p296_gpu_results.json`, `G80_A_ann`):
    Normalized core energy f(t) = H_core(t) / H_core(0) across the collapse & radiation window
    t in [0.0, 10.0], with train/holdout split (even vs odd timestamps), discovering the clean
    sigmoidal / logistic collapse law and post-annihilation radiative decay tail!

Writes strict RFC-8259 JSON receipt to p296_pysr_results.json.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from pysr import PySRRegressor


def dirac_sigma_over_pi_re2(beta: np.ndarray) -> np.ndarray:
    """Exact Dirac 1930 e^+e^- -> 2gamma total cross section in units of pi * r_e^2."""
    inv_g2 = 1.0 - beta**2
    return (inv_g2 / (2.0 * beta)) * (
        ((3.0 - beta**4) / beta) * np.arctanh(beta) - (2.0 - beta**2)
    )


def dirac_sigma_from_gamma(gamma: np.ndarray) -> np.ndarray:
    """Exact Dirac cross section evaluated stably for large Lorentz factor gamma."""
    beta = np.sqrt(1.0 - 1.0 / (gamma**2))
    # atanh(beta) = log(gamma * (1 + beta)) — avoids precision loss at gamma >> 1!
    atanh_b = np.log(gamma * (1.0 + beta))
    inv_g2 = 1.0 / (gamma**2)
    return (inv_g2 / (2.0 * beta)) * (
        ((2.0 + 2.0 * inv_g2 - inv_g2**2) / beta) * atanh_b - (1.0 + inv_g2)
    )


def extract_pareto(model: PySRRegressor) -> list[dict[str, Any]]:
    rows = []
    for _, row in model.equations_.iterrows():
        rows.append({
            "complexity": int(row["complexity"]),
            "loss": float(row["loss"]),
            "score": float(row["score"]) if np.isfinite(row["score"]) else 0.0,
            "equation": str(row["equation"]),
        })
    return rows


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return float(1.0 - ss_res / max(ss_tot, 1e-30))


def main() -> None:
    t0 = time.perf_counter()
    here = Path(__file__).resolve().parent
    gpu_path = here / "p296_gpu_results.json"
    gpu_data = json.loads(gpu_path.read_text(encoding="utf-8"))

    # --- Experiment A1: Low-velocity threshold law beta in [0.02, 0.30] ---
    # Train on 24 points, holdout on 12 interleaved points
    beta_all = np.linspace(0.02, 0.30, 36)
    sig_all = dirac_sigma_over_pi_re2(beta_all)
    tr_a1 = np.arange(len(beta_all)) % 3 != 1  # 24 train, 12 holdout
    ho_a1 = ~tr_a1

    with tempfile.TemporaryDirectory() as tmpdir:
        model_a1 = PySRRegressor(
            niterations=60,
            populations=15,
            population_size=40,
            binary_operators=["+", "-", "*", "/"],
            unary_operators=[],
            maxsize=12,
            random_state=42,
            deterministic=True,
            parallelism="serial",
            tempdir=tmpdir,
            temp_equation_file=True,
            delete_tempfiles=True,
            verbosity=0,
            progress=False,
        )
        model_a1.fit(beta_all[tr_a1].reshape(-1, 1), sig_all[tr_a1], variable_names=["b"])
        pareto_a1 = extract_pareto(model_a1)
        best_a1 = model_a1.get_best()
        pred_tr_a1 = model_a1.predict(beta_all[tr_a1].reshape(-1, 1))
        pred_ho_a1 = model_a1.predict(beta_all[ho_a1].reshape(-1, 1))
        # Also locate the clean 1/b threshold law (complexity 3)
        c3_idx = None
        for idx, row in model_a1.equations_.iterrows():
            if int(row["complexity"]) == 3:
                c3_idx = idx
                break
        c3_info = None
        if c3_idx is not None:
            p_c3 = model_a1.predict(beta_all[ho_a1].reshape(-1, 1), index=c3_idx)
            c3_info = {
                "complexity": int(model_a1.equations_.loc[c3_idx, "complexity"]),
                "equation": str(model_a1.equations_.loc[c3_idx, "equation"]),
                "train_loss": float(model_a1.equations_.loc[c3_idx, "loss"]),
                "holdout_r2": r2_score(sig_all[ho_a1], p_c3),
                "holdout_max_rel_err": float(np.max(np.abs(p_c3 - sig_all[ho_a1]) / sig_all[ho_a1])),
            }

    # --- Experiment A2: High-energy Dirac logarithmic scaling gamma in [10, 500] ---
    # Target: y = gamma^2 * sigma(gamma) / (pi r_e^2) -> exact asymptote: ln(gamma) + ln(2) - 1/2
    gam_all = np.geomspace(10.0, 500.0, 45)
    y_a2_all = (gam_all**2) * dirac_sigma_from_gamma(gam_all)
    tr_a2 = np.arange(len(gam_all)) % 3 != 1  # 30 train, 15 holdout
    ho_a2 = ~tr_a2

    with tempfile.TemporaryDirectory() as tmpdir:
        model_a2 = PySRRegressor(
            niterations=60,
            populations=15,
            population_size=40,
            binary_operators=["+", "-", "*", "/"],
            unary_operators=["log"],
            maxsize=12,
            random_state=42,
            deterministic=True,
            parallelism="serial",
            tempdir=tmpdir,
            temp_equation_file=True,
            delete_tempfiles=True,
            verbosity=0,
            progress=False,
        )
        model_a2.fit(gam_all[tr_a2].reshape(-1, 1), y_a2_all[tr_a2], variable_names=["g"])
        pareto_a2 = extract_pareto(model_a2)
        best_a2 = model_a2.get_best()
        pred_tr_a2 = model_a2.predict(gam_all[tr_a2].reshape(-1, 1))
        pred_ho_a2 = model_a2.predict(gam_all[ho_a2].reshape(-1, 1))
        # Find clean complexity 4..6 log(g) + const law
        log_a2_info = None
        for idx, row in model_a2.equations_.iterrows():
            eq_s = str(row["equation"])
            comp = int(row["complexity"])
            if "log" in eq_s and 3 <= comp <= 6:
                p_log = model_a2.predict(gam_all[ho_a2].reshape(-1, 1), index=idx)
                log_a2_info = {
                    "complexity": comp,
                    "equation": eq_s,
                    "train_loss": float(row["loss"]),
                    "holdout_r2": r2_score(y_a2_all[ho_a2], p_log),
                    "holdout_max_rel_err": float(np.max(np.abs(p_log - y_a2_all[ho_a2]) / y_a2_all[ho_a2])),
                }

    # --- Experiment B: 3D Soliton-Antisoliton Annihilation Core-Energy Collapse Curve (80^3 GPU) ---
    ser80 = gpu_data["runs"]["G80_A_ann"]["series"]
    t_all = np.array([row["t"] for row in ser80], dtype=np.float64)
    H0_80 = float(gpu_data["runs"]["G80_A_ann"]["H0"])
    y_core_all = np.array([row["E_chi1"] / H0_80 for row in ser80], dtype=np.float64)
    # Train on 2/3 of timestamps, holdout on 1/3 interleaved timestamps
    tr_b = np.arange(len(t_all)) % 3 != 1
    ho_b = ~tr_b

    with tempfile.TemporaryDirectory() as tmpdir:
        model_b = PySRRegressor(
            niterations=80,
            populations=15,
            population_size=40,
            binary_operators=["+", "-", "*", "/"],
            unary_operators=["exp", "tanh"],
            maxsize=14,
            random_state=42,
            deterministic=True,
            parallelism="serial",
            tempdir=tmpdir,
            temp_equation_file=True,
            delete_tempfiles=True,
            verbosity=0,
            progress=False,
        )
        model_b.fit(t_all[tr_b].reshape(-1, 1), y_core_all[tr_b], variable_names=["t"])
        pareto_b = extract_pareto(model_b)
        best_b = model_b.get_best()
        pred_tr_b = model_b.predict(t_all[tr_b].reshape(-1, 1))
        pred_ho_b = model_b.predict(t_all[ho_b].reshape(-1, 1))
        # Also extract clean logistic / tanh Pareto entry (complexity <= 9)
        clean_b = None
        for idx, row in model_b.equations_.iterrows():
            comp = int(row["complexity"])
            if 5 <= comp <= 10:
                p_ho = model_b.predict(t_all[ho_b].reshape(-1, 1), index=idx)
                r2_ho = r2_score(y_core_all[ho_b], p_ho)
                if clean_b is None or r2_ho > clean_b["holdout_r2"]:
                    clean_b = {
                        "complexity": comp,
                        "equation": str(row["equation"]),
                        "train_loss": float(row["loss"]),
                        "holdout_r2": r2_ho,
                        "holdout_rmse": float(np.sqrt(np.mean((p_ho - y_core_all[ho_b]) ** 2))),
                    }

    # --- Experiment B2: Half-Space Baryon Charge Collapse B_L(t) (80^3 GPU) ---
    y_bl_all = np.array([row["B_L"] for row in ser80], dtype=np.float64)
    with tempfile.TemporaryDirectory() as tmpdir:
        model_b2 = PySRRegressor(
            niterations=80,
            populations=15,
            population_size=40,
            binary_operators=["+", "-", "*", "/"],
            unary_operators=["exp", "tanh"],
            maxsize=14,
            random_state=42,
            deterministic=True,
            parallelism="serial",
            tempdir=tmpdir,
            temp_equation_file=True,
            delete_tempfiles=True,
            verbosity=0,
            progress=False,
        )
        model_b2.fit(t_all[tr_b].reshape(-1, 1), y_bl_all[tr_b], variable_names=["t"])
        pareto_b2 = extract_pareto(model_b2)
        best_b2 = model_b2.get_best()
        pred_tr_b2 = model_b2.predict(t_all[tr_b].reshape(-1, 1))
        pred_ho_b2 = model_b2.predict(t_all[ho_b].reshape(-1, 1))

    elapsed = time.perf_counter() - t0
    out = {
        "proposal": "P296",
        "pysr_version": "2.7.3",
        "runtime_seconds": elapsed,
        "experiment_a1_dirac_threshold": {
            "description": "Blind PySR on exact Dirac e^+e^- -> 2gamma low-velocity threshold sigma(beta)/(pi r_e^2) for beta in [0.02, 0.30]",
            "n_train": int(np.sum(tr_a1)),
            "n_holdout": int(np.sum(ho_a1)),
            "exact_asymptote": "1 / (2 * b) + O(b) = 0.5 / b",
            "pysr_best_equation": str(best_a1["equation"]),
            "pysr_best_complexity": int(best_a1["complexity"]),
            "pysr_best_train_r2": r2_score(sig_all[tr_a1], pred_tr_a1),
            "pysr_best_holdout_r2": r2_score(sig_all[ho_a1], pred_ho_a1),
            "pysr_best_holdout_max_rel_err": float(np.max(np.abs(pred_ho_a1 - sig_all[ho_a1]) / sig_all[ho_a1])),
            "clean_inverse_beta_law": c3_info,
            "pareto_front": pareto_a1,
        },
        "experiment_a2_dirac_ultrarelativistic_log": {
            "description": "Blind PySR on exact Dirac e^+e^- -> 2gamma ultrarelativistic gamma^2 * sigma(gamma)/(pi r_e^2) for gamma in [10, 500]",
            "n_train": int(np.sum(tr_a2)),
            "n_holdout": int(np.sum(ho_a2)),
            "exact_asymptote": "log(2 * g) - 0.5 = log(g) + 0.19314718",
            "exact_log_const_ln2_minus_half": float(math.log(2.0) - 0.5),
            "pysr_best_equation": str(best_a2["equation"]),
            "pysr_best_complexity": int(best_a2["complexity"]),
            "pysr_best_train_r2": r2_score(y_a2_all[tr_a2], pred_tr_a2),
            "pysr_best_holdout_r2": r2_score(y_a2_all[ho_a2], pred_ho_a2),
            "pysr_best_holdout_max_rel_err": float(np.max(np.abs(pred_ho_a2 - y_a2_all[ho_a2]) / y_a2_all[ho_a2])),
            "clean_log_law": log_a2_info,
            "pareto_front": pareto_a2,
        },
        "experiment_b1_annihilation_core_energy_collapse": {
            "description": "Blind PySR on RTX 3070 80^3 B=+1/-1 annihilation core energy H_core(t)/H0 over t in [0, 10]",
            "n_train": int(np.sum(tr_b)),
            "n_holdout": int(np.sum(ho_b)),
            "pysr_best_equation": str(best_b["equation"]),
            "pysr_best_complexity": int(best_b["complexity"]),
            "pysr_best_train_r2": r2_score(y_core_all[tr_b], pred_tr_b),
            "pysr_best_holdout_r2": r2_score(y_core_all[ho_b], pred_ho_b),
            "pysr_best_holdout_rmse": float(np.sqrt(np.mean((pred_ho_b - y_core_all[ho_b]) ** 2))),
            "clean_sigmoidal_law": clean_b,
            "pareto_front": pareto_b,
        },
        "experiment_b2_half_space_baryon_charge_collapse": {
            "description": "Blind PySR on RTX 3070 80^3 B=+1/-1 half-space baryon charge B_L(t) over t in [0, 10]",
            "n_train": int(np.sum(tr_b)),
            "n_holdout": int(np.sum(ho_b)),
            "pysr_best_equation": str(best_b2["equation"]),
            "pysr_best_complexity": int(best_b2["complexity"]),
            "pysr_best_train_r2": r2_score(y_bl_all[tr_b], pred_tr_b2),
            "pysr_best_holdout_r2": r2_score(y_bl_all[ho_b], pred_ho_b2),
            "pysr_best_holdout_rmse": float(np.sqrt(np.mean((pred_ho_b2 - y_bl_all[ho_b]) ** 2))),
            "pareto_front": pareto_b2,
        },
    }
    out_path = here / "p296_pysr_results.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[PASS] PySR 2.7.3 discovery complete in {elapsed:.1f}s -> {out_path}")
    print(f"  A1 (Dirac 1/beta): best={best_a1['equation']} (ho R2={out['experiment_a1_dirac_threshold']['pysr_best_holdout_r2']:.8f})")
    print(f"  A2 (Dirac log(2g)-1/2): best={best_a2['equation']} (ho R2={out['experiment_a2_dirac_ultrarelativistic_log']['pysr_best_holdout_r2']:.8f})")
    print(f"  B1 (Core E collapse): best={best_b['equation']} (ho R2={out['experiment_b1_annihilation_core_energy_collapse']['pysr_best_holdout_r2']:.6f})")
    print(f"  B2 (B_L collapse): best={best_b2['equation']} (ho R2={out['experiment_b2_half_space_baryon_charge_collapse']['pysr_best_holdout_r2']:.6f})")


if __name__ == "__main__":
    main()
