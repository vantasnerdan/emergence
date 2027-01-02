#!/usr/bin/env python3
"""P271 / attempt 0002: the spin-projected two-level clock, one reproducible replay.

Sections (same letters in the code and in results.json):
  A  benchmarks of the two existing solvers (P268 spherical six-ODE family, P271/0001 axial family)
  B  exact SU(2) weights (SymPy, rational arithmetic)
  C  levels at lambda = 1: E_sph(s), E_ax(s), Q = E_sph - E_ax, the static-projected gap
  D  exterior recoupling model on a shell (closed forms and one-dimensional quadrature)
  E  the scaling family in lambda = f_pi^2 / m_pi^2: the gap at lambda from both solvers at s/lambda^2
  F  radiative width: form factor, polarization current, inclusive five-Weyl factor
  G  results.json, with checks (`benchmarks`, `controls`) kept apart from results

Units f_pi = m_pi = 1, m_V = sqrt(3), g = 15 unless a scaling parameter lambda is stated.

Runner convention (scripts/verify_all.py): the runner copies the whole `proposals/` tree to a
temporary directory and runs this file there with no arguments. The two earlier solvers and
P271/0001/response.json are therefore located relative to this file; if they are missing the
run stops with a message. Nothing is written except `results.json` beside this file.

`--export-lower PATH` (not used by the runner) regenerates the s = 3/4 axial profile that the 3D
evolution starts from, through the P271/0001 export routine, writes it to PATH, compares it with
the archived `p271_lower.npz` (bytes, SHA-256, every array) and writes nothing else.

No check below is a bare `assert`, so the result does not depend on `python -O`.
The P268 solver guards `Omega < m_pi` with an assert although its own tail mass
sqrt(m_pi^2 - 2 Omega^2 / 3) stays real up to Omega = sqrt(3/2) m_pi; the s = 15/4 spherical state
has Omega = 1.007. `spherical_clock` below is that function copied without the guard, and it is
compared bit for bit with the original at Omega < m_pi.
"""
from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import math
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True  # importing the sibling solvers must not leave files beside them

import numpy as np
import scipy.integrate as spi
import sympy as sp
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq, root_scalar
from scipy.special import spherical_jn
from sympy.physics.quantum.cg import CG
from sympy.physics.wigner import wigner_6j

HERE = Path(__file__).resolve().parent
P271_0001 = HERE.parent / "0001"
P268_0001 = HERE.parents[2] / "P268-resolved-core-quantum-spectrum" / "attempts" / "0001"
SIBLINGS = {
    "P268/0001/verify_p268.py": P268_0001 / "verify_p268.py",
    "P271/0001/verify_p271.py": P271_0001 / "verify_p271.py",
    "P271/0001/response.json": P271_0001 / "response.json",
    "P271/0002/p271_lower.npz": HERE / "p271_lower.npz",
}
LOWER_PROFILE_SHA256 = "9952c0e5b775fb2fd13aab413c1aabca1bbc3675375669e5615c5d6dc9f765d7"

# ---- chosen inputs -------------------------------------------------------------------------------
M_PI = 1.0
M_V = math.sqrt(3.0)
G_OMEGA = 15.0
E4 = 0.1
WEYL_CHARGES = (1, 5, -7, -8, 9)
BETA = E4**2 * sum(q * q for q in WEYL_CHARGES) / (24.0 * math.pi**2)
LAMBDAS = (1, 2, 4)
S_LIST = (0.1875, 0.375, 0.75, 1.5, 2.5, 3.75)
SHELL_RADII = (1.25, 1.5, 2.0, 2.5)
# Section E. At fixed spin the scaled action gives E_lambda(s)/m_pi = lambda E_1(s/lambda^2), so the two levels
# at lambda are the lambda = 1 solvers at s = 15/(4 lambda^2) and 3/(4 lambda^2). TAYLOR_S: spins of the s -> 0 fit.
FAMILY_S = {lam: (3.75 / lam**2, 0.75 / lam**2) for lam in LAMBDAS}
TAYLOR_S = (0.046875, 0.09375, 0.1875, 0.375)
S_EXTRA = tuple(sorted(({x for pair in FAMILY_S.values() for x in pair} | set(TAYLOR_S)) - set(S_LIST)))
G_TABLE_K = (0.1, 0.2, 0.4, 0.6, 0.8, 1.0)
OMEGA_SPH_BRACKET_TOP = 1.2  # root bracket only; below sqrt(3/2), where the spherical tail mass vanishes
TAIL_FIT_RADIUS = 5.0  # where the pion tail amplitude is read off; plateau checked on 4 <= r <= 8
# Amplitude typed into the exploratory helper shell_model.py. Used in one labelled control only.
HELPER_TAIL_AMPLITUDE, HELPER_LAMBDA0 = 0.33200, 1.620833

CHECKS: dict[str, dict] = {"benchmarks": {}, "controls": {}}


class VerificationError(Exception):
    pass


def require(section: str, name: str, ok, value=None, target=None, tol=None, note=None) -> None:
    """Record one check; stop the run if it fails. Independent of `python -O`."""
    rec = {"pass": bool(ok)}
    for key, item in (("value", value), ("target", target), ("tolerance", tol), ("note", note)):
        if item is not None:
            rec[key] = item
    if name in CHECKS[section]:
        raise VerificationError(f"duplicate check name {name}")
    CHECKS[section][name] = rec
    if not ok:
        raise VerificationError(f"{section}: {name} FAILED: {json.dumps(rec)}")


def close(section: str, name: str, value: float, target: float, tol: float, note=None) -> None:
    require(section, name, math.isfinite(value) and abs(value - target) <= tol, value, target, tol, note)


def load_sibling(label: str):
    path = SIBLINGS[label]
    spec = importlib.util.spec_from_file_location(label.replace("/", "_").replace(".py", ""), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# =================================================================================================
# B. exact SU(2) weights
# =================================================================================================
def spin_matrices(j):
    d = int(2 * j + 1)
    m = [j - k for k in range(d)]
    jp = sp.zeros(d, d)
    for a in range(d):
        for b in range(d):
            if m[a] == m[b] + 1:
                jp[a, b] = sp.sqrt(j * (j + 1) - m[b] * (m[b] + 1))
    jm = jp.T
    return [(jp + jm) / 2, (jp - jm) / (2 * sp.I), sp.diag(*m)]


def quadrupole_operator(j):
    """T_ab = {I_a, I_b}/2 - I(I+1) delta_ab / 3."""
    mats = spin_matrices(j)
    d = int(2 * j + 1)
    s = j * (j + 1)
    return [[(mats[a] * mats[b] + mats[b] * mats[a]) / 2 - (sp.eye(d) * s / 3 if a == b else sp.zeros(d, d))
             for b in range(3)] for a in range(3)]


def transition_weight(i3, a, m, b, mp):
    """|<I'=1/2, i3+a; J'=1/2, mp| D^1_{ab} |I=3/2, i3; J=3/2, m>|^2 by Wigner-Eckart on SU(2) x SU(2)."""
    hi, lo = sp.Rational(3, 2), sp.Rational(1, 2)
    return (sp.Rational(2 * hi + 1, 2 * lo + 1) * CG(hi, i3, 1, a, lo, i3 + a).doit() ** 2
            * CG(hi, m, 1, b, lo, mp).doit() ** 2)


def recoupling_weights(I, l, K):
    """(2R+1)(2K+1) {I 1 R; l I K}^2 for R = I-1, I, I+1 (R >= 0)."""
    out = []
    for R in (I - 1, I, I + 1):
        if R < 0:
            continue
        try:
            value = (2 * R + 1) * (2 * K + 1) * wigner_6j(I, 1, R, l, I, K) ** 2
        except ValueError:  # triangle rule violated
            value = 0
        out.append(sp.nsimplify(value))
    return out


def exact_weights() -> dict:
    half, three_half, five_half = sp.Rational(1, 2), sp.Rational(3, 2), sp.Rational(5, 2)
    R = sp.Rational
    out: dict = {"T_contraction": {}}
    expected = {half: (0, R(3, 8), 0), three_half: (R(15, 2), R(75, 8), R(4, 5)),
                five_half: (R(140, 3), R(1225, 24), R(32, 35))}
    for j, (tt_expected, classical_expected, ratio_expected) in expected.items():
        t = quadrupole_operator(j)
        d = int(2 * j + 1)
        tt = sum((t[a][b] * t[a][b] for a in range(3) for b in range(3)), sp.zeros(d, d)).applyfunc(sp.simplify)
        s = j * (j + 1)
        classical = R(2, 3) * s**2
        ok = (tt == tt[0, 0] * sp.eye(d) and tt[0, 0] == tt_expected and tt[0, 0] == R(2, 3) * s**2 - s / 2
              and classical == classical_expected and sp.nsimplify(tt[0, 0] / classical) == ratio_expected)
        require("controls", f"B_TT_I={j}", ok, note="T:T scalar, quantum value, classical 2 s^2/3 and their ratio")
        out["T_contraction"][str(j)] = {"T:T": str(tt[0, 0]), "classical_2s^2/3": str(classical),
                                       "quantum_over_classical": str(sp.nsimplify(tt[0, 0] / classical))}
    # I = 1/2: {I_a, I_b}/2 = delta_ab/4, so every component of T vanishes
    t_half = quadrupole_operator(half)
    require("controls", "B_T_vanishes_I=1/2", all(t_half[a][b] == sp.zeros(2, 2) for a in range(3) for b in range(3)))
    # Clifford structure at I = 3/2: (e:T)^2 = (3/2)(e:e) for every symmetric trace-free e
    t = quadrupole_operator(three_half)
    e = sp.symbols("e11 e22 e12 e13 e23", real=True)
    emat = sp.Matrix([[e[0], e[2], e[3]], [e[2], e[1], e[4]], [e[3], e[4], -e[0] - e[1]]])
    contracted = sum((emat[a, b] * t[a][b] for a in range(3) for b in range(3)), sp.zeros(4, 4))
    ee = sum(emat[a, b] ** 2 for a in range(3) for b in range(3))
    clifford = (contracted * contracted - R(3, 2) * ee * sp.eye(4)).applyfunc(sp.expand) == sp.zeros(4, 4)
    require("controls", "B_clifford_I=3/2", clifford, note="(e:T)^2 = (3/2)(e:e), five free components")
    out["clifford_(e:T)^2=(3/2)(e:e)"] = bool(clifford)
    # transition weights
    d00 = transition_weight(half, 0, half, 0, half)
    require("controls", "B_D00_squared", d00 == R(2, 9), str(d00), "2/9")
    out["|<1/2|D_00|3/2>|^2"] = str(d00)
    out["transition_weight_by_I_n"] = {}
    for i3, want in ((three_half, 0), (half, R(1, 3)), (-half, R(1, 3)), (-three_half, 0)):
        total = sum(transition_weight(i3, 0, half, b, half + b) for b in (-1, 0, 1) if abs(half + b) <= half)
        require("controls", f"B_transition_I_n={i3}", total == want, str(total), str(want),
                note="summed over the spherical component b and final spin, initial J_z = 1/2")
        out["transition_weight_by_I_n"][str(i3)] = str(total)
    out["bright_weight_by_initial_J_z"] = {}
    for m in (three_half, half, -half, -three_half):
        total = sum(transition_weight(half, 0, m, b, m + b) for b in (-1, 0, 1) if abs(m + b) <= half)
        require("controls", f"B_bright_J_z={m}", total == R(1, 3), str(total), "1/3")
        out["bright_weight_by_initial_J_z"][str(m)] = str(total)
    # rotor recoupling weights for the pion tail, ascending R
    expected_rec = {(half, 1, 0): [R(1, 3), R(2, 3)], (half, 1, 2): [0, 0],
                    (three_half, 1, 0): [R(1, 6), R(1, 3), R(1, 2)],
                    (three_half, 1, 2): [R(5, 12), R(8, 15), R(1, 20)],
                    (three_half, 3, 2): [0, R(1, 5), R(4, 5)]}
    out["recoupling_(I,l,K)"] = {}
    for key, want in expected_rec.items():
        got = recoupling_weights(*key)
        label = "I=%s,l=%s,K=%s" % key
        require("controls", f"B_recoupling_{label}", got == want, [str(x) for x in got], [str(x) for x in want])
        out["recoupling_(I,l,K)"][label] = [str(x) for x in got]
    out["_floats"] = {"quantum_over_classical_I=3/2": float(R(4, 5)), "bright": float(R(1, 3)),
                      "K0_I=1/2": [float(x) for x in expected_rec[(half, 1, 0)]],
                      "K0_I=3/2": [float(x) for x in expected_rec[(three_half, 1, 0)]]}
    return out


def e2_spin_factor():
    """(3/10) sum |<1/2| V_a J_b + V_b J_a |3/2>|^2 / sum |<1/2| V_l |3/2>|^2 for a vector operator V."""
    half, three_half = sp.Rational(1, 2), sp.Rational(3, 2)
    j3 = spin_matrices(three_half)
    m1, m3 = [half, -half], [three_half - n for n in range(4)]
    tq = {q: sp.Matrix(2, 4, lambda a, b: CG(three_half, m3[b], 1, q, half, m1[a]).doit()) for q in (1, 0, -1)}
    tc = [(tq[-1] - tq[1]) / sp.sqrt(2), sp.I * (tq[-1] + tq[1]) / sp.sqrt(2), tq[0]]
    norm = lambda mat: sp.simplify(sum(abs(e) ** 2 for e in mat))
    n_t = sum(norm(tc[l]) for l in range(3))
    n_o = sum(norm(tc[a] * j3[b] + tc[b] * j3[a]) for a in range(3) for b in range(3))
    return sp.nsimplify(sp.Rational(3, 10) * n_o / n_t)


# =================================================================================================
# spherical six-ODE family: P268/0001 solve_toroidal_B2_clock without its `assert Omega < m_pi`
# =================================================================================================
def spherical_clock(mV, g_w, m_pi, Omega, include_toroidal=True, R_max=16.0, tol=1e-8) -> dict:
    if not (0.0 <= Omega and Omega * Omega < 1.5 * m_pi * m_pi):
        raise ValueError(f"spherical tail mass is not real at Omega = {Omega}")
    c_coup = g_w / (2.0 * math.pi**2)
    k_eff = math.sqrt(m_pi**2 - (2.0 / 3.0) * (Omega**2))
    r_min = 1e-3
    r_mesh = np.unique(np.concatenate([np.geomspace(r_min, 2.0, 150), np.linspace(2.0, R_max, 150)]))
    tor_flag = 1.0 if include_toroidal else 0.0

    def ode(r, y):
        F, Fp, w, wp, psi, psip = y
        sF = np.sin(F)
        s2F = np.sin(2.0 * F)
        Fpp = (
            -2.0 * Fp / r
            + s2F / (r**2)
            + (m_pi**2) * sF
            - (1.0 / 3.0) * (Omega**2) * s2F
            + c_coup * wp * (sF**2) / (r**2)
            - tor_flag * (2.0 / 3.0) * c_coup * (Omega**2) * psip * (sF**2) / (r**2)
        )
        wpp = -2.0 * wp / r + (mV**2) * w + c_coup * Fp * (sF**2) / (r**2)
        psipp = (2.0 / (r**2) + mV**2) * psi + tor_flag * c_coup * Fp * (sF**2)
        return np.vstack([Fp, Fpp, wp, wpp, psip, psipp])

    def bc(ya, yb):
        Fa, Fpa, wa, wpa, psia, psipa = ya
        Fb, Fpb, wb, wpb, psib, psipb = yb
        bc_F0 = (Fa - math.pi) - Fpa * r_min
        bc_w0 = wpa - (1.0 / 3.0) * (mV**2 * wa + c_coup * (Fpa**3)) * r_min
        bc_psi0 = psipa - (2.0 / r_min) * psia - 0.2 * (mV**2 * psia + tor_flag * c_coup * (Fpa**3) * (r_min**2)) * r_min
        kr = k_eff * R_max
        slope_F = (kr**2 + 2.0 * kr + 2.0) / (R_max * (1.0 + kr))
        slope_psi = mV + 1.0 / (R_max * (1.0 + mV * R_max))
        return np.array([
            bc_F0,
            bc_w0,
            bc_psi0,
            Fpb + slope_F * Fb,
            wpb + (mV + 1.0 / R_max) * wb,
            psipb + slope_psi * psib,
        ])

    F0 = 2.0 * np.arctan((0.8 / r_mesh) ** 2) * np.exp(-0.4 * k_eff * r_mesh)
    w0 = 0.8 * np.exp(-0.5 * mV * r_mesh) / (1.0 + r_mesh**2)
    psi0 = (0.2 if include_toroidal else 0.0) * (r_mesh**2) * np.exp(-mV * r_mesh) / (1.0 + r_mesh**2)
    y0 = np.vstack([F0, np.gradient(F0, r_mesh), w0, np.gradient(w0, r_mesh), psi0, np.gradient(psi0, r_mesh)])
    sol = spi.solve_bvp(ode, bc, r_mesh, y0, tol=tol, bc_tol=1e-10, max_nodes=25000)
    if not sol.success:
        raise RuntimeError(f"Toroidal B2 BVP failed at Omega={Omega}: {sol.message}")

    edges = np.geomspace(r_min, R_max, 251)
    gl_x, gl_w = np.polynomial.legendre.leggauss(8)
    r_q = np.concatenate([0.5 * (a + b) + 0.5 * (b - a) * gl_x for a, b in zip(edges[:-1], edges[1:])])
    w_q = np.concatenate([0.5 * (b - a) * gl_w for a, b in zip(edges[:-1], edges[1:])])
    F, Fp, w, wp, psi, psip = sol.sol(r_q)
    sF = np.sin(F)
    vol_w = 4.0 * math.pi * (r_q**2) * w_q

    E2 = math.fsum(vol_w * 0.5 * (Fp**2 + 2.0 * (sF**2) / (r_q**2)))
    E_mpi = math.fsum(vol_w * (m_pi**2) * (1.0 - np.cos(F)))
    E_gw = math.fsum(vol_w * 0.5 * (wp**2))
    E_mw = math.fsum(vol_w * 0.5 * (mV**2) * (w**2))
    b0_d = -(1.0 / (2.0 * math.pi**2)) * Fp * (sF**2) / (r_q**2)
    E_int = math.fsum(vol_w * g_w * w * b0_d)
    B_num = math.fsum(vol_w * b0_d)
    r_rms = math.sqrt(math.fsum(vol_w * (r_q**2) * b0_d) / B_num)

    Lam_pi = math.fsum(vol_w * (2.0 / 3.0) * (sF**2))
    Lam_tor_kin = (8.0 * math.pi / 3.0) * math.fsum(w_q * (psip**2 + 2.0 * (psi**2) / (r_q**2)))
    Lam_tor_mass = (8.0 * math.pi / 3.0) * math.fsum(w_q * (mV**2) * (psi**2))
    Lam_tor_int = (8.0 * math.pi / 3.0) * math.fsum(w_q * g_w * (r_q**2) * b0_d * psi)
    Lam_tor = Lam_tor_kin + Lam_tor_mass
    Lam_full = Lam_pi + Lam_tor

    virial = (E2 + 3.0 * E_mpi) - (
        E_gw + 3.0 * E_mw + 1.5 * (Omega**2) * Lam_pi + 0.5 * (Omega**2) * (Lam_tor_kin - Lam_tor_mass)
    )
    E_stat = E2 + E_mpi + E_gw + E_mw
    E_tot = E_stat + 0.5 * (Omega**2) * Lam_full
    J = Omega * Lam_full
    return {
        "Omega": Omega,
        "include_toroidal": include_toroidal,
        "B_err": abs(B_num - 1.0),
        "r_rms": r_rms,
        "M_stat": E_stat,
        "E_tot": E_tot,
        "J": J,
        "Lambda_pi": Lam_pi,
        "Lambda_toroidal": Lam_tor,
        "Lambda_full": Lam_full,
        "gauss_w0_rel": abs(E_int - 2.0 * (E_gw + E_mw)) / E_int,
        "gauss_tor_rel": abs(Lam_tor - Lam_tor_int) / max(1e-30, Lam_tor_int) if include_toroidal else 0.0,
        "virial_rel": abs(virial) / E2,
        "sol": sol,
    }


SPHERICAL_KEYS = ("M_stat", "E_tot", "J", "Lambda_pi", "Lambda_toroidal", "Lambda_full", "B_err", "r_rms",
                  "gauss_w0_rel", "gauss_tor_rel", "virial_rel")


def spherical_fixed_spin(s: float, lambda0: float) -> dict:
    """Spherical state with J = Omega Lambda(Omega) = sqrt(s)."""
    j = math.sqrt(s)
    cache = {}

    def mismatch(om):
        cache[om] = spherical_clock(M_V, G_OMEGA, M_PI, om)
        return cache[om]["J"] - j

    # Lambda(Omega) lies between Lambda(0) and 2 Lambda(0) on this branch, which brackets the root.
    om = brentq(mismatch, 0.5 * j / lambda0, OMEGA_SPH_BRACKET_TOP, xtol=1e-11, rtol=1e-13)
    return cache[om] if om in cache else spherical_clock(M_V, G_OMEGA, M_PI, om)


def axial_fixed_spin(module, s_list):
    """P271/0001 main(): same Omega ladder, brackets and warm starts, with more spin targets."""
    solver = module.Axial()
    x = np.zeros(solver.size)
    family, states = [], []
    for om in (0., .45, .70, .85, .92, .97, .99, .997):
        x, rec = solver.solve(om, x)
        family.append(rec)
        states.append(x.copy())
        if rec["J"] >= module.TARGETS[1] + .025:
            break
    rows, root_states = [], {}
    for s in s_list:
        target = math.sqrt(s)
        indices = [i for i, row in enumerate(family) if row["J"] >= target]
        if not indices:
            raise VerificationError(f"axial branch does not reach s = {s}")
        i = indices[0]
        lo, hi = family[i - 1]["Omega"], family[i]["Omega"]
        guess = states[i].copy()
        cache = {lo: (states[i - 1], family[i - 1]), hi: (states[i], family[i])}

        def spin(om):
            nonlocal guess
            if om in cache:
                return cache[om][1]["J"] - target
            guess, rec = solver.solve(om, guess)
            cache[om] = (guess.copy(), rec)
            return rec["J"] - target

        root = root_scalar(spin, bracket=(lo, hi), xtol=1.e-7)
        rows.append(dict(cache[root.root][1], s=s, target=target))
        root_states[s] = cache[root.root][0].copy()
    return solver.spec, family, rows, solver, root_states


def export_lower_profile(solver, state, omega, path: Path) -> dict:
    """Write the s = 3/4 axial profile with the P271/0001 export routine and compare with the archive."""
    path = Path(path)
    if path.resolve() == SIBLINGS["P271/0002/p271_lower.npz"].resolve():
        raise VerificationError("--export-lower must not point at the archived p271_lower.npz")
    solver.export(state, omega, path)
    new_bytes, old_bytes = path.read_bytes(), SIBLINGS["P271/0002/p271_lower.npz"].read_bytes()
    report = {"path": str(path), "bytes": len(new_bytes), "sha256": hashlib.sha256(new_bytes).hexdigest(),
              "archived_bytes": len(old_bytes), "archived_sha256": hashlib.sha256(old_bytes).hexdigest(),
              "byte_identical": new_bytes == old_bytes}
    with np.load(path, allow_pickle=False) as new, np.load(SIBLINGS["P271/0002/p271_lower.npz"],
                                                           allow_pickle=False) as old:
        if sorted(new.files) != sorted(old.files):
            raise VerificationError(f"exported arrays differ in name: {sorted(set(new.files) ^ set(old.files))}")
        report["same_array_order"] = list(new.files) == list(old.files)
        worst, worst_name, bitwise = 0.0, None, 0
        for name in old.files:
            a, b = new[name], old[name]
            if a.shape != b.shape or a.dtype != b.dtype:
                raise VerificationError(f"exported array {name}: shape or dtype differs")
            if a.dtype.kind in "US":
                if str(a) != str(b):
                    raise VerificationError(f"exported text entry {name} differs")
                bitwise += 1
                continue
            diff = float(np.max(np.abs(a - b))) if a.size else 0.0
            bitwise += int(np.array_equal(a, b))
            if diff > worst:
                worst, worst_name = diff, name
        report.update(arrays=len(old.files), arrays_bitwise_equal=bitwise, max_abs_array_difference=worst,
                      worst_array=worst_name, tolerance=1e-12)
    if not (report["byte_identical"] or worst <= 1e-12):
        raise VerificationError(f"exported lower profile differs from the archive: {json.dumps(report)}")
    return report


# =================================================================================================
# D. exterior recoupling model
# =================================================================================================
def yukawa_dipole(m, r):
    """Decaying l = 1 solution of (-Laplace + m^2) u = 0: (1 + m r) exp(-m r) / r^2."""
    return (1.0 + m * r) * np.exp(-m * r) / (r * r)


def decay_rate(m, r):
    """L_m(r) = -D_m'(r) / D_m(r) for D_m = yukawa_dipole(m, .)."""
    return 2.0 / r + m * m * r / (1.0 + m * r)


class Exterior:
    """Pion tail u = C D_1(r) outside the shell r_s, following a rotor of total inertia L0.

    Lambda_t = (8 pi/3) int_{r_s}^inf r^2 u^2 dr,  Lambda_c = L0 - Lambda_t,
    S(k) = <w^2/(w^2 - nu^2)> with k = sqrt(1 - nu^2), the average taken in the spectral measure of u
    for the exterior l = 1 operator with u held on the shell; Phi(delta) = <w/(w + delta)>.
    """

    def __init__(self, rs, amplitude, inertia):
        self.rs, self.C, self.L0 = rs, amplitude, inertia
        self.cs = amplitude * yukawa_dipole(1.0, rs)
        self.nu2 = amplitude**2 * math.exp(-2.0 * rs) * (2.0 + rs) / (2.0 * rs)
        self.Lt = 8.0 * math.pi / 3.0 * self.nu2
        self.Lc = inertia - self.Lt

    def nu2_quad(self):
        return spi.quad(lambda r: r * r * (self.C * yukawa_dipole(1.0, r)) ** 2, self.rs, np.inf,
                        epsabs=1e-16, epsrel=1e-13)[0]

    def overlap_quad(self, k):
        """c_s int_{r_s}^inf r^2 u D_k(r)/D_k(r_s) dr by quadrature (the model's own definition)."""
        rs = self.rs
        ratio = lambda r: (1 + k * r) / (1 + k * rs) * np.exp(-k * (r - rs)) * rs * rs / (r * r)
        integral = spi.quad(lambda r: r * r * self.C * yukawa_dipole(1.0, r) * ratio(r), rs,
                            rs + 60.0 / max(k, 1.0) + 40.0, epsabs=1e-16, epsrel=1e-12, limit=200)[0]
        return self.cs * integral

    def overlap_green(self, k):
        """Same overlap from the Green identity r_s^2 c_s^2 (L_k - L_1) = -(1 - k^2) * overlap."""
        return self.rs**2 * self.cs**2 * (decay_rate(1.0, self.rs) - decay_rate(k, self.rs)) / (1.0 - k * k)

    def S(self, k):
        """Green identity with the factor (1 - k) cancelled analytically; regular at k = 1."""
        rs = self.rs
        return 2.0 * (1.0 + rs) * (1.0 + k + k * rs) / ((1.0 + k) * (1.0 + k * rs) * (2.0 + rs))

    def Phi(self, delta):
        if delta == 0.0:
            return 1.0
        a = abs(delta)
        # w/(w+a) = (2a/pi) int_0^inf [w^2/(w^2+y^2)] dy/(y^2+a^2). With y = a sinh v the integrand is
        # S/cosh v, smooth for every a (y = a tan t leaves a layer of width a at t = pi/2 when a is small).
        value = spi.quad(lambda v: self.S(math.sqrt(1.0 + (a * math.sinh(v)) ** 2)) / math.cosh(v), 0.0, 45.0,
                         epsabs=1e-14, epsrel=1e-13, limit=400)[0] * 2.0 / math.pi
        if delta > 0:
            return value
        if a >= 1.0:
            raise ValueError("Phi(delta) needs delta > -m_pi")
        return 2.0 * self.S(math.sqrt(1.0 - a * a)) - value  # w/(w-a) = 2 w^2/(w^2-a^2) - w/(w+a)

    def spectral_average(self, fun):
        """<fun(w)> from the spectral density read off the cut of S at nu^2 > 1 (k = -i p, w^2 = 1 + p^2)."""
        rs = self.rs
        norm = (2.0 / math.pi) * (2.0 * (1.0 + rs) / (2.0 + rs)) * rs * (1.0 + rs)

        def integrand(p):
            return norm * p**4 / ((1.0 + p * p) ** 2 * (1.0 + rs * rs * p * p)) * fun(math.sqrt(1.0 + p * p))

        return (spi.quad(integrand, 0.0, 1.0, epsabs=1e-14, epsrel=1e-13, limit=200)[0]
                + spi.quad(integrand, 1.0, np.inf, epsabs=1e-14, epsrel=1e-13, limit=200)[0])

    def Phi_spectral(self, delta):
        """Independent route to <w/(w + delta)>, valid for either sign with delta > -m_pi."""
        return self.spectral_average(lambda w: w / (w + delta))

    def bare(self, R, I):
        """Bare rotor splitting E_R - E_I on the core inertia."""
        return (R * (R + 1) - I * (I + 1)) / (2.0 * self.Lc)

    def level_gap(self, weights, f, gap, d52):
        """E_{3/2} - E_{1/2} of E_I = I(I+1)/(2 Lc) - (3 Lt/4) sum_R w_R delta_R^2 f(D_R): bare splittings
        delta_R in the numerator; denominators D = +gap (1/2 -> 3/2), -gap (3/2 -> 1/2), d52 (3/2 -> 5/2)."""
        w_low_up, w_up_down, w_up_up = weights
        strength = 0.75 * self.Lt
        bare = self.bare
        lower = 0.75 / (2 * self.Lc) - strength * w_low_up * bare(1.5, .5) ** 2 * f(gap)
        upper = 3.75 / (2 * self.Lc) - strength * (w_up_down * bare(.5, 1.5) ** 2 * f(-gap)
                                                  + w_up_up * bare(2.5, 1.5) ** 2 * f(d52))
        return upper - lower

    def gaps(self, weights):
        """Static-limit gap and the self-consistent recoupled gap (K = 0, l = 1 channel)."""
        static = self.level_gap(weights, lambda d: 1.0, 0.0, 0.0)
        bare_52 = brentq(lambda g: self.level_gap(weights, self.Phi, g, self.bare(2.5, 1.5)) - g, 0.01, 0.9999,
                         xtol=1e-14, rtol=1e-13)
        scaled_52 = brentq(lambda g: self.level_gap(weights, self.Phi, g, g * 5 / 3) - g, 0.01, 0.9999,
                           xtol=1e-14, rtol=1e-13)
        return static, bare_52, scaled_52

    def leading_shift(self, inverse_w):
        """First order in delta/w: Phi = 1 - delta <1/w>, third moments sum_R w_R delta_R^3 = (1 + 5 s/3)/Lc^3,
        whose difference between I = 3/2 and 1/2 is 5/Lc^3, times 3 Lt/4."""
        return 3.75 * self.Lt * inverse_w / self.Lc**3

    def linearized_shift(self, weights, inverse_w):
        """The level formula itself with Phi(delta) -> 1 - delta <1/w> and bare denominators, minus its static limit."""
        return (self.level_gap(weights, lambda d: 1.0 - d * inverse_w, self.bare(1.5, .5), self.bare(2.5, 1.5))
                - self.level_gap(weights, lambda d: 1.0, 0.0, 0.0))


# =================================================================================================
# F. static-profile radial integrals and the width
# =================================================================================================
def ff_right(x):
    return spherical_jn(0, x) + spherical_jn(2, x)


def ff_wrong(x):
    return spherical_jn(0, x) - spherical_jn(2, x)


class StaticProfile:
    """Radial integrals on the BVP mesh (8-point Gauss per interval, compensated sums)."""

    def __init__(self, sol):
        self.sol = sol
        edges = sol.x
        x, w = leggauss(8)
        h = np.diff(edges)
        self.r = (0.5 * (edges[:-1] + edges[1:])[:, None] + 0.5 * h[:, None] * x[None, :]).ravel()
        self.w = (0.5 * h[:, None] * w[None, :]).ravel()
        F, _, _, ap, psi, psip = sol.sol(self.r)
        self.sF, self.ap, self.psi, self.psip = np.sin(F), ap, psi, psip
        rm = float(edges[0])
        Fm, _, _, apm, _, psipm = sol.sol(rm)
        # integrands behave as r^4 below the first mesh point
        self.inner_d = rm**2 * math.sin(Fm) * apm * rm / 5
        self.inner_p = rm**2 * math.sin(Fm) * psipm * rm / 5
        self.I_d = math.fsum(self.w * self.r**2 * self.sF * ap) + self.inner_d
        self.I_p = math.fsum(self.w * self.r**2 * self.sF * psip) + self.inner_p
        self.d = -(4 * math.pi / 3) * self.I_d        # dipole integral
        self.R_P = (4 * math.pi / 3) * self.I_p       # polarization-current integral
        gamma = (4 * math.pi / 15) * math.fsum(self.w * self.sF * (self.r**2 * psip - 2 * self.r * psi))
        self.beta2 = self.R_P / 2 - gamma             # symmetric (E2) first moment of the polarization
        R = float(edges[-1])
        FR, _, _, apR, _, _ = sol.sol(R)
        # beyond the box the integrand falls as exp(-(1 + m_V) r)
        self.tail_rel = abs(R**2 * math.sin(FR) * apR / (1.0 + M_V) / self.I_d)
        self.inner_rel = abs(self.inner_d / self.I_d)

    def G(self, k, ff=ff_right):
        return (math.fsum(self.w * self.r**2 * self.sF * self.ap * ff(k * self.r)) + self.inner_d) / self.I_d

    def G_P(self, k):
        return (math.fsum(self.w * self.r**2 * self.sF * self.psip * ff_right(k * self.r)) + self.inner_p) / self.I_p

    def G_E2(self, k):
        j1, j3 = spherical_jn(1, k * self.r), spherical_jn(3, k * self.r)
        hh, gg = self.psip / self.r, self.psip / self.r - 2 * self.psi / self.r**2
        return 2 * math.pi * math.fsum(self.w * self.r**2 * self.sF * (hh * j1 - 2 * gg * (j1 + j3) / 5)) / (k * self.beta2)

    def moment(self, n):
        """<r^n>_w with the weight r^2 sin F a' of the dipole integral (n > 0)."""
        return math.fsum(self.w * self.r ** (n + 2) * self.sF * self.ap) / self.I_d

    def tail_inertia(self, rs):
        """(8 pi/3) int_{rs}^{R} r^2 sin^2 F dr of the actual profile."""
        value = spi.quad(lambda r: r * r * math.sin(float(self.sol.sol(r)[0])) ** 2, rs, float(self.sol.x[-1]),
                         epsabs=1e-14, epsrel=1e-10, limit=400)[0]
        return 8 * math.pi / 3 * value


def kint(gfun, omega, xmin=0.0, n=64):
    """int_{xmin}^1 (K(x) - 1)/x dx, K = (1-x)^{3/2} [G(omega sqrt(1-x))/G(omega)]^2, with x = 1 - t^2."""
    tmax = math.sqrt(1 - xmin)
    x, w = leggauss(n)
    t = 0.5 * tmax * (x + 1)
    wt = 0.5 * tmax * w
    g0 = gfun(omega)
    values = [2 * ti * (ti**3 * (gfun(omega * ti) / g0) ** 2 - 1) / (1 - ti * ti) for ti in t]
    return math.fsum(wt * np.array(values))


def width(eta, lam, omega, d_tilde, gfun, mu=None, integral=None) -> dict:
    """Widths for coupling eta defined at the subtraction scale mu (default mu = omega)."""
    d = math.sqrt(lam) * d_tilde
    gamma0 = eta**2 * omega**3 * d * d / (9 * math.pi)
    g_omega = gfun(omega)
    gamma_m1 = gamma0 * g_omega**2
    if integral is None:
        integral = kint(gfun, omega)
    mu = omega if mu is None else mu
    factor = 1 + BETA * (math.log(omega**2 / mu**2) + integral)
    return {"Gamma0": gamma0, "G_omega": g_omega, "Gamma_M1": gamma_m1, "K_integral": integral,
            "inclusive_factor": factor, "Gamma_incl": gamma_m1 * factor}


# =================================================================================================
def main(export_lower=None) -> None:
    t0 = time.perf_counter()
    timing = {}
    missing = [label for label, path in SIBLINGS.items() if not path.is_file()]
    if missing:
        raise SystemExit("verify_p271_quantum.py needs the earlier attempts and p271_lower.npz beside it in the "
                         f"proposals/ tree (the repository runner copies the whole tree). Missing: {missing}")
    p268 = load_sibling("P268/0001/verify_p268.py")
    p271 = load_sibling("P271/0001/verify_p271.py")
    response = json.loads(SIBLINGS["P271/0001/response.json"].read_text())["sources"][0]
    inputs = {
        "units": "f_pi = m_pi = 1 (chosen point); Heaviside-Lorentz; signature +---",
        "m_pi": M_PI, "f_pi": 1.0, "m_V": M_V, "g_omega": G_OMEGA,
        "e4": E4, "weyl_charges": list(WEYL_CHARGES), "sum_q2": sum(q * q for q in WEYL_CHARGES), "beta": BETA,
        "eta": "symbol; every width is reported per eta^2 and Q as Q * eta^2",
        "subtraction_scale": "mu = omega",
        "lambda_definition": "lambda = f_pi^2/m_pi^2 at fixed m_V/m_pi = sqrt(3), g m_pi/f_pi = 15",
        "lambda_values": list(LAMBDAS), "s_values": list(S_LIST), "shell_radii": list(SHELL_RADII),
        "spherical_solver": {"R_max": 16.0, "tol": 1e-8, "r_min": 1e-3},
        "tail_fit_radius": TAIL_FIT_RADIUS,
        "sibling_sha256": {label: hashlib.sha256(path.read_bytes()).hexdigest() for label, path in SIBLINGS.items()},
    }
    require("controls", "inputs_match_P271_module", p271.G == G_OMEGA and abs(p271.MV2 - M_V**2) < 1e-15,
            note="P271/0001 hard-codes g = 15, m_V^2 = 3")

    # ------------------------------------------------------------------------------------------ B
    t = time.perf_counter()
    weights = exact_weights()
    wf = weights.pop("_floats")
    timing["B_exact_weights"] = time.perf_counter() - t

    # ------------------------------------------------------------------------------------------ A
    t = time.perf_counter()
    static = spherical_clock(M_V, G_OMEGA, M_PI, 0.0)
    M0, L0 = static["M_stat"], static["Lambda_full"]
    rigid = 1.5 / L0
    close("benchmarks", "static_M", M0, 26.751675, 1e-6)
    close("benchmarks", "static_Lambda0", L0, 1.620833, 1e-6)
    close("benchmarks", "rigid_gap_3_over_2Lambda0", rigid, 0.925450, 1e-6)
    original = p268.solve_toroidal_B2_clock(M_V, G_OMEGA, M_PI, 0.0, include_toroidal=True)
    require("controls", "A_spherical_copy_bitwise_static",
            all(static[k] == original[k] for k in SPHERICAL_KEYS) and np.array_equal(static["sol"].y, original["sol"].y),
            tol=0.0, note="copy without the Omega < m_pi assert against P268/0001 at Omega = 0: every output and the mesh solution")

    # ------------------------------------------------------------------------------------------ C
    sph = {}
    for s in S_LIST + S_EXTRA:
        rec = spherical_fixed_spin(s, L0)
        sph[s] = rec
        require("controls", f"C_spherical_state_s={s}",
                rec["B_err"] < 1e-7 and rec["gauss_w0_rel"] < 1e-6 and rec["gauss_tor_rel"] < 1e-6
                and rec["virial_rel"] < 1e-7 and abs(rec["J"] - math.sqrt(s)) < 1e-10,
                {k: rec[k] for k in ("B_err", "gauss_w0_rel", "gauss_tor_rel", "virial_rel")},
                tol={"B_err": 1e-7, "gauss": 1e-6, "virial_rel": 1e-7, "J": 1e-10},
                note="baryon number, two Gauss laws, finite-Omega virial identity, spin constraint")
    om_low = sph[0.75]["Omega"]
    original = p268.solve_toroidal_B2_clock(M_V, G_OMEGA, M_PI, om_low, include_toroidal=True)
    require("controls", "A_spherical_copy_bitwise_s=0.75", all(sph[0.75][k] == original[k] for k in SPHERICAL_KEYS),
            om_low, tol=0.0, note="same comparison on the rotating s = 3/4 state (Omega < m_pi)")
    require("controls", "C_upper_spherical_state_above_P268_guard", sph[3.75]["Omega"] > M_PI,
            sph[3.75]["Omega"], note="Omega_sph(15/4) > m_pi: the state the P268 assert excludes; tail mass "
            f"sqrt(1 - 2 Omega^2/3) = {math.sqrt(1 - 2 * sph[3.75]['Omega'] ** 2 / 3):.6f} is real")
    timing["A_C_spherical"] = time.perf_counter() - t

    t = time.perf_counter()
    axial_log = io.StringIO()
    with contextlib.redirect_stdout(axial_log):
        ax_spec, ax_family, ax_rows, ax_solver, ax_states = axial_fixed_spin(p271, S_LIST + S_EXTRA)
    timing["A_C_axial"] = time.perf_counter() - t
    ax = {row["s"]: row for row in ax_rows}
    # the archived lower-branch profile used by the 3D evolution is this solve's s = 3/4 state
    lower_sha = hashlib.sha256(SIBLINGS["P271/0002/p271_lower.npz"].read_bytes()).hexdigest()
    require("controls", "A_lower_profile_npz_sha256", lower_sha == LOWER_PROFILE_SHA256, lower_sha,
            LOWER_PROFILE_SHA256, note="p271_lower.npz, the s = 3/4 axial profile the 3D evolution starts from")
    with np.load(SIBLINGS["P271/0002/p271_lower.npz"], allow_pickle=False) as npz:
        for key in ("Omega", "J", "E"):
            close("controls", f"A_lower_profile_npz_{key}_vs_axial_s=0.75", ax[0.75][key], float(npz[key]), 1e-9,
                  note="this run's axial s = 3/4 state against the scalar stored in p271_lower.npz")
    if export_lower is not None:
        with contextlib.redirect_stdout(axial_log):
            report = export_lower_profile(ax_solver, ax_states[0.75], ax[0.75]["Omega"], export_lower)
        print(json.dumps(report, indent=2))
        print("exported lower profile: " + ("byte-identical to p271_lower.npz" if report["byte_identical"] else
              "bytes differ from p271_lower.npz; every array agrees within 1e-12"))
        return
    close("benchmarks", "P271_0001_E_ax_s=0.75", ax[0.75]["E"], 26.9774307655, 1e-8)
    close("benchmarks", "P271_0001_E_ax_s=3.75", ax[3.75]["E"], 27.7782216636, 1e-8)
    axial_gap = ax[3.75]["E"] - ax[0.75]["E"]
    close("benchmarks", "classical_axial_gap", axial_gap, 0.8007909, 1e-7)
    require("controls", "A_axial_family_baryon_number", max(abs(row["B"] - 1) for row in ax_family + ax_rows) < 2e-4,
            max(abs(row["B"] - 1) for row in ax_family + ax_rows), 0.0, 2e-4)
    close("controls", "A_axial_static_mass_vs_spherical", ax_family[0]["E"], M0, 3e-6,
          note="two discretizations of the same static soliton; the offset enters Q(s) and is tabulated")
    close("controls", "A_axial_static_inertia_vs_spherical", ax_family[0]["Lambda"], L0, 2e-6)
    static_offset = M0 - ax_family[0]["E"]

    def level_row(s):
        a, b = sph[s], ax[s]
        Q = a["E_tot"] - b["E"]
        return {
            "s": s, "Omega_sph": a["Omega"], "Lambda_sph": a["Lambda_full"], "E_sph": a["E_tot"],
            "Omega_ax": b["Omega"], "Lambda_ax": b["Lambda"], "E_ax": b["E"],
            "E_ax_V_plus_s_over_2Lambda": b["V"] + s / (2 * b["Lambda"]), "J_ax_minus_sqrt_s": b["J"] - b["target"],
            "Q": Q, "Q_over_s2": Q / s**2,
            "Q_static_offset_removed": Q - static_offset, "Q_static_offset_removed_over_s2": (Q - static_offset) / s**2,
            "sph_tail_mass": math.sqrt(1 - 2 * a["Omega"] ** 2 / 3), "ax_charged_tail_mass": math.sqrt(1 - b["Omega"] ** 2)}

    table = [level_row(s) for s in S_LIST]
    extra_table = [level_row(s) for s in S_EXTRA]  # spins needed only by the direct family and the s -> 0 fit
    allrow = {r["s"]: r for r in table + extra_table}
    require("controls", "C_family_states_Q_positive_and_spin_consistent",
            all(r["Q_static_offset_removed"] > 0 for r in extra_table)
            and max(abs(r["E_ax"] - r["E_ax_V_plus_s_over_2Lambda"]) for r in extra_table) < 2e-7,
            max(abs(r["E_ax"] - r["E_ax_V_plus_s_over_2Lambda"]) for r in extra_table), 0.0, 2e-7,
            note=f"the same two controls as for the main table, on s = {list(S_EXTRA)}")
    row = {r["s"]: r for r in table}
    require("controls", "C_Q_positive", all(r["Q_static_offset_removed"] > 0 for r in table),
            note="the axial state lies below the spherical one at every s")
    require("controls", "C_axial_energy_spin_consistency",
            max(abs(r["E_ax"] - r["E_ax_V_plus_s_over_2Lambda"]) for r in table) < 2e-7,
            max(abs(r["E_ax"] - r["E_ax_V_plus_s_over_2Lambda"]) for r in table), 0.0, 2e-7,
            note="E at the root against V + s/(2 Lambda); bounds the error from the 1e-7 root tolerance in Omega")
    spherical_gap = row[3.75]["E_sph"] - row[0.75]["E_sph"]
    quantum_ratio = wf["quantum_over_classical_I=3/2"]
    G_gap = row[3.75]["E_sph"] - quantum_ratio * row[3.75]["Q"] - row[0.75]["E_sph"]
    close("benchmarks", "spherical_only_gap", spherical_gap, 0.8359305, 1e-7)
    close("benchmarks", "static_projected_gap_G", G_gap, 0.8064656, 2e-6)
    G_classical_weight = row[3.75]["E_sph"] - row[3.75]["Q"] - row[0.75]["E_sph"]
    require("controls", "C_mutation_classical_weight_1_for_4_5", abs(G_classical_weight - 0.8064656) > 1e-3,
            G_classical_weight, 0.8064656, note="weight 1 in place of 4/5 on Q(15/4) must miss the benchmark by > 1e-3")
    close("controls", "C_gap_identity", G_gap - axial_gap, row[3.75]["Q"] / 5 - row[0.75]["Q"], 1e-12,
          note="G minus the classical axial gap equals Q(15/4)/5 - Q(3/4)")
    ratios = [r["Q_static_offset_removed_over_s2"] for r in table]
    # finite-s proxy, not the limit: Q/s^2 at the smallest tabulated s (0.1875), static mass offset removed.
    # The extrapolation to s -> 0 is done in section E (scaling_family.second_order_only_extrapolated).
    q_proxy = ratios[0]
    close("controls", "C_Q_over_s2_at_s=0.1875", q_proxy, 0.003127, 1e-6)
    Q2 = 3.75**2 * q_proxy
    G2_gap = row[3.75]["E_sph"] - quantum_ratio * Q2 - row[0.75]["E_sph"]
    require("controls", "C_second_order_only_gap_G2_finite_s_proxy", 0.7995 <= G2_gap <= 0.8020, G2_gap, 0.8008,
            "[0.7995, 0.8020]", note="Q_2(15/4) = (15/4)^2 [Q/s^2 at s = 0.1875] in place of Q(15/4); a finite-s proxy")
    levels = {
        "axial_discretization": ax_spec,
        "table": table,
        "static_mass_offset_sph_minus_ax": static_offset,
        "spherical_only_gap": spherical_gap,
        "classical_axial_gap": axial_gap,
        "Q_15_4": row[3.75]["Q"], "Q_3_4": row[0.75]["Q"],
        "quantum_weight_on_Q": quantum_ratio,
        "static_projected_gap_G": G_gap,
        "G_uses": "the full Q(15/4), not only its part of second order in the quadrupole coupling",
        "Q_over_s2_drift_first_to_last": ratios[-1] / ratios[0] - 1,
        "Q_over_s2_at_s=0.1875": q_proxy, "Q2_15_4_finite_s_proxy": Q2,
        "second_order_only_gap_G2_finite_s_proxy": G2_gap,
        "second_order_treatment_spread_finite_s_proxy": G_gap - G2_gap,
        "second_order_note": "finite-s proxies (offset left in G here); the s -> 0 extrapolation is "
                             "scaling_family.second_order_only_extrapolated",
        "family_states": extra_table,
    }

    # ------------------------------------------------------------------------------------------ D
    t = time.perf_counter()
    sol = static["sol"]
    amp = lambda r: float(sol.sol(r)[0]) / float(yukawa_dipole(1.0, r))
    C_tail = amp(TAIL_FIT_RADIUS)
    plateau = max(abs(amp(r) / C_tail - 1) for r in (4.0, 5.0, 6.0, 7.0, 8.0))
    require("controls", "D_tail_amplitude_plateau", plateau < 5e-6, plateau, 0.0, 5e-6,
            note="F r^2 e^r/(1+r) of the static solution is constant on 4 <= r <= 8")
    profile = StaticProfile(sol)
    w_k0 = (wf["K0_I=1/2"][1], wf["K0_I=3/2"][0], wf["K0_I=3/2"][2])  # (2/3, 1/6, 1/2) from section B
    om_classical = (ax[0.75]["Omega"], 0.7, ax[3.75]["Omega"])
    exterior = {"tail_amplitude_C": C_tail, "tail_amplitude_plateau_rel": plateau,
                "model": "u = sqrt(lambda) C (1+r) e^{-r}/r^2 outside r_s; rotor inertia lambda Lambda_0; K = 0, l = 1 weights "
                         "(2/3 | 1/6, 1/2); shift = self-consistent recoupled gap - static-limit gap",
                "level_formula": {
                    "levels": "E_I = I(I+1)/(2 Lambda_c) - (3 Lambda_t/4) sum_R w_R delta_R^2 Phi(D_R), "
                              "Phi(D) = <w/(w + D)>_u, Lambda_c = lambda Lambda_0 - Lambda_t",
                    "numerators": "bare splittings delta_R = [R(R+1) - I(I+1)]/(2 Lambda_c)",
                    "denominators": "D = +gap for 1/2 -> 3/2 and -gap for 3/2 -> 1/2, gap being the solved gap itself "
                                    "(iterated to self-consistency); D = the bare 5/(2 Lambda_c) for 3/2 -> 5/2 in the "
                                    "headline number gap_recoupled; gap_recoupled_5/2_denominator_scaled uses 5 gap/3",
                    "elastic_channel": "R = I has delta = 0 and drops out",
                    "vacuum": "a common vacuum subtraction: level-independent terms are dropped",
                    "shift": "gap_recoupled - gap_static_limit; the static limit is Phi = 1",
                    "leading_term": "(15/4) Lambda_t <1/w>_u / Lambda_c^3: Phi = 1 - D <1/w>_u + O(D^2) with bare D, "
                                    "third moments sum_R w_R delta_R^3 = (1 + 5 s/3)/Lambda_c^3 (9/4 and 29/4), "
                                    "difference 5, times 3 Lambda_t/4. Over the full shift it tends, as lambda grows, to "
                                    "1/(1 + (9/16) Lambda_t/Lambda_c): the iterated denominators hold the solved gap, "
                                    "which tends to the static-limit gap [3/(2 Lambda_c)](1 - Lambda_t/Lambda_c)",
                },
                "rows": [], "classical_limit": [], "Phi": []}
    third = (w_k0[0] * 1.5**3, w_k0[1] * (-1.5) ** 3 + w_k0[2] * 2.5**3)
    require("controls", "D_third_moments", abs(third[0] - (1 + 5 * 0.75 / 3)) < 1e-14 and abs(third[1] - (1 + 5 * 3.75 / 3)) < 1e-14
            and abs(third[1] - third[0] - 5.0) < 1e-14, list(third), [2.25, 7.25], 1e-14,
            note="sum_R w_R [R(R+1) - I(I+1)]^3/8 = 1 + 5 s/3 for I = 1/2 and 3/2 with the section B weights")
    worst_green = worst_nu2 = worst_phi = 0.0
    for rs in SHELL_RADII:
        ext = Exterior(rs, C_tail, L0)
        worst_nu2 = max(worst_nu2, abs(ext.nu2_quad() / ext.nu2 - 1))
        for om in om_classical:
            kappa = math.sqrt(1 - om * om)
            model = 8 * math.pi / 3 * ext.overlap_quad(kappa)                 # Lambda_t <w^2/(w^2 - Omega^2)>
            closed = 8 * math.pi / 3 * ext.overlap_green(kappa)               # Green identity, mass kappa
            worst_green = max(worst_green, abs(model / closed - 1), abs(ext.Lt * ext.S(kappa) / closed - 1))
            exterior["classical_limit"].append({"r_s": rs, "Omega": om, "kappa": kappa,
                                                "dynamic_tail_inertia_quadrature": model,
                                                "dynamic_tail_inertia_green_identity": closed,
                                                "gain_over_rigid_tail": closed - ext.Lt})
        for k in (1.5, 3.0):  # imaginary frequency, used inside Phi
            worst_green = max(worst_green, abs(ext.overlap_quad(k) / ext.overlap_green(k) - 1))
        inverse_w = ext.spectral_average(lambda w: 1.0 / w)
        small = {str(dlt): ext.Phi(dlt) for dlt in (1e-2, -1e-2, 1e-4, -1e-4, 1e-6, -1e-6)}
        require("controls", f"D_Phi_to_1_r_s={rs}",
                all(abs(value - (1.0 - float(dlt) * inverse_w)) <= 1.1 * float(dlt) ** 2 + 1e-13 for dlt, value in small.items()),
                small, 1.0, "|Phi(delta) - 1 + delta <1/w>| <= 1.1 delta^2 + 1e-13",
                note=f"Phi -> 1 linearly with slope -<1/w> = {-inverse_w:.12f}; the remainder is at most delta^2/(1 - |delta|) "
                "because w >= m_pi")
        for dlt in (0.3, 0.8, 0.9):
            plus, minus, two_s = ext.Phi(dlt), ext.Phi_spectral(-dlt), 2 * ext.S(math.sqrt(1 - dlt * dlt))
            worst_phi = max(worst_phi, abs(plus + minus - two_s), abs(ext.Phi_spectral(dlt) - plus))
            exterior["Phi"].append({"r_s": rs, "delta": dlt, "Phi(delta)": plus, "Phi(-delta)_spectral": minus,
                                    "2S(sqrt(1-delta^2))": two_s})
        worst_phi = max(worst_phi, abs(ext.Phi_spectral(0.0) - 1), abs(ext.Phi_spectral(1.6) - ext.Phi(1.6)))
        actual = profile.tail_inertia(rs)
        exterior["rows"].append({"r_s": rs, "profile_tail_inertia": actual, "by_lambda": {}})
        require("controls", f"D_tail_inertia_profile_vs_model_r_s={rs}", abs(actual / ext.Lt - 1) < 0.02,
                actual / ext.Lt, 1.0, 0.02, note="(8 pi/3) int r^2 sin^2 F of the static solution beyond r_s over the model's "
                "Lambda_t; fixes the amplitude C (sin F < F near the shell)")
        for lam in LAMBDAS:
            ext_l = Exterior(rs, math.sqrt(lam) * C_tail, lam * L0)
            g_static, g_rec, g_rec_scaled = ext_l.gaps(w_k0)
            shift = g_rec - g_static
            close("controls", f"D_static_limit_r_s={rs}_lambda={lam}", g_static / (rigid / lam),
                  1 - (ext_l.Lt / ext_l.Lc) ** 2, 1e-12,
                  note="static-limit gap over the rigid gap 3/(2 lambda Lambda_0) is 1 - (Lambda_t/Lambda_c)^2: "
                  "s/(2 Lambda_0) plus a constant holds to first order in Lambda_t")
            require("controls", f"D_shift_positive_r_s={rs}_lambda={lam}", shift > 0, shift,
                    note="recoupling raises the gap")
            leading = ext_l.leading_shift(inverse_w)
            close("controls", f"D_leading_term_identity_r_s={rs}_lambda={lam}",
                  ext_l.linearized_shift(w_k0, inverse_w) / leading, 1.0, 1e-9,
                  note="the level formula with Phi -> 1 - D <1/w> and bare denominators gives (15/4) Lambda_t <1/w>/Lambda_c^3")
            exterior["rows"][-1]["by_lambda"][str(lam)] = {
                "Lambda_t": ext_l.Lt, "Lambda_t_over_Lambda_c": ext_l.Lt / ext_l.Lc, "gap_static_limit": g_static,
                "gap_recoupled": g_rec, "shift": shift, "gap_recoupled_5/2_denominator_scaled": g_rec_scaled,
                "leading_term": leading, "leading_over_shift": leading / shift}
        exterior["rows"][-1]["inverse_omega_average"] = inverse_w
        ratios_rs = [exterior["rows"][-1]["by_lambda"][str(lam)]["leading_over_shift"] for lam in LAMBDAS]
        require("controls", f"D_leading_term_ratio_tends_to_1_r_s={rs}",
                all(abs(b - 1) < abs(a - 1) for a, b in zip(ratios_rs[:-1], ratios_rs[1:])), ratios_rs, 1.0,
                note=f"leading term over the full shift at lambda = {list(LAMBDAS)}: closer to 1 at each larger lambda")
        # lambda -> infinity: the iterated denominators hold the solved gap, which tends to the static-limit gap
        # [3/(2 Lc)](1 - Lt/Lc), not to the bare 3/(2 Lc); the ratio tends to 5/[125/16 - (45/16)(1 - Lt/Lc)]
        share = ext.Lt / ext.Lc
        limit = 1.0 / (1.0 + 9.0 * share / 16.0)
        far = {}
        for lam in (16, 64):
            ext_far = Exterior(rs, math.sqrt(lam) * C_tail, lam * L0)
            g_static, g_rec, _ = ext_far.gaps(w_k0)
            far[lam] = ext_far.leading_shift(inverse_w) / (g_rec - g_static)
        richardson = (4 * far[64] - far[16]) / 3
        close("controls", f"D_leading_term_ratio_large_lambda_limit_r_s={rs}", richardson, limit, 2e-3,
              note="leading/full at lambda = 16 and 64 extrapolated in 1/lambda, against 1/(1 + (9/16) Lambda_t/Lambda_c): "
              "the limit differs from 1 at first order in the tail share, i.e. beyond the order of the leading term")
        exterior["rows"][-1]["leading_over_shift_large_lambda"] = {
            "lambda=16": far[16], "lambda=64": far[64], "extrapolated_in_1_over_lambda": richardson,
            "closed_form_limit": limit, "Lambda_t_over_Lambda_c": share}
    require("controls", "D_nu2_closed_form_vs_quadrature", worst_nu2 < 1e-11, worst_nu2, 0.0, 1e-11,
            note="int r^2 u^2 = C^2 e^{-2 r_s}(2 + r_s)/(2 r_s)")
    require("controls", "D_classical_limit_green_identity", worst_green < 1e-10, worst_green, 0.0, 1e-10,
            note="relative; Lambda_t <w^2/(w^2-Omega^2)> by quadrature against r_s^2 c_s^2 (L_1 - L_kappa)/Omega^2 with "
            "L_m = -D_m'/D_m at r_s, i.e. r_s^2 c_s^2 (L_kappa - L_1) = -Omega^2 c_s int r^2 u D_kappa / D_kappa(r_s); "
            "all r_s, Omega = Omega_ax(3/4), 0.7, Omega_ax(15/4), and k = 1.5, 3")
    require("controls", "D_Phi_reflection_and_spectral_route", worst_phi < 1e-9, worst_phi, 0.0, 1e-9,
            note="Phi(d) + Phi(-d) = 2 S(sqrt(1-d^2)) with Phi(-d) from the spectral density (not from the identity), "
            "Phi(d) by both routes, and unit norm of the density")
    # the helper's typed amplitude, replayed through the same formulas
    helper = {}
    for rs, lam, quoted in ((1.25, 1, 0.012786), (1.5, 1, 0.006236), (2.0, 1, 0.001767), (1.5, 4, 0.000945)):
        g_static, g_rec, _ = Exterior(rs, math.sqrt(lam) * HELPER_TAIL_AMPLITUDE, lam * HELPER_LAMBDA0).gaps(w_k0)
        helper[f"r_s={rs},lambda={lam}"] = {"shift_with_C=0.33200": g_rec - g_static, "quoted": quoted}
        close("controls", f"D_helper_amplitude_replay_r_s={rs}_lambda={lam}", g_rec - g_static, quoted, 1e-6,
              note="formulas reproduce shell_model.py when given its typed C = 0.33200, Lambda_0 = 1.620833")
    exterior["helper_amplitude_replay"] = {
        "C_typed_in_helper": HELPER_TAIL_AMPLITUDE, "C_from_static_solution": C_tail,
        "ratio_squared": (HELPER_TAIL_AMPLITUDE / C_tail) ** 2, "rows": helper,
        "note": "shell_model.py used a typed amplitude 0.33200; the static solution gives the value above. "
                "The rows of this section use the solution's amplitude; these rows only show the formulas agree."}
    timing["D_exterior"] = time.perf_counter() - t

    # ------------------------------------------------------------------------------------------ E
    t = time.perf_counter()
    def direct_gap(lam, remove_offset=True):
        x, y = FAMILY_S[lam]
        q = allrow[x]["Q_static_offset_removed" if remove_offset else "Q"]
        return lam * (allrow[x]["E_sph"] - quantum_ratio * q - allrow[y]["E_sph"])

    c2 = G_gap / rigid - 1
    close("controls", "E_c2", c2, -0.1285, 2e-4,
          note="G/rigid - 1 at lambda = 1: the total tree-level correction there (every order in 1/lambda^2), "
          "not the coefficient of 1/lambda^2")
    close("controls", "E_direct_gap_lambda=1_is_the_benchmark_G", direct_gap(1, remove_offset=False), G_gap, 1e-14,
          note="static mass offset not removed, as in the benchmark static_projected_gap_G")
    scaling = {
        "law": "E_lambda(s)/m_pi = lambda E_1(s/lambda^2) at fixed spin, so G(lambda) = lambda [E_sph(x) - (4/5) Q(x) - "
               "E_sph(y)], x = 15/(4 lambda^2), y = 3/(4 lambda^2); both solvers are run at those s (levels_lambda1)",
        "rigid": rigid,
        "static_mass_offset_sph_minus_ax": static_offset,
        "offset_treatment": "G uses Q with the static mass offset between the two solvers removed (Q -> 0 as s -> 0); "
                            "G_offset_not_removed uses Q as computed; the difference is (4/5) lambda offset",
        "total_tree_correction": "G(lambda) lambda / rigid - 1",
        "c1": "not computed (one-loop inertia shift)",
        "critical_c1_definition": "c1 = (1 - G(lambda)) lambda^2 / rigid: the size of an added term rigid c1/lambda^2 that "
                                  "brings the gap to m_pi. Sensitivity at this truncation, not a bound. The gap must also "
                                  "stay positive: c1 > -G(lambda) lambda^2 / rigid",
        "by_lambda": {}}
    for lam in LAMBDAS:
        g, g_raw = direct_gap(lam), direct_gap(lam, remove_offset=False)
        interpolated = rigid / lam * (1 + c2 / lam**2)
        close("controls", f"E_static_offset_effect_lambda={lam}", g - g_raw, quantum_ratio * lam * static_offset, 1e-13,
              note="G with the offset removed minus G with it left in: (4/5) lambda (M_sph - M_ax)")
        require("controls", f"E_gap_between_0_and_m_pi_lambda={lam}", 0.0 < g < 1.0, g)
        scaling["by_lambda"][str(lam)] = {
            "s_upper": FAMILY_S[lam][0], "s_lower": FAMILY_S[lam][1],
            "G": g, "G_offset_not_removed": g_raw, "offset_effect_on_G": g - g_raw,
            "gap_rigid": rigid / lam,
            "total_tree_correction": g * lam / rigid - 1,
            "total_tree_correction_times_lambda2": (g * lam / rigid - 1) * lam**2,
            "critical_c1_sensitivity_at_this_truncation": (1 - g) * lam**2 / rigid,
            "c1_at_which_the_gap_vanishes": -g * lam**2 / rigid,
            "recoil_1_over_Lambda_m_pi": 1 / (lam * L0),
            "superseded_interpolation": {"gap": interpolated, "relative_difference_to_G": interpolated / g - 1,
                                         "relative_difference_to_G_offset_not_removed": interpolated / g_raw - 1}}
    by_lam = scaling["by_lambda"]
    for lam, quoted in ((2, 0.44684353), (4, 0.22932869)):
        close("controls", f"E_direct_gap_reviewer_lambda={lam}", by_lam[str(lam)]["G_offset_not_removed"], quoted, 1e-8,
              note="independent review's direct value; reproduced with the static mass offset left in Q")
    for lam, quoted, low, high in ((2, 0.44785197, 0.0020, 0.0025), (4, 0.22950338, 0.0006, 0.0009)):
        old = by_lam[str(lam)]["superseded_interpolation"]
        close("controls", f"E_superseded_interpolation_lambda={lam}", old["gap"], quoted, 1e-8,
              note="(rigid/lambda)(1 + c2/lambda^2) with c2 = G(1)/rigid - 1: the earlier table entry. It lumps every "
              "order of the lambda = 1 correction into the 1/lambda^2 term; kept only to show the difference")
        require("controls", f"E_superseded_interpolation_error_lambda={lam}", low < old["relative_difference_to_G"] < high,
                old["relative_difference_to_G"], None, f"({low}, {high})",
                note="relative excess of the interpolated gap over the direct one (0.2 % at lambda = 2, 0.08 % at 4)")
    close("controls", "E_critical_c1_lambda=2", by_lam["2"]["critical_c1_sensitivity_at_this_truncation"], 2.39, 5e-3)
    close("controls", "E_critical_c1_lambda=1", by_lam["1"]["critical_c1_sensitivity_at_this_truncation"], 0.209, 1e-3)
    close("controls", "E_critical_c1_lambda=4", by_lam["4"]["critical_c1_sensitivity_at_this_truncation"], 13.3, 0.05)

    # the coefficient of 1/lambda^2 itself: E_sph = M + s/(2 Lambda_0) + A s^2 + ..., Q = B s^2 + ... give
    # G = (rigid/lambda)[1 + c2_static/lambda^2 + ...], c2_static = (13.5 A - 11.25 B)/rigid
    def taylor(s_val, exact_spin=False):
        r = allrow[s_val]
        a_coeff = (r["E_sph"] - M0 - s_val / (2 * L0)) / s_val**2
        # exact_spin: the axial root is found to 1e-7 in Omega; dE = Omega dJ moves the energy to J = sqrt(s)
        q = r["Q_static_offset_removed"] + (r["Omega_ax"] * r["J_ax_minus_sqrt_s"] if exact_spin else 0.0)
        return a_coeff, q / s_val**2, (13.5 * a_coeff - 11.25 * q / s_val**2) / rigid

    h_fit = TAYLOR_S[1]
    c2_of = {s_val: taylor(s_val)[2] for s_val in TAYLOR_S}
    c2_static = 2 * c2_of[h_fit] - c2_of[2 * h_fit]
    alternatives = {
        f"linear_in_s_from_s={h_fit / 2}_and_{h_fit}": 2 * c2_of[h_fit / 2] - c2_of[h_fit],
        f"quadratic_in_s_from_s={h_fit}_{2 * h_fit}_{4 * h_fit}": (8 * c2_of[h_fit] - 6 * c2_of[2 * h_fit] + c2_of[4 * h_fit]) / 3,
        "linear_with_axial_energies_moved_to_exact_spin": 2 * taylor(h_fit, True)[2] - taylor(2 * h_fit, True)[2],
    }
    c2_uncertainty = max(abs(v - c2_static) for v in alternatives.values())
    close("controls", "E_c2_static_reviewer_s=0.1875", c2_of[0.1875], -0.14045, 5e-5,
          note="(13.5 A(s) - 11.25 B(s))/rigid at finite s, offset removed; independent review's value")
    close("controls", "E_c2_static_reviewer_s=0.09375", c2_of[0.09375], -0.14086, 5e-5)
    require("controls", "E_c2_static_extrapolation_uncertainty", c2_uncertainty < 1e-4, c2_uncertainty, 0.0, 1e-4,
            note="largest difference between the stated extrapolation and the three alternatives")
    distance = [abs(by_lam[str(lam)]["total_tree_correction_times_lambda2"] - c2_static) for lam in LAMBDAS]
    require("controls", "E_tree_correction_times_lambda2_tends_to_c2_static",
            all(b < a for a, b in zip(distance[:-1], distance[1:])) and distance[-1] < 2e-3, distance, 0.0, 2e-3,
            note=f"|lambda^2 [G lambda/rigid - 1] - c2_static| at lambda = {list(LAMBDAS)}")
    scaling["c2_static"] = {
        "definition": "coefficient of 1/lambda^2 in G lambda/rigid: (13.5 A - 11.25 B)/rigid with E_sph = M + s/(2 Lambda_0) "
                      "+ A s^2 + ..., Q = B s^2 + ... (Q with the static mass offset removed)",
        "finite_s": [{"s": s_val, "A": taylor(s_val)[0], "B": taylor(s_val)[1], "c2": c2_of[s_val]} for s_val in TAYLOR_S],
        "extrapolation": f"linear in s to s = 0 from s = {h_fit} and {2 * h_fit}: 2 c2({h_fit}) - c2({2 * h_fit})",
        "value": c2_static, "uncertainty": c2_uncertainty, "alternatives": alternatives,
        "uncertainty_definition": "largest |alternative - value|",
    }
    # second-order-only comparison with the extrapolated coefficient B = lim Q/s^2 (same linear extrapolation)
    B_of = {s_val: taylor(s_val)[1] for s_val in TAYLOR_S}
    B_static = 2 * B_of[h_fit] - B_of[2 * h_fit]
    B_alternatives = {
        f"linear_in_s_from_s={h_fit / 2}_and_{h_fit}": 2 * B_of[h_fit / 2] - B_of[h_fit],
        f"linear_in_s_from_s={2 * h_fit}_and_{4 * h_fit}": 2 * B_of[2 * h_fit] - B_of[4 * h_fit],
    }
    G_direct_1 = by_lam["1"]["G"]
    G2_extrapolated = allrow[3.75]["E_sph"] - 0.8 * 3.75**2 * B_static - allrow[0.75]["E_sph"]
    close("controls", "E_B_static_extrapolated", B_static, 0.0031699531, 1e-9,
          note="lim Q/s^2, linear in s from s = 0.09375 and 0.1875; independent review's value")
    require("controls", "E_B_static_extrapolation_uncertainty",
            max(abs(v - B_static) for v in B_alternatives.values()) < 1e-6,
            {k: v - B_static for k, v in B_alternatives.items()}, 0.0, 1e-6)
    close("controls", "E_second_order_only_gap_extrapolated", G2_extrapolated, 0.8002685, 1e-6,
          note="E_sph(15/4) - (4/5)(15/4)^2 B - E_sph(3/4); independent review's value 0.80026850")
    close("controls", "E_second_order_spread_extrapolated", G_direct_1 - G2_extrapolated, 0.0061986, 1e-6,
          note="G(1) with the offset removed minus the second-order-only gap; size of the higher orders in Q alone, "
               "not an error estimate for the undiagonalized rotation-shape Hamiltonian")
    scaling["second_order_only_extrapolated"] = {
        "B_static": B_static, "B_alternatives": B_alternatives, "gap": G2_extrapolated,
        "spread_to_G_lambda=1": G_direct_1 - G2_extrapolated,
        "meaning": "higher orders of Q in s at lambda = 1; not an error estimate for the Hamiltonian that was not diagonalized",
    }
    rotor = {}
    for two_j in (1, 3, 5, 7):
        j = two_j / 2
        rotor[f"J={two_j}/2"] = {"excitation_over_m_pi": (j * (j + 1) - 0.75) / (2 * 4 * L0),
                                 "spacing_to_next_lower_level_over_m_pi": None if two_j == 1 else j / (4 * L0)}
    scaling["rigid_levels_lambda=4"] = {
        "levels": rotor,
        "first_adjacent_spacing_above_m_pi": "J=%d/2" % (2 * math.floor(4 * L0 + 0.5) + 1),
        "note": "a single pion changes I by at most one, so it is the adjacent spacing J/(lambda Lambda_0) that is "
                "compared with m_pi; the excitation above the ground state is not a threshold statement"}
    close("controls", "E_J=5/2_lambda=4", rotor["J=5/2"]["excitation_over_m_pi"], 0.617, 1e-3)
    close("controls", "E_J=7/2_lambda=4", rotor["J=7/2"]["excitation_over_m_pi"], 1.157, 1e-3)
    for key, quoted in (("J=3/2", 0.231), ("J=5/2", 0.386), ("J=7/2", 0.540)):
        close("controls", f"E_adjacent_spacing_{key}_lambda=4", rotor[key]["spacing_to_next_lower_level_over_m_pi"], quoted, 1e-3)
    require("controls", "E_adjacent_spacings_below_m_pi_lambda=4",
            all(v["spacing_to_next_lower_level_over_m_pi"] < 1 for k, v in rotor.items() if k != "J=1/2"),
            note="J = 3/2, 5/2, 7/2 at rigid order: no single-pion channel between neighbouring levels")
    image_point = (0.5, M_V / 2, 30.0)  # (m_pi, m_V, g) in units f_pi = 1: lambda = 4, same m_V/m_pi and g m_pi/f_pi
    image = spherical_clock(image_point[1], image_point[2], image_point[0], 0.0, R_max=16.0 / image_point[0])
    ratio_inertia = image["Lambda_full"] * image_point[0] / (L0 * M_PI)
    ratio_mass = (image["M_stat"] / image_point[0]) / (M0 / M_PI)
    close("controls", "E_scaling_law_Lambda_m_pi_ratio", ratio_inertia, 4.0, 1e-6,
          note="static solver at (m_pi, m_V, g) = (1, sqrt3, 15) against (0.5, sqrt3/2, 30)")
    close("controls", "E_scaling_law_M_over_m_pi_ratio", ratio_mass, 4.0, 1e-6)
    require("controls", "E_image_state", image["B_err"] < 1e-7 and image["virial_rel"] < 1e-7,
            {"B_err": image["B_err"], "virial_rel": image["virial_rel"]})
    scaling["image_pair"] = {"reference": [M_PI, M_V, G_OMEGA], "image": list(image_point), "image_R_max": 16.0 / image_point[0],
                             "M_image": image["M_stat"], "Lambda_image": image["Lambda_full"],
                             "Lambda_m_pi_ratio": ratio_inertia, "M_over_m_pi_ratio": ratio_mass}
    timing["E_scaling"] = time.perf_counter() - t

    # ------------------------------------------------------------------------------------------ F
    t = time.perf_counter()
    d_static, R_P = profile.d, profile.R_P
    close("benchmarks", "dipole_d_static", d_static, 1.5137087, 1e-7)
    close("controls", "F_polarization_integral_R_P", R_P, -0.0606596, 1e-7)
    require("controls", "F_dipole_outside_mesh", profile.tail_rel < 1e-10 and profile.inner_rel < 1e-10,
            {"beyond_R_rel": profile.tail_rel, "below_r_min_rel": profile.inner_rel}, 0.0, 1e-10)
    close("controls", "F_G_at_zero", profile.G(0.0), 1.0, 1e-12)
    one = lambda k: 1.0
    point = kint(one, 0.9)
    close("controls", "F_point_dipole_integral", point, 2 * math.log(2) - 8 / 3, 1e-8)
    ty = sp.symbols("y", nonnegative=True)
    exact_point = sp.integrate(sp.cancel(2 * ty * (ty**3 - 1) / (1 - ty**2)), (ty, 0, 1))
    require("controls", "F_point_dipole_integral_exact", sp.simplify(exact_point - 2 * sp.log(2) + sp.Rational(8, 3)) == 0,
            str(sp.simplify(exact_point)), "2 ln 2 - 8/3")

    def omegas(lam):
        return (("static_projected", by_lam[str(lam)]["G"]), ("rigid", rigid / lam))

    rho_q = e2_spin_factor()
    require("controls", "F_E2_spin_factor", rho_q == sp.Rational(3, 4), str(rho_q), "3/4")
    beta2 = profile.beta2
    close("controls", "F_E2_moment_beta2", beta2, 0.0156562, 1e-7)
    close("controls", "F_G_E2_at_small_k", profile.G_E2(1e-3), 1.0, 1e-5)
    rows = []
    for lam in LAMBDAS:
        for kind, om in omegas(lam):
            inertia = lam * L0
            e2_leading = float(rho_q) * om**2 * (beta2 / (inertia * d_static)) ** 2
            eps_q = 0.75 * om * R_P / (inertia * d_static)
            g_eff = lambda k, e=eps_q: profile.G(k) + e * profile.G_P(k)
            plain = width(1.0, lam, om, d_static, profile.G)
            full = width(1.0, lam, om, d_static, g_eff)
            rows.append({
                "lambda": lam, "omega_kind": kind, "omega": om, "d": math.sqrt(lam) * d_static,
                "Gamma0_over_eta2": plain["Gamma0"], "G_omega": plain["G_omega"],
                "Gamma_M1_over_eta2_G2_only": plain["Gamma_M1"],
                "eps_q": eps_q, "G_P_omega": profile.G_P(om),
                "polarization_factor": (1 + eps_q * profile.G_P(om) / plain["G_omega"]) ** 2,
                "Gamma_M1_over_eta2": full["Gamma_M1"],
                "K_integral": full["K_integral"], "inclusive_factor": full["inclusive_factor"],
                "Gamma_incl_over_eta2": full["Gamma_incl"], "Q_eta2": om / full["Gamma_incl"],
                "Gamma_incl_over_eta2_without_polarization": plain["Gamma_incl"],
                "E2_over_M1_leading": e2_leading,
                "E2_over_M1": e2_leading * (profile.G_E2(om) / g_eff(om)) ** 2})
    pick = {(r["lambda"], r["omega_kind"]): r for r in rows}
    for lam, gamma_ref, q_ref, source in (
            (1, 3.8166e-2, 21.131, None),
            (2, 0.01388081, 0.44684353 / 0.01388081, "independent review: Gamma at omega = 0.44684353"),
            (4, 0.00383377, 0.22932869 / 0.00383377, "independent review: Gamma at omega = 0.22932869")):
        r = pick[(lam, "static_projected")]
        require("benchmarks", f"Gamma_incl_over_eta2_lambda={lam}", abs(r["Gamma_incl_over_eta2"] / gamma_ref - 1) < 1e-4,
                r["Gamma_incl_over_eta2"], gamma_ref, "1e-4 relative", source)
        require("benchmarks", f"Q_eta2_lambda={lam}", abs(r["Q_eta2"] / q_ref - 1) < 1e-4, r["Q_eta2"], q_ref,
                "1e-4 relative", source)

    def inclusive_at(lam, om, kernel=None):
        eps = 0.75 * om * R_P / (lam * L0 * d_static)
        g_eff = lambda k: profile.G(k) + eps * profile.G_P(k)
        integral = None if kernel is None else kint(kernel, om)
        return width(1.0, lam, om, d_static, g_eff, integral=integral)["Gamma_incl"]

    reviewer_width = {}
    for lam, quoted, tol in ((1, 0.038165889, 1e-7), (2, 0.01388081, 1e-6), (4, 0.00383377, 2e-6)):
        om = by_lam[str(lam)]["G_offset_not_removed"]
        value = inclusive_at(lam, om)
        require("controls", f"F_reviewer_Gamma_incl_lambda={lam}_offset_not_removed", abs(value / quoted - 1) < tol,
                value, quoted, f"{tol:g} relative", "the width routine at the review's omega (offset left in Q)")
        reviewer_width[str(lam)] = {"omega": om, "Gamma_incl_over_eta2": value, "quoted": quoted}
    om_1 = by_lam["1"]["G_offset_not_removed"]
    kernel_g_only = inclusive_at(1, om_1, kernel=profile.G)
    close("controls", "F_kernel_with_G_in_place_of_G_eff_lambda=1", kernel_g_only, 0.038166104, 2e-9,
          note="conversion kernel K built from G instead of G_eff (as the formula in the text is printed), prefactor "
          "unchanged; the code uses G_eff in both and gives 0.038165889")
    require("controls", "F_kernel_choice_matters_little", 1e-6 < kernel_g_only / reviewer_width["1"]["Gamma_incl_over_eta2"] - 1 < 1e-5,
            kernel_g_only / reviewer_width["1"]["Gamma_incl_over_eta2"] - 1, None, "(1e-6, 1e-5)")
    superseded_width = {}
    for lam, gamma_ref, q_ref, tol in ((2, 1.397e-2, 32.05, 5e-4), (4, 3.8426e-3, 59.727, 1e-4)):
        om = by_lam[str(lam)]["superseded_interpolation"]["gap"]
        value = inclusive_at(lam, om)
        require("controls", f"F_superseded_interpolated_omega_lambda={lam}",
                abs(value / gamma_ref - 1) < tol and abs(om / value / q_ref - 1) < tol, [value, om / value],
                [gamma_ref, q_ref], f"{tol:g} relative",
                "earlier table entry at the interpolated omega; superseded by the direct row")
        superseded_width[str(lam)] = {"omega": om, "Gamma_incl_over_eta2": value, "Q_eta2": om / value}
    # magnetic radius
    r2_w = profile.moment(2)
    r2_M = 0.6 * r2_w
    k_small = 0.01
    r2_M_fd = 6 * (1 - profile.G(k_small)) / k_small**2
    close("controls", "F_magnetic_radius_moment", r2_M, 0.314825, 1e-5, note="(3/5) <r^2>_w")
    close("controls", "F_magnetic_radius_finite_difference", r2_M_fd, 0.314825, 1e-5,
          note="6 [1 - G(k)]/k^2 at k = 0.01; the next term is -6 k^2 <r^4>_w/280")
    close("controls", "F_magnetic_radius_two_routes", r2_M_fd, r2_M, 1e-5)
    # dipole integral on the rotating spherical profiles
    rotating_d = {}
    for s_val, quoted in ((0.75, 1.5359334), (3.75, 1.6161234)):
        d_rot = StaticProfile(sph[s_val]["sol"]).d
        close("controls", f"F_dipole_rotating_profile_s={s_val}", d_rot, quoted, 1e-6)
        rotating_d[str(s_val)] = {"Omega": sph[s_val]["Omega"], "d": d_rot, "d_over_static": d_rot / d_static}
    require("controls", "F_dipole_rotating_spread", 1.06 < rotating_d["3.75"]["d_over_static"] < 1.07,
            rotating_d["3.75"]["d_over_static"], 1.07, "(1.06, 1.07)", note="up to 7% above the static d")
    d_image = StaticProfile(image["sol"]).d
    close("controls", "F_dipole_scaling_sqrt_lambda", d_image * image_point[0] / d_static, 2.0, 1e-6,
          note="d in units of 1/m_pi on the lambda = 4 image solution over the reference: sqrt(lambda)")
    # electric quadrupole part
    e2_rigid = {lam: pick[(lam, "rigid")] for lam in LAMBDAS}
    close("controls", "F_E2_over_M1_lambda=1_rigid", e2_rigid[1]["E2_over_M1"], 3.4e-5, 5e-7)
    close("controls", "F_E2_over_M1_lambda=4_rigid", e2_rigid[4]["E2_over_M1"], 1.0e-7, 5e-9)
    e2_scaling = max(abs(e2_rigid[lam]["E2_over_M1_leading"] * lam**4 / e2_rigid[1]["E2_over_M1_leading"] - 1) for lam in LAMBDAS)
    require("controls", "F_E2_lambda^-4_at_rigid_omega", e2_scaling < 1e-12, e2_scaling, 0.0, 1e-12,
            note="(3/4) omega^2 beta2^2/(Lambda^2 d^2) at rigid omega; the form-factor ratio [G_E2/G_eff]^2 is not part of the law")
    # controls on the width
    r1 = pick[(1, "rigid")]
    close("controls", "F_eps_q_classical_form_at_rigid_omega", r1["eps_q"], r1["omega"] ** 2 * R_P / (2 * d_static), 1e-15,
          note="with omega = 3/(2 Lambda), (3/4) omega R_P/(Lambda d) is the classical omega^2 R_P/(2 d)")
    scale_rows, worst_scale = [], 0.0
    for r in rows:
        eps_q = r["eps_q"]
        g_eff = lambda k, e=eps_q: profile.G(k) + e * profile.G_P(k)
        f1 = width(1.0, r["lambda"], r["omega"], d_static, g_eff, mu=r["omega"], integral=r["K_integral"])["inclusive_factor"]
        f4 = width(1.0, r["lambda"], r["omega"], d_static, g_eff, mu=4 * r["omega"], integral=r["K_integral"])["inclusive_factor"]
        worst_scale = max(worst_scale, abs(f4 - f1 + BETA * math.log(16.0)))
        scale_rows.append({"lambda": r["lambda"], "omega": r["omega"], "factor_mu=omega": f1, "factor_mu=4omega": f4})
    require("controls", "F_scale_mu_times_4", worst_scale < 1e-12, worst_scale, 0.0, 1e-12,
            note="factor(mu = 4 omega) - factor(mu = omega) = -beta ln 16")
    cut_rows, worst_cut = [], 0.0
    for key in ((1, "static_projected"), (4, "static_projected")):
        r = pick[key]
        g_eff = lambda k, e=r["eps_q"]: profile.G(k) + e * profile.G_P(k)
        for xmin in (1e-2, 1e-4, 1e-6):
            diff = kint(g_eff, r["omega"], xmin=xmin) - r["K_integral"]
            worst_cut = max(worst_cut, abs(diff) / xmin)
            cut_rows.append({"lambda": r["lambda"], "omega": r["omega"], "xmin": xmin, "integral_minus_full": diff,
                             "real_emission_only_minus_full": diff - math.log(xmin)})
    require("controls", "F_cut_independence", worst_cut < 2.0, worst_cut, 0.0, 2.0,
            note="|I(xmin) - I(0)| / xmin for xmin = 1e-2, 1e-4, 1e-6: the subtracted integral has no logarithm of the cut")
    real_growth = cut_rows[2]["real_emission_only_minus_full"] - cut_rows[1]["real_emission_only_minus_full"]
    require("controls", "F_real_emission_alone_depends_on_cut", real_growth > 4.0, real_growth, math.log(100.0),
            note="without the virtual term the same integral grows by ln 100 between cuts 1e-4 and 1e-6")
    g_wrong = lambda k: profile.G(k, ff_wrong)
    wrong = width(1.0, 1, rigid, d_static, g_wrong)["Gamma_incl"] / width(1.0, 1, rigid, d_static, profile.G)["Gamma_incl"]
    require("controls", "F_wrong_sign_j0_minus_j2", abs(wrong - 1) > 0.05 and abs(wrong - 0.888) < 1e-3, wrong, 0.888,
            "differs from 1 by more than 0.05; within 1e-3 of 0.888",
            note="form factor j0 - j2 in place of j0 + j2 at lambda = 1, rigid omega, no polarization term")
    zero = width(0.0, 1, rigid, d_static, profile.G)
    require("controls", "F_eta_zero", zero["Gamma0"] == 0.0 and zero["Gamma_M1"] == 0.0 and zero["Gamma_incl"] == 0.0,
            zero["Gamma_incl"], 0.0, 0.0)
    om_cl = response["Omega"]
    eps_target = math.sqrt(response["photon_per_eta2"] / response["no_polarization_per_eta2"]) - 1
    eps_static = om_cl**2 * R_P / (2 * d_static)
    close("controls", "F_classical_Omega_matches_axial_upper_state", om_cl, ax[3.75]["Omega"], 1e-8)
    close("controls", "F_classical_target_amplitude_ratio", eps_target, -0.020722, 1e-6)
    close("controls", "F_classical_static_profile_value", eps_static, -0.017518, 1e-6)
    require("controls", "F_classical_limit_polarization", eps_target * eps_static > 0 and 0.7 <= eps_static / eps_target <= 1.3,
            eps_static / eps_target, 1.0, "same sign and ratio within [0.7, 1.3]",
            note="Omega^2 R_P/(2 d) on the static profile against sqrt(photon/no_polarization) - 1 of P271/0001 response.json")
    k_values = sorted(set(G_TABLE_K) | {r["omega"] for r in rows})
    width_out = {
        "d_static": d_static, "R_P": R_P, "R_P_over_d": R_P / d_static,
        "magnetic_radius": {"r2_w": r2_w, "r2_M": r2_M, "r_M_rms": math.sqrt(r2_M), "r2_M_finite_difference": r2_M_fd,
                            "k_finite_difference": k_small},
        "dipole_on_rotating_spherical_profiles": rotating_d,
        "E2": {"spin_factor": str(rho_q), "beta2": beta2, "beta2_over_d": beta2 / d_static,
               "formula": "Gamma_E2/Gamma_M1 = (3/4) omega^2 beta2^2/(Lambda^2 d^2) [G_E2(omega)/G_eff(omega)]^2",
               "ratio_full_lambda1_over_lambda4_rigid": e2_rigid[1]["E2_over_M1"] / e2_rigid[4]["E2_over_M1"],
               "form_factor_ratio_squared_rigid": {str(lam): e2_rigid[lam]["E2_over_M1"] / e2_rigid[lam]["E2_over_M1_leading"]
                                                   for lam in LAMBDAS}},
        "table_label": "inclusive M1 at zero recoil",
        "formulas": {"Gamma0_over_eta2": "omega^3 lambda d^2/(9 pi)",
                     "G": "int r^2 sin F a' [j0(kr) + j2(kr)] dr / int r^2 sin F a' dr",
                     "G_P": "the same normalized form factor with a' replaced by psi': int r^2 sin F psi' [j0 + j2](kr) dr "
                            "/ int r^2 sin F psi' dr",
                     "eps_q": "(3/4) omega R_P/(lambda Lambda_0 d), fixed at the transition energy omega (not re-evaluated "
                              "at the virtual photon momentum)",
                     "G_eff": "G_eff(k) = G(k) + eps_q G_P(k)",
                     "Gamma_M1": "Gamma0 G_eff(omega)^2",
                     "inclusive_factor": "1 + beta [ln(omega^2/mu^2) + int_0^1 (K(x) - 1)/x dx], K(x) = (1-x)^{3/2} "
                                         "[G_eff(omega sqrt(1-x))/G_eff(omega)]^2",
                     "Q_eta2": "omega eta^2 / Gamma_incl",
                     "omega": "static_projected rows: the direct G(lambda) of scaling_family (offset removed); rigid "
                              "rows: 3/(2 lambda Lambda_0)",
                     "E2": "estimated separately as the ratio E2_over_M1 to the M1 photon rate; not added to "
                           "Gamma_incl, and its longitudinal conversion channel is absent"},
        "kernel_with_G_in_place_of_G_eff_lambda=1": {"Gamma_incl_over_eta2": kernel_g_only,
                                                     "code_G_eff": reviewer_width["1"]["Gamma_incl_over_eta2"]},
        "at_omega_with_offset_not_removed": reviewer_width,
        "superseded_interpolated_omega": superseded_width,
        "form_factor_table": [{"k": k, "G": profile.G(k), "G_P": profile.G_P(k)} for k in k_values],
        "rows": rows, "scale_check": scale_rows, "cut_check": cut_rows,
        "wrong_sign_Gamma_ratio": wrong,
        "classical_limit": {"Omega": om_cl, "target_amplitude_ratio": eps_target, "static_profile_value": eps_static,
                            "ratio": eps_static / eps_target},
    }
    timing["F_width"] = time.perf_counter() - t

    # ------------------------------------------------------------------------------------------ G
    timing["seconds"] = time.perf_counter() - t0
    result = {
        "attempt": "P271-nonrigid-rotating-clock/attempts/0002",
        "status": "PASS",
        "inputs": inputs,
        "benchmarks": CHECKS["benchmarks"],
        "exact_weights": weights,
        "levels_lambda1": levels,
        "exterior_model": exterior,
        "scaling_family": scaling,
        "width": width_out,
        "controls": CHECKS["controls"],
        "not_computed": [
            "one-loop inertia coefficient c1, including the operator hbar h (omega^mu d_mu u).(omega^nu d_nu u)",
            "full rotation-shape-Proca Hamiltonian",
            "recoil of the emitter in the width (the table is the inclusive M1 width at zero recoil)",
            "longitudinal conversion channel of the E2 part (E2 is estimated separately as a ratio to the M1 photon rate)",
            "exterior model beyond the stated level formula: dressed numerators, a self-consistent 5/2 level, "
            "orders beyond the second in the tail coupling",
            "orders of the family beyond tree level: G(lambda) is the tree-level gap at each lambda",
        ],
        "computed_elsewhere": {
            "unrestricted 3D evolution": "evolution.json, checked by verify_p271_evolution.py",
        },
        "timing": timing,
    }
    (HERE / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    n_checks = sum(len(v) for v in CHECKS.values())
    print("P271/0002 spin-projected clock: all %d checks passed (%d benchmarks, %d controls)"
          % (n_checks, len(CHECKS["benchmarks"]), len(CHECKS["controls"])))
    print(f"A  M = {M0:.6f}  Lambda(0) = {L0:.6f}  rigid gap = {rigid:.6f}  axial gap = {axial_gap:.7f}")
    print("C  s        E_sph          E_ax           Q           Q/s^2")
    for r in table:
        print(f"   {r['s']:<7} {r['E_sph']:.8f}  {r['E_ax']:.8f}  {r['Q']:.6e}  {r['Q_over_s2']:.6f}")
    print(f"   spherical-only gap = {spherical_gap:.7f}   static-projected gap G = {G_gap:.7f}")
    print(f"D  tail amplitude C = {C_tail:.5f} (helper typed {HELPER_TAIL_AMPLITUDE}); shift of the gap:")
    for entry in exterior["rows"]:
        print("   r_s = %-4s " % entry["r_s"] + "  ".join(
            f"lambda={lam}: {entry['by_lambda'][str(lam)]['shift']:+.6f}" for lam in LAMBDAS))
    print(f"   static mass offset M_sph - M_ax = {static_offset:.3e}")
    print("   leading term (15/4) Lambda_t <1/w>/Lambda_c^3 over the full shift:")
    for entry in exterior["rows"]:
        print("   r_s = %-4s " % entry["r_s"] + "  ".join(
            f"lambda={lam}: {entry['by_lambda'][str(lam)]['leading_term']:.6f} ({entry['by_lambda'][str(lam)]['leading_over_shift']:.4f})"
            for lam in LAMBDAS) + f"   <1/w> = {entry['inverse_omega_average']:.6f}"
              f"   lambda -> inf: {entry['leading_over_shift_large_lambda']['closed_form_limit']:.4f}")
    print("E  lambda  G(lambda)   offset left in  tree correction  critical c1  gap > 0 needs c1 >  interpolated (superseded)")
    for lam in LAMBDAS:
        e = by_lam[str(lam)]
        print(f"   {lam}       {e['G']:.8f}  {e['G_offset_not_removed']:.8f}      {e['total_tree_correction']:+.6f}"
              f"        {e['critical_c1_sensitivity_at_this_truncation']:+8.4f}     {e['c1_at_which_the_gap_vanishes']:+8.4f}"
              f"            {e['superseded_interpolation']['gap']:.8f} ({e['superseded_interpolation']['relative_difference_to_G']:+.2e})")
    print(f"   c2_static = {c2_static:+.6f} +- {c2_uncertainty:.1e}   (finite s: " + ", ".join(
        f"{s_val}: {c2_of[s_val]:+.6f}" for s_val in TAYLOR_S) + f");  G(1)/rigid - 1 = {c2:+.6f}")
    print("   lambda = 4 rigid levels, spacing to the next lower level over m_pi: " + ", ".join(
        f"{k} {v['spacing_to_next_lower_level_over_m_pi']:.3f}" for k, v in rotor.items() if k != "J=1/2")
        + f"; first above m_pi: {scaling['rigid_levels_lambda=4']['first_adjacent_spacing_above_m_pi']}")
    print(f"F  d = {d_static:.7f}  R_P = {R_P:.7f}   (inclusive M1 at zero recoil)")
    for r in rows:
        print(f"   lambda={r['lambda']} omega={r['omega']:.6f} ({r['omega_kind']}): Gamma_incl/eta^2 = "
              f"{r['Gamma_incl_over_eta2']:.4e}  Q eta^2 = {r['Q_eta2']:.3f}")
    print(f"wrote {HERE / 'results.json'} in {timing['seconds']:.1f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--export-lower", metavar="PATH", type=Path, default=None,
                        help="regenerate the s = 3/4 axial profile to PATH, compare with p271_lower.npz, "
                             "and write nothing else")
    arguments = parser.parse_args()
    try:
        main(arguments.export_lower)
    except VerificationError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        raise SystemExit(1)
