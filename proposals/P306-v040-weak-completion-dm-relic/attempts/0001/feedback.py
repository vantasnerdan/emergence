"""Feed the weak/relic solution back into P303's charges and pressure."""
import json
import os
import sys
from math import exp, fsum, isclose, log1p, pi
from pathlib import Path

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "scripts"))
from frontier_inputs import B_CHI, M_CHI_GEV, MESON_INPUT, DELTA_M_MEV, baseline


def load(pid):
    path, = (ROOT / "proposals").glob(pid + "-*/attempts/0001/results.json")
    return json.loads(path.read_text())


def vacuum(gravity, c, v):
    """Finite light-triplet Coleman-Weinberg difference, mu=m_chi."""
    inputs = gravity["transfer"]
    length = inputs["L_chi"]
    target = inputs["V_swap_GeV4"]
    m2 = M_CHI_GEV**2
    prefactor = 3 / (64 * pi**2)

    def shift(L):
        delta = c * exp(-B_CHI * L / 2) * v**2 / 2
        # Subtract F(m²) symbolically before evaluation.
        value = prefactor * ((m2 + delta)**2 * log1p(delta / m2)
                             - 1.5 * delta * (2*m2 + delta))
        slope = -B_CHI * delta * prefactor * (m2 + delta) * (log1p(delta / m2) - 1)
        return value, slope, delta

    dv, slope, delta = shift(length)
    step = 1e-5
    numerical = (shift(length + step)[0] - shift(length - step)[0]) / (2*step)
    assert isclose(slope, numerical, rel_tol=5e-9)
    assert 0 < delta/m2 < 1e-8 and dv < -1e30 * target
    assert isclose(dv, -2 * prefactor * m2 * delta, rel_tol=1e-8)
    locks = gravity["endpoints"]
    C = np.asarray(locks["C_over_Lambda4"]) * locks["Lambda_GeV"]**4
    pressure = np.array([0., 0., 0., slope])
    raw = pressure - 2 * dv * np.asarray(gravity["geometry"]["dlnD"])
    # A constant counterterm cancels the value, not its length derivative.
    dx = np.linalg.solve(C, -pressure)
    assert np.linalg.norm(dx, ord=np.inf) < 1e-20
    residual = fsum(dx * pressure)/2
    assert abs(residual) > target
    return {"delta_m2_GeV2": delta, "delta_V_GeV4": dv, "delta_over_swap": dv/target,
            "delta_Einstein_gradient_GeV4": raw.tolist(), "dL_GeV4": slope,
            "after_constant_shift_dx": dx.tolist(),
            "relaxation_energy_over_swap": residual/target}


def check_spurion(higgs):
    """P304 uses the isovector difference and the P289 chiral source."""
    u, d = higgs["ud_MSbar_2GeV_MeV"]
    assert isclose(d-u, DELTA_M_MEV, rel_tol=1e-9)
    assert isclose(u/d, MESON_INPUT["r_ud"], rel_tol=1e-9)
    assert isclose(2*higgs["s_MSbar_2GeV_MeV"]/(u+d), MESON_INPUT["ms_over_mhat"], rel_tol=1e-9)


def sterile_projection(p305):
    """Bound the omitted heavy-neutrino probability in P305's type-I seesaw."""
    md = baseline("P297")["row_11_fixed_texture"]["p290_zerofit_m_e_MeV"] * 1e-3
    singular = np.asarray(p305["flavor"]["D_singular_values"]) * md
    effective = max(p305["transfer"]["neutrino_eV"]) * 1e-9
    heavy_floor = min(singular)**2 / effective
    # The heavy block is perturbed by an off-diagonal matrix of norm ||D||.
    # Each of the three light singular values is then at most ||D||.
    norm = max(singular)
    assert heavy_floor - norm > 1e4
    leakage = 3 * (norm / (heavy_floor - norm))**2
    assert leakage < 2e-14
    return {"heavy_floor_GeV": heavy_floor - norm, "missing_weight_bound": leakage}


def feedback(c, m_e_MeV):
    gravity = load("P303")
    p305 = load("P305")
    higgs = p305["transfer"]
    check_spurion(higgs)
    matter = gravity["matter"]
    assert 0 < m_e_MeV < matter["P290_me_MeV"]
    modes = np.asarray(gravity["endpoints"]["columns_v"])
    dlog = np.asarray(gravity["geometry"]["dlnD"])
    w3 = {}
    for name, z in (("H", 1), ("Ti", 22), ("Pt", 78), ("Fe", 26)):
        q = matter["rest_minus_binding"][name]
        mass = fsum((q["mass_MeV"], z * (m_e_MeV - matter["P290_me_MeV"])))
        # S and the independent W3 strip coordinates do not co-vary.
        slope = (q["d_nucleons"] - q["d_binding"]) / mass
        assert abs(slope - matter["dln_mJ_dS"][name]) > 1e-4
        charge = np.array([slope, 0, 0, 0]) - dlog/2
        w3[name] = {"mass_MeV": mass, "dln_mJ_dS": slope, "charges": (charge @ modes).tolist()}
    return {"W3_composites": w3, "triplet_loop": vacuum(gravity, c, higgs["v_GeV"]),
            "sterile_projection": sterile_projection(p305)}
