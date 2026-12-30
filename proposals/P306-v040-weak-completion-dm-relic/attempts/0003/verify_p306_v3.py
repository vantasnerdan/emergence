"""P306/0003. The relic and weak-current calculation of 0002 on the spectrum of P305/0003.
0002's code runs unchanged except for four places that assumed every extra scalar lies below the pair threshold of the 125 GeV state."""
import json
import os
import sys
from math import fsum, isclose, sqrt
from multiprocessing import Pool
from pathlib import Path
from unittest.mock import patch

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"0002"))
import numpy as np
import verify_p306_v2 as p

first = p.first
THREE = slice(1, 4)


def load(pid):
    return p.baseline(pid, "0003" if pid == "P305" else "0002")


def scalar_data(higgs):
    """0002's checks, with the requirement 'partners below twice the lightest mass' replaced by 'partners between 1 and 10 TeV'."""
    v, vevs, R = higgs["v_GeV"], np.asarray(higgs["vevs_GeV"]), np.asarray(higgs["mixing"])
    assert abs(v/p.first.V_EW-1) < 1e-12 and abs(fsum(vevs**2)/v**2-1) < 1e-12 and np.max(abs(R.T@R-np.eye(len(vevs)))) < 1e-10
    projection = np.array([abs(fsum(c*vevs)/v) for c in R.T]); assert abs(fsum(projection**2)-1) < 1e-10
    even, odd = (np.asarray(higgs[k]) for k in ("masses_GeV", "odd_charged_masses_GeV"))
    assert len(odd)+1 == len(even) == len(vevs) and even[4:].min() > 50*p.TR and odd[3:].min() > 50*p.TR and higgs["non_doublet_alignment_GeV"] > 50*p.TR
    assert abs(even[0]-125.25) < 1e-6 and all(1e3 < x < 1e4 for x in np.r_[even[THREE], odd[:3]])
    return projection, np.r_[even[:4], odd[:3]]


def split(calc, z, proj, strength, threshold, restored):
    """Pairs of the 125 GeV state with its own exchange, and pairs of each heavy state with contact and 125 GeV exchange.
    A heavy pole above threshold is on shell. It is counted once, in the decay term. Light-heavy pairs carry two small projections and are dropped."""
    parts = [(1+3*int(restored))*np.asarray(calc.pair(0, 0, z[:1], proj[:1], strength, threshold))]
    for i in range(1, 7):
        parts.append((1 if i < 4 else 3)*np.asarray(calc.pair(1, 1, np.array([z[0], z[i]]), np.array([proj[0], 0.]), strength, threshold)))
    return np.sum(parts, axis=0)


class PairCut(p.PairCut):
    def __call__(self, *args): return tuple(split(self, *args))


class Scatter(first.Scatter):
    def __call__(self, *args): return float(split(self, *args))


def amplitude_bound(plasma):
    """Largest enhancement of the retained pairs, from 125 GeV exchange at threshold."""
    return 1+3*plasma.radial2/(3*plasma.scalars[0]**2)


def static_checks(plasma, scalar):
    minimum = scalar["phases_energy_over_v4"][0]
    assert isclose(-4*minimum, plasma.lam, rel_tol=1e-10)
    force = sqrt(fsum((plasma.proj*(plasma.scalars[:4]**2-plasma.radial2))**2)*plasma.v2)/(4*sqrt(2))
    # 0002's static crossing asked when a partner enters the pair cut on cooling. Here every partner lies above the cut at all temperatures.
    gaps = [min(plasma.scalars[1:]**2+plasma.shift(T)[0])/(4*(plasma.radial2+max(0., plasma.shift(T)[0]))) for T in (20., 100., plasma.tc, p.TR)]
    assert min(gaps) > 1
    return dict(energy_over_v4=minimum, transverse_force_floor_GeV3=force, partner_over_pair_threshold=[float(g) for g in gaps])


def dropped(higgs, plasma):
    """Size of what the split leaves out."""
    r, m = plasma.proj, plasma.scalars; v2 = plasma.v2
    exchange = fsum(3*plasma.radial2*r[i]**2/m[i]**2 for i in (1, 2, 3)); mixed = fsum(2*r[i]**2 for i in (1, 2, 3))
    assert exchange < 1e-6 and mixed < 1e-4
    return dict(largest_heavy_projection=float(max(r[1:])), heavy_exchange_over_contact=exchange, light_heavy_pairs_over_light_pairs_bound=mixed)


def finer(history):
    """Twice the time steps and collision nodes, so 0002's convergence tests also hold for the Boltzmann-suppressed TeV decays."""
    def run(grav, higgs, tower, h, resolution, **kw): return history(grav, higgs, tower, h, 2*resolution, **kw)
    return run


def patched():
    out = [patch.object(p, k, v) for k, v in (("load", load), ("scalar_data", scalar_data), ("PairCut", PairCut), ("amplitude_bound", amplitude_bound), ("static_checks", static_checks))]
    return out+[patch.object(first, "scalar_data", scalar_data), patch.object(first, "Scatter", Scatter), patch.object(first, "thermal_history", finer(first.thermal_history)), patch.object(p, "thermal_history", finer(p.thermal_history))]


def new_spectrum(_=None):
    ps = patched(); [q.start() for q in ps]
    try:
        r = p.evaluate(); h = r["upstream"]["P305"] | {"mixing": load("P305")["transfer"]["mixing"]}; _, tower = p.weak(h, r["upstream"]["P304"])
        plasma = p.Plasma(h, tower, 1.); r["dropped"] = dropped(h, plasma)
        full = r["paired"]["thermal"]; only = PairCut.__call__
        PairCut.__call__ = lambda self, z, proj, s, t, res: tuple((1+3*int(res))*np.asarray(self.pair(0, 0, z[:1], proj[:1], s, t)))
        try: light = p.thermal_history(r["upstream"]["P303"], h, tower, r["upstream"]["P303_partners"]["h_b"], 1)
        finally: PairCut.__call__ = only
        r["dropped"]["heavy_pairs_share_of_abundance"] = 1-light["Omega_h2_c1"]/r["paired"]["coarse_c1"]
    finally: [q.stop() for q in ps]
    return r


def old_spectrum(_=None):
    """Control: 0002's own code and spectrum. It must refuse the new spectrum."""
    old = p.baseline("P306", "0002"); up = old["upstream"]; h = up["P305"] | {"mixing": p.baseline("P305", "0002")["transfer"]["mixing"]}; _, tower = p.weak(h, up["P304"])
    omega = p.thermal_history(up["P303"], h, tower, up["P303_partners"]["h_b"], 2)["Omega_h2_c1"]
    new = load("P305"); refused = False
    try: p.scalar_data(new["transfer"])
    except AssertionError: refused = True
    assert refused and isclose(omega, old["paired"]["thermal"]["Omega_h2_c1"], rel_tol=1e-9)
    return dict(Omega_h2_c1=old["paired"]["thermal"]["Omega_h2_c1"], c_matched=old["paired"]["c_matched"], old_code_refuses_new_spectrum=refused)


def evaluate():
    with Pool(2) as pool:
        a, b = pool.apply_async(new_spectrum), pool.apply_async(old_spectrum); r, old = a.get(), b.get()
    r["against_0002"] = dict(old, coefficient_ratio=r["paired"]["thermal"]["Omega_h2_c1"]/old["Omega_h2_c1"], coupling_ratio=r["paired"]["c_matched"]/old["c_matched"])
    assert abs(r["against_0002"]["coupling_ratio"]-1) < .01
    return r


if __name__ == "__main__":
    result = evaluate()
    (HERE/"results.json").write_text(json.dumps(result, indent=2, allow_nan=False, default=float)+"\n")
    t, q = result["paired"]["thermal"], result["against_0002"]
    print(json.dumps(dict(Omega=t["Omega_h2_c1"], c=result["paired"]["c_matched"], Tc=t["Tc_GeV"], against=q, dropped=result["dropped"], static=result["paired"]["static_checks"], current=result["current_closure"], variations=result["paired"]["thermal_variations"], unpaired=result["relic"]["c_matched"])))
    print("[PASS] P306/0003 relic and weak-current tests on the spectrum of P305/0003")
