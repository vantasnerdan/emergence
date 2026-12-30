"""Export unscaled paired-sector histories. Run separately from the search."""
import os

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from math import exp, fsum, log, pi, sqrt
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(next(ROOT.glob("proposals/P306-*/attempts/0002"))))
import verify_p306_v2 as model


@cache
def inputs():
    p305 = model.load("P305")
    higgs = p305["transfer"] | {"charged_u_d_GeV": p305["flavor"]["charged_u_d_GeV"]}
    tower, _, _ = model.first.strip(higgs["v_GeV"], max(higgs["charged_u_d_GeV"][0]))
    return model.load("P303"), higgs, tower


def run_parent(job):
    directory, split, group, tr, length, d_ratio, hard, response = job
    rng = np.random.default_rng(group)
    gravity, higgs, tower = inputs()
    b = model.B_CHI
    h = exp(-b*length/2)
    # The vacuum term follows the odd winding sum of P306/0001.
    terms = []
    for k in range(1, 12, 2):
        w = 1/(2*k*length)
        terms.append(h**(4*k)/k*(2*b*b*w*w + 6*b*w**3 + 6*w**4))
    grav = dict(D_GeV2=gravity["transfer"]["D_GeV2"]*d_ratio,
                V_swap_GeV4=model.first.U**4/(4*pi*pi)*fsum(terms))
    plasma = model.Plasma(higgs, tower, response)
    tc = plasma.tc
    mh = plasma.scalars[0]
    pieces = [(min(tr, tc), 2., False, 112)]
    if tr > tc:
        pieces.insert(0, (tr, tc, True, 32))

    # The two copies of the phase boundary have the same state and u.
    bath = []
    for high, low, hot, n in pieces:
        for x in np.linspace(0., log(high/low), n+1):
            T = high*exp(-x)
            _, s, rho, _, shift, frac = plasma.state(T, hot)
            bath.append([log(tr/high)+x, T/mh, sqrt(frac), s/T**3, rho/T**4,
                         sqrt(mh**2+hard*shift)/mh])
    bath = np.array(bath)

    def solve(c, resolution):
        sampled = []

        def capture(fun, span, y0, **kw):
            sol = solve_ivp(fun, span, y0, **kw)
            n = pieces[len(sampled)][3]
            state = sol.sol(np.linspace(*span, n+1))
            sampled.append(np.array([fsum(col) for col in state[:4].T])/model.EXPANSION)
            return sol

        # thermal_history's h argument is the full portal vertex here.
        with patch.object(model, "solve_ivp", capture):
            result = model.thermal_history(grav, higgs, tower, c*h, resolution,
                                           response=response, hard=hard, tr=tr)
        production = np.concatenate(sampled)
        assert production.shape == bath[:, 0].shape
        assert abs(production[-1]*model.EXPANSION/result["Omega_h2_c1"]-1) < 1e-12
        return production, result["without_entropy_derivative"]/model.EXPANSION

    controls = split == "challenge"
    couplings = [0., .045, .095] if controls else [0., .035, .07]
    initials = [0., 7e-11 if controls else 3e-11]
    rows, labels = [], []
    refinement = 0.
    for c in couplings:
        if c == 0:
            # The analytic zero-source limit avoids the verifier's strict positivity tests.
            production, no_jac = np.zeros(len(bath)), 0.
        else:
            production, no_jac = solve(c, 1)
            if split not in ("train", "validation"):
                fine, _ = solve(c, 2)
                refinement = max(refinement, max(abs(fine-production))/fine[-1])
        for initial in initials:
            rows.append(np.column_stack((bath, production+initial)))
            labels.append([c, initial, no_jac])
    order = rng.permutation(len(rows))
    public = directory/split/f"{group}.npz"
    np.savez_compressed(public, data=np.array(rows)[order])
    meta = dict(TR=tr, L=length, D_ratio=d_ratio, hard=hard, response=response, Tc=tc,
                labels=np.array(labels)[order].tolist(), refinement=refinement)
    (directory/"private"/f"{group}.json").write_text(json.dumps(meta, allow_nan=False))


def coherent():
    """Sudden-start estimate on the unperturbed selected plasma only (entry 1824)."""
    gravity, higgs, tower = inputs()
    plasma = model.Plasma(higgs, tower, 1.)
    T = model.TR
    p, s, rho, *_ = plasma.state(T, T >= plasma.tc)
    trace = fsum([rho, -3*p])
    beta = gravity["exchange"]["mode_charges"]["chi"][0]
    m = gravity["endpoints"]["masses_GeV"][0]
    D = gravity["transfer"]["D_GeV2"]
    density = beta**2*trace**2/(2*D*m*m)
    omega = model.EXPANSION/model.MX*density/s
    return dict(TR_GeV=T, Theta_GeV4=trace, s_GeV3=s, beta=beta, m_GeV=m, D_GeV2=D,
                H_over_m=sqrt(rho/(3*D))/m, rho_osc_GeV4=density,
                sudden_Omega_osc_h2=omega, tracking_Omega_osc_h2=0.,
                linear_ramp_mtau_20=omega*np.sinc(10/pi)**2)


def generate(directory, stage):
    private = directory/"private"
    private.mkdir(parents=True, exist_ok=True)
    if stage == "develop":
        splits = [("train", 20), ("validation", 8)]
    elif stage == "holdout":
        assert (directory/"frozen.json").exists()
        splits = [("unseen", 5), ("challenge", 5), ("shift", 6)]
        (private/"scales.json").write_text(json.dumps(dict(
            expansion=model.EXPANSION, mh=inputs()[1]["masses_GeV"][0], coherent=coherent())))
    else:
        raise ValueError(stage)
    jobs = []
    for index, (split, count) in enumerate(splits):
        rng = np.random.default_rng(701+index+(stage == "holdout")*10)
        (directory/split).mkdir()
        for i in range(count):
            group = int(rng.integers(1 << 52))
            tr = rng.uniform(265, 300) if split == "challenge" else rng.uniform(180, 255)
            response = (.55, 1.75)[i % 2] if split == "shift" else 1.
            jobs.append((directory, split, group, tr, rng.uniform(2.045, 2.12),
                         rng.uniform(.65, 1.35), rng.uniform(0., 2.), response))
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(run_parent, jobs))
    print(stage, len(jobs), "parents")


if __name__ == "__main__":
    generate(Path(sys.argv[1]), sys.argv[2])
