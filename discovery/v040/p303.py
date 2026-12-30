"""Generate P303 parent solutions. Run from the repository root on a compute host."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

from itertools import permutations
from math import exp, expm1, fsum, isclose, log, log1p, sqrt, tanh
from pathlib import Path
import sys

import mpmath as mp
import numpy as np
from scipy.linalg import eigh

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(next(ROOT.glob("proposals/P303-*/attempts/0001"))))
import verify_p303 as p

# A, Z, binding energy per nucleon (MeV). Only dimensionless columns leave the generator.
NUCLEI = dict(H=(1,1,0.), Fe=(56,26,8.79), Ti=(48,22,8.72), Pt=(195,78,7.91))
UNSEEN = frozenset(("Ti","Pt"))
BULK = ["epsilon", "lock_scale", "length"]
RADIAL = BULK + ["radius"]
S = p.S_STAR


def prepare():
    matter = p.matter()
    raw, slope = {}, {}
    for name,(A,Z,b) in NUCLEI.items():
        d = matter["rest_minus_binding"][name]
        # Multipliers on Z and A-Z are universal in this model. Retain the three
        # additive input contributions separately, never divide by the body mass.
        raw[name] = [A,Z,b/p.U_MEV] + [d[k]/p.U_MEV for k in ("d_nucleons","d_electrons","d_binding")]
        slope[name] = fsum([d["d_nucleons"], d["d_electrons"], -d["d_binding"]])/d["mass_MeV"]
        assert isclose(slope[name], matter["dln_mJ_dS"][name], rel_tol=1e-13)
    return raw, slope, p.ir.visible_transfer_F_and_deriv(S, p.M)


def bodies(*labels):
    return [f"{k}_{body}" for body in labels for k in ("A","Z","binding","dN","de","dB")]


def solve(eps, scale, length, visible, stiffness=1., digits=112):
    # Redo the dimensionless locks for each parent, no shooting on observed quantities.
    Y, width = p.WIDTH/eps, p.WIDTH
    D, _, g, _ = p.strip(Y, width, visible, length)
    j = np.diag([10*tanh(2.5*S)/sqrt(p.integral(lambda t: p.ir.warp(t)**2,0,S)),
                 10*eps/sqrt(expm1(2*eps*Y)/(2*eps)),10/sqrt(expm1(2*width)/2),1.])
    j[3,0] = -length*p.ir.conformal_length_deriv(S)/p.ir.conformal_length(S)
    C = j.T @ np.diag([1., stiffness, 1., 1.]) @ j
    Z = np.array([[2.,0,0,0],[0,2.,1.,0],[0,1.,1.,0],[0,0,0,.5]])+1.5*np.outer(g,g)
    # The tiny S components of the gravity-like modes control differential signs.
    with mp.workdps(digits):
        Q = mp.cholesky(mp.matrix(Z.tolist()))**-1
        eig, vec = mp.eigsy(Q * mp.matrix(C.tolist()) * Q.T)
        vals = np.array(eig.tolist(), dtype=float).ravel()
        modes = np.array((Q.T*vec).tolist(), dtype=float)
    assert vals[0] > 0 and np.allclose(vals, eigh(C,Z,eigvals_only=True), rtol=1e-10, atol=32*np.finfo(float).eps*vals[-1])
    assert np.linalg.norm(C@modes - (Z@modes)*vals) < 1e-12
    lam = scale*p.V_EW
    masses = lam**2*np.sqrt(vals/D)/p.U
    winding = p.ir.shadow_odd_winding(length,p.B_CHI)
    shift = -np.linalg.solve(C, np.array([0,0,0,winding["dJ_dL"]/winding["J_b"]])-2*g)
    assert max(abs(shift))*p.swap(length)/lam**4 < 1e-53
    bulk = [log(sqrt(D)/p.U),log(masses[0]),log(1/masses[0]),log(p.swap(length)/(3*D*p.H0**2))]
    return bulk, g, masses, modes


def interaction(solution, slope, pair, radius):
    _, g, masses, modes = solution
    q = {n: (np.array([s,0,0,0])-g/2)@modes for n,s in slope.items()}
    a,b,source = pair
    u = masses*radius
    def common(name):
        w = 2*q[name]*q[source]*np.exp(-(u-u[0]))
        both = [fsum(w),fsum(w*(1+u))]
        assert both[1] >= both[0] > 0
        return np.log(both)-u[0]
    la,lb = common(a),common(b)
    # Form the covector difference first. Signed Eotvos statistic for each kernel.
    diff = 2*(slope[a]-slope[b])*modes[0]*q[source]*np.exp(-(u-u[0]))
    delta = np.array([fsum(diff),fsum(diff*(1+u))])
    differential = delta*np.exp(-u[0])/(1+.5*(np.exp(la)+np.exp(lb)))
    return la, differential


def designs(rng):
    for split, n in [("train",320),("val",80),("interior",64),("corner",64),
                     ("species",64),("stiffness",64)]:
        for index in range(n):
            while True:
                raw = rng.uniform([.045,500,1.95],[.056,1500,2.31])
                if (raw[0] < .048 and raw[2] < 2.04) == (split=="corner"):
                    break
            st = (4. if index%2 else .25) if split=="stiffness" else 1.
            yield split, raw.tolist(), st


def generate(out):
    out.mkdir(parents=True,exist_ok=True)
    raw,slope,visible = prepare()
    records = {key: [] for key in ("bulk","pair","difference")}
    rng = np.random.default_rng(821303)
    choices = [(a,b,c) for a,b in permutations(NUCLEI,2) for c in NUCLEI
               if UNSEEN != {a,b} and UNSEEN != {a,c} and UNSEEN != {b,c}]
    for index, (split,x,st) in enumerate(designs(rng)):
        key = f"gravity{index}"
        sol = solve(*x, visible, st)
        if index%37 == 0:
            check = solve(*x, visible, st, digits=145)
            assert np.allclose(check[0], sol[0], rtol=1e-12, atol=1e-13)
            for radius in (1e6,3e8,1e9):
                for a,b in zip(interaction(sol,slope,("Ti","Pt","Fe"),radius),
                               interaction(check,slope,("Ti","Pt","Fe"),radius),strict=True):
                    assert np.allclose(a,b,rtol=1e-10,atol=0.)
        if split != "species":
            records["bulk"].append((x, sol[0], key, split))
        samples = rng.choice(len(choices), 4, replace=False)
        for k,i in enumerate(samples):
            a,b,c = choices[i]
            radius = 10.**rng.uniform(4.5,9.)
            xr = x+[radius]
            if split=="species":
                a,b,c = "Ti","Pt","Fe"
                common = interaction(sol,slope,(a,c,b),radius)[0]
                peer = b
            else:
                common = interaction(sol,slope,(a,b,c),radius)[0]
                peer = c
            diff = interaction(sol,slope,(a,b,c),radius)[1]
            assert np.all(diff != 0)
            records["pair"].append((xr+raw[a]+raw[peer],common,key,split))
            records["difference"].append((xr+raw[a]+raw[b]+raw[c],diff,key,split))
    def save(key, features, targets, kind):
        x,y,group,split = zip(*records[key])
        assert np.all(np.isfinite(y))
        np.savez(out/f"p303_{key}.npz", X=np.asarray(x,dtype=float), y=np.asarray(y,dtype=float),
                 split=split, group=group, features=features, targets=targets, kinds=[kind]*len(targets))
    save("bulk",BULK,["log_planck","log_mass","log_range","log_omega"],"log")
    save("pair",RADIAL+bodies("a","src"),["log_potential","log_force"],"log")
    save("difference",RADIAL+bodies("a","b","src"),["delta_potential","delta_force"],"signed")


if __name__ == "__main__":
    generate(Path("data"))
