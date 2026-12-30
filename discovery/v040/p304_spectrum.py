"""Re-relax the matched hedgehog for each parent, then evaluate the CuPy dipole."""
import os
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import json
from math import sqrt
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import cupy as cp
from scipy.linalg import eigh, null_space

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(next(ROOT.glob("proposals/P304-*/attempts/0001"))))
from frontier_inputs import HADRONS, MESON_INPUT
import response as gpu
from rotor import old, FP


def operator(prof, mp):
    """Capture the full kinetic-orthogonal pencil at a single fixed reference."""
    call = gpu.projective_solve
    pair = []

    def capture(H, K, excluded=None):
        if excluded is not None:
            Q = null_space(excluded.get()[None, :])
            h = Q.T@H.get()@Q
            k = Q.T@K.get()@Q
            _, V = eigh(h,k,subset_by_index=[0,1])
            # Use a mixed basis rather than time series of independent eigenmodes.
            V *= np.sign(V[np.argmax(abs(V),axis=0),np.arange(2)])
            V = V @ np.array([[.8,-.6],[.6,.8]])
            assert np.max(abs(V.T@k@V-np.eye(2))) < 1.e-10
            pair.append(V.T@h@V)
        return call(H,K,excluded)
    with patch.object(gpu,"projective_solve",capture):
        gpu.run(prof, 6., 96, [1,2,3], mp)
    return pair[0]


def relax(k, w, pion, frozen, warm):
    old.K4, old.G_W, old.M_PI_U = k, w, pion
    beta = frozen["beta"]
    a = 2*(FP*pion)**2/(1+sqrt(1+4*beta*(FP*pion)**2))
    mp = dict(frozen, a=a)
    try:
        p = old.solve_radial_bvp(mp["ell"]*a, a/FP**2, beta*a*a/FP**2, warm_start=warm)
    except AssertionError:
        # Use the branch-specific homotopy when a long jump exhausts the mesh.
        p = old.solve_radial_bvp(mp["ell"]*a, a/FP**2, beta*a*a/FP**2)
    return p, mp


def generate(out):
    out.mkdir(parents=True, exist_ok=True)
    frozen = old.solve_meson_matching(MESON_INPUT["r_ud"], MESON_INPUT["dK2_strong_MeV2"])
    k0,w0 = HADRONS["P298"]
    old.K4, old.G_W = k0,w0
    warm = old.solve_radial_bvp()["sol_xy"]
    p, mp = relax(k0,w0,old.M_PI_U,frozen,warm)
    np.save(out/"dipole_operator.npy",operator(p,mp))
    names = ["truncated","overlap_translation","former_negative_rayleigh","projected_low",
             "free_s_wave_floor"]
    ref = [gpu.run(p,6.,n,[1,2,3],mp) for n in (96,144)]
    delta = {a: abs(ref[0][a]-ref[1][a]) for a in names}
    rng = np.random.default_rng(3041)
    X, Y, split, group = [], [], [], []
    failures = []
    for i in range(120):
        k, w, pion = rng.uniform([.020, 7.9, 1.32],[.036, 9.4, 1.69])
        r = rng.choice([5.,5.5,6.,6.5,7.,7.5])
        direction = k > k0 and w < w0
        family = ("both" if direction and r == 7.5 else "coupling" if direction else
                  "radius" if r == 7.5 else "val" if rng.random() < .22 else "train")
        try:
            p, mp = relax(k,w,pion,frozen,warm)
        except AssertionError:
            failures.append([i, k,w,pion,r,family])
            continue
        row = gpu.run(p,r,round(r*16),[1,2,3],mp)
        assert row["kinetic_min"] > 0
        X.append([k,w,pion,r])
        Y.append([row[a] for a in names])
        split.append(family)
        group.append(f"dipole{i}")
    np.savez(out/"p304_spectrum.npz", X=X, y=Y, group=group, split=split,
             features=["kappa","omega","pion","radius"], targets=names,
             kinds=["signed","signed","signed","signed","positive"])
    device = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode()
    print(json.dumps(dict(gpu=device, cupy=cp.__version__, cuda=cp.cuda.runtime.runtimeGetVersion(),
                          failures=failures, refinement_reference=delta),indent=2))


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
