"""Generate P305 scalar-response samples and a separate post-selection audit."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
P305, = ROOT.glob("proposals/P305-*/attempts/0002")
sys.path.insert(0, str(P305))
import verify_p305_v2 as p
a = p.a
base = json.loads((P305 / "results.json").read_text())
G = np.array(base["normalizations"])
TAU = a.T
LAMBDA = base["scalar"]["quartic"]
NAMES = ["eps_e", "eps_u", "eps_d", "eps_n", "eps_max"]


def frozen():
    """Fixed generation frames. No fits anywhere in the grid."""
    a.T = TAU
    C, R, O, _ = a.sterile()
    YY, _ = a.yukawas(C, O)
    link = p.axes(YY[1][4])@p.ckm(p.phasor(C, R, np.eye(3)))@p.axes(YY[2][4]).T
    u, d, s = base["right_normalizations_uds"]
    right = []
    for i, diag in enumerate(([1., base["right_charm"], u], [1., s, d]), 1):
        V = np.linalg.svd(YY[i][4])[2]
        right.append(V.T@np.diag(diag)@V)
    return C, R, right, link


def matrix_factory(tau, matched, grid=36):
    C, R, right, link = frozen()
    a.T = tau
    Y = []
    for r, pair in enumerate(((a.LEFT, a.LEFT), (a.Q, (6, 0, .5, -1)), (a.Q, (7, 0, .5, -1)))):
        y = np.stack([a.p.yukawa_exact(*pair, j, 1j*tau) for j in range(len(a.modes(r, 0)))])
        assert np.max(abs(y.imag)) < 1e-12
        y = y.real
        if r == 0:
            y = y/((6*tau)**.25/np.sqrt(2))
        elif matched:
            y = y@right[r-1]
        Y.append(y)
    O = a.flavor.overlap(tau)[::-1, ::-1]
    assert np.max(abs(O.imag)) < 1e-12
    Y.append(np.einsum("ik,kj->kij", O.real, C)[::-1])
    model = p.Coupled(2, grid, Y, R, link if matched else np.eye(3))
    assert len(model.I) == 62
    a.B = 0.
    fixed = model.quadratic(1, G, portal=0.)
    a.B = 1.
    gap = np.diag(model.quadratic(1, G, portal=0.)-fixed)
    charge = np.zeros_like(fixed)
    for r, ix in enumerate(model.lll):
        rot = model.rot[np.ix_(ix, ix)]
        gram = np.einsum("aij,bij->ab", Y[r], Y[r])
        charge[np.ix_(ix, ix)] = -2*a.LOOP*(1,3,3,1)[r]*G[r]**2*(rot.T@gram@rot)

    def matrix(field, scale, up, down):
        b = np.zeros(62)
        b[:21] = 1.
        b[model.lll[1]] = up
        b[model.lll[2]] = down
        b = model.rot.T@b
        return (fixed + np.diag((field*1e6/p.V_EW)**2*gap)
                + (scale**2-1)*charge - np.outer(b,b)/8)
    return model, matrix


def minimum(model, A):
    """Norm-constrained vacuum. Lift Goldstone only for testing positivity."""
    # Eigenvalues of inverted Hessians resolve the small physical eigenvalues.
    _, V = np.linalg.eigh(A)
    x = V[:, 0]
    nu = -x@A@x
    for _ in range(14):
        M, L = model.quartic(x)
        K = A + M + nu*model.I
        f = np.r_[K@x, (x@x-1)/2]
        if np.max(abs(f)) < 5e-11:
            break
        d = np.linalg.solve(np.block([[K+L, x[:, None]], [x[None, :], np.zeros((1,1))]]), f)
        x -= d[:-1]
        nu -= d[-1]
    else:
        # At hard matching the gap is of order 10^9 in these units.
        # Recompute diagnostics after the last update even at the precision floor.
        M, L = model.quartic(x)
        K = A + M + nu*model.I
        f = np.r_[K@x, (x@x-1)/2]
    lifted = K+np.outer(x,x)
    np.linalg.cholesky(lifted)
    H = K+L+2*LAMBDA*np.outer(x,x)
    np.linalg.cholesky(H)
    # Gauge-lifted eigenvalue in K is 1. Even radial Rayleigh ≤ 1 here.
    gap = min(1/np.linalg.eigvalsh(np.linalg.inv(Q))[-1] for Q in (lifted, H))
    if not 0 < gap < 1 or max(abs(f)) > 1e-6:
        raise ValueError("gap or residual")
    return x, gap, max(abs(f))


def solve(model, A):
    x, gap, err = minimum(model, A)
    response = p.shape(model, x)
    y = np.array([*response, max(response)])
    if not np.all(np.isfinite(y) & (y > 0)):
        raise ValueError("invalid response")
    v = model.rot@x
    ratios = []
    for r in range(4):
        s = np.linalg.svd(model.physical_mass(r, v, G), compute_uv=False)
        ratios.extend([s[2]/s[0], s[1]/s[0]])
    return y, [gap, err, abs(v[model.lll[1][4]]/v[model.lll[2][4]]), *ratios]


def block(item):
    tau, rows = item
    out = []
    for matched in (True, False):
        model, matrix = matrix_factory(tau, matched)
        for key, split, inputs in rows:
            try:
                values = solve(model, matrix(*inputs))
            except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
                out.append((matched, key, split, [*inputs, tau], None, str(exc)))
            else:
                out.append((matched, key, split, [*inputs, tau], values, None))
    return out


def grid():
    rng = np.random.default_rng(30501826)
    bytau = {}
    # Separate tau and soft-source values in validation and the respective challenges.
    sets = [("train", np.linspace(1.17,1.43,8), 36),
            ("val", [1.185,1.4], 26), ("tau", [1.1,1.5], 30),
            ("soft", [1.21,1.38], 30), ("hard", [1.25,1.35], 10)]
    index = 0
    for split, taus, count in sets:
        for tau in taus:
            for _ in range(count):
                field = rng.uniform(3.,12.)
                scale = field*1e6/p.V_EW if split == "hard" else rng.uniform(1.,10.)
                up, down = rng.uniform(.8,1.2,2)
                if split == "soft":
                    if rng.integers(2):
                        up = rng.choice([.6,1.4])
                    else:
                        down = rng.choice([.6,1.4])
                bytau.setdefault(tau, []).append((str(index), split, [field, scale, up, down]))
                index += 1
    return bytau


def generate(dest):
    dest.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = [r for sample in pool.map(block, grid().items()) for r in sample]
    passed = [r for r in rows if r[0] and r[4] is not None]
    np.random.default_rng(305297).shuffle(passed)
    np.savez(dest/"p305.npz", X=np.array([r[3] for r in passed]),
             y=np.stack([r[4][0] for r in passed]),
             features=["field_PeV","cutoff_over_v","soft_up","soft_down","tau"],
             targets=NAMES, kinds=["positive"]*5,
             group=[r[1] for r in passed], split=[r[2] for r in passed])
    # Audit-only branch information and labels never become features.
    (dest/"p305_private.json").write_text(json.dumps(rows, default=lambda x: x.tolist(),
                                                      allow_nan=False)+"\n")
    print("P305 samples written")


def controls():
    model, matrix = matrix_factory(TAU, True)
    alt, fine = matrix_factory(TAU, True, 48)
    central = (6., 1., 1., 1.)
    A = matrix(*central)
    a.B = (6e6/p.V_EW)**2
    assert np.allclose(A, model.quadratic(1, G), rtol=1e-14, atol=1e-14)
    y, _ = solve(model, A)
    assert np.allclose(y[:4], base["scalar"]["shape_norms"], rtol=1e-8, atol=0.)
    # Alternate solver implementation uses the reference radial matching.
    x, *_ = model.solve(A)
    assert np.allclose(p.shape(model,x), y[:4], rtol=1e-8, atol=0.)
    checks = []
    for knobs in [central, (3.,1.,.8,1.2), (12.,10.,1.2,.8), (6.,6e6/p.V_EW,1.,1.)]:
        coarse, _ = solve(model, matrix(*knobs))
        refined, _ = solve(alt, fine(*knobs))
        checks.append(float(max(abs(coarse/refined-1))))
    assert max(checks) < 1e-8
    # Freezing the Gram threshold to its unit-cutoff value is exposed by
    # a change of more than one decade in the largest shape at fixed field.
    cut, _ = solve(model, matrix(6.,10.,1.,1.))
    assert cut[-1] > 10*y[-1] and y[-1] < 3e-7 < cut[-1]
    return dict(anchor=y.tolist(), relative_mesh_changes=checks,
                max_shape_at_cutoff_10=float(cut[-1]))


def summarize(rows):
    from collections import Counter
    valid = [r[4] for r in rows if r[4] is not None]
    out = dict(attempted=len(rows), failed=len(rows)-len(valid),
               reasons=dict(Counter(r[5] for r in rows if r[5] is not None)))
    if not valid:
        return out
    y = np.array([r[0] for r in valid])
    diag = np.array([r[1] for r in valid])
    assert min(diag[:,0]) > 0
    assert np.array_equal(y[:,4], y[:,:4].max(axis=1))
    out.update(
        shape_median=np.median(y, axis=0).tolist(),
        shape_max=np.max(y, axis=0).tolist(),
        argmax_counts=np.bincount(y[:,:4].argmax(axis=1), minlength=4).tolist(),
        over_3e_minus_7=(y>3e-7).sum(axis=0).tolist(),
        min_physical_gap_over_v2=float(diag[:,0].min()),
        max_residual=float(diag[:,1].max()),
        axis_up_over_down_range=[diag[:,2].min(), diag[:,2].max()],
        median_singular_ratios=np.median(diag[:,3:],axis=0).reshape(4,2).tolist(),
    )
    return out


def audit(dest):
    rows = json.loads((dest/"p305_private.json").read_text())
    planned = grid()
    assert len(rows) == 2*sum(map(len, planned.values()))
    entries = {(r[0],r[1]): r for r in rows}
    assert len(entries) == len(rows)
    for tau, designs in planned.items():
        for key, split, inp in designs:
            for flag in (True,False):
                actual = entries[flag,key]
                assert actual[2] == split and actual[3] == [*inp,tau]
    with np.load(dest/"p305.npz") as s:
        assert len(s["group"]) == sum(r[0] and r[4] is not None for r in rows)
        for key, batch, x, y in zip(s["group"],s["split"],s["X"],s["y"],strict=True):
            row = entries[True,key]
            assert row[2] == batch and np.array_equal(row[3], x) and np.array_equal(row[4][0],y)
    return dict(
        controls=controls(), sectors=["e","u","d","nu"], shape_order=NAMES,
        singular_ratio_order=["smallest/largest","middle/largest"],
        branches={name: {key:summarize([r for r in rows if r[0] == flag and r[2] == key])
                         for key in ("train","val","tau","soft","hard")}
                  for name, flag in [("frozen", True), ("unmatched", False)]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=("generate","controls","audit"), default="generate")
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    if args.action == "generate":
        generate(args.data)
    elif args.action == "controls":
        print(json.dumps(controls(), allow_nan=False))
    else:
        print(json.dumps(audit(args.data), allow_nan=False, indent=2))
