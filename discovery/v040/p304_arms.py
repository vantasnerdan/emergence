"""Resolved scalar/vector string-arm BVP. No load of the wired axial column."""
import os
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

from pathlib import Path
from math import sqrt
import sys
import numpy as np
from scipy.integrate import cumulative_simpson, simpson, solve_bvp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from frontier_inputs import U_MEV


def arm(m, v, radius=10., samples=5000):
    """m in units sqrt(sigma), fields g and f with measure r² dr."""
    grid = np.linspace(1.e-4, radius, 350)

    def ode(x, u, p):
        g, f = u
        return np.array([-(p[0]+m+(1-2*v)*x)*f, (p[0]-m-x)*g-2*f/x])

    def bc(a, b, p):
        return np.array([a[0]-1, a[1]-grid[0]*(p[0]-m)/3+grid[0]**2/4,
                         b[1]*sqrt(1-2*v)-b[0]])

    g0 = np.exp(-grid**2/2)
    sol = solve_bvp(ode, bc, grid, np.array([g0, grid*g0/2]), p=[1.65],
                    tol=1.e-9, max_nodes=18000)
    assert sol.success, sol.message
    x = np.linspace(grid[0], radius, samples+1)
    g, f = sol.sol(x)
    assert min(g) > -1.e-11 and min(f) > -1.e-11

    def integ(y):
        return simpson(y, x=x)

    norm = integ(x*x*(g*g+f*f))
    rho = x*x*(g*g+f*f)/norm
    j = 2*x*x*g*f/norm
    gs = integ(x*x*(g*g-f*f))/norm
    # Angular average of sigma_z in the l=1 lower spinor is -1/3.
    ga = (5/3)*integ(x*x*(g*g-f*f/3))/norm
    J = 2*integ(rho/x*cumulative_simpson(rho, x=x, initial=0))
    K = (4/9)*integ(j/x**2*cumulative_simpson(x*j, x=x, initial=0))
    assert 0 < K < J
    return np.array([sol.p[0], gs, ga, (K-J)/3])


def generate(out):
    rng = np.random.default_rng(304)
    design = [(m,v) for m in np.linspace(0., .16, 17) for v in np.linspace(0., .4, 17)]
    err = max(np.max(abs(arm(m,v)-arm(m,v,13.,10000)))
              for m,v in ((0.,0.), (.16,.4), (.08,.2)))
    assert err < 2e-8
    X, y, split, group = [], [], [], []
    for k,(m,v) in enumerate(design):
        partition = ("both" if m >= .13 and v >= .35 else "mass" if m >= .13 else
                     "vector" if v >= .35 else "val" if rng.random() < .2 else "train")
        outputs = arm(m,v)
        for tension in (650., 950., 1250.):   # MeV/fm
            q = sqrt(tension*197.3269804)/U_MEV
            X.append([q*q, m*q, v])
            y.append(outputs)
            split.append(partition)
            group.append(f"arm{k}")
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out/"p304_arms.npz", X=X, y=y, split=split, group=group,
             features=["sigma", "mass", "vector"],
             targets=["energy", "scalar", "axial", "em"],
             kinds=["positive"]*3+["signed"])
    print("arm groups", len(design), "refinement max", err)


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
