"""Independent frozen-arm pion response on the P304 chiral branch (Fleet 1832)."""
import json
import os
from math import pi, sqrt

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np
from scipy.integrate import cumulative_simpson, simpson, solve_bvp
from scipy.linalg import cholesky_banded, solve_banded
from scipy.special import spherical_in, spherical_kn
if __package__:
    from .frontier_inputs import baseline
else:
    from frontier_inputs import baseline


def check_chiral():
    """Test linear exchange, then vary the frozen chiral mass to quadratic order."""
    data = baseline("P304")
    arm = data["core"]["arm"]
    target = baseline("P300")["row16"]["M_N_input_MeV"]
    row = data["gpu"]["relaxed_row"]
    assert row["truncated"] < 0 < row["full_low"] < row["projected_low"]
    assert row["projected_low"] < row["free_s_wave_floor"] < row["former_negative_rayleigh"]
    # Conventions in P289/0001 and P304/0001, independent of any mass fit.
    unit, fp = sqrt(950*197.3269804), 92.4
    mu = 139.57/unit
    assert abs(mu*unit/fp - sqrt(row["threshold"])) < 1e-12

    def radial(box, count):
        t = np.linspace(1.e-6, box, 600)
        start = np.exp(-.5*t*t)

        def eq(x, y, e):
            g, f = y
            return np.array([-(e[0]+x)*f, (e[0]-x)*g-2*f/x])

        def bc(a, b, e):
            return [a[0]-1, a[1]-t[0]*e[0]/3+t[0]**2/4, b[0]-b[1]]

        sol = solve_bvp(eq, bc, t, np.array([start, t*start/2]), p=[1.6],
                        tol=1.e-10, max_nodes=30000)
        assert sol.success and abs(sol.p[0]*unit-arm["E_MeV"]) < 1e-6
        x = np.linspace(0., box, count+1)
        g, f = sol.sol(x)/sqrt(simpson(np.sum(sol.sol(x)**2, axis=0)*x*x, x=x))
        assert min(g) > -1.e-10 and min(f) > -1.e-10
        # W satisfies the dimensionless radial l=1 Yukawa equation.
        source = x*g*f
        small = spherical_in(1, mu*x)
        large = np.r_[0., spherical_kn(1, mu*x[1:])*2/pi]
        left = cumulative_simpson(x*x*source*small, x=x, initial=0)
        right = cumulative_simpson((x*x*source*large)[::-1], x=-x[::-1], initial=0)[::-1]
        W = mu*(large*left+small*right)
        work = simpson(x*x*source*W, x=x)
        A = unit**3*work/(6*pi*fp**2)
        peak = W.max()*unit**2/(2*pi*fp**2)
        # Expanding cos(|pi|/fp) in the scalar string adds -V to the
        # quadratic operator for three frozen valence arms. Test its size.
        V = 3*unit**2*x*(g*g-f*f)/(4*pi*fp**2)
        ratio = simpson(x*x*V*W*W, x=x)/work
        # Independent finite difference on xW, regular at 0. At the outer
        # wall continue the exact decaying l=1 Yukawa tail into a ghost point.
        dx = box/count
        diag = 2/dx**2+2/x[1:]**2+mu**2
        tail = np.exp(-mu*dx)*(1+1/(mu*(box+dx)))/(1+1/(mu*box))
        diag[-1] -= tail/dx**2
        off = -np.ones(count-1)/dx**2
        rhs = (x*source)[1:]

        def response(d):
            u = solve_banded((1,1), np.array([np.r_[0.,off], d, np.r_[off,0.]]), rhs)
            return simpson(np.r_[0.,rhs*u], x=x)/work

        assert abs(response(diag)-1) < 1e-5
        shifted = diag - V[1:]
        # Check static positivity by Cholesky. Invert the threshold for
        # loss of positivity to obtain the largest Rayleigh ratio V/L.
        def positive(scale):
            try:
                cholesky_banded(np.array([diag-scale*V[1:], np.r_[off,0.]]), lower=True)
                return True
            except np.linalg.LinAlgError:
                return False

        assert positive(1.) and not positive(2.)
        lo, hi = 1., 2.
        for _ in range(26):
            mid = (lo+hi)/2
            if positive(mid):
                lo = mid
            else:
                hi = mid
        return A, peak, ratio, 1/hi, response(shifted)

    coarse = radial(10., 5000)
    A, peak, ratio, maximal, corrected = fine = radial(14., 14000)
    assert np.allclose(coarse, fine, rtol=3e-6, atol=1e-10)
    assert 0 < ratio < maximal < 1
    assert 1/(1-ratio) < corrected < 1/(1-maximal)
    # On symmetric spin-flavor pairs, (1+σ·σ)(1+τ·τ)=4.
    def factor(j):
        spin = (4*j*(j+1)-9)/2
        return 2*(9-2*spin)

    n, delta = factor(.5), factor(1.5)
    assert (n+27,delta+27) == (57,33)
    excess = arm["three_E_MeV"]-target
    assert abs((n-delta)*A/293.7-1) < .01 and excess-n*A > 790
    assert sqrt(19)*peak > 1 and corrected > 2
    return dict(A_MeV=A, pair_N_MeV=-n*A, pair_Delta_MeV=-delta*A,
                gap_MeV=(n-delta)*A, residual_MeV=excess-n*A,
                gap_if_all_binding_MeV=excess*(n-delta)/n,
                residual_if_gap_293_7_MeV=excess-293.7*n/(n-delta),
                peak_w_over_fp=peak, peak_N_rms_angle=sqrt(19)*peak,
                scalar_curvature_fraction=ratio, maximal_fraction=maximal,
                frozen_quadratic_exchange_ratio=corrected,
                former_direction=row["former_negative_rayleigh"],
                projected_level=row["projected_low"])


if __name__ == "__main__":
    print(json.dumps(check_chiral(), indent=2, allow_nan=False))
