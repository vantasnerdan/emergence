"""P304/0002. Finite sources, translation-invariant exclusion and the regulated loop."""
import argparse
import json
import os
from math import fsum, pi, sqrt
from pathlib import Path
import sys

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "0001"))

import numpy as np
from scipy.integrate import cumulative_simpson, quad, simpson, solve_bvp
import verify_p304 as prior
from frontier_inputs import DELTA_M_MEV, MESON_INPUT, baseline
from rotor import ALPHA_EM, old
from arm import UNIT, asymmetry


def quark_masses():
    d = DELTA_M_MEV / (1-MESON_INPUT["r_ud"])
    return (d-DELTA_M_MEV, d)


def finite_current(radius, n):
    """Solve at distinct masses. The only spectator pair is u,d in either nucleon."""
    x = np.linspace(1.e-5, radius, 501)
    r = np.linspace(x[0], radius, n+1)

    def integral(y):
        return float(simpson(y, x=r))

    def solve(mass):
        m = mass/UNIT

        def ode(t, y, E):
            g, f = y
            return np.array([-(E[0]+m+t)*f, (E[0]-m-t)*g-2*f/t])

        def bc(a, b, E):
            return np.array([a[0]-1, a[1]-x[0]*(E[0]-m)/3+x[0]**2/4, b[1]-b[0]])

        phi = np.exp(-x*x/2)
        sol = solve_bvp(ode, bc, x, np.array([phi, x*phi/2]), p=[1.63],
                        tol=2.e-10, max_nodes=30000)
        assert sol.success
        g, f = sol.sol(r)
        assert min(g) > -1.e-12 and min(f) > -1.e-12
        norm = sqrt(integral(r*r*(g*g+f*f)))
        G, F = r*g/norm, r*f/norm
        rho, j = G*G+F*F, 2*G*F
        J = 2*integral(rho/r*cumulative_simpson(rho, x=r, initial=0))
        K = (4/9)*integral(j/r**2*cumulative_simpson(r*j, x=r, initial=0))
        assert 0 < K < J
        check = prior.arm.dirac(mass)
        assert abs(check["J"]-J) < 1e-8 and abs(check["magnetic_kernel"]-K) < 1e-8
        E = sol.p[0]*UNIT
        assert abs(E - check["E_MeV"]) < 1e-7
        return G, F, dict(m_MeV=mass, E_MeV=E, J=J, K=K, pair=J-K)

    mu, md = quark_masses()
    Gu, Fu, u = solve(mu)
    Gd, Fd, d = solve(md)
    gV = integral(Gu*Gd+Fu*Fd)
    gs = integral(Gu*Gd-Fu*Fd)
    ga = (5/3)*integral(Gu*Gd-Fu*Fd/3)
    delta = d["E_MeV"]-u["E_MeV"]
    assert 0 < 1-gV < 1e-5
    assert abs((1-gV)-.5*integral((Gu-Gd)**2+(Fu-Fd)**2)) < 1e-14
    assert abs(delta*gV-DELTA_M_MEV*gs) < 1e-8
    # Q_d^2=1/9, Q_u^2=4/9; common u-d contributions cancel by interchange.
    em = ALPHA_EM*UNIT*(d["pair"]-4*u["pair"])/9
    assert gs/gV > .69 and ga/gV > 1.32 and delta+em > .712
    return dict(up=u, down=d, gV=gV, gS_over_gV=gs/gV, gA_over_gV=ga/gV,
                A_beta=asymmetry(ga/gV), strong_MeV=delta, EM_MeV=em,
                delta_np_MeV=delta+em, unit_scalar_Ward_error_MeV=abs(delta*gV-DELTA_M_MEV*gs))


def mass_bounds():
    sigma = UNIT**2
    target = baseline("P300")["row16"]["M_N_input_MeV"]
    floor = 4-sqrt(2)
    recoil = sqrt((6*floor-3)*sigma)
    # Check monotonicity independently of the oscillator comparison.
    scan = [[prior.arm.dirac(m, v)["E_MeV"] for m in (0., *quark_masses(), 30.)]
            for v in (0., .2, .4, .48)]
    assert np.min(np.diff(scan, axis=1)) > 0 and np.min(np.diff(scan, axis=0)) > 0
    assert scan[0][0] > UNIT*sqrt(floor)
    # Sharp 3D |p| Hardy bound via Schur's test. At |p|=1 angular reduction
    # gives int log((1+t)/(1-t)) dt/t twice on the unit interval.
    schur = 2/pi*quad(lambda t: (np.log1p(t)-np.log1p(-t))/t,
                      0, 1, epsabs=1e-12, epsrel=1e-12)[0]
    assert abs(schur - pi/2) < 1e-11
    def y_lower(pair_strength):
        return 3*sqrt(2*sigma*(2/pi-pair_strength))
    # CM-free Jacobi Gaussian, junction at centroid, each kinetic <= |p|+m.
    y_upper = 12*sqrt(2/(3*pi))*UNIT + sum(quark_masses()) + max(quark_masses())
    critical = 2/pi-target**2/(18*sigma)
    assert 0 < critical < 2/pi and y_lower(.3) > target > y_lower(.4)
    assert y_upper > y_lower(0) > target and recoil > target
    # Tension needed by the *massless* independent arms to fit the recoil mass.
    free = prior.arm.dirac()
    ratio = (target/free["CM_subtracted_MeV"])**2
    assert ratio < .26
    return dict(M_N_input_MeV=target, arm_E_lower_MeV=sqrt(floor)*UNIT,
                arm_energies_MeV=scan, arm_recoil_lower_MeV=recoil,
                arm_tension_ratio_to_fit=ratio, schur_constant=schur,
                Y_lower_MeV=y_lower(0), Y_upper_MeV=y_upper,
                Y_with_attraction_03_lower_MeV=y_lower(.3),
                Y_with_attraction_04_lower_MeV=y_lower(.4),
                Y_pair_strength_to_evade_bound=critical)


def check():
    data, (bare, relaxed), mp = prior.cpu()
    from response import check as gpu_check
    data["gpu"] = gpu_check(bare, relaxed, mp, data["rotors"]["P298"]["lb"]["plus"]["I1_MeV_inv"])
    result = finite_current(13., 24000)
    coarse = finite_current(10., 12000)
    for key in ("delta_np_MeV", "gV", "gA_over_gV", "EM_MeV"):
        assert abs(result[key]-coarse[key]) < 1e-7
    data["finite_current"] = result
    data["mass_bounds"] = mass_bounds()
    data["weak_inputs_finite"] = dict(data["weak_inputs"], core=dict(
        delta_np_MeV=result["delta_np_MeV"], gA=result["gA_over_gV"],
        m_e_MeV=data["weak_inputs"]["core"]["m_e_MeV"]))
    from determinant import regulated
    old.K4, old.G_W = prior.HADRONS["P298"]
    data["determinant"] = regulated(relaxed, mp)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE/"results.json")
    result = check()
    parser.parse_args().out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print("[PASS] P304 finite Ward test, mass exclusions and regulated determinant")
