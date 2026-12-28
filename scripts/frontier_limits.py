"""Independent analytic checks on the selected P303–P306 calculations."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

import mpmath as mp
from frontier_inputs import V_EW, baseline


@mp.workdps(60)
def infinite_strip(w):
    """Boundary Green function in units of the strip length."""
    from mpmath import coth, sqrt, sinh
    x = mp.mpf(w["x"])
    y = mp.findroot(lambda r: r*coth(r)-x, x)
    light = x*x-y*y
    residue = 2*y*y/(x-light)
    assert abs(sqrt(light)*V_EW-w["m_ref_GeV"]) < 1e-13
    assert abs(residue-w["light_b2"]) < 1e-13

    def surface(t):
        r = sqrt(x*x+t)
        return 1/(r*coth(r)-x)

    def probability(scale):
        t = scale**2
        r = sqrt(x*x+t)
        total = (coth(r)-r/sinh(r)**2)*surface(t)**2/(2*r)
        assert mp.almosteq(total, -mp.diff(surface, t), rel_eps=mp.mpf("1e-50"))
        return residue/(t+light)**2/total

    p = probability(mp.mpf(1))
    loss = 1-p**4
    assert 0 < 1-p-w["per_leg_leakage"] < w["omitted_per_leg_bound"]
    assert 0 < loss-w["rate_leakage"] < 4*w["omitted_per_leg_bound"]
    assert loss < mp.mpf("0.000072") < 1-probability(mp.mpf(10))**4
    return dict(leg=float(1-p), loss=float(loss), correction=float(loss-w["rate_leakage"]),
                broad_leg=float(1-probability(mp.mpf(10))))


def coherent(w, g, thermal):
    """Thermal trace on the lightest canonical mode. q = m times proper time."""
    from math import fsum, isclose, pi, sin, sqrt
    import numpy as np
    from scipy.integrate import solve_ivp
    from scipy.interpolate import CubicSpline

    scale = g["transfer"]["D_GeV2"]
    point = g["endpoints"]
    m = point["masses_GeV"][0]
    vector = [v[0] for v in point["columns_v"]]
    assert abs(vector[0])+abs(vector[-1]) < 1.e-42
    beta = -.5*fsum(x*y for x, y in zip(g["geometry"]["dlnD"], vector, strict=True))
    assert isclose(beta, w["feedback"]["W3_composites"]["H"]["charges"][0], rel_tol=1e-13)
    paired = w["paired"]["thermal"]
    T = float(paired["TR_GeV"])
    tab = paired["eos"][str(T)]
    theta = 4*pi*pi*T**4*(tab["grho"]-tab["gs"])/30
    entropy = 2*pi*pi*T**3*tab["gs"]/45
    rho = pi*pi*T**4*tab["grho"]/30
    H = sqrt((rho + g["transfer"]["V_swap_GeV4"])/(3*scale))
    r = H/m
    shift = -beta*theta/(scale*m**2)
    energy = scale*(m*shift)**2/2
    sudden = 2.742e8*energy/entropy
    assert energy/rho < 1.e-9 and 0 < r < .001 and sudden > .12
    initial = w["upstream"]["P305"] | {"mixing": baseline("P305")["transfer"]["mixing"]}
    _, tower = thermal.weak(initial, w["upstream"]["P304"])
    plasma = thermal.Plasma(initial, tower, 1.)
    assert plasma.tc < .84*T

    def scales(t):
        p, s, d, jac, *_ = plasma.state(t, True)
        return ((d-3*p)/theta, sqrt((d+g["transfer"]["V_swap_GeV4"])/(3*scale))/m, jac, s/entropy)
    assert abs(scales(T)[0]-1) < 1e-11
    grid = np.linspace(.85*T, T, 121)
    history = CubicSpline(grid, [scales(t) for t in grid], extrapolate=False)
    for t in grid[1::17] - .025:
        assert max(abs(history(t)-scales(t))) < 1e-8

    def prepare(duration, start, drag):
        # Trace changes linearly from start*theta to theta. Begin at its old minimum.
        if duration == 0:
            return start, 0.
        def rhs(q, y):
            return y[1], start+(1-start)*q/duration-y[0]-3*drag*y[1]
        run = solve_ivp(rhs, (0., duration), (start, 0.), method="DOP853", rtol=1e-11, atol=1e-13)
        assert run.success
        return run.y[:, -1]

    def redshift(x0, velocity):
        # Evolve beyond 30 oscillations in the adiabatically cooling restored phase.
        def rhs(q, u):
            x, speed, t = u
            force, h, jac, _ = history(t)
            return speed, force-x-3*h*speed, -t*h/jac
        run = solve_ivp(rhs, (0., 240.), (x0, velocity, T), method="DOP853",
                        t_eval=[180., 210., 240.], rtol=1e-10, atol=1e-13)
        assert run.success
        estimates = []
        for x, speed, t in run.y.T:
            assert .85*T < t < T
            force, h, jac, s = history(t)
            slope = -t*h/jac*history(t, 1)[0]
            estimates.append(sudden*((x-force)**2+(speed-slope)**2)/s)
        assert np.ptp(estimates) < .003*max(estimates)
        return float(np.mean(estimates))

    def budget(omega, other=0.):
        return sqrt((.12-omega-other)/paired["Omega_h2_c1"]) if omega+other <= .12 else None

    results = {}
    for duration, start in [(0., 0.), (12., 0.), (40., 0.), (0., 1.), (0., rho/theta)]:
        cold, speed = prepare(duration, start, 0.)
        f = sin(duration/2)/(duration/2) if duration else 1.
        assert isclose((cold-1)**2+speed**2, ((1-start)*f)**2, abs_tol=1e-11)
        omega = redshift(*prepare(duration, start, r))
        results[f"{duration:g}:{start:g}"] = dict(omega=omega, c=budget(omega))
    assert results["0:0"]["c"] is None and results["0:1"]["omega"] < 1e-4
    assert isclose(results["0:0"]["omega"], sudden, rel_tol=.003)
    assert 0 < results["40:0"]["c"] < w["paired"]["c_matched"]
    assert budget(results["40:0"]["omega"], other=.12) is None
    return dict(theta=theta, H_over_m=r, shift=shift, energy=energy, sudden=sudden, runs=results)


def check_limits():
    import sys
    from pathlib import Path
    path, = Path(__file__).resolve().parents[1].glob("proposals/P306-*/attempts/0002")
    sys.path.insert(0, str(path))
    import verify_p306_v2 as thermal
    w = baseline("P306")
    return dict(strip=infinite_strip(w["W3"]), coherent=coherent(w, baseline("P303"), thermal))


if __name__ == "__main__":
    import json
    print(json.dumps(check_limits(), indent=2, allow_nan=False))
