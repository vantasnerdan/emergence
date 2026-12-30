"""Post-selection P303 tests. Standalone, never a search input."""
import json
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

from math import exp, isclose, log, pi, sqrt

from p303 import interaction, prepare, solve, p

import numpy as np
from scipy.optimize import brentq


def reduced(eps, scale, length, ratio):
    """Separate the UV 2x2 pencil and retain the first odd winding."""
    ell = 2**.4*.9*exp(-log(10)/eps)
    m = p.U*sqrt(p.F0/(48*pi*pi))/ell
    cy, cd = 200*ratio*eps**3/99, 200/99
    b = 8*cd+29*cy/27
    lam = 2*cy*cd/(b+sqrt(b*b-4*229/27*cy*cd))
    light = (scale*p.V_EW)**2*sqrt(lam)/m
    w = 1/(2*length)
    a = p.B_CHI
    J = 8*exp(-2*a*length)*(2*a*a*w*w + 6*a*w**3 + 6*w**4)
    omega = p.U**4*J/(96*pi*pi*m*m*p.H0**2)
    return [log(m/p.U),log(light/p.U),log(p.U/light),log(omega)]


def audit():
    _,slope,visible = prepare()
    reference = p.baseline("P303")
    geometry = reference["geometry"]
    x = [geometry["epsilon"], reference["endpoints"]["Lambda_GeV"]/p.V_EW,
         reference["transfer"]["L_chi"]]
    anchor = solve(*x, visible)
    assert abs(exp(anchor[0][0])*p.U/geometry["M_red_GeV"]-1) < 1e-12
    ordered = ("Ti","Pt","Fe")
    for r in (0., 1e-8, 1e-6, 1e-4):
        base = reference["exchange"]["point_pair_by_distance_m"][str(r)]
        eta, delta = interaction(anchor,slope,ordered,r*p.U/p.HC)
        assert isclose(delta[1],base["Eotvos"],rel_tol=1e-10)
        assert isclose(eta[1],log(base["Ti_Fe"]["force"]),rel_tol=1e-11)
    # Non-random perturbations away from calibration, separate from all fitting rows.
    x = [.0503,1234.,2.13]
    checks = []
    for j,u in enumerate([.0479,918.,2.193]):
        change = x.copy()
        change[j] = u
        checks.append(change)
    errors = []
    for trial in [x,*checks]:
        for ratio in (.25,1.,4.):
            opt = solve(*trial,visible,ratio)
            errors.append(abs(np.array(opt[0])-reduced(*trial,ratio)))
    errors = np.max(errors,axis=0)
    assert max(errors) < 1e-12
    sol = solve(*x, visible)
    stiff = solve(*x,visible,4.)
    # Same inputs, no measurement of the changed shape. Any single-valued
    # prediction has error at least half the separation for one branch.
    shift = stiff[0][1]-sol[0][1]
    assert shift > .69
    matched = solve(x[0],x[1]*exp(-shift/2),x[2],visible,4.)
    assert abs(matched[0][1]-sol[0][1]) < 1e-13

    def diff_control(block):
        def eta(r):
            return interaction(block,slope,ordered,r)
        zeros = []
        for j in (0,1):
            def differential(t):
                return eta(exp(t))[1][j]
            t0 = brentq(differential,log(1e5),log(1e10),xtol=1e-14)
            assert differential(t0-1.e-6) > 0 > differential(t0+1.e-6)
            zeros.append(exp(t0))
        sample = sqrt(zeros[0]*zeros[1])
        assert eta(sample)[1][0] < 0 < eta(sample)[1][1]
        h = 1.e-5
        r = 2.e7
        log_p, log_f = eta(r)[0]
        d = (eta(r*exp(h))[0][0]-eta(r*exp(-h))[0][0])/(2*h)
        assert abs(1-d-exp(log_f-log_p)) < 1e-9
        # Robust logarithmic evaluation even when all direct weights underflow.
        far = 1.e13
        lp,lf = eta(far)[0]
        assert lf < -800 and abs(lf-lp-log(1+block[2][0]*far)) < 1e-10
        _, gradient, masses, modes = block
        charge = (np.array([slope["Fe"],0,0,0])-gradient/2)@modes
        contrast = 2*(slope["Ti"]-slope["Pt"])*modes[0]*charge
        u = masses*far
        signed_p = contrast*np.exp(-(u-u.min()))
        signed_f = signed_p*(1+u)
        assert signed_p.sum() < 0 and signed_f.sum() < 0
        # The denominator differs from unity by less than exp(-800).
        tail = [log(-z.sum())-u.min() for z in (signed_p,signed_f)]
        return dict(potential_zero=zeros[0],force_zero=zeros[1],
                    sign_test_radius=sample, signed_difference=eta(sample)[1].tolist(),
                    force_at_2e7=exp(log_f),differential_at_2e7=eta(r)[1][1],
                    far_log_potential=lp,far_log_force=lf,
                    far_log_neg_differentials=tail)

    nominal = diff_control(sol)
    alternate = diff_control(matched)
    assert abs(nominal["differential_at_2e7"]/alternate["differential_at_2e7"]-1) > .1
    return dict(max_log_error_reduced=errors.tolist(), eps_scale_length=x,
                log_mass_shift_times_four=shift, same_mass_scale=x[1]*exp(-shift/2),
                nominal=nominal, same_mass_changed_shape=alternate)


if __name__ == "__main__":
    print(json.dumps(audit(),indent=2,allow_nan=False))
