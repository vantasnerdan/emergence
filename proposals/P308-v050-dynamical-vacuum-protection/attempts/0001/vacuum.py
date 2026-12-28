"""Scale and mean constraints in matched Einstein units, lambda = 0."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
from math import pi
import mpmath as mp
import numpy as np
from scipy.integrate import dblquad

from frontier_inputs import baseline, B_CHI


def relative_mode():
    # Smooth Cartesian area form, integrated in polar coordinates. No
    # singular angular one-form at the tip, no boundary source at r=0.
    radius = 2.7
    area = dblquad(lambda r, angle: r/(pi*radius**2), 0, 2*pi,
                   lambda _:0., lambda _:radius)[0]
    assert abs(area-1.) < 1.e-14
    # Per unit comoving cell in t H_Lambda. A(t)=t + delta*(exp(3t)-1)/3.
    # Local H/F = exp(-3t)+delta. Tangential face pullbacks are identical.
    rows = []
    for t in (1, 4, 16, 48):
        vol = np.expm1(3*t)/3
        H = area*t
        rows.append(dict(t=t, local=np.exp(-3*t), net=H/vol,
                         cap_over_a3=t*np.exp(-3*t), detuned=(H+2*vol)/vol))
    assert rows[0]["local"] > .04 and rows[-1]["net"] < 1.e-58
    assert rows[-1]["detuned"] == 2
    # Mirror exchanges the two mixed determinants. Invert one boundary
    # projector instead and the swap log changes sign.
    rd, dr, rr, dd = 3., 4., 2., 1.
    swap = np.log(rd*dr/(rr*dd))
    assert swap == np.log(dr*rd/(rr*dd)) and swap > 0
    assert abs(np.log(rr*dd/(rd*dr))+swap) < 1.e-14
    return dict(disk_weight=area, dust=rows, even_swap_log=swap)


@mp.workdps(120)
def evaluate(warm):
    p, weak = baseline("P303"), baseline("P306")
    assert p["transfer"] == weak["upstream"]["P303"]
    ref, ends = p["transfer"], p["endpoints"]
    D, V = map(mp.mpf, [ref["D_GeV2"],ref["V_swap_GeV4"]])
    band = mp.mpf(weak["global_response"]["band_GeV4"])
    loop = mp.mpf("1e-32")
    running = mp.fsum(mp.mpf(m)**4 for m in ends["masses_GeV"])/(32*mp.pi**2)
    assert 2.96e21 < band/V < 2.98e21 and .5 < running/loop < 2
    U, Z = map(mp.matrix,[ends["columns_v"], ends["Z"]])
    C = mp.matrix(ends["C_over_Lambda4"])*mp.mpf(ends["Lambda_GeV"])**4
    assert mp.norm(U.T*Z*U-mp.eye(4))<1e-12
    def canonical(C):
        return U.T*C*U/D
    M = canonical(C)
    for j,m in enumerate(ends["masses_GeV"]):
        assert abs(M[j,j]/m**2-1)<1e-12
    # Quadratic remainder on a fixed-mean endpoint chart. The Higgs band
    # uses its exponential slope; the loop slope is an independent stress.
    e = mp.matrix([0,0,0,1])
    direction = mp.matrix([1,-2,3,-4])
    b = -B_CHI*band*e + loop*direction
    Q = mp.mpf(B_CHI)**2*band*(e*e.T)+loop*(direction*direction.T)
    # Expand around the first-order shifted P303 equilibrium. Its lock
    # gradient cancels the swap slope, up to rounding of the saved shift.
    swap_slope = V*mp.matrix(ends["pressure_over_V"])
    lock_slope = C*mp.matrix(ends["displacement_first_order"])
    pressure = swap_slope+lock_slope
    assert mp.norm(pressure)/V < 1.e-12
    H0 = mp.sqrt(V/(3*D))
    def patch(x,a,B,curvature,delta):
        # Solve the trace and stationary mean equations at x=0.
        lam = delta/4-a
        P = -pressure-B
        W = a+mp.fdot(pressure+B,x)+mp.fdot(x,curvature*x)/2
        return V+W+lam+mp.fdot(P,x), pressure+B+curvature*x+P

    zero = 0*e
    a = band+loop
    errors = []
    for t in (0,1,-1,3):
        x = mp.mpf("1e-34")*(direction*t+e*t*t)
        base, force = patch(x,0,zero,C,0)
        shifted, grad = patch(x,a,b,C,0)
        errors.extend([abs(base-shifted)/V,mp.norm(grad-force)/V])
        if t==0:
            H = mp.sqrt(shifted/(3*D))
            assert abs(H/H0-1)<1.e-13 and mp.norm(grad)/V<1.e-13
            assert abs(patch(zero,a,b,C+Q,0)[0]/V-1) < 1e-13
    # Reconstruct the canonical Hessian from independent force differences.
    def from_grad(q):
        dx = mp.mpf('1e-34')
        cols = [patch(dx*U[:,i],a,b,C+q,0)[1]/dx for i in range(4)]
        return U.T*mp.matrix([list(col) for col in cols]).T/D
    affine = from_grad(Q*0)
    errors.append(mp.norm(affine-M)/mp.norm(M))
    diff = from_grad(Q)-affine
    assert mp.norm(diff-canonical(Q))/mp.norm(diff)<1.e-13
    # Non-affine diagonalization at precision sufficient to see O(10^-44).
    def spectrum(q):
        return mp.eigsy(q,eigvals_only=True)
    m2 = spectrum(M)
    shifts = [u/v-1 for u,v in zip(spectrum(M+diff),m2)]
    assert max(shifts)>1.e-45 and min(shifts)>-1.e-105
    # Affine changes leave the whole forcing equation invariant. Propagate
    # the Hessian through the homogeneous energy readout at the same packet.
    factor = [u/v for u,v in zip(spectrum(affine),m2)]
    om = mp.fsum(mp.mpf(row["omega"])*r for row,r in zip(warm["modes"],factor,strict=True))
    c = mp.sqrt((mp.mpf(".12")-om)/warm["C1"])
    assert abs(c/warm["c"]-1)<1.e-13
    assert max(errors)<1.e-13
    # Illustrate the surviving expansion correction for a specified small
    # displacement. Compare H² rather than subtracting two rounded H values.
    x = mp.mpf("1e-34")*e
    change = patch(x,a,b,C+Q,0)[0]-patch(x,a,b,C,0)[0]
    assert abs(change/(mp.fdot(x,Q*x)/2)-1)<1.e-13
    wrong_P = -pressure-b + lock_slope
    wrong_force = mp.norm(pressure+b+wrong_P)/V
    assert wrong_force>50
    detuned = patch(zero,a,b,C,2*V)[0]/V
    assert abs(detuned-1.5)<1.e-13
    return dict(relative=relative_mode(), swap_GeV4=float(V), band_over_swap=float(band/V),
                endpoint_running_GeV4=float(running), injected_loop_GeV4=float(loop),
                loop_in_reference_over_swap=float(1+loop/V),
                pressure_defect_over_swap=float(wrong_force), detuned_density_over_swap=float(detuned),
                detuned_H_over_H0=float(mp.sqrt(detuned)), H_GeV=float(H), c=float(c),
                affine_max_defect=float(max(errors)), quadratic_dm2_fraction=list(map(float,shifts)),
                quadratic_matrix_GeV2=[[float(v) for v in row] for row in diff.tolist()],
                settled_quadratic_delta_H2_GeV2=float((patch(zero,a,b,C+Q,0)[0]-patch(zero,a,b,C,0)[0])/(3*D)),
                displaced_quadratic_delta_H2_GeV2=float(change/(3*D)))
