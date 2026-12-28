"""Fixed-background protection and a dynamical test on the same portal."""
import argparse
import json
from math import exp, fsum, isclose, log, pi, sqrt
import os
from pathlib import Path
import sys

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import mpmath as mp
import numpy as np
from scipy.integrate import quad
from scipy.linalg import eigh

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"0001"))
import verify_p303 as g
from frontier_inputs import V_EW, M_CHI_GEV, B_CHI, baseline

# Use only the parent model's mediator scale and mixing ratio. The
# freeze-in calibration of either portal does not enter this prediction.
ORIGINAL = baseline("P306", "0001")
R = ORIGINAL["relic"]["portal"]["r"]
MS = sqrt((ORIGINAL["relic"]["portal"]["heavy_pole_GeV"]**2-M_CHI_GEV**2)/(1+R*R))
assert R == 1 and isclose(MS, 2e4)


def matched_spectrum(report):
    """Count the old ground levels and diagonalize the full portal, at 110 digits."""
    # columns count a0 and C_R. A Majorana contributes half a Dirac.
    X, Y, F, spectator = np.array([[1,0], [1,-1], [-2,1], [1,1]])
    old = 3*X + 2*F
    active = 3*(X+Y+F)
    residue = spectator + F
    assert old.tolist() == [-1, 2] and np.array_equal(old, residue)
    assert active.tolist() == [0, 0] and (2*X+F).tolist() == [0, 1]
    m = mp.mpf(M_CHI_GEV)
    b = mp.mpf(B_CHI)
    L = mp.mpf(report["transfer"]["L_chi"])
    V = mp.mpf(report["transfer"]["V_swap_GeV4"])
    v = mp.mpf(V_EW)
    gap2 = mp.mpf(MS)**2

    def matrix(z, u, c):
        a = gap2+m*m
        return mp.matrix([[a, -gap2], [-gap2, a+c*mp.exp(-b*z/2)*u*u]])

    def positive_root(A):
        # Cayley-Hamilton form, independent of the spectral routine.
        d = mp.sqrt(mp.det(A))
        return (A + d*mp.eye(2))/mp.sqrt(A[0,0]+A[1,1]+2*d)

    def trace(A, mu2, index):
        # Standard MS-bar flat-space determinant per real degree of freedom.
        w, _ = mp.eigsy(A)
        t = w[index]
        return t**2*(mp.log(t/mu2)-mp.mpf("1.5"))/(64*mp.pi**2)

    def delta(z, u, c, mu2, index, fermion=False):
        A, A0 = matrix(z,u,c), matrix(z,u,0)
        if fermion:
            A, A0 = positive_root(A)**2, positive_root(A0)**2
        return 3*(trace(A,mu2,index)-trace(A0,mu2,index))

    def diff(z, u, c, mu2):
        return mp.fsum(2*(delta(z,u,c,mu2,i) - delta(z,u,c,mu2,i,True)) for i in (0,1))

    # Test both small and large changes in the background.
    errors = []
    for z,u,c in [(L,v,1), (L,v/2,mp.mpf("0.1")), (L,v*2,2), (L+mp.mpf(".2"),v,1)]:
        A = matrix(z,u,c)
        W = positive_root(A)
        assert mp.norm(W**2-A) < mp.mpf("1e-95") and min(mp.eigsy(W, eigvals_only=True)) > 0
        for mu2 in (m*m, gap2):
            f = lambda a,r: diff(a,r,c,mu2)
            for order in ((0,0),(1,0),(0,1),(2,0),(1,1),(0,2)):
                errors.append(abs(mp.diff(f,(z,u),order)*v**order[1]/V))
    assert max(errors) < mp.mpf("1e-36")
    # Isolated-pole matching at the vacuum sets the value correctly but
    # freezing the fermion mass there loses the derivative.
    light, heavy = [delta(L,v,1,m*m,i) for i in (0,1)]
    slope = mp.diff(lambda l: 2*mp.fsum(delta(l,v,1,m*m,i) for i in (0,1)),L)
    full = light+heavy
    mismatch = mp.diff(lambda c: 2*mp.fsum(delta(L,v,c,m*m,i,True) for i in (0,1)),1)
    rg = mp.diff(lambda l: mp.fsum(delta(L,v,1,m*m*mp.exp(2*l),i) for i in (0,1)),0)
    A, A0 = matrix(L,v,1), matrix(L,v,0)
    seq = A**2-A0**2
    assert mp.almosteq(rg, -3*(seq[0,0]+seq[1,1])/(32*mp.pi**2), rel_eps=mp.mpf("1e-75"))
    assert full > abs(light)*10**7 and abs(slope) > 10**45*V
    # Independent check against the previously unmatched triplet with
    # actual c of 0001 (not a parameter choice for the new family).
    prior = delta(L,v,ORIGINAL["relic"]["c_matched"],m*m,0)
    assert isclose(float(prior), ORIGINAL["feedback"]["triplet_loop"]["delta_V_GeV4"],
                   rel_tol=1e-12)
    # Couplings follow from derivative of the matrix square root at c=0.
    state = mp.matrix([1,1])/mp.sqrt(2)
    slope_w = mp.diff(lambda c: (state.T*positive_root(matrix(L,v,c))*state)[0],0)
    assert mp.almosteq(slope_w, v**2*mp.exp(-b*L/2)/(4*m), rel_eps=mp.mpf("1e-70"))
    return {"old_RR_weights": old.tolist(), "spectator_weights": residue.tolist(),
            "active_weights_per_level": active.tolist(), "protected_derivative_tests": len(errors),
            "scaled_derivative_error_below": 1e-36, "mass_slope_per_c_GeV": float(slope_w),
            "unpaired_c1": {"light_GeV4": float(light), "heavy_GeV4": float(heavy),
                            "dlog_mu_GeV4": float(rg)},
            "frozen_fermion_pressure_over_swap_c1": float(slope/V),
            "relative_coupling_tolerance_linearized": float(V/abs(mismatch))}


def angular_band(m, mh):
    """Two independent integrations in a bounded Euclidean shell."""
    def integral(f, a, b):
        return quad(f, a, b, epsabs=1e-14, epsrel=1e-10)[0]

    def contact(p, k, numeric):
        a = m*m+p*p+k*k
        d = 2*p*k
        if numeric:
            return 2/pi*integral(lambda theta: np.sin(theta)**2/(a+d*np.cos(theta)),0,pi)
        return 2/(a+sqrt((a-d)*(a+d)))

    def shell(numeric):
        def outer(k):
            inner = integral(lambda p: p**3/(p*p+m*m)*contact(p,k,numeric),0,m)
            return k**5/(k*k+mh*mh)*inner
        return integral(outer,m,2*m)/(8*pi**2)**2
    analytic = shell(False)
    assert isclose(analytic, shell(True), rel_tol=1e-10)
    # On the full Cartesian product, |p+k| <= 3m.
    floor = 15*m**4/(20*(32*pi**2)**2)*m**2/(m**2+mh**2)
    assert analytic > floor > 0
    return analytic, floor


def dynamic_cost(report, p305=None):
    if p305 is None:
        p305 = baseline("P305","0001")["transfer"]
    assert p305["v_GeV"] == V_EW
    v = p305["v_GeV"]
    proj = abs(fsum(x*r[0] for x,r in zip(p305["vevs_GeV"],p305["mixing"],strict=True)))/v
    assert .99 < proj <= 1
    mh, m = p305["masses_GeV"][0], M_CHI_GEV
    L, V = (report["transfer"][k] for k in ("L_chi","V_swap_GeV4"))
    h = exp(-B_CHI*L/2)
    band, floor = angular_band(m,mh)
    factor = 1.5*(v*proj*h/(2*m))**2
    energy = factor*band
    assert energy > factor*floor > 1e18*V
    # UV-finite subtracted scalar bubble at Euclidean k²=m².
    sub = quad(lambda x: np.log1p(x*(1-x)),0,1)[0]/(16*pi**2)
    assert isclose(sub,(sqrt(5)*log((sqrt(5)+1)/(sqrt(5)-1))-2)/(16*pi**2))
    # Put the isolated O(c²) term through the same endpoint system.
    locks = report["endpoints"]
    C = np.array(locks["C_over_Lambda4"])*locks["Lambda_GeV"]**4
    gradient = -2*np.array(report["geometry"]["dlnD"])
    gradient[3] -= B_CHI
    dx = -np.linalg.solve(C,energy*gradient)
    assert np.linalg.norm(C@dx/energy + gradient)<1e-12
    assert np.max(abs(dx)) < 1e-40
    bound = sqrt(V/(factor*floor))
    return {"higgs_mass_GeV": mh, "radial_overlap": proj, "h_b": h,
            "band_per_c2_GeV4": energy, "band_floor_per_c2_GeV4": factor*floor,
            "band_per_c2_over_swap": energy/V,
            "dL_band_per_c2_GeV4": -B_CHI*energy, "band_dx_per_c2": dx.tolist(),
            "subtracted_bubble_drop_at_m2": sub, "c_ceiling_if_band_alone_below_swap": bound,
            "paired_over_one_real_decay_at_mh": mh**2/(2*m*m)}


def endpoints(report):
    z = report["geometry"]
    D = report["transfer"]["D_GeV2"]
    s, y, d = z["S"], z["Y"], z["d"]
    length = report["transfer"]["L_chi"]
    # In proper coordinates T a^2/U^2 is the induced kinetic coefficient.
    # In optical coordinates the induced coefficient is T a^4/U^2.
    shadow_s = g.brentq(lambda t: g.ir.conformal_length(t)-length, 0, s)
    warp = np.array([g.ir.warp(t) for t in (s,s,y,y+d,shadow_s,shadow_s)])
    P = np.array([[1,0,0,0],[-1,0,0,0],[0,1,0,0],[0,1,1,0],
                  [0,0,0,.5],[0,0,0,-.5]])
    G = np.array([1,1,1,1,warp[4]**2,warp[5]**2])
    tension = D*g.U**2/(G*warp**2)
    energy = tension*warp**4
    stiffness = energy*G/(g.U*warp)**2
    k = P.T @ np.diag(stiffness/D) @ P
    expected = report["endpoints"]
    assert np.max(abs(k-expected["K_over_D"])) < 1e-14
    Z = k+1.5*np.outer(z["dlnD"],z["dlnD"])
    C = np.asarray(expected["C_over_Lambda4"])*expected["Lambda_GeV"]**4
    eigs = eigh(C,D*Z,eigvals_only=True)
    assert np.allclose(np.sqrt(eigs),expected["masses_GeV"],rtol=1e-11,atol=0)
    # Mutation: detune the Y+d charge by 1% and compare to local lock
    # curvature over one dimensionless unit. This is outside perturbation theory.
    detune = .01*energy[3]*4*np.tanh(2.5*(y+d))
    assert detune > C[2,2]*1e45
    # The absence of the static stress does not require a vanishing kinetic term.
    for t in (1e-6,1e-3,.2):
        scaled = 2*t/(1+sqrt(1-t))
        assert t < scaled < 1.1*t
    return {"tensions_GeV4": tension.tolist(), "warps": warp.tolist(),
            "K_over_D": k.tolist(), "outer_detune_force_over_Cdd": detune/C[2,2],
            "mass_ratios": (np.sqrt(eigs)/expected["masses_GeV"]).tolist()}


def check():
    report = g.check()
    assert report["transfer"] == ORIGINAL["upstream"]["P303"]
    with mp.workdps(110):
        report["static_pairing"] = matched_spectrum(report)
    report["dynamic_portal"] = dynamic_cost(report)
    report["endpoint_action"] = endpoints(report)
    report["partners"] = {"real_triplets": 2, "majorana_triplets": 1, "m_GeV": M_CHI_GEV,
                          "h_b": report["dynamic_portal"]["h_b"], "M_s_GeV": MS, "r": R}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=HERE/"results.json")
    args = parser.parse_args()
    result = check()
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("[PASS] P303", result["partners"], result["dynamic_portal"])
