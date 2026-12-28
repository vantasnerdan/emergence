"""P305/0002. Coupled flavor matching, CP transfer and finite UV test."""
import argparse
import json
import math
import os
from pathlib import Path
import sys

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/"0001"
sys.path.insert(0, str(PARENT))

import numpy as np
from scipy.integrate import quad
import verify_p305 as a
from frontier_inputs import MESON_INPUT, DELTA_M_MEV, V_EW

PRIOR = json.loads((PARENT/"results.json").read_text())
MC = 1.2730  # GeV MSbar at m_c. PDG 2025 charm listing.
SINES = [.22501, .04183, .003732]  # PDG 2025 CKM review (12.28).
MAGS = np.array([[.97435, .22501, .003732], [.22487, .97349, .04183],
                 [.00858, .04111, .999118]])
ERR_HI = np.array([[.00016,.00068,.000090],[.00068,.00016,.00079],[.00019,.00077,.000029]])
ERR_LO = np.array([[.00016,.00068,.000085],[.00068,.00016,.00069],[.00017,.00068,.000034]])


def orient(C):
    """Lift sign degeneracies of the 0001 link by boundary transport."""
    k = a.clock(3)[::-1]
    J = np.sqrt(3/8)*np.array([[0.,1.,0.],[1.,0.,1.],[0.,1.,0.]])
    vals, U = np.linalg.eigh(J)
    U *= np.sign(U[0, :])
    assert np.max(abs(k-vals)) < 1e-12
    source = np.sqrt(.5-k**2/3)
    energies = []
    for flags in range(8):
        signs = np.array([1-2*((flags >> i)&1) for i in range(3)])
        X = signs[:, None]*(C@U.T)
        energies.append(float(.5*np.sum((X[:,0]-source)**2)))
    assert energies[0] < 1e-24 and min(energies[1:]) > .49
    return energies


def phasor(C, R, axes):
    # Ordered, oriented neutral clock directions are columns of axes.
    B = axes.T @ C.conj() @ R @ C.conj().T @ axes
    z = B[0,1]*B[0,2].conjugate()
    return z/abs(z)


def ckm(z):
    s, t, u = SINES
    c, d, e = np.sqrt(1-np.square(SINES))
    R12 = np.array([[c,s,0.],[-s,c,0.],[0.,0.,1.]])
    R23 = np.array([[1.,0.,0.],[0.,d,t],[0.,-t,d]])
    R13 = np.array([[e,0.,u*z.conjugate()],[0.,1.,0.],[-u*z,0.,e]])
    return R23@R13@R12


def axes(M):
    L = np.linalg.svd(M)[0][:,::-1]
    return L*np.sign(L[np.argmax(abs(L),axis=0),np.arange(3)])


def jcp(V):
    return float((V[0,1]*V[1,2]*V[0,2].conj()*V[1,1].conj()).imag)


def ck_observables(V):
    assert np.max(abs(V@V.conj().T-np.eye(3))) < 1e-12
    x = abs(V)
    s13 = x[0,2]
    c13 = np.sqrt(1-s13**2)
    s12, s23 = x[0,1]/c13, x[1,2]/c13
    c12, c23 = x[0,0]/c13, x[2,2]/c13
    sin_delta = jcp(V)/(s12*c12*s23*c23*s13*c13**2)
    cos_delta = (x[1,0]**2-(s12*c23)**2-(c12*s23*s13)**2)/(2*s12*c12*s23*c23*s13)
    assert abs(sin_delta**2+cos_delta**2-1) < 1e-10
    delta = math.atan2(sin_delta, cos_delta)
    gamma = np.angle(-V[0,0]*V[0,2].conj()/(V[1,0]*V[1,2].conj()), deg=True)
    residual = x-MAGS
    pulls = residual/np.where(residual>0,ERR_HI,ERR_LO)
    # Separate inputs summarized before imposing three-generation unitarity.
    local = np.array([[.97367,.22431,.00382],[.221,.975,.0411],[.0086,.0415,1.010]])
    err = np.array([[.00032,.00085,.00020],[.004,.006,.0012],[.0002,.0009,.027]])
    raw = (x-local)/err
    assert raw[0,0] > 2
    return dict(J=jcp(V), gamma_deg=float(gamma), delta_rad=delta,
                individual_pulls=raw.tolist(),semileptonic_K_pull=(x[0,1]-.2233)/.0005,
                delta_pull=(delta-1.147)/.026, gamma_direct_pull=(gamma-70.)/4,
                J_pull=(jcp(V)-3.12e-5)/(1.3e-6 if jcp(V)>3.12e-5 else 1.2e-6),
                magnitude_pulls=pulls.tolist(), sines=[float(s12),float(s23),float(s13)])


class Coupled(a.Scalar):
    """Only the inter-sector quartic changes under the common down link."""
    def __init__(self, levels, grid, tensors, R, link):
        super().__init__(levels, grid, tensors, R)
        self.link = link
        # Quark D carries the left matrix pair i,j. Restore d with L D L†.
        N = len(self.I)
        q = self.D[9:].reshape(3,3,N,N).astype(complex)
        ix = self.lll[2]
        key = (slice(None),slice(None),ix[:,None],ix)
        q[key] = np.einsum("ik,klab,jl->ijab",link,q[key],link.conj(),optimize=True)
        assert np.max(abs(q-q.swapaxes(0,1).conj())) < 1.e-12
        self.D = np.concatenate([self.D[:9],q.real.reshape(9,N,N),q.imag.reshape(9,N,N)])
        y = self.Y[2]
        Y = np.einsum("ij,kjl->kil",link,y)
        assert np.max(abs(np.einsum("aij,bij->ab", Y.conj(),Y)
                          -np.einsum("aij,bij->ab", y,y))) < 1e-12

    def physical_mass(self, r, vevs, g):
        matrix = np.einsum("k,kij->ij", vevs[self.lll[r]], self.Y[r])*g[r]/np.sqrt(2)
        return self.link@matrix if r == 2 else matrix


def match(tensors,R,link):
    d = DELTA_M_MEV/(1-MESON_INPUT["r_ud"])
    u = d*MESON_INPUT["r_ud"]
    target = np.array([u,d,(u+d)*MESON_INPUT["ms_over_mhat"]/2,1e3*MC])
    ru, rd = [np.linalg.svd(tensors[r][a.AXES[r]])[2] for r in (1,2)]
    scales = np.r_[PRIOR["right_normalizations_uds"],MC/PRIOR["flavor"]["charged_u_d_GeV"][1][1]]
    for _ in range(7):
        Y = list(tensors)
        Y[1] = Y[1]@(ru.T@np.diag([1.,scales[3],scales[0]])@ru)
        Y[2] = Y[2]@(rd.T@np.diag([1.,scales[2],scales[1]])@rd)
        model = Coupled(2,36,Y,R,link)
        g, solution = a.fitted_solution(model)
        vevs = V_EW*model.rot@solution[0]
        up, down = [np.linalg.svd(model.physical_mass(r,vevs,g),compute_uv=False)[::-1]
                    for r in (1,2)]
        masses = 1e3*np.array([up[0],down[0],down[1],up[1]])
        if max(abs(masses/target-1)) < 1e-10:
            return model,g,solution,scales,masses
        scales *= target/masses
    raise AssertionError("quark link iteration failed")


def cp_checks(C,R,link,model,vevs,g):
    up, down = [model.physical_mass(r,vevs,g) for r in (1,2)]
    V = axes(up).conj().T@axes(down)
    check = ck_observables(V)
    assert np.max(abs(np.array(check["sines"])-SINES)) < 1e-5
    assert abs(check["J_pull"]) < 2 and np.max(np.abs(check["magnitude_pulls"])) < 2
    assert 1 < abs(check["delta_pull"]) < 2
    assert abs(jcp(V.conj())+check["J"]) < 1e-15
    z = phasor(C,R,np.eye(3))
    assert abs(phasor(C,R.conj(),np.eye(3))-z.conjugate()) < 1e-14
    assert abs(z-np.exp(2j*a.data["fit_inputs"]["phi_rad"])) < 1e-12
    wave = model.rot.T@vevs/V_EW
    direct = [np.einsum("k,kij->ij",vevs[model.lll[r]]/V_EW,model.Y[r])
              for r in (1,2)]
    U,D = direct[0],link@direct[1]
    left = U@U.T+D@D.conj().T
    q = np.einsum("a,kab,b->k",wave,model.D[9:],wave)
    assert np.linalg.norm(left-(q[:9]+1j*q[9:]).reshape(3,3)) < 1e-12
    # Independent unitary changes of sterile and active frame.
    S = np.fft.fft(np.eye(3),norm="ortho")
    A = np.diag(np.exp(1j*np.array([1.,2.,-1.])))@S
    Rp = S.T@R@S
    assert abs(phasor(A@C@S,Rp,A)-z) < 1e-12
    bare = Rp[0,1]*Rp[0,2].conjugate()
    assert abs(bare/abs(bare)-z) > .1
    unlinked = axes(up).T@axes(link.conj().T@down)
    assert abs(jcp(unlinked)) < 1e-12
    turns = {str(n): jcp(ckm(np.exp(1j*n*a.data["fit_inputs"]["phi_rad"])))
             for n in range(-4,5)}
    # Unitarity alone allows a reversed or vanishing complex invariant.
    assert turns["0"] == 0 and turns["-2"] < 0 < turns["2"]
    check.update(scan_J=turns, unlinked_abs=abs(unlinked).tolist(), conjugate_J=jcp(V.conj()))
    return V,check


def charged_threshold(model,g):
    """Test one directional zero-momentum operator, holding the Yukawas fixed."""
    cutoff = a.B*V_EW**2
    w = np.array([1.,-4.,4.,-1.])
    masses2 = a.MR**2*np.array([0.,1.,2.,4.])

    def cutoff_ratio(x):
        # Remove the common quadratic term before forming the differences.
        return math.fsum(t*b*(cutoff/(cutoff+b)-2*math.log1p(cutoff/b))
                         for t,b in zip(w[1:],x[1:],strict=True))/V_EW**2

    def tail(u):
        return -math.fsum(t*b*b*(3+2*b*u/cutoff)/(1+b*u/cutoff)**2
                          for t,b in zip(w,masses2,strict=True))/(cutoff*V_EW**2)

    finite = cutoff_ratio(masses2)
    residue = quad(tail,0,1)[0]
    assert abs(finite-residue) < 1e-8
    shifted = cutoff_ratio(masses2*np.array([1.,1.,1.,1.00005]))
    correction = np.zeros_like(model.I)
    c = []
    for r,nc in enumerate((1,3,3)):
        Y = model.Y[r]
        G = np.einsum("aij,bij->ab",Y,Y)
        c.append(float(np.linalg.eigvalsh(G)[-1]))
        ev,U = np.linalg.eigh(c[-1]*np.eye(len(G))-G)
        assert min(ev) > -1e-12
        # A matrix of heavy Yukawa components with the complementary Gram.
        F = U*np.sqrt(ev.clip(min=0))
        blocks = [G,4*(F@F.T),4*G,F@F.T]
        diag = np.eye(len(G))
        for moments in (np.ones(4),[0,1,2,4],[0,0,2,8]):
            total = np.einsum("k,kij->ij",moments,blocks)
            assert np.linalg.norm(total-diag*total.trace()/len(G)) < 1e-10
        ix = model.lll[r]
        correction[np.ix_(ix,ix)] = -2*a.LOOP*nc*g[r]**2*G
    ix = model.lll[0]
    _,U = np.linalg.eigh(np.diag(2*(a.clock(0)-a.RATIO/4)**2)+correction[np.ix_(ix,ix)])
    bare = float(np.linalg.norm(np.delete(U[:,0],1))/abs(U[1,0]))
    base = model.quadratic(1,g)
    eps,detuned = [shape(model,model.solve(base+ratio*correction)[0])
                   for ratio in (finite,shifted)]
    assert max(eps) < 3e-7 < min(bare,max(detuned))
    return dict(gram_max=c,cutoff_difference_over_v2=finite,tail_over_v2=residue,
                bare_electron_shape=bare,shape_norms=eps,detuned_over_v2=shifted,
                detuned_shape_norms=detuned)


def mass_checks(flavor):
    e,up,down = 1e3*np.array(flavor["charged_u_d_GeV"])
    measured = np.array([.51099895000,105.6583755,1776.93])
    pulls = (e-measured)/[1.5e-10,.0000023,.09]
    assert pulls[1] < -6e4 and pulls[2] > 18
    q = np.r_[up,down]
    deviations = (q-[2.16,1273.,172560.,4.70,93.5,4183.])/[.07,4.6,310.,.07,.8,7.]
    assert deviations[4] < -2
    # NuFIT 6.0 table 1, normal ordering. Use full intervals for the
    # non-Gaussian phase and octant structure, not extrapolated sigmas.
    intervals = {
        "IC19": ([.275,.430,.02023,96.,6.92,2.463],[.345,.596,.02376,422.,8.05,2.606]),
        "IC24": ([.275,.435,.02030,124.,6.92,2.451],[.345,.585,.02388,364.,8.05,2.578])}
    within = {}
    for branch,p in flavor["pmns"].items():
        vals = np.array([p["sin2_theta12"],p["sin2_theta23"],p["sin2_theta13"],
                         p["delta_CP_deg"],p["dm21_sq"]*1e5,p["dm31_sq"]*1e3])
        within[branch] = {key: ((low <= vals)&(vals <= high)).tolist()
                          for key,(low,high) in intervals.items()}
    assert all(within["R"]["IC24"]) and all(within["conjugate_R"]["IC19"])
    assert not within["conjugate_R"]["IC24"][3]
    return dict(lepton_pole_pulls=pulls.tolist(),pole_over_tree=(measured/e).tolist(),
                uctdsb_in_quoted_halfwidths=deviations.tolist(),NuFIT6_3sigma=within)


def evaluate():
    C,R,O,sterile = a.sterile()
    sterile["orientation_energies"] = orient(C)
    tensors,traces = a.yukawas(C,O)
    z = phasor(C,R,np.eye(3))
    link = axes(tensors[1][4])@ckm(z)@axes(tensors[2][4]).T
    model,g,solution,scales,light = match(tensors,R,link)
    x,mu,lam,H,G,E = solution
    other = model.solve(model.quadratic(-1,g),(mu,lam))
    assert E < other[-1] == 0
    vevs = V_EW*model.rot@x
    assert abs(math.fsum(vevs**2)-V_EW**2) < 1.e-9
    transfer,flavor = a.particles(model,x,g,R)
    V,cp = cp_checks(C,R,link,model,vevs,g)
    assert abs(flavor["ckm_J"]) < 1e-14 and flavor["pmns"]["R"]["J_CP"] < 0 < jcp(V)
    for key in (1,2):
        vals = np.linalg.svd(model.physical_mass(key,vevs,g),compute_uv=False)[::-1]
        assert np.max(abs(vals/flavor["charged_u_d_GeV"][key]-1)) < 1e-10
    flavor.update(ckm_J=jcp(V),ckm_abs=abs(V).tolist(),ckm_re=V.real.tolist(),ckm_im=V.imag.tolist())
    transfer.update(ud_MSbar_2GeV_MeV=light[:2].tolist(),s_MSbar_2GeV_MeV=float(light[2]))
    masses,W = a.spectrum(H)
    odd,_ = a.spectrum(G+np.outer(x,x))
    assert abs(masses[0]-125.25) < 1e-7 and abs(odd[3]-V_EW) < 1e-7
    transfer.update(v_GeV=V_EW,vevs_GeV=vevs.tolist(),mixing=(model.rot@W).tolist(),
                    masses_GeV=masses.tolist(),non_doublet_alignment_GeV=a.MR,
                    odd_charged_masses_GeV=np.delete(odd,3).tolist())
    B = a.B
    active = [ix[k] for ix,k in zip(model.lll,(*a.AXES,0),strict=True)]
    transverse = np.delete(np.arange(len(x)), active)
    x0 = x.copy()
    x0[transverse] = 0
    M,L = model.quartic(x0)
    base = model.quadratic(1,g)+M+(mu+lam*(x0@x0))*model.I
    K = base+L+2*lam*np.outer(x0,x0)
    predicted = -np.linalg.solve(K[np.ix_(transverse,transverse)], (base@x0)[transverse])
    assert np.linalg.norm(predicted-x[transverse]) < 1e-13
    norms = shape(model,x)
    gap = np.sort(2*(a.clock(0)-a.RATIO/4)**2)
    margin = gap[1]-gap[0]
    conditional = 1/(B*margin-1)
    assert max(norms) < conditional < 1.93e-7 < 3e-7
    convergence = {}
    for n,grid in ((0,36),(2,48),(4,36)):
        alt = Coupled(n,grid,model.Y,R,link)
        w = alt.solve(alt.quadratic(1,g),(mu,lam))[0]
        err = max(abs((alt.rot@w)[:21]-vevs[:21]/V_EW))
        assert err < 1e-8
        convergence[f"n{n}_grid{grid}_LLL_max_shift_over_v"] = float(err)
    control = a.evaluate()
    prior = control["flavor"]
    for branch,receipt in [(prior,PRIOR["flavor"]),
                           (control["unmatched_quarks"]["flavor"],PRIOR["unmatched_quarks"]["flavor"])]:
        for field in ("charged_u_d_GeV","ckm_abs","ckm_J"):
            assert np.allclose(branch[field],receipt[field],rtol=1e-8,atol=1e-13)
    assert prior["charged_u_d_GeV"][1][1] > 8*MC and prior["ckm_J"] == 0
    return dict(transfer=transfer,flavor=flavor,link=sterile,clocks=a.windows(),
                unmatched_quarks=control["unmatched_quarks"],
                previous_quarks={k:prior[k] for k in ("charged_u_d_GeV","ckm_abs","ckm_J")},
                right_normalizations_uds=scales[:3].tolist(),right_charm=float(scales[3]),
                cp_link=cp,Yukawa_traces=traces,normalizations=g.tolist(),
                radiative=charged_threshold(model,g),comparators=mass_checks(flavor),
                scalar=dict(mass_offset_over_v2=float(mu),quartic=float(lam),total_fields=len(x),
                    LLL_and_higher_dimensions=[sum(len(ix) for ix in model.idx[i:i+4])
                                               for i in range(0,len(model.idx),4)],
                    phases_energy_over_v4=[float(E),float(other[-1])],
                    other_phase_vev_norm_GeV=float(V_EW*np.linalg.norm(other[0])),
                    gap_over_B=float(margin),shape_norms=norms,epsilon_5=float(vevs[5]/vevs[1]),
                    HLL_norm=float(np.linalg.norm(x[21:])),norm_bound_unit_source=float(conditional),
                    convergence=convergence,local_clock_HLL_mix=model.h1_mixing,
                    hop_error=float(model.hop_error),gram_error=float(model.orth),
                    goldstone_residual=float(np.linalg.norm(G@x)),light_radial_overlap=float(abs(x@W[:,0]))))


def shape(model,x):
    eps = []
    for r in range(4):
        ix = np.concatenate(model.idx[r::4])
        i = (*a.AXES,0)[r]
        eps.append(float(np.linalg.norm(np.delete(x[ix],i))/abs(x[ix[i]])))
    return eps


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=HERE/"results.json")
    parser.parse_args().out.write_text(json.dumps(evaluate(),indent=2,allow_nan=False)+"\n")
    print("[PASS] P305 matched quark link and scalar spectrum")
