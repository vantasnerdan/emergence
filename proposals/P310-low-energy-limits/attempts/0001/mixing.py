"""Delta F = 2 amplitudes from tree-level neutral scalar exchange, with the limits of P310-PREREG.md."""
from rebuild import *            # first: pins BLAS to one thread before numpy loads
import numpy as np
from scipy.integrate import solve_ivp

HBAR = 6.582119569e-25           # GeV s
SYS = {"K": (2, 1, 0), "Bd": (2, 2, 0), "Bs": (2, 2, 1), "D": (1, 1, 0)}   # sector, (qbar', q) row and column: sbar d, bbar d, bbar s, cbar u

# ---------------------------------------------------------------- running
MB, MT, MZ = 4.18, 163., 91.1876
def beta(nf): return 11-2*nf/3, 102-38*nf/3
def alphas_table():
    def rhs(nf):
        b0, b1 = beta(nf)
        return lambda t, y: [-2*y[0]**2/(4*np.pi)*(b0+b1*y[0]/(4*np.pi))]
    o = dict(rtol=1e-11, atol=1e-14, dense_output=True)
    lo5 = solve_ivp(rhs(5), [np.log(MZ), np.log(MB)], [.1180], **o)
    lo4 = solve_ivp(rhs(4), [np.log(MB), np.log(1.2)], [lo5.y[0, -1]], **o)
    hi5 = solve_ivp(rhs(5), [np.log(MZ), np.log(MT)], [.1180], **o)
    hi6 = solve_ivp(rhs(6), [np.log(MT), np.log(1e12)], [hi5.y[0, -1]], **o)
    def f(mu):
        t = np.log(mu)
        s = hi6 if mu >= MT else hi5 if mu >= MZ else lo5 if mu >= MB else lo4
        return float(s.sol(t)[0])
    return f
als = alphas_table()
def segments(hi, lo):
    cuts = [c for c in (MT, MB) if lo < c < hi]
    pts = [hi]+cuts+[lo]
    for u, d in zip(pts[:-1], pts[1:]):
        mid = np.sqrt(u*d)
        yield als(u)/als(d), 6 if mid > MT else 5 if mid > MB else 4
def mrun(hi, lo):                 # m(hi)/m(lo), two-loop
    out = 1.
    for eta, nf in segments(hi, lo):
        pass
    pts = [hi]+[c for c in (MT, MB) if lo < c < hi]+[lo]
    for u, d in zip(pts[:-1], pts[1:]):
        nf = 6 if np.sqrt(u*d) > MT else 5 if np.sqrt(u*d) > MB else 4
        b0, b1 = beta(nf); g0, g1 = 8., 4*(101/3-10*nf/9)*1.  # gamma_m = g0 a + g1 a^2 with a = als/4pi, dm/dlnmu = -m gamma
        c = lambda al: al**(g0/(2*b0))*(1+(g1/(2*b0)-b1*g0/(2*b0**2))*al/(4*np.pi))
        out *= c(als(u))/c(als(d))
    return out
def expm_power(g, x):             # x^(g) for a 2x2 matrix
    w, S = np.linalg.eig(g); return (S*x**w)@np.linalg.inv(S)
# LR in basis (Q1LR = VLxVR, Q2LR = Q4); Q5 = -Q1LR/2. SLL in chiral basis (Q1 = Q2susy, Q2 = sigma x sigma); Q3susy = -Q1/2 + Q2s/8.
GLR = np.array([[2., 12.], [0., -16.]]); GSLL = np.array([[-10., 1/6], [-40., 34/3]])
def evolve(hi, lo):
    """Map (C2, C3) and (C4, C5) of the SUSY basis from hi to lo at leading log."""
    LR, SL = np.eye(2), np.eye(2)
    for eta, nf in segments(hi, lo):
        b0 = beta(nf)[0]
        LR = expm_power(GLR.T/(2*b0), eta)@LR
        SL = expm_power(GSLL.T/(2*b0), eta)@SL
    toLR = np.array([[0., -.5], [1., 0.]])            # (C1LR, C2LR) from (C4, C5)
    toSL = np.array([[1., -.5], [0., 1/8]])           # (C1, C2) from (C2, C3)
    return np.linalg.inv(toSL)@SL@toSL, np.linalg.inv(toLR)@LR@toLR

# ---------------------------------------------------------------- hadronic inputs
def hadronic(k="central"):
    ms3, md3 = .09346*mrun(3., 2.), .00470*mrun(3., 2.)
    BK = {"central": (.488, .757, .903, .691), "2+1+1": (.46, .79, .78, .49)}[k]
    errK = {"central": (.015, .027, .014, .014), "2+1+1": (.032, .06, .045, .042)}[k]
    chi = (.497611**2*.1557/(ms3+md3))**2
    Ni = np.array([-5/3, 1/3, 2, 2/3])/4
    out = {"K": dict(M=.497611, mu=3., Q=chi*Ni*np.array(BK),
                     rel=np.array(errK)/np.array(BK)+2*(.58+.05)/98.16+2*.3/155.7)}
    for q, M, fB, dfB, row, err in [("Bd", 5.27972, .1900, .0013, (-2.06, .400, 3.82, 2.015), (.11, .030, .18, .092)),
                               ("Bs", 5.36693, .2303, .0013, (-2.18, .436, 3.65, 1.945), (.10, .029, .15, .076))]:
        out[q] = dict(M=M, mu=4.162, Q=np.array(row)*(fB*M)**2/4, rel=np.array(err)/abs(np.array(row))+2*dfB/fB)
    out["D"] = dict(M=1.86484, mu=3., Q=np.array([-.1442, .0452, .2745, .1035]),
                    rel=np.array([.0066/.1442, .0030/.0452, .0129/.2745, .0071/.1035])+.02)
    return out
HAD = hadronic()

# ---------------------------------------------------------------- matching
def goldstone_free_inverse(G, n):
    t = V**2
    return np.linalg.inv(G+t*np.outer(n, n))-np.outer(n, n)/t

def couplings(f, s):
    r, i, j = SYS[s]
    return f.N[r][:, i, j], f.N[r][:, j, i].conj()

def matching_direct(f, s, H=None, G=None, n=None):
    """Method B: no eigenvectors. Coefficients (C2, C2~, C4) at a common scale."""
    H, G, n = (f.H if H is None else H), (f.G if G is None else G), (f.n if n is None else n)
    av, bv = couplings(f, s)
    use = np.where(abs(f.Y[SYS[s][0]]).max(axis=(1, 2)) > 0)[0]
    Hi, Gi = np.linalg.inv(H), goldstone_free_inverse(G, n)
    d, p = (Hi-Gi)[np.ix_(use, use)], (Hi+Gi)[np.ix_(use, use)]
    av, bv = av[use], bv[use]
    return np.array([-.5*bv@d@bv, -.5*av@d@av, -av@p@bv]), np.array(
        [abs(bv)@abs(Hi[np.ix_(use, use)])@abs(bv), abs(av)@abs(Hi[np.ix_(use, use)])@abs(av), abs(av)@abs(p)@abs(bv)])

def states(f):
    """Physical states: masses, couplings to each quark bilinear, CP label. Goldstone dropped by overlap with the VEV."""
    me, We = spectrum(f.H); mo, Wo = spectrum(f.G+V**2*np.outer(f.n, f.n))
    g = np.argmax(abs(f.n@Wo))
    assert abs(abs(f.n@Wo[:, g])-1) < 1e-10
    return me, We, np.delete(mo, g), np.delete(Wo, g, axis=1), Wo[:, g]

def matching_states(f, s, st=None):
    """Method A: explicit sum. Returns per-state (C2, C2~, C4) with masses."""
    me, We, mo, Wo, _ = states(f) if st is None else st
    av, bv = couplings(f, s)
    ae, be, ao, bo = av@We, bv@We, av@Wo, bv@Wo
    even = np.stack([-.5*be**2, -.5*ae**2, -ae*be])/me**2
    odd = np.stack([+.5*bo**2, +.5*ao**2, -ao*bo])/mo**2
    return np.r_[me, mo], np.hstack([even, odd])

def m12(f, s, sel=None, st=None, had=None, run=True):
    """<Mbar... (qbar' q)^2 amplitude>/2M in GeV. This is M21 = M12* in the convention M12 = <P|H|Pbar>/2M. Also the running-only spread."""
    had = (had or HAD)[s]
    m, c = matching_states(f, s, st)
    tot = 0j; parts = np.zeros(2, complex)
    for k in range(len(m)):
        if sel is not None and not sel(m[k]): continue
        SL, LR = evolve(m[k], had["mu"]) if run else (np.eye(2), np.eye(2))
        sll = (c[0, k]+c[1, k])*(SL[:, 0]@had["Q"][:2]); slr = c[2, k]*(LR[:, 0]@had["Q"][2:])
        parts += [sll, slr]
    return np.conj(parts.sum())/(2*had["M"]), np.conj(parts)/(2*had["M"])

# ---------------------------------------------------------------- limits
DMK, PHIE, EPS_SM = 3.484e-15, np.deg2rad(43.52), 1.993e-3
TAUD = 410.3e-15/HBAR
SMB = {"Bd": .5227e12*HBAR/2, "Bs": 17.744e12*HBAR/2}
CB = {"Bd": ((.84, 1.10), (-6., 2.3)), "Bs": ((.87, 1.08), (-.19, 1.46))}
def observables(f, amp=None, **kw):
    """Limits on M12. amp(system) replaces neutral-scalar exchange by another amplitude."""
    out = {}; get = amp or (lambda s: m12(f, s, **kw)[0]); M = get("K")
    unit = lambda z: z/abs(z)
    c = f.ckm
    M = M*unit(c[0, 0]*c[0, 1].conj())**2          # rephasing invariant; factor 1 in the PDG convention
    out["epsK_any_phase"] = dict(ratio=np.sin(PHIE)*abs(M)/DMK/(.14*EPS_SM), ratio_upper_side=np.sin(PHIE)*abs(M)/DMK/(.23*EPS_SM))
    out["dmK"] = dict(value=2*abs(M.real), limit=DMK, ratio=2*abs(M.real)/DMK)
    e = np.sin(PHIE)*M.imag/DMK
    out["epsK"] = dict(value=e, limit=[-.14*EPS_SM, .23*EPS_SM], ratio=e/(.23*EPS_SM) if e > 0 else -e/(.14*EPS_SM))
    for s, q in (("Bd", 0), ("Bs", 1)):
        M = get(s)
        lam = f.ckm[2, 2]*f.ckm[2, q].conj()     # M12 = <P|H|Pbar> carries (V_tb V_tq^*)^2
        sm = SMB[s]*(lam/abs(lam))**2
        h = M/sm; D = 1+h; C, phi = abs(D), np.rad2deg(np.angle(D)/2)
        (cl, ch), (pl, ph) = CB[s]
        r = max((C-1)/(ch-1) if C > 1 else (1-C)/(1-cl), phi/ph if phi > 0 else phi/pl)
        out[s] = dict(h_re=h.real, h_im=h.imag, h_abs=abs(h), C=C, phi_deg=phi, ratio=r, ratio_h25=abs(h)/.25)
    M = get("D")
    Mi = M*unit(c[1, 1]*c[0, 1].conj())**2
    out["D_size"] = dict(value=2*abs(M)*TAUD, limit=4.90e-3, ratio=2*abs(M)*TAUD/4.90e-3)
    lim = 4.90e-3*np.sin(np.deg2rad(1.48))
    out["D_CP"] = dict(value=2*abs(M.imag)*TAUD, limit=lim, ratio=2*abs(M.imag)*TAUD/lim, invariant_ratio=2*abs(Mi.imag)*TAUD/lim)
    out["D_CP_any_phase"] = dict(ratio=2*abs(M)*TAUD/lim)
    return out
