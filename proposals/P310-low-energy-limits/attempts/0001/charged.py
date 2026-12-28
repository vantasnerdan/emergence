"""Charged-scalar effects of P305: loop functions, observables and limits of P310-PREREG-2.md."""
from mixing import *             # first: pins BLAS to one thread before numpy loads
import mpmath as mp
from scipy.integrate import quad
from scipy.special import spence

GF, MW, MTMT, MTPOLE = 1.1663788e-5, 80.3692, 162.7, 172.6
Li2 = lambda z: spence(1-z)
mt = lambda mu: MTMT*mrun(mu, MTMT) if mu > MTMT else MTMT/mrun(MTMT, mu)

# ------------------------------------------------ couplings
def charged_states(f):
    """Physical charged states (P305: Hessian G). zeta_f^i for f = u, d, l; light and heavy."""
    me, We, mo, Wo, _ = states(f)
    ix = f.model.lll[0]
    Yl = np.zeros((len(f.n), 3, 3)); Yl[ix] = f.model.Y[0]*f.g[0]/np.sqrt(2)
    Ml = np.einsum("k,kij->ij", f.vevs, Yl); u, s, wh = np.linalg.svd(Ml)
    Nl = np.einsum("ia,kij,jb->kab", u[:, ::-1], Yl, wh.T[:, ::-1]); ml = s[::-1]
    mat = {"u": (f.N[1], f.m[1]), "d": (f.N[2], f.m[2]), "l": (Nl, ml)}
    out = dict(M=mo, Me=me, ml=ml)
    for key, (N, m) in mat.items():
        for W, tag in ((Wo, ""), (We, "_even")):
            c = np.einsum("ki,kab->iab", W, N); D = np.sqrt(np.outer(m, m))
            out[key+tag] = np.real(np.einsum("iaa->ia", c)/m*V)              # diagonal zeta per flavour
            out["off_"+key+tag] = np.abs(c/D*V*(1-np.eye(3))).max(axis=(1, 2))
    out["kV_even"] = f.n@We
    # charged current couplings straight from the doublets: ubar_L (U_L^dag Y_d U_R^d) d_R phi+, ubar_R (U_R^u^dag Y_u^dag D_L) d_L phi+
    lo = np.where(mo < LIGHT)[0]; assert len(lo) == 3
    dR = np.einsum("ia,kij,jb->kab", f.L[1].conj(), f.Y[2], f.Rr[2]); uR = np.einsum("ja,kij,ib->kab", f.Rr[1].conj(), f.Y[1].conj(), f.L[2])
    err = 0.
    for i in lo:
        A = np.einsum("k,kab->ab", Wo[:, i], dR); B = np.einsum("k,kab->ab", Wo[:, i], uR)
        err = max(err, np.max(abs(A-out["d"][i, 2]*f.ckm*f.m[2]/V)/(f.m[2]/V)), np.max(abs(B-out["u"][i, 2]*f.m[1][:, None]*f.ckm/V)/(f.m[1][:, None]/V)))
    out["charged_current_error"] = float(err)
    return out

# ------------------------------------------------ b -> s gamma
F71 = lambda x: x*(7-5*x-8*x*x)/(24*(x-1)**3)+x*x*(3*x-2)/(4*(x-1)**4)*np.log(x)
F81 = lambda x: x*(2+5*x-x*x)/(8*(x-1)**3)-3*x*x/(4*(x-1)**4)*np.log(x)
F72 = lambda y: y*(3-5*y)/(12*(y-1)**2)+y*(3*y-2)/(6*(y-1)**3)*np.log(y)
F82 = lambda y: y*(3-y)/(4*(y-1)**2)-y/(2*(y-1)**3)*np.log(y)
def H_lo(uu, ud, y): return uu/3*F71(y)-ud*F72(y), uu/3*F81(y)-ud*F82(y)
def H_nlo_parts(uu, ud, y):
    L, P, z = np.log(y), Li2(1-1/y), y-1
    G7 = ud*4/3*y*(4*(-3+7*y-2*y**2)/(3*z**3)*P+(8-14*y-3*y**2)/(3*z**4)*L**2+2*(-3-y+12*y**2-2*y**3)/(3*z**4)*L+(7-13*y+2*y**2)/z**3) \
        + uu*2/9*y*(y*(18-37*y+8*y**2)/z**4*P+y*(-14+23*y+3*y**2)/z**5*L**2+(-50+251*y-174*y**2-192*y**3+21*y**4)/(9*z**5)*L+(797-5436*y+7569*y**2-1202*y**3)/(108*z**4))
    D7 = ud*2/9*y*((21-47*y+8*y**2)/z**3+2*(-8+14*y+3*y**2)/z**4*L)+uu*2/9*y*((-31-18*y+135*y**2-14*y**3)/(6*z**4)+y*(14-23*y-3*y**2)/z**5*L)
    G8 = ud*1/3*y*((-36+25*y-17*y**2)/(2*z**3)*P+(19+17*y)/z**4*L**2+(-3-187*y+12*y**2-14*y**3)/(4*z**4)*L+3*(143-44*y+29*y**2)/(8*z**3)) \
        + uu*1/6*y*(y*(30-17*y+13*y**2)/z**4*P-y*(31+17*y)/z**5*L**2+(-226+817*y+1353*y**2+318*y**3+42*y**4)/(36*z**5)*L+(1130-18153*y+7650*y**2-4451*y**3)/(216*z**4))
    D8 = ud*1/3*y*((81-16*y+7*y**2)/(2*z**3)-(19+17*y)/z**4*L)+uu*1/6*y*((-38-261*y+18*y**2-7*y**3)/(6*z**4)+y*(31+17*y)/z**5*L)
    E = uu*y*((16-29*y+7*y**2)/(36*z**3)+(3*y-2)/(6*z**4)*L)
    return G7, D7, G8, D8, E
def dC(M, uu, ud, mu0=160., mtop=None, nlo=True):
    """uu = zeta_u^2 and ud = zeta_u zeta_d for each state."""
    m = mt(mu0) if mtop is None else mtop
    c7 = c8 = 0.
    for Mi, a2, ad in zip(np.atleast_1d(M), np.atleast_1d(uu), np.atleast_1d(ud)):
        y = (m/Mi)**2; a, b = H_lo(a2, ad, y)
        if nlo:
            G7, D7, G8, D8, E = H_nlo_parts(a2, ad, y); L = np.log(mu0**2/Mi**2); k = als(mu0)/(4*np.pi)
            a += k*(G7+D7*L-4/9*E); b += k*(G8+D8*L-E/6)
        c7 += a; c8 += b
    return c7, c8
def bsg(M, uu, ud, sm=3.40, k7=8.25, k8=2.10, **kw):
    """Rate: (linear form, completed square)."""
    a, b = dC(M, uu, ud, **kw); x = -(k7*a+k8*b)/sm
    return sm*(1+x), sm*(1+x/2)**2
AI = np.array([14/23, 16/23, 6/23, -12/23, .4086, -.4230, -.8994, .1456]); HI = np.array([2.2996, -1.0880, -3/7, -1/14, -.6494, -.0380, -.0185, -.0057])
def bsg_lo_ratio(M, uu, ud, mub, mu0=160.):
    e = als(mu0)/als(mub); x = (mt(mu0)/MW)**2
    low = lambda c7, c8: e**(16/23)*c7+8/3*(e**(14/23)-e**(16/23))*c8
    sm = low(F71(x), F81(x))+np.sum(HI*e**AI); a, b = dC(M, uu, ud, mu0=mu0, nlo=False)
    return (sm+low(a, b))**2/sm**2, sm, low(a, b)

# ------------------------------------------------ boxes
mp.mp.dps = 60
def Dn(n, *m):
    """D0 (n=0) and D2 (n=2) of 1006.0470 eqs. A.1-A.5; degenerate masses split by 1e-12 at 60 digits."""
    s = [mp.mpf(x)**2 for x in m]
    s = [max(x, mp.mpf(10)**-24) for x in s]
    scale = max(s); s = [x*(1+mp.mpf(10)**-12*(i+1)*(i+2)) for i, x in enumerate(s)]
    out = mp.mpf(0)
    for i, a in enumerate(s):
        p = mp.mpf(1)
        for j, b in enumerate(s):
            if j != i: p *= a-b
        out += a**(1 if n == 0 else 2)*mp.log(a/scale)/p
    return float(out)
def box_W(m1, m2):
    """4 S0(x1, x2): W box with GIM (Feynman gauge) + WG + GG."""
    x1, x2 = (m1/MW)**2, (m2/MW)**2
    ww = 4*MW**2*(Dn(2, m1, m2, MW, MW)-Dn(2, m1, 0, MW, MW)-Dn(2, 0, m2, MW, MW)+Dn(2, 0, 0, MW, MW))
    return ww, -8*x1*x2*MW**4*Dn(0, m1, m2, MW, MW), x1*x2*MW**2*Dn(2, m1, m2, MW, MW)
def box_H(m1, m2, M, zu):
    """zeta^2: W-scalar plus Goldstone-scalar boxes; zeta^4: scalar-scalar."""
    x1, x2 = (m1/MW)**2, (m2/MW)**2
    wh = sum(2*z*z*x1*x2*(MW**2*Dn(2, m1, m2, MW, Mi)-4*MW**4*Dn(0, m1, m2, MW, Mi)) for z, Mi in zip(zu, M))
    hh = sum((zi*zj)**2*x1*x2*MW**2*Dn(2, m1, m2, Mi, Mj) for zi, Mi in zip(zu, M) for zj, Mj in zip(zu, M))
    return wh, hh
def S0(x): return (4*x-11*x*x+x**3)/(4*(1-x)**2)-3*x**3*np.log(x)/(2*(1-x)**3)
def srr(m, M, zu, zd, mb):
    x = (m/MW)**2
    return 4*mb**2/MW**2*x*x*(sum(2*a*b*MW**4*Dn(0, m, m, MW, Mi) for a, b, Mi in zip(zu, zd, M))
                          + sum(a*b*c*d*MW**4*Dn(0, m, m, Mi, Mj) for a, b, Mi in zip(zu, zd, M) for c, d, Mj in zip(zu, zd, M)))
BRATIO = {"Bd": -2.06/2.15, "Bs": -2.18/2.168}
def bmix(M, zu, zd, mtop=None):
    m = MTMT if mtop is None else mtop
    sm = sum(box_W(m, m)); wh, hh = box_H(m, m, M, zu); mb = 4.18*mrun(m, 4.18)
    e = als(m)/als(4.18); out = {}
    for q in ("Bd", "Bs"):
        s = srr(m, M, zu, zd, mb)*evolve(m, 4.162)[0][0, 0].real/e**(6/23)*BRATIO[q]
        out[q] = dict(C=1+(wh+hh+s)/sm, wh=wh/sm, hh=hh/sm, srr=s/sm, phi_deg=0.)
    return out
ETA = dict(tt=.5765, ct=.496, cc=1.87); BK, FK, MK = .7627, .1557, .497611
def kaon(M, zu, ckm, mtop=None, bsm=True):
    """M12 = <K0|H|K0bar> in GeV from the boxes; short distance."""
    m = MTMT if mtop is None else mtop; mc = 1.273
    lt, lc = ckm[2, 1]*ckm[2, 0].conj(), ckm[1, 1]*ckm[1, 0].conj()         # M12 carries (V_ts V_td*)^2
    def s(a, b): return (sum(box_H(a, b, M, zu)) if bsm else sum(box_W(a, b)))/4
    amp = ETA["tt"]*lt**2*s(m, m)+2*ETA["ct"]*lc*lt*s(m, mc)+ETA["cc"]*lc**2*s(mc, mc)
    return GF**2*MW**2/(12*np.pi**2)*FK**2*MK*BK*amp

# ------------------------------------------------ R_b
f1 = lambda t: (t*t-t-t*np.log(t))/(1-t)**2
def rb(M, zu, zd, gL=-.42112, gR=.07744, Sb=1.3214, CQ=1.0086, mtop=None, scale=1., rsm=.21587):
    m = mt(91.19) if mtop is None else mtop; mb = 2.85
    k = np.sqrt(2)*GF*MW**2/(16*np.pi**2)*scale
    dL = k*sum((m/MW)**2*z*z*f1((m/Mi)**2) for z, Mi in zip(zu, M)); dR = -k*sum((mb/MW)**2*z*z*f1((m/Mi)**2) for z, Mi in zip(zd, M))
    def R(l, r):
        s = ((l-r)**2+(l+r)**2)*(1+3/(4*np.pi*128.9)/9); return 1/(1+Sb/s/CQ)
    return R(gL+dL, gR+dR)/R(gL, gR)*rsm, dL, dR
