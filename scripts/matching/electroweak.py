"""First-order electroweak matching at fixed alpha, G_mu, M_Z. One matter profile, Higgs on the inner face, levels of W3 and B with matter
couplings f_n and Higgs couplings h_n relative to the massless mode: aff = sum f^2/m^2, afh = sum f h/m^2, ahh = sum h^2/m^2 (GeV^-2).
t = T3 - s2 Q. Flux conservation gives D_W3 = -T3 F + t Fh, D_B = -Y F - t Fh. With the photon pole removed
C_ij = 4 t t'/v^2 + g2^2[T T' aff - (T t'+t T')afh + t t' ahh] + gY^2[Y Y' aff + (Y t'+t Y')afh + t t' ahh].
Charged exchange between quarks is 4/v^2 + g2^2 X, X = aff-2afh+ahh. A lepton-vertex suppression r = 1-eps weakens both lepton vertices, so muon decay measures
A = 4 sqrt2 G_mu = r (4/v^2 + g2^2 X), r = 1-eps. Then 4/v^2 = A(1+eps) - g2^2 X, the quark charged remainder is A eps, and
ds2 = s2 c2/(c2-s2) (M_W^2 X - M_Z^2 ahh - eps)."""
import numpy as np
ALPHA, MZ, GMU = 1/127.95, 91.1876, 1.1663787e-5
S2 = float((1-np.sqrt(1-4*np.pi*ALPHA/(np.sqrt(2)*GMU*MZ**2)))/2); V0 = float((np.sqrt(2)*GMU)**-.5); G2, GY = float(np.sqrt(4*np.pi*ALPHA/S2)), float(np.sqrt(4*np.pi*ALPHA/(1-S2)))


def residual(T, Y, g2, gy, v, aff, afh, ahh, eps=0.):
    """Neutral C_ij minus the standard value with the same alpha, G_mu and M_Z, first order in 1/m^2 and eps. The charged remainder is 4 eps/v^2."""
    Q = T+Y; s2 = gy**2/(g2**2+gy**2); c2 = 1-s2; t = T-s2*Q; o = np.multiply.outer; X = aff-2*afh+ahh; mw2 = g2**2*v*v/4; mz2 = mw2/c2; A = 4/v**2
    ds = s2*c2/(c2-s2)*(mw2*X-mz2*ahh-eps); S = lambda a, b: o(a, b)+o(b, a)
    return (A*eps-g2**2*X)*o(t, t)-ds*S(Q, t)*A+g2**2*(o(T, T)*aff-S(T, t)*afh+o(t, t)*ahh)+gy**2*(o(Y, Y)*aff+S(Y, t)*afh+o(t, t)*ahh)


def brute(T,Y,g2,gy,v,f,h,m,eps=0.):
    """Same quantity from the full mass matrix of the light fields and all levels, no expansion. Units of the caller, high precision."""
    import mpmath as mp
    mp.mp.dps=50; n=len(m); f=[mp.mpf(1)]+[mp.mpf(float(q)) for q in f]; h=[mp.mpf(1)]+[mp.mpf(float(q)) for q in h]; m=[mp.mpf(0)]+[mp.mpf(float(q)) for q in m]; g2,gy,v=[mp.mpf(q) for q in(g2,gy,v)]; N=n+1
    Mc=mp.matrix(N,N); Mn=mp.matrix(2*N,2*N)
    for i in range(N):
        Mc[i,i]+=m[i]**2; Mn[i,i]+=m[i]**2; Mn[N+i,N+i]+=m[i]**2
        for j in range(N):
            q=v*v/4*h[i]*h[j]; Mc[i,j]+=g2*g2*q; Mn[i,j]+=g2*g2*q; Mn[N+i,N+j]+=gy*gy*q; Mn[i,N+j]-=g2*gy*q; Mn[N+i,j]-=g2*gy*q
    J=mp.matrix([g2*q for q in f]); CC=(J.T*mp.inverse(Mc)*J)[0]; GF4=CC*(1-mp.mpf(eps))      # quark charged exchange, and 4 sqrt2 G_mu from weakened lepton vertices
    ev=mp.eigsy(Mn,eigvals_only=True); mz2=sorted(ev)[1]; e2=g2**2*gy**2/(g2**2+gy**2)
    r=e2/GF4/mz2                              # s0 c0 = e^2/(GF4 M_Z^2), GF4 = 4/v0^2, M_Z^2 = e^2 v0^2/(4 s0 c0)
    s0=(1-mp.sqrt(1-4*r))/2; e=mp.mpf(10)**-18; out=[]
    Kinv=mp.inverse(Mn+e*mp.eye(2*N))
    src=[mp.matrix([g2*mp.mpf(float(a))*q for q in f]+[gy*mp.mpf(float(b))*q for q in f]) for a,b in zip(T,Y)]
    Q=[mp.mpf(float(a))+mp.mpf(float(b)) for a,b in zip(T,Y)]
    return np.array([[float((src[i].T*Kinv*src[j])[0]-e2*Q[i]*Q[j]/e-GF4*(mp.mpf(float(T[i]))-s0*Q[i])*(mp.mpf(float(T[j]))-s0*Q[j])) for j in range(len(T))] for i in range(len(T))]), float(CC-GF4)
T=np.array([.5,-.5,-.5,0,0,0]); Y=np.array([1/6]*3+[2/3,-1/3,-1/3])


def envelope(g2, gy, v, sff, sfh, shh):
    """Bound on |C_ij| for currents that do not share a profile: every sum over levels is replaced by the bound for its kind (matter or Higgs), without cancellation."""
    Q = T+Y; s2 = gy**2/(g2**2+gy**2); c2 = 1-s2; t = T-s2*Q; o = lambda a, b: np.multiply.outer(abs(a), abs(b)); S = lambda a, b: o(a, b)+o(b, a); X = sff+2*sfh+shh; mw2 = g2**2*v*v/4; A = 4/v**2
    return g2**2*X*o(t, t)+s2*c2/(c2-s2)*mw2*(X+shh/c2)*S(Q, t)*A+g2**2*(o(T, T)*sff+S(T, t)*sfh+o(t, t)*shh)+gy**2*(o(Y, Y)*sff+S(Y, t)*sfh+o(t, t)*shh), 2*g2**2*X


def test():
    """Formula against the full mass matrix for random level couplings and a weakened muon vertex, relative to the largest coefficient. First order means the difference falls as 1/m^2."""
    out = {}
    for big in (1e4, 1e6, 1e8):
        rng = np.random.default_rng(0); m = np.sort(rng.uniform(1, 9, 5))*np.sqrt(big); f = rng.normal(size=5)*2; h = rng.normal(size=5)*3
        a = [np.sum(p/m**2) for p in (f*f, f*h, h*h)]; eps = 3/big; A = residual(T, Y, .6517, .3574, 1., *a, eps); B, cc = brute(T, Y, .6517, .3574, 1., f, h, m, eps); out[f"{big:.0e}"] = dict(neutral=float(abs(A-B).max()/abs(B).max()), charged=float(abs(cc/(4*eps)-1)))
        sff, sfh, shh = (np.sum(abs(p)/m**2) for p in (f*f, f*h, h*h)); assert np.all(abs(residual(T, Y, .6517, .3574, 1., *a)) <= envelope(.6517, .3574, 1., sff, sfh, shh)[0]*(1+1e-12))
    for k in ("neutral", "charged"): r = [out[q][k] for q in ("1e+04", "1e+06", "1e+08")]; assert all(abs(p/q/100-1) < .03 for p, q in zip(r, r[1:])) and r[2] < 1e-6
    return out
