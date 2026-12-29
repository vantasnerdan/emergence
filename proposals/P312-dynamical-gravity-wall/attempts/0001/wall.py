"""Backreacted 5D wall, vectorised over walls. Units k=1, S = -A counts e-folds up from the inner face, b = v^2/M5^3.
A'^2 = (b x'^2/2 - U)/6 + h^2 e^{-2S},  x'' + 4A'x' = U_x/b,  inner junction |A'| = t, both field values fixed."""
import numpy as np
from scipy.linalg import solveh_banded
MRED = 2.435e18


def w(x, u, b): return 1+(u*b/6)*(x-x**3/3+2/3)
def U(x, u, b): return u*u*b*(1-x*x)**2/8-6*w(x, u, b)**2
def Ux(x, u, b): return -u*u*b*x*(1-x*x)/2-12*w(x, u, b)*(u*b/6)*(1-x*x)
def flow(x, u, b): return -(2/u)*np.arctanh(x)-(b/3)*(x*x/6-(2/3)*np.log(1-x))
def slope(D): u, v, dL, t = D[:, :4].T; b = v*v; return np.sqrt((6*t*t+U(1-dL, u, b))*2/b)


def climb(D, p, n, top, h2=0., keep=False):
    """RK4 over `top` e-folds from the inner face for an array p of face slopes, shape (walls, m)."""
    u, v, dL, t = [D[:, [j]] for j in range(4)]; b = v*v; x = (1-dL)*np.ones_like(p); q = p.copy(); d = top/n; X, Q = [x], [q]
    def f(x, q, s): r = np.sqrt(np.maximum((b*q*q/2-U(x, u, b))/6+h2*np.exp(-2*s), 1e-300)); return -q/r, -(4*r*q+Ux(x, u, b)/b)/r
    with np.errstate(all="ignore"):
        for i in range(n):
            s = i*d; k1 = f(x, q, s); k2 = f(x+d/2*k1[0], q+d/2*k1[1], s+d/2); k3 = f(x+d/2*k2[0], q+d/2*k2[1], s+d/2); k4 = f(x+d*k3[0], q+d*k3[1], s+d)
            x, q = [z+d/6*(a+2*e+2*c+g) for z, a, e, c, g in zip((x, q), k1, k2, k3, k4)]
            if keep: X.append(x); Q.append(q)
    return (np.array(X), np.array(Q)) if keep else (x, q)


def height(D, p, n=400, top=5., h2=0.):
    """e-folds between the faces; the kink's first-order flow is used above `top`."""
    u, b, x0 = D[:, [0]], D[:, [1]]**2, D[:, [5]]-1; x, _ = climb(D, p, n, top, h2)
    with np.errstate(all="ignore"): return np.where((x > x0) & (x < .999), top+flow(x0, u, b)-flow(np.clip(x, -.999999, .9989), u, b), np.nan)


def profile(D, n=400, top=5., m=1500):
    """S, x, |A'| on one grid per wall, from the inner to the outer face. Both parts have even step counts."""
    u, b, x0 = D[:, 0], D[:, 1]**2, D[:, 5]-1; X, Q = climb(D, slope(D)[:, None], n, top, keep=True); X, Q = X[..., 0], Q[..., 0]
    R = np.sqrt((b*Q*Q/2-U(X, u, b))/6); tot = top+flow(x0, u, b)-flow(X[-1], u, b); d = (tot-top)/m; f = lambda x: -u*(1-x*x)/(2*w(x, u, b)); x = X[-1]; Y = []
    for _ in range(m): k1 = f(x); k2 = f(x+d/2*k1); k3 = f(x+d/2*k2); x = x+d/6*(k1+2*k2+2*k3+f(x+d*k3)); Y.append(x)
    Y = np.array(Y); S = np.r_[np.linspace(0, top, n+1)[:, None]*np.ones(len(D)), top+np.arange(1, m+1)[:, None]*d]
    return S, np.r_[X, Y], np.r_[R, w(Y, u, b)]


def simpson(f, S):
    h = S[2::2]-S[:-2:2]; return np.sum(h/6*(f[:-2:2]+4*f[1::2]+f[2::2]), axis=0)


def scales(D, S, R):
    """k and the warped scale mu in GeV. The Planck mass is the norm of the massless graviton."""
    I = simpson(np.exp(2*(S-S[-1]))/R, S); k = MRED*D[:, 4]**1.5/np.sqrt(I); return k, k*np.exp(-S[-1])


def curvature(D, S, x, R):
    """Largest sectional curvatures anywhere on the wall, square roots in units of M5: |A'| and |A''+A'^2|^(1/2)."""
    u, b, t = D[:, 0], D[:, 1]**2, D[:, 3]; bp2 = 2*(6*R*R+U(x, u, b)); return D[:, 4]*R.max(0), D[:, 4]*np.sqrt(np.abs(R*R-bp2/3)).max(0)


def lowest(D, p, h2=0., n=500, top=12.):
    """Lowest scalar level with stiff faces, lam = m^2+4h^2 in inner k units, and the mode on the grid (S, Y, P Y').
    -(P Y')' + (2/3) Y/a^2 = lam P Y/a^2, P = 1/(a^2 b x'^2), Y'=0 at the faces, a = e^S, F = Y/a^2. Every coefficient is positive
    where x' does not vanish, so lam > 0. The outer slope P Y' falls from a positive value and first crosses zero at the lowest lam."""
    u, b = D[:, 0], D[:, 1]**2; X, Q = climb(D, p[:, None], 2*n, top, h2, True); X, Q = X[..., 0], Q[..., 0]; h2 = np.broadcast_to(np.asarray(h2, float).reshape(-1), p.shape); S = np.linspace(0, top, 2*n+1)[:, None]
    R = np.sqrt((b*Q*Q/2-U(X, u, b))/6+h2*np.exp(-2*S)); e = np.exp(-2*S); one = Q.min(0) > 0; c1 = b*Q*Q/(e*R); c2 = 2*e/(3*R); c3 = e*e/(b*Q*Q*R); d = top/n      # Y_S = c1 Z, Z_S = (c2 - lam c3) Y
    hi = simpson(c2, S)/simpson(c3, S); lo = np.zeros_like(hi)
    def shoot(lam, keep=False):
        Y, Z, out = np.ones_like(lam), np.zeros_like(lam), []; low = np.ones(len(lam), bool)
        for i in range(0, 2*n, 2):
            if keep: out.append((Y, Z))
            g = [c2[j]-lam*c3[j] for j in (i, i+1, i+2)]; k1 = c1[i]*Z, g[0]*Y; k2 = c1[i+1]*(Z+d/2*k1[1]), g[1]*(Y+d/2*k1[0]); k3 = c1[i+1]*(Z+d/2*k2[1]), g[1]*(Y+d/2*k2[0]); k4 = c1[i+2]*(Z+d*k3[1]), g[2]*(Y+d*k3[0])
            Y, Z = Y+d/6*(k1[0]+2*k2[0]+2*k3[0]+k4[0]), Z+d/6*(k1[1]+2*k2[1]+2*k3[1]+k4[1]); low &= Y > 0
        if keep: return np.array([o[0] for o in out]+[Y]), np.array([o[1] for o in out]+[Z])
        return low & (Z > 0), Z
    hi = hi*(1+1e-9); shoot0 = zl = shoot(lo)[1]; zh = shoot(hi)[1]
    for i in range(40):                                              # bisection, then regula falsi with halving (Illinois)
        m = (lo+hi)/2 if i < 8 else np.where(zh < 0, hi-zh*(hi-lo)/(zh-zl), (lo+hi)/2); g, z = shoot(m); last = np.zeros_like(lo, int) if i <= 8 else last
        zl, zh, lo, hi = np.where(g, z, np.where(last < 0, zl/2, zl)), np.where(g, np.where(last > 0, zh/2, zh), z), np.where(g, m, lo), np.where(g, hi, m); last = np.where(g, 1, -1)
        if i > 8 and np.all((hi-lo < 1e-11*hi) | (np.abs(z) < 1e-12*np.abs(shoot0))): lo = np.where(np.abs(z) < 1e-12*np.abs(shoot0), m, lo); break
    Y, Z = shoot(lo, True); S, e, R, c1 = S[::2], e[::2], R[::2], c1[::2]
    norm2 = np.sum((lambda f: (f[1:]+f[:-1])/2*np.diff(S, axis=0))(6*e*Y*Y/R+9*Z*Z*c1), axis=0); return lo, one, np.sqrt(norm2)*D[:, 4]**-1.5, (S, Y)


def rates(D, z, n=500, top=8.):
    """Hubble rate at the outer face over mu(0), for inner slopes z times the flat one, z in [-1, 1], shape (walls, m)."""
    u, b, t = D[:, [0]], D[:, [1]]**2, D[:, [3]]; p0 = slope(D)[:, None]; h2 = b*p0*p0*(1-z*z)/12
    return np.sqrt(h2)*np.exp(height(D, p0, n, top)-height(D, p0*z, n, top, h2)), h2


def hubble(D, n=500, top=8.):
    """Largest Hubble rate of any stationary wall. Both signs of the inner slope are searched, and the maximum is itself a solution."""
    g = np.r_[0, np.geomspace(1e-6, 2, 140)]; z = 1-g[None]*np.ones((len(D), 1)); H, _ = rates(D, z, n, top); j = np.arange(len(D)); i = np.nanargmax(H, 1); lo, hi = z[j, np.minimum(i+1, 140)], z[j, np.maximum(i-1, 0)]; edge = (i == 0) | (i == 140)
    for _ in range(6): q = lo[:, None]+(hi-lo)[:, None]*np.linspace(0, 1, 9); H, h2 = rates(D, q, n, top); i = np.nanargmax(H, 1); lo, hi = q[j, np.maximum(i-1, 0)], q[j, np.minimum(i+1, 8)]
    return H[j, i], ~edge, q[j, i], h2[j, i]


def gluon(D, S, x, R):
    """First gluon level over mu and the smallest level allowed by W, Y (CMS) and S, T, one wall at a time."""
    out = []
    for j in range(len(D)):
        s, X, r = S[::-1, j], x[::-1, j], R[::-1, j]; y = np.r_[0, np.cumsum(-np.diff(s)*(1/r[1:]+1/r[:-1])/2)]; Z = (1-X*X)**2; cum = lambda f: np.r_[0, np.cumsum((f[1:]+f[:-1])/2*np.diff(y))]
        cz = cum(Z); im = cum(D[j, 0]*X); q = np.exp(-s-2*(im-im[-1])); q /= q.max(); cq = cum(q); F = cz/cz[-1]-cq/cq[-1]; G = cz/cz[-1]; e = np.exp(-2*s)/Z; I = lambda f: cum(f*e)[-1]*cz[-1]
        k = 2/(Z[1:]+Z[:-1])/np.diff(y); W = np.r_[0, np.diff(y)/2]+np.r_[np.diff(y)/2, 0]; W = (W*e)[1:-1]; ab = np.array([np.r_[0, -k[1:-1]], k[1:]+k[:-1]]); z = np.ones(len(W)); l = 0
        for _ in range(60):
            z /= np.sqrt(np.sum(W*z*z)); a = solveh_banded(ab, W*z); old, l = l, 1/np.sum(W*z*a); z = a
            if abs(old/l-1) < 1e-10: break
        aff, afh, ahh = l*I(F*F), l*I(F*G), l*I(G*G); mw, sw, al = 80.37, .23122, 1/127.95; c = np.linalg.inv([[.08**2, .92*.0056], [.92*.0056, .07**2]])
        s1, t1 = 8*mw**2*sw*(aff-afh)/al, mw**2*sw/(1-sw)*(aff-2*afh+ahh)/al; m = np.geomspace(1e3, 1e6, 4000); d = np.array([s1/m**2-.05, t1/m**2-.09]); bad = np.einsum("in,ij,jn->n", d, c, d) > 5.99
        out.append([np.sqrt(l), max(mw*np.sqrt(aff/7.8e-5), m[bad][-1] if bad.any() else 0)])
    return np.array(out).T
