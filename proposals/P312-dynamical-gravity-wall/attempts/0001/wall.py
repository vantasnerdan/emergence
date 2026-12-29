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


def radion(D, n=450, top=9.):
    """Lowest scalar level m^2/mu^2 with stiff faces, by shooting. A level at or below zero would be a tachyon."""
    u, b, t = D[:, [0]], D[:, [1]]**2, D[:, [3]]; X, Q = climb(D, slope(D)[:, None], 2*n, top, keep=True); d = top/n; W = len(D)
    R = np.sqrt((b[:, 0]*Q[..., 0]**2/2-U(X[..., 0], u[:, 0], b[:, 0]))/6)[..., None]
    def end(m2):
        F = np.ones_like(m2); G = 2*t*F
        def f(j, F, G):
            a = -R[j]; r = -4*a+Ux(X[j], u, b)/(b*Q[j]); e = np.exp(-j*d); return -G/R[j], -(-2*a*G+4*b*Q[j]**2/3*F+2*r*G+4*a*r*F-m2*e*F)/R[j]
        for i in range(n):
            j = 2*i; k1 = f(j, F, G); k2 = f(j+1, F+d/2*k1[0], G+d/2*k1[1]); k3 = f(j+1, F+d/2*k2[0], G+d/2*k2[1]); k4 = f(j+2, F+d*k3[0], G+d*k3[1])
            F, G = F+d/6*(k1[0]+2*k2[0]+2*k3[0]+k4[0]), G+d/6*(k1[1]+2*k2[1]+2*k3[1]+k4[1]); c = np.hypot(F, G); F, G = F/c, G/c
        return G-2*R[-1]*F
    tachyon = end(np.concatenate([-np.geomspace(1e3, 1e-6, 40)])[None]*np.ones((W, 1))); g = np.geomspace(1e-5, 60, 60)[None]*np.ones((W, 1))
    no_tachyon = (np.sign(tachyon) == np.sign(tachyon[:, -1:])).all(1) & (np.sign(tachyon[:, -1]) == np.sign(end(g)[:, 0]))
    for _ in range(5):
        v = np.sign(end(g)); c = v[:, 1:]*v[:, :-1] < 0; i = np.argmax(c, 1); ok = c.any(1); j = np.arange(W); lo, hi = g[j, i], g[j, i+1]; g = lo[:, None]+(hi-lo)[:, None]*np.linspace(0, 1, 16)
        if _ == 0: found = ok
    return np.where(found, (lo+hi)/2, np.nan), no_tachyon


def radion_norm(D, m2, e=1e-3):
    """d(canonical field)/d ln mu over mu. V'(ln mu) = 12 mu^4 (|A'|-t), so m^2 norm^2 = 12 d|A'|/d ln mu."""
    u, b = D[:, [0]], D[:, [1]]**2; p = slope(D)[:, None]*(1+np.array([[-e, 0, e]])); J = np.sqrt((b*p*p/2-U(1-D[:, [2]], u, b))/6); S = height(D, p, 800)
    return np.sqrt(12*(J[:, 2]-J[:, 0])/(S[:, 0]-S[:, 2])/m2)*D[:, 4]**-1.5


def hubble(D, n=400, top=5.):
    """Largest Hubble rate over mu(0) of any stationary wall with an inflating 4D section, and |A'| there."""
    u, b, t = D[:, [0]], D[:, [1]]**2, D[:, [3]]; p = slope(D)[:, None]*(1-np.r_[0, 1e-3, np.linspace(.02, 2, 79)]); h2 = np.maximum((6*t*t+U(1-D[:, [2]], u, b)-b*p*p/2)/6, 0)
    S = height(D, p, n, top, h2); H = np.sqrt(h2)*np.exp(S[:, :1]-S); i = np.nanargmax(H, 1); out = H[np.arange(len(D)), i]; inside = (i > 0) & (i < 80)
    for m in np.where((i > 1) & (i < 79))[0]:
        z = slice(i[m]-1, i[m]+2)
        if np.isfinite(H[m, z]).all(): c = np.polyfit(p[m, z]-p[m, i[m]], H[m, z]/out[m], 2); out[m] *= 1-c[1]**2/(4*c[0])
    return out, inside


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
