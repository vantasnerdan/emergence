"""Exchange of the gauge levels at zero momentum. S = -1/(4 g5^2) int Z [F_mn^2 + 2 a^2 F_m5^2], metric a^2 eta + dy^2, currents with densities rho, int rho = 1.
C_ij = sum g_ni g_nj/m_n^2 = g4^2 N int (G_i - Gz)(G_j - Gz)/(Z a^2) dy,  G' = rho, Gz' = Z/N, N = int Z.  L_eff = -(1/2) sum C_ij J_i J_j."""
import mpmath as mp
import numpy as np
import sympy as sp


def symbolic():
    """Field equation, and the flat interval against its level sum, for sources on the same and on opposite faces."""
    y, L, q = sp.symbols("y L q", positive=True); n = sp.symbols("n", positive=True, integer=True); N = sp.symbols("N", positive=True)
    a, Z, D, r = (sp.Function(s)(y) for s in ("a", "Z", "D", "r"))
    assert sp.simplify((-sp.diff(Z*a**2*(-D/(Z*a**2)), y)-(r-Z/N)).subs(sp.diff(D, y), r-Z/N)) == 0
    assert sp.simplify(sp.series(sp.cosh(q*L)/sp.sinh(q*L)/q-1/(L*q**2), q, 0, 1).removeO()-sp.integrate((y/L)**2, (y, 0, L))) == 0
    same = sp.summation(2/(n*sp.pi/L)**2, (n, 1, sp.oo)); far = sp.summation(2*(-1)**n/(n*sp.pi/L)**2, (n, 1, sp.oo))
    assert sp.simplify(same-L*sp.integrate((y/L)**2, (y, 0, L))) == 0 and sp.simplify(far-L*sp.integrate((y/L)*(y/L-1), (y, 0, L))) == 0
    # color: T^a_ij T^a_kl = (d_il d_kj - d_ij d_kl/3)/2, so an octet LR pair with P310's conjugated right-handed overlaps is a scalar pair
    lam = [sp.zeros(3) for _ in range(8)]
    for a_, (i, j) in zip((0, 3, 5), ((0, 1), (0, 2), (1, 2))): lam[a_][i, j] = lam[a_][j, i] = 1; lam[a_+1][i, j] = -sp.I; lam[a_+1][j, i] = sp.I
    lam[2], lam[7] = sp.diag(1, -1, 0), sp.diag(1, 1, -2)/sp.sqrt(3); d = sp.KroneckerDelta
    assert all(sp.simplify(sum(l[i, j]*l[k, m] for l in lam)/4-(d(i, m)*d(k, j)-sp.Rational(1, 3)*d(i, j)*d(k, m))/2) == 0 for i in range(3) for j in range(3) for k in range(3) for m in range(3))
    # massive spin 2 at zero momentum: sum over polarizations contracted with two conserved sources gives T.T - T^2/3
    t = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"t{min(i, j)}{max(i, j)}")); P = lambda i, j, k, l: (d(i, k)*d(j, l)+d(i, l)*d(j, k))/2-d(i, j)*d(k, l)/sp.Integer(3); R3 = range(3)
    assert sp.expand(sum(t[i, j]*P(i, j, k, l)*t[k, l] for i in R3 for j in R3 for k in R3 for l in R3)-(t*t).trace()+t.trace()**2/3) == 0
    # two lowest modes on the torus: the product obeys the lowest-mode equation of the summed flux, so it has no overlap with excited doublet levels
    u, v, M1, M2 = sp.symbols("u v M1 M2"); f1, f2 = (sp.Function(n_)(u, v) for n_ in ("f1", "f2")); low = lambda f, M: sp.diff(f, u)+sp.I*sp.diff(f, v)+M*u*f
    assert sp.expand(low(f1*f2, M1+M2)-f2*low(f1, M1)-f1*low(f2, M2)) == 0
    return dict(same_face=str(same), opposite_faces=str(far))


def ads(length, far=False, M=90):
    """a = exp(-y), Z = 1. Relative difference between the integral and the sum over Bessel levels with its tail."""
    mp.mp.dps = 22; L = mp.mpf(length); w = mp.e**L; J, Y = mp.besselj, mp.bessely; det = lambda m: J(0, m)*Y(0, m*w)-Y(0, m)*J(0, m*w)
    exact = L*mp.quad(lambda t: mp.e**(2*t)*(t/L)*((t/L)-(1 if far else 0)), mp.linspace(0, L, 5)); d = mp.pi/(w-1)/8; m, f0, roots, s, part = d, det(d), [], mp.mpf(0), []
    while len(roots) < M:
        f1 = det(m+d)
        if f0*f1 < 0: roots.append(mp.findroot(det, (m, m+d), solver="anderson", tol=1e-34))
        m += d; f0 = f1
    for m in roots:
        b = -J(0, m)/Y(0, m); f = lambda t: mp.e**t*(J(1, m*mp.e**t)+b*Y(1, m*mp.e**t)); s += L*f(L)*(f(0) if far else f(L))/((f(L)**2-f(0)**2)/2)/m**2; part.append(s)
    if far:                                                             # alternating tail: repeated averages
        v = part[-40:]
        while len(v) > 1: v = [(p+q)/2 for p, q in zip(v, v[1:])]
        est = v[0]
    else:                                                               # tail in powers of 1/k from six partial sums
        ks = [M//6*j for j in range(1, 7)]; est = mp.lu_solve(mp.matrix([[mp.mpf(1)/k**j for j in range(6)] for k in ks]), mp.matrix([part[k-1] for k in ks]))[0]
    err = float(abs(est/exact-1)); assert err < 1e-8, err; return err


def wall(D, S, x, R, M=(), mu=None):
    """P312's walls. Gauge: aff, afh, ahh in units mu^-2 for matter (P312 profile) and Higgs (inner face); K = N int rho^2/Z dy - 1.
    Gravity: sum psi_i psi_j/m^2 over the massless mode for matter (rho) and gauge fields (Z/N), largest pair, in units mu^-2.
    M: 4D momenta (GeV) at which the face-to-face gauge exchange, massless mode included, is returned relative to g4^2 (Riccati equation, implicit steps)."""
    out = []
    for j in range(len(D)):
        s, X, r = S[::-1, j], x[::-1, j], R[::-1, j]; dy = -np.diff(s)*(1/r[1:]+1/r[:-1])/2; y = np.r_[0, np.cumsum(dy)]; Z = (1-X*X)**2; cum = lambda f: np.r_[0, np.cumsum((f[1:]+f[:-1])/2*np.diff(y))]
        Gz = cum(Z); N = Gz[-1]; Gz = Gz/N; im = cum(D[j, 0]*X); q = np.exp(-s-2*(im-im[-1])); q /= cum(q)[-1]; F = Gz-cum(q); I = lambda f: N*cum(f*np.exp(-2*s)/Z)[-1]
        gg = cum(np.exp(2*s)); Ng = gg[-1]; gg = gg/Ng; e = [cum(q)-gg, Gz-gg]; grav = max(abs(Ng*cum(a*b*np.exp(-4*s))[-1]) for a in e for b in e)
        row = [I(F*F), I(F*Gz), I(Gz*Gz), N*cum(q*q/Z)[-1]-1, grav]
        if len(M):
            m2 = (np.asarray(M)/mu[j])**2; p = np.zeros(len(m2)); a2 = np.exp(2*s)
            for i in range(1, len(s)): h = dy[i-1]; c = h/(Z[i]*a2[i]); p = 2*(p+h*m2*Z[i])/(1+np.sqrt(1+4*c*(p+h*m2*Z[i])))
            row += list(N/p)
        out.append(row)
    return np.array(out).T


def shells(B, T, flux=12, K=60):
    """Torus levels of P305 with the largest squared overlap allowed for any current: exp(-pi z/flux), z = T k^2 + l^2/T, two integer points per even level."""
    k, l = np.meshgrid(*[np.arange(-K, K+1)]*2); z = T*k**2+l**2/T; z = np.sort(z[z > 0]); z = z[np.exp(-np.pi*z/flux) > 1e-18]; return np.exp(-np.pi*z/flux), np.pi/6*B*z
