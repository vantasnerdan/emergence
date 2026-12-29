"""Swap energy of a neutral bulk scalar quartet and relic density of a bulk shadow fermion on the walls of wall.py."""
import numpy as np
from scipy.integrate import trapezoid
from scipy.interpolate import PchipInterpolator
MPL, V_DE, NEED = 1.2209e19, 2.52659e-47, .12*1.0537e-5/2891.2      # GeV; GeV^4 (P293, P303); m*Y in GeV
X_, W_ = np.polynomial.legendre.leggauss(40); P, WP = 13*(1+X_), 13*W_


def swap(S, R, M):
    """ln(V/mu^4) for bulk masses M (walls, m). (a^4 f')' = (a^4 M^2 + a^2 p^2) f; V = int p^3 ln(1+1/BC) dp / 16 pi^2."""
    M2 = (M*M)[..., None]; sh = M.shape+(P.size,); f = np.stack([np.ones(sh), np.zeros(sh)]); g = 1-f; h = S[:-2:2]-S[2::2]
    def c(i): e = np.exp(2*S[i])[:, None, None]; r = R[i][:, None, None]; return 1/(e*e*r), (M2*e*e+P**2*e)/r        # a = e^S; f' and (a^4 f')' per e-fold
    top = c(-1)
    for j in range(len(S)-1, 0, -2):
        d = -h[j//2-1][:, None, None]; mid, low = c(j-1), c(j-2)
        k1 = top[0]*g, top[1]*f; k2 = mid[0]*(g+d/2*k1[1]), mid[1]*(f+d/2*k1[0]); k3 = mid[0]*(g+d/2*k2[1]), mid[1]*(f+d/2*k2[0]); k4 = low[0]*(g+d*k3[1]), low[1]*(f+d*k3[0])
        f = f+d/6*(k1[0]+2*k2[0]+2*k3[0]+k4[0]); g = g+d/6*(k1[1]+2*k2[1]+2*k3[1]+k4[1]); top = low
    assert (f[1] > 0).all() and (g[0] > 0).all(); L = -np.log(f[1])-np.log(g[0])                                     # L = -ln BC
    y = np.log(WP*P**3)+np.where(L < -30, L, np.log(np.log1p(np.exp(np.maximum(L, -30))))); top = y.max(-1, keepdims=True)
    return top[..., 0]+np.log(np.sum(np.exp(y-top), -1)/(16*np.pi**2))


def match(S, R, mu):
    """Bulk mass over k that gives the observed dark energy, and dlnV/dlnM."""
    goal = np.log(V_DE/mu**4); G = np.array([.4, 1., 1.6, 2.3, 3.2, 4.5, 7., 14.]); L = swap(S, R, G*np.ones((len(mu), 1))); ok = (L[:, 0] > goal) & (goal > L[:, -1])
    M = np.array([np.interp(-g, -l, G) for g, l in zip(goal, L)])
    for _ in range(3): l = swap(S, R, M[:, None]*np.array([1., 1.001])); s = (l[:, 1]-l[:, 0])/np.log(1.001); M = M*np.exp((goal-l[:, 0])/s)
    return np.where(ok, M, np.nan), s


T_ = np.log([.1, .2, 1, 4, 10, 40, 100, 160, 300, 1000]); G_ = PchipInterpolator(T_, [17, 60, 75, 80, 86, 90, 98, 104, 106.7, 106.75]); Z_ = np.linspace(1e-4, 40, 1500)
def clock(T): g = G_(np.log(T)); return (1+G_(np.log(T), 1)/(3*g))/(2*np.pi**2/45*g*T**3*1.66*np.sqrt(g)*T*T/MPL)
def decays(m, T): x = (np.broadcast_to(m, T.shape)/T)[:, None]; E = np.hypot(Z_, x); return T**3/(2*np.pi**2)*trapezoid(Z_**2*x/E/np.expm1(np.minimum(E, 600)), Z_, axis=1)


def overlap(S, R, m_over_mu, mode):
    """Shadow fermion with constant bulk mass c k. Its zero mode has inner-face weight eps^2 = 1/N, N = int exp(2cy-S) dy, y from the inner face.
    Solves N(c) = mu/m, then gives s = dln m/dln mu for the radion: a -> a(1-F), dy -> (1+2F)dy changes ln m by -<3F+4c int F dy>."""
    h = np.diff(S, axis=0); cum = lambda f: np.concatenate([np.zeros((1, f.shape[1])), np.cumsum((f[1:]+f[:-1])/2*h, 0)]); y = cum(1/R); G, Y = mode; goal = -np.log(m_over_mu)
    F = np.array([np.interp(S[:, j], G[:, 0], Y[:, j]) for j in range(S.shape[1])]).T*np.exp(-2*S); FI = cum(F/R); c = np.zeros(S.shape[1])
    def weight(c): e = 2*c*y-S-np.log(R); t = e.max(0); q = np.exp(e-t); return q, t+np.log(np.sum((q[1:]+q[:-1])/2*h, 0))
    def mean(f, q): return np.sum((f[1:]*q[1:]+f[:-1]*q[:-1])/2*h, 0)/np.sum((q[1:]+q[:-1])/2*h, 0)
    for _ in range(60):                                              # Newton. ln N is convex and rising in c
        q, l = weight(c); step = (goal-l)/(2*mean(y, q)); c = c+step
        if np.abs(step).max() < 1e-12: break
    assert np.abs(step).max() < 1e-9; q = weight(c)[0]; return c, mean(3*F, q)+4*c*mean(FI, q)


def channels(TR, n=3000):
    """T, clock-weighted yields per ln T over kappa^2: decays of h below 160 GeV, and pairs of four massless Higgs states."""
    T = np.geomspace(1.5, TR, n); q = np.sqrt(np.clip(1-(T/160)**2, 0, 1)); m = 125.25*q+1e-6; c = clock(T); return T, 2*decays(m, T)*(246.22*q)**2*m/(16*np.pi)*c, 1.2020569**2*T**6/(4*np.pi**5)*c


def resonance(TR, m):
    """Yield over vertex^2 from decays of radions in equilibrium."""
    if m > 45*TR: return 0.
    T = np.geomspace(max(1.5, m/45), TR, 400); return trapezoid(2*decays(m, T)*m/(16*np.pi)*clock(T), np.log(T))


def relic(mu, mr, norm, S, R, mode, ratio, TR=200., yr=None, broken=1.):
    """Mass with the observed abundance for kappa = (b/a) m/mu^2. The radion adds a resonance, and its exchange interferes with the pair channel
    (destructive below the pole for b/a > 0, taken at one representative point, s = 12 T^2). `broken` scales the pair channel below 160 GeV, where four massless states are only a stand-in."""
    T, d, p = channels(TR); p = p*np.where(T < 160, broken, 1.); L = np.log(T); yd = trapezoid(d, L); e = 12*T[:, None]**2; yr = np.array([resonance(TR, q) for q in mr]) if yr is None else yr; s, m = np.full_like(mu, 1.5), 0.; g2 = ratio**2/mu**4
    for _ in range(12):
        yp = trapezoid(p[:, None]*(1+s/norm**2*e/(e-mr**2)*mu**2/ratio)**2, L, axis=0); a = g2*(yd+yp); c = (s/norm)**2*yr; old, m = m, (NEED/(a+c))**(1/3)
        if np.abs(old/m-1).max() < 1e-9: break
        mass, s = overlap(S, R, m/mu, mode)
    return m, c/a, mass, s
