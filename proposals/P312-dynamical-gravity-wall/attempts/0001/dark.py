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


def higgs(TR, n=4000):
    """Yield over kappa^2, for -kappa/2 |H|^2 chi chi: pairs of the four Higgs states, and h decay below 160 GeV."""
    T = np.geomspace(1.5, TR, n); q = np.sqrt(np.clip(1-(T/160)**2, 0, 1)); m = 125.25*q+1e-6
    pair, dec = 1.2020569**2*T**6/(4*np.pi**5), 2*decays(m, T)*(246.22*q)**2*m/(16*np.pi); c = clock(T); return [trapezoid(z*c, np.log(T)) for z in (pair+dec, pair)]


def resonance(TR, m):
    """Yield over vertex^2 from decays of radions in equilibrium."""
    if m > 45*TR: return 0.
    T = np.geomspace(max(1.5, m/45), TR, 400); return trapezoid(2*decays(m, T)*m/(16*np.pi)*clock(T), np.log(T))


def relic(mu, k, mr, norm, ratio, TR=200., yr=None):
    """Mass with the observed abundance. m = eps^2 a mu and kappa = (b/a) m/mu^2; the radion vertex is (dln m/dln mu) m/norm."""
    yh = higgs(TR)[0]; yr = np.array([resonance(TR, m) for m in mr]) if yr is None else yr; m = np.full_like(mu, 1e-3)
    for _ in range(60): s = 1+np.log(m/mu)/np.log(mu/k); a, c = ratio**2/mu**4*yh, (s/norm)**2*yr; m = (NEED/(a+c))**(1/3)
    return m, c/a
