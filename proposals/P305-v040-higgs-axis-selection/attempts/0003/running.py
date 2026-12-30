"""Running of n Higgs doublets, each with its own Yukawa coupling, and of the Standard Model below them.
V4 = sum_r a_r/2 rho_r^2 + sum_{r<s} [c_rs rho_r rho_s + d_rs |H_r^+ H_s|^2], rho_r = H_r^+ H_r. Sectors e, u, d, nu.
The one-loop set has one-loop gauge, Yukawa and quartic terms and nothing else. The two-loop set adds: all quartic^3, quartic^2 y_t^2, quartic y_t^4, y_t^6 and strong-coupling terms, the complete top-Yukawa equation, g3.
The quartic^3 terms come from the general formula beta = -1/2 V_ij V_ikl V_jkl + gamma_ij phi_i V_j, projected once on the sector form. Everything is written for a batch of starting values."""
import numpy as np
from itertools import combinations, combinations_with_replacement, permutations
from scipy.integrate import solve_ivp

K = 1/(16*np.pi**2)
NC = np.array([1, 3, 3, 1.])
IU = np.triu_indices(4, 1)
PAIR = np.zeros((4, 4), int); PAIR[IU] = np.arange(6); PAIR = PAIR+PAIR.T


def start_values(mt=172.6, mh=125.25, als=.1180):        # 1307.3536, at the top mass
    return np.array([.35830+.00011*(mt-173.34), .64779+.00004*(mt-173.34), 1.1666+.00314*(als-.1184)/.0007-.00046*(mt-173.34),
                     .93690+.00556*(mt-173.34)-.00042*(als-.1184)/.0007, .12604+.00206*(mh-125.15)-.00004*(mt-173.34)])


def sm_rhs(y, two):
    """1307.3536 appendix, with lambda |H|^4 and g1 = g'."""
    g1, g2, g3, t, l = y; a, b, c, h = g1*g1, g2*g2, g3*g3, t*t
    bl = 24*l*l-6*h*h+3/8*(2*b*b+(a+b)**2)+l*(12*h-9*b-3*a)
    if two:
        bl += K*(-312*l**3+l*l*(-144*h+108*b+36*a)+l*h*(-3*h+80*c+45/2*b+85/6*a)+l*(-73/8*b*b+629/24*a*a+39/4*a*b)
                 +h*h*(30*h-32*c-8/3*a)+h*(-9/4*b*b-19/4*a*a+21/2*a*b)+305/16*b**3-379/48*a**3-289/48*b*b*a-559/48*b*a*a)
    return K*np.array([g1*a*(41/6+K*(199/18*a+4.5*b+44/3*c-17/6*h)), g2*b*(-19/6+K*(1.5*a+35/6*b+12*c-1.5*h)), g3*c*(-7+K*(11/6*a+4.5*b-26*c-2*h)),
        t*(4.5*h-8*c-2.25*b-17/12*a+K*(-12*h*h+6*l*l-12*l*h+h*(131/16*a+225/16*b+36*c)+1187/216*a*a-23/4*b*b-108*c*c-.75*a*b+9*b*c+19/9*a*c)), bl])


def sm(mu, two=False, mt=172.6, als=.1180):
    return solve_ivp(lambda _, y: sm_rhs(y, two), [np.log(mt), np.log(mu)], start_values(mt, als=als), rtol=1e-10, atol=1e-13).y[:, -1]


# ---------------------------------------------- general formula, 4 n real fields
def basis(n=4):
    """Fourth-derivative tensors of the operators a_r, c_rs, d_rs in 4n real fields, H = (x0+i x1, x2+i x3)/sqrt2."""
    N = 4*n; P = [np.diag(np.repeat(np.eye(n)[r], 4)) for r in range(n)]
    J = np.array([[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1], [0, 0, -1, 0.]])      # Im part of H_r^+ H_s = x_r J x_s/2
    def quad(A, B):                                      # tensor of (xAx)(xBx)
        o = np.multiply.outer(A, B); s = o+o.transpose(2, 3, 0, 1); return 4*(s+s.transpose(0, 2, 1, 3)+s.transpose(0, 3, 2, 1))
    out = [quad(P[r], P[r])/8 for r in range(n)]; pr = list(combinations(range(n), 2))
    for r, s in pr: out.append(quad(P[r], P[s])/4)
    for r, s in pr:
        t = 0
        for S in (np.eye(4), J):
            A = np.zeros((N, N)); A[4*r:4*r+4, 4*s:4*s+4] = S/2; A = A+A.T; t = t+quad(A, A)/4
        out.append(t)
    return np.array(out), P, pr


def fields(n=4):
    """Field points that isolate a_r, c_rs and d_rs, and the matrix that reads the couplings from V at those points."""
    pr = list(combinations(range(n), 2)); X = []
    e = lambda r, k: np.sqrt(2)*np.eye(4*n)[4*r+k]
    X += [e(r, 0) for r in range(n)]+[e(r, 0)+e(s, 2) for r, s in pr]+[e(r, 0)+e(s, 0) for r, s in pr]
    return np.array(X)


def project(T, X):
    val = np.einsum("abcde,pb,pc,pd,pe->pa", T, X, X, X, X, optimize=True)/24    # V_alpha(X_p)
    return np.linalg.inv(val)


def scalar_tensors(n=4):
    T, P, pr = basis(n); X = fields(n); inv = project(T, X)
    A2 = np.einsum("abcde,pd,pe->pabc", T, X, X, optimize=True)/2; A3 = np.einsum("abcde,pe->pabcd", T, X, optimize=True)
    one = .5*np.einsum("paij,pbij->pab", A2, A2, optimize=True); W = np.einsum("pbikl,pcjkl->pbcij", A3, A3, optimize=True)
    two = -.5*np.einsum("paij,pbcij->pabc", A2, W, optimize=True)
    top = -np.einsum("jk,paij,pbik->pab", P[1], A2, A2, optimize=True)       # times N_c y_t^2
    wave = np.einsum("bicde,ficde->bfi", T, T, optimize=True)/12; w = wave.reshape(len(T), len(T), n, 4)[..., 0]     # gamma_r
    return tuple(np.einsum("qp,p...->q...", inv, z) for z in (one, two, top))+(w,)


ONE, TWO, TOPQ, WAVE = scalar_tensors()
LEGS = np.zeros((16, 4)); LEGS[:4] = 4*np.eye(4)
for i_, (r_, s_) in enumerate(combinations(range(4), 2)): LEGS[4+i_, [r_, s_]] = 2; LEGS[10+i_, [r_, s_]] = 2
def monomials(C, k):
    """Collect a tensor contracted with k equal vectors into its independent monomials."""
    ix = np.array(list(combinations_with_replacement(range(16), k))); out = np.empty((len(C), len(ix)))
    for j, t in enumerate(ix): out[:, j] = sum(C[(slice(None),)+p] for p in set(permutations(t)))
    keep = abs(out).max(axis=0) > 1e-10; return out[:, keep], ix[keep]
ONE_M, TWO_M, TOP_M, WAVE_M = monomials(ONE, 2), monomials(TWO, 3), monomials(TOPQ, 2), monomials(WAVE.transpose(2, 0, 1), 2)
def poly(q, m):
    C, ix = m; z = q[..., ix[:, 0]]
    for j in range(1, ix.shape[1]): z = z*q[..., ix[:, j]]
    return z@C.T


def quartic_beta(q, g1, g2, y2):
    """One loop. q: (..., 16), y2: (..., 4) squared Yukawa couplings (tau, t, b, nu)."""
    G, B = g2*g2, g1*g1; out = poly(q, ONE_M)
    leg = NC*y2-.75*(3*G+B)[..., None]; out = out+q*(leg@LEGS.T)
    out[..., :4] += (.75*(3*G*G+B*B+2*G*B))[..., None]-4*NC*y2**2
    out[..., 4:10] += (.25*(9*G*G+3*B*B-6*G*B))[..., None]; out[..., 10:] += (3*G*B)[..., None]
    k = 4+PAIR[1, 2]; tb = 12*y2[..., 1]*y2[..., 2]; out[..., k] -= tb; out[..., k+6] += tb
    return out


def quartic_beta2(q, g3, h):
    """Two loops, leading set. h = y_t^2."""
    c = g3*g3; out = poly(q, TWO_M); gam = poly(q, WAVE_M)
    gam[..., 1] += 20*c*h-27/4*h*h; out = out+q*(gam@LEGS.T)
    out = out+3*h[..., None]*poly(q, TOP_M)
    out[..., 1] += 24*h*h*q[..., 1]+60*h**3-64*c*h*h
    return out, gam


def quartic_ew2(q, g1, g2, h):
    """Published electroweak two-loop terms of two doublets (1503.08216), summed over pairs. Mixed terms of three doublets and the change of the g^6, g^4 numbers with their count are missing: size estimate only."""
    A, B = g1*g1, g2*g2; o = np.zeros_like(q); A, B, h = A[..., None], B[..., None], h[..., None]
    c, d = np.zeros(q.shape[:-1]+(4, 4)), np.zeros(q.shape[:-1]+(4, 4)); a = q[..., :4]
    for z, k in ((c, 4), (d, 10)): z[..., IU[0], IU[1]] = z[..., IU[1], IU[0]] = q[..., k:k+6]
    S = lambda x: x.sum(axis=-1)
    o[..., :4] = -131/8*A**3-191/8*A*A*B-101/8*A*B*B+291/8*B**3+A*A*(217/8*a+S(5*c+2.5*d))+A*B*(39/4*a+5*S(d))+B*B*(-51/8*a+S(15*c+7.5*d))+A*(18*a*a+S(8*c*c+8*c*d+4*d*d))+B*(54*a*a+6*S((2*c+d)**2))
    r, s = IU; ap = a[..., r]+a[..., s]; c, d = q[..., 4:10], q[..., 10:]
    o[..., 4:10] = -131/8*A**3+101/8*A*A*B+11/8*A*B*B+291/8*B**3+A*A*(15/4*ap+197/8*c+2.5*d)-A*B*(2.5*ap-11/4*c+3*d)+B*B*(45/4*ap-111/8*c+7.5*d)+A*(ap*(12*c+4*d)+2*c*c-2*d*d)+B*(ap*(36*c+18*d)+6*(c-d)**2)
    o[..., 10:] = -73/2*A*A*B-14*A*B*B+157/8*A*A*d+A*B*(5*ap+2*c+51/4*d)-231/8*B*B*d+A*(4*ap*d+4*c*d+8*d*d)+B*(36*c*d+18*d*d)
    u = ((r == 1) | (s == 1))*1.
    o[..., 1:2] += h*(-19/2*A*A+21*A*B-4.5*B*B)-16/3*A*h*h+(85/6*A+45/2*B)*h*a[..., 1:2]
    o[..., 4:10] += u*h*(-19/4*A*A-21/2*A*B-9/4*B*B+(85/12*A+45/4*B)*c); o[..., 10:] += u*h*(21*A*B+(85/12*A+45/4*B)*d)
    return o


def rhs(y, two, ew=False):
    """y: (..., 23) = g1, g2, g3, y_tau, y_t, y_b, y_nu, 16 quartics."""
    g1, g2, g3 = y[..., 0], y[..., 1], y[..., 2]; yk = y[..., 3:7]; q = y[..., 7:]; y2 = yk*yk; t, b = y2[..., 1], y2[..., 2]; A, B, C = g1*g1, g2*g2, g3*g3
    bq = quartic_beta(q, g1, g2, y2); o = np.zeros_like(y)
    bg = [22/3*A, -8/3*B, -7*C]; bt = 4.5*t+.5*b-8*C-2.25*B-17/12*A
    if two:
        q2, gam = quartic_beta2(q, g3, t); bq = bq+K*(q2+(quartic_ew2(q, g1, g2, t) if ew else 0)); s = gam[..., 1]-20*C*t+27/4*t*t
        bt = bt+K*(-12*t*t+s-6*t*q[..., 1]+t*(36*C+225/16*B+131/16*A)-108*C*C-17/4*B*B+1427/216*A*A-.75*A*B+9*B*C+19/9*A*C)
        bg = [bg[0]+K*A*(113/9*A+9*B+44/3*C-17/6*t), bg[1]+K*B*(3*A+37/3*B+12*C-1.5*t), bg[2]+K*C*(11/6*A+4.5*B-26*C-2*t)]
    for i, (g, z) in enumerate(zip((g1, g2, g3), bg)): o[..., i] = g*z
    o[..., 3] = yk[..., 0]*(2.5*y2[..., 0]-2.25*B-3.75*A); o[..., 4] = yk[..., 1]*bt; o[..., 5] = yk[..., 2]*(4.5*b+.5*t-8*C-2.25*B-5/12*A)
    o[..., 7:] = bq
    return K*o


# ---------------------------------------------- boundedness: x^T M x > 0 for x >= 0, exact over all faces
FACES = [list(f) for k in range(2, 5) for f in combinations(range(4), k)]
def bounded(q):
    """Batch minimum of the quartic form on rho >= 0, sum rho = 1. d > 0 counted as zero: sufficient for boundedness."""
    M = np.zeros(q.shape[:-1]+(4, 4)); off = q[..., 4:10]/2+np.minimum(q[..., 10:], 0)/2
    M[..., IU[0], IU[1]] = off; M[..., IU[1], IU[0]] = off; i = np.arange(4); M[..., i, i] = q[..., :4]/2
    best = q[..., :4].min(axis=-1)/2
    for f in FACES:
        S = M[..., f, :][..., :, f]; d = np.linalg.det(S); S = np.where((abs(d) < 1e-300)[..., None, None], S+1e-12*np.eye(len(f)), S)
        w = np.linalg.solve(S, np.ones(S.shape[:-1]+(1,)))[..., 0]; s = w.sum(axis=-1); ok = abs(s) > 1e-14; s = np.where(ok, s, 1.)
        ok &= (w/s[..., None] > 0).all(axis=-1); best = np.where(ok, np.minimum(best, 1/s), best)
    return best


def run(y0, M, top, two, step=.05, ew=False):
    """Fourth-order Runge-Kutta for a batch y0 (n, 23). Stops a member at y_t^2 = 4 pi or a quartic of 4 pi. Returns stability minimum, largest quartic, reached flag, y_t at the end, scale of first instability."""
    L = np.log(top/M); n = max(int(np.ceil(L/step)), 1); h = L/n; y = y0.copy(); lim = 4*np.pi
    stab = bounded(y[:, 7:]); smin = stab.copy(); qmax = abs(y[:, 7:]).max(axis=1); alive = qmax < lim; first = np.where(stab < 0, M, np.inf); tmax = y[:, 4].copy()
    for k in range(n):
        a = rhs(y, two, ew); b = rhs(y+h/2*a, two, ew); c = rhs(y+h/2*b, two, ew); d = rhs(y+h*c, two, ew)
        y = np.where(alive[:, None], y+h/6*(a+2*b+2*c+d), y); qm = abs(y[:, 7:]).max(axis=1); s = bounded(y[:, 7:])
        qmax = np.maximum(qmax, qm); first = np.where(alive & (s < 0) & np.isinf(first), M*np.exp((k+1)*h), first); smin = np.where(alive, np.minimum(smin, s), smin); tmax = np.maximum(tmax, y[:, 4])
        alive &= (qm < lim) & (y[:, 4]**2 < lim)
    return dict(stab=smin, qmax=qmax, reached=alive, yt=y[:, 4], ytmax=tmax, unstable_at=first, last=y)


def direct_two_loop(q, g3, h):
    """Second method: the general formula evaluated on the unprojected tensors, no monomials, plus the y_t terms of the published two-doublet equations summed over partners."""
    T, P, pr = basis(); X = fields(); inv = project(T, X); L = np.einsum("a,abcde->bcde", q, T); val = []
    gam = np.einsum("bcde,fcde->bf", L, L, optimize=True)/12
    for x in X:
        V2 = np.einsum("abcd,c,d->ab", L, x, x)/2; V3 = np.einsum("abcd,d->abc", L, x); V1 = V2@x/3
        val.append(-.5*np.sum(V2*np.einsum("ikl,jkl->ij", V3, V3))+x@gam@V1)
    out = inv@np.array(val); a, c, d = q[:4], np.zeros((4, 4)), np.zeros((4, 4)); c[IU] = q[4:10]; d[IU] = q[10:]; c = c+c.T; d = d+d.T; s3 = g3*g3
    A, C, D = np.zeros(4), np.zeros((4, 4)), np.zeros((4, 4)); A[1] = -64*s3*h*h+80*s3*h*a[1]+60*h**3-3*h*h*a[1]-72*h*a[1]**2
    for s in (0, 2, 3):
        A[s] = -12*h*(2*c[1, s]**2+2*c[1, s]*d[1, s]+d[1, s]**2)
        C[1, s] = C[s, 1] = (40*s3*h-13.5*h*h)*c[1, s]-3*h*(12*a[1]*c[1, s]+4*a[1]*d[1, s]+4*c[1, s]**2+2*d[1, s]**2)
        D[1, s] = D[s, 1] = (40*s3*h-13.5*h*h)*d[1, s]-12*h*(a[1]*d[1, s]+2*c[1, s]*d[1, s]+d[1, s]**2)
    for r, s in ((0, 2), (0, 3), (2, 3)):                   # top loop between two other doublets
        C[r, s] = -6*h*(4*c[1, r]*c[1, s]+2*c[1, r]*d[1, s]+2*d[1, r]*c[1, s]); D[r, s] = -12*h*d[1, r]*d[1, s]
    return out+np.r_[A, C[IU], D[IU]]
