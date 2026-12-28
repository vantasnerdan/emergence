"""Test 3: gluon levels of P305's torus in meson mixing at tree level. Color sits where the quarks sit."""
from mixing import *             # first: pins BLAS to one thread before numpy loads

T = a.T
SPECIES = {"Q": (5, 0, 0, 1), "u": (6, 0, .5, -1), "d": (7, 0, .5, -1)}          # flux, two Wilson lines, parity: P305's profiles of the left-handed fields Q, u^c, d^c
MARGIN = 1.13*1.42               # prescribed uncertainty scenario: two-sigma hadronic error and next-to-leading running, as for the neutral scalars

# ------------------------------------------------ overlaps
def overlap(name, k, l):
    """<i| exp 2 pi i (kx + ly) |j> between lowest modes: a magnetic translation times a Gaussian."""
    m, al, be, eta = SPECIES[name]; full = np.zeros((m, m), complex)
    for j in range(m):
        i = (j-k) % m; full[j, i] = (-1)**int(round(2*be*((j-i-k)//m)))*np.exp(1j*np.pi*l*k/m-2j*np.pi*l*(j+al)/m-np.pi*(T*k*k+l*l/T)/(2*m))
    c = np.zeros((3, m), complex)
    for i, g in enumerate(a.p.z2_coeffs(m, al, be, eta)):
        for j, w in g: c[i, j] += w
    return c.conj()@full@c.T

def even(name, k, l): return (overlap(name, k, l)+overlap(name, -k, -l))/np.sqrt(2)     # the normalized mode sqrt2 cos 2 pi (kx + ly)

def grid_modes(name, n=72):
    m, al, be, eta = SPECIES[name]; x, y = (z.ravel() for z in np.meshgrid(np.arange(n)/n, np.arange(n)/n)); out = []
    for g in a.p.z2_coeffs(m, al, be, eta):
        w = np.zeros(x.size, complex)
        for j, c in g:
            for s in range(-5, 6): q = s+(j+al)/m; w += c*(-1)**int(2*be*s)*np.exp(-np.pi*m*T*(q+y)**2+1j*np.pi*m*x*(2*q+y))
        out.append(w*(2*m*T)**.25)
    return x, y, np.array(out)

LEVELS = 9
MODES = [(k, l) for k in range(-LEVELS, LEVELS+1) for l in range(-LEVELS, LEVELS+1) if (k, l) > (0, 0)]        # one of each pair
OVER = {s: np.array([even(s, k, l) for k, l in MODES]) for s in SPECIES}
SHAPE = np.array([np.pi/6*(T*k*k+l*l/T) for k, l in MODES])                              # m^2/B

# ------------------------------------------------ amplitude
def bag_kaon(mu=3.):
    b0, x = 9., als(mu); J = 307/162                                                     # three flavors, B-hat = B alpha^(-2/9) (1 + J alpha/4 pi)
    return BK_HAT*x**(2/9)/(1+J*x/(4*np.pi))
BK_HAT, FK = .7627, .1557
Q1 = {"K": 2/3*(.497611*FK)**2*bag_kaon(), "Bd": 2.15*(.1900*5.27972)**2/4, "Bs": 2.168*(.2303*5.36693)**2/4, "D": .0805}

def evolve_vll(hi, lo): return float(np.prod([eta**(4/(2*beta(nf)[0])) for eta, nf in segments(hi, lo)]))

def right(over_c):
    """The Yukawa integral psi_Q psi_uc psi_H^* multiplies Q u^c H^*, so psi_uc belongs to the left-handed u^c. u_R is its conjugate field, with flux -6 and profile psi_uc^*. Same for d."""
    return over_c.conj()


def bilinears(L, R, i, j, over_q, over_r):
    """Couplings of the mass eigenstates i, j to each level, left and right."""
    return tuple(np.einsum("a,nab,b->n", W[:, i].conj(), O, W[:, j]) for W, O in ((L, over_q), (R, over_r)))


def couplings_lr(f, s):
    r, i, j = SYS[s]; return bilinears(f.L[r], f.Rr[r], i, j, OVER["Q"], right(OVER["u" if r == 1 else "d"]))

def coefficients(f, s, rootB):
    """(C1, C1', C4, C5) of every level at its own mass."""
    m2 = SHAPE*rootB**2; g2 = 4*np.pi*np.array([als(m) for m in np.sqrt(m2)]); x, y = couplings_lr(f, s)
    return np.sqrt(m2), g2/m2*np.array([x*x/6, y*y/6, -x*y, x*y/3])

_cache = {}
def run_down(m, mu):
    key = (round(float(m), 6), mu)
    if key not in _cache: _cache[key] = evolve(m, mu)[1], evolve_vll(m, mu)
    return _cache[key]

def gluon_m12(f, s, rootB, run=True):
    h = HAD[s]; m, c = coefficients(f, s, rootB); tot = 0j; first = None
    for k in np.argsort(m):
        if max(abs(c[:, k])) == 0: continue
        LR, V1 = run_down(m[k], h["mu"]) if run else (np.eye(2), 1.)
        tot += (c[0, k]+c[1, k])*V1*Q1[s]+(LR@c[2:, k])@h["Q"][2:]
    return np.conj(tot)/(2*h["M"])

def test(f, rootB, scalars=True):
    st = states(f) if scalars else None
    return observables(f, amp=lambda s: gluon_m12(f, s, rootB)+(m12(f, s, st=st)[0] if scalars else 0.))
short = lambda o: {k: float(o[k]["ratio"]) for k in ("dmK", "epsK", "Bd", "Bs", "D_size")}|{"D_CP": float(o["D_CP"]["invariant_ratio"])}

def smallest(f, factor=MARGIN):
    """Smallest sqrt B (GeV) at which every ratio, with the prescribed uncertainty factor, is below 1, gluon levels alone."""
    from scipy.optimize import brentq
    return {k: float(np.exp(brentq(lambda x: np.log(short(test(f, np.exp(x), False))[k]*factor), np.log(1e4), np.log(1e9), xtol=1e-7))) for k in ("dmK", "epsK", "Bd", "Bs", "D_size", "D_CP")}

def rule(f):
    """1.25 times the smallest allowed sqrt B, rounded up to two significant digits."""
    s = smallest(f); x = 1.25*max(s.values()); p = 10**(np.floor(np.log10(x))-1); return s, float(np.ceil(x/p-1e-9)*p)

# ------------------------------------------------ checks
def rearrangement():
    """Color: T^A x T^A. Dirac: VLL and VLR rearrangements with explicit matrices (the sign of exchanging fermion fields included)."""
    lam = np.zeros((8, 3, 3), complex); lam[0][0, 1] = lam[0][1, 0] = 1; lam[1][0, 1], lam[1][1, 0] = -1j, 1j; lam[2] = np.diag([1, -1, 0]); lam[3][0, 2] = lam[3][2, 0] = 1; lam[4][0, 2], lam[4][2, 0] = -1j, 1j
    lam[5][1, 2] = lam[5][2, 1] = 1; lam[6][1, 2], lam[6][2, 1] = -1j, 1j; lam[7] = np.diag([1, 1, -2])/np.sqrt(3); t = lam/2; d = np.eye(3)
    color = np.max(abs(np.einsum("aij,akl->ijkl", t, t)-(np.einsum("il,kj->ijkl", d, d)-np.einsum("ij,kl->ijkl", d, d)/3)/2))
    s = [np.array(x, complex) for x in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]; o, e = np.zeros((2, 2)), np.eye(2)
    gam = [np.block([[o, e], [e, o]])]+[np.block([[o, x], [-x, o]]) for x in s]; g5 = np.diag([-1, -1, 1, 1]); PL, PR = (np.eye(4)-g5)/2, (np.eye(4)+g5)/2; sg = [1, -1, -1, -1]
    vv = lambda P, R: sum(z*np.einsum("ab,cd->abcd", g@P, g@R) for z, g in zip(sg, gam)); swap = lambda x: -np.einsum("adcb->abcd", x)
    vll = np.max(abs(swap(vv(PL, PL))-vv(PL, PL))); vlr = np.max(abs(swap(vv(PL, PR))+2*np.einsum("ab,cd->abcd", PR, PL)))
    out = dict(color=float(color), dirac_VLL=float(vll), dirac_VLR=float(vlr)); assert max(out.values()) < 1e-14, out; return out

def heavy_exchange(Y, v, over_q, over_c, weight, rule):
    """Left-right exchange amplitude |sum_n x_n y_-n / m_n^2| and masses, from the integrals Y[k, i, j] of psi_Q,i psi_c,j psi_H,k^* and a vacuum v. The mass term is qbar_L (v.Y^*) q_R."""
    u, s, wh = np.linalg.svd(np.einsum("k,kij->ij", v, Y.conj())); x, y = bilinears(u, wh.conj().T, -1, -2, over_q, rule(over_c)); return float(abs(np.sum(x*y*weight))), s


def conjugation():
    """Which overlap belongs to the right-handed quarks? Two exact symmetries decide. The rule used before this correction, the unconjugated overlap, is the failing control.
    translation: a common magnetic translation of Q, u^c and H. It needs fluxes with a common divisor, so fluxes 3, 3, 6 on the torus without the orbifold. Only the vacuum vector has to move.
    basis: the choice of orthonormal modes for P305's own Q and u^c bundles. The integrals are recomputed on the grid for each choice."""
    rng = np.random.default_rng(11); cplx = lambda *n: rng.normal(size=n)+1j*rng.normal(size=n); haar = lambda n: np.linalg.qr(cplx(n, n))[0]; n = 48
    x, y = (z.ravel() for z in np.meshgrid(np.arange(n)/n, np.arange(n)/n)); old = lambda o: o
    def modes(m, dx=0., dy=0.):
        return np.array([(2*m*T)**.25*sum(np.exp(-np.pi*m*T*(s+j/m+y+dy)**2+1j*np.pi*m*(x+dx)*(2*(s+j/m)+y+dy)) for s in range(-7, 8)) for j in range(m)])
    kl = [(k, l) for k in range(-6, 7) for l in range(-6, 7) if (k, l) != (0, 0)]; wave = [np.exp(2j*np.pi*(k*x+l*y)) for k, l in kl]; w = np.array([1/(T*k*k+l*l/T) for k, l in kl]); back = [kl.index((-k, -l)) for k, l in kl]
    q, h = modes(3), modes(6); O = np.array([(q.conj()*e)@q.T/x.size for e in wave]); Y = np.einsum("in,jn,kn->kij", q, q, h.conj())/x.size; v = cplx(6); out = {}
    for name, rule in (("used", right), ("unconjugated", old)):
        over = O if rule is right else O[back]             # the right-handed current carries the opposite momentum. Conjugating the overlap flips it already
        ex = lambda z: heavy_exchange(Y, z, O, over, w, rule); ref, m0 = ex(v); move = mass = 0.
        for dx, dy in ((1/3, 0), (0, 1/3), (1/3, 2/3)):
            g = [np.exp(6j*np.pi*(dy*x-dx*y))*z for z in modes(6, dx, dy)]; U = h.conj()@np.array(g).T/x.size; assert abs(U.conj().T@U-np.eye(6)).max() < 1e-12       # the translated vacuum stays in the same six modes
            a_, m = ex(U@v); move, mass = max(move, abs(a_/ref-1)), max(mass, np.max(abs(m/m0-1)))
        out["translation_"+name] = float(move); assert mass < 1e-10
    X, Z, Q = grid_modes("Q"); C = grid_modes("u")[2]; H = a.sections(1, 0, 72).T; cosine = np.array([np.sqrt(2)*np.cos(2*np.pi*(k*X+l*Z)) for k, l in MODES[:40]]); v = cplx(len(H))
    def amp(q, c, rule):
        o = [np.einsum("in,mn,jn->mij", z.conj(), cosine, z, optimize=True)/X.size for z in (q, c)]; return heavy_exchange(np.einsum("in,jn,kn->kij", q, c, H.conj(), optimize=True)/X.size, v, *o, 1/SHAPE[:40], rule)[0]
    for name, rule in (("used", right), ("unconjugated", old)): out["basis_"+name] = abs(amp(haar(3)@Q, haar(3)@C, rule)/amp(Q, C, rule)-1)
    assert max(out["translation_used"], out["basis_used"]) < 1e-9 and min(out["translation_unconjugated"], out["basis_unconjugated"]) > 1e-2, out; return out


def checks(f, rootB=6e6):
    out = rearrangement()|conjugation(); C, R, O, _ = a.sterile(); Y = a.yukawas(C, O)[0]; err = orth = ratio = 0.
    x, y, q = grid_modes("Q"); ex = [(1, 0), (0, 1), (1, -1), (2, 1), (0, 3)]
    for n in SPECIES:
        w = grid_modes(n)[2]; orth = max(orth, abs(w.conj()@w.T/x.size-np.eye(3)).max())
        for k, l in ex: err = max(err, abs((w.conj()*(np.sqrt(2)*np.cos(2*np.pi*(k*x+l*y))))@w.T/x.size-even(n, k, l)).max())
    for r, n in ((1, "u"), (2, "d")):                                                    # same mode order and signs as P305's Yukawa tensors
        h = a.sections(r, 0, 72)[:, a.AXES[r]]; h = h.reshape(72, 72).ravel(); w = grid_modes(n)[2]; z = np.einsum("in,jn,n->ij", q, w, h.conj())/x.size; t = Y[r][a.AXES[r]]; c = np.sum(z*t)/np.sum(t*t); ratio = max(ratio, float(np.max(abs(z-c*t))/np.max(abs(z))))
    keep = OVER["Q"].copy(), OVER["d"].copy(); full = gluon_m12(f, "K", rootB); far = np.array([max(abs(k), abs(l)) >= LEVELS-1 for k, l in MODES])
    for s in ("Q", "d"): OVER[s][far] = 0.
    cut = gluon_m12(f, "K", rootB); OVER["Q"][:], OVER["d"][:] = keep
    q2 = Flavor.__new__(Flavor); q2.__dict__.update(f.__dict__); rng = np.random.default_rng(3); q2.rotate((np.exp(2j*np.pi*rng.random(3)), np.exp(2j*np.pi*rng.random(3)))); r1, r2 = short(test(f, rootB, False)), short(test(q2, rootB, False))
    flat = {s: OVER[s].copy() for s in OVER}
    for s in OVER: OVER[s][:] = np.eye(3)*np.trace(OVER[s], axis1=1, axis2=2)[:, None, None]/3
    blind = max(abs(gluon_m12(f, s, rootB)) for s in SYS)
    for s in OVER: OVER[s][:] = flat[s]
    out |= dict(orthonormality=float(orth), closed_form_vs_grid=float(err), yukawa_from_same_profiles=ratio, last_levels=float(abs(cut/full-1)), rephasing=max(abs(r2[k]/r1[k]-1) for k in r1), same_profile_for_all_generations=float(blind/abs(full)))
    assert max(orth, err, ratio) < 1e-9 and out["last_levels"] < 1e-9 and out["rephasing"] < 1e-8 and out["same_profile_for_all_generations"] < 1e-12, out
    return out
