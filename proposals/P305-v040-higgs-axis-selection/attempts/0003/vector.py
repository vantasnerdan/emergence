"""The Higgs doublets as internal components of massive charged vectors W_M in six dimensions, magnetic moment 2.
Units B = 1: torus sides sqrt(24 pi/T) and sqrt(24 pi T), field b = M/12 for flux M. P305's lowest level is massless when the bulk mass is m^2 = b."""
from functools import reduce
from itertools import combinations, combinations_with_replacement, product
import numpy as np
from scipy.linalg import eigh, expm

# One convention for spinors, coupling and lattice: positive flux means [D_x, D_y] = -i b. Then -(Gamma.D)^2 = -D^2 - b spin with spin = -i Gamma^x Gamma^y,
# so fermion zero modes have spin +1, and moment 2 lowers the vector component with W_y = +i W_x. Everything below tests this choice; nothing selects it.
ALIGNED = np.array([1, 1j])/np.sqrt(2)

# ================================================ spinors: which couplings does 6D Lorentz symmetry allow?
def algebra():
    s0, s1, s2, s3 = np.eye(2), np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.diag([1., -1]); k = lambda *z: reduce(np.kron, z)
    G = [1j*k(s1, s0, s0), k(s2, s0, s0), k(s3, s1, s0), k(s3, s2, s0), k(s3, s3, s1), k(s3, s3, s2)]; eta = np.diag([-1., 1, 1, 1, 1, 1])
    S = {(m, n): (G[m]@G[n]-G[n]@G[m])/4 for m, n in combinations(range(6), 2)}
    unit = lambda M: M/np.sqrt((M@M)[0, 0]); G7, G5, spin = unit(reduce(np.dot, G)), unit(reduce(np.dot, G[:4])), -1j*G[4]@G[5]
    sv = lambda A: np.linalg.svd(A)
    def forms(sign):                                       # psi^T M psi' invariant under all 15 generators, given chiralities + and sign
        P, Q = (np.eye(8)+G7)/2, (np.eye(8)+sign*G7)/2; A = np.vstack([np.kron(s.T, np.eye(8))+np.kron(np.eye(8), s.T) for s in S.values()]+[np.eye(64)-np.kron(P.T, Q.T)]); u, w, vh = sv(A); return [v.conj().reshape(8, 8) for v in vh[w < 1e-10]]
    return G, eta, S, G7, G5, spin, forms


def coupling():
    """V1. The coupling psi^T C Gamma^M psi' W_M^* against the old one, the same number times a scalar."""
    G, eta, S, G7, G5, spin, forms = algebra(); same, opposite = forms(1), forms(-1); u, w, vh = np.linalg.svd(np.vstack([np.kron(s.T, np.eye(8))+np.kron(np.eye(8), s.T) for s in S.values()])); C = next(v.conj().reshape(8, 8) for v in vh[w < 1e-10])
    Pp = (np.eye(8)+G7)/2; L = next(P for P in ((np.eye(8)-G5)/2, (np.eye(8)+G5)/2) if np.trace(P@Pp@spin).real > 0); left, right = Pp@L, Pp@(np.eye(8)-L)   # chirality +: left-handed has internal spin +, right-handed -
    z = {k: (w.conj()[0]*G[4]+w.conj()[1]*G[5])/np.sqrt(2) for k, w in (("aligned", ALIGNED), ("anti-aligned", ALIGNED.conj()))}; size = lambda M, A=left, B=left: float(np.abs(A.T@M@B).max())
    th = .3; R = expm(th*S[4, 5]); turn = np.array([[np.trace(np.linalg.inv(R)@G[m]@R@G[n]).real/8 for n in (4, 5)] for m in (4, 5)]); pair = np.trace(left@R)/np.trace(left)          # phases of a zero mode and of W under one small internal rotation
    assert np.allclose(turn@ALIGNED, pair**2*ALIGNED) and np.allclose(turn@ALIGNED.conj(), pair**-2*ALIGNED.conj()) and abs(pair**4-1) > .1          # W carries the spin of two zero modes
    unit = size(C@z["aligned"]); zero = {"scalar": size(C)/unit, "aligned": 1., "anti-aligned": size(C@z["anti-aligned"])/unit, "four-vector": max(size(C@G[m]) for m in range(4))/unit}
    one = {"aligned": size(C@z["aligned"], left, right), "anti-aligned": size(C@z["anti-aligned"], left, right), "four-vector": max(size(C@G[m], left, right) for m in range(4))}; one = {k: x/unit for k, x in one.items()}          # one zero mode with a right-handed excited state
    rng = np.random.default_rng(4); cov, old = 0., 0.; A0 = C@z["aligned"]
    for _ in range(6):                                     # finite rotations and boosts, acting on both spinors and on the vector
        w = {k: x for k, x in zip(S, rng.normal(scale=.4, size=15))}; R = expm(sum(x*S[k] for k, x in w.items())); inv = np.linalg.inv(R)
        Lam = np.array([[np.trace(inv@G[m]@R@G[n]).real*eta[n, n]/8 for n in range(6)] for m in range(6)]); assert np.allclose(Lam@eta@Lam.T, eta, atol=1e-10)      # the same transformation on vectors
        psi = [Pp@(rng.normal(size=8)+1j*rng.normal(size=8)) for _ in range(2)]; W = rng.normal(size=6)+1j*rng.normal(size=6)                    # W^M upper index
        val = lambda p, q, V: sum(eta[m, m]*(p@C@G[m]@q)*V[m] for m in range(6)); a, b = val(*psi, W), val(R@psi[0], R@psi[1], Lam@W); cov = max(cov, abs(b/a-1))
        old = max(old, abs((R@psi[0]@A0@R@psi[1])/(psi[0]@A0@psi[1])-1))                                            # the old coupling: the same bilinear, a scalar in place of W
    rot = -1j*expm(np.pi*(G[4]@G[5])/2); rot = rot*np.sign(np.trace(left@rot).real); assert np.allclose(rot@rot, np.eye(8)) and np.allclose(rot@left, left) and np.allclose(rot@right, -right)       # half turn with its phase: +1 on left-handed zero modes
    def ratio(M): A, B = Pp.T@C@M@Pp, Pp.T@rot.T@C@M@rot@Pp; q = np.vdot(A, B)/np.vdot(A, A); assert np.allclose(B, q*A); return float(q.real)
    sign = dict(internal=[ratio(M) for M in z.values()], four=[ratio(G[m]) for m in range(4)])
    out = dict(scalar_forms_equal_chirality=len(same), scalar_forms_opposite_chirality=len(opposite), zero_mode_coupling=zero, one_zero_mode_coupling=one, vector_covariance_error=float(cov), scalar_control_error=float(old), half_turn_sign_of_bilinear=sign)
    assert len(same) == 0 and len(opposite) == 1 and zero["scalar"] < 1e-12 and zero["anti-aligned"] < 1e-12 and zero["four-vector"] < 1e-12 and one["aligned"] < 1e-12 and one["anti-aligned"] < 1e-12 and one["four-vector"] > .1 and cov < 1e-10 and old > .1
    assert np.allclose(sign["internal"], 1) and np.allclose(sign["four"], -1); return out          # W_z has the profile parity eta_Q eta_u = P305's, W_mu the opposite

FERMIONS = {"Q": (5, 0, 0, 1), "u": (6, 0, .5, -1), "d": (7, 0, .5, -1), "L": (6, .5, 0, 1), "e": (6, .5, 0, 1), "N": (0, 0, 0, 1)}
def bundles(sectors):
    """Every doublet bundle is the product of its two fermion bundles, with the parity of the internal component. N is flat and even."""
    at = lambda b, p, q: b[3]*(-1)**round(2*b[1]*p+2*b[2]*q+b[0]*p*q)
    for (x, y), h in zip(("Le", "Qu", "Qd", "LN"), sectors):
        f, g = FERMIONS[x], FERMIONS[y]; assert f[0]+g[0] == h[0] and (f[1]+g[1]-h[1]) % 1 == 0 and (f[2]+g[2]-h[2]) % 1 == 0 and all(at(f, p, q)*at(g, p, q) == at(h, p, q) for p, q in product((0, 1), repeat=2))
    return True

# ================================================ what the new components and the link could do at low energy
def loops(f, y, M):
    """V3 beyond tree level: meson mixing from a box of size y^4/(16 pi^2 M^2) for one operator at a time, without flavor suppression, worst phase, with P310's uncertainty factor."""
    import gluon as gl
    import mixing as mx
    C = y**4/(16*np.pi**2*M**2); out = {}
    for s in ("K", "Bd", "Bs", "D"):
        h = gl.HAD[s]; LR, V1 = gl.run_down(M, h["mu"]); out[s] = dict(left=C*V1*gl.Q1[s]/(2*h["M"]), left_right=C*float(max(abs((LR@np.eye(2)[k])@h["Q"][2:]) for k in (0, 1)))/(2*h["M"]))
    K = lambda x: float(np.sin(mx.PHIE)*x/mx.DMK/(.14*mx.EPS_SM)); D = lambda x: float(2*x*mx.TAUD/(4.90e-3*np.sin(np.deg2rad(1.48)))); B = lambda s, x: float(x/mx.SMB[s]/min(1-mx.CB[s][0][0], mx.CB[s][0][1]-1, *(2*np.deg2rad(abs(z)) for z in mx.CB[s][1])))
    r = dict(epsK=K(out["K"]["left"]), Bd=B("Bd", out["Bd"]["left"]), Bs=B("Bs", out["Bs"]["left"]), D_CP=D(out["D"]["left"]), D_CP_left_right=D(out["D"]["left_right"]))         # the up doublet couples to Q and u^c, so the left-right operator matters for D only
    x, z = gl.couplings_lr(f, "D"); k = gl.couplings_lr(f, "K")[0]; F = dict(epsK=float(abs(np.sum(k*k))), D_CP=float(abs(np.sum(x*x))), D_CP_left_right=float(abs(np.sum(x*z))))       # overlap of the four quark profiles, as for a contact interaction
    return dict(coupling=y, mass_GeV=M, ratio_to_limit={k: x*gl.MARGIN for k, x in r.items()}, profile_overlap=F, ratio_with_overlap={k: r[k]*gl.MARGIN*x for k, x in F.items()})


def proton(charges, link, M, v):
    """Every operator of dimension 6 and 7 with three quarks and one lepton: flux charge, fewest link insertions, lifetime 1/(m_p^5 A^2). link = size of the mass term over M^2."""
    H = {k: (.5, x) for k, x in charges.items()}; quark = {"Q": (1/6, 5, 1, 0), "u+": (2/3, -6, 0, 1), "d+": (-1/3, -7, 0, 1)}                                  # hypercharge, flux charge, weak doublet, right-handed
    lepton = {"L": (-.5, 6, 1, 0), "e": (1, 6, 0, 0), "N": (0, 0, 0, 0), "L+": (.5, -6, 1, 1), "e+": (-1, -6, 0, 1), "N+": (0, 0, 0, 1)}; steps = sorted({abs(x-y) for x, y in combinations(charges.values(), 2)}-{0}); need, front = {0: 0}, {0}
    for n in range(1, 9): front = {q+s*t for q in front for t in steps for s in (1, -1)}-set(need); need |= {q: n for q in front}
    rows = []
    for q in combinations_with_replacement(quark, 3):
        for l in lepton:
            w = [quark[x] for x in q]+[lepton[l]]; Y, X, T, R = (sum(z) for z in zip(*w))
            if abs(Y) < 1e-9 and T % 2 == 0: rows.append(("".join(q)+" "+l, 6+R % 2, X))                      # an odd number of right-handed fields costs a derivative
            for k, (y, x) in H.items():
                for sg in (1, -1):
                    if abs(Y+sg*y) < 1e-9 and T % 2 == 1 and R % 2 == 0: rows.append((f"{''.join(q)} {l} H{k}{'' if sg > 0 else '+'}", 7, X+sg*x))
    assert all(x for *_, x in rows)                       # flux symmetry alone forbids all of them
    year = 3.156e7/6.582e-25; out = [dict(operator=o, dimension=d, charge=abs(x), insertions=need[round(x)], lifetime_years=float(1/(.938**5*((v/M)**(d-6)*link**need[round(x)]/M**2)**2)/year)) for o, d, x in rows]
    best = min(out, key=lambda z: z["lifetime_years"]); no_n = min((z for z in out if "N" not in z["operator"]), key=lambda z: z["lifetime_years"]); hist = {}
    for z in out: hist.setdefault(f"dimension {z['dimension']}", {}).setdefault(str(z["insertions"]), []).append(z["operator"])
    return dict(operators=len(out), link_over_M2=link, fewest_insertions=min(z["insertions"] for z in out), shortest=best, shortest_without_N=no_n, by_insertions={k: {n: len(z) for n, z in x.items()} for k, x in hist.items()}, dimension_6={z["operator"]: [z["charge"], z["insertions"]] for z in out if z["dimension"] == 6}, limit_years=2.4e34)

# ================================================ spectrum of the raw quadratic action on a lattice
class Lattice:
    """W_x, W_y on links, W_0 and W_i on sites, field strength on plaquettes. Symmetric gauge, so a reflection carries no phase. Nothing is used about the constraint: W_0 is eliminated numerically."""
    def __init__(self, bundle, n, T):
        self.M, al, be, self.eta = bundle; self.nx, self.ny = 4*n, 5*n; self.L = np.sqrt(24*np.pi/T), np.sqrt(24*np.pi*T); self.a = self.L[0]/self.nx, self.L[1]/self.ny; self.b = self.M/12; self.chi = (-1)**round(2*al), (-1)**round(2*be); self.N = self.nx*self.ny
    def at(self, i, j, di=0., dj=0.):
        """Index and phase of the value at site (i, j) plus an offset, from the cell copy."""
        m, i0 = divmod(i, self.nx); n, j0 = divmod(j, self.ny); x, y0 = (i+di)*self.a[0], (j0+dj)*self.a[1]
        return i0*self.ny+j0, self.chi[0]**(m % 2)*self.chi[1]**(n % 2)*np.exp(.5j*self.b*(m*self.L[0]*y0-n*self.L[1]*x))
    def move(self, i, j, axis, step):                      # transport of the value at (i, j)+step along an axis back to (i, j)
        return np.exp(.5j*self.b*(j*self.a[1]*step*self.a[0] if axis == 0 else -i*self.a[0]*step*self.a[1]))
    def matrices(self):
        N, (ax, ay) = self.N, self.a; G, F, X, Y = (np.zeros(s, complex) for s in ((2*N, N), (N, 2*N), (N, 2*N), (N, 2*N))); e = [(1, 0), (0, 1)]
        for i, j in product(range(self.nx), range(self.ny)):
            s = i*self.ny+j
            for d in (0, 1):                               # covariant gradient at the middle of each link
                mi, mj = i+.5*e[d][0], j+.5*e[d][1]; h = self.a[d]
                q, p = self.at(i+e[d][0], j+e[d][1]); G[d*N+s, q] += p*self.move(mi, mj, d, .5)/h; G[d*N+s, s] -= self.move(mi, mj, d, -.5)/h
            c = i+.5, j+.5
            for t in (0, 1):
                q, p = self.at(i+t, j, 0, .5); v = p*self.move(*c, 0, t-.5); F[s, N+q] += (2*t-1)*v/ax; Y[s, N+q] += v/2
                q, p = self.at(i, j+t, .5, 0); v = p*self.move(*c, 1, t-.5); F[s, q] -= (2*t-1)*v/ay; X[s, q] += v/2
        return G, F, X, Y
    def even(self, parity, links):
        """Orthonormal basis of fields with f(-r) = parity f(r)."""
        N = self.N; rows = []
        for d in ((0, 1) if links else (None,)):
            for i, j in product(range(self.nx), range(self.ny)):
                s = i*self.ny+j; o = (0, 0) if d is None else (.5*(d == 0), .5*(d == 1)); q, p = self.at(-i-(d == 0), -j-(d == 1), *o)          # f(-r) = p f_q
                if q < s: continue
                v = np.zeros((2 if links else 1)*N, complex); k = (d or 0)*N
                if q == s:
                    if abs(p-parity) > 1e-9: continue
                    v[k+s] = 1
                else: v[k+s], v[k+q] = 1, parity/p; v /= np.sqrt(2)
                rows.append(v)
        return np.array(rows).T
    def solve(self, m2, moment=1., sign=1, top=60):
        """Internal scalars, four-vectors, smallest eigenvalue of the kinetic matrix, and the density of the massless level at the fixed points. moment = 1 is a total magnetic moment 2."""
        N, b = self.N, self.b; G, F, X, Y = self.matrices(); E, O = self.even(sign*self.eta, True), self.even(-sign*self.eta, False); g = E.conj().T@G@O
        cross = X.conj().T@Y; V = F.conj().T@F+m2*np.eye(2*N)+moment*1j*b*(cross-cross.conj().T); V = E.conj().T@V@E; lap = g.conj().T@g; K = np.eye(E.shape[1])-g@np.linalg.solve(lap+m2*np.eye(O.shape[1]), g.conj().T)
        V, K = (V+V.conj().T)/2, (K+K.conj().T)/2; kmin = float(np.linalg.eigvalsh(K)[0]); vec = np.linalg.eigvalsh(lap)+m2
        if kmin <= 0: return None, vec, kmin, None, None
        w, U = eigh(V, K, subset_by_index=[0, top-1]); U = E@U; low = U[:, w < b]; low = low/np.linalg.norm(low, axis=0) if low.size else low; low = np.linalg.qr(low)[0] if low.size else low; dens = {}
        for name, (px, py) in {"(0,0)": (0, 0), "(1/2,0)": (1, 0), "(0,1/2)": (0, 1), "(1/2,1/2)": (1, 1)}.items():
            i, j = px*self.nx//2, py*self.ny//2; val = []
            for d in (0, 1):
                t = 0
                for st in (0, -1): q, p = self.at(i+st*(d == 0), j+st*(d == 1), .5*(d == 0), .5*(d == 1)); t = t+p*self.move(i, j, d, st+.5)*low[d*N+q]/2
                val.append(t)
            dens[name] = [float(N*np.sum(abs(val[0]+s*1j*val[1])**2)/2) for s in (1, -1)]
        self.side = [float(sum(v[i] for v in dens.values())) for i in (0, 1)]                  # |W_x + i W_y|^2 and |W_x - i W_y|^2 of the massless level
        return w, vec, kmin, dens, float(np.max(np.linalg.norm(G.conj().T@low, axis=0)/np.sqrt(b))) if low.size else None


def count(M, al, be, eta):
    """Lowest-level sections with parity eta: (M + eta sum of fixed-point signs)/2."""
    return (M+eta*sum((-1)**round(2*al*p+2*be*q+M*p*q) for p, q in product((0, 1), repeat=2))//2)//2 if M % 2 == 0 else (M+eta*sum((-1)**round(2*al*p+2*be*q+M*p*q) for p, q in product((0, 1), repeat=2))/2)/2


def spectrum(bundle, T, points, sizes=(4, 6, 8)):
    """V2 for one doublet. Masses extrapolated in the lattice spacing against aligned 2nb, anti-aligned (2n+4)b, four-vectors (2n+2)b."""
    M, al, be, eta = bundle; b = M/12; N = lambda s: int(round(count(M, al, be, s))); runs = [Lattice(bundle, n, T).solve(b) for n in sizes]; x = 1/np.array(sizes, float)**2; fit = lambda y: float(np.polyfit(x, y, 2)[-1])
    aligned, anti = [N(eta), N(-eta), N(eta)], N(eta); groups = [aligned[0], aligned[1], aligned[2]+anti]; want = [0., 2*b, 4*b]; got, k = [], 0; spread = 0.
    for g in groups: y = np.array([[r[0][k:k+g].min(), r[0][k:k+g].max()] for r in runs]); e = [fit(y[:, 0]), fit(y[:, 1])]; got.append(e); k += g
    gap = [r[0][k]/b for r in runs]; vec, kv = [], 0
    for n, g in enumerate((N(-eta), N(eta))): y = np.array([[r[1][kv:kv+g].min(), r[1][kv:kv+g].max()] for r in runs]); vec.append([fit(y[:, 0]), fit(y[:, 1])]); kv += g
    err = max(abs(e-w)/b for es, w in zip(got, want) for e in es); verr = max(abs(e-(2*n+2)*b)/b for n, es in enumerate(vec) for e in es); d = {}
    for p in points: y = np.array([r[3][p] for r in runs]); d[p] = fit(y[:, 1])              # W_y = +i W_x shows up in |W_x - i W_y|^2
    ref = {p: float(np.sum(np.asarray(v)**2)) for p, v in points.items()}; derr = max(abs(d[p]-ref[p]) for p in points)/max(ref.values())
    return dict(field_b=b, multiplicity=dict(aligned=aligned, anti_aligned_lowest=anti, four_vector=[N(-eta), N(eta)]), scalars_over_b=[[e/b for e in es] for es in got], next_scalar_over_b=gap, vectors_over_b=[[e/b for e in es] for es in vec], error_over_b=float(max(err, verr)), kinetic_min=[r[2] for r in runs], divergence_of_massless_level=[r[4] for r in runs], density_at_points=d, density_P305=ref, density_error=float(derr))


def controls(bundle, T, n=4):
    """Wrong orbifold sign, moment 1, and P305's negative bulk mass squared put on a vector."""
    L = Lattice(bundle, n, T); b = L.b; right, wrong, one = L.solve(b), L.solve(b, sign=-1), L.solve(b, moment=0.); bad = L.solve(-b)
    L.solve(b); keep = L.side; rev = L.solve(b, moment=-1.); flip = L.side; phase = L.move(.5, 0, 1, 1)/L.move(-.5, 0, 1, 1)*L.move(0, -.5, 0, 1)/L.move(0, .5, 0, 1); assert np.angle(phase) < 0 and np.isclose(np.angle(phase), -L.b*L.a[0]*L.a[1])          # [D_x, D_y] = -i b
    share = {"moment_2": keep[1]/sum(keep), "moment_2_reversed_sign": flip[1]/sum(flip)}; assert share["moment_2"] > .99 and share["moment_2_reversed_sign"] < .2 and rev[0][0] > .5*b, share          # reversed sign: the other component, no massless level. D.W = 0 fails there, so about 8% of the first component mixes in at every spacing
    low = lambda r: int(np.sum(r[0] < .5*b)); k = low(right); return dict(aligned_share_of_lowest_level=share, reversed_sign_lowest_over_b=float(rev[0][0]/b), massless_modes=k, massless_modes_wrong_sign=low(wrong), moment_1_lowest_over_b=float(one[0][0]/b), moment_1_second_level_over_b=float((one[0][k]-one[0][0])/b), moment_2_second_level_over_b=float((right[0][k]-right[0][0])/b), kinetic_min_for_negative_mass_squared=bad[2])
