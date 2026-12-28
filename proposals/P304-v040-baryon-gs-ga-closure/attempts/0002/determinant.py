"""Finite-volume electric + magnetic pion–Proca loop with exact frequency dependence."""
from functools import lru_cache
from math import pi, sqrt, fsum

import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import eigh
from scipy.optimize import brentq
from scipy.special import spherical_jn

from rotor import FP, old

MV = old.M_V_U


def gram(a, w, b):
    return a.T @ (w[:, None]*b)


@lru_cache(None)
def mesh(R, cells):
    knots = np.linspace(0, R, cells+1)
    pol = BSpline(np.r_[[0.]*3, knots, [R]*3], np.eye(cells+3)[:, :-1], 3)
    t, w = np.polynomial.legendre.leggauss(12)
    r = (knots[:-1, None] + R*(1+t)/(2*cells)).ravel()
    w = r**2 * np.tile(w*R/(2*cells), cells)
    return r, w, pol(r), pol(r, 1)


@lru_cache(None)
def roots(K, count, poloidal):
    def boundary(x):
        f = spherical_jn(K, x)
        return f+x*spherical_jn(K, x, True) if poloidal else f
    out = []
    left = max(K, .01)
    while len(out) < count:
        right = left + pi/3
        if boundary(left)*boundary(right) < 0:
            out.append(brentq(boundary, left, right))
        left = right
    return np.array(out)


def local(r, p, mesons, K, magnetic):
    F, g, rw, _ = p["sol_fn"](r)
    s, c = np.sin(F), np.cos(F)
    a0 = mesons["a"]
    za, m, b8 = mesons["ell"]*a0, a0/FP**2, mesons["beta"]*a0*a0/FP**2
    Z = 1+za*(c-1)
    k = K*(K+1)
    # Realize the three invariant angular moments exactly in an orthonormal frame.
    hp, hm = ((-sqrt(k)+sign*sqrt(max(0, k-2)))/2 for sign in (1,-1))
    f = s/r
    def forms(y):
        a,b,da,db = y
        # a*Y is radial. b*grad(Y)/sqrt(k) is polar or rotated by 90 degrees.
        q2 = a*a + b*b
        if magnetic:
            assert a == da == 0
        x, y = (sqrt(k)*a-c*b)/r, (c*a+hp*b)/r
        z = (c*a+hm*b)/r
        # Rows of P: (da,db,0),(x,y,0),(0,0,z); magnetic rotates tangent columns.
        W0 = da*da+db*db - g*g*b*b
        Wt = x*x+y*y+z*z - f*f*(2*a*a+b*b)
        W = W0+Wt
        trG = g*g+2*f*f
        if magnetic:
            trA = 0.
            trA2 = 2*(g*x+f*db)**2+2*f*f*(y-z)**2
            det2 = g*y*z-f*x*db
        else:
            trA = 2*(g*da+f*(y+z))
            trA2 = 4*(g*da)**2+4*f*f*(y*y+z*z)+2*(g*x+f*db)**2
            det2 = g*y*z + f*(da*(y+z)-x*db)
        pion = Z*W-za*s*a*trA-.5*za*c*q2*trG+(m+b8*c)*c*q2-b8*(s*a)**2
        skyrme = old.K4*(trG*W-g*g*W0-f*f*Wt+.5*(trA**2-trA2))
        vector = -old.G_W*rw*(det2-q2*g*f*f)/(r*pi**2)
        return pion+skyrme+vector

    return forms, Z, g, f, c, s, m+b8


def sector(p, mp, R, cells, K, magnetic, nv, static=False):
    r, w, spl, derivative = mesh(R, cells)
    form, Z, g, f, c, s, mpi2 = local(r,p,mp,K,magnetic)
    k = K*(K+1)
    n = spl.shape[1]
    if magnetic or K == 0:
        zero = np.zeros_like(spl[:,1:])
        jets = [zero, spl[:,1:], zero, derivative[:,1:]]
        if not magnetic:
            jets = [jets[1],zero,jets[3],zero]
        active = [1,3] if magnetic else [0,2]
    else:
        if K == 1:
            P = np.eye(2*n)[:, [0, *range(2,n), *range(n+2,2*n)]]
            P[1,0] = 1.
            P[n:n+2,0] = -sqrt(2)
        else:
            P = np.eye(2*n)[:, [*range(1,n), *range(n+1,2*n)]]
        jets = [spl@P[:n], spl@P[n:], derivative@P[:n], derivative@P[n:]]
        active = range(4)
    a,b,da,db = jets
    M0 = gram(a,w,a)+gram(b,w,b)
    M = gram(a,w*(Z+2*old.K4*f*f),a)+gram(b,w*(Z+old.K4*(g*g+f*f)),b)
    # Compare to the vacuum in the regular basis: the sign of a reverses at F(0)=0.
    H0 = (gram(da,w,da)+gram(db,w,db)+mpi2*M0
          +gram(a,w*(k+2)/r**2,a)+gram(b,w*k/r**2,b))
    cross = gram(a,w*(2*sqrt(k))/r**2,b)
    H0 += cross + cross.T
    unit = np.eye(4)
    H = np.zeros_like(M)
    singles = {i: form(unit[i]) for i in active}
    for i in active:
        H += gram(jets[i],w*singles[i],jets[i])
        for j in active:
            if j >= i:
                continue
            coeff = (form(unit[i]+unit[j])-singles[i]-singles[j])/2
            h = gram(jets[i],w*coeff,jets[j])
            H += h+h.T

    if static:
        return H, M

    # Conducting box. Dirichlet temporal modes and corresponding longitudinal modes.
    scale = old.G_W/(2*pi**2)
    jr, jt = scale*(f*f)[:,None]*a, scale*(g*f)[:,None]*b
    t = roots(K,nv,False)/R
    e = spherical_jn(K,np.outer(r,t))
    enorm = np.sqrt(np.diag(gram(e,w,e)))
    e /= enorm
    assert np.max(abs(gram(e,w,e)-np.eye(nv))) < 1e-9
    A = t*t+MV**2
    if magnetic:
        U = gram(e,w,jt)
    else:
        B = -scale*((f*f)[:,None]*da + (g*f/r)[:,None]*(2*c[:,None]*a-sqrt(k)*b))
        charge = gram(e,w,B)
        de = t*spherical_jn(K,np.outer(r,t),True)/enorm
        by_parts = gram(de,w,jr)+sqrt(k)*gram(e,w/r,jt)
        assert np.linalg.norm(charge-by_parts) < 1e-8*np.linalg.norm(charge)
        H += gram(charge,1/A,charge)
        U = (MV/t/np.sqrt(A))[:,None]*charge
        if K:
            pol = roots(K,nv,True)/R
            x = np.outer(r,pol)
            radial = sqrt(k)*spherical_jn(K,x)/x
            tang = spherical_jn(K,x)/x+spherical_jn(K,x,True)
            norm = gram(radial,w,radial)+gram(tang,w,tang)
            d = np.sqrt(np.diag(norm))
            assert np.max(abs(norm/np.outer(d,d)-np.eye(nv))) < 1.e-9
            U = np.vstack([U, (gram(radial,w,jr)+gram(tang,w,jt))/d[:,None]])
            A = np.r_[A,pol**2+MV**2]

    kinetic = M + gram(U,1/A,U)
    vals, modes = eigh(H,kinetic)
    collective = {}
    if K == 1:
        analytic = b.T@(w*s) if magnetic else a.T@(w*g)+sqrt(2)*(b.T@(w*f))
        q = np.linalg.solve(M0, analytic)
        overlap = abs(q@kinetic@modes[:,0])/sqrt(q@kinetic@q)
        assert overlap > .999
        # Remove only the finite-grid restoring force of this collective coordinate.
        h = kinetic@modes[:,0]
        H -= vals[0]*np.outer(h,h)
        collective = dict(pinning=vals[0], overlap=overlap)
    else:
        assert vals[0] > 0

    # Full rational Proca response at arbitrary Euclidean frequency.
    C = np.linalg.inv(np.linalg.cholesky(M))
    U = U@C.T
    H = C@H@C.T
    mix = np.sqrt(A)[:,None]*U
    pencil = np.block([[H+U.T@U,-mix.T], [-mix, np.diag(A)]])
    spectrum = np.linalg.eigvalsh(pencil)
    if K == 1:
        assert abs(spectrum[0]) < 1e-7
        spectrum = spectrum[1:]
    free = eigh(H0,M0,eigvals_only=True)
    assert spectrum[0] > 0 and free[0] > mpi2
    net = fsum([*np.sqrt(spectrum), *-np.sqrt(A), *-np.sqrt(free)])
    # Independent log determinant on the imaginary axis, including the zero factor.
    for u in (1., 16., 256.):
        frozen = H+u*np.eye(len(H))
        sign, exact = np.linalg.slogdet(frozen+gram(U,u/(A+u),U))
        direct = fsum([*np.log(spectrum+u), *-np.log(A+u), np.log(u) if K==1 else 0])
        assert sign > 0 and abs(exact-direct) < 1e-8
        if K == 1 and u == 16.:
            # Deleting all velocity response gives a lower bound, whereas
            # extrapolating the low-frequency inertia gives an upper bound.
            sf, low = np.linalg.slogdet(frozen)
            sl, high = np.linalg.slogdet(frozen+gram(U,u/A,U))
            assert sf > 0 and sl > 0 and min(exact-low, high-exact) > 1e-6
            collective.update(logdet_velocity_deleted_deficit=exact-low,
                              logdet_low_frequency_excess=high-exact)
    return dict(K=K, sector="magnetic" if magnetic else "electric",
                modes=len(free), proca=len(A), **collective, floor=free[0],
                lowest_sq=spectrum[0], logdet_integral_MeV=net*(2*K+1)*FP/2)


def tail(p, mp, R, cells, magnetic, K):
    """At fixed pion mesh, H_local is exactly quadratic in sqrt(K(K+1)) for K>=2."""
    ts = np.array([sqrt(j*(j+1))-sqrt(K*(K+1)) for j in (K, K+5, K+12)])
    mats = [sector(p, mp, R, cells, j, magnetic, 0, static=True)
            for j in (K, K+5, K+12)]
    h = np.array([mat[0] for mat in mats])
    h0, h1, h2 = np.einsum("ij,jkl->ikl", np.linalg.inv(np.vander(ts,3,increasing=True)), h)
    test, _ = sector(p, mp, R, cells, K+18, magnetic, 0, static=True)
    dt = sqrt((K+18)*(K+19))-sqrt(K*(K+1))
    assert np.linalg.norm(test-h0-dt*h1-dt*dt*h2) < 1.e-11*np.linalg.norm(test)
    return [eigh(m, mats[0][1],eigvals_only=True)[0] for m in (h0,h1,h2)]


def regulated(p, mp):
    """Evaluate the vacuum-subtracted spectrum, varying all regulator scales."""
    rows = []
    for R, n, nv in ((5., 50, 100), (6., 60, 120), (6., 90, 180)):
        sectors = [sector(p,mp,R,n,k,mag,nv)
                   for k in range(7) for mag in range(1+(k > 0))]
        coeff = {name: tail(p,mp,R,n,i,7) for i,name in enumerate(("electric","magnetic"))}
        assert min(min(v) for v in coeff.values()) > .01
        sums = {str(h): fsum(x["logdet_integral_MeV"] for x in sectors if x["K"] <= h)
                for h in (2,4,6)}
        r,w,_,_ = mesh(R,n)
        F,g = p["sol_fn"](r)[:2]
        c6 = 4*pi*FP*fsum(w*(g*g+2*(np.sin(F)/r)**2)**3)
        rows.append(dict(radius=R,cells=n,vector_roots=nv,sectors=sectors,
                         tail_floors=coeff,raw_loop_MeV_through_K=sums, C6_MeV=c6))
    coarse, fine = rows[-2:]
    for j in (1,2):
        assert abs(fine["sectors"][j]["pinning"]) < .2*abs(coarse["sectors"][j]["pinning"])
        small = rows[0]["sectors"][j]
        large = coarse["sectors"][j]
        motion = small["lowest_sq"]-large["lowest_sq"]
        assert motion > .1 and abs(motion-(small["floor"]-large["floor"])) < .02
    for a,b in zip(coarse["sectors"],fine["sectors"]):
        assert abs(a["lowest_sq"]-b["lowest_sq"]) < .0001
    assert abs(coarse["C6_MeV"]/fine["C6_MeV"]-1) < 1e-6
    # Two regulators can be matched on *one* background, yet allow arbitrary finite parts.
    ca, cb = coarse["C6_MeV"], fine["C6_MeV"]
    x, y = coarse["raw_loop_MeV_through_K"]["6"],fine["raw_loop_MeV_through_K"]["6"]
    assert abs(x-y) > 1000 and abs(y-fine["raw_loop_MeV_through_K"]["4"]) > 1000
    def rematch(h):
        new = (x-y+h*ca)/cb
        assert abs((x+h*ca)-(y+new*cb)) < 1e-7
        return new
    assert ca > 0 and rematch(0.) != rematch(.0001)
    return dict(grids=rows,raw_radial_drift_MeV=y-x,
                raw_angular_drift_MeV=y-fine["raw_loop_MeV_through_K"]["4"],
                fine_h_matching_coarse_zero=rematch(0.),
                fine_h_matching_coarse_1e_minus4=rematch(.0001),
                finite_ambiguity_MeV_at_1e_minus4=.0001*ca)
