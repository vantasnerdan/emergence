"""3D Galerkin Hessian and linear Proca response on the K=1 electric sector."""
import math

import cupy as cp
import numpy as np
from scipy.interpolate import BSpline

from rotor import old, FP

PI = math.pi
MV = old.M_V_U


def basis(radius, cells):
    """Cubic B-spline Galerkin space. Dirichlet at the outer wall."""
    edges = np.linspace(0, radius, cells+1)
    z, w = np.polynomial.legendre.leggauss(6)
    x = (edges[:-1, None] + (z+1)*radius/(2*cells)).ravel()
    weight = np.tile(w * radius/(2*cells), cells)
    knots = np.r_[[0.]*3, edges, [radius]*3]
    f = BSpline(knots, np.eye(cells+3)[:, :-1], 3)
    return x, *(cp.asarray(y) for y in (x, weight*x*x, f(x), f(x, 1)))


def tr(a):
    return cp.trace(a, axis1=-2, axis2=-1)


def transpose(a):
    return a.swapaxes(-1, -2)


def angular(p, direction, x, rr, mp):
    """Evaluate on a spherical product grid in R³, retaining Cartesian gradients.

    Four local variables (a,b,a',b') span a tangent vector and its radial
    derivative. Polarization gives the 4x4 local weak forms at each radius.
    """
    k4, gw = old.K4, old.G_W
    z, w = np.polynomial.legendre.leggauss(4)
    phi = np.arange(8)*PI/4
    z, phi = np.broadcast_arrays(z[:, None], phi)
    t = np.sqrt(1-z*z)
    n = cp.asarray(np.stack([t*np.cos(phi), t*np.sin(phi), z], axis=-1).reshape(-1,3))
    ew = cp.asarray(direction, dtype=float)
    ew /= cp.linalg.norm(ew)
    u = n@ew
    tangent = ew-u[:, None]*n
    weights = cp.asarray(np.repeat(w/16, 8))
    nn = n[..., None]*n[:, None, :]
    tn = tangent[..., None]*n[:, None, :]
    tang = cp.eye(3)-nn
    F, g, rw, _ = (cp.asarray(y)[:, None] for y in p["sol_fn"](x))
    r = rr[:, None]
    c, s = cp.cos(F), cp.sin(F)
    v = s/r
    L = g[..., None, None]*nn + v[..., None, None]*tang
    G = L @ L
    trG = tr(G)
    cof = v[..., None, None]**2*nn + (g*v)[..., None, None]*tang
    if mp is None:
        za, m, b8 = 0., old.M_PI_U**2, 0.
    else:
        za = mp["ell"]*mp["a"]
        m, b8 = mp["a"]/FP**2, mp["beta"]*mp["a"]**2/FP**2
    Z = 1+za*(c-1)

    def forms(y):
        a, b, da, db = y
        q = a*u[:, None]*n + b*tangent
        q2 = cp.sum(q*q, axis=-1)
        dq = (da*u[:, None, None]*nn + db*transpose(tn)
              + ((a-c*b)/r)[..., None, None]*tn
              + ((c*a-b)/r*u)[..., None, None]*tang)
        # L and dq carry spatial rows and tangent-space columns.
        lq = L @ q[..., None]
        W = dq@transpose(dq) + lq@transpose(lq) - q2[...,None,None]*G
        dG = dq@L + L@transpose(dq)
        e2 = (Z*tr(W) - za*s*a*u*tr(dG) - .5*za*c*q2*trG
              + (m+b8*c)*c*q2-b8*(s*a*u)**2)
        e4 = k4*(trG*tr(W)-tr(G@W)+.5*(tr(dG)**2-tr(dG@dG)))
        kinetic = Z*q2+k4*(trG*q2-tr(transpose(lq)@lq))
        # Determinant Hessian, including geodesic acceleration of the frame.
        cof_dq = cp.cross(cp.roll(dq, -1, axis=-2), cp.roll(dq, -2, axis=-2))
        d2B = -(tr(transpose(cof_dq)@L)-q2*g*v**2)/PI**2
        dB = -tr(transpose(cof)@dq)/(2*PI**2)
        # Angular factor <u²> = 1/3, project density perturbation onto u.
        return cp.stack([e2, e4, gw*rw/r*d2B, kinetic, q2+0*r, 3*u*dB]) @ weights

    unit = np.eye(4)
    single = cp.stack([forms(y) for y in unit])
    h = cp.empty((5,4,4,len(x)))
    for i in range(4):
        h[:,i,i] = single[i,:5]
        for j in range(i):
            cross = (forms(unit[i]+unit[j])-single[i]-single[j])/2
            h[:,i,j] = h[:,j,i] = cross[:5]
    return h, single[:,5], g.ravel(), v.ravel()


def gram(a, w, b):
    return a.T@(w[:, None]*b)


def projective_solve(H, M, excluded=None):
    """Whiten the kinetic metric before removing a collective direction."""
    C = cp.linalg.inv(cp.linalg.cholesky(M))
    A = C @ H @ C.T
    if excluded is not None:
        z = C @ excluded
        P = cp.linalg.qr(z[:,None], mode="complete")[0][:,1:]
        A = P.T @ A @ P
    y, V = cp.linalg.eigh((A+A.T)/2)
    return y, C.T@V[:,0] if excluded is None else None


def run(p, radius, cells, direction, mp=None):
    x, r, w, spline, deriv = basis(radius, cells)
    local, density, g, v = angular(p, direction, x, r, mp)
    # a(0)=-b(0), a'(0)=b'(0)=0 for a continuous Cartesian vector at F=pi.
    # Last basis function was already removed at the box wall.
    n = cells+2
    U = cp.eye(2*n)[:, [0, *range(2,n), *range(n+2,2*n)]]
    U[1,0] = 1.
    U[n:n+2,0] = -1.
    da, db = U[:n], U[n:]
    jets = (spline@da, spline@db, deriv@da, deriv@db)
    a, b = jets[:2]
    H2, H4, back, kin, M = [
        sum(gram(jets[i], w*form[i,j], jets[j]) for i in range(4) for j in range(4))
        for form in local
    ]

    def inverse_proca(ell, current):
        # Return A_l^-1 current in the same box, regular at the origin.
        f = spline[:, int(ell>0):]
        df = deriv[:, int(ell>0):]
        op = gram(df,w,df)+gram(f,w*(MV**2+ell*(ell+1)/r**2),f)
        return f @ cp.linalg.solve(op, gram(f, w, current))

    # J = j_r u n + j_t (e-u n), decomposed into orthogonal l=0,2 vectors.
    # Gauss and spatial vector response through first order in frequency².
    scale = old.G_W/(2*PI**2)
    jr, jt = scale*(v*v)[:,None]*a, scale*(g*v)[:,None]*b
    j0, j2 = (jr+2*jt)/3, jr-jt
    charge = old.G_W*sum(d[:,None]*z for d,z in zip(density,jets,strict=True))
    potential = inverse_proca(1,charge)
    screening = gram(charge, w/3, potential)
    drag = (gram(j0,w,inverse_proca(0,j0)) + gram(j2,2*w/9,inverse_proca(2,j2))
            - gram(potential,w/3,potential))

    H = H2+H4+back+screening
    K = kin+drag
    trunc, neg = projective_solve(H2, M)
    full, low = projective_solve(H, K)
    shift = gram(a,w/3,g[:,None]) + gram(b,2*w/3,v[:,None])
    translation = cp.linalg.solve(M, shift.ravel())
    gram_t = translation@K@translation
    overlap = abs(low@K@translation)/cp.sqrt(gram_t)
    proj, _ = projective_solve(H, K, K@translation)
    frozen, _ = projective_solve(H-screening, K)
    return dict(radius=radius, cells=cells, direction=direction, angular_nodes=32,
                radial_nodes=len(x), basis=H.shape[0], truncated=float(trunc[0]),
                frozen_omega=float(frozen[0]), full_low=float(full[0]),
                overlap_translation=float(overlap), projected_low=float(proj[0]),
                translation_norm=float(4*PI*gram_t), kinetic_min=float(cp.linalg.eigvalsh(K)[0]),
                threshold=old.M_PI_U**2, free_s_wave_floor=old.M_PI_U**2+(PI/radius)**2,
                former_negative_rayleigh=float((neg@H@neg)/(neg@K@neg)),
                restoration=[float(neg@y@neg) for y in (H2,H4,back,screening)])


def overlap(modes):
    """Recompute the 5D even light-vector profiles in the normalization of P298."""
    from scipy.integrate import cumulative_simpson
    from scipy.linalg import eigh_tridiagonal
    from frontier_inputs import S_STAR, U_MEV

    z = np.linspace(-S_STAR,S_STAR,4801)
    dz = z[1]-z[0]
    a2 = np.cosh(2.5*(z[1:]+z[:-1])/2)**.8
    ev, mode = eigh_tridiagonal((a2[:-1]+a2[1:])/dz**2,-a2[1:-1]/dz**2,
                                select="i", select_range=(0,2*modes-2))
    rho = mode[:,::2]/math.sqrt(dz)
    rho *= np.sign(rho[len(rho)//2])
    dv = np.cosh(2.5*z)**(-.8)
    v = cumulative_simpson(dv, x=z, initial=0.)
    V = v[-1]/2
    h = v[1:-1]/(2*V)
    hp = dv[1:-1]/(2*V)
    g5 = U_MEV/FP*math.sqrt(2/V)
    gw = 1.5*g5*dz*((6*h*(1-h)*hp)@rho)
    masses = np.sqrt(ev[::2])*U_MEV/FP
    assert abs(U_MEV*math.sqrt(ev[0])-775.26) < .002
    assert abs(gw[0]-old.G_W) < .0001
    gw[0], masses[0] = old.G_W, MV
    # T=diag(1,1,0)/2, D=diag(1,1,-2). CS descent with Tr(D T²)=1/2
    # yields d(psi_i psi_j)/ds and integration by parts gives -h' psi_i psi_j.
    # D commutes with the light connection, so the shifted-curvature
    # commutator contains no new gradient of the diagonal eta.
    cs = 3*g5*g5/(4*PI**2)*dz*(rho.T@(hp[:,None]*rho))
    return gw, masses, cs


def eta(p, mp, I1, cells, modes=1):
    # Normalizable light U(2) vectors and the diagonal octet Goldstone.
    # Both unknowns are l=1. All pion translation and isorotation zero modes
    # have exactly zero trace against diag(1,1,-2), so project by flavor.
    gw, masses, cs = overlap(modes)
    x, r, w, f, df = basis(7,cells)
    F, g, rw, rw_p = (cp.asarray(y) for y in p["sol_fn"](x))
    wp = (rw_p-rw/r)/r
    c, s = cp.cos(F), cp.sin(F)
    G = g*g+2*(s/r)**2
    # Add only higher temporal modes at frozen F. The first potential is
    # already in the self-consistent P289 BVP. No second monopole term.
    derivatives = [wp]
    B = -g*s*s/(2*PI**2*r*r)
    for i in range(1,modes):
        A0 = gram(df,w,df)+masses[i]**2*gram(f,w,f)
        derivatives.append(df@cp.linalg.solve(A0,gw[i]*((w*B)@f)))
    f, df = f[:,1:], df[:,1:]
    a, xs, ell, beta = mp["a"], 2*mp["b"]-mp["a"], mp["ell"], mp["beta"]
    Z = 1 + ell*a*(c-1)+2*(1+ell*(xs-a))
    mass = (a*c+2*xs+beta*(a*a*cp.cos(2*F)+2*xs*xs))/FP**2-.5*ell*a*c*G
    side = gram(f, -w*ell*a*g*s, df)
    H = gram(df,w*Z,df)+gram(f,w*(2*Z/r**2+mass),f)+side+side.T
    n = f.shape[1]
    V = cp.zeros((modes*n,modes*n))
    for j, mass_j in enumerate(masses):
        sl = slice(n*j,n*(j+1))
        V[sl,sl] = 2*(gram(df,w,df)+gram(f,w*(2/r**2+mass_j**2),f))
    mix = cp.hstack([gram(f,-w*sum(cs[i,j]*d for i,d in enumerate(derivatives))/r,f)
                     for j in range(modes)])
    # Sources for dimensionless delta/f_pi² and Omega/f_pi.
    jd = ((w*(.5*ell*FP**2*G*s-s*(1+2*beta*a*c)-2*ell*FP**2*s/r**2))@f
          -(w*ell*FP**2*c*g)@df)
    jo = cp.concatenate([(-2*w*gv*r*B)@f for gv in gw])
    base = cp.linalg.solve(V,jo)
    schur = H-mix@cp.linalg.solve(V,mix.T)
    source = -mix@base
    h = -cp.linalg.solve(schur,source)
    # Independent simultaneous uneliminated check with toroidal vector.
    A = cp.vstack([cp.hstack([H,mix]),cp.hstack([mix.T,V])])
    sol = -cp.linalg.solve(A,cp.concatenate([cp.zeros_like(jd),jo]))
    assert float(cp.max(cp.abs(sol[:len(jd)]-h))) < 1.e-10
    y = sol[len(jd):]
    assert float(cp.linalg.eigvalsh(A)[0]) > 0
    norm = 4*PI/3
    I1_eff = I1 - norm*float(jo@y + jo[:n]@base[:n])/FP
    C = -norm*float(jd@h)/FP**2
    # Polarize minimized energies, switching only the linear Omega source.
    # Keep the delta deformation, toroidal self response and Schur curvature.
    def odd_response(omega):
        def correction(sign):
            j = jd + sign*omega*source
            return -.5*float(j@cp.linalg.solve(schur,j))
        return norm*(correction(-1)-correction(1))/(2*FP**2)
    removed = odd_response(0.)
    assert removed == 0 and abs(C) > 1.e-12 and abs(odd_response(1.)/C-1) < 1.e-10
    return dict(cells=cells, cs=cs.tolist(), gw=gw.tolist(), mass_fpi=masses.tolist(),
                delta_energy_cross_MeV_inv2=-C,
                C_MeV_inv2=C, I1_effective_MeV_inv=I1_eff,
                C_over_I1_MeV_inv=C/I1_eff, above_target=C/I1_eff>9.42e-5,
                J_Omega_off=removed, max_h=float(cp.max(cp.abs(f@h))))


def check(bare, relaxed, mp, I1):
    rows = [run(bare,5,100,[0,0,1]), run(bare,7,100,[1,2,3]),
            run(bare,7,140,[1,2,3]), run(bare,7,140,[0,0,1]),
            run(relaxed,7,140,[1,2,3],mp)]
    for i, row in enumerate(rows):
        assert row["truncated"] < -5 and row["frozen_omega"] < -6
        assert row["kinetic_min"] > 0 and abs(row["full_low"]) < .001
        assert row["overlap_translation"] > .99999
        assert row["former_negative_rayleigh"] > 0
        assert row["threshold"] < row["projected_low"] < row["free_s_wave_floor"]
        energy = (relaxed if i == 4 else bare)["E_tot_MeV"]
        assert abs(row["translation_norm"]-energy/FP)<.001
    assert abs(rows[2]["truncated"]+6.42230) < .002
    assert rows[0]["projected_low"] > rows[2]["projected_low"]
    assert abs(rows[2]["full_low"]) < abs(rows[1]["full_low"])
    assert abs(rows[2]["projected_low"]-rows[3]["projected_low"]) < 1.e-7
    response = [eta(relaxed,mp,I1,n,m) for n,m in ((100,1),(140,1),(140,3))]
    assert abs(response[0]["C_MeV_inv2"]/response[1]["C_MeV_inv2"]-1)<1.e-4
    assert all(abs(row["C_over_I1_MeV_inv"]) < 9.42e-5 for row in response)
    device = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode()
    return dict(device=device,cupy=cp.__version__,cuda=cp.cuda.runtime.runtimeGetVersion(),
                bare_rows=rows[:4], relaxed_row=rows[-1], eta=response)
