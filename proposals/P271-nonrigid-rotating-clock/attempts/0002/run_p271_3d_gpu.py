#!/usr/bin/env python3
"""
P271 unrestricted three-dimensional evolution of the axial rotating branches.

One file, array-module switch (NumPy on CPU with --cpu, CuPy on GPU otherwise).

Model (derivation.md): u=(sigma,X,Y,Z) in S^3, f_pi=m_pi=1, Proca (w0,w) with
m_V=sqrt(3), g=15, no Skyrme term.  First-order system, state S (14 fields),
w_0 eliminated by Gauss as in the derivation's Hamiltonian:
    u_t  = v
    v_t  = Lap u + m_pi^2 e_0 + F_int - lambda u - gamma v
    w0   = (g b_D - D.E)/m_V^2                      (algebraic, every stage)
    w_t  = -E - D w0
    E_t  = D x (D x w) + m_V^2 w - g B(u,v) - gamma E
with b = -det(u,u_x,u_y,u_z)/(2 pi^2), B_i(u,v)=det(u,v,u_j,u_k)/(2 pi^2),
F_int = -(g/2pi^2)[E_i c_i(u) - cross4(u,v,(curl w . D)u)], lambda fixed by |u|=1.

Discretization: Fourier pseudo-spectral in a separably stretched periodic
coordinate x = A[xi + beta*(3 xi - 4 sin xi + sin(2 xi)/2)/8], xi in (-pi,pi),
so the spacing is h_min*(1+beta*sin^4(xi/2)) (beta=0: uniform box).  The first
derivative is D = J^-1 F^-1 (ik) F with ODD N (no Nyquist null space); it is
exactly skew in the weighted inner product W = J_x J_y J_z dxi^3 and the three
D_i commute.  Laplacian = D.D (D applied twice).  With these two properties
dH/dt = g <w0, d_t b_D + D.B_D> exactly: the only energy defect is the discrete
baryon-continuity (Leibniz/aliasing) defect, which is recorded.  Gauss holds
identically; a discrete rotor with rigid u has an exactly stationary vector
sector.  (Evolving w0 by the Lorenz condition instead conserves H identically
but lets the Gauss residual grow linearly in t from the same defect; that
variant was tested and rejected, see evolution.json.)  Time: Carpenter-Kennedy
low-storage RK4(5), no spectral filter in production (its measured effect is
recorded).  Unit constraint: Lagrange multiplier plus projection each step.

Version 2 (after independent review of version 1; both errors reproduced first):
  * absorbed power: with w0 eliminated dH/dE = E + D w0, so the damping -gamma E removes
    int gamma E.(E + D w0), not int gamma E.E (version 1 omitted the longitudinal work);
  * initial spatial Proca field: (D x D x + m^2) w = s has the inverse
    w = (m^2 - D.D)^-1 [s - D(D.s)/m^2]; version 1 had the wrong sign of the second term;
  * Stage 1 is additionally gated on the vector-sector stationarity residuals;
  * recorded per sample: overlaps of the phase-aligned deviation from the reference rotor
    with the translation generators, and the deviation norm after Gram-projecting them out;
  * optional per-step energy/charge budget (--budget): projection jumps and the
    continuity-defect integral accumulated with the Runge-Kutta weights.
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import hashlib
import json
import math
import sys
import time

import numpy as np
from numpy.polynomial import legendre as npleg
from scipy.interpolate import CubicHermiteSpline

MPI2 = 1.0
MV = math.sqrt(3.0)
MV2 = 3.0
GW = 15.0
I2PI2 = 1.0 / (2.0 * math.pi**2)
M_STATIC = 26.7516753
REF = {
    "upper": dict(s=3.75, Omega=0.9350471988, J=1.9364917009, E=27.7782216636,
                  Lpi=1.3292925937, Ltor=0.7417169804, tail=(0.30604, 0.33200, 0.0745)),
    "lower": dict(s=0.75, Omega=0.5087228111, J=math.sqrt(0.75), E=26.9774307655,
                  Lpi=0.9882812525, Ltor=0.7140709548, tail=None),
}
TARGETS = dict(B=1e-3, Q=2e-3, H_rot=1e-2, Qtor=1e-2)
# Stage 1 gate on the vector sector of the reconstructed rotor (relative L2 residuals of E_t and
# w_t).  After the sign correction both are conjugate-gradient residuals (tolerance 1e-12).  The
# gate was set from the corrected values measured with this file before the recorded runs
# (notes.json: prefreeze_vector_stationarity): 1e-8 is at least 50 times the largest of them and
# five orders below the version-1 error (4.7e-3 upper, 5.1e-3 lower on the production grid).
VEC_GATE = 1e-8
SCRIPT_SHA256 = hashlib.sha256(open(__file__, "rb").read()).hexdigest()

# Carpenter & Kennedy (1994) five-stage fourth-order 2N-storage Runge-Kutta
RK_A = (0.0, -567301805773.0 / 1357537059087.0, -2404267990393.0 / 2016746695238.0,
        -3550918686646.0 / 2091501179385.0, -1275806237668.0 / 842570457699.0)
RK_B = (1432997174477.0 / 9575080441755.0, 5161836677717.0 / 13612068292357.0,
        1720146321549.0 / 2090206949498.0, 3134564353537.0 / 4481467310338.0,
        2277821191437.0 / 14882151754819.0)


# ----------------------------------------------------------------------------
# axial profile (p271-axial-profile-v1) -> smooth evaluator
# ----------------------------------------------------------------------------
def yuk(r, m):
    return (1.0 + m * r) * np.exp(-m * r) / (r * r)


class Profile:
    LMAX = 14
    R0, R1 = 8.0, 10.0

    def __init__(self, path: str, branch: str):
        raw = open(path, "rb").read()
        self.path = path
        self.sha256 = hashlib.sha256(raw).hexdigest()
        self.branch = branch
        d = np.load(path, allow_pickle=False)
        conv = json.loads(str(d["conventions_json"]))
        if conv.get("format") != "p271-axial-profile-v1":
            raise ValueError("unexpected profile format")
        ref = REF[branch]
        self.Omega = float(d["Omega"])
        self.J = float(d["J"])
        self.E = float(d["E"])
        self.scalar_check = dict(
            dOmega=self.Omega - ref["Omega"], dJ=self.J - ref["J"], dE=self.E - ref["E"])
        if max(abs(x) for x in self.scalar_check.values()) > 5e-9:
            raise ValueError(f"profile scalars disagree with reference: {self.scalar_check}")
        r, mu = d["r"], d["mu"]
        wr, wmu = d["radial_weights"], d["mu_weights"]
        st = np.sqrt(1.0 - mu * mu)
        rho = r[:, None] * st[None, :]
        self.r = r
        self.kappa = math.sqrt(1.0 - self.Omega**2)
        # regular ratios and their radial derivatives at fixed theta
        fields = {
            "sig": (d["sigma"], d["sigma_r"]),
            "pz": (d["pi_z"], d["pi_z_r"]),
            "prr": (d["pi_rho"] / rho, d["pi_rho_r"] / rho - d["pi_rho"] / (rho * r[:, None])),
            "wpr": (d["omega_phi"] / rho, d["omega_phi_r"] / rho - d["omega_phi"] / (rho * r[:, None])),
        }
        V = npleg.legvander(mu, self.LMAX)  # (nmu, L+1)
        nrm = (2.0 * np.arange(self.LMAX + 1) + 1.0) / 2.0
        proj = (wmu[:, None] * V) * nrm[None, :]
        self.spl = {}
        self.legendre_fit_err = {}
        for k, (f, fr) in fields.items():
            c = f @ proj
            cr = fr @ proj
            self.legendre_fit_err[k] = float(np.max(np.abs(c @ V.T - f)))
            self.spl[k] = CubicHermiteSpline(r, c, cr, axis=0, extrapolate=False)
        # quadrature references straight from the file
        dv = 2.0 * math.pi * (r * r * wr)[:, None] * wmu[None, :]
        self.quad = dict(
            B=float(np.sum(dv * d["B0"])),
            Lpi=float(np.sum(dv * d["pi_rho"] ** 2)),
            Qtor=float(GW * np.sum(dv * rho * d["B0"] * d["omega_phi"])),
            mu_weight_sum=float(np.sum(wmu)),
        )
        self.quad["Qpi"] = self.Omega * self.quad["Lpi"]
        # leading dipole tail amplitudes on 8.26 <~ r <~ 9.92
        sel = (r >= 8.26) & (r <= 9.92)
        ac = 0.75 * (d["pi_rho"][sel] @ (wmu * st)) / yuk(r[sel], self.kappa)
        an = 1.5 * (d["pi_z"][sel] @ (wmu * mu)) / yuk(r[sel], 1.0)
        aw = 0.75 * (d["omega_phi"][sel] @ (wmu * st)) / yuk(r[sel], MV)
        self.tail_fit = dict(
            n_nodes=int(sel.sum()),
            charged=[float(ac.min()), float(ac.mean()), float(ac.max())],
            neutral=[float(an.min()), float(an.mean()), float(an.max())],
            vector=[float(aw.min()), float(aw.mean()), float(aw.max())],
        )
        if ref["tail"] is not None:
            self.tail = tuple(ref["tail"])
            self.tail_source = "derivation.md (specified)"
        else:
            self.tail = (float(ac.mean()), float(an.mean()), float(aw.mean()))
            self.tail_source = "fitted here: mean dipole projection on 8.26<=r<=9.92"

    def _interp(self, key, rr, mm):
        c = self.spl[key](rr)
        return np.einsum("pl,pl->p", c, npleg.legvander(mm, self.LMAX))

    def _tail(self, X, Y, Z, R):
        Rs = np.maximum(R, 4.0)
        ac, an, aw = self.tail
        prr = ac * yuk(Rs, self.kappa) / Rs
        pz = an * (Z / Rs) * yuk(Rs, 1.0)
        wpr = aw * yuk(Rs, MV) / Rs
        return prr, pz, wpr

    def fields(self, x1, box, delta=0.0, images=True, chunk=12):
        """(sigma, px, py, pz, wx, wy) on the tensor grid x1^3 for u(S^-1 x),
        S=diag(e^delta, e^-delta, 1); periodic images of the Yukawa tails added."""
        n = len(x1)
        out = np.empty((6, n, n, n))
        ex, ey = math.exp(-delta), math.exp(delta)
        shifts = [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)
                  if (i, j, k) != (0, 0, 0)] if images else []
        r_lo, r_hi = self.r[0], self.r[-1]
        for i0 in range(0, n, chunk):
            sl = slice(i0, min(n, i0 + chunk))
            X, Y, Z = np.broadcast_arrays(ex * x1[sl, None, None], ey * x1[None, :, None], x1[None, None, :])
            R = np.sqrt(X * X + Y * Y + Z * Z)
            inner = R < self.R1
            rr = np.clip(R[inner], r_lo, r_hi)
            mm = np.where(R[inner] > 0.0, Z[inner] / np.maximum(R[inner], 1e-300), 0.0)
            f = {k: np.zeros_like(R) for k in ("sig", "pz", "prr", "wpr")}
            for k in f:
                f[k][inner] = self._interp(k, rr, mm)
            # regular continuation below the first radial node: pi_z is linear in r there
            f["pz"][inner] *= np.minimum(R[inner] / r_lo, 1.0)
            t = np.clip((R - self.R0) / (self.R1 - self.R0), 0.0, 1.0)
            wb = t * t * t * (10.0 + t * (-15.0 + 6.0 * t))
            prr_t, pz_t, wpr_t = self._tail(X, Y, Z, R)
            rho2 = X * X + Y * Y
            sig_t = np.sqrt(np.maximum(1.0 - prr_t**2 * rho2 - pz_t**2, 0.0))
            prr = (1.0 - wb) * f["prr"] + wb * prr_t
            pz = (1.0 - wb) * f["pz"] + wb * pz_t
            wpr = (1.0 - wb) * f["wpr"] + wb * wpr_t
            sig = (1.0 - wb) * f["sig"] + wb * sig_t
            px, py = prr * X, prr * Y
            for (a, b, c) in shifts:
                Xs, Ys, Zs = X - ex * a * box, Y - ey * b * box, Z - c * box
                Rs = np.sqrt(Xs * Xs + Ys * Ys + Zs * Zs)
                q, qz, _ = self._tail(Xs, Ys, Zs, Rs)
                px = px + q * Xs
                py = py + q * Ys
                pz = pz + qz
            out[0, sl], out[1, sl], out[2, sl], out[3, sl] = sig, px, py, pz
            out[4, sl], out[5, sl] = -wpr * Y, wpr * X
        return out


# ----------------------------------------------------------------------------
# grid, operators, pointwise algebra
# ----------------------------------------------------------------------------
def cross4(a, b, c):
    """C_al = eps_{al be ga de} a_be b_ga c_de, so d.C = det[d,a,b,c]."""
    m01 = b[0] * c[1] - b[1] * c[0]
    m02 = b[0] * c[2] - b[2] * c[0]
    m03 = b[0] * c[3] - b[3] * c[0]
    m12 = b[1] * c[2] - b[2] * c[1]
    m13 = b[1] * c[3] - b[3] * c[1]
    m23 = b[2] * c[3] - b[3] * c[2]
    return (a[1] * m23 - a[2] * m13 + a[3] * m12,
            -(a[0] * m23 - a[2] * m03 + a[3] * m02),
            a[0] * m13 - a[1] * m03 + a[3] * m01,
            -(a[0] * m12 - a[1] * m02 + a[2] * m01))


_C4 = r"""
#define C4(o0,o1,o2,o3,a0,a1,a2,a3,b0,b1,b2,b3,c0,c1,c2,c3) { \
 double m01=b0*c1-b1*c0, m02=b0*c2-b2*c0, m03=b0*c3-b3*c0; \
 double m12=b1*c2-b2*c1, m13=b1*c3-b3*c1, m23=b2*c3-b3*c2; \
 o0 = a1*m23-a2*m13+a3*m12; o1 = -(a0*m23-a2*m03+a3*m02); \
 o2 = a0*m13-a1*m03+a3*m01; o3 = -(a0*m12-a1*m02+a2*m01); }
"""


def _names(p):
    return [f"{p}{i}" for i in range(4)]


class Ops:
    def __init__(self, xp, N, hmin, beta, filt=(2.0 / 3.0, 36.0, 4.0)):
        self.xp = xp
        self.gpu = xp is not np
        self.N, self.hmin, self.beta = N, float(hmin), float(beta)
        A = hmin * N / (2.0 * math.pi)
        xi = (np.arange(N) - 0.5 * (N - 1)) * (2.0 * math.pi / N)  # exactly antisymmetric; 0 at the centre (odd N)
        self.x1_np = A * (xi + beta * (3.0 * xi - 4.0 * np.sin(xi) + 0.5 * np.sin(2.0 * xi)) / 8.0)
        J = A * (1.0 + beta * np.sin(0.5 * xi) ** 4)
        self.J_np = J
        self.A = A
        self.half = A * math.pi * (1.0 + 3.0 * beta / 8.0)
        self.box = 2.0 * self.half
        self.hmax = float(J.max() * 2.0 * math.pi / N)
        w1 = J * (2.0 * math.pi / N)
        self.w1_np = w1
        k = np.fft.rfftfreq(N, 1.0 / N)
        if N % 2 == 0:
            k[-1] = 0.0  # even N: skew D must annihilate the Nyquist mode
        self.k_np = k
        kfull = np.fft.fftfreq(N, 1.0 / N)
        if N % 2 == 0:
            kfull[N // 2] = 0.0
        shp = [(-1, 1, 1), (1, -1, 1), (1, 1, -1)]
        self.ik = [xp.asarray(1j * k).reshape(s) for s in shp]
        self.iJ = [xp.asarray(1.0 / J).reshape(s) for s in shp]
        self.x = [xp.asarray(self.x1_np).reshape(s) for s in shp]
        self.w1 = [xp.asarray(w1).reshape(s) for s in shp]
        self.W = self.w1[0] * self.w1[1] * self.w1[2]
        # smooth-edged 2/3 filter: 1 for kappa<=kc, exp(-alpha ((kappa-kc)/(1-kc))^q) above
        kc, al, q = filt
        self.filt = dict(kc=kc, alpha=al, q=q)

        def sg(kk):
            kap = np.abs(kk) / (N / 2.0)
            return np.where(kap <= kc, 1.0, np.exp(-al * (np.maximum(kap - kc, 0.0) / (1.0 - kc)) ** q))

        kr = np.fft.rfftfreq(N, 1.0 / N)
        kf = np.fft.fftfreq(N, 1.0 / N)
        self.sig3 = xp.asarray(sg(kf)[:, None, None] * sg(kf)[None, :, None] * sg(kr)[None, None, :])
        if beta == 0.0:
            k2 = (kfull[:, None, None] ** 2 + kfull[None, :, None] ** 2 + k[None, None, :] ** 2) / A**2
            self.helm_den = xp.asarray(MV2 + k2)
        self.cg_iters = []
        if self.gpu:
            self._build_kernels()

    # ---- derivative operators -------------------------------------------
    def D(self, f, ax):
        xp = self.xp
        a = ax - 3
        F = xp.fft.rfft(f, axis=a)
        F *= self.ik[ax]
        out = xp.fft.irfft(F, n=self.N, axis=a)
        out *= self.iJ[ax]
        return out

    def lap(self, f):
        out = self.D(self.D(f, 0), 0)
        out += self.D(self.D(f, 1), 1)
        out += self.D(self.D(f, 2), 2)
        return out

    def grad(self, s):
        return self.xp.stack((self.D(s, 0), self.D(s, 1), self.D(s, 2)))

    def curl_div(self, w, want_div=True):
        xp = self.xp
        dx, dy, dz = self.D(w, 0), self.D(w, 1), self.D(w, 2)
        c = xp.stack((dy[2] - dz[1], dz[0] - dx[2], dx[1] - dy[0]))
        dv = dx[0] + dy[1] + dz[2] if want_div else None
        return c, dv

    def filter(self, f):
        xp = self.xp
        ax = (-3, -2, -1)
        return xp.fft.irfftn(xp.fft.rfftn(f, axes=ax) * self.sig3, s=(self.N,) * 3, axes=ax)

    # ---- reductions (second level exact: math.fsum of row sums) ----------
    def wsum(self, a):
        part = (a * self.W).sum(axis=-1)
        if self.gpu:
            part = self.xp.asnumpy(part)
        return math.fsum(part.ravel().tolist())

    def wdot(self, a, b):
        return float((a * b * self.W).sum())

    # ---- (m_V^2 - D.D) a = rhs -------------------------------------------
    def helm(self, rhs, tol=1e-12, maxit=3000):
        xp = self.xp
        if self.beta == 0.0:
            ax = (-3, -2, -1)
            self.cg_iters.append(0)
            return xp.fft.irfftn(xp.fft.rfftn(rhs, axes=ax) / self.helm_den, s=(self.N,) * 3, axes=ax)
        x = xp.zeros_like(rhs)
        r = rhs.copy()
        p = r.copy()
        rs = self.wdot(r, r)
        rs0 = rs
        if rs0 == 0.0:
            self.cg_iters.append(0)
            return x
        it = 0
        for it in range(1, maxit + 1):
            Ap = MV2 * p - self.lap(p)
            al = rs / self.wdot(p, Ap)
            x += al * p
            r -= al * Ap
            rsn = self.wdot(r, r)
            if rsn <= tol * tol * rs0:
                break
            p *= rsn / rs
            p += r
            rs = rsn
        else:
            raise RuntimeError("CG did not converge")
        self.cg_iters.append(it)
        return x

    # ---- pointwise algebra -----------------------------------------------
    def _build_kernels(self):
        cp = self.xp
        u, v, x, y, z, l, t = (_names(c) for c in "uvpqrlt")
        dcl = "double cx0,cx1,cx2,cx3,cy0,cy1,cy2,cy3,cz0,cz1,cz2,cz3;"
        cxyz = (f"C4(cx0,cx1,cx2,cx3,{','.join(u)},{','.join(y)},{','.join(z)});"
                f"C4(cy0,cy1,cy2,cy3,{','.join(u)},{','.join(z)},{','.join(x)});"
                f"C4(cz0,cz1,cz2,cz3,{','.join(u)},{','.join(x)},{','.join(y)});")
        ins = ", ".join("float64 " + n for n in u + v + x + y + z + l +
                        ["Ex", "Ey", "Ez", "Bx", "By", "Bz", "gam", "mag"])
        outs = ", ".join("float64 " + n for n in t + ["Jx", "Jy", "Jz", "bb"])
        body = dcl + cxyz + f"""
        const double i2 = {I2PI2!r}, gq = {GW * I2PI2!r};
        bb = (p0*cx0+p1*cx1+p2*cx2+p3*cx3)*i2;
        Jx = -(v0*cx0+v1*cx1+v2*cx2+v3*cx3)*i2;
        Jy = -(v0*cy0+v1*cy1+v2*cy2+v3*cy3)*i2;
        Jz = -(v0*cz0+v1*cz1+v2*cz2+v3*cz3)*i2;
        double h0=Bx*p0+By*q0+Bz*r0, h1=Bx*p1+By*q1+Bz*r1, h2=Bx*p2+By*q2+Bz*r2, h3=Bx*p3+By*q3+Bz*r3;
        double ct0,ct1,ct2,ct3;
        C4(ct0,ct1,ct2,ct3,u0,u1,u2,u3,v0,v1,v2,v3,h0,h1,h2,h3);
        double f0 = l0 + {MPI2!r} - gq*(Ex*cx0+Ey*cy0+Ez*cz0 - mag*ct0);
        double f1 = l1 - gq*(Ex*cx1+Ey*cy1+Ez*cz1 - mag*ct1);
        double f2 = l2 - gq*(Ex*cx2+Ey*cy2+Ez*cz2 - mag*ct2);
        double f3 = l3 - gq*(Ex*cx3+Ey*cy3+Ez*cz3 - mag*ct3);
        double lam = u0*f0+u1*f1+u2*f2+u3*f3 + v0*v0+v1*v1+v2*v2+v3*v3;
        t0 = f0 - lam*u0 - gam*v0; t1 = f1 - lam*u1 - gam*v1;
        t2 = f2 - lam*u2 - gam*v2; t3 = f3 - lam*u3 - gam*v3;
        """
        self._k_force = cp.ElementwiseKernel(ins, outs, body, "p271_force", preamble=_C4)
        ins2 = ", ".join("float64 " + n for n in u + x + y + z)
        body2 = dcl + cxyz + f"""
        const double i2 = {I2PI2!r};
        b = (p0*cx0+p1*cx1+p2*cx2+p3*cx3)*i2;
        jx = -(u2*cx1-u1*cx2)*i2; jy = -(u2*cy1-u1*cy2)*i2; jz = -(u2*cz1-u1*cz2)*i2;
        """
        self._k_bj = cp.ElementwiseKernel(ins2, "float64 b, float64 jx, float64 jy, float64 jz",
                                          body2, "p271_bj", preamble=_C4)

    def force(self, u, v, dx, dy, dz, lap, E, Bw, gam, mag):
        """returns v_t (4,...), baryon current B(u,v) (3,...) and density b_D"""
        xp = self.xp
        if self.gpu:
            vt = xp.empty_like(u)
            Jc = xp.empty_like(E)
            b = xp.empty_like(u[0])
            self._k_force(*u, *v, *dx, *dy, *dz, *lap, *E, *Bw, gam, mag, *vt, *Jc, b)
            return vt, Jc, b
        cx, cy, cz = cross4(u, dy, dz), cross4(u, dz, dx), cross4(u, dx, dy)
        b = sum(dx[a] * cx[a] for a in range(4)) * I2PI2
        Jc = xp.stack([-sum(v[a] * c[a] for a in range(4)) * I2PI2 for c in (cx, cy, cz)])
        h = [Bw[0] * dx[a] + Bw[1] * dy[a] + Bw[2] * dz[a] for a in range(4)]
        ct = cross4(u, v, h)
        f = [lap[a] - GW * I2PI2 * (E[0] * cx[a] + E[1] * cy[a] + E[2] * cz[a] - mag * ct[a]) for a in range(4)]
        f[0] = f[0] + MPI2
        lam = sum(u[a] * f[a] for a in range(4)) + sum(v[a] * v[a] for a in range(4))
        vt = xp.stack([f[a] - lam * u[a] - gam * v[a] for a in range(4)])
        return vt, Jc, b

    def bj(self, u, dx, dy, dz):
        """discrete baryon density b_D and j_D = B(u, Tu) from the same current routine"""
        xp = self.xp
        if self.gpu:
            b = xp.empty_like(u[0])
            j = xp.empty((3,) + u[0].shape)
            self._k_bj(*u, *dx, *dy, *dz, b, *j)
            return b, j
        cx, cy, cz = cross4(u, dy, dz), cross4(u, dz, dx), cross4(u, dx, dy)
        b = sum(dx[a] * cx[a] for a in range(4)) * I2PI2
        j = xp.stack([-(u[2] * c[1] - u[1] * c[2]) * I2PI2 for c in (cx, cy, cz)])
        return b, j

    def describe(self):
        return dict(N=self.N, h_min=self.hmin, h_max=self.hmax, beta=self.beta, half_width=self.half,
                    box=self.box, map="x=A[xi+beta(3xi-4sin xi+sin(2xi)/2)/8], A=h_min N/(2pi), cell-centred xi",
                    derivative="Fourier ik in xi times 1/J (odd N: no Nyquist null mode); Laplacian=D.D",
                    filter=self.filt)


# ----------------------------------------------------------------------------
# right-hand side, constraint projection, diagnostics
# ----------------------------------------------------------------------------
def fields_of(S):
    return S[0:4], S[4:8], S[8:11], S[11:14]


def absorbed_rates(ops, u, v, E, gw0, gam):
    """Rates removed by the damping terms -gamma v and -gamma E.
    Energy: dH/dv = v and, because H contains m_V^2 w0^2/2 with w0=(g b_D - D.E)/m_V^2,
    dH/dE = E + D w0; hence P = int gamma [v.v + E.(E + D w0)].
    Charge: Q = int (v.Tu + g w.j(u)), dQ/dv = Tu, dQ/dE = 0; hence Qdot = int gamma v.Tu.
    The third number is the version-1 integrand int gamma (v.v + E.E), kept for comparison only."""
    gW = gam * ops.W
    vv = (v * v).sum(axis=0)
    p_abs = float((gW * (vv + (E * (E + gw0)).sum(axis=0))).sum())
    q_abs = float((gW * (v[1] * u[2] - v[2] * u[1])).sum())
    p_v1 = float((gW * (vv + (E * E).sum(axis=0))).sum())
    return p_abs, q_abs, p_v1


def rhs_accumulate(ops, S, K, dt, gam, mag=1.0):
    """K += dt * RHS(S); returns sponge rates (energy, charge, version-1 energy integrand)."""
    xp = ops.xp
    u, v, w, E = fields_of(S)
    dx, dy, dz = ops.D(u, 0), ops.D(u, 1), ops.D(u, 2)
    lap = ops.D(dx, 0)
    lap += ops.D(dy, 1)
    lap += ops.D(dz, 2)
    Bw, _ = ops.curl_div(w, want_div=False)
    vt, Jc, b = ops.force(u, v, dx, dy, dz, lap, E, Bw, gam, mag)
    del dx, dy, dz, lap
    cB, _ = ops.curl_div(Bw, want_div=False)
    del Bw
    w0 = (GW * b - ops.D(E[0], 0) - ops.D(E[1], 1) - ops.D(E[2], 2)) / MV2
    gw0 = ops.grad(w0)
    K[0:4] += dt * v
    K[4:8] += dt * vt
    K[8:11] -= dt * (E + gw0)
    K[11:14] += dt * (cB + MV2 * w - GW * Jc - gam * E)
    if gam is None or isinstance(gam, float):
        return 0.0, 0.0, 0.0
    return absorbed_rates(ops, u, v, E, gw0, gam)


def defect_rate(ops, S):
    """g <w0, d_t b_D + D.B_D>: the exact rate of change of H in the undamped discrete system.
    d_t b_D is the derivative of b_D along u_t = v by the four-point central stencil, which is
    exact (to rounding) because b_D is a quartic polynomial in (u, Du)."""
    xp = ops.xp
    u, v, w, E = fields_of(S)
    dx, dy, dz = ops.D(u, 0), ops.D(u, 1), ops.D(u, 2)
    dvx, dvy, dvz = ops.D(v, 0), ops.D(v, 1), ops.D(v, 2)
    b, _ = ops.bj(u, dx, dy, dz)
    e = 0.25

    def bb(c):
        return ops.bj(u + c * v, dx + c * dvx, dy + c * dvy, dz + c * dvz)[0]

    cont = (8.0 * (bb(e) - bb(-e)) - (bb(2 * e) - bb(-2 * e))) / (12.0 * e)
    del dvx, dvy, dvz
    zero3 = xp.zeros_like(E)
    _, Jc, _ = ops.force(u, v, dx, dy, dz, u, zero3, zero3, 0.0, 1.0)
    cont += ops.D(Jc[0], 0) + ops.D(Jc[1], 1) + ops.D(Jc[2], 2)
    w0 = (GW * b - ops.D(E[0], 0) - ops.D(E[1], 1) - ops.D(E[2], 2)) / MV2
    return GW * ops.wsum(w0 * cont)


def new_acc():
    return dict(E=0.0, Q=0.0, E1=0.0, kE=0.0, kQ=0.0, kE1=0.0, D=0.0, kD=0.0, pH=0.0, pQ=0.0)


def step(ops, S, K, dt, gam, mag, st, budget=False, do_project=True):
    """One LSRK4(5) step plus the constraint projection.  The absorbed energy/charge (and, with
    budget, the continuity-defect energy) are integrated with the same Runge-Kutta weights;
    with budget the energy and charge jumps of the projection are measured as well."""
    for s in range(5):
        K *= RK_A[s]
        dr = defect_rate(ops, S) if budget else 0.0
        p, q, p1 = rhs_accumulate(ops, S, K, dt, gam, mag)
        st["kE"] = RK_A[s] * st["kE"] + dt * p
        st["kQ"] = RK_A[s] * st["kQ"] + dt * q
        st["kE1"] = RK_A[s] * st["kE1"] + dt * p1
        st["kD"] = RK_A[s] * st["kD"] + dt * dr
        S += RK_B[s] * K
        st["E"] += RK_B[s] * st["kE"]
        st["Q"] += RK_B[s] * st["kQ"]
        st["E1"] += RK_B[s] * st["kE1"]
        st["D"] += RK_B[s] * st["kD"]
    if not do_project:
        return 0.0, 0.0
    if budget:
        h0 = diagnostics(ops, S, 0.0, light=True)
    en, et = project(ops, S)
    if budget:
        h1 = diagnostics(ops, S, 0.0, light=True)
        st["pH"] += h1["H"] - h0["H"]
        st["pQ"] += h1["Q"] - h0["Q"]
    return en, et


def project(ops, S):
    xp = ops.xp
    u, v = S[0:4], S[4:8]
    n = xp.sqrt((u * u).sum(axis=0))
    en = float(xp.abs(n - 1.0).max())
    u /= n
    t = (u * v).sum(axis=0)
    et = float(xp.abs(t).max())
    v -= t * u
    return en, et


def diagnostics(ops, S, Omega, u0=None, ueq=None, light=False, tr=None):
    xp = ops.xp
    u, v, w, E = fields_of(S)
    dx, dy, dz = ops.D(u, 0), ops.D(u, 1), ops.D(u, 2)
    b, j = ops.bj(u, dx, dy, dz)
    eg = 0.5 * ((dx * dx).sum(axis=0) + (dy * dy).sum(axis=0) + (dz * dz).sum(axis=0))
    out = {}
    if not light:
        # discrete baryon-continuity defect d_t b_D + D.B_D (zero in the continuum); it is the
        # only source of energy non-conservation and of Gauss drift in a Lorenz-evolved variant
        eps = 1e-3
        dvx, dvy, dvz = ops.D(v, 0), ops.D(v, 1), ops.D(v, 2)
        bp, _ = ops.bj(u + eps * v, dx + eps * dvx, dy + eps * dvy, dz + eps * dvz)
        bm, _ = ops.bj(u - eps * v, dx - eps * dvx, dy - eps * dvy, dz - eps * dvz)
        del dvx, dvy, dvz
        zero3 = xp.zeros_like(E)
        _, Jc, _ = ops.force(u, v, dx, dy, dz, u, zero3, zero3, 0.0, 1.0)
        cont = (bp - bm) / (2.0 * eps) + ops.D(Jc[0], 0) + ops.D(Jc[1], 1) + ops.D(Jc[2], 2)
        del bp, bm, Jc, zero3
    del dx, dy, dz
    Bw, _ = ops.curl_div(w, want_div=False)
    w0 = (GW * b - ops.D(E[0], 0) - ops.D(E[1], 1) - ops.D(E[2], 2)) / MV2
    parts = dict(
        kin=ops.wsum(0.5 * (v * v).sum(axis=0)), grad=ops.wsum(eg), mass=ops.wsum(MPI2 * (1.0 - u[0])),
        elec=ops.wsum(0.5 * (E * E).sum(axis=0)), mag=ops.wsum(0.5 * (Bw * Bw).sum(axis=0)),
        mw=ops.wsum(0.5 * MV2 * (w * w).sum(axis=0)), mw0=ops.wsum(0.5 * MV2 * w0 * w0))
    del eg, Bw
    out["H"] = math.fsum(parts.values())
    out["H_parts"] = parts
    out["Q_pi"] = ops.wsum(v[1] * u[2] - v[2] * u[1])
    out["Q_tor"] = GW * ops.wsum((w * j).sum(axis=0))
    out["Q"] = out["Q_pi"] + out["Q_tor"]
    out["B"] = ops.wsum(b)
    out["R"] = out["H"] - Omega * out["Q"]
    if light:
        return out
    # Gauss: w0 is defined by Gauss, so the residual of the evolved system is identically zero;
    # what is recorded is (i) the continuity-defect rate relative to ||b|| (the rate at which a
    # Lorenz-evolved w0 would violate Gauss) and (ii) the energy-defect rate g<w0, defect>.
    bn = math.sqrt(ops.wsum(b * b))
    out["cont_rel"] = math.sqrt(ops.wsum(cont * cont)) / bn
    out["cont_max"] = float(xp.abs(cont).max())
    out["dHdt_defect"] = GW * ops.wsum(w0 * cont)
    out["gauss_rel"] = 0.0
    del cont
    # baryon-density moments (reduce over z on the device, finish on the host)
    bw = b * ops.W
    z = ops.x[2]
    red = [bw.sum(axis=-1), (bw * z).sum(axis=-1), (bw * z * z).sum(axis=-1), xp.abs(bw).sum(axis=-1),
           (bw * z * z * z).sum(axis=-1)]
    if ops.gpu:
        red = [xp.asnumpy(a) for a in red]
    P0, P1, P2, A0, P3 = red
    x1 = ops.x1_np
    X, Y = x1[:, None], x1[None, :]
    Bt = P0.sum()
    cx, cy, cz = (P0 * X).sum() / Bt, (P0 * Y).sum() / Bt, P1.sum() / Bt
    out["centroid"] = [float(cx), float(cy), float(cz)]
    Xc, Yc = X - cx, Y - cy
    rho2 = Xc * Xc + Yc * Yc
    zc = 1j * Yc + Xc
    r2b = float((A0 * rho2).sum() + P2.sum() - 2 * cz * P1.sum() + cz * cz * P0.sum())
    out["r_rms"] = math.sqrt(max(r2b, 0.0) / float(np.abs(A0).sum()))
    hm = []
    for m in range(1, 5):
        # about the centroid axis the plain m=1 moment vanishes identically, so m=1 carries an
        # extra rho^2 weight (translation-invariant): M_1 = int b rho^2 (x+iy) / int |b| rho^3
        wgt = rho2 if m == 1 else 1.0
        M = (P0 * wgt * zc**m).sum()
        nm = float((A0 * rho2 ** (0.5 * m + (1.0 if m == 1 else 0.0))).sum())
        hm.append([float(M.real) / nm, float(M.imag) / nm])
    out["harm"] = hm  # complex amplitudes m=1..4 about the centroid axis, normalised by int |b| rho^n
    # z-odd sector: int b (z-cz) rho^m e^{i m phi} / (r_rms int |b| rho^m), m=2..4 (m=1 is the tilt)
    Pz = P1 - cz * P0
    out["harm_zodd"] = []
    for m in range(2, 5):
        M = (Pz * zc**m).sum() / (out["r_rms"] * float((A0 * rho2 ** (0.5 * m)).sum()))
        out["harm_zodd"].append([float(M.real), float(M.imag)])
    M1o = (P0 * (X + 1j * Y)).sum() / float((A0 * np.sqrt(X * X + Y * Y)).sum())
    out["harm1_origin"] = [float(M1o.real), float(M1o.imag)]
    out["tilt"] = [float(((P1 - cz * P0) * Xc).sum()) / r2b, float(((P1 - cz * P0) * Yc).sum()) / r2b]
    # z-reflection asymmetry about the centroid plane (translation-invariant skewness)
    out["zasym"] = float(P3.sum() - 3 * cz * P2.sum() + 3 * cz * cz * P1.sum() - cz**3 * P0.sum()) / (
        float(np.abs(A0).sum()) * out["r_rms"] ** 3)
    if u0 is not None:
        for tag, ur in (("", u0), ("_eq", ueq)):
            if ur is None:
                continue
            re = ops.wsum(ur[1] * u[1] + ur[2] * u[2])
            im = ops.wsum(ur[1] * u[2] - ur[2] * u[1])
            ph = math.atan2(im, re)
            c, s = math.cos(ph), math.sin(ph)
            d2 = ops.wsum((u[0] - ur[0]) ** 2 + (u[1] - (c * ur[1] - s * ur[2])) ** 2
                          + (u[2] - (s * ur[1] + c * ur[2])) ** 2 + (u[3] - ur[3]) ** 2)
            out["ov_mod" + tag] = math.hypot(re, im)
            out["phase" + tag] = ph
            out["shape" + tag] = math.sqrt(d2)
    if tr is not None:
        # deviation from the phase-aligned reference rotor R(phi) u_ref, its overlaps with the
        # translation generators d_i [R(phi) u_ref] and its norm after Gram-projecting them out
        ur = tr["ref"]
        re = ops.wsum(ur[1] * u[1] + ur[2] * u[2])
        im = ops.wsum(ur[1] * u[2] - ur[2] * u[1])
        ph = math.atan2(im, re)
        c, s = math.cos(ph), math.sin(ph)

        def rot(f):
            return (f[0], c * f[1] - s * f[2], s * f[1] + c * f[2], f[3])

        dl = xp.stack([u[a] - r for a, r in enumerate(rot(ur))])
        raw = math.sqrt(ops.wsum((dl * dl).sum(axis=0)))
        ov = []
        for ax in range(3):
            g = rot(ops.D(ur, ax))
            ov.append(ops.wsum(dl[0] * g[0] + dl[1] * g[1] + dl[2] * g[2] + dl[3] * g[3]))
        cf = tr["Ginv"] @ np.array(ov)
        for ax in range(3):
            g = rot(ops.D(ur, ax))
            for a in range(4):
                dl[a] -= float(cf[ax]) * g[a]
        perp = math.sqrt(ops.wsum((dl * dl).sum(axis=0)))
        del dl
        # u ~ u_ref(x - a) = u_ref - a.grad u_ref, so the fitted displacement is a = -cf
        out["tr"] = dict(overlap=[float(x) for x in ov], displacement=[-float(x) for x in cf], raw=raw, perp=perp,
                         pythagoras=math.sqrt(max(raw * raw - float(np.array(ov) @ cf), 0.0)))
    return out


def translation_frame(ops, ur):
    """Gram matrix of the translation generators d_i u_ref (invariant under the isorotation)."""
    g = [ops.D(ur, ax) for ax in range(3)]
    G = np.array([[ops.wsum((g[i] * g[j]).sum(axis=0)) for j in range(3)] for i in range(3)])
    return dict(ref=ur, G=G, Ginv=np.linalg.inv(G))


# ----------------------------------------------------------------------------
# initial data
# ----------------------------------------------------------------------------
def normalize(xp, u):
    u /= xp.sqrt((u * u).sum(axis=0))
    return u


def generic_seed(ops, u, amp, Omega, s=0.6):
    """Smooth localized tangent displacement with m=1 and m=3 content and z-odd parts,
    made orthogonal to the first-order pion linear momentum, scaled to `amp` in the
    shape norm ||du||/||u - vacuum||."""
    xp = ops.xp
    x, y, z = (c / s for c in ops.x)
    g = xp.exp(-0.5 * (x * x + y * y + z * z))
    one = xp.ones_like(u[0])
    h = xp.stack((g * (x + 3.0 * (x**3 - 3 * x * y * y)) * one, g * z * one, g * (x * z) * one,
                  g * (y + 3.0 * (3 * x * x * y - y**3)) * one))
    h -= (h * u).sum(axis=0) * u
    ns = []
    for ax in range(3):
        du = ops.D(u, ax)
        n = xp.stack((xp.zeros_like(u[0]), -du[2], du[1], xp.zeros_like(u[0])))
        n -= (n * u).sum(axis=0) * u
        ns.append(n)
    Gm = np.array([[ops.wsum((ns[i] * ns[j]).sum(axis=0)) for j in range(3)] for i in range(3)])
    rh = np.array([ops.wsum((h * ns[i]).sum(axis=0)) for i in range(3)])
    cf = np.linalg.solve(Gm, rh)
    for i in range(3):
        h -= float(cf[i]) * ns[i]
    vac = xp.zeros_like(u)
    vac[0] = 1.0
    base = math.sqrt(ops.wsum(((u - vac) ** 2).sum(axis=0)))
    hn = math.sqrt(ops.wsum((h * h).sum(axis=0)))
    un = normalize(xp, u + (amp * base / hn) * h)
    return un, dict(sigma_len=s, amp_target=amp, momentum_overlap_removed=[float(c) for c in cf],
                    form="du ~ G(r)[x+3(x^3-3xy^2), z, xz, y+3(3x^2y-y^3)] in (sigma,X,Y,Z), coordinates in units "
                         "of s, G=exp(-r^2/2s^2); tangent-projected; orthogonal to the pion momentum generators")


def proca_apply(ops, w):
    """(D x D x + m_V^2) w"""
    c, _ = ops.curl_div(w, want_div=False)
    cc, _ = ops.curl_div(c, want_div=False)
    return cc + MV2 * w


def proca_inverse(ops, s, sign=-1.0):
    """Exact discrete solution of (D x D x + m_V^2) w = s.  D x D x = D(D.) - D.D, and the
    divergence of the equation gives m^2 D.w = D.s, so (m^2 - D.D) w = s - D(D.s)/m^2.
    `sign` exists only for the mutation control of the self-test (+1 is the version-1 error).
    Returns w and D.s."""
    ds = ops.D(s[0], 0) + ops.D(s[1], 1) + ops.D(s[2], 2)
    r = s + (sign / MV2) * ops.grad(ds)
    return ops.xp.stack([ops.helm(r[i]) for i in range(3)]), ds


def make_initial(ops, prof, delta=0.0, seed_amp=0.0, wsign=1.0, w_source="discrete", apply_filter=True,
                 keep_profile_w=False):
    """Reconstruct the 3D state.  Returns S (14,N,N,N), info."""
    xp = ops.xp
    t0 = time.perf_counter()
    f = prof.fields(ops.x1_np, ops.box, delta=delta)
    u = normalize(xp, xp.asarray(f[0:4]))
    wprof = xp.asarray(f[4:6]) if (keep_profile_w or w_source == "profile") else None
    del f
    info = dict(delta=delta, seed_amp=seed_amp, wsign=wsign, w_source=w_source, filtered=bool(apply_filter))
    if seed_amp:
        u, info["seed"] = generic_seed(ops, u, seed_amp, prof.Omega)
    if apply_filter:
        u = normalize(xp, ops.filter(u))
    N = ops.N
    S = xp.zeros((14, N, N, N))
    S[0:4] = u
    u = S[0:4]
    S[5] = prof.Omega * u[2]
    S[6] = -prof.Omega * u[1]
    dx, dy, dz = ops.D(u, 0), ops.D(u, 1), ops.D(u, 2)
    b, j = ops.bj(u, dx, dy, dz)
    del dx, dy, dz
    n0 = len(ops.cg_iters)
    a = ops.helm(GW * b)
    S[11:14] = -ops.grad(a)
    del a, b
    if w_source == "discrete":
        # exact discrete Proca inverse (D x D x + m^2) w = g Omega j_D:
        # w = (m^2 - D.D)^-1 [s - D(D.s)/m^2]; the second term is the Leibniz defect of D.j_D
        s = GW * prof.Omega * j
        wd, ds = proca_inverse(ops, s)
        s2 = ops.wsum((s * s).sum(axis=0))
        ds2 = ops.wsum(ds * ds)
        g2 = math.fsum(ops.wsum(ops.D(s[i], ax) ** 2) for i in range(3) for ax in range(3))
        # ||D.j||/||j|| has the dimension of an inverse length (unit 1/m_pi); the second number is
        # dimensionless: divergence relative to the full gradient tensor of the same current
        info["div_j_rel"] = math.sqrt(ds2 / s2)
        info["div_j_over_grad_j"] = math.sqrt(ds2 / g2)
        S[8:11] = wsign * wd
        del s, ds, wd
    else:
        S[8] = wsign * wprof[0]
        S[9] = wsign * wprof[1]
    info["cg_iters"] = ops.cg_iters[n0:]
    info["build_seconds"] = time.perf_counter() - t0
    if keep_profile_w:
        info["Q_tor_profile_w"] = GW * ops.wsum(wprof[0] * j[0] + wprof[1] * j[1])
        dw = S[8:10] - wsign * wprof
        info["w_discrete_minus_profile_rel"] = math.sqrt(
            ops.wsum((dw * dw).sum(axis=0)) / ops.wsum((wprof * wprof).sum(axis=0)))
    return S, info


def sponge(ops, r_in, r_out, gmax):
    xp = ops.xp
    r = xp.sqrt(ops.x[0] ** 2 + ops.x[1] ** 2 + ops.x[2] ** 2)
    s = xp.clip((r - r_in) / (r_out - r_in), 0.0, 1.0)
    return gmax * s * s * (3.0 - 2.0 * s)


def stationarity(ops, S, Omega, gam=0.0, mag=1.0):
    """Relative residuals of the discrete equations on the reconstructed rotor."""
    xp = ops.xp
    K = xp.zeros_like(S)
    rhs_accumulate(ops, S, K, 1.0, gam, mag)
    u, v, w, E = fields_of(S)
    acc = xp.zeros_like(u)
    acc[1] = -Omega**2 * u[1]
    acc[2] = -Omega**2 * u[2]
    nrm = math.sqrt(ops.wsum((acc * acc).sum(axis=0)))
    d = K[4:8] - acc
    return dict(
        pion=math.sqrt(ops.wsum((d * d).sum(axis=0))) / nrm,
        pion_abs_l2=math.sqrt(ops.wsum((d * d).sum(axis=0))),
        E_t=math.sqrt(ops.wsum((K[11:14] ** 2).sum(axis=0)) / ops.wsum(((MV2 * w) ** 2).sum(axis=0))),
        w_t=math.sqrt(ops.wsum((K[8:11] ** 2).sum(axis=0)) / ops.wsum((E * E).sum(axis=0))),
    )


def free_pool(ops):
    if ops.gpu:
        ops.xp.get_default_memory_pool().free_all_blocks()


# ----------------------------------------------------------------------------
# stage 1
# ----------------------------------------------------------------------------
def stage1_entry(xp, prof, N, hmin, beta, resid=True, sponge_par=None):
    ref = REF[prof.branch]
    ops = Ops(xp, N, hmin, beta)
    t0 = time.perf_counter()
    ent = dict(grid=ops.describe())
    rot = ref["E"] - M_STATIC
    for filt in (True, False):
        S, info = make_initial(ops, prof, apply_filter=filt, keep_profile_w=not filt)
        d = diagnostics(ops, S, prof.Omega)
        rec = dict(B=d["B"], Q=d["Q"], Q_pi=d["Q_pi"], Q_tor=d["Q_tor"], H=d["H"], R=d["R"],
                   H_parts=d["H_parts"], cont_rel=d["cont_rel"], dHdt_defect=d["dHdt_defect"],
                   div_j_rel=info["div_j_rel"], div_j_over_grad_j=info["div_j_over_grad_j"],
                   r_rms=d["r_rms"], harm4=math.hypot(*d["harm"][3]),
                   errB=d["B"] - 1.0, errQ=(d["Q"] - ref["J"]) / ref["J"],
                   errH_rot=(d["H"] - ref["E"]) / rot,
                   errQtor=(d["Q_tor"] - ref["Omega"] * ref["Ltor"]) / (ref["Omega"] * ref["Ltor"]),
                   errQpi=(d["Q_pi"] - ref["Omega"] * ref["Lpi"]) / (ref["Omega"] * ref["Lpi"]),
                   errR=d["R"] - (ref["E"] - ref["Omega"] * ref["J"]), cg_iters=info["cg_iters"])
        if resid:
            rec["stationarity"] = stationarity(ops, S, prof.Omega)
        if not filt:
            u, v, w, E = fields_of(S)
            rec["Q_tor_profile_w"] = info["Q_tor_profile_w"]
            rec["w_discrete_minus_profile_rel"] = info["w_discrete_minus_profile_rel"]
            if sponge_par is not None:
                gam = sponge(ops, *sponge_par)
                Kt = xp.zeros_like(S)
                pe, pq, pe1 = rhs_accumulate(ops, S, Kt, 0.0, gam)
                rec["sponge_drain_rate_E"], rec["sponge_drain_rate_Q"] = pe, pq
                rec["sponge_drain_rate_E_v1_integrand"] = pe1
                del gam, Kt
            if resid:
                rec["stationarity_mag_flip"] = stationarity(ops, S, prof.Omega, mag=-1.0)["pion"]
                rec["stationarity_mag_drop"] = stationarity(ops, S, prof.Omega, mag=0.0)["pion"]
            # reversal control at t=0
            S[8:11] *= -1.0
            dr = diagnostics(ops, S, prof.Omega, light=True)
            rec["reversal"] = dict(dH_rel=(dr["H"] - d["H"]) / d["H"], dQ=dr["Q"] - d["Q"],
                                   dQ_over_minus2OmegaLtor=(dr["Q"] - d["Q"]) / (-2 * ref["Omega"] * ref["Ltor"]))
            rec["pass"] = dict(B=abs(rec["errB"]) < TARGETS["B"], Q=abs(rec["errQ"]) < TARGETS["Q"],
                               H=abs(rec["errH_rot"]) < TARGETS["H_rot"], Qtor=abs(rec["errQtor"]) < TARGETS["Qtor"])
            if resid:
                sv = rec["stationarity"]
                rec["pass"]["vector_stationarity"] = bool(sv["E_t"] < VEC_GATE and sv["w_t"] < VEC_GATE)
            rec["pass_all"] = all(rec["pass"].values())
        ent["filtered" if filt else "production"] = rec
        del S
        free_pool(ops)
    ent["seconds"] = time.perf_counter() - t0
    del ops
    return ent


def fmt_s1(tag, e):
    g, r = e["grid"], e["production"]
    st = r.get("stationarity", {}).get("pion")
    sv = r.get("stationarity", {})
    vec = f" E_t={sv['E_t']:.1e} w_t={sv['w_t']:.1e} divj={r['div_j_rel']:.1e}/{r['div_j_over_grad_j']:.1e}" if sv else ""
    return (f"{tag:6s} N={g['N']:3d} hmin={g['h_min']:.4f} beta={g['beta']:.1f} half={g['half_width']:6.2f} "
            f"B-1={r['errB']:+.2e} dQ/J={r['errQ']:+.2e} dH/rot={r['errH_rot']:+.2e} dQtor={r['errQtor']:+.2e} "
            f"dR={r['errR']:+.2e} cont={r['cont_rel']:.1e} stat={'%.2e' % st if st is not None else '   -   '} "
            f"{vec} pass={r['pass_all']} ({e['seconds']:.0f}s)")


# ----------------------------------------------------------------------------
# evolution
# ----------------------------------------------------------------------------
def run_evolution(xp, prof, a):
    ref = REF[prof.branch]
    Omega = prof.Omega
    ops = Ops(xp, a.N, a.hmin, a.beta)
    turns = a.turns
    T = turns * 2.0 * math.pi / ref["Omega"]
    if a.nsteps:
        nsteps, every = a.nsteps, a.every  # explicit (time-step series with identical sampling times)
        if nsteps % every:
            raise ValueError("--nsteps must be a multiple of --every")
    else:
        nsteps = int(math.ceil(T / (a.cfl * a.hmin)))
        every = max(1, nsteps // a.nsamp)
        nsteps = int(math.ceil(nsteps / every)) * every
    dt = T / nsteps
    gam = sponge(ops, a.sponge_in, a.sponge_out, a.gamma)
    t_wall = time.perf_counter()
    seeded = bool(a.delta or a.seed_amp)
    S, info = make_initial(ops, prof, delta=a.delta, seed_amp=a.seed_amp, wsign=a.wsign,
                           apply_filter=bool(a.filter_every))
    u0 = S[0:4].copy()
    ueq = None
    if seeded:
        Seq, _ = make_initial(ops, prof, apply_filter=bool(a.filter_every))
        ueq = Seq[0:4].copy()
        del Seq
        free_pool(ops)
    vac_norm = math.sqrt(ops.wsum(((u0[0] - 1.0) ** 2) + (u0[1:] ** 2).sum(axis=0)))
    # reference for the translation-projected deviation: the unseeded equilibrium (seeded runs)
    # or the run's own initial rotor (unseeded runs)
    tr = translation_frame(ops, ueq if seeded else u0)
    tr_ref = "unseeded equilibrium" if seeded else "own u(0)"
    budget = bool(a.budget)
    K = xp.zeros_like(S)
    keys = ["t", "H", "Q", "Q_pi", "Q_tor", "B", "R", "E_abs", "Q_abs", "gauss_rel", "cont_rel", "cont_max",
            "dHdt_defect",
            "proj_norm", "proj_tan", "filt_norm", "ov_mod", "phase", "shape", "ov_mod_eq", "phase_eq", "shape_eq",
            "r_rms", "cx", "cy", "cz", "zasym", "tilt_x", "tilt_y", "h1o_re", "h1o_im", "dH_filter", "dQ_filter",
            "E_abs_v1_integrand", "dev_raw", "dev_perp", "dev_perp_pythagoras", "tr_ox", "tr_oy", "tr_oz",
            "tr_ax", "tr_ay", "tr_az", "bud_defect_H", "bud_proj_H", "bud_proj_Q"]
    keys += [f"h{m}_{p}" for m in range(1, 5) for p in ("re", "im")]
    keys += [f"hz{m}_{p}" for m in range(2, 5) for p in ("re", "im")]
    ser = {k: [] for k in keys}
    st = new_acc()
    st.update(pn=0.0, pt=0.0, fn=0.0, ph=0.0, ph_eq=0.0, lastp=None, lastp_eq=None)

    def sample(t, pre=None):
        d = diagnostics(ops, S, Omega, u0=u0, ueq=ueq, tr=tr)
        ser["E_abs_v1_integrand"].append(st["E1"])
        ser["dev_raw"].append(d["tr"]["raw"] / vac_norm)
        ser["dev_perp"].append(d["tr"]["perp"] / vac_norm)
        ser["dev_perp_pythagoras"].append(d["tr"]["pythagoras"] / vac_norm)
        for i, c in enumerate("xyz"):
            ser["tr_o" + c].append(d["tr"]["overlap"][i] / vac_norm**2)
            ser["tr_a" + c].append(d["tr"]["displacement"][i])
        ser["bud_defect_H"].append(st["D"] if budget else None)
        ser["bud_proj_H"].append(st["pH"] if budget else None)
        ser["bud_proj_Q"].append(st["pQ"] if budget else None)
        for tag in ("", "_eq"):
            if "phase" + tag not in d:
                ser["ov_mod" + tag].append(None)
                ser["phase" + tag].append(None)
                ser["shape" + tag].append(None)
                continue
            p = d["phase" + tag]
            lk, ak = "lastp" + tag, "ph" + tag
            if st[lk] is None:
                st[ak] = p
            else:
                dp = p - st[lk]
                dp -= 2.0 * math.pi * round(dp / (2.0 * math.pi))
                st[ak] += dp
            st[lk] = p
            ser["phase" + tag].append(st[ak])
            ser["ov_mod" + tag].append(d["ov_mod" + tag])
            ser["shape" + tag].append(d["shape" + tag] / vac_norm)
        for k in ("H", "Q", "Q_pi", "Q_tor", "B", "R", "gauss_rel", "cont_rel", "cont_max", "dHdt_defect",
                  "r_rms", "zasym"):
            ser[k].append(d[k])
        ser["t"].append(t)
        ser["E_abs"].append(st["E"])
        ser["Q_abs"].append(st["Q"])
        ser["proj_norm"].append(st["pn"])
        ser["proj_tan"].append(st["pt"])
        ser["filt_norm"].append(st["fn"])
        st["pn"] = st["pt"] = st["fn"] = 0.0
        ser["cx"].append(d["centroid"][0])
        ser["cy"].append(d["centroid"][1])
        ser["cz"].append(d["centroid"][2])
        ser["tilt_x"].append(d["tilt"][0])
        ser["tilt_y"].append(d["tilt"][1])
        ser["h1o_re"].append(d["harm1_origin"][0])
        ser["h1o_im"].append(d["harm1_origin"][1])
        for m in range(1, 5):
            ser[f"h{m}_re"].append(d["harm"][m - 1][0])
            ser[f"h{m}_im"].append(d["harm"][m - 1][1])
        for m in range(2, 5):
            ser[f"hz{m}_re"].append(d["harm_zodd"][m - 2][0])
            ser[f"hz{m}_im"].append(d["harm_zodd"][m - 2][1])
        ser["dH_filter"].append(0.0 if pre is None else d["H"] - pre["H"])
        ser["dQ_filter"].append(0.0 if pre is None else d["Q"] - pre["Q"])
        return d

    d0 = sample(0.0)
    print(f"[{a.label}] N={a.N} hmin={a.hmin} beta={a.beta} half={ops.half:.2f} dt={dt:.5f} steps={nsteps} "
          f"H0={d0['H']:.8f} Q0={d0['Q']:.8f} B0={d0['B']:.8f} shape_eq0={ser['shape_eq'][0]}", flush=True)
    blown = None
    for n in range(1, nsteps + 1):
        en, et = step(ops, S, K, dt, gam, a.mag, st, budget=budget)
        st["pn"], st["pt"] = max(st["pn"], en), max(st["pt"], et)
        smp = (n % every == 0)
        pre = None
        if a.filter_every and n % a.filter_every == 0:
            if smp:
                pre = diagnostics(ops, S, Omega, light=True)
            for i in range(14):
                S[i] = ops.filter(S[i])
            en, et = project(ops, S)
            st["fn"] = max(st["fn"], en)
        if not math.isfinite(en) or en > 0.5:
            blown = n * dt
            print(f"[{a.label}] BLOW-UP at t={blown:.3f}", flush=True)
            break
        if smp:
            d = sample(n * dt, pre)
            if not math.isfinite(d["H"]):
                blown = n * dt
                break
            if (n // every) % 20 == 0:
                print(f"[{a.label}] t={n*dt:8.3f} dH={d['H']+st['E']-d0['H']:+.3e} dQ={d['Q']+st['Q']-d0['Q']:+.3e} "
                      f"B={d['B']:.6f} ph_err={ser['phase'][-1]+Omega*n*dt:+.4f} shape={ser['shape'][-1]:.4e} "
                      f"cont={d['cont_rel']:.2e} wall={time.perf_counter()-t_wall:.0f}s", flush=True)
    wall = time.perf_counter() - t_wall
    cfg = dict(label=a.label, branch=prof.branch, npz=os.path.basename(prof.path), npz_sha256=prof.sha256,
               script_sha256=SCRIPT_SHA256, budget=budget, translation_reference=tr_ref,
               translation_gram_over_vacnorm2=(tr["G"] / vac_norm**2).tolist(),
               absorbed="P = int gamma [v.v + E.(E + D w0)], Qdot = int gamma v.Tu, Runge-Kutta weights",
               grid=ops.describe(), dt=dt, nsteps=nsteps, sample_every=every, T=T, turns=turns, cfl=a.cfl,
               integrator="Carpenter-Kennedy LSRK4(5), 2N storage",
               sponge=dict(form="gamma(r)=gmax*smoothstep((r-r_in)/(r_out-r_in)) on v and E",
                           r_in=a.sponge_in, r_out=a.sponge_out, gmax=a.gamma),
               filter_every=a.filter_every, mag_sign=a.mag, init=info, Omega_ref=ref["Omega"],
               tail_amplitudes=prof.tail, tail_source=prof.tail_source, vac_norm=vac_norm,
               w_choice="exact discrete Proca inverse (DxDx+m_V^2) w = g Omega j_D, "
                        "w=(m^2-D.D)^-1[s-D(D.s)/m^2] (not the interpolated profile)",
               gauss="w0=(g b_D-D.E)/m_V^2 every stage: residual identically zero; continuity defect recorded")
    return dict(config=cfg, series=ser, blown_up_at=blown, wall_seconds=wall)


# ----------------------------------------------------------------------------
# analysis of a run
# ----------------------------------------------------------------------------
def peaks(t, y, nmax=3):
    t = np.asarray(t)
    y = np.asarray(y, dtype=complex)
    y = y - np.polyval(np.polyfit(t, y.real, 1), t) - 1j * np.polyval(np.polyfit(t, y.imag, 1), t)
    if np.max(np.abs(y)) == 0:
        return []
    win = np.hanning(len(t))
    F = np.fft.fft(y * win) / win.sum()
    om = 2 * np.pi * np.fft.fftfreq(len(t), t[1] - t[0])
    a = np.abs(F)
    idx = [i for i in range(len(a)) if a[i] >= a[i - 1] and a[i] >= a[(i + 1) % len(a)]]
    idx.sort(key=lambda i: -a[i])
    return [dict(omega=float(om[i]), amp=float(a[i])) for i in idx[:nmax]]


def growth(t, amp, t_start, T8, t_seed_end):
    t = np.asarray(t)
    amp = np.abs(np.asarray(amp, dtype=float))
    sel = t >= t_start
    if sel.sum() < 4:
        return dict(gamma=None, gamma_T8=None, passed=None, note="run shorter than the fit window")
    floor = max(float(amp.max()) * 1e-12, 1e-300)
    gma = float(np.polyfit(t[sel], np.log(amp[sel] + floor), 1)[0])
    env0 = float(amp[t <= t_seed_end].max())
    late = float(amp[sel].max())
    nt = 8
    edges = np.linspace(0.0, t[-1], nt + 1)
    rms = [float(np.sqrt(np.mean(amp[(t >= edges[i]) & (t <= edges[i + 1])] ** 2))) for i in range(nt)]
    mono = all(rms[i + 1] > rms[i] for i in range(2, nt - 1))
    ok_rate = abs(gma) * T8 < math.log(2.0)
    ok_bound = (late <= 2.0 * env0) and not mono
    return dict(gamma=gma, gamma_T8=gma * T8, env_first2turns=env0, max_last6turns=late, per_turn_rms=rms,
                monotone_growth_last6=mono, pass_rate=bool(ok_rate), pass_bounded=bool(ok_bound),
                passed=bool(ok_rate or ok_bound))


def analyse(run):
    cfg, s = run["config"], run["series"]
    ref = REF[cfg["branch"]]
    rot = ref["E"] - M_STATIC
    t = np.array(s["t"])
    T8 = cfg["T"]
    ph = np.array(s["phase"])
    out = dict(label=cfg["label"], complete=run["blown_up_at"] is None and abs(t[-1] - T8) < 1e-6,
               blown_up_at=run["blown_up_at"], wall_seconds=run["wall_seconds"], n_samples=len(t))
    H, Q = np.array(s["H"]), np.array(s["Q"])
    Ea, Qa = np.array(s["E_abs"]), np.array(s["Q_abs"])
    out["H0"], out["Q0"], out["Q0_pi"], out["Q0_tor"], out["B0"] = H[0], Q[0], s["Q_pi"][0], s["Q_tor"][0], s["B"][0]
    om = -float(np.polyfit(t, ph, 1)[0])
    out["Omega_fit"] = om
    out["Omega_rel_err"] = (om - ref["Omega"]) / ref["Omega"]
    half = len(t) // 2
    out["Omega_fit_first_half"] = -float(np.polyfit(t[:half], ph[:half], 1)[0])
    out["Omega_fit_second_half"] = -float(np.polyfit(t[half:], ph[half:], 1)[0])
    perr = ph + ref["Omega"] * t
    out["max_phase_err"] = float(np.max(np.abs(perr)))
    out["final_phase_err"] = float(perr[-1])
    cq = (Q + Qa - Q[0]) / Q[0]
    ch = (H + Ea - H[0]) / rot
    out["corrected_dQ_rel_max"], out["corrected_dQ_rel_final"] = float(np.max(np.abs(cq))), float(cq[-1])
    out["corrected_dH_rot_max"], out["corrected_dH_rot_final"] = float(np.max(np.abs(ch))), float(ch[-1])
    out["raw_dQ_rel_final"] = float((Q[-1] - Q[0]) / Q[0])
    out["raw_dH_rot_final"] = float((H[-1] - H[0]) / rot)
    out["absorbed_E_over_rot"] = float(Ea[-1] / rot)
    Ea1 = np.array(s["E_abs_v1_integrand"])
    ch1 = (H + Ea1 - H[0]) / rot
    out["v1_integrand"] = dict(absorbed_E_over_rot=float(Ea1[-1] / rot),
                               corrected_dH_rot_max=float(np.max(np.abs(ch1))), corrected_dH_rot_final=float(ch1[-1]),
                               absorbed_difference_over_rot=float((Ea[-1] - Ea1[-1]) / rot))
    out["absorbed_Q_over_Q0"] = float(Qa[-1] / Q[0])
    ne = cfg["sample_every"] / max(cfg["filter_every"], 1) if cfg["filter_every"] else 0.0
    out["filter_dH_rot_cumulative_est"] = float(np.sum(s["dH_filter"]) * ne / rot)
    out["filter_dQ_rel_cumulative_est"] = float(np.sum(s["dQ_filter"]) * ne / Q[0])
    out["max_B_err"] = float(np.max(np.abs(np.array(s["B"]) - 1.0)))
    out["max_gauss_rel"] = float(np.max(s["gauss_rel"]))
    out["max_continuity_defect_rel"] = float(np.max(s["cont_rel"]))
    out["time_integral_continuity_defect_rel"] = float(np.trapezoid(s["cont_rel"], t))
    out["energy_defect_integral_over_rot"] = float(np.trapezoid(s["dHdt_defect"], t) / rot)
    out["max_proj_norm"] = float(np.max(s["proj_norm"]))
    out["max_proj_tan"] = float(np.max(s["proj_tan"]))
    out["max_filter_norm_defect"] = float(np.max(s["filt_norm"]))
    out["max_shape"] = float(np.max(s["shape"]))
    out["final_shape"] = float(s["shape"][-1])
    out["min_overlap_ratio"] = float(np.min(np.array(s["ov_mod"]) / s["ov_mod"][0]))
    out["R_drift"] = float(s["R"][-1] - s["R"][0])
    out["centroid_final"] = [s["cx"][-1], s["cy"][-1], s["cz"][-1]]
    out["centroid_max_abs"] = float(max(np.max(np.abs(s[k])) for k in ("cx", "cy", "cz")))
    out["pass_a"] = bool(out["complete"] and out["corrected_dQ_rel_max"] < 1e-2 and out["corrected_dH_rot_max"] < 1e-2)
    out["pass_b_rate"] = bool(out["complete"] and abs(out["Omega_rel_err"]) < 1e-2)
    amps = {f"harm_m{m}": np.hypot(s[f"h{m}_re"], s[f"h{m}_im"]) for m in range(1, 5)}
    amps.update({f"harm_zodd_m{m}": np.hypot(s[f"hz{m}_re"], s[f"hz{m}_im"]) for m in range(2, 5)})
    amps["tilt"] = np.hypot(s["tilt_x"], s["tilt_y"])
    amps["zasym"] = np.abs(s["zasym"])
    amps["shape_own"] = np.array(s["shape"])
    cen = np.sqrt(np.array(s["cx"]) ** 2 + np.array(s["cy"]) ** 2 + np.array(s["cz"]) ** 2)
    out["centroid_velocity_fit"] = [float(np.polyfit(t, s[k], 1)[0]) for k in ("cx", "cy", "cz")]
    if s["shape_eq"][0] is not None:
        amps["shape_vs_equilibrium"] = np.array(s["shape_eq"])
    t6 = T8 * 2.0 / cfg["turns"]
    out["growth"] = {k: growth(t, v, t6, T8, t6) for k, v in amps.items()}
    out["amp_initial"] = {k: float(v[0]) for k, v in amps.items()}
    out["amp_max"] = {k: float(v.max()) for k, v in amps.items()}
    sig = {f"harm_m{m}": np.array(s[f"h{m}_re"]) + 1j * np.array(s[f"h{m}_im"]) for m in range(1, 5)}
    sig.update({f"harm_zodd_m{m}": np.array(s[f"hz{m}_re"]) + 1j * np.array(s[f"hz{m}_im"]) for m in range(2, 5)})
    sig["tilt"] = np.array(s["tilt_x"]) + 1j * np.array(s["tilt_y"])
    sig["zasym"] = np.array(s["zasym"])
    sig["shape_own"] = np.array(s["shape"])
    sig["r_rms"] = np.array(s["r_rms"])
    sig["phase_err"] = perr
    sig["Q_pi"] = np.array(s["Q_pi"])
    out["spectral_peaks"] = {k: peaks(t, v) for k, v in sig.items()}
    out["freq_resolution"] = 2 * math.pi / T8
    # translation-projected deviation from the reference rotor (additional; not one of the
    # pre-fixed monitors and not part of pass_c)
    raw, perp = np.array(s["dev_raw"]), np.array(s["dev_perp"])
    disp = np.array([s["tr_ax"], s["tr_ay"], s["tr_az"]])
    cenv = np.array([s["cx"], s["cy"], s["cz"]])
    last = t >= T8 * (1.0 - 1.0 / cfg["turns"])
    rms = lambda y: float(np.sqrt(np.mean(np.asarray(y)[last] ** 2)))
    trn = np.sqrt(np.maximum(raw**2 - perp**2, 0.0))
    out["translation_projected"] = dict(
        reference=cfg["translation_reference"],
        growth_projected=growth(t, perp, t6, T8, t6), growth_raw=growth(t, raw, t6, T8, t6),
        growth_translation_component=growth(t, trn, t6, T8, t6),
        initial_raw=float(raw[0]), initial_projected=float(perp[0]),
        last_turn_rms_raw=rms(raw), last_turn_rms_projected=rms(perp), last_turn_rms_translation_component=rms(trn),
        max_projected=float(perp.max()), final_raw=float(raw[-1]), final_projected=float(perp[-1]),
        displacement_initial=[float(x) for x in disp[:, 0]], displacement_final=[float(x) for x in disp[:, -1]],
        displacement_velocity_fit=[float(np.polyfit(t, disp[i], 1)[0]) for i in range(3)],
        centroid_initial=[float(x) for x in cenv[:, 0]], centroid_final=[float(x) for x in cenv[:, -1]],
        max_abs_displacement_increment_minus_centroid_increment=float(
            np.max(np.abs((disp - disp[:, :1]) - (cenv - cenv[:, :1])))),
        max_abs_direct_minus_pythagoras=float(np.max(np.abs(perp - np.array(s["dev_perp_pythagoras"])))))
    if cfg.get("budget"):
        bD, bP, bQ = np.array(s["bud_defect_H"]), np.array(s["bud_proj_H"]), np.array(s["bud_proj_Q"])
        rem = H + Ea - H[0] - bD - bP
        remq = Q + Qa - Q[0] - bQ
        out["energy_budget_over_rot"] = dict(
            raw_dH_final=float((H[-1] - H[0]) / rot), absorbed_final=float(Ea[-1] / rot),
            corrected_final=float(ch[-1]), corrected_max=float(np.max(np.abs(ch))),
            continuity_defect_final=float(bD[-1] / rot), continuity_defect_max=float(np.max(np.abs(bD)) / rot),
            projection_final=float(bP[-1] / rot), projection_max=float(np.max(np.abs(bP)) / rot),
            remainder_final=float(rem[-1] / rot), remainder_max=float(np.max(np.abs(rem)) / rot),
            v1_integrand_corrected_final=float(ch1[-1]),
            note="corrected = raw + absorbed = continuity defect + projection + remainder (time truncation)")
        out["charge_budget_rel"] = dict(
            raw_dQ_final=float((Q[-1] - Q[0]) / Q[0]), absorbed_final=float(Qa[-1] / Q[0]),
            corrected_final=float(cq[-1]), corrected_max=float(np.max(np.abs(cq))),
            projection_final=float(bQ[-1] / Q[0]), projection_max=float(np.max(np.abs(bQ)) / Q[0]),
            remainder_final=float(remq[-1] / Q[0]), remainder_max=float(np.max(np.abs(remq)) / Q[0]),
            note="remainder = grid anisotropy (no discrete rotation symmetry) + time truncation")
    out["pass_c"] = bool(all(bool(g["passed"]) for g in out["growth"].values()))
    out["c_failed_monitors"] = [k for k, g in out["growth"].items() if not g["passed"]]
    # the brief's monitors: harmonics, z-asymmetry, tilt and the deviation from the run's own u(0);
    # "shape_vs_equilibrium" (deviation from the unseeded rotor) is an additional, stricter monitor
    out["pass_c_brief_monitors"] = bool(all(bool(g["passed"]) for k, g in out["growth"].items()
                                            if k != "shape_vs_equilibrium"))
    # centroid displacement is a translation (exact symmetry, neutral); reported, not part of (c)
    out["centroid_growth"] = growth(t, cen, t6, T8, t6)
    return out


# ----------------------------------------------------------------------------
# self test (CPU or GPU, seconds)
# ----------------------------------------------------------------------------
def selftest(xp):
    rng = np.random.default_rng(7)
    res = {}
    # cross4 against numpy determinants
    v = rng.standard_normal((4, 4, 50))
    c = cross4(v[1], v[2], v[3])
    det = np.array([np.linalg.det(v[:, :, i]) for i in range(50)])
    res["cross4_det_err"] = float(np.max(np.abs(sum(v[0, a] * c[a] for a in range(4)) - det)))
    # LSRK order on y' = i y
    errs = []
    for n in (20, 40):
        y, k, h = 1.0 + 0j, 0j, 2.0 / n
        for _ in range(n):
            for s in range(5):
                k = RK_A[s] * k + h * 1j * y
                y = y + RK_B[s] * k
        errs.append(abs(y - np.exp(2j)))
    res["lsrk_order"] = float(math.log2(errs[0] / errs[1]))
    ops = Ops(xp, 21, 0.5, 2.0)
    N = ops.N
    f = xp.asarray(rng.standard_normal((N, N, N)))
    g = xp.asarray(rng.standard_normal((N, N, N)))
    res["D_skew"] = max(abs(ops.wdot(f, ops.D(g, ax)) + ops.wdot(ops.D(f, ax), g)) for ax in range(3))
    res["D_commute"] = float(xp.abs(ops.D(ops.D(f, 0), 2) - ops.D(ops.D(f, 2), 0)).max())
    a = ops.helm(f)
    res["cg_residual"] = float(xp.abs(MV2 * a - ops.lap(a) - f).max())
    opu = Ops(xp, 21, 0.5, 0.0)
    xs = opu.x[0] + 0 * opu.x[1] + 0 * opu.x[2]
    kx = 2 * math.pi * 3 / opu.box
    res["D_exact_on_mode"] = float(xp.abs(opu.D(xp.sin(kx * xs), 0) - kx * xp.cos(kx * xs)).max())
    a = opu.helm(f)
    res["fft_helm_residual"] = float(xp.abs(MV2 * a - opu.lap(a) - f).max())
    # random smooth state: dH/dt = g<w0, continuity defect> identity, kernel-vs-array agreement
    S = xp.asarray(rng.standard_normal((14, N, N, N)))
    for i in range(14):
        S[i] = ops.filter(ops.filter(S[i]))
    sm = xp.exp(-(ops.x[0] ** 2 + ops.x[1] ** 2 + ops.x[2] ** 2) / 8.0)
    S *= 0.3 * sm
    S[0] += 1.0
    project(ops, S)
    K = xp.zeros_like(S)
    rhs_accumulate(ops, S, K, 1.0, 0.0)
    eps = 1e-4
    hp = diagnostics(ops, S + eps * K, 0.0, light=True)["H"]
    hm = diagnostics(ops, S - eps * K, 0.0, light=True)["H"]
    d0 = diagnostics(ops, S, 0.0)
    h0 = d0["H"]
    res["dHdt_fd"] = (hp - hm) / (2 * eps)
    res["dHdt_defect_formula"] = d0["dHdt_defect"]
    res["dHdt_identity_err_over_H"] = abs(res["dHdt_fd"] - res["dHdt_defect_formula"]) / h0
    res["constraint_rate"] = float(xp.abs((S[0:4] * K[4:8]).sum(axis=0) + (S[4:8] ** 2).sum(axis=0)).max())
    if ops.gpu:
        u, v_, w_, E_ = fields_of(S)
        dx, dy, dz = ops.D(u, 0), ops.D(u, 1), ops.D(u, 2)
        lap = ops.lap(u)
        Bw, _ = ops.curl_div(w_, want_div=False)
        r1 = ops.force(u, v_, dx, dy, dz, lap, E_, Bw, 0.0, 1.0)
        b, j = ops.bj(u, dx, dy, dz)
        ops.gpu = False
        r2 = ops.force(u, v_, dx, dy, dz, lap, E_, Bw, 0.0, 1.0)
        b2, j2 = ops.bj(u, dx, dy, dz)
        ops.gpu = True
        res["kernel_vs_array"] = float(max([xp.abs(x - y).max() for x, y in zip(r1, r2)]
                                           + [xp.abs(b - b2).max(), xp.abs(j - j2).max(), xp.abs(b - r1[2]).max()]))
    # time-step convergence of the state itself (dt vs dt/2 against dt/4)
    sols = []
    for n in (4, 8, 16):
        Sx = S.copy()
        Kx = xp.zeros_like(Sx)
        for _ in range(n):
            for s in range(5):
                Kx *= RK_A[s]
                rhs_accumulate(ops, Sx, Kx, 0.2 / n, 0.0)
                Sx += RK_B[s] * Kx
        sols.append(Sx)
    e1 = float(xp.abs(sols[0] - sols[2]).max())
    e2 = float(xp.abs(sols[1] - sols[2]).max())
    res["rk_state_order"] = math.log2(e1 / e2)
    H_of = lambda o, X: diagnostics(o, X, 0.0, light=True)["H"]
    Q_of = lambda o, X: diagnostics(o, X, 0.0, light=True)["Q"]
    # --- review item 1 (reviewer's test): vacuum u, v=w=0, E=(cos x,0,0), unit damping, 21^3 box 2 pi
    opr = Ops(xp, 21, 2.0 * math.pi / 21, 0.0)
    Xr = opr.x[0] + 0 * opr.x[1] + 0 * opr.x[2]
    Sr = xp.zeros((14, 21, 21, 21))
    Sr[0] = 1.0
    Sr[11] = xp.cos(Xr)
    Kr = xp.zeros_like(Sr)
    pr, _, pr1 = rhs_accumulate(opr, Sr, Kr, 1.0, xp.ones((21, 21, 21)))
    res["review1_vacuum_minus_dHdt_fd"] = -(H_of(opr, Sr + eps * Kr) - H_of(opr, Sr - eps * Kr)) / (2 * eps)
    res["review1_vacuum_P_absorbed"] = pr
    res["review1_vacuum_P_v1_integrand"] = pr1
    # --- damped identities on the non-trivial state (u gradients, v, w, E; sponge over the fields)
    gam = sponge(ops, 1.0, 5.0, 0.8)
    Kd = xp.zeros_like(S)
    pd, qd, pd1 = rhs_accumulate(ops, S, Kd, 1.0, gam)
    fdH = (H_of(ops, S + eps * Kd) - H_of(ops, S - eps * Kd)) / (2 * eps)
    fdQ = (Q_of(ops, S + eps * Kd) - Q_of(ops, S - eps * Kd)) / (2 * eps)
    fdQ0 = (Q_of(ops, S + eps * K) - Q_of(ops, S - eps * K)) / (2 * eps)
    dr = defect_rate(ops, S)
    res["damped_dHdt_fd"], res["damped_P_absorbed"], res["damped_defect_rate"] = fdH, pd, dr
    res["damped_P_v1_integrand"] = pd1
    res["damped_energy_identity_err_over_P"] = abs(fdH + pd - dr) / abs(pd)
    res["damped_energy_identity_err_v1_integrand_over_P"] = abs(fdH + pd1 - dr) / abs(pd)  # mutation control
    res["damped_Qdot_sink_fd"], res["damped_Qdot_absorbed"] = -(fdQ - fdQ0), qd
    res["damped_charge_identity_err_over_Qabs"] = abs((fdQ - fdQ0) + qd) / abs(qd)
    res["defect_rate_4pt_vs_2pt_rel"] = abs(dr - d0["dHdt_defect"]) / abs(dr)
    # time-integrated: H(T) + E_abs(T) - H(0) - int defect - projection jumps -> 0 at the RK order
    Tt, rr, rr1, ab = 0.5, [], [], 0.0
    for n in (8, 16, 32):
        Sx = S.copy()
        Kx = xp.zeros_like(Sx)
        sx = new_acc()
        hi = H_of(ops, Sx)
        for _ in range(n):
            step(ops, Sx, Kx, Tt / n, gam, 1.0, sx, budget=True)
        hf = H_of(ops, Sx)
        rr.append(hf + sx["E"] - hi - sx["D"] - sx["pH"])
        rr1.append(hf + sx["E1"] - hi - sx["D"] - sx["pH"])
        ab = sx["E"]
        res["damped_time_budget_finest"] = dict(dH=hf - hi, absorbed=sx["E"], defect=sx["D"], projection=sx["pH"])
    res["damped_time_identity_residuals"] = rr
    res["damped_time_identity_v1_integrand_residuals"] = rr1
    res["damped_time_identity_order"] = [math.log2(abs(rr[i] / rr[i + 1])) for i in range(2)]
    res["damped_time_identity_rel_finest"] = abs(rr[-1]) / abs(ab)
    res["damped_time_identity_v1_integrand_rel_finest"] = abs(rr1[-1]) / abs(ab)
    del Sx, Kx
    # --- review item 2 (reviewer's test): unit longitudinal cos x source
    s0 = xp.zeros((3, 21, 21, 21))
    s0[0] = xp.cos(Xr)
    for sign, tag in ((-1.0, "corrected"), (1.0, "v1_sign_mutation")):
        wv, _ = proca_inverse(opr, s0, sign)
        res["review2_cosx_residual_" + tag] = float(xp.abs(proca_apply(opr, wv) - s0).max())
    # generic smooth source on the stretched grid (CG path)
    sg = xp.asarray(rng.standard_normal((3, N, N, N)))
    for i in range(3):
        sg[i] = ops.filter(ops.filter(sg[i]))
    sg *= sm
    for sign, tag in ((-1.0, "corrected"), (1.0, "v1_sign_mutation")):
        wv, _ = proca_inverse(ops, sg, sign)
        res["proca_inverse_stretched_rel_residual_" + tag] = float(xp.abs(proca_apply(ops, wv) - sg).max()
                                                                   / xp.abs(sg).max())
    # --- translation-projected deviation: a known small displacement of a smooth localized field
    X3 = [opu.x[0] + 0 * opu.x[1] + 0 * opu.x[2], opu.x[1] + 0 * opu.x[0] + 0 * opu.x[2],
          opu.x[2] + 0 * opu.x[0] + 0 * opu.x[1]]

    def blob(ax, ay, az):
        x, y, z = X3[0] - ax, X3[1] - ay, X3[2] - az
        e = xp.exp(-0.5 * (x * x + y * y + z * z))
        return normalize(xp, xp.stack((1.0 - 2.0 * e, x * e, y * e, 1.3 * z * e)))

    a_true = (0.010, -0.020, 0.005)
    ur = blob(0.0, 0.0, 0.0)
    St = xp.zeros((14, 21, 21, 21))
    St[0:4] = blob(*a_true)
    dtr = diagnostics(opu, St, 0.0, tr=translation_frame(opu, ur))["tr"]
    res["translation_fit_displacement"] = dtr["displacement"]
    res["translation_fit_rel_err"] = max(abs(dtr["displacement"][i] - a_true[i]) for i in range(3)) / 0.020
    res["translation_perp_over_raw"] = dtr["perp"] / dtr["raw"]
    res["translation_direct_minus_pythagoras"] = abs(dtr["perp"] - dtr["pythagoras"])
    ok_review = (abs(res["review1_vacuum_minus_dHdt_fd"] - 165.366809) < 1e-5
                 and abs(res["review1_vacuum_P_absorbed"] - 165.366809) < 1e-5
                 and abs(res["review1_vacuum_P_v1_integrand"] - 124.025107) < 1e-5
                 and res["damped_energy_identity_err_over_P"] < 1e-6
                 and res["damped_energy_identity_err_v1_integrand_over_P"] > 1e-3
                 and res["damped_charge_identity_err_over_Qabs"] < 1e-6
                 and all(3.5 < o < 6.5 for o in res["damped_time_identity_order"])
                 and res["damped_time_identity_rel_finest"] < 1e-5
                 and res["damped_time_identity_v1_integrand_rel_finest"] > 1e-3
                 and res["review2_cosx_residual_corrected"] < 1e-12
                 and abs(res["review2_cosx_residual_v1_sign_mutation"] - 0.5) < 1e-12
                 and res["proca_inverse_stretched_rel_residual_corrected"] < 1e-8
                 and res["proca_inverse_stretched_rel_residual_v1_sign_mutation"] > 1e-3
                 and res["translation_fit_rel_err"] < 0.05 and res["translation_perp_over_raw"] < 0.1
                 and res["translation_direct_minus_pythagoras"] < 1e-9)
    res["pass_review_items"] = bool(ok_review)
    ok = (ok_review and res["cross4_det_err"] < 1e-12 and 3.7 < res["lsrk_order"] < 4.6 and res["D_skew"] < 1e-9
          and res["D_commute"] < 1e-9 and res["D_exact_on_mode"] < 1e-10 and res["cg_residual"] < 1e-8
          and res["fft_helm_residual"] < 1e-10 and res["dHdt_identity_err_over_H"] < 1e-7
          and res["constraint_rate"] < 1e-9 and res.get("kernel_vs_array", 0.0) < 1e-9
          and 3.5 < res["rk_state_order"] < 5.5)
    res["pass"] = bool(ok)
    return res


# ----------------------------------------------------------------------------
# assemble evolution.json
# ----------------------------------------------------------------------------
ROLE = dict(r1="upper free", r2="lower free", r3="upper seeded (m=2 shear + generic)",
            r4="lower seeded (m=2 shear + generic)", r5="upper, spatial Proca field reversed",
            r6="refinement of r3")


def assemble(a):
    runs, extra = {}, {}
    for p in a.inputs:
        r = json.load(open(p))
        r["summary"] = analyse(r)
        lab = r["config"]["label"]
        (runs if lab[:2] in ROLE else extra)[lab[:2] if lab[:2] in ROLE else lab] = r
    sm = {k: r["summary"] for k, r in runs.items()}
    pf = {}
    for k in ("r1", "r2", "r3", "r4"):
        if k in sm:
            pf[k] = dict(a=sm[k]["pass_a"], b_rate=sm[k]["pass_b_rate"])
    for k in ("r3", "r4", "r6"):
        if k in sm:
            pf.setdefault(k, {}).update(c_all_monitors=sm[k]["pass_c"], c_brief_monitors=sm[k]["pass_c_brief_monitors"],
                                        c_failed_monitors=sm[k]["c_failed_monitors"])
    if "r6" in sm:
        pf["r6"].update(a=sm["r6"]["pass_a"], b_rate=sm["r6"]["pass_b_rate"])
    for k in ("r3", "r4", "r6"):
        if k in sm:
            tp = sm[k]["translation_projected"]
            pf[k]["translation_projected_deviation"] = dict(
                gamma_T8=tp["growth_projected"]["gamma_T8"], passed=tp["growth_projected"]["passed"],
                note="additional monitor, not part of c_all_monitors")
    if "r3" in sm and "r6" in sm:
        e3, e6 = sm["r3"]["max_phase_err"], sm["r6"]["max_phase_err"]
        pf["b_refinement"] = dict(phase_err_r3=e3, phase_err_r6=e6,
                                  passed=bool(e6 < e3 or (e3 < 0.02 and e6 < 0.02)))
    if "r1" in sm and "r5" in sm:
        ref = REF["upper"]
        dh = (sm["r5"]["H0"] - sm["r1"]["H0"]) / sm["r1"]["H0"]
        dq = sm["r5"]["Q0"] - sm["r1"]["Q0"]
        tgt = -2.0 * ref["Omega"] * ref["Ltor"]
        same = bool(sm["r5"]["pass_a"] and sm["r5"]["pass_b_rate"])
        pf["d"] = dict(H0_rel_diff=dh, H0_equal=bool(abs(dh) < 1e-10), dQ0=dq, dQ0_target=tgt,
                       dQ0_within_1pct=bool(abs(dq / tgt - 1.0) < 1e-2),
                       r5_pass_a=sm["r5"]["pass_a"], r5_pass_b_rate=sm["r5"]["pass_b_rate"],
                       r5_Omega_fit=sm["r5"]["Omega_fit"], r5_Omega_rel_err=sm["r5"]["Omega_rel_err"],
                       r5_max_shape=sm["r5"]["max_shape"], r5_max_phase_err=sm["r5"]["max_phase_err"],
                       passes_as_same_rotor=same,
                       passed=bool(abs(dh) < 1e-10 and abs(dq / tgt - 1.0) < 1e-2 and not same))
    s1 = {}
    for b in ("upper", "lower"):
        p = f"stage1_{b}.json"
        if os.path.exists(p):
            s1[b] = json.load(open(p))
    notes = json.load(open(a.notes)) if a.notes and os.path.exists(a.notes) else {}
    st_tests = {k: json.load(open(f"selftest_{k}.json")) for k in ("gpu", "cpu") if os.path.exists(f"selftest_{k}.json")}
    shas = {("run " + k): r["config"].get("script_sha256") for k, r in {**runs, **extra}.items()}
    shas.update({("stage1 " + b): d.get("script_sha256") for b, d in s1.items()})
    shas.update({("selftest " + k): d.get("script_sha256") for k, d in st_tests.items()})
    pf["stage1"] = {}
    for b, d in s1.items():
        for e in d["entries"]:
            g = e["grid"]
            role = ("production" if (g["N"] == 135 and g["beta"] == 4.0) else "refined" if g["N"] == 165 else None)
            if role:
                pf["stage1"][f"{b} {role}"] = dict(e["production"]["pass"], pass_all=e["production"]["pass_all"])
    pf["self_tests"] = {k: d["selftest"]["pass"] for k, d in st_tests.items()}
    pf["one_script_version"] = bool(all(v == SCRIPT_SHA256 for v in shas.values()))
    out = dict(
        task="P271 unrestricted 3D evolution of the axial rotating branches (s=3.75 upper, s=0.75 lower)",
        date=time.strftime("%Y-%m-%d"),
        script=dict(name=os.path.basename(__file__), sha256=SCRIPT_SHA256, sha256_recorded_by_each_output=shas),
        self_tests=st_tests, vector_stationarity_gate=VEC_GATE,
        model=dict(f_pi=1.0, m_pi=1.0, m_V=MV, g=GW, M_static=M_STATIC, reference=REF),
        pass_conditions=dict(
            a="corrected |dQ|/Q < 1% and corrected |dH| < 1% of (E_ref - M) over 8 turns (max over the run), runs 1-4",
            b="fitted rate within 1% of Omega_ref, runs 1-4; phase error smaller on r6 than r3 or both < 0.02 rad",
            c="seeded runs: every monitored amplitude has |gamma| T8 < ln 2 on the last 6 turns, or stays below "
              "2x its first-two-turn envelope without monotone per-turn growth",
            d="reversal: H0 equal to r1 to 1e-10, dQ0 = -2 Omega Lambda_tor within 1%, and r5 must not pass (a)-(b)"),
        stage1_targets=TARGETS, stage1=s1, roles=ROLE, pass_fail=pf,
        summaries=sm, runs=runs, supplementary=extra, notes=notes)
    with open(a.out or "evolution.json", "w") as fh:
        json.dump(json.loads(json.dumps(_clean(out), allow_nan=False)), fh, separators=(",", ":"), allow_nan=False)
    print(json.dumps(_clean(pf), indent=1))


def versions(xp):
    import scipy
    v = dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
             backend="numpy" if xp is np else "cupy")
    if xp is not np:
        v["cupy"] = xp.__version__
        v["device"] = xp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    return v


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(x) for k, x in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(x) for x in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.floating, np.integer)):
        o = o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def dump(obj, path):
    with open(path, "w") as fh:
        json.dump(_clean(obj), fh, indent=1, allow_nan=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["selftest", "stage1", "run", "analyse", "assemble"])
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--upper", default="p271_upper.npz")
    ap.add_argument("--lower", default="ax_lower_s0.75.npz")
    ap.add_argument("--branch", default="upper")
    ap.add_argument("--grids", default="45:0.30:3", help="comma list of N:hmin:beta")
    ap.add_argument("--no-resid", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--label", default="run")
    ap.add_argument("--N", type=int, default=45)
    ap.add_argument("--hmin", type=float, default=0.3)
    ap.add_argument("--beta", type=float, default=3.0)
    ap.add_argument("--cfl", type=float, default=0.5)
    ap.add_argument("--turns", type=float, default=8.0)
    ap.add_argument("--nsamp", type=int, default=400)
    ap.add_argument("--delta", type=float, default=0.0)
    ap.add_argument("--seed-amp", type=float, default=0.0)
    ap.add_argument("--wsign", type=float, default=1.0)
    ap.add_argument("--mag", type=float, default=1.0)
    ap.add_argument("--gamma", type=float, default=2.0)
    ap.add_argument("--sponge-in", type=float, default=10.0)
    ap.add_argument("--sponge-out", type=float, default=13.0)
    ap.add_argument("--filter-every", type=int, default=0)
    ap.add_argument("--budget", action="store_true", help="per-step energy/charge budget (slower)")
    ap.add_argument("--nsteps", type=int, default=0, help="explicit number of steps (with --every)")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--inputs", nargs="*", default=[])
    ap.add_argument("--notes", default=None)
    a = ap.parse_args()
    if a.mode == "assemble":
        assemble(a)
        return
    if a.mode == "analyse":
        for p in a.inputs:
            run = json.load(open(p))
            run["summary"] = analyse(run)
            dump(run, p)
            print(p, {k: v for k, v in run["summary"].items()
                      if k not in ("growth", "spectral_peaks", "amp_initial", "amp_max")})
        return
    if a.cpu:
        xp = np
    else:
        import cupy as xp  # type: ignore
    if a.mode == "selftest":
        r = selftest(xp)
        print(json.dumps(r, indent=1))
        if a.out:
            dump(dict(selftest=r, versions=versions(xp), script_sha256=SCRIPT_SHA256), a.out)
        sys.exit(0 if r["pass"] else 1)
    path = a.upper if a.branch == "upper" else a.lower
    prof = Profile(path, a.branch)
    if a.mode == "stage1":
        out = dict(branch=a.branch, npz=os.path.basename(path), npz_sha256=prof.sha256,
                   script_sha256=SCRIPT_SHA256, vector_stationarity_gate=VEC_GATE,
                   reference=REF[a.branch], M_static=M_STATIC, targets=TARGETS,
                   profile=dict(scalar_check=prof.scalar_check, quadrature=prof.quad, tail_fit=prof.tail_fit,
                                tail_used=prof.tail, tail_source=prof.tail_source, kappa=prof.kappa,
                                legendre_fit_err=prof.legendre_fit_err, LMAX=prof.LMAX),
                   versions=versions(xp), entries=[])
        print(json.dumps(out["profile"], indent=1), flush=True)
        for g in a.grids.split(","):
            n, h, b = g.split(":")[:3]
            sp = (a.sponge_in, a.sponge_out, a.gamma)
            e = stage1_entry(xp, prof, int(n), float(h), float(b), resid=not a.no_resid, sponge_par=sp)
            e["sponge_par"] = sp
            out["entries"].append(e)
            print(fmt_s1(a.branch, e), flush=True)
            if a.out:
                dump(out, a.out)
        return
    if a.mode == "run":
        run = run_evolution(xp, prof, a)
        run["versions"] = versions(xp)
        run["summary"] = analyse(run)
        dump(run, a.out or f"run_{a.label}.json")
        sm = run["summary"]
        print({k: v for k, v in sm.items() if k not in ("growth", "spectral_peaks", "amp_initial", "amp_max")})
        print("growth:", {k: [g["gamma_T8"], g["passed"]] for k, g in sm["growth"].items()})
        tp = sm["translation_projected"]
        print("translation-projected:", {k: tp[k] for k in ("reference", "last_turn_rms_raw", "last_turn_rms_projected",
                                                            "displacement_final", "centroid_final")},
              "gamma_T8 projected/raw:", tp["growth_projected"]["gamma_T8"], tp["growth_raw"]["gamma_T8"])
        for k in ("energy_budget_over_rot", "charge_budget_rel", "v1_integrand"):
            if k in sm:
                print(k, sm[k])


if __name__ == "__main__":
    main()
