"""P305. Rebuild the coupled, finite-Landau-level scalar EFT and its flavor tests."""
import argparse
import json
import math
import os
import sys
from pathlib import Path

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
P297 = ROOT / "proposals/P297-lepton-neutrino-pmns/attempts"
sys.path[:0] = [str(ROOT/"scripts"), str(P297/"0002"), str(P297/"0001")]

import numpy as np
from scipy.optimize import least_squares, root
from scipy.special import eval_hermite

from frontier_inputs import DELTA_M_MEV, MESON_INPUT, V_EW
import verify_p297_v2 as flavor

p = flavor.old
data = json.loads((P297/"0002/results.json").read_text())
T = data["row_11_fixed_texture"]["im_tau_opt"]
B = (6e6 / V_EW)**2  # all Hessians in v_EW^2
RATIO = 11/3
LOOP = 1/(16*math.pi**2)
SECTORS = [(12, 0, 0, 1), (11, 0, .5, -1), (12, 0, .5, -1), (6, .5, 0, 1)]
AXES = (1, 4, 4)
CHARGES = (-1, 1, 1)
LEFT = (6, .5, 0, 1)
Q = (5, 0, 0, 1)
MR = data["fitted_M_R0_TeV"] * 1e3
MD = data["row_11_fixed_texture"]["p290_zerofit_m_e_MeV"] * 1e-3


def modes(r, n):
    m, a, b, eta = SECTORS[r]
    return p.z2_coeffs(m, a, b, eta*(-1)**n)


def clock(r, n=0):
    m, a, *_ = SECTORS[r]
    # On a flux-M torus the covariant x translation by 1/M has this phase.
    phase = np.exp(2j*np.pi*(np.arange(m)+a)/m)
    c = np.real(phase)
    comb = modes(r, n)
    assert all(abs(c[j]-c[g[0][0]]) < 1e-14 for g in comb for j, _ in g)
    return np.array([c[g[0][0]] for g in comb])


def windows():
    local, hop, phase = [], [], []
    for r, k in enumerate(AXES):
        m = SECTORS[r][0]
        c = -CHARGES[r]*clock(r)
        f = math.exp(-math.pi/(2*m*T))
        # The midpoint to each adjacent allowed c gives a level crossing.
        lo = max(2*(c[k]+x) for x in c if x < c[k])
        hi = min((2*(c[k]+x) for x in c if x > c[k]), default=4)
        local.append([lo*f**3, hi*f**3 if hi < 4 else 4])
        hop.append([lo, hi])
        energies = []
        for z in (1, -1):
            wound = .5*(1+f**4*(2*c*c-1))-z*(4/3)*f*c+4/9
            mag = 2*(c-z*RATIO/4)**2
            if z == 1:
                assert np.argmin(wound) == np.argmin(mag) == k
            energies.append([float(min(wound)), float(min(mag))])
        phase.append(energies)
    u = clock(1)
    crossing = 2*(u[0]-u[-1])
    llo, lhi = max(a for a, b in local), min(b for a, b in local)
    hlo, hhi = max(a for a, b in hop), min(b for a, b in hop)
    sign = crossing*math.exp(-3*math.pi/(22*T))
    assert np.allclose([llo, lhi, sign], [2.318044, 2.754437, 2.585685], atol=5e-7, rtol=0)
    assert llo < sign < 8/3 < lhi and hlo < crossing < RATIO < hhi
    assert phase[1][0][0] < phase[1][1][0] and phase[1][0][1] < phase[1][1][1]
    return dict(local=[llo, lhi], local_sign_lower=sign, hop=[hlo, hhi],
                hop_sign_lower=crossing, phase_minima_local_hop=phase)


def sterile():
    # X is real. K and J act on different sites, with identical spectra.
    K = np.diag(clock(3)[::-1])
    J = np.sqrt(3/8)*np.array([[0., 1., 0.], [1., 0., 1.], [0., 1., 0.]])
    vals, U = np.linalg.eigh(J)
    U *= np.sign(U[0, :])
    assert np.allclose(vals, np.diag(K))

    def residual(x):
        X = x.reshape(3, 3)
        return np.r_[(X.T@X-np.eye(3)).ravel()/np.sqrt(2), (K@X-X@J).ravel()]

    seed = np.array([[1., -2., 1.], [1., .3, -1.], [.2, 1., 1.]])
    sol = least_squares(residual, seed.ravel(), gtol=1e-14, ftol=1e-14, xtol=1e-14)
    X = sol.x.reshape(3, 3)
    C = X@U
    hmin = min(np.linalg.eigvalsh(sol.jac.T@sol.jac))
    assert sol.cost < 1e-24 and hmin > .5 and np.min(np.linalg.svd(X, compute_uv=False)) > .999
    assert np.max(abs(C-np.eye(3))) < 1e-12
    fit = data["fit_inputs"]
    z = fit["b"]*np.exp(1j*fit["phi_rad"])
    R = np.array([[fit["a"], z, z.conjugate()], [z, 1., fit["d"]], [z.conjugate(), fit["d"], 1.]])
    O = flavor.overlap(T)[::-1, ::-1]
    common = O @ np.diag(np.ones(3)) @ np.tile([1., 2., 3.], (3, 1))
    single = O @ np.diag([1., 0., 0.]) @ C
    for D in (common, single):
        assert abs(np.linalg.det(D)) < 1e-14 and np.linalg.matrix_rank(D) == 1
        assert np.linalg.matrix_rank(flavor.seesaw(D, R)) == 1
    result = dict(site_link=X.tolist(), C_clock_basis=C.tolist(), det_C=float(np.linalg.det(C)),
                  sigma_min=float(min(np.linalg.svd(C, compute_uv=False))),
                  link_hessian_min=float(hmin), common_det=float(abs(np.linalg.det(common))),
                  one_vev_det=float(abs(np.linalg.det(single))))
    return C, R, O, result


def yukawas(C, O):
    tensors = []
    for r, (left, right) in enumerate([(LEFT, LEFT), (Q, (6, 0, .5, -1)), (Q, (7, 0, .5, -1))]):
        Y = np.stack([p.yukawa_exact(left, right, j, 1j*T).real for j in range(len(modes(r, 0)))])
        # Factoring the common charged-lepton wavefunction normalization.
        if r == 0:
            Y /= (6*T)**.25 / np.sqrt(2)
        tensors.append(Y)
    tensors.append(np.einsum("ik,kj->kij", O.real, C)[::-1])
    y, w = tensors[0][[1, 5]]
    traces = [np.trace(y.T@w), np.trace(y.T@y@y.T@w)]
    assert np.allclose(traces, [.0046140144, .0026147901], rtol=0, atol=1e-10)
    return tensors, list(map(float, traces))


def sections(r, n, size, offset=0.):
    """Orthonormal Hermite modes with orbifold parity (-1)^n on the oscillator."""
    x, y = np.meshgrid(np.arange(size)/size, np.arange(size)/size)
    x, y = x.ravel()+offset, y.ravel()
    m, a, b, _ = SECTORS[r]
    values = []
    for g in modes(r, n):
        wave = np.zeros(x.size, dtype=complex)
        for j, w in g:
            for l in range(-3, 4):
                q = l + (j+a)/m
                t = np.sqrt(2*math.pi*m*T)*(q+y)
                wave += (w*(-1)**int(2*b*l)*eval_hermite(n, t)
                         * np.exp(-.5*t*t+1j*math.pi*m*x*(2*q+y)))
        values.append(wave * (2*m*T)**.25 / math.sqrt(2**n*math.factorial(n)))
    return np.array(values).T


def blockdiag_indices(levels):
    sizes = [len(modes(r, n)) for n in range(levels+1) for r in range(4)]
    return np.split(np.arange(sum(sizes)), np.cumsum(sizes)[:-1])


class Scalar:
    """Quadratic and quartic derivatives in real neutral coordinates scaled by v."""
    def __init__(self, levels, grid, tensors, R):
        self.idx = blockdiag_indices(levels)
        self.lll = self.idx[:4]
        N = sum(map(len, self.idx))
        self.I = np.eye(N)
        self.rot = self.I.copy()
        self.rot[np.ix_(self.lll[3], self.lll[3])] = np.array([
            np.ones(3)/np.sqrt(3), np.array([1., 0., -1.])/np.sqrt(2),
            np.array([1., -2., 1.])/np.sqrt(6)]).T
        self.groups = []
        self.h1_mixing = []
        self.orth = 0.
        self.hop_error = 0.
        for r in range(4):
            ix = np.concatenate(self.idx[r::4])
            psi = np.hstack([sections(r, n, grid) for n in range(levels+1)])
            overlap = psi.conj().T@psi/grid**2
            self.orth = max(self.orth, np.max(abs(overlap-np.eye(len(ix)))))
            if r < 3:
                y = np.repeat(np.arange(grid)/grid, grid)
                wound = (np.cos(2*math.pi*y)+CHARGES[r]*2/3)**2
                local = psi.conj().T@(wound[:, None]*psi)/grid**2
                n0 = len(self.lll[r])
                f = np.exp(-math.pi/(2*SECTORS[r][0]*T))
                c = clock(r)
                analytic = .5*(1+f**4*(2*c*c-1))+CHARGES[r]*(4/3)*f*c+4/9
                assert np.max(abs(local[:n0, :n0]-np.diag(analytic))) < 1e-11
                if levels:
                    self.h1_mixing.append(float(np.linalg.norm(local[n0:, AXES[r]])))
                # Independent finite translation including magnetic parallel phase.
                m = SECTORS[r][0]
                shifted = sum(np.hstack([sections(r, n, grid, s/m) for n in range(levels+1)])
                              * np.exp(-1j*s*np.pi*y[:, None]) for s in (-1, 1)) / 2
                exact = psi*np.concatenate([clock(r, n) for n in range(levels+1)])
                self.hop_error = max(self.hop_error, np.max(abs(exact-shifted)))
            self.groups.append((ix, psi @ self.rot[np.ix_(ix, ix)]))
        assert self.hop_error < 1e-12 and self.orth < 1e-12
        self.R = R
        self.Y = tensors
        # Left flavor traces of the charged and neutral sectors in common order.
        self.D = []
        for labels in [(0, 3), (1, 2)]:
            gram = np.zeros((3, 3, N, N))
            for r in labels:
                ix = self.lll[r]
                y = tensors[r][:, ::-1] if r == 0 else tensors[r]
                y = np.einsum("ka,kij->aij", self.rot[np.ix_(ix, ix)], y)
                gram[:, :, ix[:, None], ix] = np.einsum("aik,bjk->ijab", y, y)
            self.D.extend((gram + gram.swapaxes(-1, -2)).reshape(9, N, N)/2)
        self.D = np.stack(self.D)

    def quadratic(self, z, couplings, portal=1/8):
        gap = np.zeros(len(self.I))
        for b, ix in enumerate(self.idx):
            n, r = divmod(b, 4)
            gap[ix] = 2*n*SECTORS[r][0]/12
            if r < 3:
                q = CHARGES[r]*RATIO/4
                axis = 2*(clock(r)[AXES[r]]+q)**2
                values = 2*(clock(r, n)+z*q)**2
                # Degenerate reflected e,d spectra have equal minima analytically.
                if not n and r != 1:
                    axis = min(values)
                gap[ix] += values-axis
            elif not n:
                gap[ix[1:]] = 2
        b = np.zeros(len(gap))
        b[:21] = 1.
        b = self.rot.T@b
        A = -portal*np.outer(b, b)
        for r, ix in enumerate(self.lll):
            y = self.Y[r]
            colors = (1, 3, 3, 1)[r]
            gram = -2*colors*couplings[r]**2*np.einsum("aij,bij->ab", y, y)
            if r == 3:
                gram += (couplings[r]*MR/V_EW)**2*np.einsum(
                    "aij,bik,jk->ab", y, y, (self.R.conj().T@self.R).real)
            rot = self.rot[np.ix_(ix, ix)]
            A[np.ix_(ix, ix)] += LOOP*rot.T@gram@rot
        for ix, wave in self.groups:
            # Heat-smeared fixed point matching, boundary data at (0,0).
            ell = np.repeat(np.arange(len(self.idx)//4),
                            [len(np.intersect1d(ix, np.concatenate(self.idx[i:i+4])))
                             for i in range(0, len(self.idx), 4)])
            fp = wave[0].real*np.exp(-ell)
            A[np.ix_(ix, ix)] += LOOP*np.outer(fp, fp)
        return A + np.diag(B*gap)

    def quartic(self, x):
        # V4 = sum k/4 (x^t D x)^2, gradient Mx, Hessian M+L.
        # First the left flavor traces. Then a local torus density portal.
        v = self.D@x
        M = np.einsum("a,aij->ij", v@x, self.D)
        L = v.T@v
        dens = np.zeros(len(self.groups[0][1]))
        jac = np.empty((len(dens), len(x)))
        for ix, wave in self.groups:
            f = wave@x[ix]
            dens += abs(f)**2
            jac[:, ix] = (wave*f.conj()[:, None]).real
        for ix, wave in self.groups:
            M[np.ix_(ix, ix)] += (wave.conj().T@(dens[:, None]*wave)).real/len(dens)
        L += jac.T@jac/len(dens)
        return LOOP*M, 2*LOOP*L

    def solve(self, A, fixed=None):
        active = np.where(np.diag(A) < 1e3)[0]
        x = self.I[:, active]@np.linalg.eigh(A[np.ix_(active, active)])[1][:, 0]
        if fixed is not None:
            threshold = A+fixed[0]*self.I
            try:
                np.linalg.cholesky(threshold)
            except np.linalg.LinAlgError:
                pass
            else:
                return x*0, *fixed, threshold, threshold, 0.
        if x[active[0]] < 0:
            x = -x
        mu = -x@A@x if fixed is None else fixed[0]
        lam = 0. if fixed is None else fixed[1]
        for step in range(12):
            M, L = self.quartic(x)
            G = A + M + (mu+lam*(x@x))*self.I
            H = G + L + 2*lam*np.outer(x, x)
            if fixed is None:
                residual = np.r_[G@x, (x@x-1)/2]
                K = np.block([[H, x[:, None]], [x[None, :], np.zeros((1, 1))]])
                dy = np.linalg.solve(K, residual)
                x -= dy[:-1]
                mu -= dy[-1]
            else:
                residual = G@x
                x -= np.linalg.solve(H, residual)
            if max(abs(residual)) < 5e-14:
                break
        assert max(abs(residual)) < 1e-11, residual
        if fixed is None:
            # Rank-one secular equation for the light radial curvature.
            target = (125.25/V_EW)**2
            lam = -.5/(x@np.linalg.solve(G+L-target*self.I, x))
            mu -= lam
            H = G+L+2*lam*np.outer(x, x)
        assert lam > 0
        energy = -.25*((x@M@x)+lam*(x@x)**2)
        # Inertia via a positive-definite shift test in the Goldstone direction.
        np.linalg.cholesky(G+np.outer(x, x))
        assert max(abs(G@x)) < 1e-11
        return x, mu, lam, H, G, energy


def fitted_solution(model):
    # Match the electron, top and bottom as well as the mean Dirac mass.
    # mD is the average of three singular values in the neutral sector.
    targets = np.array([p.PDG_M_E_MEV*1e-3, 173., 4.18, MD])
    guess = np.array([.023, 1.4, .05, 1.e-5])

    def deviation(scale):
        x = model.solve(model.quadratic(1, guess*scale))[0]
        vev = V_EW*model.rot@x
        vals = []
        for ix, Y in zip(model.lll, model.Y):
            m = np.linalg.svd(np.einsum("k,kij->ij", vev[ix], Y), compute_uv=False)
            vals.append(m.min() if not vals else m.mean() if len(vals) == 3 else m.max())
        return vals*(guess*scale)/(targets*math.sqrt(2))-1
    sol = root(deviation, np.ones(4), tol=1.e-11)
    assert max(abs(sol.fun)) < 1e-10 and np.min(sol.x) > 0
    couplings = guess*sol.x
    return couplings, model.solve(model.quadratic(1, couplings))


def particles(model, x, couplings, R):
    vevs = model.rot@x*V_EW
    charged, mix = [], []
    for ix, Y, g in zip(model.lll, model.Y, couplings):
        mat = np.einsum("k,kij->ij", vevs[ix], Y)*g/np.sqrt(2)
        if len(charged) == 3:
            D = mat/MD
            break
        u, val, _ = np.linalg.svd(mat)
        mix.append(u[:, ::-1])
        charged.append(val[::-1])
    ckm = mix[1].T@mix[2]
    ue = mix[0][::-1]
    ue *= np.sign(np.diag(ue))
    alm = charged[0]/charged[0][0]
    branches = {}
    for label, heavy in [("R", R), ("conjugate_R", R.conj())]:
        mnu = flavor.seesaw(D, heavy)
        assert abs(np.linalg.det(mnu)+np.linalg.det(D)**2/np.linalg.det(heavy)) < 1e-13
        m, u, err = p.takagi_diag(mnu)
        assert err < 1e-12
        mass = m*MD**2/MR*1.e9
        mixing = ue.T@u
        branches[label] = p.extract_pmns_observables(mixing, mass)
        if label == "R":
            pmns = mixing
    assert abs(branches["R"]["J_CP"]+.033072) < 5e-7
    assert abs(branches["conjugate_R"]["J_CP"]+branches["R"]["J_CP"]) < 1e-12
    assert np.allclose(pmns.conj().T@pmns, np.eye(3), atol=1e-12)
    transfer = dict(charged_ratios=alm.tolist(), neutrino_eV=mass.tolist(),
                    pmns_re=pmns.real.tolist(), pmns_im=pmns.imag.tolist(),
                    pmns_abs2=(abs(pmns)**2).tolist())
    diagnostic = dict(pmns=branches, charged_u_d_GeV=np.array(charged).tolist(),
                      ckm_abs=abs(ckm).tolist(), ckm_J=float(np.imag(
                          ckm[0, 1]*ckm[1, 2]*ckm[0, 2].conj()*ckm[1, 1].conj())),
                      koide=float(sum(alm)/sum(np.sqrt(alm))**2),
                      D_singular_values=np.linalg.svd(D, compute_uv=False).tolist())
    return transfer, diagnostic


def spectrum(H):
    # Inverse iteration on the four light modes avoids losing ~1e-6 to
    # cancellation against PeV eigenvalues. Keep the orthogonal complement.
    inv = np.linalg.solve(H, np.eye(len(H)))
    _, W = np.linalg.eigh((inv+inv.T)/2)
    Q, _ = np.linalg.qr(W[:, -4:][:, ::-1], mode="complete")
    masses, vectors = [], []
    for sub in (Q[:, :4], Q[:, 4:]):
        val, vec = np.linalg.eigh(sub.T@H@sub)
        masses.extend(val)
        modes_sub = sub@vec
        if sub.shape[1] == 4:
            modes_sub = np.linalg.solve(H, modes_sub)*val
        vectors.append(modes_sub)
    W = np.hstack(vectors)
    W *= np.sign(W[np.argmax(abs(W), axis=0), np.arange(len(W))])
    assert np.max(abs(W.T@W-np.eye(len(H)))) < 1e-11
    assert min(masses) > 0
    assert np.max(np.linalg.norm(H@W-W*masses, axis=0)/masses) < 1e-8
    return V_EW*np.sqrt(masses), W


def matched_model(tensors, R):
    """Fit three explicit right-handed overlaps to P289/P299 light spurions."""
    d = DELTA_M_MEV/(1-MESON_INPUT["r_ud"])
    u = d*MESON_INPUT["r_ud"]
    target = np.array([u, d, (u+d)*MESON_INPUT["ms_over_mhat"]/2])
    # Freeze the basis once, using the selected pure-axis textures.
    ru, rd = [np.linalg.svd(tensors[r][AXES[r]])[2] for r in (1, 2)]
    scales = np.ones(3)
    for step in range(6):
        y = list(tensors)
        y[1] = y[1]@(ru.T@np.diag([1., 1., scales[0]])@ru)
        y[2] = y[2]@(rd.T@np.diag([1., scales[2], scales[1]])@rd)
        model = Scalar(2, 36, y, R)
        couplings, solution = fitted_solution(model)
        x, _, _, H, _, E = solution
        _, flavor_out = particles(model, x, couplings, R)
        _, up, down = flavor_out["charged_u_d_GeV"]
        masses = 1e3*np.array([up[0], down[0], down[1]])
        if step == 0:
            assert masses[0] > masses[1]
            raw = dict(flavor=flavor_out, couplings=couplings.tolist(), phase_energy=float(E),
                       vevs_GeV=(model.rot@x*V_EW).tolist(), light_GeV=spectrum(H)[0][:4].tolist())
        if max(abs(masses/target-1)) < 1e-11:
            return model, couplings, solution, raw, scales.tolist(), masses
        scales *= target/masses
    raise AssertionError("coupled light-mass normalization failed")


def evaluate():
    clocks = windows()
    C, R, O, sterile_result = sterile()
    tensors, traces = yukawas(C, O)
    model, g, solution, raw, scales, light = matched_model(tensors, R)
    x, mu, lam, H, G, E = solution
    other = model.solve(model.quadratic(-1, g), (mu, lam))
    assert E < other[-1]
    vevs = model.rot@x*V_EW
    assert abs(math.fsum(vevs**2)-V_EW**2) < 1.e-9
    transfer, diagnostic = particles(model, x, g, R)
    transfer.update(ud_MSbar_2GeV_MeV=light[:2].tolist(), s_MSbar_2GeV_MeV=float(light[2]))
    masses, W = spectrum(H)
    assert abs(masses[0]-125.25) < 1.e-7
    odd, _ = spectrum(G+np.outer(x, x))
    assert abs(odd[3]-V_EW) < 1e-7
    transfer.update(dict(v_GeV=V_EW, vevs_GeV=vevs.tolist(), mixing=(model.rot@W).tolist(),
                         masses_GeV=masses.tolist(), non_doublet_alignment_GeV=MR,
                         odd_charged_masses_GeV=np.delete(odd, 3).tolist()))
    # Separate shape distortion from the four sector amplitudes.
    active = [ix[k] for ix, k in zip(model.lll, (*AXES, 0))]
    transverse = np.delete(np.arange(len(x)), active)
    x0 = x.copy()
    x0[transverse] = 0
    M, L = model.quartic(x0)
    base = model.quadratic(1, g)+M+(mu+lam*(x0@x0))*model.I
    K = base+L+2*lam*np.outer(x0, x0)
    gradient = base@x0
    predicted = -np.linalg.solve(K[np.ix_(transverse, transverse)], gradient[transverse])
    assert np.linalg.norm(predicted-x[transverse]) < 1e-13
    eps = []
    for r in range(4):
        ix = np.concatenate(model.idx[r::4])
        eps.append(float(np.linalg.norm(x[ix]-x0[ix])/abs(x[active[r]])))
    gap = np.sort(2*(clock(0)-RATIO/4)**2)
    margin = gap[1]-gap[0]
    conditional = 1/(B*margin-1)
    assert max(eps) < conditional < 1.93e-7 < 3.e-7
    # Mutation: turn on an unsuppressed local Yukawa-sensitive threshold.
    # Numerical size is scheme-dependent. Test actual 7x7 rotation.
    hard = -2*LOOP*g[0]**2*np.einsum("aij,bij->ab", tensors[0], tensors[0])
    _, UV = np.linalg.eigh(np.diag(2*(clock(0)-RATIO/4)**2)+hard)
    leakage_uv = float(np.linalg.norm(np.delete(UV[:, 0], 1))/abs(UV[1, 0]))
    assert leakage_uv > 3.e-7
    # Replay at fixed Lagrangian parameters, varying grid and LL cutoff.
    convergence = {}
    for n, grid in ((0, 36), (2, 48), (4, 36)):
        alt = Scalar(n, grid, model.Y, R)
        w = alt.solve(alt.quadratic(1, g), (mu, lam))[0]
        err = max(abs(alt.rot@w)[:21]-abs(vevs[:21]/V_EW), key=abs)
        assert abs(err) < 1.e-8
        convergence[f"n{n}_grid{grid}_LLL_max_shift_over_v"] = float(abs(err))
    return dict(transfer=transfer, flavor=diagnostic, link=sterile_result, clocks=clocks,
                unmatched_quarks=raw, right_normalizations_uds=scales,
                Yukawa_traces=traces, normalizations=g.tolist(), scalar=dict(
                    mass_offset_over_v2=float(mu), quartic=float(lam), total_fields=len(x),
                    LLL_and_higher_dimensions=[sum(len(ix) for ix in model.idx[i:i+4])
                                               for i in range(0, len(model.idx), 4)],
                    phases_energy_over_v4=[float(E), float(other[-1])],
                    other_phase_vev_norm_GeV=float(V_EW*np.linalg.norm(other[0])),
                    gap_over_B=float(margin), shape_norms=eps, epsilon_5=float(vevs[5]/vevs[1]),
                    HLL_norm=float(np.linalg.norm(x[21:])), norm_bound_unit_source=float(conditional),
                    hard_cutoff_at_sqrt_B=leakage_uv, convergence=convergence,
                    local_clock_HLL_mix=model.h1_mixing, hop_error=float(model.hop_error),
                    gram_error=float(model.orth), goldstone_residual=float(np.linalg.norm(G@x)),
                    light_radial_overlap=float(abs(x@W[:, 0]))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE/"results.json")
    parser.parse_args().out.write_text(json.dumps(evaluate(), indent=2, allow_nan=False)+"\n")
    print("[PASS] P305 conditional axes, coupled doublets, sterile rank and CP pair")
