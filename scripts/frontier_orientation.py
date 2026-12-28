"""Check P305's phase transfer and a single localized right kinetic correction."""
import json
import os
from pathlib import Path
import sys

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import numpy as np
from frontier_inputs import baseline, G2, V_EW

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(next(root.glob("proposals/P305-*/attempts/0002"))))
import verify_p305_v2 as p


def residues(old, target):
    """Required squared projections of sqrt(t) Yp in ascending left basis."""
    lam = old**2
    return np.array([np.prod(x-target**2)/np.prod(x-np.delete(lam,i))
                     for i,x in enumerate(lam)])


def right_test(Y, down, masses):
    L,old,_ = np.linalg.svd(Y)
    old,L = old[::-1],L[:,::-1]
    required = residues(old,masses)
    assert np.all(old[:-1] < masses[1:]) and np.all(masses <= old+1e-12)
    assert np.min(required) > -1e-10 and abs(required[-1]) < 1e-10
    # det(K) is its only nontrivial eigenvalue. Normalize p to unit norm.
    cond = np.prod(old/masses)**2
    t = 1-1/cond
    assert abs(np.sum(required/old**2)-t) < 1e-10
    # Positive control: the inverse spectral direction without support restrictions.
    exact = np.linalg.solve(Y,L@np.sqrt(np.maximum(required,0)/t))
    assert abs(exact@exact-1) < 1e-9

    def support(y):
        # x=0 vertical Wilson line is unity. Real odd images are included.
        return np.array([(12*p.a.T)**.25*sum(w*(-1)**n*np.exp(
            -6*np.pi*p.a.T*(n+j/6+y)**2) for j,w in basis for n in range(-6,7))
            for basis in p.a.p.z2_coeffs(6,0.,.5,-1)])

    f,g = support(1/6),support(1/3)
    assert np.linalg.norm(support(0)) < 1e-12 and np.linalg.norm(f+support(-1/6)) < 1e-12
    # Exact top retention requires both real overlaps to vanish for a
    # non-real relative coefficient, independent of its magnitude.
    projections = L[:,-1]@Y@np.column_stack((f,g))
    assert min(abs(projections)) > 1.e-6
    D = p.axes(down)

    def update(h):
        h = h/np.linalg.norm(h)
        corrected = Y@(np.eye(3)+(cond**-.5-1)*np.outer(h,h.conj()))
        w = Y@h
        H = Y@Y.T-t*np.outer(w,w.conj())
        assert np.max(abs(corrected@corrected.conj().T-H)) < 1e-10
        U,s,_ = np.linalg.svd(corrected)
        J = p.jcp(U[:,::-1].conj().T@D)
        B = D.T@H@D
        gaps = np.prod([s[i]**2-s[j]**2 for i,j in [(0,1),(0,2),(1,2)]])
        assert abs((B[0,1]*B[1,2]*B[2,0]).imag/gaps+J) < 1e-10
        return s[::-1],J,float(t*abs(L[:,-1]@w)**2/old[-1]**2)

    assert np.allclose(update(exact)[0],masses,rtol=1e-9,atol=1e-11)
    toy,J,loss = update(f+1j*g)
    assert loss > .01 and abs(J) > 1e-10 and abs(J+update(f-1j*g)[1]) < 1e-12
    assert abs(update(f)[1]) < 1e-13 and abs(update(1j*f)[1]) < 1e-13
    return dict(condition=float(cond), toy_GeV=toy.tolist(), toy_J=J, top_residue_fraction=loss)


def check_orientation():
    a = p.a
    data = baseline("P305")
    weak = baseline("P306")
    tr = weak["upstream"]["P305"]
    for field in ("neutrino_eV","pmns_re","pmns_im","charged_u_d_GeV","ckm_re","ckm_im"):
        assert tr[field] == (data["transfer"] | data["flavor"])[field]
    V = np.array(tr["ckm_re"])+1j*np.array(tr["ckm_im"])
    prior = np.array(data["previous_quarks"]["ckm_abs"])
    bound = prior[0,1]*prior[1,2]*prior[0,2]*prior[1,1]
    assert bound < 7e-6 < p.jcp(V)
    _,up,down = np.asarray(tr["charged_u_d_GeV"])
    mw = weak["W3"]["M_W_GeV"]
    r,s = (up[:2,None]/mw)**2,(down[None,:]/mw)**2
    w = G2**2*mw/(16*np.pi)*abs(V[:2])**2*np.sqrt((1-r-s)**2-4*r*s)*(1-(r+s+(r-s)**2)/2)
    assert np.max(abs(w-weak["W3"]["pole_widths"]["W_quarks_GeV"])) < 1e-12

    C,R,O,_ = a.sterile()
    tensors,_ = a.yukawas(C,O)
    # Check the reality restriction before using any real shape tensors.
    for r,(left,right) in enumerate([(a.LEFT,a.LEFT),(a.Q,(6,0,.5,-1)),(a.Q,(7,0,.5,-1))]):
        for k in range(len(tensors[r])):
            assert np.max(abs(a.p.yukawa_exact(left,right,k,1j*a.T).imag)) < 1e-13
    assert np.max(abs(O.imag)) < 1e-13
    v = np.array(tr["vevs_GeV"])/V_EW
    gn = data["normalizations"][3]
    N = O.real@np.diag(v[18:21][::-1])
    D = N@C*(V_EW*gn/(np.sqrt(2)*a.MD))
    e = np.einsum("i,ijk->jk",v[:7],tensors[0])[::-1]
    U = np.linalg.svd(e)[0][:,::-1]
    U *= np.sign(np.diag(U))

    def pair(mat,heavy):
        m,u,err = a.p.takagi_diag(-mat@np.linalg.solve(heavy,mat.T))
        assert err < 1e-11
        return m*a.MD**2/a.MR*1e9,U.conj().T@u

    m,mix = pair(D,R)
    exported = np.array(tr["pmns_re"])+1j*np.array(tr["pmns_im"])
    assert np.max(abs(tr["neutrino_eV"]-m)) < 1e-13
    assert np.max(abs(mix**2-exported**2)) < 1e-11
    fake = D.astype(complex)
    fake[0,1] += .1j
    split = float(max(abs(pair(fake,R)[0]-pair(fake,R.conj())[0])))
    assert split > 1e-5

    # C-dependent Gram, Majorana and shape quartic at fixed Higgs background.
    k = a.clock(3)[::-1]
    src = np.sqrt(.5-k**2/3)
    weight = (a.MR/V_EW)**2*(R.conj().T@R).real-2*np.eye(3)
    def grad(X):
        F = N@X
        threshold = a.LOOP*(V_EW/a.MR)**4*N.T@(gn**2*F@weight+(e@e.T+F@F.T)@F)
        return (X@(X.T@X-np.eye(3))+(k[:,None]-k)**2*X
                + np.outer(X@src-src,src)+threshold)
    I = np.eye(3)
    Hess = np.array([(B+B.T+(k[:,None]-k)**2*B+np.outer(B@src,src)).ravel()
                     for B in np.eye(9).reshape(9,3,3)])
    delta = -np.linalg.solve(Hess,grad(I).ravel()).reshape(3,3)
    assert np.linalg.eigvalsh(Hess)[0] > .74 and np.max(abs(grad(I+delta))) < 1e-14
    assert 0 < np.linalg.norm(delta) < 1e-8

    Y,Z = [y[4]*(mass[-1]/np.linalg.norm(y[4],2))
           for y,mass in zip(tensors[1:3],(up,down),strict=True)]
    down_min = np.linalg.svd(Z,compute_uv=False)[-1]
    assert down_min < down[0]
    return dict(old_J_bound=float(bound), crossed_mass_error_eV=split,
                link_response=float(np.linalg.norm(delta)), down_min_GeV=float(down_min),
                up_rank_one=right_test(Y,Z,up))


if __name__ == "__main__":
    print(json.dumps(check_orientation(),indent=2))
