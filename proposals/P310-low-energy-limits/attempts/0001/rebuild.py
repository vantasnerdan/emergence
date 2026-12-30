"""Rebuild P305/0002's vacuum, Hessians and Yukawa tensors, and rotate them to the quark mass basis."""
import json, os, sys
from pathlib import Path
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
ROOT = Path(__file__).resolve().parents[4]
P305 = ROOT/"proposals/P305-v040-higgs-axis-selection/attempts"
sys.path[:0] = [str(P305/"0002"), str(P305/"0001")]
import numpy as np
import verify_p305_v2 as v2
a = v2.a
V = a.V_EW
LIGHT = 1e4                      # GeV. Splits the four lowest doublets from the excited ones (561 TeV and up)
RECEIPT = json.loads((P305/"0002/results.json").read_text())


def base():
    C, R, O, _ = a.sterile()
    tensors, _ = a.yukawas(C, O)
    z = v2.phasor(C, R, np.eye(3))
    link = v2.axes(tensors[1][4])@v2.ckm(z)@v2.axes(tensors[2][4]).T
    return C, R, tensors, z, link


def pdg_phases(U, D):
    """Column phases that bring U^dag D to the PDG convention (V_ud, V_us, V_cb, V_tb real positive)."""
    K = U.conj().T@D
    pu, pd = np.zeros(3), np.zeros(3)      # new K = e^{-i pu} K e^{i pd}
    pd[0] = -np.angle(K[0, 0]); pd[1] = -np.angle(K[0, 1])
    # remaining: pu1, pu2, pd2 from cb, tb real and arg det = 0 convention of the PDG form
    # det V = 1 in the PDG form fixes the last combination.
    det = np.angle(np.linalg.det(K))
    cb, tb = np.angle(K[1, 2]), np.angle(K[2, 2])
    # -pu1+pd2=-cb ; -pu2+pd2=-tb ; det + sum(pd)-sum(pu)=0
    pd[2] = det + pd[0]+pd[1]-cb-tb
    pu[1], pu[2] = pd[2]+cb, pd[2]+tb
    return np.exp(1j*pu), np.exp(1j*pd)


class Flavor:
    """Everything needed for neutral exchange. Tensors N[k] are in the physical mode basis, in GeV/GeV."""
    def __init__(self, model, g, solution):
        self.model, self.g = model, g
        x, self.mu, self.lam, H, G, self.E = solution
        # Keep P305's working coordinates: rotating H would add 1e-16 * 1e9 v^2 of noise to the light block.
        # model.rot only mixes the three neutral modes, which do not couple to quarks, so Y is unchanged.
        ix = np.concatenate([model.lll[1], model.lll[2]])
        assert np.array_equal(model.rot[np.ix_(ix, ix)], np.eye(len(ix)))
        self.n = x                            # unit VEV direction
        self.vevs = V*x
        self.H, self.G = V**2*H, V**2*G       # GeV^2
        N = len(x)
        self.Y = {}                           # q_L Y_k q_R (h_k +- i a_k), mass M = sum v_k Y_k
        for r in (1, 2):
            t = np.zeros((N, 3, 3), complex)
            y = model.Y[r]*g[r]/np.sqrt(2)
            t[model.lll[r]] = np.einsum("ij,kjl->kil", model.link, y) if r == 2 else y
            self.Y[r] = t
        self.rotate()

    def rotate(self, flip=None):
        sv = {}
        for r in (1, 2):
            M = np.einsum("k,kij->ij", self.vevs, self.Y[r])
            u, s, wh = np.linalg.svd(M)
            sv[r] = [u[:, ::-1], s[::-1], wh.conj().T[:, ::-1]]
        pu, pd = pdg_phases(sv[1][0], sv[2][0])
        if flip is not None:                  # extra arbitrary rephasing for the invariance check
            pu, pd = pu*flip[0], pd*flip[1]
        self.L = {1: sv[1][0]*pu, 2: sv[2][0]*pd}
        self.Rr = {1: sv[1][2]*pu, 2: sv[2][2]*pd}
        self.m = {r: sv[r][1] for r in (1, 2)}
        self.ckm = self.L[1].conj().T@self.L[2]
        self.N = {r: np.einsum("ia,kij,jb->kab", self.L[r].conj(), self.Y[r], self.Rr[r]) for r in (1, 2)}


def declared():
    C, R, tensors, z, link = base()
    model, g, sol, scales, light = v2.match(tensors, R, link)
    return Flavor(model, g, sol), scales


def spectrum(M2):
    """Accurate small eigenvalues of a matrix with a 1e12 range (P305's inverse iteration)."""
    m, W = a.spectrum(M2/V**2)
    return m, W


def gate(f, scales):
    t, fl = RECEIPT["transfer"], RECEIPT["flavor"]
    even, _ = spectrum(f.H)
    odd, _ = spectrum(f.G+V**2*np.outer(f.n, f.n))
    odd = np.delete(odd, np.argmin(abs(odd-V)))
    rel = lambda x, y: float(np.max(abs(np.asarray(x)/np.asarray(y)-1)))
    out = dict(up_masses=rel(f.m[1], fl["charged_u_d_GeV"][1]), down_masses=rel(f.m[2], fl["charged_u_d_GeV"][2]),
               ckm_abs=rel(abs(f.ckm), fl["ckm_abs"]), J=rel(v2.jcp(f.ckm), fl["ckm_J"]),
               even_masses=rel(even, t["masses_GeV"]), odd_masses=rel(odd, t["odd_charged_masses_GeV"]),
               vevs_abs=float(np.max(abs(f.model.rot@f.vevs-np.array(t["vevs_GeV"])))/V),
               right=rel(scales, RECEIPT["right_normalizations_uds"]+[RECEIPT["right_charm"]]))
    assert max(out.values()) < 1e-8, out
    s13e = f.ckm[0, 2]
    assert abs(f.ckm[0, 0].imag)+abs(f.ckm[0, 1].imag)+abs(f.ckm[1, 2].imag)+abs(f.ckm[2, 2].imag) < 1e-14
    return out


if __name__ == "__main__":
    f, s = declared()
    print(json.dumps(gate(f, s), indent=1))
    print("masses", f.m, "\nCKM\n", np.round(f.ckm, 6), "\ndet", np.linalg.det(f.ckm), "delta", -np.angle(f.ckm[0, 2]))
