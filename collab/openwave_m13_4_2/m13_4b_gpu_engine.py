#!/usr/bin/env python3
"""Production CuPy GPU engine for M13.4b variational discrete SO(2) U(2) YM+CS+Wilson.

Wraps m13_4b_cs.cu with:
  - Exact zero-FD variational YM + CS + Wilson forces & nodal CS charge Q_h
  - Exact weighted SPD Gauss projection (K^T M_v K) mu = G_h via covariant Thomas
    y-line PCG + cubic warm-start (3*mu_{-1} - 3*mu_{-2} + mu_{-3}) checked against
    true original RHS norm and safeguarded against zero initial guess
  - 4th-order Lie-group Munthe-Kaas RK4 (RKMK4) with exact unwrapped axis a3
"""
import pathlib, time
import numpy as np
import cupy as cp

CU_PATH = pathlib.Path(__file__).parent / "m13_4b_cs.cu"
_MOD_CACHE = None

def _get_mod():
    global _MOD_CACHE
    if _MOD_CACHE is None:
        _MOD_CACHE = cp.RawModule(code=CU_PATH.read_text(), options=("-std=c++14",))
    return _MOD_CACHE


class M134bGPUEngine:
    def __init__(self, nr, nz, ny, h, dy, a_node, a_mid, kap=0.018268564898778063,
                 f=0.2235951412633094, m=0.337740147, Nc=3):
        self.nr, self.nz, self.ny = int(nr), int(nz), int(ny)
        self.h, self.dy = float(h), float(dy)
        self.kap, self.f, self.m, self.Nc = float(kap), float(f), float(m), int(Nc)
        self.c_cs = self.Nc / (12.0 * np.pi)
        self.fm2 = self.f * self.f * self.m * self.m

        self.nr1, self.nz1, self.ny1 = self.nr + 1, self.nz + 1, self.ny + 1
        self.N = self.nr1 * self.nz1 * self.ny1
        self.ncells = self.nr * self.nz * self.ny
        self.tpb = 256
        self.gN = ((self.N + self.tpb - 1) // self.tpb,)
        self.gC = ((self.ncells + self.tpb - 1) // self.tpb,)
        self.gW = ((self.nr * (self.nz - 1) + self.tpb - 1) // self.tpb,)
        self.gP = ((self.nr1 * self.nz1 + self.tpb - 1) // self.tpb,)

        self.a_node = cp.asarray(a_node, dtype=cp.float64)
        self.a_mid = cp.asarray(a_mid, dtype=cp.float64)

        mod = _get_mod()
        self.k_cell_chi_mass = mod.get_function("k_cell_chi_mass")
        self.k_cell_chi_mass_adj = mod.get_function("k_cell_chi_mass_adj")
        self.k_faces_fwd = mod.get_function("k_faces_fwd")
        self.k_Z0_edges = mod.get_function("k_Z0_edges")
        self.k_d_edges_to_faces = mod.get_function("k_d_edges_to_faces")
        self.k_d_edges_to_faces_adj = mod.get_function("k_d_edges_to_faces_adj")
        self.k_cells_cs = mod.get_function("k_cells_cs")
        self.k_t4_edges = mod.get_function("k_t4_edges")
        self.k_vjp_faces = mod.get_function("k_vjp_faces")
        self.k_assemble_Fcs = mod.get_function("k_assemble_Fcs")
        self.k_Q_nodal_edges = mod.get_function("k_Q_nodal_edges")
        self.k_Q_nodal_cells = mod.get_function("k_Q_nodal_cells")
        self.k_mask_nodal = mod.get_function("k_mask_nodal")
        self.k_ym_force = mod.get_function("k_ym_force")
        self.k_wilson_force = mod.get_function("k_wilson_force")
        self.k_mask_force = mod.get_function("k_mask_force")
        self.k_gauss_resid = mod.get_function("k_gauss_resid")
        self.k_elliptic_A = mod.get_function("k_elliptic_A")
        self.k_line_precond = mod.get_function("k_line_precond")
        self.k_project_vel = mod.get_function("k_project_vel")
        self.k_kinetic_energy = mod.get_function("k_kinetic_energy")
        self.k_rkmk4_stage = mod.get_function("k_rkmk4_stage")

        self._alloc_state_and_work()
        self.reset_warm_start()

    def _alloc_state(self):
        N, nr1, nz1, ny1, nz, ny = self.N, self.nr1, self.nz1, self.ny1, self.nz, self.ny
        u = [cp.zeros((N, 4), dtype=cp.float64) for _ in range(3)]
        for l in range(3):
            u[l][:, 3] = 1.0
        X = cp.zeros((N, 3), dtype=cp.float64); X[:, 2] = 1.0
        return dict(
            u=u,
            b=[cp.zeros(N, dtype=cp.float64) for _ in range(3)],
            X=X,
            chi=cp.zeros(N, dtype=cp.float64),
            a3_z=cp.zeros((nz, ny1), dtype=cp.float64),
            a3_y=cp.zeros((nz1, ny), dtype=cp.float64),
            vu=[cp.zeros((N, 3), dtype=cp.float64) for _ in range(3)],
            bt=[cp.zeros(N, dtype=cp.float64) for _ in range(3)],
            xv=cp.zeros((N, 3), dtype=cp.float64),
            hv=cp.zeros(N, dtype=cp.float64),
        )

    def _alloc_state_and_work(self):
        N, ncells, nr, nz = self.N, self.ncells, self.nr, self.nz
        self.base = self._alloc_state()
        self.temp = self._alloc_state()
        self.Ustar = cp.zeros((self.nr1, self.nz1, 4), dtype=cp.float64)
        self.Ustar[..., 3] = 1.0

        # RKMK4 accumulators & Lie-algebra displacement o
        self.ou = [cp.zeros((N, 3), dtype=cp.float64) for _ in range(3)]
        self.au = [cp.zeros((N, 3), dtype=cp.float64) for _ in range(3)]
        self.ab = [cp.zeros(N, dtype=cp.float64) for _ in range(3)]
        self.aX = cp.zeros((N, 3), dtype=cp.float64)
        self.achi = cp.zeros(N, dtype=cp.float64)
        self.avu = [cp.zeros((N, 3), dtype=cp.float64) for _ in range(3)]
        self.abt = [cp.zeros(N, dtype=cp.float64) for _ in range(3)]
        self.axv = cp.zeros((N, 3), dtype=cp.float64)
        self.ahv = cp.zeros(N, dtype=cp.float64)

        # CS + YM + Wilson workspace (alias non-overlapping PCG & temp buffers onto G_bar to fit R2/R2_y in <5.8 GB!)
        self.W_chi = cp.zeros((ncells, 8), dtype=cp.float64)
        self.dW_chi = cp.zeros((ncells, 8), dtype=cp.float64)
        self.W_chi_bar = cp.zeros((ncells, 8), dtype=cp.float64)
        self.W0_all = cp.zeros((3, N, 4), dtype=cp.float64)
        self.p_all = cp.zeros((3, N), dtype=cp.float64)
        self.Z_all = cp.zeros((3, N), dtype=cp.float64)
        self.dG0_all = cp.zeros((3, N, 3), dtype=cp.float64)
        self.dp_all = cp.zeros((3, N), dtype=cp.float64)
        self.dZ_all = cp.zeros((3, N), dtype=cp.float64)
        self.Z0_e = cp.zeros((3, N), dtype=cp.float64)
        self.dZ0_val = cp.zeros((3, N), dtype=cp.float64)
        self.dZ0_bar = cp.zeros((3, N), dtype=cp.float64)
        self.ddZ0_bar = cp.zeros((3, N), dtype=cp.float64)
        self.Z0_bar = self.Z0_e  # Z0_e not used after dZ0_val is built
        self.dZ0_bar_e = cp.zeros((3, N), dtype=cp.float64)
        self.Au = [cp.zeros((N, 3), dtype=cp.float64) for _ in range(3)]
        self.Ab = [cp.zeros(N, dtype=cp.float64) for _ in range(3)]
        self.dAu = [cp.zeros((N, 3), dtype=cp.float64) for _ in range(3)]
        self.dAb = [cp.zeros(N, dtype=cp.float64) for _ in range(3)]
        self.Fu = [cp.zeros((N, 3), dtype=cp.float64) for _ in range(3)]
        self.Fb = [cp.zeros(N, dtype=cp.float64) for _ in range(3)]
        self.FX = cp.zeros((N, 3), dtype=cp.float64)
        self.Fchi = cp.zeros(N, dtype=cp.float64)
        self.G_bar = cp.zeros((3, N, 4, 3), dtype=cp.float64)  # 36*N doubles
        self.p_bar = cp.zeros((3, N), dtype=cp.float64)
        self.Z_bar = cp.zeros((3, N), dtype=cp.float64)
        # P_all & M_all are write-only in k_faces_fwd (never read later); alias onto G_bar tail!
        _gb_flat = self.G_bar.ravel()
        self.P_all = _gb_flat[0:3 * N].reshape(3, N)
        self.M_all = _gb_flat[3 * N:6 * N].reshape(3, N)
        self.V_ym_arr = cp.zeros(N, dtype=cp.float64)
        self.V_w_arr = cp.zeros(nr * (nz - 1), dtype=cp.float64)
        self.T_arr = self.V_ym_arr  # never live at same time as V_ym_arr

        # Gauss / PCG buffers (26*N doubles): NEVER live during compute_forces() -> alias cleanly onto G_bar (36*N)!
        off = 0
        def _slice_gb(count, shape):
            nonlocal off
            arr = _gb_flat[off:off + count].reshape(shape)
            off += count
            return arr
        self.Qxi = _slice_gb(3 * N, (N, 3))
        self.Qlam = _slice_gb(N, (N,))
        self.Rxi = _slice_gb(3 * N, (N, 3))
        self.Rlam = _slice_gb(N, (N,))
        self.mxi = _slice_gb(3 * N, (N, 3))
        self.mlam = _slice_gb(N, (N,))
        self.zxi = _slice_gb(3 * N, (N, 3))
        self.zlam = _slice_gb(N, (N,))
        self.pxi = _slice_gb(3 * N, (N, 3))
        self.plam = _slice_gb(N, (N,))
        self.Apxi = _slice_gb(3 * N, (N, 3))
        self.Aplam = _slice_gb(N, (N,))
        self.invD_xi = _slice_gb(N, (N,))
        self.invD_lam = _slice_gb(N, (N,))
        assert off <= 36 * N

        # Warm-start history (3 previous solutions = 12*N doubles, persists across steps)
        self.hist_xi = [cp.zeros((N, 3), dtype=cp.float64) for _ in range(3)]
        self.hist_lam = [cp.zeros(N, dtype=cp.float64) for _ in range(3)]

    def reset_warm_start(self):
        self.warm_count = 0
        self.warm_dt = None

    def load_state_from_cpu(self, u, b, X, chi, a3_z, a3_y, Ustar, vu, bt, xv, hv):
        """Upload padded or unpadded CPU state arrays to base AND sync temp."""
        shn = (self.nr1, self.nz1, self.ny1)
        def _pad(arr, extra=()):
            if arr.shape == shn + extra:
                return np.ascontiguousarray(arr, dtype=np.float64).reshape((self.N,) + extra)
            out = np.zeros(shn + extra, dtype=np.float64)
            out[tuple(slice(0, x) for x in arr.shape)] = arr
            return out.reshape((self.N,) + extra)
        for l in range(3):
            self.base["u"][l][:] = cp.asarray(_pad(u[l], (4,)))
            self.base["b"][l][:] = cp.asarray(_pad(b[l]))
            self.base["vu"][l][:] = cp.asarray(_pad(vu[l], (3,)))
            self.base["bt"][l][:] = cp.asarray(_pad(bt[l]))
            self.temp["u"][l][:] = self.base["u"][l]
            self.temp["b"][l][:] = self.base["b"][l]
            self.temp["vu"][l][:] = self.base["vu"][l]
            self.temp["bt"][l][:] = self.base["bt"][l]
        self.base["X"][:] = cp.asarray(X, dtype=np.float64).reshape(self.N, 3)
        self.base["chi"][:] = cp.asarray(chi, dtype=np.float64).reshape(self.N)
        self.base["a3_z"][:] = cp.asarray(a3_z, dtype=np.float64)
        self.base["a3_y"][:] = cp.asarray(a3_y, dtype=np.float64)
        self.base["xv"][:] = cp.asarray(xv, dtype=np.float64).reshape(self.N, 3)
        self.base["hv"][:] = cp.asarray(hv, dtype=np.float64).reshape(self.N)
        self.Ustar[:] = cp.asarray(Ustar, dtype=np.float64)
        for k in ("X", "chi", "a3_z", "a3_y", "xv", "hv"):
            self.temp[k][:] = self.base[k]
        self.reset_warm_start()

    def compute_cs_forces_only(self, st):
        """Compute exact masked pure Chern-Simons forces (Fu, Fb, FX, Fchi) for aligned P_var = P_var_YM + P_var_CS."""
        nr, nz, ny = self.nr, self.nz, self.ny
        for a in (self.dZ0_bar, self.ddZ0_bar, self.Z0_bar, self.dZ0_bar_e,
                  self.G_bar, self.p_bar, self.Z_bar, self.FX, self.Fchi):
            a.fill(0.0)
        for l in range(3):
            self.Au[l].fill(0.0); self.Ab[l].fill(0.0)
            self.dAu[l].fill(0.0); self.dAb[l].fill(0.0)
            self.Fu[l].fill(0.0); self.Fb[l].fill(0.0)

        u, b, X, chi = st["u"], st["b"], st["X"], st["chi"]
        vu, bt, xv, hv = st["vu"], st["bt"], st["xv"], st["hv"]

        self.k_cell_chi_mass(self.gC, (self.tpb,), (nr, nz, ny, chi, self.W_chi))
        self.k_cell_chi_mass(self.gC, (self.tpb,), (nr, nz, ny, hv, self.dW_chi))
        self.k_faces_fwd(self.gN, (self.tpb,), (
            nr, nz, ny, 1,
            u[0], u[1], u[2], b[0], b[1], b[2], X, chi, st["a3_z"], st["a3_y"],
            vu[0], vu[1], vu[2], bt[0], bt[1], bt[2], xv, hv,
            self.W0_all, self.p_all, self.P_all, self.M_all, self.Z_all,
            self.dG0_all, self.dp_all, self.dZ_all,
        ))
        self.G_bar.fill(0.0)
        self.k_Z0_edges(self.gN, (self.tpb,), (
            nr, nz, ny, u[0], u[1], u[2], X, chi, vu[0], vu[1], vu[2], bt[0], bt[1], bt[2], self.Z0_e
        ))
        self.k_d_edges_to_faces(self.gN, (self.tpb,), (nr, nz, ny, self.Z0_e, self.dZ0_val))
        self.Z0_bar.fill(0.0)
        self.k_cells_cs(self.gC, (self.tpb,), (
            nr, nz, ny, 1, self.c_cs,
            u[0], u[1], u[2], b[0], b[1], b[2], vu[0], vu[1], vu[2], bt[0], bt[1], bt[2],
            self.W0_all, self.p_all, self.Z_all, self.dG0_all, self.dp_all, self.dZ_all,
            self.W_chi, self.dW_chi, self.dZ0_val,
            self.dZ0_bar, self.ddZ0_bar,
            self.Au[0], self.Au[1], self.Au[2], self.Ab[0], self.Ab[1], self.Ab[2],
            self.dAu[0], self.dAu[1], self.dAu[2], self.dAb[0], self.dAb[1], self.dAb[2],
            self.Fu[0], self.Fu[1], self.Fu[2], self.Fb[0], self.Fb[1], self.Fb[2],
            self.W_chi_bar, self.G_bar, self.p_bar, self.Z_bar,
        ))
        self.k_d_edges_to_faces_adj(self.gN, (self.tpb,), (nr, nz, ny, self.dZ0_bar, self.Z0_bar))
        self.k_d_edges_to_faces_adj(self.gN, (self.tpb,), (nr, nz, ny, self.ddZ0_bar, self.dZ0_bar_e))
        self.k_t4_edges(self.gN, (self.tpb,), (
            nr, nz, ny, 1, self.c_cs,
            u[0], u[1], u[2], X, chi, vu[0], vu[1], vu[2], bt[0], bt[1], bt[2], xv, hv,
            self.Z0_bar, self.dZ0_bar_e,
            self.Au[0], self.Au[1], self.Au[2], self.Ab[0], self.Ab[1], self.Ab[2],
            self.dAu[0], self.dAu[1], self.dAu[2], self.dAb[0], self.dAb[1], self.dAb[2],
            self.Fu[0], self.Fu[1], self.Fu[2], self.FX, self.Fchi,
        ))
        self.k_vjp_faces(self.gN, (self.tpb,), (
            nr, nz, ny, u[0], u[1], u[2], X, chi, self.W0_all, self.p_all,
            self.G_bar, self.p_bar, self.Z_bar,
            self.Fu[0], self.Fu[1], self.Fu[2], self.Fb[0], self.Fb[1], self.Fb[2], self.FX, self.Fchi,
        ))
        self.k_cell_chi_mass_adj(self.gC, (self.tpb,), (nr, nz, ny, self.W_chi_bar, self.Fchi))
        self.k_assemble_Fcs(self.gN, (self.tpb,), (
            nr, nz, ny, vu[0], vu[1], vu[2], self.Au[0], self.Au[1], self.Au[2],
            self.dAu[0], self.dAu[1], self.dAu[2], self.dAb[0], self.dAb[1], self.dAb[2],
            self.Fu[0], self.Fu[1], self.Fu[2], self.Fb[0], self.Fb[1], self.Fb[2], self.FX, self.Fchi,
        ))
        self.k_mask_force(self.gN, (self.tpb,), (
            nr, nz, ny, self.Fu[0], self.Fu[1], self.Fu[2], self.Fb[0], self.Fb[1], self.Fb[2],
            self.FX, self.Fchi,
        ))

    def compute_forces(self, st):
        nr, nz, ny = self.nr, self.nz, self.ny
        for a in (self.dZ0_bar, self.ddZ0_bar, self.Z0_bar, self.dZ0_bar_e,
                  self.G_bar, self.p_bar, self.Z_bar, self.FX, self.Fchi):
            a.fill(0.0)
        for l in range(3):
            self.Au[l].fill(0.0); self.Ab[l].fill(0.0)
            self.dAu[l].fill(0.0); self.dAb[l].fill(0.0)
            self.Fu[l].fill(0.0); self.Fb[l].fill(0.0)

        u, b, X, chi = st["u"], st["b"], st["X"], st["chi"]
        vu, bt, xv, hv = st["vu"], st["bt"], st["xv"], st["hv"]

        self.k_cell_chi_mass(self.gC, (self.tpb,), (nr, nz, ny, chi, self.W_chi))
        self.k_cell_chi_mass(self.gC, (self.tpb,), (nr, nz, ny, hv, self.dW_chi))
        self.k_faces_fwd(self.gN, (self.tpb,), (
            nr, nz, ny, 1,
            u[0], u[1], u[2], b[0], b[1], b[2], X, chi, st["a3_z"], st["a3_y"],
            vu[0], vu[1], vu[2], bt[0], bt[1], bt[2], xv, hv,
            self.W0_all, self.p_all, self.P_all, self.M_all, self.Z_all,
            self.dG0_all, self.dp_all, self.dZ_all,
        ))
        # P_all & M_all alias G_bar[0:6*N] and are now dead -> zero G_bar right before k_cells_cs!
        self.G_bar.fill(0.0)
        self.k_Z0_edges(self.gN, (self.tpb,), (
            nr, nz, ny, u[0], u[1], u[2], X, chi, vu[0], vu[1], vu[2], bt[0], bt[1], bt[2], self.Z0_e
        ))
        self.k_d_edges_to_faces(self.gN, (self.tpb,), (nr, nz, ny, self.Z0_e, self.dZ0_val))
        # Z0_bar aliases Z0_e (now dead) -> zero Z0_bar right before k_d_edges_to_faces_adj!
        self.Z0_bar.fill(0.0)
        self.k_cells_cs(self.gC, (self.tpb,), (
            nr, nz, ny, 1, self.c_cs,
            u[0], u[1], u[2], b[0], b[1], b[2], vu[0], vu[1], vu[2], bt[0], bt[1], bt[2],
            self.W0_all, self.p_all, self.Z_all, self.dG0_all, self.dp_all, self.dZ_all,
            self.W_chi, self.dW_chi, self.dZ0_val,
            self.dZ0_bar, self.ddZ0_bar,
            self.Au[0], self.Au[1], self.Au[2], self.Ab[0], self.Ab[1], self.Ab[2],
            self.dAu[0], self.dAu[1], self.dAu[2], self.dAb[0], self.dAb[1], self.dAb[2],
            self.Fu[0], self.Fu[1], self.Fu[2], self.Fb[0], self.Fb[1], self.Fb[2],
            self.W_chi_bar, self.G_bar, self.p_bar, self.Z_bar,
        ))
        self.k_d_edges_to_faces_adj(self.gN, (self.tpb,), (nr, nz, ny, self.dZ0_bar, self.Z0_bar))
        self.k_d_edges_to_faces_adj(self.gN, (self.tpb,), (nr, nz, ny, self.ddZ0_bar, self.dZ0_bar_e))
        self.k_t4_edges(self.gN, (self.tpb,), (
            nr, nz, ny, 1, self.c_cs,
            u[0], u[1], u[2], X, chi, vu[0], vu[1], vu[2], bt[0], bt[1], bt[2], xv, hv,
            self.Z0_bar, self.dZ0_bar_e,
            self.Au[0], self.Au[1], self.Au[2], self.Ab[0], self.Ab[1], self.Ab[2],
            self.dAu[0], self.dAu[1], self.dAu[2], self.dAb[0], self.dAb[1], self.dAb[2],
            self.Fu[0], self.Fu[1], self.Fu[2], self.FX, self.Fchi,
        ))
        self.k_vjp_faces(self.gN, (self.tpb,), (
            nr, nz, ny, u[0], u[1], u[2], X, chi, self.W0_all, self.p_all,
            self.G_bar, self.p_bar, self.Z_bar,
            self.Fu[0], self.Fu[1], self.Fu[2], self.Fb[0], self.Fb[1], self.Fb[2], self.FX, self.Fchi,
        ))
        self.k_cell_chi_mass_adj(self.gC, (self.tpb,), (nr, nz, ny, self.W_chi_bar, self.Fchi))
        self.k_assemble_Fcs(self.gN, (self.tpb,), (
            nr, nz, ny, vu[0], vu[1], vu[2], self.Au[0], self.Au[1], self.Au[2],
            self.dAu[0], self.dAu[1], self.dAu[2], self.dAb[0], self.dAb[1], self.dAb[2],
            self.Fu[0], self.Fu[1], self.Fu[2], self.Fb[0], self.Fb[1], self.Fb[2], self.FX, self.Fchi,
        ))
        # Add YM + Wilson forces
        self.k_ym_force(self.gN, (self.tpb,), (
            nr, nz, ny, self.h, self.dy, self.kap, self.a_node, self.a_mid,
            u[0], u[1], u[2], b[0], b[1], b[2], X, chi,
            self.Fu[0], self.Fu[1], self.Fu[2], self.Fb[0], self.Fb[1], self.Fb[2],
            self.FX, self.Fchi, self.V_ym_arr,
        ))
        self.k_wilson_force(self.gW, (self.tpb,), (
            nr, nz, ny, self.h, self.fm2, u[2], self.Ustar, self.Fu[2], self.V_w_arr
        ))
        self.k_mask_force(self.gN, (self.tpb,), (
            nr, nz, ny, self.Fu[0], self.Fu[1], self.Fu[2], self.Fb[0], self.Fb[1], self.Fb[2],
            self.FX, self.Fchi,
        ))

    def compute_Q_and_gauss(self, st):
        """Compute exact nodal CS charge Q_h and Gauss residual G_h = -K^T M_v v - Q_h."""
        nr, nz, ny = self.nr, self.nz, self.ny
        u, b, X, chi = st["u"], st["b"], st["X"], st["chi"]
        vu, bt, xv, hv = st["vu"], st["bt"], st["xv"], st["hv"]

        self.dZ0_bar.fill(0.0); self.Z0_bar.fill(0.0)
        for l in range(3):
            self.Au[l].fill(0.0); self.Ab[l].fill(0.0)
        self.k_cell_chi_mass(self.gC, (self.tpb,), (nr, nz, ny, chi, self.W_chi))
        self.k_faces_fwd(self.gN, (self.tpb,), (
            nr, nz, ny, 0,
            u[0], u[1], u[2], b[0], b[1], b[2], X, chi, st["a3_z"], st["a3_y"],
            vu[0], vu[1], vu[2], bt[0], bt[1], bt[2], xv, hv,
            self.W0_all, self.p_all, self.P_all, self.M_all, self.Z_all,
            self.dG0_all, self.dp_all, self.dZ_all,
        ))
        self.k_cells_cs(self.gC, (self.tpb,), (
            nr, nz, ny, 0, self.c_cs,
            u[0], u[1], u[2], b[0], b[1], b[2], vu[0], vu[1], vu[2], bt[0], bt[1], bt[2],
            self.W0_all, self.p_all, self.Z_all, self.dG0_all, self.dp_all, self.dZ_all,
            self.W_chi, self.dW_chi, self.dZ0_val,
            self.dZ0_bar, self.ddZ0_bar,
            self.Au[0], self.Au[1], self.Au[2], self.Ab[0], self.Ab[1], self.Ab[2],
            self.dAu[0], self.dAu[1], self.dAu[2], self.dAb[0], self.dAb[1], self.dAb[2],
            self.Fu[0], self.Fu[1], self.Fu[2], self.Fb[0], self.Fb[1], self.Fb[2],
            self.W_chi_bar, self.G_bar, self.p_bar, self.Z_bar,
        ))
        self.k_d_edges_to_faces_adj(self.gN, (self.tpb,), (nr, nz, ny, self.dZ0_bar, self.Z0_bar))
        self.k_t4_edges(self.gN, (self.tpb,), (
            nr, nz, ny, 0, self.c_cs,
            u[0], u[1], u[2], X, chi, vu[0], vu[1], vu[2], bt[0], bt[1], bt[2], xv, hv,
            self.Z0_bar, self.dZ0_bar_e,
            self.Au[0], self.Au[1], self.Au[2], self.Ab[0], self.Ab[1], self.Ab[2],
            self.dAu[0], self.dAu[1], self.dAu[2], self.dAb[0], self.dAb[1], self.dAb[2],
            self.Fu[0], self.Fu[1], self.Fu[2], self.FX, self.Fchi,
        ))
        self.Qxi.fill(0.0); self.Qlam.fill(0.0)
        self.k_Q_nodal_edges(self.gN, (self.tpb,), (
            nr, nz, ny, u[0], u[1], u[2],
            self.Au[0], self.Au[1], self.Au[2], self.Ab[0], self.Ab[1], self.Ab[2],
            self.Qxi, self.Qlam,
        ))
        self.k_Q_nodal_cells(self.gC, (self.tpb,), (nr, nz, ny, self.c_cs, self.Z_all, self.Qlam))
        self.k_mask_nodal(self.gN, (self.tpb,), (nr, nz, ny, self.Qxi, self.Qlam))
        self.k_gauss_resid(self.gN, (self.tpb,), (
            nr, nz, ny, self.h, self.dy, self.kap, self.a_node, self.a_mid,
            u[0], u[1], u[2], X, vu[0], vu[1], vu[2], bt[0], bt[1], bt[2], xv,
            self.Qxi, self.Qlam, self.Rxi, self.Rlam,
        ))
        res_norm = float(cp.sqrt(cp.sum(self.Rxi * self.Rxi) + cp.sum(self.Rlam * self.Rlam)))
        q_norm = float(cp.sqrt(cp.sum(self.Qxi * self.Qxi) + cp.sum(self.Qlam * self.Qlam)))
        return res_norm, q_norm

    def compute_energy(self, st):
        nr, nz, ny = self.nr, self.nz, self.ny
        u, b, X, chi = st["u"], st["b"], st["X"], st["chi"]
        vu, bt, xv, hv = st["vu"], st["bt"], st["xv"], st["hv"]
        self.k_kinetic_energy(self.gN, (self.tpb,), (
            nr, nz, ny, self.h, self.dy, self.kap, self.a_node, self.a_mid,
            vu[0], vu[1], vu[2], bt[0], bt[1], bt[2], xv, hv, self.T_arr,
        ))
        T = float(cp.sum(self.T_arr))
        # V_ym and V_w (note: self.T_arr aliases self.V_ym_arr, so T MUST be summed first!)
        self.V_ym_arr.fill(0.0); self.V_w_arr.fill(0.0)
        for l in range(3):
            self.Fu[l].fill(0.0); self.Fb[l].fill(0.0)
        self.FX.fill(0.0); self.Fchi.fill(0.0)
        self.k_ym_force(self.gN, (self.tpb,), (
            nr, nz, ny, self.h, self.dy, self.kap, self.a_node, self.a_mid,
            u[0], u[1], u[2], b[0], b[1], b[2], X, chi,
            self.Fu[0], self.Fu[1], self.Fu[2], self.Fb[0], self.Fb[1], self.Fb[2],
            self.FX, self.Fchi, self.V_ym_arr,
        ))
        self.k_wilson_force(self.gW, (self.tpb,), (
            nr, nz, ny, self.h, self.fm2, u[2], self.Ustar, self.Fu[2], self.V_w_arr
        ))
        Vym = float(cp.sum(self.V_ym_arr))
        Vw = float(cp.sum(self.V_w_arr))
        return T, Vym, Vw, T + Vym + Vw

    def project_gauss(self, st, rtol=1e-10, maxiter=400, dt=None, use_warm=True, atol_q=1e-11, q_ref_floor=0.0):
        """Exact weighted SPD Gauss projection (K^T M_v K) mu = G_h via line-block PCG."""
        nr, nz, ny = self.nr, self.nz, self.ny
        u, X = st["u"], st["X"]
        rhs_norm, q_norm = self.compute_Q_and_gauss(st)
        if rhs_norm == 0.0:
            return dict(pre=0.0, post=0.0, pcg_rel=0.0, iters=0, q_norm=q_norm, dH_proj=0.0)

        # Kinetic energy before projection
        self.k_kinetic_energy(self.gN, (self.tpb,), (
            nr, nz, ny, self.h, self.dy, self.kap, self.a_node, self.a_mid,
            st["vu"][0], st["vu"][1], st["vu"][2], st["bt"][0], st["bt"][1], st["bt"][2],
            st["xv"], st["hv"], self.T_arr,
        ))
        T_before = float(cp.sum(self.T_arr))

        # Cubic warm-start extrapolation (uniform dt only; check residual vs zero guess!)
        if not use_warm or dt is None or (self.warm_dt is not None and abs(dt - self.warm_dt) > 1e-14):
            self.reset_warm_start()
        self.warm_dt = dt

        if use_warm and self.warm_count >= 1:
            if self.warm_count == 1:
                self.mxi[:] = self.hist_xi[0]
                self.mlam[:] = self.hist_lam[0]
            elif self.warm_count == 2:
                self.mxi[:] = 2.0 * self.hist_xi[0] - self.hist_xi[1]
                self.mlam[:] = 2.0 * self.hist_lam[0] - self.hist_lam[1]
            else:
                self.mxi[:] = 3.0 * self.hist_xi[0] - 3.0 * self.hist_xi[1] + self.hist_xi[2]
                self.mlam[:] = 3.0 * self.hist_lam[0] - 3.0 * self.hist_lam[1] + self.hist_lam[2]
            self.k_elliptic_A(self.gN, (self.tpb,), (
                nr, nz, ny, self.h, self.dy, self.kap, self.a_node, self.a_mid,
                u[0], u[1], u[2], X, self.mxi, self.mlam, self.Apxi, self.Aplam,
            ))
            # Check warm residual against original rhs_norm (zero guess)!
            r_warm_x = self.Rxi - self.Apxi
            r_warm_l = self.Rlam - self.Aplam
            warm_norm = float(cp.sqrt(cp.sum(r_warm_x * r_warm_x) + cp.sum(r_warm_l * r_warm_l)))
            if warm_norm < rhs_norm:
                self.Rxi[:] = r_warm_x
                self.Rlam[:] = r_warm_l
            else:
                self.mxi.fill(0.0); self.mlam.fill(0.0)
        else:
            self.mxi.fill(0.0); self.mlam.fill(0.0)

        q_scale = max(q_norm, q_ref_floor)
        tol_abs = max(1e-14 * q_scale, min(rtol * rhs_norm, atol_q * q_scale)) if atol_q is not None else (rtol * rhs_norm)
        r_norm = float(cp.sqrt(cp.sum(self.Rxi * self.Rxi) + cp.sum(self.Rlam * self.Rlam)))
        iters = 0
        if r_norm > tol_abs:
            self.k_line_precond(self.gP, (self.tpb,), (
                nr, nz, ny, self.h, self.dy, self.kap, self.a_node, self.a_mid,
                u[2], X, self.Rxi, self.Rlam, self.zxi, self.zlam, self.invD_xi, self.invD_lam,
            ))
            self.pxi[:] = self.zxi; self.plam[:] = self.zlam
            rz = float(cp.sum(self.Rxi * self.zxi) + cp.sum(self.Rlam * self.zlam))
            for it in range(1, maxiter + 1):
                iters = it
                self.k_elliptic_A(self.gN, (self.tpb,), (
                    nr, nz, ny, self.h, self.dy, self.kap, self.a_node, self.a_mid,
                    u[0], u[1], u[2], X, self.pxi, self.plam, self.Apxi, self.Aplam,
                ))
                pAp = float(cp.sum(self.pxi * self.Apxi) + cp.sum(self.plam * self.Aplam))
                if pAp <= 0.0:
                    break
                alpha = rz / pAp
                self.mxi += alpha * self.pxi
                self.mlam += alpha * self.plam
                self.Rxi -= alpha * self.Apxi
                self.Rlam -= alpha * self.Aplam
                r_norm = float(cp.sqrt(cp.sum(self.Rxi * self.Rxi) + cp.sum(self.Rlam * self.Rlam)))
                if r_norm <= tol_abs:
                    break
                self.k_line_precond(self.gP, (self.tpb,), (
                    nr, nz, ny, self.h, self.dy, self.kap, self.a_node, self.a_mid,
                    u[2], X, self.Rxi, self.Rlam, self.zxi, self.zlam, self.invD_xi, self.invD_lam,
                ))
                rz_new = float(cp.sum(self.Rxi * self.zxi) + cp.sum(self.Rlam * self.zlam))
                beta_cg = rz_new / rz
                self.pxi *= beta_cg; self.pxi += self.zxi
                self.plam *= beta_cg; self.plam += self.zlam
                rz = rz_new

        # Save warm-start history
        if use_warm and dt is not None:
            self.hist_xi[2][:] = self.hist_xi[1]; self.hist_lam[2][:] = self.hist_lam[1]
            self.hist_xi[1][:] = self.hist_xi[0]; self.hist_lam[1][:] = self.hist_lam[0]
            self.hist_xi[0][:] = self.mxi; self.hist_lam[0][:] = self.mlam
            self.warm_count = min(self.warm_count + 1, 3)

        # Apply velocity projection v <- v + K(mu)
        self.k_project_vel(self.gN, (self.tpb,), (
            nr, nz, ny, u[0], u[1], u[2], X, self.mxi, self.mlam,
            st["vu"][0], st["vu"][1], st["vu"][2], st["bt"][0], st["bt"][1], st["bt"][2], st["xv"],
        ))
        # Measure true post-projection Gauss residual & projection work
        self.k_gauss_resid(self.gN, (self.tpb,), (
            nr, nz, ny, self.h, self.dy, self.kap, self.a_node, self.a_mid,
            u[0], u[1], u[2], X,
            st["vu"][0], st["vu"][1], st["vu"][2], st["bt"][0], st["bt"][1], st["bt"][2], st["xv"],
            self.Qxi, self.Qlam, self.Rxi, self.Rlam,
        ))
        post_norm = float(cp.sqrt(cp.sum(self.Rxi * self.Rxi) + cp.sum(self.Rlam * self.Rlam)))
        self.k_kinetic_energy(self.gN, (self.tpb,), (
            nr, nz, ny, self.h, self.dy, self.kap, self.a_node, self.a_mid,
            st["vu"][0], st["vu"][1], st["vu"][2], st["bt"][0], st["bt"][1], st["bt"][2],
            st["xv"], st["hv"], self.T_arr,
        ))
        T_after = float(cp.sum(self.T_arr))
        return dict(
            pre=rhs_norm, post=post_norm, pcg_rel=r_norm / rhs_norm,
            iters=iters, q_norm=q_norm, dH_proj=T_after - T_before,
        )

    def step_rkmk4(self, dt, project=True, rtol=1e-6, atol_q=1e-11, q_ref_floor=0.0):
        nr, nz, ny = self.nr, self.nz, self.ny
        b, t = self.base, self.temp
        for stage in range(4):
            src = b if stage == 0 else t
            self.compute_forces(src)
            self.k_rkmk4_stage(self.gN, (self.tpb,), (
                nr, nz, ny, stage, dt, self.h, self.dy, self.kap, self.a_node, self.a_mid,
                b["u"][0], b["u"][1], b["u"][2], b["b"][0], b["b"][1], b["b"][2],
                b["X"], b["chi"], b["a3_z"], b["a3_y"],
                b["vu"][0], b["vu"][1], b["vu"][2], b["bt"][0], b["bt"][1], b["bt"][2], b["xv"], b["hv"],
                t["u"][0], t["u"][1], t["u"][2], t["b"][0], t["b"][1], t["b"][2],
                t["X"], t["chi"], t["a3_z"], t["a3_y"],
                t["vu"][0], t["vu"][1], t["vu"][2], t["bt"][0], t["bt"][1], t["bt"][2], t["xv"], t["hv"],
                self.ou[0], self.ou[1], self.ou[2],
                src["vu"][0], src["vu"][1], src["vu"][2], src["bt"][0], src["bt"][1], src["bt"][2],
                src["xv"], src["hv"],
                self.Fu[0], self.Fu[1], self.Fu[2], self.Fb[0], self.Fb[1], self.Fb[2], self.FX, self.Fchi,
                self.au[0], self.au[1], self.au[2], self.ab[0], self.ab[1], self.ab[2], self.aX, self.achi,
                self.avu[0], self.avu[1], self.avu[2], self.abt[0], self.abt[1], self.abt[2], self.axv, self.ahv,
            ))
        if project:
            return self.project_gauss(b, rtol=rtol, dt=dt, use_warm=True, atol_q=atol_q, q_ref_floor=q_ref_floor)
        return None


def run_synthetic_dynamical_suite():
    from m13_4b_ref_patch import Patch
    p = Patch(nr=6, nz=8, ny=6, h=0.25, dy=0.22)
    rng = np.random.default_rng(777)
    st0 = p.make_state(rng, amp=0.18)
    v0 = p.make_vel(rng, scale=0.08)

    print("=== M13.4b Full Variational RKMK4 + SPD Gauss GPU Verification (Synthetic Patch) ===")

    # 1. Initial Gauss projection to < 1e-12 + verify exact 4th-order RKMK4 convergence WITHOUT & WITH projection!
    def run_n(nsteps, T_end=0.08, project=False):
        eng = M134bGPUEngine(p.nr, p.nz, p.ny, p.h, p.dy, p.a_node, p.a_mid, p.kap, p.f, p.m, p.Nc)
        eng.load_state_from_cpu(
            st0["u"], st0["b"], st0["X"], st0["chi"], st0["a3_z"], st0["a3_y"], st0["Ustar"],
            v0["vu"], v0["beta"], v0["x"], v0["h"],
        )
        # Project initial seed to exact Gauss manifold (rtol=1e-13)
        p0 = eng.project_gauss(eng.base, rtol=1e-13, use_warm=False)
        _, _, _, H0 = eng.compute_energy(eng.base)
        dt = T_end / nsteps
        max_pre, max_post, proj_work, it_list = 0.0, 0.0, 0.0, []
        for _ in range(nsteps):
            info = eng.step_rkmk4(dt, project=project, rtol=1e-12)
            if info is not None:
                max_pre = max(max_pre, info["pre"])
                max_post = max(max_post, info["post"])
                proj_work += abs(info["dH_proj"])
                it_list.append(info["iters"])
        g_end, q_end = eng.compute_Q_and_gauss(eng.base)
        _, _, _, Hend = eng.compute_energy(eng.base)
        snap = cp.concatenate([eng.base["u"][0].ravel(), eng.base["b"][0].ravel(), eng.base["X"].ravel(), eng.base["vu"][0].ravel()])
        return cp.asnumpy(snap), abs(Hend - H0) / H0, g_end / q_end, max_pre / q_end, max_post / q_end, proj_work / H0, it_list, p0["post"] / p0["q_norm"]

    # Unprojected RKMK4: BOTH dH/H0 AND Gauss drift |G_h(T)|/|Q| must drop by 16x per dt halving (order 4.000)!
    res_unproj = []
    for ns in (16, 32, 64):
        r = run_n(ns, T_end=0.08, project=False)
        res_unproj.append(r)
        print(f"  [UNPROJ N={ns:2d}] dH/H0={r[1]:.3e}, G_end/Q={r[2]:.3e} (init_G/Q={r[7]:.3e})")
    ord_state = np.log2(np.linalg.norm(res_unproj[0][0] - res_unproj[1][0]) / np.linalg.norm(res_unproj[1][0] - res_unproj[2][0]))
    ord_H = np.log2(res_unproj[0][1] / res_unproj[1][1])
    ord_G = np.log2(res_unproj[0][2] / res_unproj[1][2])
    print(f"  --> UNPROJECTED CONVERGENCE ORDERS: state={ord_state:.4f}, dH={ord_H:.4f}, Gauss_Ward={ord_G:.4f}")
    assert ord_state > 3.95 and ord_H > 3.9 and ord_G > 3.9

    # Projected RKMK4 with cubic PCG warm-start:
    res_proj = []
    for ns in (16, 32, 64):
        r = run_n(ns, T_end=0.08, project=True)
        res_proj.append(r)
        print(f"  [PROJ   N={ns:2d}] dH/H0={r[1]:.3e}, max_pre/Q={r[3]:.3e}, max_post/Q={r[4]:.3e}, proj_work/H0={r[5]:.3e}, iters={r[6][:8]}")
    ord_p = np.log2(np.linalg.norm(res_proj[0][0] - res_proj[1][0]) / np.linalg.norm(res_proj[1][0] - res_proj[2][0]))
    print(f"  --> PROJECTED CONVERGENCE ORDER: state={ord_p:.4f}")
    assert ord_p > 3.95 and res_proj[-1][4] < 1e-11 and res_proj[2][5] < res_proj[1][5] < res_proj[0][5]

    print("ALL FULL-VARIATIONAL RKMK4 + SPD GAUSS + WARD + WARM-START GPU TESTS PASSED!")


if __name__ == "__main__":
    run_synthetic_dynamical_suite()
