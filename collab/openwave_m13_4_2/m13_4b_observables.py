#!/usr/bin/env python3
"""GPU/NumPy observables, independent stress-shell ledgers, triple charges,
exact discrete charge fluxes, and parallel-transported KK modal shell extractor
for M13.4b (exact m13_4b_v1 schema).

All physical lengths/times in f_pi^-1 where labeled `_fpi`, lattice coords in cigar units
(1 f_pi^-1 = 1 / F_CIGAR = 4.472369 cigar units).
"""
import numpy as np
import cupy as cp
from scipy.linalg import eigh
from scipy.special import eval_legendre

from m13_4b_seed import F_CIGAR, M_CIGAR, KAPPA, Y_HALF, a_of_y


OBS_CUDA_SRC = r"""
struct q4 { double x, y, z, w; };
struct v3 { double x, y, z; };

__device__ __forceinline__ q4 qmul(q4 a, q4 b) {
    return {
        a.w*b.x + b.w*a.x + a.y*b.z - a.z*b.y,
        a.w*b.y + b.w*a.y + a.z*b.x - a.x*b.z,
        a.w*b.z + b.w*a.z + a.x*b.y - a.y*b.x,
        a.w*b.w - (a.x*b.x + a.y*b.y + a.z*b.z)
    };
}
__device__ __forceinline__ q4 qinv(q4 a) { return {-a.x, -a.y, -a.z, a.w}; }
__device__ __forceinline__ v3 vadd(v3 a, v3 b) { return {a.x+b.x, a.y+b.y, a.z+b.z}; }
__device__ __forceinline__ v3 vsub(v3 a, v3 b) { return {a.x-b.x, a.y-b.y, a.z-b.z}; }
__device__ __forceinline__ v3 vmul(double s, v3 a) { return {s*a.x, s*a.y, s*a.z}; }
__device__ __forceinline__ double vdot(v3 a, v3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
__device__ __forceinline__ v3 vcross(v3 a, v3 b) {
    return {a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x};
}
__device__ __forceinline__ v3 qrot(q4 q, v3 v) {
    v3 qv = {q.x, q.y, q.z};
    v3 t = vadd(vmul(q.w, v), vcross(qv, v));
    return vadd(v, vmul(2.0, vcross(qv, t)));
}
__device__ __forceinline__ v3 qpull(q4 q, v3 v) { return qrot(qinv(q), v); }
__device__ __forceinline__ q4 ldq(const double* a, long long idx) {
    long long o = 4 * idx;
    return {a[o], a[o+1], a[o+2], a[o+3]};
}
__device__ __forceinline__ v3 ldv(const double* a, long long idx) {
    long long o = 3 * idx;
    return {a[o], a[o+1], a[o+2]};
}
__device__ __forceinline__ long long idxN(int r, int z, int y, int nz1, int ny1) {
    return ((long long)r * nz1 + z) * ny1 + y;
}
__device__ __forceinline__ double face_P(q4 uj0, q4 uj1, q4 uk0, q4 uk1, v3 X00, v3 X10, v3 X11, v3 X01) {
    q4 W0 = qmul(qmul(uj0, uk1), qinv(qmul(uk0, uj1)));
    v3 G0 = {2.0*W0.x, 2.0*W0.y, 2.0*W0.z};
    v3 G1 = qpull(uj0, G0);
    v3 G3 = qpull(uk0, G0);
    v3 G2 = qpull(uk1, G1);
    return 0.125 * (vdot(X00, G0) + vdot(X10, G1) + vdot(X11, G2) + vdot(X01, G3));
}
__device__ __forceinline__ void face_G4(q4 uj0, q4 uj1, q4 uk0, q4 uk1, v3 G[4], double* Ww_out) {
    q4 W0 = qmul(qmul(uj0, uk1), qinv(qmul(uk0, uj1)));
    *Ww_out = W0.w;
    G[0] = {2.0*W0.x, 2.0*W0.y, 2.0*W0.z};
    G[1] = qpull(uj0, G[0]);
    G[3] = qpull(uk0, G[0]);
    G[2] = qpull(uk1, G[1]);
}

extern "C" __global__ void k_cell_e_S_q(
    int nr, int nz, int ny, double h, double dy, double kap, double fm2,
    const double* __restrict__ a_node,
    const double* __restrict__ a_mid,
    const double* __restrict__ Z_kk,
    const double* __restrict__ u0, const double* __restrict__ u1, const double* __restrict__ u2,
    const double* __restrict__ b0, const double* __restrict__ b1, const double* __restrict__ b2,
    const double* __restrict__ X, const double* __restrict__ chi,
    const double* __restrict__ vu0, const double* __restrict__ vu1, const double* __restrict__ vu2,
    const double* __restrict__ bt0, const double* __restrict__ bt1, const double* __restrict__ bt2,
    const double* __restrict__ xv, const double* __restrict__ hv,
    const double* __restrict__ a3_z, const double* __restrict__ a3_y,
    double* __restrict__ e_tot_2d,
    double* __restrict__ S_r_2d,
    double* __restrict__ S_z_2d,
    double* __restrict__ q_dP_2d,
    double* __restrict__ U_cell_w,
    double* __restrict__ spec_2d
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int ncells = nr * nz;
    if (tid >= ncells) return;
    int ir = tid / nz;
    int iz = tid % nz;
    int nz1 = nz + 1, ny1 = ny + 1;
    double pi = 3.14159265358979323846;
    double c0 = 2.0 * pi * kap;
    double rm = (ir + 0.5) * h;
    double area_c = 2.0 * pi * rm * h * h;
    double inv_h = 1.0 / h;
    double inv_dy = 1.0 / dy;
    double inv_h2 = inv_h * inv_h;
    double inv_hdy = inv_h * inv_dy;
    double inv_rm = 1.0 / rm;

    // Incidence weights for exact staggered cell partitioning (sum_cells E_cell == H_exact to 1e-15!)
    double wr[2] = {(ir == 0) ? 1.0 : 0.5, (ir + 1 == nr) ? 1.0 : 0.5};
    double wz[2] = {(iz == 0) ? 1.0 : 0.5, (iz + 1 == nz) ? 1.0 : 0.5};
    double rho_n[2] = {(ir > 0) ? (ir * h) : (h / 8.0), (ir + 1) * h};

    // Exact staggered Hamiltonian accumulation E_cell + gauge-invariant 8-corner Poynting (Sr, Sz)
    double E_cell = 0.0;
    double Sr = 0.0, Sz = 0.0, q_sum = 0.0;
    double zEy0 = 0.0, zEy1 = 0.0, zEy2 = 0.0, zey = 0.0;
    double zFr0 = 0.0, zFr1 = 0.0, zFr2 = 0.0, zFz0 = 0.0;

    // 1. Wilson line U at the 4 corners of cell (ir, iz) + exact staggered Wilson energy!
    q4 U[2][2];
    for (int a = 0; a < 2; ++a) for (int b = 0; b < 2; ++b) U[a][b] = {0, 0, 0, 1};
    for (int k = 0; k < ny; ++k) {
        for (int a = 0; a < 2; ++a) for (int b = 0; b < 2; ++b) {
            q4 u2_ab = ldq(u2, idxN(ir + a, iz + b, k, nz1, ny1));
            U[a][b] = qmul(qinv(u2_ab), U[a][b]);
        }
    }
    for (int a = 0; a < 2; ++a) {
        int rn = ir + a;
        if (rn >= nr) continue;
        double ar_n = 2.0 * pi * rho_n[a] * h * h;
        for (int b = 0; b < 2; ++b) {
            int zn = iz + b;
            if (zn <= 0 || zn >= nz) continue;
            E_cell += wr[a] * wz[b] * ar_n * fm2 * (1.0 - U[a][b].w);
        }
    }

    // 2. Exact nodal/y-slice staggered kinetic + magnetic YM energies over y = 0..ny (incl. y=0, y=ny!)
    for (int k = 0; k <= ny; ++k) {
        double an = a_node[k];
        double wk_y = (k == 0 || k == ny) ? 1.0 : 1.0; // exact sum over all y=0..ny
        (void)wk_y;
        // (a) Sites (ir+a, iz+b, k): kinetic xv/hv (only free nodes r>0, r<nr, 0<z<nz, 0<y<ny)
        if (k > 0 && k < ny) {
            for (int a = 0; a < 2; ++a) {
                int rn = ir + a;
                if (rn <= 0 || rn >= nr) continue;
                double ms = c0 * (h * dy * an) / (double)rn;
                for (int b = 0; b < 2; ++b) {
                    int zn = iz + b;
                    if (zn <= 0 || zn >= nz) continue;
                    long long ni = idxN(rn, zn, k, nz1, ny1);
                    v3 xvv = ldv(xv, ni);
                    double hvv = hv[ni];
                    E_cell += wr[a] * wz[b] * 0.5 * ms * (vdot(xvv, xvv) + hvv * hvv);
                }
            }
        }
        // (b) l=0 edges (ir, iz+b, k): kinetic vu0/bt0 (free if 0<z<nz, 0<y<ny) + angular (0,phi)
        double m0 = c0 * rm * an * dy;
        double wa0 = c0 * (an / rm) * dy;
        for (int b = 0; b < 2; ++b) {
            int zn = iz + b;
            long long i0 = idxN(ir, zn, k, nz1, ny1);
            long long i1 = idxN(ir + 1, zn, k, nz1, ny1);
            if (zn > 0 && zn < nz && k > 0 && k < ny) {
                v3 v0 = ldv(vu0, i0); double bt0v = bt0[i0];
                E_cell += wz[b] * 0.5 * m0 * (vdot(v0, v0) + bt0v * bt0v);
            }
            v3 DX0 = vsub(qrot(ldq(u0, i0), ldv(X, i1)), ldv(X, i0));
            double dc0 = chi[i1] - chi[i0];
            E_cell += wz[b] * 0.5 * wa0 * (vdot(DX0, DX0) + dc0 * dc0);
        }
        // (c) l=1 edges (ir+a, iz, k): kinetic vu1/bt1 (free if r<nr, 0<y<ny) + angular (1,phi)
        for (int a = 0; a < 2; ++a) {
            int rn = ir + a;
            long long i0 = idxN(rn, iz, k, nz1, ny1);
            long long i1 = idxN(rn, iz + 1, k, nz1, ny1);
            if (rn < nr && k > 0 && k < ny) {
                double m1 = c0 * rho_n[a] * an * dy;
                v3 v1 = ldv(vu1, i0); double bt1v = bt1[i0];
                E_cell += wr[a] * 0.5 * m1 * (vdot(v1, v1) + bt1v * bt1v);
            }
            if (rn > 0) {
                double wa1 = c0 * (an / (rn * h)) * dy;
                v3 DX1 = vsub(qrot(ldq(u1, i0), ldv(X, i1)), ldv(X, i0));
                double dc1 = chi[i1] - chi[i0];
                E_cell += wr[a] * 0.5 * wa1 * (vdot(DX1, DX1) + dc1 * dc1);
            }
        }
        // (d) f=2 plaquette (rz) at (ir, iz, k): belongs 100% to cell (ir, iz)!
        {
            long long n00 = idxN(ir, iz, k, nz1, ny1);
            long long n10 = idxN(ir + 1, iz, k, nz1, ny1);
            long long n01 = idxN(ir, iz + 1, k, nz1, ny1);
            q4 Wrz = qmul(qmul(ldq(u0, n00), ldq(u1, n10)), qinv(qmul(ldq(u1, n00), ldq(u0, n01))));
            double prz = b0[n00] + b1[n10] - b0[n01] - b1[n00];
            double wf2 = c0 * rm * an * (dy * inv_h2);
            E_cell += 0.5 * wf2 * (8.0 * (1.0 - Wrz.w) + prz * prz);
        }
    }

    // 3. y-interval loop k = 0..ny-1: exact staggered y-edges/zy/yr plaquettes + 8-corner gauge-inv Poynting + dP!
    for (int k = 0; k < ny; ++k) {
        double am = a_mid[k];
        long long n000 = idxN(ir,   iz,   k,   nz1, ny1);
        long long n100 = idxN(ir+1, iz,   k,   nz1, ny1);
        long long n010 = idxN(ir,   iz+1, k,   nz1, ny1);
        long long n110 = idxN(ir+1, iz+1, k,   nz1, ny1);
        long long n001 = idxN(ir,   iz,   k+1, nz1, ny1);
        long long n101 = idxN(ir+1, iz,   k+1, nz1, ny1);
        long long n011 = idxN(ir,   iz+1, k+1, nz1, ny1);
        long long n111 = idxN(ir+1, iz+1, k+1, nz1, ny1);

        q4 u0_00 = ldq(u0, n000), u0_10 = ldq(u0, n010), u0_01 = ldq(u0, n001), u0_11 = ldq(u0, n011);
        q4 u1_00 = ldq(u1, n000), u1_10 = ldq(u1, n100), u1_01 = ldq(u1, n001), u1_11 = ldq(u1, n101);
        q4 u2_00 = ldq(u2, n000), u2_10 = ldq(u2, n100), u2_01 = ldq(u2, n010), u2_11 = ldq(u2, n110);
        v3 X000 = ldv(X, n000), X100 = ldv(X, n100), X010 = ldv(X, n010), X110 = ldv(X, n110);
        v3 X001 = ldv(X, n001), X101 = ldv(X, n101), X011 = ldv(X, n011), X111 = ldv(X, n111);

        // (a) l=2 edges (ir+a, iz+b, k): kinetic vu2/bt2 (free if r<nr, 0<z<nz) + angular (2,phi) (r>0)
        for (int a = 0; a < 2; ++a) {
            int rn = ir + a;
            for (int b = 0; b < 2; ++b) {
                int zn = iz + b;
                long long i0 = idxN(rn, zn, k, nz1, ny1);
                long long i1 = idxN(rn, zn, k + 1, nz1, ny1);
                if (rn < nr && zn > 0 && zn < nz) {
                    double m2 = c0 * rho_n[a] * am * (h * h * inv_dy);
                    v3 v2 = ldv(vu2, i0); double bt2v = bt2[i0];
                    E_cell += wr[a] * wz[b] * 0.5 * m2 * (vdot(v2, v2) + bt2v * bt2v);
                }
                if (rn > 0) {
                    double wa2 = c0 * (am / (rn * h)) * (h * h * inv_dy);
                    v3 DX2 = vsub(qrot(ldq(u2, i0), ldv(X, i1)), ldv(X, i0));
                    double dc2 = chi[i1] - chi[i0];
                    E_cell += wr[a] * wz[b] * 0.5 * wa2 * (vdot(DX2, DX2) + dc2 * dc2);
                }
            }
        }

        // (b) f=0 plaquette (zy) at ir and ir+1; f=1 plaquette (yr) at iz and iz+1; f=2 (rz) at k and k+1
        v3 Gzy0[4], Gzy1[4], Gyr0[4], Gyr1[4], Grz0[4], Grz1[4];
        double wzy0, wzy1, wyr0, wyr1, wrz0, wrz1;
        face_G4(u1_00, u1_01, u2_00, u2_01, Gzy0, &wzy0);
        face_G4(u1_10, u1_11, u2_10, u2_11, Gzy1, &wzy1);
        face_G4(u2_00, u2_10, u0_00, u0_01, Gyr0, &wyr0);
        face_G4(u2_01, u2_11, u0_10, u0_11, Gyr1, &wyr1);
        face_G4(u0_00, u0_10, u1_00, u1_10, Grz0, &wrz0);
        face_G4(u0_01, u0_11, u1_01, u1_11, Grz1, &wrz1);

        double pzy0 = b1[n000] + b2[n010] - b1[n001] - b2[n000];
        double pzy1 = b1[n100] + b2[n110] - b1[n101] - b2[n100];
        double pyr0 = b2[n000] + b0[n001] - b2[n100] - b0[n000];
        double pyr1 = b2[n010] + b0[n011] - b2[n110] - b0[n010];
        double prz0 = b0[n000] + b1[n100] - b0[n010] - b1[n000];
        double prz1 = b0[n001] + b1[n101] - b0[n011] - b1[n001];

        E_cell += wr[0] * 0.5 * (c0 * rho_n[0] * am * inv_dy) * (8.0 * (1.0 - wzy0) + pzy0 * pzy0);
        E_cell += wr[1] * 0.5 * (c0 * rho_n[1] * am * inv_dy) * (8.0 * (1.0 - wzy1) + pzy1 * pzy1);
        E_cell += wz[0] * 0.5 * (c0 * rm * am * inv_dy) * (8.0 * (1.0 - wyr0) + pyr0 * pyr0);
        E_cell += wz[1] * 0.5 * (c0 * rm * am * inv_dy) * (8.0 * (1.0 - wyr1) + pyr1 * pyr1);

        // (c) Exact 8-corner same-node gauge-invariant Poynting contraction (Sr, Sz)!
        //     Every inner product E(corner) . F(corner) lives at the EXACT SAME node (a,b,c)!
        v3 vu0_0[4] = {ldv(vu0, n000), ldv(vu0, n010), ldv(vu0, n001), ldv(vu0, n011)}; // indexed 2*c + b
        v3 vu0_1[4] = {qpull(u0_00, vu0_0[0]), qpull(u0_10, vu0_0[1]), qpull(u0_01, vu0_0[2]), qpull(u0_11, vu0_0[3])};
        v3 vu1_0[4] = {ldv(vu1, n000), ldv(vu1, n100), ldv(vu1, n001), ldv(vu1, n101)}; // indexed 2*c + a
        v3 vu1_1[4] = {qpull(u1_00, vu1_0[0]), qpull(u1_10, vu1_0[1]), qpull(u1_01, vu1_0[2]), qpull(u1_11, vu1_0[3])};
        v3 vu2_0[4] = {ldv(vu2, n000), ldv(vu2, n100), ldv(vu2, n010), ldv(vu2, n110)}; // indexed 2*b + a
        v3 vu2_1[4] = {qpull(u2_00, vu2_0[0]), qpull(u2_10, vu2_0[1]), qpull(u2_01, vu2_0[2]), qpull(u2_11, vu2_0[3])};

        v3 DXr_0[4] = {
            vsub(qrot(u0_00, X100), X000), vsub(qrot(u0_10, X110), X010),
            vsub(qrot(u0_01, X101), X001), vsub(qrot(u0_11, X111), X011)
        };
        v3 DXr_1[4] = {qpull(u0_00, DXr_0[0]), qpull(u0_10, DXr_0[1]), qpull(u0_01, DXr_0[2]), qpull(u0_11, DXr_0[3])};
        v3 DXz_0[4] = {
            vsub(qrot(u1_00, X010), X000), vsub(qrot(u1_10, X110), X100),
            vsub(qrot(u1_01, X011), X001), vsub(qrot(u1_11, X111), X101)
        };
        v3 DXz_1[4] = {qpull(u1_00, DXz_0[0]), qpull(u1_10, DXz_0[1]), qpull(u1_01, DXz_0[2]), qpull(u1_11, DXz_0[3])};

        v3 xvc[8] = {ldv(xv,n000), ldv(xv,n100), ldv(xv,n010), ldv(xv,n110),
                     ldv(xv,n001), ldv(xv,n101), ldv(xv,n011), ldv(xv,n111)}; // indexed 4*c + 2*b + a

        // Face corner index mapping from face_G4(j, k):
        //   G[0]=(0,0), G[1]=(j=1,k=0), G[2]=(j=1,k=1), G[3]=(j=0,k=1)
        //   Grz (j=r, k=z): (a,b) -> {0:0, 1:1, 2:3, 3:2} for 2*b+a
        //   Gzy (j=z, k=y): (b,c) -> {0:0, 1:1, 2:3, 3:2} for 2*c+b
        //   Gyr (j=y, k=r): (c,a) -> {0:0, 1:1, 2:3, 3:2} for 2*a+c
        const int map4[4] = {0, 1, 3, 2};
        double sr_su2 = 0.0, sz_su2 = 0.0;
        for (int c = 0; c < 2; ++c) {
            for (int b = 0; b < 2; ++b) {
                for (int a = 0; a < 2; ++a) {
                    v3 vr = (a == 0) ? vu0_0[2*c + b] : vu0_1[2*c + b];
                    v3 vz = (b == 0) ? vu1_0[2*c + a] : vu1_1[2*c + a];
                    v3 vy = (c == 0) ? vu2_0[2*b + a] : vu2_1[2*b + a];
                    v3 vp = xvc[4*c + 2*b + a];
                    v3 grz = (c == 0) ? Grz0[map4[2*b + a]] : Grz1[map4[2*b + a]];
                    v3 gzy = (a == 0) ? Gzy0[map4[2*c + b]] : Gzy1[map4[2*c + b]];
                    v3 gyr = (b == 0) ? Gyr0[map4[2*a + c]] : Gyr1[map4[2*a + c]];
                    v3 dxr = (a == 0) ? DXr_0[2*c + b] : DXr_1[2*c + b];
                    v3 dxz = (b == 0) ? DXz_0[2*c + a] : DXz_1[2*c + a];
                    sr_su2 += vdot(vz, grz) * (inv_h * inv_h2)
                            - vdot(vy, gyr) * (inv_dy * inv_hdy)
                            + vdot(vp, dxr) * (inv_rm * inv_h * inv_rm);
                    sz_su2 += -vdot(vr, grz) * (inv_h * inv_h2)
                            + vdot(vy, gzy) * (inv_dy * inv_hdy)
                            + vdot(vp, dxz) * (inv_rm * inv_h * inv_rm);
                }
            }
        }
        sr_su2 *= 0.125;
        sz_su2 *= 0.125;

        // Singlet Poynting (already gauge-invariant!)
        double er = 0.25*inv_h*(bt0[n000]+bt0[n010]+bt0[n001]+bt0[n011]);
        double ez = 0.25*inv_h*(bt1[n000]+bt1[n100]+bt1[n001]+bt1[n101]);
        double ey = 0.25*inv_dy*(bt2[n000]+bt2[n100]+bt2[n010]+bt2[n110]);
        double ep = 0.125*inv_rm*(hv[n000]+hv[n100]+hv[n010]+hv[n110]+hv[n001]+hv[n101]+hv[n011]+hv[n111]);
        double frz = 0.5*inv_h2*(prz0 + prz1);
        double fzy = 0.5*inv_hdy*(pzy0 + pzy1);
        double fry = -0.5*inv_hdy*(pyr0 + pyr1);
        double frp = 0.25*inv_h*inv_rm*((chi[n100]-chi[n000])+(chi[n110]-chi[n010])+(chi[n101]-chi[n001])+(chi[n111]-chi[n011]));
        double fzp = 0.25*inv_h*inv_rm*((chi[n010]-chi[n000])+(chi[n110]-chi[n100])+(chi[n011]-chi[n001])+(chi[n111]-chi[n101]));

        double w_s = -kap * am * dy;
        Sr += w_s * (sr_su2 + ez*frz + ey*fry + ep*frp);
        Sz += w_s * (sz_su2 - er*frz + ey*fzy + ep*fzp);

        // Smooth Z_kk-projected modes for 2D Parseval FFT high_k_frac
        double wz_k = dy * am * Z_kk[k];
        v3 Ey_avg = vmul(0.25*inv_dy, vadd(vadd(vu2_0[0], vu2_0[1]), vadd(vu2_0[2], vu2_0[3])));
        v3 Fry_avg = vmul(-0.5*inv_hdy, vadd(Gyr0[0], Gyr1[0]));
        v3 Fzy_avg = vmul(0.5*inv_hdy, vadd(Gzy0[0], Gzy1[0]));
        zEy0 += wz_k * Ey_avg.x; zEy1 += wz_k * Ey_avg.y; zEy2 += wz_k * Ey_avg.z; zey += wz_k * ey;
        zFr0 += wz_k * Fry_avg.x; zFr1 += wz_k * Fry_avg.y; zFr2 += wz_k * Fry_avg.z; zFz0 += wz_k * Fzy_avg.z;

        // Exact closed cochain dP for cell (ir, iz, k)
        double Pzy_0;
        if (ir == 0) {
            long long i_az0 = (long long)iz * ny1 + k;
            long long i_az1 = (long long)iz * ny1 + (k + 1);
            long long i_ay0 = (long long)iz * ny + k;
            long long i_ay1 = (long long)(iz + 1) * ny + k;
            Pzy_0 = 0.5 * (a3_z[i_az0] + a3_y[i_ay1] - a3_z[i_az1] - a3_y[i_ay0]);
        } else {
            Pzy_0 = 0.125 * (vdot(X000, Gzy0[0]) + vdot(X010, Gzy0[1]) + vdot(X011, Gzy0[2]) + vdot(X001, Gzy0[3]));
        }
        double Pzy_1 = 0.125 * (vdot(X100, Gzy1[0]) + vdot(X110, Gzy1[1]) + vdot(X111, Gzy1[2]) + vdot(X101, Gzy1[3]));
        double Pyr_0 = 0.125 * (vdot(X000, Gyr0[0]) + vdot(X001, Gyr0[1]) + vdot(X101, Gyr0[2]) + vdot(X100, Gyr0[3]));
        double Pyr_1 = 0.125 * (vdot(X010, Gyr1[0]) + vdot(X011, Gyr1[1]) + vdot(X111, Gyr1[2]) + vdot(X110, Gyr1[3]));
        double Prz_0 = 0.125 * (vdot(X000, Grz0[0]) + vdot(X100, Grz0[1]) + vdot(X110, Grz0[2]) + vdot(X010, Grz0[3]));
        double Prz_1 = 0.125 * (vdot(X001, Grz1[0]) + vdot(X101, Grz1[1]) + vdot(X111, Grz1[2]) + vdot(X011, Grz1[3]));
        double dP = (Pzy_1 - Pzy_0) + (Pyr_1 - Pyr_0) + (Prz_1 - Prz_0);
        q_sum += -dP / (2.0 * pi);
    }

    e_tot_2d[tid] = E_cell / area_c;
    S_r_2d[tid] = Sr;
    S_z_2d[tid] = Sz;
    q_dP_2d[tid] = q_sum;
    U_cell_w[tid] = 0.25 * (U[0][0].w + U[1][0].w + U[1][1].w + U[0][1].w);

    // 12 smooth weighted field channels for exact Parseval 2D FFT high_k_frac
    double s_area = sqrt(area_c);
    double s_g = s_area * sqrt(0.5 * kap);
    double s_u = s_area * sqrt(0.5 * fm2);
    q4 Uc = {0.25*(U[0][0].x+U[1][0].x+U[1][1].x+U[0][1].x),
             0.25*(U[0][0].y+U[1][0].y+U[1][1].y+U[0][1].y),
             0.25*(U[0][0].z+U[1][0].z+U[1][1].z+U[0][1].z),
             0.25*(U[0][0].w+U[1][0].w+U[1][1].w+U[0][1].w)};
    long long so = 12LL * tid;
    spec_2d[so + 0]  = s_g * zEy0;
    spec_2d[so + 1]  = s_g * zEy1;
    spec_2d[so + 2]  = s_g * zEy2;
    spec_2d[so + 3]  = s_g * zey;
    spec_2d[so + 4]  = s_g * zFr0;
    spec_2d[so + 5]  = s_g * zFr1;
    spec_2d[so + 6]  = s_g * zFr2;
    spec_2d[so + 7]  = s_g * zFz0;
    spec_2d[so + 8]  = s_u * Uc.x;
    spec_2d[so + 9]  = s_u * Uc.y;
    spec_2d[so + 10] = s_u * Uc.z;
    spec_2d[so + 11] = s_u * (1.0 - Uc.w);
}

__device__ __forceinline__ void cell_pt_8corner_means(
    int ir, int iz, int k, int nz1, int ny1,
    double h, double dy, double sth, double cth, q4 Tcur,
    const double* __restrict__ u0, const double* __restrict__ u1, const double* __restrict__ u2,
    const double* __restrict__ b0, const double* __restrict__ b1, const double* __restrict__ b2,
    const double* __restrict__ X, const double* __restrict__ chi,
    const double* __restrict__ vu0, const double* __restrict__ vu1, const double* __restrict__ vu2,
    const double* __restrict__ bt0, const double* __restrict__ bt1, const double* __restrict__ bt2,
    const double* __restrict__ xv, const double* __restrict__ hv,
    v3* Ey_p, v3* Fry_p, v3* Eth_p, v3* Frth_p, v3* Ep_p, v3* Frp_p,
    double* ey_s, double* fry_s, double* eth_s, double* frth_s, double* ep_s, double* frp_s,
    double* p_subcell_out
) {
    double rm = (ir + 0.5) * h;
    double inv_h = 1.0 / h, inv_dy = 1.0 / dy;
    double inv_h2 = inv_h * inv_h, inv_hdy = inv_h * inv_dy, inv_rm = 1.0 / rm;

    long long n000 = idxN(ir,   iz,   k,   nz1, ny1);
    long long n100 = idxN(ir+1, iz,   k,   nz1, ny1);
    long long n010 = idxN(ir,   iz+1, k,   nz1, ny1);
    long long n110 = idxN(ir+1, iz+1, k,   nz1, ny1);
    long long n001 = idxN(ir,   iz,   k+1, nz1, ny1);
    long long n101 = idxN(ir+1, iz,   k+1, nz1, ny1);
    long long n011 = idxN(ir,   iz+1, k+1, nz1, ny1);
    long long n111 = idxN(ir+1, iz+1, k+1, nz1, ny1);

    q4 u0_00 = ldq(u0, n000), u0_10 = ldq(u0, n010), u0_01 = ldq(u0, n001), u0_11 = ldq(u0, n011);
    q4 u1_00 = ldq(u1, n000), u1_10 = ldq(u1, n100), u1_01 = ldq(u1, n001), u1_11 = ldq(u1, n101);
    q4 u2_00 = ldq(u2, n000), u2_10 = ldq(u2, n100), u2_01 = ldq(u2, n010), u2_11 = ldq(u2, n110);
    v3 X000 = ldv(X, n000), X100 = ldv(X, n100), X010 = ldv(X, n010), X110 = ldv(X, n110);
    v3 X001 = ldv(X, n001), X101 = ldv(X, n101), X011 = ldv(X, n011), X111 = ldv(X, n111);

    // Parallel-transport quaternions from each of the 8 cell corners (4*c + 2*b + a) to (0,0,0) -> y=-Y via Tcur!
    q4 qc[8];
    qc[0] = Tcur;
    qc[1] = qmul(Tcur, u0_00);
    qc[2] = qmul(Tcur, u1_00);
    qc[3] = qmul(qc[1], u1_10);
    qc[4] = qmul(Tcur, u2_00);
    qc[5] = qmul(qc[4], u0_01);
    qc[6] = qmul(qc[4], u1_01);
    qc[7] = qmul(qc[5], u1_11);

    v3 Gzy0[4], Gzy1[4], Gyr0[4], Gyr1[4], Grz0[4], Grz1[4];
    double wtmp;
    face_G4(u1_00, u1_01, u2_00, u2_01, Gzy0, &wtmp);
    face_G4(u1_10, u1_11, u2_10, u2_11, Gzy1, &wtmp);
    face_G4(u2_00, u2_10, u0_00, u0_01, Gyr0, &wtmp);
    face_G4(u2_01, u2_11, u0_10, u0_11, Gyr1, &wtmp);
    face_G4(u0_00, u0_10, u1_00, u1_10, Grz0, &wtmp);
    face_G4(u0_01, u0_11, u1_01, u1_11, Grz1, &wtmp);

    v3 vu0_0[4] = {ldv(vu0, n000), ldv(vu0, n010), ldv(vu0, n001), ldv(vu0, n011)};
    v3 vu0_1[4] = {qpull(u0_00, vu0_0[0]), qpull(u0_10, vu0_0[1]), qpull(u0_01, vu0_0[2]), qpull(u0_11, vu0_0[3])};
    v3 vu1_0[4] = {ldv(vu1, n000), ldv(vu1, n100), ldv(vu1, n001), ldv(vu1, n101)};
    v3 vu1_1[4] = {qpull(u1_00, vu1_0[0]), qpull(u1_10, vu1_0[1]), qpull(u1_01, vu1_0[2]), qpull(u1_11, vu1_0[3])};
    v3 vu2_0[4] = {ldv(vu2, n000), ldv(vu2, n100), ldv(vu2, n010), ldv(vu2, n110)};
    v3 vu2_1[4] = {qpull(u2_00, vu2_0[0]), qpull(u2_10, vu2_0[1]), qpull(u2_01, vu2_0[2]), qpull(u2_11, vu2_0[3])};

    v3 DXr_0[4] = {
        vsub(qrot(u0_00, X100), X000), vsub(qrot(u0_10, X110), X010),
        vsub(qrot(u0_01, X101), X001), vsub(qrot(u0_11, X111), X011)
    };
    v3 DXr_1[4] = {qpull(u0_00, DXr_0[0]), qpull(u0_10, DXr_0[1]), qpull(u0_01, DXr_0[2]), qpull(u0_11, DXr_0[3])};
    v3 DXz_0[4] = {
        vsub(qrot(u1_00, X010), X000), vsub(qrot(u1_10, X110), X100),
        vsub(qrot(u1_01, X011), X001), vsub(qrot(u1_11, X111), X101)
    };
    v3 DXz_1[4] = {qpull(u1_00, DXz_0[0]), qpull(u1_10, DXz_0[1]), qpull(u1_01, DXz_0[2]), qpull(u1_11, DXz_0[3])};
    v3 xvc[8] = {ldv(xv,n000), ldv(xv,n100), ldv(xv,n010), ldv(xv,n110),
                 ldv(xv,n001), ldv(xv,n101), ldv(xv,n011), ldv(xv,n111)};

    const int map4[4] = {0, 1, 3, 2};
    v3 cEy[8], cFry[8], cEth[8], cFrth[8], cEp[8], cFrp[8];
    v3 mEy = {0,0,0}, mFry = {0,0,0}, mEth = {0,0,0}, mFrth = {0,0,0}, mEp = {0,0,0}, mFrp = {0,0,0};
    for (int c = 0; c < 2; ++c) {
        for (int b = 0; b < 2; ++b) {
            for (int a = 0; a < 2; ++a) {
                int idx = 4*c + 2*b + a;
                q4 q = qc[idx];
                v3 vr = (a == 0) ? vu0_0[2*c + b] : vu0_1[2*c + b];
                v3 vz = (b == 0) ? vu1_0[2*c + a] : vu1_1[2*c + a];
                v3 vy = (c == 0) ? vu2_0[2*b + a] : vu2_1[2*b + a];
                v3 vp = xvc[idx];
                v3 grz = (c == 0) ? Grz0[map4[2*b + a]] : Grz1[map4[2*b + a]];
                v3 gzy = (a == 0) ? Gzy0[map4[2*c + b]] : Gzy1[map4[2*c + b]];
                v3 gyr = (b == 0) ? Gyr0[map4[2*a + c]] : Gyr1[map4[2*a + c]];
                v3 dxr = (a == 0) ? DXr_0[2*c + b] : DXr_1[2*c + b];
                v3 dxz = (b == 0) ? DXz_0[2*c + a] : DXz_1[2*c + a];

                cEy[idx]   = qrot(q, vmul(inv_dy, vy));
                cFry[idx]  = qrot(q, vmul(inv_hdy, vsub(vmul(cth, gzy), vmul(sth, gyr))));
                cEth[idx]  = qrot(q, vmul(inv_h, vsub(vmul(cth, vr), vmul(sth, vz))));
                cFrth[idx] = qrot(q, vmul(-inv_h2, grz));
                cEp[idx]   = qrot(q, vmul(inv_rm, vp));
                cFrp[idx]  = qrot(q, vmul(inv_h * inv_rm, vadd(vmul(sth, dxr), vmul(cth, dxz))));

                mEy   = vadd(mEy,   cEy[idx]);
                mFry  = vadd(mFry,  cFry[idx]);
                mEth  = vadd(mEth,  cEth[idx]);
                mFrth = vadd(mFrth, cFrth[idx]);
                mEp   = vadd(mEp,   cEp[idx]);
                mFrp  = vadd(mFrp,  cFrp[idx]);
            }
        }
    }
    mEy = vmul(0.125, mEy); mFry = vmul(0.125, mFry);
    mEth = vmul(0.125, mEth); mFrth = vmul(0.125, mFrth);
    mEp = vmul(0.125, mEp); mFrp = vmul(0.125, mFrp);
    *Ey_p = mEy; *Fry_p = mFry; *Eth_p = mEth; *Frth_p = mFrth; *Ep_p = mEp; *Frp_p = mFrp;

    if (p_subcell_out != nullptr) {
        double psub = 0.0;
        for (int idx = 0; idx < 8; ++idx) {
            psub += vdot(vsub(cEy[idx], mEy), vsub(cFry[idx], mFry))
                  + vdot(vsub(cEth[idx], mEth), vsub(cFrth[idx], mFrth))
                  + vdot(vsub(cEp[idx], mEp), vsub(cFrp[idx], mFrp));
        }
        *p_subcell_out = 0.125 * psub;
    }

    // Singlet cell means (identical to k_cell_e_S_q; already gauge-invariant!)
    double er = 0.25*inv_h*(bt0[n000]+bt0[n010]+bt0[n001]+bt0[n011]);
    double ez = 0.25*inv_h*(bt1[n000]+bt1[n100]+bt1[n001]+bt1[n101]);
    double ey = 0.25*inv_dy*(bt2[n000]+bt2[n100]+bt2[n010]+bt2[n110]);
    double ep = 0.125*inv_rm*(hv[n000]+hv[n100]+hv[n010]+hv[n110]+hv[n001]+hv[n101]+hv[n011]+hv[n111]);
    double pzy0 = b1[n000] + b2[n010] - b1[n001] - b2[n000];
    double pzy1 = b1[n100] + b2[n110] - b1[n101] - b2[n100];
    double pyr0 = b2[n000] + b0[n001] - b2[n100] - b0[n000];
    double pyr1 = b2[n010] + b0[n011] - b2[n110] - b0[n010];
    double prz0 = b0[n000] + b1[n100] - b0[n010] - b1[n000];
    double prz1 = b0[n001] + b1[n101] - b0[n011] - b1[n001];
    double frz = 0.5*inv_h2*(prz0 + prz1);
    double fzy = 0.5*inv_hdy*(pzy0 + pzy1);
    double fry = -0.5*inv_hdy*(pyr0 + pyr1);
    double frp = 0.25*inv_h*inv_rm*((chi[n100]-chi[n000])+(chi[n110]-chi[n010])+(chi[n101]-chi[n001])+(chi[n111]-chi[n011]));
    double fzp = 0.25*inv_h*inv_rm*((chi[n010]-chi[n000])+(chi[n110]-chi[n100])+(chi[n011]-chi[n001])+(chi[n111]-chi[n101]));
    *ey_s = ey;
    *fry_s = sth * fry + cth * fzy;
    *eth_s = cth * er - sth * ez;
    *frth_s = -frz;
    *ep_s = ep;
    *frp_s = sth * frp + cth * fzp;
}

extern "C" __global__ void k_shell_band_pt(
    int nb, int nr, int nz, int ny, int n_vec, double h, double dy,
    const int* __restrict__ b_ir, const int* __restrict__ b_iz,
    const double* __restrict__ b_sth, const double* __restrict__ b_cth,
    const double* __restrict__ a_mid,
    const double* __restrict__ Z_kk,
    const double* __restrict__ phi_kk, // (n_vec, ny)
    const double* __restrict__ psi_m,  // (n_vec, ny)
    const double* __restrict__ u0, const double* __restrict__ u1, const double* __restrict__ u2,
    const double* __restrict__ b0, const double* __restrict__ b1, const double* __restrict__ b2,
    const double* __restrict__ X, const double* __restrict__ chi,
    const double* __restrict__ vu0, const double* __restrict__ vu1, const double* __restrict__ vu2,
    const double* __restrict__ bt0, const double* __restrict__ bt1, const double* __restrict__ bt2,
    const double* __restrict__ xv, const double* __restrict__ hv,
    double* __restrict__ E_out, // (n_ych, nb)
    double* __restrict__ F_out, // (n_ych, nb)
    double* __restrict__ P_yperp_out // (nb,) direct orthogonal-complement (y-perp + subcell-perp) radial power!
) {
    int ib = blockIdx.x * blockDim.x + threadIdx.x;
    if (ib >= nb) return;
    int ir = b_ir[ib];
    int iz = b_iz[ib];
    double sth = b_sth[ib];
    double cth = b_cth[ib];
    int nz1 = nz + 1, ny1 = ny + 1;

    // Total y-channels = 4 + 12*n_vec (max n_vec = 5 -> max 64 channels)
    double Eacc[64];
    double Facc[64];
    int n_ych = 4 + 12 * n_vec;
    for (int c = 0; c < n_ych; ++c) { Eacc[c] = 0.0; Facc[c] = 0.0; }

    double p_yperp = 0.0;
    q4 Tcur = {0.0, 0.0, 0.0, 1.0};
    for (int k = 0; k < ny; ++k) {
        v3 Ey_p, Fry_p, Eth_p, Frth_p, Ep_p, Frp_p;
        double ey, fry_s, eth_s, frth_s, ep, frp_s, p_sub;
        cell_pt_8corner_means(
            ir, iz, k, nz1, ny1, h, dy, sth, cth, Tcur,
            u0, u1, u2, b0, b1, b2, X, chi, vu0, vu1, vu2, bt0, bt1, bt2, xv, hv,
            &Ey_p, &Fry_p, &Eth_p, &Frth_p, &Ep_p, &Frp_p,
            &ey, &fry_s, &eth_s, &frth_s, &ep, &frp_s, &p_sub
        );
        double wy = dy * a_mid[k];
        p_yperp += wy * p_sub;

        double wZ = wy * Z_kk[k];
        Eacc[0] += wZ * Ey_p.x; Facc[0] += wZ * Fry_p.x;
        Eacc[1] += wZ * Ey_p.y; Facc[1] += wZ * Fry_p.y;
        Eacc[2] += wZ * Ey_p.z; Facc[2] += wZ * Fry_p.z;
        Eacc[3] += wZ * ey;     Facc[3] += wZ * fry_s;

        for (int n = 0; n < n_vec; ++n) {
            double wphi = wy * phi_kk[n * ny + k];
            double wpsi = wy * psi_m[n * ny + k];
            int base = 4 + 12 * n;
            Eacc[base+0] += wphi * Ey_p.x;  Facc[base+0] += wphi * Fry_p.x;
            Eacc[base+1] += wphi * Ey_p.y;  Facc[base+1] += wphi * Fry_p.y;
            Eacc[base+2] += wphi * Ey_p.z;  Facc[base+2] += wphi * Fry_p.z;
            Eacc[base+3] += wpsi * Eth_p.x; Facc[base+3] += wpsi * Frth_p.x;
            Eacc[base+4] += wpsi * Eth_p.y; Facc[base+4] += wpsi * Frth_p.y;
            Eacc[base+5] += wpsi * Eth_p.z; Facc[base+5] += wpsi * Frth_p.z;
            Eacc[base+6] += wpsi * Ep_p.x;  Facc[base+6] += wpsi * Frp_p.x;
            Eacc[base+7] += wpsi * Ep_p.y;  Facc[base+7] += wpsi * Frp_p.y;
            Eacc[base+8] += wpsi * Ep_p.z;  Facc[base+8] += wpsi * Frp_p.z;
            Eacc[base+9]  += wphi * ey;     Facc[base+9]  += wphi * fry_s;
            Eacc[base+10] += wpsi * eth_s;  Facc[base+10] += wpsi * frth_s;
            Eacc[base+11] += wpsi * ep;     Facc[base+11] += wpsi * frp_s;
        }
        q4 u2_00 = ldq(u2, idxN(ir, iz, k, nz1, ny1));
        Tcur = qmul(Tcur, u2_00);
    }

    // Pass 2: direct non-tautological y-orthogonal-complement power integration!
    Tcur = {0.0, 0.0, 0.0, 1.0};
    for (int k = 0; k < ny; ++k) {
        v3 Ey_p, Fry_p, Eth_p, Frth_p, Ep_p, Frp_p;
        double ey, fry_s, eth_s, frth_s, ep, frp_s;
        cell_pt_8corner_means(
            ir, iz, k, nz1, ny1, h, dy, sth, cth, Tcur,
            u0, u1, u2, b0, b1, b2, X, chi, vu0, vu1, vu2, bt0, bt1, bt2, xv, hv,
            &Ey_p, &Fry_p, &Eth_p, &Frth_p, &Ep_p, &Frp_p,
            &ey, &fry_s, &eth_s, &frth_s, &ep, &frp_s, nullptr
        );
        double z_k = Z_kk[k];
        v3 rEy = {Eacc[0]*z_k, Eacc[1]*z_k, Eacc[2]*z_k};
        v3 rFry = {Facc[0]*z_k, Facc[1]*z_k, Facc[2]*z_k};
        double rey = Eacc[3]*z_k, rfry = Facc[3]*z_k;
        v3 rEth = {0,0,0}, rFrth = {0,0,0}, rEp = {0,0,0}, rFrp = {0,0,0};
        double reth = 0.0, rfrth = 0.0, rep = 0.0, rfrp = 0.0;
        for (int n = 0; n < n_vec; ++n) {
            double ph = phi_kk[n * ny + k];
            double ps = psi_m[n * ny + k];
            int base = 4 + 12 * n;
            rEy.x += Eacc[base+0]*ph; rEy.y += Eacc[base+1]*ph; rEy.z += Eacc[base+2]*ph;
            rFry.x += Facc[base+0]*ph; rFry.y += Facc[base+1]*ph; rFry.z += Facc[base+2]*ph;
            rEth.x += Eacc[base+3]*ps; rEth.y += Eacc[base+4]*ps; rEth.z += Eacc[base+5]*ps;
            rFrth.x += Facc[base+3]*ps; rFrth.y += Facc[base+4]*ps; rFrth.z += Facc[base+5]*ps;
            rEp.x += Eacc[base+6]*ps; rEp.y += Eacc[base+7]*ps; rEp.z += Eacc[base+8]*ps;
            rFrp.x += Facc[base+6]*ps; rFrp.y += Facc[base+7]*ps; rFrp.z += Facc[base+8]*ps;
            rey += Eacc[base+9]*ph; rfry += Facc[base+9]*ph;
            reth += Eacc[base+10]*ps; rfrth += Facc[base+10]*ps;
            rep += Eacc[base+11]*ps; rfrp += Facc[base+11]*ps;
        }
        double wy = dy * a_mid[k];
        p_yperp += wy * (
            vdot(vsub(Ey_p, rEy), vsub(Fry_p, rFry))
            + vdot(vsub(Eth_p, rEth), vsub(Frth_p, rFrth))
            + vdot(vsub(Ep_p, rEp), vsub(Frp_p, rFrp))
            + (ey - rey)*(fry_s - rfry)
            + (eth_s - reth)*(frth_s - rfrth)
            + (ep - rep)*(frp_s - rfrp)
        );
        q4 u2_00 = ldq(u2, idxN(ir, iz, k, nz1, ny1));
        Tcur = qmul(Tcur, u2_00);
    }
    P_yperp_out[ib] = p_yperp;

    for (int c = 0; c < n_ych; ++c) {
        E_out[(long long)c * nb + ib] = Eacc[c];
        F_out[(long long)c * nb + ib] = Facc[c];
    }
}

__device__ __forceinline__ v3 logW_vec(q4 W) {
    double vn = sqrt(W.x*W.x + W.y*W.y + W.z*W.z);
    double sc = (vn > 1e-12) ? (2.0 * atan2(vn, W.w) / vn) : 2.0;
    return {sc * W.x, sc * W.y, sc * W.z};
}

__device__ __forceinline__ q4 ld_usm(
    int ax, int r, int z, int y, int nz1, int ny, int ny1,
    const double* u0, const double* u1, const double* u2
) {
    if (ax == 2) {
        if (y == ny - 1) return {0.0, 0.0, 0.0, 1.0};
        return ldq(u2, idxN(r, z, y, nz1, ny1));
    }
    if (y == ny) {
        q4 gs = ldq(u2, idxN(r, z, ny - 1, nz1, ny1));
        q4 ge = (ax == 0) ? ldq(u2, idxN(r + 1, z, ny - 1, nz1, ny1))
                          : ldq(u2, idxN(r, z + 1, ny - 1, nz1, ny1));
        return qmul(gs, qinv(ge));
    }
    return (ax == 0) ? ldq(u0, idxN(r, z, y, nz1, ny1))
                     : ldq(u1, idxN(r, z, y, nz1, ny1));
}

__device__ __forceinline__ v3 ld_Xsm(
    int r, int z, int y, int nz1, int ny, int ny1,
    const double* u2, const double* X
) {
    v3 xv = ldv(X, idxN(r, z, y, nz1, ny1));
    if (y == ny) {
        q4 g = ldq(u2, idxN(r, z, ny - 1, nz1, ny1));
        return qrot(g, xv);
    }
    return xv;
}

__device__ __forceinline__ q4 step_link(
    int ax, int c0, int c1, int c2, int sgn, int nstep,
    int nz1, int ny, int ny1,
    const double* u0, const double* u1, const double* u2
) {
    int c[3] = {c0, c1, c2};
    q4 acc = {0.0, 0.0, 0.0, 1.0};
    for (int m = 0; m < nstep; ++m) {
        if (sgn > 0) {
            q4 ul = ld_usm(ax, c[0], c[1], c[2], nz1, ny, ny1, u0, u1, u2);
            acc = qmul(acc, ul);
            c[ax] += 1;
        } else {
            c[ax] -= 1;
            q4 ul = ld_usm(ax, c[0], c[1], c[2], nz1, ny, ny1, u0, u1, u2);
            acc = qmul(acc, qinv(ul));
        }
    }
    return acc;
}

__device__ __forceinline__ v3 clover_F_node(
    int j, int k, int r, int z, int y, int nr, int nz, int ny,
    const double* u0, const double* u1, const double* u2
) {
    int c[3] = {r, z, y};
    int lim[3] = {nr, nz, ny};
    int nz1 = nz + 1, ny1 = ny + 1;

    v3 F1 = {0.0, 0.0, 0.0};
    double cnt1 = 0.0;
    const int sgn2[2] = {1, -1};
    for (int a = 0; a < 2; ++a) {
        int sj = sgn2[a];
        if (c[j] + sj < 0 || c[j] + sj > lim[j]) continue;
        for (int b = 0; b < 2; ++b) {
            int sk = sgn2[b];
            if (c[k] + sk < 0 || c[k] + sk > lim[k]) continue;
            int p1[3] = {c[0], c[1], c[2]}; p1[j] += sj;
            int p2[3] = {p1[0], p1[1], p1[2]}; p2[k] += sk;
            int p3[3] = {c[0], c[1], c[2]}; p3[k] += sk;
            q4 e1 = step_link(j, c[0], c[1], c[2], sj, 1, nz1, ny, ny1, u0, u1, u2);
            q4 e2 = step_link(k, p1[0], p1[1], p1[2], sk, 1, nz1, ny, ny1, u0, u1, u2);
            q4 e3 = step_link(j, p2[0], p2[1], p2[2], -sj, 1, nz1, ny, ny1, u0, u1, u2);
            q4 e4 = step_link(k, p3[0], p3[1], p3[2], -sk, 1, nz1, ny, ny1, u0, u1, u2);
            q4 W = qmul(qmul(e1, e2), qmul(e3, e4));
            v3 G = vmul((double)(sj * sk), logW_vec(W));
            F1 = vadd(F1, G);
            cnt1 += 1.0;
        }
    }
    F1 = vmul(1.0 / cnt1, F1);

    if (c[j] >= 2 && c[j] <= lim[j] - 2 && c[k] >= 2 && c[k] <= lim[k] - 2) {
        v3 F2 = {0.0, 0.0, 0.0};
        for (int a = 0; a < 2; ++a) {
            int sj = sgn2[a];
            for (int b = 0; b < 2; ++b) {
                int sk = sgn2[b];
                int p1[3] = {c[0], c[1], c[2]}; p1[j] += 2 * sj;
                int p2[3] = {p1[0], p1[1], p1[2]}; p2[k] += 2 * sk;
                int p3[3] = {c[0], c[1], c[2]}; p3[k] += 2 * sk;
                q4 e1 = step_link(j, c[0], c[1], c[2], sj, 2, nz1, ny, ny1, u0, u1, u2);
                q4 e2 = step_link(k, p1[0], p1[1], p1[2], sk, 2, nz1, ny, ny1, u0, u1, u2);
                q4 e3 = step_link(j, p2[0], p2[1], p2[2], -sj, 2, nz1, ny, ny1, u0, u1, u2);
                q4 e4 = step_link(k, p3[0], p3[1], p3[2], -sk, 2, nz1, ny, ny1, u0, u1, u2);
                q4 W = qmul(qmul(e1, e2), qmul(e3, e4));
                v3 G = vmul(0.25 * (double)(sj * sk), logW_vec(W));
                F2 = vadd(F2, G);
            }
        }
        F2 = vmul(0.25, F2);
        return vsub(vmul(4.0 / 3.0, F1), vmul(1.0 / 3.0, F2));
    }
    return F1;
}

__device__ __forceinline__ v3 centered_DX_node(
    int ax, int r, int z, int y, int nr, int nz, int ny,
    const double* u0, const double* u1, const double* u2, const double* X
) {
    int c[3] = {r, z, y};
    int lim[3] = {nr, nz, ny};
    int nz1 = nz + 1, ny1 = ny + 1;
    v3 X0 = ld_Xsm(r, z, y, nz1, ny, ny1, u2, X);

    v3 D1 = {0.0, 0.0, 0.0};
    if (c[ax] > 0 && c[ax] < lim[ax]) {
        int cp[3] = {c[0], c[1], c[2]}; cp[ax] += 1;
        int cm[3] = {c[0], c[1], c[2]}; cm[ax] -= 1;
        q4 up = ld_usm(ax, c[0], c[1], c[2], nz1, ny, ny1, u0, u1, u2);
        q4 um = ld_usm(ax, cm[0], cm[1], cm[2], nz1, ny, ny1, u0, u1, u2);
        v3 fwd = vsub(qrot(up, ld_Xsm(cp[0], cp[1], cp[2], nz1, ny, ny1, u2, X)), X0);
        v3 bwd = vsub(X0, qpull(um, ld_Xsm(cm[0], cm[1], cm[2], nz1, ny, ny1, u2, X)));
        D1 = vmul(0.5, vadd(fwd, bwd));
    } else if (c[ax] == 0) {
        int cp[3] = {c[0], c[1], c[2]}; cp[ax] += 1;
        q4 up = ld_usm(ax, c[0], c[1], c[2], nz1, ny, ny1, u0, u1, u2);
        D1 = vsub(qrot(up, ld_Xsm(cp[0], cp[1], cp[2], nz1, ny, ny1, u2, X)), X0);
    } else {
        int cm[3] = {c[0], c[1], c[2]}; cm[ax] -= 1;
        q4 um = ld_usm(ax, cm[0], cm[1], cm[2], nz1, ny, ny1, u0, u1, u2);
        D1 = vsub(X0, qpull(um, ld_Xsm(cm[0], cm[1], cm[2], nz1, ny, ny1, u2, X)));
    }

    if (c[ax] >= 2 && c[ax] <= lim[ax] - 2) {
        int cp2[3] = {c[0], c[1], c[2]}; cp2[ax] += 2;
        int cm2[3] = {c[0], c[1], c[2]}; cm2[ax] -= 2;
        q4 u2p = step_link(ax, c[0], c[1], c[2], +1, 2, nz1, ny, ny1, u0, u1, u2);
        q4 u2m = step_link(ax, c[0], c[1], c[2], -1, 2, nz1, ny, ny1, u0, u1, u2);
        v3 fwd2 = vsub(qrot(u2p, ld_Xsm(cp2[0], cp2[1], cp2[2], nz1, ny, ny1, u2, X)), X0);
        v3 bwd2 = vsub(X0, qrot(u2m, ld_Xsm(cm2[0], cm2[1], cm2[2], nz1, ny, ny1, u2, X)));
        v3 D2 = vmul(0.25, vadd(fwd2, bwd2));
        return vsub(vmul(4.0 / 3.0, D1), vmul(1.0 / 3.0, D2));
    }
    return D1;
}

extern "C" __global__ void k_Q_FF_symanzik(
    int nr, int nz, int ny,
    const double* __restrict__ u0, const double* __restrict__ u1, const double* __restrict__ u2,
    const double* __restrict__ X,
    double* __restrict__ out_sum
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int nr1 = nr + 1, nz1 = nz + 1, ny1 = ny + 1;
    long long N = (long long)nr1 * nz1 * ny1;
    if (tid >= N) return;
    int y = (int)(tid % ny1);
    long long rz = tid / ny1;
    int z = (int)(rz % nz1);
    int r = (int)(rz / nz1);

    double wr = (r == 0 || r == nr) ? 0.5 : 1.0;
    double wz = (z == 0 || z == nz) ? 0.5 : 1.0;
    double wy = (y == 0 || y == ny) ? 0.5 : 1.0;

    v3 F_zy = clover_F_node(1, 2, r, z, y, nr, nz, ny, u0, u1, u2);
    v3 F_yr = clover_F_node(2, 0, r, z, y, nr, nz, ny, u0, u1, u2);
    v3 F_rz = clover_F_node(0, 1, r, z, y, nr, nz, ny, u0, u1, u2);
    v3 DX_r = centered_DX_node(0, r, z, y, nr, nz, ny, u0, u1, u2, X);
    v3 DX_z = centered_DX_node(1, r, z, y, nr, nz, ny, u0, u1, u2, X);
    v3 DX_y = centered_DX_node(2, r, z, y, nr, nz, ny, u0, u1, u2, X);

    double val = -0.5 * (wr * wz * wy) * (vdot(F_zy, DX_r) + vdot(F_yr, DX_z) + vdot(F_rz, DX_y))
                 / (2.0 * 3.14159265358979323846);
    atomicAdd(out_sum, val);
}

extern "C" __global__ void k_wilson_U_2d(
    int nr, int nz, int ny,
    const double* __restrict__ u2,
    double* __restrict__ U_out // (nr+1, nz+1, 4)
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int nr1 = nr + 1, nz1 = nz + 1, ny1 = ny + 1;
    if (tid >= nr1 * nz1) return;
    int r = tid / nz1;
    int z = tid % nz1;
    q4 U = {0.0, 0.0, 0.0, 1.0};
    for (int k = 0; k < ny; ++k) {
        q4 u2k = ldq(u2, idxN(r, z, k, nz1, ny1));
        U = qmul(qinv(u2k), U);
    }
    double nrm = sqrt(U.x*U.x + U.y*U.y + U.z*U.z + U.w*U.w);
    double inv_n = (nrm > 1e-30) ? (1.0 / nrm) : 1.0;
    long long o = 4LL * tid;
    U_out[o + 0] = U.x * inv_n;
    U_out[o + 1] = U.y * inv_n;
    U_out[o + 2] = U.z * inv_n;
    U_out[o + 3] = U.w * inv_n;
}

__device__ __forceinline__ double chi_node_w(int r, int z, int nr, int nz, const double* chi_c) {
    int r0 = (r > 0) ? (r - 1) : 0;
    int r1 = (r < nr) ? r : (nr - 1);
    double wr0 = (r == 0) ? 0.0 : ((r == nr) ? 1.0 : 0.5);
    double wr1 = (r == 0) ? 1.0 : ((r == nr) ? 0.0 : 0.5);
    int z0 = (z > 0) ? (z - 1) : 0;
    int z1 = (z < nz) ? z : (nz - 1);
    double wz0 = (z == 0) ? 0.0 : ((z == nz) ? 1.0 : 0.5);
    double wz1 = (z == 0) ? 1.0 : ((z == nz) ? 0.0 : 0.5);
    return wr0 * (wz0 * chi_c[r0*nz + z0] + wz1 * chi_c[r0*nz + z1])
         + wr1 * (wz0 * chi_c[r1*nz + z0] + wz1 * chi_c[r1*nz + z1]);
}
__device__ __forceinline__ double chi_edge0_w(int r, int z, int nr, int nz, const double* chi_c) {
    int z0 = (z > 0) ? (z - 1) : 0;
    int z1 = (z < nz) ? z : (nz - 1);
    double wz0 = (z == 0) ? 0.0 : ((z == nz) ? 1.0 : 0.5);
    double wz1 = (z == 0) ? 1.0 : ((z == nz) ? 0.0 : 0.5);
    return wz0 * chi_c[r*nz + z0] + wz1 * chi_c[r*nz + z1];
}
__device__ __forceinline__ double chi_edge1_w(int r, int z, int nr, int nz, const double* chi_c) {
    int r0 = (r > 0) ? (r - 1) : 0;
    int r1 = (r < nr) ? r : (nr - 1);
    double wr0 = (r == 0) ? 0.0 : ((r == nr) ? 1.0 : 0.5);
    double wr1 = (r == 0) ? 1.0 : ((r == nr) ? 0.0 : 0.5);
    return wr0 * chi_c[r0*nz + z] + wr1 * chi_c[r1*nz + z];
}

// Exact discrete variational Noether YM Poynting flux P_chi^YM matching H_chi's staggered partition.
// 100% pure-gauge invariant, supported strictly on unequal stencil weights, 100% independent of H_chi!
extern "C" __global__ void k_var_poynting_ym(
    int nr, int nz, int ny, double h, double dy, double kap,
    const double* __restrict__ a_node,
    const double* __restrict__ a_mid,
    const double* __restrict__ chi_c,
    const double* __restrict__ u0, const double* __restrict__ u1, const double* __restrict__ u2,
    const double* __restrict__ b0, const double* __restrict__ b1, const double* __restrict__ b2,
    const double* __restrict__ X, const double* __restrict__ chi_f,
    const double* __restrict__ vu0, const double* __restrict__ vu1, const double* __restrict__ vu2,
    const double* __restrict__ bt0, const double* __restrict__ bt1, const double* __restrict__ bt2,
    const double* __restrict__ xv, const double* __restrict__ hv,
    double* __restrict__ P_ym_out
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int nr1 = nr + 1, nz1 = nz + 1, ny1 = ny + 1;
    long long N = (long long)nr1 * nz1 * ny1;
    if (tid >= N) return;
    int y = (int)(tid % ny1);
    long long t = tid / ny1;
    int z = (int)(t % nz1);
    int r = (int)(t / nz1);
    long long sr = (long long)nz1 * ny1, sz = ny1, sy = 1;
    double c0 = 2.0 * 3.14159265358979323846 * kap;
    double rho_n = (r > 0) ? (r * h) : (h / 8.0);
    double rho_m = (r + 0.5) * h;

    const double* uu[3] = {u0, u1, u2};
    const double* bb[3] = {b0, b1, b2};
    const double* vu[3] = {vu0, vu1, vu2};
    const double* bt[3] = {bt0, bt1, bt2};
    const int J[3] = {1, 2, 0};
    const int KK[3] = {2, 0, 1};
    const int nlim[3] = {nr, nz, ny};
    const long long strd[3] = {sr, sz, sy};
    int coords[3] = {r, z, y};

    double p_acc = 0.0;

    // 1. Base plaquettes f = 0 (z,y), 1 (y,r), 2 (r,z)
    for (int f = 0; f < 3; f++) {
        int j = J[f], k = KK[f];
        if (coords[j] >= nlim[j] || coords[k] >= nlim[k]) continue;
        double ch_f = (f == 0) ? chi_edge1_w(r, z, nr, nz, chi_c)
                    : ((f == 1) ? chi_edge0_w(r, z, nr, nz, chi_c)
                                : chi_c[r*nz + z]);
        double dj0 = 0.0, dk1 = 0.0, dj1 = 0.0, dk0 = 0.0;
        if (f == 0) {
            dk0 = chi_node_w(r, z, nr, nz, chi_c) - ch_f;
            dk1 = chi_node_w(r, z + 1, nr, nz, chi_c) - ch_f;
        } else if (f == 1) {
            dj0 = chi_node_w(r, z, nr, nz, chi_c) - ch_f;
            dj1 = chi_node_w(r + 1, z, nr, nz, chi_c) - ch_f;
        } else {
            dj0 = chi_edge0_w(r, z, nr, nz, chi_c) - ch_f;
            dj1 = chi_edge0_w(r, z + 1, nr, nz, chi_c) - ch_f;
            dk0 = chi_edge1_w(r, z, nr, nz, chi_c) - ch_f;
            dk1 = chi_edge1_w(r + 1, z, nr, nz, chi_c) - ch_f;
        }
        if (dj0 == 0.0 && dk1 == 0.0 && dj1 == 0.0 && dk0 == 0.0) continue;

        long long sj = strd[j], sk = strd[k];
        long long i00 = tid, i10 = tid + sj, i01 = tid + sk;
        q4 uj0 = ldq(uu[j], i00), uj1 = ldq(uu[j], i01);
        q4 uk0 = ldq(uu[k], i00), uk1 = ldq(uu[k], i10);
        q4 W0 = qmul(qmul(uj0, uk1), qinv(qmul(uk0, uj1)));
        v3 G0 = {2.0 * W0.x, 2.0 * W0.y, 2.0 * W0.z};
        double pf = bb[j][i00] + bb[k][i10] - bb[j][i01] - bb[k][i00];
        double wf = (f == 0) ? (c0 * rho_n * a_mid[y] / dy)
                  : ((f == 1) ? (c0 * rho_m * a_mid[y] / dy)
                              : (c0 * rho_m * a_node[y] * (dy / (h * h))));
        v3 Lbar = vmul(-wf, G0);
        v3 Rbar = vmul(wf, G0);
        double pbar = -wf * pf;

        if (dj0 != 0.0) p_acc -= dj0 * (vdot(ldv(vu[j], i00), Lbar) + bt[j][i00] * pbar);
        if (dk1 != 0.0) p_acc -= dk1 * (vdot(ldv(vu[k], i10), qpull(uj0, Lbar)) + bt[k][i10] * pbar);
        if (dj1 != 0.0) p_acc -= dj1 * (vdot(ldv(vu[j], i01), qpull(uk0, Rbar)) + bt[j][i01] * (-pbar));
        if (dk0 != 0.0) p_acc -= dk0 * (vdot(ldv(vu[k], i00), Rbar) + bt[k][i00] * (-pbar));
    }

    // 2. Angular faces (l, phi) for l = 0 (r-edge) and l = 1 (z-edge)
    for (int l = 0; l < 2; l++) {
        if (coords[l] >= nlim[l]) continue;
        double ch_e = (l == 0) ? chi_edge0_w(r, z, nr, nz, chi_c) : chi_edge1_w(r, z, nr, nz, chi_c);
        int re = r + (l == 0), ze = z + (l == 1);
        double ds0 = chi_node_w(r, z, nr, nz, chi_c) - ch_e;
        double ds1 = chi_node_w(re, ze, nr, nz, chi_c) - ch_e;
        if (ds0 == 0.0 && ds1 == 0.0) continue;
        double wa = 0.0;
        if (l == 0) wa = c0 * (a_node[y] / rho_m) * dy;
        else if (l == 1 && r > 0) wa = c0 * (a_node[y] / (r * h)) * dy;
        if (wa == 0.0) continue;
        long long ie = tid + strd[l];
        q4 ul = ldq(uu[l], tid);
        v3 Xs = ldv(X, tid), Xe = ldv(X, ie);
        v3 DX = vsub(qrot(ul, Xe), Xs);
        double dchi = chi_f[ie] - chi_f[tid];
        v3 ybar = vmul(-wa, DX);
        double cbar = -wa * dchi;
        if (ds1 != 0.0) p_acc -= ds1 * (vdot(ldv(xv, ie), qpull(ul, ybar)) + hv[ie] * cbar);
        if (ds0 != 0.0) p_acc -= ds0 * (vdot(ldv(xv, tid), vmul(-1.0, ybar)) + hv[tid] * (-cbar));
    }

    P_ym_out[tid] = p_acc;
}

// Exact localized Chern-Simons Noether contribution P_chi^CS = -sum_dof chi_dof * (v_dof . F_CS_dof)
// Aligns primary P_var = P_var^YM + P_var^CS identically with clean-room G6 full-action P_var!
extern "C" __global__ void k_var_poynting_cs(
    int nr, int nz, int ny,
    const double* __restrict__ chi_c,
    const double* __restrict__ vu0, const double* __restrict__ vu1, const double* __restrict__ vu2,
    const double* __restrict__ bt0, const double* __restrict__ bt1, const double* __restrict__ bt2,
    const double* __restrict__ xv, const double* __restrict__ hv,
    const double* __restrict__ Fu0, const double* __restrict__ Fu1, const double* __restrict__ Fu2,
    const double* __restrict__ Fb0, const double* __restrict__ Fb1, const double* __restrict__ Fb2,
    const double* __restrict__ FX, const double* __restrict__ Fchi,
    double* __restrict__ P_cs_out
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int nr1 = nr + 1, nz1 = nz + 1, ny1 = ny + 1;
    long long N = (long long)nr1 * nz1 * ny1;
    if (tid >= N) return;
    int y = (int)(tid % ny1);
    long long t = tid / ny1;
    int z = (int)(t % nz1);
    int r = (int)(t / nz1);
    double p_cs = 0.0;
    if (r < nr) {
        double c0 = chi_edge0_w(r, z, nr, nz, chi_c);
        if (c0 != 0.0) p_cs -= c0 * (vdot(ldv(vu0, tid), ldv(Fu0, tid)) + bt0[tid] * Fb0[tid]);
    }
    if (z < nz) {
        double c1 = chi_edge1_w(r, z, nr, nz, chi_c);
        if (c1 != 0.0) p_cs -= c1 * (vdot(ldv(vu1, tid), ldv(Fu1, tid)) + bt1[tid] * Fb1[tid]);
    }
    double cn = chi_node_w(r, z, nr, nz, chi_c);
    if (cn != 0.0) {
        if (y < ny) p_cs -= cn * (vdot(ldv(vu2, tid), ldv(Fu2, tid)) + bt2[tid] * Fb2[tid]);
        p_cs -= cn * (vdot(ldv(xv, tid), ldv(FX, tid)) + hv[tid] * Fchi[tid]);
    }
    P_cs_out[tid] = p_cs;
}
"""


def quintic_taper(r, r0, delta):
    """Smooth C^2 quintic radial window chi(r): 1 for r<=r0-delta, 0 for r>=r0+delta.
    Returns (chi, dchi_dr)."""
    u = (r - (r0 - delta)) / (2.0 * delta)
    uc = np.clip(u, 0.0, 1.0)
    chi = 1.0 - uc**3 * (10.0 - 15.0 * uc + 6.0 * uc**2)
    du = np.where((u > 0.0) & (u < 1.0), 1.0 / (2.0 * delta), 0.0)
    dchi_dr = -(30.0 * uc**2 * (1.0 - uc)**2) * du
    return chi, dchi_dr


def build_discrete_kk_basis(ny, dy, a_node, a_mid):
    """Exact discrete a-weighted orthonormal Sturm-Liouville KK eigenbasis on y in [-Y, Y]."""
    m = ny - 1
    diag = (a_mid[:-1] + a_mid[1:]) / dy
    off = -a_mid[1:-1] / dy
    K_mat = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
    M_diag = dy * a_node[1:-1]
    inv_sqrt_M = 1.0 / np.sqrt(M_diag)
    A_sym = (inv_sqrt_M[:, None] * K_mat) * inv_sqrt_M[None, :]
    evals, evecs = eigh(A_sym)
    n_vec = min(5, m)
    lam = evals[:n_vec]
    psi = np.zeros((n_vec, ny + 1), dtype=np.float64)
    phi = np.zeros((n_vec, ny), dtype=np.float64)
    for k in range(n_vec):
        psi[k, 1:-1] = evecs[:, k] * inv_sqrt_M
        if psi[k, 1] < 0.0:
            psi[k] *= -1.0
        phi[k] = (psi[k, 1:] - psi[k, :-1]) / (dy * np.sqrt(lam[k]))
    norm_Z = np.sqrt(np.sum(dy / a_mid))
    Z = 1.0 / (a_mid * norm_Z)
    return psi, phi, Z, lam


def _qinv(a):
    o = a.copy(); o[..., :3] = -o[..., :3]; return o


def _qmul(a, b):
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([
        aw * bx + bw * ax + ay * bz - az * by,
        aw * by + bw * ay + az * bx - ax * bz,
        aw * bz + bw * az + ax * by - ay * bx,
        aw * bw - (ax * bx + ay * by + az * bz),
    ], axis=-1)


def _qrot(q, v):
    qv = q[..., :3]; qw = q[..., 3:4]
    return v + 2.0 * np.cross(qv, qw * v + np.cross(qv, v))


def _dq_dt(q, v):
    """Exact time derivative d/dt q = 0.5 * (v, 0) * q matching expg(dt*v)*q."""
    vx, vy, vz = 0.5 * v[..., 0], 0.5 * v[..., 1], 0.5 * v[..., 2]
    qx, qy, qz, qw = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        vx * qw + vy * qz - vz * qy,
        vy * qw + vz * qx - vx * qz,
        vz * qw + vx * qy - vy * qx,
        -(vx * qx + vy * qy + vz * qz),
    ], axis=-1)


def _dqmul(a, da, b, db):
    return _qmul(da, b) + _qmul(a, db)


def _dqrot(q, dq, v, dv):
    # qrot(q, v) = v + 2 qv x (qw v + qv x v)
    qv, qw = q[..., :3], q[..., 3:4]
    dqv, dqw = dq[..., :3], dq[..., 3:4]
    t = qw * v + np.cross(qv, v)
    dt = dqw * v + qw * dv + np.cross(dqv, v) + np.cross(qv, dv)
    return dv + 2.0 * (np.cross(dqv, t) + np.cross(qv, dt))


def _face_dP_dt(uj0, duj0, uj1, duj1, uk0, duk0, uk1, duk1,
                X00, dX00, X10, dX10, X11, dX11, X01, dX01):
    """Exact analytical time derivative dP_f/dt of the discrete closed cochain face P_f!"""
    A = _qmul(uj0, uk1); dA = _dqmul(uj0, duj0, uk1, duk1)
    B = _qmul(uk0, uj1); dB = _dqmul(uk0, duk0, uj1, duj1)
    Bi = _qinv(B); dBi = _qinv(dB)
    W0 = _qmul(A, Bi); dW0 = _dqmul(A, dA, Bi, dBi)
    G0 = 2.0 * W0[..., :3]; dG0 = 2.0 * dW0[..., :3]

    uj0i, duj0i = _qinv(uj0), _qinv(duj0)
    uk0i, duk0i = _qinv(uk0), _qinv(duk0)
    uk1i, duk1i = _qinv(uk1), _qinv(duk1)

    G1 = _qrot(uj0i, G0); dG1 = _dqrot(uj0i, duj0i, G0, dG0)
    G3 = _qrot(uk0i, G0); dG3 = _dqrot(uk0i, duk0i, G0, dG0)
    G2 = _qrot(uk1i, G1); dG2 = _dqrot(uk1i, duk1i, G1, dG1)

    return 0.125 * (
        np.sum(dX00 * G0 + X00 * dG0, axis=-1)
        + np.sum(dX10 * G1 + X10 * dG1, axis=-1)
        + np.sum(dX11 * G2 + X11 * dG2, axis=-1)
        + np.sum(dX01 * G3 + X01 * dG3, axis=-1)
    )


def _sph_tri_int(U0, U1, U2):
    Uc = U0 + U1 + U2
    Uc /= np.maximum(np.linalg.norm(Uc, axis=-1, keepdims=True), 1e-30)
    d1 = U1 - U0; d2 = U2 - U0
    dUp = np.stack([-Uc[..., 1], Uc[..., 0], np.zeros_like(Uc[..., 0]), np.zeros_like(Uc[..., 0])], axis=-1)
    M = np.stack([Uc, d1, d2, dUp], axis=-1)
    return 0.5 * np.linalg.det(M) / np.pi


def _s3_cell_vol(Ua, Ub, Uc, Ud):
    def mid(p, q):
        m = p + q
        return m / np.maximum(np.linalg.norm(m, axis=-1, keepdims=True), 1e-30)
    def quad_vol(q00, q10, q11, q01):
        return _sph_tri_int(q00, q10, q11) + _sph_tri_int(q00, q11, q01)
    mab = mid(Ua, Ub); mbc = mid(Ub, Uc); mcd = mid(Uc, Ud); mda = mid(Ud, Ua)
    mc = mid(mab, mcd)
    return (quad_vol(Ua, mab, mc, mda) + quad_vol(mab, Ub, mbc, mc)
            + quad_vol(mc, mbc, Uc, mcd) + quad_vol(mda, mc, mcd, Ud))


class M134bObservables:
    """Computes all pre-registered M13.4b observables on GPU/CPU with exact m13_4b_v1 schema."""
    def __init__(self, nr, nz, ny, R, r1_fpi=1.50, r2_fpi=1.90, delta_fpi=0.05,
                 r_com_fpi=1.50, r_ball_fpi=1.20):
        self.nr, self.nz, self.ny, self.R = nr, nz, ny, R
        self.nr1, self.nz1, self.ny1 = nr + 1, nz + 1, ny + 1
        self.h = R / nr
        self.dy = 2.0 * Y_HALF / ny
        self.r_n = np.linspace(0.0, R, nr + 1)
        self.z_n = np.linspace(-R, R, nz + 1)
        self.y_n = np.linspace(-Y_HALF, Y_HALF, ny + 1)
        self.r_m = self.r_n[:-1] + 0.5 * self.h
        self.z_m = self.z_n[:-1] + 0.5 * self.h
        self.y_m = self.y_n[:-1] + 0.5 * self.dy
        self.a_node = a_of_y(self.y_n)
        self.a_mid = a_of_y(self.y_m)

        self.r1_cig = r1_fpi / F_CIGAR
        self.r2_cig = r2_fpi / F_CIGAR
        self.delta_cig = delta_fpi / F_CIGAR
        self.r_com_cig = r_com_fpi / F_CIGAR
        self.r_ball_cig = r_ball_fpi / F_CIGAR

        Rm, Zm = np.meshgrid(self.r_m, self.z_m, indexing="ij")
        rad_m = np.sqrt(Rm**2 + Zm**2)
        inv_rad_m = np.where(rad_m > 1e-12, 1.0 / np.where(rad_m > 1e-12, rad_m, 1.0), 0.0)
        self.Rm, self.Zm, self.rad_m = Rm, Zm, rad_m
        self.chi1_c, d1_c = quintic_taper(rad_m, self.r1_cig, self.delta_cig)
        self.chi2_c, d2_c = quintic_taper(rad_m, self.r2_cig, self.delta_cig)
        self.g1c_r, self.g1c_z = d1_c * Rm * inv_rad_m, d1_c * Zm * inv_rad_m
        self.g2c_r, self.g2c_z = d2_c * Rm * inv_rad_m, d2_c * Zm * inv_rad_m
        self.band1 = np.abs(d1_c) > 0.0
        self.band2 = np.abs(d2_c) > 0.0
        self.d1_c, self.d2_c = d1_c, d2_c
        self.cos_th_m = Zm * inv_rad_m
        self.sin_th_m = Rm * inv_rad_m
        self.area_rz_c = 2.0 * np.pi * self.Rm * (self.h * self.h)

        # Left half-ball Omega_L = {rad_m < r2_cig and z < 0} for exact Stokes F_mid + F_outer!
        self.zmid = nz // 2
        self.omega_L = (rad_m < self.r2_cig) & (np.arange(nz)[None, :] < self.zmid)

        # Discrete a-weighted KK basis & shell multipoles (ell = 0..8)
        self.psi_kk, self.phi_kk, self.Z_kk, self.lam_kk = build_discrete_kk_basis(
            ny, self.dy, self.a_node, self.a_mid
        )
        self.n_vec = len(self.lam_kk)
        self.M_vec_fpi = np.sqrt(self.lam_kk) / F_CIGAR
        self.M_pi_fpi = M_CIGAR / F_CIGAR

        wy = self.dy * self.a_mid
        psi_m = 0.5 * (self.psi_kk[:, :-1] + self.psi_kk[:, 1:])
        for n in range(psi_m.shape[0]):
            for m_ in range(n):
                psi_m[n] -= np.sum(wy * psi_m[n] * psi_m[m_]) * psi_m[m_]
            psi_m[n] /= max(np.sqrt(np.sum(wy * psi_m[n] ** 2)), 1e-30)
        self.psi_m = np.ascontiguousarray(psi_m, dtype=np.float64)

        self.L_max = 8
        self.leg_basis = {}
        self.leg_basis_m1 = {}
        self.vsh_basis_q1 = {}
        for k_idx, (band, d_c) in enumerate([(self.band1, self.d1_c), (self.band2, self.d2_c)], start=1):
            w_b = 2.0 * np.pi * self.Rm[band] * (self.h * self.h) * (-d_c[band])
            cth = self.cos_th_m[band]
            sth = self.sin_th_m[band]
            nb_k = int(np.sum(band))
            # m=0 Legendre P_ell(cos theta) for ell = 0..8 (q=0 y-sector: pion_a2, singlet, vec_y_a2, vec_om_y)
            B0 = np.zeros((self.L_max + 1, nb_k), dtype=np.float64)
            for ell in range(self.L_max + 1):
                v = eval_legendre(ell, cth)
                for j in range(ell):
                    v -= np.sum(w_b * v * B0[j]) * B0[j]
                nrm = np.sqrt(np.sum(w_b * v * v))
                B0[ell] = v / max(nrm, 1e-30)
            self.leg_basis[k_idx] = (band, w_b, B0)
            # m=1 Associated Legendre P_ell^1(cos theta) = sin(theta) * P_ell'(cos theta) for ell = 1..8
            # (q=+-1 y-sector: pion_a0/a1, vec_y_a0/a1; q=0 transverse vectors: vec_th/ph_a2, vec_om_th/ph)
            # Row 0 stays identically zero (no ell=0 m=1 harmonic!)
            B1 = np.zeros((self.L_max + 1, nb_k), dtype=np.float64)
            for ell in range(1, self.L_max + 1):
                p_coef = np.zeros(ell + 1); p_coef[ell] = 1.0
                dp_coef = np.polynomial.legendre.legder(p_coef)
                v = sth * np.polynomial.legendre.legval(cth, dp_coef)
                for j in range(1, ell):
                    v -= np.sum(w_b * v * B1[j]) * B1[j]
                nrm = np.sqrt(np.sum(w_b * v * v))
                B1[ell] = v / max(nrm, 1e-30)
            self.leg_basis_m1[k_idx] = (band, w_b, B1)
            # Exact 4-component orthonormal vector spherical harmonics (TE1, TE2, TM1, TM2) x (ell = 1..8)
            # for q=+-1 charged transverse massive vectors on R^4 = (a0_th, a0_ph, a1_th, a1_ph)!
            BV = np.zeros((4 * self.L_max, 4, nb_k), dtype=np.float64)
            idx_v = 0
            for ell in range(1, self.L_max + 1):
                p_coef = np.zeros(ell + 1); p_coef[ell] = 1.0
                dp1 = np.polynomial.legendre.legder(p_coef, 1)
                dp2 = np.polynomial.legendre.legder(p_coef, 2)
                u_l = np.polynomial.legendre.legval(cth, dp1)
                w_l = cth * u_l - (sth * sth) * np.polynomial.legendre.legval(cth, dp2)
                z0 = np.zeros(nb_k, dtype=np.float64)
                raw4 = [
                    np.stack([z0,   -w_l,  u_l,  z0  ], axis=0),  # TE1 (E ~ h_ell^(1))
                    np.stack([-u_l,  z0,   z0,  -w_l ], axis=0),  # TE2 (E ~ h_ell^(1))
                    np.stack([ w_l,  z0,   z0,   u_l ], axis=0),  # TM1 (F ~ h_ell^(1))
                    np.stack([z0,   -u_l,  w_l,  z0  ], axis=0),  # TM2 (F ~ h_ell^(1))
                ]
                for rv in raw4:
                    v = rv.copy()
                    for j in range(idx_v):
                        ip = float(np.sum(w_b * np.sum(v * BV[j], axis=0)))
                        v -= ip * BV[j]
                    nrm = np.sqrt(float(np.sum(w_b * np.sum(v * v, axis=0))))
                    BV[idx_v] = v / max(nrm, 1e-30)
                    idx_v += 1
            self.vsh_basis_q1[k_idx] = BV  # (32, 4, nb_k)

        # Channel metadata matching y-channel order in k_shell_band_pt & output slots (64 y-slots):
        # (name, species, n, mass_fpi, m_ang, phase_component)
        #   m_ang=0: P_ell (ell=0..8)   -> q=0 y-sector (pion_a2, singlet, vec_y_a2, vec_om_y)
        #   m_ang=1: P_ell^1 (ell=1..8) -> q=+-1 y-sector (pion_a0/a1, vec_y_a0/a1) & q=0 transverse vectors
        #   m_ang=2: 4-vec VSH (ell=1..8) -> q=+-1 charged transverse vectors (TE1/TE2 on E, TM1/TM2 on F)
        self.ych_meta = [
            ("pion_a0", "pion", 0, self.M_pi_fpi, 1, "E"),
            ("pion_a1", "pion", 0, self.M_pi_fpi, 1, "E"),
            ("pion_a2", "pion", 0, self.M_pi_fpi, 0, "E"),
            ("singlet", "singlet", 0, 0.0, 0, "E"),
        ]
        self.vsh_groups = []  # list of (in_slots_4, out_slots_4) for each n=0..n_vec-1
        for n_i in range(self.n_vec):
            mn = float(self.M_vec_fpi[n_i])
            base = 4 + 12 * n_i
            # y-sector triplet (base+0,1,2): a0,a1 have q=+-1 (m_ang=1); a2 has q=0 (m_ang=0)
            self.ych_meta.append((f"vec_y_a0_n{n_i+1}", "vector", n_i + 1, mn, 1, "E"))
            self.ych_meta.append((f"vec_y_a1_n{n_i+1}", "vector", n_i + 1, mn, 1, "E"))
            self.ych_meta.append((f"vec_y_a2_n{n_i+1}", "vector", n_i + 1, mn, 0, "E"))
            # Charged q=+-1 transverse slots (base+3,4,6,7) -> remapped to TE1, TE2 (E) & TM1, TM2 (F)!
            # Neutral q=0 transverse slots: base+5 (a2 th -> TM, F), base+8 (a2 ph -> TE, E)
            self.ych_meta.append((f"vec_q1_TE1_n{n_i+1}", "vector", n_i + 1, mn, 2, "E"))  # base+3
            self.ych_meta.append((f"vec_q1_TE2_n{n_i+1}", "vector", n_i + 1, mn, 2, "E"))  # base+4
            self.ych_meta.append((f"vec_th_a2_n{n_i+1}",  "vector", n_i + 1, mn, 1, "F"))  # base+5
            self.ych_meta.append((f"vec_q1_TM1_n{n_i+1}", "vector", n_i + 1, mn, 2, "F"))  # base+6
            self.ych_meta.append((f"vec_q1_TM2_n{n_i+1}", "vector", n_i + 1, mn, 2, "F"))  # base+7
            self.ych_meta.append((f"vec_ph_a2_n{n_i+1}",  "vector", n_i + 1, mn, 1, "E"))  # base+8
            # Singlet omega (q=0): base+9 (y, m=0), base+10 (th -> TM, F), base+11 (ph -> TE, E)
            self.ych_meta.append((f"vec_om_y_n{n_i+1}",   "vector", n_i + 1, mn, 0, "E"))  # base+9
            self.ych_meta.append((f"vec_om_th_n{n_i+1}",  "vector", n_i + 1, mn, 1, "F"))  # base+10
            self.ych_meta.append((f"vec_om_ph_n{n_i+1}",  "vector", n_i + 1, mn, 1, "E"))  # base+11
            # Input 4-vector order: (a0_th, a0_ph, a1_th, a1_ph) = (base+3, base+6, base+4, base+7)
            # Output 4-slot order:  (TE1,   TE2,   TM1,   TM2  ) = (base+3, base+4, base+6, base+7)
            self.vsh_groups.append(([base + 3, base + 6, base + 4, base + 7],
                                    [base + 3, base + 4, base + 6, base + 7]))
        self.n_ych = len(self.ych_meta)
        self.idx_m0 = np.array([i for i, m in enumerate(self.ych_meta) if m[4] == 0], dtype=np.int32)
        self.idx_m1 = np.array([i for i, m in enumerate(self.ych_meta) if m[4] == 1], dtype=np.int32)

        # High-k Nyquist mask (top 25%: max(|kr|/kNyq_r, |kz|/kNyq_z) >= 0.75) for rfft2(nr, nz)
        kr = np.abs(np.fft.fftfreq(nr)) * 2.0      # in [0, 1]
        kz = np.abs(np.fft.rfftfreq(nz)) * 2.0     # in [0, 1]
        self.high_k_mask_np = np.maximum(kr[:, None], kz[None, :]) >= 0.75

        # Compile GPU kernels & upload static GPU buffers
        self._init_gpu()

    def _init_gpu(self):
        self.mod = cp.RawModule(code=OBS_CUDA_SRC, options=("--std=c++14",))
        self.k_cell = self.mod.get_function("k_cell_e_S_q")
        self.k_band = self.mod.get_function("k_shell_band_pt")
        self.k_qff = self.mod.get_function("k_Q_FF_symanzik")
        self.k_wilson2d = self.mod.get_function("k_wilson_U_2d")
        self.k_var_ym = self.mod.get_function("k_var_poynting_ym")
        self.k_var_cs = self.mod.get_function("k_var_poynting_cs")
        self.tpb = 256
        self.gC2 = ((self.nr * self.nz) + self.tpb - 1) // self.tpb
        self.gN2 = ((self.nr1 * self.nz1) + self.tpb - 1) // self.tpb
        self.gN3 = ((self.nr1 * self.nz1 * self.ny1) + self.tpb - 1) // self.tpb
        self.d_qff_sum = cp.zeros(1, dtype=cp.float64)
        self.d_U2d = cp.zeros((self.nr1, self.nz1, 4), dtype=cp.float64)
        self.d_Pvar_buf = cp.zeros(self.nr1 * self.nz1 * self.ny1, dtype=cp.float64)

        self.d_a_node = cp.asarray(self.a_node, dtype=cp.float64)
        self.d_a_mid = cp.asarray(self.a_mid, dtype=cp.float64)
        self.d_Z_kk = cp.asarray(self.Z_kk, dtype=cp.float64)
        self.d_phi_kk = cp.asarray(np.ascontiguousarray(self.phi_kk), dtype=cp.float64)
        self.d_psi_m = cp.asarray(self.psi_m, dtype=cp.float64)
        self.d_area = cp.asarray(self.area_rz_c, dtype=cp.float64)
        self.d_chi1 = cp.asarray(self.chi1_c, dtype=cp.float64)
        self.d_chi2 = cp.asarray(self.chi2_c, dtype=cp.float64)
        self.d_g1r = cp.asarray(self.g1c_r, dtype=cp.float64)
        self.d_g1z = cp.asarray(self.g1c_z, dtype=cp.float64)
        self.d_g2r = cp.asarray(self.g2c_r, dtype=cp.float64)
        self.d_g2z = cp.asarray(self.g2c_z, dtype=cp.float64)
        self.d_Rm = cp.asarray(self.Rm, dtype=cp.float64)
        self.d_Zm = cp.asarray(self.Zm, dtype=cp.float64)
        self.d_hk_mask = cp.asarray(self.high_k_mask_np)
        self.d_chi1_pos = self.d_chi1 > 0.0

        # Output buffers on GPU (tiny 2D arrays!)
        self.d_e2d = cp.zeros((self.nr, self.nz), dtype=cp.float64)
        self.d_Sr = cp.zeros((self.nr, self.nz), dtype=cp.float64)
        self.d_Sz = cp.zeros((self.nr, self.nz), dtype=cp.float64)
        self.d_q2d = cp.zeros((self.nr, self.nz), dtype=cp.float64)
        self.d_Uw = cp.zeros((self.nr, self.nz), dtype=cp.float64)
        self.d_spec = cp.zeros((self.nr, self.nz, 12), dtype=cp.float64)

        # Band buffers for GPU KK extractor (m=0 P_ell, m=1 P_ell^1, 4-vec VSH BV + direct orthogonal complement!)
        self.d_bands = {}
        self.d_idx_m0 = cp.asarray(self.idx_m0)
        self.d_idx_m1 = cp.asarray(self.idx_m1)
        self.d_vsh_in = [cp.asarray(np.array(g[0], dtype=np.int32)) for g in self.vsh_groups]
        for k_idx in (1, 2):
            band, w_b, B0 = self.leg_basis[k_idx]
            _, _, B1 = self.leg_basis_m1[k_idx]
            BV = self.vsh_basis_q1[k_idx]  # (32, 4, nb)
            idx_r, idx_z = np.where(band)
            nb = len(idx_r)
            BV_flat = BV.reshape(4 * self.L_max, 4 * nb)
            BVw_flat = (BV * w_b[None, None, :]).reshape(4 * self.L_max, 4 * nb)
            self.d_bands[k_idx] = dict(
                nb=nb,
                grid=(nb + self.tpb - 1) // self.tpb,
                ir=cp.asarray(idx_r.astype(np.int32)),
                iz=cp.asarray(idx_z.astype(np.int32)),
                sth=cp.asarray(self.sin_th_m[idx_r, idx_z], dtype=cp.float64),
                cth=cp.asarray(self.cos_th_m[idx_r, idx_z], dtype=cp.float64),
                w_b=cp.asarray(w_b, dtype=cp.float64),
                w_b4=cp.asarray(np.tile(w_b, 4), dtype=cp.float64),
                B0=cp.asarray(B0, dtype=cp.float64),
                B1=cp.asarray(B1, dtype=cp.float64),
                Bw0=cp.asarray(B0 * w_b[None, :], dtype=cp.float64),
                Bw1=cp.asarray(B1 * w_b[None, :], dtype=cp.float64),
                BV_flat=cp.asarray(BV_flat, dtype=cp.float64),
                BVw_flat=cp.asarray(BVw_flat, dtype=cp.float64),
                E_tmp=cp.zeros((self.n_ych, nb), dtype=cp.float64),
                F_tmp=cp.zeros((self.n_ych, nb), dtype=cp.float64),
                P_yperp=cp.zeros(nb, dtype=cp.float64),
            )

    def _run_cell_kernel_gpu(self, eng):
        st = eng.base
        self.k_cell((self.gC2,), (self.tpb,), (
            self.nr, self.nz, self.ny, self.h, self.dy, KAPPA, F_CIGAR**2 * M_CIGAR**2,
            self.d_a_node, self.d_a_mid, self.d_Z_kk,
            st["u"][0], st["u"][1], st["u"][2],
            st["b"][0], st["b"][1], st["b"][2],
            st["X"], st["chi"],
            st["vu"][0], st["vu"][1], st["vu"][2],
            st["bt"][0], st["bt"][1], st["bt"][2],
            st["xv"], st["hv"],
            st["a3_z"], st["a3_y"],
            self.d_e2d, self.d_Sr, self.d_Sz, self.d_q2d, self.d_Uw, self.d_spec,
        ))

    def eval_var_poynting_gpu(self, eng, d_chi_c, cs_ready: bool = False):
        """Exact full-action discrete variational Noether Poynting flux P_chi = P_chi^YM + P_chi^CS."""
        st = eng.base
        if not cs_ready:
            eng.compute_cs_forces_only(st)
        self.k_var_ym((self.gN3,), (self.tpb,), (
            self.nr, self.nz, self.ny, self.h, self.dy, KAPPA,
            self.d_a_node, self.d_a_mid, d_chi_c,
            st["u"][0], st["u"][1], st["u"][2],
            st["b"][0], st["b"][1], st["b"][2],
            st["X"], st["chi"],
            st["vu"][0], st["vu"][1], st["vu"][2],
            st["bt"][0], st["bt"][1], st["bt"][2],
            st["xv"], st["hv"],
            self.d_Pvar_buf,
        ))
        p_ym = float(cp.sum(self.d_Pvar_buf))
        self.k_var_cs((self.gN3,), (self.tpb,), (
            self.nr, self.nz, self.ny, d_chi_c,
            st["vu"][0], st["vu"][1], st["vu"][2],
            st["bt"][0], st["bt"][1], st["bt"][2],
            st["xv"], st["hv"],
            eng.Fu[0], eng.Fu[1], eng.Fu[2],
            eng.Fb[0], eng.Fb[1], eng.Fb[2],
            eng.FX, eng.Fchi,
            self.d_Pvar_buf,
        ))
        p_cs = float(cp.sum(self.d_Pvar_buf))
        return p_ym + p_cs

    def step_observables_gpu(self, eng, arm, t_fpi, H0):
        """Ultra-fast (< 0.8 ms) GPU per-step observables for exact per-step extrema and
        cumulative integrals (H_chi, P_chi_var, P_chi_band, H_com, P_com, high_k_frac, core_rms_width_cigar)."""
        self._run_cell_kernel_gpu(eng)
        wA = self.d_area
        e2 = self.d_e2d
        Sr, Sz = self.d_Sr, self.d_Sz
        q2 = self.d_q2d

        out = {}
        if arm == "S_single":
            v0 = 0.25
            zc_cig = v0 * (t_fpi / F_CIGAR)
            dZ = self.d_Zm - zc_cig
            rad = cp.sqrt(self.d_Rm * self.d_Rm + dZ * dZ)
            inv_r = cp.where(rad > 1e-12, 1.0 / cp.where(rad > 1e-12, rad, 1.0), 0.0)
            u = (rad - (self.r_com_cig - self.delta_cig)) / (2.0 * self.delta_cig)
            uc = cp.clip(u, 0.0, 1.0)
            chi_c = 1.0 - uc**3 * (10.0 - 15.0 * uc + 6.0 * uc**2)
            du = cp.where((u > 0.0) & (u < 1.0), 1.0 / (2.0 * self.delta_cig), 0.0)
            dchi = -(30.0 * uc**2 * (1.0 - uc)**2) * du
            gr = dchi * self.d_Rm * inv_r
            gz = dchi * dZ * inv_r
            H_com = float(cp.sum(wA * chi_c * e2))
            P_com = float(cp.sum(wA * (-(gr * Sr + gz * (Sz - v0 * e2)))))
            out.update(H_com=H_com, P_com=P_com)
        else:
            H1 = float(cp.sum(wA * self.d_chi1 * e2))
            H2 = float(cp.sum(wA * self.d_chi2 * e2))
            p1_loc = -(self.d_g1r * Sr + self.d_g1z * Sz)
            p2_loc = -(self.d_g2r * Sr + self.d_g2z * Sz)
            P1_band = float(cp.sum(wA * p1_loc))
            P2_band = float(cp.sum(wA * p2_loc))
            eng.compute_cs_forces_only(eng.base)
            P1_var = self.eval_var_poynting_gpu(eng, self.d_chi1, cs_ready=True)
            P2_var = self.eval_var_poynting_gpu(eng, self.d_chi2, cs_ready=True)
            P2_out = float(cp.sum(wA * cp.maximum(0.0, p2_loc)))
            P2_in = float(cp.sum(wA * cp.maximum(0.0, -p2_loc)))
            max_e1 = float(cp.max(cp.where(self.d_chi1_pos, e2, 0.0)))
            out.update(
                H_chi1=H1, H_chi2=H2,
                P1=P1_var, P2=P2_var,
                P1_var=P1_var, P2_var=P2_var,
                P1_band=P1_band, P2_band=P2_band,
                P2_out=P2_out, P2_in=P2_in, max_e_chi1=max_e1,
            )

        # High-k top-25% Nyquist energy tail via exact 2D Parseval rfft2 on smooth GPU fields
        # Normalize rfft2 properly: |F|^2 with rfft2 weights (1 at kz=0 and kz=nyq, 2 inside) / (nr*nz)
        F_spec = cp.fft.rfft2(self.d_spec, axes=(0, 1))
        P_spec = cp.sum(F_spec.real * F_spec.real + F_spec.imag * F_spec.imag, axis=2) / (self.nr * self.nz)
        # Weight interior kz bins by 2 for one-sided Parseval
        P_spec[:, 1:-1] *= 2.0
        hk_E = float(cp.sum(P_spec[self.d_hk_mask]))
        out["high_k_frac"] = hk_E / max(H0, 1e-30)

        # Core centroids and minimum active core RMS width (cigar units) directly from q_dP_2d
        zmid = self.zmid
        if arm == "S_single":
            wpos = cp.maximum(q2, 0.0)
            qs = float(cp.sum(wpos))
            if qs > 0.15:
                zc = float(cp.sum(wpos * self.d_Zm)) / qs
                mask = (self.d_Rm**2 + (self.d_Zm - zc)**2) <= (self.r_ball_cig**2)
                wm = wpos * mask
                qm = float(cp.sum(wm))
                w_rms = float(cp.sqrt(cp.sum(wm * (self.d_Rm**2 + (self.d_Zm - zc)**2)) / max(qm, 1e-30))) if qm > 0.05 else None
                out["z_core_1"] = zc * F_CIGAR
                out["z_core_2"] = None
                out["core_rms_width_cigar"] = w_rms
            else:
                out["z_core_1"] = None; out["z_core_2"] = None; out["core_rms_width_cigar"] = None
        else:
            qL_net = float(cp.sum(q2[:, :zmid]))
            qR_net = float(cp.sum(q2[:, zmid:]))
            sgnR = -1.0 if arm in ("A_close", "A_far") else +1.0
            widths = []
            zc1 = None; zc2 = None
            if abs(qL_net) > 0.15:
                wL = cp.maximum(q2[:, :zmid], 0.0)
                sL = float(cp.sum(wL))
                if sL <= 0.05:
                    wL = cp.abs(q2[:, :zmid])
                    sL = float(cp.sum(wL))
                if sL > 1e-12:
                    zc1_c = float(cp.sum(wL * self.d_Zm[:, :zmid])) / sL
                    zc1 = zc1_c * F_CIGAR
                    mL = (self.d_Rm[:, :zmid]**2 + (self.d_Zm[:, :zmid] - zc1_c)**2) <= (self.r_ball_cig**2)
                    wm = wL * mL
                    qm = float(cp.sum(wm))
                    if qm > 0.05:
                        widths.append(float(cp.sqrt(cp.sum(wm * (self.d_Rm[:, :zmid]**2 + (self.d_Zm[:, :zmid] - zc1_c)**2)) / qm)))
            if abs(qR_net) > 0.15:
                wR = cp.maximum(sgnR * q2[:, zmid:], 0.0)
                sR = float(cp.sum(wR))
                if sR <= 0.05:
                    wR = cp.abs(q2[:, zmid:])
                    sR = float(cp.sum(wR))
                if sR > 1e-12:
                    zc2_c = float(cp.sum(wR * self.d_Zm[:, zmid:])) / sR
                    zc2 = zc2_c * F_CIGAR
                    mR = (self.d_Rm[:, zmid:]**2 + (self.d_Zm[:, zmid:] - zc2_c)**2) <= (self.r_ball_cig**2)
                    wm = wR * mR
                    qm = float(cp.sum(wm))
                    if qm > 0.05:
                        widths.append(float(cp.sqrt(cp.sum(wm * (self.d_Rm[:, zmid:]**2 + (self.d_Zm[:, zmid:] - zc2_c)**2)) / qm)))
            out["z_core_1"] = zc1
            out["z_core_2"] = zc2
            out["core_rms_width_cigar"] = min(widths) if widths else None

            if arm == "C_rebound":
                if zc1 is not None and zc2 is not None:
                    z1c = zc1 / F_CIGAR; z2c = zc2 / F_CIGAR
                    r2_1 = self.d_Rm**2 + (self.d_Zm - z1c)**2
                    r2_2 = self.d_Rm**2 + (self.d_Zm - z2c)**2
                    union = (r2_1 <= self.r_ball_cig**2) | (r2_2 <= self.r_ball_cig**2)
                    out["H_U_cores"] = float(cp.sum(wA * e2 * union))
                else:
                    out["H_U_cores"] = None

        return out

    def extract_kk_shell_gpu(self, eng, P2_exact=None):
        """Ultra-fast (< 0.4 ms) GPU parallel-transported KK shell modal amplitudes on r1 and r2
        using P_ell (m=0) for pion/singlet/vec_y and P_ell^1 (m=1) for vec_th/vec_ph, PLUS
        DIRECT non-tautological orthogonal-complement P2_rem (never subtracted from P2_exact!)."""
        st = eng.base
        sk = np.sqrt(KAPPA)
        res = {}
        P2_rem_direct = 0.0
        for k_idx in (1, 2):
            bd = self.d_bands[k_idx]
            self.k_band((bd["grid"],), (self.tpb,), (
                bd["nb"], self.nr, self.nz, self.ny, self.n_vec, self.h, self.dy,
                bd["ir"], bd["iz"], bd["sth"], bd["cth"],
                self.d_a_mid, self.d_Z_kk, self.d_phi_kk, self.d_psi_m,
                st["u"][0], st["u"][1], st["u"][2],
                st["b"][0], st["b"][1], st["b"][2],
                st["X"], st["chi"],
                st["vu"][0], st["vu"][1], st["vu"][2],
                st["bt"][0], st["bt"][1], st["bt"][2],
                st["xv"], st["hv"],
                bd["E_tmp"], bd["F_tmp"], bd["P_yperp"],
            ))
            # Project m=0 onto P_ell, m=1 onto P_ell^1, and q=+-1 transverse 4-vectors onto orthonormal VSH BV!
            Em0 = bd["E_tmp"][self.d_idx_m0] @ bd["Bw0"].T
            Fm0 = bd["F_tmp"][self.d_idx_m0] @ bd["Bw0"].T
            Em1 = bd["E_tmp"][self.d_idx_m1] @ bd["Bw1"].T
            Fm1 = bd["F_tmp"][self.d_idx_m1] @ bd["Bw1"].T

            E_mat = np.zeros((self.n_ych, self.L_max + 1), dtype=np.float64)
            F_mat = np.zeros((self.n_ych, self.L_max + 1), dtype=np.float64)
            E_mat[self.idx_m0] = cp.asnumpy(Em0) * sk
            F_mat[self.idx_m0] = cp.asnumpy(Fm0) * (-sk)
            E_mat[self.idx_m1] = cp.asnumpy(Em1) * sk
            F_mat[self.idx_m1] = cp.asnumpy(Fm1) * (-sk)

            P_vsh_perp = 0.0
            for gi, (_, out_slots) in enumerate(self.vsh_groups):
                d_in = self.d_vsh_in[gi]
                E4_f = bd["E_tmp"][d_in].reshape(4 * bd["nb"])
                F4_f = bd["F_tmp"][d_in].reshape(4 * bd["nb"])
                Em_v = bd["BVw_flat"] @ E4_f  # (4*L_max,) ordered ell=1..8 x (TE1,TE2,TM1,TM2)
                Fm_v = bd["BVw_flat"] @ F4_f
                Em_np = cp.asnumpy(Em_v).reshape(self.L_max, 4) * sk
                Fm_np = cp.asnumpy(Fm_v).reshape(self.L_max, 4) * (-sk)
                for p_i, oslot in enumerate(out_slots):
                    E_mat[oslot, 1:] = Em_np[:, p_i]
                    F_mat[oslot, 1:] = Fm_np[:, p_i]
                if k_idx == 2:
                    Ep4 = E4_f - Em_v @ bd["BV_flat"]
                    Fp4 = F4_f - Fm_v @ bd["BV_flat"]
                    P_vsh_perp += float(cp.sum((Ep4 * Fp4) * bd["w_b4"]))

            res[k_idx] = (E_mat, F_mat)

            if k_idx == 2:
                # Direct orthogonal-complement power: P_y_perp + P_subcell_perp + P_ang_perp (ZERO subtraction from P2_exact!)
                P_y_perp = float(-KAPPA * cp.sum(bd["w_b"] * bd["P_yperp"]))
                E_p0 = bd["E_tmp"][self.d_idx_m0] - Em0 @ bd["B0"]
                F_p0 = bd["F_tmp"][self.d_idx_m0] - Fm0 @ bd["B0"]
                E_p1 = bd["E_tmp"][self.d_idx_m1] - Em1 @ bd["B1"]
                F_p1 = bd["F_tmp"][self.d_idx_m1] - Fm1 @ bd["B1"]
                P_ang_perp = float(-KAPPA * (cp.sum((E_p0 * F_p0) * bd["w_b"][None, :])
                                             + cp.sum((E_p1 * F_p1) * bd["w_b"][None, :])
                                             + P_vsh_perp))
                P2_rem_direct = P_y_perp + P_ang_perp

        E1, F1 = res[1]
        E2, F2 = res[2]
        return E1, F1, E2, F2, P2_rem_direct

    def compute_qff_gpu(self, eng):
        """Ultra-fast (< 0.5 ms) GPU Symanzik O(a^4) clover tr(F^F)/(8 pi^2)."""
        st = eng.base
        self.d_qff_sum.fill(0.0)
        self.k_qff((self.gN3,), (self.tpb,), (
            self.nr, self.nz, self.ny,
            st["u"][0], st["u"][1], st["u"][2], st["X"],
            self.d_qff_sum,
        ))
        return float(self.d_qff_sum[0])

    def compute_stokes_fluxes_gpu(self, eng):
        """Lightweight (< 0.5 ms) exact discrete Stokes midplane + outer-hemisphere charge fluxes
        (F_mid, F_outer) for solver-cadence trapezoidal integration."""
        nr, nz, ny, zmid = self.nr, self.nz, self.ny, self.zmid
        nr1, nz1, ny1 = self.nr1, self.nz1, self.ny1
        st = eng.base
        u0_g = st["u"][0].reshape(nr1, nz1, ny1, 4)
        u1_g = st["u"][1].reshape(nr1, nz1, ny1, 4)
        u2_g = st["u"][2].reshape(nr1, nz1, ny1, 4)
        X_g = st["X"].reshape(nr1, nz1, ny1, 3)
        vu0_g = st["vu"][0].reshape(nr1, nz1, ny1, 3)
        vu1_g = st["vu"][1].reshape(nr1, nz1, ny1, 3)
        vu2_g = st["vu"][2].reshape(nr1, nz1, ny1, 3)
        xv_g = st["xv"].reshape(nr1, nz1, ny1, 3)

        om = self.omega_L
        r_mid = np.where(om[:, zmid - 1])[0]
        if len(r_mid) > 0:
            rm_g = cp.asarray(r_mid)
            u2_0 = cp.asnumpy(u2_g[rm_g, zmid, :ny]); u2_1 = cp.asnumpy(u2_g[rm_g + 1, zmid, :ny])
            u0_0 = cp.asnumpy(u0_g[rm_g, zmid, :ny]); u0_1 = cp.asnumpy(u0_g[rm_g, zmid, 1:])
            vu2_0 = cp.asnumpy(vu2_g[rm_g, zmid, :ny]); vu2_1 = cp.asnumpy(vu2_g[rm_g + 1, zmid, :ny])
            vu0_0 = cp.asnumpy(vu0_g[rm_g, zmid, :ny]); vu0_1 = cp.asnumpy(vu0_g[rm_g, zmid, 1:])
            dPyr_mid = _face_dP_dt(
                u2_0, _dq_dt(u2_0, vu2_0), u2_1, _dq_dt(u2_1, vu2_1),
                u0_0, _dq_dt(u0_0, vu0_0), u0_1, _dq_dt(u0_1, vu0_1),
                cp.asnumpy(X_g[rm_g, zmid, :ny]), cp.asnumpy(xv_g[rm_g, zmid, :ny]),
                cp.asnumpy(X_g[rm_g, zmid, 1:]), cp.asnumpy(xv_g[rm_g, zmid, 1:]),
                cp.asnumpy(X_g[rm_g + 1, zmid, 1:]), cp.asnumpy(xv_g[rm_g + 1, zmid, 1:]),
                cp.asnumpy(X_g[rm_g + 1, zmid, :ny]), cp.asnumpy(xv_g[rm_g + 1, zmid, :ny]),
            )
            ax_mid = -0.5 * float(cp.sum(vu2_g[0, zmid, :ny, 2])) if om[0, zmid - 1] else 0.0
            F_mid = (float(np.sum(dPyr_mid)) + ax_mid) / (2.0 * np.pi)
        else:
            F_mid = 0.0

        om_pad_r = np.zeros((nr + 2, nz), dtype=bool); om_pad_r[1:-1, :] = om
        sr_face = om_pad_r[:-1, :].astype(np.int8) - om_pad_r[1:, :].astype(np.int8)
        sr_face[0, :] = 0
        ir_f, iz_f = np.where(sr_face != 0)
        dP_outer_sum = 0.0
        if len(ir_f) > 0:
            ir_g = cp.asarray(ir_f); iz_g = cp.asarray(iz_f)
            s_vec = sr_face[ir_f, iz_f][:, None]
            u1_0 = cp.asnumpy(u1_g[ir_g, iz_g, :ny]); u1_1 = cp.asnumpy(u1_g[ir_g, iz_g, 1:])
            u2_0 = cp.asnumpy(u2_g[ir_g, iz_g, :ny]); u2_1 = cp.asnumpy(u2_g[ir_g, iz_g + 1, :ny])
            dPzy_o = _face_dP_dt(
                u1_0, _dq_dt(u1_0, cp.asnumpy(vu1_g[ir_g, iz_g, :ny])),
                u1_1, _dq_dt(u1_1, cp.asnumpy(vu1_g[ir_g, iz_g, 1:])),
                u2_0, _dq_dt(u2_0, cp.asnumpy(vu2_g[ir_g, iz_g, :ny])),
                u2_1, _dq_dt(u2_1, cp.asnumpy(vu2_g[ir_g, iz_g + 1, :ny])),
                cp.asnumpy(X_g[ir_g, iz_g, :ny]), cp.asnumpy(xv_g[ir_g, iz_g, :ny]),
                cp.asnumpy(X_g[ir_g, iz_g + 1, :ny]), cp.asnumpy(xv_g[ir_g, iz_g + 1, :ny]),
                cp.asnumpy(X_g[ir_g, iz_g + 1, 1:]), cp.asnumpy(xv_g[ir_g, iz_g + 1, 1:]),
                cp.asnumpy(X_g[ir_g, iz_g, 1:]), cp.asnumpy(xv_g[ir_g, iz_g, 1:]),
            )
            dP_outer_sum += float(np.sum(s_vec * dPzy_o))

        om_pad_z = np.zeros((nr, nz + 2), dtype=bool); om_pad_z[:, 1:-1] = om
        sz_face = om_pad_z[:, :-1].astype(np.int8) - om_pad_z[:, 1:].astype(np.int8)
        sz_face[:, zmid] = 0
        ir_z, iz_z = np.where(sz_face != 0)
        if len(ir_z) > 0:
            ir_g = cp.asarray(ir_z); iz_g = cp.asarray(iz_z)
            s_vec = sz_face[ir_z, iz_z][:, None]
            u2_0 = cp.asnumpy(u2_g[ir_g, iz_g, :ny]); u2_1 = cp.asnumpy(u2_g[ir_g + 1, iz_g, :ny])
            u0_0 = cp.asnumpy(u0_g[ir_g, iz_g, :ny]); u0_1 = cp.asnumpy(u0_g[ir_g, iz_g, 1:])
            dPyr_o = _face_dP_dt(
                u2_0, _dq_dt(u2_0, cp.asnumpy(vu2_g[ir_g, iz_g, :ny])),
                u2_1, _dq_dt(u2_1, cp.asnumpy(vu2_g[ir_g + 1, iz_g, :ny])),
                u0_0, _dq_dt(u0_0, cp.asnumpy(vu0_g[ir_g, iz_g, :ny])),
                u0_1, _dq_dt(u0_1, cp.asnumpy(vu0_g[ir_g, iz_g, 1:])),
                cp.asnumpy(X_g[ir_g, iz_g, :ny]), cp.asnumpy(xv_g[ir_g, iz_g, :ny]),
                cp.asnumpy(X_g[ir_g, iz_g, 1:]), cp.asnumpy(xv_g[ir_g, iz_g, 1:]),
                cp.asnumpy(X_g[ir_g + 1, iz_g, 1:]), cp.asnumpy(xv_g[ir_g + 1, iz_g, 1:]),
                cp.asnumpy(X_g[ir_g + 1, iz_g, :ny]), cp.asnumpy(xv_g[ir_g + 1, iz_g, :ny]),
            )
            dP_outer_sum += float(np.sum(s_vec * dPyr_o))

        ax_z = np.where(om[0, :])[0]
        if len(ax_z) > 0:
            z_min_ax = int(ax_z[0])
            dP_outer_sum += 0.5 * float(cp.sum(vu2_g[0, z_min_ax, :ny, 2]))
        F_outer = dP_outer_sum / (2.0 * np.pi)
        return F_mid, F_outer

    def compute_snapshot_charges_and_fluxes_gpu(self, eng, fluxes=None):
        """Ultra-fast (< 5 ms on R2!) exact snapshot triple charges + Stokes fluxes."""
        nr, nz, ny, zmid = self.nr, self.nz, self.ny, self.zmid
        st = eng.base
        q2_np = cp.asnumpy(self.d_q2d)
        Q_dP = float(np.sum(q2_np))
        Q_dP_left = float(np.sum(q2_np[:, :zmid]))
        Q_dP_right = float(np.sum(q2_np[:, zmid:]))
        Q_dP_omega_L = float(np.sum(q2_np[self.omega_L]))
        Q_FF = self.compute_qff_gpu(eng)

        self.k_wilson2d((self.gN2,), (self.tpb,), (nr, nz, ny, st["u"][2], self.d_U2d))
        U = cp.asnumpy(self.d_U2d)
        B_U_cell = -_s3_cell_vol(U[:-1, :-1], U[1:, :-1], U[1:, 1:], U[:-1, 1:])
        B_U_float = float(np.sum(B_U_cell))
        B_U = int(round(B_U_float))

        min_z0_antipode = float(np.min(np.abs(1.0 + U[:, zmid, 3])))
        half_deg_L = None; half_deg_R = None
        if min_z0_antipode >= 0.15:
            Um = U[:, zmid, :]
            theta = np.arccos(np.clip(Um[:, 3], -1.0, 1.0))
            vn = np.linalg.norm(Um[:, :3], axis=-1, keepdims=True)
            nhat = np.where(vn > 1e-12, Um[:, :3] / np.where(vn > 1e-12, vn, 1.0), 0.0)
            n_cap = 4
            U_cap = np.zeros((nr + 1, n_cap + 1, 4))
            for ic in range(n_cap + 1):
                frac = 1.0 - ic / n_cap
                ang = frac * theta
                U_cap[:, ic, :3] = np.sin(ang)[:, None] * nhat
                U_cap[:, ic, 3] = np.cos(ang)
            cap_vol = float(np.sum(-_s3_cell_vol(U_cap[:-1, :-1], U_cap[1:, :-1], U_cap[1:, 1:], U_cap[:-1, 1:])))
            half_deg_L = int(round(float(np.sum(B_U_cell[:, :zmid])) + cap_vol))
            half_deg_R = int(round(float(np.sum(B_U_cell[:, zmid:])) - cap_vol))

        if fluxes is None:
            F_mid, F_outer = self.compute_stokes_fluxes_gpu(eng)
        else:
            F_mid, F_outer = fluxes

        return dict(
            Q_dP=Q_dP, Q_dP_left=Q_dP_left, Q_dP_right=Q_dP_right,
            Q_FF=Q_FF, B_U=B_U, B_U_float=B_U_float,
            min_z0_antipode=min_z0_antipode,
            half_deg_L=half_deg_L, half_deg_R=half_deg_R,
            F_mid=F_mid, F_outer=F_outer,
            Q_dP_omega_L=Q_dP_omega_L,
        )

    def pull_state_cpu(self, eng):
        """Pull compact base state arrays to CPU with exact edge shapes for snapshots."""
        nr, nz, ny = self.nr, self.nz, self.ny
        nr1, nz1, ny1 = self.nr1, self.nz1, self.ny1
        st = eng.base
        u_raw = [cp.asnumpy(st["u"][l]).reshape(nr1, nz1, ny1, 4) for l in range(3)]
        b_raw = [cp.asnumpy(st["b"][l]).reshape(nr1, nz1, ny1) for l in range(3)]
        vu_raw = [cp.asnumpy(st["vu"][l]).reshape(nr1, nz1, ny1, 3) for l in range(3)]
        bt_raw = [cp.asnumpy(st["bt"][l]).reshape(nr1, nz1, ny1) for l in range(3)]
        u = [u_raw[0][:nr, :, :, :], u_raw[1][:, :nz, :, :], u_raw[2][:, :, :ny, :]]
        b = [b_raw[0][:nr, :, :], b_raw[1][:, :nz, :], b_raw[2][:, :, :ny]]
        vu = [vu_raw[0][:nr, :, :, :], vu_raw[1][:, :nz, :, :], vu_raw[2][:, :, :ny, :]]
        bt = [bt_raw[0][:nr, :, :], bt_raw[1][:, :nz, :], bt_raw[2][:, :, :ny]]
        X = cp.asnumpy(st["X"]).reshape(nr1, nz1, ny1, 3)
        chi = cp.asnumpy(st["chi"]).reshape(nr1, nz1, ny1)
        xv = cp.asnumpy(st["xv"]).reshape(nr1, nz1, ny1, 3)
        hv = cp.asnumpy(st["hv"]).reshape(nr1, nz1, ny1)
        a3_z = cp.asnumpy(st["a3_z"])
        a3_y = cp.asnumpy(st["a3_y"])
        return dict(u=u, b=b, X=X, chi=chi, vu=vu, bt=bt, xv=xv, hv=hv, a3_z=a3_z, a3_y=a3_y)

    def compute_snapshot_charges_and_fluxes_cpu(self, s):
        """Exact triple charges (Q_dP, Q_FF, B_U), half-space Q_dP_left/right,
        min_z0_antipode, admissible half_deg_L/R, and exact Stokes midplane + outer
        charge fluxes F_mid, F_outer satisfying d(Q_{dP, Omega_L})/dt = -F_mid - F_outer to 1e-16!"""
        nr, nz, ny = self.nr, self.nz, self.ny
        zmid = self.zmid
        u, X, a3_z, a3_y = s["u"], s["X"], s["a3_z"], s["a3_y"]
        vu, xv = s["vu"], s["xv"]

        # 1. Exact closed cochain P_h on all 3 face types (incl. unwrapped axis!)
        def face_P(j, k):
            ej = u[j]; ek = u[k]
            sk0 = [slice(None)] * 3; sk0[k] = slice(None, -1)
            sk1 = [slice(None)] * 3; sk1[k] = slice(1, None)
            sj0 = [slice(None)] * 3; sj0[j] = slice(None, -1)
            sj1 = [slice(None)] * 3; sj1[j] = slice(1, None)
            uj0, uj1, uk0, uk1 = ej[tuple(sk0)], ej[tuple(sk1)], ek[tuple(sj0)], ek[tuple(sj1)]
            W0 = _qmul(_qmul(uj0, uk1), _qinv(_qmul(uk0, uj1)))
            G0 = 2.0 * W0[..., :3]
            G1 = _qrot(_qinv(uj0), G0)
            G3 = _qrot(_qinv(uk0), G0)
            G2 = _qrot(_qinv(uk1), G1)
            def fn(dj, dk):
                sl = [slice(None)] * 3
                sl[j] = slice(1, None) if dj else slice(None, -1)
                sl[k] = slice(1, None) if dk else slice(None, -1)
                return X[tuple(sl)]
            return 0.125 * (
                np.sum(fn(0, 0) * G0, axis=-1) + np.sum(fn(1, 0) * G1, axis=-1)
                + np.sum(fn(1, 1) * G2, axis=-1) + np.sum(fn(0, 1) * G3, axis=-1)
            )

        P_zy = face_P(1, 2)
        P_zy[0] = 0.5 * (a3_z[:, :-1] + a3_y[1:, :] - a3_z[:, 1:] - a3_y[:-1, :])
        P_yr = face_P(2, 0)
        P_rz = face_P(0, 1)
        dP = (P_zy[1:, :, :] - P_zy[:-1, :, :]) + (P_yr[:, 1:, :] - P_yr[:, :-1, :]) + (P_rz[:, :, 1:] - P_rz[:, :, :-1])
        Q_dP_cell = -dP / (2.0 * np.pi)
        Q_dP = float(np.sum(Q_dP_cell))
        Q_dP_left = float(np.sum(Q_dP_cell[:, :zmid, :]))
        Q_dP_right = float(np.sum(Q_dP_cell[:, zmid:, :]))

        # 2. Exact analytical Stokes fluxes F_mid & F_outer for left half-ball Omega_L = {rad < r2, z < 0}!
        #    By exact discrete Stokes theorem on Omega_L:
        #      Q_{dP, Omega_L} = -(1/2pi) * sum_{cells in Omega_L} [ (P_zy(r+1)-P_zy(r)) + (P_yr(z+1)-P_yr(z)) ]
        #      (Note: P_rz(ny)-P_rz(0) = 0 identically on fixed faces!)
        #    Every interior face cancels! Remaining faces partition uniquely into:
        #      (a) midplane disk: z = zmid with (r, zmid-1) in Omega_L -> positive outward (+z) face P_yr(r, zmid, y)
        #          plus axis contribution at z = zmid: -0.5 * a3_y(zmid, y)
        #      (b) outer curved hemisphere dOmega_L \ midplane:
        #          - r-faces where (ir, iz) in Omega_L XOR (ir-1, iz) in Omega_L
        #          - z-faces (iz != zmid) where (ir, iz) in Omega_L XOR (ir, iz-1) in Omega_L
        #          - axis segment at z = z_min_omega: +0.5 * a3_y(z_min_omega, y)
        #    Wait: sign check! Q_{dP, Omega_L} = -(1/2pi) * [ sum_{outward faces} sgn * P_face ]
        #    So -d(Q_{dP, Omega_L})/dt = +(1/2pi) * [ sum_{outward faces} sgn * dP_face/dt ] = F_mid + F_outer!
        om = self.omega_L  # (nr, nz) bool

        # Midplane disk indices: r such that om[r, zmid-1] is True
        r_mid = np.where(om[:, zmid - 1])[0]
        if len(r_mid) > 0:
            # P_yr(r, zmid, y) has j=2 (u2), k=0 (u0)
            u2_0 = u[2][r_mid, zmid, :ny]; u2_1 = u[2][r_mid + 1, zmid, :ny]
            u0_0 = u[0][r_mid, zmid, :ny]; u0_1 = u[0][r_mid, zmid, 1:]
            du2_0 = _dq_dt(u2_0, vu[2][r_mid, zmid, :ny])
            du2_1 = _dq_dt(u2_1, vu[2][r_mid + 1, zmid, :ny])
            du0_0 = _dq_dt(u0_0, vu[0][r_mid, zmid, :ny])
            du0_1 = _dq_dt(u0_1, vu[0][r_mid, zmid, 1:])
            dPyr_mid = _face_dP_dt(
                u2_0, du2_0, u2_1, du2_1, u0_0, du0_0, u0_1, du0_1,
                X[r_mid, zmid, :ny], xv[r_mid, zmid, :ny],
                X[r_mid, zmid, 1:], xv[r_mid, zmid, 1:],
                X[r_mid + 1, zmid, 1:], xv[r_mid + 1, zmid, 1:],
                X[r_mid + 1, zmid, :ny], xv[r_mid + 1, zmid, :ny],
            )
            # Axis endpoint at z = zmid (contributes -0.5 * da3_y/dt if (0, zmid-1) in Omega_L)
            ax_mid = -0.5 * float(np.sum(vu[2][0, zmid, :ny, 2])) if om[0, zmid - 1] else 0.0
            F_mid = (float(np.sum(dPyr_mid)) + ax_mid) / (2.0 * np.pi)
        else:
            F_mid = 0.0

        # Outer hemisphere of Omega_L (all boundary faces EXCEPT z = zmid and r = 0 interior axis):
        # 1. r-faces (r = 1..nr): sign = +1 if om[r-1, z] and not om[r, z], -1 if not om[r-1, z] and om[r, z]
        om_pad_r = np.zeros((nr + 2, nz), dtype=bool); om_pad_r[1:-1, :] = om
        sr_face = om_pad_r[:-1, :].astype(np.int8) - om_pad_r[1:, :].astype(np.int8)  # shape (nr+1, nz)
        sr_face[0, :] = 0  # r = 0 axis handled analytically via a3_y endpoints!
        ir_f, iz_f = np.where(sr_face != 0)
        dP_outer_sum = 0.0
        if len(ir_f) > 0:
            s_vec = sr_face[ir_f, iz_f][:, None]
            # P_zy(ir_f, iz_f, y) has j=1 (u1), k=2 (u2)
            u1_0 = u[1][ir_f, iz_f, :ny]; u1_1 = u[1][ir_f, iz_f, 1:]
            u2_0 = u[2][ir_f, iz_f, :ny]; u2_1 = u[2][ir_f, iz_f + 1, :ny]
            dPzy_o = _face_dP_dt(
                u1_0, _dq_dt(u1_0, vu[1][ir_f, iz_f, :ny]),
                u1_1, _dq_dt(u1_1, vu[1][ir_f, iz_f, 1:]),
                u2_0, _dq_dt(u2_0, vu[2][ir_f, iz_f, :ny]),
                u2_1, _dq_dt(u2_1, vu[2][ir_f, iz_f + 1, :ny]),
                X[ir_f, iz_f, :ny], xv[ir_f, iz_f, :ny],
                X[ir_f, iz_f + 1, :ny], xv[ir_f, iz_f + 1, :ny],
                X[ir_f, iz_f + 1, 1:], xv[ir_f, iz_f + 1, 1:],
                X[ir_f, iz_f, 1:], xv[ir_f, iz_f, 1:],
            )
            dP_outer_sum += float(np.sum(s_vec * dPzy_o))

        # 2. z-faces (z = 0..nz, excluding z = zmid): sign = +1 if om[r, z-1] and not om[r, z], -1 otherwise
        om_pad_z = np.zeros((nr, nz + 2), dtype=bool); om_pad_z[:, 1:-1] = om
        sz_face = om_pad_z[:, :-1].astype(np.int8) - om_pad_z[:, 1:].astype(np.int8)  # shape (nr, nz+1)
        sz_face[:, zmid] = 0  # midplane already counted in F_mid!
        ir_z, iz_z = np.where(sz_face != 0)
        if len(ir_z) > 0:
            s_vec = sz_face[ir_z, iz_z][:, None]
            u2_0 = u[2][ir_z, iz_z, :ny]; u2_1 = u[2][ir_z + 1, iz_z, :ny]
            u0_0 = u[0][ir_z, iz_z, :ny]; u0_1 = u[0][ir_z, iz_z, 1:]
            dPyr_o = _face_dP_dt(
                u2_0, _dq_dt(u2_0, vu[2][ir_z, iz_z, :ny]),
                u2_1, _dq_dt(u2_1, vu[2][ir_z + 1, iz_z, :ny]),
                u0_0, _dq_dt(u0_0, vu[0][ir_z, iz_z, :ny]),
                u0_1, _dq_dt(u0_1, vu[0][ir_z, iz_z, 1:]),
                X[ir_z, iz_z, :ny], xv[ir_z, iz_z, :ny],
                X[ir_z, iz_z, 1:], xv[ir_z, iz_z, 1:],
                X[ir_z + 1, iz_z, 1:], xv[ir_z + 1, iz_z, 1:],
                X[ir_z + 1, iz_z, :ny], xv[ir_z + 1, iz_z, :ny],
            )
            dP_outer_sum += float(np.sum(s_vec * dPyr_o))

        # 3. Axis back endpoint at z_min of om[0, :] (contributes +0.5 * da3_y(z_min)/dt!)
        ax_z = np.where(om[0, :])[0]
        if len(ax_z) > 0:
            z_min_ax = int(ax_z[0])
            dP_outer_sum += 0.5 * float(np.sum(vu[2][0, z_min_ax, :ny, 2]))
        F_outer = dP_outer_sum / (2.0 * np.pi)

        # 3. Independent direct gauge-invariant 8-corner lattice Q_FF = int tr(F^F)/(8 pi^2)
        g_top = u[2][:, :, -1, :]
        u_sm = [u[0].copy(), u[1].copy(), u[2].copy()]
        X_sm = X.copy()
        u_sm[2][:, :, -1, :] = [0.0, 0.0, 0.0, 1.0]
        u_sm[0][:, :, -1, :] = _qmul(g_top[:-1, :, :], _qinv(g_top[1:, :, :]))
        u_sm[1][:, :, -1, :] = _qmul(g_top[:, :-1, :], _qinv(g_top[:, 1:, :]))
        X_sm[:, :, -1, :] = _qrot(g_top, X[:, :, -1, :])

        def face_G_log_4corners(j, k):
            ej = u_sm[j]; ek = u_sm[k]
            sk0 = [slice(None)] * 3; sk0[k] = slice(None, -1)
            sk1 = [slice(None)] * 3; sk1[k] = slice(1, None)
            sj0 = [slice(None)] * 3; sj0[j] = slice(None, -1)
            sj1 = [slice(None)] * 3; sj1[j] = slice(1, None)
            uj0, uj1, uk0, uk1 = ej[tuple(sk0)], ej[tuple(sk1)], ek[tuple(sj0)], ek[tuple(sj1)]
            W0 = _qmul(_qmul(uj0, uk1), _qinv(_qmul(uk0, uj1)))
            vn = np.linalg.norm(W0[..., :3], axis=-1)
            ang = 2.0 * np.arctan2(vn, W0[..., 3])
            scale = np.where(vn > 1e-12, ang / np.where(vn > 1e-12, vn, 1.0), 2.0)
            G00 = scale[..., None] * W0[..., :3]
            G10 = _qrot(_qinv(uj0), G00)
            G01 = _qrot(_qinv(uk0), G00)
            G11 = _qrot(_qinv(uk1), G10)
            return (G00, G10, G01, G11)

        G_zy4 = face_G_log_4corners(1, 2)
        G_yr4 = face_G_log_4corners(2, 0)
        G_rz4 = face_G_log_4corners(0, 1)
        DX_r0 = _qrot(u_sm[0], X_sm[1:, :, :]) - X_sm[:-1, :, :]
        DX_r1 = _qrot(_qinv(u_sm[0]), DX_r0)
        DX_z0 = _qrot(u_sm[1], X_sm[:, 1:, :]) - X_sm[:, :-1, :]
        DX_z1 = _qrot(_qinv(u_sm[1]), DX_z0)
        DX_y0 = _qrot(u_sm[2], X_sm[:, :, 1:]) - X_sm[:, :, :-1]
        DX_y1 = _qrot(_qinv(u_sm[2]), DX_y0)

        c_zy_r = np.zeros((nr, nz, ny))
        for ir, DXr in ((0, DX_r0), (1, DX_r1)):
            sr = slice(None, -1) if ir == 0 else slice(1, None)
            for idx_c, (iz, iy) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
                sz = slice(None, -1) if iz == 0 else slice(1, None)
                sy = slice(None, -1) if iy == 0 else slice(1, None)
                c_zy_r += np.sum(G_zy4[idx_c][sr, :, :] * DXr[:, sz, sy], axis=-1)

        c_yr_z = np.zeros((nr, nz, ny))
        for iz, DXz in ((0, DX_z0), (1, DX_z1)):
            sz = slice(None, -1) if iz == 0 else slice(1, None)
            for idx_c, (iy, ir) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
                sr = slice(None, -1) if ir == 0 else slice(1, None)
                sy = slice(None, -1) if iy == 0 else slice(1, None)
                c_yr_z += np.sum(G_yr4[idx_c][:, sz, :] * DXz[sr, :, sy], axis=-1)

        c_rz_y = np.zeros((nr, nz, ny))
        for iy, DXy in ((0, DX_y0), (1, DX_y1)):
            sy = slice(None, -1) if iy == 0 else slice(1, None)
            for idx_c, (ir, iz) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
                sr = slice(None, -1) if ir == 0 else slice(1, None)
                sz = slice(None, -1) if iz == 0 else slice(1, None)
                c_rz_y += np.sum(G_rz4[idx_c][:, :, sy] * DXy[sr, sz, :], axis=-1)

        Q_FF = float(-np.sum(c_zy_r + c_yr_z + c_rz_y) / (32.0 * np.pi))

        # 4. Exact Wilson-line degree B_U, min_z0_antipode, and admissible half-space degrees!
        U = np.zeros((nr + 1, nz + 1, 4)); U[..., 3] = 1.0
        for k in range(ny):
            U = _qmul(_qinv(u[2][:, :, k]), U)
        U /= np.maximum(np.linalg.norm(U, axis=-1, keepdims=True), 1e-30)

        B_U_cell = -_s3_cell_vol(U[:-1, :-1], U[1:, :-1], U[1:, 1:], U[:-1, 1:])
        B_U_float = float(np.sum(B_U_cell))
        B_U = int(round(B_U_float))

        min_z0_antipode = float(np.min(np.abs(1.0 + U[:, zmid, 3])))
        half_deg_L = None
        half_deg_R = None
        if min_z0_antipode >= 0.15:
            # Smooth shortest-geodesic cap from U(:, zmid) to +I (4 slerp rings):
            # Left cap goes U_mid -> +I (increasing z), right cap is exact negative!
            Um = U[:, zmid, :]  # (nr+1, 4)
            theta = np.arccos(np.clip(Um[:, 3], -1.0, 1.0))  # in [0, pi - eps)
            vn = np.linalg.norm(Um[:, :3], axis=-1, keepdims=True)
            nhat = np.where(vn > 1e-12, Um[:, :3] / np.where(vn > 1e-12, vn, 1.0), 0.0)
            n_cap = 4
            U_cap = np.zeros((nr + 1, n_cap + 1, 4))
            for ic in range(n_cap + 1):
                frac = 1.0 - ic / n_cap  # 1 at U_mid -> 0 at +I
                ang = frac * theta
                U_cap[:, ic, :3] = np.sin(ang)[:, None] * nhat
                U_cap[:, ic, 3] = np.cos(ang)
            cap_vol = float(np.sum(-_s3_cell_vol(U_cap[:-1, :-1], U_cap[1:, :-1], U_cap[1:, 1:], U_cap[:-1, 1:])))
            bL_f = float(np.sum(B_U_cell[:, :zmid])) + cap_vol
            bR_f = float(np.sum(B_U_cell[:, zmid:])) - cap_vol
            half_deg_L = int(round(bL_f))
            half_deg_R = int(round(bR_f))

        return dict(
            Q_dP=Q_dP, Q_dP_left=Q_dP_left, Q_dP_right=Q_dP_right,
            Q_FF=Q_FF, B_U=B_U, B_U_float=B_U_float,
            min_z0_antipode=min_z0_antipode,
            half_deg_L=half_deg_L, half_deg_R=half_deg_R,
            F_mid=F_mid, F_outer=F_outer,
            Q_dP_omega_L=float(np.sum(Q_dP_cell[om])),
        )

    def compute_cell_energy_and_poynting_cpu(self, s):
        """Independent CPU reference for unit-testing GPU parity (exact same algebra)."""
        nr, nz, ny = self.nr, self.nz, self.ny
        h, dy, kap = self.h, self.dy, KAPPA
        u, b, X, chi = s["u"], s["b"], s["X"], s["chi"]
        vu, bt, xv, hv = s["vu"], s["bt"], s["xv"], s["hv"]

        E_r = 0.25 * (vu[0][:nr, :-1, :-1] + vu[0][:nr, 1:, :-1] + vu[0][:nr, :-1, 1:] + vu[0][:nr, 1:, 1:]) / h
        E_z = 0.25 * (vu[1][:-1, :nz, :-1] + vu[1][1:, :nz, :-1] + vu[1][:-1, :nz, 1:] + vu[1][1:, :nz, 1:]) / h
        E_y = 0.25 * (vu[2][:-1, :-1, :ny] + vu[2][1:, :-1, :ny] + vu[2][:-1, 1:, :ny] + vu[2][1:, 1:, :ny]) / dy
        e_r = 0.25 * (bt[0][:nr, :-1, :-1] + bt[0][:nr, 1:, :-1] + bt[0][:nr, :-1, 1:] + bt[0][:nr, 1:, 1:]) / h
        e_z = 0.25 * (bt[1][:-1, :nz, :-1] + bt[1][1:, :nz, :-1] + bt[1][:-1, :nz, 1:] + bt[1][1:, :nz, 1:]) / h
        e_y = 0.25 * (bt[2][:-1, :-1, :ny] + bt[2][1:, :-1, :ny] + bt[2][:-1, 1:, :ny] + bt[2][1:, 1:, :ny]) / dy
        E_p = 0.125 * (
            xv[:-1, :-1, :-1] + xv[1:, :-1, :-1] + xv[:-1, 1:, :-1] + xv[1:, 1:, :-1]
            + xv[:-1, :-1, 1:] + xv[1:, :-1, 1:] + xv[:-1, 1:, 1:] + xv[1:, 1:, 1:]
        ) / self.Rm[:, :, None, None]
        e_p = 0.125 * (
            hv[:-1, :-1, :-1] + hv[1:, :-1, :-1] + hv[:-1, 1:, :-1] + hv[1:, 1:, :-1]
            + hv[:-1, :-1, 1:] + hv[1:, :-1, 1:] + hv[:-1, 1:, 1:] + hv[1:, 1:, 1:]
        ) / self.Rm[:, :, None]

        W_rz = _qmul(_qmul(u[0][:nr, :nz, :], u[1][1:, :nz, :]), _qinv(_qmul(u[1][:nr, :nz, :], u[0][:nr, 1:, :])))
        G_rz_f = 2.0 * W_rz[..., :3] / (h * h)
        p_rz_f = (b[0][:nr, :nz, :] + b[1][1:, :nz, :] - b[0][:nr, 1:, :] - b[1][:nr, :nz, :]) / (h * h)
        F_rz = 0.5 * (G_rz_f[:, :, :-1] + G_rz_f[:, :, 1:])
        f_rz = 0.5 * (p_rz_f[:, :, :-1] + p_rz_f[:, :, 1:])

        W_zy = _qmul(_qmul(u[1][:, :nz, :ny], u[2][:, 1:, :ny]), _qinv(_qmul(u[2][:, :nz, :ny], u[1][:, :nz, 1:])))
        G_zy_f = 2.0 * W_zy[..., :3] / (h * dy)
        p_zy_f = (b[1][:, :nz, :ny] + b[2][:, 1:, :ny] - b[1][:, :nz, 1:] - b[2][:, :nz, :ny]) / (h * dy)
        F_zy = 0.5 * (G_zy_f[:-1, :, :] + G_zy_f[1:, :, :])
        f_zy = 0.5 * (p_zy_f[:-1, :, :] + p_zy_f[1:, :, :])

        W_yr = _qmul(_qmul(u[2][:nr, :, :ny], u[0][:nr, :, 1:]), _qinv(_qmul(u[0][:nr, :, :ny], u[2][1:, :, :ny])))
        G_yr_f = 2.0 * W_yr[..., :3] / (h * dy)
        p_yr_f = (b[2][:nr, :, :ny] + b[0][:nr, :, 1:] - b[2][1:, :, :ny] - b[0][:nr, :, :ny]) / (h * dy)
        F_ry = -0.5 * (G_yr_f[:, :-1, :] + G_yr_f[:, 1:, :])
        f_ry = -0.5 * (p_yr_f[:, :-1, :] + p_yr_f[:, 1:, :])

        DX_r = (_qrot(u[0][:nr, :, :], X[1:, :, :]) - X[:-1, :, :]) / h
        DX_z = (_qrot(u[1][:, :nz, :], X[:, 1:, :]) - X[:, :-1, :]) / h
        DX_y = (_qrot(u[2][:, :, :ny], X[:, :, 1:]) - X[:, :, :-1]) / dy
        dc_r = (chi[1:, :, :] - chi[:-1, :, :]) / h
        dc_z = (chi[:, 1:, :] - chi[:, :-1, :]) / h
        dc_y = (chi[:, :, 1:] - chi[:, :, :-1]) / dy

        F_rp = 0.25 * (DX_r[:, :-1, :-1] + DX_r[:, 1:, :-1] + DX_r[:, :-1, 1:] + DX_r[:, 1:, 1:]) / self.Rm[:, :, None, None]
        F_zp = 0.25 * (DX_z[:-1, :, :-1] + DX_z[1:, :, :-1] + DX_z[:-1, :, 1:] + DX_z[1:, :, 1:]) / self.Rm[:, :, None, None]
        F_yp = 0.25 * (DX_y[:-1, :-1, :] + DX_y[1:, :-1, :] + DX_y[:-1, 1:, :] + DX_y[1:, 1:, :]) / self.Rm[:, :, None, None]
        f_rp = 0.25 * (dc_r[:, :-1, :-1] + dc_r[:, 1:, :-1] + dc_r[:, :-1, 1:] + dc_r[:, 1:, 1:]) / self.Rm[:, :, None]
        f_zp = 0.25 * (dc_z[:-1, :, :-1] + dc_z[1:, :, :-1] + dc_z[:-1, :, 1:] + dc_z[1:, :, 1:]) / self.Rm[:, :, None]
        f_yp = 0.25 * (dc_y[:-1, :-1, :] + dc_y[1:, :-1, :] + dc_y[:-1, 1:, :] + dc_y[1:, 1:, :]) / self.Rm[:, :, None]

        am = self.a_mid[None, None, :]
        S_r_2d = np.sum(-kap * am * (
            np.sum(E_z * F_rz + E_y * F_ry + E_p * F_rp, axis=-1) + (e_z * f_rz + e_y * f_ry + e_p * f_rp)
        ), axis=2) * dy
        S_z_2d = np.sum(-kap * am * (
            np.sum(-E_r * F_rz + E_y * F_zy + E_p * F_zp, axis=-1) + (-e_r * f_rz + e_y * f_zy + e_p * f_zp)
        ), axis=2) * dy
        e_ym_2d = np.sum(0.5 * kap * am * (
            np.sum(E_r**2 + E_z**2 + E_y**2 + E_p**2 + F_rz**2 + F_ry**2 + F_zy**2 + F_rp**2 + F_zp**2 + F_yp**2, axis=-1)
            + (e_r**2 + e_z**2 + e_y**2 + e_p**2 + f_rz**2 + f_ry**2 + f_zy**2 + f_rp**2 + f_zp**2 + f_yp**2)
        ), axis=2) * dy

        U_n = np.zeros((nr + 1, nz + 1, 4)); U_n[..., 3] = 1.0
        for k in range(ny):
            U_n = _qmul(_qinv(u[2][:, :, k]), U_n)
        V_u_n = (F_CIGAR**2 * M_CIGAR**2) * (1.0 - U_n[..., 3])
        V_u_c = 0.25 * (V_u_n[:-1, :-1] + V_u_n[1:, :-1] + V_u_n[:-1, 1:] + V_u_n[1:, 1:])
        return e_ym_2d + V_u_c, S_r_2d, S_z_2d
