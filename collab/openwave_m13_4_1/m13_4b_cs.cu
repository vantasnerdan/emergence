// Production variational discrete SO(2) U(2) YM + CS + Wilson CUDA kernels for M13.4b.
// Exact 1-to-1 GPU port of m13_4b_analytic_ref.py (Marvin CS 1/4-4/4, #845 e6746377).
// Layout: C-order (nr+1, nz+1, ny+1), y fastest (stride 1), z stride (ny+1), r stride (nz+1)*(ny+1).
// All edge/face arrays live on the padded (nr+1, nz+1, ny+1) nodal grid; unused outer indices stay 0.

#define FN __device__ __forceinline__
#define K extern "C" __global__ void
#define EACH(n) for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += blockDim.x * gridDim.x)

struct V3 { double x, y, z; };
struct Q4 { double x, y, z, w; }; // U = w I - i (2 vec).T

FN V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
FN V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
FN V3 operator*(double s, V3 a) { return {s * a.x, s * a.y, s * a.z}; }
FN double dot3(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
FN V3 cross3(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }

FN Q4 qinv(Q4 a) { return {-a.x, -a.y, -a.z, a.w}; }
FN Q4 qmul(Q4 a, Q4 b) {
    return {
        a.w * b.x + b.w * a.x + a.y * b.z - a.z * b.y,
        a.w * b.y + b.w * a.y + a.z * b.x - a.x * b.z,
        a.w * b.z + b.w * a.z + a.x * b.y - a.y * b.x,
        a.w * b.w - (a.x * b.x + a.y * b.y + a.z * b.z)
    };
}
FN Q4 qexpg(V3 v) {
    double n2 = dot3(v, v);
    double x = 0.5 * sqrt(n2);
    double m = (x > 1e-10) ? (0.5 * sin(x) / x) : (0.5 - n2 / 48.0);
    return {m * v.x, m * v.y, m * v.z, cos(x)};
}
FN V3 qrot(Q4 q, V3 v) {
    V3 qv = {q.x, q.y, q.z};
    V3 c1 = cross3(qv, v);
    return v + 2.0 * cross3(qv, q.w * v + c1);
}
FN V3 qpull(Q4 q, V3 v) { return qrot(qinv(q), v); }
FN V3 dexp_inv(V3 o, V3 a) {
    V3 c = cross3(o, a);
    return a - 0.5 * c + (1.0 / 12.0) * cross3(o, c);
}

FN V3 load3(const double* p, int idx) { return {p[3 * idx], p[3 * idx + 1], p[3 * idx + 2]}; }
FN Q4 load4(const double* p, int idx) { return {p[4 * idx], p[4 * idx + 1], p[4 * idx + 2], p[4 * idx + 3]}; }
FN void store3(double* p, int idx, V3 v) { p[3 * idx] = v.x; p[3 * idx + 1] = v.y; p[3 * idx + 2] = v.z; }
FN void store4(double* p, int idx, Q4 q) { p[4 * idx] = q.x; p[4 * idx + 1] = q.y; p[4 * idx + 2] = q.z; p[4 * idx + 3] = q.w; }
FN void add3_atomic(double* p, int idx, V3 v) {
    atomicAdd(&p[3 * idx], v.x);
    atomicAdd(&p[3 * idx + 1], v.y);
    atomicAdd(&p[3 * idx + 2], v.z);
}

struct Grid {
    int nr, nz, ny, nr1, nz1, ny1, N, sr, sz, sy;
    FN Grid(int nr_, int nz_, int ny_) : nr(nr_), nz(nz_), ny(ny_), nr1(nr_ + 1), nz1(nz_ + 1), ny1(ny_ + 1) {
        sy = 1; sz = ny1; sr = nz1 * ny1; N = nr1 * nz1 * ny1;
    }
    FN int stride(int l) const { return l == 0 ? sr : (l == 1 ? sz : sy); }
    FN int nlim(int l) const { return l == 0 ? nr : (l == 1 ? nz : ny); }
    FN int idx(int r, int z, int y) const { return r * sr + z * sz + y; }
    FN void unpack(int i, int& r, int& z, int& y) const {
        y = i % ny1; int t = i / ny1; z = t % nz1; r = t / nz1;
    }
    FN bool free_node(int r, int z, int y) const { return r < nr && z > 0 && z < nz && y > 0 && y < ny; }
    FN bool free_edge(int l, int r, int z, int y) const {
        if (l == 0) return r < nr && z > 0 && z < nz && y > 0 && y < ny;
        if (l == 1) return r < nr && z < nz && y > 0 && y < ny;
        return r < nr && z > 0 && z < nz && y < ny;
    }
};

// ---------------------------------------------------------------------------
// 1. Separable cell corner mass matrix for chi (or h):
//    W[8 * cell + c] = int_{[0,1]^3} chi(x) ell_c(x) d^3x
//    c = 4*cr + 2*cz + cy
// ---------------------------------------------------------------------------
K k_cell_chi_mass(int nr, int nz, int ny, const double* chi, double* W) {
    Grid g(nr, nz, ny);
    int ncells = nr * nz * ny;
    EACH(ncells) {
        int cy_i = i % ny; int t = i / ny; int cz_i = t % nz; int cr_i = t / nz;
        double v[8], tmp[8];
        for (int c = 0; c < 8; c++) {
            int dr = (c >> 2) & 1, dz = (c >> 1) & 1, dy = c & 1;
            v[c] = chi[g.idx(cr_i + dr, cz_i + dz, cy_i + dy)];
        }
        // Apply M = [[1/3, 1/6], [1/6, 1/3]] along y, z, r:
        for (int c = 0; c < 8; c += 2) {
            double a = v[c], b = v[c + 1];
            tmp[c] = (2.0 * a + b) / 6.0;
            tmp[c + 1] = (a + 2.0 * b) / 6.0;
        }
        for (int r = 0; r < 2; r++) {
            for (int y = 0; y < 2; y++) {
                int i0 = 4 * r + y, i1 = i0 + 2;
                double a = tmp[i0], b = tmp[i1];
                v[i0] = (2.0 * a + b) / 6.0;
                v[i1] = (a + 2.0 * b) / 6.0;
            }
        }
        for (int zy = 0; zy < 4; zy++) {
            double a = v[zy], b = v[zy + 4];
            W[8 * i + zy] = (2.0 * a + b) / 6.0;
            W[8 * i + zy + 4] = (a + 2.0 * b) / 6.0;
        }
    }
}

K k_cell_chi_mass_adj(int nr, int nz, int ny, const double* Wbar, double* chibar) {
    Grid g(nr, nz, ny);
    int ncells = nr * nz * ny;
    EACH(ncells) {
        int cy_i = i % ny; int t = i / ny; int cz_i = t % nz; int cr_i = t / nz;
        double v[8], tmp[8];
        for (int c = 0; c < 8; c++) v[c] = Wbar[8 * i + c];
        for (int c = 0; c < 8; c += 2) {
            double a = v[c], b = v[c + 1];
            tmp[c] = (2.0 * a + b) / 6.0;
            tmp[c + 1] = (a + 2.0 * b) / 6.0;
        }
        for (int r = 0; r < 2; r++) {
            for (int y = 0; y < 2; y++) {
                int i0 = 4 * r + y, i1 = i0 + 2;
                double a = tmp[i0], b = tmp[i1];
                v[i0] = (2.0 * a + b) / 6.0;
                v[i1] = (a + 2.0 * b) / 6.0;
            }
        }
        for (int zy = 0; zy < 4; zy++) {
            double a = v[zy], b = v[zy + 4];
            tmp[zy] = (2.0 * a + b) / 6.0;
            tmp[zy + 4] = (a + 2.0 * b) / 6.0;
        }
        for (int c = 0; c < 8; c++) {
            int dr = (c >> 2) & 1, dz = (c >> 1) & 1, dy = c & 1;
            atomicAdd(&chibar[g.idx(cr_i + dr, cz_i + dz, cy_i + dy)], tmp[c]);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Face cochains forward pass (+ optional JVP along vel):
//    Face f in {0:(j=1,k=2), 1:(j=2,k=0), 2:(j=0,k=1)}
//    Stores W0[f] (4*N), p[f] (N), P[f] (N), M[f] (N), Z[f] (N),
//    and if do_jvp: dG0[f] (3*N), dp[f] (N), dZ[f] (N)
// ---------------------------------------------------------------------------
K k_faces_fwd(
    int nr, int nz, int ny, int do_jvp,
    const double* u0, const double* u1, const double* u2,
    const double* b0, const double* b1, const double* b2,
    const double* X, const double* chi,
    const double* a3_z, const double* a3_y,
    const double* vu0, const double* vu1, const double* vu2,
    const double* bt0, const double* bt1, const double* bt2,
    const double* xv, const double* hv,
    double* W0_out, double* p_out, double* P_out, double* M_out, double* Z_out,
    double* dG0_out, double* dp_out, double* dZ_out
) {
    Grid g(nr, nz, ny);
    const double* uu[3] = {u0, u1, u2};
    const double* bb[3] = {b0, b1, b2};
    const double* vu[3] = {vu0, vu1, vu2};
    const double* bt[3] = {bt0, bt1, bt2};
    const int J[3] = {1, 2, 0};
    const int KK[3] = {2, 0, 1};
    EACH(g.N) {
        int r, z, y; g.unpack(i, r, z, y);
        int coords[3] = {r, z, y};
        for (int f = 0; f < 3; f++) {
            int j = J[f], k = KK[f];
            int foff = f * g.N + i;
            if (coords[j] >= g.nlim(j) || coords[k] >= g.nlim(k)) continue;
            int sj = g.stride(j), sk = g.stride(k);
            int i00 = i, i10 = i + sj, i11 = i + sj + sk, i01 = i + sk;

            Q4 uj0 = load4(uu[j], i00), uj1 = load4(uu[j], i01);
            Q4 uk0 = load4(uu[k], i00), uk1 = load4(uu[k], i10);
            Q4 W0 = qmul(qmul(uj0, uk1), qinv(qmul(uk0, uj1)));
            V3 G0 = {2.0 * W0.x, 2.0 * W0.y, 2.0 * W0.z};
            V3 G1 = qpull(uj0, G0);
            V3 G3 = qpull(uk0, G0);
            V3 G2 = qpull(uk1, G1);

            double pf = bb[j][i00] + bb[k][i10] - bb[j][i01] - bb[k][i00];
            V3 X00 = load3(X, i00), X10 = load3(X, i10), X11 = load3(X, i11), X01 = load3(X, i01);
            double Pf = 0.125 * (dot3(X00, G0) + dot3(X10, G1) + dot3(X11, G2) + dot3(X01, G3));
            if (f == 0 && r == 0) {
                // Exact unwrapped axis pullback P|_{r=0} = 0.5 * d_h a^3
                int iz0 = z * g.ny1 + y;
                int iz1 = z * g.ny1 + (y + 1);
                int iy0 = z * ny + y;
                int iy1 = (z + 1) * ny + y;
                Pf = 0.5 * (a3_z[iz0] + a3_y[iy1] - a3_z[iz1] - a3_y[iy0]);
            }
            double cavg = 0.25 * (chi[i00] + chi[i10] + chi[i11] + chi[i01]);
            double Mf = cavg * pf;
            store4(W0_out, foff, W0);
            p_out[foff] = pf;
            P_out[foff] = Pf;
            M_out[foff] = Mf;
            Z_out[foff] = 3.0 * Pf + 0.5 * Mf;

            if (do_jvp) {
                V3 vj0 = load3(vu[j], i00), vj1 = load3(vu[j], i01);
                V3 vk0 = load3(vu[k], i00), vk1 = load3(vu[k], i10);
                V3 Lvec = vj0 + qrot(uj0, vk1);
                V3 Rvec = qrot(uk0, vj1) + vk0;
                V3 dG0 = W0.w * (Lvec - Rvec) + 0.5 * cross3(Lvec + Rvec, G0);
                V3 dG1 = qpull(uj0, dG0 - cross3(vj0, G0));
                V3 dG3 = qpull(uk0, dG0 - cross3(vk0, G0));
                V3 dG2 = qpull(uk1, dG1 - cross3(vk1, G1));
                V3 x00 = load3(xv, i00), x10 = load3(xv, i10), x11 = load3(xv, i11), x01 = load3(xv, i01);
                double dPf = 0.125 * (
                    dot3(x00, G0) + dot3(X00, dG0)
                    + dot3(x10, G1) + dot3(X10, dG1)
                    + dot3(x11, G2) + dot3(X11, dG2)
                    + dot3(x01, G3) + dot3(X01, dG3)
                );
                if (f == 0 && r == 0) {
                    double vz0 = vu[1][3 * i00 + 2], vz1 = vu[1][3 * i01 + 2];
                    double vy0 = vu[2][3 * i00 + 2], vy1 = vu[2][3 * i10 + 2];
                    dPf = 0.5 * (vz0 + vy1 - vz1 - vy0);
                }
                double dpf = bt[j][i00] + bt[k][i10] - bt[j][i01] - bt[k][i00];
                double havg = 0.25 * (hv[i00] + hv[i10] + hv[i11] + hv[i01]);
                double dMf = havg * pf + cavg * dpf;
                store3(dG0_out, foff, dG0);
                dp_out[foff] = dpf;
                dZ_out[foff] = 3.0 * dPf + 0.5 * dMf;
            }
        }
    }
}

// Helper: recover G_c (and optionally dG_c) at corner cidx in {0,1,2,3} of face f at i_face
FN void face_corner_G(
    int f, int i_face, int cidx, int do_jvp, const Grid& g,
    const double* const uu[3], const double* const vu[3],
    const double* W0_all, const double* dG0_all,
    V3& Gc, V3& dGc
) {
    const int J[3] = {1, 2, 0};
    const int KK[3] = {2, 0, 1};
    int j = J[f], k = KK[f];
    int foff = f * g.N + i_face;
    Q4 W0 = load4(W0_all, foff);
    V3 G0 = {2.0 * W0.x, 2.0 * W0.y, 2.0 * W0.z};
    V3 dG0 = do_jvp ? load3(dG0_all, foff) : V3{0, 0, 0};
    if (cidx == 0) { Gc = G0; dGc = dG0; return; }
    if (cidx == 1) {
        Q4 uj0 = load4(uu[j], i_face);
        Gc = qpull(uj0, G0);
        if (do_jvp) { V3 vj0 = load3(vu[j], i_face); dGc = qpull(uj0, dG0 - cross3(vj0, G0)); }
        return;
    }
    if (cidx == 3) {
        Q4 uk0 = load4(uu[k], i_face);
        Gc = qpull(uk0, G0);
        if (do_jvp) { V3 vk0 = load3(vu[k], i_face); dGc = qpull(uk0, dG0 - cross3(vk0, G0)); }
        return;
    }
    // cidx == 2:
    Q4 uj0 = load4(uu[j], i_face);
    Q4 uk1 = load4(uu[k], i_face + g.stride(j));
    V3 G1 = qpull(uj0, G0);
    Gc = qpull(uk1, G1);
    if (do_jvp) {
        V3 vj0 = load3(vu[j], i_face);
        V3 vk1 = load3(vu[k], i_face + g.stride(j));
        V3 dG1 = qpull(uj0, dG0 - cross3(vj0, G0));
        dGc = qpull(uk1, dG1 - cross3(vk1, G1));
    }
}

// ---------------------------------------------------------------------------
// 3. Cell-level Whitney pass: accumulates:
//    - dZ0_bar[3*N] (from b), ddZ0_bar[3*N] (from beta if do_force)
//    - terms t1, t2, t3 into Au, Ab (unscaled by -c_cs yet) and dAu, dAb (if do_force)
//    - reverse VJP seeds into W_chi_bar, G_bar (4*3*3*N), p_bar, Z_bar, gu, gb (if do_force)
// ---------------------------------------------------------------------------
K k_cells_cs(
    int nr, int nz, int ny, int do_force, double c_cs,
    const double* u0, const double* u1, const double* u2,
    const double* b0, const double* b1, const double* b2,
    const double* vu0, const double* vu1, const double* vu2,
    const double* bt0, const double* bt1, const double* bt2,
    const double* W0_all, const double* p_all, const double* Z_all,
    const double* dG0_all, const double* dp_all, const double* dZ_all,
    const double* W_chi, const double* dW_chi,
    const double* dZ0_val, // dZ0(v) on faces (3*N), only needed if do_force
    double* dZ0_bar, double* ddZ0_bar,
    double* Au0, double* Au1, double* Au2,
    double* Ab0, double* Ab1, double* Ab2,
    double* dAu0, double* dAu1, double* dAu2,
    double* dAb0, double* dAb1, double* dAb2,
    double* gu0, double* gu1, double* gu2,
    double* gb0, double* gb1, double* gb2,
    double* W_chi_bar, double* G_bar, double* p_bar, double* Z_bar
) {
    Grid g(nr, nz, ny);
    const double* uu[3] = {u0, u1, u2};
    const double* bb[3] = {b0, b1, b2};
    const double* vu[3] = {vu0, vu1, vu2};
    const double* bt[3] = {bt0, bt1, bt2};
    double* Au[3] = {Au0, Au1, Au2};
    double* Ab[3] = {Ab0, Ab1, Ab2};
    double* dAu[3] = {dAu0, dAu1, dAu2};
    double* dAb[3] = {dAb0, dAb1, dAb2};
    double* gu[3] = {gu0, gu1, gu2};
    double* gb[3] = {gb0, gb1, gb2};
    const int J[3] = {1, 2, 0};
    const int KK[3] = {2, 0, 1};

    int ncells = nr * nz * ny;
    EACH(ncells) {
        int cy = i % ny; int t = i / ny; int cz = t % nz; int cr = t / nz;
        int base_idx = g.idx(cr, cz, cy);
        for (int c = 0; c < 8; c++) {
            int br = (c >> 2) & 1, bz = (c >> 1) & 1, by = c & 1;
            int bits[3] = {br, bz, by};
            double w = W_chi[8 * i + c];
            double dw = do_force ? dW_chi[8 * i + c] : 0.0;
            double wbar_acc = 0.0;

            for (int l = 0; l < 3; l++) {
                int j = J[l], k = KK[l];
                // Edge index: axis l at 0, other two axes at bits
                int ie = base_idx + (l == 0 ? 0 : br * g.sr) + (l == 1 ? 0 : bz * g.sz) + (l == 2 ? 0 : by * g.sy);
                // Face index: axis l at bits[l], other two axes at 0
                int ifc = base_idx + bits[l] * g.stride(l);
                int foff = l * g.N + ifc;

                // dZ0_bar & ddZ0_bar:
                atomicAdd(&dZ0_bar[foff], 0.125 * bb[l][ie]);
                if (do_force) {
                    atomicAdd(&ddZ0_bar[foff], 0.125 * bt[l][ie]);
                    // t4 VJP wrt b[l]:
                    atomicAdd(&gb[l][ie], -c_cs * 0.125 * dZ0_val[foff]);
                }

                int bj = bits[j], bk = bits[k];
                int cidx = (bj == 0 && bk == 0) ? 0 : ((bj == 1 && bk == 0) ? 1 : ((bj == 1 && bk == 1) ? 2 : 3));
                V3 Gc, dGc;
                face_corner_G(l, ifc, cidx, do_force, g, uu, vu, W0_all, dG0_all, Gc, dGc);

                Q4 ul = load4(uu[l], ie);
                double pl = p_all[foff];
                double Zl = Z_all[foff];

                if (bits[l] == 1) {
                    V3 rG = qrot(ul, Gc);
                    add3_atomic(Au[l], ie, (1.5 * w) * rG);
                    if (do_force) {
                        V3 vl = load3(vu[l], ie);
                        V3 drG = cross3(vl, rG) + qrot(ul, dGc);
                        add3_atomic(dAu[l], ie, (1.5 * dw) * rG + (1.5 * w) * drG);
                    }
                } else {
                    add3_atomic(Au[l], ie, (1.5 * w) * Gc);
                    if (do_force) {
                        add3_atomic(dAu[l], ie, (1.5 * dw) * Gc + (1.5 * w) * dGc);
                    }
                }
                atomicAdd(&Ab[l][ie], 0.5 * w * pl + 0.125 * Zl);
                if (do_force) {
                    double dpl = dp_all[foff], dZl = dZ_all[foff];
                    atomicAdd(&dAb[l][ie], 0.5 * (dw * pl + w * dpl) + 0.125 * dZl);

                    // Reverse VJP of t1, t2, t3:
                    V3 vl = load3(vu[l], ie);
                    double btl = bt[l][ie];
                    V3 Ec = (bits[l] == 1) ? qpull(ul, vl) : vl;
                    wbar_acc += -1.5 * c_cs * dot3(Ec, Gc) - 0.5 * c_cs * btl * pl;
                    add3_atomic(G_bar, (4 * foff + cidx), (-1.5 * c_cs * w) * Ec);
                    if (bits[l] == 1) {
                        V3 rvec = qrot(ul, (-1.5 * c_cs * w) * Gc);
                        add3_atomic(gu[l], ie, cross3(rvec, vl));
                    }
                    atomicAdd(&p_bar[foff], -0.5 * c_cs * w * btl);
                    atomicAdd(&Z_bar[foff], -0.125 * c_cs * btl);
                }
            }
            if (do_force) W_chi_bar[8 * i + c] = wbar_acc;
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Compute Z0(v) on edges & dZ0(v) on faces (needed before k_cells_cs if do_force)
// ---------------------------------------------------------------------------
K k_Z0_edges(
    int nr, int nz, int ny,
    const double* u0, const double* u1, const double* u2,
    const double* X, const double* chi,
    const double* vu0, const double* vu1, const double* vu2,
    const double* bt0, const double* bt1, const double* bt2,
    double* Z0_out
) {
    Grid g(nr, nz, ny);
    const double* uu[3] = {u0, u1, u2};
    const double* vu[3] = {vu0, vu1, vu2};
    const double* bt[3] = {bt0, bt1, bt2};
    EACH(g.N) {
        int r, z, y; g.unpack(i, r, z, y);
        int coords[3] = {r, z, y};
        for (int l = 0; l < 3; l++) {
            int eoff = l * g.N + i;
            if (coords[l] >= g.nlim(l)) { Z0_out[eoff] = 0.0; continue; }
            int ie = i + g.stride(l);
            V3 Xs = load3(X, i), Xe = load3(X, ie);
            V3 Es = load3(vu[l], i);
            V3 Ee = qpull(load4(uu[l], i), Es);
            double Rl = 0.25 * (dot3(Xs, Es) + dot3(Xe, Ee));
            double Nl = 0.5 * (chi[i] + chi[ie]) * bt[l][i];
            Z0_out[eoff] = 3.0 * Rl + 0.5 * Nl;
        }
    }
}

K k_d_edges_to_faces(int nr, int nz, int ny, const double* e_in, double* f_out) {
    Grid g(nr, nz, ny);
    const int J[3] = {1, 2, 0};
    const int KK[3] = {2, 0, 1};
    EACH(g.N) {
        int r, z, y; g.unpack(i, r, z, y);
        int coords[3] = {r, z, y};
        for (int f = 0; f < 3; f++) {
            int j = J[f], k = KK[f];
            int foff = f * g.N + i;
            if (coords[j] >= g.nlim(j) || coords[k] >= g.nlim(k)) { f_out[foff] = 0.0; continue; }
            int sj = g.stride(j), sk = g.stride(k);
            f_out[foff] = e_in[j * g.N + i] + e_in[k * g.N + i + sj]
                        - e_in[j * g.N + i + sk] - e_in[k * g.N + i];
        }
    }
}

// Adjoint of d_edges_to_faces: scatters face bar -> edge bar
K k_d_edges_to_faces_adj(int nr, int nz, int ny, const double* f_bar, double* e_bar) {
    Grid g(nr, nz, ny);
    const int J[3] = {1, 2, 0};
    const int KK[3] = {2, 0, 1};
    EACH(g.N) {
        int r, z, y; g.unpack(i, r, z, y);
        int coords[3] = {r, z, y};
        for (int f = 0; f < 3; f++) {
            int j = J[f], k = KK[f];
            if (coords[j] >= g.nlim(j) || coords[k] >= g.nlim(k)) continue;
            double fb = f_bar[f * g.N + i];
            int sj = g.stride(j), sk = g.stride(k);
            atomicAdd(&e_bar[j * g.N + i], fb);
            atomicAdd(&e_bar[j * g.N + i + sk], -fb);
            atomicAdd(&e_bar[k * g.N + i + sj], fb);
            atomicAdd(&e_bar[k * g.N + i], -fb);
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Edge t4 pass: completes Au, Ab, dAu, dAb (scales by -c_cs & masks!)
//    and computes t4 reverse VJP into gu, gX, gchi!
// ---------------------------------------------------------------------------
K k_t4_edges(
    int nr, int nz, int ny, int do_force, double c_cs,
    const double* u0, const double* u1, const double* u2,
    const double* X, const double* chi,
    const double* vu0, const double* vu1, const double* vu2,
    const double* bt0, const double* bt1, const double* bt2,
    const double* xv, const double* hv,
    const double* Z0_bar, const double* dZ0_bar_e,
    double* Au0, double* Au1, double* Au2,
    double* Ab0, double* Ab1, double* Ab2,
    double* dAu0, double* dAu1, double* dAu2,
    double* dAb0, double* dAb1, double* dAb2,
    double* gu0, double* gu1, double* gu2,
    double* gX, double* gchi
) {
    Grid g(nr, nz, ny);
    const double* uu[3] = {u0, u1, u2};
    const double* vu[3] = {vu0, vu1, vu2};
    const double* bt[3] = {bt0, bt1, bt2};
    double* Au[3] = {Au0, Au1, Au2};
    double* Ab[3] = {Ab0, Ab1, Ab2};
    double* dAu[3] = {dAu0, dAu1, dAu2};
    double* dAb[3] = {dAb0, dAb1, dAb2};
    double* gu[3] = {gu0, gu1, gu2};

    EACH(g.N) {
        int r, z, y; g.unpack(i, r, z, y);
        int coords[3] = {r, z, y};
        for (int l = 0; l < 3; l++) {
            if (coords[l] >= g.nlim(l)) continue;
            int ie = i + g.stride(l);
            int eoff = l * g.N + i;
            double zb = Z0_bar[eoff];
            Q4 ul = load4(uu[l], i);
            V3 Xs = load3(X, i), Xe = load3(X, ie);
            V3 rXe = qrot(ul, Xe);

            V3 aul = load3(Au[l], i) + (0.75 * zb) * (Xs + rXe);
            double abl = Ab[l][i] + 0.25 * zb * (chi[i] + chi[ie]);

            bool fe = g.free_edge(l, r, z, y);
            V3 aul_s = fe ? (-c_cs) * aul : V3{0, 0, 0};
            if (l > 0 && r == 0) { aul_s.x = 0.0; aul_s.y = 0.0; }
            store3(Au[l], i, aul_s);
            Ab[l][i] = fe ? (-c_cs) * abl : 0.0;

            if (do_force) {
                double dzb = dZ0_bar_e[eoff];
                V3 vl = load3(vu[l], i);
                V3 xs = load3(xv, i), xe = load3(xv, ie);
                V3 drXe = cross3(vl, rXe) + qrot(ul, xe);
                V3 daul = load3(dAu[l], i) + (0.75 * dzb) * (Xs + rXe) + (0.75 * zb) * (xs + drXe);
                double dabl = dAb[l][i] + 0.25 * dzb * (chi[i] + chi[ie]) + 0.25 * zb * (hv[i] + hv[ie]);
                store3(dAu[l], i, (-c_cs) * daul);
                dAb[l][i] = (-c_cs) * dabl;

                // Reverse VJP of t4 wrt q inside Z0(v):
                double wR = -c_cs * 0.75 * zb;
                add3_atomic(gX, i, wR * vl);
                add3_atomic(gX, ie, wR * qpull(ul, vl));
                V3 rvec = qrot(ul, wR * Xe);
                add3_atomic(gu[l], i, cross3(rvec, vl));
                double wN = -c_cs * 0.25 * zb * bt[l][i];
                atomicAdd(&gchi[i], wN);
                atomicAdd(&gchi[ie], wN);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Face reverse VJP pass: backprops Z_bar, G_bar, p_bar into gu, gb, gX, gchi
// ---------------------------------------------------------------------------
K k_vjp_faces(
    int nr, int nz, int ny,
    const double* u0, const double* u1, const double* u2,
    const double* X, const double* chi,
    const double* W0_all, const double* p_all,
    const double* G_bar, const double* p_bar, const double* Z_bar,
    double* gu0, double* gu1, double* gu2,
    double* gb0, double* gb1, double* gb2,
    double* gX, double* gchi
) {
    Grid g(nr, nz, ny);
    const double* uu[3] = {u0, u1, u2};
    double* gu[3] = {gu0, gu1, gu2};
    double* gb[3] = {gb0, gb1, gb2};
    const int J[3] = {1, 2, 0};
    const int KK[3] = {2, 0, 1};

    EACH(g.N) {
        int r, z, y; g.unpack(i, r, z, y);
        int coords[3] = {r, z, y};
        for (int f = 0; f < 3; f++) {
            int j = J[f], k = KK[f];
            if (coords[j] >= g.nlim(j) || coords[k] >= g.nlim(k)) continue;
            int foff = f * g.N + i;
            int sj = g.stride(j), sk = g.stride(k);
            int i00 = i, i10 = i + sj, i11 = i + sj + sk, i01 = i + sk;

            double zb = Z_bar[foff];
            double Pb = 3.0 * zb;
            double Mb = 0.5 * zb;

            if (f == 0 && r == 0) {
                double pb0 = 0.5 * Pb;
                atomicAdd(&gu[1][3 * i00 + 2], pb0);
                atomicAdd(&gu[1][3 * i01 + 2], -pb0);
                atomicAdd(&gu[2][3 * i10 + 2], pb0);
                atomicAdd(&gu[2][3 * i00 + 2], -pb0);
                Pb = 0.0;
            }

            double cavg = 0.25 * (chi[i00] + chi[i10] + chi[i11] + chi[i01]);
            double pf_bar = p_bar[foff] + Mb * cavg;
            double cbar = 0.25 * Mb * p_all[foff];
            atomicAdd(&gchi[i00], cbar);
            atomicAdd(&gchi[i10], cbar);
            atomicAdd(&gchi[i11], cbar);
            atomicAdd(&gchi[i01], cbar);

            atomicAdd(&gb[j][i00], pf_bar);
            atomicAdd(&gb[j][i01], -pf_bar);
            atomicAdd(&gb[k][i10], pf_bar);
            atomicAdd(&gb[k][i00], -pf_bar);

            Q4 uj0 = load4(uu[j], i00), uk0 = load4(uu[k], i00), uk1 = load4(uu[k], i10);
            Q4 W0 = load4(W0_all, foff);
            V3 G0 = {2.0 * W0.x, 2.0 * W0.y, 2.0 * W0.z};
            V3 G1 = qpull(uj0, G0);
            V3 G3 = qpull(uk0, G0);
            V3 G2 = qpull(uk1, G1);

            V3 X00 = load3(X, i00), X10 = load3(X, i10), X11 = load3(X, i11), X01 = load3(X, i01);
            add3_atomic(gX, i00, (0.125 * Pb) * G0);
            add3_atomic(gX, i10, (0.125 * Pb) * G1);
            add3_atomic(gX, i11, (0.125 * Pb) * G2);
            add3_atomic(gX, i01, (0.125 * Pb) * G3);

            V3 gb0v = load3(G_bar, 4 * foff + 0) + (0.125 * Pb) * X00;
            V3 gb1v = load3(G_bar, 4 * foff + 1) + (0.125 * Pb) * X10;
            V3 gb2v = load3(G_bar, 4 * foff + 2) + (0.125 * Pb) * X11;
            V3 gb3v = load3(G_bar, 4 * foff + 3) + (0.125 * Pb) * X01;

            // Backprop G2 = pull(uk1, G1):
            V3 r2 = qrot(uk1, gb2v);
            gb1v = gb1v + r2;
            add3_atomic(gu[k], i10, cross3(r2, G1));

            // Backprop G3 = pull(uk0, G0):
            V3 r3 = qrot(uk0, gb3v);
            gb0v = gb0v + r3;
            add3_atomic(gu[k], i00, cross3(r3, G0));

            // Backprop G1 = pull(uj0, G0):
            V3 r1 = qrot(uj0, gb1v);
            gb0v = gb0v + r1;
            add3_atomic(gu[j], i00, cross3(r1, G0));

            // Backprop G0 = 2 vec(W0):
            V3 cross_G = 0.5 * cross3(G0, gb0v);
            V3 Lbar = W0.w * gb0v + cross_G;
            V3 Rbar = (-W0.w) * gb0v + cross_G;
            add3_atomic(gu[j], i00, Lbar);
            add3_atomic(gu[k], i10, qpull(uj0, Lbar));
            add3_atomic(gu[j], i01, qpull(uk0, Rbar));
            add3_atomic(gu[k], i00, Rbar);
        }
    }
}

// ---------------------------------------------------------------------------
// 7. Assemble final F_CS = g - dA + v x A_SU2 (masked to free DOFs & axis)
// ---------------------------------------------------------------------------
K k_assemble_Fcs(
    int nr, int nz, int ny,
    const double* vu0, const double* vu1, const double* vu2,
    const double* Au0, const double* Au1, const double* Au2,
    const double* dAu0, const double* dAu1, const double* dAu2,
    const double* dAb0, const double* dAb1, const double* dAb2,
    double* gu0, double* gu1, double* gu2,
    double* gb0, double* gb1, double* gb2,
    double* gX, double* gchi
) {
    Grid g(nr, nz, ny);
    const double* vu[3] = {vu0, vu1, vu2};
    const double* Au[3] = {Au0, Au1, Au2};
    const double* dAu[3] = {dAu0, dAu1, dAu2};
    const double* dAb[3] = {dAb0, dAb1, dAb2};
    double* gu[3] = {gu0, gu1, gu2};
    double* gb[3] = {gb0, gb1, gb2};

    EACH(g.N) {
        int r, z, y; g.unpack(i, r, z, y);
        for (int l = 0; l < 3; l++) {
            bool fe = g.free_edge(l, r, z, y);
            if (fe) {
                V3 ful = load3(gu[l], i) - load3(dAu[l], i) + cross3(load3(vu[l], i), load3(Au[l], i));
                if (l > 0 && r == 0) { ful.x = 0.0; ful.y = 0.0; }
                store3(gu[l], i, ful);
                gb[l][i] = gb[l][i] - dAb[l][i];
            } else {
                store3(gu[l], i, V3{0, 0, 0});
                gb[l][i] = 0.0;
            }
        }
        bool fn = g.free_node(r, z, y) && (r > 0);
        if (!fn) {
            store3(gX, i, V3{0, 0, 0});
            gchi[i] = 0.0;
        }
    }
}

// ---------------------------------------------------------------------------
// 8. Exact nodal CS charge Q_h = K^T A + c_cs * int[d lam ^ Z + lam dZ]
// ---------------------------------------------------------------------------
K k_Q_nodal_edges(
    int nr, int nz, int ny,
    const double* u0, const double* u1, const double* u2,
    const double* Au0, const double* Au1, const double* Au2,
    const double* Ab0, const double* Ab1, const double* Ab2,
    double* Qxi, double* Qlam
) {
    Grid g(nr, nz, ny);
    const double* uu[3] = {u0, u1, u2};
    const double* Au[3] = {Au0, Au1, Au2};
    const double* Ab[3] = {Ab0, Ab1, Ab2};
    EACH(g.N) {
        int r, z, y; g.unpack(i, r, z, y);
        int coords[3] = {r, z, y};
        for (int l = 0; l < 3; l++) {
            if (coords[l] >= g.nlim(l)) continue;
            int ie = i + g.stride(l);
            V3 aul = load3(Au[l], i);
            add3_atomic(Qxi, i, (-1.0) * aul);
            add3_atomic(Qxi, ie, qpull(load4(uu[l], i), aul));
            atomicAdd(&Qlam[i], -Ab[l][i]);
            atomicAdd(&Qlam[ie], Ab[l][i]);
        }
    }
}

K k_Q_nodal_cells(int nr, int nz, int ny, double c_cs, const double* Z_all, double* Qlam) {
    Grid g(nr, nz, ny);
    int ncells = nr * nz * ny;
    EACH(ncells) {
        int cy = i % ny; int t = i / ny; int cz = t % nz; int cr = t / nz;
        int base = g.idx(cr, cz, cy);
        // dZ on cell:
        double dZ = (Z_all[0 * g.N + base + g.sr] - Z_all[0 * g.N + base])
                  + (Z_all[1 * g.N + base + g.sz] - Z_all[1 * g.N + base])
                  + (Z_all[2 * g.N + base + g.sy] - Z_all[2 * g.N + base]);
        double lam_c = 0.125 * c_cs * dZ;
        for (int c = 0; c < 8; c++) {
            int br = (c >> 2) & 1, bz = (c >> 1) & 1, by = c & 1;
            int bits[3] = {br, bz, by};
            int ic = base + br * g.sr + bz * g.sz + by * g.sy;
            atomicAdd(&Qlam[ic], lam_c);
            for (int l = 0; l < 3; l++) {
                int ie = base + (l == 0 ? 0 : br * g.sr) + (l == 1 ? 0 : bz * g.sz) + (l == 2 ? 0 : by * g.sy);
                int ifc = base + bits[l] * g.stride(l);
                double dl = 0.125 * c_cs * Z_all[l * g.N + ifc];
                atomicAdd(&Qlam[ie], -dl);
                atomicAdd(&Qlam[ie + g.stride(l)], dl);
            }
        }
    }
}

K k_mask_nodal(int nr, int nz, int ny, double* Qxi, double* Qlam) {
    Grid g(nr, nz, ny);
    EACH(g.N) {
        int r, z, y; g.unpack(i, r, z, y);
        if (!g.free_node(r, z, y)) {
            store3(Qxi, i, V3{0, 0, 0});
            Qlam[i] = 0.0;
        } else if (r == 0) {
            Qxi[3 * i] = 0.0;
            Qxi[3 * i + 1] = 0.0;
        }
    }
}

// ---------------------------------------------------------------------------
// 9. Exact gauge-invariant YM potential & force (adds into Fu, Fb, FX, Fchi)
// ---------------------------------------------------------------------------
K k_ym_force(
    int nr, int nz, int ny, double h, double dy, double kap,
    const double* a_node, const double* a_mid,
    const double* u0, const double* u1, const double* u2,
    const double* b0, const double* b1, const double* b2,
    const double* X, const double* chi,
    double* Fu0, double* Fu1, double* Fu2,
    double* Fb0, double* Fb1, double* Fb2,
    double* FX, double* Fchi, double* V_out
) {
    Grid g(nr, nz, ny);
    const double* uu[3] = {u0, u1, u2};
    const double* bb[3] = {b0, b1, b2};
    double* Fu[3] = {Fu0, Fu1, Fu2};
    double* Fb[3] = {Fb0, Fb1, Fb2};
    const int J[3] = {1, 2, 0};
    const int KK[3] = {2, 0, 1};
    double c0 = 2.0 * 3.14159265358979323846 * kap;

    EACH(g.N) {
        int r, z, y; g.unpack(i, r, z, y);
        int coords[3] = {r, z, y};
        double v_acc = 0.0;
        double rho_n = (r > 0) ? (r * h) : (h / 8.0);
        double rho_m = (r + 0.5) * h;

        // Base plaquettes:
        for (int f = 0; f < 3; f++) {
            int j = J[f], k = KK[f];
            if (coords[j] >= g.nlim(j) || coords[k] >= g.nlim(k)) continue;
            int sj = g.stride(j), sk = g.stride(k);
            int i00 = i, i10 = i + sj, i01 = i + sk;
            Q4 uj0 = load4(uu[j], i00), uj1 = load4(uu[j], i01);
            Q4 uk0 = load4(uu[k], i00), uk1 = load4(uu[k], i10);
            Q4 W0 = qmul(qmul(uj0, uk1), qinv(qmul(uk0, uj1)));
            V3 G0 = {2.0 * W0.x, 2.0 * W0.y, 2.0 * W0.z};
            double pf = bb[j][i00] + bb[k][i10] - bb[j][i01] - bb[k][i00];
            double wf = (f == 0) ? (c0 * rho_n * a_mid[y] / dy)
                      : ((f == 1) ? (c0 * rho_m * a_mid[y] / dy)
                                  : (c0 * rho_m * a_node[y] * (dy / (h * h))));
            v_acc += 0.5 * wf * (8.0 * (1.0 - W0.w) + pf * pf);
            V3 Lbar = (-wf) * G0;
            V3 Rbar = wf * G0;
            double pbar = -wf * pf;
            add3_atomic(Fu[j], i00, Lbar);
            add3_atomic(Fu[k], i10, qpull(uj0, Lbar));
            add3_atomic(Fu[j], i01, qpull(uk0, Rbar));
            add3_atomic(Fu[k], i00, Rbar);
            atomicAdd(&Fb[j][i00], pbar);
            atomicAdd(&Fb[j][i01], -pbar);
            atomicAdd(&Fb[k][i10], pbar);
            atomicAdd(&Fb[k][i00], -pbar);
        }

        // Angular faces (l, phi):
        for (int l = 0; l < 3; l++) {
            if (coords[l] >= g.nlim(l)) continue;
            int ie = i + g.stride(l);
            double wa = 0.0;
            if (l == 0) wa = c0 * (a_node[y] / rho_m) * dy;
            else if (l == 1 && r > 0) wa = c0 * (a_node[y] / (r * h)) * dy;
            else if (l == 2 && r > 0) wa = c0 * (a_mid[y] / (r * h)) * (h * h / dy);
            if (wa == 0.0) continue;
            Q4 ul = load4(uu[l], i);
            V3 Xs = load3(X, i), Xe = load3(X, ie);
            V3 rXe = qrot(ul, Xe);
            V3 DX = rXe - Xs;
            double dchi = chi[ie] - chi[i];
            v_acc += 0.5 * wa * (dot3(DX, DX) + dchi * dchi);
            V3 ybar = (-wa) * DX;
            add3_atomic(Fu[l], i, cross3(rXe, ybar));
            add3_atomic(FX, ie, qpull(ul, ybar));
            add3_atomic(FX, i, (-1.0) * ybar);
            double cbar = -wa * dchi;
            atomicAdd(&Fchi[ie], cbar);
            atomicAdd(&Fchi[i], -cbar);
        }
        V_out[i] = v_acc;
    }
}

// ---------------------------------------------------------------------------
// 10. Exact Wilson potential & force along y-lines (adds into Fu2)
// ---------------------------------------------------------------------------
K k_wilson_force(
    int nr, int nz, int ny, double h, double fm2,
    const double* u2, const double* Ustar,
    double* Fu2, double* V_out
) {
    Grid g(nr, nz, ny);
    int ncols = nr * (nz - 1);
    EACH(ncols) {
        int r = i / (nz - 1);
        int z = 1 + (i % (nz - 1));
        int base = g.idx(r, z, 0);
        // Forward scan H = L_{ny-1} ... L_0 where L_k = inv(u_2(k))
        Q4 H = {0, 0, 0, 1};
        for (int k = 0; k < ny; k++) {
            H = qmul(qinv(load4(u2, base + k)), H);
        }
        Q4 Us = load4(Ustar, r * g.nz1 + z);
        Q4 U = qmul(Us, H);
        double area = 2.0 * 3.14159265358979323846 * ((r > 0) ? (r * h) : (h / 8.0)) * h * h;
        V_out[i] = area * fm2 * (1.0 - U.w);
        V3 Uvec = {U.x, U.y, U.z};
        // Second scan: H_k = L_{k-1} ... L_0
        Q4 Hk = {0, 0, 0, 1};
        for (int k = 0; k < ny; k++) {
            V3 fwk = (0.5 * area * fm2) * qrot(Hk, Uvec);
            if (r == 0) { fwk.x = 0.0; fwk.y = 0.0; }
            add3_atomic(Fu2, base + k, fwk);
            Hk = qmul(qinv(load4(u2, base + k)), Hk);
        }
    }
}

// Mask total force (YM + CS + Wilson) to free DOFs & axis:
K k_mask_force(
    int nr, int nz, int ny,
    double* Fu0, double* Fu1, double* Fu2,
    double* Fb0, double* Fb1, double* Fb2,
    double* FX, double* Fchi
) {
    Grid g(nr, nz, ny);
    double* Fu[3] = {Fu0, Fu1, Fu2};
    double* Fb[3] = {Fb0, Fb1, Fb2};
    EACH(g.N) {
        int r, z, y; g.unpack(i, r, z, y);
        for (int l = 0; l < 3; l++) {
            if (!g.free_edge(l, r, z, y)) {
                store3(Fu[l], i, V3{0, 0, 0});
                Fb[l][i] = 0.0;
            } else if (l > 0 && r == 0) {
                Fu[l][3 * i] = 0.0;
                Fu[l][3 * i + 1] = 0.0;
            }
        }
        if (!(g.free_node(r, z, y) && r > 0)) {
            store3(FX, i, V3{0, 0, 0});
            Fchi[i] = 0.0;
        }
    }
}

// ---------------------------------------------------------------------------
// 11. Exact kinetic mass matrix M_v, Gauss residual G_h = -K^T M_v v - Q_h,
//     SPD elliptic operator L = K^T M_v K, covariant Thomas y-line preconditioner,
//     projection v <- v + K mu, kinetic energy T, and RKMK4 stage update!
// ---------------------------------------------------------------------------
FN double mass_edge(int l, int r, int y, double h, double dy, double c0, const double* a_node, const double* a_mid) {
    double rho_n = (r > 0) ? (r * h) : (h / 8.0);
    if (l == 0) return c0 * ((r + 0.5) * h) * a_node[y] * dy;
    if (l == 1) return c0 * rho_n * a_node[y] * dy;
    return c0 * rho_n * a_mid[y] * (h * h / dy);
}
FN double mass_site(int r, int y, double h, double dy, double c0, const double* a_node) {
    return (r > 0) ? (c0 * (h * dy * a_node[y]) / (double)r) : 0.0;
}

// Compute G_h = -K^T (M_v v) - Q_h on all free nodes (zero on fixed boundaries, T3-only on axis)
K k_gauss_resid(
    int nr, int nz, int ny, double h, double dy, double kap,
    const double* a_node, const double* a_mid,
    const double* u0, const double* u1, const double* u2, const double* X,
    const double* vu0, const double* vu1, const double* vu2,
    const double* bt0, const double* bt1, const double* bt2,
    const double* xv, const double* Qxi, const double* Qlam,
    double* Rxi, double* Rlam
) {
    Grid g(nr, nz, ny);
    const double* uu[3] = {u0, u1, u2};
    const double* vu[3] = {vu0, vu1, vu2};
    const double* bt[3] = {bt0, bt1, bt2};
    double c0 = 2.0 * 3.14159265358979323846 * kap;
    EACH(g.N) {
        int r, z, y; g.unpack(i, r, z, y);
        if (!g.free_node(r, z, y)) {
            store3(Rxi, i, V3{0, 0, 0});
            Rlam[i] = 0.0;
            continue;
        }
        int coords[3] = {r, z, y};
        V3 rx = {0, 0, 0};
        double rl = 0.0;
        for (int l = 0; l < 3; l++) {
            int sl = g.stride(l);
            // Outgoing edge starting at i: -K^T has +M_v * v_out
            if (coords[l] < g.nlim(l) && g.free_edge(l, r, z, y)) {
                double mv = mass_edge(l, r, y, h, dy, c0, a_node, a_mid);
                rx = rx + mv * load3(vu[l], i);
                rl += mv * bt[l][i];
            }
            // Incoming edge ending at i (starts at i - sl): -K^T has -M_v * pull(u_in, v_in)
            if (coords[l] > 0) {
                int rp = r - (l == 0), zp = z - (l == 1), yp = y - (l == 2);
                if (g.free_edge(l, rp, zp, yp)) {
                    int ip = i - sl;
                    double mv = mass_edge(l, rp, yp, h, dy, c0, a_node, a_mid);
                    rx = rx - mv * qpull(load4(uu[l], ip), load3(vu[l], ip));
                    rl -= mv * bt[l][ip];
                }
            }
        }
        if (r > 0) {
            double mx = mass_site(r, y, h, dy, c0, a_node);
            // -K^T (M_X x) = -M_X (x x X) = +M_X (X x x)
            rx = rx + mx * cross3(load3(X, i), load3(xv, i));
        }
        rx = rx - load3(Qxi, i);
        rl = rl - Qlam[i];
        if (r == 0) { rx.x = 0.0; rx.y = 0.0; }
        store3(Rxi, i, rx);
        Rlam[i] = rl;
    }
}

// SPD elliptic matvec: out = (K^T M_v K) mu
K k_elliptic_A(
    int nr, int nz, int ny, double h, double dy, double kap,
    const double* a_node, const double* a_mid,
    const double* u0, const double* u1, const double* u2, const double* X,
    const double* mxi, const double* mlam,
    double* Oxi, double* Olam
) {
    Grid g(nr, nz, ny);
    const double* uu[3] = {u0, u1, u2};
    double c0 = 2.0 * 3.14159265358979323846 * kap;
    EACH(g.N) {
        int r, z, y; g.unpack(i, r, z, y);
        if (!g.free_node(r, z, y)) {
            store3(Oxi, i, V3{0, 0, 0});
            Olam[i] = 0.0;
            continue;
        }
        int coords[3] = {r, z, y};
        V3 xi_i = load3(mxi, i);
        double lm_i = mlam[i];
        V3 ox = {0, 0, 0};
        double ol = 0.0;
        for (int l = 0; l < 3; l++) {
            int sl = g.stride(l);
            // Outgoing edge i -> i+sl: K = rot(u, xi_e) - xi_i; K^T contributes -M_v * K = M_v*(xi_i - rot(u, xi_e))
            if (coords[l] < g.nlim(l) && g.free_edge(l, r, z, y)) {
                double mv = mass_edge(l, r, y, h, dy, c0, a_node, a_mid);
                V3 xi_e = load3(mxi, i + sl);
                ox = ox + mv * (xi_i - qrot(load4(uu[l], i), xi_e));
                ol += mv * (lm_i - mlam[i + sl]);
            }
            // Incoming edge i-sl -> i: K^T contributes +M_v * pull(u_in, rot(u_in, xi_i) - xi_p) = M_v*(xi_i - pull(u_in, xi_p))
            if (coords[l] > 0) {
                int rp = r - (l == 0), zp = z - (l == 1), yp = y - (l == 2);
                if (g.free_edge(l, rp, zp, yp)) {
                    int ip = i - sl;
                    double mv = mass_edge(l, rp, yp, h, dy, c0, a_node, a_mid);
                    V3 xi_p = load3(mxi, ip);
                    ox = ox + mv * (xi_i - qpull(load4(uu[l], ip), xi_p));
                    ol += mv * (lm_i - mlam[ip]);
                }
            }
        }
        if (r > 0) {
            double mx = mass_site(r, y, h, dy, c0, a_node);
            V3 Xi = load3(X, i);
            // K^T M_X (X x xi) = M_X ((X x xi) x X)
            ox = ox + mx * cross3(cross3(Xi, xi_i), Xi);
        }
        if (r == 0) { ox.x = 0.0; ox.y = 0.0; }
        store3(Oxi, i, ox);
        Olam[i] = ol;
    }
}

// SPD block-Jacobi covariant Thomas y-line preconditioner (contiguous stride=1 along y!)
K k_line_precond(
    int nr, int nz, int ny, double h, double dy, double kap,
    const double* a_node, const double* a_mid,
    const double* u2, const double* X,
    const double* rxi, const double* rlam,
    double* zxi, double* zlam,
    double* invD_xi, double* invD_lam
) {
    Grid g(nr, nz, ny);
    double c0 = 2.0 * 3.14159265358979323846 * kap;
    int ncols = (nr + 1) * (nz + 1);
    EACH(ncols) {
        int r = i / g.nz1;
        int z = i % g.nz1;
        int base = g.idx(r, z, 0);
        store3(zxi, base, V3{0, 0, 0});
        store3(zxi, base + ny, V3{0, 0, 0});
        zlam[base] = 0.0; zlam[base + ny] = 0.0;
        if (r == nr || z == 0 || z == nz) {
            for (int y = 1; y < ny; y++) {
                store3(zxi, base + y, V3{0, 0, 0});
                zlam[base + y] = 0.0;
            }
            continue;
        }
        double last_x = 0.0, last_l = 0.0;
        V3 prev_x = {0, 0, 0};
        double prev_l = 0.0;
        for (int y = 1; y < ny; y++) {
            int n = base + y;
            double m_r_out = mass_edge(0, r, y, h, dy, c0, a_node, a_mid);
            double m_r_in  = (r > 0) ? mass_edge(0, r - 1, y, h, dy, c0, a_node, a_mid) : 0.0;
            double m_z_both = 2.0 * mass_edge(1, r, y, h, dy, c0, a_node, a_mid);
            double lower = mass_edge(2, r, y - 1, h, dy, c0, a_node, a_mid);
            double upper = mass_edge(2, r, y, h, dy, c0, a_node, a_mid);
            double diag_l = m_r_out + m_r_in + m_z_both + lower + upper;
            double mx = mass_site(r, y, h, dy, c0, a_node);
            V3 Xn = load3(X, n);
            double diag_x = diag_l + mx * dot3(Xn, Xn);

            last_l = 1.0 / (diag_l - lower * lower * last_l);
            invD_lam[n] = last_l;
            prev_l = last_l * (rlam[n] + lower * prev_l);
            zlam[n] = prev_l;

            last_x = 1.0 / (diag_x - lower * lower * last_x);
            invD_xi[n] = last_x;
            V3 rxn = load3(rxi, n);
            if (r == 0) { rxn.x = 0.0; rxn.y = 0.0; }
            prev_x = last_x * (rxn + lower * qpull(load4(u2, n - 1), prev_x));
            if (r == 0) { prev_x.x = 0.0; prev_x.y = 0.0; }
            store3(zxi, n, prev_x);
        }
        prev_x = {0, 0, 0};
        prev_l = 0.0;
        for (int y = ny - 1; y >= 1; y--) {
            int n = base + y;
            double upper = mass_edge(2, r, y, h, dy, c0, a_node, a_mid);
            prev_l = zlam[n] + (upper * invD_lam[n]) * prev_l;
            zlam[n] = prev_l;
            prev_x = load3(zxi, n) + (upper * invD_xi[n]) * qrot(load4(u2, n), prev_x);
            if (r == 0) { prev_x.x = 0.0; prev_x.y = 0.0; }
            store3(zxi, n, prev_x);
        }
    }
}

// Project integrated velocities: v <- v + K(mu)
K k_project_vel(
    int nr, int nz, int ny,
    const double* u0, const double* u1, const double* u2, const double* X,
    const double* mxi, const double* mlam,
    double* vu0, double* vu1, double* vu2,
    double* bt0, double* bt1, double* bt2,
    double* xv
) {
    Grid g(nr, nz, ny);
    const double* uu[3] = {u0, u1, u2};
    double* vu[3] = {vu0, vu1, vu2};
    double* bt[3] = {bt0, bt1, bt2};
    EACH(g.N) {
        int r, z, y; g.unpack(i, r, z, y);
        V3 xi_s = load3(mxi, i);
        double lm_s = mlam[i];
        for (int l = 0; l < 3; l++) {
            if (!g.free_edge(l, r, z, y)) continue;
            int ie = i + g.stride(l);
            V3 dv = qrot(load4(uu[l], i), load3(mxi, ie)) - xi_s;
            if (l > 0 && r == 0) { dv.x = 0.0; dv.y = 0.0; }
            store3(vu[l], i, load3(vu[l], i) + dv);
            bt[l][i] += (mlam[ie] - lm_s);
        }
        if (g.free_node(r, z, y) && r > 0) {
            store3(xv, i, load3(xv, i) + cross3(load3(X, i), xi_s));
        }
    }
}

// Compute kinetic energy T = 0.5 * sum(M_v |v|^2)
K k_kinetic_energy(
    int nr, int nz, int ny, double h, double dy, double kap,
    const double* a_node, const double* a_mid,
    const double* vu0, const double* vu1, const double* vu2,
    const double* bt0, const double* bt1, const double* bt2,
    const double* xv, const double* hv,
    double* T_out
) {
    Grid g(nr, nz, ny);
    const double* vu[3] = {vu0, vu1, vu2};
    const double* bt[3] = {bt0, bt1, bt2};
    double c0 = 2.0 * 3.14159265358979323846 * kap;
    EACH(g.N) {
        int r, z, y; g.unpack(i, r, z, y);
        double t = 0.0;
        for (int l = 0; l < 3; l++) {
            if (!g.free_edge(l, r, z, y)) continue;
            double mv = mass_edge(l, r, y, h, dy, c0, a_node, a_mid);
            V3 v = load3(vu[l], i);
            double b = bt[l][i];
            t += 0.5 * mv * (dot3(v, v) + b * b);
        }
        if (g.free_node(r, z, y) && r > 0) {
            double mx = mass_site(r, y, h, dy, c0, a_node);
            V3 x = load3(xv, i);
            double h_ = hv[i];
            t += 0.5 * mx * (dot3(x, x) + h_ * h_);
        }
        T_out[i] = t;
    }
}

// 4th-order Lie-group Munthe-Kaas RK4 stage update (integrated cochains + unwrapped axis a3!)
K k_rkmk4_stage(
    int nr, int nz, int ny, int stage, double dt, double h, double dy, double kap,
    const double* a_node, const double* a_mid,
    // Base state & vel (read stages 0..2, overwritten at stage 3)
    double* bu0, double* bu1, double* bu2,
    double* bb0, double* bb1, double* bb2,
    double* bX, double* bchi, double* ba3_z, double* ba3_y,
    double* bvu0, double* bvu1, double* bvu2,
    double* bbt0, double* bbt1, double* bbt2,
    double* bxv, double* bhv,
    // Stage temp state & vel (written stages 0..2)
    double* tu0, double* tu1, double* tu2,
    double* tb0, double* tb1, double* tb2,
    double* tX, double* tchi, double* ta3_z, double* ta3_y,
    double* tvu0, double* tvu1, double* tvu2,
    double* tbt0, double* tbt1, double* tbt2,
    double* txv, double* thv,
    // Current stage Lie-algebra displacement o (for dexp_inv) & stage velocities (input from temp/base)
    double* ou0, double* ou1, double* ou2,
    const double* svu0, const double* svu1, const double* svu2,
    const double* sbt0, const double* sbt1, const double* sbt2,
    const double* sxv, const double* shv,
    // Total forces F = F_CS + F_YM + F_Wilson (input)
    const double* Fu0, const double* Fu1, const double* Fu2,
    const double* Fb0, const double* Fb1, const double* Fb2,
    const double* FX, const double* Fchi,
    // RK4 accumulators (read/updated stages 0..3)
    double* au0, double* au1, double* au2,
    double* ab0, double* ab1, double* ab2,
    double* aX, double* achi,
    double* avu0, double* avu1, double* avu2,
    double* abt0, double* abt1, double* abt2,
    double* axv, double* ahv
) {
    Grid g(nr, nz, ny);
    double c0 = 2.0 * 3.14159265358979323846 * kap;
    double w = (stage == 1 || stage == 2) ? (dt / 3.0) : (dt / 6.0);
    double c_step = (stage < 2) ? (0.5 * dt) : dt;

    double* bu[3] = {bu0, bu1, bu2}; double* bb[3] = {bb0, bb1, bb2};
    double* bvu[3] = {bvu0, bvu1, bvu2}; double* bbt[3] = {bbt0, bbt1, bbt2};
    double* tu[3] = {tu0, tu1, tu2}; double* tb[3] = {tb0, tb1, tb2};
    double* tvu[3] = {tvu0, tvu1, tvu2}; double* tbt[3] = {tbt0, tbt1, tbt2};
    double* ou[3] = {ou0, ou1, ou2};
    const double* svu[3] = {svu0, svu1, svu2}; const double* sbt[3] = {sbt0, sbt1, sbt2};
    const double* Fu[3] = {Fu0, Fu1, Fu2}; const double* Fb[3] = {Fb0, Fb1, Fb2};
    double* au[3] = {au0, au1, au2}; double* ab[3] = {ab0, ab1, ab2};
    double* avu[3] = {avu0, avu1, avu2}; double* abt[3] = {abt0, abt1, abt2};

    EACH(g.N) {
        int r, z, y; g.unpack(i, r, z, y);
        for (int l = 0; l < 3; l++) {
            if (!g.free_edge(l, r, z, y)) continue;
            double inv_m = 1.0 / mass_edge(l, r, y, h, dy, c0, a_node, a_mid);
            V3 o_cur = (stage > 0) ? load3(ou[l], i) : V3{0, 0, 0};
            V3 dq = dexp_inv(o_cur, load3(svu[l], i));
            double db = sbt[l][i];
            V3 dv = inv_m * load3(Fu[l], i);
            double dbt = inv_m * Fb[l][i];

            V3 acc_q = (stage > 0) ? (load3(au[l], i) + w * dq) : (w * dq);
            double acc_b = (stage > 0) ? (ab[l][i] + w * db) : (w * db);
            V3 acc_v = (stage > 0) ? (load3(avu[l], i) + w * dv) : (w * dv);
            double acc_bt = (stage > 0) ? (abt[l][i] + w * dbt) : (w * dbt);

            V3 inc_q = (stage == 3) ? acc_q : (c_step * dq);
            double inc_b = (stage == 3) ? acc_b : (c_step * db);
            V3 inc_v = (stage == 3) ? acc_v : (c_step * dv);
            double inc_bt = (stage == 3) ? acc_bt : (c_step * dbt);

            if (l > 0 && r == 0) { inc_q.x = 0.0; inc_q.y = 0.0; inc_v.x = 0.0; inc_v.y = 0.0; }
            Q4 u_new = qmul(qexpg(inc_q), load4(bu[l], i));
            double b_new = bb[l][i] + inc_b;
            V3 v_new = load3(bvu[l], i) + inc_v;
            double bt_new = bbt[l][i] + inc_bt;

            if (stage < 3) {
                store4(tu[l], i, u_new); tb[l][i] = b_new;
                store3(tvu[l], i, v_new); tbt[l][i] = bt_new;
                store3(au[l], i, acc_q); ab[l][i] = acc_b;
                store3(avu[l], i, acc_v); abt[l][i] = acc_bt;
                store3(ou[l], i, inc_q);
                if (r == 0 && l == 1 && z < nz) ta3_z[z * g.ny1 + y] = ba3_z[z * g.ny1 + y] + inc_q.z;
                if (r == 0 && l == 2 && y < ny) ta3_y[z * ny + y] = ba3_y[z * ny + y] + inc_q.z;
            } else {
                store4(bu[l], i, u_new); bb[l][i] = b_new;
                store3(bvu[l], i, v_new); bbt[l][i] = bt_new;
                store3(ou[l], i, V3{0, 0, 0});
                if (r == 0 && l == 1 && z < nz) {
                    double a_new = ba3_z[z * g.ny1 + y] + inc_q.z;
                    ba3_z[z * g.ny1 + y] = a_new;
                    store4(bu[1], i, qexpg(V3{0.0, 0.0, a_new}));
                }
                if (r == 0 && l == 2 && y < ny) {
                    double a_new = ba3_y[z * ny + y] + inc_q.z;
                    ba3_y[z * ny + y] = a_new;
                    store4(bu[2], i, qexpg(V3{0.0, 0.0, a_new}));
                }
            }
        }
        if (g.free_node(r, z, y) && r > 0) {
            double inv_mx = 1.0 / mass_site(r, y, h, dy, c0, a_node);
            V3 dX = load3(sxv, i);
            double dchi = shv[i];
            V3 dxv = inv_mx * load3(FX, i);
            double dhv = inv_mx * Fchi[i];

            V3 acc_X = (stage > 0) ? (load3(aX, i) + w * dX) : (w * dX);
            double acc_c = (stage > 0) ? (achi[i] + w * dchi) : (w * dchi);
            V3 acc_xv = (stage > 0) ? (load3(axv, i) + w * dxv) : (w * dxv);
            double acc_hv = (stage > 0) ? (ahv[i] + w * dhv) : (w * dhv);

            V3 inc_X = (stage == 3) ? acc_X : (c_step * dX);
            double inc_c = (stage == 3) ? acc_c : (c_step * dchi);
            V3 inc_xv = (stage == 3) ? acc_xv : (c_step * dxv);
            double inc_hv = (stage == 3) ? acc_hv : (c_step * dhv);

            if (stage < 3) {
                store3(tX, i, load3(bX, i) + inc_X); tchi[i] = bchi[i] + inc_c;
                store3(txv, i, load3(bxv, i) + inc_xv); thv[i] = bhv[i] + inc_hv;
                store3(aX, i, acc_X); achi[i] = acc_c;
                store3(axv, i, acc_xv); ahv[i] = acc_hv;
            } else {
                store3(bX, i, load3(bX, i) + inc_X); bchi[i] = bchi[i] + inc_c;
                store3(bxv, i, load3(bxv, i) + inc_xv); bhv[i] = bhv[i] + inc_hv;
            }
        }
    }
}
