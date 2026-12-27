// Clean-room independent 5D U(2) YM + CS + Wilson-mass GPU kernels for M13.4.2 G6.
// Written 100% from scratch using explicit 2x2 complex SU(2) matrix algebra,
// Wilson magnetic energy 4*(1 - 0.5 Re tr U_plaq), sine-plaquette CS curvature
// G = (U^dag - U)/(2i), unwrapped axis pullback P_h|_{rho=0} = 0.5 d_h a^3,
// exact variational dual-shell flux P_var, y-line Thomas PCG Gauss projection,
// Symanzik clover Q_FF, and parallel-transported shell-band KK field extraction.
//
// Indexing convention: shape (Nr+1, Ny+1, Nz+1) with z (j) fastest-varying for
// 100% coalesced warp memory access in both 3D stencils and y-line sweeps:
//   idx(i, j, k) = (i * (Ny + 1) + k) * (Nz + 1) + j

extern "C" {

// ============================================================================
// Explicit 2x2 complex SU(2) matrix & 3-vector su(2) algebra helpers
// ============================================================================
struct Vec3 {
    double x, y, z;
};

struct SU2 {
    // Represents 2x2 complex matrix [[a, b], [-conj(b), conj(a)]]
    // where a = ar + i*ai, b = br + i*bi, |a|^2 + |b|^2 = 1.
    double ar, ai, br, bi;
};

__device__ __forceinline__ Vec3 v3(double x, double y, double z) {
    Vec3 r = {x, y, z}; return r;
}
__device__ __forceinline__ Vec3 vadd(Vec3 a, Vec3 b) {
    return v3(a.x + b.x, a.y + b.y, a.z + b.z);
}
__device__ __forceinline__ Vec3 vsub(Vec3 a, Vec3 b) {
    return v3(a.x - b.x, a.y - b.y, a.z - b.z);
}
__device__ __forceinline__ Vec3 vscale(double s, Vec3 a) {
    return v3(s * a.x, s * a.y, s * a.z);
}
__device__ __forceinline__ double vdot(Vec3 a, Vec3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
__device__ __forceinline__ Vec3 vcross(Vec3 a, Vec3 b) {
    return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}

__device__ __forceinline__ SU2 su2_id() {
    SU2 u = {1.0, 0.0, 0.0, 0.0}; return u;
}
__device__ __forceinline__ SU2 su2_dag(SU2 u) {
    SU2 r = {u.ar, -u.ai, -u.br, -u.bi}; return r;
}
__device__ __forceinline__ SU2 su2_mul(SU2 u, SU2 v) {
    // Explicit 2x2 complex matrix product [[ua, ub], [-ub*, ua*]] * [[va, vb], [-vb*, va*]]
    // c00 = ua*va - ub*vb*,  c01 = ua*vb + ub*va*
    SU2 r;
    r.ar = (u.ar * v.ar - u.ai * v.ai) - (u.br * v.br + u.bi * v.bi);
    r.ai = (u.ar * v.ai + u.ai * v.ar) - (u.bi * v.br - u.br * v.bi);
    r.br = (u.ar * v.br - u.ai * v.bi) + (u.br * v.ar + u.bi * v.ai);
    r.bi = (u.ar * v.bi + u.ai * v.br) + (u.bi * v.ar - u.br * v.ai);
    return r;
}
__device__ __forceinline__ SU2 su2_renorm(SU2 u) {
    double n2 = u.ar * u.ar + u.ai * u.ai + u.br * u.br + u.bi * u.bi;
    double inv = rsqrt(n2);
    SU2 r = {u.ar * inv, u.ai * inv, u.br * inv, u.bi * inv};
    return r;
}
__device__ __forceinline__ SU2 su2_exp(Vec3 th) {
    // Exact Rodrigues exponential exp(-i th . T) = cos(|th|/2) I - i sin(|th|/2) (th_hat . sigma)
    double n2 = vdot(th, th);
    double c, s_over;
    if (n2 > 1e-10) {
        double n = sqrt(n2);
        double half = 0.5 * n;
        c = cos(half);
        s_over = sin(half) / n;
    } else {
        c = 1.0 - n2 * (1.0 / 8.0) + n2 * n2 * (1.0 / 384.0);
        s_over = 0.5 - n2 * (1.0 / 48.0) + n2 * n2 * (1.0 / 3840.0);
    }
    SU2 r = {c, -s_over * th.z, -s_over * th.y, -s_over * th.x};
    return r;
}
__device__ __forceinline__ Vec3 su2_G(SU2 u) {
    // Traceless Hermitian sine-plaquette curvature G = (U^dag - U) / (2i) = g^a T_a
    return v3(-2.0 * u.bi, -2.0 * u.br, -2.0 * u.ai);
}
__device__ __forceinline__ Vec3 su2_log(SU2 u) {
    // Exact su(2) log: U = exp(-i th . T) => th = (theta / sin(theta/2)) * (-bi, -br, -ai) * 2
    Vec3 g = su2_G(u); // = 2 sin(th/2) n_hat
    double s_half = 0.5 * sqrt(vdot(g, g));
    double c_half = u.ar;
    if (c_half < 0.0) {
        // Choose principal branch closest to identity when needed (continuity for small plaquettes)
        double th = 2.0 * atan2(s_half, c_half);
        double fac = (s_half > 1e-12) ? (th / (2.0 * s_half)) : 1.0;
        return vscale(fac, g);
    }
    double fac;
    if (s_half > 1e-6) {
        double th = 2.0 * atan2(s_half, c_half);
        fac = th / (2.0 * s_half);
    } else {
        double s2 = s_half * s_half;
        fac = 1.0 + s2 * (1.0 / 6.0) + s2 * s2 * (3.0 / 40.0);
    }
    return vscale(fac, g);
}
__device__ __forceinline__ Vec3 su2_adj(SU2 u, Vec3 v) {
    // Explicit 2x2 complex matrix conjugation M = U (v . T) U^dag, returning 2 Re tr(M T_a).
    // V = 0.5 * [[vz, vx - i*vy], [vx + i*vy, -vz]]
    // Compute W = U * (2 V) = [[ua, ub], [-ub*, ua*]] * [[vz, vx - i*vy], [vx + i*vy, -vz]]
    double w00r = u.ar * v.z + u.br * v.x - u.bi * v.y;
    double w00i = u.ai * v.z + u.br * v.y + u.bi * v.x;
    double w01r = u.ar * v.x + u.ai * v.y - u.br * v.z;
    double w01i = -u.ar * v.y + u.ai * v.x - u.bi * v.z;
    // Now M_top_row = [w00, w01] * [[ua*, -ub], [ub*, ua]]
    // m00 = w00 * ua* + w01 * ub*  (purely real = out.z)
    double out_z = (w00r * u.ar + w00i * u.ai) + (w01r * u.br + w01i * u.bi);
    // m01 = -w00 * ub + w01 * ua   (= out.x - i * out.y)
    double m01r = -(w00r * u.br - w00i * u.bi) + (w01r * u.ar - w01i * u.ai);
    double m01i = -(w00r * u.bi + w00i * u.br) + (w01r * u.ai + w01i * u.ar);
    return v3(m01r, -m01i, out_z);
}
__device__ __forceinline__ Vec3 su2_adj_dag(SU2 u, Vec3 v) {
    return su2_adj(su2_dag(u), v);
}
__device__ __forceinline__ Vec3 d_left_trWG(Vec3 W, SU2 P) {
    // d/d(eta) [ tr(W G(e^{-i eta.T} P)) ] = 0.5 * (p0 W + p x W), p0 = P.ar, p = 0.5 G(P)
    Vec3 p = v3(-P.bi, -P.br, -P.ai);
    return vscale(0.5, vadd(vscale(P.ar, W), vcross(p, W)));
}
__device__ __forceinline__ Vec3 d_right_trWG(Vec3 W, SU2 P) {
    // d/d(eta) [ tr(W G(P e^{+i eta.T})) ] = -0.5 * (p0 W - p x W)
    Vec3 p = v3(-P.bi, -P.br, -P.ai);
    return vscale(-0.5, vsub(vscale(P.ar, W), vcross(p, W)));
}

// Array load/store helpers (SoA layout: (comp, NV))
__device__ __forceinline__ int gidx(int i, int j, int k, int N1, int N2) {
    return (i * N2 + k) * N1 + j;
}
__device__ __forceinline__ SU2 load_su2(const double* ptr, int id, int NV) {
    SU2 u;
    u.ar = ptr[id];
    u.ai = ptr[id + NV];
    u.br = ptr[id + 2 * NV];
    u.bi = ptr[id + 3 * NV];
    return u;
}
__device__ __forceinline__ void store_su2(double* ptr, int id, int NV, SU2 u) {
    ptr[id] = u.ar;
    ptr[id + NV] = u.ai;
    ptr[id + 2 * NV] = u.br;
    ptr[id + 3 * NV] = u.bi;
}
__device__ __forceinline__ Vec3 load_v3(const double* ptr, int id, int NV) {
    return v3(ptr[id], ptr[id + NV], ptr[id + 2 * NV]);
}
__device__ __forceinline__ void store_v3(double* ptr, int id, int NV, Vec3 v) {
    ptr[id] = v.x;
    ptr[id + NV] = v.y;
    ptr[id + 2 * NV] = v.z;
}
__device__ __forceinline__ void atomic_add_v3(double* ptr, int id, int NV, Vec3 v) {
    atomicAdd(&ptr[id], v.x);
    atomicAdd(&ptr[id + NV], v.y);
    atomicAdd(&ptr[id + 2 * NV], v.z);
}

// Compute 4 corner plaquettes of a face (Ua, Ub, Ua_b, Ub_a)
__device__ __forceinline__ void face_P4(
    SU2 Ua, SU2 Ub, SU2 Ua_b, SU2 Ub_a,
    SU2& P00, SU2& P10, SU2& P11, SU2& P01
) {
    P00 = su2_mul(su2_mul(Ua, Ub_a), su2_mul(su2_dag(Ua_b), su2_dag(Ub)));
    P10 = su2_mul(su2_dag(Ua), su2_mul(P00, Ua));
    P01 = su2_mul(su2_dag(Ub), su2_mul(P00, Ub));
    P11 = su2_mul(su2_dag(Ub_a), su2_mul(P10, Ub_a));
}

// Compute exact time derivative of 4 corner curvatures G^{(c)}
__device__ __forceinline__ void dG_face_4(
    SU2 P00, SU2 P10, SU2 Ua, SU2 Ub, SU2 Ub_a,
    Vec3 Ea, Vec3 Eb, Vec3 Ea_b, Vec3 Eb_a,
    Vec3& dG00, Vec3& dG10, Vec3& dG11, Vec3& dG01
) {
    Vec3 EL00 = vadd(Ea, su2_adj(Ua, Eb_a));
    Vec3 ER00 = vadd(Eb, su2_adj(Ub, Ea_b));
    Vec3 p = v3(-P00.bi, -P00.br, -P00.ai);
    dG00 = vsub(vscale(P00.ar, vsub(EL00, ER00)), vcross(p, vadd(EL00, ER00)));
    Vec3 G00 = vscale(2.0, p);
    dG10 = su2_adj_dag(Ua, vsub(dG00, vcross(Ea, G00)));
    dG01 = su2_adj_dag(Ub, vsub(dG00, vcross(Eb, G00)));
    Vec3 G10 = su2_G(P10);
    dG11 = su2_adj_dag(Ub_a, vsub(dG10, vcross(Eb_a, G10)));
}

// Backpropagate 4-corner face vector weights W00, W10, W11, W01 to 4 edges
__device__ __forceinline__ void backprop_face_4(
    Vec3 W00, Vec3 W10, Vec3 W11, Vec3 W01,
    SU2 P00, SU2 P10, SU2 P01,
    SU2 Ua, SU2 Ub, SU2 Ua_b, SU2 Ub_a,
    Vec3& ga, Vec3& gb, Vec3& ga_b, Vec3& gb_a
) {
    // Corner 00
    ga   = d_left_trWG(W00, P00);
    gb   = d_right_trWG(W00, P00);
    gb_a = d_left_trWG(su2_adj_dag(Ua, W00), P10);
    ga_b = d_right_trWG(su2_adj_dag(Ub, W00), P01);
    // Corner 10
    Vec3 W10_a = su2_adj(Ua, W10);
    Vec3 dr10 = d_right_trWG(W10_a, P00);
    gb_a = vadd(gb_a, d_left_trWG(W10, P10));
    ga   = vsub(ga, dr10);
    gb   = vadd(gb, dr10);
    ga_b = vadd(ga_b, d_right_trWG(su2_adj_dag(Ub, W10_a), P01));
    // Corner 01
    Vec3 W01_b = su2_adj(Ub, W01);
    Vec3 dl01 = d_left_trWG(W01_b, P00);
    ga_b = vadd(ga_b, d_right_trWG(W01, P01));
    gb   = vsub(gb, dl01);
    ga   = vadd(ga, dl01);
    gb_a = vadd(gb_a, d_left_trWG(su2_adj_dag(Ua, W01_b), P10));
    // Corner 11
    Vec3 W11_ab = su2_adj(su2_mul(Ua, Ub_a), W11);
    Vec3 dr11 = d_right_trWG(W11_ab, P00);
    ga_b = vsub(ga_b, d_left_trWG(su2_adj(Ua_b, W11), P01));
    gb   = vadd(gb, dr11);
    ga   = vsub(ga, dr11);
    gb_a = vsub(gb_a, d_right_trWG(su2_adj(Ub_a, W11), P10));
}

// ============================================================================
// KERNEL 1: Face cochains (Ps, p_s) + YM plaquette & curl static forces + V_YM_plaq
// ============================================================================
__global__ void k_ym_plaq_and_cochains(
    int Nr, int Nz, int Ny, int NV, double h, double dy, double C0,
    const double* wrV, const double* wrE, const double* wzV, const double* wzE,
    const double* wyV, const double* wyE,
    const double* Ur, const double* Uz, const double* Uy,
    const double* a3z, const double* a3y,
    const double* br, const double* bz, const double* by,
    const double* X,
    double* Ps_rz, double* Ps_ry, double* Ps_zy,
    double* p_rz,  double* p_ry,  double* p_zy,
    double* dV_r,  double* dV_z,  double* dV_y,
    double* dV_br, double* dV_bz, double* dV_by
) {
    int N1 = Nz + 1, N2 = Ny + 1;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= NV) return;
    int j = tid % N1;
    int tmp = tid / N1;
    int k = tmp % N2;
    int i = tmp / N2;

    double inv_h4 = 1.0 / (h * h * h * h);
    double inv_h2dy2 = 1.0 / (h * h * dy * dy);

    // (r, z) face at (i, j, k): i < Nr, j < Nz, 0 <= k <= Ny
    if (i < Nr && j < Nz) {
        int id00 = tid;
        int id10 = gidx(i + 1, j, k, N1, N2);
        int id01 = gidx(i, j + 1, k, N1, N2);
        int id11 = gidx(i + 1, j + 1, k, N1, N2);
        SU2 Ua = load_su2(Ur, id00, NV);
        SU2 Ub = load_su2(Uz, id00, NV);
        SU2 Ua_b = load_su2(Ur, id01, NV);
        SU2 Ub_a = load_su2(Uz, id10, NV);
        SU2 P00, P10, P11, P01;
        face_P4(Ua, Ub, Ua_b, Ub_a, P00, P10, P11, P01);
        Vec3 G00 = su2_G(P00), G10 = su2_G(P10), G11 = su2_G(P11), G01 = su2_G(P01);
        Vec3 X00 = load_v3(X, id00, NV), X10 = load_v3(X, id10, NV);
        Vec3 X11 = load_v3(X, id11, NV), X01 = load_v3(X, id01, NV);
        Ps_rz[id00] = 0.125 * (vdot(X00, G00) + vdot(X10, G10) + vdot(X11, G11) + vdot(X01, G01));
        double prz = (bz[id10] - bz[id00]) - (br[id01] - br[id00]);
        p_rz[id00] = prz;

        if (k > 0 && k < Ny) {
            double crz = C0 * wrE[i] * wzE[j] * wyV[k] * inv_h4;
            atomic_add_v3(dV_r, id00, NV, vscale(crz, G00));
            atomic_add_v3(dV_z, id10, NV, vscale(crz, G10));
            atomic_add_v3(dV_r, id01, NV, vscale(-crz, G01));
            atomic_add_v3(dV_z, id00, NV, vscale(-crz, G00));
            double f = crz * prz;
            atomicAdd(&dV_bz[id10], f);
            atomicAdd(&dV_bz[id00], -f);
            atomicAdd(&dV_br[id01], -f);
            atomicAdd(&dV_br[id00], f);
        }
    }

    // (r, y) face at (i, j, k): i < Nr, 0 <= j <= Nz, k < Ny
    if (i < Nr && k < Ny) {
        int id00 = tid;
        int id10 = gidx(i + 1, j, k, N1, N2);
        int id01 = gidx(i, j, k + 1, N1, N2);
        int id11 = gidx(i + 1, j, k + 1, N1, N2);
        SU2 Ua = load_su2(Ur, id00, NV);
        SU2 Ub = load_su2(Uy, id00, NV);
        SU2 Ua_b = load_su2(Ur, id01, NV);
        SU2 Ub_a = load_su2(Uy, id10, NV);
        SU2 P00, P10, P11, P01;
        face_P4(Ua, Ub, Ua_b, Ub_a, P00, P10, P11, P01);
        Vec3 G00 = su2_G(P00), G10 = su2_G(P10), G11 = su2_G(P11), G01 = su2_G(P01);
        Vec3 X00 = load_v3(X, id00, NV), X10 = load_v3(X, id10, NV);
        Vec3 X11 = load_v3(X, id11, NV), X01 = load_v3(X, id01, NV);
        Ps_ry[id00] = 0.125 * (vdot(X00, G00) + vdot(X10, G10) + vdot(X11, G11) + vdot(X01, G01));
        double pry = (by[id10] - by[id00]) - (br[id01] - br[id00]);
        p_ry[id00] = pry;

        if (j > 0 && j < Nz) {
            double cry = C0 * wrE[i] * wzV[j] * wyE[k] * inv_h2dy2;
            atomic_add_v3(dV_r, id00, NV, vscale(cry, G00));
            atomic_add_v3(dV_y, id10, NV, vscale(cry, G10));
            atomic_add_v3(dV_r, id01, NV, vscale(-cry, G01));
            atomic_add_v3(dV_y, id00, NV, vscale(-cry, G00));
            double f = cry * pry;
            atomicAdd(&dV_by[id10], f);
            atomicAdd(&dV_by[id00], -f);
            atomicAdd(&dV_br[id01], -f);
            atomicAdd(&dV_br[id00], f);
        }
    }

    // (z, y) face at (i, j, k): 0 <= i <= Nr, j < Nz, k < Ny
    if (j < Nz && k < Ny) {
        int id00 = tid;
        int id10 = gidx(i, j + 1, k, N1, N2);
        int id01 = gidx(i, j, k + 1, N1, N2);
        int id11 = gidx(i, j + 1, k + 1, N1, N2);
        SU2 Ua = load_su2(Uz, id00, NV);
        SU2 Ub = load_su2(Uy, id00, NV);
        SU2 Ua_b = load_su2(Uz, id01, NV);
        SU2 Ub_a = load_su2(Uy, id10, NV);
        SU2 P00, P10, P11, P01;
        face_P4(Ua, Ub, Ua_b, Ub_a, P00, P10, P11, P01);
        Vec3 G00 = su2_G(P00), G10 = su2_G(P10), G11 = su2_G(P11), G01 = su2_G(P01);
        if (i == 0) {
            // Exact unwrapped axis pullback P_h|_{rho=0} = 0.5 d_h a^3
            int iz0 = k * N1 + j;
            int iz1 = (k + 1) * N1 + j;
            int iy0 = k * N1 + j;
            int iy1 = k * N1 + (j + 1);
            Ps_zy[id00] = 0.5 * ((a3y[iy1] - a3y[iy0]) - (a3z[iz1] - a3z[iz0]));
        } else {
            Vec3 X00 = load_v3(X, id00, NV), X10 = load_v3(X, id10, NV);
            Vec3 X11 = load_v3(X, id11, NV), X01 = load_v3(X, id01, NV);
            Ps_zy[id00] = 0.125 * (vdot(X00, G00) + vdot(X10, G10) + vdot(X11, G11) + vdot(X01, G01));
        }
        double pzy = (by[id10] - by[id00]) - (bz[id01] - bz[id00]);
        p_zy[id00] = pzy;

        if (i < Nr) {
            double czy = C0 * wrV[i] * wzE[j] * wyE[k] * inv_h2dy2;
            atomic_add_v3(dV_z, id00, NV, vscale(czy, G00));
            atomic_add_v3(dV_y, id10, NV, vscale(czy, G10));
            atomic_add_v3(dV_z, id01, NV, vscale(-czy, G01));
            atomic_add_v3(dV_y, id00, NV, vscale(-czy, G00));
            double f = czy * pzy;
            atomicAdd(&dV_by[id10], f);
            atomicAdd(&dV_by[id00], -f);
            atomicAdd(&dV_bz[id01], -f);
            atomicAdd(&dV_bz[id00], f);
        }
    }
}

// ============================================================================
// KERNEL 2: Angular covariant gradient forces (D_alpha X, d_alpha chi)
// ============================================================================
__global__ void k_ym_ang_forces(
    int Nr, int Nz, int Ny, int NV, double h, double dy, double C0,
    const double* wirV, const double* wirE, const double* wzV, const double* wzE,
    const double* wyV, const double* wyE,
    const double* Ur, const double* Uz, const double* Uy,
    const double* X, const double* chi,
    double* dV_r, double* dV_z, double* dV_y,
    double* dV_X, double* dV_chi
) {
    int N1 = Nz + 1, N2 = Ny + 1;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= NV) return;
    int j = tid % N1;
    int tmp = tid / N1;
    int k = tmp % N2;
    int i = tmp / N2;

    double inv_h2 = 1.0 / (h * h);
    double inv_dy2 = 1.0 / (dy * dy);
    Vec3 X0 = load_v3(X, tid, NV);
    double c0 = chi[tid];

    // rho-edge: 0 <= i < Nr, 1 <= j < Nz, 1 <= k < Ny
    if (i < Nr && j > 0 && j < Nz && k > 0 && k < Ny) {
        int id1 = gidx(i + 1, j, k, N1, N2);
        SU2 U = load_su2(Ur, tid, NV);
        Vec3 X1 = load_v3(X, id1, NV);
        Vec3 Xp = su2_adj(U, X1);
        Vec3 D = vsub(Xp, X0);
        double crp = C0 * wirE[i] * wzV[j] * wyV[k] * inv_h2;
        atomic_add_v3(dV_X, tid, NV, vscale(-crp, D));
        atomic_add_v3(dV_X, id1, NV, vscale(crp, su2_adj_dag(U, D)));
        atomic_add_v3(dV_r, tid, NV, vscale(crp, vcross(X0, Xp)));
        double dc = chi[id1] - c0;
        atomicAdd(&dV_chi[tid], -crp * dc);
        atomicAdd(&dV_chi[id1], crp * dc);
    }
    // z-edge: 1 <= i < Nr, 0 <= j < Nz, 1 <= k < Ny
    if (i > 0 && i < Nr && j < Nz && k > 0 && k < Ny) {
        int id1 = gidx(i, j + 1, k, N1, N2);
        SU2 U = load_su2(Uz, tid, NV);
        Vec3 X1 = load_v3(X, id1, NV);
        Vec3 Xp = su2_adj(U, X1);
        Vec3 D = vsub(Xp, X0);
        double czp = C0 * wirV[i] * wzE[j] * wyV[k] * inv_h2;
        atomic_add_v3(dV_X, tid, NV, vscale(-czp, D));
        atomic_add_v3(dV_X, id1, NV, vscale(czp, su2_adj_dag(U, D)));
        atomic_add_v3(dV_z, tid, NV, vscale(czp, vcross(X0, Xp)));
        double dc = chi[id1] - c0;
        atomicAdd(&dV_chi[tid], -czp * dc);
        atomicAdd(&dV_chi[id1], czp * dc);
    }
    // y-edge: 1 <= i < Nr, 1 <= j < Nz, 0 <= k < Ny
    if (i > 0 && i < Nr && j > 0 && j < Nz && k < Ny) {
        int id1 = gidx(i, j, k + 1, N1, N2);
        SU2 U = load_su2(Uy, tid, NV);
        Vec3 X1 = load_v3(X, id1, NV);
        Vec3 Xp = su2_adj(U, X1);
        Vec3 D = vsub(Xp, X0);
        double cyp = C0 * wirV[i] * wzV[j] * wyE[k] * inv_dy2;
        atomic_add_v3(dV_X, tid, NV, vscale(-cyp, D));
        atomic_add_v3(dV_X, id1, NV, vscale(cyp, su2_adj_dag(U, D)));
        atomic_add_v3(dV_y, tid, NV, vscale(cyp, vcross(X0, Xp)));
        double dc = chi[id1] - c0;
        atomicAdd(&dV_chi[tid], -cyp * dc);
        atomicAdd(&dV_chi[id1], cyp * dc);
    }
}

// ============================================================================
// KERNEL 3: Wilson pion-mass force along y-columns (1 thread per (i, j))
// ============================================================================
__global__ void k_wilson_force(
    int Nr, int Nz, int Ny, int NV, double fm2,
    const double* wrV, const double* wzV,
    const double* Uy, const double* Ustar,
    double* dV_y
) {
    int N1 = Nz + 1, N2 = Ny + 1;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int Ncol = Nr * (Nz - 1);
    if (col >= Ncol) return;
    int i = col / (Nz - 1);
    int j = (col % (Nz - 1)) + 1;

    SU2 Wy = su2_id();
    for (int k = 0; k < Ny; ++k) {
        int id = gidx(i, j, k, N1, N2);
        Wy = su2_mul(Wy, load_su2(Uy, id, NV));
    }
    int cidx = i * N1 + j;
    int NC = (Nr + 1) * N1;
    SU2 Us = load_su2(Ustar, cidx, NC);
    SU2 M = su2_mul(Wy, su2_dag(Us));
    double wW = 0.25 * fm2 * wrV[i] * wzV[j];
    for (int k = 0; k < Ny; ++k) {
        int id = gidx(i, j, k, N1, N2);
        Vec3 f = vscale(wW, su2_G(M));
        dV_y[id] += f.x;
        dV_y[id + NV] += f.y;
        dV_y[id + 2 * NV] += f.z;
        SU2 Uyk = load_su2(Uy, id, NV);
        M = su2_mul(su2_dag(Uyk), su2_mul(M, Uyk));
    }
}

// ============================================================================
// KERNEL 4: Convert -dV into static accelerations A_stat (with exact BCs)
// ============================================================================
__global__ void k_dV_to_acc(
    int Nr, int Nz, int Ny, int NV, double h, double dy, double C0,
    const double* wrV, const double* wrE, const double* wirV,
    const double* wzV, const double* wzE, const double* wyV, const double* wyE,
    const double* dV_r, const double* dV_z, const double* dV_y,
    const double* dV_br, const double* dV_bz, const double* dV_by,
    const double* dV_X, const double* dV_chi,
    double* Ar, double* Az, double* Ay,
    double* ar, double* az, double* ay,
    double* Aph, double* aph
) {
    int N1 = Nz + 1, N2 = Ny + 1;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= NV) return;
    int j = tid % N1;
    int tmp = tid / N1;
    int k = tmp % N2;
    int i = tmp / N2;

    // r-edges: active for i < Nr, 1 <= j < Nz, 1 <= k < Ny
    if (i < Nr && j > 0 && j < Nz && k > 0 && k < Ny) {
        double invM = h / (C0 * wrE[i] * wzV[j] * wyV[k]);
        store_v3(Ar, tid, NV, vscale(-invM, load_v3(dV_r, tid, NV)));
        ar[tid] = -invM * dV_br[tid];
    } else {
        store_v3(Ar, tid, NV, v3(0, 0, 0));
        ar[tid] = 0.0;
    }

    // z-edges: active for 0 <= i < Nr, 0 <= j < Nz, 1 <= k < Ny (i=0: T3 only!)
    if (i < Nr && j < Nz && k > 0 && k < Ny) {
        double invM = h / (C0 * wrV[i] * wzE[j] * wyV[k]);
        Vec3 v = vscale(-invM, load_v3(dV_z, tid, NV));
        if (i == 0) { v.x = 0.0; v.y = 0.0; }
        store_v3(Az, tid, NV, v);
        az[tid] = -invM * dV_bz[tid];
    } else {
        store_v3(Az, tid, NV, v3(0, 0, 0));
        az[tid] = 0.0;
    }

    // y-edges: active for 0 <= i < Nr, 1 <= j < Nz, 0 <= k < Ny (i=0: T3 only!)
    if (i < Nr && j > 0 && j < Nz && k < Ny) {
        double invM = dy / (C0 * wrV[i] * wzV[j] * wyE[k]);
        Vec3 v = vscale(-invM, load_v3(dV_y, tid, NV));
        if (i == 0) { v.x = 0.0; v.y = 0.0; }
        store_v3(Ay, tid, NV, v);
        ay[tid] = -invM * dV_by[tid];
    } else {
        store_v3(Ay, tid, NV, v3(0, 0, 0));
        ay[tid] = 0.0;
    }

    // Sites X, chi: active for 1 <= i < Nr, 1 <= j < Nz, 1 <= k < Ny
    if (i > 0 && i < Nr && j > 0 && j < Nz && k > 0 && k < Ny) {
        double invM = 1.0 / (C0 * wirV[i] * wzV[j] * wyV[k]);
        store_v3(Aph, tid, NV, vscale(-invM, load_v3(dV_X, tid, NV)));
        aph[tid] = -invM * dV_chi[tid];
    } else {
        store_v3(Aph, tid, NV, v3(0, 0, 0));
        aph[tid] = 0.0;
    }
}

// ============================================================================
// KERNEL 5: CS canonical momenta Pi_CS (for Gauss Q_h AND CS forces!)
// Note: also computes wedge_adj_edge(p_s) = (wpr, wpz, wpy) on the fly!
// ============================================================================
__global__ void k_cs_momenta_cells(
    int Nr, int Nz, int Ny, int NV, double c_CS,
    const double* Ur, const double* Uz, const double* Uy,
    const double* bz, const double* by,
    const double* X, const double* chi,
    const double* p_rz, const double* p_ry, const double* p_zy,
    double* Pi_r, double* Pi_z, double* Pi_y,
    double* pi34_r, double* pi34_z, double* pi34_y
) {
    // 1 thread per 3-cell (i, j, k): i < Nr, j < Nz, k < Ny
    int N1 = Nz + 1, N2 = Ny + 1;
    int cid = blockIdx.x * blockDim.x + threadIdx.x;
    int NC = Nr * Nz * Ny;
    if (cid >= NC) return;
    int j = cid % Nz;
    int tmp = cid / Nz;
    int k = tmp % Ny;
    int i = tmp / Ny;

    // Preload cell face curvatures (p_s) and 4-corner G for the 6 faces of cell (i,j,k)
    // Wait: to avoid redundant plaquette work, each cell computes its 6 faces OR we split:
    // Actually 6 faces per cell = 6 * 4 = 24 SU2 muls, super fast! Even better:
    // ONLY corners with chi != 0 need G! Let's check if ANY corner has chi != 0!
    double ch_c[2][2][2];
    double ch_abs = 0.0;
    for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b)
            for (int c = 0; c < 2; ++c) {
                double v = chi[gidx(i + a, j + b, k + c, N1, N2)];
                ch_c[a][b][c] = v;
                ch_abs += fabs(v);
            }

    double pzy_val[2] = { p_zy[gidx(i, j, k, N1, N2)], p_zy[gidx(i + 1, j, k, N1, N2)] };
    double pry_val[2] = { p_ry[gidx(i, j, k, N1, N2)], p_ry[gidx(i, j + 1, k, N1, N2)] };
    double prz_val[2] = { p_rz[gidx(i, j, k, N1, N2)], p_rz[gidx(i, j, k + 1, N1, N2)] };
    double pzy_sum = 0.125 * (pzy_val[0] + pzy_val[1]);
    double pry_sum = 0.125 * (pry_val[0] + pry_val[1]);
    double prz_sum = 0.125 * (prz_val[0] + prz_val[1]);

    // Term 3 (Pi) & Terms 5+7 (pi34):
    for (int b = 0; b < 2; ++b) {
        for (int c = 0; c < 2; ++c) {
            int er_id = gidx(i, j + b, k + c, N1, N2);
            int er_id1 = gidx(i + 1, j + b, k + c, N1, N2);
            SU2 U = load_su2(Ur, er_id, NV);
            Vec3 Xsum = vadd(load_v3(X, er_id, NV), su2_adj(U, load_v3(X, er_id1, NV)));
            atomic_add_v3(Pi_r, er_id, NV, vscale(3.0 * c_CS * 0.25 * pzy_sum, Xsum));
            double c_avg = 0.5 * (ch_c[0][b][c] + ch_c[1][b][c]);
            double pi_add = 0.5 * c_CS * (c_avg * pzy_sum + 0.125 * (ch_c[0][b][c] * pzy_val[0] + ch_c[1][b][c] * pzy_val[1]));
            if (pi_add != 0.0) atomicAdd(&pi34_r[er_id], pi_add);
        }
    }
    for (int a = 0; a < 2; ++a) {
        for (int c = 0; c < 2; ++c) {
            int ez_id = gidx(i + a, j, k + c, N1, N2);
            int ez_id1 = gidx(i + a, j + 1, k + c, N1, N2);
            SU2 U = load_su2(Uz, ez_id, NV);
            Vec3 Xsum = vadd(load_v3(X, ez_id, NV), su2_adj(U, load_v3(X, ez_id1, NV)));
            atomic_add_v3(Pi_z, ez_id, NV, vscale(-3.0 * c_CS * 0.25 * pry_sum, Xsum));
            double c_avg = 0.5 * (ch_c[a][0][c] + ch_c[a][1][c]);
            double pi_add = -0.5 * c_CS * (c_avg * pry_sum + 0.125 * (ch_c[a][0][c] * pry_val[0] + ch_c[a][1][c] * pry_val[1]));
            if (pi_add != 0.0) atomicAdd(&pi34_z[ez_id], pi_add);
        }
    }
    for (int a = 0; a < 2; ++a) {
        for (int b = 0; b < 2; ++b) {
            int ey_id = gidx(i + a, j + b, k, N1, N2);
            int ey_id1 = gidx(i + a, j + b, k + 1, N1, N2);
            SU2 U = load_su2(Uy, ey_id, NV);
            Vec3 Xsum = vadd(load_v3(X, ey_id, NV), su2_adj(U, load_v3(X, ey_id1, NV)));
            atomic_add_v3(Pi_y, ey_id, NV, vscale(3.0 * c_CS * 0.25 * prz_sum, Xsum));
            double c_avg = 0.5 * (ch_c[a][b][0] + ch_c[a][b][1]);
            double pi_add = 0.5 * c_CS * (c_avg * prz_sum + 0.125 * (ch_c[a][b][0] * prz_val[0] + ch_c[a][b][1] * prz_val[1]));
            if (pi_add != 0.0) atomicAdd(&pi34_y[ey_id], pi_add);
        }
    }

    // Term 4 (axis i == 0): 3 c_CS * (1/4) * 0.5 * (bz * e3 -> Pi_y, -by * e3 -> Pi_z)
    if (i == 0) {
        for (int b = 0; b < 2; ++b) {
            for (int c = 0; c < 2; ++c) {
                int ey_id = gidx(0, j + b, k, N1, N2);
                int ez_id = gidx(0, j, k + c, N1, N2);
                atomicAdd(&Pi_y[ey_id + 2 * NV], (3.0 * c_CS * 0.125) * bz[ez_id]);
                atomicAdd(&Pi_z[ez_id + 2 * NV], -(3.0 * c_CS * 0.125) * by[ey_id]);
            }
        }
    }

    // Term 1 (Pi): ONLY if any corner has chi != 0!
    if (ch_abs > 0.0) {
        // zy faces at i+a
        for (int a = 0; a < 2; ++a) {
            int f00 = gidx(i + a, j, k, N1, N2);
            int f10 = gidx(i + a, j + 1, k, N1, N2);
            int f01 = gidx(i + a, j, k + 1, N1, N2);
            SU2 P00, P10, P11, P01;
            face_P4(load_su2(Uz, f00, NV), load_su2(Uy, f00, NV), load_su2(Uz, f01, NV), load_su2(Uy, f10, NV), P00, P10, P11, P01);
            Vec3 Gc[2][2] = { {su2_G(P00), su2_G(P01)}, {su2_G(P10), su2_G(P11)} };
            for (int b = 0; b < 2; ++b) {
                for (int c = 0; c < 2; ++c) {
                    double ch = ch_c[a][b][c];
                    if (ch == 0.0) continue;
                    int er_id = gidx(i, j + b, k + c, N1, N2);
                    Vec3 g = Gc[b][c];
                    if (a == 1) g = su2_adj(load_su2(Ur, er_id, NV), g);
                    atomic_add_v3(Pi_r, er_id, NV, vscale(3.0 * c_CS * 0.0625 * ch, g));
                }
            }
        }
        // ry faces at j+b
        for (int b = 0; b < 2; ++b) {
            int f00 = gidx(i, j + b, k, N1, N2);
            int f10 = gidx(i + 1, j + b, k, N1, N2);
            int f01 = gidx(i, j + b, k + 1, N1, N2);
            SU2 P00, P10, P11, P01;
            face_P4(load_su2(Ur, f00, NV), load_su2(Uy, f00, NV), load_su2(Ur, f01, NV), load_su2(Uy, f10, NV), P00, P10, P11, P01);
            Vec3 Gc[2][2] = { {su2_G(P00), su2_G(P01)}, {su2_G(P10), su2_G(P11)} };
            for (int a = 0; a < 2; ++a) {
                for (int c = 0; c < 2; ++c) {
                    double ch = ch_c[a][b][c];
                    if (ch == 0.0) continue;
                    int ez_id = gidx(i + a, j, k + c, N1, N2);
                    Vec3 g = Gc[a][c];
                    if (b == 1) g = su2_adj(load_su2(Uz, ez_id, NV), g);
                    atomic_add_v3(Pi_z, ez_id, NV, vscale(-3.0 * c_CS * 0.0625 * ch, g));
                }
            }
        }
        // rz faces at k+c
        for (int c = 0; c < 2; ++c) {
            int f00 = gidx(i, j, k + c, N1, N2);
            int f10 = gidx(i + 1, j, k + c, N1, N2);
            int f01 = gidx(i, j + 1, k + c, N1, N2);
            SU2 P00, P10, P11, P01;
            face_P4(load_su2(Ur, f00, NV), load_su2(Uz, f00, NV), load_su2(Ur, f01, NV), load_su2(Uz, f10, NV), P00, P10, P11, P01);
            Vec3 Gc[2][2] = { {su2_G(P00), su2_G(P01)}, {su2_G(P10), su2_G(P11)} };
            for (int a = 0; a < 2; ++a) {
                for (int b = 0; b < 2; ++b) {
                    double ch = ch_c[a][b][c];
                    if (ch == 0.0) continue;
                    int ey_id = gidx(i + a, j + b, k, N1, N2);
                    Vec3 g = Gc[a][b];
                    if (c == 1) g = su2_adj(load_su2(Uy, ey_id, NV), g);
                    atomic_add_v3(Pi_y, ey_id, NV, vscale(3.0 * c_CS * 0.0625 * ch, g));
                }
            }
        }
    }
}

// ============================================================================
// KERNEL 6: Complete CS Euler-Lagrange forces (Pass A: face-level dPs, dp_s, backprop)
// Wait: we split CS forces into TWO clean, zero-extra-VRAM kernels:
//   - Pass 6A (per cell): accumulates Fcs_r, Fcs_z, Fcs_y, Fcs_br, Fcs_bz, Fcs_by, Fcs_X, Fcs_chi
//     for ALL cell-level terms (Term 1 dPi & E1xPi & dL_chi & E1_R var, Term 2 dPs->dpi, Term 3 dL & dPi & dL_X,
//     Term 4 axis, Terms 5+6+7 dpi & dL_chi) AND accumulates face scalar weights fp_rz, fp_ry, fp_zy!
//   - Pass 6B (per face): backpropagates Term 1 + Term 2 face vector weights W_{face}^{(c)}
//     and curl_adj(fp_face) to edges + Term 2 dL_X + axis a3!
// Let's check! In Pass 6B, each face (i, j, k) computes its OWN W00..W11 directly from its
// 2 adjacent cells (each face touches at most 2 cells!) -> ZERO 36-double VRAM array needed!
// ============================================================================

__global__ void k_cs_dPs_and_dp(
    int Nr, int Nz, int Ny, int NV, double h, double dy,
    const double* Ur, const double* Uz, const double* Uy,
    const double* X,
    const double* Er, const double* Ez, const double* Ey,
    const double* er, const double* ez, const double* ey,
    const double* Eph,
    double* dPs_rz, double* dPs_ry, double* dPs_zy,
    double* dp_rz,  double* dp_ry,  double* dp_zy
) {
    int N1 = Nz + 1, N2 = Ny + 1;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= NV) return;
    int j = tid % N1;
    int tmp = tid / N1;
    int k = tmp % N2;
    int i = tmp / N2;

    if (i < Nr && j < Nz) {
        int id00 = tid, id10 = gidx(i + 1, j, k, N1, N2);
        int id01 = gidx(i, j + 1, k, N1, N2), id11 = gidx(i + 1, j + 1, k, N1, N2);
        SU2 Ua = load_su2(Ur, id00, NV), Ub = load_su2(Uz, id00, NV);
        SU2 Ua_b = load_su2(Ur, id01, NV), Ub_a = load_su2(Uz, id10, NV);
        SU2 P00, P10, P11, P01;
        face_P4(Ua, Ub, Ua_b, Ub_a, P00, P10, P11, P01);
        Vec3 G00 = su2_G(P00), G10 = su2_G(P10), G11 = su2_G(P11), G01 = su2_G(P01);
        Vec3 dG00, dG10, dG11, dG01;
        dG_face_4(P00, P10, Ua, Ub, Ub_a,
                  vscale(h, load_v3(Er, id00, NV)), vscale(h, load_v3(Ez, id00, NV)),
                  vscale(h, load_v3(Er, id01, NV)), vscale(h, load_v3(Ez, id10, NV)),
                  dG00, dG10, dG11, dG01);
        dPs_rz[id00] = 0.125 * (
            vdot(load_v3(Eph, id00, NV), G00) + vdot(load_v3(X, id00, NV), dG00)
          + vdot(load_v3(Eph, id10, NV), G10) + vdot(load_v3(X, id10, NV), dG10)
          + vdot(load_v3(Eph, id11, NV), G11) + vdot(load_v3(X, id11, NV), dG11)
          + vdot(load_v3(Eph, id01, NV), G01) + vdot(load_v3(X, id01, NV), dG01)
        );
        dp_rz[id00] = h * ((ez[id10] - ez[id00]) - (er[id01] - er[id00]));
    }

    if (i < Nr && k < Ny) {
        int id00 = tid, id10 = gidx(i + 1, j, k, N1, N2);
        int id01 = gidx(i, j, k + 1, N1, N2), id11 = gidx(i + 1, j, k + 1, N1, N2);
        SU2 Ua = load_su2(Ur, id00, NV), Ub = load_su2(Uy, id00, NV);
        SU2 Ua_b = load_su2(Ur, id01, NV), Ub_a = load_su2(Uy, id10, NV);
        SU2 P00, P10, P11, P01;
        face_P4(Ua, Ub, Ua_b, Ub_a, P00, P10, P11, P01);
        Vec3 G00 = su2_G(P00), G10 = su2_G(P10), G11 = su2_G(P11), G01 = su2_G(P01);
        Vec3 dG00, dG10, dG11, dG01;
        dG_face_4(P00, P10, Ua, Ub, Ub_a,
                  vscale(h, load_v3(Er, id00, NV)), vscale(dy, load_v3(Ey, id00, NV)),
                  vscale(h, load_v3(Er, id01, NV)), vscale(dy, load_v3(Ey, id10, NV)),
                  dG00, dG10, dG11, dG01);
        dPs_ry[id00] = 0.125 * (
            vdot(load_v3(Eph, id00, NV), G00) + vdot(load_v3(X, id00, NV), dG00)
          + vdot(load_v3(Eph, id10, NV), G10) + vdot(load_v3(X, id10, NV), dG10)
          + vdot(load_v3(Eph, id11, NV), G11) + vdot(load_v3(X, id11, NV), dG11)
          + vdot(load_v3(Eph, id01, NV), G01) + vdot(load_v3(X, id01, NV), dG01)
        );
        dp_ry[id00] = dy * (ey[id10] - ey[id00]) - h * (er[id01] - er[id00]);
    }

    if (j < Nz && k < Ny) {
        int id00 = tid, id10 = gidx(i, j + 1, k, N1, N2);
        int id01 = gidx(i, j, k + 1, N1, N2), id11 = gidx(i, j + 1, k + 1, N1, N2);
        if (i == 0) {
            double Ey1 = dy * Ey[id10 + 2 * NV], Ey0 = dy * Ey[id00 + 2 * NV];
            double Ez1 = h * Ez[id01 + 2 * NV], Ez0 = h * Ez[id00 + 2 * NV];
            dPs_zy[id00] = 0.5 * ((Ey1 - Ey0) - (Ez1 - Ez0));
        } else {
            SU2 Ua = load_su2(Uz, id00, NV), Ub = load_su2(Uy, id00, NV);
            SU2 Ua_b = load_su2(Uz, id01, NV), Ub_a = load_su2(Uy, id10, NV);
            SU2 P00, P10, P11, P01;
            face_P4(Ua, Ub, Ua_b, Ub_a, P00, P10, P11, P01);
            Vec3 G00 = su2_G(P00), G10 = su2_G(P10), G11 = su2_G(P11), G01 = su2_G(P01);
            Vec3 dG00, dG10, dG11, dG01;
            dG_face_4(P00, P10, Ua, Ub, Ub_a,
                      vscale(h, load_v3(Ez, id00, NV)), vscale(dy, load_v3(Ey, id00, NV)),
                      vscale(h, load_v3(Ez, id01, NV)), vscale(dy, load_v3(Ey, id10, NV)),
                      dG00, dG10, dG11, dG01);
            dPs_zy[id00] = 0.125 * (
                vdot(load_v3(Eph, id00, NV), G00) + vdot(load_v3(X, id00, NV), dG00)
              + vdot(load_v3(Eph, id10, NV), G10) + vdot(load_v3(X, id10, NV), dG10)
              + vdot(load_v3(Eph, id11, NV), G11) + vdot(load_v3(X, id11, NV), dG11)
              + vdot(load_v3(Eph, id01, NV), G01) + vdot(load_v3(X, id01, NV), dG01)
            );
        }
        dp_zy[id00] = dy * (ey[id10] - ey[id00]) - h * (ez[id01] - ez[id00]);
    }
}

__global__ void k_cs_forces_cells(
    int Nr, int Nz, int Ny, int NV, double h, double dy, double c_CS,
    const double* Ur, const double* Uz, const double* Uy,
    const double* X, const double* chi,
    const double* Er, const double* Ez, const double* Ey,
    const double* er, const double* ez, const double* ey,
    const double* Eph, const double* eph,
    const double* p_rz, const double* p_ry, const double* p_zy,
    const double* dPs_rz, const double* dPs_ry, const double* dPs_zy,
    const double* dp_rz,  const double* dp_ry,  const double* dp_zy,
    double* Fcs_r, double* Fcs_z, double* Fcs_y,
    double* Fcs_br, double* Fcs_bz, double* Fcs_by,
    double* Fcs_X, double* Fcs_chi
) {
    // 1 thread per 3-cell (i, j, k): accumulates all cell-based CS force terms EXCEPT
    // face backprop (handled in k_cs_forces_faces) and E1 x Pi_CS (handled in k_cs_finalize)!
    int N1 = Nz + 1, N2 = Ny + 1;
    int cid = blockIdx.x * blockDim.x + threadIdx.x;
    int NC = Nr * Nz * Ny;
    if (cid >= NC) return;
    int j = cid % Nz;
    int tmp = cid / Nz;
    int k = tmp % Ny;
    int i = tmp / Ny;

    double ch_c[2][2][2], dch_c[2][2][2];
    double ch_abs = 0.0, dch_abs = 0.0;
    for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b)
            for (int c = 0; c < 2; ++c) {
                int vid = gidx(i + a, j + b, k + c, N1, N2);
                ch_c[a][b][c] = chi[vid];
                dch_c[a][b][c] = eph[vid];
                ch_abs += fabs(ch_c[a][b][c]);
                dch_abs += fabs(dch_c[a][b][c]);
            }

    double pzy_v[2] = { p_zy[gidx(i, j, k, N1, N2)], p_zy[gidx(i + 1, j, k, N1, N2)] };
    double pry_v[2] = { p_ry[gidx(i, j, k, N1, N2)], p_ry[gidx(i, j + 1, k, N1, N2)] };
    double prz_v[2] = { p_rz[gidx(i, j, k, N1, N2)], p_rz[gidx(i, j, k + 1, N1, N2)] };
    double dpzy_v[2] = { dp_zy[gidx(i, j, k, N1, N2)], dp_zy[gidx(i + 1, j, k, N1, N2)] };
    double dpry_v[2] = { dp_ry[gidx(i, j, k, N1, N2)], dp_ry[gidx(i, j + 1, k, N1, N2)] };
    double dprz_v[2] = { dp_rz[gidx(i, j, k, N1, N2)], dp_rz[gidx(i, j, k + 1, N1, N2)] };
    double dPszy_v[2] = { dPs_zy[gidx(i, j, k, N1, N2)], dPs_zy[gidx(i + 1, j, k, N1, N2)] };
    double dPsry_v[2] = { dPs_ry[gidx(i, j, k, N1, N2)], dPs_ry[gidx(i, j + 1, k, N1, N2)] };
    double dPsrz_v[2] = { dPs_rz[gidx(i, j, k, N1, N2)], dPs_rz[gidx(i, j, k + 1, N1, N2)] };

    double pzy_s = 0.125 * (pzy_v[0] + pzy_v[1]), dpzy_s = 0.125 * (dpzy_v[0] + dpzy_v[1]);
    double pry_s = 0.125 * (pry_v[0] + pry_v[1]), dpry_s = 0.125 * (dpry_v[0] + dpry_v[1]);
    double prz_s = 0.125 * (prz_v[0] + prz_v[1]), dprz_s = 0.125 * (dprz_v[0] + dprz_v[1]);
    double dPszy_s = 0.125 * (dPszy_v[0] + dPszy_v[1]);
    double dPsry_s = 0.125 * (dPsry_v[0] + dPsry_v[1]);
    double dPsrz_s = 0.125 * (dPsrz_v[0] + dPsrz_v[1]);

    // Face averages of chi and eph for Term 6 (dcp):
    double cf_zy[2], dcf_zy[2], cf_ry[2], dcf_ry[2], cf_rz[2], dcf_rz[2];
    for (int a = 0; a < 2; ++a) {
        cf_zy[a]  = 0.25 * (ch_c[a][0][0] + ch_c[a][1][0] + ch_c[a][0][1] + ch_c[a][1][1]);
        dcf_zy[a] = 0.25 * (dch_c[a][0][0] + dch_c[a][1][0] + dch_c[a][0][1] + dch_c[a][1][1]);
    }
    for (int b = 0; b < 2; ++b) {
        cf_ry[b]  = 0.25 * (ch_c[0][b][0] + ch_c[1][b][0] + ch_c[0][b][1] + ch_c[1][b][1]);
        dcf_ry[b] = 0.25 * (dch_c[0][b][0] + dch_c[1][b][0] + dch_c[0][b][1] + dch_c[1][b][1]);
    }
    for (int c = 0; c < 2; ++c) {
        cf_rz[c]  = 0.25 * (ch_c[0][0][c] + ch_c[1][0][c] + ch_c[0][1][c] + ch_c[1][1][c]);
        dcf_rz[c] = 0.25 * (dch_c[0][0][c] + dch_c[1][0][c] + dch_c[0][1][c] + dch_c[1][1][c]);
    }
    double dcp_zy_s = 0.125 * ((dcf_zy[0] * pzy_v[0] + cf_zy[0] * dpzy_v[0]) + (dcf_zy[1] * pzy_v[1] + cf_zy[1] * dpzy_v[1]));
    double dcp_ry_s = 0.125 * ((dcf_ry[0] * pry_v[0] + cf_ry[0] * dpry_v[0]) + (dcf_ry[1] * pry_v[1] + cf_ry[1] * dpry_v[1]));
    double dcp_rz_s = 0.125 * ((dcf_rz[0] * prz_v[0] + cf_rz[0] * dprz_v[0]) + (dcf_rz[1] * prz_v[1] + cf_rz[1] * dprz_v[1]));

    // Edge-based contributions (Term 2 -dpi, Term 3 dL_U/dL_X/-dPi, Terms 5,6,7 -dpi/dL_chi)
    // rho-edges (b, c):
    for (int b = 0; b < 2; ++b) {
        for (int c = 0; c < 2; ++c) {
            int id0 = gidx(i, j + b, k + c, N1, N2);
            int id1 = gidx(i + 1, j + b, k + c, N1, N2);
            SU2 U = load_su2(Ur, id0, NV);
            Vec3 E1 = vscale(h, load_v3(Er, id0, NV));
            Vec3 E1R = su2_adj_dag(U, E1);
            Vec3 X0 = load_v3(X, id0, NV), X1p = su2_adj(U, load_v3(X, id1, NV));
            Vec3 dX0 = load_v3(Eph, id0, NV), dX1p = vadd(su2_adj(U, load_v3(Eph, id1, NV)), vcross(E1, X1p));
            Vec3 Xsum = vadd(X0, X1p), dXsum = vadd(dX0, dX1p);
            double e1 = h * er[id0];
            // Term 3: dL_r - dPi_r, dL_X
            Vec3 fr = vscale(3.0 * c_CS * 0.25, vsub(vscale(pzy_s, vcross(X1p, E1)), vadd(vscale(dpzy_s, Xsum), vscale(pzy_s, dXsum))));
            atomic_add_v3(Fcs_r, id0, NV, fr);
            atomic_add_v3(Fcs_X, id0, NV, vscale(3.0 * c_CS * 0.25 * pzy_s, E1));
            atomic_add_v3(Fcs_X, id1, NV, vscale(3.0 * c_CS * 0.25 * pzy_s, E1R));
            // -dpi_r (Terms 2, 5, 6, 7):
            double ce = 0.5 * (ch_c[0][b][c] + ch_c[1][b][c]);
            double dce = 0.5 * (dch_c[0][b][c] + dch_c[1][b][c]);
            double t5 = 0.125 * (dch_c[0][b][c] * pzy_v[0] + ch_c[0][b][c] * dpzy_v[0] + dch_c[1][b][c] * pzy_v[1] + ch_c[1][b][c] * dpzy_v[1]);
            double dpi = 3.0 * c_CS * dPszy_s + 0.5 * c_CS * (dcp_zy_s + dce * pzy_s + ce * dpzy_s + t5);
            atomicAdd(&Fcs_br[id0], -dpi);
            // dL_chi (Term 7 + Term 5):
            double dc7 = 0.5 * c_CS * 0.5 * e1 * pzy_s;
            atomicAdd(&Fcs_chi[id0], dc7 + 0.5 * c_CS * 0.125 * e1 * pzy_v[0]);
            atomicAdd(&Fcs_chi[id1], dc7 + 0.5 * c_CS * 0.125 * e1 * pzy_v[1]);
        }
    }
    // z-edges (a, c):
    for (int a = 0; a < 2; ++a) {
        for (int c = 0; c < 2; ++c) {
            int id0 = gidx(i + a, j, k + c, N1, N2);
            int id1 = gidx(i + a, j + 1, k + c, N1, N2);
            SU2 U = load_su2(Uz, id0, NV);
            Vec3 E1 = vscale(h, load_v3(Ez, id0, NV));
            Vec3 E1R = su2_adj_dag(U, E1);
            Vec3 X0 = load_v3(X, id0, NV), X1p = su2_adj(U, load_v3(X, id1, NV));
            Vec3 dX0 = load_v3(Eph, id0, NV), dX1p = vadd(su2_adj(U, load_v3(Eph, id1, NV)), vcross(E1, X1p));
            Vec3 Xsum = vadd(X0, X1p), dXsum = vadd(dX0, dX1p);
            double e1 = h * ez[id0];
            Vec3 fz = vscale(-3.0 * c_CS * 0.25, vsub(vscale(pry_s, vcross(X1p, E1)), vadd(vscale(dpry_s, Xsum), vscale(pry_s, dXsum))));
            atomic_add_v3(Fcs_z, id0, NV, fz);
            atomic_add_v3(Fcs_X, id0, NV, vscale(-3.0 * c_CS * 0.25 * pry_s, E1));
            atomic_add_v3(Fcs_X, id1, NV, vscale(-3.0 * c_CS * 0.25 * pry_s, E1R));
            double ce = 0.5 * (ch_c[a][0][c] + ch_c[a][1][c]);
            double dce = 0.5 * (dch_c[a][0][c] + dch_c[a][1][c]);
            double t5 = 0.125 * (dch_c[a][0][c] * pry_v[0] + ch_c[a][0][c] * dpry_v[0] + dch_c[a][1][c] * pry_v[1] + ch_c[a][1][c] * dpry_v[1]);
            double dpi = -(3.0 * c_CS * dPsry_s + 0.5 * c_CS * (dcp_ry_s + dce * pry_s + ce * dpry_s + t5));
            atomicAdd(&Fcs_bz[id0], -dpi);
            double dc7 = -0.5 * c_CS * 0.5 * e1 * pry_s;
            atomicAdd(&Fcs_chi[id0], dc7 - 0.5 * c_CS * 0.125 * e1 * pry_v[0]);
            atomicAdd(&Fcs_chi[id1], dc7 - 0.5 * c_CS * 0.125 * e1 * pry_v[1]);
        }
    }
    // y-edges (a, b):
    for (int a = 0; a < 2; ++a) {
        for (int b = 0; b < 2; ++b) {
            int id0 = gidx(i + a, j + b, k, N1, N2);
            int id1 = gidx(i + a, j + b, k + 1, N1, N2);
            SU2 U = load_su2(Uy, id0, NV);
            Vec3 E1 = vscale(dy, load_v3(Ey, id0, NV));
            Vec3 E1R = su2_adj_dag(U, E1);
            Vec3 X0 = load_v3(X, id0, NV), X1p = su2_adj(U, load_v3(X, id1, NV));
            Vec3 dX0 = load_v3(Eph, id0, NV), dX1p = vadd(su2_adj(U, load_v3(Eph, id1, NV)), vcross(E1, X1p));
            Vec3 Xsum = vadd(X0, X1p), dXsum = vadd(dX0, dX1p);
            double e1 = dy * ey[id0];
            Vec3 fy = vscale(3.0 * c_CS * 0.25, vsub(vscale(prz_s, vcross(X1p, E1)), vadd(vscale(dprz_s, Xsum), vscale(prz_s, dXsum))));
            atomic_add_v3(Fcs_y, id0, NV, fy);
            atomic_add_v3(Fcs_X, id0, NV, vscale(3.0 * c_CS * 0.25 * prz_s, E1));
            atomic_add_v3(Fcs_X, id1, NV, vscale(3.0 * c_CS * 0.25 * prz_s, E1R));
            double ce = 0.5 * (ch_c[a][b][0] + ch_c[a][b][1]);
            double dce = 0.5 * (dch_c[a][b][0] + dch_c[a][b][1]);
            double t5 = 0.125 * (dch_c[a][b][0] * prz_v[0] + ch_c[a][b][0] * dprz_v[0] + dch_c[a][b][1] * prz_v[1] + ch_c[a][b][1] * dprz_v[1]);
            double dpi = 3.0 * c_CS * dPsrz_s + 0.5 * c_CS * (dcp_rz_s + dce * prz_s + ce * dprz_s + t5);
            atomicAdd(&Fcs_by[id0], -dpi);
            double dc7 = 0.5 * c_CS * 0.5 * e1 * prz_s;
            atomicAdd(&Fcs_chi[id0], dc7 + 0.5 * c_CS * 0.125 * e1 * prz_v[0]);
            atomicAdd(&Fcs_chi[id1], dc7 + 0.5 * c_CS * 0.125 * e1 * prz_v[1]);
        }
    }

    // Term 4 (axis i == 0): -dPi_axis (e1 -> Fcs_z/y) AND +dL_beta_axis (P_t -> Fcs_bz/by)
    if (i == 0) {
        for (int b = 0; b < 2; ++b) {
            for (int c = 0; c < 2; ++c) {
                int ey_id = gidx(0, j + b, k, N1, N2);
                int ez_id = gidx(0, j, k + c, N1, N2);
                double e1z_v = h * ez[ez_id];
                double e1y_v = dy * ey[ey_id];
                // On axis, P_t = 0.5 * E1^3
                double Pty_v = 0.5 * dy * Ey[ey_id + 2 * NV];
                double Ptz_v = 0.5 * h * Ez[ez_id + 2 * NV];
                atomicAdd(&Fcs_y[ey_id + 2 * NV], -(3.0 * c_CS * 0.125) * e1z_v);
                atomicAdd(&Fcs_z[ez_id + 2 * NV], +(3.0 * c_CS * 0.125) * e1y_v);
                atomicAdd(&Fcs_bz[ez_id], +(3.0 * c_CS * 0.25) * Pty_v);
                atomicAdd(&Fcs_by[ey_id], -(3.0 * c_CS * 0.25) * Ptz_v);
            }
        }
    }

    // Term 1 (-dPi_1, E1_R variation, dL_chi_1): ONLY if ch_abs > 0 or dch_abs > 0!
    if (ch_abs > 0.0 || dch_abs > 0.0) {
        // zy faces (a = 0, 1)
        for (int a = 0; a < 2; ++a) {
            int f00 = gidx(i + a, j, k, N1, N2);
            int f10 = gidx(i + a, j + 1, k, N1, N2);
            int f01 = gidx(i + a, j, k + 1, N1, N2);
            SU2 Ua = load_su2(Uz, f00, NV), Ub = load_su2(Uy, f00, NV);
            SU2 Ua_b = load_su2(Uz, f01, NV), Ub_a = load_su2(Uy, f10, NV);
            SU2 P00, P10, P11, P01;
            face_P4(Ua, Ub, Ua_b, Ub_a, P00, P10, P11, P01);
            Vec3 Gc[2][2] = { {su2_G(P00), su2_G(P01)}, {su2_G(P10), su2_G(P11)} };
            Vec3 dG00, dG10, dG11, dG01;
            dG_face_4(P00, P10, Ua, Ub, Ub_a,
                      vscale(h, load_v3(Ez, f00, NV)), vscale(dy, load_v3(Ey, f00, NV)),
                      vscale(h, load_v3(Ez, f01, NV)), vscale(dy, load_v3(Ey, f10, NV)),
                      dG00, dG10, dG11, dG01);
            Vec3 dGc[2][2] = { {dG00, dG01}, {dG10, dG11} };
            for (int b = 0; b < 2; ++b) {
                for (int c = 0; c < 2; ++c) {
                    double ch = ch_c[a][b][c], dch = dch_c[a][b][c];
                    int er_id = gidx(i, j + b, k + c, N1, N2);
                    int vid = gidx(i + a, j + b, k + c, N1, N2);
                    SU2 Ur_e = load_su2(Ur, er_id, NV);
                    Vec3 E1 = vscale(h, load_v3(Er, er_id, NV));
                    Vec3 g = Gc[b][c], dg = dGc[b][c];
                    // dL_chi_1:
                    Vec3 Ec = (a == 0) ? E1 : su2_adj_dag(Ur_e, E1);
                    atomicAdd(&Fcs_chi[vid], (3.0 * c_CS * 0.0625) * vdot(Ec, g));
                    if (ch == 0.0 && dch == 0.0) continue;
                    Vec3 v_rot, dv_rot;
                    if (a == 0) {
                        v_rot = g; dv_rot = dg;
                    } else {
                        v_rot = su2_adj(Ur_e, g);
                        dv_rot = vadd(su2_adj(Ur_e, dg), vcross(E1, v_rot));
                        // E1_R variation: -3 c_CS * 0.0625 * ch * (E1 x v_rot)
                        if (ch != 0.0)
                            atomic_add_v3(Fcs_r, er_id, NV, vscale(-3.0 * c_CS * 0.0625 * ch, vcross(E1, v_rot)));
                    }
                    // -dPi_1:
                    atomic_add_v3(Fcs_r, er_id, NV, vscale(-3.0 * c_CS * 0.0625, vadd(vscale(dch, v_rot), vscale(ch, dv_rot))));
                }
            }
        }
        // ry faces (b = 0, 1)
        for (int b = 0; b < 2; ++b) {
            int f00 = gidx(i, j + b, k, N1, N2);
            int f10 = gidx(i + 1, j + b, k, N1, N2);
            int f01 = gidx(i, j + b, k + 1, N1, N2);
            SU2 Ua = load_su2(Ur, f00, NV), Ub = load_su2(Uy, f00, NV);
            SU2 Ua_b = load_su2(Ur, f01, NV), Ub_a = load_su2(Uy, f10, NV);
            SU2 P00, P10, P11, P01;
            face_P4(Ua, Ub, Ua_b, Ub_a, P00, P10, P11, P01);
            Vec3 Gc[2][2] = { {su2_G(P00), su2_G(P01)}, {su2_G(P10), su2_G(P11)} };
            Vec3 dG00, dG10, dG11, dG01;
            dG_face_4(P00, P10, Ua, Ub, Ub_a,
                      vscale(h, load_v3(Er, f00, NV)), vscale(dy, load_v3(Ey, f00, NV)),
                      vscale(h, load_v3(Er, f01, NV)), vscale(dy, load_v3(Ey, f10, NV)),
                      dG00, dG10, dG11, dG01);
            Vec3 dGc[2][2] = { {dG00, dG01}, {dG10, dG11} };
            for (int a = 0; a < 2; ++a) {
                for (int c = 0; c < 2; ++c) {
                    double ch = ch_c[a][b][c], dch = dch_c[a][b][c];
                    int ez_id = gidx(i + a, j, k + c, N1, N2);
                    int vid = gidx(i + a, j + b, k + c, N1, N2);
                    SU2 Uz_e = load_su2(Uz, ez_id, NV);
                    Vec3 E1 = vscale(h, load_v3(Ez, ez_id, NV));
                    Vec3 g = Gc[a][c], dg = dGc[a][c];
                    Vec3 Ec = (b == 0) ? E1 : su2_adj_dag(Uz_e, E1);
                    atomicAdd(&Fcs_chi[vid], -(3.0 * c_CS * 0.0625) * vdot(Ec, g));
                    if (ch == 0.0 && dch == 0.0) continue;
                    Vec3 v_rot, dv_rot;
                    if (b == 0) {
                        v_rot = g; dv_rot = dg;
                    } else {
                        v_rot = su2_adj(Uz_e, g);
                        dv_rot = vadd(su2_adj(Uz_e, dg), vcross(E1, v_rot));
                        if (ch != 0.0)
                            atomic_add_v3(Fcs_z, ez_id, NV, vscale(+3.0 * c_CS * 0.0625 * ch, vcross(E1, v_rot)));
                    }
                    atomic_add_v3(Fcs_z, ez_id, NV, vscale(+3.0 * c_CS * 0.0625, vadd(vscale(dch, v_rot), vscale(ch, dv_rot))));
                }
            }
        }
        // rz faces (c = 0, 1)
        for (int c = 0; c < 2; ++c) {
            int f00 = gidx(i, j, k + c, N1, N2);
            int f10 = gidx(i + 1, j, k + c, N1, N2);
            int f01 = gidx(i, j + 1, k + c, N1, N2);
            SU2 Ua = load_su2(Ur, f00, NV), Ub = load_su2(Uz, f00, NV);
            SU2 Ua_b = load_su2(Ur, f01, NV), Ub_a = load_su2(Uz, f10, NV);
            SU2 P00, P10, P11, P01;
            face_P4(Ua, Ub, Ua_b, Ub_a, P00, P10, P11, P01);
            Vec3 Gc[2][2] = { {su2_G(P00), su2_G(P01)}, {su2_G(P10), su2_G(P11)} };
            Vec3 dG00, dG10, dG11, dG01;
            dG_face_4(P00, P10, Ua, Ub, Ub_a,
                      vscale(h, load_v3(Er, f00, NV)), vscale(h, load_v3(Ez, f00, NV)),
                      vscale(h, load_v3(Er, f01, NV)), vscale(h, load_v3(Ez, f10, NV)),
                      dG00, dG10, dG11, dG01);
            Vec3 dGc[2][2] = { {dG00, dG01}, {dG10, dG11} };
            for (int a = 0; a < 2; ++a) {
                for (int b = 0; b < 2; ++b) {
                    double ch = ch_c[a][b][c], dch = dch_c[a][b][c];
                    int ey_id = gidx(i + a, j + b, k, N1, N2);
                    int vid = gidx(i + a, j + b, k + c, N1, N2);
                    SU2 Uy_e = load_su2(Uy, ey_id, NV);
                    Vec3 E1 = vscale(dy, load_v3(Ey, ey_id, NV));
                    Vec3 g = Gc[a][b], dg = dGc[a][b];
                    Vec3 Ec = (c == 0) ? E1 : su2_adj_dag(Uy_e, E1);
                    atomicAdd(&Fcs_chi[vid], (3.0 * c_CS * 0.0625) * vdot(Ec, g));
                    if (ch == 0.0 && dch == 0.0) continue;
                    Vec3 v_rot, dv_rot;
                    if (c == 0) {
                        v_rot = g; dv_rot = dg;
                    } else {
                        v_rot = su2_adj(Uy_e, g);
                        dv_rot = vadd(su2_adj(Uy_e, dg), vcross(E1, v_rot));
                        if (ch != 0.0)
                            atomic_add_v3(Fcs_y, ey_id, NV, vscale(-3.0 * c_CS * 0.0625 * ch, vcross(E1, v_rot)));
                    }
                    atomic_add_v3(Fcs_y, ey_id, NV, vscale(-3.0 * c_CS * 0.0625, vadd(vscale(dch, v_rot), vscale(ch, dv_rot))));
                }
            }
        }
    }
}

__global__ void k_cs_forces_faces(
    int Nr, int Nz, int Ny, int NV, double h, double dy, double c_CS,
    const double* Ur, const double* Uz, const double* Uy,
    const double* X, const double* chi,
    const double* Er, const double* Ez, const double* Ey,
    const double* er, const double* ez, const double* ey,
    const double* p_rz, const double* p_ry, const double* p_zy,
    double* Fcs_r, double* Fcs_z, double* Fcs_y,
    double* Fcs_br, double* Fcs_bz, double* Fcs_by,
    double* Fcs_X, double* Fcs_chi
) {
    // 1 thread per vertex (i, j, k): processes the 3 faces anchored at (i, j, k):
    //   (r,z), (r,y), (z,y) — computes exact face weights W00..W11 (Terms 1 & 2),
    //   backprops to edges, computes dL_X (Term 2), dL_chi (Term 6), and curl_adj(fp) (Terms 3,5,6,7)!
    int N1 = Nz + 1, N2 = Ny + 1;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= NV) return;
    int j = tid % N1;
    int tmp = tid / N1;
    int k = tmp % N2;
    int i = tmp / N2;

    // Helper: P_t + (0.5/3)*(chi p)_t on edge e
    auto edge_r_val = [&](int ii, int jj, int kk) {
        int id0 = gidx(ii, jj, kk, N1, N2), id1 = gidx(ii + 1, jj, kk, N1, N2);
        Vec3 E1 = vscale(h, load_v3(Er, id0, NV));
        Vec3 Xs = vadd(load_v3(X, id0, NV), su2_adj(load_su2(Ur, id0, NV), load_v3(X, id1, NV)));
        double Pt = 0.25 * vdot(Xs, E1);
        double cpt = 0.5 * (chi[id0] + chi[id1]) * (h * er[id0]);
        return 3.0 * c_CS * Pt + 0.5 * c_CS * cpt;
    };
    auto edge_z_val = [&](int ii, int jj, int kk) {
        int id0 = gidx(ii, jj, kk, N1, N2), id1 = gidx(ii, jj + 1, kk, N1, N2);
        Vec3 E1 = vscale(h, load_v3(Ez, id0, NV));
        Vec3 Xs = vadd(load_v3(X, id0, NV), su2_adj(load_su2(Uz, id0, NV), load_v3(X, id1, NV)));
        double Pt = 0.25 * vdot(Xs, E1);
        double cpt = 0.5 * (chi[id0] + chi[id1]) * (h * ez[id0]);
        return 3.0 * c_CS * Pt + 0.5 * c_CS * cpt;
    };
    auto edge_y_val = [&](int ii, int jj, int kk) {
        int id0 = gidx(ii, jj, kk, N1, N2), id1 = gidx(ii, jj, kk + 1, N1, N2);
        Vec3 E1 = vscale(dy, load_v3(Ey, id0, NV));
        Vec3 Xs = vadd(load_v3(X, id0, NV), su2_adj(load_su2(Uy, id0, NV), load_v3(X, id1, NV)));
        double Pt = 0.25 * vdot(Xs, E1);
        double cpt = 0.5 * (chi[id0] + chi[id1]) * (dy * ey[id0]);
        return 3.0 * c_CS * Pt + 0.5 * c_CS * cpt;
    };

    // 1. (r, z) face at (i, j, k): i < Nr, j < Nz
    if (i < Nr && j < Nz) {
        int id00 = tid, id10 = gidx(i + 1, j, k, N1, N2);
        int id01 = gidx(i, j + 1, k, N1, N2), id11 = gidx(i + 1, j + 1, k, N1, N2);
        // Gather s_rz = wedge_adj_face(e1y) and fp_rz from adjacent cells kc = k-1 (c=1) and kc = k (c=0)
        double s_rz = 0.0, fp_rz = 0.0;
        Vec3 Wc[2][2] = { {v3(0,0,0), v3(0,0,0)}, {v3(0,0,0), v3(0,0,0)} };
        double ch00 = chi[id00], ch10 = chi[id10], ch01 = chi[id01], ch11 = chi[id11];
        double ch_f[2][2] = { {ch00, ch01}, {ch10, ch11} };
        double ch_avg = 0.25 * (ch00 + ch10 + ch01 + ch11);
        for (int c = 0; c < 2; ++c) {
            int kc = k - c;
            if (kc < 0 || kc >= Ny) continue;
            for (int a = 0; a < 2; ++a) {
                for (int b = 0; b < 2; ++b) {
                    int ey_id = gidx(i + a, j + b, kc, N1, N2);
                    double e1 = dy * ey[ey_id];
                    s_rz += 0.125 * e1;
                    fp_rz += 0.125 * edge_y_val(i + a, j + b, kc) + (0.5 * c_CS * 0.125) * ch_f[a][b] * e1;
                    if (ch_f[a][b] != 0.0) {
                        Vec3 E1 = vscale(dy, load_v3(Ey, ey_id, NV));
                        Vec3 Ec = (c == 0) ? E1 : su2_adj_dag(load_su2(Uy, ey_id, NV), E1);
                        Wc[a][b] = vadd(Wc[a][b], vscale(3.0 * c_CS * 0.125 * ch_f[a][b], Ec));
                    }
                }
            }
        }
        fp_rz += 0.5 * c_CS * s_rz * ch_avg;
        if (fp_rz != 0.0) {
            atomicAdd(&Fcs_bz[id10], fp_rz); atomicAdd(&Fcs_bz[id00], -fp_rz);
            atomicAdd(&Fcs_br[id01], -fp_rz); atomicAdd(&Fcs_br[id00], fp_rz);
        }
        // dL_chi (Term 6):
        double dc6 = (0.5 * c_CS * 0.25) * s_rz * p_rz[id00];
        if (dc6 != 0.0) {
            atomicAdd(&Fcs_chi[id00], dc6); atomicAdd(&Fcs_chi[id10], dc6);
            atomicAdd(&Fcs_chi[id01], dc6); atomicAdd(&Fcs_chi[id11], dc6);
        }
        // Term 2 Wc & dL_X (skip entire plaquette + backprop when both s_rz and Wc are zero!):
        double w2 = 3.0 * c_CS * 0.25 * s_rz;
        double wc_mag = fabs(w2) + fabs(ch00) + fabs(ch10) + fabs(ch01) + fabs(ch11);
        if (wc_mag > 0.0) {
            SU2 Ua = load_su2(Ur, id00, NV), Ub = load_su2(Uz, id00, NV);
            SU2 Ua_b = load_su2(Ur, id01, NV), Ub_a = load_su2(Uz, id10, NV);
            SU2 P00, P10, P11, P01;
            face_P4(Ua, Ub, Ua_b, Ub_a, P00, P10, P11, P01);
            if (w2 != 0.0) {
                Wc[0][0] = vadd(Wc[0][0], vscale(w2, load_v3(X, id00, NV)));
                Wc[1][0] = vadd(Wc[1][0], vscale(w2, load_v3(X, id10, NV)));
                Wc[0][1] = vadd(Wc[0][1], vscale(w2, load_v3(X, id01, NV)));
                Wc[1][1] = vadd(Wc[1][1], vscale(w2, load_v3(X, id11, NV)));
                atomic_add_v3(Fcs_X, id00, NV, vscale(0.5 * w2, su2_G(P00)));
                atomic_add_v3(Fcs_X, id10, NV, vscale(0.5 * w2, su2_G(P10)));
                atomic_add_v3(Fcs_X, id01, NV, vscale(0.5 * w2, su2_G(P01)));
                atomic_add_v3(Fcs_X, id11, NV, vscale(0.5 * w2, su2_G(P11)));
            }
            Vec3 ga, gb, ga_b, gb_a;
            backprop_face_4(Wc[0][0], Wc[1][0], Wc[1][1], Wc[0][1], P00, P10, P01, Ua, Ub, Ua_b, Ub_a, ga, gb, ga_b, gb_a);
            atomic_add_v3(Fcs_r, id00, NV, ga); atomic_add_v3(Fcs_z, id00, NV, gb);
            atomic_add_v3(Fcs_r, id01, NV, ga_b); atomic_add_v3(Fcs_z, id10, NV, gb_a);
        }
    }

    // 2. (r, y) face at (i, j, k): i < Nr, k < Ny
    if (i < Nr && k < Ny) {
        int id00 = tid, id10 = gidx(i + 1, j, k, N1, N2);
        int id01 = gidx(i, j, k + 1, N1, N2), id11 = gidx(i + 1, j, k + 1, N1, N2);
        double s_ry = 0.0, fp_ry = 0.0;
        Vec3 Wc[2][2] = { {v3(0,0,0), v3(0,0,0)}, {v3(0,0,0), v3(0,0,0)} };
        double ch00 = chi[id00], ch10 = chi[id10], ch01 = chi[id01], ch11 = chi[id11];
        double ch_f[2][2] = { {ch00, ch01}, {ch10, ch11} };
        double ch_avg = 0.25 * (ch00 + ch10 + ch01 + ch11);
        for (int b = 0; b < 2; ++b) {
            int jc = j - b;
            if (jc < 0 || jc >= Nz) continue;
            for (int a = 0; a < 2; ++a) {
                for (int c = 0; c < 2; ++c) {
                    int ez_id = gidx(i + a, jc, k + c, N1, N2);
                    double e1 = h * ez[ez_id];
                    s_ry -= 0.125 * e1;
                    fp_ry -= 0.125 * edge_z_val(i + a, jc, k + c) + (0.5 * c_CS * 0.125) * ch_f[a][c] * e1;
                    if (ch_f[a][c] != 0.0) {
                        Vec3 E1 = vscale(h, load_v3(Ez, ez_id, NV));
                        Vec3 Ec = (b == 0) ? E1 : su2_adj_dag(load_su2(Uz, ez_id, NV), E1);
                        Wc[a][c] = vsub(Wc[a][c], vscale(3.0 * c_CS * 0.125 * ch_f[a][c], Ec));
                    }
                }
            }
        }
        fp_ry += 0.5 * c_CS * s_ry * ch_avg;
        if (fp_ry != 0.0) {
            atomicAdd(&Fcs_by[id10], fp_ry); atomicAdd(&Fcs_by[id00], -fp_ry);
            atomicAdd(&Fcs_br[id01], -fp_ry); atomicAdd(&Fcs_br[id00], fp_ry);
        }
        double dc6 = (0.5 * c_CS * 0.25) * s_ry * p_ry[id00];
        if (dc6 != 0.0) {
            atomicAdd(&Fcs_chi[id00], dc6); atomicAdd(&Fcs_chi[id10], dc6);
            atomicAdd(&Fcs_chi[id01], dc6); atomicAdd(&Fcs_chi[id11], dc6);
        }
        double w2 = 3.0 * c_CS * 0.25 * s_ry;
        double wc_mag = fabs(w2) + fabs(ch00) + fabs(ch10) + fabs(ch01) + fabs(ch11);
        if (wc_mag > 0.0) {
            SU2 Ua = load_su2(Ur, id00, NV), Ub = load_su2(Uy, id00, NV);
            SU2 Ua_b = load_su2(Ur, id01, NV), Ub_a = load_su2(Uy, id10, NV);
            SU2 P00, P10, P11, P01;
            face_P4(Ua, Ub, Ua_b, Ub_a, P00, P10, P11, P01);
            if (w2 != 0.0) {
                Wc[0][0] = vadd(Wc[0][0], vscale(w2, load_v3(X, id00, NV)));
                Wc[1][0] = vadd(Wc[1][0], vscale(w2, load_v3(X, id10, NV)));
                Wc[0][1] = vadd(Wc[0][1], vscale(w2, load_v3(X, id01, NV)));
                Wc[1][1] = vadd(Wc[1][1], vscale(w2, load_v3(X, id11, NV)));
                atomic_add_v3(Fcs_X, id00, NV, vscale(0.5 * w2, su2_G(P00)));
                atomic_add_v3(Fcs_X, id10, NV, vscale(0.5 * w2, su2_G(P10)));
                atomic_add_v3(Fcs_X, id01, NV, vscale(0.5 * w2, su2_G(P01)));
                atomic_add_v3(Fcs_X, id11, NV, vscale(0.5 * w2, su2_G(P11)));
            }
            Vec3 ga, gb, ga_b, gb_a;
            backprop_face_4(Wc[0][0], Wc[1][0], Wc[1][1], Wc[0][1], P00, P10, P01, Ua, Ub, Ua_b, Ub_a, ga, gb, ga_b, gb_a);
            atomic_add_v3(Fcs_r, id00, NV, ga); atomic_add_v3(Fcs_y, id00, NV, gb);
            atomic_add_v3(Fcs_r, id01, NV, ga_b); atomic_add_v3(Fcs_y, id10, NV, gb_a);
        }
    }

    // 3. (z, y) face at (i, j, k): j < Nz, k < Ny
    if (j < Nz && k < Ny) {
        int id00 = tid, id10 = gidx(i, j + 1, k, N1, N2);
        int id01 = gidx(i, j, k + 1, N1, N2), id11 = gidx(i, j + 1, k + 1, N1, N2);
        double s_zy = 0.0, fp_zy = 0.0;
        Vec3 Wc[2][2] = { {v3(0,0,0), v3(0,0,0)}, {v3(0,0,0), v3(0,0,0)} };
        double ch00 = chi[id00], ch10 = chi[id10], ch01 = chi[id01], ch11 = chi[id11];
        double ch_f[2][2] = { {ch00, ch01}, {ch10, ch11} };
        double ch_avg = 0.25 * (ch00 + ch10 + ch01 + ch11);
        for (int a = 0; a < 2; ++a) {
            int ic = i - a;
            if (ic < 0 || ic >= Nr) continue;
            for (int b = 0; b < 2; ++b) {
                for (int c = 0; c < 2; ++c) {
                    int er_id = gidx(ic, j + b, k + c, N1, N2);
                    double e1 = h * er[er_id];
                    s_zy += 0.125 * e1;
                    fp_zy += 0.125 * edge_r_val(ic, j + b, k + c) + (0.5 * c_CS * 0.125) * ch_f[b][c] * e1;
                    if (ch_f[b][c] != 0.0) {
                        Vec3 E1 = vscale(h, load_v3(Er, er_id, NV));
                        Vec3 Ec = (a == 0) ? E1 : su2_adj_dag(load_su2(Ur, er_id, NV), E1);
                        Wc[b][c] = vadd(Wc[b][c], vscale(3.0 * c_CS * 0.125 * ch_f[b][c], Ec));
                    }
                }
            }
        }
        fp_zy += 0.5 * c_CS * s_zy * ch_avg;
        if (fp_zy != 0.0) {
            atomicAdd(&Fcs_by[id10], fp_zy); atomicAdd(&Fcs_by[id00], -fp_zy);
            atomicAdd(&Fcs_bz[id01], -fp_zy); atomicAdd(&Fcs_bz[id00], fp_zy);
        }
        double dc6 = (0.5 * c_CS * 0.25) * s_zy * p_zy[id00];
        if (dc6 != 0.0) {
            atomicAdd(&Fcs_chi[id00], dc6); atomicAdd(&Fcs_chi[id10], dc6);
            atomicAdd(&Fcs_chi[id01], dc6); atomicAdd(&Fcs_chi[id11], dc6);
        }
        if (i == 0) {
            // Axis i == 0: unwrapped pullback P_s[0] = 0.5 d_h a^3
            double wa = 3.0 * c_CS * 0.5 * s_zy;
            if (wa != 0.0) {
                atomicAdd(&Fcs_y[id10 + 2 * NV], wa);
                atomicAdd(&Fcs_y[id00 + 2 * NV], -wa);
                atomicAdd(&Fcs_z[id01 + 2 * NV], -wa);
                atomicAdd(&Fcs_z[id00 + 2 * NV], wa);
            }
        } else {
            double w2 = 3.0 * c_CS * 0.25 * s_zy;
            double wc_mag = fabs(w2) + fabs(ch00) + fabs(ch10) + fabs(ch01) + fabs(ch11);
            if (wc_mag > 0.0) {
                SU2 Ua = load_su2(Uz, id00, NV), Ub = load_su2(Uy, id00, NV);
                SU2 Ua_b = load_su2(Uz, id01, NV), Ub_a = load_su2(Uy, id10, NV);
                SU2 P00, P10, P11, P01;
                face_P4(Ua, Ub, Ua_b, Ub_a, P00, P10, P11, P01);
                if (w2 != 0.0) {
                    Wc[0][0] = vadd(Wc[0][0], vscale(w2, load_v3(X, id00, NV)));
                    Wc[1][0] = vadd(Wc[1][0], vscale(w2, load_v3(X, id10, NV)));
                    Wc[0][1] = vadd(Wc[0][1], vscale(w2, load_v3(X, id01, NV)));
                    Wc[1][1] = vadd(Wc[1][1], vscale(w2, load_v3(X, id11, NV)));
                    atomic_add_v3(Fcs_X, id00, NV, vscale(0.5 * w2, su2_G(P00)));
                    atomic_add_v3(Fcs_X, id10, NV, vscale(0.5 * w2, su2_G(P10)));
                    atomic_add_v3(Fcs_X, id01, NV, vscale(0.5 * w2, su2_G(P01)));
                    atomic_add_v3(Fcs_X, id11, NV, vscale(0.5 * w2, su2_G(P11)));
                }
                Vec3 ga, gb, ga_b, gb_a;
                backprop_face_4(Wc[0][0], Wc[1][0], Wc[1][1], Wc[0][1], P00, P10, P01, Ua, Ub, Ua_b, Ub_a, ga, gb, ga_b, gb_a);
                atomic_add_v3(Fcs_z, id00, NV, ga); atomic_add_v3(Fcs_y, id00, NV, gb);
                atomic_add_v3(Fcs_z, id01, NV, ga_b); atomic_add_v3(Fcs_y, id10, NV, gb_a);
            }
        }
    }
}

__global__ void k_cs_finalize_and_mask(
    int Nr, int Nz, int Ny, int NV, double h, double dy,
    const double* Er, const double* Ez, const double* Ey,
    const double* Pi_r, const double* Pi_z, const double* Pi_y,
    double* Fcs_r, double* Fcs_z, double* Fcs_y,
    double* Fcs_br, double* Fcs_bz, double* Fcs_by,
    double* Fcs_X, double* Fcs_chi
) {
    // Adds the Euler-Poincare commutator +(E1 x Pi_CS) and masks Dirichlet & axis BCs!
    int N1 = Nz + 1, N2 = Ny + 1;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= NV) return;
    int j = tid % N1;
    int tmp = tid / N1;
    int k = tmp % N2;
    int i = tmp / N2;

    if (i < Nr && j > 0 && j < Nz && k > 0 && k < Ny) {
        Vec3 fr = vadd(load_v3(Fcs_r, tid, NV), vcross(vscale(h, load_v3(Er, tid, NV)), load_v3(Pi_r, tid, NV)));
        store_v3(Fcs_r, tid, NV, fr);
    } else {
        store_v3(Fcs_r, tid, NV, v3(0, 0, 0));
        Fcs_br[tid] = 0.0;
    }

    if (i < Nr && j < Nz && k > 0 && k < Ny) {
        Vec3 fz = vadd(load_v3(Fcs_z, tid, NV), vcross(vscale(h, load_v3(Ez, tid, NV)), load_v3(Pi_z, tid, NV)));
        if (i == 0) { fz.x = 0.0; fz.y = 0.0; }
        store_v3(Fcs_z, tid, NV, fz);
    } else {
        store_v3(Fcs_z, tid, NV, v3(0, 0, 0));
        Fcs_bz[tid] = 0.0;
    }

    if (i < Nr && j > 0 && j < Nz && k < Ny) {
        Vec3 fy = vadd(load_v3(Fcs_y, tid, NV), vcross(vscale(dy, load_v3(Ey, tid, NV)), load_v3(Pi_y, tid, NV)));
        if (i == 0) { fy.x = 0.0; fy.y = 0.0; }
        store_v3(Fcs_y, tid, NV, fy);
    } else {
        store_v3(Fcs_y, tid, NV, v3(0, 0, 0));
        Fcs_by[tid] = 0.0;
    }

    if (!(i > 0 && i < Nr && j > 0 && j < Nz && k > 0 && k < Ny)) {
        store_v3(Fcs_X, tid, NV, v3(0, 0, 0));
        Fcs_chi[tid] = 0.0;
    }
}

// ============================================================================
// KERNEL 7: Velocity-Verlet Kick & Exact Lie-Group Drift
// ============================================================================
__global__ void k_kick_add(
    int Nr, int Nz, int Ny, int NV, double dt_kick, double h, double dy, double C0,
    const double* wrV, const double* wrE, const double* wirV,
    const double* wzV, const double* wzE, const double* wyV, const double* wyE,
    const double* Er0, const double* Ez0, const double* Ey0,
    const double* er0, const double* ez0, const double* ey0,
    const double* Eph0, const double* eph0,
    const double* Ar, const double* Az, const double* Ay,
    const double* ar, const double* az, const double* ay,
    const double* Aph, const double* aph,
    const double* Fcs_r, const double* Fcs_z, const double* Fcs_y,
    const double* Fcs_br, const double* Fcs_bz, const double* Fcs_by,
    const double* Fcs_X, const double* Fcs_chi,
    double* Er_out, double* Ez_out, double* Ey_out,
    double* er_out, double* ez_out, double* ey_out,
    double* Eph_out, double* eph_out
) {
    int N1 = Nz + 1, N2 = Ny + 1;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= NV) return;
    int j = tid % N1;
    int tmp = tid / N1;
    int k = tmp % N2;
    int i = tmp / N2;

    if (i < Nr && j > 0 && j < Nz && k > 0 && k < Ny) {
        double invM = h / (C0 * wrE[i] * wzV[j] * wyV[k]);
        Vec3 a = vadd(load_v3(Ar, tid, NV), vscale(invM, load_v3(Fcs_r, tid, NV)));
        store_v3(Er_out, tid, NV, vadd(load_v3(Er0, tid, NV), vscale(dt_kick, a)));
        er_out[tid] = er0[tid] + dt_kick * (ar[tid] + invM * Fcs_br[tid]);
    } else {
        store_v3(Er_out, tid, NV, v3(0, 0, 0));
        er_out[tid] = 0.0;
    }

    if (i < Nr && j < Nz && k > 0 && k < Ny) {
        double invM = h / (C0 * wrV[i] * wzE[j] * wyV[k]);
        Vec3 a = vadd(load_v3(Az, tid, NV), vscale(invM, load_v3(Fcs_z, tid, NV)));
        Vec3 eo = vadd(load_v3(Ez0, tid, NV), vscale(dt_kick, a));
        if (i == 0) { eo.x = 0.0; eo.y = 0.0; }
        store_v3(Ez_out, tid, NV, eo);
        ez_out[tid] = ez0[tid] + dt_kick * (az[tid] + invM * Fcs_bz[tid]);
    } else {
        store_v3(Ez_out, tid, NV, v3(0, 0, 0));
        ez_out[tid] = 0.0;
    }

    if (i < Nr && j > 0 && j < Nz && k < Ny) {
        double invM = dy / (C0 * wrV[i] * wzV[j] * wyE[k]);
        Vec3 a = vadd(load_v3(Ay, tid, NV), vscale(invM, load_v3(Fcs_y, tid, NV)));
        Vec3 eo = vadd(load_v3(Ey0, tid, NV), vscale(dt_kick, a));
        if (i == 0) { eo.x = 0.0; eo.y = 0.0; }
        store_v3(Ey_out, tid, NV, eo);
        ey_out[tid] = ey0[tid] + dt_kick * (ay[tid] + invM * Fcs_by[tid]);
    } else {
        store_v3(Ey_out, tid, NV, v3(0, 0, 0));
        ey_out[tid] = 0.0;
    }

    if (i > 0 && i < Nr && j > 0 && j < Nz && k > 0 && k < Ny) {
        double invM = 1.0 / (C0 * wirV[i] * wzV[j] * wyV[k]);
        Vec3 a = vadd(load_v3(Aph, tid, NV), vscale(invM, load_v3(Fcs_X, tid, NV)));
        store_v3(Eph_out, tid, NV, vadd(load_v3(Eph0, tid, NV), vscale(dt_kick, a)));
        eph_out[tid] = eph0[tid] + dt_kick * (aph[tid] + invM * Fcs_chi[tid]);
    } else {
        store_v3(Eph_out, tid, NV, v3(0, 0, 0));
        eph_out[tid] = 0.0;
    }
}

__global__ void k_verlet_drift(
    int Nr, int Nz, int Ny, int NV, double dt, double h, double dy,
    const double* Er, const double* Ez, const double* Ey,
    const double* er, const double* ez, const double* ey,
    const double* Eph, const double* eph,
    double* Ur, double* Uz, double* Uy,
    double* a3z, double* a3y,
    double* br, double* bz, double* by,
    double* X, double* chi
) {
    int N1 = Nz + 1, N2 = Ny + 1;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= NV) return;
    int j = tid % N1;
    int tmp = tid / N1;
    int k = tmp % N2;
    int i = tmp / N2;

    if (i < Nr && j > 0 && j < Nz && k > 0 && k < Ny) {
        SU2 U = su2_mul(su2_exp(vscale(dt * h, load_v3(Er, tid, NV))), load_su2(Ur, tid, NV));
        store_su2(Ur, tid, NV, su2_renorm(U));
        br[tid] += dt * h * er[tid];
    }
    if (i < Nr && j < Nz && k > 0 && k < Ny) {
        Vec3 th = vscale(dt * h, load_v3(Ez, tid, NV));
        if (i == 0) {
            int idx2 = k * N1 + j;
            a3z[idx2] += th.z;
            double half = 0.5 * a3z[idx2];
            SU2 U = {cos(half), -sin(half), 0.0, 0.0};
            store_su2(Uz, tid, NV, U);
        } else {
            SU2 U = su2_mul(su2_exp(th), load_su2(Uz, tid, NV));
            store_su2(Uz, tid, NV, su2_renorm(U));
        }
        bz[tid] += dt * h * ez[tid];
    }
    if (i < Nr && j > 0 && j < Nz && k < Ny) {
        Vec3 th = vscale(dt * dy, load_v3(Ey, tid, NV));
        if (i == 0) {
            int idx2 = k * N1 + j;
            a3y[idx2] += th.z;
            double half = 0.5 * a3y[idx2];
            SU2 U = {cos(half), -sin(half), 0.0, 0.0};
            store_su2(Uy, tid, NV, U);
        } else {
            SU2 U = su2_mul(su2_exp(th), load_su2(Uy, tid, NV));
            store_su2(Uy, tid, NV, su2_renorm(U));
        }
        by[tid] += dt * dy * ey[tid];
    }
    if (i > 0 && i < Nr && j > 0 && j < Nz && k > 0 && k < Ny) {
        store_v3(X, tid, NV, vadd(load_v3(X, tid, NV), vscale(dt, load_v3(Eph, tid, NV))));
        chi[tid] += dt * eph[tid];
    }
}

// ============================================================================
// KERNEL 8: Exact Discrete Gauss Residual, SPD Operator A = B_h M_E^-1 B_h^dag,
//           Exact Parallel-Transported y-Line Thomas Preconditioner, & Projection
// ============================================================================
__global__ void k_gauss_resid(
    int Nr, int Nz, int Ny, int NV, double h, double dy, double C0, double c_CS,
    const double* wrV, const double* wrE, const double* wirV,
    const double* wzV, const double* wzE, const double* wyV, const double* wyE,
    const double* Ur, const double* Uz, const double* Uy,
    const double* X, const double* chi,
    const double* Er, const double* Ez, const double* Ey,
    const double* er, const double* ez, const double* ey, const double* Eph,
    const double* Ps_rz, const double* Ps_ry, const double* Ps_zy,
    const double* p_rz, const double* p_ry, const double* p_zy,
    const double* Pi_r, const double* Pi_z, const double* Pi_y,
    const double* pi34_r, const double* pi34_z, const double* pi34_y,
    double* Gh, double* Qh_out
) {
    // Gh and Qh_out have layout (4, NV): 0,1,2 = SU(2), 3 = U(1)
    int N1 = Nz + 1, N2 = Ny + 1;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= NV) return;
    int j = tid % N1;
    int tmp = tid / N1;
    int k = tmp % N2;
    int i = tmp / N2;

    // Dirichlet boundaries: i==Nr, j==0, j==Nz, k==0, k==Ny
    if (i == Nr || j == 0 || j == Nz || k == 0 || k == Ny) {
        for (int c = 0; c < 4; ++c) { Gh[tid + c * NV] = 0.0; Qh_out[tid + c * NV] = 0.0; }
        return;
    }

    double inv_h = 1.0 / h, inv_dy = 1.0 / dy;
    Vec3 Bh = v3(0, 0, 0), Qh = v3(0, 0, 0);
    double bh0 = 0.0, qh0 = 0.0;

    // r-edges: out (i), in (i-1 if i > 0)
    {
        double mr = C0 * wrE[i] * wzV[j] * wyV[k] * inv_h;
        Bh = vadd(Bh, vscale(mr, load_v3(Er, tid, NV)));
        Qh = vsub(Qh, load_v3(Pi_r, tid, NV));
        bh0 += mr * er[tid];
        qh0 -= pi34_r[tid];
        if (i > 0) {
            int im = gidx(i - 1, j, k, N1, N2);
            double mrm = C0 * wrE[i - 1] * wzV[j] * wyV[k] * inv_h;
            SU2 Um = load_su2(Ur, im, NV);
            Bh = vsub(Bh, vscale(mrm, su2_adj_dag(Um, load_v3(Er, im, NV))));
            Qh = vadd(Qh, su2_adj_dag(Um, load_v3(Pi_r, im, NV)));
            bh0 -= mrm * er[im];
            qh0 += pi34_r[im];
        }
    }
    // z-edges: out (j), in (j-1)
    {
        double mz = C0 * wrV[i] * wzE[j] * wyV[k] * inv_h;
        Bh = vadd(Bh, vscale(mz, load_v3(Ez, tid, NV)));
        Qh = vsub(Qh, load_v3(Pi_z, tid, NV));
        bh0 += mz * ez[tid];
        qh0 -= pi34_z[tid];
        int jm = gidx(i, j - 1, k, N1, N2);
        double mzm = C0 * wrV[i] * wzE[j - 1] * wyV[k] * inv_h;
        SU2 Um = load_su2(Uz, jm, NV);
        Bh = vsub(Bh, vscale(mzm, su2_adj_dag(Um, load_v3(Ez, jm, NV))));
        Qh = vadd(Qh, su2_adj_dag(Um, load_v3(Pi_z, jm, NV)));
        bh0 -= mzm * ez[jm];
        qh0 += pi34_z[jm];
    }
    // y-edges: out (k), in (k-1)
    {
        double my = C0 * wrV[i] * wzV[j] * wyE[k] * inv_dy;
        Bh = vadd(Bh, vscale(my, load_v3(Ey, tid, NV)));
        Qh = vsub(Qh, load_v3(Pi_y, tid, NV));
        bh0 += my * ey[tid];
        qh0 -= pi34_y[tid];
        int km = gidx(i, j, k - 1, N1, N2);
        double mym = C0 * wrV[i] * wzV[j] * wyE[k - 1] * inv_dy;
        SU2 Um = load_su2(Uy, km, NV);
        Bh = vsub(Bh, vscale(mym, su2_adj_dag(Um, load_v3(Ey, km, NV))));
        Qh = vadd(Qh, su2_adj_dag(Um, load_v3(Pi_y, km, NV)));
        bh0 -= mym * ey[km];
        qh0 += pi34_y[km];
    }
    // Angular term at i > 0:
    if (i > 0) {
        double mp = C0 * wirV[i] * wzV[j] * wyV[k];
        Bh = vadd(Bh, vscale(mp, vcross(load_v3(X, tid, NV), load_v3(Eph, tid, NV))));
    }

    // U(1) cell charge: -c_CS * (1/8) * sum_{C ni v} (3 d_h P_s + 0.5 d_h (chi p)_s)
    for (int a = 0; a < 2; ++a) {
        int ic = i - a;
        if (ic < 0 || ic >= Nr) continue;
        for (int b = 0; b < 2; ++b) {
            int jc = j - b;
            if (jc < 0 || jc >= Nz) continue;
            for (int c = 0; c < 2; ++c) {
                int kc = k - c;
                if (kc < 0 || kc >= Ny) continue;
                int c000 = gidx(ic, jc, kc, N1, N2);
                int c100 = gidx(ic + 1, jc, kc, N1, N2);
                int c010 = gidx(ic, jc + 1, kc, N1, N2);
                int c001 = gidx(ic, jc, kc + 1, N1, N2);
                double dPs = (Ps_zy[c100] - Ps_zy[c000]) - (Ps_ry[c010] - Ps_ry[c000]) + (Ps_rz[c001] - Ps_rz[c000]);
                // (chi p)_s face averages for cell (ic, jc, kc)
                double cp_zy0 = 0.25 * (chi[c000] + chi[c010] + chi[c001] + chi[gidx(ic, jc+1, kc+1, N1, N2)]) * p_zy[c000];
                double cp_zy1 = 0.25 * (chi[c100] + chi[gidx(ic+1, jc+1, kc, N1, N2)] + chi[gidx(ic+1, jc, kc+1, N1, N2)] + chi[gidx(ic+1, jc+1, kc+1, N1, N2)]) * p_zy[c100];
                double cp_ry0 = 0.25 * (chi[c000] + chi[c100] + chi[c001] + chi[gidx(ic+1, jc, kc+1, N1, N2)]) * p_ry[c000];
                double cp_ry1 = 0.25 * (chi[c010] + chi[gidx(ic+1, jc+1, kc, N1, N2)] + chi[gidx(ic, jc+1, kc+1, N1, N2)] + chi[gidx(ic+1, jc+1, kc+1, N1, N2)]) * p_ry[c010];
                double cp_rz0 = 0.25 * (chi[c000] + chi[c100] + chi[c010] + chi[gidx(ic+1, jc+1, kc, N1, N2)]) * p_rz[c000];
                double cp_rz1 = 0.25 * (chi[c001] + chi[gidx(ic+1, jc, kc+1, N1, N2)] + chi[gidx(ic, jc+1, kc+1, N1, N2)] + chi[gidx(ic+1, jc+1, kc+1, N1, N2)]) * p_rz[c001];
                double dcp = (cp_zy1 - cp_zy0) - (cp_ry1 - cp_ry0) + (cp_rz1 - cp_rz0);
                qh0 += (-c_CS * 0.125) * (3.0 * dPs + 0.5 * dcp);
            }
        }
    }

    Vec3 Gv = vsub(Bh, Qh);
    if (i == 0) { Gv.x = 0.0; Gv.y = 0.0; Qh.x = 0.0; Qh.y = 0.0; }
    store_v3(Gh, tid, NV, Gv);
    Gh[tid + 3 * NV] = bh0 - qh0;
    store_v3(Qh_out, tid, NV, Qh);
    Qh_out[tid + 3 * NV] = qh0;
}

__global__ void k_gauss_apply_A(
    int Nr, int Nz, int Ny, int NV, double h, double dy, double C0,
    const double* wrV, const double* wrE, const double* wirV,
    const double* wzV, const double* wzE, const double* wyV, const double* wyE,
    const double* Ur, const double* Uz, const double* Uy, const double* X,
    const double* lam, double* out
) {
    // Exact SPD operator A = B_h M_E^-1 B_h^dag acting on lam (4, NV).
    // Note: (M_E^-1 B_h^dag lam)_edge = (lam_v - U lam_{v+a} U^dag) / h_a  (for SU2)
    //       (M_E^-1 B_h^dag lam)_site = lam_v x X_v
    //       (M_E^-1 B_h^dag lam)_u1   = (lam0_v - lam0_{v+a}) / h_a
    // Verify symmetry: <u, B M^-1 B^dag v> = sum_e (M_e/h^2) |u_v - U u_{v+a} U^dag|^2 + sum_v M_p |u_v x X_v|^2 >= 0!
    int N1 = Nz + 1, N2 = Ny + 1;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= NV) return;
    int j = tid % N1;
    int tmp = tid / N1;
    int k = tmp % N2;
    int i = tmp / N2;

    if (i == Nr || j == 0 || j == Nz || k == 0 || k == Ny) {
        for (int c = 0; c < 4; ++c) out[tid + c * NV] = 0.0;
        return;
    }

    double inv_h2 = 1.0 / (h * h), inv_dy2 = 1.0 / (dy * dy);
    Vec3 lv = load_v3(lam, tid, NV);
    if (i == 0) { lv.x = 0.0; lv.y = 0.0; }
    double l0 = lam[tid + 3 * NV];

    Vec3 res = v3(0, 0, 0);
    double r0 = 0.0;

    // r-edges: out (i), in (i-1)
    {
        int ip = gidx(i + 1, j, k, N1, N2);
        double w = C0 * wrE[i] * wzV[j] * wyV[k] * inv_h2;
        SU2 U = load_su2(Ur, tid, NV);
        Vec3 lp = load_v3(lam, ip, NV);
        res = vadd(res, vscale(w, vsub(lv, su2_adj(U, lp))));
        r0 += w * (l0 - lam[ip + 3 * NV]);
        if (i > 0) {
            int im = gidx(i - 1, j, k, N1, N2);
            double wm = C0 * wrE[i - 1] * wzV[j] * wyV[k] * inv_h2;
            SU2 Um = load_su2(Ur, im, NV);
            Vec3 lm = load_v3(lam, im, NV);
            if (i - 1 == 0) { lm.x = 0.0; lm.y = 0.0; }
            res = vadd(res, vscale(wm, vsub(lv, su2_adj_dag(Um, lm))));
            r0 += wm * (l0 - lam[im + 3 * NV]);
        }
    }
    // z-edges: out (j), in (j-1)
    {
        int jp = gidx(i, j + 1, k, N1, N2);
        double w = C0 * wrV[i] * wzE[j] * wyV[k] * inv_h2;
        SU2 U = load_su2(Uz, tid, NV);
        Vec3 lp = load_v3(lam, jp, NV);
        if (i == 0) { lp.x = 0.0; lp.y = 0.0; }
        res = vadd(res, vscale(w, vsub(lv, su2_adj(U, lp))));
        r0 += w * (l0 - lam[jp + 3 * NV]);

        int jm = gidx(i, j - 1, k, N1, N2);
        double wm = C0 * wrV[i] * wzE[j - 1] * wyV[k] * inv_h2;
        SU2 Um = load_su2(Uz, jm, NV);
        Vec3 lm = load_v3(lam, jm, NV);
        if (i == 0) { lm.x = 0.0; lm.y = 0.0; }
        res = vadd(res, vscale(wm, vsub(lv, su2_adj_dag(Um, lm))));
        r0 += wm * (l0 - lam[jm + 3 * NV]);
    }
    // y-edges: out (k), in (k-1)
    {
        int kp = gidx(i, j, k + 1, N1, N2);
        double w = C0 * wrV[i] * wzV[j] * wyE[k] * inv_dy2;
        SU2 U = load_su2(Uy, tid, NV);
        Vec3 lp = load_v3(lam, kp, NV);
        if (i == 0) { lp.x = 0.0; lp.y = 0.0; }
        res = vadd(res, vscale(w, vsub(lv, su2_adj(U, lp))));
        r0 += w * (l0 - lam[kp + 3 * NV]);

        int km = gidx(i, j, k - 1, N1, N2);
        double wm = C0 * wrV[i] * wzV[j] * wyE[k - 1] * inv_dy2;
        SU2 Um = load_su2(Uy, km, NV);
        Vec3 lm = load_v3(lam, km, NV);
        if (i == 0) { lm.x = 0.0; lm.y = 0.0; }
        res = vadd(res, vscale(wm, vsub(lv, su2_adj_dag(Um, lm))));
        r0 += wm * (l0 - lam[km + 3 * NV]);
    }
    // Angular site term at i > 0: M_p * (X x (lv x X)) = M_p * (|X|^2 lv - (X.lv) X)
    if (i > 0) {
        double mp = C0 * wirV[i] * wzV[j] * wyV[k];
        Vec3 Xv = load_v3(X, tid, NV);
        res = vadd(res, vscale(mp, vcross(Xv, vcross(lv, Xv))));
    }

    if (i == 0) { res.x = 0.0; res.y = 0.0; }
    store_v3(out, tid, NV, res);
    out[tid + 3 * NV] = r0;
}

__global__ void k_gauss_yline_precond(
    int Nr, int Nz, int Ny, int NV, double h, double dy, double C0,
    const double* wrV, const double* wrE, const double* wirV,
    const double* wzV, const double* wzE, const double* wyV, const double* wyE,
    const double* Uy, const double* X,
    const double* r_in, double* z_out
) {
    // Exact SPD y-line parallel-transported Thomas block-Jacobi preconditioner!
    // 1 thread per column (i, j): 0 <= i < Nr, 1 <= j < Nz. Supports Ny <= 64!
    int N1 = Nz + 1, N2 = Ny + 1;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int Ncol = Nr * (Nz - 1);
    if (col >= Ncol) return;
    int i = col / (Nz - 1);
    int j = (col % (Nz - 1)) + 1;

    int M = Ny - 1; // interior y-nodes k = 1 .. Ny-1
    double inv_h2 = 1.0 / (h * h), inv_dy2 = 1.0 / (dy * dy);
    double w_rz_base = C0 * (
        (wrE[i] + ((i > 0) ? wrE[i - 1] : 0.0)) * wzV[j]
      + wrV[i] * (wzE[j] + wzE[j - 1])
    ) * inv_h2;
    double w_y_col = C0 * wrV[i] * wzV[j] * inv_dy2;

    // Parallel-transport along y from k=0 using L_k = Uy(0)..Uy(k-1) so Uy becomes identity!
    SU2 Lk[64];
    double off[64];   // sub/super diagonal -w_y_col * wyE[k] between k and k+1 (1-based)
    double d_su[64], d_u1[64];
    double rhs0[64], rhs1[64], rhs2[64], rhs3[64];

    SU2 L = load_su2(Uy, gidx(i, j, 0, N1, N2), NV);
    for (int m = 0; m < M; ++m) {
        int k = m + 1;
        int id = gidx(i, j, k, N1, N2);
        Lk[m] = L;
        double d0 = w_rz_base * wyV[k] + w_y_col * (wyE[k] + wyE[k - 1]);
        d_u1[m] = d0;
        double d_ang = 0.0;
        if (i > 0) {
            Vec3 Xv = load_v3(X, id, NV);
            // Isotropic SPD upper bound on X x (lam x X) = (2/3) M_p |X|^2 (strictly SPD, decouples 3 comps!)
            d_ang = (2.0 / 3.0) * C0 * wirV[i] * wzV[j] * wyV[k] * vdot(Xv, Xv);
        }
        d_su[m] = d0 + d_ang;
        off[m] = -w_y_col * wyE[k];

        Vec3 rv = load_v3(r_in, id, NV);
        if (i == 0) { rv.x = 0.0; rv.y = 0.0; }
        Vec3 r_pt = su2_adj(L, rv);
        rhs0[m] = r_pt.x; rhs1[m] = r_pt.y; rhs2[m] = r_pt.z;
        rhs3[m] = r_in[id + 3 * NV];
        if (m + 1 < M) L = su2_mul(L, load_su2(Uy, id, NV));
    }

    // Thomas solve for SU(2) (3 components share exact same SPD tridiagonal matrix!)
    double c_su[64], c_u1[64];
    {
        double inv = 1.0 / d_su[0];
        c_su[0] = off[0] * inv;
        rhs0[0] *= inv; rhs1[0] *= inv; rhs2[0] *= inv;
        for (int m = 1; m < M; ++m) {
            double o = off[m - 1];
            double inv_m = 1.0 / (d_su[m] - o * c_su[m - 1]);
            c_su[m] = (m + 1 < M) ? (off[m] * inv_m) : 0.0;
            rhs0[m] = (rhs0[m] - o * rhs0[m - 1]) * inv_m;
            rhs1[m] = (rhs1[m] - o * rhs1[m - 1]) * inv_m;
            rhs2[m] = (rhs2[m] - o * rhs2[m - 1]) * inv_m;
        }
        for (int m = M - 2; m >= 0; --m) {
            double c = c_su[m];
            rhs0[m] -= c * rhs0[m + 1];
            rhs1[m] -= c * rhs1[m + 1];
            rhs2[m] -= c * rhs2[m + 1];
        }
    }
    // Thomas solve for U(1)
    {
        double inv = 1.0 / d_u1[0];
        c_u1[0] = off[0] * inv;
        rhs3[0] *= inv;
        for (int m = 1; m < M; ++m) {
            double o = off[m - 1];
            double inv_m = 1.0 / (d_u1[m] - o * c_u1[m - 1]);
            c_u1[m] = (m + 1 < M) ? (off[m] * inv_m) : 0.0;
            rhs3[m] = (rhs3[m] - o * rhs3[m - 1]) * inv_m;
        }
        for (int m = M - 2; m >= 0; --m) {
            rhs3[m] -= c_u1[m] * rhs3[m + 1];
        }
    }

    // Parallel-transport back and write z_out
    for (int m = 0; m < M; ++m) {
        int id = gidx(i, j, m + 1, N1, N2);
        Vec3 zv = su2_adj_dag(Lk[m], v3(rhs0[m], rhs1[m], rhs2[m]));
        if (i == 0) { zv.x = 0.0; zv.y = 0.0; }
        store_v3(z_out, id, NV, zv);
        z_out[id + 3 * NV] = rhs3[m];
    }
}

__global__ void k_gauss_project(
    int Nr, int Nz, int Ny, int NV, double h, double dy,
    const double* Ur, const double* Uz, const double* Uy, const double* X,
    const double* lam,
    double* Er, double* Ez, double* Ey,
    double* er, double* ez, double* ey, double* Eph
) {
    // E <- E - M_E^-1 B_h^dag lam
    int N1 = Nz + 1, N2 = Ny + 1;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= NV) return;
    int j = tid % N1;
    int tmp = tid / N1;
    int k = tmp % N2;
    int i = tmp / N2;

    double inv_h = 1.0 / h, inv_dy = 1.0 / dy;
    Vec3 lv = load_v3(lam, tid, NV);
    if (i == 0) { lv.x = 0.0; lv.y = 0.0; }
    double l0 = lam[tid + 3 * NV];

    if (i < Nr && j > 0 && j < Nz && k > 0 && k < Ny) {
        int ip = gidx(i + 1, j, k, N1, N2);
        SU2 U = load_su2(Ur, tid, NV);
        Vec3 dE = vscale(inv_h, vsub(lv, su2_adj(U, load_v3(lam, ip, NV))));
        store_v3(Er, tid, NV, vsub(load_v3(Er, tid, NV), dE));
        er[tid] -= inv_h * (l0 - lam[ip + 3 * NV]);
    }
    if (i < Nr && j < Nz && k > 0 && k < Ny) {
        int jp = gidx(i, j + 1, k, N1, N2);
        SU2 U = load_su2(Uz, tid, NV);
        Vec3 lp = load_v3(lam, jp, NV);
        if (i == 0) { lp.x = 0.0; lp.y = 0.0; }
        Vec3 dE = vscale(inv_h, vsub(lv, su2_adj(U, lp)));
        Vec3 En = vsub(load_v3(Ez, tid, NV), dE);
        if (i == 0) { En.x = 0.0; En.y = 0.0; }
        store_v3(Ez, tid, NV, En);
        ez[tid] -= inv_h * (l0 - lam[jp + 3 * NV]);
    }
    if (i < Nr && j > 0 && j < Nz && k < Ny) {
        int kp = gidx(i, j, k + 1, N1, N2);
        SU2 U = load_su2(Uy, tid, NV);
        Vec3 lp = load_v3(lam, kp, NV);
        if (i == 0) { lp.x = 0.0; lp.y = 0.0; }
        Vec3 dE = vscale(inv_dy, vsub(lv, su2_adj(U, lp)));
        Vec3 En = vsub(load_v3(Ey, tid, NV), dE);
        if (i == 0) { En.x = 0.0; En.y = 0.0; }
        store_v3(Ey, tid, NV, En);
        ey[tid] -= inv_dy * (l0 - lam[kp + 3 * NV]);
    }
    if (i > 0 && i < Nr && j > 0 && j < Nz && k > 0 && k < Ny) {
        Vec3 dEp = vcross(lv, load_v3(X, tid, NV));
        store_v3(Eph, tid, NV, vsub(load_v3(Eph, tid, NV), dEp));
    }
}

// ============================================================================
// KERNEL 9: Total Kinetic Energy, Total Energy, and Localized H_chi1/2 + P1/2_var
// ============================================================================
__global__ void k_energy_and_pvar(
    int Nr, int Nz, int Ny, int NV, double h, double dy, double C0, double fm2,
    const double* wrV, const double* wrE, const double* wirV, const double* wirE,
    const double* wzV, const double* wzE, const double* wyV, const double* wyE,
    const double* Ur, const double* Uz, const double* Uy, const double* Ustar,
    const double* X, const double* chi,
    const double* Er, const double* Ez, const double* Ey,
    const double* er, const double* ez, const double* ey,
    const double* Eph, const double* eph,
    const double* p_rz, const double* p_ry, const double* p_zy,
    const double* Fcs_r, const double* Fcs_z, const double* Fcs_y,
    const double* Fcs_br, const double* Fcs_bz, const double* Fcs_by,
    const double* Fcs_X, const double* Fcs_chi,
    const double* chi1V, const double* chi1R, const double* chi1Z, const double* chi1RZ,
    const double* chi2V, const double* chi2R, const double* chi2Z, const double* chi2RZ,
    double* out_sums // [T_tot, H_tot, H_chi1, H_chi2, P1_var, P2_var] (length 6, zeroed before call)
) {
    int N1 = Nz + 1, N2 = Ny + 1;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= NV) return;
    int j = tid % N1;
    int tmp = tid / N1;
    int k = tmp % N2;
    int i = tmp / N2;

    int ij = i * N1 + j;
    double c1V = chi1V[ij], c1R = chi1R[ij], c1Z = chi1Z[ij], c1RZ = chi1RZ[ij];
    double c2V = chi2V[ij], c2R = chi2R[ij], c2Z = chi2Z[ij], c2RZ = chi2RZ[ij];

    double T_loc = 0.0, V_loc = 0.0;
    double H1_loc = 0.0, H2_loc = 0.0;
    double P1_loc = 0.0, P2_loc = 0.0;

    double inv_h2 = 1.0 / (h * h), inv_dy2 = 1.0 / (dy * dy);
    double inv_h4 = inv_h2 * inv_h2, inv_h2dy2 = inv_h2 * inv_dy2;

    // 1. Kinetic + CS commutator
    if (i < Nr && j > 0 && j < Nz && k > 0 && k < Ny) {
        Vec3 E = load_v3(Er, tid, NV); double e0 = er[tid];
        double tk = 0.5 * C0 * wrE[i] * wzV[j] * wyV[k] * (vdot(E, E) + e0 * e0);
        T_loc += tk; H1_loc += c1R * tk; H2_loc += c2R * tk;
        double pcs = -(vdot(vscale(h, E), load_v3(Fcs_r, tid, NV)) + (h * e0) * Fcs_br[tid]);
        P1_loc += c1R * pcs; P2_loc += c2R * pcs;
    }
    if (i < Nr && j < Nz && k > 0 && k < Ny) {
        Vec3 E = load_v3(Ez, tid, NV); double e0 = ez[tid];
        double tk = 0.5 * C0 * wrV[i] * wzE[j] * wyV[k] * (vdot(E, E) + e0 * e0);
        T_loc += tk; H1_loc += c1Z * tk; H2_loc += c2Z * tk;
        double pcs = -(vdot(vscale(h, E), load_v3(Fcs_z, tid, NV)) + (h * e0) * Fcs_bz[tid]);
        P1_loc += c1Z * pcs; P2_loc += c2Z * pcs;
    }
    if (i < Nr && j > 0 && j < Nz && k < Ny) {
        Vec3 E = load_v3(Ey, tid, NV); double e0 = ey[tid];
        double tk = 0.5 * C0 * wrV[i] * wzV[j] * wyE[k] * (vdot(E, E) + e0 * e0);
        T_loc += tk; H1_loc += c1V * tk; H2_loc += c2V * tk;
        double pcs = -(vdot(vscale(dy, E), load_v3(Fcs_y, tid, NV)) + (dy * e0) * Fcs_by[tid]);
        P1_loc += c1V * pcs; P2_loc += c2V * pcs;
    }
    if (i > 0 && i < Nr && j > 0 && j < Nz && k > 0 && k < Ny) {
        Vec3 E = load_v3(Eph, tid, NV); double e0 = eph[tid];
        double tk = 0.5 * C0 * wirV[i] * wzV[j] * wyV[k] * (vdot(E, E) + e0 * e0);
        T_loc += tk; H1_loc += c1V * tk; H2_loc += c2V * tk;
        double pcs = -(vdot(E, load_v3(Fcs_X, tid, NV)) + e0 * Fcs_chi[tid]);
        P1_loc += c1V * pcs; P2_loc += c2V * pcs;
    }

    // 2. Magnetic plaquettes & YM variational commutator flux
    if (i < Nr && j < Nz && k > 0 && k < Ny) {
        int id00 = tid, id10 = gidx(i + 1, j, k, N1, N2), id01 = gidx(i, j + 1, k, N1, N2);
        SU2 Ua = load_su2(Ur, id00, NV), Ub = load_su2(Uz, id00, NV);
        SU2 Ua_b = load_su2(Ur, id01, NV), Ub_a = load_su2(Uz, id10, NV);
        SU2 P00, P10, P11, P01;
        face_P4(Ua, Ub, Ua_b, Ub_a, P00, P10, P11, P01);
        double prz = p_rz[id00];
        double crz = C0 * wrE[i] * wzE[j] * wyV[k] * inv_h4;
        double vp = crz * (4.0 * (1.0 - P00.ar) + 0.5 * prz * prz);
        V_loc += vp; H1_loc += c1RZ * vp; H2_loc += c2RZ * vp;

        int ij10 = (i + 1) * N1 + j, ij01 = i * N1 + (j + 1);
        double d1_1 = c1RZ - c1R, d2_1 = c1RZ - chi1Z[ij10], d3_1 = c1RZ - chi1R[ij01], d4_1 = c1RZ - c1Z;
        double d1_2 = c2RZ - c2R, d2_2 = c2RZ - chi2Z[ij10], d3_2 = c2RZ - chi2R[ij01], d4_2 = c2RZ - c2Z;
        if (fabs(d1_1)+fabs(d2_1)+fabs(d3_1)+fabs(d4_1)+fabs(d1_2)+fabs(d2_2)+fabs(d3_2)+fabs(d4_2) > 0.0) {
            double t1 = vdot(su2_G(P00), vscale(h, load_v3(Er, id00, NV))) + prz * h * er[id00];
            double t2 = vdot(su2_G(P10), vscale(h, load_v3(Ez, id10, NV))) + prz * h * ez[id10];
            double t3 = vdot(su2_G(P01), vscale(h, load_v3(Er, id01, NV))) + prz * h * er[id01];
            double t4 = vdot(su2_G(P00), vscale(h, load_v3(Ez, id00, NV))) + prz * h * ez[id00];
            P1_loc -= crz * (d1_1 * t1 + d2_1 * t2 - d3_1 * t3 - d4_1 * t4);
            P2_loc -= crz * (d1_2 * t1 + d2_2 * t2 - d3_2 * t3 - d4_2 * t4);
        }
    }
    if (i < Nr && j > 0 && j < Nz && k < Ny) {
        int id00 = tid, id10 = gidx(i + 1, j, k, N1, N2), id01 = gidx(i, j, k + 1, N1, N2);
        SU2 Ua = load_su2(Ur, id00, NV), Ub = load_su2(Uy, id00, NV);
        SU2 Ua_b = load_su2(Ur, id01, NV), Ub_a = load_su2(Uy, id10, NV);
        SU2 P00, P10, P11, P01;
        face_P4(Ua, Ub, Ua_b, Ub_a, P00, P10, P11, P01);
        double pry = p_ry[id00];
        double cry = C0 * wrE[i] * wzV[j] * wyE[k] * inv_h2dy2;
        double vp = cry * (4.0 * (1.0 - P00.ar) + 0.5 * pry * pry);
        V_loc += vp; H1_loc += c1R * vp; H2_loc += c2R * vp;

        int ij10 = (i + 1) * N1 + j;
        double d2_1 = c1R - chi1V[ij10], d4_1 = c1R - c1V;
        double d2_2 = c2R - chi2V[ij10], d4_2 = c2R - c2V;
        if (fabs(d2_1)+fabs(d4_1)+fabs(d2_2)+fabs(d4_2) > 0.0) {
            double t2 = vdot(su2_G(P10), vscale(dy, load_v3(Ey, id10, NV))) + pry * dy * ey[id10];
            double t4 = vdot(su2_G(P00), vscale(dy, load_v3(Ey, id00, NV))) + pry * dy * ey[id00];
            P1_loc -= cry * (d2_1 * t2 - d4_1 * t4);
            P2_loc -= cry * (d2_2 * t2 - d4_2 * t4);
        }
    }
    if (i < Nr && j < Nz && k < Ny) {
        int id00 = tid, id10 = gidx(i, j + 1, k, N1, N2), id01 = gidx(i, j, k + 1, N1, N2);
        SU2 Ua = load_su2(Uz, id00, NV), Ub = load_su2(Uy, id00, NV);
        SU2 Ua_b = load_su2(Uz, id01, NV), Ub_a = load_su2(Uy, id10, NV);
        SU2 P00, P10, P11, P01;
        face_P4(Ua, Ub, Ua_b, Ub_a, P00, P10, P11, P01);
        double pzy = p_zy[id00];
        double czy = C0 * wrV[i] * wzE[j] * wyE[k] * inv_h2dy2;
        double vp = czy * (4.0 * (1.0 - P00.ar) + 0.5 * pzy * pzy);
        V_loc += vp; H1_loc += c1Z * vp; H2_loc += c2Z * vp;

        int ij10 = i * N1 + (j + 1);
        double d2_1 = c1Z - chi1V[ij10], d4_1 = c1Z - c1V;
        double d2_2 = c2Z - chi2V[ij10], d4_2 = c2Z - c2V;
        if (fabs(d2_1)+fabs(d4_1)+fabs(d2_2)+fabs(d4_2) > 0.0) {
            double t2 = vdot(su2_G(P10), vscale(dy, load_v3(Ey, id10, NV))) + pzy * dy * ey[id10];
            double t4 = vdot(su2_G(P00), vscale(dy, load_v3(Ey, id00, NV))) + pzy * dy * ey[id00];
            P1_loc -= czy * (d2_1 * t2 - d4_1 * t4);
            P2_loc -= czy * (d2_2 * t2 - d4_2 * t4);
        }
    }

    // 3. Angular gradient energies & YM variational commutator flux
    Vec3 X0 = load_v3(X, tid, NV);
    double ch0 = chi[tid];
    if (i < Nr && j > 0 && j < Nz && k > 0 && k < Ny) {
        int id1 = gidx(i + 1, j, k, N1, N2);
        SU2 U = load_su2(Ur, tid, NV);
        Vec3 D = vsub(su2_adj(U, load_v3(X, id1, NV)), X0);
        double dc = chi[id1] - ch0;
        double crp = C0 * wirE[i] * wzV[j] * wyV[k] * inv_h2;
        double va = 0.5 * crp * (vdot(D, D) + dc * dc);
        V_loc += va; H1_loc += c1R * va; H2_loc += c2R * va;
        int ij1 = (i + 1) * N1 + j;
        double d0_1 = c1R - c1V, d1_1 = c1R - chi1V[ij1];
        double d0_2 = c2R - c2V, d1_2 = c2R - chi2V[ij1];
        if (fabs(d0_1)+fabs(d1_1)+fabs(d0_2)+fabs(d1_2) > 0.0) {
            double t0 = -vdot(D, load_v3(Eph, tid, NV)) - dc * eph[tid];
            double t1 = vdot(su2_adj_dag(U, D), load_v3(Eph, id1, NV)) + dc * eph[id1];
            P1_loc -= crp * (d0_1 * t0 + d1_1 * t1);
            P2_loc -= crp * (d0_2 * t0 + d1_2 * t1);
        }
    }
    if (i > 0 && i < Nr && j < Nz && k > 0 && k < Ny) {
        int id1 = gidx(i, j + 1, k, N1, N2);
        SU2 U = load_su2(Uz, tid, NV);
        Vec3 D = vsub(su2_adj(U, load_v3(X, id1, NV)), X0);
        double dc = chi[id1] - ch0;
        double czp = C0 * wirV[i] * wzE[j] * wyV[k] * inv_h2;
        double va = 0.5 * czp * (vdot(D, D) + dc * dc);
        V_loc += va; H1_loc += c1Z * va; H2_loc += c2Z * va;
        int ij1 = i * N1 + (j + 1);
        double d0_1 = c1Z - c1V, d1_1 = c1Z - chi1V[ij1];
        double d0_2 = c2Z - c2V, d1_2 = c2Z - chi2V[ij1];
        if (fabs(d0_1)+fabs(d1_1)+fabs(d0_2)+fabs(d1_2) > 0.0) {
            double t0 = -vdot(D, load_v3(Eph, tid, NV)) - dc * eph[tid];
            double t1 = vdot(su2_adj_dag(U, D), load_v3(Eph, id1, NV)) + dc * eph[id1];
            P1_loc -= czp * (d0_1 * t0 + d1_1 * t1);
            P2_loc -= czp * (d0_2 * t0 + d1_2 * t1);
        }
    }
    if (i > 0 && i < Nr && j > 0 && j < Nz && k < Ny) {
        int id1 = gidx(i, j, k + 1, N1, N2);
        SU2 U = load_su2(Uy, tid, NV);
        Vec3 D = vsub(su2_adj(U, load_v3(X, id1, NV)), X0);
        double dc = chi[id1] - ch0;
        double cyp = C0 * wirV[i] * wzV[j] * wyE[k] * inv_dy2;
        double va = 0.5 * cyp * (vdot(D, D) + dc * dc);
        V_loc += va; H1_loc += c1V * va; H2_loc += c2V * va;
    }

    // 4. Wilson potential V_W (computed at k == 0 only for each (i, j) column)
    if (k == 0 && i < Nr && j > 0 && j < Nz) {
        SU2 Wy = su2_id();
        for (int kk = 0; kk < Ny; ++kk) {
            Wy = su2_mul(Wy, load_su2(Uy, gidx(i, j, kk, N1, N2), NV));
        }
        int NC = (Nr + 1) * N1;
        SU2 Up = su2_mul(load_su2(Ustar, ij, NC), su2_dag(Wy));
        double vw = fm2 * wrV[i] * wzV[j] * (1.0 - Up.ar);
        V_loc += vw; H1_loc += c1V * vw; H2_loc += c2V * vw;
    }

    // Block-level warp/shared reduction would be slightly faster, atomicAdd here is <0.3 ms on sm_80/86
    if (T_loc != 0.0) atomicAdd(&out_sums[0], T_loc);
    double htot = T_loc + V_loc;
    if (htot != 0.0) atomicAdd(&out_sums[1], htot);
    if (H1_loc != 0.0) atomicAdd(&out_sums[2], H1_loc);
    if (H2_loc != 0.0) atomicAdd(&out_sums[3], H2_loc);
    if (P1_loc != 0.0) atomicAdd(&out_sums[4], P1_loc);
    if (P2_loc != 0.0) atomicAdd(&out_sums[5], P2_loc);
}

// ============================================================================
// KERNEL 10: Stokes Half-Ball Charge & Fluxes (Q_dP, Q_left, Q_right, Q_omega_L, F_mid, F_outer)
// ============================================================================
__global__ void k_stokes_and_QdP(
    int Nr, int Nz, int Ny, int NV, double h, double dy, double r2_cig,
    const double* Ps_rz, const double* Ps_ry, const double* Ps_zy,
    const double* dPs_rz, const double* dPs_ry, const double* dPs_zy,
    const double* Ey,
    double* out_q, // [Q_dP, Q_left, Q_right, Q_omega_L, F_mid, F_outer] (len 6)
    double* q_2d   // (Nr, Nz) y-integrated instanton charge density per (i, j) cell
) {
    int N1 = Nz + 1, N2 = Ny + 1;
    int cid = blockIdx.x * blockDim.x + threadIdx.x;
    int NC = Nr * Nz * Ny;
    if (cid >= NC) return;
    int j = cid % Nz;
    int tmp = cid / Nz;
    int k = tmp % Ny;
    int i = tmp / Ny;

    int half_z = Nz / 2;
    auto in_omega_L = [&](int ii, int jj) {
        if (ii < 0 || ii >= Nr || jj < 0 || jj >= half_z) return false;
        double rc = (ii + 0.5) * h;
        double zc = (jj + 0.5 - half_z) * h;
        return (rc * rc + zc * zc) < (r2_cig * r2_cig);
    };

    int c000 = gidx(i, j, k, N1, N2);
    int c100 = gidx(i + 1, j, k, N1, N2);
    int c010 = gidx(i, j + 1, k, N1, N2);
    int c001 = gidx(i, j, k + 1, N1, N2);
    double inv_2pi = 1.0 / (2.0 * 3.14159265358979323846);
    double dq = ((Ps_zy[c100] - Ps_zy[c000]) - (Ps_ry[c010] - Ps_ry[c000]) + (Ps_rz[c001] - Ps_rz[c000])) * inv_2pi;

    atomicAdd(&out_q[0], dq);
    if (j < half_z) atomicAdd(&out_q[1], dq);
    else atomicAdd(&out_q[2], dq);
    atomicAdd(&q_2d[i * Nz + j], dq);

    if (in_omega_L(i, j)) {
        atomicAdd(&out_q[3], dq);
        // Boundary faces of Omega_L:
        // 1) +rho face (i+1): enters dQ/dt with +dPs_zy[c100], so outward flux = -dPs_zy[c100]
        if (!in_omega_L(i + 1, j)) atomicAdd(&out_q[5], -dPs_zy[c100] * inv_2pi);
        // 2) -rho face (i): if i > 0 and neighbor not in Omega_L
        if (i > 0 && !in_omega_L(i - 1, j)) atomicAdd(&out_q[5], +dPs_zy[c000] * inv_2pi);
        // 3) +z face (j+1): enters dQ/dt with -dPs_ry[c010], so outward flux = +dPs_ry[c010]
        if (j + 1 == half_z) {
            atomicAdd(&out_q[4], +dPs_ry[c010] * inv_2pi); // MIDPLANE!
        } else if (!in_omega_L(i, j + 1)) {
            atomicAdd(&out_q[5], +dPs_ry[c010] * inv_2pi);
        }
        // 4) -z face (j): enters dQ/dt with +dPs_ry[c000], so outward flux = -dPs_ry[c000]
        if (!in_omega_L(i, j - 1)) atomicAdd(&out_q[5], -dPs_ry[c000] * inv_2pi);
        // 5) axis i == 0 telescopic boundary endpoints:
        //    dQ/dt gets -dPs_zy[0] = -0.5*(E1y[j+1] - E1y[j]) (+ telescoping Ez = 0 at k=0,Ny)
        //    Moving to LHS: +0.5*(E1y[j+1] - E1y[j])!
        //    At j+1 == half_z: +0.5 E1y[0, half_z, k] goes to F_mid!
        //    At j == j_min (first in_omega_L on axis): -0.5 E1y[0, j, k] goes to F_outer!
        if (i == 0) {
            if (j + 1 == half_z) {
                double e1y_mid = dy * Ey[gidx(0, half_z, k, N1, N2) + 2 * NV];
                atomicAdd(&out_q[4], +0.5 * e1y_mid * inv_2pi);
            }
            if (!in_omega_L(0, j - 1)) {
                double e1y_min = dy * Ey[gidx(0, j, k, N1, N2) + 2 * NV];
                atomicAdd(&out_q[5], -0.5 * e1y_min * inv_2pi);
            }
        }
    }
}

// ============================================================================
// KERNEL 11: Symanzik-Improved Gauge-Invariant Clover Q_FF
// ============================================================================
__device__ __forceinline__ Vec3 clover_1x1(
    int i, int j, int k, int da1, int da2, int da3, int db1, int db2, int db3,
    const double* Ua_arr, const double* Ub_arr, int N1, int N2, int NV
) {
    // 4 1x1 plaquettes sharing vertex (i,j,k) in plane (a, b), all based at (i,j,k)!
    int id0 = gidx(i, j, k, N1, N2);
    int ip_a = gidx(i + da1, j + da2, k + da3, N1, N2);
    int im_a = gidx(i - da1, j - da2, k - da3, N1, N2);
    int ip_b = gidx(i + db1, j + db2, k + db3, N1, N2);
    int im_b = gidx(i - db1, j - db2, k - db3, N1, N2);
    int imm  = gidx(i - da1 - db1, j - da2 - db2, k - da3 - db3, N1, N2);
    int imp  = gidx(i - da1 + db1, j - da2 + db2, k - da3 + db3, N1, N2);
    int ipm  = gidx(i + da1 - db1, j + da2 - db2, k + da3 - db3, N1, N2);

    // Quadrant ++: Ua(0) Ub(+a) Ua(+b)^dag Ub(0)^dag
    SU2 Qpp = su2_mul(su2_mul(load_su2(Ua_arr, id0, NV), load_su2(Ub_arr, ip_a, NV)),
                      su2_mul(su2_dag(load_su2(Ua_arr, ip_b, NV)), su2_dag(load_su2(Ub_arr, id0, NV))));
    // Quadrant -+: Ub(0) Ua(-a+b)^dag Ub(-a)^dag Ua(-a)  -> oriented (+a,+b) = Ua(-a)^dag Ub(-a) Ua(-a+b) Ub(0)^dag?
    // Check: loop (+a, +b) in quadrant (-a, +b) based at (0,0) goes (+b) -> (-a) -> (-b) -> (+a), which is NEGATIVE orientation!
    // Positive orientation (+a, +b) in (-a, +b) goes (-a)^-1? No: from (0,0) go (-a) [Ua(-a)^dag], (+b) [Ub(-a)], (+a) [Ua(-a+b)], (-b) [Ub(0)^dag]:
    // Wait: (-a) then (+b) is clockwise = NEGATIVE! Positive = (+b) -> (-a) -> (-b) -> (+a)?
    // Check 2D cross product: (+a) x (+b) = +1. (-a) x (+b) = -1. (+b) x (-a) = +1!
    // YES! So positive loop in (-a, +b) goes (+b) [Ub(0)], (-a) [Ua(-a+b)^dag], (-b) [Ub(-a)^dag], (+a) [Ua(-a)]!
    SU2 Qmp = su2_mul(su2_mul(load_su2(Ub_arr, id0, NV), su2_dag(load_su2(Ua_arr, imp, NV))),
                      su2_mul(su2_dag(load_su2(Ub_arr, im_a, NV)), load_su2(Ua_arr, im_a, NV)));
    // Positive loop in (-a, -b): (-a) x (-b) = +1 -> (-a) [Ua(-a)^dag], (-b) [Ub(-a-b)^dag], (+a) [Ua(-a-b)], (+b) [Ub(-b)]
    SU2 Qmm = su2_mul(su2_mul(su2_dag(load_su2(Ua_arr, im_a, NV)), su2_dag(load_su2(Ub_arr, imm, NV))),
                      su2_mul(load_su2(Ua_arr, imm, NV), load_su2(Ub_arr, im_b, NV)));
    // Positive loop in (+a, -b): (-b) x (+a) = +1 -> (-b) [Ub(-b)^dag], (+a) [Ua(-b)], (+b) [Ub(+a-b)], (-a) [Ua(0)^dag]
    SU2 Qpm = su2_mul(su2_mul(su2_dag(load_su2(Ub_arr, im_b, NV)), load_su2(Ua_arr, im_b, NV)),
                      su2_mul(load_su2(Ub_arr, ipm, NV), su2_dag(load_su2(Ua_arr, id0, NV))));

    return vscale(0.25, vadd(vadd(su2_log(Qpp), su2_log(Qmp)), vadd(su2_log(Qmm), su2_log(Qpm))));
}

__device__ __forceinline__ SU2 path2(const double* U_arr, int id0, int id1, int NV) {
    return su2_mul(load_su2(U_arr, id0, NV), load_su2(U_arr, id1, NV));
}

__device__ __forceinline__ Vec3 clover_2x2(
    int i, int j, int k, int da1, int da2, int da3, int db1, int db2, int db3,
    const double* Ua_arr, const double* Ub_arr, int N1, int N2, int NV
) {
    // 4 area-4 (2x2) loops based at (i,j,k)
    auto idx_off = [&](int sa, int sb) {
        return gidx(i + sa * da1 + sb * db1, j + sa * da2 + sb * db2, k + sa * da3 + sb * db3, N1, N2);
    };
    auto a2 = [&](int sa, int sb) { return path2(Ua_arr, idx_off(sa, sb), idx_off(sa + 1, sb), NV); };
    auto b2 = [&](int sa, int sb) { return path2(Ub_arr, idx_off(sa, sb), idx_off(sa, sb + 1), NV); };

    SU2 Qpp = su2_mul(su2_mul(a2(0, 0), b2(2, 0)), su2_mul(su2_dag(a2(0, 2)), su2_dag(b2(0, 0))));
    SU2 Qmp = su2_mul(su2_mul(b2(0, 0), su2_dag(a2(-2, 2))), su2_mul(su2_dag(b2(-2, 0)), a2(-2, 0)));
    SU2 Qmm = su2_mul(su2_mul(su2_dag(a2(-2, 0)), su2_dag(b2(-2, -2))), su2_mul(a2(-2, -2), b2(0, -2)));
    SU2 Qpm = su2_mul(su2_mul(su2_dag(b2(0, -2)), a2(0, -2)), su2_mul(b2(2, -2), su2_dag(a2(0, 0))));
    return vscale(0.0625, vadd(vadd(su2_log(Qpp), su2_log(Qmp)), vadd(su2_log(Qmm), su2_log(Qpm))));
}

__global__ void k_symanzik_QFF(
    int Nr, int Nz, int Ny, int NV,
    const double* Ur, const double* Uz, const double* Uy, const double* X,
    double* out_QFF
) {
    // Symanzik-improved clover Q_FF = (1 / (4 pi)) sum_{interior v} (D_r X . F_zy - D_z X . F_ry + D_y X . F_rz)
    // Note: cell spacing h_a cancels because D_a X has 1/h_a, F_{bc} has 1/(h_b h_c), and dV has h_r h_z dy!
    int N1 = Nz + 1, N2 = Ny + 1;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= NV) return;
    int j = tid % N1;
    int tmp = tid / N1;
    int k = tmp % N2;
    int i = tmp / N2;
    if (i < 1 || i >= Nr || j < 1 || j >= Nz || k < 1 || k >= Ny) return;

    // 1x1 clovers (integrated 2-forms h_a h_b F_{ab})
    Vec3 Frz = clover_1x1(i, j, k, 1,0,0, 0,1,0, Ur, Uz, N1, N2, NV);
    Vec3 Fry = clover_1x1(i, j, k, 1,0,0, 0,0,1, Ur, Uy, N1, N2, NV);
    Vec3 Fzy = clover_1x1(i, j, k, 0,1,0, 0,0,1, Uz, Uy, N1, N2, NV);

    if (i >= 2 && i <= Nr - 2 && j >= 2 && j <= Nz - 2) {
        Vec3 Frz2 = clover_2x2(i, j, k, 1,0,0, 0,1,0, Ur, Uz, N1, N2, NV);
        Frz = vsub(vscale(4.0 / 3.0, Frz), vscale(1.0 / 3.0, Frz2));
    }
    if (i >= 2 && i <= Nr - 2 && k >= 2 && k <= Ny - 2) {
        Vec3 Fry2 = clover_2x2(i, j, k, 1,0,0, 0,0,1, Ur, Uy, N1, N2, NV);
        Fry = vsub(vscale(4.0 / 3.0, Fry), vscale(1.0 / 3.0, Fry2));
    }
    if (j >= 2 && j <= Nz - 2 && k >= 2 && k <= Ny - 2) {
        Vec3 Fzy2 = clover_2x2(i, j, k, 0,1,0, 0,0,1, Uz, Uy, N1, N2, NV);
        Fzy = vsub(vscale(4.0 / 3.0, Fzy), vscale(1.0 / 3.0, Fzy2));
    }

    // Centered covariant 1-link & 2-link differences of X (h_a D_a X):
    auto D_imp = [&](int da1, int da2, int da3, const double* U_arr, int coord, int Nmax) {
        int id0 = tid;
        int ip1 = gidx(i + da1, j + da2, k + da3, N1, N2);
        int im1 = gidx(i - da1, j - da2, k - da3, N1, N2);
        Vec3 D1 = vscale(0.5, vsub(su2_adj(load_su2(U_arr, id0, NV), load_v3(X, ip1, NV)),
                                   su2_adj_dag(load_su2(U_arr, im1, NV), load_v3(X, im1, NV))));
        if (coord >= 2 && coord <= Nmax - 2) {
            int ip2 = gidx(i + 2*da1, j + 2*da2, k + 2*da3, N1, N2);
            int im2 = gidx(i - 2*da1, j - 2*da2, k - 2*da3, N1, N2);
            SU2 Up2 = path2(U_arr, id0, ip1, NV);
            SU2 Um2 = path2(U_arr, im2, im1, NV);
            Vec3 D2 = vscale(0.25, vsub(su2_adj(Up2, load_v3(X, ip2, NV)),
                                        su2_adj_dag(Um2, load_v3(X, im2, NV))));
            return vsub(vscale(4.0 / 3.0, D1), vscale(1.0 / 3.0, D2));
        }
        return D1;
    };

    Vec3 DrX = D_imp(1,0,0, Ur, i, Nr);
    Vec3 DzX = D_imp(0,1,0, Uz, j, Nz);
    Vec3 DyX = D_imp(0,0,1, Uy, k, Ny);

    double val = (vdot(DrX, Fzy) - vdot(DzX, Fry) + vdot(DyX, Frz)) / (4.0 * 3.14159265358979323846);
    atomicAdd(out_QFF, val);
}

// ============================================================================
// KERNEL 12: Parallel-Transported 4-Corner Shell-Band Field Extractor (KK + P_band)
// ============================================================================
__global__ void k_shell_band_EF(
    int Nr, int Nz, int Ny, int NV, int n_cells, double h, double dy,
    const int* cell_i, const int* cell_j,
    const double* cell_sinth, const double* cell_costh, const double* cell_invrho,
    const double* Ur, const double* Uz, const double* Uy,
    const double* X, const double* chi,
    const double* Er, const double* Ez, const double* Ey,
    const double* er, const double* ez, const double* ey,
    const double* Eph, const double* eph,
    const double* p_rz, const double* p_ry, const double* p_zy,
    // Outputs (all parallel-transported to cell origin (i,j) and y=-Y, strictly pure-gauge invariant!):
    // y-sector (edge k = 0..Ny-1, 4 corners, 4 U(2) comps): shape (n_cells, Ny, 4, 4)
    double* Ey_out, double* Fry_out,
    // transverse sectors (vertex k = 1..Ny-1, 4 corners, 4 U(2) comps): shape (n_cells, Ny-1, 4, 4)
    double* Eth_out, double* Frth_out,
    double* Eph_out, double* Frph_out
) {
    // 1 thread per shell-band cell m = 0 .. n_cells - 1
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= n_cells) return;
    int N1 = Nz + 1, N2 = Ny + 1;
    int i = cell_i[m], j = cell_j[m];
    double st = cell_sinth[m], ct = cell_costh[m], inv_rho = cell_invrho[m];
    double inv_h = 1.0 / h, inv_dy = 1.0 / dy, inv_h2 = inv_h * inv_h, inv_hdy = inv_h * inv_dy;

    // Maintain parallel-transport matrix L_k = Uy(i,j,0)..Uy(i,j,k-1) from (i,j,k) to (i,j,0) (y=-Y)!
    SU2 Lk = su2_id();

    for (int k = 0; k < Ny; ++k) {
        int id00 = gidx(i, j, k, N1, N2);
        int id10 = gidx(i + 1, j, k, N1, N2);
        int id01 = gidx(i, j + 1, k, N1, N2);
        int id11 = gidx(i + 1, j + 1, k, N1, N2);
        SU2 Ur0 = load_su2(Ur, id00, NV), Uz0 = load_su2(Uz, id00, NV);
        SU2 Ur1 = load_su2(Ur, id01, NV), Uz1 = load_su2(Uz, id10, NV);

        // Transport operators from the 4 (rho,z) corners to (i, j, k), then via Lk to (i, j, 0):
        SU2 T00 = Lk;
        SU2 T10 = su2_mul(Lk, Ur0);
        SU2 T01 = su2_mul(Lk, Uz0);
        SU2 T11 = su2_mul(Lk, su2_mul(Ur0, Uz1)); // path (0,0)->(1,0)->(1,1)

        // --- y-sector at y-edge k (4 corners c = 00, 10, 01, 11) ---
        // E_y at each of the 4 corners, transported to (i,j,0):
        Vec3 Ey_c[4] = {
            su2_adj(T00, load_v3(Ey, id00, NV)),
            su2_adj(T10, load_v3(Ey, id10, NV)),
            su2_adj(T01, load_v3(Ey, id01, NV)),
            su2_adj(T11, load_v3(Ey, id11, NV))
        };
        double ey_c[4] = { ey[id00], ey[id10], ey[id01], ey[id11] };

        // F_ry = sin(th) F_{rho,y} + cos(th) F_{z,y} at the 4 corners:
        // (r,y) faces at (i, j, k) [corners 00, 10] and (i, j+1, k) [corners 01, 11]:
        SU2 Pry0_00, Pry0_10, Pry0_11, Pry0_01;
        face_P4(Ur0, load_su2(Uy, id00, NV), load_su2(Ur, gidx(i,j,k+1,N1,N2), NV), load_su2(Uy, id10, NV), Pry0_00, Pry0_10, Pry0_11, Pry0_01);
        SU2 Pry1_00, Pry1_10, Pry1_11, Pry1_01;
        face_P4(Ur1, load_su2(Uy, id01, NV), load_su2(Ur, gidx(i,j+1,k+1,N1,N2), NV), load_su2(Uy, id11, NV), Pry1_00, Pry1_10, Pry1_11, Pry1_01);
        // (z,y) faces at (i, j, k) [corners 00, 01] and (i+1, j, k) [corners 10, 11]:
        SU2 Pzy0_00, Pzy0_10, Pzy0_11, Pzy0_01;
        face_P4(Uz0, load_su2(Uy, id00, NV), load_su2(Uz, gidx(i,j,k+1,N1,N2), NV), load_su2(Uy, id01, NV), Pzy0_00, Pzy0_10, Pzy0_11, Pzy0_01);
        SU2 Pzy1_00, Pzy1_10, Pzy1_11, Pzy1_01;
        face_P4(Uz1, load_su2(Uy, id10, NV), load_su2(Uz, gidx(i+1,j,k+1,N1,N2), NV), load_su2(Uy, id11, NV), Pzy1_00, Pzy1_10, Pzy1_11, Pzy1_01);

        // Negated -F_ry so E_y * (-F_ry) > 0 for outgoing wave!
        Vec3 Fry_c[4] = {
            vscale(-inv_hdy, su2_adj(T00, vadd(vscale(st, su2_G(Pry0_00)), vscale(ct, su2_G(Pzy0_00))))),
            vscale(-inv_hdy, su2_adj(T10, vadd(vscale(st, su2_G(Pry0_10)), vscale(ct, su2_G(Pzy1_00))))),
            vscale(-inv_hdy, su2_adj(T01, vadd(vscale(st, su2_G(Pry1_00)), vscale(ct, su2_G(Pzy0_10))))),
            vscale(-inv_hdy, su2_adj(T11, vadd(vscale(st, su2_G(Pry1_10)), vscale(ct, su2_G(Pzy1_10)))))
        };
        double fry_c[4] = {
            -inv_hdy * (st * p_ry[id00] + ct * p_zy[id00]),
            -inv_hdy * (st * p_ry[id00] + ct * p_zy[id10]),
            -inv_hdy * (st * p_ry[id01] + ct * p_zy[id00]),
            -inv_hdy * (st * p_ry[id01] + ct * p_zy[id10])
        };

        int base_y = (m * Ny + k) * 16;
        for (int c = 0; c < 4; ++c) {
            Ey_out[base_y + c * 4 + 0] = Ey_c[c].x;
            Ey_out[base_y + c * 4 + 1] = Ey_c[c].y;
            Ey_out[base_y + c * 4 + 2] = Ey_c[c].z;
            Ey_out[base_y + c * 4 + 3] = ey_c[c];
            Fry_out[base_y + c * 4 + 0] = Fry_c[c].x;
            Fry_out[base_y + c * 4 + 1] = Fry_c[c].y;
            Fry_out[base_y + c * 4 + 2] = Fry_c[c].z;
            Fry_out[base_y + c * 4 + 3] = fry_c[c];
        }

        // --- Transverse sectors at interior y-vertex k = 1 .. Ny-1 ---
        if (k >= 1) {
            // TM: E_th = cos(th) E_rho - sin(th) E_z, and -F_{r,th} = +F_{rho,z}!
            // Note: E_r at corner 00 is left-based Er(00); at 10 is right-based adj_dag(Ur0, Er(00));
            //       at 01 is left-based Er(01); at 11 is right-based adj_dag(Ur1, Er(01))!
            // Transported to (i,j,0):
            //   c=00: T00(Er00)              & T00(Ez00)
            //   c=10: T10(Ur0^dag Er00 Ur0) = T00(Er00) & T10(Ez10)
            //   c=01: T01(Er01)              & T01(Uz0^dag Ez00 Uz0) = T00(Ez00)
            //   c=11: T11(Ur1^dag Er01 Ur1)  & T11(Uz1^dag Ez10 Uz1) = T10(Ez10)
            Vec3 Er00_t = su2_adj(T00, load_v3(Er, id00, NV));
            Vec3 Er01_t = su2_adj(T01, load_v3(Er, id01, NV));
            Vec3 Er11_t = su2_adj(T11, su2_adj_dag(Ur1, load_v3(Er, id01, NV)));
            Vec3 Ez00_t = su2_adj(T00, load_v3(Ez, id00, NV));
            Vec3 Ez10_t = su2_adj(T10, load_v3(Ez, id10, NV));

            Vec3 Eth_c[4] = {
                vsub(vscale(ct, Er00_t), vscale(st, Ez00_t)),
                vsub(vscale(ct, Er00_t), vscale(st, Ez10_t)),
                vsub(vscale(ct, Er01_t), vscale(st, Ez00_t)),
                vsub(vscale(ct, Er11_t), vscale(st, Ez10_t))
            };
            double eth_c[4] = {
                ct * er[id00] - st * ez[id00],
                ct * er[id00] - st * ez[id10],
                ct * er[id01] - st * ez[id00],
                ct * er[id01] - st * ez[id10]
            };

            SU2 Prz00, Prz10, Prz11, Prz01;
            face_P4(Ur0, Uz0, Ur1, Uz1, Prz00, Prz10, Prz11, Prz01);
            // -F_{r,th} = +F_{rho,z}
            Vec3 Frth_c[4] = {
                vscale(inv_h2, su2_adj(T00, su2_G(Prz00))),
                vscale(inv_h2, su2_adj(T10, su2_G(Prz10))),
                vscale(inv_h2, su2_adj(T01, su2_G(Prz01))),
                vscale(inv_h2, su2_adj(T11, su2_G(Prz11)))
            };
            double frth_s = inv_h2 * p_rz[id00];

            // TE: E_ph = Eph / rho,  -F_{r,ph} = -(sin(th) D_rho X + cos(th) D_z X) / rho
            Vec3 Eph_c[4] = {
                vscale(inv_rho, su2_adj(T00, load_v3(Eph, id00, NV))),
                vscale(inv_rho, su2_adj(T10, load_v3(Eph, id10, NV))),
                vscale(inv_rho, su2_adj(T01, load_v3(Eph, id01, NV))),
                vscale(inv_rho, su2_adj(T11, load_v3(Eph, id11, NV)))
            };
            double eph_c[4] = {
                inv_rho * eph[id00], inv_rho * eph[id10], inv_rho * eph[id01], inv_rho * eph[id11]
            };
            // Covariant differences along cell edges, transported to (i,j,0):
            Vec3 X00 = load_v3(X, id00, NV), X10 = load_v3(X, id10, NV);
            Vec3 X01 = load_v3(X, id01, NV), X11 = load_v3(X, id11, NV);
            Vec3 Dr0_t = su2_adj(T00, vsub(su2_adj(Ur0, X10), X00));
            Vec3 Dr1_t = su2_adj(T01, vsub(su2_adj(Ur1, X11), X01));
            Vec3 Dr1_11 = su2_adj(T11, vsub(X11, su2_adj_dag(Ur1, X01)));
            Vec3 Dz0_t = su2_adj(T00, vsub(su2_adj(Uz0, X01), X00));
            Vec3 Dz1_t = su2_adj(T10, vsub(su2_adj(Uz1, X11), X10));

            Vec3 Frph_c[4] = {
                vscale(-inv_rho * inv_h, vadd(vscale(st, Dr0_t), vscale(ct, Dz0_t))),
                vscale(-inv_rho * inv_h, vadd(vscale(st, Dr0_t), vscale(ct, Dz1_t))),
                vscale(-inv_rho * inv_h, vadd(vscale(st, Dr1_t), vscale(ct, Dz0_t))),
                vscale(-inv_rho * inv_h, vadd(vscale(st, Dr1_11), vscale(ct, Dz1_t)))
            };
            double dr0_c = chi[id10] - chi[id00], dr1_c = chi[id11] - chi[id01];
            double dz0_c = chi[id01] - chi[id00], dz1_c = chi[id11] - chi[id10];
            double frph_c[4] = {
                -inv_rho * inv_h * (st * dr0_c + ct * dz0_c),
                -inv_rho * inv_h * (st * dr0_c + ct * dz1_c),
                -inv_rho * inv_h * (st * dr1_c + ct * dz0_c),
                -inv_rho * inv_h * (st * dr1_c + ct * dz1_c)
            };

            int base_t = (m * (Ny - 1) + (k - 1)) * 16;
            for (int c = 0; c < 4; ++c) {
                Eth_out[base_t + c * 4 + 0] = Eth_c[c].x;
                Eth_out[base_t + c * 4 + 1] = Eth_c[c].y;
                Eth_out[base_t + c * 4 + 2] = Eth_c[c].z;
                Eth_out[base_t + c * 4 + 3] = eth_c[c];
                Frth_out[base_t + c * 4 + 0] = Frth_c[c].x;
                Frth_out[base_t + c * 4 + 1] = Frth_c[c].y;
                Frth_out[base_t + c * 4 + 2] = Frth_c[c].z;
                Frth_out[base_t + c * 4 + 3] = frth_s;
                Eph_out[base_t + c * 4 + 0] = Eph_c[c].x;
                Eph_out[base_t + c * 4 + 1] = Eph_c[c].y;
                Eph_out[base_t + c * 4 + 2] = Eph_c[c].z;
                Eph_out[base_t + c * 4 + 3] = eph_c[c];
                Frph_out[base_t + c * 4 + 0] = Frph_c[c].x;
                Frph_out[base_t + c * 4 + 1] = Frph_c[c].y;
                Frph_out[base_t + c * 4 + 2] = Frph_c[c].z;
                Frph_out[base_t + c * 4 + 3] = frph_c[c];
            }
        }

        // Advance parallel transport along y: L_{k+1} = L_k * Uy(i, j, k)
        Lk = su2_mul(Lk, load_su2(Uy, id00, NV));
    }
}

// ============================================================================
// KERNEL 13: 2D Energy Density (y-integrated) for max_e_chi1, high_k, & Wilson U_phys
// ============================================================================
__global__ void k_diag_2d_and_wilson(
    int Nr, int Nz, int Ny, int NV, double h, double dy, double C0, double fm2,
    const double* wrV, const double* wrE, const double* wirV, const double* wirE,
    const double* wzV, const double* wzE, const double* wyV, const double* wyE,
    const double* Ur, const double* Uz, const double* Uy, const double* Ustar,
    const double* X, const double* chi,
    const double* Er, const double* Ez, const double* Ey,
    const double* er, const double* ez, const double* ey,
    const double* Eph, const double* eph,
    const double* p_rz, const double* p_ry, const double* p_zy,
    double* e2d_vol,   // (Nr+1, Nz+1) y-integrated energy density e(rho, z) (per unit 3D vol)
    double* Uphys_out  // (4, (Nr+1)*(Nz+1)) SU(2) physical Wilson line U_* W_y^dag
) {
    int N1 = Nz + 1, N2 = Ny + 1;
    int ij = blockIdx.x * blockDim.x + threadIdx.x;
    int NC = (Nr + 1) * N1;
    if (ij >= NC) return;
    int i = ij / N1;
    int j = ij % N1;

    double inv_h2 = 1.0 / (h * h), inv_dy2 = 1.0 / (dy * dy);
    double inv_h4 = inv_h2 * inv_h2, inv_h2dy2 = inv_h2 * inv_dy2;

    // 1. Wilson line U_phys = U_* W_y^dag
    SU2 Wy = su2_id();
    for (int k = 0; k < Ny; ++k) {
        Wy = su2_mul(Wy, load_su2(Uy, gidx(i, j, k, N1, N2), NV));
    }
    SU2 Up = su2_mul(load_su2(Ustar, ij, NC), su2_dag(Wy));
    store_su2(Uphys_out, ij, NC, Up);

    if (i == Nr || j == 0 || j == Nz) {
        e2d_vol[ij] = 0.0;
        return;
    }

    // 2. Local y-integrated energy per unit 3D volume (2*pi*rho*h^2 divided out):
    //    e_3d(i, j) = (1 / (2*pi * wrV[i] * wzV[j])) * H_col(i, j)
    double H_col = fm2 * wrV[i] * wzV[j] * (1.0 - Up.ar);
    for (int k = 0; k < Ny; ++k) {
        int id = gidx(i, j, k, N1, N2);
        // y-edge kinetic
        Vec3 Eyv = load_v3(Ey, id, NV); double eyv = ey[id];
        H_col += 0.5 * C0 * wrV[i] * wzV[j] * wyE[k] * (vdot(Eyv, Eyv) + eyv * eyv);
        if (k > 0) {
            // r-edge, z-edge, angular kinetic
            Vec3 Erv = load_v3(Er, id, NV); double erv = er[id];
            H_col += 0.5 * C0 * wrE[i] * wzV[j] * wyV[k] * (vdot(Erv, Erv) + erv * erv);
            Vec3 Ezv = load_v3(Ez, id, NV); double ezv = ez[id];
            H_col += 0.5 * C0 * wrV[i] * wzE[j] * wyV[k] * (vdot(Ezv, Ezv) + ezv * ezv);
            if (i > 0) {
                Vec3 Epv = load_v3(Eph, id, NV); double epv = eph[id];
                H_col += 0.5 * C0 * wirV[i] * wzV[j] * wyV[k] * (vdot(Epv, Epv) + epv * epv);
            }
            // (r, z) plaquette
            int id10 = gidx(i + 1, j, k, N1, N2), id01 = gidx(i, j + 1, k, N1, N2);
            SU2 P00, P10, P11, P01;
            face_P4(load_su2(Ur, id, NV), load_su2(Uz, id, NV), load_su2(Ur, id01, NV), load_su2(Uz, id10, NV), P00, P10, P11, P01);
            double prz = p_rz[id];
            H_col += C0 * wrE[i] * wzE[j] * wyV[k] * inv_h4 * (4.0 * (1.0 - P00.ar) + 0.5 * prz * prz);
            // angular r, z
            Vec3 X0 = load_v3(X, id, NV); double c0 = chi[id];
            Vec3 DrX = vsub(su2_adj(load_su2(Ur, id, NV), load_v3(X, id10, NV)), X0);
            double dcr = chi[id10] - c0;
            H_col += 0.5 * C0 * wirE[i] * wzV[j] * wyV[k] * inv_h2 * (vdot(DrX, DrX) + dcr * dcr);
            if (i > 0) {
                Vec3 DzX = vsub(su2_adj(load_su2(Uz, id, NV), load_v3(X, id01, NV)), X0);
                double dcz = chi[id01] - c0;
                H_col += 0.5 * C0 * wirV[i] * wzE[j] * wyV[k] * inv_h2 * (vdot(DzX, DzX) + dcz * dcz);
            }
        }
        // (r, y) & (z, y) plaquettes & angular y
        int id10 = gidx(i + 1, j, k, N1, N2), id01 = gidx(i, j, k + 1, N1, N2);
        SU2 Pry00, P10, P11, P01;
        face_P4(load_su2(Ur, id, NV), load_su2(Uy, id, NV), load_su2(Ur, id01, NV), load_su2(Uy, id10, NV), Pry00, P10, P11, P01);
        double pry = p_ry[id];
        H_col += C0 * wrE[i] * wzV[j] * wyE[k] * inv_h2dy2 * (4.0 * (1.0 - Pry00.ar) + 0.5 * pry * pry);
        int idz10 = gidx(i, j + 1, k, N1, N2);
        SU2 Pzy00;
        face_P4(load_su2(Uz, id, NV), load_su2(Uy, id, NV), load_su2(Uz, id01, NV), load_su2(Uy, idz10, NV), Pzy00, P10, P11, P01);
        double pzy = p_zy[id];
        H_col += C0 * wrV[i] * wzE[j] * wyE[k] * inv_h2dy2 * (4.0 * (1.0 - Pzy00.ar) + 0.5 * pzy * pzy);
        if (i > 0) {
            Vec3 X0 = load_v3(X, id, NV); double c0 = chi[id];
            Vec3 DyX = vsub(su2_adj(load_su2(Uy, id, NV), load_v3(X, id01, NV)), X0);
            double dcy = chi[id01] - c0;
            H_col += 0.5 * C0 * wirV[i] * wzV[j] * wyE[k] * inv_dy2 * (vdot(DyX, DyX) + dcy * dcy);
        }
    }
    e2d_vol[ij] = H_col / (2.0 * 3.14159265358979323846 * wrV[i] * wzV[j]);
}

__global__ void k_pcg_axpy_r2(int N4, double alpha, const double* p, const double* Ap, double* lam, double* r, double* out_r2) {
    __shared__ double sh[256];
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    double acc = 0.0;
    for (int idx = tid; idx < N4; idx += gridDim.x * blockDim.x) {
        lam[idx] += alpha * p[idx];
        double rn = r[idx] - alpha * Ap[idx];
        r[idx] = rn;
        acc += rn * rn;
    }
    sh[threadIdx.x] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0 && sh[0] != 0.0) atomicAdd(out_r2, sh[0]);
}

__global__ void k_pcg_dot2(int N4, const double* a, const double* b, double* out) {
    __shared__ double sh[256];
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    double acc = 0.0;
    for (int idx = tid; idx < N4; idx += gridDim.x * blockDim.x) acc += a[idx] * b[idx];
    sh[threadIdx.x] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0 && sh[0] != 0.0) atomicAdd(out, sh[0]);
}

__global__ void k_pcg_update_p(int N4, double beta, const double* z, double* p) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    for (int idx = tid; idx < N4; idx += gridDim.x * blockDim.x) {
        p[idx] = z[idx] + beta * p[idx];
    }
}

__global__ void k_kinetic_only(
    int Nr, int Nz, int Ny, int NV, double C0,
    const double* wrV, const double* wrE, const double* wirV,
    const double* wzV, const double* wzE, const double* wyV, const double* wyE,
    const double* Er, const double* Ez, const double* Ey,
    const double* er, const double* ez, const double* ey,
    const double* Eph, const double* eph,
    double* out_T
) {
    __shared__ double sh[256];
    int N1 = Nz + 1, N2 = Ny + 1;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    double T_loc = 0.0;
    if (tid < NV) {
        int j = tid % N1;
        int tmp = tid / N1;
        int k = tmp % N2;
        int i = tmp / N2;
        if (i < Nr && j > 0 && j < Nz && k > 0 && k < Ny) {
            Vec3 E = load_v3(Er, tid, NV); double e0 = er[tid];
            T_loc += 0.5 * C0 * wrE[i] * wzV[j] * wyV[k] * (vdot(E, E) + e0 * e0);
        }
        if (i < Nr && j < Nz && k > 0 && k < Ny) {
            Vec3 E = load_v3(Ez, tid, NV); double e0 = ez[tid];
            T_loc += 0.5 * C0 * wrV[i] * wzE[j] * wyV[k] * (vdot(E, E) + e0 * e0);
        }
        if (i < Nr && j > 0 && j < Nz && k < Ny) {
            Vec3 E = load_v3(Ey, tid, NV); double e0 = ey[tid];
            T_loc += 0.5 * C0 * wrV[i] * wzV[j] * wyE[k] * (vdot(E, E) + e0 * e0);
        }
        if (i > 0 && i < Nr && j > 0 && j < Nz && k > 0 && k < Ny) {
            Vec3 E = load_v3(Eph, tid, NV); double e0 = eph[tid];
            T_loc += 0.5 * C0 * wirV[i] * wzV[j] * wyV[k] * (vdot(E, E) + e0 * e0);
        }
    }
    sh[threadIdx.x] = T_loc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0 && sh[0] != 0.0) atomicAdd(out_T, sh[0]);
}

} // extern "C"
