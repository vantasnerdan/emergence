"""
Independent SymPy verification of the Adkins-Nappi 3+1D and 1+1D radial PDEs.
Derived completely from scratch from the Lagrangian in m13_2_task_details.md.
"""
import sympy as sp

print("=" * 72)
print("PART 1: Exact 3+1D variation of -g_omega * omega_mu * B^mu on S^3")
print("=" * 72)

g_w, m_pi, m_V = sp.symbols('g_w m_pi m_V', positive=True, real=True)

# Jet variables for Phi_a, d_mu Phi_a, d_mu d_nu Phi_a, w_mu, d_nu w_mu
Phi_s = sp.symbols('P0:4')
dPhi_s = [[sp.Symbol(f'dP_{a}_{mu}') for mu in range(4)] for a in range(4)]
ddPhi_s = [[[sp.Symbol(f'ddP_{a}_{min(mu,nu)}_{max(mu,nu)}') for nu in range(4)] for mu in range(4)] for a in range(4)]
w_s = sp.symbols('w0:4')
dw = [[sp.Symbol(f'd{nu}_w{mu}') for mu in range(4)] for nu in range(4)]  # d_nu(w_mu)

C_pref = g_w / (12 * sp.pi**2)

def total_deriv(expr, alpha):
    res = sp.Integer(0)
    for mu in range(4):
        res += sp.diff(expr, w_s[mu]) * dw[alpha][mu]
    for a in range(4):
        res += sp.diff(expr, Phi_s[a]) * dPhi_s[a][alpha]
        for beta in range(4):
            res += sp.diff(expr, dPhi_s[a][beta]) * ddPhi_s[a][alpha][beta]
    return res

L_int = sp.Integer(0)
for mu in range(4):
    others = [k for k in range(4) if k != mu]
    nu, rho, sigma = others
    p = (mu, nu, rho, sigma)
    inv = sum(1 for i in range(4) for j in range(i + 1, 4) if p[i] > p[j])
    sgn = 1 if inv % 2 == 0 else -1
    M = sp.Matrix([
        [Phi_s[a] for a in range(4)],
        [dPhi_s[a][nu] for a in range(4)],
        [dPhi_s[a][rho] for a in range(4)],
        [dPhi_s[a][sigma] for a in range(4)],
    ])
    L_int += C_pref * 6 * sgn * w_s[mu] * M.det()

EL_int = []
F_spec = []
for e in range(4):
    EL_e = sp.diff(L_int, Phi_s[e])
    for alpha in range(4):
        EL_e -= total_deriv(sp.diff(L_int, dPhi_s[e][alpha]), alpha)
    EL_int.append(sp.expand(EL_e))

    F_e = sp.Integer(0)
    for mu in range(4):
        for nu in range(mu + 1, 4):
            others = [k for k in range(4) if k not in (mu, nu)]
            rho, sigma = others
            p = (mu, nu, rho, sigma)
            inv = sum(1 for i in range(4) for j in range(i + 1, 4) if p[i] > p[j])
            sgn = 1 if inv % 2 == 0 else -1
            Omega_mn = dw[mu][nu] - dw[nu][mu]
            row_e = [1 if a == e else 0 for a in range(4)]
            M = sp.Matrix([
                row_e,
                [Phi_s[a] for a in range(4)],
                [dPhi_s[a][rho] for a in range(4)],
                [dPhi_s[a][sigma] for a in range(4)],
            ])
            F_e += -(g_w / (8 * sp.pi**2)) * 4 * sgn * Omega_mn * M.det()
    F_spec.append(sp.expand(F_e))

# Check tangent-space identity on S^3:
# Parameterize S^3 constraint: Phi_0 != 0, Phi . d_mu Phi = 0 => dP_0_mu = -(P1*dP_1_mu + P2*dP_2_mu + P3*dP_3_mu)/P0
# And Phi . Phi = 1 => P0^2 = 1 - P1^2 - P2^2 - P3^2
subs_s3_dP = {
    dPhi_s[0][mu]: -(Phi_s[1]*dPhi_s[1][mu] + Phi_s[2]*dPhi_s[2][mu] + Phi_s[3]*dPhi_s[3][mu]) / Phi_s[0]
    for mu in range(4)
}

# 1) Verify Phi . F_spec == 0 identically (even off S^3!)
dot_PF_spec = sp.expand(sum(Phi_s[e] * F_spec[e] for e in range(4)))
print("1. Phi . F_spec (off S^3) =", dot_PF_spec)

# 2) Verify that on S^3, (EL_int_e - F_spec_e) is strictly parallel to Phi_e,
#    i.e., the tangent projection P_perp(EL_int - F_spec) = (EL_int - F_spec) - [Phi.(EL_int - F_spec)] Phi / |Phi|^2 == 0!
diff_vec = [sp.together((EL_int[e] - F_spec[e]).subs(subs_s3_dP)) for e in range(4)]
# Cross-check: diff_vec[e] / Phi_s[e] is the same scalar for all e=0..3!
ratios = [sp.cancel(diff_vec[e] / Phi_s[e]) for e in range(4)]
all_parallel = all(sp.simplify(ratios[e] - ratios[0]) == 0 for e in range(1, 4))
print("2. On S^3, (EL_int - F_spec) strictly parallel to Phi (absorbed into lambda)?", all_parallel)
# Double-check zero second-derivative dependence in EL_int
has_ddP = any(ddPhi_s[a][m][n] in EL_int[e].free_symbols
              for e in range(4) for a in range(4) for m in range(4) for n in range(4))
print("3. EL_int contains any second derivatives of Phi?", has_ddP)

print("\n" + "=" * 72)
print("PART 2: Explicit 3+1D formula for F_int in terms of E_w and B_w")
print("=" * 72)
# Express F_spec in terms of E_i = Omega_{0i}, B_k with Omega_{ij} = -eps_{ijk} B_k
E_sym = sp.symbols('E1:4')
B_sym = sp.symbols('B1:4')
Omega_mat = [[sp.Integer(0) for _ in range(4)] for _ in range(4)]
for i in range(3):
    Omega_mat[0][i + 1] = E_sym[i]
    Omega_mat[i + 1][0] = -E_sym[i]
eps3 = {(0,1,2):1, (1,2,0):1, (2,0,1):1, (0,2,1):-1, (2,1,0):-1, (1,0,2):-1}
for (i, j, k), s in eps3.items():
    Omega_mat[i + 1][j + 1] = -s * B_sym[k]
subs_dw = {dw[mu][nu]: Omega_mat[mu][nu] / 2 for mu in range(4) for nu in range(4)}

# Verify compact cross-product formula for F_spec:
# Define 4D triple cross product T(u, v, w)_a = eps_{abcd} u_b v_c w_d
def triple4(u, v, w):
    out = []
    for a in range(4):
        row_a = [1 if idx == a else 0 for idx in range(4)]
        M = sp.Matrix([row_a, u, v, w])
        out.append(sp.expand(M.det()))
    return out

dP_t = [dPhi_s[a][0] for a in range(4)]
dP_x = [dPhi_s[a][1] for a in range(4)]
dP_y = [dPhi_s[a][2] for a in range(4)]
dP_z = [dPhi_s[a][3] for a in range(4)]

# Candidate compact formula:
# From eps^{0 i j k} Omega_{0i} -> +2 * E_i * eps_{ijk} * T(Phi, d_j Phi, d_k Phi)
# Wait: factor -(g_w / (8 pi^2)) * [ 2 E_1 * 2 T(Phi, dy, dz) + ... + 2 (-B_1) * 2 (T(Phi, dt, dx) * (-1)?) ]
# Let's check exact coefficients directly!
T_yz = triple4(Phi_s, dP_y, dP_z)
T_zx = triple4(Phi_s, dP_z, dP_x)
T_xy = triple4(Phi_s, dP_x, dP_y)
T_tx = triple4(Phi_s, dP_t, dP_x)
T_ty = triple4(Phi_s, dP_t, dP_y)
T_tz = triple4(Phi_s, dP_t, dP_z)

F_compact = [
    -(g_w / (2 * sp.pi**2)) * (
        E_sym[0] * T_yz[a] + E_sym[1] * T_zx[a] + E_sym[2] * T_xy[a]
        - B_sym[0] * T_tx[a] - B_sym[1] * T_ty[a] - B_sym[2] * T_tz[a]
    )
    for a in range(4)
]

for a in range(4):
    diff_c = sp.expand(F_spec[a].subs(subs_dw) - F_compact[a])
    print(f"  a={a}: F_spec(E,B) - F_compact = {diff_c}")

# Also verify compact B^mu formulas:
# B^0 = -(1/(2 pi^2)) * det(Phi, d_x Phi, d_y Phi, d_z Phi)
# B^x = +(1/(2 pi^2)) * det(Phi, d_t Phi, d_y Phi, d_z Phi)  (check sign!)
# B^y = +(1/(2 pi^2)) * det(Phi, d_t Phi, d_z Phi, d_x Phi)
# B^z = +(1/(2 pi^2)) * det(Phi, d_t Phi, d_x Phi, d_y Phi)
B_from_def = []
for mu in range(4):
    others = [k for k in range(4) if k != mu]
    nu, rho, sigma = others
    p = (mu, nu, rho, sigma)
    inv = sum(1 for i in range(4) for j in range(i + 1, 4) if p[i] > p[j])
    sgn = 1 if inv % 2 == 0 else -1
    M = sp.Matrix([
        list(Phi_s),
        [dPhi_s[a][nu] for a in range(4)],
        [dPhi_s[a][rho] for a in range(4)],
        [dPhi_s[a][sigma] for a in range(4)],
    ])
    B_from_def.append(sp.expand(-(1 / (2 * sp.pi**2)) * sgn * M.det()))

B_compact = [
    -(1 / (2 * sp.pi**2)) * sp.Matrix([list(Phi_s), dP_x, dP_y, dP_z]).det(),
    +(1 / (2 * sp.pi**2)) * sp.Matrix([list(Phi_s), dP_t, dP_y, dP_z]).det(),
    +(1 / (2 * sp.pi**2)) * sp.Matrix([list(Phi_s), dP_t, dP_z, dP_x]).det(),
    +(1 / (2 * sp.pi**2)) * sp.Matrix([list(Phi_s), dP_t, dP_x, dP_y]).det(),
]
for mu in range(4):
    print(f"  B^{mu}: def - compact = {sp.expand(B_from_def[mu] - B_compact[mu])}")

# Verify 3+1D Hamiltonian work identity: d_t Phi . F_compact - E . (g_w B_vec) == 0!
# Because d_t H_Phi has (d_t Phi) . F_int, and d_t H_omega has E . (-g_w B_vec)!
work_balance_3d = sp.expand(
    sum(dP_t[a] * F_compact[a] for a in range(4))
    - g_w * (E_sym[0] * B_compact[1] + E_sym[1] * B_compact[2] + E_sym[2] * B_compact[3])
)
print("4. Exact 3+1D energy exchange identity (d_t Phi . F_int - g_w E . B_vec) =", work_balance_3d)

print("\n" + "=" * 72)
print("PART 3: Exact (1+1)D Spherical Radial Reduction & PDEs")
print("=" * 72)
t, r = sp.symbols('t r', positive=True, real=True)
F = sp.Function('F')(r, t)
w0 = sp.Function('w0')(r, t)
wr = sp.Function('wr')(r, t)
Er = sp.Function('Er')(r, t)

Ft = sp.diff(F, t)
Fr = sp.diff(F, r)
Ftt = sp.diff(F, t, 2)
Frr = sp.diff(F, r, 2)
w0r = sp.diff(w0, r)
wrt = sp.diff(wr, t)

# In spherical hedgehog ansatz Phi = (cos F, sin F * r_hat), omega^mu = (w0, wr * r_hat):
# At (0, 0, r):
#   Phi = (cos F, 0, 0, sin F)
#   d_t Phi = (-sin F * Ft, 0, 0, cos F * Ft)
#   d_x Phi = (0, sin F / r, 0, 0)
#   d_y Phi = (0, 0, sin F / r, 0)
#   d_z Phi = (-sin F * Fr, 0, 0, cos F * Fr)
#   |d_t Phi|^2 = Ft^2
#   |grad Phi|^2 = Fr^2 + 2 * sin(F)^2 / r^2
#   E_w = (0, 0, E_r) with E_r = -w0r - wrt, B_w = (0, 0, 0)

Phi_pt = [sp.cos(F), sp.Integer(0), sp.Integer(0), sp.sin(F)]
dPt_pt = [-sp.sin(F) * Ft, sp.Integer(0), sp.Integer(0), sp.cos(F) * Ft]
dPx_pt = [sp.Integer(0), sp.sin(F) / r, sp.Integer(0), sp.Integer(0)]
dPy_pt = [sp.Integer(0), sp.Integer(0), sp.sin(F) / r, sp.Integer(0)]
dPz_pt = [-sp.sin(F) * Fr, sp.Integer(0), sp.Integer(0), sp.cos(F) * Fr]

subs_hh = {}
for a in range(4):
    subs_hh[Phi_s[a]] = Phi_pt[a]
    subs_hh[dPhi_s[a][0]] = dPt_pt[a]
    subs_hh[dPhi_s[a][1]] = dPx_pt[a]
    subs_hh[dPhi_s[a][2]] = dPy_pt[a]
    subs_hh[dPhi_s[a][3]] = dPz_pt[a]
subs_hh[E_sym[0]] = sp.Integer(0)
subs_hh[E_sym[1]] = sp.Integer(0)
subs_hh[E_sym[2]] = -w0r - wrt
subs_hh[B_sym[0]] = sp.Integer(0)
subs_hh[B_sym[1]] = sp.Integer(0)
subs_hh[B_sym[2]] = sp.Integer(0)

B0_rad = sp.trigsimp(B_compact[0].subs(subs_hh))
Br_rad = sp.trigsimp(B_compact[3].subs(subs_hh))
print("B^0(r,t) =", B0_rad)
print("B^r(r,t) =", Br_rad)
print("Continuity d_t B^0 + (1/r^2) d_r(r^2 B^r) =", sp.simplify(sp.diff(B0_rad, t) + sp.diff(r**2 * Br_rad, r) / r**2))

# Radial reduced Lagrangian L_rad = 4*pi*r^2 * L_3D
Er_def = -w0r - wrt
L_rad = 4 * sp.pi * r**2 * (
    sp.Rational(1, 2) * (Ft**2 - Fr**2 - 2 * sp.sin(F)**2 / r**2)
    - m_pi**2 * (1 - sp.cos(F))
    + sp.Rational(1, 2) * Er_def**2
    + sp.Rational(1, 2) * m_V**2 * (w0**2 - wr**2)
    - g_w * (w0 * B0_rad - wr * Br_rad)
)

def EL_1d(L, func):
    return sp.simplify(
        sp.diff(L, func)
        - sp.diff(sp.diff(L, sp.diff(func, t)), t)
        - sp.diff(sp.diff(L, sp.diff(func, r)), r)
    )

EL_F = sp.simplify(EL_1d(L_rad, F) / (4 * sp.pi * r**2))
EL_w0 = sp.simplify(EL_1d(L_rad, w0) / (4 * sp.pi * r**2))
EL_wr = sp.simplify(EL_1d(L_rad, wr) / (4 * sp.pi * r**2))

dttF_1d = sp.simplify(sp.solve(EL_F, Ftt)[0])
dttF_1d_Er = sp.simplify(dttF_1d.subs(wrt, -Er - w0r))

print("\nExact (1+1)D Euler-Lagrange PDEs from reduced radial Lagrangian:")
print("  d_tt F (raw)   =", dttF_1d)
print("  d_tt F (w/ Er) =", dttF_1d_Er)
print("  Gauss check:   EL_w0 - [(1/r^2) d_r(r^2 Er) + m_V^2 w0 - g_w B^0] =",
      sp.simplify(EL_w0 - (sp.diff(r**2 * Er_def, r) / r**2 + m_V**2 * w0 - g_w * B0_rad)))
print("  Ampere check:  EL_wr - [d_t Er - m_V^2 wr + g_w B^r]              =",
      sp.simplify(EL_wr - (sp.diff(Er_def, t) - m_V**2 * wr + g_w * Br_rad)))

# Cross-check against 3D EL equation projected onto e_F = (-sin F, 0, 0, cos F):
# In spherical symmetry:
#   Box(Phi_0) = d_tt(cos F) - [d_rr(cos F) + (2/r) d_r(cos F)]
#   Box(Phi_3)|_{(0,0,r)} = d_tt(sin F) - [d_rr(sin F) + (2/r) d_r(sin F) - (2/r^2) sin F]
# (since nabla^2 (f(r) z/r) = [f'' + 2f'/r - 2f/r^2] z/r, l=1 spherical harmonic!)
Box_Phi0 = sp.diff(sp.cos(F), t, 2) - sp.diff(sp.cos(F), r, 2) - 2 / r * sp.diff(sp.cos(F), r)
Box_Phi3 = sp.diff(sp.sin(F), t, 2) - sp.diff(sp.sin(F), r, 2) - 2 / r * sp.diff(sp.sin(F), r) + 2 / r**2 * sp.sin(F)
eF_dot_Box = sp.trigsimp(-sp.sin(F) * Box_Phi0 + sp.cos(F) * Box_Phi3)
eF_dot_mass = -sp.sin(F) * m_pi**2
F_int_hh = [sp.trigsimp(F_compact[a].subs(subs_hh)) for a in range(4)]
eF_dot_Fint = sp.trigsimp(-sp.sin(F) * F_int_hh[0] + sp.cos(F) * F_int_hh[3])

dttF_3d_proj = sp.simplify(sp.solve(eF_dot_Box - eF_dot_mass - eF_dot_Fint, Ftt)[0])
print("\nPalais symmetric criticality cross-check (3D projected vs 1D radial EL):")
print("  e_F . F_int (3D)          =", eF_dot_Fint)
print("  d_tt F (3D proj) - (1D)   =", sp.simplify(dttF_3d_proj - dttF_1d))

# Static limit check (Ft = 0, Ftt = 0, wr = 0, Er = -w0r):
static_F = sp.simplify(dttF_1d_Er.subs({Ft: 0, Er: -w0r}))
print("\nStatic limit (0 = RHS):")
print("  0 =", static_F)
print("  Gauss static: -(w0'' + 2/r w0') + m_V^2 w0 =", g_w * B0_rad)

# Local radial energy balance check:
h_rad = (
    sp.Rational(1, 2) * Ft**2
    + sp.Rational(1, 2) * Fr**2
    + sp.sin(F)**2 / r**2
    + m_pi**2 * (1 - sp.cos(F))
    + sp.Rational(1, 2) * Er**2
    + sp.Rational(1, 2) * m_V**2 * w0**2
    + sp.Rational(1, 2) * m_V**2 * wr**2
)
dt_r2h = sp.diff(r**2 * h_rad, t).subs({
    Ftt: dttF_1d_Er,
    wrt: -Er - w0r,
    sp.diff(Er, t): m_V**2 * wr - g_w * Br_rad,
    sp.diff(w0, t): -sp.diff(r**2 * wr, r) / r**2,
})
S_r2 = -r**2 * Ft * Fr + m_V**2 * r**2 * w0 * wr
print("\nExact (1+1)D radial local energy conservation:")
print("  d_t(r^2 h_rad) + d_r(r^2 S_r) =", sp.simplify(dt_r2h + sp.diff(S_r2, r)))
