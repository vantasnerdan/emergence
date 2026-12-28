# P304 · Baryon sources, core and coupled response

[Verifier](verify_p304.py) · [Results](results.json) · [Proposal](../../proposal.yaml) · [Lean](../../../../formal/Emergence/BaryonCoreClosure.lean)

The soliton and resolved arms are **alternative** descriptions of a unit baryon.
The former passes the sampled coupled stability check but misses both weak
tests. The latter clears both tests under a unit scalar matching hypothesis,
with excessive mass and no self-consistent pion field. Neither supplies a
physical neutron lifetime. This calculation follows entries 1784–1786,
1802–1803 and 1807 on `a737c4e`.

## 1. Static sources on the P289 rotor

Inputs come from the [shared module](../../../../scripts/frontier_inputs.py)
and the selected P289, P298 and P299 JSON. The P282 comparator uses P289's
rounded \((0.0189270,8.68840)\). P282's own pair
\((0.018927108854669254,8.68835379952968)\) is recorded separately.
The shifted pair is \((0.028995256547870378,8.688334832198107)\).
The meson matching, including the electromagnetic subtraction of the kaon
splitting, is imported. The positive pion slope comes from P298's radiative
pion input.

At fixed couplings the explicit \(L_9\) vertex is linear in external
\(F_R,F_L\). Both vanish at zero external sources for *every* scalar
spurion. This leaves the stationary field, its energy and its scalar
derivative unchanged. The first gauge variation acts on the field strengths
alone. Antisymmetry and the Maurer–Cartan identity give
\[
\Delta J^\mu=-\frac{2\Delta L_9}{f_\pi^2}
(\Box J_2^\mu-\partial^\mu\partial\cdot J_2).
\]
For regular massive-pion form factors the Fourier projector vanishes at
zero transfer, including for nonconserved axial current. Thus the explicit
tree contribution to \(g_S,g_A(0)\) vanishes. The verifier checks the
projector, an independent PCAC integral and the rotor scalar derivative
against P299. It transfers the committed charges, retaining integration
differences separately.

Set \(r=f_\pi r_{\rm phys}\) in natural units and
\(d_9=\Delta r_\pi^2(f_\pi/\hbar c)^2/6=0.00278536337437\).
The added spacelike form factor is \(-d_9 Q^2/f_\pi^2\), giving
\( +0.07621880034\,{\rm fm}^2\) in the radius. For static electric
monopoles \(\int_0^r4\pi x^2\nabla^2\rho\,dx=w'-2w/r\)
with \(w=4\pi r^2\rho\). Apply this only to
\[
 w_1=\frac{8\pi}{3f_\pi}r^2\sin^2 F,\qquad
 w_2=\frac{2\pi}{f_\pi}r^2(1-\cos F).
\]
[rotor.py](rotor.py) extends the P289/0002 finite rotor at \(R=9,L=4\)
because the old API discards the transition matrices. Add both shells
with their own matrices to each enclosed transition and mean before
squaring. For the spatial dipole, only the first magnetic shell changes,
by \(d_9[(\sin^2 F)''/r-2\sin^2 F/r^3]\). This is the vector
\(\ell=1\) Laplacian on \(u=\sin^2 F/r\). Its moment integrates to
\([r^3u'-r^2u]_0^\infty=0\). At \(F=\pi-ar+O(r^3)\)
the two electric corrections start at \(r^3\) and the apparent \(1/r\)
magnetic singularity cancels. The massive tail removes the outer terms.
Direct radial differencing agrees to \(10^{-5}\). The static shells
leave the \(L_5\), quartic, toroidal and WZW pieces untouched.

For P298 Laplace–Beltrami, the mixed and projected zero-shift splittings
are \(0.07511155,0.07821371\) MeV. Their scalar increments for capture
closure are \(0.24754040,0.24633428\). With the new source the projected
results are \(0.08771781\) and \(0.06860216\) MeV for the positive and
reversed signs. Half the difference isolates **+0.00955783 MeV** of
interference. The average minus the baseline gives **−0.00005373 MeV**
from the square, beyond linear EFT accuracy. The saved results include
Haar ordering and the P282 sensitivity. The static projected sum omits
states outside the subspace. Physical nonstatic transitions require the
full four-projector and short-distance matching.

## 2. Resolved scalar string arms

Use the P301 symmetric spin–flavor state with antisymmetric color and
a fixed junction. The chiral scalar interaction
\(\sigma r(\bar q_L U q_R+\mathrm{h.c.})\) is evaluated at \(U=1\).
The confinement law and string tension \(950\,{\rm MeV/fm}\) are hypotheses.
In units \(\sqrt{\sigma}=\sqrt{950\,\hbar c}\) the Hamiltonian is
\(\alpha\cdot p+\beta(m+(1-v)x)+vx\), with \(v=0\) primary and
\(v<1/2\) in sensitivity runs. For the regular \(s_{1/2}\) spinor
\((g,i f\,\boldsymbol\sigma\cdot\hat r)/\sqrt{4\pi}\),
\[
 g'=-(E+m+(1-2v)x)f,\qquad f'+2f/x=(E-m-x)g.
\]
[arm.py](arm.py) enforces the regular expansion and asymptotic decaying
ratio. The radius 11 to 13 change shifts \(E\) by less than \(10^{-6}\)
MeV. The scalar derivative from changing \(m\) agrees with
\(s=\langle\beta\rangle\).

For \(m=v=0\), squaring on reduced waves \(G=xg,F=xf\) gives diagonal
oscillators \(h_l=-\partial_x^2+x^2+l(l+1)/x^2\) with \(l=0,1\)
and constant off-diagonal \(-1\). Ground oscillator functions have
overlap \(\sqrt{8/(3\pi)}\). Ritz and the lower block resolvent give
\[
 \lambda=E^2\le 4-\sqrt{1+8/(3\pi)},\qquad
 (5-\lambda)\|F\|\le\|G\|,\qquad
 s\ge0.695505236.
\]
The complement of the upper oscillator ground has diagonal lower bound
5 and mixing norm 1. The eigenvalue below 4 is simple, and
\(Es=\langle x\rangle>0\) selects positive energy. The lower spin
projection is \(-1/3\), so P301's additive \(5/3\) gives
\(g_A/g_V=5(1+2s)/9\ge1.328339\),
\(A_\beta=2g_A(1-g_A)/(1+3g_A^2)\le-0.1386\) for \(g_V=1\).

With unit-normalized \(\rho=G^2+F^2\), \(j=2GF\), distinct pairs give
\[
 J=\iint\frac{\rho(x)\rho(y)}{\max(x,y)}dx\,dy,\quad
 K=\frac29\iint j(x)j(y)\frac{\min(x,y)}{\max(x,y)^2}dx\,dy,\quad
 \Delta_{\rm EM}=\frac{\alpha\sqrt{\sigma}}3(K-J).
\]
The transverse current is a dipole. Angular averaging contracts
\((\boldsymbol\sigma_i\times n)\cdot(\boldsymbol\sigma_j\times n')\)
against \(n\cdot n'\), giving \(2\boldsymbol\sigma_i\cdot
\boldsymbol\sigma_j/9\). The unlike-pair terms cancel in the difference.
The identical pair has triplet spin and its squared charge changes by
\(-1/3\). Magnetic energy enters with the opposite sign. Self energies
are absorbed into the mass matching.

For the B2 bound, put \(t=2.640285,\ p=\sqrt{1-8/(3\pi)}\).
Projecting out both oscillator ground functions gives
\((7-t)u\le p\|F\|+v_\perp,\ (9-t)v_\perp\le p+u\)
for the two omitted norms. Solving together yields
\(w=\sqrt{u^2+v_\perp^2}<0.08570\). Pure-state trace distance bounds
the radial probability variation by \(w\). The normalized projection
is a mixture of s and stochastically larger p radii. Its Coulomb energy
is at most \(\sqrt{2/\pi}\). Bounding the oscillation of the sum of the
two potentials by their values at zero gives
\(J\le\sqrt{2/\pi}+w(\sqrt{(t+1)/2}+2/\sqrt{\pi})<1.011\).

There is a stronger bound in the independent-arm model. For the spinor
product use the hydrogen inequality
\(\langle1/|x_1-x_2|\rangle^2\le\langle p_{\rm rel}^2\rangle\)
from minimizing the Coulomb ground-state inequality over its coupling.
Parity makes \(\langle p_1\cdot p_2\rangle=0\) within the \(s_{1/2}\)
subspace. Thus \(J^2\le\langle p^2\rangle/2\).
Dilation of \(H^2\) gives
\(2\langle p^2\rangle=\lambda+2\langle G,F\rangle\le
\lambda+\sqrt{1-s^2}\).
Consequently \(J<0.916353,\ \Delta_{\rm EM}>-0.965077\) MeV and
\(\Delta_{np}>0.823763\) MeV at the P299 mass difference 2.572 MeV.
Even the weaker bound clears 0.7238 MeV.

The ODE gives \(s=0.73109084,\ g_A=1.36787871,\ J=0.75946584,\)
\(K=0.04645187,\ \Delta_{\rm EM}=-0.75092602\) MeV.
With \(g_S=Z_Ss\), the electron-only free threshold requires
\(Z_S>0.7778968\). At \(Z_S=1/2\) the splitting falls to 0.18926 MeV.
A 40% vector admixture lowers \(g_A\) to 1.19248. The file also varies
the light mass. The mass \(3E=2103.50\) MeV remains 1871.45 MeV even
under the estimate \(\sqrt{(3E)^2-3\langle p^2\rangle}\).
This is a recoil diagnostic. A joined description must match the pion
flux and split winding. For excision radius \(R\),
\(B_{\rm ext}=(F(R)-\sin(2F(R))/2)/\pi\). Three cuts on the relaxed
P298 profile reject adding a unit core to this positive exterior.
No microscopic boundary condition follows from this accounting.

## 3. Rotating diagonal phase and the Chern–Simons source

The [GPU solver](response.py) starts from the **uneliminated** P298
connection with the light-vector truncation made explicit. Use
\(D=\mathrm{diag}(1,1,-2),\ T=\mathrm{diag}(1,1,0)/2\),
\(U=\mathrm{diag}(e^{i\phi}A e^{iF\tau\cdot n} A^\dagger,e^{-2i\phi})\)
and \(A^\dagger\dot A=i\tau\cdot\Omega/2\). With \(L=-iU^\dagger dU\),
\(A_s=0,\ {\cal A}=h(s)L+g_5T\sum_j\psi_j(s)\omega_j\),
\(h'=1/(2Va^2)\), use the even Dirichlet modes of
\(-\partial_s a^2\partial_s\). Here \(a(s)\) is the warp factor.
The body rotates with velocity \(\Omega\times x\).
Neither \(D\) nor \(T\) contributes to commutators of the light
connection. In \(F=d{\cal A}+i{\cal A}^2\) the chiral tangential
piece is \(-ih(1-h)L^2\) in form notation. The P298 curvature shift
changes its commutator coefficient, generating the already included
\(\kappa_4\). It produces no extra phase gradient. The normal kinetic
cross term integrates to zero as \(\int a^2h'\psi'_j=0\).

Choose orientation \(dt\,d^3x\,ds\) and variation
\(-N_c/(8\pi^2)\int\mathrm{Tr}(\delta{\cal A}\wedge F\wedge F)\).
The temporal vector variation gives \(-g_j\omega_{0j}B^0\),
\(g_j=(N_c/2)g_5\int6h(1-h)h'\psi_j ds\), fixing the sign to P289.
For \(\delta{\cal A}=hD\,d\delta\phi\), the pure light chiral term is
a divergence by conservation of the winding current. The term with one
vector vanishes by the traceless light generators. For two vectors use
\(\mathrm{Tr}(DT^2)=1/2\), integrate the spacetime derivative by parts
and use \(\int h(\psi_i\psi_j)'=-\int h'\psi_i\psi_j\).
This leaves
\[
 \delta S=\tfrac14\sum_{ij} k_{ij}\int\delta\phi\,d\omega_i\wedge d\omega_j,
 \qquad k_{ij}=\frac{N_cg_5^2}{4\pi^2}\int h'\psi_i\psi_j ds .
\]
The abelian one-form is \(W_i dt-\mathbf W_i\cdot d\mathbf x\),
\(\mathbf W_j=y_j(r)\,\hat e\times n\). Its radial curl is
\(2y_j(\hat e\cdot n)/r\). Thus for \(\phi=u(r)\hat e\cdot n\)
the off-diagonal static Hessian is
\(M_j=-\sum_i k_{ij} W_i'/r\), with angular factor \(4\pi/3\).
The diagonal octet is orthogonal by trace to all light isorotations and
translations. Their zero modes have already been projected out in this
flavor block. The vector variables have a positive Proca mass.

Use \(f=f_\pi\) units, \(s_F=\sin F,\ c=\cos F,\ G=F'^2+2s_F^2/r^2\),
\(X=(a-\delta,a+\delta,x_s)\) with P289 mass-squared inputs,
\(x_s=2b-a\). Expanding P289's \(Z(U),L_8\) before solving gives the
following quadratic forms with measure \(r^2dr\), suppressing \(4\pi/3\).
Primes denote radial derivatives.
\[
\begin{aligned}
 H[u]&= Z_\eta(u'^2+2u^2/r^2)-2\ell a F's_F uu'+m_\eta^2 u^2,\\
 Z_\eta&=1+\ell a(c-1)+2[1+\ell(x_s-a)],\\
 m_\eta^2&=(ac+2x_s+\beta(a^2\cos2F+2x_s^2))/f^2-\ell acG/2,\\
 J_\delta[u]&=[\ell f^2 G s_F/2-s_F(1+2\beta ac)-2\ell f^2s_F/r^2]u
                 -\ell f^2 cF'u',\\
 V_j[y]&=2[y'^2+(m_j^2+2/r^2)y^2],\qquad
 J_{\Omega j}[y]=-2g_j r B^0 y.
\end{aligned}
\]
The independent parameters are \(\delta/f^2,\Omega/f\).
The linear source from eliminating the toroidal vector is
\(J_\Omega^{\rm eff}=-M V^{-1}J_\Omega\) and the phase stiffness
is \(H_s=H-MV^{-1}M^T\). The energy cross term is
\(-J_\delta^T H_s^{-1}J_\Omega^{\rm eff}\).
The effective rotor Lagrangian has the opposite sign, with
\(C=(4\pi/3f^2)J_\delta^T H_s^{-1}J_\Omega^{\rm eff}\).
Subtract the old toroidal inertia once before including the simultaneous
solution. Polarizing the minimized energy checks the sign and gives zero
on switching off only the phase's rotation source.

The lowest mode gives \(k_{00}=2.1247581,\ C/I_1=-7.34527\times
10^{-6}\,\mathrm{MeV}^{-1}\). The full coupled linear solve agrees with
the Schur reduction. With three even vectors, including their mixed
overlaps and higher temporal fields on the same frozen pion profile,
the result is \(-7.88228\times10^{-6}\,\mathrm{MeV}^{-1}\).
Both miss the diagnostic \(+9.42\times10^{-5}\). The latter is a
sensitivity calculation. A full bulk stationary solution with other
flavor sectors, axial modes, and a re-quantized SU(3) rotor is outside
this truncation. No additional axial or scalar shift is inserted into
the P299 rates from this test.

## 4. Three-dimensional pion–vector Hessian

Use a geodesic pion perturbation \(q\) and background spatial derivative
matrix \(L\) in an orthonormal tangent frame. Write \(P_i=\nabla_iq\),
\(G=LL^T,\ A=PL^T+LP^T\), and
\(W=PP^T+(Lq)(Lq)^T-|q|^2G\). The sphere curvature gives
\(\delta G=A,\delta^2G=2W\). The P300 unshifted-mass pion block is
\(\mathrm{tr}W+m_\pi^2\cos F\,q^2\). For the relaxed case differentiate
\(Z(F)\mathrm{tr}G/2+V(F)\) including both derivatives of \(Z\).
The additional quartic static and kinetic forms are
\[
 H_4=\kappa_4\left[
 \mathrm{tr}G\,\mathrm{tr}W-\mathrm{tr}(GW)
 +((\mathrm{tr}A)^2-\mathrm{tr}(A^2))/2\right],\quad
 K_4=\kappa_4(\mathrm{tr}G\,q^2-|Lq|^2).
\]
For \(B=-\det L/(2\pi^2)\) one has
\(B'=-\mathrm{cof}(L):P/(2\pi^2)\) and
\(B''=-(\mathrm{cof}(P):L-q^2\det L)/\pi^2\).
The vector constraint is a stationary maximum in the static temporal
field. With \(A_V=-\nabla^2+m_V^2\), \(b=g_\omega B'\) it gives
\[
 H_\omega=g_\omega W_0 B''+\langle b,A_V^{-1}b\rangle,\qquad
 K_\omega=\langle j,A_V^{-1}j\rangle-\|A_V^{-1}b\|^2.
\]
Here the first term of \(H_\omega\) is integrated over space.
The metric follows by expanding the conserved-current Proca resolvent
\((A_V-\omega^2)^{-1}\) at zero frequency. It includes the spatial
current per unit velocity \(j=g_\omega\,\mathrm{cof}(L)q/(2\pi^2)\).
It tests low-frequency response. The sign of the static stiffness
requires no low-frequency extrapolation to a vector pole.

For \(u=\hat e\cdot n\), \(t=\hat e-un\), set
\(q=a(r)un+b(r)t\) in the electric \(K=1\) subspace.
In this frame \(L=F'nn^T+(\sin F/r)(I-nn^T)\). The tangential rows
of \(P\) are
\([(a-b\cos F)tn^T+(a\cos F-b)u(I-nn^T)]/r\).
The radial row is \(a'un+b't\).
The spatial current \(j_r un+j_t t\) has orthogonal \(\ell=0,2\)
coefficients \((j_r+2j_t)/3,j_r-j_t\) with weights \(1,2/9\).
The temporal perturbation has \(\ell=1\) and weight \(1/3\).
No static vector contribution is counted twice.

CuPy assembled the Cartesian forms on the RTX 3070 with \(4\times8\)
polar Gauss and azimuthal nodes and six radial nodes per spline cell.
Cubic splines obey \(a(0)=-b(0)\), zero radial derivatives at zero,
and Dirichlet outer walls. A second orientation checks isotropy.
The translation \((a,b)=(F',\sin F/r)\) is projected out after
whitening the kinetic metric. Its norm agrees with \(E_{\rm cl}/f_\pi\)
within 0.001. The table gives squared frequencies in \(f_\pi^2\).

| P298, radius and cells | pion block | frozen temporal field | coupled lowest | projected next | free box floor |
|---|---:|---:|---:|---:|---:|
| P300 bare, 5 and 100 | −6.42120 | −7.25727 | 0.00000310 | 2.67361 | 2.67639 |
| P300 bare, 7 and 100 | −6.42102 | −7.25723 | 0.00003731 | 2.48196 | 2.48302 |
| P300 bare, 7 and 140 | −6.42120 | −7.25727 | 0.00000307 | 2.48196 | 2.48302 |
| Relaxed, 7 and 140 | −5.88500 | −7.10533 | 0.00000336 | 2.48148 | 2.48302 |

The P300 negative direction has positive coupled Rayleigh quotient
19.25424 on the fine bare grid. The lowest coupled state overlaps
translation by more than 0.99999999. The next level follows the
finite-box floor above \(m_\pi^2=2.28160\). Thus the instability
is absent in the tested electric block. This does not prove unrestricted
stability, determine the full frequency spectrum, or restore the withdrawn
one-loop mass.

## 5. Joint tests and replay

For P299 and P302 the release is
\(Q_H=m_e-B_H-\Delta_{np}-m_{\nu,\min}\), using the P299 electron
0.7118044047411116 MeV and P297 conditional populated modes.
Free neutron decay requires \(\Delta_{np}>m_e+m_{\nu,\min}\).

| Branch | \(\Delta_{np}\) MeV | \(g_A/g_V\) | \(Q_H\) MeV | \(A_\beta\) |
|---|---:|---:|---:|---:|
| P282 rounded, no shift | 0.06727625 | 0.81829293 | +0.64450922 | +0.09883616 |
| P298 static shifted | 0.08771781 | 0.94983655 | +0.62406765 | +0.02570953 |
| Scalar arms alone | 1.12943962 | 1.36787871 | −0.41765416 | −0.15218280 |

The `weak_inputs` records pass the three correlated tuples to P306.
P299 rates here retain its imported weak constants. P306 tests the
revised weak sector separately. Lean checks the algebraic implications
of the resolvent and relative-coordinate estimates, interference,
charge accounting, mixed response and Gauss constraint. It does not
certify the discretization or eigenvalues.

Run `verify_p304.py` in the repository venv on the GPU host with
CuPy, cuBLAS, cuSOLVER and NVRTC available. The recorded run used CuPy
14.3.0 and CUDA runtime 12090. The verifier writes `results.json`
beside itself unless given `--out PATH`.
