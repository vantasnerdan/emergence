# P304 · Finite currents, two mass exclusions and the pion–vector determinant

[Provenance](../../proposal.yaml) · [Verifier](verify_p304_v2.py) · [Spectrum](determinant.py) · [Results](results.json) · [Lean](../../../../formal/Emergence/BaryonCoreClosure.lean)

The scalar arms retain both favorable weak signs at the finite light masses.
The absolute mass fails even after the proposed recoil correction. A second
Hamiltonian with an exactly free center of mass also fails at the same tension.
For the alternative soliton, the pion–light-ω Hessian passes both parities on
three radial spaces. Even a stable spectrum cannot identify a one-loop mass
from the selected meson inputs. We exhibit the missing finite coefficient.

The [first derivation](../0001/derivation.md) supplies the rotor, source,
spin, η susceptibility and Cartesian GPU tests. The new verifier reruns them.
Its inputs come from [the common reader](../../../../scripts/frontier_inputs.py)
on the reconciled release a737c4e. The soliton calculation uses the relaxed
P298 coupling pair and the P289 matched mass and kinetic terms. It includes
one light vector, with no assumption that this spans the bulk KK tower.

## 1. Finite charged-current matrix element

Take the P299 mass difference and P289 mass ratio with unit scalar matching,
giving \(m_u=2.12915153,\ m_d=4.70115153\) MeV. Solve the two radial problems
in §2 of the first derivation separately, with normalized reduced waves
\((G_i,F_i)\). The spectator pair is \(u,d\) on both sides. Set
\(P=\int G_uG_d\,dx,\ Q=\int F_uF_d\,dx\). The one-body currents obey
\[
 g_V=P+Q,\qquad g_S=P-Q,\qquad g_A=\tfrac53(P-Q/3).
\]
Subtract the two Dirac equations between the bra and ket. The common
self-adjoint operator drops out, leaving
\((E_d-E_u)g_V=(m_d-m_u)g_S\) for the strong part. Normalization gives
\(1-g_V=\|\psi_d-\psi_u\|^2/2\), quadratic in the mass splitting.
Each identical pair is a spin triplet. Its distinct-pair Coulomb and
magnetic integrals give \(D_i=J_i-K_i\) as in attempt 0001. The two unlike
pairs cancel by flavor interchange, including their spin factors. Thus
\[
 \Delta_{np}=E_d-E_u+\alpha\sqrt{\sigma}(D_d-4D_u)/9 .
\]
This includes first-order EM energy on strong wavefunctions. EM corrections
to weak vertices and scalar matching beyond the unit convention are excluded.

| Quantity | Result |
|---|---:|
| \(g_V\) | 0.9999987863 |
| \(g_S/g_V,\ g_A/g_V\) | 0.73214226, 1.36904695 |
| Strong, EM and total splitting (MeV) | +1.88306988, −0.75146511, +1.13160477 |
| Absolute Ward residual (MeV) | \(3.50\times10^{-13}\) |
| \(A_\beta\) | −0.15257515 |

Changing the outer radius from 10 to 13 in string units and doubling
the integration mesh changes the reported currents and splitting by
less than \(10^{-7}\). The finite tuple with the P299 electron pole
0.711804405 MeV passes to P306 under **weak_inputs_finite**. Its axial
field stores the ratio, so the core rate carries another factor \(g_V^2\).
The original **weak_inputs** and original P299 and P302 records remain
the chiral comparator. No rate in this branch identifies a physical neutron.

## 2. Can recoil repair the mass?

Measure energies in \(\sqrt{\sigma}=\sqrt{950\,\hbar c}\) and lengths in
its inverse. For the positive \(s_{1/2}\) arm of attempt 0001 at zero
mass and zero vector fraction, the diagonal oscillator floors are 3 and
5 and the off-diagonal norm is one. For upper and lower component norms
\(u,w\) the form \(3u^2+5w^2-2uw\) therefore gives \(E^2\ge4-\sqrt2\).
For \(m\ge0,\ 0\le v<1/2\) use
\(H=\alpha\cdot p+\beta[m+(1-v)x]+vx\). The anticommutator with β gives
\[
 E\langle\beta\rangle=m+(1-v)\langle x\rangle+v\langle x\beta\rangle
 \ge m+(1-2v)\langle x\rangle>0.
\]
No eigenvalue can cross zero there. Feynman–Hellmann derivatives on the
positive branch are \(\langle\beta\rangle\) and \(\langle x(1-\beta)\rangle\),
both nonnegative. The scan checks their signs for masses \(0,m_u,m_d,30\)
MeV and fractions \(0,0.2,0.4,0.48\).

Squaring the norm of \((H-vx)\psi=(E-vx)\psi\), the spin derivative
term has norm \(1-v\). The scalar potential squared dominates \(v^2x^2\)
pointwise and \(E>0\), giving \(\langle p^2\rangle\le E^2+1\).
Consequently the independent-arm subtraction, even at unequal masses,
satisfies
\[
 M_{\rm rec}^2/\sigma=(\sum E_i)^2-\sum\langle p_i^2\rangle
 \ge 2\sum_{i<j}E_i E_j-3\ge6(4-\sqrt2)-3.
\]
The floor is **1531.671 MeV**. The P300 comparator is 938.918754 MeV.
The massless numerical recoil mass would require multiplying the tension
by 0.251709 to reach that comparator. This inverse fit is diagnostic only.

## 3. A mobile junction and an exact center-of-mass exclusion

As a separate hypothesis let the junction minimize its energy at each
configuration. Use the spinless relativistic three-body Hamiltonian on
relative coordinates at total momentum zero,
\[
 H_Y=\sum_i\sqrt{p_i^2+m_i^2}
 +\sigma\inf_z\sum_i|r_i-z|-\kappa\sum_{i<j}1/r_{ij}.
\]
Here \(\kappa\) is an optional dimensionless attractive strength per pair,
independent of the meson coupling \(\kappa_4\). The pure string has
\(\kappa=0\). This model has no single-arm recoil prescription.

Pairwise triangle inequalities give
\(\sum|p_i|\ge\sum_{i<j}|q_{ij}|\), with \(q_{ij}=(p_i-p_j)/2\) conjugate
to the separation, and \(\inf_z\sum|r_i-z|\ge\sum_{i<j}r_{ij}/2\).
For completeness the momentum-space kernel of
\(|q|^{-1/2}r^{-1}|q|^{-1/2}\) is
\(1/(2\pi^2\sqrt{|p||q|}|p-q|^2)\). Schur's test with weight
\(|q|^{-3/2}\) bounds its norm by
\[
 \frac2\pi\int_0^1\log\!\frac{1+x}{1-x}\,\frac{dx}{x}
 =\frac\pi2.
\]
The angular integral and inversion of the radial tail give the integral,
and the series over odd inverse squares gives its value. The verifier
also checks it by quadrature. Thus \(|q|\ge 2/(\pi r)\) as quadratic
forms. Minimizing each remaining \(c/r+\sigma r/2\), \(c=2/\pi-\kappa>0\),
gives
\[
 E_0\ge3\sqrt{2\sigma(2/\pi-\kappa)}.
\]
For an upper check choose the Gaussian
\(\exp[-(\rho^2+\lambda^2)/(2a^2)]\) in orthonormal Jacobi coordinates
\(\rho=(r_1-r_2)/\sqrt2,\ \lambda=(r_1+r_2-2r_3)/\sqrt6\).
A coordinate relative to the centroid and a momentum have component
variances \(a^2/3\) and \(1/(3a^2)\). Using the centroid as trial junction,
\(\sqrt{p^2+m^2}\le |p|+m\) and \(a=1/\sqrt{\sigma}\) gives the upper
bound \(12\sqrt{2\sigma/(3\pi)}+\sum m_i\).

For either nucleon **1465.654 ≤ E₀ ≤ 2404.934 MeV** for the pure string,
to quoted precision. An attraction of 0.30 still leaves a 1065.764 MeV
floor. At 0.40 the floor drops to 893.546 MeV. A strength of at least
0.37535946 is necessary to evade the exclusion. Sufficiency does not follow.
These bounds apply to this spinless Hamiltonian. Its spin currents cannot
be borrowed from the fixed arms. Residual interactions, a self-consistent
chiral exterior or source-dependent binding define different hypotheses.
Adding a second unit of winding would violate the charge constraint.

## 4. All angular sectors of the regulated pion–ω theory

Use the invariant quadratic forms in §4 of attempt 0001. Write
\(g=F', f=\sin F/r, C=\cos F,\ k=K(K+1)\) and normalize scalar harmonics
to unit norm. The electric perturbation is \(aY n+b\nabla Y/\sqrt{k}\).
The magnetic perturbation has only the tangent component, rotated through
90 degrees. At \(K=0\) only the radial component exists. To integrate
the angular forms use \(\int|\nabla Y|^2=k,\ \Delta Y=-kY\) and
\(\int|\nabla^2Y|^2=k(k-1)\) by integration by parts on the unit sphere.
An exact representative for the quadratic contractions of the electric
derivative matrix is
\[
 P=\begin{pmatrix}
 a'&b'&0\\
 (\sqrt k a-Cb)/r&(Ca+h_+b)/r&0\\
 0&0&(Ca+h_-b)/r
 \end{pmatrix},\quad h_\pm=(-\sqrt k\pm\sqrt{k-2})/2
\]
for \(K>0\). The sum and squared sum of the two angular eigenvalues
give the trace and norm moments. For magnetic modes the angular gradient
rotates in the radial column as well as in the tangent components.
The code contracts both forms before radial integration.

Use cubic radial splines vanishing at the wall, twelve Gauss points per
cell and regular origin data. For electric \(K=1\) require
\(b(0)=-\sqrt2 a(0)\) and both derivatives zero. Other components vanish
at the origin. Compare the vacuum using a reversed radial basis sign to
preserve its regularity relation. Let \(M\) be the local pion inertia.
The vector box has Dirichlet temporal and toroidal harmonics \(j_K(tr)\)
and longitudinal modes from the normalized temporal gradients.
The poloidal harmonics have components
\((\sqrt{k}j_K(x)/x,j_K'(x)+j_K(x)/x)\), \(x=tr\), with
\((xj_K)'=0\) at the wall. All retained vector functions are normalized
and checked for orthogonality within each family.

With \(c_\omega=g_\omega/(2\pi^2)\), the electric spatial current per
velocity is \(j=c_\omega(f^2a,gfb)\). The charge variation is
\(B=-c_\omega[f^2a'+gf(2Ca-\sqrt{k}b)/r]\).
The code checks \(B=-\mathrm{div}\,j\) in each retained temporal basis
by integration by parts. Thus the longitudinal coefficient is \(B/t\).
For magnetic modes only the toroidal current contributes. Set
\(s=\xi^2,\ A=t^2+m_V^2\) in pion units. The exact Euclidean longitudinal
kernel splits as
\[
 \frac{B^2+sB^2/t^2}{A+s}=\frac{B^2}{A}+
 \frac{s}{A+s}\left(\frac{m_V B}{t\sqrt A}\right)^2.
\]
Add the first term to the static Hessian \(H\). Collect the rows
\(m_V B/(t\sqrt A)\) and the transverse current coefficients into \(U\).
For \(K=1\), identify the translation \((g,\sqrt2 f)\) and rotation
\(b=\sin F\) against the lowest modes in the metric \(M+U^TA^{-1}U\).
Subtract only their small grid restoring eigenvalues in that metric.
The corresponding zero frequencies contribute zero to the energy.
The fine-grid overlaps exceed 0.99999999 and the squared pinning terms
are 0.00004643 and 0.00003801.

Whiten \(H,U\) with the local \(M\). The symmetric matrix
\[
 \mathcal D=\begin{pmatrix}H+U^TU&-U^T\sqrt A\\
                 -\sqrt A\,U&A\end{pmatrix}
\]
has Schur complement \(H+sI+sU^T(A+sI)^{-1}U\) after adding \(sI\).
The verifier independently compares its log determinant after dividing
out \(\det(A+sI)\) at \(s=1,16,256\). This retains the full frequency
dependence of all retained vector modes. The first noncollective squared
frequencies at radius 6 are 2.553337 and 2.850075 in the electric and
magnetic \(K=1\) sectors, near their free box floors 2.555759 and
2.842457. Moving the wall from radius 5 to 6 at the same mesh spacing
shifts each level by over 0.1, within 0.02 of its free-floor shift.
They supply no bound-state claim.

At \(s=16\) remove the velocity response at fixed static stiffness. The
log determinant decreases by 0.353892 electric and 0.214483 magnetic
on the fine \(K=1\) grid. Extrapolating the zero-frequency inertia
instead increases it by 0.038806 and 0.018213. The signs follow from
\(0<s/(A+s)<s/A\) and monotonicity of the log determinant on positive
matrices. The verifier requires both contrasts on every mesh.

For \(K=0,\ldots,6\) the verifier diagonalizes every allowed parity.
For \(K\ge7\) write \(x=\sqrt{k}-\sqrt{56}\). Before the positive
charge term, the static matrix is exactly \(H_0+xH_1+x^2H_2\) on the
common radial space. The angular contractions contain \(h_++h_-\),
\(h_+h_-\) and \((h_+-h_-)^2\), so no extra radical remains. Three
indices recover the coefficients and a fourth independently checks the
reconstruction. At radius 6 with 90 cells the minimum eigenvalues relative
to \(M\) are (5.35160, 0.36398, 0.02807) electric and
(6.05623, 0.42012, 0.02807) magnetic. All three grids pass this test.
The charge term is positive semidefinite, and completing the block square
preserves positivity for the dynamical matrix. This covers every angular
index for stability on the stated radial spaces. It gives neither a
continuum spectral proof nor a sum of the ultraviolet tail.

## 5. Why the one-loop mass is not identified

Use \(\int_0^\infty\log[(\xi^2+a^2)/(\xi^2+b^2)]d\xi=\pi(a-b)\),
obtained by differentiation. With canonical oscillator normalization the
vacuum-subtracted, unrenormalized energy is
\[
 \frac{f_\pi}2\sum_{K,\mathrm{parity}}(2K+1)
 \left[\mathrm{Tr}\sqrt{\mathcal D}-\mathrm{Tr}\sqrt A
       -\mathrm{Tr}\sqrt{\mathcal D_{\rm free,\pi}}\right].
\]

| Radius, cells, vector roots per family | Through K=2 (MeV) | Through K=4 | Through K=6 |
|---|---:|---:|---:|
| 5, 50, 100 | −23350.19 | −77011.92 | −175247.76 |
| 6, 60, 120 | −23351.30 | −77020.22 | −175272.84 |
| 6, 90, 180 | −43983.96 | −149172.01 | −341749.31 |

The volume change at fixed radial resolution is small compared with the
change upon refinement. These raw sums include momenta far above the
range of the truncated EFT. No subtraction inferred from a nucleon target
is applied. The finite-part obstruction is independent of the size of
the raw sums.

Allow the local chiral invariant whose static energy density is
\(\hbar h(\mathrm{tr}\,G_{\rm phys})^3/f_\pi^2\), with \(\hbar\) here a
loop-counting marker. The spacetime completion uses the cubed contraction
of covariant chiral derivatives. It starts at six pion fields with sources
off. Its coefficient is invisible to the matched masses, radiative pion
vertex and four-pion data at this order. A loop-order insertion affects the
determinant only at the next order. The tree background is stationary, so
its first-order shift adds no further energy. On that background the
mass changes by \(hC_6\), where
\[
 C_6=4\pi f_\pi\int r^2(g^2+2f^2)^3\,dr=9.186296\times10^6\ {\rm MeV}.
\]
For raw sums \(X,Y\) on two meshes, choosing \(h'=(X-Y+h C_6)/C_6'\)
matches this one background for **every** \(h\). The verifier uses 0 and
\(10^{-4}\) as distinct algebraic controls. Even \(10^{-6}\) changes the
mass by 9.1863 MeV. This exhibits nonuniqueness. It supplies no universal
renormalization prescription or estimate of a natural coefficient.
A unique mass needs independent short-distance matching of the allowed
operators. Neither a zero finite part nor an arbitrary core mass offset
follows from the inputs.

## Replay and scope

Run the repository venv's Python on **verify_p304_v2.py** on the GPU host
with the CuPy runtime of attempt 0001. The script writes **results.json**
by default. The Cartesian tests use the GPU and the radial determinant
uses single-thread CPU linear algebra. Lean checks the oscillator and
pair inequalities, recoil implication, longitudinal identity, polynomial
positivity implication and finite matching ambiguity. The differential
equations, operator domains, discretization and floating-point spectra
are separate from those algebraic proofs.
