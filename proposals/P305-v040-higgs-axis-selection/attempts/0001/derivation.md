# P305 · Magnetic selection and sterile alignment

[Verifier](verify_p305.py) · [Results](results.json) · [Lean](../../../../formal/Emergence/HiggsAxisSelection.lean)

**Scope.** On the P283 and P297 bundles a single finite-range hop selects the three charged sectors. The largest fractional distortion in the coupled example is $1.4462\times10^{-7}$. The electroweak scale, soft operators and ultraviolet matching are inputs. A permitted hard threshold spoils the alignment. The P297 sterile obstruction persists unless an additional flavor sector distinguishes copies. We give one such sector below. This tests the hypotheses in Fleet 1788–1790 and 1804 on the reviewed P297 branch.

## 1. Two selectors on the same torus

Use the fitted $T=\operatorname{Im}\tau=1.292858$. In order $e,u,d,\nu$, the Higgs bundles $(M,\alpha,\beta,\eta)$ are $(12,0,0,+)$, $(11,0,1/2,-)$, $(12,0,1/2,-)$ and $(6,1/2,0,+)$. The corresponding lowest Landau spaces have dimensions $7,5,6,3$. The left and right bundles in the trilinear overlaps are those in P297, including P283's shared $Q$ and right fluxes $6,7$ for $u,d$. All doublets below use hypercharge $+1/2$, with conjugation in up and neutrino couplings.

**H1.** For a stiff unit winding $\Phi=F e^{2\pi i y}$ take the two clock orientations $z=\pm1$, charges $q=(-1,1,1,0)$ and local square $|\mu+zqF\cos(2\pi y)|^2$. Integration over $x$ conserves the guiding-center label $j$. Unfolding the $y$ Gaussian gives the projected harmonic
$$
\langle\cos(2\pi p y)\rangle_j=f^{p^2}\cos(2\pi p(j+\alpha)/M),\qquad
f=e^{-\pi/(2MT)} .
$$
Thus with $c_j=\cos(2\pi(j+\alpha)/M)$, the charged directional part is $F^2 f^4(2c_j^2+z q \rho f^{-3}c_j-1)/2$ up to a constant, $\rho=4\mu/F$. Reflection preserves $c_j$. The nearest allowed point to $-zq\rho f^{-3}/4$ wins. At $z=+1$ the zero-based orbifold indices $(1,4,4)$ win simultaneously for $2.31804406<\rho<2.75443669$. The up minimum also beats the opposite sign above $2.58568474$. The point $\mu/F=2/3$ lies inside. Only the lowest-level comparison follows. At the same point, the local-square off-block norms from these axes into levels 1 and 2 in units $F^2$ are $(0.05506,0.01129,0.05506)$.

**H3.** Instead, act on the cover by
$$
T_M f(x,y)=e^{-i\pi y} f(x+1/M,y),\qquad C_M=(T_M+T_M^\dagger)/2.
$$
In the P297 gauge the Fourier factor is $e^{i\pi M x(2l+2(j+\alpha)/M+y)}$ for $l\in\mathbb Z$. The phase from the shift cancels the transport factor's $y$ dependence, leaving $e^{2\pi i(j+\alpha)/M}$ independently of $l$ and of the Hermite polynomial in $y$. Hence the hop commutes with the background Landau Hamiltonian on every level. Reflection exchanges the two translations, so $C_M$ descends. Fluctuating connections would require their own gauge transport.

Use $2B\|(C_M+zqr/4)H_r\|^2$ on the three charged sectors, $\sqrt B=6$ PeV. The common interval including sign preference is
$$
2[\cos(\pi/11)+\cos(2\pi/11)] < r < 2+\sqrt3 .
$$
At $r=11/3$ the up penalty for reversing the sign is $0.0077060964 B$, and the lepton and down minima stay degenerate across signs. The hop alone has zero higher-level admixture. The coupling to the other operators below changes that conclusion. Winding, charges, finite range and stiffness are new hypotheses.

## 2. Independent sterile labels

Use the quadrature overlap $O$ of P297/0002, reversing the mode order on both sides as in its charged rotation. In units of the common Dirac scale, $D=O\,\mathrm{diag}(v_{\nu,k}/\bar v_\nu)\,C$ where $\bar v_\nu$ absorbs the normalization. The determinant in the seesaw obeys
$$
\det(-DR^{-1}D^T)\det R=-(\det O\det C\prod_k v_{\nu,k}/\bar v_\nu^3)^2 .
$$
Common rows $C_{kj}=y_j$ give rank one even for equal VEVs. A single nonzero VEV gives rank one even with an orthogonal link. The verifier checks both Dirac and seesaw ranks.

Introduce three sterile sites with open-chain nearest-neighbor matrix $J$ having off-diagonals $\sqrt{3/8}$. The neutral Higgs clock in reversed order is $K=\mathrm{diag}(-\sqrt3/2,0,\sqrt3/2)$. For a **real gauge-singlet** link $f_X X$ with canonical kinetic term, use
$$
V_X/f_X^4 = \tfrac14\|X^TX-I\|_F^2+\tfrac12\|KX-XJ\|_F^2 .
$$
The symmetry-breaking scale $f_X$ is taken equal to the fitted P297 Majorana scale $14.68984$ TeV. The chain strength matches the two spectra. Let $U$ order the orthonormal chain eigenstates from low to high with positive first components. At zero energy $C=XU$ is orthogonal and commutes with the nondegenerate $K$, leaving discrete signs. The numerical minimization starts from a nonorthogonal site matrix. The positive branch gives
$$
X\simeq\begin{pmatrix}
1/2&-1/\sqrt2&1/2\\
1/\sqrt2&0&-1/\sqrt2\\
1/2&1/\sqrt2&1/2
\end{pmatrix},
\quad \det C=1,\quad \sigma_{\min}(C)=1,\quad
\lambda_{\min}(V_X''/f_X^2)=0.75 .
$$
The neutral interaction contracts mode $k$ with site $j$ by $X_{kj}$ before the change of sterile basis. The four fitted P297 Majorana parameters specify $R$ **in that clock basis**. This is an additional flavor assumption. Use the frozen link below its breaking scale. The threshold uses its vacuum orientation, with link fluctuations integrated out. Quantum stability of the matching and dynamic generation of $R$ remain unproved.


## 3. A coupled scalar potential

**H2.** With $(6T)^{1/4}/\sqrt2$ removed from the lepton overlaps, the explicit tensors give
$$
\mathrm{Tr}(Y_1^\dagger Y_5)=0.00461401438,\quad
\mathrm{Tr}(Y_1^\dagger Y_1Y_1^\dagger Y_5)=0.00261479007 .
$$
A Gram mass term respects the symmetries of the Yukawa action and can rotate the axis. A lone clock does not protect it.

The following coefficients specify an illustrative matched four-dimensional EFT. Canonical real coordinates are $x=\sqrt{2}\operatorname{Re}H^0/v$, $v=2M_Z/\sqrt{g_2^2+g_Y^2}$ from W2. Every real symmetric bilinear $x^TDx$ extends to the gauge invariant $2\sum D_{ij}H_i^\dagger H_j/v^2$. We take
$$
V/v^4=\tfrac12 x^T(A+\mu_0 I)x+\tfrac{\lambda}{4}(x^Tx)^2+
\tfrac{1}{4}\sum_a \kappa_a(x^TD_a x)^2 .
$$
These are all the terms in this model. Additional allowed operators in the general multi-doublet potential could change the vacuum.

* For $A$, subtract the $+$ branch minimum of each charged hop as a sector mass counterterm **once**, even when comparing the opposite sign. Add oscillator gaps $2n B M/12$ in mass squared. For the uncharged clock sector choose a neutral lowest-level penalty $2B(I-\mathbf 1\mathbf 1^T/3)$, equivalently a complete graph of pairwise differences. This independent assumption lifts two neutral directions. All these terms enter $A$ divided by $v^2$. The common torus area has been chosen to give spacing $2B$ for flux 12.
* Include a soft mixing $-bb^T/8$ with $b_i=1$ on all 21 lowest modes and zero otherwise. This assumes symmetry-breaking spurions between different bundles after compactification. No individual target index occurs in $b$. Per bundle add $\ell f f^T$ for fixed-point matching at $(0,0)$ with $f_i=e^{-n_i}\operatorname{Re}\psi_i(0,0)$ and $\ell=1/(16\pi^2)$. The suppression specifies a finite resolution.
* With the physical normalization $g_r$ of each Yukawa tensor, include the illustrative hard-cutoff threshold $-2\ell N_c g_r^2\mathrm{Tr}(Y_i^T Y_j)$ at $\Lambda_{\rm match}=v$. The neutral block additionally receives $\ell(g_\nu M_R/v)^2\mathrm{Re}\,\mathrm{Tr}(Y_i^\dagger Y_j R^\dagger R)$. These are chosen finite matching terms. The operators are not independent predictions of a regulator. For chiral lowest-level fermions, products in the charged overlap are lowest-level sections by the covariant Leibniz rule. The flat-sterile overlap uses oscillator orthogonality. The Yukawa thresholds therefore act on the lowest block.
* Let $F_r(x)=\sum_i x_iY_{ri}$. For each left-handed pair $(e,\nu)$ and $(u,d)$ include the Frobenius norm squared of $\sum_r F_r F_r^T$, with coefficient $\ell/4$. The charged left rows are reversed to share neutral order. The symmetric part of the tensor for each matrix entry defines $D_a$. These are independent quartic Wilson coefficients using the **shape tensors** before the overall $g_r$ factors. Their mixed terms couple quark and neutral modes to their respective partners.
* Include $\ell\int(\sum_r|\sum_i\psi_{ri}x_i|^2)^2/4$ in the dimensionless potential on the unit torus. Use $\mathrm{Re}(\psi_i^*\psi_j)$ for its gauge-invariant bilinear completion. This local portal connects every sector and excited level. The verifier evaluates the density and derivatives on a $36^2$ mesh with independent refinement to $48^2$. It uses parity $\eta(-1)^n$ and the normalized factor $H_n(t)/\sqrt{2^n n!}$ for $t=\sqrt{2\pi MT}(l+(j+\alpha)/M+y)$. Levels $0,1,2$ contain $21,20,21$ doublets. Repeating through $n=4$ changes the largest lowest-level component by less than $2\times10^{-14}v$ at fixed coefficients. This compares two truncations without assuming a bound on every omitted operator.

### Stability and the two clock phases

Write $q_a=x^TD_a x$. Stationarity and the CP-even Hessian are
$$
Gx=0,\quad G=A+(\mu_0+\lambda x^Tx)I+\sum_a\kappa_a q_aD_a,\qquad
H=G+2\lambda xx^T+2\sum_a\kappa_a(D_a x)(D_a x)^T .
$$
The odd and two charged real components each have Hessian $G$ in this completion. We solve for $x^Tx=1$ and the common shift, then use the rank-one secular equation for $H$ to match $125.25$ GeV. The matched values are $\mu_0=0.63690148$ and $\lambda=0.11451047$. Positive definiteness after lifting the common gauge null vector is checked by Cholesky. For any competing doublet configuration with four real component vectors $y_j$, its energy difference equals
$$
\tfrac12\sum_j y_j^T G y_j+
\tfrac{\lambda}{4}(\sum_j y_j^Ty_j-1)^2+
\tfrac14\sum_a\kappa_a(\sum_j y_j^TD_a y_j-q_a)^2.
$$
Thus positive semidefiniteness and the stationary solution suffice for the global comparison in this finite model. Holding all coefficients fixed, the reversed clock has positive quadratic form at the origin. Its minimum energy is zero against $-0.03262357v^4$ on the selected branch. The light CP-even masses are $(125.25,200.804,216.997,219.333)$ GeV. The three low physical odd and charged masses are $(198.296,215.652,218.460)$ GeV. The next CP-even mass is $561.56$ TeV.

The hop gaps give a conditional lepton distortion estimate $v^2/(0.008759814 B-v^2)=1.90894\times10^{-7}$ if source and perturbation norms are each bounded by $v^2$ in axis-normalized coordinates. We separately solve the full shape response $-H_\perp^{-1}s$ and compare with the nonlinear vacuum. Project out the three charged-sector axes and the equal neutral direction, retaining all other modes. The measured norms relative to each sector's projection are $(1.44281\times10^{-7},8.2131\times10^{-9},1.44614\times10^{-7},2.2461\times10^{-11})$. The individual lepton $\epsilon_5=2.0947\times10^{-10}$ misses the dominant rotation. Raising the lepton matching cutoff alone to $\sqrt B$ in the seven-mode threshold test gives $9.24\times10^{-4}$ leakage. This is a naturalness problem even with exact background commutation.


## 4. Matching the matter and weak branches

The common normalization of each Yukawa sector is solved with the vacuum. We match $m_e=0.51099895$ MeV as in P299, use illustrative $(t,b)$ reference scales $(173,4.18)$ GeV, and match the mean neutral Dirac singular value to P297/0002's $0.7118036195$ MeV. This last value is the Dirac normalization paired with the archived seesaw fit. The P290 exact charged-mode control $0.7118044047$ MeV is a separate calculation. All doublets, including the nonleading modes, enter the weak norm. The dominant charged-sector VEVs are $(94.01610,120.50673,97.21393)$ GeV, and all three neutral VEVs are near $95.54681$ GeV. Quadrature gives $245.3548973$ GeV. The singlet link does not contribute.

**The unmodified quark textures fail.** With only overall scales the light $(u,d)$ masses are $(82.165,1.297)$ MeV. Their difference has the wrong sign for the P289 and P304 source. Interchanging right bundles would change the P283 convention. Instead we also test a matched variant. Use P289's electromagnetic-subtracted $r=m_u/m_d$ and $m_s/\hat m$ and P299's $\overline{\rm MS}$ difference at 2 GeV. In that common light-quark scheme,
$$
m_d=\Delta m/(1-r),\quad m_u=r m_d,\quad m_s=(m_s/\hat m)(m_u+m_d)/2 .
$$
For every mode $k$ replace $Y_k\mapsto Y_k[I+\sum_i(z_i-1)w_iw_i^T]$, with $w_i$ right singular vectors of the corresponding pure $k=4$ texture. Solve jointly for $z_u,z_d,z_s$, the four overall scales, and the scalar minimum, rebuilding all affected thresholds and Hessians. This introduces **three extra calibrated overlaps** $(0.0259131,3.6245755,0.3992874)$. The resulting $(u,d,s)$ values are $(2.12915,4.70115,91.49185)$ MeV. This effective matching absorbs scale conversions into independent coefficients and does not implement RG evolution from a common UV scale. The residual charm value $10.94$ GeV, $|V_{us}|=0.0563$, $|V_{cb}|=0.1548$ and zero quark CP invariant preclude a successful full quark fit.

The charged ratios are $(206.480525,3480.642060)$ and $Q=0.66688641$. With the inherited atmospheric calibration the neutrino masses in meV are $(2.41803,8.94689,50.20804)$. Conjugating the fitted $R$ leaves the three mixing angles invariant and exchanges $J=\mp0.03307211$. Neither this sign nor sterile multiplicity follows from the charged clock.

The matched branch supplies P306 with both complex parts of the PMNS matrix, the charged ratios, neutrino masses, all VEVs and the real orthogonal CP-even matrix (rows in level, sector, orbifold order and columns in increasing mass order). The light radial overlap is $0.999543446$. The receipt also includes the physical odd and charged spectrum. The verifier recomputes both quark branches on CPU. The Lean module proves the midpoint criterion, diagonal intertwiner restriction, orthogonal-link determinant, seesaw product and sufficient leakage inequality. The finite spectrum is numerical.
