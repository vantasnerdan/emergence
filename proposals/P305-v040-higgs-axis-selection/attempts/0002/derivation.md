# P305 · Coupled flavor matching and its radiative sensitivity

[Executable](verify_p305_v2.py) · [Numerical receipt](results.json) · [Lean](../../../../formal/Emergence/HiggsAxisSelection.lean) · [Preceding model](../0001/derivation.md)

**Result.** The old texture gives a 10.944 GeV charm scale, wrong mixing angles and $J_q=0$. We find a stable finite scalar model with a relative quark rotation and a common quark and lepton phase source. It costs **four additional continuous matches** and a discrete choice made after seeing the data. The mass hierarchy is calibrated. Individual weak determinations remain in tension. A separate one-loop construction cancels a dangerous directional threshold, but a 50 ppm change in one squared mass suffices to spoil the example.

The script replays both old branches and compares their quark masses, CKM moduli and $J_q$ to the archived receipt. The selected calculation imports the original torus quadrature, clock, stationary solver and P297/0002 texture. It uses [the shared anchors](../../../../scripts/frontier_inputs.py) for the P289/P299 mass scheme and W2 scale. No preceding attempt is rewritten.

## Fixing the sterile orientation

Retain the open chain $J$ with nearest-neighbor entries $\sqrt{3/8}$ and $K=\operatorname{diag}(-\sqrt3/2,0,\sqrt3/2)$. Order the real eigenvectors in $U$ by ascending eigenvalue with positive first component. The three residues $|(U^T e_1)_i|^2=(1/4,1/2,1/4)$ follow by normalizing the chain eigenvectors. Add an endpoint coupling to the real link $X$ at $f_X=M_R=14.68983585$ TeV,

$$
V_X/f_X^4=\tfrac14\|X^TX-I\|_F^2+
\tfrac12\|KX-XJ\|_F^2+\tfrac12\|Xe_1-s\|^2,
\qquad s_i=\sqrt{1/2-K_{ii}^2/3}.
$$

The new coupling assumes an oriented source with these residues. The first two terms can vanish together only at orthogonal $C=XU$ commuting with $K$. Nondegeneracy leaves eight diagonal sign choices. The last square imposes $Cs=s$, so only the positive orientation survives. The solver minimizes the first two squares from a nonorthogonal seed, then compares the entire zero set against the last one. The positive solution attains zero, with $\det C=\sigma_{\min}(C)=1$. The next sign assignment costs $0.5 f_X^4$. The added Hessian is positive semidefinite, preserving the original minimum curvature bound $0.75 f_X^2$. Common copies or one active neutral VEV still give rank one for both Dirac and seesaw matrices. Three sterile sites and their matched chain spectrum are assumptions.

Write $E$ for the ordered clock frame oriented by the projections of the common neutral source. In the working coordinates $E=I$. Use the fitted Majorana matrix $R$ from [P297](../../../P297-lepton-neutrino-pmns/attempts/0002/derivation.md). A phase for another sector requires a physical contraction. Take

$$
B_c=E^T C^* R C^\dagger E,\qquad
z=\frac{(B_c)_{12}(B_c)^*_{13}}{|(B_c)_{12}(B_c)^*_{13}|}.
$$

Here $*$ denotes entrywise conjugation. Under unitary basis changes $C\to ACS$, $E\to AE$, $R\to S^T R S$, the inserted factors cancel by unitarity. The verifier rotates both bases using a Fourier matrix and nontrivial phases. The bare entry product of $R$ changes while $z$ stays fixed. At the minimum $R_{12}=b e^{i\phi}$ and $R_{13}=b e^{-i\phi}$, so $z=e^{2i\phi}$ with $\phi=0.5522420776$. The orientation of the two eigenspaces in this product and the use of the product itself are new assumptions. The construction has no microscopic law for $R$.

## Matching in the common doublet basis

Keep the right singular vectors $w_i$ of each pure $k=4$ quark texture. Act on **every** mode with $I+\sum_i(z_i-1)w_iw_i^T$. P289 and P299 still set the three light masses via $\Delta m=m_d-m_u$, $m_u/m_d$ and $m_s/\hat m$. The new $z_c$ fixes $m_c(m_c)=1.2730$ GeV. The four right factors in $u,d,s,c$ order are $(0.0259131,3.6245755,0.3992874,0.1163174)$. The original top and bottom normalizations fix $(173,4.18)$ GeV. This gives six matched quark masses. Low-energy scheme conversions are absorbed in the phenomenological coefficients. There is no common-scale running calculation.

Let $L^0_u,L^0_d$ collect the ascending left singular vectors of the same pure textures, oriented by positive largest component in the original torus basis. Multiply every down tensor on the left by

$$
W=L^0_u R_{23}R_{13}(z)R_{12}L^{0T}_d,\qquad
R_{13}(z)_{13}=s_{13}z^*,\quad R_{13}(z)_{31}=-s_{13}z .
$$

The rotations are in the standard CKM convention. Three new real matches $(s_{12},s_{23},s_{13})=(0.22501,0.04183,0.003732)$ use the [PDG 2025 CKM review, Eq. 12.28](https://pdg.lbl.gov/2025/reviews/rpp2025-rev-ckm-matrix.pdf). This is a relative flavor interaction. A common left rotation of both partners would drop out. The positive right factors preserve the pure left frames and their ordering here. For the actual distorted VEVs the verifier extracts both frames anew by SVD. Removing $W$ yields $\lvert V_{us}\rvert=0.0562855$, $|V_{cb}|=0.154785$ and $|J_q|<10^{-12}$.

The calibrated inputs also include the original charged-ratio selection of the torus and $T=1.292858$, electron normalization, four $R$ shape parameters, atmospheric normalization and inherited neutral Dirac scale. W2 and the 125.25 GeV light scalar fix two potential coefficients. The remaining portal coefficients, clocks, sterile orientation, spectral weights below and discrete flavor operators are model choices. They have no claim to statistical independence.

## Coupled vacuum and transfer

Use the entire real bilinear potential of [0001, section 3](../0001/derivation.md), including the soft inter-bundle source, fixed point, four matched Gram terms, Majorana mass correction and local portal. The new unitary multiplication preserves the down Gram. It changes the mixed quark quartic. For real coordinates $x=\sqrt{2}\operatorname{Re} H^0/v$ and $F_r=\sum x_iY_{ri}$ before $W$, use

$$
\frac{\ell}{4}\|F_uF_u^\dagger+WF_dF_d^\dagger W^\dagger\|_F^2,\qquad
\ell=(16\pi^2)^{-1}.
$$

The verifier builds independent real and imaginary symmetric bilinears for this norm and checks their contraction against the complex matrix directly. Each real bilinear extends as $2\sum D_{ij} H_i^\dagger H_j/v^2$ as before. Other CP-sensitive scalar operators are absent by matching assumption. The solver rebuilds the thresholds, quartics, common shift, radial coupling, four overall Yukawa scales and full Hessians at each mass iteration.

* The local winding test reproduces $2.31804406<\rho<2.75443669$, with sign preference above $2.58568474$. The selected magnetic hop at $r=11/3$, $\sqrt B=6$ PeV passes the explicit covariant shift test to $1.7\times10^{-14}$. The lepton traces are 0.00461401438 and 0.00261479007.
* For $21+20+21$ modes, $\mu_0=0.63678931$, $\lambda=0.11448113$. The charged-sector dominant VEVs are $(94.03522,120.43918,97.22017)$ GeV and the three neutral VEVs are near $95.56681$ GeV. All 62 together give $\sum |v_i|^2=(245.3548973\ {\rm GeV})^2$. The Goldstone residual is $1.75\times10^{-16}$. The lifted odd Hessian is positive definite. With the same nonnegative square decomposition as in 0001 this gives a global minimum within the stated truncation. The reversed clock at fixed coefficients minimizes at the origin, against energy $-0.03262394v^4$ on the selected branch.
* Shape norms in $e,u,d,\nu$ order are $(1.44254\times10^{-7},8.2370\times10^{-9},1.44606\times10^{-7},2.2464\times10^{-11})$. The $1.90894\times10^{-7}$ inverse-gap estimate assumes unit source and perturbation bounds in $v^2$ units. The separate projected Hessian response agrees with the nonlinear transverse vector to $10^{-13}$. Increasing the grid from 36 to 48 or the level cutoff from 2 to 4 changes the largest lowest-level component by less than $2\times10^{-14}v$ at fixed coefficients.
* Light even masses are $(125.25,200.8233,216.9928,219.3160)$ GeV. Odd and charged partners start at $(198.3343,215.6445,218.4414)$ GeV. The light radial projection is 0.99954059. The receipt exports all VEVs, eigenstates, couplings through the flavor data, and both complex mixing matrices to P306 in the original ordering.

## Residuals and selection bias

At the pure axes the CKM quartet has imaginary part $s_{12}c_{12}s_{23}c_{23}s_{13}c_{13}^2\operatorname{Im}z$. Full SVD gives $J_q=3.05440827\times10^{-5}$ and $J_\nu=-0.03307211$. Conjugating the shared phase reverses both signs. Reversing only the relative operator would remove that correlation. The receipt scans $e^{in\phi}$ for $-4\le n\le4$ at fixed input angles. For $n=0,1,2,3,4$ it gives $10^5J_q=0,1.794,3.054,3.407,2.746$. The positive two-phase product was selected with knowledge of the data. The phase and triangle angle below were withheld from continuous optimization but cannot count as blind predictions.

| Quantity | Coupled value | Comparator | Residual in quoted errors |
|---|---:|---:|---:|
| $10^5J_q$ | 3.05441 | $3.12^{+0.13}_{-0.12}$ | −0.55 |
| $\delta_q$ in rad | 1.10449 | $1.147\pm0.026$ | −1.64 |
| $\gamma$ in degrees | 63.2477 | $70.0\pm4.0$ | −1.69 |
| individual $\lvert V_{ud}\rvert$ | 0.974350 | $0.97367\pm0.00032$ | +2.12 |
| $K_{\ell3}$ alone, $\lvert V_{us}\rvert$ | 0.225008 | $0.2233\pm0.0005$ | +3.42 |

The [PDG review](https://pdg.lbl.gov/2025/reviews/rpp2025-rev-ckm-matrix.pdf) gives the global SM fit in Eqs. 12.27–28 and adjacent text, the individual inputs in Eqs. 12.7–15, and the quoted direct $\gamma$ estimate in the BPGGSZ discussion. The combined individual $\lvert V_{us}\rvert$ residual is +0.82. All nine absolute entries differ from the **unitary global fit** by less than 0.90 marginal errors. The receipt gives both complete residual matrices. The inputs are correlated, and these comparisons do not establish a joint goodness of fit.

Using the [PDG quark table](https://pdg.lbl.gov/2025/tables/rpp2025-sum-quarks.pdf), the $u,c,t,d,s,b$ deviations in quoted half-widths are $(-0.44,0,+1.42,+0.02,-2.51,-0.43)$. The running-mass errors are quoted at 90% confidence. Top uses the direct comparator. In particular the inherited strange input 91.49185 MeV is below $93.5\pm0.8$ MeV. For the [lepton poles](https://pdg.lbl.gov/2025/tables/rpp2025-sum-leptons.pdf), reading the tree muon and tau values $(105.51133,1778.60444)$ MeV literally misses by $-63932$ and $+18.6$ experimental errors. No precision pole claim survives. Required pole-to-tree ratios $(1.00139363,0.99905857)$ are reported without applying a new fit. Missing theory and scheme errors prevent treating these numbers as exclusion significances.

[NuFIT 6.0 Table 1](https://arxiv.org/pdf/2410.05380) gives non-Gaussian normal-ordering intervals. The five inherited oscillation targets and $\delta_\nu=263.109^\circ$ are inside both marginal three-sigma sets. The conjugate $96.891^\circ$ falls outside the IC24 plus SK range $124$–$364^\circ$ but inside IC19 without SK. The stored interval flags order the three squared sines as 12, 23, 13, followed by phase and splittings 21, 31.

## A finite test of radiative protection

A single charged massless fermion sector gives the directional Yukawa Gram $G_{ij}=\operatorname{Tr}(Y_i^\dagger Y_j)$ with coefficient $-2N_c g^2\ell\Lambda^2/v^2$. At $\Lambda=\sqrt B$ the bare seven-mode lepton problem rotates by $9.23324\times10^{-4}$. We test an explicit cancellation of this operator only, in the electroweak symmetric phase at zero external momentum.

For each charged sector let $c=\lambda_{\max}(G)$ and $P=cI-G$. Since $P$ is positive semidefinite, its square root supplies a complementary Yukawa tensor after padding each row to nine entries. Take parity-separated vectorlike doublet and singlet partners with equal masses on each side of a chiral Yukawa vertex. Set the opposite-chirality vertex to zero. At squared masses $x/M_R^2=0,1,2,4$ use Grams $G,4P,4G,P$. Multiplicity four can equivalently be implemented by a factor two at the vertex. All Grams are positive. The pieces proportional to identity require independent sector mass subtractions. The remaining weights are $w=(1,-4,4,-1)$.

The chirality trace removes the numerator mass product. With $q=p_E^2$ the common radial integral including the measure is

$$
I(x)=\int_0^{\Lambda^2}\frac{q^2}{(q+x)^2}dq
=\Lambda^2-2x\log(1+\Lambda^2/x)+\frac{x\Lambda^2}{\Lambda^2+x}.
$$

Use $I(0)=\Lambda^2$. The sums of $w$, $wx$ and $wx\log(x/M_R^2)$ vanish. Thus the integrated directional term vanishes at infinite cutoff for fixed couplings. The next moment is $-4M_R^4$, leaving $12M_R^4/\Lambda^2$ at leading order. The verifier checks each matrix sum and independently integrates the negative tail above the cutoff after subtracting $1-2x/q$ and substituting $u=\Lambda^2/q$.

At 6 PeV the remaining $\sum w I/v^2=0.2578347415$. Adding this to the matched low-energy coefficients, holding Yukawas fixed and rematching the common quadratic and radial terms, gives maximum shape $1.46502\times10^{-7}$. Multiplying only the final squared mass by 1.00005 raises the coefficient to 13.36105 and shape to $4.51652\times10^{-7}$, above the $3\times10^{-7}$ target.

This is a diagnostic deformation of the matched low-energy theory. The heavy test blocks are excluded from the nominal P306 thermal spectrum. Their mass ratios and Gram relations are imposed. No protection has been established for their own running, identity subtractions, scalar and gauge thresholds, higher loops or additional CP operators. A perturbative ultraviolet completion with those particles would require fresh spectrum and thermal checks.

The Lean module proves the boundary uniqueness condition, the CKM quartet expansion and the spectral moment identity in addition to the earlier algebra. Numerical minimization, radiative assumptions and empirical comparisons remain outside these proofs.
