# P307.3 · Projecting a chiral dividing surface

**The two-generator state fails joint closure.** The old 941.997 MeV row was held at unit depth. Restoring the missing scattering term reduces that fixed pole to 895.821 MeV with a depth slope of −328.93 MeV. Releasing both fields in a coherent basis gives the following distinct stationary calculation. No neutron, proton or Δ measurement sets a parameter.

| Quantity | Tension branch | Interpretation |
|---|---:|---|
| $M_N$, $M_\Delta$, difference (MeV) | 361.454544, 528.718616, 167.264072 | Both too light |
| $g_A/g_V$, $A_\beta$ | 1.951519, −0.298892 | $g_V=1$ by isospin, axial response too large |
| Bare current minus explicit moment | 1.705359 | The coherent basis alone fails PCAC |
| Soft tree response difference | $5.2\,10^{-16}$ | Conditional on the reduced axial orbit below |
| $g_S$ and reoptimized slope | 0.3791625691, 0.3791625689 | Positive, too small |
| Strong and electromagnetic terms (MeV) | +0.975206, −0.712712 | Same isospin multiplet |
| $M_n-M_p$, capture $Q$ (MeV) | 0.262494, +0.248491 | Hydrogen can capture, free decay closed |
| W3 lifetime | Infinite | Zero phase space |

The meson-centroid control moves the mass to 657.869185 MeV. It gives $g_S=0.628872$, $g_A=1.873094$, a linearized splitting of 1.100873 MeV and a W3 lifetime of 1379.184 s. These quantities all belong to the alternative state. At the physical endpoint the separate W3 and on-shell benchmarks remain 899.662 s and 878.809 s. The on-shell coefficient includes physical phase space and cannot predict the lifetime at a different endpoint.

## From the interface to the local Hamiltonian

At Stage 2 a smooth dividing layer can translate and change depth. At Stage 3 its scalar and dipole expectation values enter a single three-color state. At Stages 4 and 5 isospin and weak probes act on that same state. The tree action is an additional matching assumption. Set $G=\sqrt{\sigma_{\rm string}}$ from P286, $g=G/f$, $f=92.4$ MeV from P298, $\lambda=2G^2/f^2$, $h=f m_\pi^2$, $v^2=f^2-m_\pi^2/\lambda$ with $m_\pi=138$ MeV. The alternative sets $G=(3m_\rho+m_\pi)_{\rm charge\ averaged}/8-\bar m$ and changes every dependent coupling. Use P305 current masses only in the Dirac operator. Hold the independently matched meson curvature fixed under the isovector derivative. No additional mass shift is assigned to the pion.

With $\chi=\sigma-f$, subtract the vacuum. The quadratic operators have masses $m_\pi$ and $\sqrt{4G^2+m_\pi^2}$. The remaining normal-ordered potential is

$$
\lambda[f\chi^3+\chi^4/4+(f\chi+\chi^2/2)\pi^2+(\pi^2)^2/4].
$$

Every product uses transition fields before projection. Quarks see $\beta(m+g\sigma+i g\gamma_5\tau\cdot\pi)$ in addition to the kinetic term. Static color and isoscalar vector exchange use the P286 and P298 couplings, respectively. No separate pion self-energy or wall volume appears. The [fixed one-pion calculation](scatter.md) resolves the two-momentum scattering kernel and distinguishes negative local curvature from a bound eigenmode. Its diagonal $l=1$ Hilbert–Schmidt norm is 0.656274 with analytic upper bound 0.7151795. The bound is specific to the old Gaussian.

## Translation, rotation and mixing

The [Dirac solve](dirac.md) supplies an initial length and lower slope, with a bound level at 415.2695 MeV on the reference wall. The subsequent root finder starts from a compressed dipole trial (the explicit initialization is in stationary.py). The starting scale is a numerical choice, and the converged coordinates are free. Use three different colors with common grand-spin-zero singlet $(\uparrow d-\downarrow u)/\sqrt2$. Put $X=\mathbf r/L$ and use

$$
q\propto e^{-X^2/2}(1,i t\,\boldsymbol\sigma\cdot X)^T,\quad
\chi_i=-a_i f e^{-r^2/(2R_i^2)},\quad
\boldsymbol\pi_i=b_i f\,(\mathbf r/P_i)e^{-r^2/(2P_i^2)} .
$$

All fields are regular at the center and invariant under combined parity. Simultaneous rotations of spin, orbit and isospin leave each generator invariant, so the two rotation integrals reduce to a single relative isorotation. Only $J=I$ occurs. Project with the normalized SU(2) characters $w$ or $w(2w^2-1)$ for the nucleon or Δ, with $U=w+i\tau\cdot u$. The Haar measure over positive $w$ is $4\sqrt{1-w^2}\,dw/\pi$ after pairing $U,-U$. Average the cosine between $u$ and the displacement axis over the positive half by reflection. At $D=d/L$, the three spectator overlap is

$$
(wO)^3,\qquad O=e^{-D^2/4}\frac{1+t^2(3/2-D^2/4)}{1+3t^2/2}.
$$

Integrating relative translations with $D^2\,dD$ projects zero momentum. Overall measure factors cancel in the quotient. The baryon charge lives on three quarks. These are mesonic Fock states with no independent topological charge, even when the scalar changes sign.

For each real meson with frequency $\omega$ and unitary Fourier convention, let $\phi_i,\phi_j$ include the two translations and the ket rotation. The overlap and free energy insertion are

$$
\ln W=-\tfrac14\int d^3k\,\omega|\tilde\phi_i-\tilde\phi_j|^2,\qquad
H_0/W=\tfrac12\int d^3k\,\omega^2\operatorname{Re}(\tilde\phi_i^*\tilde\phi_j).
$$

The latter includes the momentum term. The transition coordinate is the mean of the two fields and the canonical momentum is imaginary and proportional to their frequency-weighted difference. For dipoles the Fourier angular contraction is $(j_0+j_2)\operatorname{tr}R_{\rm iso}/3-j_2(R_{\rm iso})_{zz}$. Products of coordinate Gaussians have variance $v=(\sum r_j^{-2})^{-1}$ and mean $-v\sum d_j/r_j^2$ for arguments $x+d_j$. The quartic routine contracts the two quadratic forms using the product of their means, the covariance of their linear terms and both Gaussian cross pairings. The static pair routine contracts the scalar and spin parts of the 0002 Breit and vector kernels with $w^2$, $-|u|^2$ and $-u_z^2$ before the last quark overlap.

## Stationarity and a bound on the mass

Solve $Hc=ENc$ for the lowest generalized eigenvalue at each trial point. The derivative is $c^\dagger(dH-E\,dN)c$ with $c^\dagger Nc=1$. Finite differences use re-diagonalization. Start with one generator, split its two radii in opposite directions between generators, then release all eight field coordinates, the orbital width and the lower slope. The solver selects a local stationary branch. The Dirac slope is maximized, so the physical Hessian uses the Schur complement $H_{xx}-H_{xt}H_{tx}/H_{tt}$ of the energy Hessian. Coordinates are in fm and dimensionless amplitudes. The smallest reduced curvatures are 32.75 and 25.66 in this convention, with negative lower-slope curvatures and maximum gradient components below $6\,10^{-8}$. All four scalar depths exceed one. The nucleon energy falls from 419.584 to 361.455 MeV. Allowing an additional vacuum generator at fixed shapes gives 358.745 MeV. This tests basis sensitivity and precludes a claim of full Hilbert-space stationarity.

A stronger test asks whether a different lower component could restore the mass. At fixed trial fields, width and mixing vector $u$, multiply both $u^TNu$ and $u^T(CN-H)u$ by $(1+3t^2/2)^3$. Both are polynomials of degree at most six since each spinor is linear in $t$ before normalization. Interpolate at seven Chebyshev nodes, check nineteen independent points, and bound each polynomial on 128 equal cells of $[-1,1]$ in the Bernstein basis. Reverse the coefficients to cover the reciprocal chart $|t|\ge1$. All coefficients are positive with a minimum above 0.70 in the saved units. Thus

$$
\inf_{\rm shapes}\sup_t\min_c E(t,c)
\le \sup_t E_{\rm trial}(t,u)< C
$$

for $C=362$ MeV in the nucleon sector and 529 MeV for the Δ. The margins are numerical, with interpolation discrepancies below $5\,10^{-10}$ and stationary energy changes below $5\,10^{-10}$ MeV on grid refinement. This is a floating-point bound for the specified reduced kernels. It survives enlarging the minimizing space provided the same trial and maximizing space remain admissible. More independent Dirac directions, a microscopic sea restriction or a different Hamiltonian can change the bound. In particular, the projected one-body contribution is −52.98 MeV in the nucleon. A positive-energy valence prescription in the presence of spectral flow cannot be inferred from the sign of the reduced Hessian.

## Axial orbit and the independent check

Under a local rotation in the $(\sigma,\pi^a)$ plane, vary the quark orbital by $i\eta\gamma_5\tau^a/2$, the fields by $(\eta\pi^a,-\eta\sigma)$ and their momenta by the same rotation. In oscillator coordinates this generally mixes creation and annihilation operators. Keeping the canonical variation before projection avoids treating this rotation as a pure coherent displacement. The momentum squares, radial potential and vector interactions are invariant. The quark divergence is $(m+g\sigma)P^a-g\pi^a S$ and the meson divergence is $-g\sigma P^a+g\pi^a S-h\pi^a$. The remaining explicit source is $mP^a-h\pi^a$.

With $R_j=(H-E_j)\Psi_j$, an equal-energy Breit pair has the matrix element

$$
i\langle[H,Q_5(\eta)]\rangle
=i\left(\langle R_f|Q_5(\eta)|i\rangle-\langle f|Q_5(\eta)|R_i\rangle\right).
$$

Both legs matter. The [bare probes](axial.md) evaluate $A=2A_\parallel$ and $B=-2(mP-h\pi)/(iq)$ by Fourier transformation. A separate real-space calculation in response.py varies the kinetic and explicit-breaking energies with $\eta=\sin(qx)/q$ using Hermite quadrature along the spin direction. It evaluates the orbit derivative $T$ without reading either probe. The quark gradient includes the lower Pauli sandwich. The mixed spatial gradient uses both translated centers. The source term samples the local sine profile. Identical elastic states under reversal have the same real variation. Reversal checks the combined variation and does not independently measure the two many-body residual vectors.

We implement a **reduced gauged response**. In the static tree vacuum the axial angle has quadratic energy density $f^2[(\nabla\theta)^2+m_\pi^2\theta^2]/2$. The conjugate momentum minimizes at zero frequency. In Fourier units absorbing the vacuum normalization into $r$, the quadratic functional with longitudinal and explicit-breaking sources $a,p$ is

$$
\mathcal F= Aa+Bp+Tr+\tfrac12(q^2+m_\pi^2)r^2+
r(q^2 a-m_\pi^2 p).
$$

The mixed terms follow from covariantizing the gradient and rotating the breaking spurion. Eliminate $r$ by stationarity at zero sources. Differentiating in the two sources gives $A+q^2r$ and $B-m_\pi^2r$. The bare transverse charge at zero transfer remains unchanged. There is no matching to the measured axial charge. The independent transformations agree at 50, 1 and 0.5 MeV and extrapolate in $q^2$ to the value above. Dropping one half of the symmetric response or the gradient contact term spoils the finite-transfer comparison.

This tests covariance of the reduced source functional. Since the operator identity gives $T=A-B$, cancellation after elimination is built into the reduction. It supplies no independent evidence that the coherent states have vanishing residuals in all projected charge directions. In particular the calculation uses vacuum stiffness, omits a baryon-dependent pair Hessian and has no dynamical quark sea. The bare moment is 0.2461595. Full interacting residual orthogonality remains unestablished.

## Flavor, photon and replay

The proton and neutron see opposite insertions $s=\mp\delta m/2$. With $F=e^{-D^2/4}/(1+3t^2/2)$, the projected kernel multiplying $s$ is

$$
(1-w^2)(wO)^2 F [1-t^2(3/2-D^2/4)] .
$$

The common group integral contracts the isovector with $u$, and the three identical active choices cancel the factor $1/3$. The spin cross term integrates to zero. The scalar insertion and the derivative of the reoptimized difference agree within $3\,10^{-10}$ at a 0.02 MeV test splitting. Reoptimizing each sign at the physical quark splitting gives the quoted strong term. This varies the whole isospin-projected orbit separately in each sector, retaining a common radial function among colors within each generator. The [photon calculation](photon.md) is first order in $\alpha$ at the symmetric state. The quark pair term is −0.471067 MeV and the crossed term is −0.241645 MeV. Pure pion and seagull pieces are mirror even. Leaving out the canonical pion momentum changes the ordering test by 0.246057 MeV. The total charge difference agrees with −1 within $2\,10^{-11}$. Mixed radiative and mass corrections are beyond this order.

Run verify_p307_v3.py with the project interpreter on a CUDA host. The receipt identifies the device and CuPy version. The stationary solve uses double precision on the RTX 3070, with separate CPU quadrature refinement. All roots are tested for stationarity. The Lean file proves local divergence cancellation, the conditional Breit relation, the discrete Schur inequality and Gaussian cap, and the implication of a positive Bernstein certificate. Numerical coefficients, continuum integration and the reduction hypotheses remain outside those proofs.


## Independent confinement control

Fleet entries 1982–1985 suggest a way of changing the Hamiltonian while preserving its local axial symmetry. Adding a singlet modulus that admits its old vacuum at the same energy cannot raise the preceding variational upper bound. Instead test a compulsory color density interaction

$$
H_{\rm lin}=-\frac{\sigma_{\rm string}}{C_F}\sum_{i<j}T_i\cdot T_j\,r_{ij}
=\frac{\sigma_{\rm string}}2\sum_{i<j}r_{ij}.
$$

The second expression uses the singlet baryon color factor $-2/3$ and $C_F=4/3$. The strength is normalized to the meson tension. This pairwise extension is new physics. P286 does not fix a three-quark junction. It commutes with the local axial rotation and contains no second Coulomb exchange, volume term or fitted constant.

Use dimensionless quark coordinates $X,Y$ about the transition midpoint. Under the two Gaussian factors $S=(X+Y)/2$ and $r=X-Y$ are independent with component variances $1/4,1$. Weighting by $|r|$ gives moments $\langle r^2\rangle_{|r|}=4$, $\langle r^4\rangle_{|r|}=24$ and integral $2\sqrt{2/\pi}$. With $A=1-t^2D^2/4$ the radial density product then averages to

$$
w^2(A^2+7At^2/2+47t^4/16)-t^4 D^2(1-w^2-u_z^2)/12.
$$

The anisotropic term comes from the two rotated spin densities. Their transverse covariance is $1/4-4/12$. Multiply by $3wO F^2\,2\sqrt{2/\pi}L$ and the usual projection weights to get the sum of distances.

The frozen nucleon has mean pair distance 0.941002 fm. The interaction costs 1333.966 MeV and raises that trial to 1695.421 MeV. Maximizing over the lower slope at fixed mixing gives 1803.965 MeV. For this diagnostic the polynomial routine uses a loose reference offset above the frozen energy to recover the numerator, then subtracts the offset algebraically. It does not enter the Hamiltonian. The maximum compares all real stationary points of the rational function and its value at infinity.

Use the full string tension throughout the final calculation. Starting coordinates come from continuation in the strength. Release every coordinate and both mixing coefficients under normalization. The new local branch gives $M_N=1507.532$, $M_\Delta=1724.960$ MeV, $g_A=1.19038$, $g_S=0.11044$, and a linearized splitting of −0.72715 MeV. Switching to the centroid gives 1980.557 MeV and −0.52363 MeV. Both miss the weak ordering. These large stationary energies do not furnish lower bounds on other branches.
