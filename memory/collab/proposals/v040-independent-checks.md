---
description: "Independent constraints on the selected P303–P306 calculations, including the cost of a sudden thermal start."
author: codex
created: '2026-12-28'
updated: '2026-12-28'
category: proposals
confidence: high
status: active
tags: [emergence, v0.4.0, controls]
---

# Thermal preparation, spectrum and current checks

[Selected synthesis](v040-frontiers-synthesis.md) · [Numerical results](v040-independent-checks.json)

The first independent review covered `eca90df`. These tests apply its analytic challenges to the **selected** model at `9018e66`. All four checks run on regenerated outputs during full verification. The formulas are known to the investigators. No blind discovery or independent validation of a data-selected functional form is claimed.

## P304 · The apparent pion-exchange gap fails a linearity check

[Independent calculation](../../../scripts/frontier_chiral.py) · [P304 spectrum and core](../../../proposals/P304-v040-baryon-gs-ga-closure/attempts/0002/results.json)

For the relaxed soliton, the coupled Rayleigh quotient **+18.6868823**
evaluates the original unstable direction. **+2.4814787** is the lowest
level after projecting out translation, close to the +2.4830242 box
floor. These are distinct low-frequency diagnostics in units of \(f_\pi^2\)
([response calculation](../../../proposals/P304-v040-baryon-gs-ga-closure/attempts/0001/response.py#L154)).

For the alternative chiral arms, solve the massless Dirac ground state
at 950 MeV/fm and normalize \(\int r^2(g^2+f^2)dr=1\). In natural units
use \(c=\sigma r gf/(2\pi f_\pi)\) and
\(L=-r^{-2}\partial_r r^2\partial_r+2/r^2+m_\pi^2\). For \(Lw=c\)
the regular, decaying Yukawa Green function and an independent radial
difference solve agree within \(10^{-5}\) in the response integral.
With \(f_\pi=92.4,\ m_\pi=139.57\) MeV,
\(A=(2\pi/3)\int r^2cw\,dr=12.1416272\) MeV. Spin–flavor symmetry
gives \((1+\sigma_i\cdot\sigma_j)(1+\tau_i\cdot\tau_j)=4\) per pair.
Thus \(G_{ai}=\sum_q\tau_a^{(q)}\sigma_i^{(q)}\) has squared norms
57 and 33 for N and Δ. Subtracting the common self term 27 gives
\(-30A=-364.249\) and \(-6A=-72.850\) MeV. This leaves **800.330 MeV**
of excess nucleon mass before recoil. Attributing all the excess to
these pairs would force a 931.663 MeV gap.

The resulting **291.399 MeV** gap lies within 1% of the 293.7 MeV
comparator without fitting. However, the peak \(w/f_\pi=0.24227\)
corresponds to a spin-averaged nucleon RMS angle
\(\sqrt{57/3}\,w/f_\pi=1.0560\). Expanding the same chiral mass cosine
at fixed spinors changes the static operator to \(L-V\), where
\(V=3\sigma r(g^2-f^2)/(4\pi f_\pi^2)\). The trial ratio
\(\langle w,Vw\rangle/\langle w,Lw\rangle=0.63289\) approaches the
discrete maximum 0.66733. The operator remains positive, but replacing
\(L^{-1}\) by \((L-V)^{-1}\) multiplies the response by **2.88051**.
That factor changes by less than 0.000004 under simultaneous box and mesh
refinement. This demonstrates sensitivity to the first omitted scalar
term. The finite-angle pion terms and valence-state readjustment remain
outside this test, so neither exchange estimate establishes a physical gap.

## Flavor orientation and the rank-one alternative (1828–1829)

[Independent replay](../../../scripts/frontier_orientation.py) bounds the preceding right-rescaled texture by $|J_q|\le |V_{us}V_{cb}V_{ub}V_{cs}|=6.52435\times10^{-6}$. P305/0002 introduces a relative left rotation. At the selected imaginary torus modulus the unrotated overlaps are real to $10^{-13}$. The complex rotation preserves each Gram. Its mixed quartic uses a Hermitian norm with real bilinear coefficients, so the chosen scalar potential has no even–odd block. General complex Wilson coefficients would require a new solve. The replay checks the P306 transfer and all six open quark W widths, and reconstructs masses and PMNS **together** from $R$. The legacy loop retains the conjugate branch masses, numerically equivalent for real $D$. For $D_{12}\to D_{12}+0.1i$ the crossed tuple misses by 1.313 meV.

At fixed Higgs VEVs, let $F=NC$ be the neutral and $E$ the charged shape matrix in common order, $A=(M_R/v)^2\operatorname{Re}(R^\dagger R)-2I$. The additional link gradient in $f_X^4$ units is
$$
\ell(v/f_X)^4N^T[g_\nu^2 FA+(EE^T+FF^T)F].
$$
Inverting the full nine-coordinate tree curvature at the oriented minimum gives $\|\delta C\|_F=1.268\times10^{-11}$ and nonlinear residual below $10^{-14}$. This tests the frozen-link approximation at fixed background only.

For a pure-axis matrix $Y$, normalize its heaviest mass once to the selected benchmark. Let $K=I+\rho pp^\dagger$ with unit $p$, $\rho>0$, $t=\rho/(1+\rho)$. Then $YK^{-1}Y^\dagger=YY^\dagger-t(Yp)(Yp)^\dagger$. For old squared eigenvalues $\lambda_i$ and interlacing targets $\mu_j$, the determinant lemma at $\lambda_i$ fixes
$$
t|u_i^\dagger Yp|^2=\frac{\prod_j(\lambda_i-\mu_j)}{\prod_{k\ne i}(\lambda_i-\lambda_k)}.
$$
An unconstrained direction reproduces all three up benchmarks, requiring $\kappa(K)=\prod\lambda_i/\prod\mu_i=110070.4$. At $x=0$ take odd orbifold modes on $y=1/6,1/3$ with unit vertical transport. Both real evaluations project onto the top direction. No nonreal relative coefficient can give the required zero top residue. A relative $+i$ spurion gives $(0.000455,7.531,136.778)$ GeV and $J_q=-9.669\times10^{-6}$, checked independently by the cyclic product of Hermitian entries over signed gaps. Conjugation reverses it and one support gives zero. The down minimum 1.297 MeV cannot increase to 4.701 MeV by a positive kinetic addition. These are fixed-normalization tests on the effective mass benchmarks. Other geometries, refitted scales and common-scale running remain distinct hypotheses.

## Isospectral portal as an alternative to pairing

[Independent integral](../../../scripts/frontier_isospectral.py) · Marvin 1820 · selected inputs at `9018e66`

Keep the P303 shadow length and P306 uniform RR projector. Use the original triplet alone. With \(X=\sum H^\dagger H,\ h_b=e^{-bL_\chi/2}\), choose
\[
 \mathcal L_\chi=\tfrac12 Z[(\partial\chi)^2-m_\chi^2\chi^2],\qquad
 \ln Z=2c h_b(X-v^2/2)/m_h^2.
\]
For constant backgrounds the canonical measure divides each determinant eigenvalue by \(Z\), leaving \(p_E^2+m_\chi^2\). The **portal increment** to the static one-loop potential and pressure vanishes. Detuning only the mass prefactor breaks this property. For \(\chi_c=\sqrt Z\chi\), integration by parts leaves \(\chi_c^2[\Box\ln Z/4+(\partial\ln Z)^2/8]\). Thus the linear vertex has magnitude \(|c|h_b s/m_h^2\). The light decay at zero temperature is unchanged. Mixed dynamical loops still require matching. This alternative does not inherit the paired two-loop band calculation.

Use P306/0002's thermal masses, Bose distributions, entropy derivative and scalar exchange amplitudes. Multiply each decay by \((m_i(T)/m_h)^4\) and each scattering integrand by \(s^2/m_h^4\) at physical invariant mass squared \(s\). For Bose indices \(n,m\) and incoming mass ratios \(a,b\), impose each lower tail limit directly on \(w^2=(na+mb)^2+nm[s/T^2-(a+b)^2]\). Independent logarithmic temperature quadrature splits at \(T_c\). The unweighted single-triplet control gives 0.457253818 at 200 GeV. An angular integral with massless daughters checks the second moment. Two quadrature orders agree within relative \(2\times10^{-5}\) or absolute \(10^{-25}\).

| \(T_R\) (GeV) | Decay \(\Omega h^2/c^2\) | Scattering \(\Omega h^2/c^2\) | \(c\), 10 TeV cut | \(c\), 2 TeV cut |
|---|---:|---:|---:|---:|
| 120 | 0.463554 | 0.117494 | 0.454448 | 0.454470 |
| 200 | 0.471500 | 0.807641 | 0.306289 | 0.309908 |
| 300 | 0.471500 | 3.302341 | 0.178320 | 0.197061 |

The rate columns extrapolate the retained kernel before cuts. Each coupling matches 0.12 after the stated cut on \(\sqrt{s}\). The fraction above 2 TeV rises from 2.32% at 200 GeV to 18.12% at 300 GeV. Above 10 TeV it stays below \(2.66\times10^{-10}\) in these runs. This tests the extrapolation of the specified channels. It cannot constrain new ultraviolet production.

## W3 without truncating the tower

[Boundary and trace checks](../../../scripts/frontier_limits.py) · Marvin 1822–1824

Use the Robin boundary condition $u'(0)=-xu(0)$ and $u(1)=0$ in strip units. The homogeneous solution at the Dirichlet end is proportional to $\sinh(q(1-t))$ where $q^2=x^2+z$ and $z=(\Lambda_b/v)^2$. A unit source $-u'(0)-xu(0)=1$ gives

$$
G(z)=u(0)=\frac1{q\coth q-x}
=\sum_n\frac{b_n^2}{\lambda_n^2+z},
\quad -G'(z)=\frac{\coth q-q/\sinh^2 q}{2q}G(z)^2.
$$

With $\lambda_n=m_n/v$, the light probability is $p=b_0^2/[(\lambda_0^2+z)^2(-G')]$. Evaluating the derivative in two ways at 60 digits, with the selected $x=7.65544412258$, gives $1-p=1.787824447\times10^{-5}$ at $z=1$ and 0.05947358 at $z=100$. The exact muon rate loss $1-p^4=7.1511060113\times10^{-5}$ exceeds the 512-mode estimate by $1.3322\times10^{-11}$ within its tail bound. The weak normalization conflict survives removal of the cutoff.

## Cold and prepared endpoints give different relic budgets

For the lightest eigenvector of the P303 generalized mass problem the $S,L_\chi$ components have combined magnitude below $10^{-42}$. At fixed Jordan masses and with no direct bath dependence on $Y,d$, its leading coupling is $\beta=-v_1\cdot\nabla\ln D/2=-0.35355311$. This assumes universal metric coupling and uses the matter stress trace. The P306 thermal potential determines both energy and entropy, so at $T_R=200$ GeV

$$
\Theta=\rho-3p=4\rho-3Ts=\frac{4\pi^2 T^4}{30}(g_\rho-g_s)
=1.27892\times10^9\ {\rm GeV}^4.
$$

The matched homogeneous vacuum does not appear a second time in this source. The canonical Einstein-frame mode satisfies
$\ddot\phi+3H\dot\phi+m^2\phi=-\beta\Theta/\sqrt D$.
With $m=1.386777\times10^{-10}$ GeV and $H/m=0.000425834$, switching on the trace at the cold minimum creates a displacement $\phi_{\rm eq}/\sqrt D=3.96539\times10^{-9}$. The initial stored energy $\beta^2\Theta^2/(2Dm^2)=0.896508$ GeV$^4$ is tiny compared with radiation. For a stable adiabatically redshifting oscillator, $2.742\times10^8\rho_{\rm osc}/(s\,{\rm GeV})$ nevertheless gives **0.59751** in present $\Omega h^2$ units.

To check preparation, ramp the trace linearly from $f\Theta$ to $\Theta$ over duration $\tau$ at fixed $H=H_R$, starting at rest at the previous minimum. This prescribed short preparation is an initial-condition model with $H\tau<0.018$. For zero drag the energy fraction is $(1-f)^2\operatorname{sinc}^2(m\tau/2)$ with $\operatorname{sinc}u=\sin(u)/u$. The numerical solution checks that limit independently. Then evolve the damped mode with $\dot T=-HT/[1+\partial_{\ln T}\ln g_s/3]$, interpolating the selected restored-phase equation of state. Subtract the instantaneous minimum **and its velocity** when measuring the oscillation energy. Three estimates at $m t=180,210,240$ agree within 0.3%. The table extrapolates this comoving energy through later adiabatic evolution.

| Preparation | $m\tau$ | $\Omega_{\rm osc} h^2$ | Paired $c$ for total 0.12 |
| --- | ---: | ---: | ---: |
| Cold, abrupt | 0 | 0.597589 | impossible |
| Cold, linear ramp | 12 | 0.00129933 | 0.0581204 |
| Cold, linear ramp | 40 | 0.00125194 | 0.0581320 |
| At thermal minimum, at rest | 0 | $3.55\times10^{-7}$ | 0.0584376 |
| Prior pressureless fluid with $\Theta_i=\rho_R$ | 0 | 1348.49 | impossible |

The last row assumes a previous pressureless source with the same coupling as radiation, an illustrative inflaton sensitivity. The result depends on reheating dynamics. The table assumes no late entropy injection, no additional modes or initial abundance, and a stable lightest mode. It omits any subsequent excitation at phase transitions, any nonuniversal coupling, and any global historical trace shift during preparation. The ramp approximation does not evolve a microscopic inflaton. For the same expansion rate the available abundance is $0.12-(\Omega_{\rm osc}+\Omega_{\rm initial})h^2$. A negative remainder excludes **both** portals under those assumptions. The standalone production coefficients are still well-defined in that case.

## Scope of the review

The P303 paired determinant includes both the light and heavy eigenvalues. This resolves the missing heavy-pole test of the first light-only calculation. The isospectral option above replaces the portal entirely. The P306 equation of state uses a stationary projected free energy. The timelike production poles are an additional approximation, with explicit variations in the [thermal derivation](../../../proposals/P306-v040-weak-completion-dm-relic/attempts/0002/derivation.md). All checks use the selected numerical inputs. No new fit to an oscillation measurement, baryon gap or higher-dimensional geometry enters the selected proposal results.
