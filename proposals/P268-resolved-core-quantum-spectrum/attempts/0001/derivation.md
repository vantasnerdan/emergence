# P268 Attempt 0001: Toroidal Inertia, Static Core Spectrum, and Leading Rotor Radiation

**Conditional advance:** Resolved-core Frontier 3 (`P266`/`P267`) remains open beyond the finite static spectrum and leading collective-coordinate calculation below.
**Verification Oracle:** `proposals/P268-resolved-core-quantum-spectrum/attempts/0001/verify_p268.py` (exact results in `results.json`).

## 1. Exact Spatial Toroidal Vector Inertia and Coupled 6-ODE Clock

In `P266` Attempt `0002`, the isospinning Adkins-Nappi $B=1$ wall soliton ($f_\pi = 1$, $m_\pi = 1$, $m_V = \sqrt{3}$, $g_\omega = 15$) was solved in the spherical-restricted radial Routhian, explicitly omitting the spatial toroidal vector field $\boldsymbol{\omega}(\mathbf{x})$ sourced at $O(\Omega)$ by the rotating topological baryon current.

Under collective isospin rotation $U(\mathbf{x}, t) = A(t) U_0(\mathbf{x}) A^\dagger(t)$ with $A^\dagger \dot{A} = \frac{i}{2}\boldsymbol{\Omega}\cdot\boldsymbol{\tau}$, exact symbolic evaluation of $B^\mu = -\frac{1}{24\pi^2}\epsilon^{\mu\nu\rho\sigma}\operatorname{Tr}(L_\nu L_\rho L_\sigma)$ proves that the spatial baryon current is purely convective:

$$B^0(r) = -\frac{F'(r)\sin^2 F(r)}{2\pi^2 r^2}, \qquad \mathbf{B}(\mathbf{x}) = (\boldsymbol{\Omega} \times \mathbf{x}) B^0(r).$$

Substituting the divergence-free toroidal vector ansatz $\boldsymbol{\omega}(\mathbf{x}) = \frac{\psi(r)}{r}(\boldsymbol{\Omega}\times\hat{\mathbf{r}})$ into $\mathcal{L}_{\mathrm{vec,spatial}} = -\frac{1}{2}|\nabla\times\boldsymbol{\omega}|^2 - \frac{1}{2}m_V^2|\boldsymbol{\omega}|^2 + g_\omega\boldsymbol{\omega}\cdot\mathbf{B}$ yields the exact radial Lagrangian

$$L_{\mathrm{tor}} = \frac{4\pi}{3}\Omega^2 \int_0^\infty dr \left[-\psi'(r)^2 - \left(\frac{2}{r^2} + m_V^2\right)\psi(r)^2 - \frac{g_\omega}{\pi^2}\psi(r) F'(r)\sin^2 F(r)\right].$$

Because the quadratic form for $\boldsymbol{\omega}$ is negative-definite in $\mathcal{L}$ (magnetic attraction between parallel rotating baryon currents), eliminating $\psi(r)$ on-shell adds a strictly positive toroidal moment of inertia:

$$-\psi'' + \left(\frac{2}{r^2} + m_V^2\right)\psi = -\frac{g_\omega}{2\pi^2} F' \sin^2 F, \qquad \Lambda_{\mathrm{toroidal}} = \frac{8\pi}{3}\int_0^\infty dr\left[\psi'^2 + \left(\frac{2}{r^2} + m_V^2\right)\psi^2\right] > 0.$$

The exact Euler-Lagrange backreaction of $L_{\mathrm{tor}}$ on $F(r)$ cancels all $\sin F\cos F F'$ terms identically and adds $-\frac{2}{3}\frac{g_\omega}{2\pi^2}\Omega^2 \psi'(r)\sin^2 F / r^2$ to the $F''$ equation. Solving the full 6-ODE coupled non-rigid BVP across $\Omega \in [0, 0.70]$ yields:

| $\Omega / f_\pi$ | $E_{\mathrm{tot}} / f_\pi$ | $\Lambda_\pi f_\pi$ | $\Lambda_{\mathrm{toroidal}} f_\pi$ | $\Lambda_{\mathrm{full}} f_\pi$ | $J$ | Toroidal Gauss Rel | Virial Rel |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `0.00` | `26.751675` | `0.919195` | `0.701638` | `1.620833` | `0.000000` | `3.09e-8` | `1.17e-9` |
| `0.20` | `26.784328` | `0.926653` | `0.702052` | `1.628704` | `0.325741` | `3.08e-8` | `1.15e-9` |
| `0.40` | `26.885287` | `0.950225` | `0.703300` | `1.653525` | `0.661410` | `3.05e-8` | `1.08e-9` |
| `0.55` | `27.011698` | `0.980875` | `0.704796` | `1.685671` | `0.927119` | `3.01e-8` | `1.01e-9` |
| `0.70` | `27.190937` | `1.026620` | `0.706789` | `1.733408` | `1.213386` | `2.96e-8` | `9.17e-10` |

* **Legendre check at $\Omega = 0.40$:** $dE/dJ = 0.40001068$ (`rel err = 2.67e-5`).
* **Exposing Mutation M1 (`tor_flag = 0`):** Recovers `P266` Attempt `0002`'s exact $\Lambda(0.40) = 0.94974778$.
* **Toroidal Inertia Boost:** $\Lambda_{\mathrm{toroidal}} / \Lambda_\pi = +76.33\%$ (`0.9192 -> 1.6208`).

## 2. Static Grand-Spin Hessian: Mesh, Symmetry, and Box Resolution

This is the **$\Omega=0$ constrained static Hessian**, with the temporal-vector Gauss field eliminated by its positive Schur complement. It is not the finite-$\Omega$ dynamical normal-mode problem, where $\delta\boldsymbol{\omega}$ and gyroscopic terms mix. Part 1's non-rigid spinning BVP remains restricted to its spherical pion/toroidal-vector ansatz; it does not resolve general centrifugal deformations.

All pion tangent channels in $K=0,1,2,3$ are retained: natural parity has two coupled radial channels for $K\ge1$ and one for $K=0$, while magnetic parity has one channel for $K\ge1$. A static background is solved to $R_{\max}=24/f_\pi$ so neither Hessian box extrapolates its BVP data. The symmetric stretched finite-volume grid $r=0.4\sinh\xi$ is replayed at $N=150,300,600$, $R_{\rm box}=14/f_\pi$, and at $N=600$, $R_{\rm box}=20/f_\pi$. Outer radial pion fluctuations obey Dirichlet conditions.

The two independent $K=1$ radial symmetry profiles are
$$z_{\rm rot}=r\sin F,\qquad (u_{\rm tr},w_{\rm tr})=(rF',\sqrt2\sin F).$$
Each has $2K+1=3$ angular partners, hence **three rotations plus three translations**, not six independent radial eigenvalues. For each profile the producer records the Rayleigh quotient $q^THq/(q^TMq)$, overlap with the lowest eigenvector in the physical mass metric, and analytic-profile residual. Every computed eigenpair also has its mass-whitened residual $\|M^{-1/2}(Hv-\lambda Mv)\|_2$ recorded with $v^TMv=1$. The two symmetry eigenvalues and Rayleigh quotients converge as $O(\Delta\xi^2)$; their finite-grid negative values are not silently deleted.

All resolved nonsymmetry eigenvalues are above $m_\pi^2=1$. At large $r$ the magnetic channel has orbital $l=K$ and the natural channels have $l=K\pm1$ (only $l=1$ for $K=0$). Thus free Dirichlet reference floors are $1+z_{l,1}^2/R_{\rm box}^2$, where $z_{0,1}=\pi$, $z_{1,1}=4.493409\ldots$, $z_{2,1}=5.763459\ldots$, $z_{3,1}=6.987932\ldots$. In particular **natural $K=0$ is $l=1$, not an $l=0$ universal $\pi/R$ floor**. Natural $K=1$'s first nonsymmetry mode is $l=0$. Each channel is checked for decreasing continuum floor and approximately fixed $R_{\rm box}^2(\lambda-m_\pi^2)$ on enlarging the box, with interactions allowed to shift the free comparison through scattering phase shifts.

Actual replay ($R=14/f_\pi$, eigenvalues in $f_\pi^2$):

| $N$ | Rotation eigenvalue | Rotation Rayleigh | Translation eigenvalue | Translation Rayleigh |
| --- | --- | --- | --- | --- |
| 150 | `-3.489223e-3` | `-3.483829e-3` | `-3.566493e-3` | `-3.546770e-3` |
| 300 | `-8.773929e-4` | `-8.770515e-4` | `-8.992250e-4` | `-8.979744e-4` |
| 600 | `-2.200334e-4` | `-2.200119e-4` | `-2.256604e-4` | `-2.255817e-4` |

The two eigenvalue convergence orders are `(2.00119, 2.00030)` for rotations and `(1.99731, 1.99932)` for translations. Two-finest-mesh $h^2$ extrapolations are `+6.06e-8` and `-1.41e-7 f_pi^2`, respectively (empirical extrapolations, not enclosures). At $N=600$, analytic-profile mass-whitened residuals are `1.37285e-3` and `3.63941e-3 f_pi^2`, versus `2.17077e-2` and `5.75098e-2` at $N=150$. Fine-mesh overlaps exceed `0.999999999`; the largest eigenpair residual over all meshes, boxes and retained channels is `2.75e-10 f_pi^2`. Thus the linear-algebra error is far below the measured discretization defect.

Lowest nonsymmetry eigenvalues at $N=600$:

| Channel | $l$ | $R=14/f_\pi$ | $R=20/f_\pi$ |
| --- | --- | --- | --- |
| magnetic $K=1$ | 1 | `1.1039014` | `1.0506354` |
| magnetic $K=2$ | 2 | `1.1694694` | `1.0830411` |
| magnetic $K=3$ | 3 | `1.2491317` | `1.1220740` |
| natural $K=0$ | 1 | `1.1028121` | `1.0504422` |
| natural $K=1$ | 0 | `1.0505922` | `1.0247514` |
| natural $K=2$ | 1 | `1.1030206` | `1.0504772` |
| natural $K=3$ | 2 | `1.1694729` | `1.0830414` |

Across these channels the largest relative change in $R^2(\lambda-1)$ is `0.543%`. The $K=0$ values closely track the $l=1$ free floors `1.1030139` and `1.0504768`, rather than a fixed positive bound-state gap.

This is resolved finite-box evidence for the sampled static sectors, **not a continuum proof**, an all-$K$ theorem, or an exclusion of arbitrarily shallow bound states. Exposing controls are preserved: removing $g_\omega$ on the same profile yields the unbalanced Derrick force $-(E_2+3E_{m_\pi})/E_2\simeq-1.2059$; reversing only the Gauss Schur sign yields the negative $K=0$ eigenvalue near $-18.8016$.

## 3. Leading Rigid-Rotor Quantum Spectrum and Resolution-Cut Radiation

For a $B=1$ hedgehog, Finkelstein-Rubinstein quantization locks spin and isospin to half-integer values $J=I=1/2,3/2,5/2,\dots$. The levels here use the **leading rigid rotor**
$$E_J=M_0+\frac{J(J+1)}{2\Lambda_{\rm full}(0)}.$$
Non-rigid centrifugal $O([J(J+1)]^2)$ shifts, general shape deformations, and quantum-loop corrections are not computed. The finite-$\Omega$ family verifies classical Legendre consistency within its ansatz, not these quantum corrections. The nominal rigid spin norm $\sqrt{J(J+1)}/\Lambda_{\rm full}$ for $J=3/2$ also exceeds $m_\pi$, so that level is not independently realized by the computed localized classical family with $\Omega\le0.70f_\pi$.

* **Leading-order sub-pion-threshold crossing:** Restoring the toroidal inertia changes $\Delta E(3/2\to1/2)$ from `1.631863` to **`0.925450 f_pi < m_pi`**, kinematically closing single-pion emission at this rigid-rotor order. The next gap is `1.542417 f_pi > m_pi`. The lower gap is only about 7.45% below threshold; omitted non-rigid and quantum shifts have not been bounded against that margin. This is not an established bound quantum clock or a lifetime calculation.
* **Leading $O(\alpha)$ M1 Photon Decay ($e = 0.1$, $\alpha = 7.958 \times 10^{-4}$):** Only the isovector ($I=1$) pion current mediates $I=3/2 \to 1/2$ (isoscalar $\omega_\mu$ has $I=0$). Exact $SU(2)$ Haar integration certifies $\langle 1/2 | D^{(1)}_{00} | 3/2 \rangle = \sqrt{2}/3$, giving $\Gamma_{\mathrm{M1}} = \frac{\alpha}{9}\Lambda_\pi^2 \omega^3 = 5.921 \times 10^{-5} f_\pi$ ($Q_{\mathrm{M1}} = 1.563 \times 10^4$).
* **Virtual-Photon Dalitz Decay into `P267`'s 5 Massless Chiral Weyls ($\sum q_i^2 = 220$):** Exact Kroll-Wada integration gives
  $$\frac{\Gamma_{\mathrm{Dalitz}}(s \ge s_{\min})}{\Gamma_{\mathrm{M1}}} = \frac{110\alpha}{3\pi}\left[\ln\frac{\omega^2}{s_{\min}} - \frac{11}{6} + O\!\left(\frac{s_{\min}}{\omega^2}\right)\right],$$
  with prefactor `0.009288` (`6.85%` at $\mu_{\mathrm{res}}/\omega=10^{-2}$, `15.41%` at $10^{-4}$). The massless collinear logarithm shows that an exclusive pair rate cannot be extrapolated to zero invariant-mass cut. A physical inclusive/collinear-safe observable needs its detector definition and the relevant virtual and degenerate channels. No KLN cancellation, resummation, or finite inclusive lifetime is established by this real-emission integral.

### Physical mass quadrupole and P267 normalization

With $\hbar=c=1$ the STF mass quadrupole is
$$Q_{ij}=\int d^3x\,T^{00}(\mathbf x)(x_ix_j-\delta_{ij}r^2/3),\qquad [Q]=M^{-1}.$$
It vanishes for the static spherical hedgehog. Rotation can generate a deformation at $O(\Omega_{\rm def}^2)$; the actual deformed density and transition quadrupole have not been solved. To expose the dimensions without inventing that matrix element, write
$$Q_{\rm eff}=C_{\rm tr}M_0r_{\rm rms}^2\left(\frac{\Omega_{\rm def}}{m_\pi}\right)^2,\quad
\Gamma_{\rm GW}\sim\frac{G_N}{5}\omega^5M_0^2r_{\rm rms}^4
\left(\frac{\Omega_{\rm def}}{m_\pi}\right)^4|C_{\rm tr}|^2.$$
Here $r_{\rm rms}$ is the computed baryon-density radius, used only as a reference length; a physical energy-quadrupole shape and tensor/angular factors are absorbed into the **uncomputed, unbounded** $C_{\rm tr}$. This is a dimensionally valid scaling, not a rate bound. Its width has units $M^{-2+5+2-4}=M$; omission of $M_0^2$ was dimensionally wrong.

P267's fiducial witness is $\epsilon=10^{-3}$, $M_{\rm rel}=\epsilon^{-3}f_\pi=10^9f_\pi$, **reduced** $M_{\rm Pl}=2M_{\rm rel}=2\times10^9f_\pi$. Therefore $f_\pi/M_{\rm Pl}=5\times10^{-10}$ and $G_Nf_\pi^2=1/[8\pi(2\times10^9)^2]$. The producer reports the scaling coefficient per $|C_{\rm tr}|^2$ using the illustrative classical family point $\Omega_{\rm def}=0.4f_\pi$, hence deformation parameter $\beta=0.16$; this is not a quantum-spin assignment or a computed deformation.

The actual static solution gives $M_0=26.75167515f_\pi$ and $r_{\rm rms}=0.4058195461/f_\pi$. Thus $G_Nf_\pi^2=9.94718394\times10^{-21}$, $Q_{\rm eff}f_\pi/C_{\rm tr}=0.7049152181$, and
$$\Gamma_{\rm GW}\sim6.71071565\times10^{-22}|C_{\rm tr}|^2 f_\pi,\qquad
\Gamma_{\rm GW}/\Gamma_{\rm M1}\sim1.13330560\times10^{-17}|C_{\rm tr}|^2.$$
These are conditional scaling coefficients, not a computed branching ratio.

Moreover, the mass quadrupole is isoscalar: **in the exact-isospin model its $I=3/2\to I=1/2$ matrix element vanishes**, so the leading pure-graviton transition rate here is zero. Electromagnetic isospin breaking could lift that selection rule, but its state mixing and quadrupole are not matched in this calculation. The conditional coefficient above is provided only for such a supplied transition moment. By contrast M1 changes isospin through the retained **isovector** pion current.

The gap $\omega\simeq0.92545f_\pi$ exceeds **P267's matched-body IR cutoff $\Lambda_{\rm IR}=0.5f_\pi$**, with $\omega/\Lambda_{\rm IR}\simeq1.851$ fixed as $\epsilon$ varies. Reusing P267's Planck normalization is a benchmark, not permission to apply its matched-body Einstein IR approximation to this transition. The displayed GW coefficient therefore additionally assumes a valid gravitational/source matching at this frequency; no controlled P267 IR graviton rate is delivered.

## 4. Scope Boundary

The preserved exact toroidal/current identities and strong numerical BVP checks advance Frontier 3 within the chiral-vector EFT. The sampled static Hessian and leading rigid-rotor M1/Dalitz results do not close the general rotating spectrum, non-rigid quantum level shifts, inclusive radiation/clock lifetime, microscopic origin of $(f_\pi,m_\pi,m_V,g_\omega)$, or one-loop Casimir renormalization. No claim is promoted.
