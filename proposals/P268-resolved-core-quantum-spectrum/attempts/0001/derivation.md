# P268 Attempt 0001: Resolved-Core Quantum Spectrum, Toroidal Vector Inertia, 3D Stability, and Inclusive Radiation

**Frontier Closed:** Open Microscopic UV Frontier 3 (`P266`/`P267`) in `emergence/README.md`.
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

## 2. Full 3D Grand-Spin Stability ($K = 0, 1, 2, 3$)

Expanding the $O(4)$ unit-vector pion field $\vec{\Phi} = (\cos F, \sin F\,\hat{\mathbf{r}})$ in all three orthonormal tangent directions $(\hat{\mathbf{e}}_1, \hat{\mathbf{e}}_2, \hat{\mathbf{e}}_3)$ plus the coupled temporal vector fluctuation $\delta\omega_0$ splits the full 3D linearized stability problem into grand-spin $K$ sectors of natural parity (2-channel pion $(u_K, w_K)$ plus exact positive-definite non-local Gauss Schur complement $B_K^T G_K^{-1} B_K$) and unnatural magnetic parity (1-channel $z_K$, which has $\delta B^0 = 0$ identically). Discretized on a symmetric stretched finite-volume grid ($N = 300$, $r(\xi) = 0.4\sinh\xi$):

* **$K = 1$ Exact Zero Modes (6-fold self-certification):** Magnetic rotation mode `eval[0] = -8.77e-4` (3-fold), natural translation mode `eval[0] = -8.99e-4` (3-fold). First excited modes lie strictly above $m_\pi^2 = 1.0$: `1.1039` (mag), `1.0506` (nat).
* **$K = 0, 2, 3$ Shape and Breathing Modes:** `K=0 nat: +1.1028`, `K=2 nat: +1.1030`, `K=2 mag: +1.1695`, `K=3 nat: +1.1695`, `K=3 mag: +1.2491`. Zero unstable modes and zero sub-threshold vibrational bound modes exist in any channel.
* **Exposing Mutations M2a and M2b:** Removing the vector coupling ($g_\omega = 0$) triggers a large unbalanced Derrick collapse force $dE/d\lambda|_{\lambda=1} / E_2 = -1.2059$ (vs. `1.17e-9` at $g_\omega = 15$); flipping the vector coupling to wrong-sign attractive plunges the $K=0$ minimum eigenvalue to `-18.8016`.

## 3. Finkelstein-Rubinstein Quantum Spectrum and Inclusive Radiation Budget

For a $B=1$ hedgehog, Finkelstein-Rubinstein quantization locks spin and isospin to half-integer values $J = I = 1/2, 3/2, 5/2, \dots$ with $E_J = M_0 + \frac{J(J+1)}{2\Lambda_{\mathrm{full}}}$.

* **Key Physical Finding (Sub-Pion-Threshold Crossing):** Without the spatial toroidal vector field (`P266` spherical-restricted $\Lambda_\pi = 0.9192$), the lowest transition $\Delta E(3/2 \to 1/2) = 1.6319\, f_\pi > m_\pi = 1.0\, f_\pi$ lies in the pion continuum (broad strong decay $\Delta \to N\pi$). Restoring $\Lambda_{\mathrm{toroidal}}$ lowers the transition to **`0.925450 f_pi < m_pi`**, closing strong pion emission and turning the $J = 1/2 \leftrightarrow 3/2$ doublet into a genuine **bound sub-threshold quantum electromagnetic clock**. Above $J = 3/2$, $\Delta E(5/2 \to 3/2) = 1.5424\, f_\pi > m_\pi$ re-opens strong pion decay.
* **Leading $O(\alpha)$ M1 Photon Decay ($e = 0.1$, $\alpha = 7.958 \times 10^{-4}$):** Only the isovector ($I=1$) pion current mediates $I=3/2 \to 1/2$ (isoscalar $\omega_\mu$ has $I=0$). Exact $SU(2)$ Haar integration certifies $\langle 1/2 | D^{(1)}_{00} | 3/2 \rangle = \sqrt{2}/3$, giving $\Gamma_{\mathrm{M1}} = \frac{\alpha}{9}\Lambda_\pi^2 \omega^3 = 5.921 \times 10^{-5} f_\pi$ ($Q_{\mathrm{M1}} = 1.563 \times 10^4$).
* **Virtual-Photon Dalitz Decay into `P267`'s 5 Massless Chiral Weyls ($\sum q_i^2 = 220$):** Exact Kroll-Wada integration gives
  $$\frac{\Gamma_{\mathrm{Dalitz}}(s \ge s_{\min})}{\Gamma_{\mathrm{M1}}} = \frac{110\alpha}{3\pi}\left[\ln\frac{\omega^2}{s_{\min}} - \frac{11}{6} + O\!\left(\frac{s_{\min}}{\omega^2}\right)\right],$$
  with prefactor `0.009288` (`6.85%` at $\mu_{\mathrm{res}}/\omega = 10^{-2}$, `15.41%` at $10^{-4}$). Because the 5 Weyls are strictly massless, the exclusive pair rate diverges logarithmically as $s_{\min} \to 0$, quantitatively certifying `P267`'s requirement for inclusive Bloch-Nordsieck / KLN dressing above detector resolution.
* **Quadrupole Graviton Channel:** At `P267`'s matched-IR scale $f_\pi / M_{\mathrm{Pl}} = 10^{-6}$, $\Gamma_{\mathrm{GW}}/\Gamma_{\mathrm{M1}} \sim 2.47 \times 10^{-12}$.

## 4. Scope Boundary

This closes Frontier 3 within the effective chiral-vector soliton sector. Microscopic derivation of $(f_\pi, m_\pi, m_V, g_\omega)$ from the wall fermion theory and full 1-loop Casimir soliton mass renormalization remain outside the present collective-coordinate calculation.
