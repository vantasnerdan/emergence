# P280 — Target A: Single-Metric Warped Stereoma Unification (Zero Supplied Dielectric $Z$)

In the earlier `v0.1.0`/`P272` architecture, the 4D photon was trapped by a supplied dielectric $Z_\gamma(y) = \operatorname{sech}^4(y/w)$ (`P259`), whereas the emergent chiral pion used the inverse profile $Z_{\mathrm{chiral}}(y) = \cosh^4(y/w)$ (`P272`). **Target A (`P280`) eliminates both supplied dielectric functions completely**: pure Yang–Mills gauge fields on **one single warped geometric background** simultaneously yield the massless 4D photon (Neumann BC), the emergent 4D pion ($A_y$ zero mode), the discrete vector/axial-vector meson tower ($\rho, a_1, \rho', \dots$), the induced Skyrme $E_4$ term, and the 5D $U(2)$ Chern–Simons $\omega$-meson coupling.

We establish two complementary single-metric realizations and a universal all-geometry KSRF-II positivity theorem (incorporating Marvin's exact analytic results in Fleet entries `752`–`754` and `761`):

---

## 1. Route A1 — Finite-$b$ 5D Warped Stereoma Slab $a(y) = \cosh(y/w)$

Consider pure 5D Yang–Mills $S = -\frac{1}{2 g_5^2}\int d^4x\,dy\,\sqrt{-g}\,\operatorname{tr}(F_{MN} F^{MN})$ ($\operatorname{tr}(T^A T^B) = \frac{1}{2}\delta^{AB}$) on the single warped metric
$$ds_5^2 = a(y)^2 \eta_{\mu\nu}dx^\mu dx^\nu + dy^2, \qquad a(y) = \cosh(y/w), \qquad y \in [-bw, bw], \qquad t = \tanh b.$$
With zero supplied dielectric, the 4D kinetic weight is $W_4(y) = 1$ and the 5D gradient weight is $W_5(y) = a(y)^2 = \cosh^2(y/w)$:

1. **Boundary conditions & permitted gauge transformations:**
   - **4D Photon (Neumann $\partial_y A_\mu(\pm bw) = 0$):** Supports an exact massless, flat zero mode $\psi_0(y) = \mathrm{const}$ propagating at $v_g = c = 1$ with bulk contribution $2 b w / g_5^2 = 2 b \kappa$ ($\kappa \equiv w/g_5^2$).
   - **Emergent Pion & Meson Tower (Dirichlet $A_\mu(\pm bw) = 0$ for external flavor sources):** Quotienting by endpoint-trivial gauge transformations $g(\pm bw) = I$ makes the Wilson line $U(x) = \mathcal{P}\exp\bigl(i\int_{-bw}^{bw} A_y\,dy\bigr)$ physical, with pion profile $h(z) = \frac{1 + z/t}{2}$ ($z = \tanh(y/w) \in [-t, t]$), $A_y \propto \operatorname{sech}^2(y/w)$, and decay constant $f_\pi^2 = \frac{2\kappa}{w^2 t}$.
2. **Exact finite-$b$ Sturm–Liouville tower & $b \to \infty$ Gegenbauer benchmark:**
   In $z = \tanh(y/w)$, the Dirichlet meson operator is $-(1 - z^2)\psi_n''(z) = \lambda_n \psi_n(z)$ with norm $\kappa \int_{-t}^t \frac{\psi_n^2}{1-z^2}\,dz = 1$:
   - As $b \to \infty$ ($t \to 1$), $\psi_n(z) \propto (1 - z^2) P_n'(z)$ with exact eigenvalues $\lambda_n = n(n+1)$: $\lambda_1 = 2$ ($\rho$), $\lambda_2 = 6$ ($a_1$), $\lambda_3 = 12$ ($\rho'$), giving **$m_{a_1}/m_\rho = \sqrt{3} = 1.7321$** and exact all-orders pion VMD ($\langle h(1-h)|\psi_n\rangle = 0$ for all $n \ge 2$).
   - On the physical finite slab ($t < 1$), $\lambda_n = n(n+1)[1 + (2n+1)(1-t)/2 + o(1-t)]$ and $m_{a_1}/m_\rho = \sqrt{3}[1 + (1-t)/2 + o(1-t)]$ approaches $\sqrt{3}$ from above (`1.7756` at $b=2.0$, `1.7398` at $b=3.0$), with small $O(1-t)$ higher-KK residues.
3. **Exact Euclidean $\Pi_{V-A}(Q^2)$ Dirichlet-to-Neumann response (`entry_761`):**
   Solving $u''(z) = x u(z)/(1-z^2)$ ($x = Q^2 w^2$) with $u(-t) = 0, u'(-t) = 1$ gives
   $$\Pi_{V-A}(Q^2) = -\frac{f_\pi^2}{Q^2}\frac{2t}{u(t)} = -\frac{f_\pi^2}{Q^2}\prod_{n=1}^{\infty}\left(1 + \frac{x}{\lambda_n}\right)^{-1} \xrightarrow{t\to 1} -\frac{f_\pi^2}{Q^2}\frac{\pi x}{\cosh\!\bigl(\pi\sqrt{x - \frac{1}{4}}\bigr)},$$
   whose exponential Euclidean UV decay enforces both Weinberg sum rules ($\mathrm{WSR}_1, \mathrm{WSR}_2$) with a common regulator (cleanly distinguishing minimal 5D YM from QCD's $O(1/Q^6)$ OPE).
4. **Honest Bulk-NEC & Joint EM/Gravity Closure (`entry_752`, `entry_754`):**
   - In 5D Einstein gravity with flat 4D slices, $R_5 = (-20 + 12\operatorname{sech}^2(y/w))/w^2$ (not pure $\mathrm{AdS}_5$) and $R_{MN} k^M k^N = -3 A'' = -3\operatorname{sech}^2(y/w)/w^2 < 0$ violates bulk NEC. Hence Route A1 is explicitly a **phenomenological warped stereoma geometry** (resolved geometrically by Route A2 below).
   - If one demanded identical bulk $g_5$ for EM and flavor with zero boundary kinetic terms AND bulk 5D Einstein–Hilbert gravity, $(m_\rho/f_\pi)^2/e_4^2 = \lambda_1 b \tanh b$ would force $b \approx 383.8$ (at $m_\rho/f_\pi = 8.3903$), conflicting with $M_4^2 w^2 = (M_5 w)^3[b + \sinh(2b)/2] \implies b \lesssim 43.6$. In our Emergence framework, **4D gravity is induced on the two faces ($E_\pm$, `P261`/`P274`)** rather than bulk EH, and at modest $b = 2.0$ ($\kappa_2 = 0.015163$) the gauged EM component requires a positive visible-face kinetic matching input $\Delta(1/e_4^2) = 1/e_4^2 - 2b\kappa_2 = 10.8443 > 0$ (or independent $g_{5,Y}$), preserving the single warped metric cleanly.

---

## 2. Route A2 — Exact Bulk-NEC-Satisfying 6D $\mathrm{AdS}_6$ Soliton Cigar

To eliminate the bulk NEC violation of 5D $\cosh(y/w)$ completely, consider the exact vacuum 6D Einstein $\mathrm{AdS}_6$ soliton cigar ($L = r_0 = 1$, $\Lambda_6 = -10$):
$$ds_6^2 = r^2 \eta_{\mu\nu}dx^\mu dx^\nu + \frac{dr^2}{r^2 f(r)} + r^2 f(r)\,d\theta^2, \qquad f(r) = 1 - r^{-5}, \qquad r \ge 1.$$
- **Exact Vacuum 6D Einstein & NEC Satisfaction:** Direct Christoffel/Ricci evaluation proves $R_{MN} = -5 g_{MN}$ identically, so $R_{MN} k^M k^N = 0$ for **every** null vector $k^M$ everywhere — zero NEC violation, zero exotic bulk matter, and a smooth cigar cap at $r = 1$ ($\Delta\theta = 4\pi/5$, no hard walls!).
- **Compactified 5D Antipodal Diameter-Probe Meson Spectrum (`entry_769`):** Placing a 5D flavor probe along the diameter joining antipodal rays ($\theta = 0$ and $\theta = 2\pi/5$ for period $\Delta\theta = 4\pi/5$, equivalently $\varphi = \frac{5}{2}\theta \in \{0, \pi\}$) smoothly across the tip via $r(u) = (1 + u^2)^{1/5}$ ($u \in (-\infty, \infty)$) gives the exact induced metric $g_{uu} = \frac{4}{25}(1+u^2)^{-1}$ (proper distance $s = \frac{2}{5}\operatorname{asinh} u$, $a(s) = \cosh^{2/5}(5s/2)$), so $W_4(u) = \frac{2}{5}(1+u^2)^{-1/2}$ and $W_5(u) = \frac{5}{2}(1+u^2)^{9/10}$ *(explicitly distinct from a bulk 6D $\theta$-independent YM reduction, which has one asymptotic boundary and a logarithmic cap divergence in $\int dr/p$)*. Changing to the exact compact pion-kinetic coordinate $v(u) = \int_0^u (1+s^2)^{-9/10}\,ds \in (-v_{\max}, v_{\max})$ with invariant half-length $\frac{2}{5} v_{\max} = \int_1^\infty \frac{dr}{r^3\sqrt{f}} = \frac{1}{5} B(\frac{2}{5}, \frac{1}{2}) = 0.735819$ ($v_{\max} = 1.839547$) yields converged zero-parameter flavor-probe ratios:
  - **$m_{a_1}/m_\rho = 1.6679$** (within `+3.0%` of PDG `1.59–1.63`, sharper than Route A1's `1.7321`),
  - **$m_{\rho'}/m_\rho = 2.3498$** (vs Route A1's `2.4495`),
  - **$e_{\mathrm{Sk}}/(m_\rho/f_\pi) = 0.8665$** (within `0.05%` of Route A1's $\sqrt{3}/2 = 0.8660$).
  *(Scope note: $\int_{-\infty}^\infty W_4\,du$ diverges on the infinite probe, and adding a positive face kinetic term adds to that divergence rather than normalizing a constant bulk photon; Route A2 therefore serves as the NEC-exact flavor/meson probe, requiring either a finite UV cutoff $u_{\max}$ for a bulk photon or a separate face-localized photon field.)*

---

## 3. Universal All-Geometry KSRF Positivity Bound & Exact 5D $U(2)$ CS Coupling

In the pion-kinetic coordinate $v \in (-v_{\max}, v_{\max})$, $h(v) = \frac{1 + v/v_{\max}}{2}$ and $X(v) = 4 h(1-h) = 1 - (v/v_{\max})^2$ for **every** smooth positive warp geometry and **every** slab half-length $b$. Integrating by parts twice yields Marvin's identity (`entry_753`) universally across BOTH Route A1 and Route A2:
$$\sum_{V} \frac{g_n^2}{m_n^2} = \frac{1}{3 f_\pi^2} \quad \Longrightarrow \quad \frac{m_\rho^2}{2 g_{\rho\pi\pi}^2 f_\pi^2} \ge \frac{3}{2} \quad (\text{exact } 3/2 \text{ on } 5\text{D } \cosh \text{ at } b\to\infty;\; 1.5019 \text{ on } 6\text{D } \mathrm{AdS}_6 \text{ probe}).$$
For the 5D $U(2)$ Chern–Simons action with $T^0 = I_2/2$, the normalized instanton baryon-density profile along $z$ is $\rho_B(z) = 6 h(1-h) h'(z) = \frac{3}{4}(1 - z^2)$ ($\int_{-1}^1 \rho_B dz = 1$), giving the exact, generator-rescaling-invariant 4D $\omega$-baryon coupling and induced Skyrme constant (with zero inherited `P272` parameters):
$$g_\omega^{\mathrm{5D\ CS}} = \frac{N_c}{2}\int_{-1}^{1}\psi_1(z)\,\rho_B(z)\,dz = \frac{\sqrt{3}}{5}\frac{N_c}{\sqrt{\kappa}} = 8.7194, \qquad \kappa_4 = \frac{1}{e_{\mathrm{Sk}}^2} = \frac{4}{3(m_\rho/f_\pi)^2} = 0.018940.$$

---

## 4. RTX 3070 GPU Verification (`p280_targetA_gpu_results.json`)

1. **Single-metric 5D Maxwell + $\rho$ wavepackets on $a(y) = \cosh(y/w)$ ($b=2.0$, pure bulk Neumann energy, no face kinetic term):** Real-time symplectic Verlet evolution with the exact bulk Maxwell energy norm confirms energy drift `9.72e-9` (Neumann photon: $v_g = 0.9901$ vs discrete $0.9922$, mode purity `1.000000`) and `1.57e-9` (Dirichlet $\rho$ meson on the **exact same metric**: $v_g = 0.79515$ vs discrete $0.79529$, rel err `1.75e-4`), contrasted against the unwarped flat control $a(y) = 1$ ($\lambda_1$ drops from `2.2144` to `0.6168`).
2. **Unconstrained 3D $80^3$ $B=1, 2$ solitons on Target A's $b \to \infty$ benchmark derived parameters ($\kappa_4 = 0.018940, g_\omega = 8.7194$, 1600-step fixed relaxation, $\max|\nabla E| = 0.040 / 0.065$):**
   - **$B=1$:** $E_1 = 14.5408 f_\pi = 1343.6\ \mathrm{MeV}$ (`0.28%` vs 1D BVP `1347.4 MeV`), $B_1 = 0.99609$, $r_{\mathrm{rms}} = 0.4874\ \mathrm{fm}$ (`0.02%` vs 1D BVP `0.4875 fm`).
   - **$B=2$ (deuteron torus):** $E_2 = 27.8376$ vs $2 E_1 = 29.0815$ (**classical grid binding `+4.28%`**, `+114.9 MeV` classical difference), $B_2 = 1.99402$, signed-$B^0$ oblate quadrupole $Q_{zz}^{\mathrm{body}} = -0.2292\ \mathrm{fm}^2 < 0$, and positive axial $J=M=1, K=0$ Braaten–Carson lab quadrupole **$Q_d = -\frac{1}{5} Q_{zz}^{\mathrm{body}} = +0.04584\ \mathrm{fm}^2 > 0$**.
   - **Exposing $g_\omega = 0$ control:** Turning off the 5D CS $\omega$-meson on the identical $80^3$ grid shrinks the core below the $h = 0.05$ lattice cutoff and unwinds to $B_1 \approx 0$.
