# P292 — UV-Finite Two-Face Induced Einstein Gravity, Universal Upper Bound, TT Graviton Exchange, Newton/GEM & $\gamma_{\mathrm{PPN}} = 1$ Geodesic Optics

**Fleet nodes advanced:** `row-26-gravity-newton-gem`, `row-27-gravity-local-metric` (incorporating Marvin's exact analytic construction and controls in `entry_1608`, `entry_1609`, `entry_1610`).

`P292` derives a **completely UV-finite, positive-norm, attractive Einstein–Hilbert term** on the exact same `P282`/`P290` UV-capped 6D $\mathrm{AdS}_6$ warped interval — with **zero bare $G$**, **zero bare $R$**, **zero chosen Planck cutoff**, **zero bimetric mass**, and **zero negative-norm Pauli–Villars subtractors**. It establishes the exact Gelfand–Yaglom two-face transfer integral $F[W]$, proves the **all-real-$W$ universal upper bound** $0 < F[W] \le 7\zeta(3)/(4 L^2)$ (both analytically and via Lean 4.37.1), verifies the resulting weak-field transverse-traceless (TT) $q^2$-shear response, conserved-source tensor exchange, attractive Newton/GEM dynamics, and exact $\gamma_{\mathrm{PPN}} = 1$ null-geodesic light deflection, Shapiro time delay, and gravitational redshift, and performs blind post-numeric symbolic law discovery with `PySR 2.7.3`.

---

## 1. Geometry, Four Positive-Norm KK Spin Packages & Exact UV Cancellation

On the `P282`/`P290` 5D antipodal diameter probe of the UV-capped vacuum 6D $\mathrm{AdS}_6$ soliton ($r_{\mathrm{UV}}/r_0 = 10$):
$$a(s) = \cosh^{2/5}\!\left(\frac{5s}{2}\right), \qquad s \in [-S, S], \qquad S = \frac{2}{5}\operatorname{asinh}\!\sqrt{10^5 - 1} = 2.57984297,$$
$$dz = \frac{ds}{a(s)}, \qquad L = \int_{-S}^{S}\frac{ds}{a(s)} = 2.30746108, \qquad U = \frac{m_\rho}{\sqrt{\lambda_\rho}} = 413.24690455\ \mathrm{MeV}.$$
Define the supersymmetric partner first-order operators $Q = \partial_z + W(z)$, $Q^\dagger = -\partial_z + W(z)$, $H = Q^\dagger Q$, with warped bulk mass profile $W(z) = M a(s(z))$ ($W\,dz = M\,ds$). Boundary conditions at each end are Robin $R$ ($Q f = 0$) or Dirichlet $D$ ($f = 0$), defining four spectral sectors $XY \in \{RR, DD, RD, DR\}$ with heat traces $K_{XY}(t) = \operatorname{Tr} e^{-t H_{XY}}$ (where `P290`'s charged carrier lives in $RD$).

Couple four real, **strictly positive-norm** 4D KK spin packages to **one shared auxiliary 4D metric/tetrad** $g_{\mu\nu}$ (fixed total volume and diffeomorphism quotient, zero bare derivative action in its measure):
- **Per $RR$ or $DD$ eigenvalue:** $1$ 4D Dirac fermion + $4$ real conformally coupled scalars ($\xi = 1/6$). For a local Dirac realization, the $RR$ and $DD$ fermion towers are counted together so the $L$ and $R$ chiral zero Weyls of complementary projections pair into a single 4D Dirac zero mode.
- **Per $RD$ or $DR$ eigenvalue:** $2$ copies of $[1\text{ Dirac} + 1\text{ massive Stückelberg Proca} + 1\text{ real conformal scalar}]$. Mixed boundary conditions ($RD/DR$) have **no zero eigenvalue**, so there is no massless Proca discontinuity; the Proca towers admit a smooth Stückelberg representation $|\partial_\mu \pi - Q V_\mu|^2$ in the complementary first-order pair.

### Mode-by-Mode Flat Vacuum $a_0$ and Bulk/Single-Face $C_R$ Cancellations
In standard 4D Seeley–DeWitt units (bosonic-equivalent flat dof $a_0$, and curvature weight $C_R$ in minimal real scalar units where $a_1 = C_R R / 6$):
- Real conformal scalar ($\xi = 1/6$): $a_0 = +1$, $C_R = 0$.
- 4D Dirac fermion: $a_0 = -4$, $C_R = +2$ (Fermi sign flips $\operatorname{tr}_4(\frac{1}{6} - \frac{1}{4}) = -\frac{1}{3}$ to $+\frac{1}{3} = +2 \cdot \frac{1}{6}$).
- Massive 4D Stückelberg Proca vector: $a_0 = +3$, $C_R = (-2) - (+1) = -3$ (4-component 1-form Lichnerowicz heat trace gives $-2$, minus $1$ minimal real scalar from Stückelberg gauge fixing — strictly distinct from massless Maxwell's $-2 - 2 = -4$).

| Sector | Multiplet Content per Eigenvalue | Net $a_0$ | Net $C_R$ | Left BC | Right BC |
| :--- | :--- | :---: | :---: | :---: | :---: |
| $RR$ | $1\text{ Dirac} + 4\text{ conf.\ scalars}$ | $-4 + 4 = 0$ | $+2$ | $R$ | $R$ |
| $DD$ | $1\text{ Dirac} + 4\text{ conf.\ scalars}$ | $-4 + 4 = 0$ | $+2$ | $D$ | $D$ |
| $RD$ | $2 \times [1\text{ Dirac} + 1\text{ Proca} + 1\text{ conf.\ scalar}]$ | $2(-4 + 3 + 1) = 0$ | $-2$ | $R$ | $D$ |
| $DR$ | $2 \times [1\text{ Dirac} + 1\text{ Proca} + 1\text{ conf.\ scalar}]$ | $2(-4 + 3 + 1) = 0$ | $-2$ | $D$ | $R$ |

1. **Flat vacuum energy vanishes mode-by-mode:** $a_0 = 0$ in every sector $\implies \Lambda_{\mathrm{ind}} = 0$ identically (flat-vacuum cosmological constant vanishes; explicitly distinguished from a self-accelerating universe).
2. **All bulk and single-face UV divergences cancel identically:**
   - Bulk sum: $+2 + 2 - 2 - 2 = 0$.
   - Left face: $R$ gets $C_R^{RR} + C_R^{RD} = 2 - 2 = 0$; $D$ gets $C_R^{DD} + C_R^{DR} = 2 - 2 = 0$.
   - Right face: $R$ gets $C_R^{RR} + C_R^{DR} = 2 - 2 = 0$; $D$ gets $C_R^{DD} + C_R^{RD} = 2 - 2 = 0$.

Only **nonlocal two-face paths** propagating across the full slab survive! Summing the heat-kernel effective action at a common covariant regulator yields the UV-finite reduced Planck mass squared:
$$S_E^{\mathrm{ind}}[g] = -\frac{M_{\mathrm{ind}}^2}{2}\int d^4x\,\sqrt{g}\,R, \qquad M_{\mathrm{ind}}^2 = \frac{2 U^2}{96\pi^2} \int_0^\infty \frac{dt}{t^2}\left[K_{RR}(t) + K_{DD}(t) - K_{RD}(t) - K_{DR}(t)\right] = \frac{U^2 F}{48\pi^2}.$$

---

## 2. Exact Two-Face Transfer Matrix & All-Real-$W$ Universal Upper Bound

Using $\ln\frac{\lambda_2 + p^2}{\lambda_1 + p^2} = \int_0^\infty \frac{dt}{t} e^{-t p^2}(e^{-t\lambda_1} - e^{-t\lambda_2})$ and integrating over $p^2 \in (0,\infty)$ ($\int_0^\infty d(p^2)\,e^{-t p^2} = 1/t$) transforms the UV-finite heat integral into a convergent Euclidean log-determinant integral:
$$F = \int_0^\infty d(p^2)\,\ln\frac{\det[(H_{RD}+p^2)(H_{DR}+p^2)]}{\det[(H_{RR}+p^2)(H_{DD}+p^2)]}.$$
For any $p > 0$, $(H + p^2) f = 0$ rewrites as the first-order symmetric traceless transfer ODE for $(f, Q f / p)^T$:
$$\partial_z T = \begin{pmatrix} -W(z) & p \\ p & W(z) \end{pmatrix} T \;\Longleftrightarrow\; \partial_s T = \begin{pmatrix} -W(s)/a(s) & p/a(s) \\ p/a(s) & W(s)/a(s) \end{pmatrix} T, \qquad T(-S) = I, \qquad T(+S) = \begin{pmatrix} A & B \\ C & D \end{pmatrix}.$$
Since the generator is traceless, $\det T = A D - B C = 1$ identically ($A D = 1 + B C$). Evaluating the four Gelfand–Yaglom boundary conditions cancels all local face factors and explicit $p, 1/p$ prefactors:
$$\frac{\det[(H_{RR}+p^2)(H_{DD}+p^2)]}{\det[(H_{RD}+p^2)(H_{DR}+p^2)]} = \frac{(p C)(B/p)}{A D} = \frac{B C}{1 + B C} \implies F = \int_0^\infty d(p^2)\,\ln\!\left(1 + \frac{1}{B(p) C(p)}\right),$$
requiring zero subtraction of large exponentials and retaining an integrable IR logarithm even in the presence of the chiral zero mode ($B(p) C(p) \sim \chi_0 p^2$ as $p \to 0^+$).

### Exact Cauchy–Schwarz Proof of the All-Real-$W$ Universal Ceiling
Factor out free diagonal propagation $\exp(\pm\int W\,dz)$ and expand $T(+S)$ in off-diagonal $p$-flips. Both $B(p)$ and $C(p)$ integrate over the **identical** ordered odd-flip simplices ($n = 1, 3, 5, \dots$, measure $d\mu = \sum_{n\text{ odd}} p^n dz_1\cdots dz_n > 0$), with **reciprocal** positive exponential weights because swapping the initial component reverses the sign of $\int W\,dz$ on every segment:
$$B(p) = \int e^{+\Phi}\,d\mu, \qquad C(p) = \int e^{-\Phi}\,d\mu.$$
By Cauchy–Schwarz (formalized in Lean 4 in `Emergence.TwoFaceInducedGravity.odd_flip_cauchy_bound`):
$$B(p)\,C(p) = \left(\int e^{+\Phi}\,d\mu\right)\left(\int e^{-\Phi}\,d\mu\right) \ge \left(\int 1\,d\mu\right)^2 = \left(\sum_{n\text{ odd}} \frac{(p L)^n}{n!}\right)^2 = \sinh^2(p L).$$
Since $x \mapsto \ln(1 + 1/x)$ is strictly decreasing on $(0, \infty)$:
$$0 < F[W] \le \int_0^\infty 2p\,dp\,\ln\!\left(1 + \frac{1}{\sinh^2(p L)}\right) = \int_0^\infty 2p\,dp\,\ln\coth^2(p L) = \frac{7\zeta(3)}{4 L^2},$$
saturated uniquely at $W \equiv 0$, where Poisson resummation of the exact flat heat trace independently gives $\Delta K(t) = \frac{4 L}{\sqrt{\pi t}} \sum_{m=0}^\infty e^{-(2m+1)^2 L^2 / t}$ (only odd-winding two-face paths survive!) and $\int_0^\infty \frac{dt}{t^2}\Delta K(t) = \frac{2}{L^2}\sum_{m=0}^\infty (2m+1)^{-3} = \frac{7\zeta(3)}{4 L^2}$.

### Exact Numerical Benchmarks & GeV-Slab Planck Hierarchy Proof (`results.json`)
Integrating the DOP853 transfer ODE on $n = 112$ and $n = 224$ log-momentum Gauss–Legendre nodes (`rtol = 1e-11`, `atol = 1e-14`, compensated Kahan sums, relative $n=112$ vs $n=224$ drift $< 6\times 10^{-14}$):

| Benchmark | $M$ | $F$ | $F L^2$ | $M_{\mathrm{red}}\ [\mathrm{MeV}]$ | $G\ [\mathrm{MeV}^{-2}]$ | $\Delta\alpha^{-1}$ (`P290`) | $M_{\mathrm{red,obs}} / M_{\mathrm{red}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Flat ceiling ($W=0$) | `0` | `0.395088424250` | `2.103599580529` ($=\frac{7\zeta(3)}{4}$) | `11.934007` | `2.79375e-4` | `0` | `2.04e20` |
| $\rho$-matched ($m_\rho/U$) | `1.87602131` | `4.00376753e-5` | `2.131757e-4` | `0.1201361` | `2.75685` | `2.05409` | `2.03e22` |
| Electron-matched ($M_e$) | `1.95042079` | `2.16994844e-5` | `1.155362e-4` | `0.0884431` | `5.08666` | `2.13555` | `2.75e22` |

**Honest hierarchy result:** Because $0 < F[W] \le 7\zeta(3)/(4 L^2)$ holds for **every** real profile $W(s)$, stronger fermion localization on a GeV-scale slab strictly **suppresses** $M_{\mathrm{red}}$ and **cannot** generate the empirical reduced Planck scale $M_{\mathrm{red,obs}} \approx 2.435\times 10^{21}\ \mathrm{MeV}$ (even the $W=0$ universal ceiling misses it by $20$ orders of magnitude per package!). Bridging the Planck hierarchy requires a genuinely distinct microscopic scale or mechanism (e.g., an ultra-short UV slab scale $U/L \sim M_{\mathrm{Pl}}$ or large-copy count), not a warped-profile tuning.

---

## 3. Weak-Field Graviton Response, Newton/GEM (`row-26`) & $\gamma_{\mathrm{PPN}} = 1$ Geodesic Optics (`row-27`)

Continuing the induced Euclidean action $-M_{\mathrm{red}}^2 \int \sqrt{g}\,R/2$ to Lorentzian signature ($-+++$) yields $+M_{\mathrm{red}}^2 \int \sqrt{-g}\,R/2$ coupled universally to conserved matter $T_{\mu\nu}$ ($\partial^\mu T_{\mu\nu} = 0$). Choosing the asymptotically flat branch (the fixed-volume Lagrange multiplier enters only as a constant integration parameter, while vanishing flat $a_0$ eliminates any induced bare cosmological constant):
1. **Direct TT shear $q^2$-response (SymPy exact):** On an independent weak transverse-traceless shear $g_{\mu\nu} = \eta_{\mu\nu} + h_{\mu\nu}$ with $h_{12}(t, z) = \epsilon\cos(k z - \omega t)$, exact SymPy Christoffel/Ricci evaluation of $\frac{M_{\mathrm{red}}^2}{2}\sqrt{-g}\,R$ to $O(\epsilon^2)$ gives period-averaged $\langle \mathcal{L}_{\mathrm{EH}}^{(2)} \rangle / \epsilon^2 = \frac{M_{\mathrm{red}}^2}{8}(\omega^2 - k^2)$ — strictly vanishing at $(\omega, k) = (0, 0)$ (zero cosmological mass term) and yielding static Euclidean TT response $\Pi_{\mathrm{TT}}(q^2) = \frac{1}{2} M_{\mathrm{red}}^2 q^2$ across $q \in \{0.1, 0.2, 0.5, 1.0\}$.
2. **Conserved-source exchange & Newton/GEM (`row-26`):** Varying the shared metric in de Donder gauge ($\partial^\mu \bar h_{\mu\nu} = 0$, $\bar h_{\mu\nu} = h_{\mu\nu} - \frac{1}{2}\eta_{\mu\nu} h$) gives:
   $$\Box \bar h_{\mu\nu} = -\frac{2}{M_{\mathrm{red}}^2} T_{\mu\nu}, \qquad \mathcal{A}(T, T'; k) = \frac{1}{M_{\mathrm{red}}^2 k^2}\!\left(T_{\mu\nu} T'^{\mu\nu} - \frac{1}{2} T T'\right).$$
   Static inversion yields $G = 1/(8\pi M_{\mathrm{red}}^2) > 0$, $\Phi = -G\int\rho/r$, $h_{00} = -2\Phi$, $h_{ij} = -2\Phi\,\delta_{ij}$ (exact single-metric equality $\Psi = \Phi \implies \gamma_{\mathrm{PPN}} \equiv 1$, zero supplied second metric), and $h_{0i} = -4 V_i$ ($V_i = G\int\rho v_i/r$). Exact SymPy Euler–Lagrange variation of $L = -m\sqrt{-g_{\mu\nu}\dot x^\mu \dot x^\nu}$ recovers the leading stationary gravitomagnetic acceleration $\mathbf{a} = -\nabla\Phi - 4\,\mathbf{v}\times(\nabla\times\mathbf{V})$.
3. **Exact numerical null-geodesic optics (`row-27`):** Integrating the exact null geodesic on $ds^2 = -(1 + 2\Phi)\,dt^2 + (1 - 2\Phi)(dr^2 + r^2 d\phi^2)$ at solar-limb scale $G M / b = 2\times 10^{-6}$ (`DOP853`, `rtol = 1e-13`, `atol = 1e-15`):
   - **Light deflection:** $\Delta\phi_{\mathrm{num}} = 8.000050\times 10^{-6}$ vs $4 G M / b = 8.0\times 10^{-6}$ (relative error `6.26e-6`, exact $2\times$ Newtonian factor from $1 + \gamma_{\mathrm{PPN}} = 2$).
   - **Shapiro two-way time delay ($S_{\max} = 1000\,b$):** $\Delta t_{\mathrm{num}} = 6.879935\times 10^{-5}$ vs exact 1PN $2(1+\gamma_{\mathrm{PPN}}) G M [\ln((S_{\max}+R)/r_{\min}) + (R-r_{\min})/S_{\max}] = 6.879926\times 10^{-5}$ (relative error `1.37e-6`).
   - **Gravitational redshift ($10\,b \to 1000\,b$):** $z_{\mathrm{exact}} = 1.9800006\times 10^{-7}$ vs $\Phi_2 - \Phi_1$ (relative error `3.01e-7`).

---

## 4. Exposing Controls (`verify_p292.py` & `results.json`)

1. **Sector weight sign flip (`+2,+2,-2,-2 -> -2,-2,+2,+2`):** Preserves UV finiteness while reversing the Einstein sign to repulsive antigravity ($M_{\mathrm{red}}^2 = -0.014433\ \mathrm{MeV}^2 < 0$, $G = -2.75685\ \mathrm{MeV}^{-2} < 0$).
2. **Unmatched-field control:** Dropping 1 conformal scalar from one $RD$ copy breaks flat $a_0$ ($-4 + 3 = -1 \ne 0$). Dropping 1 massive Proca from one $RD$ copy breaks both $a_0$ ($-3 \ne 0$) and bulk $C_R$ ($+3 \ne 0$), restoring bulk UV blowup $\int_\epsilon^\infty \frac{dt}{t^2}\Delta K \propto \epsilon^{-3/2}$: direct numerical heat-kernel integration gives $F(\epsilon) = 651.19 \to 20584.25 \to 650923.02$ for $\epsilon = 10^{-2}, 10^{-3}, 10^{-4}$ (ratio `31.6224×/decade` vs exact $10^{3/2} = 31.6228$), whereas the matched four-package integral is $\epsilon$-independent (`0.395088424250`) to `< 1e-11`.
3. **Scalar-only gravity control ($T T'$ without $T_{\mu\nu} T'^{\mu\nu}$):** Because null photons are traceless ($T' = 0$), conformal scalar-only Nordström gravity yields **identically zero** light deflection ($\Delta\phi = -9.8\times 10^{-15}$, Shapiro $= 0$); even the non-relativistic $h_{00}$-only Newtonian metric ($\gamma_{\mathrm{PPN}} = 0$) gives ratio `0.500000` (`-50%` deficit vs GR's $4 G M / b$).
4. **Random non-constant profiles $W(s)$:** Eight diverse profiles (warped + sinusoidal + quadratic, antisymmetric odd, sign-changing cosine, localized Gaussian bumps, and 4 random Fourier profiles) all satisfy $B(p) C(p) > \sinh^2(p L)$ pointwise (`min BC/sinh^2` $\in [1.099, 2.120]$) and $0 < F[W] < 7\zeta(3)/(4 L^2)$ strictly (`F / ceiling` $\in [0.101, 0.688]$).

---

## 5. Machine-Checked Lean 4.37.1 Formalization & Blind `PySR 2.7.3` Law Discovery

### Lean 4.37.1 (`formal/Emergence/TwoFaceInducedGravity.lean`)
Builds cleanly under `lake build` with **zero `sorry`** and **standard axioms only** (`propext`, `Classical.choice`, `Quot.sound` — `33` checked theorem declarations in `Emergence.lean`), formally proving:
- Exact flat-$a_0$ (`spin_package_a0_cancellation`), massive Proca vs Maxwell $C_R$ (`proca_cR_exact`), bulk & single-face $C_R$ (`spin_package_cR_cancellation`), unmatched-field & sign-flip controls;
- Gelfand–Yaglom local-factor cancellation (`gelfand_yaglom_ratio`) and strict positivity of $\ln((AD)/(BC)) = \ln(1 + 1/(BC))$ (`transfer_log_det_pos`);
- Exact discrete Cauchy–Schwarz bound on arbitrary finite positive odd-flip paths (`odd_flip_cauchy_bound`) and monotone integrand ceiling $\ln(1 + 1/(BC)) \le \ln\coth^2(p L)$ (`integrand_universal_upper_bound`);
- Positivity of $M_{\mathrm{ind}}^2$ and $G$ plus ceiling propagation (`induced_gravity_pos_and_ceiling`), sign-flip antigravity (`sign_flip_antigravity`), de Donder equal potentials $\gamma_{\mathrm{PPN}} = 1$ (`de_donder_equal_potentials_gamma_one`), Einstein light-bending factor `2` vs scalar-only `0` (`einstein_light_bending_factor_two_vs_scalar_zero`), and GEM factor `-4` (`gem_lorentz_factor_four`).

### Blind Symbolic Discovery (`discover_p292_pysr.py` & `p292_pysr_results.json`)
Running `PySR 2.7.3` (`SymbolicRegression.jl 2.7.2`) blindly on DOP853 transfer-matrix sweeps with zero analytic target constants supplied:
1. **Flat-slab thickness scaling ($M = 0$, $25$ slabs $S \in [0.4, 3.6]$, $L \in [0.754, 2.435]$):**
   PySR independently discovers `2.1035995 / square(L)` (complexity 4, `loss = 4.16e-15`; best `((2.0487242 / L) / L) * 1.0267851`, $R^2 = 0.9999999999999956$), recovering $c = 2.1035994826$ vs exact $7\zeta(3)/4 = 2.1035995805$ (**relative error `4.66e-8`**!).
2. **Exponential localization suppression ($\ln(F(M)/F(0))$ on the `P282` slab):**
   - Full crossover $M \in [0, 2.5]$: PySR captures the even quadratic onset near $M = 0$ (`-2.492 M^2` at complexity 4, reflecting $F(-M) = F(M)$ symmetry) transitioning smoothly to cubic/crossover fit `M * (0.1060 - M) * (3.8042 - 0.5521 M)` (`RMSE = 1.89e-2`, $R^2 = 0.999984$).
   - Asymptotic localization tail $M \in [1.5, 3.5]$: PySR's complexity-9 rational Pareto law `M / (-0.0975207 - 0.14704274 / M) + 1.4617068` (`loss = 8.92e-5`) yields asymptotic slope $1 / (-0.0975207) = -10.2542$ — matching the exact two-face localization exponent **$-4 S = -10.3194$ to `0.63%`** (strictly distinguishing $-4 M S$ from $-2 M S = -5.1597\,M$!). Its complexity-12 best law `-13.558 M + (M + 7.037) ln(M) + 10.632` achieves `RMSE = 1.39e-3` ($R^2 = 0.99999993$), and the direct $a M + b \ln M + c$ decomposition yields $a = -10.6869$ (`ratio 1.036` to $-4 S$), $b = +4.693$.

---

## 6. Explicit Scope Disclosures & Remaining Debts

1. **Engineered KK spectrum & equal-eigenmass postulate:** The four-package spectrum (`RR/DD` and `RD/DR`) is engineered to achieve exact mode-by-mode $a_0$ and bulk/face $C_R$ cancellation; equal eigenmasses across spins inside each multiplet are postulated here rather than derived from `P290`'s microscopic dynamics.
2. **Auxiliary 4D metric promotion:** Promoting one shared auxiliary 4D metric/tetrad (integrated at fixed volume with diffeomorphism quotient in the leading large-copy matter-determinant regime, where external-only metrics would not propagate) is a clean EFT closure, NOT yet a proof of its microscopic origin from a single embedding displacement.
3. **Planck hierarchy gap (~20–22 orders of magnitude):** By our exact universal bound $M_{\mathrm{red}} \le 11.9340\ \mathrm{MeV}$ per package on the `P282` GeV slab, stronger localization strictly lowers $M_{\mathrm{red}}$ (`0.1201 MeV` at $M_\rho$, `0.0884 MeV` at $M_e$). Reaching empirical $M_{\mathrm{red,obs}} \approx 2.435\times 10^{21}\ \mathrm{MeV}$ requires a distinct UV scale or mechanism.
4. **Higher-curvature & nonlocal corrections:** Long-wavelength leading matter order is established here; higher-curvature counterterms ($R^2, R_{\mu\nu}^2$), interactions, and nonlocal pieces from gapless sectors enter at higher derivative order and remain for follow-up matching.
