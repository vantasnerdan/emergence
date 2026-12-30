# P282 — Target A+: Bulk-NEC-Exact Unified Stereoma (UV-Capped 6D $\mathrm{AdS}_6$ Soliton Probe)

In `P280`, Route A1 ($a(y) = \cosh(y/w)$ on $[-bw, bw]$) had a finite-norm bulk photon but violated bulk 5D Einstein NEC ($-3\operatorname{sech}^2/w^2 < 0$), whereas Route A2 (the untruncated 6D $\mathrm{AdS}_6$ soliton probe) satisfied exact vacuum 6D Einstein NEC everywhere but had a logarithmically divergent infinite-probe photon norm. **`P282` resolves that debt completely**: truncating the exact vacuum 6D $\mathrm{AdS}_6$ soliton cigar at a finite passive UV cutoff $r \in [r_0, r_{\mathrm{UV}}]$ ($r_{\mathrm{UV}}/r_0 = 10$, proper half-length $S = \frac{2}{5}\operatorname{asinh}\sqrt{(r_{\mathrm{UV}}/r_0)^5 - 1} = 2.57986$) puts **BOTH** the finite-norm Neumann 4D photon AND the Dirichlet emergent pion/meson/baryon tower on **ONE single bulk-NEC-exact metric with zero supplied dielectric $Z$** (incorporating Marvin's exact geometric checks in Fleet `entry_800`).

---

## 1. Exact Smooth Interior Vacuum Bulk & UV Boundary Geometry

The ambient 6D spacetime ($L = r_0 = 1$, $\Lambda_6 = -10$) is the exact vacuum 6D Einstein $\mathrm{AdS}_6$ soliton:
$$ds_6^2 = r^2 \eta_{\mu\nu}dx^\mu dx^\nu + \frac{dr^2}{r^2 f(r)} + r^2 f(r)\,d\theta^2, \qquad f(r) = 1 - r^{-5}, \qquad \theta \sim \theta + \frac{4\pi}{5}.$$
- **Smooth interior bulk NEC:** Direct SymPy Christoffel/Ricci evaluation proves $R_{MN} = -5 g_{MN}$ identically on the smooth interior ($r \in [1, r_{\mathrm{UV}})$), so $R_{MN} k^M k^N = 0$ for every null vector $k^M$ everywhere — **zero bulk NEC violation**.
- **UV cutoff boundary scope (`entry_800`):** On the 5D antipodal diameter probe ($\theta = 0$ and $\theta = 2\pi/5$, proper coordinate $s \in [-S, S]$), the UV cutoff $r = r_{\mathrm{UV}}$ is treated as a **passive probe boundary with fixed Dirichlet/Neumann data** (consistent for a flavor/gauge probe). If promoted to a dynamical 6D gravitating cap with outward normal $n = r\sqrt{f}\,\partial_r$, its extrinsic curvature is $K^\mu_\nu = \sqrt{f}\,\delta^\mu_\nu$ and $K^\theta_\theta = \sqrt{f} + \frac{r f'}{2\sqrt{f}} = \sqrt{f} + \frac{5}{2 r^5 \sqrt{f}} \ne K^\mu_\mu$ (not pure tension; requires anisotropic junction stress if made gravitating).

---

## 2. Proper-Coordinate Single-Metric Unification ($a(s) = \cosh^{2/5}(5s/2)$)

In proper probe distance $s = \frac{2}{5}\operatorname{asinh} u \in [-S, S]$ ($u = \pm\sqrt{r^5 - 1}$), the induced 5D metric is simply:
$$ds_5^2 = a(s)^2 \eta_{\mu\nu}dx^\mu dx^\nu + ds^2, \qquad a(s) = \cosh^{2/5}\!\left(\frac{5s}{2}\right), \qquad s \in [-S, S].$$
For pure 5D Yang–Mills (zero supplied dielectric $Z$!), $W_4(s) \equiv 1$ and $W_5(s) = a(s)^2 = \cosh^{4/5}(5s/2)$:
1. **Finite-norm massless 4D photon (Neumann $\partial_s A_\mu(\pm S) = 0$):** Constant mode $\psi_0 = \mathrm{const}$ with finite bulk norm $2S/g_5^2 = \frac{4}{5}\operatorname{asinh}(u_{\max})/g_5^2$ (`0.0943` at $r_{\mathrm{UV}} = 10$, requiring positive visible-face kinetic matching input $\Delta(1/e_4^2) = 10.8107$ at modest $S = 2.580$; without any face term and single unit-generator $g_5$, $R^2/e_4^2 = \lambda_1 S V$ requires $S \approx 303$, matching `entry_800`). Nonconstant EM modes carry mixed BCs sensitive to the face prescription, kept separate from the ungauged Dirichlet flavor tower.
2. **Emergent pion, meson tower & 5D CS coupling (Dirichlet $A_\mu(\pm S) = 0$):** With $V(S) = \int_0^S a(s)^{-2}\,ds$ ($V(\infty) = \frac{1}{5} B(\frac{2}{5}, \frac{1}{2}) = 0.73582$), solving $-(a^2\psi_n')' = m_n^2 \psi_n$ at $r_{\mathrm{UV}} = 10$ ($S = 2.57986$) gives:
   - **$m_{a_1}/m_\rho = 1.6802$** (`+3.7%` vs PDG `1.59–1.63`, sharper than `P280` Route A1's `1.7756` at $b = 2$!), $m_{\rho'}/m_\rho = 2.3811$,
   - **Universal KSRF sum rule $\sum_V g_n^2/m_n^2 = 1/(3 f_\pi^2)$** (`1.00000` exact) $\implies \mathrm{KSRF\text{-}II} = 1.50126 \ge 3/2$,
   - **Zero-fit derived hadronic constants** (from $N_c = 3$ and PDG $m_\rho/f_\pi = 8.3903$ alone): $\kappa_4 = 0.018927$, $g_\omega^{\mathrm{5D\ CS}} = 8.6884$.

---

## 3. RTX 3070 GPU Verification (`p282_nec_ads6_gpu_results.json`)

1. **NEC-exact 5D Maxwell + $\rho$ waves directly on $a(s) = \cosh^{2/5}(5s/2)$ ($r_{\mathrm{UV}} = 10$, bulk Neumann energy, zero face term):** Exact bulk Maxwell energy drift `2.27e-9` (Neumann photon: mode purity `1.000000`) and `1.42e-9` (Dirichlet $\rho$ on the exact same metric: $v_g = 0.78812$ vs discrete $0.78895$, err `1.06e-3`; discrete $m_{a_1}/m_\rho = 1.67996$).
2. **Unconstrained 3D $80^3$ $B=1, 2$ solitons at `P282`'s NEC-exact derived $(\kappa_4 = 0.018927, g_\omega = 8.6884)$:**
   - **$B=1$:** $E_1 = 14.5180 f_\pi = 1341.5\ \mathrm{MeV}$, $B_1 = 0.99606$, $r_{\mathrm{rms}} = 0.4866\ \mathrm{fm}$.
   - **$B=2$ (deuteron torus):** $E_2 = 27.7954$ vs $2 E_1 = 29.0360$ (classical binding `+4.27%`), $B_2 = 1.99398$, signed-$B^0$ axial $J=M=1, K=0$ Braaten–Carson lab quadrupole **$Q_d = +0.04569\ \mathrm{fm}^2 > 0$**.
