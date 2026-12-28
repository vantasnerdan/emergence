# P299 (Wave 4D): All-Mode Running Coupling & Real-Space $\alpha_V(r)$, Endpoint Weak Muon Decay & Retarded Memory Kernel, and Neutron $\beta^-$ vs Hydrogen $1S$ Capture & Scalar Response $g_S$

- **Proposal:** `P299` (Attempt `0001`)
- **Fleet Nodes:** `row-23-running-coupling`, `row-24-weak-muon-decay`, `row-25-weak-beta-decay`
- **Analytical Handoff Implemented & Independently Verified:** Marvin `entries 1670–1676`
- **Upstream Backgrounds:** `P282` ($r_{\mathrm{UV}}=10$, $S=2.579843$, $U=413.2469\text{ MeV}$, $Z_{\mathrm{tot}}=2.307461$), `P290` ($M=m_\rho/U=1.876021$, $m_0=0.711804\text{ MeV}$, $m_1=1077.6609\text{ MeV}$), `P289` (re-relaxed $L_5+L_8$ $\Delta_{np}^{\mathrm{LB}}=+0.063628\text{ MeV}$, $\Delta_{np}^{\mathrm{Haar}}=-0.015558\text{ MeV}$), `P283` ($g_A=0.820926$), `P297` ($m_\mu/m_e=206.4809$), `P298` ($\kappa_{4,\mathrm{new}}=0.0289952565$).
- **Oracles & Proofs:**
  - Deterministic Python verification oracle: `proposals/P299-running-coupling-weak-decays/attempts/0001/verify_p299.py` (`11.37 s`, single-thread BLAS, strict RFC-8259 `results.json`).
  - Blind post-numeric symbolic discovery (`PySR 2.7.3`): `discover_p299_pysr.py` $\to$ `p299_pysr_results.json`.
  - Machine-checked Lean 4.37.1 proofs: `formal/Emergence/RunningCouplingWeakDecays.lean` (`22` explicit theorems / `43` checked theorem declarations in `Emergence.lean`, zero `sorry`, zero warnings, standard axioms `[propext, Classical.choice, Quot.sound]` only).

---

## 1. Pillar 1 — `row-23-running-coupling`: All-Mode MOM Beta Function, Exact Orientation Area, and Real-Space $\alpha_V(r)$ (`entries 1673–1675`)

### 1.1 Exact Euclidean Transfer Matrix & Overflow-Free Riccati Log IVP

On the `P282`/`P290` warped 5D interval $s \in [-S, S]$ with even warp factor $a(s) = \cosh^{2/5}(5s/2)$ ($a(\pm S) = 10$, $S = 0.4\,\operatorname{asinh}\sqrt{10^5-1} = 2.579842965$), a minimally coupled unit-charged 5D Dirac fermion with opposite chiral boundary conditions $R(-S)=0$, $L(+S)=0$ obeys the Euclidean transfer ODE
$$T'(s) = H(s) T(s), \qquad T(-S) = I, \qquad H(s) = \begin{pmatrix}-M & t/a(s) \\ t/a(s) & M\end{pmatrix},$$
with $w = x(1-x)$, $q = Q/U$, and $t = q\sqrt{w}$. The Gel'fand–Yaglom determinant ratios are
$$D_M(t) = T_{11}(S), \qquad D_{-M}(t) = T_{22}(S), \qquad D_M(0) = e^{-2MS}, \qquad D_{-M}(0) = e^{+2MS},$$
where $D_{-M}(t) = T_{22}(S)$ follows identically from $\sigma_1 H(M) \sigma_1 = H(-M)$. Because a flat massless photon mode is strictly diagonal in both chiral norms separately ($\int L_n L_m\,ds/a = \int R_n R_m\,ds/a = \delta_{nm}$), the 1-loop momentum-subtracted vacuum polarization is UV-finite in the minimal model and cancels the arbitrary constant face normalization:
$$\Pi_M(Q) \equiv \frac{1}{e^2(0)} - \frac{1}{e^2(Q)} = \frac{1}{2\pi^2} \int_0^1 w \ln\!\left[\frac{D_M(t)}{D_M(0)}\right] dx, \qquad b_M(Q) \equiv -\frac{d(1/\alpha)}{d\ln Q} = 4\pi Q \frac{\partial \Pi_M}{\partial Q}.$$

To evaluate $D_{\pm M}(t)$ and $t\partial_t \ln D_{\pm M}(t)$ cleanly up to $q = 400$ without exponential overflow, we observe that for $t > 0$ column 1 starts at $(1,0)^T$ with $R'(-S) = t/a(-S) > 0$, keeping $L(s), R(s) > 0$ everywhere on $(-S, S]$. Introducing the Riccati ratio $u_1 = R/L$ ($u_1(-S)=0$) and its logarithmic tangent $\dot{u}_1 = t\partial_t u_1$ ($\dot{u}_1(-S)=0$) yields an exact bounded IVP:
$$u_1' = \frac{t}{a}(1 - u_1^2) + 2M u_1, \qquad \ln\!\left[\frac{D_M(t)}{D_M(0)}\right] = \int_{-S}^S \frac{t}{a(s)} u_1(s)\,ds,$$
$$\dot{u}_1' = \frac{t}{a}(1 - u_1^2) + 2\!\left(M - \frac{t}{a}u_1\right)\dot{u}_1, \qquad t\frac{\partial}{\partial t}\ln D_M(t) = \int_{-S}^S \frac{t}{a(s)}(u_1 + \dot{u}_1)\,ds,$$
and identically with $M \to -M$ for $u_2 = L_2/R_2$ ($D_{-M}(t) = T_{22}(S)$).

**Verification Results (`results.json`):**
- **Riccati vs. Direct $2\times 2$ Matrix Tangent ODE** ($\dot{T}' = H\dot{T} + (H - \operatorname{diag} H)T$, zero seed) across $t \in \{0.05, 0.5, 2.0, 5.0\}$: maximum absolute discrepancy `1.998e-12`.
- **Transfer Matrix vs. Explicit 120-Mode Prüfer KK Sum** $b_M(Q) = \sum_{n=0}^{\infty}\frac{2}{3\pi}\Phi(Q/m_n)$ with exact small-$y$ Taylor series ($\Phi(1) = 0.1649072916$) and anchored UV tail: agreement across all 12 test scales $q \in [10^{-4}, 5.0]$ from `1.37e-11` up to `1.32e-6`!
- **Physical Regimes (zero installed thresholds or screening curves):**
  1. Light-mode electron shoulder at $m_0 = 0.711804\text{ MeV}$ ($b_M(m_0) = 0.034994$),
  2. 4D QED plateau at $Q = 41.32\text{ MeV}$ ($q = 0.1$): $b_M = 0.211987$ vs. $2/(3\pi) = 0.212207$ (`0.10%`),
  3. First heavy KK shoulder at $m_1 = 1077.66\text{ MeV}$ ($q = 2.6078$, $b_M = 0.308515$),
  4. Formal 5D Weyl linear limit $b_M(Q) \to \frac{3}{64} q Z_{\mathrm{tot}}$ ($\frac{3}{64} Z_{\mathrm{tot}} = 0.108162$): at $q = 200$, $b_M / (\frac{3}{64} q Z_{\mathrm{tot}}) = 0.999295$.

### 1.2 Exact All-Scale Orientation Area & Large-$q$ Residual (`entry_1674`)

Because $\ln(T_{22}/T_{11}) = 4MS - [\ln(D_M(t)/D_M(0)) - \ln(D_{-M}(t)/D_{-M}(0))]$ satisfies $0 < \ln(T_{22}/T_{11}) \le 4MS$ and vanishes as $t \to \infty$,
$$0 \le \Pi_M(Q) - \Pi_{-M}(Q) = \frac{4MS}{12\pi^2} - \frac{1}{2\pi^2}\int_0^1 w \ln\!\left(\frac{T_{22}(S)}{T_{11}(S)}\right) dx \le \frac{4MS}{12\pi^2} = 0.16345945,$$
$$\int_0^\infty \left[b_M(Q) - b_{-M}(Q)\right] d\ln Q = \frac{4MS}{3\pi} = \mathbf{2.05409206}.$$
In a finite momentum window $[q_{\min}, q_{\max}] = [10^{-5}, 50]$, adding the exact IR/UV endpoint residuals reconstructs the full area:
- Window integral: `1.90754479`, IR tail: `7.152e-7`, UV endpoint residual: `0.14654553`
- **Reconstructed Total:** `2.05409103` vs. exact `2.05409206` (`rel_err = 4.98e-7`).
- Measured bounds: $0.1829 \le \ln(T_{22}/T_{11}) \le 19.359362 = 4MS$.
- Large-$q$ asymptotic residual in $1/e^2$ units: boundary-layer analysis gives $\ln(T_{22}/T_{11}) \sim 2 M a(S)/t$, integrating to $M a(S)/(8\pi q) = 0.746445 / q$. Measured ratios at $q = 100, 200, 400$ are `0.8790`, `0.9371`, `0.9681`, whose Richardson extrapolation gives **`0.99924`** (`< 0.08%` of exact $M a(S)/(8\pi)$!).

### 1.3 Actual Real-Space $\alpha_V(r)$ & Pair-Threshold Length (`entry_1675`)

Fourier transforming the projected flat-photon 1-loop potential $-\alpha_V(r)/r$ gives
$$\frac{d(1/\alpha_V)}{d\ln r} = \frac{4}{\pi}\int_0^1 w \sum_n e^{-m_n r/\sqrt{w}}\,dx.$$
- **Heavy-mode ($n \ge 1$) pair-threshold decay length:** Because $\max_x \sqrt{w} = 1/2$ at $x=1/2$, the spatial exponent is governed by the pair threshold $2 m_1$, giving e-fold length **$\hbar c/(2m_1) = 0.091553\text{ fm}$** — strictly HALF of the single-mode Compton length $\hbar c/m_1 = 0.183107\text{ fm}$!
- Laplace expansion around $x=1/2$ gives the asymptotic tail $\frac{e^{-2m_1 r}}{2\sqrt{\pi m_1 r}}\!\left(1 - \frac{17}{16 m_1 r} + \dots\right)$. At $r = 1.2, 2.4\text{ fm}$, the measured heavy slope matches the leading tail to `0.874, 0.929` and the NLO formula to `1.043, 1.011`, with extracted e-fold length **`0.09198 fm`** (`0.47%` of exact `0.09155 fm`).
- **Short-$r$ 5D Weyl slope:** At $r = 0.005\text{ fm}$, the extended KK sum gives `6.5421` vs. analytic $\frac{3 Z_{\mathrm{tot}}}{32\pi U r} = 6.5760$ (ratio `0.9948`).
- **Real-space orientation area:** $\int_0^\infty [d(1/\alpha_V)/d\ln r|_M - d(1/\alpha_V)/d\ln r|_{-M}]\,d\ln r = \frac{2}{3\pi}\sum_n \ln(m_n(-)/m_n(+))$ evaluates (with P290 Sturm–Liouville $1/N$ tail) to `2.0540988` (`3.29e-6` relative error vs. `4MS/(3 pi)`).
- **Flat-photon vs. tree massive-photon Yukawa separation:** Massive KK photons starting at $m_{\gamma,1} = m_\rho = 775.26\text{ MeV}$ produce source-dependent tree Yukawa potentials $\sum g_{in} g_{jn} e^{-m_{\gamma,n} r}/(4\pi r)$ with decay length $\hbar c/m_\rho = 0.25453\text{ fm}$ ($2.78\times$ longer than heavy-fermion pair running!) that depend on face localization and are explicitly separated from universal flat-photon quantum running.

---

## 2. Pillar 2 — `row-24-weak-muon-decay`: Left-Endpoint Charged Current, Wronskian Residue Identity & Dynamical 3-Body Retarded Memory Kernel (`entries 1670, 1674`)

### 2.1 Exact Wronskian Endpoint Residue Identity & Universality Test

Coupling a boundary charged vector at the left endpoint $R(-S) = 0$ (an explicit boundary interaction hypothesis, NOT a derived electroweak gauge completion) projects to $C_{ji} = b_{\ell j} U_{ji} b_{\nu i}$ with $b_{n,\mathrm{left}} = L_n(-S)/\sqrt{a(-S)}$ and $\int L_n^2\,ds/a = 1$. Evaluating the SAME transfer matrix at timelike zeros $D_M(i\lambda_n) = 0$ ($L' = -ML + \lambda R/a$, $R' = MR - \lambda L/a$, $(L(-S), R(-S)) = (1, 0)$) yields the Wronskian identity $\partial_s(L\partial_\lambda R - R\partial_\lambda L) = -(L^2 + R^2)/a$. Reflection symmetry and $\det T = 1$ force $|R(S)| = 1$ at every root and
$$b_{n,\mathrm{left}}^2 = \frac{2}{a(-S)\,|dD_M(i\lambda)/d\lambda|_{\lambda_n}}.$$

| Mode $n$ | $m_n\ [\text{MeV}]$ | $|R(S)|$ | $b_{n,\mathrm{left}}^2$ (Wronskian) | $b_{n,\mathrm{left}}^2$ (Direct $L^2$) | Rel. Error |
|---:|---:|---:|---:|---:|---:|
| 0 | `0.711804` | `1.0000000003` | `2.75412394` | `2.75412394` | `2.88e-10` |
| 1 | `1077.6609` | `1.0000000001` | `0.00986123` | `0.00986123` | `2.11e-13` |
| 2 | `1658.1412` | `1.0000000001` | `0.01733718` | `0.01733718` | `3.08e-14` |
| 3 | `2212.1350` | `1.0000000000` | `0.02521749` | `0.02521749` | `8.89e-14` |
| 4 | `2759.8536` | `1.0000000001` | `0.03277912` | `0.03277912` | `3.59e-13` |

- Asymptotic tunneling estimate $b_0^2 \approx \lambda_0 e^{2MS}/10 = 2.7541209$ agrees with exact `2.7541239` to `1.1e-6`.
- **Lepton universality control:** With unitary $U_{\mathrm{PMNS}}$ and degenerate $b_\nu = (1,1,1)$, $H_{ee}/H_{\mu\mu} = 1.0000000000000002$. Varying $b_\nu = (1.0, 0.85, 0.60)$ gives $H_{ee}/H_{\mu\mu} = 1.48495$, proving unitarity of $U$ alone does not protect universality when neutrino bulk profiles differ.

### 2.2 Exact Chirality & Exposing Face-Flip / Mirrored Controls

Symbolic 4D Dirac spinor traces (SymPy) for polarized $\mu^- \to e^- \bar\nu_e \nu_\mu$ verify:
- **Left face ($R(-S)=0 \implies 1-\gamma_5$):** exact differential kernel $\propto x^2[(3-2x) - P_\mu(2x-1)\cos\theta]$, integrated asymmetry **$\langle\cos\theta\rangle / P_\mu = -1/9$**.
- **Exposing Control 1 — Right face flip ($L(+S)=0 \implies 1+\gamma_5$):** identical inclusive decay rate ($I_{\mathrm{RH}} - I_{\mathrm{LH}} = 0$), while reversing polarized angular asymmetry identically to **$+1/9$**.
- **Exposing Control 2 — Mirrored two-face coupling (vectorlike):** destroys maximal chirality completely ($\langle\cos\theta\rangle = 0$).

### 2.3 Dynamical 3-Body Retarded Survival Evolution

Using the 3-body continuum spectral density $2\pi J(E) = \frac{G_*^2 H_{ee} H_{\mu\mu}}{192\pi^3} E^5 f(m_e^2/E^2)\Theta(E-m_e)$ ($f(x) = 1 - 8x + 8x^3 - x^4 - 12x^2\ln x$) on a finite band $E/m_\mu \in [0.5, 1.5]$ ($N_E = 600$, $\delta E / m_\mu = 1.67\times 10^{-3}$), we evolve BOTH the exact discretized interaction-picture Schrödinger system (arrowhead Hamiltonian `eigh`) AND the direct Volterra retarded integro-differential equation $\dot{a}(t) = -\int_0^t K(t-\tau)a(\tau)\,d\tau$:
- **Exact unitarity:** $\max |1 - |a(t)|^2 - \sum_k |c_k(t)|^2| = 2.91\times 10^{-14} < 10^{-12}$.
- **Schrödinger vs. Volterra cross-check:** $\max_t |a_{\mathrm{Volterra}}(t) - a_{\mathrm{Schr}}(t)| = 8.17\times 10^{-6}$ over $t \in [0, 120]$.
- **Early quadratic Zeno loss:** $\log(1-|a(t)|^2)$ vs. $\log t$ slope = `1.99993` (vs. `2.0`), amplitude ratio $(1-|a|^2)/(\Omega_Z^2 t^2) = 0.999996$.
- **Intermediate Fermi-Golden-Rule decay ($20 \le m_\mu t \le 120$, $\delta E \ll 1/t \ll \Delta E$):** measured $-\ln|a(t)|^2$ slope `0.9937e-3` vs. exact $2\pi J(m_\mu) = 1.0000\times 10^{-3}$ (`0.63%` finite-$G^2$ self-energy shift); exact $O(G^2)$ $\mathrm{sinc}^2$ slope ratio `0.99935`.
- **Scaled-coupling extrapolation ($G^2 \times \{0.2, 0.5, 1.0, 2.0\}$):** $\Gamma_{\mathrm{meas}}/G^2 \to 0.99934$ as $G^2 \to 0$ (`< 0.07%`!).
- **Honest Tree Benchmarks (physical $G_\mu$ imported, NOT derived $G_\mu$, NOT QED radiatively corrected):**
  - Mixed benchmark ($m_\mu = 105.658\text{ MeV}$, `P290` $m_e = 0.711804\text{ MeV}$): **$\tau_\mu^{\mathrm{tree}} = 2.18814\ \mu\text{s}$** ($f = 0.999637$).
  - `P297` matched-$m_e$ ($m_\mu = 105.512\text{ MeV}$, $m_e = 0.5110\text{ MeV}$): $\tau_\mu^{\mathrm{tree}} = 2.20302\ \mu\text{s}$.
  - `P297` zero-fit ($m_\mu = 146.974\text{ MeV}$, $m_e = 0.7118\text{ MeV}$): $\tau_\mu^{\mathrm{tree}} = 0.42006\ \mu\text{s}$.

---

## 3. Pillar 3 — `row-25-weak-beta-decay`: Kinematic Channel Reversal, Feynman–Hellmann $g_S$, Re-Evaluated Noether $g_A$, and Spin Asymmetry $A_\beta$ (`entries 1671–1672`)

### 3.1 Exact 3-Threshold Kinematic Map & Conditional Hydrogen $1S$ Capture Diagnostic

Auditing $\Delta - m_e$, $\Delta - (m_e - B_H)$, and $-\Delta - m_e$ separately at `P290` $m_e = 0.711804\text{ MeV}$ ($B_H = \frac{1}{2}\alpha^2 \mu_{ep} = 18.938\text{ eV}$):
- **At `P289` LB $\Delta = +0.063628\text{ MeV}$:** free neutron $\beta^-$ phase space is **identically zero** ($\Delta - m_e = -0.648177\text{ MeV} < 0$), while **Hydrogen $1S$ electron capture $p + e^-_{1S} \to n + \nu_e$ is OPEN** by $Q = 0.648158\text{ MeV}$ (`0.648185 MeV` at rounded $\Delta = 0.0636\text{ MeV}$, recoil $E_\nu = 0.647934\text{ MeV}$).
- **At `P289` Haar $\Delta = -0.015558\text{ MeV}$:** Hydrogen capture is also open ($Q = 0.727343\text{ MeV}$), while isolated proton $\beta^+$ remains closed ($-\Delta - m_e = -0.696246\text{ MeV} < 0$).
- **Binding-width gap control ($m_e - B_H < \Delta < m_e$):** both free $\beta^-$ and Hydrogen capture are closed, while bound-state $n \to H(1S) + \bar\nu_e$ is open.

Using $\Gamma_F = \frac{G_\mu^2 R |\psi_{1S}(0)|^2 E_\nu^2}{2\pi} S_F$ ($S_0 = (1+3g_A)^2$, $S_1 = (1-g_A)^2$, prefactor `5.8275e-10 s^-1` at $R = 0.9737^2$, normalization-independent ratio $\Gamma_F/\Gamma_\mu$ verified to `1e-13`):
- **Conditional Diagnostic at `P283` $g_A = 0.8209$ proxy (NOT an observed H lifetime!):** singlet $\tau_{F=0} = 1.431\times 10^8\text{ s}$ (`4.535 yr`), triplet $\tau_{F=1} = 5.351\times 10^{10}\text{ s}$ (`1696 yr`).
- **Conditional Diagnostic at `P298` bare $g_A = 0.9523$:** singlet $\tau_{F=0} = 3.655\text{ yr}$, triplet $\tau_{F=1} = 23{,}927\text{ yr}$ (triplet suppressed $14\times$ as $g_A \to 1$!).
- **Blind spin control ($g_A = 1$):** triplet capture vanishes identically ($\Gamma_{F=1} = 0$, $S_1 = 0$) while singlet has $S_0 = 16$.

### 3.2 Re-Evaluated Noether/PCAC $g_A$ and Independent Feynman–Hellmann Scalar Response $g_S$

Re-solving the hedgehog baryon BVP (both bare and $L_5+L_8$ re-relaxed, Derrick virial `< 8.1e-8`) at `P282` $\kappa_4 = 0.0189270$ and `P298` $\kappa_{4,\mathrm{new}} = 0.0289952565$, and verifying the exact $L_5+L_8$ Noether–PCAC axial Ward identity ($\frac{8\pi}{9}\int r^3[V_0'(F) + \frac{1}{2}Z_0'(F)G]\,dr$ vs. direct $E_2(Z_0)+E_4+\omega$ Noether current) to `< 6e-8`:

| Baryon Action | $E_{\mathrm{tot}}\ [\text{MeV}]$ | $g_A$ (PCAC = Noether) | Rel. Diff. | $A_\beta(g_A)$ |
|---|---:|---:|---:|---:|
| Bare `P282` ($\kappa_4 = 0.018927$) | `1345.30` | `0.820926` | `5.09e-8` | `+0.09730` |
| Bare `P298` ($\kappa_4 = 0.028995$) | `1497.29` | `0.952328` | `5.88e-8` | `+0.02440` |
| Re-relaxed $L_5+L_8$ (`P282` $\kappa_4$) | `1328.25` | `0.818293` | `4.65e-8` | `+0.09850` |
| Re-relaxed $L_5+L_8$ (`P298` $\kappa_4$) | `1479.27` | `0.949836` | `5.43e-8` | `+0.02571` |
| PDG reference ($g_A = 1.2754$) | — | `1.2754` | — | **`-0.11947`** |

Evaluating $g_S = \partial\Delta_{\mathrm{QCD}}/\partial(m_d - m_u) = B_0\,\partial\Delta_{\mathrm{QCD}}/\partial\delta$ directly via the generalized-eigenproblem Feynman–Hellmann derivative $c^\dagger(H' - E N')c/(c^\dagger N c)$ with EM strictly turned off ($e = 0$) and cross-checking against odd mass-spurion reversal ($\delta \to -\delta$):
- **`P282` $\kappa_4$ ($L_5+L_8$, LB):** $\Delta_{\mathrm{QCD}} = 0.915694\text{ MeV}$, $g_S^{\mathrm{model}} = \mathbf{0.356024}$ (`fh_vs_odd_reversal_rel_err = 4.90e-10`).
- **`P298` $\kappa_{4,\mathrm{new}}$ ($L_5+L_8$, LB):** $\Delta_{\mathrm{QCD}} = 0.888816\text{ MeV}$, $g_S^{\mathrm{model}} = \mathbf{0.345574}$ (`fh_vs_odd_reversal_rel_err = 8.34e-10`).
- **Threshold sensitivity:** At fixed original LB EM ($\Delta_{\mathrm{EM}} = -0.85207\text{ MeV}$), raising $g_S$ by just **$\Delta g_S = +0.252005$** (in the $\overline{\mathrm{MS}}(2\text{ GeV})$ convention $\delta m = 2.572\text{ MeV}$) crosses Hydrogen stability!
- **Non-double-counted lattice EFT comparison (`arXiv:1806.09006`, $g_S = 1.022$, $\delta m = 2.572\text{ MeV}$):** Adding only the differential spurion $(g_{S,\mathrm{lat}} - g_{S,\mathrm{model}})\delta m = +1.7129\text{ MeV}$ to $\Delta_{\mathrm{LB}} = +0.0636\text{ MeV}$ yields $\Delta_{\mathrm{total}} = 1.7765\text{ MeV} > m_e$ (matching $g_{S,\mathrm{lat}}\delta m + \Delta_{\mathrm{EM}}$ identically without double-counting) and opens free neutron $\beta^-$.

### 3.3 Allowed Free Neutron $\beta^-$ Threshold Laws & Spin Asymmetry $A_\beta$

For $\Delta > m_e$, $\Gamma_n/\Gamma_\mu = \frac{96 R(1+3g_A^2)}{m_\mu^5 f}\int_{m_e}^\Delta p E (\Delta - E)^2 F_C(E)\,dE$ cancels $G_\mu^2$ identically (`< 1e-18`):
- **Plane-wave control ($F_C = 1$):** At $\epsilon/m_e = 10^{-5}$, exact/asymptotic $\frac{16}{105} m_e\sqrt{2 m_e}\,\epsilon^{7/2}$ ratio = **`1.0000042`**.
- **Point-Coulomb Fermi function ($F_C = \frac{2\pi\eta}{1 - e^{-2\pi\eta}}$, $\eta = \alpha E/p$):** Deep in the Sommerfeld regime ($\epsilon/m_e = 10^{-5} \implies 2\pi\eta \approx 10.25$), exact/asymptotic $\frac{2\pi\alpha}{3} m_e^2\,\epsilon^3$ ratio = **`1.0000055`**.
- **Spin asymmetry $A_\beta = \frac{2g_A(1-g_A)}{1+3g_A^2}$:** Vanishes iff $g_A \in \{0, 1\}$. Because the tree baryon soliton has $g_A < 1$ (`0.8209` at `P282`, rising to `0.9523` at `P298`), it yields a **POSITIVE** $A_\beta$ (`+0.09730` $\to$ `+0.02440`), opposite in sign to experiment (`-0.11947` at $g_A = 1.2754$) even with the exact left-handed lepton current — identifying 1-loop/subleading chiral corrections to push $g_A > 1$ as the clean remaining physics requirement.

---

## 4. Blind Post-Numeric Symbolic Discovery (`PySR 2.7.3` on `conner`)

Executed completely blind to analytic formulas (`discover_p299_pysr.py` $\to$ `p299_pysr_results.json`, `60.2 s` serial deterministic):

| Dataset | Blind PySR Best Expression | Analytic Target | Agreement |
|---|---|---|---|
| **A:** $\Pi_M(q)-\Pi_{-M}(q)$ vs. $q \in [60,400]$ | `(0.163134 * q) / (q + 3.90214)` (c=5: `0.16296 - 0.5929/q`; c=9: `0.16311 - 0.6361/q + 2.414/q^2`) | $\frac{4MS}{12\pi^2} - \frac{M a(S)}{8\pi q} + O(q^{-2}) = 0.16346 - \frac{0.7464}{q}$ | Plateau within `0.20%`; $1/q$ & $+1/q^2$ signs recovered blindly |
| **B:** $\ln[\sqrt{r}\,d(1/\alpha_V^{\mathrm{heavy}})/d\ln r]$ vs. $r \in [0.6,2.2]\text{ fm}$ | `-10.893586 * r - 0.077461/r - 2.219809` | $-\frac{2m_1}{\hbar c} r = -10.92259\,r$ ($L_{\mathrm{pair}} = 0.09155\text{ fm}$) | Slope **`0.27%`** (`L_pair = 0.09180 fm`, ruling out $1/m_1 = 0.1831\text{ fm}$!) + $-c/r$ Laplace correction discovered blindly |
| **C1:** $\ln I_{\mathrm{PW}}$ vs. $\ln(\epsilon/m_e)$ | `3.5001173 * x - 3.2333508` | `3.50000 * x - 3.23456` | Exponent **`3.50012`** (`0.003%`), rel RMSE `2.18e-5` |
| **C2:** $\ln I_{\mathrm{Coul}}$ vs. $\ln(\epsilon/m_e)$ | `-3.000002 * (1.9602364 - x)` = `3.000002 * x - 5.880713` | `3.000000 * x - 5.880739` | Exponent **`3.000002`** (`7e-5%`), rel RMSE `9.42e-7` |

---

## 5. Formal Lean 4.37.1 Verification (`formal/Emergence/RunningCouplingWeakDecays.lean`)

Imported in `formal/Emergence.lean` and audited automatically (`43` checked theorem declarations, `22` explicit theorems, zero `sorry`, zero warnings, standard axioms `[propext, Classical.choice, Quot.sound]` only):
- **Row 23:** `orientation_area_exact_identity`, `orientation_area_pos`, `orientation_window_bounds`, `mode_kernel_bounds`, `mode_kernel_strict_mono`, `pair_threshold_length_half_compton`.
- **Row 24:** `wronskian_endpoint_residue_pos`, `muon_phase_space_endpoints`, `hasDerivAt_muonPhaseSpaceRedDeriv`, `muonPhaseSpaceRedDeriv_neg`, `hasDerivAt_muonPhaseSpace`, `muon_phase_space_strict_anti_and_pos` (exact real-analysis proof that $f(x) = 1 - 8x + 8x^3 - x^4 - 12x^2\ln x$ is strictly decreasing on $(0, 1]$ and strictly positive on $(0, 1)$).
- **Row 25:** `kinematic_h_capture_window`, `kinematic_binding_width_gap`, `kinematic_free_beta_window`, `kinematic_proton_beta_plus_closed`, `capture_triplet_vanishes_iff_one`, `capture_singlet_dominates_triplet`, `capture_spin_average_identity`, `beta_asymmetry_eq_zero_iff`, `beta_asymmetry_pos_of_lt_one`, `beta_asymmetry_neg_of_gt_one`, `weak_rate_ratio_coupling_cancellation`, `eft_scalar_response_no_double_counting`.
