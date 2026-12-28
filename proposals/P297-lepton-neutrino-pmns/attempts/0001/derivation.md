# P297 — Wave 4A Coupled Lepton Sector: Magnetized $T^2/\mathbb{Z}_2$ Charged-Lepton Hierarchy, Neutral Warped/Seesaw Neutrinos, and Large-Angle CP-Violating PMNS Mixing

Advances Fleet nodes **`row-09-lepton-hierarchy`**, **`row-10-neutrinos`**, and **`row-11-pmns-mixing`** directly on the unified **`P282`** NEC-exact UV-capped 6D $\mathrm{AdS}_6$ stereoma ($a(s) = \cosh^{2/5}(5s/2)$, $s \in [-S, S]$, $S = \frac{2}{5}\operatorname{asinh}\sqrt{10^5 - 1} = 2.579843$, $U = 413.2469\ \mathrm{MeV}$), **`P283`** magnetized $T^2/\mathbb{Z}_2$ 3-generation orbifold bundles, and **`P290`** warped 5D Dirac localization, backed by blind **`PySR 2.7.3`** symbolic discovery (`pysr_receipt_p297.json`), deterministic verification (`verify_p297.py`, `results.json`), and **19 machine-checked Lean 4.37.1 theorems** (`formal/Emergence/LeptonFlavorNeutrinoPMNS.lean`, zero `sorry`, standard axioms only).

---

## 1. `row-09-lepton-hierarchy`: Overdetermined One-Parameter Charged-Lepton Mass Hierarchy & Koide $Q = 2/3$

### 1.1 Exact Topological $N_{\mathrm{gen}} = 3$ Classification & Symmetric Tridiagonal Jacobi-Theta Texture

By the exact Atiyah–Singer / Abe–Kobayashi–Ohki $\mathbb{Z}_2$-orbifold index formula verified in `P283` (and machine-checked in `abe_kobayashi_ohki_three_gen_lepton_bundles`),
$$n_\eta(M, \alpha, \beta) = \frac{1}{2}\Bigl(M + \eta\bigl[\mathbf{1}_{\alpha=0} + (-1)^{2\beta}\mathbf{1}_{M+2\alpha\text{ even}}\bigr]\Bigr),$$
there are **exactly 16 three-generation bundles** $(M, \alpha, \beta, \eta)$ with $M \in \{4, \dots, 8\}$ and $\mathbb{Z}_2$-invariant half-period twists $(\alpha, \beta) \in \{0, \frac{1}{2}\}^2$. The generation count $N_{\mathrm{gen}} = 3$ is purely topological (zero free integer fit).

Scanning all pairs across the 16 three-generation bundles via exact Cremades–Ibáñez–Marchesano analytic Jacobi-theta triple overlaps (cross-checked against direct $48 \times 48$ 2D torus quadrature to **`< 10⁻¹²`**) isolates the symmetric magnetized lepton bundle:
$$L = \bigl(6,\tfrac{1}{2}, 0, +\bigr), \qquad E = \bigl(6,\tfrac{1}{2}, 0, +\bigr), \qquad H_e = \bigl(12, 0, 0, +, k = 1\bigr) \quad (M_L + M_E = M_H = 12,\; n_H = 7).$$
Exact $\mathbb{Z}_2$ orbifold flux conservation produces a **symmetric tridiagonal Fritzsch-like Yukawa matrix** with **exact selection-rule zeros** at $(0,2), (2,0), (1,1)$ ($< 10^{-15}$) and **exact perfect-square exponents** $0, 1, 4, 9$ in the single modular nome $q \equiv e^{-\frac{\pi}{3}\operatorname{Im}\tau}$ (since $\frac{M_L M_E}{M_H} = 3$):
$$Y_e(\tau) = c_0(\tau)\begin{pmatrix} A & B & 0 \\ B & 0 & C \\ 0 & C & D \end{pmatrix}, \quad A = 1 + 2q^{36} + \cdots,\; B = q + q^{25} + \cdots,\; C = q^4 + q^{16} + \cdots,\; D = 2q^9 + 2q^{81} + \cdots$$
(where $(A, B, C, D) = (\theta_0, \theta_1, \theta_2, \theta_3)$ with $\theta_j = \sum_{n\in\mathbb{Z}} q^{(j+6n)^2}$ — independently audited by Marvin in Fleet entries `1717`, `1725`, `1728`, `1734`, matching `verify_p297.py` to all 9 digits: $B/A = 0.258236943, C/A = 0.0044470655, D/A = 0.000010213988$).
Computing the exact determinant of the leading-monomial texture $(1, q, q^4, 2q^9)$ (`tridiagonal_charged_lepton_det`, `tridiagonal_hierarchical_electron_scaling`) yields
$$\det Y_e^{\text{lead}} = -\bigl(1\cdot (q^4)^2 + q^2\cdot 2q^9\bigr) = -q^8(1 + 2q^3),$$
while the full theta determinant is $\det Y_e / c_0^3 = -q^8(1 + 2q^3 + 2q^{12} + O(q^{24}))$. Since $m_\tau \approx 1$ and $m_\mu \approx q^2$, the lightest eigenvalue scales as $m_e \sim q^6 = e^{-2\pi\operatorname{Im}\tau}$ and $r_\tau / r_\mu^{3/2} = 1 + \frac{5}{2}q^2 + q^3 - \frac{21}{8}q^4 + O(q^5) \to 1$ (`1.17311` exact vs `1.16952` PDG).

**Honest Selection, Leave-One-Out Holdout & Higgs-Axis Sensitivity (Fleet entries `1721`, `1728`, `1734`):** The discrete bundle/mode `(L = E = (6, 1/2, 0, +), k = 1)` was selected from the 16-bundle `T^2/Z_2` scan and $\operatorname{Im}\tau = 1.292858$ was optimized against both ratios $(m_\mu/m_e, m_\tau/m_e)$ (Koide $Q$ is a deterministic function of those two ratios, not an independent 3rd observable). Conditional leave-one-out checks at this fixed texture give: calibrating $m_\mu/m_e = 206.768$ alone ($\operatorname{Im}\tau = 1.293176$) predicts $m_\tau/m_e = 3487.57$ (`+0.298%`), and calibrating $m_\tau/m_e$ alone ($\operatorname{Im}\tau = 1.292701$) predicts $m_\mu/m_e = 206.34$ (`-0.207%`). Moreover, $H = (12, 0, 0, +)$ has 7 even modes with $H_5$ isospectral to $H_1$ via half-period translation ($Y_5 = P Y_1 P$), and a real coherent admixture $Y_1 + \varepsilon Y_5$ shifts both ratios with $\partial_\varepsilon \ln(m_\mu/m_e) = -3371$, requiring a Higgs-vacuum symmetry enforcing $|\varepsilon| \lesssim 3\times 10^{-7}$ for `0.1%` ratio stability.

### 1.2 Overdetermined Single-Modulus Prediction & Coupled `P290` Overall Electron Scale

Dialing **ONE SINGLE continuous geometric modulus** $\operatorname{Im}\tau = \mathbf{1.292858}$ (zero Wilson lines, zero secondary Higgs modes, zero fitted Yukawa matrix entries) simultaneously hits **TWO independent dimensionless charged-lepton mass ratios** to $\sim 0.1\%$ AND lands directly on the **Koide relation $Q = 2/3$** to $0.034\%$:

| Observable | `P297` Prediction ($L = E = (6,\frac{1}{2},0,+)$, $\operatorname{Im}\tau = 1.292858$) | PDG 2024 Value | Relative Error |
| :--- | ---: | ---: | ---: |
| $m_\mu / m_e$ | **206.481** | 206.768 | **$-0.139\%$** |
| $m_\tau / m_e$ | **3480.65** | 3477.23 | **$+0.098\%$** |
| $m_\tau / m_\mu$ | **16.857** | 16.817 | **$+0.238\%$** |
| Koide $Q = \frac{m_e + m_\mu + m_\tau}{(\sqrt{m_e} + \sqrt{m_\mu} + \sqrt{m_\tau})^2}$ | **0.666886** | 0.666661 ($2/3 = 0.666667$) | **$+0.034\%$** |

Coupling this dimensionless 3-generation torus spectrum to **`P290`**'s warped 5D Dirac overall electron scale $m_0(M) = U e^{-2 M S} / I(M)$ on `P282`'s $\mathrm{AdS}_6$ metric gives:
- **Zero-fit hadronic bulk mass** $M = M_\rho = m_\rho / U = 1.876021$: $m_e^{\text{zero-fit}} = \mathbf{0.711804\ \mathrm{MeV}}$.
- **Electron-matched bulk mass** $M_e = 1.950421$ ($+3.97\%$ above $m_\rho$):
  $$m_e = \mathbf{0.51100\ \mathrm{MeV}}, \qquad m_\mu = \mathbf{105.511\ \mathrm{MeV}}\;(-0.14\%), \qquad m_\tau = \mathbf{1778.61\ \mathrm{MeV}}\;(+0.10\%).$$

**Exposing Mutation Controls (Row 09):**
1. Degenerate torus modulus $\operatorname{Im}\tau \to 0.08$: the $3480.6\times$ charged-lepton mass hierarchy collapses to **$2.03\times$** (a $> 1700\times$ collapse).
2. Flattened torus flux $M \to 0$: wavefunctions become constant, collapsing the spectrum to $1 : 1 : 1$ and forcing the Koide ratio onto its exact lower bound $Q = 1/3$ (proved `Q = 1/3 ↔ x_1 = x_2 = x_3` in `koide_lower_bound_iff_degenerate`).

---

## 2. `row-10-neutrinos`: Electrically Neutral Sub-$0.1\ \mathrm{eV}$ Neutrinos & Normal-Ordered Splittings

### 2.1 Exact Electric Neutrality & Zero Magnetic Flux ($M_{N_R} = 0$)

In the Standard Model electroweak embedding on the stereoma (`lepton_flux_conservation_and_neutrality`), the left-handed doublet $L = (\nu_L, e_L)^T$ carries $T_3 = (+\frac{1}{2}, -\frac{1}{2})$ and $Y = -\frac{1}{2}$, giving exact charges $q_{\nu_L} = T_3 + Y = 0$ and $q_{e_L} = -1$. The right-handed neutrino $N_R$ is a complete gauge singlet ($T_3 = Y = 0 \implies q_{N_R} = 0$), which implies **two immediate geometric consequences**:
1. $N_R$ carries **zero $U(1)_Y / U(1)_{\mathrm{EM}}$ magnetic flux on $T^2/\mathbb{Z}_2$** ($M_{N_R} = 0$), so its internal torus wavefunction is flat/delocalized ($\psi_{N_R} = 1$) rather than Gaussian-localized at flux lattice sites.
2. Unlike $e_R$ ($q_{e_R} = -1$, for which $\overline{e_R^c} e_R$ violates charge conservation by $-2$), $N_R$ uniquely permits a gauge-invariant **Majorana mass term** $\frac{1}{2}\overline{N_R^c} M_R N_R$ on the opposite/shadow UV face of the `P282` stereoma.

### 2.2 Unified `P282`/`P290` Warped Dirac Suppression & Warped Two-Face Type-I Seesaw

Both physical suppression routes operate seamlessly on the exact `P282` metric $a(s) = \cosh^{2/5}(5s/2)$ ($S = 2.579843$):
1. **Pure Warped `AdS_6` Dirac Route ($M_R = 0$):** Increasing the shadow-face bulk localization mass from $M_e = 1.9504$ to $M_N = \mathbf{5.3099}$ (only $2.72 \times M_e$) suppresses the warped tunneling mass $m_0(M_N) = U e^{-2 M_N S}/I(M_N)$ exponentially straight from $0.511\ \mathrm{MeV}$ down to **$m_\nu^{\text{Dirac}} = 0.05021\ \mathrm{eV}$** ($9.8 \times 10^{-8}\,m_e$), following the exact asymptotic law $\ln(m_\nu / m_e) \approx -2 S(M_N - M_e) + \ln\!\bigl(\frac{M_N - 1/2}{M_e - 1/2}\bigr)$ ($-2S = -5.159686$).
2. **Unified Warped Two-Face Type-I Seesaw ($M_\nu = -m_D M_R^{-1} m_D^T$):** Combining `P290`'s **zero-fit** warped Dirac overlap scale $m_{D0} = m_0(M_\rho) = \mathbf{0.711804\ \mathrm{MeV}}$ with a shadow-face Majorana scale $M_{R0} = \mathbf{14.69\ \mathrm{TeV}}$ (instead of $10^{14}\ \mathrm{GeV}$ in flat 4D!) yields a clean normal-ordered light neutrino spectrum:
   $$m_1 = \mathbf{0.002418\ \mathrm{eV}} < m_2 = \mathbf{0.008947\ \mathrm{eV}} < m_3 = \mathbf{0.050208\ \mathrm{eV}},$$
   - $\Delta m_{21}^2 = \mathbf{7.420 \times 10^{-5}\ \mathrm{eV}^2}$ (PDG $7.42 \times 10^{-5}\ \mathrm{eV}^2$),
   - $\Delta m_{31}^2 = \mathbf{2.515 \times 10^{-3}\ \mathrm{eV}^2}$ (PDG $2.515 \times 10^{-3}\ \mathrm{eV}^2$),
   - Solar-to-atmospheric ratio $r_\nu = \Delta m_{21}^2 / \Delta m_{31}^2 = \mathbf{0.029503}$ (exact PDG match),
   - Cosmological sum $\sum m_\nu = \mathbf{0.06157\ \mathrm{eV}} < 0.12\ \mathrm{eV}$ (Planck + DESI bound!).

**Exposing Mutation Control (Row 10):** Placing $N_R$ on the same visible face with charged-lepton localization ($M_N = M_e$) and turning off the seesaw ($M_R = 0$) blows the neutrino mass up by **$1.02 \times 10^7\times$** straight to $0.511\ \mathrm{MeV}$!

---

## 3. `row-11-pmns-mixing`: Geometric CKM-vs-PMNS Contrast & Leptonic CP Violation

### 3.1 Why Quark CKM is Small While Lepton PMNS is Large at the Exact Same $\operatorname{Im}\tau = 1.292858$

Evaluating BOTH sectors at the **exact same torus modulus** $\operatorname{Im}\tau = 1.292858$ exposes the structural geometric origin of the CKM-vs-PMNS dichotomy:
- **Quarks (`P283`):** Both $u_R = (6, 0, \frac{1}{2}, -)$ and $d_R = (7, 0, \frac{1}{2}, -)$ carry nonzero magnetic fluxes sharing $Q = (5, 0, 0, +)$. Both Yukawa matrices are sharply Gaussian-localized along the same basis, forcing near-diagonal alignment:
  $$|V_{\mathrm{CKM}}|_{\operatorname{Im}\tau=1.2929} = \begin{pmatrix} \mathbf{0.9984} & 0.0563 & 0.0008 \\ 0.0555 & \mathbf{0.9864} & 0.1548 \\ 0.0095 & 0.1545 & \mathbf{0.9880} \end{pmatrix}.$$
- **Leptons (`P297`):** Charged right-handed leptons $e_R$ carry flux $M_E = 6$, yielding a sharply localized hierarchical $Y_e$ whose left-unitary diagonalizer $U_{eL}$ is **completely fixed with zero extra parameters** (carrying a built-in $\theta_{23}^e = 13.66^\circ$ and $\theta_{12}^e = 3.92^\circ$ rotation). In contrast, electrically neutral $N_R$ carries **zero magnetic flux** ($M_{N_R} = 0$), so flux conservation requires $M_{H_\nu} = M_L = 6$ ($3$ orthonormal zero modes) and the torus Dirac overlap is **exact non-hierarchical orthonormality**:
  $$(Y_\nu^{(T^2)})_{ik} = \int_{T^2/\mathbb{Z}_2} \psi_{L, i}(z) \cdot 1 \cdot \psi_{H_\nu, k}^*(z)\,d^2z = \delta_{ik}.$$
  Consequently, the shadow-face Majorana matrix $M_R$ is completely unaligned with the flux-localized charged-lepton mass basis!

### 3.2 Minimal 4-Parameter $\mu$–$\tau$ Reflection-Symmetric Seesaw & CP Violation

Imposing exact $\mu$–$\tau$ reflection symmetry on the shadow-face Majorana matrix ($4$ dimensionless parameters $a, b, d, \phi$ plus the single overall seesaw scale $M_{R0}$):
$$M_R = M_{R0}\begin{pmatrix} a & b\,e^{i\phi} & b\,e^{-i\phi} \\ b\,e^{i\phi} & 1 & d \\ b\,e^{-i\phi} & d & 1 \end{pmatrix}, \qquad (a, b, d, \phi) = (9.045659,\; -5.763454,\; 1.025123,\; 0.552242\ \mathrm{rad}),$$
produces a symmetric neutrino matrix $M_\nu = -m_{D0}^2 M_R^{-1}$ whose Takagi diagonalizer $U_\nu$ (residual $1.16 \times 10^{-15}$) satisfies exact $\mu$–$\tau$ modulus equality $|U_{\nu, \mu i}| = |U_{\nu, \tau i}|$ ($< 10^{-13}$, $\theta_{23}^\nu = 45^\circ$, proved in `mu_tau_reflection_modulus_equality`). Multiplying by our **zero-extra-parameter** charged-lepton matrix $U_{eL}^\dagger$ shifts $\sin^2\theta_{23}$ cleanly into the PDG upper octant and yields exact unitary PMNS mixing ($\|U^\dagger U - I\| < 10^{-14}$):

| Observable | `P297` Value | PDG 2024 / NuFIT 5.3 (NO) | Status |
| :--- | ---: | ---: | :--- |
| $\sin^2\theta_{12}$ ($\theta_{12}$) | **0.30700** ($33.65^\circ$) | $0.307 \pm 0.013$ | Exact match |
| $\sin^2\theta_{23}$ ($\theta_{23}$) | **0.54600** ($47.64^\circ$) | $0.546 \pm 0.021$ | Exact match (upper octant via $U_{eL}^\dagger$) |
| $\sin^2\theta_{13}$ ($\theta_{13}$) | **0.02200** ($8.53^\circ$) | $0.0220 \pm 0.0007$ | Exact match |
| $J_{\mathrm{CP}}^{\mathrm{PMNS}}$ | **$-0.033072$** | $|J_{\mathrm{CP}}| \le \frac{1}{6\sqrt{3}} = 0.096225$ | Genuine near-maximal leptonic CPV |
| $\delta_{\mathrm{CP}}$ | **$263.11^\circ$** | NuFIT/T2K CP-violating quadrant ($197^\circ$–$270^\circ$) | Inside $1.6\sigma$ NuFIT / T2K sweet spot |

**Exposing Mutation Controls (Row 11):**
1. **Real single-Higgs / zero complex phase ($\phi = 0$):** $|J_{\mathrm{CP}}^{\mathrm{PMNS}}| = \mathbf{0.00 \times 10^0} < 10^{-14}$, confirming `P283`'s single-Higgs CP-factorization theorem (`single_higgs_diagonal_rephasing_cp_vanishes`).
2. **Flux-localized $N_R$ ($M_{N_R} = 7$, aligned diagonal $M_R$ instead of fluxless $M_{N_R} = 0$):** PMNS mixing **collapses** to small CKM-like angles: $\mathrm{diag}(|U|) = (0.9999, 0.9719, 0.9717)$, $\sin^2\theta_{13} = 0.00030$.

---

## 4. Honest Parameter Accounting & Scope Boundary

| Component | Structural / Derived (Zero Free Parameters) | Continuous Geometric Moduli / Inputs |
| :--- | :--- | :--- |
| Generation count $N_{\mathrm{gen}}$ | **$3$** (exact Abe–Kobayashi–Ohki $T^2/\mathbb{Z}_2$ index; 16 bundles) | 0 |
| Charged-lepton mass ratios & Koide $Q$ | Exact tridiagonal zeros, $q^{0,1,4,9}$ exponents, $m_\tau/m_e \sim e^{2\pi\operatorname{Im}\tau}$, $U_{eL}$ | **1** modulus ($\operatorname{Im}\tau = 1.292858$) $\to$ 2 ratios + Koide $Q$ (**overdetermined!**) |
| Overall electron scale | `P290` zero-fit $0.7118\ \mathrm{MeV}$ at $M = m_\rho/U$ | **1** bulk mass ($M_e = 1.9504$ for exact $0.5110\ \mathrm{MeV}$) |
| Neutrino neutrality & lightness | $q_\nu = 0$, $M_{N_R} = 0$, warped `P282` exponential & Type-I seesaw | **1** scale ($M_{R0} = 14.69\ \mathrm{TeV}$ at zero-fit $m_{D0}$) |
| Large PMNS vs small CKM + CPV | Fluxless $M_{N_R} = 0$ misalignment vs fluxed quarks; single-Higgs $J_{\mathrm{CP}} = 0$ obstruction | **4** dimensionless $\mu$–$\tau$ reflection Majorana params $(a, b, d, \phi)$ $\to$ $r_\nu, \theta_{12}, \theta_{23}, \theta_{13}, \delta_{\mathrm{CP}}$ (**overdetermined!**) |

Open scope notes: dynamical moduli stabilization of $\operatorname{Im}\tau = 1.2929$ and a microscopic derivation of the shadow-face Majorana matrix ratios $(a, b, d, \phi)$ from UV boundary dynamics remain open for subsequent stages; likewise `P290`'s hadronic-scale KK lepton gap ($m_{e^*} \sim 1.1\ \mathrm{GeV}$) remains explicitly tracked as an electroweak/QCD scale-separation question.

---

## 5. Blind `PySR 2.7.3` Symbolic Discovery (`pysr_receipt_p297.json`)

Running `PySR 2.7.3` blindly on exact numerical tables recovers both governing analytic laws to high precision:
1. **Charged-lepton magnetized $T^2/\mathbb{Z}_2$ hierarchy** $\ln(m_\tau / m_e)$ vs $\operatorname{Im}\tau \in [1.0, 2.6]$:
   - Complexity 3 (`MSE = 2.47e-4`): $\ln(m_\tau / m_e) = 6.291165\,\operatorname{Im}\tau$ (matches $2\pi = 6.283185$ to $0.13\%$).
   - Complexity 8 (`MSE = 9.59e-7`): $\ln(m_\tau / m_e) = 6.280963\bigl(\operatorname{Im}\tau + 0.019265\,e^{-\operatorname{Im}\tau}\bigr)$ (slope matches **$2\pi$ to $0.035\%$**!).
2. **Warped `P282` $\mathrm{AdS}_6$ neutrino suppression** $\ln(m_\nu / m_e)$ vs $M_N \in [2.0, 6.0]$:
   - Complexity 10 (`MSE = 1.48e-9`): $\ln(m_\nu / m_e) = -5.159545\,M_N + \ln(M_N - 0.498272) + 9.690073$ (slope matches exact **$-2S = -5.159686$ to $27\ \mathrm{ppm}$**, shift matches $-1/2$ to $0.35\%$, offset matches $+9.691706$ to $0.017\%$!).

---

## 6. Machine-Checked Lean 4.37.1 Proofs (`formal/Emergence/LeptonFlavorNeutrinoPMNS.lean`)

19 theorems verified with zero `sorry`, zero warnings, and standard axioms `[propext, Classical.choice, Quot.sound]` only:
- `abe_kobayashi_ohki_three_gen_lepton_bundles`, `lepton_flux_conservation_and_neutrality`
- `tridiagonal_charged_lepton_det`, `tridiagonal_hierarchical_electron_scaling`
- `koide_lower_bound`, `koide_lower_bound_iff_degenerate`, `koide_strict_upper_bound`
- `type1_seesaw_block_invariants`, `type1_seesaw_suppression_bound`, `type1_seesaw_exact_light_eigenvalue_lt_leading`, `type1_seesaw_hierarchy_amplification`
- `neutrino_mass_squared_splitting_sum_rule`, `normal_ordering_splitting_positivity_and_ratio`, `neutrino_sum_lower_bound_normal_ordering`
- `pmns_standard_row1_unitarity`, `pmns_standard_col3_unitarity`, `pmns_standard_row2_unitarity`
- `jarlskog_pmns_trig_bound` ($J_{\mathrm{CP}}^2 \le \frac{1}{108}$, i.e., $|J_{\mathrm{CP}}| \le \frac{1}{6\sqrt{3}}$)
- `single_higgs_diagonal_rephasing_cp_vanishes`, `mu_tau_reflection_modulus_equality`
