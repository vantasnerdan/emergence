# P286 · Row 22 · Pure $SU(3)_c$ Lattice Confinement & `P309` $V$-Scheme Charmonium

[Verifier](verify_p286_v3.py) · [Results](results.json) · [Proposal](../../proposal.yaml) · [Attempt 0002](../0002/) · [Attempt 0001](../0001/)

This attempt retires the ungrounded dual-superconductor magnetic coupling $g_{\mathrm{dual}} = 2.25$ and arbitrary phenomenological coupling $\alpha_s = 0.36$ used in `L4_matched_spectra` of `attempts/0002/`. The $\mathrm{AdS}_6$ holographic Wilson-loop force asymptote (`L3_force_screening`) in `attempts/0002/` stands as a separate geometric calculation; `attempts/0001/` and `attempts/0002/` remain intact and unmodified.

## 1. Pre-Numeric Symbolic Derivation, Lean Scope & Absolute Benchmarks

Following the repository pre-numeric verification standard, all shared algebraic formulas are derived symbolically in one SymPy block inside [`verify_p286_v3.py`](verify_p286_v3.py):

- **Sommer–Cornell scale identity:** For $V(r) = \sigma r - e/r$ with $r_0^2 V'(r_0) = 1.65 = 33/20$, $r_0^2 \sigma = \frac{33}{20} - e$.
- **1-loop $SU(3)_c$ momentum-space $V$-scheme shift** (Fischler 1977; Billoire 1980): $a_1(n_f) = \frac{31}{9} C_A - \frac{20}{9} T_F n_f = \frac{31}{3} - \frac{10}{9} n_f$ ($31/3,\; 7,\; 53/9,\; 43/9$ at $n_f = 0, 3, 4, 5$), giving $\alpha_V(\mu) = \alpha_{\overline{\mathrm{MS}}}(\mu)[1 + a_1(n_f)\alpha_{\overline{\mathrm{MS}}}(\mu)/(4\pi)] > \alpha_{\overline{\mathrm{MS}}}(\mu)$.
- **2-loop $SU(3)_c$ beta coefficients:** $\beta_0(n_f) = 11 - \frac{2}{3} n_f > 0$, $\beta_1(n_f) = 102 - \frac{38}{3} n_f > 0$ for $n_f \le 8$.

**Formal proof scope ([`formal/Emergence/PureGaugeConfinement.lean`](../../../../formal/Emergence/PureGaugeConfinement.lean)):** `9` source theorems (`16` compiler-audited declarations in `formal/Emergence.lean`, zero `sorry`, `[propext, Classical.choice, Quot.sound]` only) check these conditional algebraic identities, positivity/monotonicity signs, and exact affine recovery for three weighted points with $x_1 \ne x_2$, taking the Coulomb spectrum $E_n = -m_c e^2/(4n^2)$ as algebraic input. Airy numerics, Beneke PS matching, the radial Schrödinger solver, and the lattice fits remain numerical and outside Lean.

**Radial S-wave Schrödinger absolute-normalization benchmarks** for reduced mass $\mu_{\mathrm{red}} = m_c/2$, $-\frac{1}{m_c} u''(r) + (\sigma r - e/r) u(r) = E\, u(r)$:

1. **Pure Coulomb ($\sigma = 0$, $m_c = 1.32\text{ GeV}$, $e = 0.48$):** exact $E_2 - E_1 = \frac{3}{16} m_c e^2 = 57.024\text{ MeV}$; solver gives $57.02168\text{ MeV}$ (relative error $4.06\times 10^{-5}$).
2. **Pure Linear Airy ($e = 0$, $m_c = 1.32\text{ GeV}$, $\sigma = 0.20\text{ GeV}^2$):** exact $E_n = (\sigma^2/m_c)^{1/3}|a_n|$, gap $545.54117\text{ MeV}$; solver gives $545.53877\text{ MeV}$ (relative error $4.41\times 10^{-6}$).
3. **Cornell box & mesh stability:** varying $R_{\max} \in \{40, 80\}\text{ GeV}^{-1}$ shifts the gap by $6.0\times 10^{-6}\text{ MeV}$; doubling $N = 4000 \to 8000$ shifts it by $0.009\text{ MeV}$.

## 2. Track A: Pure $SU(3)_c$ Wilson Lattice Static Potential

The archived receipts in [`lattice_receipts/`](lattice_receipts/) come from an independent FP64 RTX 3070 pure-$SU(3)_c$ Wilson Monte Carlo simulation (Cabibbo–Marinari $SU(2)$ heatbath + 2 microcanonical overrelaxation sweeps per cycle, Philox4x32-10 RNG, polar-projected spatial APE smearing with determinant phase correction) at $\beta \in \{5.85, 6.00, 6.20\}$ on $24^3 \times 48$ ($N = 96$ configurations, $12$ blocks of $8$) and $16^3 \times 32$ ($N = 72$ configurations, $9$ blocks of $8$). `verify_p286_v3.py` checks all 8 SHA-256 digests against [`lattice_receipts/phase1.sha256`](lattice_receipts/phase1.sha256), verifies exported block-jackknife tables (`jackknife_blocks24.json`, `jackknife_blocks16.json`) against the SHA-256-locked means and jackknife SEs to $< 10^{-13}$, and enforces every gauge/unitarity/scramble control (sampled on the first saved field per ensemble):

- Unitarity/determinant error $\le 1.34\times 10^{-15}$; overrelaxation drift $\le 2.23\times 10^{-16}$; gauge invariance drift $= 0.0$; smeared Wilson-loop gauge drift $\le 1.12\times 10^{-16}$.
- Scrambled-link plaquette $|P_{\mathrm{scrambled}}| \le 2.97\times 10^{-4}$ vs physical plaquette $P \in [0.575, 0.614]$.
- Landau-gauge fixing residual $\le 1.00\times 10^{-13}$ with plaquette drift $\le 1.55\times 10^{-12}$.

### Dimensionless Static-Potential Fixed-$L$ $a^2/r_0^2 \to 0$ Intercepts

At each ensemble, $r_0\sqrt{\sigma} = \sqrt{1.65 - e}$ holds identically by the Sommer definition (an internal consistency check, not an independent datum). Refitting $(e_{\mathrm{lat}}, r_0\sqrt{\sigma})$ **jointly** across all three independent chains' block-jackknife samples (propagating fluctuating $x = a^2/r_0^2$) yields:

| Volume | $N$ | $\beta$ span in $r_0\sqrt{\sigma}$ | $a^2/r_0^2 \to 0$ $r_0\sqrt{\sigma}$ (joint JK SE) | $a^2/r_0^2 \to 0$ $e_{\mathrm{lat}}$ (joint JK SE) | $\mathrm{Corr}(e_0, s_0)$ | $\chi^2 / \mathrm{dof}$ |
| --- | ---: | ---: | --- | --- | ---: | ---: |
| $24^3 \times 48$ | 96 | $1.45\%$ | $1.1885 \pm 0.0037$ | $0.2377 \pm 0.0087$ | $-0.99997$ | $2.74 / 1$ |
| $16^3 \times 32$ | 72 | $1.41\%$ | $1.1882 \pm 0.0085$ | $0.2386 \pm 0.0199$ | $-0.99996$ | $1.78 / 1$ |

Two-volume agreement between $16^3$ and $24^3$ is $0.04\sigma$ for both $r_0\sqrt{\sigma}$ and $e_{\mathrm{lat}}$. Across all four fit-window systematic controls (`t_minus`, `t_plus`, `no_correction`, `omit_r2`), the $24^3$ intercept for $r_0\sqrt{\sigma}$ stays in $[1.176, 1.194]$ and $e_{\mathrm{lat}}$ in $[0.225, 0.268]$ (bracketed near the bosonic-string Lüscher value $\pi/12 = 0.2618$). Because physical box size $La$ changes with $\beta$ at fixed site count $L$, these are three-point fixed-$L$ scaling intercepts cross-checked across two volumes, **not** a controlled fixed-physical-volume infinite-volume limit.

### Explicit Scope, Legacy-Scale Diagnostics & Scale-Convention Conversions

1. **Quenched pure $SU(3)_c$:** No dynamical sea quarks enter the Monte Carlo ensembles.
2. **Scalar $0^{++}$ glueball remains unresolved:** On $24^3$, the $t=1\text{–}3$ APE variational intercept ($3.66 \pm 0.54$ in $m/\sqrt{\sigma}$) disagrees with the 4-axis Teper-blocked intercept ($4.84 \pm 0.61$, $\chi^2 = 5.92$), and short-time variational energies do not establish a ground-state plateau. No glueball mass is claimed.
3. **Legacy-scale diagnostics (unused in `0003` charmonium gaps):** The archived `charmonium_gap_over_sqrt_sigma` column, `spatial_fm` box lengths, and pilot Landau-gauge MOM(3 GeV) dressings (`gluon_ghost_dressing.json`: first gauge copy, 3 configurations per ensemble, Gribov and scale uncertainties outside SE, giving legacy-scale $\alpha_T(3\text{ GeV}) \in [0.222, 0.248]$ and spacelike screening estimator $m_{\mathrm{screen}} = D_R(0)^{-1/2} \in [0.282, 0.316]\text{ GeV}$, not a physical timelike pole) all use Phase 1's legacy $\sigma_{\mathrm{legacy}} = 0.18648744\text{ GeV}^2$ conversion and do not enter any `0003` gap calculation.
4. **Scale-convention-dependent MeV conversion (Track A physical-MeV gate left open):** Pure-$SU(3)_c$ gauge theory has no dynamical light hadrons to set an independent non-charmonium scale in fm.
   - At the **fixed** phenomenological convention $r_0 = 0.50\text{ fm}$ (Sommer 1994, `hep-lat/9310022`, Eqs. 2.2–2.4; no independent non-charmonium quenched $SU(3)$ error bar), pairing `24^3` $(e_{\mathrm{lat}}, r_0\sqrt{\sigma})$ with 2-loop Beneke PS $m_c^{\mathrm{PS}}(1\text{ GeV}) = 1.3638\text{ GeV}$ gives **$620.52\text{ MeV}$** ($+15.22\text{ MeV}$ vs PDG 2024 spin-averaged $605.30 \pm 0.25\text{ MeV}$). Because $(e_0, s_0)$ are anti-correlated ($\rho = -0.99997$), the exact joint block-jackknife lattice error is only **$0.60\text{ MeV}$** (coherent fit-window shifts: `t_minus` $+0.05$, `t_plus` $-0.0004$, `no_correction` $-1.83$, `omit_r2` $+0.84\text{ MeV}$; parametric $\alpha_s(M_Z), \overline{m}_c$ via PS: $0.47, 0.68\text{ MeV}$; PS $\mu_f \in [0.5, 1.5]\text{ GeV}$ range $[606.31, 633.45]\text{ MeV}$).
   - Mixed diagnostic cross-checks: pairing quenched $r_0\sqrt{\sigma}$ with **FLAG 2024 $N_f = 2+1$** $r_0 = 0.472(5)\text{ fm}$ (`arXiv:2411.04268` p. 192) gives $668.00\text{ MeV}$ ($+62.71\text{ MeV}$ vs PDG, parametric $\pm 9.14\text{ MeV}$); pairing quenched $e_{\mathrm{lat}}$ with the reproduced PDG 2024 light-meson Regge $\sigma$ below gives $534.03\text{ MeV}$ ($-71.27\text{ MeV}$). Because these mix quenched and unquenched inputs, they do not measure a sea-quark shift.

## 3. Track B: `P309` Running, $V$-Scheme Matching & Zero-Fit Charmonium $2S\text{–}1S$

All QCD inputs are read directly from `P309/attempts/0001/results.json`: $\alpha_s(M_Z) = 0.1180 \pm 0.0009$, $M_Z = 91.1876\text{ GeV}$, $m_b = 4.18\text{ GeV}$, $\overline{m}_c(\overline{m}_c) = 1.273\text{ GeV}$ (with PDG 2024 uncertainty $\pm 0.0046\text{ GeV}$, S. Navas et al., Phys. Rev. D 110, 030001). Two-loop RK4 integration reproduces `P309`'s $\alpha_s(m_\tau) = 0.313307375$ to $< 10^{-9}$.

- **Model scope:** Track B freezes the 1-loop momentum-space $V$-scheme coupling $\alpha_V(\mu)$ (at $\mu = q$) into a non-relativistic static Cornell potential, and scans $\mu$ over $[\mu_0/2, 2\mu_0] = [1.0, 4.0]\text{ GeV}$ around $\mu_0 = 2.0\text{ GeV}$. A coordinate-space 1-loop potential at fixed $\mu$ instead carries $a_1 + 2\beta_0[\ln(\mu r) + \gamma_E]$ (Beneke 1998, `hep-ph/9804241`, §3); radial running, relativistic corrections, and sea/threshold effects remain unquantified.
- **Beneke Potential-Subtracted charm mass** (Beneke 1998 Eq. 21 + Gray–Broadhurst–Grafe–Schilcher 1990 2-loop pole relation, $\alpha_s(\overline{m}_c) = 0.3738$):
  - At $\mu_f = 1.0\text{ GeV}$: $m_c^{\mathrm{PS,2L}} = 1.3638\text{ GeV}$ ($m_c^{\mathrm{PS,1L}} = 1.3163\text{ GeV}$, 1-loop pole $1.4749\text{ GeV}$).
  - Explicit scheme sensitivity across $\mu_f \in \{0.5, 1.0, 1.5\}\text{ GeV}$: $m_c^{\mathrm{PS,2L}} = \{1.4829,\; 1.3638,\; 1.2669\}\text{ GeV}$.
- **Running couplings:**
  - $\mu = 1.0\text{ GeV}$ ($n_f = 3$, $a_1 = 7$): $\alpha_{\overline{\mathrm{MS}}} = 0.4444(146)$, $\alpha_V = 0.5545(219)$, $e_V = \frac{4}{3}\alpha_V = 0.7393$.
  - $\mu = 2.0\text{ GeV}$ ($n_f = 4$, $a_1 = 53/9$): $\alpha_{\overline{\mathrm{MS}}} = 0.2966(61)$, $\alpha_V = 0.3378(78)$, $e_V = 0.4504$.
  - $\mu = 4.0\text{ GeV}$ ($n_f = 4$, $a_1 = 53/9$): $\alpha_{\overline{\mathrm{MS}}} = 0.2269(35)$, $\alpha_V = 0.2510(42)$, $e_V = 0.3347$.
- **Reproduced PDG 2024 light-meson Regge string tension (zero charmonium input):** Direct linear Chew–Frautschi fit $J = \alpha_0 + \alpha' M^2$ to PDG 2024 isovector mesons $\rho(770) = 775.26\text{ MeV}$, $a_2(1320) = 1318.2\text{ MeV}$, $\rho_3(1690) = 1688.8\text{ MeV}$, $a_4(1970) = 1967\text{ MeV}$ gives $\alpha' = 0.9153 \pm 0.0517\text{ GeV}^{-2}$ (half-spread across consecutive pairwise slopes `0.8798`, `0.8973`, `0.9832`), yielding $\sigma_{\mathrm{Regge}} = \frac{1}{2\pi\alpha'} = 0.1739 \pm 0.0098\text{ GeV}^2$ (3-state cross-check $0.1791\text{ GeV}^2$).

### Comparison Against PDG 2024 Spin-Averaged Charmonium $2S\text{–}1S = 605.30 \pm 0.25\text{ MeV}$

PDG 2024 meson summary tables (pp. 140, 142, 160, 161: $\eta_c(1S) = 2984.1(4)$, $J/\psi = 3096.900(6)$, $\eta_c(2S) = 3637.7(9)$, $\psi(2S) = 3686.097(11)\text{ MeV}$) give spin-averaged $2S\text{–}1S = 605.29775 \pm 0.24640\text{ MeV}$. Parametric uncertainties (coherent variation of $\alpha_s(M_Z)$ through both PS mass and potential, $\overline{m}_c(\overline{m}_c)$ through both threshold and PS mass, and $\sigma_{\mathrm{Regge}}$) are reported **separately** from scale ($\mu$) and PS-scheme ($\mu_f$) prescription envelopes:

| Track B String-Tension Source | Central ($\mu=2, \mu_f=1$) | Parametric Error | Scale Envelope $[4, 1]\text{ GeV}$ | PS $\mu_f \in [0.5, 1.5]$ | Combined Envelope (Frozen Gate $\le 100\text{ MeV}$) |
| --- | ---: | ---: | --- | --- | --- |
| **PDG 2024 light-meson Regge** *(primary)* | **582.63 MeV** ($-22.67$) | **$\pm 19.93\text{ MeV}$** ($\sigma$: 19.78, $\alpha_s$: 2.34, $\overline{m}_c$: 0.46) | **$[554.79, 669.11]\text{ MeV}$** ($^{+86.48}_{-27.83}$, half-span 57.16) | $[573.12, 591.52]\text{ MeV}$ (1L: 586.84) | **$[547.10, 671.82]\text{ MeV}$** ($^{+89.19}_{-35.53}$, sym 61.23) — **PASS** |
| Fixed quenched $r_0 = 0.50\text{ fm}$ *(cross-check)* | 671.60 MeV ($+66.30$) | $\pm 2.45\text{ MeV}$ (fixed $r_0$) | $[642.45, 760.79]\text{ MeV}$ | $[659.91, 682.46]\text{ MeV}$ | $[640.10, 761.49]\text{ MeV}$ — cross-sector miss |
| FLAG 2024 $N_f = 2+1$ $r_0 = 0.472(5)\text{ fm}$ *(cross-check)* | 720.39 MeV ($+115.09$) | $\pm 10.01\text{ MeV}$ | $[690.55, 811.05]\text{ MeV}$ | $[707.50, 732.33]\text{ MeV}$ | $[686.37, 812.38]\text{ MeV}$ — cross-sector miss |

At $\mu = 1$ and $4\text{ GeV}$, coherent $\alpha_s(M_Z)$ variation shifts the primary Regge gap by $\pm 9.98\text{ MeV}$ and $\pm 0.90\text{ MeV}$, respectively. The PDG 2024 value $605.30\text{ MeV}$ lies inside both the combined envelope $[547.10, 671.82]\text{ MeV}$ (max asymmetric half-width $89.19 \le 100\text{ MeV}$) and the scale prescription envelope $[554.79, 669.11]\text{ MeV}$ alone; this is a frozen envelope closure check rather than a Gaussian statistical significance.

### Exposing Model Mutation Controls

- Setting $\sigma = 0$ in the Cornell model collapses the $2S\text{–}1S$ gap to $14.45\text{ MeV}$ (Track A) and $51.86\text{ MeV}$ (Track B), testing the model's sensitivity to its linear term.
- Dropping the 1-loop $V$-scheme shift ($a_1 \to 0$, bare $\overline{\mathrm{MS}}$ at $\mu = 2\text{ GeV}$) lowers Track B (Regge) by $-13.66\text{ MeV}$ to $568.97\text{ MeV}$.

Run `verify_p286_v3.py` in the repository environment (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`). The full numeric ledger is recorded in [`results.json`](results.json).
