# P286 · Row 22 · Pure $SU(3)_c$ Lattice Confinement & `P309` $V$-Scheme Charmonium

[Verifier](verify_p286_v3.py) · [Results](results.json) · [Proposal](../../proposal.yaml) · [Attempt 0002](../0002/) · [Attempt 0001](../0001/)

This attempt retires the ungrounded dual-superconductor magnetic coupling $g_{\mathrm{dual}} = 2.25$ and arbitrary phenomenological coupling $\alpha_s = 0.36$ used in `L4_matched_spectra` of `attempts/0002/`. The $\mathrm{AdS}_6$ holographic Wilson-loop force asymptote (`L3_force_screening`) in `attempts/0002/` stands as a separate geometric calculation; `attempts/0001/` and `attempts/0002/` remain intact and unmodified.

## 1. Pre-Numeric Symbolic Derivation & Absolute-Normalization Benchmarks

Following the repository pre-numeric verification standard, all shared formulas are derived symbolically in one SymPy block inside [`verify_p286_v3.py`](verify_p286_v3.py) and machine-checked in [`formal/Emergence/PureGaugeConfinement.lean`](../../../../formal/Emergence/PureGaugeConfinement.lean) (`16` checked declarations, zero `sorry`, `[propext, Classical.choice, Quot.sound]` only):

- **Sommer–Cornell scale identity:** For $V(r) = \sigma r - e/r$ with $r_0^2 V'(r_0) = 1.65 = 33/20$,
  $$r_0^2 \sigma = \frac{33}{20} - e \qquad \text{(`sommer_cornell_iff`)}.$$
- **Exact 1-loop $SU(3)_c$ static-potential $V$-scheme shift** (Fischler 1977; Billoire 1980):
  $$a_1(n_f) = \frac{31}{9} C_A - \frac{20}{9} T_F n_f = \frac{31}{3} - \frac{10}{9} n_f \qquad (a_1 = 31/3,\; 7,\; 53/9,\; 43/9 \text{ at } n_f = 0, 3, 4, 5),$$
  $$\alpha_V(\mu) = \alpha_{\overline{\mathrm{MS}}}(\mu)\!\left(1 + \frac{a_1(n_f)}{4\pi}\alpha_{\overline{\mathrm{MS}}}(\mu)\right) > \alpha_{\overline{\mathrm{MS}}}(\mu) \qquad \text{(`v_scheme_a1_su3_pos`, `v_scheme_strictly_enhances_coupling`)}.$$
- **2-loop $SU(3)_c$ running:** $\beta_0(n_f) = 11 - \frac{2}{3} n_f > 0$, $\beta_1(n_f) = 102 - \frac{38}{3} n_f > 0$ for $n_f \le 8$ (`two_loop_beta_pos`).
- **Radial S-wave Schrödinger absolute-normalization benchmarks** for reduced mass $\mu_{\mathrm{red}} = m_c/2$, $-\frac{1}{m_c} u''(r) + (\sigma r - e/r) u(r) = E\, u(r)$:
  1. **Pure Coulomb ($\sigma = 0$, $m_c = 1.32\text{ GeV}$, $e = 0.48$):** exact $E_2 - E_1 = \frac{3}{16} m_c e^2 = 57.024\text{ MeV}$ (`coulomb_reduced_mass_2s_1s`); solver gives $57.02168\text{ MeV}$ (relative error $4.06\times 10^{-5}$).
  2. **Pure Linear Airy ($e = 0$, $m_c = 1.32\text{ GeV}$, $\sigma = 0.20\text{ GeV}^2$):** exact $E_n = (\sigma^2/m_c)^{1/3}|a_n|$, gap $545.54117\text{ MeV}$; solver gives $545.53877\text{ MeV}$ (relative error $4.41\times 10^{-6}$).
  3. **Cornell box & mesh stability:** varying $R_{\max} \in \{40, 80\}\text{ GeV}^{-1}$ shifts the gap by $6.0\times 10^{-6}\text{ MeV}$; doubling $N = 4000 \to 8000$ shifts it by $0.009\text{ MeV}$.

## 2. Track A: Non-Perturbative Pure $SU(3)_c$ Wilson Lattice Receipts

The archived receipts in [`lattice_receipts/`](lattice_receipts/) come from an independent FP64 RTX 3070 pure-$SU(3)_c$ Wilson Monte Carlo simulation (Cabibbo–Marinari $SU(2)$ heatbath + 2 microcanonical overrelaxation sweeps per cycle, Philox4x32-10 RNG, polar-projected spatial APE smearing with determinant phase correction) at $\beta \in \{5.85, 6.00, 6.20\}$ on $24^3 \times 48$ ($N = 96$ configurations) and $16^3 \times 32$ ($N = 72$ configurations). `verify_p286_v3.py` verifies all 8 SHA-256 digests against [`lattice_receipts/phase1.sha256`](lattice_receipts/phase1.sha256) and checks every gauge, unitarity, overrelaxation, and scrambled-link control:

- Unitarity/determinant error $\le 1.33\times 10^{-15}$; overrelaxation drift $\le 2.22\times 10^{-16}$; gauge invariance drift $= 0.0$; smeared Wilson-loop gauge drift $\le 1.11\times 10^{-16}$.
- Scrambled-link plaquette $|P_{\mathrm{scrambled}}| \le 2.96\times 10^{-4}$ vs physical plaquette $P \in [0.575, 0.614]$.
- Landau-gauge fixing residual $\le 9.994\times 10^{-14}$ with plaquette drift $\le 1.54\times 10^{-12}$.

### Dimensionless Static-Potential $a^2/r_0^2 \to 0$ Intercept (Zero `P286/0002` Inputs)

Each ensemble satisfies the exact Sommer relation $r_0\sqrt{\sigma} = \sqrt{1.65 - e}$ to machine precision (`< 1e-12`). Weighted linear-in-$a^2/r_0^2$ three-point intercepts (`1` dof; `weighted_continuum_intercept_exact`, `weighted_continuum_det_pos`) yield:

| Volume | $N$ | $\beta$ span in $r_0\sqrt{\sigma}$ | $a^2/r_0^2 \to 0$ $r_0\sqrt{\sigma}$ | $a^2/r_0^2 \to 0$ $e_{\mathrm{lat}}$ | $\chi^2 / \mathrm{dof}$ |
| --- | ---: | ---: | --- | --- | ---: |
| $24^3 \times 48$ | 96 | $1.45\%$ | $1.1885 \pm 0.0035$ | $0.2377 \pm 0.0082$ | $2.74 / 1$ |
| $16^3 \times 32$ | 72 | $1.41\%$ | $1.1882 \pm 0.0080$ | $0.2386 \pm 0.0188$ | $1.78 / 1$ |

Finite-volume agreement between $16^3$ and $24^3$ is $0.04\sigma$ for $r_0\sqrt{\sigma}$ and $0.05\sigma$ for $e_{\mathrm{lat}}$. Across all four fit-window systematic controls (`t_minus`, `t_plus`, `no_correction`, `omit_r2`), the $24^3$ intercept for $r_0\sqrt{\sigma}$ stays in $[1.176, 1.194]$ and $e_{\mathrm{lat}}$ in $[0.225, 0.268]$ (bracketed near the bosonic-string Lüscher value $\pi/12 = 0.2618$). Because physical box size $La$ varies with $\beta$ at fixed site count $L$, these are three-point fixed-$L$ scaling intercepts cross-checked across two volumes, not a controlled fixed-physical-volume infinite-volume limit.

*(Note: Astra's `observables24.json` also carries a diagnostic column `charmonium_gap_over_sqrt_sigma` computed with legacy `P286/0002` scale values; `verify_p286_v3.py` does **not** use that column for any `0003` physical prediction.)*

### Explicit Scope & Limitations of the Lattice Receipts

1. **Quenched pure $SU(3)_c$:** There are no dynamical sea quarks in the Monte Carlo ensembles.
2. **Scalar $0^{++}$ glueball remains unresolved:** On $24^3$, the $t=1\text{–}3$ APE variational intercept ($3.66 \pm 0.54$ in $m/\sqrt{\sigma}$) disagrees with the 4-axis Teper-blocked intercept ($4.84 \pm 0.61$, $\chi^2 = 5.92$), and short-time variational estimates do not establish a ground-state plateau. No glueball mass is claimed.
3. **Landau-gauge screening estimator only:** Pilot 3-configuration MOM(3 GeV) dressings on $24^3$ give $\alpha_T(3\text{ GeV}) \in [0.222, 0.248]$ and $m_{\mathrm{screen}} = D_R(0)^{-1/2} \in [0.282, 0.316]\text{ GeV}$. This is a spacelike Euclidean screening scale, **not** a physical timelike pole mass.

## 3. Track B (`P309` Running) & Zero-Fit Charmonium $2S\text{–}1S$ Closure

All perturbative inputs are read directly from `P309/attempts/0001/results.json`: $\alpha_s(M_Z) = 0.1180 \pm 0.0009$, $M_Z = 91.1876\text{ GeV}$, $m_b = 4.18\text{ GeV}$, $\overline{m}_c(\overline{m}_c) = 1.273 \pm 0.005\text{ GeV}$. Two-loop RK4 integration reproduces `P309`'s $\alpha_s(m_\tau) = 0.313307375$ to $< 10^{-9}$.

- **Charm-mass scheme conversion (Beneke 1998 Potential-Subtracted mass at $\mu_f = 1.0\text{ GeV}$):**
  At $\alpha_s(\overline{m}_c) = 0.3738$, $\overline{m}_c(\overline{m}_c) = 1.273\text{ GeV}$ converts to $m_c^{\mathrm{PS,1L}} = 1.3163\text{ GeV}$ and $m_c^{\mathrm{PS,2L}} = 1.3638\text{ GeV}$ (vs 1-loop pole $1.4749\text{ GeV}$). We adopt $m_c^{\mathrm{PS}}(1\text{ GeV}) = 1.3638 \pm 0.070\text{ GeV}$, where $\pm 0.070\text{ GeV}$ conservatively brackets the 1-loop-to-2-loop shift ($0.047\text{ GeV}$), $\mu_f$ sensitivity, and $\delta\overline{m}_c = 0.005\text{ GeV}$.
- **Fixed scale rule ($\mu_0 = 2.0\text{ GeV}$, varied over $[\mu_0/2, 2\mu_0] = [1.0, 4.0]\text{ GeV}$):**
  - $\mu = 1.0\text{ GeV}$ ($n_f = 3$, $a_1 = 7$): $\alpha_{\overline{\mathrm{MS}}} = 0.4444(146)$, $\alpha_V = 0.5545(219)$, $e_V = \frac{4}{3}\alpha_V = 0.7393$.
  - $\mu = 2.0\text{ GeV}$ ($n_f = 4$, $a_1 = 53/9$): $\alpha_{\overline{\mathrm{MS}}} = 0.2966(61)$, $\alpha_V = 0.3378(78)$, $e_V = 0.4504$.
  - $\mu = 4.0\text{ GeV}$ ($n_f = 4$, $a_1 = 53/9$): $\alpha_{\overline{\mathrm{MS}}} = 0.2269(35)$, $\alpha_V = 0.2510(42)$, $e_V = 0.3347$.
- **Independent non-charmonium string-tension sources (zero charmonium fitting):**
  1. **Quenched Sommer ($r_0 = 0.500(10)\text{ fm}$, Sommer 1994) + Astra $24^3$ $r_0\sqrt{\sigma}$:** $\sigma = 0.2200 \pm 0.0089\text{ GeV}^2$ ($\sqrt{\sigma} = 0.4691\text{ GeV}$) — sector-matched to quenched Track A.
  2. **Light-meson Regge slope ($\alpha' = 0.88(5)\text{ GeV}^{-2}$, $\rho/a_2/\rho_3$ trajectory):** $\sigma = 1/(2\pi\alpha') = 0.1809 \pm 0.0103\text{ GeV}^2$ ($\sqrt{\sigma} = 0.4253\text{ GeV}$) — sector-matched to unquenched $n_f = 3,4$ Track B.
  3. **FLAG 2024 $N_f = 2+1+1$ Sommer ($r_0 = 0.472(5)\text{ fm}$ from $f_\pi/\Omega$) + Astra $24^3$ $r_0\sqrt{\sigma}$:** $\sigma = 0.2469 \pm 0.0054\text{ GeV}^2$ ($\sqrt{\sigma} = 0.4969\text{ GeV}$) — reported transparently as a mixed quenched-$r_0$/unquenched-scale cross-check.

### Comparison Against PDG 2024 Spin-Averaged Charmonium $2S\text{–}1S = 605.35 \pm 0.25\text{ MeV}$

| Track & String-Tension Source | $2S\text{–}1S$ (MeV) | Uncertainty (MeV) | $\Delta$ vs PDG | Gate ($\le 1\sigma$ & $\le 100\text{ MeV}$) |
| --- | ---: | ---: | ---: | :---: |
| **Track A (pure-$SU(3)_c$ lattice $e_{\mathrm{lat}}$) + Quenched Sommer** *(matched)* | **620.52** | **$\pm 18.42$** | **+15.17 ($0.82\sigma$)** | **PASS** |
| Track A + Light-meson Regge *(quenched $e$ / unquenched $\sigma$)* | 547.56 | $\pm 21.34$ | $-57.78$ ($2.71\sigma$) | cross-sector miss |
| Track A + FLAG $r_0 = 0.472\text{ fm}$ *(mixed scale)* | 668.00 | $\pm 13.59$ | $+62.66$ ($4.61\sigma$) | cross-sector miss |
| **Track B (`P309` $V$-scheme) + Light-meson Regge** *(matched)* | **596.56** | **$\pm 61.37$ ($^{+89.53}_{-35.34}$)** | **$-8.79$ ($0.14\sigma$)** | **PASS (sym & asym)** |
| Track B + Quenched Sommer *(unquenched $e_V$ / quenched $\sigma$)* | 671.60 | $\pm 61.93$ ($^{+91.05}_{-34.41}$) | $+66.25$ ($1.07\sigma$) | cross-sector miss |
| Track B + FLAG $r_0 = 0.472\text{ fm}$ *(mixed scale)* | 720.39 | $\pm 61.63$ ($^{+91.58}_{-32.53}$) | $+115.04$ ($1.87\sigma$) | cross-sector miss |

Both sector-matched pairings clear the pre-registered $1\sigma$ and $\le 100\text{ MeV}$ half-width gates with zero parameters fitted to charmonium, while the cross-sector rows expose the physical $\sim 15\text{–}20\%$ quenched-vs-unquenched string-tension and Coulomb shift honestly.

### Exposing Mutation Controls

- Setting $\sigma = 0$ collapses the $2S\text{–}1S$ gap to $14.45\text{ MeV}$ (Track A) and $51.86\text{ MeV}$ (Track B), confirming that linear confinement drives $\sim 90\%$ of the observed splitting.
- Dropping the 1-loop $V$-scheme shift ($a_1 \to 0$, bare $\overline{\mathrm{MS}}$ at $\mu = 2\text{ GeV}$) lowers Track B (Regge) by $-13.75\text{ MeV}$ to $582.81\text{ MeV}$.

Run `verify_p286_v3.py` in the repository environment (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`). The full numeric ledger is recorded in [`results.json`](results.json).
