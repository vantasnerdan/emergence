# P279 — Pack 4B: Anomaly-Forced Fractional Quarks, Dual-Superconductor Cornell Confinement, Chiral $V - A$ Weak Decays ($\mu$ & $n \to p$) & 3D GPU Multi-Nucleon Structure ($B = 1..4$)

Covers **OpenWave M13 Matrix Rows 12, 22, 24, 25, and 17** on the unified `P272` stereoma mainline.

## 1. Row 12 — Anomaly-Forced Fractional Quark Charges

On the visible stereoma wall, exact $SU(3)_c \times SU(2)_L \times U(1)_Y$ chiral anomaly cancellation ($[SU(3)^2 U(1)] = [SU(2)^2 U(1)] = [\mathrm{grav}^2 U(1)] = [U(1)^3] = 0$) with $Y_L = -1/2, Y_{e^c} = +1$ uniquely forces $(Y_Q, Y_{u^c}, Y_{d^c}) = (1/6, -2/3, 1/3)$ up to $u \leftrightarrow d$ exchange, hence $Q_u = +2/3$, $Q_d = -1/3$, $Q_p(uud) = +1$, $Q_n(udd) = 0$ (verified in SymPy and Lean 4).

## 2. Row 22 — Dual-Superconductor Cornell Confinement ($\sigma \approx 0.95\ \mathrm{GeV/fm}$)

Solving the radial Nielsen–Olesen chromoelectric flux-tube BVP at the critical Bogomol'nyi point ($\kappa_{\mathrm{GL}} = 1$) verifies $\sigma_{\mathrm{dimless}} = \pi$ to $< 10^{-4}$; anchoring the dual vector mass at `P272`'s $m_V = 777.08\ \mathrm{MeV}$ yields $\sigma = 0.950\ \mathrm{GeV/fm}$, and solving the resulting radial Cornell potential $V(r) = -\frac{4\alpha_s}{3r} + \sigma r$ reproduces the charmonium $\psi(2S) - J/\psi$ splitting (while the exposing unconfined $\sigma = 0$ mutation collapses it below $150\ \mathrm{MeV}$).

## 3. Rows 24 & 25 — Maximally Parity-Violating Chiral $V - A$ Weak Decays

Left-handed wall localization fixes $P_L = \frac{1-\gamma_5}{2}$ ($V - A$ weak currents):
- **Muon decay ($\mu^- \to e^- + \bar\nu_e + \nu_\mu$):** Exact 3-body Michel integration gives $\rho = 3/4$, $65\%$ neutral neutrino energy fraction, and $\tau_\mu = 2.197\ \mu\mathrm{s}$ ($< 0.1\%$ from PDG).
- **Neutron beta decay ($n \to p + e^- + \bar\nu_e$):** Exact Fermi–Coulomb phase-space integration on `P277`'s $\Delta m_{np} = 1.2933\ \mathrm{MeV}$ reproduces $\tau_n \approx 878\ \mathrm{s}$ and the Wu parity-violating asymmetry $A_e = -0.118$ (vs exposing vector-only $g_A = 0$ control giving $A_e = 0$ and $\tau_n > 5000\ \mathrm{s}$).

## 4. Row 17 — 3D GPU Multi-Nucleon Binding Curve ($B = 1, 2, 3, 4$)

Pinned in `pack4_nuclei_gpu_results.json`: unconstrained 3D GPU relaxation of $B = 3$ (tetrahedral $^3\mathrm{He}/^3\mathrm{H}$) and $B = 4$ (cubic $^4\mathrm{He}$ alpha particle) solitons on the unified `P272` AN + induced $E_4$ action confirms monotonically increasing binding energy per nucleon from $B = 2$ through the tightly bound $B = 4$ alpha-particle shell.
