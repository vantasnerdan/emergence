# P276 — Pack 1: Electron Anchor, Magnetic Moment ($g \approx 2$), Field Spin ($J = \hbar/2$), Wall Coulomb & Running Coupling, Real-Time 5D Maxwell & 3D Klein–Gordon Waves, and Hydrogen Orbitals

Covers **OpenWave M13 Matrix Rows 2, 5, 6, 20, 23, 29, 30, and 31** directly on the unified `P259` + `P261` + `P272` stereoma mainline.

## 1. Real-Time GPU Wave Verification (Rows 29 & 30, RTX 3070 CuPy)

Pinned in `pack1_gpu_results.json`:
- **Row 29 (EM waves — Maxwell on $Z(y) = \operatorname{sech}^4(y/w)$):** Real-time $(z, y)$ evolution of $u = \sqrt{Z} A_\perp$ under $\partial_t^2 u - \partial_z^2 u - \partial_y^2 u + (4 - 6\operatorname{sech}^2(y/w)) u = 0$:
  - Wall-trapped 4D zero mode ($u_0 = \operatorname{sech}^2(y/w)$): $v_g = 0.99944\,c$, wall energy retention $99.979\%$, exact linear superposition of colliding pulses to $1.60\times 10^{-15}$.
  - First massive KK mode ($u_1 = \operatorname{sech}(y/w)\tanh(y/w)$, $m_1 = \sqrt{3}/w$): $v_g = 0.8669$ vs exact $k_0/\sqrt{k_0^2+3} = 0.8660$.
  - Exposing uniform-bulk mutation ($Z = 1$): leaks into the extra dimension ($55.3\%$ wall fraction, $> 50\%$ peak decay).
- **Row 30 (Quantum wave equation — Klein–Gordon):** Unconstrained 3D nonlinear $S^3$ chiral pion evolution ($64^3$, physical ratio $m_\pi/f_\pi = 1.5105$) across 5 wavenumbers recovers $\omega^2(k) = c^2 k^2 + m_\pi^2$ directly from temporal FFT.

## 2. Electron Anchor, $g \approx 2$, Larmor Response & Belinfante Spin (Rows 2, 5, 6)

- **Row 2 (Common-anchor electron):** Anchoring the `P272` stereoma slab by $f_\pi = 92.4\ \mathrm{MeV}$ fixes $1/d = 88.545\ \mathrm{MeV}$ and places the localized electron at $m_e = 0.51100\ \mathrm{MeV}$ ($M_e = 701.0\ \mathrm{MeV}$), while the **same anchor** independently predicts $m_V = 8.41 f_\pi = 777.08\ \mathrm{MeV}$ (`0.23%` from PDG $\rho$, `0.71%` from $\omega$) and $r_{\mathrm{rms}} = 0.459\ \mathrm{fm}$.
- **Row 5 (Magnetic moment $g \approx 2$):** Exact Gordon/Pauli square $(\boldsymbol{\sigma}\cdot\boldsymbol{\pi})^2 = \boldsymbol{\pi}^2 - e\boldsymbol{\sigma}\cdot\mathbf{B}$ gives tree-level $g = 2$; adding 1-loop Schwinger $a_e = \alpha_{\mathrm{wall}}/(2\pi) = 0.00116141$ (`0.15%` from PDG) gives $g_{\mathrm{1loop}} = 2.0023228$. Verified via 3D static dipole field ($\nabla\cdot\mathbf{B} = 0$, exact $1/r^3$ slope) and DOP853 Larmor precession (exposing $g = 1$ mutation misses by $50\%$).
- **Row 6 (Field-carried spin $J = \hbar/2$):** Direct 3D Cartesian integration of Belinfante–Rosenfeld angular momentum $J_z = \int (\mathbf{x}\times\mathbf{T}_{\mathrm{BR}}^{0\cdot})_z\,d^3x$ on localized Dirac Gaussian wavepackets across $\sigma \in \{1, 2, 4\}$ returns $J_z = 0.50000\,\hbar$ independent of $\sigma$.

## 3. Emergent Wall Coulomb $1/r$, Running Coupling & Hydrogen Orbitals (Rows 20, 23, 31)

- **Rows 20 & 23:** Exact 80-mode Sturm–Liouville spectral Green's function on $Z(y) = \operatorname{sech}^4(y/w)$ proves odd mode $m_1 = \sqrt{3}/w$ decouples at $y = 0$, recovers exact 4D Coulomb power law $r^{-1.0000}$ for $r \in [5w, 50w]$, and gives smooth short-distance 5D wall crossover $\alpha_{\mathrm{eff}}(r)/\alpha_4$ rising for $r \lesssim 2w$, paired with `P261` 1-loop $U(1)$ RG running.
- **Row 31:** Solving the radial Hydrogen eigenproblem + Dirac–Coulomb fine-structure spectrum in the emergent wall potential reproduces $1s, 2s, 2p_{1/2}, 2p_{3/2}, 3s, 3p, 3d$, Lyman-$\alpha$ ($10.204\ \mathrm{eV}$), Balmer-$\alpha$ ($1.890\ \mathrm{eV}$), $2p$ fine structure ($4.53\times 10^{-5}\ \mathrm{eV}$), and sub-$10^{-9}\ \mathrm{eV}$ finite-wall-thickness shifts ($w = 0.452\ \mathrm{fm}$).
