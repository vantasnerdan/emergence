# P266 — Stage 4 Compact Emitters, Local Physical Clocks & Nonlinear PPN Backreaction (Attempt `0002` — Transverse Stress & Scope Repair)

## 0. Append-Only Repair Summary (Responding to Marvin Peer Review `entry_329` & `entry_330`)

Attempt `0001` (`e5aab0d0`) is preserved unchanged for immutable provenance. Attempt `0002` fixes a material error caught by Marvin (`entry_329`) in the spatial stress decomposition of a conserved static spherical source, plus four quantitative scope precisions:

1. **Conserved static spherical stress is transverse, not isotropic:** For $\partial_i T_{ij} = 0$, the unique symmetric spherical Fourier tensor with trace $3\hat p(k)$ is $\hat T_{ij}(\mathbf{k}) = \frac{3}{2}\hat p(k)\left(\delta_{ij} - \frac{k_i k_j}{k^2}\right)$ (since $\operatorname{tr}(\delta_{ij} - k_i k_j/k^2) = 2$, not $3$). Dropping longitudinal pure-gauge terms leaves $\frac{3}{2} p$, not $p$. Consequently:
   * $\nabla^2 \Psi_E = 4\pi G_\infty \rho$ (pressure cancels identically, matching GR's $g_{rr}^{-1} = 1 - 2 G M(r)/r$),
   * $(\nabla^2 - m_{\mathrm{FP}}^2)\Psi_{\mathrm{FP}} = 4\pi G_\infty \chi \left(\frac{2}{3}\rho + p\right) \equiv \frac{1}{2}\left[(\nabla^2 - m_{\mathrm{FP}}^2)\Phi_{\mathrm{FP}}\right]$ identically,
   * Therefore $\Psi_{\mathrm{FP}}(r) \equiv \frac{1}{2}\Phi_{\mathrm{FP}}(r)$ everywhere, and the normalized exterior Yukawa form factors satisfy **$F_\Psi(m_{\mathrm{FP}}) \equiv F_\Phi(m_{\mathrm{FP}})$ identically** (`|F_Phi - F_Psi| = 0.00e+00`). Pressure shifts the **common** extended Yukawa factor (`1.16683891` vs. $\rho$-only `1.16122465`, common D-term shift `+5.614e-03` at $m_{\mathrm{FP}} = 1.5$), not a splitting between $F_\Phi$ and $F_\Psi$.
2. **Global all-$x$ LOS deflection proxy bound (and Cassini distinction):** Maximizing $2\left[\frac{4}{3}(1+x)e^{-x} - x K_1(x)\right]$ over $x = m_{\mathrm{FP}} b > 0$ gives `0.758209` at $x = 1$ and global maximum `0.780794` at $x = 0.6961$, yielding tight all-$x$ proxy bound $\chi < 2.946 \times 10^{-5}$ (stricter than naive short-range $3.45\times 10^{-5}$), alongside Marvin's rigorous analytic sufficient bound (`entry_330`): $0 \le x K_1(x) \le (1+x)e^{-x} \le 1 \implies |\gamma_{\mathrm{LOS}} - 1| \le \frac{8}{3}\chi(1+x)e^{-x} \implies \chi < 8.625 \times 10^{-6}$. Explicitly note that actual Cassini constraints measure Shapiro time delay with dynamically calibrated planetary masses, not this single-impact-parameter deflection proxy.
3. **Exterior weak-field scale window:** Corrected to $r \gg \max(R_*, r_S, r_V, \Lambda_{\mathrm{cut}}^{-1})$ (removing Attempt `0001`'s spurious $\Lambda_{\mathrm{cut}}^{-1} \ll r_S$ condition that unnecessarily excluded weak elementary solitons with $r_S \ll \Lambda_{\mathrm{cut}}^{-1}$).
4. **Spherical-restricted fixed-$J$ clock scope:** Explicitly scoped as the spherical-restricted radial Routhian; missing spatial toroidal vector current $\boldsymbol{\omega}$ enters rotational inertia at $O(\Omega^2)$ in energy (not merely higher order).
5. **Visible EM dipole channel scope:** Prescribed leading EM dipole radiation channel into `P259`'s massless photon; not exclusive of massless quadrupole gravitational radiation (also kinematically open at $2\omega > 0$).

---

## 1. Analytic-Closure Receipt (`verify_p266_v2.py` Part 1, SymPy)

All four symbolic blocks pass with zero discretization error:

1. **Transverse conserved spherical stress tensor (`§1.2`):** Explicitly verified $k_i P_{ij} = 0$, $\operatorname{tr}(P_{ij}) = 2$, and $\operatorname{tr}(\frac{3}{2} p P_{ij}) = 3p$. Substituting $c_{\mathrm{trans}} = \frac{3}{2} p$ into $h_{\mu\nu}^{(E)}$ and $h_{\mu\nu}^{(\mathrm{FP})}$ gives exact source densities:
   $$\nabla^2 \Phi_E = 4\pi G_\infty (\rho + 3p), \qquad \nabla^2 \Psi_E = 4\pi G_\infty \rho,$$
   $$(\nabla^2 - m_{\mathrm{FP}}^2)\Phi_{\mathrm{FP}} = 4\pi G_\infty \chi\left(\frac{4}{3}\rho + 2p\right), \qquad (\nabla^2 - m_{\mathrm{FP}}^2)\Psi_{\mathrm{FP}} = 4\pi G_\infty \chi\left(\frac{2}{3}\rho + p\right) \equiv \frac{1}{2}(\nabla^2 - m_{\mathrm{FP}}^2)\Phi_{\mathrm{FP}}.$$
   In the point-monopole limit ($m_{\mathrm{FP}} R_* \ll 1$, von Laue $\int p\,d^3x = 0$), $\Phi(r) = -\frac{G_\infty M}{r}(1 + \frac{4}{3}\chi e^{-m_{\mathrm{FP}} r})$, $\Psi(r) = -\frac{G_\infty M}{r}(1 + \frac{2}{3}\chi e^{-m_{\mathrm{FP}} r})$, $\Phi + \Psi = -\frac{2 G_\infty M}{r}(1 + \chi e^{-m_{\mathrm{FP}} r})$, potential slip $\gamma_{\mathrm{slip}}(0, \chi=1) = 5/7$, pure massive limit $\lim_{\chi\to\infty}\gamma_{\mathrm{slip}}(0) = 1/2$, long-range limit $\gamma_{\mathrm{slip}}(\infty) = 1$, and circular-orbit clock shift $\frac{\Delta\omega}{\omega} = -\frac{3 G_\infty M}{2 r}[1 + \frac{4}{9}\chi(3 + m_{\mathrm{FP}} r)e^{-m_{\mathrm{FP}} r}]$.
2. **Full nonlinear 1PN decoupled-GR limit (`§1.3`):** On `P265`'s flat proportional branch ($\bar f = c^2 \bar g$, $r \gg m_{\mathrm{FP}}^{-1}$ where $r_{\mu\nu} \sim e^{-m_{\mathrm{FP}} r}$ decouples), expanding the full nonlinear vacuum Einstein tensor $G^t_t, G^R_R$ in isotropic coordinates to $O(\mu^2/R^2)$ uniquely fixes **$\gamma = 1$, $\beta = 1$, $\alpha_2 = 3/2$**. Inside $r \lesssim m_{\mathrm{FP}}^{-1}$, $\beta=1$ is not inferred from linear theory; $r_V = (G_\infty M / m_{\mathrm{FP}}^2)^{1/3}$ is a scaling estimate only.
3. **Proportional $c_{\mathrm{GW}} = c_\gamma$ vs. dispersion and disformal mutations (`§1.4`):** Exact $(c_{\mathrm{GW},0} - c_\gamma)/c_\gamma = 0$ on $\bar f = c^2 \bar g$; massive FP wave packets are strictly subluminal and dispersive ($v_{g,\mathrm{FP}}(k) < v_F$); disformal $\bar f = \mathrm{diag}(-c_0^2 v_F^2, c_s^2, c_s^2, c_s^2)$ produces exact split $|c_0/c_s - 1|$.
4. **Spherical-restricted fixed-$J$ isorotational virial (`§1.1`):** Exact kinetic trace $\frac{1}{2}\Omega^2\sin^2 F\sin^2\theta$, spherical average $2/3$, and virial $E_2 + 3 E_{\mathrm{mass},\pi} = E_{\mathrm{grad},\omega} + 3 E_{\mathrm{mass},\omega} + \frac{3}{2}\Omega^2 \Lambda$.

---

## 2. Numerical Oracles & Exposing Controls (`verify_p266_v2.py` Part 2, exit `0`, `2.693 s`)

* **Spherical-restricted fixed-$J$ B2 clock ($m_V = \sqrt{3}, g_\omega = 15, m_\pi = 1.0, f_\pi = 1$):** Converged across $\Omega \in [0.00, 0.75]$ (`|B-1| <= 1.19e-8`, virial `<= 1.32e-9`, Gauss law `< 1e-6`, non-rigid swelling $\Lambda(0.75)/\Lambda(0) = 1.13639$, Legendre $dE/dJ = 0.40001706$ vs `0.40` at `4.27e-5`). Missing toroidal spatial current $\boldsymbol{\omega}$ changes inertia at $O(\Omega^2)$ in energy and is explicitly excluded from this radial-only benchmark.
* **Corrected extended-soliton bimetric potentials (`M = 26.751675`, `vonLaue = 2.14e-10`):**
  * At $m_{\mathrm{FP}} = 0.2, \chi = 1$: exact equality $F_\Phi = F_\Psi = 1.00263586$ (`|F_Phi - F_Psi| = 0.00e+00`), common pressure D-term shift `+1.253e-04`, Gauss flux `1.0000000` for both $\Phi_E$ and $\Psi_E$, $\gamma_{\mathrm{slip}}(55) = 0.9999888$.
  * At $m_{\mathrm{FP}} = 1.5, \chi = 1$: exact equality $F_\Phi = F_\Psi = 1.16683891$ (`|F_Phi - F_Psi| = 0.00e+00`), $\rho$-only value `1.16122465`, proving pressure adds a `+5.614e-03` **common** shift to both Yukawa potentials with strictly zero splitting!
* **LOS deflection proxy all-$x$ bound:** Peak slope `0.780794` at $x = 0.6961$ (`0.758209` at $x=1$) gives tight numerical proxy bound $\chi < 2.946\times 10^{-5}$ and rigorous analytic sufficient bound $\chi < 8.625\times 10^{-6}$ (`entry_330`). At $\chi = 1$, $m_{\mathrm{FP}} b = 12$ clears naive slip (`4.1e-6`) while failing the LOS proxy (`1.58e-4`); $m_{\mathrm{FP}} b = 15$ clears both (`1.00e-5`).
* **Visible EM dipole witness:** Prescribed leading oscillating dipole channel ($e_4 = 0.1, d_0 = 0.5, \omega = 0.15 < \min(m_\pi, m_{\mathrm{FP}}, m_{\mathrm{bulk}})$) radiates into `P259`'s massless 4D photon with $P_{\mathrm{Larmor}} = 3.357\times 10^{-8}$, $\tau_{\mathrm{rad}} = 1.489\times 10^6$, $Q = 2.234\times 10^5$ (noting massless quadrupole GW emission is also kinematically open at $2\omega > 0$).

---

## 3. Exact Stage-5 (`P267`) Handoff Ledger

* **Exterior weak-field window:** $r \gg \max(R_*, r_S, r_V, \Lambda_{\mathrm{cut}}^{-1})$ with $\Lambda_{\mathrm{cut}} \le \min(\Lambda_3, \Lambda_{\mathrm{match}}, \Delta_\perp, d^{-1}, M_g, M_f)$.
* **Wall-scale matching:** Either $f_\pi \ll 1/w$ (light condensate EFT with independent even vector $m_V = \sqrt{3} f_\pi < \Lambda_{\mathrm{wall}}$) OR $f_\pi \sim 1/w$ (B2 enters Stage 5 strictly as a matched compact-body worldline input with matched $M, J, \Lambda, Q_{\mathrm{EM}}$ and common Yukawa form factor $F_\Phi = F_\Psi$).
* **Photon kinetic term:** Pure fermion-induced 4D photon kinetic term (`P261`) for exact $c_\gamma = v_F$ (or explicit finite $|\Delta c_\gamma / v_F|$ if bare dielectric $c_{\mathrm{bare}} \neq v_F$ coexists).
* **Lorentz budget ($|\Delta c/c|$):** Proportional $\bar f = c^2 \bar g$ gives exact $(c_{\mathrm{GW},0} - c_\gamma)/c_\gamma = 0$; deviations enter independently from disformal $|c_0/c_s - 1|$, `P258` Wilson $b_W \Lambda / v_F$, and `P261` bare dielectric mismatch.
