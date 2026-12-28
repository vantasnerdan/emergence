# P299 · Rows 23–25 · Residual envelopes and conditional capture

[Verifier](verify_p299_v2.py) · [Results](results.json) · [Proposal](../../proposal.yaml) · [Original attempt](../0001/)

## 23–24 · What the replay tests

The original transfer comparison is for one charged tower. Across the twelve scales with a 120-mode comparison plus the asymptotic tail the maximum relative discrepancy is $1.3163\times10^{-6}$ rounded upward. For the five endpoint residues it is $2.881\times10^{-10}$. The best cases cited in the original release summary do not bound either sweep. The Lean algebra converts the orientation area between normalizations and checks positivity given the residue formula. The ODE and spectral comparisons remain numerical evidence.

The muon kernel uses the finite band, supplied phase-space shape and reference rate of attempt 0001. The boundary interaction and imported $G_\mu$ remain hypotheses. For diagonalization $H=V\Lambda V^\dagger$ of the 601-state model the new check reconstructs every component of $V e^{-i\Lambda t}V^\dagger e_0$ and uses a compensated norm at 1201 times from 0 to 120. The maximum sampled error is $3.61\times10^{-13}$. Reducing the midpoint amplitudes by 1% defeats an endpoint-only test and triggers the grid check. The evolution tests decay for a specified spectral density. Neither its normalization nor a weak gauge completion follows from the simulation.

## 25 · Thresholds with massive neutrinos

Use P297's conditional masses $m_i$ and weights $w_i=|U_{ei}|^2$, P290's electron pole, and the external proton mass. With $\Delta=m_n-m_p$ and $B=\alpha^2\mu_{ep}/2$, define $q=m_e-B-\Delta$. Capture into species $i$ requires $q>m_i$. Bound neutron decay requires $-q>m_i$. Both close when $|q|\le m_i$ as checked in Lean. Free neutron and proton beta decay require $\Delta-m_e>m_i$ and $-\Delta-m_e>m_i$, respectively. The old three thresholds and powers $7/2$ and $3$ apply in the massless-neutrino approximation. A test with $\Delta-m_e=m_1/2>0$ closes all free neutron channels.

For an allowed capture at rest, $E_i=[q(m_H+m_n)+m_i^2]/(2m_H)$ and $p_i=\sqrt{E_i^2-m_i^2}$. The leading static spin rates retain the original weak inputs and replace the massless phase-space factor by a weighted sum,

$$
\Gamma_F=\frac{G_\mu^2 |V_{ud}|^2 (\alpha\mu_{ep})^3}{2\pi^2}
 S_F \sum_{i:q>m_i}w_i E_i p_i,\qquad
(S_0,S_1)=((1+3g_A)^2,(1-g_A)^2).
$$

These are tree diagnostics with two-body kinematics. They omit recoil corrections to the matrix element and radiative corrections. The shift to close capture at fixed EM and fixed linear spurion response is $(q-\min_i m_i)/(2.572\,\mathrm{MeV})$.

The replay reads the selected P289 splittings at $R=9,L=4$ and verifies both couplings. It recomputes the relaxed $L_5+L_8$ axial response and the scalar derivative for each ordering, checking agreement with the P289 strong term. The old P298 rates that reused P282 kinematics are withdrawn. Representative Laplace–Beltrami results follow.

| Rotor inputs | Electric treatment with operator magnetic term | $\Delta$ (MeV) | $g_A$ | Required $\delta g_S$ | $\Gamma_0$ (s⁻¹) | $\Gamma_1$ (s⁻¹) |
|---|---|---:|---:|---:|---:|---:|
| P282 | squared mean | 0.063628 | 0.818293 | 0.252005 | 6.956e−9 | 1.924e−11 |
| P282 | projected | 0.067276 | 0.818293 | 0.250587 | 6.878e−9 | 1.903e−11 |
| P298 couplings only | squared mean | 0.075112 | 0.949837 | 0.247540 | 8.332e−9 | 1.415e−12 |
| P298 couplings only | projected | 0.078214 | 0.949837 | 0.246334 | 8.252e−9 | 1.401e−12 |

The saved results also cover Haar ordering and the two-mean prescription. Every tested case opens hydrogen capture and closes free neutron decay. Both relaxed axial values yield positive tree $A_\beta$ under the imported allowed-decay formula. The P298 substitution leaves the external-source matching and missing intermediate-state covariance described in P289 open. No universal scalar correction or physical hydrogen lifetime is inferred.
