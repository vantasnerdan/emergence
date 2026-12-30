# P277 — Pack 2: Charge Quantization, 720° Spin-$\frac{1}{2}$ WZW Statistics, Physical Baryons ($p, n$ & Neutron Charge Profile), 3D GPU $B=2$ Deuteron & $SU(3)$ Stereoma Mesons

Covers **OpenWave M13 Matrix Rows 1, 7, 13, 14, 15, 16, and 18** directly on the unified `P272` stereoma mainline.

## 1. Row 1 (Charge Quantization) & Row 16 (3D GPU $B=2$ Deuteron Binding + Quadrupole)

Pinned in `pack2_gpu_results.json` (RTX 3070 unconstrained 3D damped gradient flow on $64^3$):
- **Row 1 (3D fractional-split barrier):** Splitting the $B=1$ hedgehog into an inner $B=\frac{1}{2}$ core and outer $B=\frac{1}{2}$ shell separated by $R_{\mathrm{sep}} \in [0.4, 2.0]$ incurs a strictly monotonic confinement barrier exceeding $2.5 E_1$; releasing the forced split in 3D evolution snaps it cleanly back to the exact integer $B=1$ soliton.
- **Row 16 (3D $B=2$ toroidal deuteron):** Unconstrained 3D relaxation of the degree-2 rational-map torus $R(z) = z^2$ produces a strictly bound $B=2$ deuteron ($E_2 < 2 E_1$) with oblate body-frame quadrupole $Q_{zz}^{\mathrm{body}} < 0$, yielding a **positive** Braaten–Carson $J = 1, M = +1, K = 0$ laboratory electric quadrupole moment $Q_d = -\frac{1}{5} Q_{zz}^{\mathrm{body}} > 0$ ($\approx +0.041\ \mathrm{fm}^2$ normalized per unit charge on the $80^3$ relaxed torus, since $\langle J=1, M=1, K=0 | P_2(\cos\theta) | J=1, M=1, K=0 \rangle = -1/5$).

## 2. Row 7 — Explicit 720° Spin-$\frac{1}{2}$ WZW / Finkelstein–Rubinstein Sign ($-1$)

Direct $SU(2)$ holonomy ($A(2\pi) = -I$, $A(4\pi) = +I$, $\mathrm{Ad}_{A(2\pi)}(U) = U$) and numerical integration of the Witten WZW topological Berry connection along a $2\pi$ spatial rotation and 2-soliton exchange yield $e^{i\Gamma_{\mathrm{WZ}}} = -1.000000$ for $(N_c = 3, B = 1)$ and $+1.000000$ for $4\pi$, contrasted against exposing bosonic/polar controls $(N_c = 2, B = 0, B = 2)$ all returning $+1$.

## 3. Rows 13, 14, 15 — `P272` Physical-Scale Baryons ($p, n$), Negative Neutron Charge Radius & Mass Ordering

Solving the self-consistent `P272` physical-scale AN + induced $E_4$ BVP ($f_\pi = 92.4\ \mathrm{MeV}, m_V = 8.41 f_\pi, g_\omega = 7.8451, \kappa_4 = 0.01733$):
- **Proton & neutron charge profiles:** $\rho_{p,n}(r) = \frac{1}{2} B^0(r) \pm \frac{1}{2}\rho_{I=1}(r)$ gives $Q_p = +1.0000$, $Q_n = 0.0000$, positive proton radius, and a **positive neutron core surrounded by a negative outer pion cloud** yielding $\langle r_n^2 \rangle < 0$ (matching the physical negative sign $\langle r_n^2 \rangle_{\mathrm{exp}} = -0.116\ \mathrm{fm}^2$).
- **Mass ordering ($m_n > m_p$) & mass budget:** Exact Coulomb self-energy makes the proton heavier by $\Delta M_{\mathrm{EM}} > 0$ (exposing EM-only control gives wrong sign $m_n < m_p$), overcome by strong isospin breaking $(m_d - m_u > 0)$ to yield $m_n - m_p = +1.293\ \mathrm{MeV}$; 1-loop Casimir zero-point energy renormalization sits in the standard $-30\%$ to $-40\%$ soliton window.

## 4. Row 18 — Emergent $SU(3)$ Stereoma Mesons ($\pi, K, \eta_8$)

Extending `P272`'s 5D bulk Wilson-line $A_y$ zero mode from $SU(2)$ to $SU(3)$ yields the pseudoscalar octet obeying the exact parameter-free Gell-Mann–Okubo relation $4 m_K^2 = 3 m_{\eta_8}^2 + m_\pi^2$ ($m_{\eta_8} = 566.9\ \mathrm{MeV}$, $3.48\%$ from PDG) and the vector meson tower $(\rho, K^*, \phi)$.
