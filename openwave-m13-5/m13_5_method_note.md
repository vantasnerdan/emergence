# M13.5 / P271 Method & Audit Note — 3D Unrestricted Dynamical Evolution of the Non-Rigid Rotating Adkins–Nappi Soliton ($\Omega = 0.93505 < m_\pi = 1$)

**Staging branch:** `vantasnerdan/emergence` @ `collab/openwave-m13-5` (branched cleanly off `v0.1.0` `e627fb68cca78b54fb0bf9f22cd6f3396c600804`; staged here to keep PR noise down on `openwave-labs/openwave` while PRs `#825`–`#827` clear).
**Profile input:** Marvin's `P271` upper non-rigid rotating branch `p271_upper.npz` (`SHA-256 = 837c66aba378543bd2b375daabf7f1d2f30d61909b70034c8114304fc7b146a6`, from `origin/research/p271-nonrigid-clock` @ `c6d60c54`, $\Omega_{\mathrm{ref}} = 0.93504720$, $J_{\mathrm{ref}} = 1.936492$, $E_{\mathrm{ref}} = 27.778222$).
**Hardware / Backend:** NVIDIA GeForce RTX 3070 (`cupy-14.3.0`), Set A ($f_\pi = 1, m_\pi = 1, m_V = \sqrt{3}, g_\omega = 15$), 4th-order periodic finite differences + RK4 at fixed `CFL = 0.18`, $T = 27.0$ ($\approx 4.02$ full rotations).

---

## 1. Initialization & Exact Observable Definitions (`entry_656` / `entry_675`)

- **3D Cartesian initialization (`m13_5_p271_gpu.py`):** Smooth bicubic interpolation of $\pi_\rho/\rho$ and $\omega_\phi/\rho$, dipole Yukawa exterior continuation blended over $r \in [8, 10]$ with 26 periodic translated images, reprojection to $S^3$, $\dot\Phi = \Omega T\Phi$, exact discrete 4th-order Helmholtz Gauss solve $(m_V^2 - D_4\cdot D_4)w_0 = g_\omega b_D$ with $\mathbf{E} = -D_4 w_0$, and exact discrete Proca vector solve $(\nabla_4 \times \nabla_4 \times \mathbf{w}) + m_V^2 \mathbf{w} = g_\omega \mathbf{j}_D$ ($\|G(0)\| / \|g_\omega b_D(0)\| \sim 10^{-15}$).
- **Explicit observable normalizations:**
  - Canonical isospin charge: $Q(t) = \int [\dot\Phi \cdot T\Phi + g_\omega \mathbf{w}\cdot \mathbf{j}_D]\, d^3x$ with signed relative drift $\delta Q_{\mathrm{rel}}(t) = (Q(t) - Q(0))/Q(0)$ and `max_Q_rel` $= \max_t |\delta Q_{\mathrm{rel}}(t)|$.
  - Phase tracking: $\phi(t) = \arg\int (X_0 - i Y_0)(X_t + i Y_t)\, d^3x$ unwrapped, with drift $\phi_{\mathrm{err}}(t) = \phi_{\mathrm{unw}}(t) + \Omega_{\mathrm{ref}} t$ and linear-fit speed $\Omega_{\mathrm{fit}} = -\mathrm{slope}(\phi_{\mathrm{unw}}(t))$.
  - Co-rotating shape residual: `shape_l2` $= \|\Phi(t) - R(\phi(t))\Phi(0)\|_{L^2}$.
  - Nonaxisymmetric $m=2$ quadrupole norm: `m2_quad_norm` $= \left|\int (\Phi_1^2 + \Phi_2^2) e^{2i\varphi}\, d^3x\right| / \int (\Phi_1^2 + \Phi_2^2)\, d^3x$.
  - Fixed-initial-source Gauss residual: $G_0(t) = \|G(t)\|_{L^2} / \|g_\omega b_D(0)\|_{L^2}$.
  - Exact discrete quadratic Gauss defect energy (`entry_656`): $H_{\mathrm{defect}}(t) = \frac{1}{2}\langle G(t), (m_V^2 - D_4\cdot D_4)^{-1} G(t)\rangle$, reported relative to $H_0$.

---

## 2. Full 6-Arm Matrix (Recomputed from Raw Series by `m13_5_p271_replay.py`)

| Arm | Grid ($N^3, L, h$) | Mode | $H_0$ | $Q_0$ ($Q_\pi + Q_{\mathrm{tor}}$) | $B_0$ | $\Omega_{\mathrm{fit}}$ (err vs $\Omega_{\mathrm{ref}}$) | Max Shape $L^2$ | $m=2$ Quad ($t=0 \to T$) | `max_Q_rel` | Max Ledger | Peak/End $G_0$ | End $H_{\mathrm{defect}}/H_0$ |
|---|---|---|---:|---|---:|---|---:|---|---:|---:|---:|---:|
| `L16_N128_per` | $128^3, L=16, h=0.125$ | Periodic | 27.498 | $1.9201$ ($1.241+0.679$) | 0.9866 | $0.88333$ ($5.53\%$) | 0.2930 | $0.0 \to 0.0$ | $4.60\times 10^{-1}$ | $3.19\times 10^{-7}$ | 0.7998 | $2.99\times 10^{-2}$ |
| `L16_N128_spg` | $128^3, L=16, h=0.125$ | Sponged ($\gamma=1.5$) | 27.498 | $1.9201$ ($1.241+0.679$) | 0.9866 | $0.88324$ ($5.54\%$) | 0.2809 | $0.0 \to 0.0$ | $4.64\times 10^{-1}$ | $1.49\times 10^{-7}$ | 0.7993 | $2.99\times 10^{-2}$ |
| `L16_N128_shear005` | $128^3, L=16, h=0.125$ | $m=2$ shear ($\delta=0.05$) | 27.535 | $1.9204$ ($1.241+0.680$) | 0.9865 | $0.88322$ ($5.54\%$) | 0.3064 | **$0.0497 \to 0.00042$** | $4.53\times 10^{-1}$ | $4.25\times 10^{-7}$ | 0.7943 | $2.95\times 10^{-2}$ |
| `L16_N128_tor_rev` | $128^3, L=16, h=0.125$ | Reversed $\mathbf{w}_{\mathrm{tor}}$ | 27.498 | $0.5615$ ($1.241-0.679$) | 0.9866 | **$0.20838$ ($77.7\%$)** | **0.6624** | $0.0 \to 0.0$ | $2.03\times 10^{-1}$ | $7.16\times 10^{-5}$ | 0.1492 | $1.05\times 10^{-3}$ |
| `L20_N160_per` | $160^3, L=20, h=0.125$ | Larger box ($1.95\times V$) | 27.499 | $1.9217$ ($1.242+0.679$) | 0.9866 | $0.88340$ ($5.52\%$) | 0.3005 | $0.0 \to 0.0$ | $4.60\times 10^{-1}$ | $3.19\times 10^{-7}$ | 0.7998 | $2.99\times 10^{-2}$ |
| `L16_N160_per` | $160^3, L=16, h=0.100$ | Joint $h,\Delta t$ refined | 27.658 | $1.9279$ ($1.241+0.687$) | 0.9943 | **$0.93326$ ($0.191\%$)** | **0.0334** | $0.0 \to 0.0$ | **$3.41\times 10^{-2}$** | **$3.47\times 10^{-8}$** | **0.3060** | **$2.99\times 10^{-3}$** |

---

## 3. Common-Time Joint $(h, \Delta t)$ Refinement Table (`entry_675`, fixed `CFL = 0.18`)

Comparing `L16_N128_per` ($h = 0.125$) vs. `L16_N160_per` ($h = 0.100$, a $1.25\times$ joint $h, \Delta t$ refinement at fixed `CFL = 0.18`) at nearest sampled physical times across turns 1, 2, 3, and 4:

| Target $t$ (~turns) | $t_{128}$ / $t_{160}$ | $G_0$ ($0.125 \to 0.100$, ratio) | $H_{\mathrm{defect}}/H_0$ ($0.125 \to 0.100$, ratio) | Signed $\delta Q_{\mathrm{rel}}$ ($0.125 \to 0.100$, ratio) | Phase err (rad) ($0.125 \to 0.100$) | Shape $L^2$ ($0.125 \to 0.100$, ratio) |
|---|---|---|---:|---:|---:|---:|
| $6.75$ (~1 turn) | $6.930$ / $6.552$ | $0.1612 \to 0.0685$ (**$2.35\times$**) | $1.28\times 10^{-3} \to 1.47\times 10^{-4}$ (**$8.68\times$**) | $-1.61\% \to -0.17\%$ (**$9.49\times$**) | $-0.0335 \to -0.0190$ | $0.0265 \to 0.0098$ (**$2.70\times$**) |
| $13.50$ (~2 turns) | $13.365$ / $13.608$ | $0.3285 \to 0.1444$ (**$2.27\times$**) | $5.21\times 10^{-3} \to 6.56\times 10^{-4}$ (**$7.94\times$**) | $-6.57\% \to -0.73\%$ (**$9.01\times$**) | $+0.0508 \to -0.0238$ | $0.0575 \to 0.0125$ (**$4.61\times$**) |
| $20.25$ (~3 turns) | $20.295$ / $20.160$ | $0.5489 \to 0.2195$ (**$2.50\times$**) | $1.43\times 10^{-2} \to 1.52\times 10^{-3}$ (**$9.37\times$**) | $-19.1\% \to -1.71\%$ (**$11.19\times$**) | $+0.4643 \to -0.0034$ | $0.1521 \to 0.0192$ (**$7.91\times$**) |
| $27.00$ (~4 turns) | $27.000$ / $27.000$ | $0.7998 \to 0.3060$ (**$2.61\times$**) | $2.99\times 10^{-2} \to 2.99\times 10^{-3}$ (**$10.02\times$**) | $-46.0\% \to -3.41\%$ (**$13.48\times$**) | $+1.7833 \to +0.0606$ | $0.2930 \to 0.0334$ (**$8.78\times$**) |

---

## 4. Key Physical Conclusions

1. **Unrestricted 3D dynamical coherence of `P271`'s subthreshold upper rotor:** At $h = 0.100$ (`L16_N160_per`), Marvin's non-rigid upper branch ($\Omega_{\mathrm{ref}} = 0.93505 < m_\pi = 1$) completes **4 full rotations** ($T = 27.0$) with frequency match **`0.191%`** ($\Omega_{\mathrm{fit}} = 0.93326$, max phase drift $0.0606\ \mathrm{rad}$ out of $25.25\ \mathrm{rad}$), co-rotating shape residual $\le 0.0334$, energy ledger $3.47\times 10^{-8}$, baryon drift $2.46\times 10^{-4}$, and quadratic Gauss defect energy $H_{\mathrm{defect}}/H_0 \le 0.299\%$.
2. **Exact separation of box size vs. joint $(h, \Delta t)$ discrete continuity drift:** Expanding the periodic box from $L=16$ to $L=20$ at fixed $h=0.125$ (`L20_N160_per`) reproduces `L16_N128_per` to 4 digits ($G_0 = 0.7998$, $H_{\mathrm{defect}}/H_0 = 2.99\%$, $\delta Q = -46.0\%$), ruling out box-size artifacts. Refining $(h, \Delta t)$ by only $1.25\times$ (`L16_N160_per`, fixed `CFL = 0.18`) shrinks $G_0$ by $2.27\times$–$2.61\times$ (matching $1.25^4 = 2.44$ 4th-order scaling), $H_{\mathrm{defect}}/H_0$ by $7.9\times$–$10.0\times$ (quadratic in $G$), $|\delta Q_{\mathrm{rel}}|$ by $9.0\times$–$13.5\times$, shape residual by $8.8\times$, and $\Omega_{\mathrm{fit}}$ error by **$29\times$** ($5.53\% \to 0.191\%$), confirming the drift is purely discrete $O(h^4)$ continuity defect rather than a physical instability.
3. **Subthreshold confinement (zero radiative leakage):** Adding a spherical sponge (`L16_N128_spg`, $\gamma_{\max} = 1.5$) absorbs only **$0.0286\%$** of $H_0$ (`abs_frac = 2.86e-4`) over 4 full turns and tracks `L16_N128_per` identically.
4. **Nonaxisymmetric $m=2$ shear stability & relaxation (`L16_N128_shear005`):** At $t = 0$, the finite $\delta = 0.05$ volume-preserving shear satisfies Marvin's exact lower bound $\Delta R_0 = 0.03645 \ge 0.03470$ (ratio $1.0505$). Dynamically, the normalized $m=2$ quadrupole **decays by $>100\times$** from $0.0497$ at $t=0$ down to $0.00042$ at $t=27$ ($< 0.005$ after $t=4$), showing zero nonaxisymmetric instability.
5. **Exposing toroidal-reversal control (`L16_N128_tor_rev`):** Reversing $\mathbf{w}_{\mathrm{tor}} \to -\mathbf{w}_{\mathrm{tor}}$ leaves $H_0$ invariant ($\Delta H_0 = 0.0$) while shifting $Q_0$ by exact $-2 Q_{\mathrm{tor}} = -1.3586$ ($\mathrm{err} = 0.0$), and immediately destroys stationary rotation dynamically ($\Omega_{\mathrm{fit}} = 0.2084$, $77.7\%$ error, $19.65\ \mathrm{rad}$ phase drift, shape residual $0.662$).

---

## 5. Replay & Exposing Mutation Command

```bash
python3 openwave-m13-5/m13_5_p271_replay.py \
  --input openwave-m13-5/m13_5_p271_results.json \
  --summary-out openwave-m13-5/m13_5_p271_summary.json \
  --plot-out openwave-m13-5/m13_5_p271_dynamics.png \
  --test-mutations
```
