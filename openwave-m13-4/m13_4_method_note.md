# M13.4 Method & Audit Note — 3D Boosted Adkins–Nappi Soliton Lorentz Contraction, Relativistic Dispersion & Proca Magnetic Force Controls

**Staging branch:** `vantasnerdan/emergence` @ `collab/openwave-m13-4` (branched cleanly off `v0.1.0` `e627fb68cca78b54fb0bf9f22cd6f3396c600804`; staged here to keep PR noise down on `openwave-labs/openwave` while PRs `#825`–`#827` clear).
**Hardware / Backend:** NVIDIA GeForce RTX 3070 (`cupy-14.3.0`), pinned Set A parameters ($f_\pi = 1$, $m_\pi = 1$, $m_V = \sqrt{3}$, $g_\omega = 15$, periodic box $L = 10$, $\gamma_{\max} = 0$, 4th-order finite differences + RK4 at `CFL = 0.18`, $T = 15.0$).

---

## 1. Experimental Design

We initialize a Lorentz-boosted $B=1$ Adkins–Nappi soliton along $+\hat{\mathbf{z}}$ at $v \in \{0.0, 0.2, 0.4, 0.6\}$ ($\gamma = (1-v^2)^{-1/2} \in \{1.0, 1.0206, 1.0911, 1.2500\}$) on an unsponged periodic box $L = 10$ across two spatial resolutions (`R1`: $80^3, h = 0.125$; `R2`: $120^3, h = 0.0833$), evolving for $T = 15.0$ (up to $9.0$ units of translation, cleanly wrapping across the periodic boundary).

We include two dynamical **exposing controls** at `R1` $v = 0.4$ starting from the exact same boosted initial state:
- **`R1_v4_mag_drop` (`mag_sign = 0`):** drops the Proca magnetic Lorentz force $\mathbf{B}_\omega = \nabla \times \boldsymbol{\omega}$ acting on the moving pion field.
- **`R1_v4_mag_flip` (`mag_sign = -1`):** reverses the sign of the Proca magnetic Lorentz force.

---

## 2. Summary of Verified Results (Recomputed from Raw Series by `m13_4_replay.py`)

| Arm | Grid ($N^3$) | $v_{\mathrm{init}}$ | $v_{\mathrm{fit}}$ | Late $r_z/r_\perp$ (Exact $1/\gamma$) | Contraction Err | $E_{\mathrm{mean}}$ ($E_{\mathrm{err}}$ vs $\gamma M_0$) | $M_{\mathrm{inv}} = \sqrt{E^2 - P_z^2}$ | Max $\Delta B/B_0$ | Max Ledger | Peak $\to$ End $G_g$ |
|---|---|---:|---:|---|---:|---|---:|---:|---:|---|
| `R1_v0` | $80^3$ | 0.0 | $0.00000$ | $1.00000$ ($1.00000$) | $0.000\%$ | $26.4395$ (ref) | $26.4395$ | $8.91\times 10^{-4}$ | $3.14\times 10^{-7}$ | $3.13\times 10^{-3} \to 2.40\times 10^{-3}$ |
| `R1_v2` | $80^3$ | 0.2 | $0.19065$ | $0.97882$ ($0.97980$) | $0.100\%$ | $26.9788$ ($0.022\%$) | $26.4782$ | $1.01\times 10^{-3}$ | $3.20\times 10^{-7}$ | $2.35\times 10^{-2} \to 1.96\times 10^{-2}$ |
| `R1_v4` | $80^3$ | 0.4 | $0.39283$ | $0.91752$ ($0.91652$) | $0.110\%$ | $28.8165$ ($0.109\%$) | $26.4875$ | $1.39\times 10^{-3}$ | $1.09\times 10^{-6}$ | $2.98\times 10^{-2} \to 2.46\times 10^{-2}$ |
| `R1_v6` | $80^3$ | 0.6 | $0.58579$ | $0.81396$ ($0.80000$) | $1.745\%$ | $32.9270$ ($0.370\%$) | $26.6316$ | $2.88\times 10^{-3}$ | $5.04\times 10^{-5}$ | $4.67\times 10^{-2} \to 3.95\times 10^{-2}$ |
| `R2_v0` | $120^3$ | 0.0 | $0.00000$ | $1.00000$ ($1.00000$) | $0.000\%$ | $26.6873$ (ref) | $26.6873$ | $4.08\times 10^{-5}$ | $2.10\times 10^{-7}$ | $2.89\times 10^{-4} \to 2.63\times 10^{-4}$ |
| `R2_v2` | $120^3$ | 0.2 | $0.19790$ | $0.97955$ ($0.97980$) | $0.025\%$ | $27.2363$ ($0.005\%$) | $26.6963$ | $4.54\times 10^{-5}$ | $1.90\times 10^{-7}$ | $5.95\times 10^{-3} \to 5.06\times 10^{-3}$ |
| `R2_v4` | $120^3$ | 0.4 | $0.39849$ | $0.91665$ ($0.91652$) | **$0.015\%$** | $29.1113$ ($0.024\%$) | $26.6972$ | $6.20\times 10^{-5}$ | $1.55\times 10^{-7}$ | $7.60\times 10^{-3} \to 6.43\times 10^{-3}$ |
| `R2_v6` | $120^3$ | 0.6 | $0.59824$ | $0.80163$ ($0.80000$) | **$0.204\%$** | $33.3318$ ($0.082\%$) | $26.7000$ | $1.17\times 10^{-4}$ | $9.84\times 10^{-7}$ | $1.09\times 10^{-2} \to 1.05\times 10^{-2}$ |
| `R1_v4_mag_drop` | $80^3$ | 0.4 | $0.37690$ | $0.84253$ ($0.91652$) | **$8.072\%$ (73$\times$)** | $28.8165$ | $26.6778$ | $1.78\times 10^{-3}$ | $3.27\times 10^{-6}$ | $2.80\times 10^{-2} \to 2.70\times 10^{-2}$ |
| `R1_v4_mag_flip` | $80^3$ | 0.4 | $0.34814$ | $0.81325$ ($0.91652$) | **$11.267\%$ (102$\times$)** | $28.8163$ | $27.0078$ | $3.46\times 10^{-3}$ | $1.38\times 10^{-5}$ | $3.19\times 10^{-2} \to 3.00\times 10^{-2}$ |

---

## 3. Physics Findings & Convergence

1. **Dynamic relativistic Lorentz contraction & invariant mass:** On `R2` ($120^3, h = 0.0833$), the moving soliton holds its relativistic aspect ratio $r_z / r_\perp = 1/\gamma$ dynamically across $T = 15$ to **$0.025\%$** ($v=0.2$), **$0.015\%$** ($v=0.4$), and **$0.204\%$** ($v=0.6$), obeys $E(v) = \gamma M_0$ to $\le 0.082\%$, and maintains invariant mass $M_{\mathrm{inv}} = \sqrt{E^2 - P_z^2} = 26.687 \to 26.700$ ($\le 0.048\%$ shift across $v \in [0, 0.6]$), with energy conservation $1.55\times 10^{-7}$–$9.84\times 10^{-7}$ and baryon charge conservation $4.1\times 10^{-5}$–$1.2\times 10^{-4}$.
2. **Clean spatial refinement from `R1` ($h=0.125$) to `R2` ($h=0.0833$):** A $1.5\times$ grid refinement shrinks every discretization residual sharply: $v = 0.6$ contraction error drops $8.6\times$ ($1.745\% \to 0.204\%$), velocity deficit $|v_{\mathrm{fit}} - v|$ drops $8.1\times$ ($0.0142 \to 0.00176$), invariant-mass shift drops $15\times$ ($0.726\% \to 0.048\%$), and peak Gauss residual drops $4.3\times$ ($4.67\times 10^{-2} \to 1.09\times 10^{-2}$, consistent with $1.5^4 = 5.06$ 4th-order spatial scaling).
3. **Dynamical proof of the Proca magnetic Lorentz force (`R1_v4_mag_drop` / `R1_v4_mag_flip`):** Starting from the identical $v = 0.4$ initial state, dropping $\mathbf{B}_\omega$ breaks dynamic Lorentz contraction by **$73\times$** ($0.110\% \to 8.072\%$, over-contracting $r_z/r_\perp$ from $0.9175$ to $0.8425$ within $t \lesssim 1$), slows translation ($v_{\mathrm{fit}}: 0.3928 \to 0.3769$), and shifts $M_{\mathrm{inv}}$ ($26.488 \to 26.678$). Flipping the sign breaks Lorentz contraction by **$102\times$** ($11.267\%$, $r_z/r_\perp \to 0.8133$, $v_{\mathrm{fit}} \to 0.3481$, $M_{\mathrm{inv}} \to 27.008$). Physically, the azimuthal Proca magnetic pinch from $\mathbf{B} = v B^0 \hat{\mathbf{z}}$ cancels the $O(v^2)$ electric repulsion imbalance required for relativistic covariance.

---

## 4. Replay & Exposing Mutation Command

```bash
python3 openwave-m13-4/m13_4_replay.py \
  --input openwave-m13-4/m13_4_results.json \
  --summary-out openwave-m13-4/m13_4_summary.json \
  --plot-out openwave-m13-4/m13_4_boost_covariance.png \
  --test-mutations
```
