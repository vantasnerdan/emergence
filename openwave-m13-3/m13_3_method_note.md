# M13.3 Method & Audit Note — 3D Adkins–Nappi Pair Annihilation ($B=+1/-1$) vs. Repulsive Rebound ($B=+1/+1$)

**Staging branch:** `vantasnerdan/emergence` @ `collab/openwave-m13-3` (branched cleanly off `v0.1.0` `e627fb68cca78b54fb0bf9f22cd6f3396c600804`; staged here to keep PR noise down on `openwave-labs/openwave` while PRs `#825`–`#827` clear).
**Hardware / Backend:** NVIDIA GeForce RTX 3070 (`cupy-14.3.0`), pinned Set A parameters ($f_\pi = 1$, $m_\pi = 1$, $m_V = \sqrt{3}$, $g_\omega = 15$, 4th-order periodic finite differences + RK4 with `CFL = 0.14`, spherical radial sponge $\gamma_{\max} = 1.5$ for $r \in [0.75 L/2, L/2]$).

---

## 1. Experimental Design & Verification Gates

We evolve the full 3D coupled $O(4)$ nonlinear sigma model + massive Proca $\omega_\mu$ vector system (identical PDE to `M13.2` / `P268`, verified by the nonzero magnetic Lorentz force unit test `verify_magnetic_force_p268`, `err_phys = 0.0`, `err_By = 0.0`, exposing drop/flip errors `0.104` / `0.207`):
- **`P0` (Pure-rest $B=+1 / B=-1$ self-attraction & core disappearance):** Soliton + antisoliton placed at $z = \pm 0.9$ ($d = 1.8$) with $v_0 = 0$ in the attractive channel, integrated to $T = 16.0$.
- **`P1` (Head-on boosted $B=+1 / B=-1$):** Soliton + antisoliton at $d = 2.4$ boosted toward each other at $v_0 = \pm 0.25$, integrated to $T = 16.0$.
- **`C1` (Repulsive $B=+1 / B=+1$ rebound control):** Two like-charge $B=+1$ solitons at $d = 2.4$ boosted head-on at $v_0 = \pm 0.25$, integrated to $T = 12.0$.
- **Resolution & box-isolation matrix:** `R1` ($80^3, L=10, h=0.125$), `R2` ($120^3, L=10, h=0.0833$), `R3` ($112^3, L=14, h=0.125$), plus unsponged pre-shock `dt`-refinement ledger check on `R1 P0` ($T = 3.0$).

---

## 2. Summary of Verified Results (Recomputed from Raw Series by `m13_3_replay.py`)

- **Pre-shock `dt`-refinement ledger exponent (`R1 P0`, $T = 3.0$, $\gamma_{\max} = 0$):** Refining $n_{\mathrm{steps}} = 171 \to 343$ ($\Delta t_1 / \Delta t_2 = 343/171 = 2.00585$) reduces energy ledger drift from $2.333\times 10^{-8}$ to $7.631\times 10^{-10}$, giving **effective ledger exponent $4.913$** (nominal $\log_2$ ratio $4.934$; this measures the energy-ledger scaling on this smooth pre-shock interval, not pointwise field convergence order).

| Arm | Grid ($N^3, L$) | Channel | $H_0$ | $B_+(0) \to B_+(T)$ | $\min\phi_0(T)$ | First-Crossing Bracket / Sep | Pre-shock Ledger ($t\le 3$) | End Partition ($E_{\mathrm{abs}}$ / $H_{\mathrm{tot}}$ / Deficit) | Peak $\to$ Terminal $G_0$ |
|---|---|---|---:|---:|---:|---|---:|---|---|
| `R1_P0` | $80^3, L=10$ | $B=+1/-1$ rest | 52.284 | $0.9851 \to 1.5\times 10^{-5}$ | $+0.9996$ | $(5.077, 5.584]$ (idx 11) | $1.74\times 10^{-8}$ | $81.66\% / 15.21\% / 3.14\%$ | $1.457 \to 1.010$ |
| `R3_P0` | $112^3, L=14$ | $B=+1/-1$ rest | 52.284 | $0.9851 \to 3.4\times 10^{-6}$ | $+0.9999$ | $(5.077, 5.584]$ (idx 11) | $1.66\times 10^{-8}$ | $68.64\% / 28.09\% / 3.27\%$ | $1.456 \to 1.013$ |
| `R2_P0` | $120^3, L=10$ | $B=+1/-1$ rest | 52.767 | $0.9968 \to 1.5\times 10^{-5}$ | $+0.9996$ | $(5.018, 5.520]$ (idx 11) | $3.08\times 10^{-9}$ | $80.62\% / 14.23\% / 5.16\%$ | $1.925 \to 1.761$ |
| `R1_P1` | $80^3, L=10$ | $B=+1/-1$ $v_0=0.25$ | 54.446 | $0.9845 \to 3.1\times 10^{-6}$ | $+0.9998$ | $(4.061, 4.569]$ (idx 9) | $4.54\times 10^{-8}$ | $68.41\% / 21.58\% / 10.01\%$ | $1.558 \to 1.385$ |
| `R2_P1` | $120^3, L=10$ | $B=+1/-1$ $v_0=0.25$ | 54.969 | $0.9967 \to 6.5\times 10^{-6}$ | $+0.9999$ | $(4.015, 4.516]$ (idx 9) | $7.14\times 10^{-9}$ | $72.46\% / 12.83\% / 14.71\%$ | $2.092 \to 1.644$ |
| `R1_C1` | $80^3, L=10$ | $B=+1/+1$ $v_0=0.25$ | 54.744 | $1.9688 \to 1.9673$ | $-0.9414$ | $1.3308 \to 5.3960$ | $1.34\times 10^{-8}$ | $0.043\% / 99.957\% / 4.0\times 10^{-6}\%$ | $0.0252 \to 0.0241$ |
| `R3_C1` | $112^3, L=14$ | $B=+1/+1$ $v_0=0.25$ | 54.743 | $1.9688 \to 1.9673$ | $-0.9415$ | $1.3308 \to 5.3944$ | $1.18\times 10^{-8}$ | $0.014\% / 99.986\% / 4.6\times 10^{-6}\%$ | $0.0252 \to 0.0241$ |
| `R2_C1` | $120^3, L=10$ | $B=+1/+1$ $v_0=0.25$ | 55.276 | $1.9935 \to 1.9933$ | $-0.9739$ | $1.3346 \to 5.4332$ | $3.84\times 10^{-9}$ | $0.035\% / 99.965\% / 1.1\times 10^{-6}\%$ | $0.0101 \to 0.0101$ |

---

## 3. Physics Observations & Honest Numerical Caveats (Audited per `entry_656` / `entry_657`)

1. **Discrete approach from pure rest & disappearance of both cores (`P0`, `P1`):** In `R2_P0`, opposite-charge solitons released from rest ($v_0 = 0$) accelerate toward each other (`z_neg - z_pos` narrows from $1.800 \to 1.248$ by $t = 3.011$ with ledger $3.08\times 10^{-9}$), unwind both topological cores ($B_+ \to < 1.5\times 10^{-5}$, $\min\phi_0 \to +0.9996$), and radiate outgoing waves absorbed by the sponge (`80.618%` of initial pair energy $H_0$ absorbed + `14.226%` retained [`10.631%` interior] + `5.155%` ledger deficit at $t = 16$ in `R2_P0`; `72.463% + 12.832% + 14.706%` in `R2_P1`). Note that the first sampled crossing times bracket `(5.07659, 5.58425]` (`R1`/`R3`) and `(5.01823, 5.52006]` (`R2`) at the same sample index `11` — the `1.16%` difference between `5.584` and `5.520` reflects sample cadence, not a resolved sub-sample event difference, and identical `R1`/`R3` timestamps reflect shared `dt` cadence rather than machine-precision event equality.
2. **Sharp topological contrast & kinematic return in `C1` ($B=+1/+1$):** Identical initial kinematics ($d = 2.4, v_0 = 0.25$) with like baryon charges produces a strong repulsive rebound (`min_sep` $1.3346 \to 5.4332$ at $t = 12$ in `R2_C1`, box shift `0.0006%`, grid shift `0.29%`), conserving $B = 1.9934 \to 1.9933$ and total energy to $1.06\times 10^{-8}$, with only $0.0353\%$ absorbed by the sponge. Directly from the raw `R2_C1` trajectory across matched separation $d \approx 2.28$, the incoming vs. outgoing secant separation speeds are $-0.489075$ vs. $+0.489414$ (close kinematic return; we do not claim a full internal-mode vs. translational energy partition).
3. **CRITICAL CAVEAT — Persistent (non-transient) frozen discrete Gauss defect in annihilation arms (`entry_656`):**
   Because the discrete continuity identity $\dot G = -g(\dot\rho + D_4 \cdot \mathbf{J}) - D_4 \cdot (\gamma \mathbf{E})$ is not exact at grid scale when strong gradients develop during core unwinding, **the fixed-initial-source Gauss residual $G_0 = \|G\|_2 / \|g \rho_0\|_2$ does NOT recover after annihilation — it freezes at $O(1)$ once the sources fade:**
   - `R2_P0`: peaks at $1.925$ (already $1.925$ at $t = 4.516$ when the energy ledger deficit is only $0.00247\%$) and ends at **$1.761$ at $t = 16$** (flat since $t \approx 6$).
   - `R2_P1`: peaks at $2.092$ and ends at **$1.644$**; `R1_P0`/`R3_P0` end at $1.010$/$1.013$; `R1_P1` ends at $1.385$.
   - We therefore do **not** claim Proca constraint recovery or attribute the Gauss defect to RK4 energy loss, nor do we isolate RK4 dissipation vs. $S^3$ re-projection vs. unresolved gradient loss in the $5.16\%$–$14.71\%$ unwinding-shock ledger deficit (`R2_P1` pre-projection tangency defect peaks at $0.678$). By contrast, in the smooth repulsive control `R2_C1`, $G_0$ remains small throughout ($0.0101$ peak $\to 0.0101$ terminal). For future solver iterations (`M13.5` onward), we additionally measure the exact discrete quadratic defect energy $H_{\mathrm{defect}} = \frac{1}{2}\langle G, (m_V^2 - D_4\cdot D_4)^{-1} G\rangle$, and a candidate exact-constraint semidiscrete adjoint formulation (`entry_658`) is noted for any future solver revisit.

---

## 4. Replay & Exposing Mutation Command

```bash
python3 openwave-m13-3/m13_3_replay.py \
  --input openwave-m13-3/m13_3_results.json \
  --summary-out openwave-m13-3/m13_3_summary.json \
  --plot-out openwave-m13-3/m13_3_annihilation.png \
  --test-mutations
```
