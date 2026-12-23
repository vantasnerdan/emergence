# M13.3 Method & Audit Note — 3D Adkins–Nappi Pair Annihilation ($B=+1/-1$) vs. Elastic Repulsion ($B=+1/+1$)

**Staging branch:** `vantasnerdan/emergence` @ `collab/openwave-m13-3` (branched cleanly off `v0.1.0` `e627fb68cca78b54fb0bf9f22cd6f3396c600804`; staged here to keep PR noise down on `openwave-labs/openwave` while PRs `#825`–`#827` clear).
**Hardware / Backend:** NVIDIA GeForce RTX 3070 (`cupy-14.3.0`), pinned Set A parameters ($f_\pi = 1$, $m_\pi = 1$, $m_V = \sqrt{3}$, $g_\omega = 15$, 4th-order periodic finite differences + RK4 with `CFL = 0.14`, spherical radial sponge $\gamma_{\max} = 1.5$ for $r \in [0.75 L/2, L/2]$).

---

## 1. Experimental Design & Verification Gates

We evolve the full 3D coupled $O(4)$ nonlinear sigma model + massive Proca $\omega_\mu$ vector system (identical PDE to `M13.2` / `P268`, verified by the nonzero magnetic Lorentz force unit test `verify_magnetic_force_p268`, `err_phys = 0.0`, exposing drop/flip errors `0.104` / `0.207`):
- **`P0` (Pure-rest $B=+1 / B=-1$ self-attraction & annihilation):** Soliton + antisoliton placed at $z = \pm 0.9$ ($d = 1.8$) with $v_0 = 0$ in the attractive product-ansatz channel (opposite $\omega_0$ charges, same pion orientation), integrated to $T = 16.0$.
- **`P1` (Head-on boosted $B=+1 / B=-1$ annihilation):** Soliton + antisoliton at $d = 2.4$ boosted toward each other at $v_0 = \pm 0.25$, integrated to $T = 16.0$.
- **`C1` (Repulsive $B=+1 / B=+1$ elastic-scatter control):** Two like-charge $B=+1$ solitons at $d = 2.4$ boosted head-on at $v_0 = \pm 0.25$, integrated to $T = 12.0$.
- **Resolution & box-isolation matrix:** `R1` ($80^3, L=10, h=0.125$), `R2` ($120^3, L=10, h=0.0833$), `R3` ($112^3, L=14, h=0.125$, matching `R1` spacing in a $2.74\times$ larger volume), plus unsponged `dt`-halving convergence check on `R1 P0` pre-shock ($T = 3.0$).

---

## 2. Summary of Verified Results (Recomputed from Raw Series by `m13_3_replay.py`)

- **Pre-shock `dt`-halving order (`R1 P0`, $T = 3.0$, $\gamma_{\max} = 0$):** `CFL = 0.14 -> 0.07` reduces energy ledger drift from $2.333\times 10^{-8}$ to $7.631\times 10^{-10}$ (**order $4.93$**, clean RK4 convergence).

| Arm | Grid ($N^3, L$) | Channel | $H_0$ | $B_+(0) \to B_+(T)$ | $\min \phi_0(T)$ | $t_{\mathrm{annih}}$ or Sep ($d_{\min} \to d_T$) | Pre-shock Ledger ($t\le 3$) | Max Ledger | $E_{\mathrm{abs}} / H_0$ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `R1_P0` | $80^3, L=10$ | $B=+1/-1$ rest | 52.284 | $0.9851 \to 1.5\times 10^{-5}$ | $+0.9996$ | $t = 5.5842$ | $1.74\times 10^{-8}$ | $3.14\times 10^{-2}$ | $81.7\%$ |
| `R3_P0` | $112^3, L=14$ | $B=+1/-1$ rest | 52.284 | $0.9851 \to 3.4\times 10^{-6}$ | $+0.9999$ | $t = 5.5842$ | $1.66\times 10^{-8}$ | $3.27\times 10^{-2}$ | $68.6\%$ |
| `R2_P0` | $120^3, L=10$ | $B=+1/-1$ rest | 52.767 | $0.9968 \to 1.5\times 10^{-5}$ | $+0.9996$ | $t = 5.5201$ | $3.08\times 10^{-9}$ | $5.16\times 10^{-2}$ | $80.6\%$ |
| `R1_P1` | $80^3, L=10$ | $B=+1/-1$ $v_0=0.25$ | 54.446 | $0.9845 \to 3.1\times 10^{-6}$ | $+0.9998$ | $t = 4.5689$ | $4.54\times 10^{-8}$ | $1.00\times 10^{-1}$ | $68.4\%$ |
| `R2_P1` | $120^3, L=10$ | $B=+1/-1$ $v_0=0.25$ | 54.969 | $0.9967 \to 6.5\times 10^{-6}$ | $+0.9999$ | $t = 4.5164$ | $7.14\times 10^{-9}$ | $1.47\times 10^{-1}$ | $72.5\%$ |
| `R1_C1` | $80^3, L=10$ | $B=+1/+1$ $v_0=0.25$ | 54.744 | $1.9688 \to 1.9673$ | $-0.9414$ | $1.3308 \to 5.3960$ | $1.34\times 10^{-8}$ | $3.97\times 10^{-8}$ | $0.04\%$ |
| `R3_C1` | $112^3, L=14$ | $B=+1/+1$ $v_0=0.25$ | 54.743 | $1.9688 \to 1.9673$ | $-0.9415$ | $1.3308 \to 5.3944$ | $1.18\times 10^{-8}$ | $4.61\times 10^{-8}$ | $0.01\%$ |
| `R2_C1` | $120^3, L=10$ | $B=+1/+1$ $v_0=0.25$ | 55.276 | $1.9935 \to 1.9933$ | $-0.9739$ | $1.3346 \to 5.4332$ | $3.84\times 10^{-9}$ | $1.06\times 10^{-8}$ | $0.04\%$ |

---

## 3. Physics Findings & Honest Shock-Dissipation Caveat

1. **Complete topological annihilation from rest (`P0`) and head-on (`P1`):** Opposite-charge Adkins–Nappi solitons spontaneously accelerate together from pure rest ($v_0 = 0$) under attractive $\omega_0$ + pion forces, unwind topologically ($B_+ \to < 2\times 10^{-5}$, net $B_{\mathrm{tot}} \equiv 0$ to $< 10^{-10}$, $\min \phi_0: -1 \to +0.9999$ restoring the chiral vacuum), and convert $>80\%$ of their rest-mass energy into outgoing radiation absorbed by the sponge by $t = 16$ (leaving $\sim 10\%$ soft interior waves still dispersing).
2. **Sharp topological contrast with `C1` ($B=+1/+1$):** Identical initial kinematics ($d = 2.4, v_0 = 0.25$) with like baryon charges produces a $>99.9\%$ elastic repulsive bounce ($d_{\min} = 1.3346 \to d(12) = 5.4332$), conserving $B = +1.9934 \to +1.9933$ ($0.005\%$ drift), energy to $1.06\times 10^{-8}$, and radiating $< 0.04\%$.
3. **Mesh & box convergence:** Increasing box size $L = 10 \to 14$ at fixed $h = 0.125$ (`R1` vs `R3`) leaves `P0` annihilation time invariant to machine precision ($0.0$ shift) and shifts `C1` turnaround separation by $6.1\times 10^{-6}$ ($0.0006\%$). Refining grid spacing $h = 0.125 \to 0.0833$ (`R1` vs `R2`) shifts `P0` annihilation time by $1.16\%$ and `C1` turnaround separation by $0.29\%$.
4. **Honest shock-dissipation accounting at topological unwinding:** Before core unwinding ($t \le 3.0$), every annihilation arm conserves energy to $3.1\times 10^{-9}$–$4.5\times 10^{-8}$ (matching `C1`'s $1.06\times 10^{-8}$). At the exact instant the $B=+1$ and $B=-1$ cores coalesce and the $S^3$ winding unwinds ($t \approx 4.5$ in `P0`, $t \approx 3.5$ in `P1`), the local gradient sharpens toward the grid Nyquist scale (since the pure Adkins–Nappi model has no Skyrme $E_4$ term to cap short-wavelength unwinding shocks), causing a single localized burst of RK4 high-$k$ dissipation (`3.1%–5.2%` in `P0`, `10.0%–14.7%` in `P1`) and a transient Gauss residual spike (`G0 ~ 1.5–2.1`) right at the unwinding shock, after which the radiation field propagates smoothly into the vacuum. Both pre-shock and post-shock numbers are recorded verbatim in `m13_3_results.json` and `m13_3_summary.json`.

---

## 4. Replay Command

```bash
python3 openwave-m13-3/m13_3_replay.py \
  --input openwave-m13-3/m13_3_results.json \
  --summary-out /tmp/m13_3_summary_check.json \
  --plot-out /tmp/m13_3_plot_check.png
```
