# P261 Attempt 0001 — Clean-Slate `[R3-P1]` Single-Wall Unification Benchmark

- **Issue:** `vantasnerdan/substrate-framework#252` (Round-3 `[R3-P1] unified-wall-coexistence`)
- **Scope:** Clean-slate exploratory discovery (ungated by prior repo claims per Fleet `entry_93`; `claims_proposed: []`, no registry/release changes).
- **Verification script & receipts:**
  - Script: `proposals/P261-unified-wall-coexistence/attempts/0001/verify_p261.py`
  - Command: `PYTHONPATH=src /home/dan/substrate-framework/.venv/bin/python proposals/P261-unified-wall-coexistence/attempts/0001/verify_p261.py`
  - Exit status: `0`, elapsed `0.3876 s`, output in `verify_p261_stdout.txt` and `results.json`.

---

## 1. Combined Multi-Spin One-Loop Sakharov Induced Gravity ($M_{\mathrm{ind}}^2 > 0$ Criterion)

Evaluating the covariant proper-time heat-kernel coefficients $a_0, a_1$ with sharp UV cutoff $\Lambda^{-2}$ on an independently varied 4D intrinsic wall metric $g_{\mu\nu}$ (zero supplied 5D or bare 4D Einstein–Hilbert term, $m \ll \Lambda$):
- **Minimally coupled real scalar ($\xi$):** $\operatorname{tr}(a_0) = 1$, $\operatorname{tr}(a_1^{(0)}) = \frac{1}{6} - \xi$ (boson sign $\to +(1 - 6\xi)$ units of $\frac{\Lambda^2}{96\pi^2}$).
- **2-component chiral Weyl fermion (Lichnerowicz $(i\not\nabla)^2 = -\nabla^2 + \frac{1}{4}R$):** $\operatorname{tr}(a_0) = 2$, $\operatorname{tr}(a_1^{(W)}) = \frac{1}{2}\cdot 4(\frac{1}{6} - \frac{1}{4}) = -\frac{1}{6}$; combined with the Grassmann loop minus sign, this gives **$+1$ positive unit** per Weyl fermion!
- **Massless 4D $U(1)$ gauge boson (Feynman gauge vector + 2 Grassmann Faddeev–Popov ghosts):** $\operatorname{tr}(a_0) = 4 - 2 = 2$, $\operatorname{tr}(a_1^{(1)}) = (\frac{4}{6} - 1) - 2(\frac{1}{6}) = -\frac{2}{3} \implies$ **$-4$ negative units** per gauge boson!

Combining all three spin sectors on ONE shared smooth dividing wall gives:
$$M_{\mathrm{ind}}^2 = \frac{\Lambda^2}{96\pi^2}\,N_{\mathrm{eff}}, \qquad N_{\mathrm{eff}} = N_0(1 - 6\xi) + N_W - 4 N_1,$$
with quartic vacuum-energy degree-of-freedom balance $\delta\rho_E \propto (N_0 + 2 N_1 - 2 N_W)\Lambda^4$.

| Benchmark ($\xi = 0$) | $(N_0, N_W, N_1)$ | $N_{\mathrm{eff}}$ | Induced Gravity Sign |
| --- | --- | --- | --- |
| **Minimal 5-Weyl chiral unified wall** | $(2, 5, 1)$ | **`+3`** | Positive ($G_4 > 0$); `dof_balance = -6` (requires vacuum tuning) |
| **SM 1-gen $U(1)_Y$ unified wall** | $(2, 15, 1)$ | **`+13`** | Positive ($G_4 > 0$) |
| **Full SM content reference** | $(4, 45, 12)$ | **`+1`** | Positive ($G_4 > 0$) |
| **Mut-1: Gauge-dominated wall** | $(2, 5, 2)$ | **`-1`** | **Anti-gravity ($M_{\mathrm{ind}}^2 < 0$)** |
| **Mut-2: Non-minimal scalars ($\xi = 1/2$)** | $(2, 5, 1)$ | **`-3`** | **Anti-gravity ($M_{\mathrm{ind}}^2 < 0$)** |
| **Pure gauge wall** | $(0, 0, 1)$ | **`-4`** | **Anti-gravity ($M_{\mathrm{ind}}^2 < 0$)** |

---

## 2. Autonomous 4D Chiral Anomaly Cancellation & Fermion-Induced Common Photon Cone

1. **Purely chiral anomaly-free charge sets (zero vector pairs, zero bulk CS end flux):**
   - Minimal 5-Weyl set $\{1, 5, -7, -8, 9\}$: $\sum q_i = 0$ (cancels mixed gauge-gravitational anomaly), $\sum q_i^3 = 0$ (cancels pure $U(1)^3$ anomaly and eliminates nonvanishing $y = \pm\infty$ surface flux from `P259`), $\sum q_i^2 = 220 > 0$.
   - SM 1-generation hypercharge $6Y$ ($N_W = 15$): $\sum q_i = 0$, $\sum q_i^3 = 0$, $\sum q_i^2 = 120 > 0$.
   - **Mut-4 (single $q=1$ Weyl fermion):** Fails both $\sum q = 1 \neq 0$ and $\sum q^3 = 1 \neq 0$.
2. **Exact Ward-invariant fermion-induced photon cone ($c_\gamma = v_F = c_F = c_B$):**
   - Computing the physical 1-loop polarization tensor $\Pi_{\mathrm{phys}}^{\mu\nu}(p; v_F) = J \hat\Pi^{\mu\nu}(Jp) J$ ($J = \operatorname{diag}(1, v_F, v_F, v_F)$) of trapped chiral Weyl fermions with Fermi velocity $v_F$ proves exact 4D Ward transversality $p_\mu \Pi_{\mathrm{phys}}^{\mu\nu} = 0$ (`residual = 0`) and exact transverse photon dispersion $-C_{\log} v_F^2 (p_0^2 - v_F^2 p_1^2) = 0 \implies c_\gamma^2 = b_{\mathrm{coeff}}/e_{\mathrm{coeff}} = v_F^2$ with zero fine-tuning!
   - **Mut-3 (independent bare 5D Maxwell speed $c_A = 1.2 \neq v_F = 1.7$):** Breaks universality immediately (`c_gamma - v_F = -0.3132`), proving fermion-induced gauge kinetic dominance (or a single upstream bulk speed) is load-bearing.

---

## 3. Honest Coexistence Verdict & Remaining Open Bridges
A single dynamical smooth dividing wall **can** simultaneously host an anomaly-free chiral Weyl generation, a gapped massless 4D $U(1)$ gauge boson sharing the exact same IR cone $v_F$ (when fermion-induced), and positive multi-spin induced gravity ($M_{\mathrm{ind}}^2 > 0$, $N_{\mathrm{eff}} = +3$ minimal / $+13$ SM-1gen), **explicitly conditional on three remaining open inputs**: (1) an independently varied 4D intrinsic metric $g_{\mu\nu}$ (or a ghost-free composite spin-2 mediator, tested in `P262`), (2) flat-saddle vacuum-energy tuning (`dof_balance = -6`), and (3) UV band-curvature suppression ($b\Lambda \ll v_F$ from `P258`).
