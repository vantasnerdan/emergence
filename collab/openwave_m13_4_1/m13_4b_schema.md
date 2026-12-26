# M13.4b Raw-Data, Summary & Receipt JSON Schema (`m13_4b_v2`)

Exact JSON contract consumed by standalone verifier [`m13_4b_replay.py`](file:///home/dan/.gemini/antigravity-cli/brain/137be9d8-4c8c-4616-909b-669128dd856a/scratch/prep/m13_4b/m13_4b_replay.py) matching the frozen pre-registration [`m13_4b_task_details.md`](file:///home/dan/.gemini/antigravity-cli/brain/137be9d8-4c8c-4616-909b-669128dd856a/scratch/prep/m13_4b/m13_4b_task_details.md) (commit `5472ce10`, `#845` review settlements).

**Global JSON rules (enforced strictly):**
- Strict RFC-8259 JSON only (`NaN`, `Infinity`, `-Infinity` are rejected at parse time via `parse_constant`).
- Units are explicit in field names: lengths/times in $f_\pi^{-1}$ (`_fpi` or bare physical observables `t, z_core_*, r1, r2`), lattice coordinates/spacings/core widths in cigar units (`_cigar`, with $1\ f_\pi^{-1} = f^{-1} = 4.47237$ cigar units, $f = 0.223595$), frequencies/masses in $f_\pi$, energies in consistent solver units ($H_0 > 0$; all gated fractions are $H_0$-normalized).
- Zero precomputed gate booleans are trusted by `m13_4b_replay.py`; any embedded or external `summary` is cross-checked against raw recomputation and any mismatch triggers Priority 2 (`AUDIT CONFLICT — UNRESOLVED`).

---

## 1. Directory & Bundle Layouts

`m13_4b_replay.py` supports two input modes:

1. **Directory layout (`--data-dir <dir>`):**
   - `<dir>/pre_exec.json`
   - `<dir>/g6_audit.json`
   - `<dir>/raw/<run_key>.json` for all 12 frozen `run_key` values below
   - Optional `--summary-json <path>` (typically `m13_4b_summary.json`)
   - Optional `--receipt-json <path>` (typically `m13_4b_receipt.json`)
2. **Single bundle (`--bundle-json <path>`):**
   ```json
   {
     "schema_version": "m13_4b_v2",
     "pre_exec": { "...": "..." },
     "g6_audit": { "...": "..." },
     "runs": {
       "R1_A_close": { "...": "..." },
       "...": "..."
     },
     "summary": { "... optional ..." }
   }
   ```

---

## 2. Frozen 12-Run Roster (`run_key`)

| `run_key` | `rung` | `arm` | `Nr × Nz × Ny` | `R_cigar` | `h_rz_cigar` | `dt_solver_fpi` | `T_fpi` | `N_snap` (`dt_rec=0.05`) | Dual-shell bal limit | `kk_traces` required |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `R1_A_close` | `R1` | `A_close` | `168 × 336 × 24` | `31.5` | `0.1875` | `0.0050` | `10.0` | `201` | `< 5e-3` | Yes (`dt=0.005`, `N_w=1601`) |
| `R1_A_far` | `R1` | `A_far` | `168 × 336 × 24` | `31.5` | `0.1875` | `0.0050` | `10.0` | `201` | `< 5e-3` | Yes (`dt=0.005`, `N_w=1601`) |
| `R1_C_rebound` | `R1` | `C_rebound` | `168 × 336 × 24` | `31.5` | `0.1875` | `0.0050` | `10.0` | `201` | `< 5e-3` | No (`null`) |
| `R1_S_single` | `R1` | `S_single` | `168 × 336 × 24` | `31.5` | `0.1875` | `0.0050` | `10.0` | `201` | `< 5e-3` (comoving) | No (`null`) |
| `R2_A_close` | `R2` | `A_close` | `224 × 448 × 24` | `31.5` | `0.140625` | `0.0050` | `10.0` | `201` | `< 3e-3` | Yes (`dt=0.005`, `N_w=1601`) |
| `R2_A_far` | `R2` | `A_far` | `224 × 448 × 24` | `31.5` | `0.140625` | `0.0050` | `10.0` | `201` | `< 3e-3` | Yes (`dt=0.005`, `N_w=1601`) |
| `R2_C_rebound` | `R2` | `C_rebound` | `224 × 448 × 24` | `31.5` | `0.140625` | `0.0050` | `10.0` | `201` | `< 3e-3` | No (`null`) |
| `R2_y_A_close` | `R2_y` | `A_close` | `168 × 336 × 48` | `31.5` | `0.1875` | `0.0050` | `10.0` | `201` | `< 5e-3` | No (`null`) |
| `dt2_A_close` | `dt2` | `A_close` | `224 × 448 × 24` | `31.5` | `0.140625` | `0.0025` | `5.0` | `101` | `< 3e-3` | No (`null`) |
| `R3_A_close` | `R3` | `A_close` | `192 × 384 × 24` | `36.0` | `0.1875` | `0.0050` | `10.0` | `201` | `< 5e-3` | No (`null`) |
| `G6_A_close` | `G6` | `A_close` | `168 × 336 × 24` | `31.5` | `0.1875` | `0.0025` (`4000` steps) | `10.0` | `201` | `< 5e-3` | Yes (`dt=0.005`, `N_w=1601`, every 2nd step) |
| `G6_C_rebound` | `G6` | `C_rebound` | `168 × 336 × 24` | `31.5` | `0.1875` | `0.0025` (`4000` steps) | `10.0` | `201` | `< 5e-3` | No (`null`) |

Fixed conformal half-depth: `Y_cigar = 1.153731`, `dy_cigar = 2 * Y_cigar / Ny` (`0.09614425` for `Ny=24`, `0.048072125` for `Ny=48`).

---

## 3. `pre_exec.json` (Pre-Execution Unit & Static Face-BC Checks)

```json
{
  "schema_version": "m13_4b_v2",
  "pure_gauge_max_err_e": 1.2e-13,
  "pure_gauge_max_err_S": 2.4e-13,
  "pure_gauge_max_err_Q": 8.5e-14,
  "face_bc_minus_Y_ok": true,
  "face_bc_minus_Y_err": 0.0,
  "face_bc_plus_Y_ok": true,
  "face_bc_plus_Y_err": 1.5e-14,
  "gauss_conservation_unit_ok": true,
  "variational_energy_work_unit_ok": true,
  "triple_charge_unit_ok": true
}
```
Required for G1: all three `pure_gauge_max_err_* < 1e-10`, `face_bc_*_err < 1e-10` (if provided), and all five `*_ok` flags strictly `true`.

---

## 4. `g6_audit.json` (Independent 2nd-Agent Metadata & Static Audit)

```json
{
  "schema_version": "m13_4b_v2",
  "integrator": "staggered_leapfrog_midpoint_cs_2nd_order",
  "native_dt_fpi": 0.0025,
  "native_dt_pinned_pre_exec": true,
  "equation_to_code_fidelity_ok": true,
  "uncorrected_bug_exposed": false
}
```
Required for G6: `native_dt_fpi == 0.0025`, `native_dt_pinned_pre_exec == true`, `equation_to_code_fidelity_ok == true`, `uncorrected_bug_exposed == false`.

---

## 5. Raw Run Record (`raw/<run_key>.json`)

```json
{
  "schema_version": "m13_4b_v2",
  "run_key": "R2_A_close",
  "rung": "R2",
  "arm": "A_close",
  "grid": {
    "Nr": 224,
    "Nz": 448,
    "Ny": 24,
    "R_cigar": 31.5,
    "Y_cigar": 1.153731,
    "h_rz_cigar": 0.140625,
    "dy_cigar": 0.09614425,
    "dt_solver_fpi": 0.005,
    "dt_rec_fpi": 0.05,
    "T_fpi": 10.0
  },
  "H0": 24.5,
  "W_proj_seed": 1.2e-5,
  "per_step_extrema": {
    "n_steps": 2000,
    "max_pre_gauss_resid": 3.5e-7,
    "max_post_gauss_resid": 4.2e-11,
    "max_pcg_resid": 8.1e-11,
    "W_proj_evol": 2.1e-4,
    "W_proj_evol_t5": 1.6e-4,
    "max_balance_r1": 4.5e-4,
    "max_balance_r2": 3.8e-4,
    "max_balance_com": null,
    "W2_win_step": 10.2,
    "max_high_k_frac": 0.0042,
    "min_core_rms_width_cigar": 0.85
  },
  "series": { "... column arrays of exact length N_snap ..." },
  "kk_traces": { "... matched dt=0.005 traces or null ..." }
}
```

### 5.1 `per_step_extrema` (computed at EVERY solver step, never snapshot-only)

| Field | Required on | Definition & Gate |
| --- | --- | --- |
| `n_steps` | all 12 | Exact integer `round(T_fpi / dt_solver_fpi)` (`2000` on primary, `4000` on `G6`) |
| `max_pre_gauss_resid` | all 12 | Finite `>= 0` |
| `max_post_gauss_resid` | all 12 | Per-step max `||G_h||_2 / Q_scale(t)` (`>= 0`, gated `< 1e-8`) |
| `max_pcg_resid` | all 12 | Finite `>= 0` |
| `W_proj_evol` | all 12 | Cumulative evolution projection work over `(0, T]` excluding $t=0$ seed solve (`>= 0`, `W_proj_evol / H0 < 1e-3`, equals `series.W_proj_evol_cum[-1]` within `1e-12`). `R1 -> R2` and `R1 -> R2_y` are reported only; `R2 -> dt2` on `[0, 5.0]` is gated non-increasing OR both `< 1e-6` |
| `W_proj_evol_t5` | optional (recommended on `T=10` runs) | Cumulative evolution projection work over `(0, 5.0]` (cross-checked against `series.W_proj_evol_cum[100]`) |
| `max_balance_r1`, `max_balance_r2` | all 11 pair runs (`null` on `S_single`) | Per-step $\max_t |H_{\chi_k}(t) + W_{\chi_k}(t) - H_{\chi_k}(0)| / H_0$, gated `< 5e-3` (`R1`/`R2_y`/`R3`/`G6`) or `< 3e-3` (`R2`/`dt2`), cross-checked `>=` snapshot balance |
| `max_balance_com` | `R1_S_single` (`null` on pair runs) | Per-step comoving balance residual, gated `< 5e-3`, cross-checked `>=` snapshot balance |
| `W2_win_step` | scored radiation runs (`R1/R2 A_close, A_far`, `G6 A_close`) | Exact per-step $w^2$-windowed outward flux on `[1.50, 9.50]` accumulated directly from full grid Poynting vector $\mathbf{S}$ |
| `max_high_k_frac` | all 12 | Per-step max top-25% Nyquist energy fraction `/ H0`, gated `< 0.02` (`R1 -> R2` on `A_close`: non-growing OR both `< 1e-4`), cross-checked `>=` snapshot max |
| `min_core_rms_width_cigar` | all 12 | Per-step min 3D instanton-density core RMS radius (cigar units, integrated over $y$) while cores persist, gated `>= 4 * h_rz_cigar`, cross-checked `<=` snapshot min |

### 5.2 `series` (uniform `dt_rec = 0.05`, exact length `201` for `T=10.0`, `101` for `T=5.0`)

| Key | Type & Nullability | Physical Definition |
| --- | --- | --- |
| `t` | `float[N]` | Exact `0.05 * i` (`i = 0..N-1`) |
| `H_chi1`, `H_chi2` | `float[N]` on pair runs (`null` on `S_single`) | Enclosed gauge + Wilson energy inside quintic taper $\chi_1$ ($r_1=1.50$) and $\chi_2$ ($r_2=1.90$) |
| `W_chi1`, `W_chi2` | `float[N]` on pair runs (`null` on `S_single`) | Independently integrated outward stress-shell work (`W_chi_k[0] == 0.0`) |
| `H_com`, `W_com` | `float[N]` on `S_single` (`null` on pair runs) | Comoving enclosed energy and independently integrated comoving outward flux (`W_com[0] == 0.0`, $r_{\mathrm{com}}=1.50$ centered at $z_c(t) = 0.25 t$) |
| `P2_out`, `P2_in` | `float[N]` on pair runs (`null` on `S_single`) | Instantaneous outbound ($\ge 0$) and inbound ($\ge 0$) radial shell power on $r_2$ |
| `W2_in` | `float[N]` on pair runs (`null` on `S_single`) | Cumulative inbound shell energy on $r_2$ (`W2_in[0] == 0.0`, non-decreasing, gated `W2_in[-1]/H0 < 0.02`) |
| `max_e_chi1` | `float[N]` on pair runs (`null` on `S_single`) | Peak energy density inside $\chi_1$ (`max_e_chi1[0] > 0`) |
| `Q_dP`, `Q_FF` | `float[N]` on all 12 | Global discrete closed-form $\int d_h P_h/(2\pi)$ and direct Symanzik-improved lattice $\int \mathrm{tr}(F\wedge F)/(8\pi^2)$ |
| `B_U` | `int[N]` on all 12 | Global independent Wilson-line degree $\deg(U)$ |
| `Q_dP_left`, `Q_dP_right` | `float[N]` on pair runs (`null` on `S_single`) | Half-space $Q_{dP}$ in $z<0$ (`left`) and $z>0$ (`right`) |
| `Q_dP_omega_L` | `float[N]` on pair runs (`null` on `S_single`) | Left-half-ball charge inside $\Omega_L = \{r < r_2, z < 0\}$; gated by half-ball balance $\|(Q_{dP,\Omega_L}(0) - Q_{dP,\Omega_L}(T)) - (\Delta Q_{\mathrm{mid}} + \Delta Q_{\mathrm{outer}})\| \le 0.02$ (Priority 1 if violated) |
| `half_deg_L`, `half_deg_R` | `(int\|null)[N]` on annihilation runs (`null` optional elsewhere) | Half-space Wilson degrees; read at $t=T$ **only** when all 3 fade clauses pass (`H_chi1(T)/H0 < 0.15`, `peak_e_ratio < 0.10`, finite `t_ann`) |
| `F_mid`, `Q_mid_cum` | `float[N]` on pair runs (`null` on `S_single`) | Instantaneous midplane charge flux across $\{z=0, \rho < r_2\}$ and solver-cadence cumulative signed transfer $\Delta Q_{\mathrm{mid}}(t)$ (`Q_mid_cum[0] == 0.0`) |
| `F_outer`, `Q_outer_cum` | `float[N]` on pair runs (`null` on `S_single`) | Instantaneous outer-hemisphere charge flux across $\{r = r_2, z < 0\}$ and solver-cadence cumulative outer transfer $\Delta Q_{\mathrm{outer}}(t)$ (`Q_outer_cum[0] == 0.0`) |
| `min_z0_antipode` | `float[N]` on pair runs (`null` on `S_single`) | $\min_{z=0} |1 + \frac{1}{2}\mathrm{tr}\,U(t)|$; read at $t=T$ **only** post-fade (never routes to P1 if any fade clause fails) |
| `z_core_1`, `z_core_2` | `(float\|null)[N]` | Core centroids ($f_\pi^{-1}$): `(z_+, z_-)` on `A_*` (required finite while `|Q_dP_left|>0.15`, `|Q_dP_right|>0.15`); `(z_L, z_R)` on `C_rebound` (`null` allowed in physical merger); `z_core_1 = z_core(t)` finite at all $t$ on `S_single` (`z_core_2 = null`) |
| `H_U_cores` | `(float\|null)[N]` on `C_rebound` (`null` elsewhere) | Energy inside union of two radius-`1.20` core balls $B_{1.20}(z_L(t)) \cup B_{1.20}(z_R(t))$ counted once (`null` allowed if merged) |
| `high_k_frac` | `float[N]` on all 12 | Snapshot top-25% Nyquist tail fraction `/ H0` |
| `core_rms_width_cigar` | `(float\|null)[N]` on all 12 | Snapshot minimum active 3D instanton core RMS radius in cigar units (`null` permitted only after all cores fade on annihilation runs) |
| `W_proj_evol_cum` | `float[N]` on all 12 | Cumulative evolution projection work (`W_proj_evol_cum[0] == 0.0`, non-decreasing, excludes $t=0$ seed) |

### 5.3 `kk_traces` (Matched `dt = 0.005`, `N_w = 1601` Parallel-Transported Modal Traces on `[1.50, 9.50]`)

Required identically (`dt_fpi = 0.005`, `N_w = 1601`) on `R1_A_close`, `R1_A_far`, `R2_A_close`, `R2_A_far` (every step) AND `G6_A_close` (every 2nd step of `native_dt = 0.0025`).

```json
{
  "r1_fpi": 1.50,
  "r2_fpi": 1.90,
  "t_start_fpi": 1.50,
  "t_end_fpi": 9.50,
  "dt_fpi": 0.005,
  "N_w": 1601,
  "t": [1.50, 1.505, "..."],
  "kk_masses_fpi": {
    "pion": 1.5105,
    "singlet": 0.0,
    "vector": [8.3903, 14.2, 20.1, 26.0, 31.9]
  },
  "channels": [
    {
      "id": "pion_n0_l1_p0",
      "species": "pion",
      "n": 0,
      "ell": 1,
      "mass_fpi": 1.5105,
      "phase_component": "E",
      "E_r1": ["... length 1601 ..."],
      "F_r1": ["... length 1601 ..."],
      "E_r2": ["... length 1601 ..."],
      "F_r2": ["... length 1601 ..."]
    }
  ],
  "remainder_flux_r2": ["... length 1601 (directly evaluated orthogonal-complement power on r2) ..."]
}
```

**Exact frozen G3 spectral protocol (identical on primary & `G6`):**
- **Axisymmetric modal basis & `phase_component`:**
  - `pion` and `vec_y` ($P_\ell(\cos\theta)$, $\ell = 0..8$): `phase_component = "E"` ($X = E_y$).
  - `vec_ph` / `TE1`/`TE2` ($P_\ell^1(\cos\theta)$, $\ell = 1..8$): `phase_component = "E"` ($X = E_\varphi$).
  - `vec_th` / `TM1`/`TM2` ($P_\ell^1(\cos\theta)$, $\ell = 1..8$): `phase_component = "F"` ($X = \mathcal{F}_{r\theta} = -F_{\rho z}$).
  - If `phase_component` is omitted, defaults to `"F"` when `"_th_"` or `"_TM"` is in `id`, else `"E"` (solvers emit explicit `"E"` or `"F"`).
- **Hann taper & DFT:** $w_j = \sin^2(\pi j / (N_w - 1))$ applied to BOTH $E$ and $F$; $\hat X[k] = \sum_{j=0}^{N_w-1} w_j X_j e^{-i 2\pi k j / N_w}$ with exact DFT frequency spacing $\Delta\omega = 2\pi / (N_w \Delta t) = 0.784908\ f_\pi$ ($N_w = 1601$, $\Delta t = 0.005$); one-sided bin power $\mathcal{P}_{2,c}[k] = \frac{\Delta t}{N_w} g_k \mathrm{Re}(\hat E_{2,c}[k] \hat F_{2,c}[k]^*)$ ($g_0 = 1$, $g_k = 2$ for $k = 1..800$).
- **Two-part non-tautological Parseval (P1 on primary, P2 on `G6`):**
  1. Resolved time-vs-spectral: $|W_{2,\mathrm{win}}^{\mathrm{res,spec}} - W_{2,\mathrm{win}}^{\mathrm{res,time}}| / H_0 < 10^{-10}$, where $W_{2,\mathrm{win}}^{\mathrm{res,time}} = \Delta t \sum_j w_j^2 \sum_c E_{2,c}(t_j) F_{2,c}(t_j)$.
  2. Total orthogonal-complement closure: $|(W_{2,\mathrm{win}}^{\mathrm{res,spec}} + \Delta t \sum_j w_j^2 P_{2,\mathrm{rem}}(t_j)) - W_{2,\mathrm{win}}^{\mathrm{step}}| / H_0 < 10^{-3}$.
- **Single-component cross-spectrum & sequential unwrap from $k_{\min} = \min\{k : \omega_k > M_c\}$:**
  - $C_{12,c}[k] = \hat X_{1,c}[k]\,\hat X_{2,c}[k]^*$ on the channel's `phase_component`.
  - Unwrap from $\Delta\phi[k_{\min}] = \phi_0[k_{\min}]$ (principal value in $(-\pi, \pi]$) via $\Delta\phi[k] = \Delta\phi[k-1] + \mathrm{wrap}_{(-\pi,\pi]}(\phi_0[k] - \phi_0[k-1])$.
  - A bin $k$ is branch-ambiguous (excluded from propagating numerator, stays in positive denominator) if $\Delta\phi[k] \le 0$ (**that bin only**; unwrapping continues upward and interior neighbor check still requires $k-1, k, k+1$ all unambiguous) OR if reached through an unwrap step $|\mathrm{wrap}_{(-\pi,\pi]}(\phi_0[k] - \phi_0[k-1])| \ge 0.75\pi$ (**that bin and every bin above it**).
- **Centered group delay & exact spherical-Hankel $h_\ell^{(1)}$ Wronskian inversion:**
  - Evaluated ONLY on **interior** unambiguous bins $k > k_{\min}$ with unambiguous neighbors $k \pm 1$ (the lowest bin $k_{\min}$ stays in the positive denominator):
    $$\tau_g[k] = \frac{\Delta\phi[k+1] - \Delta\phi[k-1]}{2\Delta\omega}, \qquad \sigma_\tau[k] = \frac{1}{2}\left|\frac{\Delta\phi[k+1] - \Delta\phi[k]}{\Delta\omega} - \frac{\Delta\phi[k] - \Delta\phi[k-1]}{\Delta\omega}\right|.$$
  - Solve $\Phi_\ell(k_{\mathrm{eff}}) = \int_{k_{\mathrm{eff}} r_1}^{k_{\mathrm{eff}} r_2} \frac{dx}{x^2(j_\ell(x)^2 + y_\ell(x)^2)} = \Delta\phi[k]$ (32-point Gauss–Legendre using exact polynomial $x^2(j_\ell^2 + y_\ell^2)$).
  - Propagating numerator counts ONLY eligible `pion`/`vector` ($n \le 5, \ell \le 8$) interior unambiguous bins with $\mathcal{P}_{2,c}[k] > 0$, $\tau_g[k] - \sigma_\tau[k] > 0$, and $|\omega_k^2 - k_{\mathrm{eff}}[k]^2 - M_c^2|/\omega_k^2 \le 0.15$.
  - Positive denominator sums $\max(0, \mathcal{P}_{2,c}[k])$ over ALL channels (`pion`, `vector`, `singlet`, `unresolved`) and ALL bins $k = 0..800$ plus $\Delta t \sum_j w_j^2 \max(0, P_{2,\mathrm{rem}}(t_j))$.

---

## 6. Summary (`m13_4b_summary.json`) & Receipt (`m13_4b_receipt.json`)

### 6.1 `m13_4b_summary.json`
```json
{
  "schema_version": "m13_4b_v2",
  "verdict": "ANNIHILATION TO RADIATION ON 5D PARENT P282",
  "priority": 3,
  "priority_label": "3",
  "gates": {
    "G1": true,
    "G2": true,
    "G3": true,
    "G4": true,
    "G5": true,
    "G6": true
  },
  "scalars": {
    "R2_A_close_W2_over_H0": 0.78,
    "R2_A_close_H_chi1_over_H0": 0.05,
    "R2_A_close_W2_win_over_H0": 0.41,
    "R2_A_close_kk_verified_pos_share": 0.85,
    "R2_A_close_singlet_pos_share": 0.07,
    "R2_A_close_t_ann": 2.25,
    "R2_A_far_W2_over_H0": 0.76,
    "R2_A_far_H_chi1_over_H0": 0.052,
    "R2_A_far_W2_win_over_H0": 0.40,
    "R2_A_far_kk_verified_pos_share": 0.85,
    "R2_A_far_singlet_pos_share": 0.07,
    "R2_A_far_t_ann": 3.15,
    "t_ann_diff": 0.90,
    "signed_clock_sep": 0.80,
    "R2_C_rebound_d0": 1.20,
    "R2_C_rebound_d_late": 1.62,
    "R2_C_rebound_d_rebound": 0.90,
    "R2_C_rebound_out_of_core_frac": 0.08
  }
}
```
The 5 exhaustive verdicts (strict `IF / ELSE IF`, zero dead zones):

| `priority` | `priority_label` | `verdict` | Routing summary |
| --- | --- | --- | --- |
| `1` | `"1"` | `"INCONCLUSIVE — NUMERICS"` | Any G1/G4/integrity failure (incl. `C_rebound` global $Q = +2 \pm 0.02, B_U = +2$, `R1`/`R2` `C_rebound` rebound or out-of-core `< 0.25` disagreement, `A_far` `R1`/`R2` unwinding disagreement, half-ball balance `> 0.02`, post-fade `min_z0_antipode < 0.15`, Parseval) |
| `2` | `"2"` | `"AUDIT CONFLICT — UNRESOLVED"` | Primary integrity clean while any `G6` check or summary replay fails |
| `3` | `"3"` | `"ANNIHILATION TO RADIATION ON 5D PARENT P282"` | Primary + `G6` clean AND all physical predicates of `G2`, `G3`, `G5` pass |
| `4` | `"4a"` | `"CONTROL CONTRAST NOT ESTABLISHED"` | Primary + `G6` clean AND `G2`, `G3` physical pass while ONLY `G5` physical fails (half-space charges, `d_late - d_min >= 0.40`, `d_late > d(0)+0.10`, or out-of-core `< 0.25`) |
| `5` | `"4b"` | `"HONEST NEGATIVE / ALTERNATIVE"` | Primary + `G6` clean while any `G2` or `G3` physical predicate fails (incl. post-fade `min_z0_antipode >= 0.15` with non-`(0,0)` half-degrees, failed fade/oscillon with any `min_z0_antipode`, low KK share, etc.), with or without `G5` |

### 6.2 `m13_4b_receipt.json`
```json
{
  "schema_version": "m13_4b_v2",
  "commit_pin": "<git-sha>",
  "files": {
    "pre_exec.json": {"sha256": "<64-hex>", "bytes": 320},
    "g6_audit.json": {"sha256": "<64-hex>", "bytes": 210},
    "raw/R1_A_close.json": {"sha256": "<64-hex>", "bytes": 123456}
  }
}
```
When `--receipt-json` is passed with `--data-dir`, every file entry is SHA-256 and byte-length verified, and all 12 raw run files plus `pre_exec.json` and `g6_audit.json` must be covered by the receipt.
