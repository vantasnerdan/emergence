module

public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

@[expose] public section

/-!
# P286 (Row 22): 6D AdS_6 Holographic Wilson Loop & ANO Dual-Superconductor Confinement

Attempt 0002 separates the asymptotic force decay rate from a bulk glueball
eigenvalue. The algebra here supplies no identification with a glueball.

Machine-checked theorems for `P286` on `P282`'s UV-capped vacuum 6D Einstein `AdS_6` soliton cigar:
1. **Beltrami first integral & IR area-law lower bound:**
   For `a(s) > 0`, `H = a^3 / sqrt(a^2 + s'^2) > 0`, `H <= a^2` (equality iff `s' = 0`),
   exact turning-point identity `H(a, s') = a_0^2`, and the Nambu-Goto pointwise/area-law
   linear confinement lower bound `T_s a_0^2 L <= T_s L * a sqrt(a^2 + s'^2)` whenever
   `a(s) >= a_0 > 0` (enforced by `P282`'s smooth IR cigar cap `cosh(5s/2) >= 1`).
2. **Absence of linear confinement in pure AdS (`a_min = 0`):**
   Scale invariance of `V * L = -c T_s` and strict non-existence of any positive IR string tension
   `sigma > 0` (for every `sigma > 0`, there exists `L > 0` with `F_AdS(L) = c T_s / L^2 < sigma`).
3. **Exact Bogomol'nyi completion of squares for the ANO dual-superconductor flux tube:**
   Exact algebraic square-completion for both vortex (`+`) and antivortex (`-`) signs at
   `lambda_tilde = 1/2` (`kappa_GL = 1`), pointwise lower bound `E_BPS >= |J_top|`, exact
   saturation iff both first-order BPS equations hold, integrated bound `T_n >= pi |n| v^2`,
   and Type-I (`lambda_tilde < 1/2`) vs Type-II (`lambda_tilde > 1/2`) quartic energy shift.
4. **Cornell potential monotonicity, Bachas concavity, force convexity & positivity:**
   For `V(L) = -alpha / L + sigma * L + C` (`alpha, sigma > 0`), `F(L) = alpha / L^2 + sigma > sigma > 0`,
   strict monotonicity of `V`, strict Bachas midpoint concavity of `V` (`V''(L) = -2 alpha / L^3 < 0`),
   strict midpoint convexity and decrease of `F` (`F''(L) = 6 alpha / L^4 > 0`), and the
   asymptotic slope-force sandwich `(V(L) - C) / L < sigma < F(L)`.
-/

namespace Emergence.AdS6Confinement

-- ---------------------------------------------------------------------------
-- 1. Nambu-Goto Beltrami First Integral & IR Area-Law Lower Bound
-- ---------------------------------------------------------------------------

/-- Beltrami first integral `H = a^3 / sqrt(a^2 + sp^2)` is strictly positive for any `a > 0`. -/
theorem beltrami_first_integral_pos {a sp : ℝ} (ha : 0 < a) :
    0 < a ^ 3 / Real.sqrt (a ^ 2 + sp ^ 2) := by
  have hrad : 0 < a ^ 2 + sp ^ 2 := by positivity
  have hsq : 0 < Real.sqrt (a ^ 2 + sp ^ 2) := Real.sqrt_pos.mpr hrad
  positivity

/-- Beltrami upper bound `H = a^3 / sqrt(a^2 + sp^2) <= a^2`, saturated iff `sp = 0`
(the symmetric hanging-string turning point). -/
theorem beltrami_first_integral_le_sq {a sp : ℝ} (ha : 0 < a) :
    a ^ 3 / Real.sqrt (a ^ 2 + sp ^ 2) ≤ a ^ 2 ∧
    (a ^ 3 / Real.sqrt (a ^ 2 + sp ^ 2) = a ^ 2 ↔ sp = 0) := by
  have hrad : 0 < a ^ 2 + sp ^ 2 := by positivity
  have hsq_pos : 0 < Real.sqrt (a ^ 2 + sp ^ 2) := Real.sqrt_pos.mpr hrad
  have ha_le : a ≤ Real.sqrt (a ^ 2 + sp ^ 2) :=
    calc a = Real.sqrt (a ^ 2) := (Real.sqrt_sq ha.le).symm
      _ ≤ Real.sqrt (a ^ 2 + sp ^ 2) := Real.sqrt_le_sqrt (by linarith [sq_nonneg sp])
  constructor
  · rw [div_le_iff₀ hsq_pos]
    nlinarith [sq_pos_of_pos ha]
  · constructor
    · intro heq
      have hmul : a ^ 3 = a ^ 2 * Real.sqrt (a ^ 2 + sp ^ 2) := (div_eq_iff hsq_pos.ne').mp heq
      have ha_eq : a = Real.sqrt (a ^ 2 + sp ^ 2) := by
        have h2 : 0 < a ^ 2 := sq_pos_of_pos ha
        have h3 : a ^ 2 * a = a ^ 2 * Real.sqrt (a ^ 2 + sp ^ 2) := by linarith [show a ^ 3 = a ^ 2 * a by ring]
        exact mul_left_cancel₀ h2.ne' h3
      have hsq_eq : a ^ 2 = a ^ 2 + sp ^ 2 := by
        calc a ^ 2 = (Real.sqrt (a ^ 2 + sp ^ 2)) ^ 2 := by rw [← ha_eq]
          _ = a ^ 2 + sp ^ 2 := Real.sq_sqrt hrad.le
      have hsp2 : sp ^ 2 = 0 := by linarith
      exact sq_eq_zero_iff.mp hsp2
    · intro hsp
      subst hsp
      simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, add_zero,
        Real.sqrt_sq ha.le]
      field_simp

/-- Exact turning-point Beltrami identity: for `0 < a0 <= a` and `sp2 = a^2 (a^4 - a0^4) / a0^4`,
we have `sp2 >= 0` and `a^3 / sqrt(a^2 + sp2) = a0^2`. -/
theorem beltrami_turning_point_identity {a a0 : ℝ} (ha0 : 0 < a0) (hle : a0 ≤ a) :
    let sp2 := a ^ 2 * (a ^ 4 - a0 ^ 4) / a0 ^ 4
    0 ≤ sp2 ∧ a ^ 3 / Real.sqrt (a ^ 2 + sp2) = a0 ^ 2 := by
  dsimp only
  have ha : 0 < a := lt_of_lt_of_le ha0 hle
  have ha04 : 0 < a0 ^ 4 := by positivity
  have hpow : a0 ^ 4 ≤ a ^ 4 := by
    have h2 : a0 ^ 2 ≤ a ^ 2 := by nlinarith
    nlinarith
  have hsp2 : 0 ≤ a ^ 2 * (a ^ 4 - a0 ^ 4) / a0 ^ 4 :=
    div_nonneg (mul_nonneg (sq_nonneg a) (sub_nonneg.mpr hpow)) ha04.le
  refine ⟨hsp2, ?_⟩
  have hsum : a ^ 2 + a ^ 2 * (a ^ 4 - a0 ^ 4) / a0 ^ 4 = (a ^ 3 / a0 ^ 2) ^ 2 := by
    field_simp
    ring
  rw [hsum, Real.sqrt_sq (by positivity : 0 ≤ a ^ 3 / a0 ^ 2)]
  field_simp

/-- Pointwise Nambu-Goto worldsheet lower bound & IR area-law confinement theorem:
whenever a warped background has a strictly positive IR floor `a >= a0 > 0`, the hanging-string
energy density satisfies `a sqrt(a^2 + sp^2) >= a^2 >= a0^2`, forcing `T_s a0^2 L <= T_s L * a sqrt(a^2 + sp^2)`. -/
theorem nambu_goto_ir_area_law_lower_bound {T_s L a a0 sp : ℝ}
    (hT : 0 < T_s) (hL : 0 < L) (ha0 : 0 < a0) (hfloor : a0 ≤ a) :
    a0 ^ 2 ≤ a * Real.sqrt (a ^ 2 + sp ^ 2) ∧
    T_s * a0 ^ 2 * L ≤ T_s * (a * Real.sqrt (a ^ 2 + sp ^ 2)) * L := by
  have ha : 0 < a := lt_of_lt_of_le ha0 hfloor
  have h1 : a ≤ Real.sqrt (a ^ 2 + sp ^ 2) :=
    calc a = Real.sqrt (a ^ 2) := (Real.sqrt_sq ha.le).symm
      _ ≤ Real.sqrt (a ^ 2 + sp ^ 2) := Real.sqrt_le_sqrt (by linarith [sq_nonneg sp])
  have h2 : a0 ^ 2 ≤ a ^ 2 := by nlinarith
  have h3 : a ^ 2 ≤ a * Real.sqrt (a ^ 2 + sp ^ 2) := by nlinarith
  have hbase : a0 ^ 2 ≤ a * Real.sqrt (a ^ 2 + sp ^ 2) := le_trans h2 h3
  refine ⟨hbase, ?_⟩
  have hTL : 0 < T_s * L := mul_pos hT hL
  nlinarith

/-- Smooth IR cigar cap of `P282`'s 6D `AdS_6` soliton: `cosh(5 s / 2) >= 1` for all real `s`,
guaranteeing a strictly positive IR warp floor `a(0) = 1 > 0`. -/
theorem ads6_cigar_cosh_floor (s : ℝ) : (1 : ℝ) ≤ Real.cosh (5 * s / 2) := by
  rw [Real.cosh_eq, Real.exp_neg]
  have he : 0 < Real.exp (5 * s / 2) := Real.exp_pos _
  have hinv : Real.exp (5 * s / 2) * (Real.exp (5 * s / 2))⁻¹ = 1 := mul_inv_cancel₀ he.ne'
  have hsq : 0 ≤ (Real.exp (5 * s / 2) - 1) ^ 2 := sq_nonneg _
  have hmul : 2 * Real.exp (5 * s / 2) ≤ (Real.exp (5 * s / 2) + (Real.exp (5 * s / 2))⁻¹) * Real.exp (5 * s / 2) := by
    have : (Real.exp (5 * s / 2) + (Real.exp (5 * s / 2))⁻¹) * Real.exp (5 * s / 2) =
        (Real.exp (5 * s / 2)) ^ 2 + 1 := by
      calc (Real.exp (5 * s / 2) + (Real.exp (5 * s / 2))⁻¹) * Real.exp (5 * s / 2)
          = (Real.exp (5 * s / 2)) ^ 2 + (Real.exp (5 * s / 2))⁻¹ * Real.exp (5 * s / 2) := by ring
        _ = (Real.exp (5 * s / 2)) ^ 2 + Real.exp (5 * s / 2) * (Real.exp (5 * s / 2))⁻¹ := by ring
        _ = (Real.exp (5 * s / 2)) ^ 2 + 1 := by rw [hinv]
    nlinarith
  nlinarith

-- ---------------------------------------------------------------------------
-- 2. Absence of Linear Confinement in Pure AdS (a_min = 0)
-- ---------------------------------------------------------------------------

/-- Scale invariance of pure-AdS Coulomb Wilson loop (`a_min = 0`): under radial rescaling
`r_* -> lam * r_*` (`lam > 0`), `L -> L / lam` and `V -> lam * V`, keeping `V * L = -c * T_s` invariant. -/
theorem pure_ads_scale_invariant_coulomb {c T_s L0 rstar lam : ℝ}
    (hL0 : L0 ≠ 0) (hr : rstar ≠ 0) (hlam : lam ≠ 0) :
    let L_scaled := L0 / (lam * rstar)
    let V_scaled := -(c * T_s) * (lam * rstar) / L0
    V_scaled * L_scaled = -(c * T_s) := by
  dsimp only
  field_simp

/-- Absence of linear confinement in pure AdS (`a_min = 0`): for any `c > 0`, `T_s > 0`, and ANY
candidate positive linear string tension `sigma > 0`, there exists `L > 0` where the pure-AdS
force `F_AdS(L) = c T_s / L^2` drops strictly below `sigma` and `V_AdS(L) / L < 0 < sigma`. -/
theorem pure_ads_no_linear_confinement {c T_s sigma : ℝ}
    (hc : 0 < c) (hT : 0 < T_s) (hsig : 0 < sigma) :
    ∃ L : ℝ, 0 < L ∧ c * T_s / L ^ 2 < sigma ∧ -(c * T_s) / L / L < 0 := by
  refine ⟨Real.sqrt (c * T_s / sigma) + 1, ?_, ?_, ?_⟩
  · positivity
  · have hpos : 0 < c * T_s / sigma := by positivity
    have hL : 0 < Real.sqrt (c * T_s / sigma) + 1 := by positivity
    have hsq_gt : c * T_s / sigma < (Real.sqrt (c * T_s / sigma) + 1) ^ 2 := by
      have hsr : 0 ≤ Real.sqrt (c * T_s / sigma) := Real.sqrt_nonneg _
      have hsq : (Real.sqrt (c * T_s / sigma)) ^ 2 = c * T_s / sigma := Real.sq_sqrt hpos.le
      nlinarith
    rw [div_lt_iff₀ (sq_pos_of_pos hL)]
    have hmul := (div_lt_iff₀ hsig).mp hsq_gt
    linarith
  · have hL : 0 < Real.sqrt (c * T_s / sigma) + 1 := by positivity
    have hnum : 0 < c * T_s := mul_pos hc hT
    have h1 : -(c * T_s) / (Real.sqrt (c * T_s / sigma) + 1) / (Real.sqrt (c * T_s / sigma) + 1) =
        -((c * T_s) / (Real.sqrt (c * T_s / sigma) + 1) ^ 2) := by
      field_simp
    rw [h1]
    linarith [div_pos hnum (sq_pos_of_pos hL)]

-- ---------------------------------------------------------------------------
-- 3. Dual-Superconductor ANO Bogomol'nyi Completion of Squares
-- ---------------------------------------------------------------------------

/-- Exact Bogomol'nyi completion of squares (`+` branch, vortex `n > 0`) for the ANO
dual-superconductor radial energy density at `lambda_tilde = 1/2` (`kappa_GL = 1`):
`E_BPS = (1/2)(B - (1 - f^2)/2)^2 + (1/2)(f_r - w)^2 + ((1 - f^2)/2 * B + w * f_r)`. -/
theorem ano_bogomolnyi_completion_plus (B f_r w f : ℝ) :
    (1 / 2 : ℝ) * B ^ 2 + (1 / 2) * f_r ^ 2 + (1 / 2) * w ^ 2 + (1 / 8) * (f ^ 2 - 1) ^ 2 =
    (1 / 2) * (B - (1 - f ^ 2) / 2) ^ 2 + (1 / 2) * (f_r - w) ^ 2 +
      ((1 - f ^ 2) / 2 * B + w * f_r) := by
  ring

/-- Exact Bogomol'nyi completion of squares (`-` branch, antivortex `n < 0`) at `lambda_tilde = 1/2`. -/
theorem ano_bogomolnyi_completion_minus (B f_r w f : ℝ) :
    (1 / 2 : ℝ) * B ^ 2 + (1 / 2) * f_r ^ 2 + (1 / 2) * w ^ 2 + (1 / 8) * (f ^ 2 - 1) ^ 2 =
    (1 / 2) * (B + (1 - f ^ 2) / 2) ^ 2 + (1 / 2) * (f_r + w) ^ 2 -
      ((1 - f ^ 2) / 2 * B + w * f_r) := by
  ring

/-- Pointwise Bogomol'nyi lower bound for both signs (`E_BPS >= |J_top|`). -/
theorem ano_bogomolnyi_pointwise_lower_bound (B f_r w f : ℝ) :
    |(1 - f ^ 2) / 2 * B + w * f_r| ≤
      (1 / 2 : ℝ) * B ^ 2 + (1 / 2) * f_r ^ 2 + (1 / 2) * w ^ 2 + (1 / 8) * (f ^ 2 - 1) ^ 2 := by
  rw [abs_le]
  constructor
  · have h := ano_bogomolnyi_completion_minus B f_r w f
    nlinarith [sq_nonneg (B + (1 - f ^ 2) / 2), sq_nonneg (f_r + w)]
  · have h := ano_bogomolnyi_completion_plus B f_r w f
    nlinarith [sq_nonneg (B - (1 - f ^ 2) / 2), sq_nonneg (f_r - w)]

/-- Exact BPS saturation characterization: the Bogomol'nyi squared-residual excess vanishes
if and only if BOTH first-order BPS equations `B = (1 - f^2)/2` and `f_r = w` hold. -/
theorem ano_bps_saturation_iff (B f_r w f : ℝ) :
    ((1 / 2 : ℝ) * (B - (1 - f ^ 2) / 2) ^ 2 + (1 / 2) * (f_r - w) ^ 2 = 0) ↔
    (B = (1 - f ^ 2) / 2 ∧ f_r = w) := by
  constructor
  · intro h
    have h1 : 0 ≤ (B - (1 - f ^ 2) / 2) ^ 2 := sq_nonneg _
    have h2 : 0 ≤ (f_r - w) ^ 2 := sq_nonneg _
    have h1z : (B - (1 - f ^ 2) / 2) ^ 2 = 0 := by linarith
    have h2z : (f_r - w) ^ 2 = 0 := by linarith
    exact ⟨sub_eq_zero.mp (sq_eq_zero_iff.mp h1z), sub_eq_zero.mp (sq_eq_zero_iff.mp h2z)⟩
  · rintro ⟨hB, hf⟩
    rw [hB, hf]
    ring

/-- Integrated Bogomol'nyi tension lower bound `T_n = pi * |n| * v^2 + Delta >= pi * |n| * v^2`,
saturated iff `Delta = 0` (and strictly positive for `n >= 1, v > 0`). -/
theorem ano_integrated_bps_bound {pi_val v n_abs Delta : ℝ}
    (hpi : 0 < pi_val) (hv : 0 < v) (hn : 0 < n_abs) (hD : 0 ≤ Delta) :
    pi_val * n_abs * v ^ 2 ≤ pi_val * n_abs * v ^ 2 + Delta ∧
    0 < pi_val * n_abs * v ^ 2 := by
  exact ⟨by linarith, by positivity⟩

/-- Type-I (`lam < 1/2`) vs Type-II (`lam > 1/2`) quartic energy-density shift relative to BPS:
at fixed profile with `f^2 != 1`, `E(lam) - E(1/2) = (1/4)(lam - 1/2)(f^2 - 1)^2` has the exact
sign of `lam - 1/2`. -/
theorem ano_typeI_vs_typeII_shift {lam f : ℝ} (hf : f ^ 2 ≠ 1) :
    (1 / 4 : ℝ) * lam * (f ^ 2 - 1) ^ 2 - (1 / 8) * (f ^ 2 - 1) ^ 2 =
      (1 / 4) * (lam - 1 / 2) * (f ^ 2 - 1) ^ 2 ∧
    (lam < 1 / 2 → (1 / 4 : ℝ) * (lam - 1 / 2) * (f ^ 2 - 1) ^ 2 < 0) ∧
    (1 / 2 < lam → 0 < (1 / 4 : ℝ) * (lam - 1 / 2) * (f ^ 2 - 1) ^ 2) := by
  have hsq : 0 < (f ^ 2 - 1) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr hf)
  refine ⟨by ring, ?_, ?_⟩
  · intro hlt
    nlinarith
  · intro hgt
    nlinarith

-- ---------------------------------------------------------------------------
-- 4. Cornell Potential Force Positivity, Bachas Concavity & Force Convexity
-- ---------------------------------------------------------------------------

/-- Cornell confining force positivity: for `alpha > 0, sigma > 0, L > 0`,
`F(L) = alpha / L^2 + sigma > sigma > 0`. -/
theorem cornell_force_gt_sigma {alpha sigma L : ℝ}
    (ha : 0 < alpha) (hs : 0 < sigma) (hL : 0 < L) :
    sigma < alpha / L ^ 2 + sigma ∧ 0 < alpha / L ^ 2 + sigma := by
  have hc : 0 < alpha / L ^ 2 := by positivity
  exact ⟨by linarith, by linarith⟩

/-- Cornell potential strict monotonicity and Bachas strict midpoint concavity
(`V(L) = -alpha / L + sigma * L + C`, `V''(L) = -2 alpha / L^3 < 0`):
for `0 < L1 < L2`, `V(L1) < V(L2)` and `(V(L1) + V(L2)) / 2 < V((L1 + L2) / 2)`. -/
theorem cornell_monotone_and_bachas_concave {alpha sigma C L1 L2 : ℝ}
    (ha : 0 < alpha) (hs : 0 < sigma) (hL1 : 0 < L1) (h12 : L1 < L2) :
    let V := fun L : ℝ => -alpha / L + sigma * L + C
    V L1 < V L2 ∧
    (V L1 + V L2) / 2 < V ((L1 + L2) / 2) ∧
    -(2 * alpha) / L1 ^ 3 < 0 := by
  dsimp only
  have hL2 : 0 < L2 := lt_trans hL1 h12
  have hmid : 0 < L1 + L2 := by linarith
  refine ⟨?_, ?_, ?_⟩
  · have hinv : 1 / L2 < 1 / L1 := one_div_lt_one_div_of_lt hL1 h12
    have hterm : -alpha / L1 < -alpha / L2 := by
      have : alpha * (1 / L2) < alpha * (1 / L1) := mul_lt_mul_of_pos_left hinv ha
      have e1 : -alpha / L1 = -(alpha * (1 / L1)) := by ring
      have e2 : -alpha / L2 = -(alpha * (1 / L2)) := by ring
      linarith
    nlinarith
  · -- V((L1+L2)/2) - (V(L1)+V(L2))/2 = alpha * (L2 - L1)^2 / (2 * L1 * L2 * (L1 + L2)) > 0
    have hdiff :
        (-alpha / ((L1 + L2) / 2) + sigma * ((L1 + L2) / 2) + C) -
        ((-alpha / L1 + sigma * L1 + C) + (-alpha / L2 + sigma * L2 + C)) / 2 =
        alpha * (L2 - L1) ^ 2 / (2 * L1 * L2 * (L1 + L2)) := by
      field_simp
      ring
    have hpos : 0 < alpha * (L2 - L1) ^ 2 / (2 * L1 * L2 * (L1 + L2)) := by
      have hsq : 0 < (L2 - L1) ^ 2 := sq_pos_of_pos (sub_pos.mpr h12)
      positivity
    linarith
  · have hden : 0 < L1 ^ 3 := by positivity
    have heq : -(2 * alpha) / L1 ^ 3 = -((2 * alpha) / L1 ^ 3) := by ring
    rw [heq]
    linarith [div_pos (by linarith : 0 < 2 * alpha) hden]

/-- Cornell force strict decrease and strict midpoint convexity
(`F(L) = alpha / L^2 + sigma`, `F''(L) = 6 alpha / L^4 > 0`):
for `0 < L1 < L2`, `F(L2) < F(L1)` and `F((L1 + L2) / 2) < (F(L1) + F(L2)) / 2`. -/
theorem cornell_force_decreasing_and_strictly_convex {alpha sigma L1 L2 : ℝ}
    (ha : 0 < alpha) (hL1 : 0 < L1) (h12 : L1 < L2) :
    let F := fun L : ℝ => alpha / L ^ 2 + sigma
    F L2 < F L1 ∧
    F ((L1 + L2) / 2) < (F L1 + F L2) / 2 ∧
    0 < 6 * alpha / L1 ^ 4 := by
  dsimp only
  have hL2 : 0 < L2 := lt_trans hL1 h12
  have hmid : 0 < L1 + L2 := by linarith
  refine ⟨?_, ?_, by positivity⟩
  · have hsq : L1 ^ 2 < L2 ^ 2 := by nlinarith
    have hinv : 1 / L2 ^ 2 < 1 / L1 ^ 2 := one_div_lt_one_div_of_lt (sq_pos_of_pos hL1) hsq
    have : alpha * (1 / L2 ^ 2) < alpha * (1 / L1 ^ 2) := mul_lt_mul_of_pos_left hinv ha
    have e1 : alpha / L1 ^ 2 = alpha * (1 / L1 ^ 2) := by ring
    have e2 : alpha / L2 ^ 2 = alpha * (1 / L2 ^ 2) := by ring
    linarith
  · -- (F(L1)+F(L2))/2 - F((L1+L2)/2) = alpha*(L2-L1)^2*(L1^2 + 4*L1*L2 + L2^2) / (2*L1^2*L2^2*(L1+L2)^2) > 0
    have hdiff :
        ((alpha / L1 ^ 2 + sigma) + (alpha / L2 ^ 2 + sigma)) / 2 -
        (alpha / ((L1 + L2) / 2) ^ 2 + sigma) =
        alpha * (L2 - L1) ^ 2 * (L1 ^ 2 + 4 * L1 * L2 + L2 ^ 2) /
          (2 * L1 ^ 2 * L2 ^ 2 * (L1 + L2) ^ 2) := by
      field_simp
      ring
    have hpos :
        0 < alpha * (L2 - L1) ^ 2 * (L1 ^ 2 + 4 * L1 * L2 + L2 ^ 2) /
          (2 * L1 ^ 2 * L2 ^ 2 * (L1 + L2) ^ 2) := by
      have hsq : 0 < (L2 - L1) ^ 2 := sq_pos_of_pos (sub_pos.mpr h12)
      positivity
    linarith

/-- Cornell asymptotic slope-force sandwich: for all `L > 0`, the effective secant tension
`(V(L) - C) / L = sigma - alpha / L^2` approaches `sigma` strictly from below, while the
instantaneous force `F(L) = sigma + alpha / L^2` approaches `sigma` strictly from above. -/
theorem cornell_slope_force_sandwich {alpha sigma C L : ℝ}
    (ha : 0 < alpha) (hL : 0 < L) :
    ((-alpha / L + sigma * L + C) - C) / L < sigma ∧
    sigma < alpha / L ^ 2 + sigma := by
  have h1 : ((-alpha / L + sigma * L + C) - C) / L = sigma - alpha / L ^ 2 := by
    field_simp
    ring
  rw [h1]
  have hc : 0 < alpha / L ^ 2 := by positivity
  exact ⟨by linarith, by linarith⟩

/-- For the Coulomb spectrum E_n = -m a²/(2 n²) relative to threshold,
both S levels are negative and their difference is 3 m a²/8. -/
theorem coulomb_control_levels {m a : ℝ} (hm : 0 < m) (ha : 0 < a) :
    let e := fun n : ℝ => -(m * a ^ 2) / (2 * n ^ 2)
    e 1 < e 2 ∧ e 2 < 0 ∧ e 2 - e 1 = 3 * m * a ^ 2 / 8 := by
  dsimp only
  have hp : 0 < m * a ^ 2 := by positivity
  have gap : -(m * a ^ 2) / (2 * (2 : ℝ) ^ 2) - -(m * a ^ 2) / (2 * (1 : ℝ) ^ 2) =
      3 * m * a ^ 2 / 8 := by ring
  refine ⟨?_, ?_, gap⟩
  · apply sub_pos.mp
    rw [gap]
    positivity
  · exact div_neg_of_neg_of_pos (neg_neg_of_pos hp) (by positivity)

/-- When the fitted and fixed rates agree, the two linearized columns
are alpha times the same exponential and the exponential itself.
Every pair of rows has a vanishing minor, regardless of sample positions. -/
theorem coincident_rate_minor (alpha e1 e2 : ℝ) :
    (alpha * e1) * e2 - (alpha * e2) * e1 = 0 := by
  ring

end Emergence.AdS6Confinement
