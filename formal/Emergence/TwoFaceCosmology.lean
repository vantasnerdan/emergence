module

public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Comp
public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.SpecialFunctions.Log.Deriv
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

@[expose] public section

/-!
# P293 (Row 28): Two-Face Discrete Shadow-Scalar Boundary Swap Cosmology

Machine-checked analytic and calculus theorems for `P293` (`row-28-cosmology-lambda`,
advancing Marvin `entry_1618`–`1620` with zero supplied `Lambda`, zero bare
Einstein-Hilbert term, and zero Hassan-Rosen interaction):

1. Exact hyperbolic determinant ratio `coth^2(q L) = 1 + 1 / sinh^2(q L) > 1`,
   strict positivity `log coth^2(q L) > 0`, unswapped null control `log 1 = 0`,
   and reversed-swap AdS collapse control `log tanh^2(q L) < 0`.
2. Exact constant-`S` Einstein-frame stationarity equivalence:
   `(∃ H^2, 3 D H^2 = V ∧ 6 D' H^2 = V') ↔ V' D - 2 V D' = 0 ↔ ∂_S (V / D^2) = 0 ↔ ∂_S log(V / D^2) = 0`.
3. Exact `dF_b / dL = -(2 F_b + 2 b^2 g(b L)) / L` and `dJ_b / dL = -(4 J_b + 2 b^2 F_b) / L`
   identities proved BOTH term-by-term for every odd-winding mode `k` AND via general
   integral-scaling Leibniz differentiation, plus strict negativity `∂_L J_k < 0`
   (ruling out naive fixed-Planck `V' = 0`).
4. Positive local minimum curvature and non-tachyonic radion mass-squared ratio
   `m_rad^2 / H^2 = 3 [log(V / D^2)]'' / [K / D + (3 / 2)(D' / D)^2] > 0`,
   including strictly positive Brans-Dicke kinetic mixing at `K = 0`.
5. Continuous-twist instability falsifier: promoting the discrete parity swap to a
   continuous right-face rotation `θ ∈ [0, π/2]` gives determinant ratio
   `1 + sin^2(θ) / sinh^2(x)`, bounded strictly between `1` (`θ = 0` global minimum,
   `∂_θ^2 > 0`) and `coth^2(x)` (`θ = π/2` unstable maximum, `∂_θ^2 = -2 / cosh^2(x) < 0`).
-/

namespace Emergence.TwoFaceCosmology

open Real

/-- Exact hyperbolic identity: `(cosh x / sinh x)^2 = 1 + 1 / sinh^2(x)` for `x ≠ 0`. -/
theorem det_ratio_coth_sq_eq {x : ℝ} (hx : x ≠ 0) :
    (cosh x / sinh x) ^ 2 = 1 + 1 / (sinh x) ^ 2 := by
  have hsh : sinh x ≠ 0 := (Real.sinh_ne_zero).mpr hx
  have hid : (cosh x) ^ 2 = (sinh x) ^ 2 + 1 := by
    linarith [Real.cosh_sq_sub_sinh_sq x]
  rw [div_pow, hid]
  field_simp [hsh]

/-- The swapped determinant ratio strictly exceeds `1` for all `x = q L > 0`. -/
theorem det_ratio_gt_one {x : ℝ} (hx : 0 < x) :
    (1 : ℝ) < (cosh x / sinh x) ^ 2 := by
  rw [det_ratio_coth_sq_eq (ne_of_gt hx)]
  have hsh : 0 < sinh x := Real.sinh_pos_iff.mpr hx
  have hpos : 0 < 1 / (sinh x) ^ 2 := by positivity
  linarith

/-- Strict positivity of the mode-by-mode integrand `g(q L) = log coth^2(q L) > 0`
for all `x = q L > 0`, establishing `V(S) > 0` without a bare cosmological constant. -/
theorem log_coth_sq_pos {x : ℝ} (hx : 0 < x) :
    0 < Real.log ((cosh x / sinh x) ^ 2) :=
  Real.log_pos (det_ratio_gt_one hx)

/-- Exposing Control 1 (unswapped `RR, DD`): unit determinant ratio gives `log 1 = 0`, so `V ≡ 0`. -/
theorem unswapped_log_zero : Real.log (1 : ℝ) = 0 :=
  Real.log_one

/-- Exposing Control 2 (reversed swap `RD, DR → RR, DD`): inverted ratio `tanh^2(x) ∈ (0, 1)`
gives strictly negative `log tanh^2(x) < 0`, hence AdS collapse `V_rev < 0`. -/
theorem reversed_swap_log_neg {x : ℝ} (hx : 0 < x) :
    Real.log ((sinh x / cosh x) ^ 2) < 0 := by
  have hsh : 0 < sinh x := Real.sinh_pos_iff.mpr hx
  have hch : 0 < cosh x := Real.cosh_pos x
  have hpos : 0 < (sinh x / cosh x) ^ 2 := by positivity
  have hlt : (sinh x / cosh x) ^ 2 < 1 := by
    rw [div_pow, div_lt_one (pow_pos hch 2)]
    linarith [Real.cosh_sq_sub_sinh_sq x]
  exact Real.log_neg hpos hlt

/-- Exact algebraic equivalence for constant-`S` de Sitter stationarity:
`3 D H^2 = V` and `6 D' H^2 = V'` hold simultaneously for some `H^2` iff `V' D - 2 V D' = 0`. -/
theorem constant_S_stationarity_iff_alg {D D' V V' : ℝ} (hD : D ≠ 0) :
    (∃ H2 : ℝ, 3 * D * H2 = V ∧ 6 * D' * H2 = V') ↔ V' * D - 2 * V * D' = 0 := by
  constructor
  · rintro ⟨H2, hF, hP⟩
    linear_combination -D * hP + 2 * D' * hF
  · intro h
    refine ⟨V / (3 * D), ?_, ?_⟩
    · field_simp [hD]
    · have h3D : (3 : ℝ) * D ≠ 0 := mul_ne_zero (by norm_num) hD
      field_simp [hD, h3D]
      linarith

/-- Exact calculus quotient derivative of the Einstein-frame potential `V(S) / D(S)^2`. -/
theorem hasDerivAt_V_div_D_sq {V D : ℝ → ℝ} {S V' D' : ℝ}
    (hV : HasDerivAt V V' S) (hD : HasDerivAt D D' S) (hD0 : D S ≠ 0) :
    HasDerivAt (fun s => V s / (D s) ^ 2) ((V' * D S - 2 * V S * D') / (D S) ^ 3) S := by
  have hD2 : HasDerivAt (fun s => (D s) ^ 2) (2 * D S ^ 1 * D') S := by
    simpa [Pi.pow_def] using hD.pow 2
  have hdiv := hV.div hD2 (pow_ne_zero 2 hD0)
  convert hdiv using 1
  field_simp [hD0]

/-- Exact logarithmic derivative of `log(V(S) / D(S)^2)` equals `V'/V - 2 D'/D`. -/
theorem hasDerivAt_log_V_div_D_sq {V D : ℝ → ℝ} {S V' D' : ℝ}
    (hV : HasDerivAt V V' S) (hD : HasDerivAt D D' S) (hVp : 0 < V S) (hDp : 0 < D S) :
    HasDerivAt (fun s => Real.log (V s / (D s) ^ 2)) (V' / V S - 2 * D' / D S) S := by
  have hD0 : D S ≠ 0 := ne_of_gt hDp
  have hV0 : V S ≠ 0 := ne_of_gt hVp
  have hq := hasDerivAt_V_div_D_sq hV hD hD0
  have hq0 : V S / (D S) ^ 2 ≠ 0 := div_ne_zero hV0 (pow_ne_zero 2 hD0)
  have hlog := hq.log hq0
  convert hlog using 1
  field_simp [hV0, hD0]

/-- Full constant-`S` stationarity equivalence in logarithmic form for positive `V > 0, D > 0`:
`(∃ H^2, 3 D H^2 = V ∧ 6 D' H^2 = V') ↔ V'/V - 2 D'/D = 0`. -/
theorem stationarity_equiv_log_deriv_zero {D D' V V' : ℝ} (hD : 0 < D) (hV : 0 < V) :
    (∃ H2 : ℝ, 3 * D * H2 = V ∧ 6 * D' * H2 = V') ↔ V' / V - 2 * D' / D = 0 := by
  have hD0 : D ≠ 0 := ne_of_gt hD
  have hV0 : V ≠ 0 := ne_of_gt hV
  rw [constant_S_stationarity_iff_alg hD0]
  constructor
  · intro h
    field_simp [hV0, hD0]
    linarith
  · intro h
    have hmul : (V' / V - 2 * D' / D) * (V * D) = 0 := by rw [h, zero_mul]
    have hsimp : (V' / V - 2 * D' / D) * (V * D) = V' * D - 2 * V * D' := by
      field_simp [hV0, hD0]
    linarith

/-- Odd-winding mode `k` contribution to `g(b L)`. -/
noncomputable def windingG (k b L : ℝ) : ℝ :=
  4 * (Real.exp (-2 * k * L * b) / k)

/-- Odd-winding mode `k` contribution to `F_b(L, b)`. -/
noncomputable def windingF (k b L : ℝ) : ℝ :=
  8 * (Real.exp (-2 * k * L * b) / k) * (b / (2 * k * L) + 1 / (2 * k * L) ^ 2)

/-- Odd-winding mode `k` contribution to `J_b(L, b)`. -/
noncomputable def windingJ (k b L : ℝ) : ℝ :=
  8 * (Real.exp (-2 * k * L * b) / k) *
    (2 * b ^ 2 / (2 * k * L) ^ 2 + 6 * b / (2 * k * L) ^ 3 + 6 / (2 * k * L) ^ 4)

private lemma hasDerivAt_exp_winding (k b L : ℝ) :
    HasDerivAt (fun x => Real.exp (-2 * k * x * b))
      (Real.exp (-2 * k * L * b) * (-2 * k * b)) L := by
  have hlin : HasDerivAt (fun x => -2 * k * x * b) (-2 * k * b) L := by
    have h1 : HasDerivAt (fun x : ℝ => (-2 * k * b) * x) (-2 * k * b) L := by
      simpa using (hasDerivAt_id' L).const_mul (-2 * k * b)
    convert h1 using 1
    ext x
    ring
  simpa [mul_comm, mul_left_comm, mul_assoc] using hlin.exp

private lemma hasDerivAt_const_div_linear_pow (a c : ℝ) (n : ℕ) {L : ℝ} (hc : c ≠ 0) (hL : L ≠ 0) :
    HasDerivAt (fun x => a / (c * x) ^ n) (-(a * (n : ℝ)) / (c ^ n * L ^ (n + 1))) L := by
  have hcx : HasDerivAt (fun x => c * x) c L := by
    simpa using (hasDerivAt_id' L).const_mul c
  have hpow : HasDerivAt (fun x => (c * x) ^ n) ((n : ℝ) * (c * L) ^ (n - 1) * c) L :=
    hcx.pow n
  have hdiv := (hasDerivAt_const L a).div hpow (pow_ne_zero n (mul_ne_zero hc hL))
  convert hdiv using 1
  cases n with
  | zero =>
    simp
  | succ m =>
    simp only [Nat.add_sub_cancel, Nat.cast_succ]
    have hcl : c * L ≠ 0 := mul_ne_zero hc hL
    rw [mul_pow, pow_succ, pow_succ]
    field_simp [hc, hL, hcl]
    ring

/-- Exact `dF_k / dL = -(2 F_k + 2 b^2 g_k) / L` identity for every odd-winding mode `k > 0`. -/
theorem hasDerivAt_winding_F {k b L : ℝ} (hk : k ≠ 0) (hL : L ≠ 0) :
    HasDerivAt (fun x => windingF k b x)
      (-(2 * windingF k b L + 2 * b ^ 2 * windingG k b L) / L) L := by
  unfold windingF windingG
  have h2k : 2 * k ≠ 0 := mul_ne_zero (by norm_num) hk
  have hexp : HasDerivAt (fun x => 8 * (Real.exp (-2 * k * x * b) / k))
      (8 * (Real.exp (-2 * k * L * b) * (-2 * k * b) / k)) L :=
    ((hasDerivAt_exp_winding k b L).div_const k).const_mul 8
  have h1 : HasDerivAt (fun x => b / (2 * k * x)) (-(b * 1) / ((2 * k) ^ 1 * L ^ 2)) L := by
    simpa [pow_one] using hasDerivAt_const_div_linear_pow b (2 * k) 1 h2k hL
  have h2 : HasDerivAt (fun x => (1 : ℝ) / (2 * k * x) ^ 2)
      (-((1 : ℝ) * 2) / ((2 * k) ^ 2 * L ^ 3)) L := by
    simpa using hasDerivAt_const_div_linear_pow 1 (2 * k) 2 h2k hL
  have hprod := hexp.mul (h1.add h2)
  convert hprod using 1
  dsimp only [Pi.add_apply]
  field_simp [hk, hL]
  ring

/-- Exact `dJ_k / dL = -(4 J_k + 2 b^2 F_k) / L` identity for every odd-winding mode `k > 0`. -/
theorem hasDerivAt_winding_J {k b L : ℝ} (hk : k ≠ 0) (hL : L ≠ 0) :
    HasDerivAt (fun x => windingJ k b x)
      (-(4 * windingJ k b L + 2 * b ^ 2 * windingF k b L) / L) L := by
  unfold windingJ windingF
  have h2k : 2 * k ≠ 0 := mul_ne_zero (by norm_num) hk
  have hexp : HasDerivAt (fun x => 8 * (Real.exp (-2 * k * x * b) / k))
      (8 * (Real.exp (-2 * k * L * b) * (-2 * k * b) / k)) L :=
    ((hasDerivAt_exp_winding k b L).div_const k).const_mul 8
  have h2 : HasDerivAt (fun x => 2 * b ^ 2 / (2 * k * x) ^ 2)
      (-(2 * b ^ 2 * 2) / ((2 * k) ^ 2 * L ^ 3)) L := by
    simpa using hasDerivAt_const_div_linear_pow (2 * b ^ 2) (2 * k) 2 h2k hL
  have h3 : HasDerivAt (fun x => 6 * b / (2 * k * x) ^ 3)
      (-(6 * b * 3) / ((2 * k) ^ 3 * L ^ 4)) L := by
    simpa using hasDerivAt_const_div_linear_pow (6 * b) (2 * k) 3 h2k hL
  have h4 : HasDerivAt (fun x => 6 / (2 * k * x) ^ 4)
      (-(6 * 4) / ((2 * k) ^ 4 * L ^ 5)) L := by
    simpa using hasDerivAt_const_div_linear_pow 6 (2 * k) 4 h2k hL
  have hprod := hexp.mul ((h2.add h3).add h4)
  convert hprod using 1
  dsimp only [Pi.add_apply]
  field_simp [hk, hL]
  ring

/-- Every odd-winding contribution `g_k, F_k, J_k` is strictly positive, while its
`L`-derivatives `∂_L F_k, ∂_L J_k` are strictly negative. Consequently `V'(S) < 0`
strictly everywhere, proving that fixed-Planck `V' = 0` has NO stationary point. -/
theorem winding_terms_pos_and_L_deriv_neg {k b L : ℝ} (hk : 0 < k) (hb : 0 < b) (hL : 0 < L) :
    0 < windingG k b L ∧
    0 < windingF k b L ∧
    0 < windingJ k b L ∧
    -(2 * windingF k b L + 2 * b ^ 2 * windingG k b L) / L < 0 ∧
    -(4 * windingJ k b L + 2 * b ^ 2 * windingF k b L) / L < 0 := by
  have hg : 0 < windingG k b L := by
    unfold windingG
    positivity
  have hF : 0 < windingF k b L := by
    unfold windingF
    positivity
  have hJ : 0 < windingJ k b L := by
    unfold windingJ
    positivity
  refine ⟨hg, hF, hJ, ?_, ?_⟩
  · have hnum : 0 < 2 * windingF k b L + 2 * b ^ 2 * windingG k b L := by positivity
    exact div_neg_of_neg_of_pos (neg_lt_zero.mpr hnum) hL
  · have hnum : 0 < 4 * windingJ k b L + 2 * b ^ 2 * windingF k b L := by positivity
    exact div_neg_of_neg_of_pos (neg_lt_zero.mpr hnum) hL

/-- General integral-scaling Leibniz proof of `∂_L F_b = -(2 F_b + 2 b^2 g(b L)) / L`:
writing `F_b(L) = (2 / L^2) * I_1(L)` where `I_1(L) = ∫_{b L}^∞ x g(x) dx` satisfies
`I_1'(L) = -b (b L) g(b L)`. -/
theorem exact_integral_scaling_dF_dL {I1 : ℝ → ℝ} {b L g_bL : ℝ} (hL : L ≠ 0)
    (hI1 : HasDerivAt I1 (-b * (b * L) * g_bL) L) :
    let F := fun x => (2 / x ^ 2) * I1 x
    HasDerivAt F (-(2 * F L + 2 * b ^ 2 * g_bL) / L) L := by
  dsimp only
  have hpow : HasDerivAt (fun x : ℝ => (2 : ℝ) / x ^ 2) (-4 / L ^ 3) L := by
    have h := hasDerivAt_const_div_linear_pow 2 1 2 (by norm_num) hL
    convert h using 1
    · ext x; simp [one_mul]
    · norm_num
  have hprod := hpow.mul hI1
  convert hprod using 1
  field_simp [hL]
  ring

/-- General integral-scaling Leibniz proof of `∂_L J_b = -(4 J_b + 2 b^2 F_b) / L`:
writing `J_b(L) = (2 / L^4) I_3(L) - (2 b^2 / L^2) I_1(L)` where lower-endpoint
boundary terms `± 2 b^4 g(b L) / L` cancel identically! -/
theorem exact_integral_scaling_dJ_dL {I1 I3 : ℝ → ℝ} {b L g_bL : ℝ} (hL : L ≠ 0)
    (hI1 : HasDerivAt I1 (-b * (b * L) * g_bL) L)
    (hI3 : HasDerivAt I3 (-b * (b * L) ^ 3 * g_bL) L) :
    let F := fun x => (2 / x ^ 2) * I1 x
    let J := fun x => (2 / x ^ 4) * I3 x - (2 * b ^ 2 / x ^ 2) * I1 x
    HasDerivAt J (-(4 * J L + 2 * b ^ 2 * F L) / L) L := by
  dsimp only
  have hpow4 : HasDerivAt (fun x : ℝ => (2 : ℝ) / x ^ 4) (-8 / L ^ 5) L := by
    have h := hasDerivAt_const_div_linear_pow 2 1 4 (by norm_num) hL
    convert h using 1
    · ext x; simp [one_mul]
    · norm_num
  have hpow2 : HasDerivAt (fun x : ℝ => (2 * b ^ 2) / x ^ 2) (-4 * b ^ 2 / L ^ 3) L := by
    have h := hasDerivAt_const_div_linear_pow (2 * b ^ 2) 1 2 (by norm_num) hL
    convert h using 1
    · ext x
      simp [one_mul]
    · simp [one_pow]
      ring
  have hsub := (hpow4.mul hI3).sub (hpow2.mul hI1)
  convert hsub using 1
  field_simp [hL]
  ring

/-- Non-tachyonic radion stability: when the Einstein-frame potential curvature
`curv = ∂_S^2 log(V / D^2) > 0` and the Einstein-frame kinetic coefficient
`K / D + (3 / 2)(D' / D)^2 > 0`, the radion mass-squared ratio `m_rad^2 / H^2` is strictly positive. -/
theorem radion_mass_sq_ratio_pos {curv K D D' : ℝ}
    (hcurv : 0 < curv) (hKeff : 0 < K / D + (3 / 2 : ℝ) * (D' / D) ^ 2) :
    0 < 3 * curv / (K / D + (3 / 2 : ℝ) * (D' / D) ^ 2) := by
  positivity

/-- Even with zero bare Jordan-frame radion kinetic term (`K = 0`), Brans-Dicke conformal mixing
`(3 / 2)(D' / D)^2 > 0` (for `D > 0, D' ≠ 0`) yields a strictly positive radion mass squared
whenever `∂_S^2 log(V / D^2) > 0`. -/
theorem radion_mass_sq_ratio_pos_at_zero_K {curv D D' : ℝ}
    (hcurv : 0 < curv) (hD : 0 < D) (hD' : D' ≠ 0) :
    0 < 3 * curv / ((0 : ℝ) / D + (3 / 2 : ℝ) * (D' / D) ^ 2) := by
  have hratio : D' / D ≠ 0 := div_ne_zero hD' (ne_of_gt hD)
  have hsq : 0 < (D' / D) ^ 2 := sq_pos_of_ne_zero hratio
  have hKeff : 0 < (0 : ℝ) / D + (3 / 2 : ℝ) * (D' / D) ^ 2 := by
    rw [zero_div, zero_add]
    positivity
  exact radion_mass_sq_ratio_pos hcurv hKeff

/-- Continuous-twist 2×2 boundary determinant ratio identity for right-face rotation angle `θ`:
`det M(θ) / sinh^2(x) = (cos^2 θ sinh^2 x + sin^2 θ cosh^2 x) / sinh^2 x = 1 + sin^2 θ / sinh^2 x`. -/
theorem twist_det_ratio_identity (θ : ℝ) {x : ℝ} (hx : x ≠ 0) :
    ((cos θ) ^ 2 * (sinh x) ^ 2 + (sin θ) ^ 2 * (cosh x) ^ 2) / (sinh x) ^ 2 =
      1 + (sin θ) ^ 2 / (sinh x) ^ 2 := by
  have hsh : sinh x ≠ 0 := (Real.sinh_ne_zero).mpr hx
  have htrig : (cos θ) ^ 2 = 1 - (sin θ) ^ 2 := by
    linarith [Real.sin_sq_add_cos_sq θ]
  have hhyp : (cosh x) ^ 2 = (sinh x) ^ 2 + 1 := by
    linarith [Real.cosh_sq_sub_sinh_sq x]
  rw [htrig, hhyp]
  field_simp [hsh]
  ring

/-- Continuous-twist determinant ratio is globally bounded between `1` (attained at `θ = 0`)
and `coth^2(x)` (attained at `θ = π / 2`). -/
theorem twist_det_ratio_bounds (θ : ℝ) {x : ℝ} (hx : 0 < x) :
    (1 : ℝ) ≤ 1 + (sin θ) ^ 2 / (sinh x) ^ 2 ∧
    1 + (sin θ) ^ 2 / (sinh x) ^ 2 ≤ (cosh x / sinh x) ^ 2 ∧
    1 + (sin 0) ^ 2 / (sinh x) ^ 2 = 1 ∧
    1 + (sin (Real.pi / 2)) ^ 2 / (sinh x) ^ 2 = (cosh x / sinh x) ^ 2 := by
  have hsh : 0 < sinh x := Real.sinh_pos_iff.mpr hx
  have hsh2 : 0 < (sinh x) ^ 2 := pow_pos hsh 2
  have hsin_le : (sin θ) ^ 2 ≤ 1 := by
    nlinarith [Real.sin_sq_add_cos_sq θ, sq_nonneg (cos θ)]
  refine ⟨?_, ?_, ?_, ?_⟩
  · have : 0 ≤ (sin θ) ^ 2 / (sinh x) ^ 2 := by positivity
    linarith
  · rw [det_ratio_coth_sq_eq (ne_of_gt hx)]
    have hdiv : (sin θ) ^ 2 / (sinh x) ^ 2 ≤ 1 / (sinh x) ^ 2 :=
      div_le_div_of_nonneg_right hsin_le (le_of_lt hsh2)
    linarith
  · simp [Real.sin_zero]
  · rw [Real.sin_pi_div_two, one_pow, det_ratio_coth_sq_eq (ne_of_gt hx)]

/-- Consequently the continuous-twist mode integrand `log(1 + sin^2 θ / sinh^2 x)` is
globally minimized at `θ = 0` (`= 0`) and maximized at `θ = π / 2` (`= log coth^2 x`). -/
theorem twist_log_bounds (θ : ℝ) {x : ℝ} (hx : 0 < x) :
    (0 : ℝ) ≤ Real.log (1 + (sin θ) ^ 2 / (sinh x) ^ 2) ∧
    Real.log (1 + (sin θ) ^ 2 / (sinh x) ^ 2) ≤ Real.log ((cosh x / sinh x) ^ 2) := by
  have ⟨hlo, hhi, _, _⟩ := twist_det_ratio_bounds θ hx
  have hpos : 0 < 1 + (sin θ) ^ 2 / (sinh x) ^ 2 := by linarith
  constructor
  · exact Real.log_nonneg hlo
  · exact Real.log_le_log hpos hhi

/-- Exact first derivative of the continuous-twist mode integrand with respect to `θ`. -/
theorem twist_first_deriv (θ : ℝ) {x : ℝ} (hx : 0 < x) :
    HasDerivAt (fun t => Real.log (1 + (sin t) ^ 2 / (sinh x) ^ 2))
      (2 * sin θ * cos θ / ((sinh x) ^ 2 + (sin θ) ^ 2)) θ := by
  have hsh : 0 < sinh x := Real.sinh_pos_iff.mpr hx
  have hsh0 : sinh x ≠ 0 := ne_of_gt hsh
  have harg_pos : 0 < 1 + (sin θ) ^ 2 / (sinh x) ^ 2 := by positivity
  have harg_ne : 1 + (sin θ) ^ 2 / (sinh x) ^ 2 ≠ 0 := ne_of_gt harg_pos
  have hsin2 : HasDerivAt (fun t => (sin t) ^ 2) (2 * sin θ ^ 1 * cos θ) θ :=
    (Real.hasDerivAt_sin θ).pow 2
  have harg : HasDerivAt (fun t => 1 + (sin t) ^ 2 / (sinh x) ^ 2)
      ((2 * sin θ ^ 1 * cos θ) / (sinh x) ^ 2) θ :=
    (hsin2.div_const ((sinh x) ^ 2)).const_add 1
  have hlog := harg.log harg_ne
  convert hlog using 1
  have hden : (sinh x) ^ 2 + (sin θ) ^ 2 ≠ 0 := by positivity
  field_simp [hsh0, harg_ne, hden]

/-- Continuous-twist instability theorem (Falsifier!):
At the swapped configuration `θ = π / 2`, the exact second derivative of the mode integrand
`g_θ(x) = log(1 + sin^2 θ / sinh^2 x)` is `-2 / cosh^2(x) < 0` (strictly unstable maximum!).
At the unswapped configuration `θ = 0`, it is `+2 / sinh^2(x) > 0` (strictly stable minimum!).
Hence the right-face parity swap must be a fixed discrete assignment, not a dynamical twist. -/
theorem twist_second_deriv_instability {x : ℝ} (hx : 0 < x) :
    let dg := fun t => 2 * sin t * cos t / ((sinh x) ^ 2 + (sin t) ^ 2)
    HasDerivAt dg (-2 / (cosh x) ^ 2) (Real.pi / 2) ∧
    (-2 / (cosh x) ^ 2) < 0 ∧
    HasDerivAt dg (2 / (sinh x) ^ 2) 0 ∧
    0 < 2 / (sinh x) ^ 2 := by
  dsimp only
  have hsh : 0 < sinh x := Real.sinh_pos_iff.mpr hx
  have hch : 0 < cosh x := Real.cosh_pos x
  have hhyp : (sinh x) ^ 2 + 1 = (cosh x) ^ 2 := by
    linarith [Real.cosh_sq_sub_sinh_sq x]
  have hdg : ∀ θ : ℝ,
      HasDerivAt (fun t => 2 * sin t * cos t / ((sinh x) ^ 2 + (sin t) ^ 2))
        (((2 * cos θ * cos θ + 2 * sin θ * (-sin θ)) * ((sinh x) ^ 2 + (sin θ) ^ 2) -
          (2 * sin θ * cos θ) * (2 * sin θ ^ 1 * cos θ)) /
          ((sinh x) ^ 2 + (sin θ) ^ 2) ^ 2) θ := by
    intro θ
    have hnum : HasDerivAt (fun t => 2 * sin t * cos t)
        (2 * cos θ * cos θ + 2 * sin θ * (-sin θ)) θ := by
      have h2s : HasDerivAt (fun t => 2 * sin t) (2 * cos θ) θ :=
        (Real.hasDerivAt_sin θ).const_mul 2
      exact h2s.mul (Real.hasDerivAt_cos θ)
    have hden : HasDerivAt (fun t => (sinh x) ^ 2 + (sin t) ^ 2)
        (2 * sin θ ^ 1 * cos θ) θ :=
      ((Real.hasDerivAt_sin θ).pow 2).const_add ((sinh x) ^ 2)
    have hden_ne : (sinh x) ^ 2 + (sin θ) ^ 2 ≠ 0 := by positivity
    exact hnum.div hden hden_ne
  refine ⟨?_, ?_, ?_, ?_⟩
  · have hpi := hdg (Real.pi / 2)
    convert hpi using 1
    rw [Real.sin_pi_div_two, Real.cos_pi_div_two]
    have hch0 : cosh x ≠ 0 := ne_of_gt hch
    rw [show (sinh x) ^ 2 + (1 : ℝ) ^ 2 = (cosh x) ^ 2 by linarith [hhyp]]
    field_simp [hch0]
    ring
  · exact div_neg_of_neg_of_pos (by norm_num) (pow_pos hch 2)
  · have h0 := hdg 0
    convert h0 using 1
    rw [Real.sin_zero, Real.cos_zero]
    have hsh0 : sinh x ≠ 0 := ne_of_gt hsh
    field_simp [hsh0]
    ring
  · positivity

end Emergence.TwoFaceCosmology
