module

public import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

@[expose] public section

/-!
# P286 Attempt 0003: Pure SU(3)_c Confinement, V-Scheme Matching & Three-Point Affine Recovery

Nine source theorems checking conditional algebraic identities, signs, and exact affine recovery
used in `P286/attempts/0003` (Airy numerics, Beneke PS matching, the radial Schrödinger solver,
and lattice fits remain numerical and outside Lean):
1. **Sommer–Cornell scale identity:** `r0^2 * (sigma + e / r0^2) = 33 / 20 ↔ r0^2 * sigma = 33 / 20 - e`,
   positivity of `r0^2 * sigma` for `e < 33 / 20`, and strict decrease in `e`.
2. **Coulomb 2S–1S algebraic check:** taking `E_n = -(m_c * e^2) / (4 * n^2)` as input for reduced
   mass `mu = m_c / 2`, `E_1 < E_2 < 0` and `E_2 - E_1 = 3 * m_c * e^2 / 16`.
3. **1-loop SU(3)_c V-scheme static-potential shift (`a1(nf) = 31/3 - 10*nf/9`):**
   exact rational values at `nf = 0, 3, 4, 5`, strict positivity for `nf ≤ 9`, and strict enhancement
   `alpha_V > alpha_MSbar` for every `alpha_MSbar > 0` and `a1 > 0`.
4. **2-loop SU(3)_c beta coefficients (`beta0 = 11 - 2*nf/3`, `beta1 = 102 - 38*nf/3`):**
   strict positivity for `nf ≤ 8` (covering the physical flavor thresholds `nf = 0, 3, 4, 5, 6`).
5. **Three-point weighted affine recovery:** for three points with positive weights and `x1 ≠ x2`,
   the weighted regression determinant is strictly positive and exact affine data `y_i = c0 + c1 * x_i`
   recovers `c0` and `c1`.
-/

namespace Emergence.PureGaugeConfinement

/-- Exact Sommer–Cornell relation: `r0^2 * (sigma + e / r0^2) = 33 / 20 ↔ r0^2 * sigma = 33 / 20 - e`. -/
theorem sommer_cornell_iff {r0 sigma e : ℝ} (hr0 : r0 ≠ 0) :
    r0 ^ 2 * (sigma + e / r0 ^ 2) = 33 / 20 ↔ r0 ^ 2 * sigma = 33 / 20 - e := by
  have h : r0 ^ 2 * (sigma + e / r0 ^ 2) = r0 ^ 2 * sigma + e := by
    field_simp
  rw [h]
  constructor <;> intro h1 <;> linarith

/-- Positivity and strict monotonicity of `r0^2 * sigma = 33 / 20 - e` in the Coulomb slope `e`. -/
theorem sommer_cornell_pos_and_anti {e1 e2 : ℝ} (h1 : e1 < 33 / 20) (h12 : e1 < e2) :
    0 < (33 / 20 : ℝ) - e1 ∧ (33 / 20 : ℝ) - e2 < (33 / 20 : ℝ) - e1 := by
  exact ⟨by linarith, by linarith⟩

/-- Absolute-normalization Coulomb 2S–1S benchmark for reduced mass `mu = m_c / 2`:
`E_n = -(m_c * e^2) / (4 * n^2)` satisfies `E_1 < E_2 < 0` and `E_2 - E_1 = 3 * m_c * e^2 / 16`. -/
theorem coulomb_reduced_mass_2s_1s {mc e : ℝ} (hm : 0 < mc) (he : 0 < e) :
    let E := fun n : ℝ => -(mc * e ^ 2) / (4 * n ^ 2)
    E 1 < E 2 ∧ E 2 < 0 ∧ E 2 - E 1 = 3 * mc * e ^ 2 / 16 := by
  dsimp only
  have hp : 0 < mc * e ^ 2 := by positivity
  have hgap : -(mc * e ^ 2) / (4 * (2 : ℝ) ^ 2) - -(mc * e ^ 2) / (4 * (1 : ℝ) ^ 2) =
      3 * mc * e ^ 2 / 16 := by ring
  refine ⟨?_, ?_, hgap⟩
  · apply sub_pos.mp
    rw [hgap]
    positivity
  · exact div_neg_of_neg_of_pos (neg_neg_of_pos hp) (by positivity)

/-- 1-loop SU(3)_c V-scheme coefficient `a1(nf) = 31/3 - 10*nf/9` matches the general color formula
`(31/9)*C_A - (20/9)*T_F*nf` at `C_A = 3, T_F = 1/2` and is strictly positive for `nf ≤ 9`. -/
theorem v_scheme_a1_su3_pos (nf : ℕ) (hnf : nf ≤ 9) :
    (31 / 9 : ℝ) * 3 - (20 / 9) * (1 / 2) * (nf : ℝ) = 31 / 3 - 10 * (nf : ℝ) / 9 ∧
    0 < (31 / 3 : ℝ) - 10 * (nf : ℝ) / 9 := by
  have hnf_r : (nf : ℝ) ≤ 9 := by exact_mod_cast hnf
  exact ⟨by ring, by linarith⟩

/-- Exact rational V-scheme coefficients at `nf = 0, 3, 4, 5` flavors. -/
theorem v_scheme_a1_physical_flavors :
    ((31 / 3 : ℝ) - 10 * 0 / 9 = 31 / 3) ∧
    ((31 / 3 : ℝ) - 10 * 3 / 9 = 7) ∧
    ((31 / 3 : ℝ) - 10 * 4 / 9 = 53 / 9) ∧
    ((31 / 3 : ℝ) - 10 * 5 / 9 = 43 / 9) := by
  norm_num

/-- For every positive MS-bar coupling `alpha` and positive `a1`, the 1-loop V-scheme coupling
`alpha_V = alpha * (1 + a1 * alpha / (4 * pi))` strictly exceeds `alpha`. -/
theorem v_scheme_strictly_enhances_coupling {alpha a1 four_pi : ℝ}
    (ha : 0 < alpha) (ha1 : 0 < a1) (hpi : 0 < four_pi) :
    alpha < alpha * (1 + a1 * alpha / four_pi) := by
  have hshift : 0 < a1 * alpha ^ 2 / four_pi := by positivity
  have heq : alpha * (1 + a1 * alpha / four_pi) - alpha = a1 * alpha ^ 2 / four_pi := by
    field_simp
    ring
  linarith

/-- Both 1-loop and 2-loop SU(3)_c beta coefficients `beta0 = 11 - 2*nf/3` and
`beta1 = 102 - 38*nf/3` are strictly positive across `nf ≤ 8` (all physical thresholds `0..6`). -/
theorem two_loop_beta_pos (nf : ℕ) (hnf : nf ≤ 8) :
    0 < (11 : ℝ) - 2 * (nf : ℝ) / 3 ∧ 0 < (102 : ℝ) - 38 * (nf : ℝ) / 3 := by
  have hnf_r : (nf : ℝ) ≤ 8 := by exact_mod_cast hnf
  exact ⟨by linarith, by linarith⟩

/-- Weighted linear-in-`a^2` continuum regression on three lattice spacings `(x1, x2, x3)`:
with positive weights and non-zero determinant `S_w S_xx - S_x^2`, exact affine data
`y_i = c0 + c1 * x_i` recovers the continuum intercept `c0` and slope `c1` identically. -/
theorem weighted_continuum_intercept_exact
    (w1 w2 w3 x1 x2 x3 c0 c1 : ℝ)
    (hdet : (w1 + w2 + w3) * (w1 * x1 ^ 2 + w2 * x2 ^ 2 + w3 * x3 ^ 2) -
            (w1 * x1 + w2 * x2 + w3 * x3) ^ 2 ≠ 0) :
    let sw := w1 + w2 + w3
    let sx := w1 * x1 + w2 * x2 + w3 * x3
    let sxx := w1 * x1 ^ 2 + w2 * x2 ^ 2 + w3 * x3 ^ 2
    let sy := w1 * (c0 + c1 * x1) + w2 * (c0 + c1 * x2) + w3 * (c0 + c1 * x3)
    let sxy := w1 * x1 * (c0 + c1 * x1) + w2 * x2 * (c0 + c1 * x2) + w3 * x3 * (c0 + c1 * x3)
    let det := sw * sxx - sx ^ 2
    (sxx * sy - sx * sxy) / det = c0 ∧ (sw * sxy - sx * sy) / det = c1 := by
  dsimp only
  constructor <;> rw [div_eq_iff hdet] <;> ring

/-- Strict positivity of the weighted regression determinant whenever weights are positive
and at least two lattice spacings are distinct (`x1 ≠ x2`). -/
theorem weighted_continuum_det_pos
    {w1 w2 w3 x1 x2 x3 : ℝ}
    (hw1 : 0 < w1) (hw2 : 0 < w2) (hw3 : 0 < w3) (hx12 : x1 ≠ x2) :
    0 < (w1 + w2 + w3) * (w1 * x1 ^ 2 + w2 * x2 ^ 2 + w3 * x3 ^ 2) -
        (w1 * x1 + w2 * x2 + w3 * x3) ^ 2 := by
  have hlag :
      (w1 + w2 + w3) * (w1 * x1 ^ 2 + w2 * x2 ^ 2 + w3 * x3 ^ 2) -
        (w1 * x1 + w2 * x2 + w3 * x3) ^ 2 =
      w1 * w2 * (x1 - x2) ^ 2 + w1 * w3 * (x1 - x3) ^ 2 + w2 * w3 * (x2 - x3) ^ 2 := by
    ring
  rw [hlag]
  have h12 : 0 < w1 * w2 * (x1 - x2) ^ 2 := by
    have hsq : 0 < (x1 - x2) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr hx12)
    positivity
  have h13 : 0 ≤ w1 * w3 * (x1 - x3) ^ 2 := by positivity
  have h23 : 0 ≤ w2 * w3 * (x2 - x3) ^ 2 := by positivity
  linarith

end Emergence.PureGaugeConfinement
