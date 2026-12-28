module

public import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

@[expose] public section

/-! P303. Endpoint EFT and the high strip. The heat trace, transport
integration, material slopes and numerical spectrum are separate inputs. -/
namespace Emergence.PlanckScaleSeparation

/-- Completing the square for two successive transport segments. The
transformed field changes by u and total-u, with positive compliances a,b. -/
theorem transport_split {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (u total : ℝ) :
    u^2/a + (total-u)^2/b - total^2/(a+b) =
      ((a+b)*u - a*total)^2 / (a*b*(a+b)) := by
  have h : 0 < a+b := by positivity
  field_simp
  ring

theorem transport_lower_bound {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (u total : ℝ) :
    total^2/(a+b) ≤ u^2/a + (total-u)^2/b := by
  apply sub_nonneg.mp
  rw [transport_split ha hb]
  positivity

/-- Zero energy requires a unique endpoint for a positive transport slope. -/
theorem unique_transport_endpoint {e I : ℝ} (he : 0 < e) (hI : 0 < I) (Y Y₀ : ℝ) :
    (Real.exp (e*Y) - Real.exp (e*Y₀))^2 / I = 0 ↔ Y = Y₀ := by
  rw [div_eq_zero_iff, or_iff_left (ne_of_gt hI), sq_eq_zero_iff,
      sub_eq_zero, Real.exp_injective.eq_iff, mul_right_inj' (ne_of_gt he)]

/-- The mixed neutral tower starts above zero, even at zero bulk mass. -/
theorem mixed_positive {u p l : ℝ} (hu : 0 < u) (hp : 0 < p) (hl : 0 < l) :
    0 < (p*u/(2*l))^2 := by positivity

/-- A common energy conversion cannot change the strength of gravity. -/
theorem common_rescaling {r : ℝ} (hr : 0 < r) (D m : ℝ) :
    (m/r)^2 / (D/r^2) = m^2/D := by
  rw [div_pow, div_div_div_cancel_right₀ (pow_ne_zero 2 (ne_of_gt hr))]

/-- Quadratic lock Hessian. The last residual couples S and Lχ and
does not, on its own, stabilize both. -/
theorem lock_hessian_positive {a b c : ℝ} (ha : 0 < a) (hb : 0 < b) (hc : 0 < c)
    (t s y d l : ℝ) (h : s ≠ 0 ∨ y ≠ 0 ∨ d ≠ 0 ∨ l ≠ 0) :
    0 < (a*s)^2 + (b*y)^2 + (c*d)^2 + (l-t*s)^2 := by
  by_contra! hn
  have hs : (a*s)^2 = 0 := by
    nlinarith [sq_nonneg (b*y), sq_nonneg (c*d), sq_nonneg (l-t*s)]
  have hy : (b*y)^2 = 0 := by
    nlinarith [sq_nonneg (a*s), sq_nonneg (c*d), sq_nonneg (l-t*s)]
  have hd : (c*d)^2 = 0 := by
    nlinarith [sq_nonneg (a*s), sq_nonneg (b*y), sq_nonneg (l-t*s)]
  have se := (mul_eq_zero.mp (sq_eq_zero_iff.mp hs)).resolve_left ha.ne'
  have ye := (mul_eq_zero.mp (sq_eq_zero_iff.mp hy)).resolve_left hb.ne'
  have de := (mul_eq_zero.mp (sq_eq_zero_iff.mp hd)).resolve_left hc.ne'
  simp [se, ye, de] at hn h
  exact h hn

/-- Removing the S lock leaves a descending tangent despite a positive
partial pressure p when the length is held fixed. -/
theorem unlocked_direction (t p q : ℝ) (h : p < -t*q) :
    (t-t*1)^2 = 0 ∧ p+t*q < 0 := by
  constructor
  · ring
  · linarith

/-- Jordan kinetic form loses positivity along a direction of large
D-gradient. The Weyl update restores positivity for *every* direction. -/
theorem weyl_rescue {k g : ℝ} (hk : 0 < k) (hg : k < g^2) :
    k-g^2 < 0 ∧ 0 < k-g^2+(3/2)*g^2 := by
  constructor <;> nlinarith [sq_nonneg g]

/-- Contract the generalized eigen-equation with a nonzero mode. -/
theorem positive_pencil {c D z massSq : ℝ} (hc : 0 < c) (hD : 0 < D)
    (hz : 0 < z) (heq : c = D*massSq*z) : 0 < massSq := by
  by_contra! h
  exact (not_lt.mpr (mul_nonpos_of_nonpos_of_nonneg
    (mul_nonpos_of_nonneg_of_nonpos hD.le h) hz.le)) (heq ▸ hc)

/-- Exact composition difference after subtracting a common Weyl charge
before the mode projection. -/
theorem composition_difference (s₁ s₂ v w source : ℝ) :
    2*(s₁*v-w)*source - 2*(s₂*v-w)*source = 2*((s₁-s₂)*v)*source := by ring

end Emergence.PlanckScaleSeparation
