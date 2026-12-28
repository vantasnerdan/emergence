module

public import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

@[expose] public section

namespace Emergence.DynamicalVacuumProtection

/-- W is vacuum energy, J is the negative potential gradient. Fluxes are
fixed while the rigid scale and mean multipliers respond. -/
theorem affine_response (J P b : Fin 4 → ℝ) (W a Λ : ℝ) (x : Fin 4 → ℝ) :
    ((W + a + ∑ j, b j * x j) + (Λ-a) + ∑ j, (P j-b j)*x j =
       W + Λ + ∑ j, P j*x j) ∧
    (∀ j, J j-b j-(P j-b j) = J j-P j) := by
  simp_rw [sub_mul, Finset.sum_sub_distrib]
  constructor
  · ring
  · intro j
    ring

/-- Mixed finite differences along arbitrary field-space directions at the
mean. Any linear source in the 1PI action drops out at every step size. -/
theorem source_hessian {V : Type*} [AddCommGroup V] (Γ : V → ℝ) (P : V →+ ℝ)
    (x u v : V) :
    let f := fun y => Γ y + P y
    f (x+u+v) - f (x+u) - f (x+v) + f x =
      Γ (x+u+v) - Γ (x+u) - Γ (x+v) + Γ x := by
  simp only [map_add]
  ring

/-- The normalized relative disk mode is a pushforward with unit weight.
Parallel mirror faces alone leave the independent cap contribution. -/
theorem relative_flux (upper lower cap diskArea norm : ℝ)
    (mirror : upper = lower) (unit : norm * diskArea = 1) :
    upper - lower + cap*norm*diskArea = cap := by
  rw [mirror, sub_self, zero_add, mul_assoc, unit, mul_one]

theorem cap_density (H F δ Λ W : ℝ) (vol : 0 < F)
    (trace : H = 4*(Λ+W)*F) (cap : H = δ*F) : W+Λ = δ/4 := by
  have h : 4*(Λ+W) = δ := mul_right_cancel₀ vol.ne' (trace.symm.trans cap)
  linarith

open Filter Topology

/-- On an expanding cell, small cap per final spatial volume suffices
if four-volume per final spatial volume has a positive limit. -/
theorem cap_limit (A F a3 : ℝ → ℝ) (b : ℝ)
    (ha : ∀ t, a3 t ≠ 0) (hb : 0 < b)
    (cap : Tendsto (fun t => A t / a3 t) atTop (𝓝 0))
    (vol : Tendsto (fun t => F t / a3 t) atTop (𝓝 b)) :
    Tendsto (fun t => A t / F t) atTop (𝓝 0) := by
  have h := cap.div vol hb.ne'
  change Tendsto (fun t => (A t / a3 t) / (F t / a3 t)) atTop (𝓝 (0 / b)) at h
  simp only [zero_div, div_div_div_cancel_right₀ (ha _)] at h
  exact h

/-- A common drive bound B limits the canonical amplitude by |β| B / m³.
Multiplication by m² gives the mode energy scaling. -/
theorem driven_scaling (a β B m : ℝ) (hm : 0 < m)
    (bound : |a| *m^3 ≤ |β| *B) :
    m^2*a^2 ≤ β^2/m^4*B^2 := by
  have h := pow_le_pow_left₀ (mul_nonneg (abs_nonneg a) (pow_nonneg hm.le 3)) bound 2
  rw [mul_pow, mul_pow, sq_abs, sq_abs] at h
  field_simp
  nlinarith

end Emergence.DynamicalVacuumProtection
