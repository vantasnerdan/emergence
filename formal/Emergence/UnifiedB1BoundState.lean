module

public import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

@[expose] public section

namespace Emergence.UnifiedB1BoundState

/-- The two radial secular factors reconstruct the determinant even at
cos θ = 0. No division by cos θ or near-degenerate eigenvalue splitting. -/
theorem secular_factorization (u v c s d ν b : ℝ)
    (hb : b ^ 2 = 2*d*b - c*(c*(d^2-ν^2)-s*d)) :
    (c*v+b*u)*(b*v+(c*(d^2-ν^2)-s*d)*u) =
      b*(c*(v^2+(d^2-ν^2)*u^2)+d*(2*u*v-s*u^2)) := by
  linear_combination u*v*hb

/-- The signed branch carries half the jump at the crossing itself.
Here reg excludes that branch from the eta trace. -/
theorem flow_balance (reg x : ℝ) :
    (if 0 < x then (1:ℝ) else if x < 0 then 0 else 1/2) -
      (reg + (if 0 < x then 1 else if x < 0 then -1 else 0))/2 =
    (1-reg)/2 := by
  split_ifs <;> ring

theorem no_valence_cusp (E : ℝ) : 3*max E 0 - 3/2*|E| = 3/2*E := by
  rcases le_total 0 E with h | h
  · rw [max_eq_left h, abs_of_nonneg h]
    ring
  · rw [max_eq_right h, abs_of_nonpos h]
    ring

/-- Eliminate spin-dependent spectator exchange without assuming a vanishing
spin-independent spectator response. -/
theorem spectator_elimination (C8 C10 N v h : ℝ)
    (octet : C8 = N+2*v-4*h) (decuplet : C10 = N+2*v+2*h) :
    N = (C8+2*C10)/3-2*v ∧ h = (C10-C8)/6 := by
  constructor <;> linarith

theorem unit_rate (g rate : ℝ) (pos : 0 < rate) (hg : 0 < g) :
    g^2*rate = rate ↔ g = 1 := by
  constructor
  · intro eq
    have h : g^2 = 1 := mul_right_cancel₀ pos.ne' (eq.trans (one_mul rate).symm)
    nlinarith
  · rintro rfl
    ring

end Emergence.UnifiedB1BoundState
