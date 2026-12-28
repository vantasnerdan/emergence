module

public import Mathlib.Analysis.SpecialFunctions.Sqrt
public import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Tactic.FieldSimp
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

/-- Positive weight at one separation suffices. The charge insertion
equals the sum of the upper and lower overlaps at each struck site. -/
theorem py_charge {ι : Type*} [Fintype ι] (w A B : ι → ℝ)
    (nonneg : ∀ i, 0 ≤ w i * (A i + B i)^3)
    (support : ∃ i, 0 < w i * (A i + B i)^3) :
    (∑ i, w i * (A i + B i)^2 * (A i + B i)) /
      (∑ i, w i * (A i + B i)^3) = 1 := by
  obtain ⟨j,hj⟩ := support
  have h : 0 < ∑ i, w i * (A i + B i)^3 :=
    Finset.sum_pos' (fun i _ => nonneg i) ⟨j, Finset.mem_univ j, hj⟩
  rw [div_eq_iff h.ne', one_mul]
  exact Finset.sum_congr rfl (fun i _ => by ring)

/-- The impulse axial response and scalar overlap are correlated,
even for a nontrivial common coherent overlap and spectator kernel. -/
theorem py_impulse {ι : Type*} [Fintype ι] (w A B : ι → ℝ)
    (D : ℝ) (hd : D = ∑ i, w i * (A i + B i)) (pos : 0 < D) :
    5/3 * (∑ i, w i * (A i - B i/3)) / D =
      5/9 * (1 + 2 * ((∑ i, w i * (A i - B i)) / D)) := by
  have h : (∑ i, w i * (A i - B i/3)) =
      ((∑ i, w i * (A i + B i)) + 2 * (∑ i, w i * (A i - B i))) / 3 := by
    rw [eq_div_iff (by norm_num : (3:ℝ) ≠ 0), Finset.sum_mul, Finset.mul_sum,
        ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl (fun i _ => by ring)
  rw [h, ← hd]
  field_simp
  ring

/-- Projected Feynman–Hellmann in a translating, source-dependent basis. -/
theorem projected_fh {H N : ℝ → ℝ} {s h n : ℝ}
    (dH : HasDerivAt H h s) (dN : HasDerivAt N n s) (pos : 0 < N s) :
    HasDerivAt (fun u => H u / N u) ((h - (H s / N s)*n) / N s) s := by
  convert dH.div dN pos.ne' using 1
  field_simp

/-- For a normalized stationary quotient, a variation of the state
contributes no first-order energy. -/
theorem py_stationary {H N : ℝ → ℝ} {s h n : ℝ}
    (dH : HasDerivAt H h s) (dN : HasDerivAt N n s) (pos : 0 < N s) :
    deriv (fun u => H u / N u) s = 0 ↔ h = (H s / N s)*n := by
  rw [(projected_fh dH dN pos).deriv, div_eq_zero_iff]
  simp [pos.ne',sub_eq_zero]

/-- A simple Feshbach pole. The wave-function factor multiplies the
whole fixed-energy derivative, including the intermediate Hamiltonian. -/
theorem feshbach_response (mass source slope : ℝ)
    (pole : mass = source + slope*mass) (below : slope ≤ 0) :
    mass = source / (1-slope) ∧ 0 < 1/(1-slope) ∧ 1/(1-slope) ≤ 1 := by
  have h : 0 < 1-slope := by linarith
  rw [eq_div_iff h.ne', div_le_iff₀ h]
  exact ⟨by nlinarith, one_div_pos.mpr h, by linarith⟩

end Emergence.UnifiedB1BoundState
