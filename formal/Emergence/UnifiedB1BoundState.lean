module

public import Mathlib.Analysis.SpecialFunctions.Sqrt
public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.Data.Complex.Basic
import Mathlib.Tactic.LinearCombination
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


/-- Local O(4) cancellation before projection. U is the common radial
potential derivative, including the quartic and mixed interactions. -/
theorem o4_divergence (σ π U g m h S P boxσ boxπ : ℝ)
    (hs : boxσ + U*σ = h - g*S) (hp : boxπ + U*π = -g*P) :
    (m+g*σ)*P - g*π*S + (σ*boxπ - π*boxσ) = m*P - h*π := by
  linear_combination σ * hp - π * hs

/-- Test the residuals against the two receiving charge directions.
Symmetry and adjointness are needed only on these matrix elements. -/
theorem breit_residual {V : Type*} [AddCommGroup V] [Module ℂ V]
    (pair : V → V → ℂ) (H Q Qadj : V → V) (i f : V) (E : ℂ)
    (adjH : pair f (H (Q i)) = pair (H f) (Q i))
    (adjQ : pair f (Q (H i)) = pair (Qadj f) (H i))
    (adjQi : pair f (Q i) = pair (Qadj f) i)
    (left : pair (H f - E • f) (Q i) = pair (H f) (Q i) - E * pair f (Q i))
    (right : pair (Qadj f) (H i - E • i) = pair (Qadj f) (H i) - E * pair (Qadj f) i)
    (hf : pair (H f - E • f) (Q i) = 0)
    (hi : pair (Qadj f) (H i - E • i) = 0) :
    Complex.I * (pair f (H (Q i)) - pair f (Q (H i))) = 0 := by
  rw [left, adjQi] at hf
  rw [right] at hi
  rw [adjH, adjQ, sub_eq_zero.mp hf, sub_eq_zero.mp hi, sub_self, mul_zero]

/-- The Schur test for the log-radius Green kernel. K includes the two
quadrature weights and exp(-3|y-y'|), before the factor 1/9. -/
theorem birman_schwinger_row {ι : Type*} [Fintype ι] (K : ι → ι → ℝ) (z μ : ι → ℝ)
    (sym : ∀ i j, K i j = K j i) (pos : ∀ i j, 0 ≤ K i j)
    (rows : ∀ i, ∑ j, K i j ≤ 2/3 * μ i) :
    (∑ i, ∑ j, K i j * z i * z j) / 9 ≤ 2/27 * ∑ i, μ i * z i ^ 2 := by
  have h : (∑ i, ∑ j, K i j * z i * z j) ≤
      ∑ i, ∑ j, (K i j * z i^2 / 2 + K j i * z j^2 / 2) := by
    refine Finset.sum_le_sum (fun i _ => Finset.sum_le_sum (fun j _ => ?_))
    rw [sym j i]
    nlinarith [mul_nonneg (pos i j) (sq_nonneg (z i - z j))]
  simp only [Finset.sum_add_distrib] at h
  rw [Finset.sum_comm (f := fun i j => K j i * z j^2 / 2)] at h
  have b : (∑ i, ∑ j, K i j * z i^2 / 2) ≤ (1/3) * ∑ i, μ i * z i^2 := by
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum (fun i _ => ?_)
    simp only [div_eq_mul_inv, ← Finset.sum_mul]
    linarith [mul_le_mul_of_nonneg_right (rows i) (sq_nonneg (z i))]
  linarith

/-- Exact rational enclosure after the diagonal Gaussian radial integral. -/
theorem birman_schwinger_cap (gr norm : ℝ) (lo : 0 ≤ gr) (hi : gr ≤ 10874/10000)
    (hs : norm^2 ≤ 16/27*(1-4/9+1/16)*gr^4) :
    norm < 716/1000 ∧ norm < 1 := by
  have b := pow_le_pow_left₀ lo hi 4
  have c : norm < 716/1000 := by nlinarith
  exact ⟨c, by linarith⟩

/-- A trial mixing vector gives a uniform upper bound even if the
lower spinor maximizes the minimum generalized eigenvalue. Apply on
each direct or reciprocal Bernstein cell after the positive rescaling. -/
theorem projected_ceiling {ι : Type*} [Fintype ι] (weight B : ι → ℝ)
    (n h cap ritz : ℝ) (pos : 0 < n) (trial : ritz ≤ h / n)
    (partition : ∑ i, weight i = 1) (nonneg : ∀ i, 0 ≤ weight i)
    (certificate : cap*n - h = ∑ i, weight i * B i) (margin : ∀ i, 0 < B i) :
    ritz < cap := by
  have hsum : 0 < ∑ i, weight i := by rw [partition]; norm_num
  have some : ∃ i, 0 < weight i := by
    by_contra! hnone
    exact (not_le_of_gt hsum) (Finset.sum_nonpos (fun i _ => hnone i))
  obtain ⟨i,hwi⟩ := some
  have lower : 0 < cap*n - h := by
    rw [certificate]
    exact Finset.sum_pos' (fun j _ => mul_nonneg (nonneg j) (margin j).le)
      ⟨i,Finset.mem_univ i,mul_pos hwi (margin i)⟩
  exact lt_of_le_of_lt trial ((div_lt_iff₀ pos).mpr (by linarith))

end Emergence.UnifiedB1BoundState
