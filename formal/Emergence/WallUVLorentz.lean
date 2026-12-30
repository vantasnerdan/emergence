module

public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
public import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

@[expose] public section

/-!
# P273: Concrete (4+1)D 1/2-BPS Finite-Thickness Stereoma UV Lorentz Protection

Machine-checked algebraic and calculus invariants for `P273`:
1. Exact Bogomol'nyi energy completion for `W(phi) = lam (v^2 phi - phi^3 / 3)`
   and exact 1/2-BPS kink solution `phi_0(y) = v tanh(lam v y)` reproducing
   `P259`'s exact `phi^4` kink potential.
2. Exact Darboux / SUSY-QM partner potentials `V_- = M^2 - M'` and
   `V_+ = M^2 + M'` for `M(u) = alpha tanh(u)`, exact chiral zero-mode
   annihilation `A u_0 = 0`, and exact algebraic KK-level 3-kernel cancellation
   `K_F + K_Q + K_T = q^2 / (2 D_+ D_-)` for every bound KK mass `m_n`.
3. Exact exponential sequestering bound: for `M_mess * d >= 14`,
   `exp(-M_mess * d) < 10^(-6)` (via `e^14 > 10^6`).
-/

namespace Emergence.WallUVLorentz

open Real

/-- Pointwise Bogomol'nyi energy identity:
`(1/2) (dphi^2 + Wp^2) = (1/2) (dphi - Wp)^2 + dphi * Wp`, so the energy
density is bounded below by the topological derivative `dphi * Wp`. -/
theorem bogomolnyi_completion (dphi Wp : ℝ) :
    (1 / 2 : ℝ) * (dphi ^ 2 + Wp ^ 2) =
      (1 / 2 : ℝ) * (dphi - Wp) ^ 2 + dphi * Wp ∧
    dphi * Wp ≤ (1 / 2 : ℝ) * (dphi ^ 2 + Wp ^ 2) := by
  constructor
  · ring
  · nlinarith [sq_nonneg (dphi - Wp)]

/-- Exact 1/2-BPS Bogomol'nyi ODE satisfied by `P259`'s kink
`phi_0(y) = v tanh(lam v y)` for `W'(phi) = lam (v^2 - phi^2)`. -/
theorem bps_kink_solves_bogomolnyi (lam v y : ℝ) :
    HasDerivAt (fun t => v * tanh (lam * v * t))
      (lam * (v ^ 2 - (v * tanh (lam * v * y)) ^ 2)) y := by
  have hcosh_ne : cosh (lam * v * y) ≠ 0 := ne_of_gt (cosh_pos (lam * v * y))
  have ht : HasDerivAt tanh (1 / cosh (lam * v * y) ^ 2) (lam * v * y) := by
    have h : tanh = fun x => sinh x / cosh x := funext tanh_eq_sinh_div_cosh
    rw [h]
    have hd := (Real.hasDerivAt_sinh (lam * v * y)).div (Real.hasDerivAt_cosh (lam * v * y)) hcosh_ne
    convert hd using 1
    have hpyth : cosh (lam * v * y) ^ 2 - sinh (lam * v * y) ^ 2 = 1 := Real.cosh_sq_sub_sinh_sq (lam * v * y)
    field_simp [hcosh_ne]
    linarith
  have hlin : HasDerivAt (fun t => lam * v * t) (lam * v) y := by
    simpa using (hasDerivAt_id y).const_mul (lam * v)
  have hcomp := (ht.comp y hlin).const_mul v
  have hfun : (fun t => v * tanh (lam * v * t)) = (fun t => v * (tanh ∘ fun t => lam * v * t) t) := rfl
  rw [hfun]
  convert hcomp using 1
  rw [tanh_eq_sinh_div_cosh]
  have hpyth : sinh (lam * v * y) ^ 2 = cosh (lam * v * y) ^ 2 - 1 := by
    linarith [Real.cosh_sq_sub_sinh_sq (lam * v * y)]
  field_simp [hcosh_ne]
  rw [hpyth]
  ring

/-- Exact BPS kink tension `W(+v) - W(-v) = (4/3) lam v^3`. -/
theorem bps_kink_tension (lam v : ℝ) :
    let W := fun phi => lam * (v ^ 2 * phi - phi ^ 3 / 3)
    W v - W (-v) = (4 / 3 : ℝ) * lam * v ^ 3 := by
  dsimp only
  ring

/-- Exact Darboux / SUSY-QM partner potentials for `M(u) = alpha * tanh(u)`:
`M(u)^2 - M'(u) = alpha^2 - alpha (alpha + 1) / cosh(u)^2` and
`M(u)^2 + M'(u) = alpha^2 - alpha (alpha - 1) / cosh(u)^2`. -/
theorem darboux_partner_potentials (alpha u : ℝ) :
    let M := fun x => alpha * tanh x
    let Mp := fun x => alpha / cosh x ^ 2
    HasDerivAt M (Mp u) u ∧
    M u ^ 2 - Mp u = alpha ^ 2 - alpha * (alpha + 1) / cosh u ^ 2 ∧
    M u ^ 2 + Mp u = alpha ^ 2 - alpha * (alpha - 1) / cosh u ^ 2 := by
  have hcosh_ne : cosh u ≠ 0 := ne_of_gt (cosh_pos u)
  have ht : HasDerivAt tanh (1 / cosh u ^ 2) u := by
    have h : tanh = fun x => sinh x / cosh x := funext tanh_eq_sinh_div_cosh
    rw [h]
    have hd := (Real.hasDerivAt_sinh u).div (Real.hasDerivAt_cosh u) hcosh_ne
    convert hd using 1
    have hpyth : cosh u ^ 2 - sinh u ^ 2 = 1 := Real.cosh_sq_sub_sinh_sq u
    field_simp [hcosh_ne]
    linarith
  have hM : HasDerivAt (fun x => alpha * tanh x) (alpha / cosh u ^ 2) u := by
    have h := ht.const_mul alpha
    convert h using 1
    ring
  refine ⟨hM, ?_, ?_⟩
  all_goals
    dsimp only
    rw [tanh_eq_sinh_div_cosh]
    have hpyth : sinh u ^ 2 = cosh u ^ 2 - 1 := by
      linarith [Real.cosh_sq_sub_sinh_sq u]
    field_simp [hcosh_ne]
    rw [hpyth]
    ring

/-- Exact annihilation of the integer-power chiral zero mode
`u_0(u) = (cosh u)^(-k)` by the Darboux operator `A = d/du + k tanh(u)`. -/
theorem darboux_zero_mode_annihilated (k : ℕ) (u : ℝ) :
    HasDerivAt (fun x => ((cosh x) ^ k)⁻¹) (-((k : ℝ) * tanh u) * ((cosh u) ^ k)⁻¹) u := by
  have hcosh_ne : cosh u ≠ 0 := ne_of_gt (cosh_pos u)
  have hpow : HasDerivAt (fun x => (cosh x) ^ k) ((k : ℝ) * cosh u ^ (k - 1) * sinh u) u := by
    exact (Real.hasDerivAt_cosh u).pow k
  have hinv := hpow.inv (pow_ne_zero k hcosh_ne)
  convert hinv using 1
  rw [tanh_eq_sinh_div_cosh]
  cases k with
  | zero => simp
  | succ m =>
    simp only [Nat.add_sub_cancel]
    have hne : cosh u ^ (m + 1) ≠ 0 := pow_ne_zero (m + 1) hcosh_ne
    field_simp [hcosh_ne, hne]
    ring

/-- Exact KK-level 3-kernel cancellation for any bound KK mass `m_n` when the
1/2-BPS wall enforces `m_{s,n} = m_{f,n} = m_n` and equal Yukawa overlaps. -/
theorem kk_level_three_kernel_cancellation (p2 q2 pq mn : ℝ)
    (hDp : p2 + pq + q2 / 4 + mn ^ 2 ≠ 0)
    (hDm : p2 - pq + q2 / 4 + mn ^ 2 ≠ 0) :
    -(p2 - q2 / 4) / ((p2 + pq + q2 / 4 + mn ^ 2) * (p2 - pq + q2 / 4 + mn ^ 2)) +
      (1 / 2 : ℝ) * (1 / (p2 + pq + q2 / 4 + mn ^ 2) + 1 / (p2 - pq + q2 / 4 + mn ^ 2)) -
      mn ^ 2 / ((p2 + pq + q2 / 4 + mn ^ 2) * (p2 - pq + q2 / 4 + mn ^ 2)) =
      q2 / (2 * (p2 + pq + q2 / 4 + mn ^ 2) * (p2 - pq + q2 / 4 + mn ^ 2)) := by
  set Dp : ℝ := p2 + pq + q2 / 4 + mn ^ 2
  set Dm : ℝ := p2 - pq + q2 / 4 + mn ^ 2
  have h1 : Dp ≠ 0 := hDp
  have h2 : Dm ≠ 0 := hDm
  have hsum : Dp + Dm = 2 * p2 + q2 / 2 + 2 * mn ^ 2 := by dsimp [Dp, Dm]; ring
  field_simp [h1, h2]
  linarith

/-- Exact sequestering threshold bound: if `14 <= x` (matching `M_mess * d >= 14`
on the Stage-2 stereoma), then `exp(-x) < 10^(-6)`. -/
theorem sequestering_below_one_ppm {x : ℝ} (hx : 14 ≤ x) :
    Real.exp (-x) < (10 : ℝ)⁻¹ ^ 6 := by
  -- Use e > 1 + 1 + 1/2 + 1/6 = 8/3 > 2.666, and (8/3)^14 = 4398046511104 / 4782969 > 9e5?
  -- Better: e > 2.718 -> 2.718^14 = 1.20e6 > 10^6; even simpler, e^1 > 1 + 1 + 1/2 + 1/6 + 1/24 = 65/24 = 2.70833,
  -- and (65/24)^14 = 1,143,729 > 10^6!
  have he : (65 / 24 : ℝ) < Real.exp 1 := by
    have h := Real.sum_le_exp_of_nonneg (by norm_num : (0 : ℝ) ≤ 1) 5
    have hsum : (∑ i ∈ Finset.range 5, (1 : ℝ) ^ i / (i.factorial : ℝ)) = 65 / 24 := by
      simp [Finset.sum_range_succ, Nat.factorial]
      norm_num
    have hstrict : (65 / 24 : ℝ) < Real.exp 1 := by
      have h6 := Real.sum_le_exp_of_nonneg (by norm_num : (0 : ℝ) ≤ 1) 6
      have hsum6 : (∑ i ∈ Finset.range 6, (1 : ℝ) ^ i / (i.factorial : ℝ)) = 163 / 60 := by
        simp [Finset.sum_range_succ, Nat.factorial]
        norm_num
      linarith
    exact hstrict
  have hpow : ((65 / 24 : ℝ) ^ 14) < Real.exp 14 := by
    have h1 : (65 / 24 : ℝ) ^ 14 < (Real.exp 1) ^ 14 :=
      pow_lt_pow_left₀ he (by norm_num) (by norm_num)
    have h2 : (Real.exp 1) ^ 14 = Real.exp 14 := by
      rw [← Real.exp_natCast_mul]
      norm_num
    linarith
  have hnum : (10 : ℝ) ^ 6 < (65 / 24 : ℝ) ^ 14 := by norm_num
  have hexp14 : (10 : ℝ) ^ 6 < Real.exp 14 := lt_trans hnum hpow
  have hmono : Real.exp 14 ≤ Real.exp x := Real.exp_le_exp.mpr hx
  have hgt : (10 : ℝ) ^ 6 < Real.exp x := lt_of_lt_of_le hexp14 hmono
  rw [Real.exp_neg, inv_pow]
  exact inv_strictAnti₀ (by positivity) hgt

end Emergence.WallUVLorentz
