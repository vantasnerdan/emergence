module

public import Mathlib.Analysis.Calculus.Deriv.Basic
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

@[expose] public section

/-!
# P302 (`row-04-particle-stability`): Unified Dynamical & Topological Particle Stability

Conditional conservation lemmas, scaling identities and a massless-neutrino
Hydrogen stability boundary:
1. Exact Derrick–Hobart scaling energy `E(λ) = E₂ λ + E₄ / λ + E₆ / λ³ + E₀ λ³`:
   - exact first derivative `E'(λ) = E₂ - E₄ / λ² - 3 E₆ / λ⁴ + 3 E₀ λ²`,
   - exact virial identity `E'(1) = 0 ↔ E₂ + 3 E₀ = E₄ + 3 E₆`,
   - exact second derivative `E''(λ) = 2 E₄ / λ³ + 12 E₆ / λ⁵ + 6 E₀ λ`,
   - strict local minimum & unique global minimum at `λ = 1` when virial holds and `E₄, E₆, E₀ > 0`,
   - exact Derrick collapse no-go when `E₄ = E₆ = 0` (`E'(λ) > 0` for all `λ > 0`),
   - global AM–GM topological coercivity floor `2 √(E₂ E₄) ≤ E(λ)` for all `λ > 0`,
   - exact Fourier-mode Yukawa convexity for the nonlocal `ω`-meson self-energy,
   - wrong-sign `E₄ < 0` negative-curvature destabilization control.
2. Exact discrete charge-conservation stability of the lightest unit-charged warped electron (`Q = -1`)
   and baryon-number conservation stability of the lightest `B = 1` proton, plus the fixed-`I₃`
   pion-radiation threshold `Ω_q = I₃ / Λ < m_π`.
3. Exact warped-Dirac exponential KK gap positivity and the exact bound Hydrogen `1S` capture
   stability boundary `m_n - m_p > m_e - B_H ↔ m_p + m_e - B_H < m_n` and `Δg_S` shift condition.
-/

namespace Emergence.UnifiedParticleStability

/-- Exact 4-term Derrick–Hobart spatial-rescaling energy functional for a 3D Skyrme–`ω` soliton. -/
noncomputable def derrickEnergy (E2 E4 E6 E0 lam : ℝ) : ℝ :=
  E2 * lam + E4 / lam + E6 / lam ^ 3 + E0 * lam ^ 3

/-- Exact analytical first derivative `dE/dλ` of `derrickEnergy`. -/
noncomputable def derrickDeriv (E2 E4 E6 E0 lam : ℝ) : ℝ :=
  E2 - E4 / lam ^ 2 - 3 * E6 / lam ^ 4 + 3 * E0 * lam ^ 2

/-- Exact analytical second derivative `d²E/dλ²` of `derrickEnergy`. -/
noncomputable def derrickSecondDeriv (E4 E6 E0 lam : ℝ) : ℝ :=
  2 * E4 / lam ^ 3 + 12 * E6 / lam ^ 5 + 6 * E0 * lam

/-- Theorem 1: Evaluation of the Derrick scaling energy at equilibrium `λ = 1`. -/
theorem derrickEnergy_at_one (E2 E4 E6 E0 : ℝ) :
    derrickEnergy E2 E4 E6 E0 1 = E2 + E4 + E6 + E0 := by
  unfold derrickEnergy
  norm_num

/-- Theorem 2: Strict positivity of the Derrick energy on `λ > 0` for positive energy components. -/
theorem derrickEnergy_pos {E2 E4 E6 E0 lam : ℝ}
    (h2 : 0 < E2) (h4 : 0 < E4) (h6 : 0 < E6) (h0 : 0 < E0) (hl : 0 < lam) :
    0 < derrickEnergy E2 E4 E6 E0 lam := by
  unfold derrickEnergy
  positivity

/-- Theorem 3: Exact first derivative `HasDerivAt` of `derrickEnergy` for every `λ ≠ 0`. -/
theorem derrick_hasDerivAt (E2 E4 E6 E0 : ℝ) {lam : ℝ} (hl : lam ≠ 0) :
    HasDerivAt (derrickEnergy E2 E4 E6 E0) (derrickDeriv E2 E4 E6 E0 lam) lam := by
  unfold derrickEnergy derrickDeriv
  have h1 : HasDerivAt (fun x : ℝ => E2 * x) (E2 * 1) lam :=
    (hasDerivAt_id lam).const_mul E2
  have h2 : HasDerivAt (fun x : ℝ => E4 / x) (-E4 / lam ^ 2) lam := by
    simpa [div_eq_mul_inv, neg_div] using (hasDerivAt_inv hl).const_mul E4
  have hpow3 : HasDerivAt (fun x : ℝ => x ^ 3) (3 * lam ^ 2) lam := by
    simpa using hasDerivAt_pow 3 lam
  have h3 : HasDerivAt (fun x : ℝ => E6 / x ^ 3) (-(E6 * (3 * lam ^ 2)) / (lam ^ 3) ^ 2) lam := by
    have hinv : HasDerivAt (fun x : ℝ => (x ^ 3)⁻¹) (-(3 * lam ^ 2) / (lam ^ 3) ^ 2) lam :=
      hpow3.inv (pow_ne_zero 3 hl)
    simpa [div_eq_mul_inv, mul_neg, neg_div, mul_comm, mul_left_comm, mul_assoc] using
      hinv.const_mul E6
  have h4 : HasDerivAt (fun x : ℝ => E0 * x ^ 3) (E0 * (3 * lam ^ 2)) lam :=
    hpow3.const_mul E0
  have hsum := ((h1.add h2).add h3).add h4
  convert hsum using 1
  field_simp [hl]
  ring

/-- Theorem 4: Exact Derrick–Hobart virial identity `E'(1) = 0 ↔ E₂ + 3 E₀ = E₄ + 3 E₆`. -/
theorem derrick_virial_iff (E2 E4 E6 E0 : ℝ) :
    derrickDeriv E2 E4 E6 E0 1 = 0 ↔ E2 + 3 * E0 = E4 + 3 * E6 := by
  unfold derrickDeriv
  constructor <;> intro h <;> linarith

/-- Theorem 5: Exact second derivative `HasDerivAt` of `derrickDeriv` for every `λ ≠ 0`. -/
theorem derrick_second_hasDerivAt (E2 E4 E6 E0 : ℝ) {lam : ℝ} (hl : lam ≠ 0) :
    HasDerivAt (derrickDeriv E2 E4 E6 E0) (derrickSecondDeriv E4 E6 E0 lam) lam := by
  unfold derrickDeriv derrickSecondDeriv
  have hc : HasDerivAt (fun _ : ℝ => E2) 0 lam := hasDerivAt_const lam E2
  have hp2 : HasDerivAt (fun x : ℝ => x ^ 2) (2 * lam) lam := by
    simpa using hasDerivAt_pow 2 lam
  have hp4 : HasDerivAt (fun x : ℝ => x ^ 4) (4 * lam ^ 3) lam := by
    simpa using hasDerivAt_pow 4 lam
  have h2 : HasDerivAt (fun x : ℝ => E4 / x ^ 2) (-(E4 * (2 * lam)) / (lam ^ 2) ^ 2) lam := by
    have hinv := hp2.inv (pow_ne_zero 2 hl)
    simpa [div_eq_mul_inv, mul_neg, neg_div, mul_comm, mul_left_comm, mul_assoc] using
      hinv.const_mul E4
  have h3 : HasDerivAt (fun x : ℝ => 3 * E6 / x ^ 4)
      (-(3 * E6 * (4 * lam ^ 3)) / (lam ^ 4) ^ 2) lam := by
    have hinv := hp4.inv (pow_ne_zero 4 hl)
    simpa [div_eq_mul_inv, mul_neg, neg_div, mul_comm, mul_left_comm, mul_assoc] using
      hinv.const_mul (3 * E6)
  have h4 : HasDerivAt (fun x : ℝ => 3 * E0 * x ^ 2) (3 * E0 * (2 * lam)) lam :=
    hp2.const_mul (3 * E0)
  have hsum := ((hc.sub h2).sub h3).add h4
  convert hsum using 1
  field_simp [hl]
  ring

/-- Theorem 6: Exact evaluation `E''(1) = 2 E₄ + 12 E₆ + 6 E₀`. -/
theorem derrick_second_deriv_at_one_eq (E4 E6 E0 : ℝ) :
    derrickSecondDeriv E4 E6 E0 1 = 2 * E4 + 12 * E6 + 6 * E0 := by
  unfold derrickSecondDeriv
  norm_num

/-- Theorem 7: Strict local minimum at `λ = 1`: under exact virial balance with `E₄, E₆, E₀ > 0`,
`E'(1) = 0` and `E''(1) > 0` strictly. -/
theorem derrick_strict_local_min {E2 E4 E6 E0 : ℝ}
    (h4 : 0 < E4) (h6 : 0 < E6) (h0 : 0 < E0) (hvir : E2 + 3 * E0 = E4 + 3 * E6) :
    derrickDeriv E2 E4 E6 E0 1 = 0 ∧ 0 < derrickSecondDeriv E4 E6 E0 1 := by
  constructor
  · exact (derrick_virial_iff E2 E4 E6 E0).2 hvir
  · rw [derrick_second_deriv_at_one_eq]
    linarith

/-- Theorem 8: Strict global convexity `E''(λ) > 0` for every `λ > 0`. -/
theorem derrick_strict_convex_curvature_pos {E4 E6 E0 lam : ℝ}
    (h4 : 0 < E4) (h6 : 0 < E6) (h0 : 0 < E0) (hl : 0 < lam) :
    0 < derrickSecondDeriv E4 E6 E0 lam := by
  unfold derrickSecondDeriv
  positivity

/-- Theorem 9: Exact algebraic excess identity at virial balance showing `E(λ) - E(1)` is a
sum of manifestly nonnegative squares weighted by `(λ - 1)²`. -/
theorem derrick_excess_identity {E2 E4 E6 E0 lam : ℝ}
    (hl : lam ≠ 0) (hvir : E2 + 3 * E0 = E4 + 3 * E6) :
    derrickEnergy E2 E4 E6 E0 lam - derrickEnergy E2 E4 E6 E0 1 =
      (lam - 1) ^ 2 *
        (E4 / lam + E6 * (3 * lam ^ 2 + 2 * lam + 1) / lam ^ 3 + E0 * (lam + 2)) := by
  unfold derrickEnergy
  have hE2 : E2 = E4 + 3 * E6 - 3 * E0 := by linarith
  rw [hE2]
  field_simp [hl]
  ring

/-- Theorem 10: Unique global minimum at `λ = 1` over all `λ > 0` when virial holds and
`E₄ > 0, E₆ ≥ 0, E₀ ≥ 0`. -/
theorem derrick_unique_global_min {E2 E4 E6 E0 lam : ℝ}
    (h4 : 0 < E4) (h6 : 0 ≤ E6) (h0 : 0 ≤ E0) (hl : 0 < lam)
    (hvir : E2 + 3 * E0 = E4 + 3 * E6) :
    derrickEnergy E2 E4 E6 E0 1 ≤ derrickEnergy E2 E4 E6 E0 lam ∧
      (derrickEnergy E2 E4 E6 E0 lam = derrickEnergy E2 E4 E6 E0 1 ↔ lam = 1) := by
  have hdiff := derrick_excess_identity (ne_of_gt hl) hvir
  have hpos_fac :
      0 < E4 / lam + E6 * (3 * lam ^ 2 + 2 * lam + 1) / lam ^ 3 + E0 * (lam + 2) := by
    have t1 : 0 < E4 / lam := div_pos h4 hl
    have t2 : 0 ≤ E6 * (3 * lam ^ 2 + 2 * lam + 1) / lam ^ 3 := by positivity
    have t3 : 0 ≤ E0 * (lam + 2) := by positivity
    linarith
  constructor
  · have hnonneg :
        0 ≤ (lam - 1) ^ 2 *
          (E4 / lam + E6 * (3 * lam ^ 2 + 2 * lam + 1) / lam ^ 3 + E0 * (lam + 2)) :=
      mul_nonneg (sq_nonneg _) (le_of_lt hpos_fac)
    linarith
  · constructor
    · intro heq
      have hzero :
          (lam - 1) ^ 2 *
            (E4 / lam + E6 * (3 * lam ^ 2 + 2 * lam + 1) / lam ^ 3 + E0 * (lam + 2)) = 0 := by
        linarith
      rcases mul_eq_zero.mp hzero with hsq | hfac
      · have : lam - 1 = 0 := sq_eq_zero_iff.mp hsq
        linarith
      · linarith
    · intro h1
      rw [h1]

/-- Theorem 11: Exact Derrick collapse no-go: removing higher-derivative and vector stabilization
(`E₄ = E₆ = 0`) makes `E'(λ) > 0` for all `λ > 0`, forbidding any stationary soliton. -/
theorem derrick_collapse_no_go {E2 E0 : ℝ} (h2 : 0 < E2) (h0 : 0 ≤ E0) :
    (∀ lam : ℝ, 0 < lam → 0 < derrickDeriv E2 0 0 E0 lam) ∧
      ¬ ∃ lam : ℝ, 0 < lam ∧ derrickDeriv E2 0 0 E0 lam = 0 := by
  have hpos : ∀ lam : ℝ, 0 < lam → 0 < derrickDeriv E2 0 0 E0 lam := by
    intro lam hl
    unfold derrickDeriv
    have hterm : 0 ≤ 3 * E0 * lam ^ 2 := by positivity
    simp only [zero_div, mul_zero, sub_zero]
    linarith
  refine ⟨hpos, ?_⟩
  rintro ⟨lam, hl, hz⟩
  exact ne_of_gt (hpos lam hl) hz

/-- Theorem 12: Global AM–GM topological coercivity floor `2 √(E₂ E₄) ≤ E(λ)` for all `λ > 0`. -/
theorem derrick_amgm_topological_floor {E2 E4 E6 E0 lam : ℝ}
    (h2 : 0 ≤ E2) (h4 : 0 ≤ E4) (h6 : 0 ≤ E6) (h0 : 0 ≤ E0) (hl : 0 < lam) :
    2 * Real.sqrt (E2 * E4) ≤ derrickEnergy E2 E4 E6 E0 lam := by
  unfold derrickEnergy
  have hsq : 0 ≤ (Real.sqrt (E2 * lam) - Real.sqrt (E4 / lam)) ^ 2 := sq_nonneg _
  have hprod :
      Real.sqrt (E2 * lam) * Real.sqrt (E4 / lam) = Real.sqrt (E2 * E4) := by
    rw [← Real.sqrt_mul (mul_nonneg h2 (le_of_lt hl))]
    congr 1
    field_simp [ne_of_gt hl]
  have hsq1 : (Real.sqrt (E2 * lam)) ^ 2 = E2 * lam :=
    Real.sq_sqrt (mul_nonneg h2 (le_of_lt hl))
  have hsq2 : (Real.sqrt (E4 / lam)) ^ 2 = E4 / lam :=
    Real.sq_sqrt (div_nonneg h4 (le_of_lt hl))
  have hamgm : 2 * Real.sqrt (E2 * E4) ≤ E2 * lam + E4 / lam := by
    nlinarith [hsq, hprod, hsq1, hsq2]
  have hextra : 0 ≤ E6 / lam ^ 3 + E0 * lam ^ 3 := by positivity
  linarith

/-- Theorem 13: Exact Fourier-space Yukawa convexity: for every momentum `k`, vector mass `mV > 0`,
and scale `λ > 0`, the second derivative of `(λ k² + λ³ mV²)⁻¹` is strictly positive. -/
theorem yukawa_fourier_mode_convex {k mV lam : ℝ} (hm : 0 < mV) (hl : 0 < lam) :
    0 < (2 * k ^ 4 + 6 * lam ^ 2 * k ^ 2 * mV ^ 2 + 12 * lam ^ 4 * mV ^ 4) /
          (lam * k ^ 2 + lam ^ 3 * mV ^ 2) ^ 3 := by
  have hden : 0 < lam * k ^ 2 + lam ^ 3 * mV ^ 2 := by
    have t1 : 0 ≤ lam * k ^ 2 := by positivity
    have t2 : 0 < lam ^ 3 * mV ^ 2 := by positivity
    linarith
  have hnum : 0 < 2 * k ^ 4 + 6 * lam ^ 2 * k ^ 2 * mV ^ 2 + 12 * lam ^ 4 * mV ^ 4 := by
    have t1 : 0 ≤ 2 * k ^ 4 := by positivity
    have t2 : 0 ≤ 6 * lam ^ 2 * k ^ 2 * mV ^ 2 := by positivity
    have t3 : 0 < 12 * lam ^ 4 * mV ^ 4 := by positivity
    linarith
  exact div_pos hnum (pow_pos hden 3)

/-- Theorem 14: Wrong-sign Skyrme quartic control (`E₄ < 0, E₆ = E₀ = 0`): negative curvature
`E''(λ) < 0` for all `λ > 0`, immediately destabilizing the soliton. -/
theorem wrong_sign_k4_negative_curvature {E4 lam : ℝ} (h4 : E4 < 0) (hl : 0 < lam) :
    derrickSecondDeriv E4 0 0 lam < 0 := by
  unfold derrickSecondDeriv
  have h1 : 2 * E4 / lam ^ 3 < 0 := div_neg_of_neg_of_pos (by linarith) (pow_pos hl 3)
  simp only [mul_zero, zero_mul, zero_div, add_zero]
  exact h1


/-- A state carries its own mass and conserved integer. The spectrum must include
the parent. The lightest-state hypothesis is a separate physical input. -/
structure Spectrum (State : Type*) where
  mass : State → ℝ
  number : State → ℤ
  parent : State

theorem list_charge_sum_zero {State : Type*} (number : State → ℤ)
    {xs : List State} (hzero : ∀ p ∈ xs, number p = 0) :
    (xs.map number).sum = 0 := by
  induction xs with
  | nil => simp
  | cons hd tl ih =>
    have hhd := hzero hd (List.mem_cons_self ..)
    have htl := ih (fun p hp => hzero p (List.mem_cons_of_mem hd hp))
    simp only [List.map_cons, List.sum_cons, hhd, htl, add_zero]

/-- Conditional charge exclusion in a specified spectrum of asymptotic states. -/
theorem electron_charge_conservation_stability {State : Type*} (s : Spectrum State)
    (hq : s.number s.parent = -1)
    (hlight : ∀ p, s.mass p < s.mass s.parent → s.number p = 0)
    (daughters : List State) (hlighter : ∀ p ∈ daughters, s.mass p < s.mass s.parent) :
    (daughters.map s.number).sum ≠ s.number s.parent := by
  rw [list_charge_sum_zero s.number (fun p hp => hlight p (hlighter p hp)), hq]
  norm_num

/-- Conditional baryon exclusion under the analogous spectral premise. -/
theorem proton_baryon_conservation_stability {State : Type*} (s : Spectrum State)
    (hb : s.number s.parent = 1)
    (hlight : ∀ p, s.mass p < s.mass s.parent → s.number p = 0)
    (daughters : List State) (hlighter : ∀ p ∈ daughters, s.mass p < s.mass s.parent) :
    (daughters.map s.number).sum ≠ s.number s.parent := by
  rw [list_charge_sum_zero s.number (fun p hp => hlight p (hlighter p hp)), hb]
  norm_num

/-- Two-state witness with a massive parent and a massless daughter. -/
noncomputable def twoLevel (q daughter : ℤ) : Spectrum Bool where
  parent := true
  mass := fun p => if p then 1 else 0
  number := fun p => if p then q else daughter

example : ([false].map (twoLevel (-1) 0).number).sum ≠ (twoLevel (-1) 0).number true := by
  apply electron_charge_conservation_stability (twoLevel (-1) 0) rfl
  · intro p
    cases p <;> simp [twoLevel]
  · simp [twoLevel]

example : ([false].map (twoLevel 1 0).number).sum ≠ (twoLevel 1 0).number true := by
  apply proton_baryon_conservation_stability (twoLevel 1 0) rfl
  · intro p
    cases p <;> simp [twoLevel]
  · simp [twoLevel]

/-- A same-charge zero-energy reference invalidates the premise. -/
example : ¬ ∀ p, (twoLevel (-1) (-1)).mass p < (twoLevel (-1) (-1)).mass true →
    (twoLevel (-1) (-1)).number p = 0 := by
  intro h
  have bad := h false (by simp [twoLevel])
  norm_num [twoLevel] at bad

/-- Theorem 17: Fixed-`I₃` pion-radiation stability ceiling: whenever `I₃ < m_π Λ` with `Λ > 0`,
the nucleon rotational frequency `Ω_q = I₃ / Λ` lies strictly below the pion mass `m_π`. -/
theorem proton_pion_radiation_closed {I3 m_pi Lam : ℝ}
    (hLam : 0 < Lam) (hbound : I3 < m_pi * Lam) :
    I3 / Lam < m_pi := by
  exact (div_lt_iff₀ hLam).2 hbound

/-- Theorem 18: Warped-Dirac exponential KK gap protection: for `S > 0` and `M > 1/2`, the
asymptotic stability factor `exp(2 M S) / (M - 1/2)` is strictly positive and exceeds `1 / (M - 1/2)`. -/
theorem warped_kk_gap_exponential_pos {M S : ℝ} (hM : (1 : ℝ) / 2 < M) (hS : 0 < S) :
    0 < Real.exp (2 * M * S) / (M - 1 / 2) ∧
      1 / (M - 1 / 2) < Real.exp (2 * M * S) / (M - 1 / 2) := by
  have hden : 0 < M - 1 / 2 := by linarith
  have hexp_arg : 0 < 2 * M * S := by positivity
  have hexp_gt_one : 1 < Real.exp (2 * M * S) := Real.one_lt_exp_iff.2 hexp_arg
  exact ⟨div_pos (Real.exp_pos _) hden, (div_lt_div_iff_of_pos_right hden).2 hexp_gt_one⟩

/-- Theorem 19: Exact bound Hydrogen `1S` electron-capture stability window (`P299`):
`m_n - m_p > m_e - B_H ↔ m_p + m_e - B_H < m_n`. -/
theorem hydrogen_stability_window_iff (m_p m_n m_e B_H : ℝ) :
    m_e - B_H < m_n - m_p ↔ m_p + m_e - B_H < m_n := by
  constructor <;> intro h <;> linarith

/-- Theorem 20: Exact scalar-response shift threshold `Δg_S` required to close bound Hydrogen `1S`
electron capture starting from bare splitting `Δ₀`:
`Δ₀ + Δg_S * δm_q > m_e - B_H ↔ Δg_S > (m_e - B_H - Δ₀) / δm_q` for `δm_q > 0`. -/
theorem hydrogen_scalar_response_threshold {Delta0 dgS dmq m_e B_H : ℝ} (hdmq : 0 < dmq) :
    m_e - B_H < Delta0 + dgS * dmq ↔ (m_e - B_H - Delta0) / dmq < dgS := by
  rw [div_lt_iff₀ hdmq]
  constructor <;> intro h <;> linarith

end Emergence.UnifiedParticleStability
