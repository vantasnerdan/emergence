module

public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Algebra.Order.BigOperators.Ring.Finset
public import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

@[expose] public section

/-!
# P292: UV-Finite Two-Face Induced Einstein Gravity, Universal Bound, Newton/GEM & Geodesic Optics

Machine-checked algebraic, spectral-weight, Cauchy-Schwarz transfer-matrix, and
weak-field graviton exchange theorems for `P292` (advancing Fleet nodes
`row-26-gravity-newton-gem` and `row-27-gravity-local-metric`):
1. Four positive-norm real KK spin packages (`RR`/`DD`: 1 Dirac + 4 real conformal scalars;
   `RD`/`DR`: 2 × [1 Dirac + 1 massive Stückelberg Proca + 1 real conformal scalar]) cancel
   flat-vacuum `a_0` mode-by-mode (`4 - 4 = 0`, `3 + 1 - 4 = 0`) and cancel all bulk and
   single-face Seeley–DeWitt `C_R` UV divergences (`+2 + 2 - 2 - 2 = 0`, left/right faces `= 0`),
   while unmatched-field controls restore UV divergences.
2. Exact Gelfand–Yaglom transfer-matrix determinant identity `A * D - B * C = 1` implies
   `log ((A * D) / (B * C)) = log (1 + 1 / (B * C)) > 0` for `B > 0, C > 0`, with local
   factor cancellation `(p * C) * (B / p) / (A * D) = (B * C) / (1 + B * C)`.
3. Exact discrete Cauchy–Schwarz lower bound on odd-flip positive paths:
   `(∑ a_k)^2 ≤ (∑ a_k exp(w_k)) * (∑ a_k exp(-w_k))`, yielding `B * C ≥ sinh^2(p L)`
   given convergence of the three positive quadratures,
   and the monotone integrand upper bound
   `0 < log (1 + 1 / (B * C)) ≤ log (1 + 1 / sinh^2(p L)) = log ((cosh(p L) / sinh(p L))^2)`.
4. Induced Newton constant positivity `G = 1 / (8 π M_ind^2) > 0`, universal ceiling propagation,
   sign-flip antigravity control (`M_ind^2 < 0, G < 0`), de Donder trace-reversal equality
   `h_00 = h_ij = -2 Φ` (`γ_PPN = 1`), linearized Einstein TT+trace exchange ratio `2` for
   null-ray light bending (`Δφ = 4 G M / b`) vs `0` for scalar-only gravity, and GEM factor `4`.
-/

noncomputable section

namespace Emergence.TwoFaceInducedGravity

/-! ## 1. Spin-Package Flat-`a₀` and Seeley–DeWitt `C_R` UV Cancellations -/

/-- Bosonic-equivalent flat-vacuum degree-of-freedom count `a₀` per spin species:
real scalar `+1`, massive Proca `+3`, 4D Dirac fermion `-4`. -/
def a0Scalar : ℤ := 1
def a0Proca : ℤ := 3
def a0Dirac : ℤ := -4

/-- Seeley–DeWitt `C_R` curvature weights in minimal real scalar units:
minimal scalar `+1`, conformal scalar `0`, 4D Dirac `+2`, 1-form `-2`,
massive Stückelberg Proca `= (-2) - 1 = -3` (distinct from massless Maxwell `-4`). -/
def cRMinimalScalar : ℤ := 1
def cRConformalScalar : ℤ := 0
def cRDirac : ℤ := 2
def cROneForm : ℤ := -2
def cRProca : ℤ := cROneForm - cRMinimalScalar
def cRMaxwell : ℤ := cROneForm - 2 * cRMinimalScalar

/-- Massive Stückelberg Proca has `C_R = -3`, strictly distinct from massless Maxwell `-4`. -/
theorem proca_cR_exact : cRProca = -3 ∧ cRMaxwell = -4 ∧ cRProca ≠ cRMaxwell := by
  decide

/-- Sector `RR` / `DD` package (`1 Dirac + 4 conformal scalars`):
flat `a₀ = 0` and `C_R = +2`. -/
def a0RR : ℤ := a0Dirac + 4 * a0Scalar
def cRRR : ℤ := cRDirac + 4 * cRConformalScalar
def cRDD : ℤ := cRDirac + 4 * cRConformalScalar

/-- Sector `RD` / `DR` package (`2 × [1 Dirac + 1 massive Proca + 1 conformal scalar]`):
flat `a₀ = 0` and `C_R = -2`. -/
def a0RD : ℤ := 2 * (a0Dirac + a0Proca + a0Scalar)
def cRRD : ℤ := 2 * (cRDirac + cRProca + cRConformalScalar)
def cRDR : ℤ := 2 * (cRDirac + cRProca + cRConformalScalar)

/-- Exact mode-by-mode flat-vacuum `a₀` cancellation in all four BC sectors. -/
theorem spin_package_a0_cancellation :
    a0RR = 0 ∧ a0RD = 0 := by
  decide

/-- Exact Seeley–DeWitt `C_R` weights `(+2, +2, -2, -2)` and total bulk + single-face
UV divergence cancellations (left `R`, left `D`, right `R`, right `D` all vanish identically). -/
theorem spin_package_cR_cancellation :
    cRRR = 2 ∧ cRDD = 2 ∧ cRRD = -2 ∧ cRDR = -2 ∧
    cRRR + cRDD + cRRD + cRDR = 0 ∧
    cRRR + cRRD = 0 ∧ cRDD + cRDR = 0 ∧
    cRRR + cRDR = 0 ∧ cRDD + cRRD = 0 := by
  decide

/-- Exposing control (unmatched field): dropping 1 conformal scalar from one `RD` copy
destroys flat-`a₀` cancellation, and dropping 1 massive Proca from one `RD` copy destroys
both flat-`a₀` and bulk `C_R` UV cancellation. -/
theorem unmatched_field_controls :
    (a0Dirac + a0Proca ≠ 0) ∧
    (a0Dirac + a0Scalar ≠ 0) ∧
    (cRRR + cRDD + (cRDirac + cRConformalScalar) + (cRDirac + cRProca + cRConformalScalar) + cRDR ≠ 0) := by
  decide

/-- Exposing control (sector weight sign flip): swapping `(+2, +2, -2, -2)` to `(-2, -2, +2, +2)`
preserves UV cancellation while reversing the sign of the net two-face Einstein weight. -/
theorem sector_weight_sign_flip :
    (-cRRR) + (-cRDD) + (-cRRD) + (-cRDR) = 0 ∧ (-cRRR) = -2 ∧ (-cRRD) = 2 := by
  decide

/-! ## 2. Exact Gelfand–Yaglom Transfer-Matrix Determinant Identity -/

/-- Local boundary normalization and explicit momentum factors `p` and `1/p` cancel identically
in the Gelfand–Yaglom two-face ratio `(p C)(B / p) / (A D) = B C / (1 + B C)`. -/
theorem gelfand_yaglom_ratio {A B C D p : ℝ}
    (hdet : A * D - B * C = 1) (hp : p ≠ 0) (hBC : 0 < B * C) :
    ((p * C) * (B / p)) / (A * D) = (B * C) / (1 + B * C) := by
  have hAD : A * D = 1 + B * C := by linarith
  have hAD_ne : A * D ≠ 0 := by linarith
  rw [hAD]
  field_simp [hp]

/-- For `A D - B C = 1` and `B, C > 0`, the inverse Gelfand–Yaglom ratio satisfies
`(A D) / (B C) = 1 + 1 / (B C)` and its logarithm is strictly positive. -/
theorem transfer_log_det_pos {A B C D : ℝ}
    (hdet : A * D - B * C = 1) (hB : 0 < B) (hC : 0 < C) :
    (A * D) / (B * C) = 1 + 1 / (B * C) ∧
    Real.log ((A * D) / (B * C)) = Real.log (1 + 1 / (B * C)) ∧
    0 < Real.log (1 + 1 / (B * C)) := by
  have hBC : 0 < B * C := mul_pos hB hC
  have hBC_ne : B * C ≠ 0 := ne_of_gt hBC
  have hAD : A * D = 1 + B * C := by linarith
  have hrat : (A * D) / (B * C) = 1 + 1 / (B * C) := by
    rw [hAD]
    field_simp [hBC_ne]
    ring
  refine ⟨hrat, by rw [hrat], ?_⟩
  apply Real.log_pos
  have hinv : 0 < 1 / (B * C) := one_div_pos.mpr hBC
  linarith

/-! ## 3. Exact Cauchy–Schwarz Lower Bound on Odd-Flip Simplex Paths & Universal Bound -/

/-- Discrete Cauchy–Schwarz inequality on reciprocal-exponential positive paths:
for any finite set `s`, nonnegative path weights `a_k ≥ 0`, and real integrated potentials `w_k`,
`(∑ a_k)^2 ≤ (∑ a_k exp(w_k)) * (∑ a_k exp(-w_k))`.
This is the exact algebraic core of `B(p) C(p) ≥ sinh^2(p L)` for all real profiles `W(z)`. -/
theorem odd_flip_cauchy_bound {ι : Type*} (s : Finset ι) (a w : ι → ℝ)
    (ha : ∀ i ∈ s, 0 ≤ a i) :
    (∑ i ∈ s, a i) ^ 2 ≤
      (∑ i ∈ s, a i * Real.exp (w i)) * (∑ i ∈ s, a i * Real.exp (-w i)) := by
  let f : ι → ℝ := fun i => Real.sqrt (a i) * Real.exp (w i / 2)
  let g : ι → ℝ := fun i => Real.sqrt (a i) * Real.exp (-w i / 2)
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq s f g
  have hfg : ∑ i ∈ s, f i * g i = ∑ i ∈ s, a i := by
    refine Finset.sum_congr rfl ?_
    intro i hi
    dsimp only [f, g]
    have hmul : Real.sqrt (a i) * Real.exp (w i / 2) * (Real.sqrt (a i) * Real.exp (-w i / 2)) =
        (Real.sqrt (a i) * Real.sqrt (a i)) * (Real.exp (w i / 2) * Real.exp (-w i / 2)) := by
      ring
    rw [hmul, Real.mul_self_sqrt (ha i hi), ← Real.exp_add]
    have hzero : w i / 2 + -w i / 2 = 0 := by ring
    rw [hzero, Real.exp_zero, mul_one]
  have hf2 : ∑ i ∈ s, f i ^ 2 = ∑ i ∈ s, a i * Real.exp (w i) := by
    refine Finset.sum_congr rfl ?_
    intro i hi
    dsimp only [f]
    rw [mul_pow, Real.sq_sqrt (ha i hi), sq, ← Real.exp_add]
    have hadd : w i / 2 + w i / 2 = w i := by ring
    rw [hadd]
  have hg2 : ∑ i ∈ s, g i ^ 2 = ∑ i ∈ s, a i * Real.exp (-w i) := by
    refine Finset.sum_congr rfl ?_
    intro i hi
    dsimp only [g]
    rw [mul_pow, Real.sq_sqrt (ha i hi), sq, ← Real.exp_add]
    have hadd : -w i / 2 + -w i / 2 = -w i := by ring
    rw [hadd]
  rw [hfg, hf2, hg2] at hcs
  exact hcs

open Filter Topology in
/-- Positive quadratures pass the reciprocal-weight bound to the limit.
Identifying the three limits with transfer entries is an analytic input. -/
theorem odd_flip_limit {ι : Type*} (s : ℕ → Finset ι) (a w : ℕ → ι → ℝ)
    {B C p L : ℝ} (ha : ∀ n i, i ∈ s n → 0 ≤ a n i)
    (hμ : Tendsto (fun n => ∑ i ∈ s n, a n i) atTop (𝓝 (Real.sinh (p * L))))
    (hb : Tendsto (fun n => ∑ i ∈ s n, a n i * Real.exp (w n i)) atTop (𝓝 B))
    (hc : Tendsto (fun n => ∑ i ∈ s n, a n i * Real.exp (-w n i)) atTop (𝓝 C)) :
    (Real.sinh (p * L)) ^ 2 ≤ B * C :=
  le_of_tendsto_of_tendsto (hμ.pow 2) (hb.mul hc)
    (Eventually.of_forall fun n => odd_flip_cauchy_bound (s n) (a n) (w n) (ha n))

/-- Strict positivity of `sinh x` for `x > 0`. -/
theorem sinh_pos_of_pos {x : ℝ} (hx : 0 < x) : 0 < Real.sinh x := by
  rw [Real.sinh_eq]
  have hlt : Real.exp (-x) < Real.exp x := Real.exp_lt_exp.mpr (by linarith)
  linarith

/-- Hyperbolic identity `1 + 1 / sinh^2(x) = (cosh(x) / sinh(x))^2` for all `x > 0`. -/
theorem one_add_inv_sinh_sq {x : ℝ} (hx : 0 < x) :
    1 + 1 / (Real.sinh x) ^ 2 = (Real.cosh x / Real.sinh x) ^ 2 := by
  have hs : Real.sinh x ≠ 0 := ne_of_gt (sinh_pos_of_pos hx)
  have hpyth : (Real.cosh x) ^ 2 - (Real.sinh x) ^ 2 = 1 := Real.cosh_sq_sub_sinh_sq x
  have hcosh : (Real.cosh x) ^ 2 = (Real.sinh x) ^ 2 + 1 := by linarith
  rw [div_pow, hcosh]
  field_simp [hs]

/-- Monotone integrand upper bound: whenever `sinh^2(p L) ≤ B C` for `p > 0, L > 0`,
`0 < log(1 + 1 / (B C)) ≤ log(1 + 1 / sinh^2(p L)) = log((cosh(p L) / sinh(p L))^2)`. -/
theorem integrand_universal_upper_bound {B C p L : ℝ}
    (hp : 0 < p) (hL : 0 < L) (hBC_ge : (Real.sinh (p * L)) ^ 2 ≤ B * C) :
    0 < Real.log (1 + 1 / (B * C)) ∧
    Real.log (1 + 1 / (B * C)) ≤ Real.log (1 + 1 / (Real.sinh (p * L)) ^ 2) ∧
    Real.log (1 + 1 / (Real.sinh (p * L)) ^ 2) =
      Real.log ((Real.cosh (p * L) / Real.sinh (p * L)) ^ 2) := by
  have hpL : 0 < p * L := mul_pos hp hL
  have hsinh_pos : 0 < Real.sinh (p * L) := sinh_pos_of_pos hpL
  have hsinh_sq_pos : 0 < (Real.sinh (p * L)) ^ 2 := sq_pos_of_pos hsinh_pos
  have hBC_pos : 0 < B * C := lt_of_lt_of_le hsinh_sq_pos hBC_ge
  have h1 : 0 < 1 + 1 / (B * C) := by positivity
  have hgt1 : 1 < 1 + 1 / (B * C) := by
    have : 0 < 1 / (B * C) := one_div_pos.mpr hBC_pos
    linarith
  have hle : 1 + 1 / (B * C) ≤ 1 + 1 / (Real.sinh (p * L)) ^ 2 := by
    have hinv : 1 / (B * C) ≤ 1 / (Real.sinh (p * L)) ^ 2 :=
      one_div_le_one_div_of_le hsinh_sq_pos hBC_ge
    linarith
  refine ⟨Real.log_pos hgt1, Real.log_le_log h1 hle, ?_⟩
  rw [one_add_inv_sinh_sq hpL]

/-! ## 4. Induced Planck Scale, Positivity of `G`, Sign-Flip Antigravity & Linearized Einstein Exchange -/

/-- Induced reduced Planck mass squared `M_ind^2 = U^2 F / (48 π^2)` and Newton constant
`G = 1 / (8 π M_ind^2)`. -/
def inducedMRedSq (U F : ℝ) : ℝ := U ^ 2 * F / (48 * Real.pi ^ 2)
def inducedG (MredSq : ℝ) : ℝ := 1 / (8 * Real.pi * MredSq)

/-- Positivity of induced `M_ind^2` and attractive Newton constant `G > 0` for any `U > 0, F > 0`,
together with propagation of the universal all-real-`W` upper bound `F ≤ 7 ζ(3) / (4 L^2)`. -/
theorem induced_gravity_pos_and_ceiling {U F L zeta3 : ℝ}
    (hU : 0 < U) (hF : 0 < F) (hL : 0 < L)
    (hbound : F ≤ 7 * zeta3 / (4 * L ^ 2)) :
    0 < inducedMRedSq U F ∧
    0 < inducedG (inducedMRedSq U F) ∧
    inducedMRedSq U F ≤ 7 * zeta3 * U ^ 2 / (192 * Real.pi ^ 2 * L ^ 2) := by
  have hpi : 0 < Real.pi := Real.pi_pos
  have hM : 0 < inducedMRedSq U F := by
    unfold inducedMRedSq
    positivity
  have hG : 0 < inducedG (inducedMRedSq U F) := by
    unfold inducedG
    positivity
  refine ⟨hM, hG, ?_⟩
  unfold inducedMRedSq
  have hden : (0 : ℝ) < 48 * Real.pi ^ 2 := by positivity
  have hmul : U ^ 2 * F ≤ U ^ 2 * (7 * zeta3 / (4 * L ^ 2)) :=
    mul_le_mul_of_nonneg_left hbound (sq_nonneg U)
  have hdiv : U ^ 2 * F / (48 * Real.pi ^ 2) ≤
      U ^ 2 * (7 * zeta3 / (4 * L ^ 2)) / (48 * Real.pi ^ 2) :=
    div_le_div_of_nonneg_right hmul (le_of_lt hden)
  have heq : U ^ 2 * (7 * zeta3 / (4 * L ^ 2)) / (48 * Real.pi ^ 2) =
      7 * zeta3 * U ^ 2 / (192 * Real.pi ^ 2 * L ^ 2) := by
    have hLne : L ≠ 0 := ne_of_gt hL
    have hpine : Real.pi ≠ 0 := ne_of_gt hpi
    field_simp [hLne, hpine]
    ring
  rwa [heq] at hdiv

/-- Exposing control (sign-flip antigravity): reversing the four-sector weights
`(+2, +2, -2, -2) → (-2, -2, +2, +2)` flips `F ↦ -F`, yielding negative `M_ind^2 < 0`
and repulsive Newton coupling `G < 0`. -/
theorem sign_flip_antigravity {U F : ℝ} (hU : 0 < U) (hF : 0 < F) :
    inducedMRedSq U (-F) = -(inducedMRedSq U F) ∧
    inducedMRedSq U (-F) < 0 ∧
    inducedG (inducedMRedSq U (-F)) < 0 := by
  have hpi : 0 < Real.pi := Real.pi_pos
  have hneg : inducedMRedSq U (-F) = -(inducedMRedSq U F) := by
    unfold inducedMRedSq
    ring
  have hMpos : 0 < inducedMRedSq U F := by
    unfold inducedMRedSq
    positivity
  have hMneg : inducedMRedSq U (-F) < 0 := by linarith
  refine ⟨hneg, hMneg, ?_⟩
  unfold inducedG
  have hden_neg : 8 * Real.pi * inducedMRedSq U (-F) < 0 :=
    mul_neg_of_pos_of_neg (by positivity) hMneg
  exact div_neg_of_pos_of_neg one_pos hden_neg

/-- Linearized Einstein conserved-source TT+trace exchange numerator `X - Y / 2`
versus scalar-only gravity `Y / 2` (`X = T_{μν} T'^{μν}`, `Y = T T'`). -/
def einsteinNumerator (X Y : ℝ) : ℝ := X - Y / 2
def scalarOnlyNumerator (Y : ℝ) : ℝ := Y / 2

/-- De Donder trace reversal on a static mass (`h̄_{00} = -4 Φ`, `h̄_{ij} = 0`, `h̄ = 4 Φ`)
gives equal metric potentials `h_{00} = -2 Φ` and `h_{ij} = -2 Φ` (`γ_PPN = 1`, zero bimetric
deviation) and exact GR light deflection `4 G M / b = (1 + γ_PPN) * (2 G M / b)`. -/
theorem de_donder_equal_potentials_gamma_one (Phi G M b : ℝ) (hPhi : Phi ≠ 0) :
    let hbar00 := -4 * Phi
    let hbar_ij := (0 : ℝ)
    let hbar_tr := -hbar00
    let h00 := hbar00 + hbar_tr / 2
    let hij := hbar_ij - hbar_tr / 2
    let gamma_ppn := hij / h00
    h00 = -2 * Phi ∧ hij = -2 * Phi ∧ gamma_ppn = 1 ∧
    (1 + gamma_ppn) * (2 * G * M / b) = 4 * G * M / b := by
  dsimp only
  have h2Phi : -2 * Phi ≠ 0 := mul_ne_zero (by norm_num) hPhi
  refine ⟨by ring, by ring, ?_, ?_⟩
  · have hnum : (0 : ℝ) - -(-4 * Phi) / 2 = -2 * Phi := by ring
    have hden : -4 * Phi + -(-4 * Phi) / 2 = -2 * Phi := by ring
    rw [hnum, hden, div_self h2Phi]
  · have hnum : (0 : ℝ) - -(-4 * Phi) / 2 = -2 * Phi := by ring
    have hden : -4 * Phi + -(-4 * Phi) / 2 = -2 * Phi := by ring
    rw [hnum, hden, div_self h2Phi]
    ring

/-- Exact linearized Einstein exchange factor `2` for null-ray light deflection (`T' = 0`)
relative to massive-dust exchange (`T_{μν} T'^{μν} = T T'`), contrasted with the scalar-only
gravity control which predicts strictly ZERO light deflection (`0`). -/
theorem einstein_light_bending_factor_two_vs_scalar_zero {rho E : ℝ}
    (hrho : 0 < rho) (hE : 0 < E) :
    einsteinNumerator (rho * E ^ 2) (rho * E ^ 2) = rho * E ^ 2 / 2 ∧
    einsteinNumerator (rho * E ^ 2) 0 = rho * E ^ 2 ∧
    einsteinNumerator (rho * E ^ 2) 0 / einsteinNumerator (rho * E ^ 2) (rho * E ^ 2) = 2 ∧
    scalarOnlyNumerator 0 = 0 := by
  unfold einsteinNumerator scalarOnlyNumerator
  have hpos : rho * E ^ 2 ≠ 0 := ne_of_gt (mul_pos hrho (sq_pos_of_pos hE))
  refine ⟨by ring, by ring, ?_, by ring⟩
  field_simp [hpos]
  ring

/-- Linearized gravitomagnetic coupling: with `h_{0i} = -4 V_i`, the metric cross term
`2 g_{0i} v^i = -8 (v · V)` produces leading-order test-particle Lagrangian interaction
`-4 (v · V)` and exact Lorentz-type GEM force coefficient `-4` on `v × (∇ × V)`. -/
theorem gem_lorentz_factor_four (v1 v2 V1 V2 : ℝ) :
    let cross := 2 * (-4 * V1) * v1 + 2 * (-4 * V2) * v2
    cross / 2 = -4 * (v1 * V1 + v2 * V2) := by
  dsimp only
  ring

end Emergence.TwoFaceInducedGravity
