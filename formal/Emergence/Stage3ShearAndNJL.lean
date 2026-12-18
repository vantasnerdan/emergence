module

public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

@[expose] public section

/-! P264, route B2. These are statements about the reduced functional, not
existence of a stationary field or stability against all perturbations. -/

namespace Emergence.Stage3ShearAndNJL

open MeasureTheory

/-- Static saddle functional before eliminating the temporal vector. Under
`x ↦ x / s`, the two gradient terms scale as `s`, the vector mass as `s³`,
and the integrated topological source is invariant. `u` scales the vector. -/
def saddle (E₂ G M I s u : ℝ) : ℝ :=
  s * E₂ - s * u ^ 2 * G - s ^ 3 * u ^ 2 * M + u * I

theorem virial {E₂ G M I : ℝ}
    (scale : HasDerivAt (fun s => saddle E₂ G M I s 1) 0 1)
    (amplitude : HasDerivAt (saddle E₂ G M I 1) 0 1) :
    E₂ = G + 3 * M ∧ I = 2 * (G + M) := by
  have d := hasDerivAt_id' (1 : ℝ)
  have ds := (((d.mul_const E₂).sub ((d.mul_const (1 ^ 2)).mul_const G)).sub
    (((d.pow 3).mul_const (1 ^ 2)).mul_const M)).add_const (1 * I)
  have du := (((hasDerivAt_const (1 : ℝ) (1 * E₂)).sub
    (((d.pow 2).const_mul 1).mul_const G)).sub
    (((d.pow 2).const_mul (1 ^ 3)).mul_const M)).add (d.mul_const I)
  have hs := scale.unique ds
  have hu := amplitude.unique du
  norm_num at hs hu
  constructor <;> linarith

/-- The radial shear stiffness after relaxing the electrostatic field. -/
noncomputable def shear (k m : ℝ) : ℝ :=
  (16 * k ^ 4 + 60 * k ^ 2 * m ^ 2 + 60 * m ^ 4) / (15 * (k ^ 2 + m ^ 2))

theorem relaxed_kernel (k m : ℝ) (h : 0 < k ^ 2 + m ^ 2) :
    (4 / 3 * k ^ 2 + 4 * m ^ 2) +
      (-4 / 3 * k ^ 2 + 16 / 15 * k ^ 4 / (k ^ 2 + m ^ 2)) = shear k m := by
  unfold shear
  field_simp
  ring

theorem shear_gap (k m : ℝ) (h : 0 < k ^ 2 + m ^ 2) :
    shear k m = k ^ 2 + 3 * m ^ 2 +
      (k ^ 4 + 15 * m ^ 4) / (15 * (k ^ 2 + m ^ 2)) := by
  unfold shear
  field_simp
  ring

/-- A uniform relative margin also controls integration against arbitrary
nonnegative weights. The exceptional zero mode contributes zero on both sides. -/
theorem shear_margin (k m : ℝ) :
    (31 / 30) * (k ^ 2 + 3 * m ^ 2) ≤ shear k m := by
  by_cases h : 0 < k ^ 2 + m ^ 2
  · rw [shear_gap k m h, ← sub_le_iff_le_add', le_div_iff₀ (by positivity)]
    nlinarith [sq_nonneg (k ^ 2 - 2 * m ^ 2), sq_nonneg (m ^ 2)]
  · have hk : k = 0 := by nlinarith [sq_nonneg m]
    have hm : m = 0 := by nlinarith [sq_nonneg k]
    simp [hk, hm, shear]

theorem shear_strict (k m : ℝ) (h : 0 < k ^ 2 + m ^ 2) :
    k ^ 2 + 3 * m ^ 2 < shear k m := by
  linarith [shear_margin k m, sq_nonneg m]

/-- The rational kernel has a zero denominator here. Lean's totalized value
matches the zero extension, for which the strict inequality would be false. -/
theorem shear_origin : shear 0 0 = 0 := by norm_num [shear]

/-- Use the virial/Parseval normalization `2 E₂` and the positive spectral
measure (including the squared Fourier amplitude); no nonzero atom is needed. -/
theorem integrated_shear {μ : Measure ℝ} {m E₂ : ℝ} (hE : 0 < E₂)
    (hvir : (∫ k, k ^ 2 + 3 * m ^ 2 ∂μ) = 2 * E₂)
    (hbase : Integrable (fun k => k ^ 2 + 3 * m ^ 2) μ)
    (hs : Integrable (fun k => shear k m) μ) :
    2 * E₂ < ∫ k, shear k m ∂μ := by
  have h := integral_mono (hbase.const_mul (31 / 30 : ℝ)) hs (fun k => shear_margin k m)
  rw [integral_const_mul, hvir] at h
  linarith

/-- NJL static fourth-order term with its positive overall prefactor removed.
The input is the local orthogonal-frame invariant, not a determinant expansion. -/
def njl (a b c : ℝ) : ℝ :=
  4 * (a ^ 2 * b ^ 2 + b ^ 2 * c ^ 2 + c ^ 2 * a ^ 2) - (a ^ 2 + b ^ 2 + c ^ 2) ^ 2

theorem njl_signs : njl 1 1 1 = 3 ∧ njl 3 1 1 = -45 ∧ njl 1 0 0 = -1 := by
  norm_num [njl]

theorem njl_unbounded (bound : ℝ) : ∃ a : ℝ, njl a 0 0 < bound := by
  refine ⟨|bound| + 2, ?_⟩
  have h := abs_nonneg bound
  have h₁ : |bound| + 2 ≤ (|bound| + 2) ^ 2 := by nlinarith
  have h₂ : (|bound| + 2) ^ 2 ≤ ((|bound| + 2) ^ 2) ^ 2 := by nlinarith
  unfold njl
  linarith [neg_le_abs bound]

end Emergence.Stage3ShearAndNJL
