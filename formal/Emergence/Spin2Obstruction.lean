module

public import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

@[expose] public section

/-!
# P262/P265: finite conserved-source spin-two algebra

`X` is the tensor contraction and `Y` the product of traces. Positivity below
is positivity of *physical massive* residues, not of a gauge-fixed massless
propagator. The exchange formulas are the conditional flat-vacuum EFT consumer;
this file does not construct its microscopic gauge quotient or prove the HR
constraint theorem. `s > 0`, `massSq > 0` specify the Euclidean pole domain.
-/
noncomputable section

namespace Emergence.Spin2Obstruction

 def einstein (X Y : ℝ) : ℝ := X - Y / 2
 def fierzPauli (X Y : ℝ) : ℝ := X - Y / 3

 theorem positive_massive_trace_bound (F₂ F₀ : ℝ)
    (h₂ : 0 < F₂) (h₀ : 0 ≤ F₀) :
    -(1 / 3 : ℝ) ≤ -(1 / 3 : ℝ) + F₀ / F₂ := by
  have := div_nonneg h₀ (le_of_lt h₂)
  linarith

 theorem einstein_outside_positive_massive_cone (F₂ F₀ : ℝ)
    (h₂ : 0 < F₂) (h₀ : 0 ≤ F₀) :
    -(1 / 3 : ℝ) + F₀ / F₂ ≠ -(1 / 2 : ℝ) := by
  have := positive_massive_trace_bound F₂ F₀ h₂ h₀
  linarith

 /-- Matching the trace coefficient at an actual massive pole forces this sign. -/
 theorem massive_einstein_scalar_residue (R₂ R₀ : ℝ)
    (h : -R₂ / 3 + R₀ = -R₂ / 2) : R₀ = -R₂ / 6 := by
  linarith

 /-- Equality of the complete massive source numerator, not just a TT probe,
 forces the negative scalar coefficient. -/
 theorem massive_einstein_exchange_forces_scalar (R₂ R₀ : ℝ)
    (h : ∀ X Y : ℝ, R₂ * fierzPauli X Y + R₀ * Y = R₂ * einstein X Y) :
    R₀ = -R₂ / 6 := by
  have ht := h 0 1
  unfold fierzPauli einstein at ht
  linarith

 theorem massive_einstein_negative_scalar (R₂ R₀ : ℝ)
    (h₂ : 0 < R₂) (h : -R₂ / 3 + R₀ = -R₂ / 2) : R₀ < 0 := by
  rw [massive_einstein_scalar_residue R₂ R₀ h]
  linarith

 /-- The conserved isotropic massive-rest-frame source has X=3, Y=9. -/
 theorem isotropic_scalar_witness :
    fierzPauli 3 9 = 0 ∧ einstein 3 9 = -(3 / 2 : ℝ) := by
  norm_num [fierzPauli, einstein]

 /-- A massive numerator at zero mass still contains the vDVZ scalar. -/
 theorem massive_null_limit (X Y : ℝ) :
    fierzPauli X Y = einstein X Y + Y / 6 := by
  unfold fierzPauli einstein
  ring

 def totalWeight (a b : ℝ) : ℝ := a + b
 def relativeWeight (a b : ℝ) : ℝ := a * b / (a + b)
 def plusField (a b C r : ℝ) : ℝ := C + b / (a + b) * r
 def minusField (a b C r : ℝ) : ℝ := C - a / (a + b) * r
 def commonSource (Tg Tf : ℝ) : ℝ := Tg + Tf
 def relativeSource (a b Tg Tf : ℝ) : ℝ := (b * Tg - a * Tf) / (a + b)

 theorem kinetic_weights_positive (a b : ℝ) (ha : 0 < a) (hb : 0 < b) :
    0 < totalWeight a b ∧ 0 < relativeWeight a b := by
  constructor
  · exact add_pos ha hb
  · exact div_pos (mul_pos ha hb) (add_pos ha hb)

 /-- Quadratic-form diagonalization, including the mixed term. -/
 theorem kinetic_diagonalization (a b C r : ℝ) (hA : a + b ≠ 0) :
    a * (plusField a b C r) ^ 2 + b * (minusField a b C r) ^ 2 =
      totalWeight a b * C ^ 2 + relativeWeight a b * r ^ 2 := by
  unfold plusField minusField totalWeight relativeWeight
  field_simp
  ring

 theorem inverse_diagonalization (a b C r : ℝ) (hA : a + b ≠ 0) :
    (a * plusField a b C r + b * minusField a b C r) / (a + b) = C ∧
      plusField a b C r - minusField a b C r = r := by
  unfold plusField minusField
  constructor <;> field_simp <;> ring

 theorem source_diagonalization (a b C r Tg Tf : ℝ) (hA : a + b ≠ 0) :
    plusField a b C r * Tg + minusField a b C r * Tf =
      C * commonSource Tg Tf + r * relativeSource a b Tg Tf := by
  unfold plusField minusField commonSource relativeSource
  field_simp
  ring

 /-- The single-sector source keeps the relative mode; its residue is not zero. -/
 theorem single_sector_relative_residue (a b : ℝ) (ha : a ≠ 0)
    (hb : b ≠ 0) (hA : a + b ≠ 0) :
    (b / (a + b)) ^ 2 / relativeWeight a b = b / (a * (a + b)) := by
  unfold relativeWeight
  field_simp

 def singleMetricExchange (a b s massSq X Y : ℝ) : ℝ :=
    einstein X Y / ((a + b) * s) +
      (b / (a * (a + b))) * fierzPauli X Y / (s + massSq)

 /-- Substitution of both single-sector source maps in the full two-mode kernel. -/
 theorem single_metric_exchange (a b s massSq X Y : ℝ)
    (ha : 0 < a) (hb : 0 < b) (hs : 0 < s) (hm : 0 < massSq) :
    einstein X Y / ((a + b) * s) +
      fierzPauli ((b / (a + b)) ^ 2 * X) ((b / (a + b)) ^ 2 * Y) /
        (relativeWeight a b * (s + massSq)) =
      singleMetricExchange a b s massSq X Y := by
  have ha0 : a ≠ 0 := ne_of_gt ha
  have hb0 : b ≠ 0 := ne_of_gt hb
  have hA : a + b ≠ 0 := ne_of_gt (add_pos ha hb)
  have hs0 : s ≠ 0 := ne_of_gt hs
  have hp : s + massSq ≠ 0 := ne_of_gt (add_pos hs hm)
  unfold singleMetricExchange einstein fierzPauli relativeWeight
  field_simp

 /-- Positive residue of the actual common null sector is compatible with its
 Einstein numerator; the massive-only obstruction does not rule it out. -/
 theorem common_null_residue_positive (a b : ℝ) (ha : 0 < a) (hb : 0 < b) :
    0 < 1 / (a + b) := one_div_pos.mpr (add_pos ha hb)

 theorem pole_domain_positive (a b s massSq : ℝ)
    (ha : 0 < a) (hb : 0 < b) (hs : 0 < s) (hm : 0 < massSq) :
    0 < (a + b) * s ∧ 0 < relativeWeight a b * (s + massSq) ∧
      0 < b / (a * (a + b)) := by
  exact ⟨mul_pos (add_pos ha hb) hs,
    mul_pos (kinetic_weights_positive a b ha hb).2 (add_pos hs hm),
    div_pos hb (mul_pos ha (add_pos ha hb))⟩

 /-- X=Y for nonrelativistic point sources. This is a residue ratio, not
 an extended-body form factor or a curved-space exchange theorem. -/
 theorem point_source_relative_force (a b : ℝ) (ha : a ≠ 0)
    (hA : a + b ≠ 0) :
    (b / (a * (a + b)) * fierzPauli 1 1) /
      ((1 / (a + b)) * einstein 1 1) = 4 * b / (3 * a) := by
  unfold fierzPauli einstein
  field_simp
  ring

 /-- `yukawa` is exp(-m r) in the point-source far-zone/monopole regime.
 The factor at yukawa=1 is 1+4b/(3a), not the infinite-distance limit. -/
 theorem point_source_exchange_factor (a b yukawa : ℝ)
    (ha : a ≠ 0) (hA : a + b ≠ 0) :
    (einstein 1 1 / (a + b) +
      b / (a * (a + b)) * fierzPauli 1 1 * yukawa) /
      (einstein 1 1 / (a + b)) = 1 + 4 * b / (3 * a) * yukawa := by
  unfold fierzPauli einstein
  field_simp
  ring

 theorem unsuppressed_far_zone_factor (a b : ℝ) (ha : a ≠ 0)
    (hA : a + b ≠ 0) :
    (einstein 1 1 / (a + b) + b / (a * (a + b)) * fierzPauli 1 1) /
      (einstein 1 1 / (a + b)) = 1 + 4 * b / (3 * a) := by
  simpa using point_source_exchange_factor a b 1 ha hA

end Emergence.Spin2Obstruction
