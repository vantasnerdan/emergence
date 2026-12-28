module

public import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

@[expose] public section

/-! P304. Algebraic implications of the stated variational, source and
resolvent bounds. The radial analysis and the discrete spectrum are separate. -/

namespace Emergence.BaryonCoreClosure

/-- The divergence improvement is transverse even for a nonconserved source. -/
theorem transverse_improvement (q₂ qJ d : ℝ) :
    q₂ * (d * qJ) - qJ * (d * q₂) = 0 := by ring

/-- At finite transfer, reversal isolates the interference even for a
complex transition amplitude. -/
theorem transition_interference (x y a b : ℝ) :
    ((x+a)^2 + (y+b)^2 - ((x-a)^2 + (y-b)^2)) / 2 = 2*(x*a + y*b) ∧
    ((x+a)^2 + (y+b)^2 + ((x-a)^2 + (y-b)^2)) / 2 - (x^2+y^2) = a^2+b^2 := by
  constructor <;> ring

/-- Upper and lower norms g,f satisfy the oscillator block resolvent bound.
This propagates the two-state Ritz ceiling to both charges. -/
theorem resolvent_charges (g f lam : ℝ) (hf : 0 ≤ f)
    (hn : g^2 + f^2 = 1) (hlam : lam ≤ 2.64028446)
    (hr : (5 - lam) * f ≤ g) :
    0.6955052 < g^2-f^2 ∧ 1.328339 < 5*(1+2*(g^2-f^2))/9 := by
  have h : 2.35971554 * f ≤ g := by nlinarith
  have hsq := mul_nonneg (sub_nonneg.mpr h)
    (show 0 ≤ g + 2.35971554 * f by linarith)
  constructor <;> nlinarith

/-- Hydrogen estimate on an independent pair after the H² virial identity.
Here p is one arm's mean squared momentum, b bounds the off-diagonal term. -/
theorem relative_pair_ceiling (p b s J : ℝ)
    (hs : 0.6955052 < s) (hb : b^2 + s^2 ≤ 1)
    (hv : 2*p ≤ 2.64028446 + b) (hj : J^2 ≤ p/2) :
    J < 0.916353 := by
  have h : b < 0.718523 := by nlinarith
  nlinarith

/-- Even the weaker B2 bound clears the free electron threshold. -/
theorem core_threshold (s em : ℝ) (hs : 0.6955052 < s) (he : -1.065 < em) :
    (0.711805 : ℝ) < 0.7238 ∧ 0.7238 < 2.572*s + em := by
  constructor <;> linarith

theorem negative_asymmetry (g : ℝ) (hg : 1.328339 ≤ g) :
    2*g*(1-g)/(1+3*g^2) < -0.1386 := by
  apply (div_lt_iff₀ (by positivity : 0 < 1+3*g^2)).mpr
  nlinarith [sq_nonneg (g-1.328339)]

/-- A core/exterior matching sphere with positive exterior winding cannot
also support an independent full unit of core charge. -/
theorem no_double_count (b e : ℝ) (he : 0 < e) (hn : b + e = 1) :
    b < 1 ∧ 1 < 1 + e := by constructor <;> linarith

/-- Polarization of the minimized energy in a diagonal Hessian mode.
The isospin-only deformation misses the entire mixed response. -/
theorem eta_response (k d w : ℝ) (hk : 0 < k) :
    -(d+w)^2/(2*k) - (-(d-w)^2/(2*k)) = -2*d*w/k := by
  field_simp
  ring

/-- The temporal Proca field is a constraint. Stationarity maximizes its
quadratic form and raises the stiffness relative to freezing the field. -/
theorem gauss_response (k j y : ℝ) (hk : 0 < k) :
    j*y - k*y^2/2 ≤ j^2/(2*k) ∧
    (j*y - k*y^2/2 = j^2/(2*k) ↔ k*y = j) := by
  have h : 0 < 2*k := by positivity
  constructor
  · apply (le_div_iff₀ h).mpr
    nlinarith [sq_nonneg (j-k*y)]
  · rw [eq_div_iff h.ne']
    constructor
    · intro he
      have hs : (j-k*y)^2 = 0 := by nlinarith
      exact (sub_eq_zero.mp (sq_eq_zero_iff.mp hs)).symm
    · intro he
      rw [← he]
      ring

end Emergence.BaryonCoreClosure
