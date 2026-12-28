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

/-- Lower comparison for the two radial oscillator blocks. Here t = √2. -/
theorem oscillator_floor (g f t lam : ℝ) (ht : 0 < t) (hs : t^2 = 2)
    (hn : g^2 + f^2 = 1) (hl : 3*g^2 + 5*f^2 - 2*g*f ≤ lam) :
    4 - t ≤ lam := by
  have he : (t+1)*(3*g^2 + 5*f^2 - 2*g*f - (4-t)*(g^2+f^2)) =
      (g-(t+1)*f)^2 := by
    have hd : (t^2-2)*g^2 = 0 := by rw [hs]; ring
    linarith only [hd]
  rw [hn] at he
  have hpos : 0 < t+1 := by linarith
  apply le_trans _ hl
  apply le_of_mul_le_mul_left _ hpos
  linarith [sq_nonneg (g-(t+1)*f)]

/-- Even the recoil prescription cannot evade the scalar oscillator floor
when the normalized squared momentum is bounded by E²+1. -/
theorem recoil_obstruction (lam p t : ℝ)
    (hl : 4-t ≤ lam) (hp : p ≤ lam+1) (ht : t^2 = 2) :
    12.51 < 9*lam - 3*p := by
  have : t < 1.415 := by nlinarith
  linarith

/-- After the kinetic and geometric comparisons, each pair contributes
at least b if b² ≤ 2σ(2/π−κ), with c denoting 2/π−κ. -/
theorem pair_obstruction (r σ c b : ℝ) (hr : 0 < r) (hs : 0 < σ)
    (hb : b^2 ≤ 2*σ*c) :
    b ≤ c/r + σ*r/2 := by
  have h : 0 < 2*σ*r := by positivity
  apply le_of_mul_le_mul_left _ h
  have he : 2*σ*r*(c/r + σ*r/2) = 2*σ*c + (σ*r)^2 := by
    field_simp
  rw [he]
  nlinarith [sq_nonneg (σ*r-b)]

/-- Exact longitudinal resolvent split into a static constraint and
a positive dynamical residue. t and m are squared momentum and mass. -/
theorem longitudinal_resolution (t m s b : ℝ)
    (ht : 0 < t) (hm : 0 < m) (hs : 0 ≤ s) :
    (b^2 + s*b^2/t)/(t+m+s) =
      b^2/(t+m) + s * (m*b^2/(t*(t+m))) / (t+m+s) := by
  field_simp
  ring

/-- Test each Rayleigh form on the fixed radial space, independently of
the angular index. The eliminated charge has nonnegative stiffness. -/
theorem tail_positive (x c₀ c₁ c₂ B : ℝ) (hx : 0 ≤ x) (h₀ : 0 < c₀)
    (h₁ : 0 ≤ c₁) (h₂ : 0 ≤ c₂) (hb : 0 ≤ B) :
    0 < c₀ + x*c₁ + x^2*c₂ + B := by positivity

/-- A single matched background does not fix the finite part. For every
finite coefficient on one mesh there is a matching one on the other. -/
theorem finite_matching_ambiguity (x y a b h k : ℝ) (ha : 0 < a)
    (hb : 0 < b) (hk : h ≠ k) :
    x+h*a = y + ((x-y+h*a)/b)*b ∧ x+h*a ≠ x+k*a := by
  constructor
  · field_simp
    ring
  · intro he
    exact hk (mul_right_cancel₀ ha.ne' (add_left_cancel he))

end Emergence.BaryonCoreClosure
