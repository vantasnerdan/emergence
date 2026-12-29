module

public import Mathlib.Algebra.Order.BigOperators.Ring.Finset
public import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
public import Mathlib.Basic.Complex.Basic
public import Mathlib.Analysis.Calculus.Deriv.Basic
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic
import Mathlib.Basic.Complex.BigOperators
import Mathlib.LinearAlgebra.Matrix.Notation
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

@[expose] public section

/-! Exchange of heavy levels at zero momentum, its size, the electroweak calibration and the
determinant of the quark matrices. Overlaps, level sums and matrix elements are numerical inputs. -/
namespace Emergence.QcdMatching

open Finset Matrix

/-- A massless level with no flux through the inner face is constant. Here `w = Z a^2` and
`p = w phi'` is the flux, which the massless field equation keeps constant. -/
theorem massless_constant {w φ p : ℝ → ℝ} {a b : ℝ}
    (hφ : ∀ y ∈ Set.Icc a b, HasDerivAt φ (p y/w y) y)
    (hp : ∀ y ∈ Set.Icc a b, HasDerivAt p 0 y) (h0 : p a = 0) :
    ∀ y ∈ Set.Icc a b, φ y = φ a := by
  have k : ∀ y ∈ Set.Icc a b, p y = 0 := fun y hy => by
    rw [← h0]
    exact constant_of_has_deriv_right_zero (fun x hx => (hp x hx).continuousAt.continuousWithinAt)
      (fun x hx => (hp x ⟨hx.1, hx.2.le⟩).hasDerivWithinAt) y hy
  refine constant_of_has_deriv_right_zero
    (fun x hx => (hφ x hx).continuousAt.continuousWithinAt) fun x hx => ?_
  have e := hφ x ⟨hx.1, hx.2.le⟩
  rw [k x ⟨hx.1, hx.2.le⟩, zero_div] at e; exact e.hasDerivWithinAt

/-- Its kinetic term is the constant squared times `N = int Z`, so `g4^2 = g5^2/N`. -/
theorem constant_norm (Z : ℝ → ℝ) (a b c : ℝ) :
    ∫ y in a..b, Z y*c^2 = (∫ y in a..b, Z y)*c^2 := intervalIntegral.integral_mul_const _ _

/-- Like currents exchange every level with the same sign. -/
theorem level_sum_nonneg {ι : Type*} (s : Finset ι) (f m : ι → ℝ) :
    0 ≤ ∑ n ∈ s, f n^2/m n^2 := sum_nonneg fun _ _ => by positivity

/-- The mixed matter-Higgs sum is bounded by the two diagonal sums. -/
theorem level_sum_mixed {ι : Type*} (s : Finset ι) (f h m : ι → ℝ) :
    (∑ n ∈ s, f n*h n/m n^2)^2 ≤ (∑ n ∈ s, f n^2/m n^2)*(∑ n ∈ s, h n^2/m n^2) := by
  have e := sum_mul_sq_le_sq_mul_sq s (fun n => f n/m n) (fun n => h n/m n)
  have a : ∀ n, f n/m n*(h n/m n) = f n*h n/m n^2 := fun n => by
    rw [div_mul_div_comm, pow_two]
  simpa only [a, div_pow] using e

/-- Size rule: bounded matrix elements and a common running factor bound the shift. -/
theorem shift_le {ι : Type*} (s : Finset ι) (C x B : ι → ℝ) {R : ℝ}
    (hx : ∀ i ∈ s, |x i| ≤ R*B i) :
    |1/2 * ∑ i ∈ s, C i*x i| ≤ 1/2*R*∑ i ∈ s, |C i| * B i := by
  have h : |∑ i ∈ s, C i*x i| ≤ ∑ i ∈ s, |C i| * (R*B i) :=
    (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i hi => by
      rw [abs_mul]; exact mul_le_mul_of_nonneg_left (hx i hi) (abs_nonneg _))
  have e : ∑ i ∈ s, |C i| * (R*B i) = R*∑ i ∈ s, |C i| * B i := by
    rw [mul_sum]; exact sum_congr rfl fun i _ => by ring
  rw [abs_mul, abs_of_pos (by norm_num : (0:ℝ) < 1/2)]
  rw [e] at h; linarith

/-- With the photon pole removed no flux is left in the `W3` or in the `B` field. -/
theorem flux_closes {T Y s2 : ℝ} :
    T - (T - s2*(T + Y)) - s2*(T + Y) = 0 ∧
      Y + (T - s2*(T + Y)) - (1 - s2)*(T + Y) = 0 := by constructor <;> ring

/-- Muon decay measures `r` times the quark charged exchange `C`, because the strip weakens both lepton
vertices. At fixed measured `A` the quark coefficient exceeds `A` by `A (1-r)/r`. -/
theorem charged_remainder {C A r : ℝ} (hr : r ≠ 0) (hA : A = r*C) : C - A = A*(1 - r)/r := by
  subst hA; field_simp

/-- The rotation with a phase has unit determinant. -/
theorem det_phase_rotation {c s : ℝ} (z : ℂ) (h : c^2 + s^2 = 1) (hz : z*star z = 1) :
    det !![(c:ℂ), 0, s*star z; 0, 1, 0; -(s*z), 0, c] = 1 := by
  have h' : (c:ℂ)^2 + (s:ℂ)^2 = 1 := by exact_mod_cast h
  rw [Complex.star_def] at *
  simp [det_fin_three]; linear_combination h' + (s:ℂ)^2*hz

/-- A real rotation in the first two axes. -/
theorem det_rotation_12 {c s : ℝ} (h : c^2 + s^2 = 1) :
    det !![(c:ℂ), s, 0; -s, c, 0; 0, 0, 1] = 1 := by
  have h' : (c:ℂ)^2 + (s:ℂ)^2 = 1 := by exact_mod_cast h
  simp [det_fin_three]; linear_combination h'

/-- A real rotation in the last two axes. -/
theorem det_rotation_23 {c s : ℝ} (h : c^2 + s^2 = 1) :
    det !![1, 0, 0; 0, (c:ℂ), s; 0, -s, c] = 1 := by
  have h' : (c:ℂ)^2 + (s:ℂ)^2 = 1 := by exact_mod_cast h
  simp [det_fin_three]; linear_combination h'

/-- A real orthogonal matrix has determinant one or minus one. -/
theorem det_orthogonal {n : Type*} [Fintype n] [DecidableEq n] (A : Matrix n n ℝ)
    (h : A*Aᵀ = 1) : A.det = 1 ∨ A.det = -1 := by
  have e := congrArg det h
  rw [det_mul, det_transpose, det_one] at e; exact mul_self_eq_one_iff.mp e

/-- The link: two real orthogonal axes around three matrices of unit determinant. -/
theorem det_link {n : Type*} [Fintype n] [DecidableEq n] (A B : Matrix n n ℝ)
    (P Q R : Matrix n n ℂ) (hA : A*Aᵀ = 1) (hB : B*Bᵀ = 1)
    (hP : P.det = 1) (hQ : Q.det = 1) (hR : R.det = 1) :
    ∃ w : ℝ, (w = 1 ∨ w = -1) ∧
      (A.map Complex.ofReal*(P*Q*R)*B.map Complex.ofReal).det = w := by
  have r : ∀ M : Matrix n n ℝ, (M.map Complex.ofReal).det = (M.det : ℂ) := fun M =>
    (RingHom.map_det Complex.ofRealHom M).symm
  refine ⟨A.det*B.det, ?_, ?_⟩
  · rcases det_orthogonal A hA with a | a <;> rcases det_orthogonal B hB with b | b <;>
      rw [a, b] <;> norm_num
  · simp only [det_mul, r, hP, hQ, hR]; push_cast; ring

/-- One link multiplies every down tensor, so for real tensors and real vacuum values the product of
the two determinants is real when the link's determinant is. The angle is then 0 or pi. -/
theorem det_product_real {n : Type*} [Fintype n] [DecidableEq n] (U D : Matrix n n ℝ)
    (W : Matrix n n ℂ) {w : ℝ} (hW : W.det = w) :
    ((U.map Complex.ofReal).det*(W*D.map Complex.ofReal).det).im = 0 := by
  have r : ∀ A : Matrix n n ℝ, (A.map Complex.ofReal).det = (A.det : ℂ) := fun A =>
    (RingHom.map_det Complex.ofRealHom A).symm
  rw [det_mul, r, r, hW, ← Complex.ofReal_mul, ← Complex.ofReal_mul]; exact Complex.ofReal_im _

end Emergence.QcdMatching
