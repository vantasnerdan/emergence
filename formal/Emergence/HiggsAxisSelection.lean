module

public import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
public import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

@[expose] public section

/-! Algebraic steps for the P305 scalar EFT. The oscillator overlaps, numerical
spectrum and branching of the link potential are tested by the Python verifier. -/

namespace Emergence.HiggsAxisSelection

/-- The reflected hop spectrum changes its preferred member at a midpoint.
Here the sign of the charge has already been absorbed in the coordinate. -/
theorem lower_axis_iff {a b r : ℝ} (hab : a < b) :
    2 * (a - r/4)^2 < 2 * (b - r/4)^2 ↔ r < 2 * (a + b) := by
  have factor : 2 * (b - r/4)^2 - 2 * (a - r/4)^2 =
      (b - a) * (2 * (a + b) - r) := by ring
  rw [← sub_pos, factor, mul_pos_iff_of_pos_left (sub_pos.mpr hab), sub_pos]

/-- An off-diagonal matrix element of an operator commuting with a diagonal
clock vanishes between distinct frequencies. The two clocks need only have
the same labels after transforming the site basis. -/
theorem link_off_diagonal {n : Type*} [Fintype n] [DecidableEq n]
    (k : n → ℝ) (C : Matrix n n ℝ)
    (h : Matrix.diagonal k * C = C * Matrix.diagonal k)
    (i j : n) (hij : k i ≠ k j) : C i j = 0 := by
  have he := congrArg (fun M => M i j) h
  change (Matrix.diagonal k * C) i j = (C * Matrix.diagonal k) i j at he
  rw [Matrix.diagonal_mul, Matrix.mul_diagonal] at he
  exact (mul_eq_zero.mp (show (k i - k j) * C i j = 0 by
    rw [sub_mul, he, mul_comm]; ring)).resolve_left (sub_ne_zero.mpr hij)

/-- Orthogonal minima cannot reproduce the common-copy rank-one obstruction. -/
theorem link_det_square {n : Type*} [Fintype n] [DecidableEq n]
    (C : Matrix n n ℝ) (h : C.transpose * C = 1) : C.det ^ 2 = 1 := by
  rw [sq, ← Matrix.det_transpose C, ← Matrix.det_mul]
  simpa using congrArg Matrix.det h

/-- Determinant of the contracted neutrino matrix. An explicit right inverse
keeps the nonsingularity premise visible even for singular Dirac matrices. -/
theorem seesaw_product {K : Type*} [Field K]
    (O C R L : Matrix (Fin 3) (Fin 3) K) (v : Fin 3 → K) (h : R * L = 1) :
    let D := O * Matrix.diagonal v * C
    (-(D * L * D.transpose)).det * R.det =
      -((O.det * (∏ i, v i) * C.det) ^ 2) := by
  have hdet := congrArg Matrix.det h
  rw [Matrix.det_mul, Matrix.det_one] at hdet
  dsimp only
  rw [Matrix.det_neg, Matrix.det_mul, Matrix.det_transpose, Matrix.det_mul,
    Matrix.det_mul, Matrix.det_mul, Matrix.det_diagonal, Fintype.card_fin]
  calc
    _ = -((O.det * (∏ i, v i) * C.det)^2) * (R.det * L.det) := by ring
    _ = _ := by rw [hdet, mul_one]

/-- A source estimate controls the inverse response only if the perturbation
bound is strictly smaller than the original gap. -/
theorem leakage_bound {e g d s : ℝ} (gap : d < g) (response : g * e ≤ s + d * e) :
    e ≤ s / (g - d) := by
  rw [le_div_iff₀ (sub_pos.mpr gap)]
  linarith

/-- A boundary vector with nonzero projections on every clock eigenspace
fixes a commuting link, including all relative column signs. -/
theorem boundary_link_unique {n : Type*} [Fintype n] [DecidableEq n]
    (k s : n → ℝ) (hk : Function.Injective k) (hs : ∀ i, s i ≠ 0)
    (C : Matrix n n ℝ) (h : Matrix.diagonal k * C = C * Matrix.diagonal k)
    (hb : C.mulVec s = s) : C = 1 := by
  have off (i j : n) (hne : i ≠ j) : C i j = 0 :=
    link_off_diagonal k C h i j (fun e => hne (hk e))
  ext i j
  by_cases hij : i = j
  · subst j
    have hi := congrFun hb i
    change ∑ j, C i j * s j = s i at hi
    rw [Finset.sum_eq_single i] at hi
    · rw [Matrix.one_apply_eq]
      exact mul_right_cancel₀ (hs i) (by rw [hi, one_mul])
    · intro j _ hji
      rw [off i j (Ne.symm hji), zero_mul]
    · simp
  · rw [off i j hij, Matrix.one_apply_ne hij]

/-- Imaginary part of the us,cb,ub*,cs* quartet in standard CKM angles.
Here x and y are the real and imaginary phase components. -/
theorem ckm_quartet (s c t d u e x y : ℝ) :
    s * e * (t * e) * u * (y * (c*d - s*t*u*x) + x * (s*t*u*y)) =
      s*c*t*d*u*e^2*y := by ring

/-- Spectral weights for the charged Gram. A common term, linear mass
term, and x log x term cancel at squared masses 0,1,2,4. The next
moment survives, so a finite cutoff can leave a directional residue. -/
theorem gram_moments (z a b c : ℝ) :
    z - 4*(z+a+c) + 4*(z+2*a+2*b+4*c) - (z+4*a+8*b+16*c) = -4*c := by
  ring

end Emergence.HiggsAxisSelection
