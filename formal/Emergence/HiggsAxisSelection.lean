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

end Emergence.HiggsAxisSelection
