module

public import Mathlib.Basic.Complex.Basic
public import Mathlib.Basic.Real.Basic
public import Mathlib.Data.Matrix.Basic
public import Mathlib.LinearAlgebra.Matrix.Notation
public import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

@[expose] public section

/-!
# P271. Exact SU(2) weights for the spin-projected clock levels

Exact SU(2) weights used in P271 `attempts/0002` (spin-projected clock levels).
Everything here is finite-dimensional algebra or rational arithmetic. Nothing
below says which operator the clock Hamiltonian contains.

The spin-3/2 matrices `Ix`, `Iy`, `Iz` are written in the rational basis
obtained from the standard one (`m = 3/2, 1/2, -1/2, -3/2`, ladder entries
`√3, 2, √3`) by the diagonal rescaling `D = diag(√3, 1, 1, √3)`, so that
`I_a = D I_a^std D⁻¹`. The raising operator then has entries `3, 2, 1` and the
lowering operator `1, 2, 3`. Polynomial identities in the three matrices are
unchanged by this similarity; `rescale_Ix`, `rescale_Iy` and `rescale_Iz`
check the intertwining for any `r` with `r * r = 3`.

1. `casimir`, `comm_xy`, `comm_yz`, `comm_zx`: `I·I = 15/4` and
   `[I_a, I_b] = i ε_abc I_c`, which certify the matrices.
2. `T_sq_sum`: the trace-free symmetric tensor
   `T_ab = (I_a I_b + I_b I_a)/2 - (s/3) δ_ab`, `s = 15/4`, has
   `Σ_ab T_ab T_ab = 15/2`.
3. `clifford`: for symmetric trace-free `e`,
   `(Σ_ab e_ab T_ab)² = (3/2) (Σ_ab e_ab²)`. `clifford_real` is the same for
   real `e`.
4. `half_anticomm`, `halfT_eq_zero`: for spin 1/2,
   `(I_a I_b + I_b I_a)/2 = (1/4) δ_ab`, so the trace-free tensor vanishes.
5. `classical_norm`: for a real vector with `q·q = s`, the tensor
   `q_a q_b - (s/3) δ_ab` has squared norm `(2/3) s²`; `classical_threeHalves`,
   `quantum_classical_ratio` and `classical_half` evaluate it at `s = 15/4`
   and `s = 3/4`.
6. `weight_half`, `weight_threeHalves`, `moments_half`,
   `moments_threeHalves`: the recoupling weights `w_R = (2R+1)/(3(2I+1))` and
   their second and third moments in `δ_R = (R(R+1) - I(I+1))/2`.
   `weight_sum` and `moments` are the same statements for general `I`.
   `cgSq_sum` and `weight_from_cg` record the three tabulated squared
   Clebsch–Gordan coefficients entering the `I = 3/2`, `R = 1/2` weight.
-/

namespace Emergence.ClockSpinWeights

open Matrix

/-! ### 1. Spin-3/2 matrices -/

/-- `I_x` for spin 3/2 in the rational basis. -/
noncomputable def Ix : Matrix (Fin 4) (Fin 4) ℂ :=
  !![0, 3 / 2, 0, 0;
     1 / 2, 0, 1, 0;
     0, 1, 0, 1 / 2;
     0, 0, 3 / 2, 0]

/-- `I_y` for spin 3/2 in the rational basis. -/
noncomputable def Iy : Matrix (Fin 4) (Fin 4) ℂ :=
  !![0, -(3 / 2) * Complex.I, 0, 0;
     1 / 2 * Complex.I, 0, -Complex.I, 0;
     0, Complex.I, 0, -(1 / 2) * Complex.I;
     0, 0, 3 / 2 * Complex.I, 0]

/-- `I_z` for spin 3/2. -/
noncomputable def Iz : Matrix (Fin 4) (Fin 4) ℂ :=
  !![3 / 2, 0, 0, 0;
     0, 1 / 2, 0, 0;
     0, 0, -(1 / 2), 0;
     0, 0, 0, -(3 / 2)]

/-- The three spin-3/2 components, indexed `0, 1, 2 = x, y, z`. -/
noncomputable def spin : Fin 3 → Matrix (Fin 4) (Fin 4) ℂ := ![Ix, Iy, Iz]

/-- Kronecker delta on the three Cartesian indices. -/
def kron (a b : Fin 3) : ℂ := if a = b then 1 else 0

/-- Entrywise evaluation of an identity between explicit complex matrices. -/
local macro "entries4" : tactic =>
  `(tactic| (ext i j; fin_cases i <;> fin_cases j <;>
      simp [Ix, Iy, Iz, Matrix.mul_apply, Fin.sum_univ_four, Complex.ext_iff] <;> norm_num))

theorem casimir : Ix * Ix + Iy * Iy + Iz * Iz = (15 / 4 : ℂ) • 1 := by
  entries4

theorem comm_xy : Ix * Iy - Iy * Ix = Complex.I • Iz := by
  entries4

theorem comm_yz : Iy * Iz - Iz * Iy = Complex.I • Ix := by
  entries4

theorem comm_zx : Iz * Ix - Ix * Iz = Complex.I • Iy := by
  entries4

/-! The standard matrices with ladder entries `r, 2, r`, `r * r = 3`. -/

noncomputable def stdIx (r : ℂ) : Matrix (Fin 4) (Fin 4) ℂ :=
  !![0, r / 2, 0, 0;
     r / 2, 0, 1, 0;
     0, 1, 0, r / 2;
     0, 0, r / 2, 0]

noncomputable def stdIy (r : ℂ) : Matrix (Fin 4) (Fin 4) ℂ :=
  !![0, -(r / 2) * Complex.I, 0, 0;
     r / 2 * Complex.I, 0, -Complex.I, 0;
     0, Complex.I, 0, -(r / 2) * Complex.I;
     0, 0, r / 2 * Complex.I, 0]

/-- The diagonal rescaling `D = diag(r, 1, 1, r)`. -/
def rescale (r : ℂ) : Matrix (Fin 4) (Fin 4) ℂ :=
  !![r, 0, 0, 0;
     0, 1, 0, 0;
     0, 0, 1, 0;
     0, 0, 0, r]

theorem rescale_Ix (r : ℂ) (hr : r * r = 3) : Ix * rescale r = rescale r * stdIx r := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [Ix, stdIx, rescale, Matrix.mul_apply, Fin.sum_univ_four] <;>
    first
      | ring1
      | linear_combination (-(1 / 2 : ℂ)) * hr

theorem rescale_Iy (r : ℂ) (hr : r * r = 3) : Iy * rescale r = rescale r * stdIy r := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [Iy, stdIy, rescale, Matrix.mul_apply, Fin.sum_univ_four] <;>
    first
      | ring1
      | linear_combination (1 / 2 * Complex.I) * hr
      | linear_combination (-(1 / 2) * Complex.I) * hr

theorem rescale_Iz (r : ℂ) : Iz * rescale r = rescale r * Iz := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [Iz, rescale, Matrix.mul_apply, Fin.sum_univ_four] <;> ring

/-! ### 2. The trace-free symmetric tensor -/

/-- `T_ab = (I_a I_b + I_b I_a)/2 - (s/3) δ_ab` with `s = 15/4`. -/
noncomputable def T (a b : Fin 3) : Matrix (Fin 4) (Fin 4) ℂ :=
  (1 / 2 : ℂ) • (spin a * spin b + spin b * spin a) - ((15 / 4 : ℂ) / 3 * kron a b) • 1

theorem T_symm (a b : Fin 3) : T a b = T b a := by
  simp only [T, kron, eq_comm, add_comm]

local macro "entriesT" : tactic =>
  `(tactic| (ext i j; fin_cases i <;> fin_cases j <;>
      simp [T, spin, kron, Ix, Iy, Iz, Matrix.mul_apply, Fin.sum_univ_four,
        Complex.ext_iff] <;> norm_num))

theorem T_xx : T 0 0 =
    !![-(1 / 2), 0, 3 / 2, 0;
       0, 1 / 2, 0, 1 / 2;
       1 / 2, 0, 1 / 2, 0;
       0, 3 / 2, 0, -(1 / 2)] := by
  entriesT

theorem T_yy : T 1 1 =
    !![-(1 / 2), 0, -(3 / 2), 0;
       0, 1 / 2, 0, -(1 / 2);
       -(1 / 2), 0, 1 / 2, 0;
       0, -(3 / 2), 0, -(1 / 2)] := by
  entriesT

theorem T_zz : T 2 2 =
    !![1, 0, 0, 0;
       0, -1, 0, 0;
       0, 0, -1, 0;
       0, 0, 0, 1] := by
  entriesT

theorem T_xy : T 0 1 =
    !![0, 0, -(3 / 2) * Complex.I, 0;
       0, 0, 0, -(1 / 2) * Complex.I;
       1 / 2 * Complex.I, 0, 0, 0;
       0, 3 / 2 * Complex.I, 0, 0] := by
  entriesT

theorem T_xz : T 0 2 =
    !![0, 3 / 2, 0, 0;
       1 / 2, 0, 0, 0;
       0, 0, 0, -(1 / 2);
       0, 0, -(3 / 2), 0] := by
  entriesT

theorem T_yz : T 1 2 =
    !![0, -(3 / 2) * Complex.I, 0, 0;
       1 / 2 * Complex.I, 0, 0, 0;
       0, 0, 0, 1 / 2 * Complex.I;
       0, 0, -(3 / 2) * Complex.I, 0] := by
  entriesT

theorem T_trace : T 0 0 + T 1 1 + T 2 2 = 0 := by
  rw [T_xx, T_yy, T_zz]
  ext i j
  fin_cases i <;> fin_cases j <;> simp <;> norm_num

theorem T_sq_sum : ∑ a, ∑ b, T a b * T a b = (15 / 2 : ℂ) • 1 := by
  simp only [Fin.sum_univ_three, T_symm 1 0, T_symm 2 0, T_symm 2 1,
    T_xx, T_yy, T_zz, T_xy, T_xz, T_yz]
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [Complex.ext_iff] <;> norm_num

/-! ### 3. Clifford property -/

/-- A symmetric trace-free `3 × 3` array from its five independent entries. -/
def quad (e11 e22 e12 e13 e23 : ℂ) : Matrix (Fin 3) (Fin 3) ℂ :=
  !![e11, e12, e13;
     e12, e22, e23;
     e13, e23, -e11 - e22]

/-- The contraction `Σ_ab e_ab T_ab` as an explicit matrix. -/
theorem contraction (e11 e22 e12 e13 e23 : ℂ) :
    ∑ a, ∑ b, quad e11 e22 e12 e13 e23 a b • T a b =
      !![-(3 / 2) * (e11 + e22), 3 * (e13 - Complex.I * e23),
           3 / 2 * (e11 - e22) - 3 * Complex.I * e12, 0;
         e13 + Complex.I * e23, 3 / 2 * (e11 + e22), 0,
           1 / 2 * (e11 - e22) - Complex.I * e12;
         1 / 2 * (e11 - e22) + Complex.I * e12, 0, 3 / 2 * (e11 + e22),
           -(e13 - Complex.I * e23);
         0, 3 / 2 * (e11 - e22) + 3 * Complex.I * e12, -(3 * (e13 + Complex.I * e23)),
           -(3 / 2) * (e11 + e22)] := by
  simp only [Fin.sum_univ_three, T_symm 1 0, T_symm 2 0, T_symm 2 1,
    T_xx, T_yy, T_zz, T_xy, T_xz, T_yz]
  ext i j
  fin_cases i <;> fin_cases j <;> simp [quad] <;> ring

theorem clifford (e11 e22 e12 e13 e23 : ℂ) :
    (∑ a, ∑ b, quad e11 e22 e12 e13 e23 a b • T a b) ^ 2 =
      (3 / 2 * ∑ a, ∑ b, quad e11 e22 e12 e13 e23 a b ^ 2) • 1 := by
  rw [contraction, pow_two]
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [quad, Matrix.mul_apply, Fin.sum_univ_four, Fin.sum_univ_three] <;>
    first
      | ring1
      | linear_combination (-(3 * e23 ^ 2 + 3 * e12 ^ 2)) * Complex.I_sq

theorem clifford_real (e11 e22 e12 e13 e23 : ℝ) :
    (∑ a, ∑ b, quad e11 e22 e12 e13 e23 a b • T a b) ^ 2 =
      (((3 / 2 * (e11 ^ 2 + e22 ^ 2 + (e11 + e22) ^ 2
        + 2 * (e12 ^ 2 + e13 ^ 2 + e23 ^ 2)) : ℝ) : ℂ)) • 1 := by
  rw [clifford]
  congr 1
  simp [quad, Fin.sum_univ_three]
  ring

/-! ### 4. Spin 1/2 -/

noncomputable def Sx : Matrix (Fin 2) (Fin 2) ℂ := !![0, 1 / 2; 1 / 2, 0]

noncomputable def Sy : Matrix (Fin 2) (Fin 2) ℂ :=
  !![0, -(1 / 2) * Complex.I; 1 / 2 * Complex.I, 0]

noncomputable def Sz : Matrix (Fin 2) (Fin 2) ℂ := !![1 / 2, 0; 0, -(1 / 2)]

/-- The three spin-1/2 components, indexed `0, 1, 2 = x, y, z`. -/
noncomputable def spinHalf : Fin 3 → Matrix (Fin 2) (Fin 2) ℂ := ![Sx, Sy, Sz]

local macro "entries2" : tactic =>
  `(tactic| (ext i j; fin_cases i <;> fin_cases j <;>
      simp [spinHalf, kron, Sx, Sy, Sz, Matrix.mul_apply, Fin.sum_univ_two,
        Complex.ext_iff] <;> norm_num))

theorem half_comm_xy : Sx * Sy - Sy * Sx = Complex.I • Sz := by
  entries2

theorem half_comm_yz : Sy * Sz - Sz * Sy = Complex.I • Sx := by
  entries2

theorem half_comm_zx : Sz * Sx - Sx * Sz = Complex.I • Sy := by
  entries2

theorem half_anticomm (a b : Fin 3) :
    (1 / 2 : ℂ) • (spinHalf a * spinHalf b + spinHalf b * spinHalf a) =
      ((1 / 4 : ℂ) * kron a b) • 1 := by
  fin_cases a <;> fin_cases b <;> entries2

/-- The spin-1/2 tensor with `s = 3/4`. -/
noncomputable def halfT (a b : Fin 3) : Matrix (Fin 2) (Fin 2) ℂ :=
  (1 / 2 : ℂ) • (spinHalf a * spinHalf b + spinHalf b * spinHalf a)
    - ((3 / 4 : ℂ) / 3 * kron a b) • 1

theorem halfT_eq_zero (a b : Fin 3) : halfT a b = 0 := by
  rw [halfT, half_anticomm]
  norm_num

/-! ### 5. Classical comparison -/

theorem classical_norm (q : Fin 3 → ℝ) (s : ℝ) (hq : ∑ a, q a * q a = s) :
    ∑ a, ∑ b, (q a * q b - s / 3 * if a = b then 1 else 0) ^ 2 = 2 / 3 * s ^ 2 := by
  simp only [Fin.sum_univ_three] at hq ⊢
  simp
  linear_combination (q 0 * q 0 + q 1 * q 1 + q 2 * q 2 + s / 3) * hq

theorem classical_threeHalves : (2 / 3 : ℚ) * (15 / 4) ^ 2 = 75 / 8 := by norm_num

theorem quantum_classical_ratio : (15 / 2 : ℚ) / (75 / 8) = 4 / 5 := by norm_num

theorem classical_half : (2 / 3 : ℚ) * (3 / 4) ^ 2 = 3 / 8 := by norm_num

/-! ### 6. Recoupling weights -/

/-- Weight of total spin `R` in the product of spin `I` with a vector. -/
def weight (I R : ℚ) : ℚ := (2 * R + 1) / (3 * (2 * I + 1))

/-- `δ_R = (R(R+1) - I(I+1))/2`. -/
def delta (I R : ℚ) : ℚ := (R * (R + 1) - I * (I + 1)) / 2

theorem weight_half :
    weight (1 / 2) (1 / 2) = 1 / 3 ∧ weight (1 / 2) (3 / 2) = 2 / 3 ∧
    weight (1 / 2) (1 / 2) + weight (1 / 2) (3 / 2) = 1 := by
  norm_num [weight]

theorem weight_threeHalves :
    weight (3 / 2) (1 / 2) = 1 / 6 ∧ weight (3 / 2) (3 / 2) = 1 / 3 ∧
    weight (3 / 2) (5 / 2) = 1 / 2 ∧
    weight (3 / 2) (1 / 2) + weight (3 / 2) (3 / 2) + weight (3 / 2) (5 / 2) = 1 := by
  norm_num [weight]

/-- Second and third moments for `I = 1/2`, `s = 3/4`, `R = 1/2, 3/2`. -/
theorem moments_half :
    weight (1 / 2) (1 / 2) * delta (1 / 2) (1 / 2) ^ 2
      + weight (1 / 2) (3 / 2) * delta (1 / 2) (3 / 2) ^ 2 = 1 + 2 / 3 * (3 / 4) ∧
    weight (1 / 2) (1 / 2) * delta (1 / 2) (1 / 2) ^ 3
      + weight (1 / 2) (3 / 2) * delta (1 / 2) (3 / 2) ^ 3 = 1 + 5 / 3 * (3 / 4) := by
  norm_num [weight, delta]

/-- Second and third moments for `I = 3/2`, `s = 15/4`, `R = 1/2, 3/2, 5/2`. -/
theorem moments_threeHalves :
    weight (3 / 2) (1 / 2) * delta (3 / 2) (1 / 2) ^ 2
      + weight (3 / 2) (3 / 2) * delta (3 / 2) (3 / 2) ^ 2
      + weight (3 / 2) (5 / 2) * delta (3 / 2) (5 / 2) ^ 2 = 1 + 2 / 3 * (15 / 4) ∧
    weight (3 / 2) (1 / 2) * delta (3 / 2) (1 / 2) ^ 3
      + weight (3 / 2) (3 / 2) * delta (3 / 2) (3 / 2) ^ 3
      + weight (3 / 2) (5 / 2) * delta (3 / 2) (5 / 2) ^ 3 = 1 + 5 / 3 * (15 / 4) := by
  norm_num [weight, delta]

/-- The three weights sum to one for every `I`. The `R = I - 1` weight is zero
at `I = 1/2`, which is why only two values of `R` appear there. -/
theorem weight_sum (I : ℚ) (hI : 2 * I + 1 ≠ 0) :
    weight I (I - 1) + weight I I + weight I (I + 1) = 1 := by
  unfold weight
  field_simp
  ring

theorem weight_half_lower : weight (1 / 2) (1 / 2 - 1) = 0 := by
  norm_num [weight]

/-- The two moment identities for every `I`, with `s = I(I+1)`. -/
theorem moments (I : ℚ) (hI : 2 * I + 1 ≠ 0) :
    weight I (I - 1) * delta I (I - 1) ^ 2 + weight I I * delta I I ^ 2
      + weight I (I + 1) * delta I (I + 1) ^ 2 = 1 + 2 / 3 * (I * (I + 1)) ∧
    weight I (I - 1) * delta I (I - 1) ^ 3 + weight I I * delta I I ^ 3
      + weight I (I + 1) * delta I (I + 1) ^ 3 = 1 + 5 / 3 * (I * (I + 1)) := by
  unfold weight delta
  constructor <;> field_simp <;> ring

/-- Tabulated `⟨3/2, 1/2; 1, 0 | 1/2, 1/2⟩²`. -/
def cgSqMid : ℚ := 1 / 3

/-- Tabulated `⟨3/2, 3/2; 1, -1 | 1/2, 1/2⟩²`. -/
def cgSqUpper : ℚ := 1 / 2

/-- Tabulated `⟨3/2, -1/2; 1, 1 | 1/2, 1/2⟩²`. -/
def cgSqLower : ℚ := 1 / 6

/-- The three squared coefficients of the state `|1/2, 1/2⟩` sum to one. -/
theorem cgSq_sum : cgSqMid + cgSqUpper + cgSqLower = 1 := by
  norm_num [cgSqMid, cgSqUpper, cgSqLower]

/-- Each of the two `R = 1/2` states carries unit total squared coefficient,
out of `3 · 4` product states, which is the weight `1/6`. -/
theorem weight_from_cg :
    2 * (cgSqMid + cgSqUpper + cgSqLower) / (3 * 4) = weight (3 / 2) (1 / 2) := by
  norm_num [cgSqMid, cgSqUpper, cgSqLower, weight]

end Emergence.ClockSpinWeights
