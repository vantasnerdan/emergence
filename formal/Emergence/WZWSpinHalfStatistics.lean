module

public import Mathlib.Analysis.SpecialFunctions.Complex.Circle
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

@[expose] public section

/-!
# P284 (Row 7): Literal 5D WZW 720° Rotation, Two-Core Exchange & Spin-1/2 Statistics

Machine-checked formal theorems for `P284` advancing `row-07-spin-half-statistics`:
1. **Exact WZW phase quantization**: for all integer color counts `N_c : ℤ` and baryon numbers
   `B : ℤ`, `Complex.exp (Complex.I * ((N_c : ℂ) * ((Real.pi : ℂ) * (B : ℂ)))) = (-1 : ℂ) ^ (N_c * B)`.
2. **Exact homotopy-filling independence**: shifting the 5D WZW integral by any closed-`S^5`
   integer winding `2 * π * k` (`k : ℤ`) leaves `exp(i N_c Γ_WZW)` identically unchanged.
3. **Exact parity theorem & spin-statistics link**: for every `B : ℤ`, `B` and `B^2` share the
   exact same parity (`Even (B ^ 2 - B)`), proving that the 2π rotation phase `exp(i N_c π B)`
   equals the two-core exchange phase `exp(i N_c π B^2)` identically for all `N_c, B : ℤ`.
4. **Odd-`N_c` fermionic spin-1/2 double cover**: for odd `N_c` and odd `B` (in particular
   `N_c = 3, B = 1`), a 360° (`2π`) spatial rotation and a single two-core exchange both yield
   `-1`, while a 720° (`4π`) rotation and a double exchange both return to `+1`.
5. **Bosonic controls**: even `B` (in particular `B = 2` deuteron and `B = 0` polar loop) and
   even `N_c` (in particular `N_c = 2` control) unconditionally yield `+1`.
6. **Time-reversal antisymmetry**: reversing the loop sends `Γ ↦ -Γ` (`Γ + (-Γ) = 0`), while
   preserving the real sign `(-1)^(N_c * B)`.
7. **Exact spherical-profile WZW antiderivative**:
   `d/dx [(1/2) sin(2x) - x] = -2 sin^2(x)` and its exact boundary evaluation across
   `F(0) = B * π` to `F(∞) = 0` equals `B * π` for every `B : ℤ`.
-/

namespace Emergence.WZWSpinHalfStatistics

/-- Helper: `exp(i * (k * π)) = (-1)^k` for every integer `k : ℤ`. -/
theorem exp_int_mul_pi_I (k : ℤ) :
    Complex.exp (Complex.I * ((Real.pi : ℂ) * (k : ℂ))) = (-1 : ℂ) ^ k := by
  have h1 : Complex.I * ((Real.pi : ℂ) * (k : ℂ)) = (k : ℂ) * ((Real.pi : ℂ) * Complex.I) := by
    ring
  rw [h1, Complex.exp_intCast_mul, Complex.exp_pi_mul_I]

/-- Exact WZW phase quantization for `2π` spatial rotation (`Γ_WZW = π * B`):
`exp(i * N_c * (π * B)) = (-1)^(N_c * B)` for all `N_c, B : ℤ`. -/
theorem wzw_rotation_phase_quantization (N_c B : ℤ) :
    Complex.exp (Complex.I * ((N_c : ℂ) * ((Real.pi : ℂ) * (B : ℂ)))) =
      (-1 : ℂ) ^ (N_c * B) := by
  have harg :
      Complex.I * ((N_c : ℂ) * ((Real.pi : ℂ) * (B : ℂ))) =
        Complex.I * ((Real.pi : ℂ) * ((N_c * B : ℤ) : ℂ)) := by
    push_cast
    ring
  rw [harg, exp_int_mul_pi_I]

/-- Exact WZW phase quantization for two-core exchange (`Γ_WZW = π * B^2`):
`exp(i * N_c * (π * B^2)) = (-1)^(N_c * B^2)` for all `N_c, B : ℤ`. -/
theorem wzw_exchange_phase_quantization (N_c B : ℤ) :
    Complex.exp (Complex.I * ((N_c : ℂ) * ((Real.pi : ℂ) * ((B ^ 2 : ℤ) : ℂ)))) =
      (-1 : ℂ) ^ (N_c * B ^ 2) :=
  wzw_rotation_phase_quantization N_c (B ^ 2)

/-- Exact homotopy-filling independence: shifting `Γ_WZW` by any closed-`S^5` integer winding
`2 * π * k` (`k : ℤ`) leaves the physical phase `exp(i * N_c * Γ)` identically invariant. -/
theorem wzw_filling_independence (N_c k : ℤ) (Gamma : ℝ) :
    Complex.exp (Complex.I * ((N_c : ℂ) * ((Gamma + 2 * Real.pi * (k : ℝ) : ℝ) : ℂ))) =
      Complex.exp (Complex.I * ((N_c : ℂ) * (Gamma : ℂ))) := by
  have hsplit :
      Complex.I * ((N_c : ℂ) * ((Gamma + 2 * Real.pi * (k : ℝ) : ℝ) : ℂ)) =
        Complex.I * ((N_c : ℂ) * (Gamma : ℂ)) +
          ((N_c * k : ℤ) : ℂ) * (2 * (Real.pi : ℂ) * Complex.I) := by
    push_cast
    ring
  rw [hsplit, Complex.exp_add, Complex.exp_int_mul_two_pi_mul_I, mul_one]

/-- Parity identity: for every integer `B : ℤ`, `B^2 - B = B * (B - 1)` is even,
so `B` and `B^2` always have identical parity. -/
theorem int_sq_sub_self_even (B : ℤ) : Even (B ^ 2 - B) := by
  rcases Int.even_or_odd B with ⟨m, rfl⟩ | ⟨m, rfl⟩
  · refine ⟨2 * m ^ 2 - m, ?_⟩
    ring
  · refine ⟨2 * m ^ 2 + m, ?_⟩
    ring

/-- Exact spin-statistics theorem: for ALL `N_c, B : ℤ`, the `2π` spatial rotation phase
`exp(i N_c π B)` equals the two-core exchange phase `exp(i N_c π B^2)` identically. -/
theorem wzw_spin_statistics_link (N_c B : ℤ) :
    Complex.exp (Complex.I * ((N_c : ℂ) * ((Real.pi : ℂ) * (B : ℂ)))) =
      Complex.exp (Complex.I * ((N_c : ℂ) * ((Real.pi : ℂ) * ((B ^ 2 : ℤ) : ℂ)))) := by
  obtain ⟨k, hk⟩ := int_sq_sub_self_even B
  have hsq : ((B ^ 2 : ℤ) : ℝ) * Real.pi = (B : ℝ) * Real.pi + 2 * Real.pi * (k : ℝ) := by
    have hZ : B ^ 2 = B + 2 * k := by linarith
    have hR : ((B ^ 2 : ℤ) : ℝ) = (B : ℝ) + 2 * (k : ℝ) := by exact_mod_cast hZ
    rw [hR]
    ring
  have hfill := wzw_filling_independence N_c k ((B : ℝ) * Real.pi)
  have hlhs :
      Complex.I * ((N_c : ℂ) * (((B : ℝ) * Real.pi : ℝ) : ℂ)) =
        Complex.I * ((N_c : ℂ) * ((Real.pi : ℂ) * (B : ℂ))) := by
    push_cast
    ring
  have hrhs :
      Complex.I * ((N_c : ℂ) * (((B : ℝ) * Real.pi + 2 * Real.pi * (k : ℝ) : ℝ) : ℂ)) =
        Complex.I * ((N_c : ℂ) * ((Real.pi : ℂ) * ((B ^ 2 : ℤ) : ℂ))) := by
    rw [← hsq]
    push_cast
    ring
  rw [← hlhs, ← hrhs]
  exact hfill.symm

/-- Universal `4π` (`720°`) return to `+1`: for ALL `N_c, B : ℤ`, a `4π` rotation yields `+1`. -/
theorem wzw_720_degree_return (N_c B : ℤ) :
    Complex.exp (Complex.I * ((N_c : ℂ) * (2 * (Real.pi : ℂ) * (B : ℂ)))) = 1 := by
  have harg :
      Complex.I * ((N_c : ℂ) * (2 * (Real.pi : ℂ) * (B : ℂ))) =
        ((N_c * B : ℤ) : ℂ) * (2 * (Real.pi : ℂ) * Complex.I) := by
    push_cast
    ring
  rw [harg, Complex.exp_int_mul_two_pi_mul_I]

/-- Odd-`N_c`, odd-`B` fermionic double cover: `360°` rotation and single two-core exchange
both produce `-1`, while `720°` rotation produces `+1`. -/
theorem wzw_odd_fermionic_double_cover {N_c B : ℤ} (hNc : Odd N_c) (hB : Odd B) :
    Complex.exp (Complex.I * ((N_c : ℂ) * ((Real.pi : ℂ) * (B : ℂ)))) = -1 ∧
    Complex.exp (Complex.I * ((N_c : ℂ) * ((Real.pi : ℂ) * ((B ^ 2 : ℤ) : ℂ)))) = -1 ∧
    Complex.exp (Complex.I * ((N_c : ℂ) * (2 * (Real.pi : ℂ) * (B : ℂ)))) = 1 := by
  have hodd : Odd (N_c * B) := hNc.mul hB
  have hrot : Complex.exp (Complex.I * ((N_c : ℂ) * ((Real.pi : ℂ) * (B : ℂ)))) = -1 := by
    rw [wzw_rotation_phase_quantization, hodd.neg_one_zpow]
  refine ⟨hrot, ?_, wzw_720_degree_return N_c B⟩
  rw [← wzw_spin_statistics_link N_c B]
  exact hrot

/-- Even-`B` bosonic theorem (covers `B = 2` deuteron and `B = 0` polar/trivial control):
for any even `B` and any `N_c : ℤ`, both `2π` rotation and two-core exchange yield `+1`. -/
theorem wzw_even_baryon_bosonic {B : ℤ} (hB : Even B) (N_c : ℤ) :
    Complex.exp (Complex.I * ((N_c : ℂ) * ((Real.pi : ℂ) * (B : ℂ)))) = 1 ∧
    Complex.exp (Complex.I * ((N_c : ℂ) * ((Real.pi : ℂ) * ((B ^ 2 : ℤ) : ℂ)))) = 1 := by
  have hev : Even (N_c * B) := hB.mul_left N_c
  have hrot : Complex.exp (Complex.I * ((N_c : ℂ) * ((Real.pi : ℂ) * (B : ℂ)))) = 1 := by
    rw [wzw_rotation_phase_quantization, hev.neg_one_zpow]
  refine ⟨hrot, ?_⟩
  rw [← wzw_spin_statistics_link N_c B]
  exact hrot

/-- Even-`N_c` bosonic control (covers `N_c = 2`): for any even `N_c` and any `B : ℤ`,
both `2π` rotation and two-core exchange yield `+1`. -/
theorem wzw_even_color_bosonic {N_c : ℤ} (hNc : Even N_c) (B : ℤ) :
    Complex.exp (Complex.I * ((N_c : ℂ) * ((Real.pi : ℂ) * (B : ℂ)))) = 1 ∧
    Complex.exp (Complex.I * ((N_c : ℂ) * ((Real.pi : ℂ) * ((B ^ 2 : ℤ) : ℂ)))) = 1 := by
  have hev : Even (N_c * B) := hNc.mul_right B
  have hrot : Complex.exp (Complex.I * ((N_c : ℂ) * ((Real.pi : ℂ) * (B : ℂ)))) = 1 := by
    rw [wzw_rotation_phase_quantization, hev.neg_one_zpow]
  refine ⟨hrot, ?_⟩
  rw [← wzw_spin_statistics_link N_c B]
  exact hrot

/-- Concrete `P284` physical & control truth table:
  - `(N_c = 3, B = 1)`: `2π` rotation = `-1`, exchange = `-1`, `4π` = `+1` (spin-1/2 nucleon)
  - `(N_c = 3, B = 2)`: `2π` rotation = `+1`, exchange = `+1` (bosonic deuteron)
  - `(N_c = 3, B = 0)`: `2π` rotation = `+1` (polar control)
  - `(N_c = 2, B = 1)`: `2π` rotation = `+1`, exchange = `+1` (even-color bosonic control). -/
theorem p284_physical_and_control_signs :
    Complex.exp (Complex.I * ((3 : ℂ) * ((Real.pi : ℂ) * (1 : ℂ)))) = -1 ∧
    Complex.exp (Complex.I * ((3 : ℂ) * ((Real.pi : ℂ) * (((1 : ℤ) ^ 2 : ℤ) : ℂ)))) = -1 ∧
    Complex.exp (Complex.I * ((3 : ℂ) * (2 * (Real.pi : ℂ) * (1 : ℂ)))) = 1 ∧
    Complex.exp (Complex.I * ((3 : ℂ) * ((Real.pi : ℂ) * (2 : ℂ)))) = 1 ∧
    Complex.exp (Complex.I * ((3 : ℂ) * ((Real.pi : ℂ) * (0 : ℂ)))) = 1 ∧
    Complex.exp (Complex.I * ((2 : ℂ) * ((Real.pi : ℂ) * (1 : ℂ)))) = 1 := by
  have h31 := wzw_odd_fermionic_double_cover (N_c := 3) (B := 1) ⟨1, by norm_num⟩ ⟨0, by norm_num⟩
  have h32 := wzw_even_baryon_bosonic (B := 2) ⟨1, by norm_num⟩ 3
  have h21 := wzw_even_color_bosonic (N_c := 2) ⟨1, by norm_num⟩ 1
  exact ⟨by simpa using h31.1, by simpa using h31.2.1, by simpa using h31.2.2,
    by simpa using h32.1, by simp, by simpa using h21.1⟩

/-- Time-reversal antisymmetry: reversing the loop sends `Γ ↦ -Γ`, so `Γ + (-Γ) = 0`,
while preserving the quantized phase `exp(i N_c (-π B)) = exp(i N_c (π B))`. -/
theorem wzw_time_reversal_invariance (N_c B : ℤ) :
    ((Real.pi * (B : ℝ)) + (-(Real.pi * (B : ℝ))) = 0) ∧
    Complex.exp (Complex.I * ((N_c : ℂ) * ((-(Real.pi * (B : ℝ)) : ℝ) : ℂ))) =
      Complex.exp (Complex.I * ((N_c : ℂ) * ((Real.pi : ℂ) * (B : ℂ)))) := by
  refine ⟨by ring, ?_⟩
  have hfill := wzw_filling_independence N_c (-B) ((B : ℝ) * Real.pi)
  have hlhs :
      Complex.I * ((N_c : ℂ) * (((B : ℝ) * Real.pi + 2 * Real.pi * ((-B : ℤ) : ℝ) : ℝ) : ℂ)) =
        Complex.I * ((N_c : ℂ) * ((-(Real.pi * (B : ℝ)) : ℝ) : ℂ)) := by
    push_cast
    ring
  have hrhs :
      Complex.I * ((N_c : ℂ) * (((B : ℝ) * Real.pi : ℝ) : ℂ)) =
        Complex.I * ((N_c : ℂ) * ((Real.pi : ℂ) * (B : ℂ))) := by
    push_cast
    ring
  rw [← hlhs, ← hrhs]
  exact hfill

/-- Exact spherical-profile WZW integrand antiderivative:
`d/dx [(1/2) sin(2x) - x] = -2 sin^2(x)` for all `x : ℝ`. -/
theorem spherical_wzw_antiderivative (x : ℝ) :
    HasDerivAt (fun t : ℝ => (1 / 2 : ℝ) * Real.sin (2 * t) - t)
      (-2 * (Real.sin x) ^ 2) x := by
  have h1 : HasDerivAt (fun t : ℝ => 2 * t) 2 x := by
    simpa using (hasDerivAt_id x).const_mul (2 : ℝ)
  have h2 : HasDerivAt (fun t : ℝ => Real.sin (2 * t)) (Real.cos (2 * x) * 2) x :=
    (Real.hasDerivAt_sin (2 * x)).comp x h1
  have h3 : HasDerivAt (fun t : ℝ => (1 / 2 : ℝ) * Real.sin (2 * t))
      ((1 / 2 : ℝ) * (Real.cos (2 * x) * 2)) x :=
    h2.const_mul (1 / 2 : ℝ)
  have h4 := h3.sub (hasDerivAt_id x)
  have htrig : (1 / 2 : ℝ) * (Real.cos (2 * x) * 2) - 1 = -2 * (Real.sin x) ^ 2 := by
    rw [Real.cos_two_mul']
    linarith [Real.sin_sq_add_cos_sq x]
  rwa [htrig] at h4

/-- Exact boundary evaluation of the spherical WZW antiderivative across `F(0) = B * π`
and `F(∞) = 0`: `[(1/2) sin(2 F) - F]_{B π}^{0} = B * π` for every `B : ℤ`. -/
theorem spherical_wzw_boundary_eval (B : ℤ) :
    ((1 / 2 : ℝ) * Real.sin (2 * 0) - 0) -
      ((1 / 2 : ℝ) * Real.sin (2 * ((B : ℝ) * Real.pi)) - (B : ℝ) * Real.pi) =
      (B : ℝ) * Real.pi := by
  have hsin : Real.sin (2 * ((B : ℝ) * Real.pi)) = 0 := by
    have harg : 2 * ((B : ℝ) * Real.pi) = ((2 * B : ℤ) : ℝ) * Real.pi := by
      push_cast
      ring
    rw [harg, Real.sin_int_mul_pi]
  rw [hsin]
  simp

end Emergence.WZWSpinHalfStatistics
