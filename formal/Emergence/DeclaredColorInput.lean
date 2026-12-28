module

public import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

@[expose] public section

namespace Emergence.DeclaredColorInput

/-- With lepton hypercharges -1/2 and 1, these quark hypercharges cancel the
mixed, gravitational and cubic anomalies for every nonzero number of colors.
The conditions therefore do not select three. -/
theorem anomalies_cancel (N : ℝ) (hN : N ≠ 0) :
    let q := 1 / (2*N)
    let u := -(N+1) / (2*N)
    let d := (N-1) / (2*N)
    2*q + u + d = 0 ∧
    N*q + (-1/2) = 0 ∧
    N*(2*q+u+d) + 2*(-1/2) + 1 = 0 ∧
    N*(2*q^3+u^3+d^3) + 2*(-1/2)^3 + 1 = 0 := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> field_simp <;> ring

/-- The anomaly conditions leave only the exchange of the two right-handed quarks. -/
theorem charges_unique (N q u d : ℝ) (hN : N ≠ 0)
    (hw : N*q + (-1/2) = 0) (hc : 2*q + u + d = 0)
    (h3 : N*(2*q^3+u^3+d^3) + 2*(-1/2)^3 + 1 = 0) :
    (2*N*u + (N+1)) * (2*N*u - (N-1)) = 0 := by
  have hq : 2*N*q = 1 := by linarith
  have hd : d = -2*q - u := by linarith
  subst hd
  have key : 4*N^2*(N*(2*q^3+u^3+(-2*q-u)^3) + 2*(-1/2)^3 + 1) =
      -3*(2*N*q)^3 - 6*(2*N*q)^2*(2*N*u) - 3*(2*N*q)*(2*N*u)^2 + 3*N^2 := by ring
  rw [h3, hq] at key
  linarith [key]

/-- A quark count (a up, b down, c anti-up, e anti-down) of zero triality has integer charge. -/
theorem singlet_charge_integer (a b c e k : ℤ) (h : a + b - c - e = 3*k) :
    (2*a - b - 2*c + e : ℤ) = 3*(a - c - k) := by linarith

/-- One-loop asymptotic freedom for three colors holds exactly up to sixteen flavors. -/
theorem asymptotic_freedom (n : ℕ) : (0 : ℤ) < 33 - 2*n ↔ n ≤ 16 := by omega

/-- With equal coupling, one heavy exchange stays below the fraction eps only above this mass. -/
theorem scale_condition (q2 m2 eps : ℝ) (hq : 0 < q2) (hm : 0 < m2) :
    q2/(q2+m2) ≤ eps ↔ q2*(1-eps) ≤ eps*m2 := by
  rw [div_le_iff₀ (by linarith)]
  constructor <;> intro h <;> linarith

end Emergence.DeclaredColorInput
