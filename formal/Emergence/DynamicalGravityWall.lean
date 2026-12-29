module

public import Mathlib.Analysis.SpecialFunctions.Exp
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

@[expose] public section

/-! Dynamical wall carrying gravity, the swap energy and the shadow fermion.
Spectra, quadrature and the relic yield are separate numerical inputs. -/
namespace Emergence.DynamicalGravityWall

/-- Unit transfer determinant: mixed over like boundary conditions is `1 + 1/(BC)`. -/
theorem swap_ratio {A B C D : ℝ} (hB : 0 < B) (hC : 0 < C) (h : A*D - B*C = 1) :
    A*D/(B*C) = 1 + 1/(B*C) := by
  have : A*D = 1 + B*C := by linarith
  rw [this]; field_simp; ring

/-- The swap integrand is positive, hence so is the swap energy. -/
theorem swap_log_pos {A B C D : ℝ} (hB : 0 < B) (hC : 0 < C) (h : A*D - B*C = 1) :
    0 < Real.log (A*D/(B*C)) := by
  apply Real.log_pos
  rw [swap_ratio hB hC h]
  have : 0 < 1/(B*C) := by positivity
  linarith

/-- The swap integrand is at most the inverse product, which is tiny on a long wall. -/
theorem swap_log_le {A B C D : ℝ} (hB : 0 < B) (hC : 0 < C) (h : A*D - B*C = 1) :
    Real.log (A*D/(B*C)) ≤ 1/(B*C) := by
  have hp : 0 < 1/(B*C) := by positivity
  have := Real.log_le_sub_one_of_pos (x := 1 + 1/(B*C)) (by linarith)
  rw [swap_ratio hB hC h]; linarith

/-- One overlap `e2` sets both the mass and the Higgs coupling, so it drops out. -/
theorem portal_from_mass {a b mu e2 : ℝ} (ha : 0 < a) (hmu : 0 < mu) :
    e2*b/mu = (b/a)*(e2*a*mu)/mu^2 := by field_simp

/-- For a fixed yield `Y`, a relic density `Y * m * kappa^2` with the linked coupling fixes one mass.
The radion resonance, whose vertex depends on `m`, is outside this statement. -/
theorem relic_mass_unique {Y r mu m n : ℝ} (hY : 0 < Y) (hr : 0 < r) (hmu : 0 < mu)
    (hm : 0 < m) (hn : 0 < n)
    (h : Y*m*(r*m/mu^2)^2 = Y*n*(r*n/mu^2)^2) : m = n := by
  have e : ∀ x : ℝ, Y*x*(r*x/mu^2)^2 = (Y*r^2/mu^4)*x^3 := by intro x; field_simp
  rw [e, e] at h
  have hc : Y*r^2/mu^4 ≠ 0 := by positivity
  have h3 := mul_left_cancel₀ hc h
  exact (pow_left_inj₀ hm.le hn.le (by norm_num)).mp h3

/-- Four-form conditions at the settled radion: every constant shift of `W` is absorbed. -/
theorem settled_energy {Vs W L delta : ℝ} (h : 4*(W + L) = delta) :
    Vs + W + L = Vs + delta/4 := by linarith

theorem shift_absorbed {W L delta a : ℝ} (h : 4*(W + L) = delta) :
    4*((W + a) + (L - a)) = delta := by linarith

/-- Inner junction with fixed tension: the local Hubble rate has a ceiling. -/
theorem hubble_ceiling {t U b p h2 : ℝ} (hb : 0 ≤ b)
    (h : 6*t^2 = b*p^2/2 - U + 6*h2) : h2 ≤ t^2 + U/6 := by
  have : 0 ≤ b*p^2 := by positivity
  linarith

end Emergence.DynamicalGravityWall
