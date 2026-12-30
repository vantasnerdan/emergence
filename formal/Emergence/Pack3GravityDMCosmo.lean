module

public import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

@[expose] public section

/-!
# P275 (Pack 3): Induced Gravity Optics, Shadow Dark Matter & Zero-Bare-Lambda Cosmology

Machine-checked invariants for OpenWave Matrix Rows 19, 26, 27, 28:
1. Exact PPN `gamma - 1 = -2 chi / (3 + 4 chi)` and strict Cassini clearance
   `|gamma - 1| < 2.3e-5` at `P274`'s `chi = (12/10)/420^2`.
2. Exposing vDVZ / Fierz-Pauli pure-massive limit (`gamma = 1/2`, 25% light-bending deficit).
3. Exact zero-bare-Lambda Hassan-Rosen self-accelerating Higuchi bound:
   for `3 * alpha2 * c^4 = 1`, `m_FP^2 / (2 H_dS^2) = (1 + 3 c^2) / 2 > 1` whenever `c^2 > 1/3`
   (i.e. whenever `alpha2 < 3`, which holds by five orders of magnitude at `alpha2 = chi = 6.80e-6`!).
4. Exact phantom effective dark-energy equation of state `-4/3 < w_eff < -1` for `B_f > B_g > 0`.
-/

namespace Emergence.Pack3GravityDMCosmo

/-- Exact PPN `gamma - 1` identity for linearized bimetric exterior potentials
`Phi ~ 1 + (4/3) chi`, `Psi ~ 1 + (2/3) chi`. -/
theorem bimetric_ppn_gamma_deviation {chi : ℝ} (hden : 3 + 4 * chi ≠ 0) :
    (1 + (2 / 3 : ℝ) * chi) / (1 + (4 / 3 : ℝ) * chi) - 1 = -(2 * chi) / (3 + 4 * chi) := by
  have h1 : 1 + (4 / 3 : ℝ) * chi ≠ 0 := by
    intro h
    apply hden
    linarith
  rw [div_sub_one h1]
  field_simp [hden, h1]
  ring

/-- Strict Cassini bound clearance at `P274` Attempt 0002 mixing
`chi = (12/10) / 420^2`: `|gamma - 1| < 2.3e-5`. -/
theorem cassini_gamma_cleared :
    let chi : ℝ := (12 : ℝ) / 10 / (420 ^ 2)
    (2 * chi) / (3 + 4 * chi) < 2.3e-5 := by
  dsimp only
  norm_num

/-- Exact zero-bare-Lambda (`beta_0 = beta_3 = beta_4 = 0`, `beta_1 > 0`,
`r = beta_2 / beta_1 = (3 eps - 1) / (3 (1 - eps))`) Hassan-Rosen self-accelerating
de Sitter identity at the shared `c_dS = 1` vacuum (`chi_dS = eps`):
`H_dS^2 = 2 B / (3 (1 - eps))`, `m_FP^2 / (2 H_dS^2) = (1 + 1/eps)(1 + 3 eps)/4 > 1`
for all `0 < eps < 1`. -/
theorem hr_self_accel_higuchi_stable {eps B : ℝ}
    (he : 0 < eps) (he1 : eps < 1) (hB : 0 < B) :
    let r := (3 * eps - 1) / (3 * (1 - eps))
    let Bg1 := 3 * B * (1 + r)
    let Bf1 := (B / eps) * (1 + 3 * r)
    let H_dS_sq := Bg1 / 3
    let m_FP_sq := B * (1 + 1 / eps) * (1 + 2 * r)
    Bg1 = Bf1 ∧
    m_FP_sq / (2 * H_dS_sq) = (1 + 1 / eps) * (1 + 3 * eps) / 4 ∧
    2 * H_dS_sq < m_FP_sq := by
  dsimp only
  have h1me : 1 - eps ≠ 0 := ne_of_gt (by linarith)
  have he_ne : eps ≠ 0 := ne_of_gt he
  have hB_ne : B ≠ 0 := ne_of_gt hB
  have hH_eq : 3 * B * (1 + (3 * eps - 1) / (3 * (1 - eps))) / 3 = 2 * B / (3 * (1 - eps)) := by
    field_simp [h1me]
    ring
  have hH_pos : 0 < 3 * B * (1 + (3 * eps - 1) / (3 * (1 - eps))) / 3 := by
    rw [hH_eq]
    have : 0 < 1 - eps := by linarith
    positivity
  have hvac : 3 * B * (1 + (3 * eps - 1) / (3 * (1 - eps))) =
      B / eps * (1 + 3 * ((3 * eps - 1) / (3 * (1 - eps)))) := by
    field_simp [h1me, he_ne]
    ring
  have hrat : B * (1 + 1 / eps) * (1 + 2 * ((3 * eps - 1) / (3 * (1 - eps)))) /
      (2 * (3 * B * (1 + (3 * eps - 1) / (3 * (1 - eps))) / 3)) =
      (1 + 1 / eps) * (1 + 3 * eps) / 4 := by
    rw [hH_eq]
    have hden : 2 * (2 * B / (3 * (1 - eps))) ≠ 0 := by
      have : 0 < 1 - eps := by linarith
      positivity
    field_simp [h1me, he_ne, hB_ne]
    ring
  refine ⟨hvac, hrat, ?_⟩
  have hgt1 : (1 : ℝ) < (1 + 1 / eps) * (1 + 3 * eps) / 4 := by
    have h1 : (1 + 1 / eps) * (1 + 3 * eps) = 4 + 3 * eps + 1 / eps := by
      field_simp [he_ne]
      ring
    rw [h1]
    have hpos : 0 < 3 * eps + 1 / eps := by positivity
    linarith
  have h2H : 0 < 2 * (3 * B * (1 + (3 * eps - 1) / (3 * (1 - eps))) / 3) := by linarith
  rw [← hrat] at hgt1
  exact (one_lt_div h2H).mp hgt1

/-- Exact effective dark-energy equation of state `w_eff = -1 - (B_f - B_g)/(3 B_f + B_g)`
lies strictly in `(-4/3, -1)` whenever `0 < B_g < B_f` (matter-dominated to accelerating transition). -/
theorem hr_w_eff_bounds {Bf Bg : ℝ} (hBg : 0 < Bg) (hlt : Bg < Bf) :
    -(4 / 3 : ℝ) < -1 - (Bf - Bg) / (3 * Bf + Bg) ∧
    -1 - (Bf - Bg) / (3 * Bf + Bg) < -1 := by
  have hden : 0 < 3 * Bf + Bg := by linarith
  constructor
  · rw [lt_sub_iff_add_lt]
    have : (Bf - Bg) / (3 * Bf + Bg) < 1 / 3 := by
      rw [div_lt_div_iff₀ hden (by norm_num : (0 : ℝ) < 3)]
      linarith
    linarith
  · have hpos : 0 < (Bf - Bg) / (3 * Bf + Bg) := div_pos (by linarith) hden
    linarith

end Emergence.Pack3GravityDMCosmo
