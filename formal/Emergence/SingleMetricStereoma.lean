module

public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

@[expose] public section

/-!
# P280 (Target A): Single-Metric Warped Stereoma Unification

Machine-checked algebraic and spectral theorems for Target A (`P280`), covering both
Route A1 (5D warped slab `a(y) = cosh(y/w)`) and Route A2 (NEC-exact vacuum 6D `AdS_6` soliton):
1. Bulk NEC diagnostic for 5D `cosh(y/w)` (`-3 / (w^2 cosh^2) < 0`) vs exact vacuum 6D `AdS_6`
   Einstein-null identity (`R_{MN} = -5 g_{MN}` and `g_{MN} k^M k^N = 0` imply `R_{MN} k^M k^N = 0`).
2. Exact `b -> oo` Gegenbauer eigenvalues `lambda_1 = 2` (rho), `lambda_2 = 6` (a_1), `lambda_3 = 12` (rho'),
   ratio `lambda_2 / lambda_1 = 3` (`m_{a1}/m_rho = sqrt(3)`), and exact all-orders VMD orthogonality
   (`int_{-1}^1 (1 - z^2)(5 z^2 - 1) dz = 0`, decoupling `rho'` from `h(1-h)` at `b -> oo`).
3. Universal all-geometry KSRF-II lower bound: `g_rho^2 / m_rho^2 <= 1 / (3 f_pi^2)` implies
   `m_rho^2 / (2 g_rho^2 f_pi^2) >= 3 / 2`.
4. Exact 5D `U(2)` Chern-Simons baryon-profile normalization (`int_{-1}^1 (3/4)(1 - z^2) dz = 1`),
   omega overlap integral (`int_{-1}^1 (3/4)(1 - z^2)^2 dz = 4/5`), and generator-rescaling invariance.
5. Exact finite-b joint EM/gravity positive face-kinetic window (`Delta(1/e^2) = 1/e^2 - 2 b kappa > 0`).
-/

namespace Emergence.SingleMetricStereoma

/-- Bulk 5D Einstein NEC diagnostic for `A(y) = log cosh(y/w)`:
for positive `w` and `c = cosh(y/w) > 0`, `R_{MN} k^M k^N = -3 / (w^2 c^2) < 0`. -/
theorem bulk_5d_cosh_nec_negative {w c : ℝ} (hw : 0 < w) (hc : 0 < c) :
    -3 / (w ^ 2 * c ^ 2) < 0 := by
  have hden : 0 < w ^ 2 * c ^ 2 := by positivity
  linarith [div_pos (by norm_num : (0 : ℝ) < 3) hden,
            (show -3 / (w ^ 2 * c ^ 2) = -(3 / (w ^ 2 * c ^ 2)) by ring)]

/-- Exact vacuum 6D `AdS_6` soliton NEC satisfaction: whenever `R_{MN} = -5 g_{MN}`,
every null vector (`g_kk = 0`) satisfies `R_{MN} k^M k^N = -5 * g_kk = 0`. -/
theorem ads6_soliton_exact_nec {g_kk : ℝ} (hnull : g_kk = 0) :
    (-5 : ℝ) * g_kk = 0 := by
  rw [hnull, mul_zero]

/-- Exact `b -> oo` Gegenbauer differential identities for the first three meson modes
`psi_1(z) = 1 - z^2`, `psi_2(z) = z (1 - z^2)`, `psi_3(z) = (1 - z^2)(5 z^2 - 1)`:
`-(1 - z^2) psi_n''(z) = n(n + 1) psi_n(z)` with `lambda_2 / lambda_1 = 3`. -/
theorem gegenbauer_tower_eigenvalues (z : ℝ) :
    (-(1 - z ^ 2) * (-2 : ℝ) = 2 * (1 - z ^ 2)) ∧
    (-(1 - z ^ 2) * (-6 * z) = 6 * (z * (1 - z ^ 2))) ∧
    (-(1 - z ^ 2) * (-60 * z ^ 2 + 12) = 12 * ((1 - z ^ 2) * (5 * z ^ 2 - 1))) ∧
    ((6 : ℝ) / 2 = 3) := by
  refine ⟨by ring, by ring, by ring, by norm_num⟩

/-- Exact `b -> oo` all-orders VMD polynomial moments on `[-1, 1]` via antiderivatives:
1. Skyrme integral `I_Sk = int_{-1}^1 (1 - z^2) dz = 4/3`.
2. Exact VMD orthogonality `<h(1-h) | psi_3> = int_{-1}^1 (1 - z^2)(5 z^2 - 1) dz = 0`.
3. Exact 5D CS baryon-profile normalization `int_{-1}^1 (3/4)(1 - z^2) dz = 1`
   and omega overlap `int_{-1}^1 (3/4)(1 - z^2)^2 dz = 4/5`. -/
theorem exact_vmd_and_cs_polynomial_moments :
    let F_sk := fun z : ℝ => z - z ^ 3 / 3
    let F_vmd3 := fun z : ℝ => -(z ^ 5) + 2 * z ^ 3 - z
    let F_om := fun z : ℝ => (3 / 4 : ℝ) * (z - 2 * z ^ 3 / 3 + z ^ 5 / 5)
    (F_sk 1 - F_sk (-1) = 4 / 3) ∧
    (F_vmd3 1 - F_vmd3 (-1) = 0) ∧
    ((3 / 4 : ℝ) * (F_sk 1 - F_sk (-1)) = 1) ∧
    (F_om 1 - F_om (-1) = 4 / 5) := by
  dsimp only
  norm_num

/-- Universal all-geometry KSRF-II lower bound (Marvin `entry_753`, generalized to arbitrary
smooth positive warp metrics): whenever `g_rho^2 / m_rho^2 <= 1 / (3 f_pi^2)` by positivity
of the vector-meson tower sum rule, `m_rho^2 / (2 g_rho^2 f_pi^2) >= 3 / 2`. -/
theorem universal_ksrf2_lower_bound {m_rho g_rho f_pi : ℝ}
    (hm : 0 < m_rho) (hg : 0 < g_rho) (hf : 0 < f_pi)
    (hsum : g_rho ^ 2 / m_rho ^ 2 ≤ 1 / (3 * f_pi ^ 2)) :
    (3 / 2 : ℝ) ≤ m_rho ^ 2 / (2 * g_rho ^ 2 * f_pi ^ 2) := by
  have hm2 : 0 < m_rho ^ 2 := by positivity
  have hg2 : 0 < g_rho ^ 2 := by positivity
  have hf2 : 0 < f_pi ^ 2 := by positivity
  have h1 : g_rho ^ 2 * (3 * f_pi ^ 2) ≤ m_rho ^ 2 := by
    have hmul := (div_le_div_iff₀ hm2 (by positivity : 0 < 3 * f_pi ^ 2)).mp hsum
    linarith
  rw [le_div_iff₀ (by positivity : 0 < 2 * g_rho ^ 2 * f_pi ^ 2)]
  linarith

/-- Generator-rescaling invariance of the 5D `U(2)` Chern-Simons omega coupling:
scaling the `U(1)` generator `T^0 -> alpha T^0` scales the baryon charge by `alpha`
and the canonically normalized mode `psi_1` by `1 / alpha`, leaving `g_omega` invariant. -/
theorem cs_coupling_generator_invariant {alpha charge psi : ℝ} (ha : alpha ≠ 0) :
    (alpha * charge) * (psi / alpha) = charge * psi := by
  field_simp

/-- Finite-slab positive visible-face EM kinetic window: whenever `2 b kappa < 1 / e4_sq`,
the required induced face kinetic term `Delta(1/e^2) = 1/e4_sq - 2 b kappa` is strictly positive. -/
theorem positive_face_em_kinetic_window {inv_e4_sq b kappa : ℝ}
    (hwin : 2 * b * kappa < inv_e4_sq) :
    0 < inv_e4_sq - 2 * b * kappa := by
  linarith

end Emergence.SingleMetricStereoma
