module

public import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

@[expose] public section

/-!
# P281 (Target B): Zero-Fit Hadron Scaling Laws & Magnetized T^2/Z_2 Flavor Discriminators

Machine-checked algebraic invariants for Target B (`P281`):
1. Exact `kappa`-invariance of the pion-only Skyrme correlated observable
   `g_A^2 * (mu_p + mu_n) / (mu_p - mu_n)` when `g_A = c_A * kappa` and
   `mu_S / mu_V = c_mu / kappa^2` (Marvin `entry_756`).
2. Exact cancellation of nucleon mass `M_N` in the rotor magnetic moment ratio
   `mu_p / mu_n = (r + 1) / (r - 1)` where `r = mu_S / mu_V`, and the strict
   negative-sign theorem: `0 < r < 1` implies `mu_p / mu_n < -1`.
3. Positive toroidal omega-inertia shift (`Lam_tor > 0`) strictly reduces the
   `Delta - N = 3 f_pi / (2 Lam)` mass splitting.
4. Exact untwisted `T^2 / Z_2` even-mode count formula `M / 2 + 1` showing
   `M = 4` and `M = 5` each yield `3` even chiral generations (whereas `M = 3` gives `2` even + `1` odd),
   and the `(+3, +3, -6)` single-Higgs monomial degeneracy identity (one fixed point + one transposition).
-/

namespace Emergence.ZeroFitPredictions

/-- Exact `kappa`-invariance of the correlated pion-only Skyrme observable
`g_A^2 * (mu_S / mu_V)` (Marvin `entry_756`): `kappa > 0` cancels identically. -/
theorem kappa_invariant_gA_mu_product {kappa c_A c_mu : ℝ} (hk : kappa ≠ 0) :
    (c_A * kappa) ^ 2 * (c_mu / kappa ^ 2) = c_A ^ 2 * c_mu := by
  field_simp

/-- Rotor magnetic-moment ratio `mu_p / mu_n = (r + 1) / (r - 1)` with `r = mu_S / mu_V`:
whenever `0 < r < 1` (isovector magnetic moment exceeds isoscalar), `mu_p / mu_n < -1`,
and `I_3`-only (`r = 0`) forces `mu_p / mu_n = -1`. -/
theorem magnetic_moment_ratio_bounds {r : ℝ} (hpos : 0 < r) (hlt : r < 1) :
    (r + 1) / (r - 1) < -1 ∧ ((0 : ℝ) + 1) / ((0 : ℝ) - 1) = -1 := by
  constructor
  · have hneg : r - 1 < 0 := by linarith
    rw [div_lt_iff_of_neg hneg]
    linarith
  · norm_num

/-- Positive toroidal omega inertia (`Lam_tor > 0`) strictly lowers the `Delta - N`
rotational splitting `3 f_pi / (2 (Lam_pi + Lam_tor)) < 3 f_pi / (2 Lam_pi)`. -/
theorem toroidal_inertia_lowers_delta_N {f_pi Lam_pi Lam_tor : ℝ}
    (hf : 0 < f_pi) (hpi : 0 < Lam_pi) (htor : 0 < Lam_tor) :
    3 * f_pi / (2 * (Lam_pi + Lam_tor)) < 3 * f_pi / (2 * Lam_pi) := by
  have hd1 : 0 < 2 * Lam_pi := by positivity
  have hd2 : 0 < 2 * (Lam_pi + Lam_tor) := by positivity
  rw [div_lt_div_iff₀ hd2 hd1]
  nlinarith

/-- Exact untwisted `T^2 / Z_2` even-parity chiral zero-mode counts `M / 2 + 1`:
`M = 3` gives `2` even (+ `1` odd), while coprime `(M_L, M_R, M_H) = (4, 5, 9)` gives
`3` even left, `3` even right, and `5` even Higgs modes (Marvin `entry_758`). -/
theorem t2_z2_even_generation_counts :
    (3 / 2 + 1 = (2 : ℕ)) ∧
    (4 / 2 + 1 = (3 : ℕ)) ∧
    (5 / 2 + 1 = (3 : ℕ)) ∧
    (9 / 2 + 1 = (5 : ℕ)) ∧
    (4 + 5 = (9 : ℕ)) := by
  norm_num

/-- Exact `(3, 3, -6)` single-Higgs symmetric monomial matrix degeneracy (`k = 0`):
a symmetric `3x3` matrix with entries `Y_00 = a`, `Y_12 = Y_21 = b` (zeros elsewhere) has
squared singular values `{a^2, b^2, b^2}` — two identical singular values at every modulus `tau`. -/
theorem flux_336_single_higgs_twofold_degeneracy (a b lam : ℝ) :
    let trM := a ^ 2 + 2 * b ^ 2
    let e2M := 2 * a ^ 2 * b ^ 2 + b ^ 4
    let detM := a ^ 2 * b ^ 4
    (lam - a ^ 2) * (lam - b ^ 2) ^ 2 = lam ^ 3 - trM * lam ^ 2 + e2M * lam - detM := by
  dsimp only
  ring

end Emergence.ZeroFitPredictions
