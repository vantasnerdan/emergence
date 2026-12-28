module

public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Emergence.WallUVLorentz
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

@[expose] public section

/-!
# P285: Boosted 3D P282 Soliton Lorentz Covariance, Magnetic-Pinch Controls & BPS Wall UV Protection

Machine-checked theorems for `P285` (Fleet node `row-21-lorentz-covariance`):
1. Lorentz factor `gamma(v) = (sqrt (1 - v^2))⁻¹`: positivity, `gamma(v)^2 * (1 - v^2) = 1`,
   and strict enhancement `1 < gamma(v)` for `0 < |v| < 1`.
2. Exact relativistic dispersion `E(v)^2 - P(v)^2 = E0^2` and velocity ratio `P(v) / E(v) = v`
   for `E(v) = gamma(v) E0`, `P(v) = gamma(v) v E0`.
3. Strict longitudinal Lorentz contraction `0 < L0 / gamma(v) < L0` for `0 < |v| < 1`, `L0 > 0`,
   and exact aspect ratio `(L0 / gamma(v)) / L0 = sqrt(1 - v^2)`.
4. Transverse Proca magnetic-pinch cancellation identity `E_perp^2 - B_perp^2 = E0^2` and
   exact exposing-control amplification laws for `F_perp(sigma) = E_perp - sigma * v * B_perp`:
   - nominal (`sigma = 1`): `F_perp(1) = E0 / gamma(v)`
   - `mag_drop` (`sigma = 0`): `F_perp(0) = gamma(v)^2 * F_perp(1)`
   - `mag_flip` (`sigma = -1`): `F_perp(-1) = gamma(v)^2 * (1 + v^2) * F_perp(1)`
   with strict ordering `F_perp(1) < F_perp(0) < F_perp(-1)` for `0 < |v| < 1`, `E0 > 0`.
5. Subluminal Skyrme hyperbolicity margin `eta < v^2 -> eta < 1` and P273/P282 5D N=1 BPS wall
   exponential sequestering bound `M_mess * d >= 14 -> exp(-M_mess * d) < 10^(-6)`.
-/

namespace Emergence.BoostedLorentzWall

open Real

/-- Lorentz boost factor `gamma(v) = (sqrt (1 - v^2))⁻¹`. -/
noncomputable def lorentzGamma (v : ℝ) : ℝ :=
  (Real.sqrt (1 - v ^ 2))⁻¹

/-- Transverse Lorentz force per unit baryon charge with magnetic-pinch control parameter
`sigma in {+1, 0, -1}` (`+1` nominal, `0` `mag_drop`, `-1` `mag_flip`):
`F_perp(sigma) = E_perp - sigma * v * B_perp` where `E_perp = gamma E0`, `B_perp = gamma v E0`. -/
noncomputable def transversePinchForce (v E0 sigma : ℝ) : ℝ :=
  lorentzGamma v * E0 - sigma * v * (lorentzGamma v * v * E0)

private lemma one_sub_sq_pos {v : ℝ} (hv : |v| < 1) : 0 < 1 - v ^ 2 := by
  have h1 : v ^ 2 < 1 := by
    have habs : |v| ^ 2 < 1 ^ 2 := by nlinarith [abs_nonneg v]
    simpa [sq_abs] using habs
  linarith

private lemma sq_pos_of_abs_pos {v : ℝ} (hv : 0 < |v|) : 0 < v ^ 2 := by
  have h : 0 < |v| ^ 2 := sq_pos_of_pos hv
  simpa [sq_abs] using h

/-- Positivity of the Lorentz factor `gamma(v) > 0` for any subluminal speed `|v| < 1`. -/
theorem lorentzGamma_pos {v : ℝ} (hv : |v| < 1) :
    0 < lorentzGamma v := by
  unfold lorentzGamma
  exact inv_pos.mpr (Real.sqrt_pos.mpr (one_sub_sq_pos hv))

/-- Fundamental Lorentz identity `gamma(v)^2 * (1 - v^2) = 1` for `|v| < 1`. -/
theorem lorentzGamma_sq_mul_one_sub_sq {v : ℝ} (hv : |v| < 1) :
    lorentzGamma v ^ 2 * (1 - v ^ 2) = 1 := by
  have hpos : 0 < 1 - v ^ 2 := one_sub_sq_pos hv
  have hne : 1 - v ^ 2 ≠ 0 := ne_of_gt hpos
  unfold lorentzGamma
  rw [inv_pow, Real.sq_sqrt (le_of_lt hpos)]
  field_simp [hne]

/-- Strict boost enhancement `1 < gamma(v)` for every non-zero subluminal speed `0 < |v| < 1`. -/
theorem lorentzGamma_gt_one {v : ℝ} (hv0 : 0 < |v|) (hv1 : |v| < 1) :
    1 < lorentzGamma v := by
  have hpos : 0 < 1 - v ^ 2 := one_sub_sq_pos hv1
  have hvsq : 0 < v ^ 2 := sq_pos_of_abs_pos hv0
  have hlt1 : 1 - v ^ 2 < 1 := by linarith
  have hsqrt_pos : 0 < Real.sqrt (1 - v ^ 2) := Real.sqrt_pos.mpr hpos
  have hsqrt_lt : Real.sqrt (1 - v ^ 2) < 1 := by
    calc Real.sqrt (1 - v ^ 2) < Real.sqrt 1 := Real.sqrt_lt_sqrt (le_of_lt hpos) hlt1
      _ = 1 := Real.sqrt_one
  unfold lorentzGamma
  exact one_lt_inv₀ hsqrt_pos |>.mpr hsqrt_lt

/-- Exact relativistic energy-momentum dispersion invariant:
for `E(v) = gamma(v) E0` and `P(v) = gamma(v) v E0`, `E(v)^2 - P(v)^2 = E0^2`. -/
theorem relativistic_dispersion_exact {v : ℝ} (hv : |v| < 1) (E0 : ℝ) :
    (lorentzGamma v * E0) ^ 2 - (lorentzGamma v * v * E0) ^ 2 = E0 ^ 2 := by
  have hgam : lorentzGamma v ^ 2 * (1 - v ^ 2) = 1 := lorentzGamma_sq_mul_one_sub_sq hv
  calc (lorentzGamma v * E0) ^ 2 - (lorentzGamma v * v * E0) ^ 2
      = (lorentzGamma v ^ 2 * (1 - v ^ 2)) * E0 ^ 2 := by ring
    _ = 1 * E0 ^ 2 := by rw [hgam]
    _ = E0 ^ 2 := one_mul _

/-- Exact relativistic momentum-to-energy velocity ratio `P(v) / E(v) = v`. -/
theorem momentum_over_energy_eq_v {v E0 : ℝ} (hv : |v| < 1) (hE : E0 ≠ 0) :
    (lorentzGamma v * v * E0) / (lorentzGamma v * E0) = v := by
  have hgam_ne : lorentzGamma v ≠ 0 := ne_of_gt (lorentzGamma_pos hv)
  field_simp [hgam_ne, hE]

/-- Strict longitudinal Lorentz contraction: for `0 < |v| < 1` and `L0 > 0`,
`0 < L0 / gamma(v) < L0`. -/
theorem strict_longitudinal_contraction {v L0 : ℝ}
    (hv0 : 0 < |v|) (hv1 : |v| < 1) (hL : 0 < L0) :
    0 < L0 / lorentzGamma v ∧ L0 / lorentzGamma v < L0 := by
  have hgam_pos : 0 < lorentzGamma v := lorentzGamma_pos hv1
  have hgam_gt : 1 < lorentzGamma v := lorentzGamma_gt_one hv0 hv1
  constructor
  · exact div_pos hL hgam_pos
  · rw [div_lt_iff₀ hgam_pos]
    nlinarith

/-- Exact contracted aspect ratio `(L0 / gamma(v)) / L0 = sqrt(1 - v^2)`. -/
theorem boosted_aspect_ratio_eq_sqrt {v L0 : ℝ} (hL : L0 ≠ 0) :
    (L0 / lorentzGamma v) / L0 = Real.sqrt (1 - v ^ 2) := by
  unfold lorentzGamma
  rw [div_inv_eq_mul, mul_div_cancel_left₀ _ hL]

/-- Transverse Proca magnetic-pinch field invariant and exact exposing-control ratios:
1. `E_perp^2 - B_perp^2 = E0^2` for `E_perp = gamma E0`, `B_perp = gamma v E0`.
2. Nominal (`sigma = 1`): `F_perp(1) = E0 / gamma(v)`.
3. `mag_drop` (`sigma = 0`): `F_perp(0) = gamma(v)^2 * F_perp(1)`.
4. `mag_flip` (`sigma = -1`): `F_perp(-1) = gamma(v)^2 * (1 + v^2) * F_perp(1)`. -/
theorem magnetic_pinch_cancellation_and_controls {v : ℝ} (hv : |v| < 1) (E0 : ℝ) :
    (lorentzGamma v * E0) ^ 2 - (lorentzGamma v * v * E0) ^ 2 = E0 ^ 2 ∧
    transversePinchForce v E0 1 = E0 / lorentzGamma v ∧
    transversePinchForce v E0 0 = lorentzGamma v ^ 2 * transversePinchForce v E0 1 ∧
    transversePinchForce v E0 (-1) =
      lorentzGamma v ^ 2 * (1 + v ^ 2) * transversePinchForce v E0 1 := by
  have hgam_pos : 0 < lorentzGamma v := lorentzGamma_pos hv
  have hgam_ne : lorentzGamma v ≠ 0 := ne_of_gt hgam_pos
  have hgam_sq : lorentzGamma v ^ 2 * (1 - v ^ 2) = 1 := lorentzGamma_sq_mul_one_sub_sq hv
  have hnom : transversePinchForce v E0 1 = E0 / lorentzGamma v := by
    unfold transversePinchForce
    rw [eq_div_iff hgam_ne]
    calc (lorentzGamma v * E0 - 1 * v * (lorentzGamma v * v * E0)) * lorentzGamma v
        = (lorentzGamma v ^ 2 * (1 - v ^ 2)) * E0 := by ring
      _ = 1 * E0 := by rw [hgam_sq]
      _ = E0 := one_mul _
  refine ⟨relativistic_dispersion_exact hv E0, hnom, ?_, ?_⟩
  · rw [hnom]
    unfold transversePinchForce
    field_simp [hgam_ne]
    ring
  · rw [hnom]
    unfold transversePinchForce
    field_simp [hgam_ne]
    ring

/-- Strict transverse broadening ordering under exposing magnetic-pinch controls:
for `0 < |v| < 1` and `E0 > 0`, `F_perp(nominal) < F_perp(mag_drop) < F_perp(mag_flip)`. -/
theorem magnetic_pinch_controls_strict_ordering {v E0 : ℝ}
    (hv0 : 0 < |v|) (hv1 : |v| < 1) (hE : 0 < E0) :
    transversePinchForce v E0 1 < transversePinchForce v E0 0 ∧
    transversePinchForce v E0 0 < transversePinchForce v E0 (-1) := by
  have hgam_pos : 0 < lorentzGamma v := lorentzGamma_pos hv1
  have hvsq : 0 < v ^ 2 := sq_pos_of_abs_pos hv0
  have hterm : 0 < lorentzGamma v * v ^ 2 * E0 := by positivity
  unfold transversePinchForce
  constructor <;> linarith

/-- Subluminal Skyrme hyperbolicity margin: whenever `|v| < 1` and the boosted
all-direction invariant satisfies `eta < v^2`, the PDE remains strictly hyperbolic (`eta < 1`). -/
theorem subluminal_skyrme_hyperbolicity_margin {v eta : ℝ}
    (hv : |v| < 1) (heta : eta < v ^ 2) :
    eta < 1 := by
  have hpos : 0 < 1 - v ^ 2 := one_sub_sq_pos hv
  linarith

/-- BPS wall exponential sequestering bound on the P282 slab (`M_mess * d >= 14.44 > 14`):
every pair `(M_mess, d)` with `M_mess * d >= 14` suppresses the soft SUSY-breaking scale
strictly below one part per million: `exp(-(M_mess * d)) < 10^(-6)`. -/
theorem bps_wall_exponential_sequestering {M_mess d : ℝ} (hMd : 14 ≤ M_mess * d) :
    Real.exp (-(M_mess * d)) < (10 : ℝ)⁻¹ ^ 6 :=
  Emergence.WallUVLorentz.sequestering_below_one_ppm hMd

/-- Concrete P282 slab verification (`M_mess * w = 2.8`, `d / w = 2 * S = 5.159685`):
`M_mess * d = 2.8 * 5.159685 >= 14`, hence `exp(-(2.8 * 5.159685)) < 10^(-6)`. -/
theorem p282_slab_sequestering_below_one_ppm :
    Real.exp (-((2.8 : ℝ) * 5.159685)) < (10 : ℝ)⁻¹ ^ 6 :=
  bps_wall_exponential_sequestering (by norm_num)

end Emergence.BoostedLorentzWall
