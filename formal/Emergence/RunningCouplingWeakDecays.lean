module

public import Mathlib.Basic.Real.Basic
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

@[expose] public section

/-!
# P299 (Wave 4D): Running Coupling, Endpoint Weak Muon Decay & Neutron Beta / Hydrogen Capture

Machine-checked formal theorems for OpenWave Matrix Rows 23, 24, and 25
(Marvin entries 1670–1676):

1. **Row 23 (`row-23-running-coupling`)**:
   - Exact orientation area identity `4 * pi * (4 M S / (12 pi^2)) = 4 M S / (3 pi) > 0`
     and exact finite-window residual bounds `0 <= (4 M S - R) / (12 pi^2) < 4 M S / (12 pi^2)`.
   - Mode vacuum-polarization kernel `t^2 / (t^2 + m^2) in [0, 1)` and strict monotonicity in `t >= 0`.
   - Real-space pair-threshold decay length `hbarc / (2 m_1) = (1/2) * (hbarc / m_1) < hbarc / m_1`.
2. **Row 24 (`row-24-weak-muon-decay`)**:
   - Positivity of the Wronskian endpoint residue `b_n^2 = 2 / (a(-S) * |D'(lam_n)|)`.
   - Exact muon 3-body phase-space factor `f(x) = 1 - 8x + 8x^3 - x^4 - 12 x^2 ln x`:
     endpoints `f(0) = 1`, `f(1) = 0`, exact derivative sign `f'(x) < 0` via
     `d/dx [f'(x)/(4x)] = 2 (1 - x)^3 / x^2 > 0`, strict antitonicity on `(0, 1]`,
     and strict positivity `f(x) > 0` for all `x in (0, 1)`.
3. **Row 25 (`row-25-weak-beta-decay`)**:
   - Massless-neutrino thresholds separating Hydrogen 1S capture (`Delta < m_e - B`),
     the binding-width gap (`m_e - B < Delta < m_e`, where only bound `n -> H + nu_bar` is open),
     and free neutron `beta^-` (`Delta > m_e`), plus isolated proton `beta^+` closure (`-m_e < Delta`).
   - Exact singlet vs triplet capture spin factors: triplet `(1 - g_A)^2 = 0 <-> g_A = 1`,
     singlet `(1 + 3 g_A)^2 > (1 - g_A)^2 >= 0` for `g_A > 0`, and spin-average identity
     `(1/4)(1 + 3 g_A)^2 + (3/4)(1 - g_A)^2 = 1 + 3 g_A^2`.
   - Exact beta spin asymmetry `A_beta(g_A) = 2 g_A (1 - g_A) / (1 + 3 g_A^2)`:
     vanishes iff `g_A = 0` or `g_A = 1`, strictly positive on `(0, 1)` (explaining the sign mismatch
     of model `g_A < 1`), and strictly negative for `g_A > 1`.
   - Exact cancellation of `G_mu^2` in weak rate ratios `Gamma_F / Gamma_mu` and `Gamma_n / Gamma_mu`,
     and non-double-counting EFT scalar-response matching identity.
-/

namespace Emergence.RunningCouplingWeakDecays

/-- For a neutrino mass eigenstate of mass m there is a closed interval
    of width 2m between hydrogen capture and reverse bound beta decay.
    Equality leaves no phase space. -/
theorem bound_channels_closed {Δ me B m : ℝ} :
    ((me - B) - Δ ≤ m ∧ Δ - (me - B) ≤ m) ↔
      me - B - m ≤ Δ ∧ Δ ≤ me - B + m := by
  constructor <;> rintro ⟨h₁, h₂⟩ <;> constructor <;> linarith

/-- Muon 3-body phase-space factor `f(x) = 1 - 8x + 8x^3 - x^4 - 12 x^2 ln x`. -/
noncomputable def muonPhaseSpace (x : ℝ) : ℝ :=
  1 - 8 * x + 8 * x ^ 3 - x ^ 4 - 12 * x ^ 2 * Real.log x

/-- Auxiliary reduced derivative `h(x) = f'(x)/(4x) = -2/x - 3 + 6x - x^2 - 6 ln x`. -/
noncomputable def muonPhaseSpaceRedDeriv (x : ℝ) : ℝ :=
  -2 * x⁻¹ - 3 + 6 * x - x ^ 2 - 6 * Real.log x

/-- Allowed neutron beta-decay spin asymmetry `A_beta(g_A) = 2 g_A (1 - g_A) / (1 + 3 g_A^2)`. -/
noncomputable def betaSpinAsymmetry (gA : ℝ) : ℝ :=
  2 * gA * (1 - gA) / (1 + 3 * gA ^ 2)

-- ============================================================================
-- Section 1: Row 23 — All-Mode Running Coupling & Real-Space Pair Threshold
-- ============================================================================

/-- Exact conversion between 1-loop inverse-`e^2` orientation area `4 M S / (12 pi^2)`
and inverse-`alpha` integrated beta-function area `4 M S / (3 pi)`. -/
theorem orientation_area_exact_identity (M S : ℝ) :
    4 * Real.pi * (4 * M * S / (12 * Real.pi ^ 2)) = 4 * M * S / (3 * Real.pi) := by
  have hpi : Real.pi ≠ 0 := Real.pi_pos.ne'
  field_simp [hpi]
  ring

/-- Strictly positive orientation area `4 M S / (3 pi) > 0` for any positive bulk mass `M > 0`
and half-interval length `S > 0`. -/
theorem orientation_area_pos {M S : ℝ} (hM : 0 < M) (hS : 0 < S) :
    0 < 4 * M * S / (3 * Real.pi) := by
  have hpi : 0 < Real.pi := Real.pi_pos
  positivity

/-- Exact finite-window orientation bounds: for `0 < R <= 4 M S` (representing `ln(T_22/T_11)`),
the momentum-subtracted difference `(4 M S - R) / (12 pi^2)` lies in `[0, 4 M S / (12 pi^2))`. -/
theorem orientation_window_bounds {M S R : ℝ} (hRpos : 0 < R) (hRle : R ≤ 4 * M * S) :
    0 ≤ (4 * M * S - R) / (12 * Real.pi ^ 2) ∧
    (4 * M * S - R) / (12 * Real.pi ^ 2) < 4 * M * S / (12 * Real.pi ^ 2) := by
  have hden : 0 < 12 * Real.pi ^ 2 := by
    have hpi : 0 < Real.pi := Real.pi_pos
    positivity
  constructor
  · exact div_nonneg (by linarith) hden.le
  · exact div_lt_div_of_pos_right (by linarith) hden

/-- Single-mode 1-loop threshold integrand `t^2 / (t^2 + m^2)` lies in `[0, 1)` for `m > 0`. -/
theorem mode_kernel_bounds {t m : ℝ} (hm : 0 < m) :
    0 ≤ t ^ 2 / (t ^ 2 + m ^ 2) ∧ t ^ 2 / (t ^ 2 + m ^ 2) < 1 := by
  have hden : 0 < t ^ 2 + m ^ 2 := by positivity
  constructor
  · positivity
  · rw [div_lt_one hden]
    nlinarith

/-- Single-mode threshold integrand `t^2 / (t^2 + m^2)` is strictly increasing on `[0, inf)`. -/
theorem mode_kernel_strict_mono {t1 t2 m : ℝ} (ht1 : 0 ≤ t1) (h12 : t1 < t2) (hm : 0 < m) :
    t1 ^ 2 / (t1 ^ 2 + m ^ 2) < t2 ^ 2 / (t2 ^ 2 + m ^ 2) := by
  have hd1 : 0 < t1 ^ 2 + m ^ 2 := by positivity
  have hd2 : 0 < t2 ^ 2 + m ^ 2 := by positivity
  rw [div_lt_div_iff₀ hd1 hd2]
  have hsq : t1 ^ 2 < t2 ^ 2 := by nlinarith
  nlinarith [sq_pos_of_pos hm]

/-- Real-space heavy-mode pair-threshold e-fold length `hbarc / (2 m_1)` is strictly half the
Compton length `hbarc / m_1` (`0.09155 fm` vs `0.18311 fm`). -/
theorem pair_threshold_length_half_compton {hbarc m1 : ℝ} (hh : 0 < hbarc) (hm : 0 < m1) :
    hbarc / (2 * m1) = (1 / 2 : ℝ) * (hbarc / m1) ∧ hbarc / (2 * m1) < hbarc / m1 := by
  constructor
  · field_simp [hm.ne']
  · have hpos : 0 < hbarc / m1 := div_pos hh hm
    have heq : hbarc / (2 * m1) = (1 / 2 : ℝ) * (hbarc / m1) := by field_simp [hm.ne']
    linarith

-- ============================================================================
-- Section 2: Row 24 — Wronskian Endpoint Residue & Muon Phase-Space Positivity
-- ============================================================================

/-- Positivity of the Wronskian endpoint residue `b_{n,left}^2 = 2 / (a_L * |D'(lam_n)|)`. -/
theorem wronskian_endpoint_residue_pos {aL dD : ℝ} (ha : 0 < aL) (hd : 0 < dD) :
    0 < 2 / (aL * dD) := by
  positivity

/-- Exact endpoint evaluations of the muon 3-body phase-space factor: `f(0) = 1` and `f(1) = 0`. -/
theorem muon_phase_space_endpoints :
    muonPhaseSpace 0 = 1 ∧ muonPhaseSpace 1 = 0 := by
  unfold muonPhaseSpace
  simp [Real.log_one]

/-- Exact derivative of the reduced muon phase-space derivative:
`d/dx [f'(x)/(4x)] = 2 (1 - x)^3 / x^2`. -/
theorem hasDerivAt_muonPhaseSpaceRedDeriv {t : ℝ} (ht : t ≠ 0) :
    HasDerivAt muonPhaseSpaceRedDeriv (2 * (1 - t) ^ 3 / t ^ 2) t := by
  have h1 : HasDerivAt (fun u : ℝ => -2 * u⁻¹) (-2 * (-(t ^ 2)⁻¹)) t :=
    (hasDerivAt_inv ht).const_mul (-2 : ℝ)
  have h2 : HasDerivAt (fun u : ℝ => -2 * u⁻¹ - 3) (-2 * (-(t ^ 2)⁻¹)) t :=
    h1.sub_const (3 : ℝ)
  have h3 : HasDerivAt (fun u : ℝ => 6 * u) 6 t := by
    simpa using (hasDerivAt_id t).const_mul (6 : ℝ)
  have h4 : HasDerivAt (fun u : ℝ => u ^ 2) (2 * t) t := by
    simpa using hasDerivAt_pow 2 t
  have h5 : HasDerivAt (fun u : ℝ => 6 * Real.log u) (6 * t⁻¹) t :=
    (Real.hasDerivAt_log ht).const_mul (6 : ℝ)
  have hall := ((h2.add h3).sub h4).sub h5
  have hfun : ((((fun u : ℝ => -2 * u⁻¹ - 3) + fun u : ℝ => 6 * u) - fun u : ℝ => u ^ 2) -
      fun u : ℝ => 6 * Real.log u) = muonPhaseSpaceRedDeriv := by
    funext u
    rfl
  rw [hfun] at hall
  have hval : -2 * (-(t ^ 2)⁻¹) + 6 - 2 * t - 6 * t⁻¹ = 2 * (1 - t) ^ 3 / t ^ 2 := by
    field_simp [ht]
    ring
  rwa [hval] at hall

/-- The reduced derivative `h(x) = f'(x)/(4x)` is strictly negative on `(0, 1)`. -/
theorem muonPhaseSpaceRedDeriv_neg {x : ℝ} (hx0 : 0 < x) (hx1 : x < 1) :
    muonPhaseSpaceRedDeriv x < 0 := by
  have hmono : StrictMonoOn muonPhaseSpaceRedDeriv (Set.Ioc 0 1) := by
    apply strictMonoOn_of_deriv_pos (convex_Ioc 0 1)
    · intro t ht
      exact (hasDerivAt_muonPhaseSpaceRedDeriv (ne_of_gt ht.1)).continuousAt.continuousWithinAt
    · intro t ht
      rw [interior_Ioc] at ht
      rw [(hasDerivAt_muonPhaseSpaceRedDeriv (ne_of_gt ht.1)).deriv]
      have h1mt : 0 < 1 - t := by linarith [ht.2]
      have htpos : 0 < t := ht.1
      positivity
  have hlt : muonPhaseSpaceRedDeriv x < muonPhaseSpaceRedDeriv 1 :=
    hmono ⟨hx0, hx1.le⟩ ⟨by norm_num, le_refl 1⟩ hx1
  have h1 : muonPhaseSpaceRedDeriv 1 = 0 := by
    unfold muonPhaseSpaceRedDeriv
    simp [Real.log_one]
    norm_num
  linarith

/-- Exact derivative of the muon 3-body phase-space factor: `f'(x) = 4 x * h(x)`. -/
theorem hasDerivAt_muonPhaseSpace {t : ℝ} (ht : t ≠ 0) :
    HasDerivAt muonPhaseSpace (4 * t * muonPhaseSpaceRedDeriv t) t := by
  have hp0 : HasDerivAt (fun u : ℝ => (8 : ℝ) * u) 8 t := by
    simpa using (hasDerivAt_id t).const_mul (8 : ℝ)
  have hp1 : HasDerivAt (fun u : ℝ => (1 : ℝ) - 8 * u) (-8) t := by
    have hsub := (hasDerivAt_const t (1 : ℝ)).sub hp0
    have hf : ((fun _ : ℝ => (1 : ℝ)) - fun u : ℝ => 8 * u) = fun u : ℝ => 1 - 8 * u := by
      funext u; rfl
    rw [hf] at hsub
    simpa using hsub
  have hp2 : HasDerivAt (fun u : ℝ => 8 * u ^ 3) (24 * t ^ 2) t := by
    have ha := (hasDerivAt_pow 3 t).const_mul (8 : ℝ)
    convert ha using 1
    ring
  have hp3 : HasDerivAt (fun u : ℝ => u ^ 4) (4 * t ^ 3) t := by
    simpa using hasDerivAt_pow 4 t
  have hlog : HasDerivAt (fun u : ℝ => 12 * u ^ 2 * Real.log u)
      (24 * t * Real.log t + 12 * t ^ 2 * t⁻¹) t := by
    have ha : HasDerivAt (fun u : ℝ => 12 * u ^ 2) (24 * t) t := by
      have hb := (hasDerivAt_pow 2 t).const_mul (12 : ℝ)
      convert hb using 1
      ring
    exact ha.mul (Real.hasDerivAt_log ht)
  have hall := ((hp1.add hp2).sub hp3).sub hlog
  have hfun : ((((fun u : ℝ => 1 - 8 * u) + fun u : ℝ => 8 * u ^ 3) - fun u : ℝ => u ^ 4) -
      fun u : ℝ => 12 * u ^ 2 * Real.log u) = muonPhaseSpace := by
    funext u
    rfl
  rw [hfun] at hall
  have hval : -8 + 24 * t ^ 2 - 4 * t ^ 3 - (24 * t * Real.log t + 12 * t ^ 2 * t⁻¹) =
      4 * t * muonPhaseSpaceRedDeriv t := by
    unfold muonPhaseSpaceRedDeriv
    field_simp [ht]
    ring
  rwa [hval] at hall

/-- The muon 3-body phase-space factor `f(x)` is strictly decreasing on `(0, 1]` and strictly
positive on `(0, 1)`. -/
theorem muon_phase_space_strict_anti_and_pos {x : ℝ} (hx0 : 0 < x) (hx1 : x < 1) :
    StrictAntiOn muonPhaseSpace (Set.Ioc 0 1) ∧ 0 < muonPhaseSpace x := by
  have hanti : StrictAntiOn muonPhaseSpace (Set.Ioc 0 1) := by
    apply strictAntiOn_of_deriv_neg (convex_Ioc 0 1)
    · intro t ht
      exact (hasDerivAt_muonPhaseSpace (ne_of_gt ht.1)).continuousAt.continuousWithinAt
    · intro t ht
      rw [interior_Ioc] at ht
      rw [(hasDerivAt_muonPhaseSpace (ne_of_gt ht.1)).deriv]
      have hneg := muonPhaseSpaceRedDeriv_neg ht.1 ht.2
      have h4t : 0 < 4 * t := by linarith [ht.1]
      exact mul_neg_of_pos_of_neg h4t hneg
  have hgt : muonPhaseSpace 1 < muonPhaseSpace x :=
    hanti ⟨hx0, hx1.le⟩ ⟨by norm_num, le_refl 1⟩ hx1
  have h1 : muonPhaseSpace 1 = 0 := muon_phase_space_endpoints.2
  exact ⟨hanti, by linarith⟩

-- ============================================================================
-- Section 3: Row 25 — Kinematic Trichotomy, Spin Factors & Beta Asymmetry
-- ============================================================================

/-- Channel-reversal window (`Delta < m_e - B`, e.g. P289 LB `0.0636 MeV < 0.7118 MeV`):
free neutron `beta^-` is strictly closed while Hydrogen `1S` electron capture is strictly open. -/
theorem kinematic_h_capture_window {Delta me B : ℝ} (hB : 0 < B) (hD : Delta < me - B) :
    Delta - me < 0 ∧ 0 < (me - B) - Delta := by
  constructor <;> linarith

/-- Binding-width gap (`m_e - B < Delta < m_e`): BOTH free neutron `beta^-` and Hydrogen `1S`
capture are closed, while bound-state `n -> H(1S) + nu_bar` is open. -/
theorem kinematic_binding_width_gap {Delta me B : ℝ} (hlo : me - B < Delta) (hhi : Delta < me) :
    Delta - me < 0 ∧ (me - B) - Delta < 0 ∧ 0 < Delta - (me - B) := by
  refine ⟨by linarith, by linarith, by linarith⟩

/-- Free neutron `beta^-` window (`Delta > m_e`): free `beta^-` is strictly open while
Hydrogen `1S` capture is strictly closed. -/
theorem kinematic_free_beta_window {Delta me B : ℝ} (hB : 0 < B) (hD : me < Delta) :
    0 < Delta - me ∧ (me - B) - Delta < 0 := by
  constructor <;> linarith

/-- Isolated proton `beta^+` decay (`p -> n + e^+ + nu_e`) is strictly closed whenever
`Delta > -m_e` (covering both P289 LB `+0.0636 MeV` and Haar `-0.0156 MeV`). -/
theorem kinematic_proton_beta_plus_closed {Delta me : ℝ} (hD : -me < Delta) :
    -Delta - me < 0 := by
  linarith

/-- Blind spin test for Hydrogen `1S` capture: the triplet (`F = 1`) spin factor `(1 - g_A)^2`
vanishes if and only if `g_A = 1`. -/
theorem capture_triplet_vanishes_iff_one (gA : ℝ) :
    (1 - gA) ^ 2 = 0 ↔ gA = 1 := by
  constructor
  · intro h
    have h0 : 1 - gA = 0 := sq_eq_zero_iff.mp h
    linarith
  · intro h
    rw [h]
    norm_num

/-- For any positive axial coupling `g_A > 0`, the singlet (`F = 0`) capture factor `(1 + 3 g_A)^2`
is strictly positive and strictly dominates the triplet (`F = 1`) factor `(1 - g_A)^2`. -/
theorem capture_singlet_dominates_triplet {gA : ℝ} (hg : 0 < gA) :
    0 < (1 + 3 * gA) ^ 2 ∧ (1 - gA) ^ 2 < (1 + 3 * gA) ^ 2 := by
  constructor
  · positivity
  · nlinarith

/-- Exact hyperfine spin-average identity linking singlet `F = 0` (weight `1/4`) and triplet
`F = 1` (weight `3/4`) capture factors to the unpolarized weak factor `1 + 3 g_A^2`. -/
theorem capture_spin_average_identity (gA : ℝ) :
    (1 / 4 : ℝ) * (1 + 3 * gA) ^ 2 + (3 / 4 : ℝ) * (1 - gA) ^ 2 = 1 + 3 * gA ^ 2 := by
  ring

/-- Exact zero-crossing theorem for the beta spin asymmetry `A_beta(g_A)`:
`A_beta(g_A) = 0 <-> g_A = 0 ∨ g_A = 1` (sharing `g_A = 1` with the triplet-capture zero!). -/
theorem beta_asymmetry_eq_zero_iff (gA : ℝ) :
    betaSpinAsymmetry gA = 0 ↔ gA = 0 ∨ gA = 1 := by
  unfold betaSpinAsymmetry
  have hden : (1 + 3 * gA ^ 2 : ℝ) ≠ 0 := by positivity
  rw [div_eq_zero_iff]
  constructor
  · intro h
    rcases h with hnum | hzero
    · have hfac : gA * (1 - gA) = 0 := by linarith
      rcases mul_eq_zero.mp hfac with h0 | h1
      · exact Or.inl h0
      · exact Or.inr (by linarith)
    · exact absurd hzero hden
  · intro h
    left
    rcases h with h0 | h1
    · rw [h0]; ring
    · rw [h1]; ring

/-- Opposite-sign theorem on `(0, 1)`: whenever `0 < g_A < 1` (including P283 `0.8209` and P298
bare `0.9523`), `A_beta(g_A) > 0`, strictly opposite in sign to the physical `g_A > 1` value. -/
theorem beta_asymmetry_pos_of_lt_one {gA : ℝ} (h0 : 0 < gA) (h1 : gA < 1) :
    0 < betaSpinAsymmetry gA := by
  unfold betaSpinAsymmetry
  have hnum : 0 < 2 * gA * (1 - gA) := by nlinarith
  have hden : 0 < 1 + 3 * gA ^ 2 := by positivity
  exact div_pos hnum hden

/-- Physical-sign theorem for `g_A > 1`: `A_beta(g_A) < 0` for all `g_A > 1`. -/
theorem beta_asymmetry_neg_of_gt_one {gA : ℝ} (h1 : 1 < gA) :
    betaSpinAsymmetry gA < 0 := by
  unfold betaSpinAsymmetry
  have hnum : 2 * gA * (1 - gA) < 0 := by nlinarith
  have hden : 0 < 1 + 3 * gA ^ 2 := by positivity
  exact div_neg_of_neg_of_pos hnum hden

/-- Exact cancellation of the overall weak normalization `G_mu^2` in both `Gamma_F / Gamma_mu`
and `Gamma_n / Gamma_mu`. -/
theorem weak_rate_ratio_coupling_cancellation {Gmu num den : ℝ} (hG : Gmu ≠ 0) (hd : den ≠ 0) :
    (Gmu ^ 2 * num) / (Gmu ^ 2 * den) = num / den := by
  have hG2 : Gmu ^ 2 ≠ 0 := pow_ne_zero 2 hG
  field_simp [hG2, hd]

/-- Non-double-counting EFT scalar-response matching identity (`entry_1672`):
adding only `(g_S_target - g_S_model) * dm` to `g_S_model * dm + Delta_EM` recovers
`g_S_target * dm + Delta_EM` without double-counting the model strong splitting. -/
theorem eft_scalar_response_no_double_counting (gS_model gS_target dm Delta_EM : ℝ) :
    (gS_model * dm + Delta_EM) + (gS_target - gS_model) * dm = gS_target * dm + Delta_EM := by
  ring

end Emergence.RunningCouplingWeakDecays
