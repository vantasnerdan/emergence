module

public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

@[expose] public section

/-!
# P295 (Wave 4B): Warped 5D Dirac Electron Magnetic Moment, Finite-Width Belinfante Spin,
and All-KK Flux-Primitive Hydrogen Contact-Shift Face-Asymmetry Diagnostic

These are reduced identities. The Dirac form factors, packet decomposition,
flux primitive and radial eigenvalue formula are physical inputs to this file.
Machine-checked theorems advancing Fleet nodes `row-05-magnetic-moment-g2`,
`row-06-angular-momentum-spin`, and `row-31-orbital-quantization` on the `P282`/`P290`
warped 6D `AdS_6` soliton metric (zero `P259` dielectric):
1. Chiral norm balance (`m_0 (||L||^2 - ||R||^2) = 0`), integrated vector/axial charges
   (`int rho_V = 1`, `int rho_A = 0` identically even for unequal face kinetic weights),
   tree-level Breit-frame `g = 2`, Larmor precession `|Omega_spin| = 2 Omega_orb`, and the
   distinction between exact `g = 2` and absolute `|mu|/mu_B = m_e / m_0 < 1`.
2. Exact width-independent Belinfante spin sum `J_z = L_z + S_z = 1/2` for ALL radial widths
   `P_low`, exposing drop-improvement failure (`L_z < 1/2`), spin-reversal antisymmetry, and
   the exact finite-width magnetic-moment ratio `mu_z / (q/(2m)) = m (2 + m/E) / (3 E) in (0, 1]`
   (strictly decreasing in `E >= m`, equal to `1` iff `E = m`, and `5/12` at `E = 2m`).
3. For even profiles, the face-asymmetry quadratic theorem `C(eta) - C(0) = K eta^2`,
   general asymmetric second-difference identity `C(eta) + C(-eta) - 2 C(0) = 2 K eta^2`,
   explicit flux-primitive integral expansion for `K = g_5^2 V_s (1 - d)^2 / (2 U^2)`,
   even-source single-face positivity lower bound `C(1) >= K (1 - d / (1 - d)^2) > 0`,
   and the exact Poincare KK mass-gap lower bound `m_1^2 >= 2 U^2 / (g_5^2 Z V_s)`.
4. Hydrogen `1/n^2` binding & Lyman-alpha identity, `1/n^3` first-Born `S`-wave contact-shift
   scaling (vanishing for `l > 0`), negative equivalent contact radius squared
   `Delta <r^2> = -6 K (hbar c)^2 / e_4^2 < 0`, and the phenomenological tolerance bound
   `|eta| <= sqrt(sigma / shift)` (`entry_1649`).
-/

namespace Emergence.ElectronSpinMomentOrbitals

/-! ## 1. Chiral Current Normalization, Tree-Level `g = 2`, and Larmor Precession -/

/-- Integration by parts on the `P290` warped 5D Dirac mode (`R(-S) = L(+S) = 0`) yields
`m_0 * (normL - normR) = 0`; hence every massive mode (`m_0 != 0`) has exact L/R norm equality. -/
theorem chiral_norm_balance {m0 normL normR : ℝ}
    (hm : m0 ≠ 0) (hibp : m0 * (normL - normR) = 0) :
    normL = normR := by
  have hsub : normL - normR = 0 := (mul_eq_zero.mp hibp).resolve_left hm
  linarith

/-- With each chirality normalized to unity (`int p_L = int p_R = 1`), the integrated vector
density `rho_V = (p_L + p_R)/2` equals `1` and the integrated axial density `rho_A = (p_R - p_L)/2`
vanishes identically — independent of warp asymmetry or unequal face kinetic weights. -/
theorem vector_axial_integrated_charges {int_pL int_pR : ℝ}
    (hL : int_pL = 1) (hR : int_pR = 1) :
    (int_pL + int_pR) / 2 = 1 ∧ (int_pR - int_pL) / 2 = 0 := by
  rw [hL, hR]
  constructor <;> norm_num

/-- Minimal coupling with no independent bulk Pauli term gives tree-level on-shell Breit-frame
form factors `F_1(0) = 1`, `F_2(0) = 0`, hence Sachs magnetic factor `G_M(0) = 1` and `g = 2`. -/
theorem tree_level_breit_g_factor_two {F1 F2 : ℝ} (hF1 : F1 = 1) (hF2 : F2 = 0) :
    F1 + F2 = 1 ∧ 2 * (F1 + F2) = 2 := by
  rw [hF1, hF2]
  constructor <;> norm_num

/-- Weak-field Larmor spin precession `|Omega_spin| = |q| B / m` is identically twice the
orbital Larmor frequency `Omega_orb = |q| B / (2 m)`, establishing `g = 2` independently
of any input point dipole. -/
theorem larmor_spin_twice_orbital {qabs B m : ℝ} (hm : m ≠ 0) :
    qabs * B / m = 2 * (qabs * B / (2 * m)) := by
  field_simp

/-- Distinguishing dimensionless `g = 2` from absolute magnetic moment: when a zero-fit mode
has rest mass `m_0 > m_e > 0`, its magnetic moment in physical Bohr magnetons `m_e / m_0`
is strictly less than `1` even though `g = 2` holds identically. -/
theorem bohr_magneton_ratio_below_one {m_e m0 : ℝ} (hme : 0 < m_e) (hgt : m_e < m0) :
    0 < m_e / m0 ∧ m_e / m0 < 1 := by
  have hm0 : 0 < m0 := by linarith
  exact ⟨div_pos hme hm0, (div_lt_one hm0).mpr hgt⟩

/-! ## 2. Exact Finite-Width Belinfante Angular Momentum & Magnetic-Moment Ratio -/

/-- Exact finite-width Belinfante angular momentum sum rule (Marvin `entry_1639`):
for ANY radial positive-energy wavepacket with lower-component weight `P_low`,
`L_z = (2/3) P_low` and `S_z = 1/2 - (2/3) P_low` satisfy `J_z = L_z + S_z = 1/2` identically. -/
theorem belinfante_total_Jz_half (P_low : ℝ) :
    (2 / 3 : ℝ) * P_low + (1 / 2 - (2 / 3 : ℝ) * P_low) = 1 / 2 := by
  ring

/-- Exposing control: dropping the Belinfante spin-curl improvement term collapses `J_z`
to `L_z = (2/3) P_low`, which is strictly smaller than `1/2` for every physical positive-energy
packet (`0 <= P_low < 1/2`, since `P_low = <(1 - m/E)/2> < 1/2`). -/
theorem drop_belinfante_improvement_fails {P_low : ℝ} (hP : P_low < 1 / 2) :
    (2 / 3 : ℝ) * P_low < 1 / 2 := by
  linarith

/-- Exposing spin-reversal control: negating the spin orientation `s -> -s` flips the signs of
`L_z`, `S_z`, `J_z`, and `mu_z` simultaneously while preserving `J_z = L_z + S_z`. -/
theorem spin_reversal_flips_all (P_low mu_mag : ℝ) :
    let Lz := (2 / 3 : ℝ) * P_low
    let Sz := (1 / 2 : ℝ) - (2 / 3 : ℝ) * P_low
    (-Lz) + (-Sz) = -(1 / 2 : ℝ) ∧ (-mu_mag) + mu_mag = 0 := by
  dsimp only
  constructor <;> ring

/-- Exact finite-width magnetic-moment ratio `mu_z / (q / (2 m)) = m (2 + m/E) / (3 E)`
for a thin momentum shell of energy `E >= m > 0`. -/
noncomputable def muRatio (m E : ℝ) : ℝ :=
  m * (2 + m / E) / (3 * E)

/-- For every on-shell energy `E >= m > 0`, the finite-width magnetic-moment ratio lies in
`(0, 1]`, and equals `1` (`g = 2`) if and only if the electron is at rest (`E = m`). -/
theorem finite_width_mu_ratio_bounds_and_rest {m E : ℝ} (hm : 0 < m) (hE : m ≤ E) :
    0 < muRatio m E ∧ muRatio m E ≤ 1 ∧ (muRatio m E = 1 ↔ E = m) := by
  have hEpos : 0 < E := lt_of_lt_of_le hm hE
  have hpos : 0 < muRatio m E := by
    unfold muRatio
    positivity
  have hdiff : 1 - muRatio m E = (E - m) * (3 * E + m) / (3 * E ^ 2) := by
    unfold muRatio
    field_simp
    ring
  have hle : muRatio m E ≤ 1 := by
    have hnum : 0 ≤ (E - m) * (3 * E + m) := by nlinarith
    have hden : 0 < 3 * E ^ 2 := by positivity
    have hnn : 0 ≤ 1 - muRatio m E := by
      rw [hdiff]
      exact div_nonneg hnum (le_of_lt hden)
    linarith
  have hiff : muRatio m E = 1 ↔ E = m := by
    constructor
    · intro h1
      have hz : (E - m) * (3 * E + m) / (3 * E ^ 2) = 0 := by linarith
      have hden : (3 * E ^ 2 : ℝ) ≠ 0 := by positivity
      have hmul : (E - m) * (3 * E + m) = 0 := (div_eq_zero_iff.mp hz).resolve_right hden
      have hpos2 : 3 * E + m ≠ 0 := by linarith
      have hsub : E - m = 0 := (mul_eq_zero.mp hmul).resolve_right hpos2
      linarith
    · intro heq
      rw [heq]
      unfold muRatio
      field_simp
      ring
  exact ⟨hpos, hle, hiff⟩

/-- Strict monotonicity of the finite-width magnetic-moment ratio: increasing momentum (`E1 < E2`)
strictly suppresses `muRatio m E2 < muRatio m E1`. -/
theorem finite_width_mu_ratio_strict_anti {m E1 E2 : ℝ}
    (hm : 0 < m) (hE1 : 0 < E1) (hlt : E1 < E2) :
    muRatio m E2 < muRatio m E1 := by
  have hE2 : 0 < E2 := lt_trans hE1 hlt
  have hdiff : muRatio m E1 - muRatio m E2 =
      m * (E2 - E1) * (2 * E1 * E2 + m * (E1 + E2)) / (3 * E1 ^ 2 * E2 ^ 2) := by
    unfold muRatio
    field_simp
    ring
  have hpos : 0 < muRatio m E1 - muRatio m E2 := by
    rw [hdiff]
    have h1 : 0 < E2 - E1 := by linarith
    have h2 : 0 < 2 * E1 * E2 + m * (E1 + E2) := by nlinarith
    have hnum : 0 < m * (E2 - E1) * (2 * E1 * E2 + m * (E1 + E2)) := by positivity
    have hden : 0 < 3 * E1 ^ 2 * E2 ^ 2 := by positivity
    exact div_pos hnum hden
  linarith

/-- Explicit relativistic thin-shell benchmark `E = 2 m` (Marvin `entry_1639`):
`P_low = 1/4`, `L_z = 1/6`, `S_z = 1/3`, `J_z = 1/2`, and `mu_z / (q/(2m)) = 5/12`. -/
theorem thin_shell_benchmark_E_eq_2m {m : ℝ} (hm : m ≠ 0) :
    let E := 2 * m
    let P_low := (1 - m / E) / 2
    P_low = 1 / 4 ∧
    (2 / 3 : ℝ) * P_low = 1 / 6 ∧
    (1 / 2 - (2 / 3 : ℝ) * P_low) = 1 / 3 ∧
    muRatio m E = 5 / 12 := by
  dsimp only
  have hP : (1 - m / (2 * m)) / 2 = 1 / 4 := by field_simp; ring
  refine ⟨hP, ?_, ?_, ?_⟩
  · rw [hP]; norm_num
  · rw [hP]; norm_num
  · unfold muRatio; field_simp; ring

/-! ## 3. All-KK 1D Flux-Primitive Face-Asymmetry Theorem & Poincare KK Gap -/

/-- Pointwise flux-primitive integrand identity: shifting the photon CDF by `-eta (1 - d) / 2`
splits `[D_e + alpha] [D_p + alpha]` into the symmetric baseline `D_e D_p`, a linear cross term
`alpha (D_e + D_p)`, and the profile-independent quadratic term `alpha^2`. -/
theorem flux_primitive_integrand_split (De Dp eta d : ℝ) :
    let alpha := eta * (1 - d) / 2
    (De + alpha) * (Dp + alpha) = De * Dp + alpha * (De + Dp) + alpha ^ 2 := by
  dsimp only
  ring

/-- Exact universal quadratic coefficient `K = g_5^2 V_s (1 - d)^2 / (2 U^2)`: integrating the
constant term `(eta (1 - d) / 2)^2` against `(g_5^2 / U^2) (ds / a^2)` with `int_{-S}^S ds/a^2 = 2 V_s`
produces `K * eta^2` identically. -/
theorem flux_primitive_universal_K_identity (g5 U Vs d eta : ℝ) :
    (g5 ^ 2 / U ^ 2) * (2 * Vs) * (eta * (1 - d) / 2) ^ 2 =
    (g5 ^ 2 * Vs * (1 - d) ^ 2 / (2 * U ^ 2)) * eta ^ 2 := by
  ring

/-- **Exact Face-Asymmetry Quadratic & Second-Difference Theorem (Marvin `entry_1641`):**
For ANY contact function `C(eta) = C_0 + L * eta + K * eta^2`:
(1) Even for arbitrary asymmetric source profiles (`L != 0`), the second difference
    `C(eta) + C(-eta) - 2 C(0) = 2 K eta^2` holds identically;
(2) For any pair of even profiles (`L = 0`), `C(eta) - C(0) = K eta^2` is 100% profile-independent. -/
theorem contact_shift_quadratic_and_second_diff (C0 L K eta : ℝ) :
    let C := fun e : ℝ => C0 + L * e + K * e ^ 2
    C eta + C (-eta) - 2 * C 0 = 2 * K * eta ^ 2 ∧
    (L = 0 → C eta - C 0 = K * eta ^ 2) := by
  dsimp only
  constructor
  · ring
  · intro hL
    rw [hL]
    ring

/-- **Single-Face Positivity Lower Bound (`entry_1641`):**
For even nonnegative unit sources, `C(0) >= -K d / (1 - d)^2` implies
`C(1) = C(0) + K >= K (1 - d / (1 - d)^2)`, which is strictly positive whenever `K > 0`
and `d < (1 - d)^2` (satisfied by `P282`'s `d = 0.008644`). -/
theorem single_face_positivity_lower_bound {C0 K d : ℝ}
    (hK : 0 < K) (hd1 : d < 1) (hd_quad : d < (1 - d) ^ 2)
    (hC0 : -K * (d / (1 - d) ^ 2) ≤ C0) :
    0 < K * (1 - d / (1 - d) ^ 2) ∧ K * (1 - d / (1 - d) ^ 2) ≤ C0 + K := by
  have h1md : 0 < 1 - d := by linarith
  have hsq : 0 < (1 - d) ^ 2 := by positivity
  have hfrac : d / (1 - d) ^ 2 < 1 := (div_lt_one hsq).mpr hd_quad
  constructor
  · have hpos : 0 < 1 - d / (1 - d) ^ 2 := by linarith
    exact mul_pos hK hpos
  · linarith

/-- **Exact Poincare KK Mass-Gap Lower Bound (`entry_1641`):**
Any `W`-mean-zero mode obeying Popoviciu + Cauchy-Schwarz `N <= (Z V_s / 2) D` (with `N > 0`)
has Rayleigh quotient `m_1^2 = (U^2 / g_5^2) D / N >= 2 U^2 / (g_5^2 Z V_s) > 0`. -/
theorem poincare_kk_gap_lower_bound {U g5 Z Vs D N : ℝ}
    (hU : 0 < U) (hg : 0 < g5) (hZ : 0 < Z) (hVs : 0 < Vs) (hN : 0 < N)
    (hpoinc : N ≤ Z * Vs / 2 * D) :
    0 < 2 * U ^ 2 / (g5 ^ 2 * Z * Vs) ∧
    2 * U ^ 2 / (g5 ^ 2 * Z * Vs) ≤ (U ^ 2 / g5 ^ 2) * D / N := by
  constructor
  · positivity
  · have hden1 : 0 < g5 ^ 2 * Z * Vs := by positivity
    have hden2 : 0 < N := hN
    rw [div_le_div_iff₀ hden1 hden2]
    have hD : 2 * N ≤ Z * Vs * D := by linarith
    have hfac : 0 < U ^ 2 := by positivity
    have hstep : 2 * U ^ 2 * N ≤ U ^ 2 * (Z * Vs * D) := by nlinarith
    have hrewrite : (U ^ 2 / g5 ^ 2) * D * (g5 ^ 2 * Z * Vs) = U ^ 2 * (Z * Vs * D) := by
      field_simp
    linarith

/-! ## 4. Hydrogen `1/n^2` Spectrum, `1/n^3` Contact Shift, and Tolerance Bound -/

/-- Exact Hydrogen Bohr energy scaling `E_n = -mu alpha^2 / (2 n^2)`: strictly negative,
exact `1/n^2` ratio to ground state `E_1`, and Lyman-alpha transition `E_2 - E_1 = (3/8) mu alpha^2`. -/
theorem hydrogen_bohr_spectrum_and_lyman_alpha {mu alpha n : ℝ}
    (hmu : 0 < mu) (halpha : 0 < alpha) (hn : 0 < n) :
    let E := fun k : ℝ => -(mu * alpha ^ 2) / (2 * k ^ 2)
    E n < 0 ∧
    E n / E 1 = 1 / n ^ 2 ∧
    E 2 - E 1 = (3 / 8 : ℝ) * (mu * alpha ^ 2) := by
  dsimp only
  have hnum : 0 < mu * alpha ^ 2 := by positivity
  refine ⟨?_, ?_, ?_⟩
  · have hden : 0 < 2 * n ^ 2 := by positivity
    have hpos : 0 < mu * alpha ^ 2 / (2 * n ^ 2) := div_pos hnum hden
    linarith [neg_div (2 * n ^ 2) (mu * alpha ^ 2)]
  · have hne1 : mu * alpha ^ 2 ≠ 0 := ne_of_gt hnum
    have hnen : n ≠ 0 := ne_of_gt hn
    field_simp
  · ring

/-- Exact first-Born `nS` contact-shift `1/n^3` scaling `Delta E_{nS} = -C_ep (mu alpha)^3 / (pi n^3)`:
strictly negative for `C_ep > 0`, exact `1/n^3` ratio to `1S`, and `Delta E_{2S} = Delta E_{1S} / 8`
(while `Delta E_{2P} = 0` gives `Delta E_{2S} - Delta E_{2P} = Delta E_{2S}`). -/
theorem hydrogen_s_wave_contact_shift_scaling {Cep mu alpha n : ℝ}
    (hC : 0 < Cep) (hmu : 0 < mu) (halpha : 0 < alpha) (hn : 0 < n) :
    let dE := fun k : ℝ => -Cep * (mu * alpha) ^ 3 / (Real.pi * k ^ 3)
    dE n < 0 ∧
    dE n / dE 1 = 1 / n ^ 3 ∧
    dE 2 - 0 = dE 1 / 8 := by
  dsimp only
  have hpi : 0 < Real.pi := Real.pi_pos
  have hnum : 0 < Cep * (mu * alpha) ^ 3 := by positivity
  refine ⟨?_, ?_, ?_⟩
  · have hden : 0 < Real.pi * n ^ 3 := by positivity
    have hpos : 0 < Cep * (mu * alpha) ^ 3 / (Real.pi * n ^ 3) := div_pos hnum hden
    linarith [show -Cep * (mu * alpha) ^ 3 / (Real.pi * n ^ 3) = -(Cep * (mu * alpha) ^ 3 / (Real.pi * n ^ 3)) by ring]
  · have hneC : Cep ≠ 0 := ne_of_gt hC
    have hneM : mu ≠ 0 := ne_of_gt hmu
    have hneA : alpha ≠ 0 := ne_of_gt halpha
    have hnePi : Real.pi ≠ 0 := ne_of_gt hpi
    have hneN : n ≠ 0 := ne_of_gt hn
    field_simp
  · ring

/-- Equivalent contact charge-radius-squared shift `Delta <r^2> = -6 K (hbar c)^2 / e_4^2`
is strictly negative for any positive `K`, `hbar c`, and `e_4`. -/
theorem equivalent_contact_radius_sq_neg {K hbarc e4 : ℝ}
    (hK : 0 < K) (hhc : 0 < hbarc) (he4 : 0 < e4) :
    -6 * K * hbarc ^ 2 / e4 ^ 2 < 0 := by
  have hpos : 0 < 6 * K * hbarc ^ 2 / e4 ^ 2 := by positivity
  linarith [show -6 * K * hbarc ^ 2 / e4 ^ 2 = -(6 * K * hbarc ^ 2 / e4 ^ 2) by ring]

/-- Phenomenological face-asymmetry tolerance bound (Marvin `entry_1649`):
after subtracting the symmetric baseline `C_ep(0)` and other independent contributions,
requiring `S_ref * eta^2 <= sigma` (with `S_ref > 0`, `sigma >= 0`) implies
`eta^2 <= sigma / S_ref` (equivalently `|eta| <= sqrt(sigma / S_ref)`). -/
theorem face_asymmetry_tolerance_bound {S_ref sigma eta : ℝ}
    (hS : 0 < S_ref) (hbound : S_ref * eta ^ 2 ≤ sigma) :
    eta ^ 2 ≤ sigma / S_ref := by
  exact (le_div_iff₀' hS).mpr hbound

end Emergence.ElectronSpinMomentOrbitals
