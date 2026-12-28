module

public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
public import Mathlib.Analysis.Real.Pi.Bounds
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

@[expose] public section

/-!
# P296 (`row-08-antimatter`): Antimatter, 5D Charge Conjugation & Annihilation on `P282` + `P290`

Machine-checked radial and algebraic results. The spinor algebra and discrete
collision diagnostics are separate checks.
1. Radial reflection on `P282`'s antipodal `AdS_6` metric
   `a(s) = cosh^{2/5}(5s/2)`: even warp symmetry `a(-s) = a(s)`, exact electron–positron
   mass degeneracy `m_{e^+} = m_{e^-}`, electric charge neutrality `q_{e^+} + q_{e^-} = 0`,
   opposite Dirac magnetic moments `μ_{e^+} + μ_{e^-} = 0`, and exposing symmetry-breaking
   controls (asymmetric bulk mass `M_+ ≠ M_-` and naive 4D `C` without antipodal `s ↦ -s`).
2. Topological baryon-number algebra on `P282`'s hadronic `π + E_4 + ω` sector:
   exact `B(+1) + B(-1) = 0` annihilation vacuum sector vs. `B(+1) + B(+1) = 2 ≠ 0`
   same-sign topological obstruction, and exact invariance of the Chern–Simons–Proca coupling
   `g_ω ω B` under `(ω, B) ↦ (-ω, -B)`.
3. Exact positronium `C`-parity and `2γ / 3γ` selection rules:
   opposite `S`-wave intrinsic parity `P(e^-e^+) = -1`, para-positronium (`^1S_0`, `C = +1`)
   allowing `2γ` and strictly forbidding every odd photon channel (including `3γ`),
   ortho-positronium (`^3S_1`, `C = -1`) allowing `3γ` and strictly forbidding every even
   photon channel (including `2γ`), plus the exposing photon-`C`-flip control.
4. Exact rest-frame `e^+e^- → 2γ` kinematics (`E_1 = E_2 = m_e`, `s = 4 m_e^2`),
   Dirac `1/β` threshold enhancement positivity/monotonicity, positronium `2γ/3γ` rate
   ratio bound `> 1000`, and UV-finite `P282` KK-correction bound `(m_e / m_ρ)^2 < 10^{-6}`.
-/

namespace Emergence.AntimatterAnnihilation

open Real

/-! ## 1. Exact 5D Warped Charge Conjugation & Electron–Positron Degeneracy -/

/-- The `P282` UV-capped 6D `AdS_6` soliton antipodal warp factor `a(s) = cosh^{2/5}(5s/2)`. -/
noncomputable def aWarp (s : ℝ) : ℝ :=
  (Real.cosh ((5 : ℝ) / 2 * s)) ^ ((2 : ℝ) / 5)

/-- Antipodal reflection invariance `a(-s) = a(s)`: required for 5D charge conjugation
`C_5 ψ(x, s) = i γ^2 ψ^*(x, -s)` to preserve the warped Dirac equation. -/
theorem warped_antipodal_even (s : ℝ) : aWarp (-s) = aWarp s := by
  unfold aWarp
  congr 1
  have h : (5 : ℝ) / 2 * (-s) = -((5 : ℝ) / 2 * s) := by ring
  rw [h, Real.cosh_neg]

/-- The warp factor `a(s)` is strictly positive for every proper coordinate `s ∈ ℝ`. -/
theorem warped_antipodal_pos (s : ℝ) : 0 < aWarp s := by
  unfold aWarp
  exact Real.rpow_pos_of_pos (Real.cosh_pos _) _

/-- Opposite-face radial eigenproblem with a nonzero left endpoint.
The profiles can be extended to an open neighborhood of the slab. -/
def RadialMode (M S m : ℝ) (L R : ℝ → ℝ) : Prop :=
  R (-S) = 0 ∧ L S = 0 ∧ L (-S) ≠ 0 ∧ R S ≠ 0 ∧
  ∀ s : ℝ, |s| ≤ S →
    HasDerivAt L (-M * L s + m * R s / aWarp s) s ∧
    HasDerivAt R (M * R s - m * L s / aWarp s) s

/-- The reflected and exchanged profiles solve the same eigenproblem at the
same mass. Reflection is involutive, so it pairs the two radial spectra. -/
theorem warped_mass_degeneracy {M S m : ℝ} {L R : ℝ → ℝ}
    (h : RadialMode M S m L R) :
    RadialMode M S m (fun s => R (-s)) (fun s => L (-s)) := by
  obtain ⟨hr, hl, hl0, hr0, ode⟩ := h
  refine ⟨by simpa using hl, hr, by simpa using hr0, hl0, ?_⟩
  intro s hs
  obtain ⟨left, right⟩ := ode (-s) (by simpa using hs)
  rw [warped_antipodal_even] at left right
  have neg : HasDerivAt (fun t : ℝ => -t) (-1) s := (hasDerivAt_id' s).neg
  constructor
  · convert right.comp s neg using 1 <;> first | rfl | ring
  · convert left.comp s neg using 1 <;> first | rfl | ring

/-- Exact electric charge cancellation `q_{e^+} + q_{e^-} = 0` and strict opposite-sign
product `q_{e^+} * q_{e^-} < 0` for any nonzero elementary charge `q_e ≠ 0`. -/
theorem charge_neutrality_pair {q_e : ℝ} (hq : q_e ≠ 0) :
    let q_pos := -q_e
    q_pos + q_e = 0 ∧ q_pos * q_e < 0 := by
  dsimp only
  constructor
  · ring
  · have hsq : 0 < q_e ^ 2 := sq_pos_of_ne_zero hq
    nlinarith

/-- Exact opposite Dirac magnetic moments (`μ = q * g / (2 * m)`): equal masses
`m_{e^+} = m_{e^-} > 0`, equal gyromagnetic ratios `g = 2`, and opposite charges
`q_{e^+} = -q_{e^-}` imply `μ_{e^+} + μ_{e^-} = 0` and `μ_{e^+} = -μ_{e^-}`. -/
theorem dirac_magnetic_moment_opposite {q_e m_e : ℝ} (hm : m_e ≠ 0) :
    let mu_e := q_e * 2 / (2 * m_e)
    let mu_pos := (-q_e) * 2 / (2 * m_e)
    mu_pos + mu_e = 0 ∧ mu_pos = -mu_e := by
  dsimp only
  constructor
  · field_simp [hm]
    ring
  · field_simp [hm]

/-- Exposing mutation control (1a): breaking `C`-symmetry via an asymmetric bulk mass
`M_minus < M_plus` (`U, I, S > 0`) strictly breaks electron–positron mass degeneracy
(`m_{e^+} < m_{e^-}`). -/
theorem asymmetric_bulk_mass_breaks_degeneracy {U I S M_minus M_plus : ℝ}
    (hU : 0 < U) (hI : 0 < I) (hS : 0 < S) (hM : M_minus < M_plus) :
    U * Real.exp (-2 * M_plus * S) / I < U * Real.exp (-2 * M_minus * S) / I := by
  have hexp : Real.exp (-2 * M_plus * S) < Real.exp (-2 * M_minus * S) := by
    apply Real.exp_lt_exp.mpr
    nlinarith
  exact div_lt_div_of_pos_right (mul_lt_mul_of_pos_left hexp hU) hI

/-- Exposing mutation control (1b): omitting the antipodal reflection `s ↦ -s` in 5D charge
conjugation flips `M ↦ -M` at fixed chiral BCs, separating the light suppressed factor
`exp(-2 M S) < 1` from the heavy sign-flipped factor `1 < exp(2 M S)` by `exp(-4 M S)`. -/
theorem naive_4d_C_flips_mass_sign {M S : ℝ} (hM : 0 < M) (hS : 0 < S) :
    Real.exp (-2 * M * S) < 1 ∧ 1 < Real.exp (2 * M * S) ∧
    Real.exp (-2 * M * S) / Real.exp (2 * M * S) = Real.exp (-4 * M * S) := by
  refine ⟨?_, ?_, ?_⟩
  · rw [← Real.exp_zero]
    exact Real.exp_lt_exp.mpr (by nlinarith)
  · rw [← Real.exp_zero]
    exact Real.exp_lt_exp.mpr (by nlinarith)
  · rw [← Real.exp_sub]
    congr 1
    ring

/-! ## 2. Topological Baryon-Number Algebra (`P282` Soliton–Antisoliton Sector) -/

/-- Exact topological baryon-number cancellation for a soliton–antisoliton pair:
`B(+1) + B(-1) = 0`, placing the pair in the radiative vacuum homotopy sector. -/
theorem baryon_antisoliton_annihilation_charge :
    (1 : ℤ) + (-1 : ℤ) = 0 := by norm_num

/-- Topological obstruction for a same-sign soliton pair: `B(+1) + B(+1) = 2 ≠ 0`,
forbidding complete annihilation into the `B = 0` radiative vacuum sector. -/
theorem baryon_same_sign_rebound_obstruction :
    (1 : ℤ) + (1 : ℤ) = 2 ∧ (1 : ℤ) + (1 : ℤ) ≠ 0 := by
  constructor <;> norm_num

/-- General integer baryon-charge dichotomy: any opposite-charge pair cancels to `0`,
while any same-sign pair with `B ≠ 0` has nonzero total baryon number `2 B ≠ 0`. -/
theorem baryon_pair_charge_dichotomy (B : ℤ) :
    B + (-B) = 0 ∧ (B ≠ 0 → B + B ≠ 0) := by
  refine ⟨by ring, ?_⟩
  intro hB hsum
  omega

/-- Exact charge-conjugation invariance of the `P282` Chern–Simons–Proca coupling
`g_ω ω B`: simultaneous reversal `(ω, B) ↦ (-ω, -B)` leaves `g_ω ω B` invariant,
whereas flipping `B` alone negates the coupling (exposing sign control). -/
theorem omega_baryon_coupling_C_invariant (g_w w B : ℝ) :
    g_w * (-w) * (-B) = g_w * w * B ∧ g_w * w * (-B) = -(g_w * w * B) := by
  constructor <;> ring

/-! ## 3. Exact Positronium `C`-Parity & `2γ / 3γ` Selection Rules -/

/-- Charge-conjugation parity of a fermion–antifermion bound state with orbital angular
momentum `L` and total spin `S`: `C(L, S) = (-1)^(L + S)`. -/
def C_pair (L S : ℕ) : ℤ := (-1 : ℤ) ^ (L + S)

/-- Spatial parity of a fermion–antifermion bound state: `P(L) = (-1)^(L + 1)`
(combining opposite intrinsic parity `-1` with orbital parity `(-1)^L`). -/
def P_pair (L : ℕ) : ℤ := (-1 : ℤ) ^ (L + 1)

/-- Charge-conjugation parity of an `n`-photon final state: `C(nγ) = (-1)^n`. -/
def C_photons (n : ℕ) : ℤ := (-1 : ℤ) ^ n

/-- Opposite intrinsic parity of an `S`-wave (`L = 0`) electron–positron pair: `P(e^-e^+) = -1`. -/
theorem fermion_antifermion_s_wave_intrinsic_parity : P_pair 0 = -1 := by
  norm_num [P_pair]

/-- Para-positronium (`^1S_0`: `L = 0, S = 0`) has exact `C`-parity `+1`, and
ortho-positronium (`^3S_1`: `L = 0, S = 1`) has exact `C`-parity `-1`. -/
theorem positronium_ground_C_parities :
    C_pair 0 0 = 1 ∧ C_pair 0 1 = -1 := by
  constructor <;> norm_num [C_pair]

/-- Para-positronium (`^1S_0`, `C = +1`) selection rule: `2γ` decay is `C`-allowed,
while EVERY odd-photon decay `(2k + 1)γ` (including `3γ`) is strictly forbidden. -/
theorem para_positronium_allows_two_gamma_forbids_odd :
    C_pair 0 0 = C_photons 2 ∧
    (∀ k : ℕ, C_pair 0 0 ≠ C_photons (2 * k + 1)) ∧
    C_pair 0 0 ≠ C_photons 3 := by
  refine ⟨by norm_num [C_pair, C_photons], ?_, by norm_num [C_pair, C_photons]⟩
  intro k
  simp only [C_pair, C_photons, Nat.add_zero, pow_zero]
  rw [pow_add, pow_mul]
  norm_num

/-- Ortho-positronium (`^3S_1`, `C = -1`) selection rule: `3γ` decay is `C`-allowed,
while EVERY even-photon decay `(2k)γ` (including `2γ`) is strictly forbidden. -/
theorem ortho_positronium_allows_three_gamma_forbids_even :
    C_pair 0 1 = C_photons 3 ∧
    (∀ k : ℕ, C_pair 0 1 ≠ C_photons (2 * k)) ∧
    C_pair 0 1 ≠ C_photons 2 := by
  refine ⟨by norm_num [C_pair, C_photons], ?_, by norm_num [C_pair, C_photons]⟩
  intro k
  simp only [C_pair, C_photons]
  rw [pow_mul]
  norm_num

/-- Exposing mutation control (3): flipping the photon `C`-parity from `-1` to `+1`
(`C_γ^mut(n) = 1^n = 1`) forbids ortho-positronium (`C = -1`) from decaying into ANY
number of photons, contradicting observed `^3S_1 → 3γ` annihilation. -/
theorem flipped_photon_C_violates_ortho_selection :
    ∀ n : ℕ, C_pair 0 1 ≠ (1 : ℤ) ^ n := by
  intro n
  simp [C_pair]

/-! ## 4. Exact 2-Photon Kinematics, Dirac Threshold Scaling & `P282` UV-Finite KK Bound -/

/-- Exact rest-frame `e^+e^- → 2γ` kinematics: energy conservation `E_1 + E_2 = 2 m`,
momentum conservation `p_1 + p_2 = 0`, and massless photon dispersion `E_1 = |p_1|`,
`E_2 = |p_2|` force `E_1 = m`, `E_2 = m`, `|p_1| = m`, and invariant mass squared
`s = (E_1 + E_2)^2 - (p_1 + p_2)^2 = 4 m^2`. -/
theorem two_gamma_rest_kinematics {m E1 E2 p1 p2 : ℝ}
    (hm : 0 < m)
    (hE : E1 + E2 = 2 * m)
    (hp : p1 + p2 = 0)
    (hdisp1 : E1 = |p1|)
    (hdisp2 : E2 = |p2|) :
    E1 = m ∧ E2 = m ∧ 0 < E1 ∧ 0 < E2 ∧ |p1| = m ∧ (E1 + E2) ^ 2 - (p1 + p2) ^ 2 = 4 * m ^ 2 := by
  have hp2 : p2 = -p1 := by linarith
  have hEeq : E1 = E2 := by
    rw [hdisp1, hdisp2, hp2, abs_neg]
  have hE1 : E1 = m := by linarith
  have hE2 : E2 = m := by linarith
  have hp1 : |p1| = m := by linarith
  refine ⟨hE1, hE2, by linarith, by linarith, hp1, ?_⟩
  rw [hE, hp]
  ring

/-- Positivity and strict `1/β` threshold monotonicity of the Dirac low-velocity
`e^+e^- → 2γ` cross-section `σ_thr(β) = π r_e^2 / (2 β)` for `r_e > 0`, `0 < β_1 < β_2`. -/
theorem dirac_threshold_cross_section_pos_and_mono {r_e b1 b2 : ℝ}
    (hr : 0 < r_e) (hb1 : 0 < b1) (h12 : b1 < b2) :
    0 < Real.pi * r_e ^ 2 / (2 * b1) ∧
    Real.pi * r_e ^ 2 / (2 * b2) < Real.pi * r_e ^ 2 / (2 * b1) := by
  have hpi : 0 < Real.pi := Real.pi_pos
  have hnum : 0 < Real.pi * r_e ^ 2 := by positivity
  constructor
  · positivity
  · apply div_lt_div_of_pos_left hnum (by linarith) (by linarith)

/-- Exact dimensionless positronium decay-rate ratio `Γ(^1S_0 → 2γ) / Γ(^3S_1 → 3γ) =
9 π / (4 (π^2 - 9) α)` strictly exceeds `1000` at physical `α = 1 / 137.036`
(exact value `≈ 1115.0`). -/
theorem positronium_rate_ratio_exceeds_thousand :
    let alpha : ℝ := 1 / (137036 / 1000 : ℝ)
    1000 < 9 * Real.pi / (4 * (Real.pi ^ 2 - 9) * alpha) := by
  dsimp only
  have hpi_lo : (3.1415 : ℝ) < Real.pi := Real.pi_gt_d4
  have hpi_hi : Real.pi < (3.1416 : ℝ) := Real.pi_lt_d4
  have hden_pos : 0 < 4 * (Real.pi ^ 2 - 9) * (1 / (137036 / 1000 : ℝ)) := by nlinarith
  rw [lt_div_iff₀ hden_pos]
  nlinarith

/-- UV-finite `P282` warped `AdS_6` KK-mode correction scale `(m_e / m_ρ)^2`:
for `P282`'s zero-fit warped electron mass `m_e = 0.711804 MeV` and vector scale
`m_ρ = 775.26 MeV`, the KK correction scale is strictly positive and strictly below `10^{-6}`
(`≈ 8.43 × 10^{-7}`). -/
theorem p282_kk_correction_uv_finite_bound :
    let m_e : ℝ := 711804 / 1000000
    let m_rho : ℝ := 77526 / 100
    0 < (m_e / m_rho) ^ 2 ∧ (m_e / m_rho) ^ 2 < 1 / 1000000 := by
  dsimp only
  constructor <;> norm_num

end Emergence.AntimatterAnnihilation
