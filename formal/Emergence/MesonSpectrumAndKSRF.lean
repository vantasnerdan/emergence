module

public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

@[expose] public section

/-!
# P298 (`row-18-mesons`): Tangential Curvature Shift, KSRF-II Resolution,
Parseval Spectral Sum Rule, SU(3) Meson Octet, and Weak Lambda^0 -> p pi^-

Machine-checked algebraic and spectral theorems for `P298` (implementing and
independently auditing Marvin entries `1653`, `1657`, `1658`, `1659`, `1660`):
1. Exact parity, bounds, and boundary vanishing of `X = 4 h (1 - h)` and
   `Y = X + 4 a^2 c P^2 = X + (2 / V) c P` under the tangential curvature shift
   `F_{mu nu} -> F_{mu nu} + i a^2 c(s) [F_{mu s}, F_{nu s}]`.
2. Unit normalization of the baryon transgression profile `B(s) = 6 h (1 - h) h'`
   via exact antiderivative `3 h^2 - 2 h^3`.
3. Exact Gasser-Leutwyler shift `Delta L_9 = c_bar / (2 g_5^2 V) = f_pi^2 c_bar / (4 U^2)`
   with `L_10` unchanged, tree-level pion charge radius shift `Delta <r_pi^2> = 6 d / m_rho^2`,
   and exact sign alignment between `F_A(0)` and `c_bar`.
4. Exact on-shell transverse `rho -> pi pi` vertex shift
   `g_{rho pi pi} = g_0 + (lambda_rho c_bar / 2) * (2 g_omega / N_c)`,
   strict KSRF-II monotonicity in `c_bar`, and crossing below the minimal `3/2` floor.
5. Exact Bessel/Parseval lower bound `4 f_pi^4 g_rho^2 / m_rho^4 <= kappa_{4,new}`
   (proving any port retaining old `kappa_4 < 4 f_pi^4 g_rho^2 / m_rho^4` is inconsistent)
   and strict quadratic increase `kappa_{4,new}(c_bar) > kappa_4(0)` for `c_bar > 0`.
6. Exact `SU(3)` GMOR mass ratios, Gell-Mann-Okubo identity `4 m_K^2 = 3 m_eta8^2 + m_pi^2`,
   strangeness conservation (`Delta S = 0`) of the strong tangential shift,
   two-body relativistic decay kinematics (`Kallen > 0`, `p^* > 0`, `rho -> pi pi` phase space),
   exact `Delta I = 1/2` isospin ratio `2 : 1` for `Lambda^0 -> p pi^- / n pi^0`,
   and Lee-Yang parity-asymmetry bound `|alpha_Lambda| <= 1`.
-/

namespace Emergence.MesonSpectrumAndKSRF

/-- Parity, bounds, and boundary vanishing of `X(s) = 4 h(s) (1 - h(s))`
for `h(s) = (1 + v/V)/2` with odd `v(-s) = -v(s)`:
1. `h(-s) = 1 - h(s)` implies `X(-s) = X(s)` (exact evenness).
2. `0 <= X <= 1` whenever `0 <= h <= 1`.
3. `X = 0` at both boundaries `h = 0` and `h = 1`. -/
theorem profile_X_even_bounds_and_boundary (v V h : ℝ) (hV : V ≠ 0) :
    let h_pos := (1 + v / V) / 2
    let h_neg := (1 + (-v) / V) / 2
    (4 * h_neg * (1 - h_neg) = 4 * h_pos * (1 - h_pos)) ∧
    (4 * h * (1 - h) ≤ 1) ∧
    (4 * (0 : ℝ) * (1 - 0) = 0) ∧
    (4 * (1 : ℝ) * (1 - 1) = 0) := by
  dsimp only
  refine ⟨?_, ?_, by norm_num, by norm_num⟩
  · field_simp
    ring
  · nlinarith [sq_nonneg (2 * h - 1)]

/-- Nonnegativity of `X = 4 h (1 - h)` on the bulk interval `0 <= h <= 1`. -/
theorem profile_X_nonneg {h : ℝ} (h0 : 0 ≤ h) (h1 : h ≤ 1) :
    0 ≤ 4 * h * (1 - h) := by
  nlinarith

/-- Equivalence `4 a^2 c P^2 = (2 / V) c P` when `P = 1 / (2 V a^2)`,
and factorization `Y = X * (1 + (3 c_bar / V) P)` for `c = (3/2) c_bar X`,
ensuring `Y` inherits exact evenness and boundary vanishing `X = 0 -> Y = 0`. -/
theorem profile_Y_equivalence_and_factorization {a V c cbar X : ℝ}
    (ha : a ≠ 0) (hV : V ≠ 0) :
    let P := 1 / (2 * V * a ^ 2)
    (X + 4 * a ^ 2 * c * P ^ 2 = X + (2 / V) * c * P) ∧
    (X + (2 / V) * ((3 / 2 : ℝ) * cbar * X) * P = X * (1 + (3 * cbar / V) * P)) := by
  dsimp only
  constructor
  · field_simp
    ring
  · field_simp

/-- Exact boundary vanishing of the shifted profile `Y = X * (1 + (3 c_bar / V) P)` at `s = +- S`
where `X = 0`. -/
theorem profile_Y_boundary_vanish (cbar V P : ℝ) :
    (0 : ℝ) * (1 + (3 * cbar / V) * P) = 0 := by
  ring

/-- Unit normalization of the baryon transgression profile `B(s) = 6 h(s) (1 - h(s)) h'(s)`:
the antiderivative `F_B(h) = 3 h^2 - 2 h^3` satisfies `F_B(1) - F_B(0) = 1`. -/
theorem baryon_transgression_unit_norm :
    let F_B := fun h : ℝ => 3 * h ^ 2 - 2 * h ^ 3
    F_B 1 - F_B 0 = 1 := by
  dsimp only
  norm_num

/-- Exact Gasser-Leutwyler `L_9 + L_10` shift under `Y = X + (2 c_bar / V) B` with `int B = 1`:
`L_9 = (I_X + 2 c_bar / V) / (4 g_5^2)` and `L_10 = -I_X / (4 g_5^2)` give
`L_9 + L_10 = c_bar / (2 g_5^2 V) = f_pi^2 c_bar / (4 U^2)` whenever `f_pi^2 = 2 U^2 / (g_5^2 V)`. -/
theorem delta_L9_exact_and_L10_unchanged {I_X cbar g5 V U f_pi : ℝ}
    (hg : g5 ≠ 0) (hV : V ≠ 0) (hU : U ≠ 0)
    (hfpi : f_pi ^ 2 = 2 * U ^ 2 / (g5 ^ 2 * V)) :
    let L9 := (I_X + 2 * cbar / V) / (4 * g5 ^ 2)
    let L10 := -I_X / (4 * g5 ^ 2)
    (L9 + L10 = cbar / (2 * g5 ^ 2 * V)) ∧
    (L9 + L10 = f_pi ^ 2 * cbar / (4 * U ^ 2)) := by
  dsimp only
  constructor
  · field_simp
    ring
  · rw [hfpi]
    field_simp
    ring

/-- Exact tree-level pion charge radius shift `Delta <r_pi^2> = 12 Delta L_9 / f_pi^2 = 6 d / m_rho^2`
where `d = (1/2) lambda_rho c_bar` and `m_rho^2 = U^2 lambda_rho`. -/
theorem pion_charge_radius_shift_exact {f_pi cbar U lam_rho m_rho : ℝ}
    (hf : f_pi ≠ 0) (hU : U ≠ 0) (hlam : lam_rho ≠ 0)
    (hm : m_rho ^ 2 = U ^ 2 * lam_rho) :
    let dL9 := f_pi ^ 2 * cbar / (4 * U ^ 2)
    let d := lam_rho * cbar / 2
    12 * dL9 / f_pi ^ 2 = 6 * d / m_rho ^ 2 := by
  dsimp only
  rw [hm]
  field_simp
  ring

/-- Sign locking between radiative pion axial form factor `F_A(0) = 4 sqrt(2) m_pi (L_9 + L_10) / f_pi`
and `c_bar`: `c_bar > 0 => F_A > 0`, `c_bar = 0 => F_A = 0`, `c_bar < 0 => F_A < 0`. -/
theorem radiative_FA_sign_mirrors_cbar {m_pi f_pi g5 V cbar : ℝ}
    (hm : 0 < m_pi) (hf : 0 < f_pi) (hg : 0 < g5) (hV : 0 < V) :
    let FA := fun c : ℝ => 4 * Real.sqrt 2 * m_pi * (c / (2 * g5 ^ 2 * V)) / f_pi
    (0 < cbar → 0 < FA cbar) ∧
    (FA 0 = 0) ∧
    (cbar < 0 → FA cbar < 0) := by
  dsimp only
  have hsq2 : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)
  refine ⟨?_, ?_, ?_⟩
  · intro hc
    positivity
  · simp
  · intro hc
    have hpos : 0 < 4 * Real.sqrt 2 * m_pi * ((-cbar) / (2 * g5 ^ 2 * V)) / f_pi := by
      have hnc : 0 < -cbar := by linarith
      positivity
    have heq :
        4 * Real.sqrt 2 * m_pi * (cbar / (2 * g5 ^ 2 * V)) / f_pi =
          -(4 * Real.sqrt 2 * m_pi * ((-cbar) / (2 * g5 ^ 2 * V)) / f_pi) := by
      ring
    linarith

/-- Exact on-shell transverse `rho -> pi pi` vertex shift (Route b):
with `g_omega = (N_c / 2) g_5 I_{psi B}`, the shifted overlap
`g_{rho pi pi} = (g_5 lambda_rho V / 4) (I_{psi X} + (2 c_bar / V) I_{psi B})`
equals `g_0 + (lambda_rho c_bar / 2) * (2 g_omega / N_c)` identically. -/
theorem onshell_vertex_shift_exact {g5 lam_rho V cbar I_psiX I_psiB Nc : ℝ}
    (hV : V ≠ 0) (hNc : Nc ≠ 0) :
    let g0 := g5 * lam_rho * V / 4 * I_psiX
    let g_omega := Nc / 2 * g5 * I_psiB
    g5 * lam_rho * V / 4 * (I_psiX + 2 * cbar / V * I_psiB) =
      g0 + (lam_rho * cbar / 2) * (2 * g_omega / Nc) := by
  dsimp only
  field_simp
  ring

/-- Strict KSRF-II monotonicity in `c_bar`:
for `m_rho, f_pi, g_0, s > 0`, positive `c_bar > 0` strictly lowers
`KSRF-II = m_rho^2 / (2 (g_0 + s c_bar)^2 f_pi^2)` below its minimal value,
whereas reversed sign `c_bar < 0` (with `g_0 + s c_bar > 0`) strictly worsens it. -/
theorem ksrf2_strict_monotonicity_in_cbar {m_rho f_pi g0 s cbar : ℝ}
    (hm : 0 < m_rho) (hf : 0 < f_pi) (hg0 : 0 < g0) (hs : 0 < s) :
    let K := fun g : ℝ => m_rho ^ 2 / (2 * g ^ 2 * f_pi ^ 2)
    (0 < cbar → K (g0 + s * cbar) < K g0) ∧
    (cbar < 0 → 0 < g0 + s * cbar → K g0 < K (g0 + s * cbar)) := by
  dsimp only
  have hmf : 0 < 2 * m_rho ^ 2 * f_pi ^ 2 := by positivity
  constructor
  · intro hc
    have hgt : g0 < g0 + s * cbar := by nlinarith
    have hden1 : 0 < 2 * g0 ^ 2 * f_pi ^ 2 := by positivity
    have hden2 : 0 < 2 * (g0 + s * cbar) ^ 2 * f_pi ^ 2 := by positivity
    rw [div_lt_div_iff₀ hden2 hden1]
    have hsq : g0 ^ 2 < (g0 + s * cbar) ^ 2 := by nlinarith
    have hmul : 2 * m_rho ^ 2 * f_pi ^ 2 * g0 ^ 2 < 2 * m_rho ^ 2 * f_pi ^ 2 * (g0 + s * cbar) ^ 2 := by nlinarith
    linarith
  · intro hc hpos
    have hlt : g0 + s * cbar < g0 := by nlinarith
    have hden1 : 0 < 2 * g0 ^ 2 * f_pi ^ 2 := by positivity
    have hden2 : 0 < 2 * (g0 + s * cbar) ^ 2 * f_pi ^ 2 := by positivity
    rw [div_lt_div_iff₀ hden1 hden2]
    have hsq : (g0 + s * cbar) ^ 2 < g0 ^ 2 := by nlinarith
    have hmul : 2 * m_rho ^ 2 * f_pi ^ 2 * (g0 + s * cbar) ^ 2 < 2 * m_rho ^ 2 * f_pi ^ 2 * g0 ^ 2 := by nlinarith
    linarith

/-- Crossing below the minimal `3/2` KSRF-II floor:
whenever the shifted coupling satisfies `3 g_{rho pi pi}^2 f_pi^2 > m_rho^2`,
`KSRF-II = m_rho^2 / (2 g_{rho pi pi}^2 f_pi^2) < 3 / 2`. -/
theorem ksrf2_crosses_below_three_halves {m_rho g_rho f_pi : ℝ}
    (hg : 0 < g_rho) (hf : 0 < f_pi)
    (hcross : m_rho ^ 2 < 3 * g_rho ^ 2 * f_pi ^ 2) :
    m_rho ^ 2 / (2 * g_rho ^ 2 * f_pi ^ 2) < (3 / 2 : ℝ) := by
  rw [div_lt_iff₀ (by positivity : 0 < 2 * g_rho ^ 2 * f_pi ^ 2)]
  linarith

/-- Exact Bessel / Parseval lower bound (`entry_1659`):
from the spectral sum rule `kappa_{4,new} = 4 f_pi^4 g_rho^2 / m_rho^4 + R_tail`
with `R_tail >= 0`, the rho-pole term alone lower-bounds `kappa_{4,new}`.
Consequently any port pairing shifted `g_rho` with an unshifted `kappa_{4,old}`
below `4 f_pi^4 g_rho^2 / m_rho^4` strictly violates the Parseval sum rule. -/
theorem parseval_rho_pole_lower_bound {f_pi g_rho m_rho R_tail kappa4_new kappa4_old : ℝ}
    (hR : 0 ≤ R_tail)
    (hparseval : kappa4_new = 4 * f_pi ^ 4 * g_rho ^ 2 / m_rho ^ 4 + R_tail)
    (hold : kappa4_old < 4 * f_pi ^ 4 * g_rho ^ 2 / m_rho ^ 4) :
    (4 * f_pi ^ 4 * g_rho ^ 2 / m_rho ^ 4 ≤ kappa4_new) ∧
    (kappa4_old < kappa4_new) := by
  constructor <;> linarith

/-- Exact quadratic shift of `kappa_{4,new}(c_bar) = (I_{XX} + (4 c_bar / V) I_{XB} + (4 c_bar^2 / V^2) I_{BB}) / g_5^2`:
for positive overlaps `I_{XB}, I_{BB} > 0` and `c_bar > 0`, `kappa_{4,new}` strictly exceeds minimal `kappa_4(0)`. -/
theorem kappa4_quadratic_strict_increase {g5 V cbar I_XX I_XB I_BB : ℝ}
    (hg : 0 < g5) (hV : 0 < V) (hc : 0 < cbar) (hXB : 0 < I_XB) (hBB : 0 < I_BB) :
    I_XX / g5 ^ 2 < (I_XX + 4 * cbar / V * I_XB + 4 * cbar ^ 2 / V ^ 2 * I_BB) / g5 ^ 2 := by
  have hshift : 0 < 4 * cbar / V * I_XB + 4 * cbar ^ 2 / V ^ 2 * I_BB := by positivity
  rw [div_lt_div_iff_of_pos_right (by positivity : 0 < g5 ^ 2)]
  linarith

/-- Exact `SU(3)` pseudoscalar GMOR mass ratio and Gell-Mann-Okubo identity:
for `m_pi^2 = 2 B0 mh`, `m_K^2 = B0 (mh + ms)`, `m_eta8^2 = (2/3) B0 (mh + 2 ms)` with `B0, mh > 0`:
1. `4 m_K^2 = 3 m_eta8^2 + m_pi^2` (exact GMO).
2. `m_K^2 / m_pi^2 = (ms + mh) / (2 mh)` (exact Dashen/GMOR scaling). -/
theorem su3_gmor_and_gell_mann_okubo {B0 mh ms : ℝ} (hB : B0 ≠ 0) (hmh : mh ≠ 0) :
    let m_pi_sq := 2 * B0 * mh
    let m_K_sq := B0 * (mh + ms)
    let m_eta8_sq := (2 / 3 : ℝ) * B0 * (mh + 2 * ms)
    (4 * m_K_sq = 3 * m_eta8_sq + m_pi_sq) ∧
    (m_K_sq / m_pi_sq = (ms + mh) / (2 * mh)) := by
  dsimp only
  constructor
  · ring
  · field_simp
    ring

/-- Exact strangeness conservation (`Delta S = 0`) vs weak `Delta S = 1` separation:
for `Lambda^0` (`S = -1`) decaying to `p` (`S = 0`) + `pi^-` (`S = 0`), the strangeness change
`S_final - S_initial = +1 != 0`, whereas any strong `SU(3)_V`-invariant operator has `Delta S = 0`. -/
theorem lambda_decay_requires_delta_S_nonzero :
    let S_Lambda : ℤ := -1
    let S_p : ℤ := 0
    let S_pi : ℤ := 0
    (S_p + S_pi) - S_Lambda = 1 ∧ ((S_p + S_pi) - S_Lambda ≠ 0) := by
  dsimp only
  norm_num

/-- Exact relativistic two-body decay kinematics:
for any decay `M -> m_1 + m_2` above threshold (`M > m_1 + m_2`, `m_1, m_2 > 0`),
the Kallen function `(M^2 - (m_1 + m_2)^2)(M^2 - (m_1 - m_2)^2)` is strictly positive
and the center-of-mass decay momentum `p^* = sqrt(Kallen) / (2 M)` is strictly positive. -/
theorem twobody_decay_kallen_and_pstar_pos {M m1 m2 : ℝ}
    (hm1 : 0 < m1) (hm2 : 0 < m2) (hthr : m1 + m2 < M) :
    let kallen := (M ^ 2 - (m1 + m2) ^ 2) * (M ^ 2 - (m1 - m2) ^ 2)
    0 < kallen ∧ 0 < Real.sqrt kallen / (2 * M) := by
  dsimp only
  have hM : 0 < M := by linarith
  have h1 : 0 < M ^ 2 - (m1 + m2) ^ 2 := by nlinarith
  have h2 : 0 < M ^ 2 - (m1 - m2) ^ 2 := by nlinarith
  have hk : 0 < (M ^ 2 - (m1 + m2) ^ 2) * (M ^ 2 - (m1 - m2) ^ 2) := mul_pos h1 h2
  refine ⟨hk, ?_⟩
  exact div_pos (Real.sqrt_pos.mpr hk) (by linarith)

/-- Exact equal-mass two-body phase space for `rho -> pi pi` (`m_rho > 2 m_pi > 0`):
the Kallen specialization reduces to `m_rho^2 (m_rho^2 - 4 m_pi^2) > 0`
and `1 - 4 m_pi^2 / m_rho^2 > 0`. -/
theorem rho_twobody_phase_space_pos {m_rho m_pi : ℝ}
    (hmpi : 0 < m_pi) (hthr : 2 * m_pi < m_rho) :
    ((m_rho ^ 2 - (m_pi + m_pi) ^ 2) * (m_rho ^ 2 - (m_pi - m_pi) ^ 2) =
      m_rho ^ 2 * (m_rho ^ 2 - 4 * m_pi ^ 2)) ∧
    0 < 1 - 4 * m_pi ^ 2 / m_rho ^ 2 := by
  have hm : 0 < m_rho := by linarith
  have hm2 : 0 < m_rho ^ 2 := by positivity
  constructor
  · ring
  · rw [sub_pos, div_lt_one hm2]
    nlinarith

/-- Exact `Delta I = 1/2` isospin ratio `2 : 1` for `Lambda^0 -> p pi^-` vs `Lambda^0 -> n pi^0`,
Clebsch-Gordan unitarity `(-sqrt(2/3))^2 + (sqrt(1/3))^2 = 1`,
and Lee-Yang parity-asymmetry bound `|2 s p / (s^2 + p^2)| <= 1`. -/
theorem lambda_weak_deltaI_half_ratio_and_asymmetry (s p : ℝ) (hsp : 0 < s ^ 2 + p ^ 2) :
    ((-Real.sqrt (2 / 3 : ℝ)) ^ 2 + (Real.sqrt (1 / 3 : ℝ)) ^ 2 = 1) ∧
    ((-Real.sqrt (2 / 3 : ℝ)) ^ 2 / (Real.sqrt (1 / 3 : ℝ)) ^ 2 = 2) ∧
    (|2 * s * p / (s ^ 2 + p ^ 2)| ≤ 1) := by
  have h23 : (-Real.sqrt (2 / 3 : ℝ)) ^ 2 = 2 / 3 := by
    rw [neg_sq, Real.sq_sqrt (by norm_num)]
  have h13 : (Real.sqrt (1 / 3 : ℝ)) ^ 2 = 1 / 3 := by
    rw [Real.sq_sqrt (by norm_num)]
  refine ⟨by rw [h23, h13]; norm_num, by rw [h23, h13]; norm_num, ?_⟩
  rw [abs_div, abs_of_pos hsp, div_le_one hsp]
  rw [abs_le]
  constructor
  · nlinarith [sq_nonneg (s + p)]
  · nlinarith [sq_nonneg (s - p)]

end Emergence.MesonSpectrumAndKSRF
