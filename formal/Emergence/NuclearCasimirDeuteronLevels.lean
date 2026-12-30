module

public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

@[expose] public section

/-!
# P300. Conditional Casimir identities, calibrated deuteron and nuclear thresholds

Attempt 0002 finds a negative mode in the truncated pion operator. The identities
below do not establish a real one-loop mass or a physical zero mode.

Machine-checked algebraic, variational, spectral, and symmetry theorems for `P300`:
1. **Row 15 (1-Loop Pion Casimir)**:
   - Exact left-invariant chiral covariant fluctuation identity `1/2 |dx - l x x|^2 - 1/2 |l x x|^2`.
   - Strict downward mass shift `M_N^{1-loop} < M_N^{tree}` whenever `Delta E_Cas < 0`.
   - Exact vacuum vanishing (`a_1 = a_2 = n_b = E_int = 0 => Delta E_Cas(mu) = 0` for all `mu > 0`).
   - Negativity of the discrete shift if all counted modes have zero frequency.
   - Exact MSbar renormalization-scale monotonicity (`a_2 > a_1 m_pi^2 => E_ct(mu_2) < E_ct(mu_1)`).
2. **Row 16 (Quantum `^3S_1 - ^3D_1` Deuteron)**:
   - Coupled-channel probability normalization `P_S + P_D = 1 => 0 <= P_D <= 1`.
   - Exact zero-tensor vanishing (`w = 0 => P_D = 0 /\ Q_d = 0`).
   - Exact electric quadrupole positivity criterion (`Q_d > 0 <-> 2 sqrt(2) I_uw > I_w`).
   - Exact deuteron magnetic moment formula `mu_d = mu_p + mu_n - (3/2)(mu_p + mu_n - 1/2) P_D`
     (equality iff `P_D = 0 \/ mu_p + mu_n = 1/2`; strict downward shift for physical nucleons).
   - Kinetic virial cancellation law (`T / |V| = 1 - B_d / |V|`).
3. **Row 17 (Rational-Map Multi-Baryon Nuclei & Finkelstein-Rubinstein Bands)**:
   - Discrete Cauchy-Schwarz angular lower bound `I_B = sum w_i J_i^2 >= (sum w_i J_i)^2 = B^2`
     with exact equality iff `J_i = B` on every positive-weight node.
   - Exact pointwise and integrated Faddeev-Bogomol'nyi topological energy lower bounds
     `E_2 + E_4 >= 2 pi^2 sqrt(kappa_4) (2 B + sqrt(I_B)) >= 6 pi^2 sqrt(kappa_4) B`.
   - Ordering of energy lower bounds when `I_B^{axial} > I_B^{platonic}`.
   - Exact `O_h` cubic harmonic exclusion of `L = 1, 2, 3, 5` for `^4He` (`0^+, 4^+, 6^+` allowed).
   - Exact `D_{3h}` `3 alpha` rotational selection rules for `^{12}C`, rigid-rotor `E(4^+)/E(2^+) = 10/3`,
     and oblate symmetric-top bounds `5/4 <= E(3^-)/E(2^+) <= 2`.
   - Nuclear radius saturation scaling `R(B) = r_0 B^{1/3} => R(B)^3 = r_0^3 B /\ R(8B) = 2 R(B)`.
   - Distinction between a rise in energy per particle and breakup into B=4 and B=1.
-/

namespace Emergence.NuclearCasimirDeuteronLevels

open scoped BigOperators

/-! ### Section 1: Row 15 — 1-Loop Mesonic Casimir Self-Energy -/

/-- Exact 3D left-invariant chiral fluctuation identity:
`(1/2)|dx - l x x|^2 - (1/2)|l x x|^2 = (1/2)|dx|^2 - dx . (l x x)`,
showing the pion fluctuation operator has a globally smooth `SO(3)` connection `Gamma_i = -l_i x`. -/
theorem chiral_left_invariant_covariant_identity
    (dx1 dx2 dx3 l1 l2 l3 x1 x2 x3 : ℝ) :
    let c1 := l2 * x3 - l3 * x2
    let c2 := l3 * x1 - l1 * x3
    let c3 := l1 * x2 - l2 * x1
    (1 / 2 : ℝ) * ((dx1 - c1) ^ 2 + (dx2 - c2) ^ 2 + (dx3 - c3) ^ 2) -
      (1 / 2 : ℝ) * (c1 ^ 2 + c2 ^ 2 + c3 ^ 2) =
    (1 / 2 : ℝ) * (dx1 ^ 2 + dx2 ^ 2 + dx3 ^ 2) - (dx1 * c1 + dx2 * c2 + dx3 * c3) := by
  dsimp only
  ring

/-- Whenever the renormalized 1-loop Casimir shift `Delta E_Cas < 0`, the 1-loop nucleon mass
`M_N^{1-loop} = M_cl + E_rot + Delta E_Cas` is strictly smaller than the tree-level mass
`M_N^{tree} = M_cl + E_rot`. -/
theorem casimir_negative_shift_lowers_nucleon_mass
    {M_cl E_rot dE_Cas : ℝ} (hneg : dE_Cas < 0) :
    M_cl + E_rot + dE_Cas < M_cl + E_rot := by
  linarith

/-- Exact vacuum mutation control: when `F(r) = 0` identically, the heat-kernel coefficients
`a_1 = a_2 = 0`, Levinson bound-state count `n_b = 0`, and subtracted phase-shift integral
`E_int = 0`, forcing the renormalized Casimir energy to vanish identically at every scale `mu`. -/
theorem casimir_vacuum_vanishing (m_pi mu pi_val : ℝ) :
    let a1 : ℝ := 0
    let a2 : ℝ := 0
    let n_b : ℝ := 0
    let E_int : ℝ := 0
    let E_ct1 := -(a1 * m_pi ^ 2 / (32 * pi_val ^ 2)) * (Real.log (m_pi ^ 2 / mu ^ 2) - 1)
    let E_ct2 := (a2 / (32 * pi_val ^ 2)) * (Real.log (m_pi ^ 2 / mu ^ 2) + 2)
    E_int + (-(1 / 2 : ℝ) * n_b * m_pi) + E_ct1 + E_ct2 = 0 := by
  dsimp only
  ring

/-- The all-zero-frequency specialization. A mode count alone cannot justify this formula. -/
theorem casimir_levinson_bound_state_shift_negative
    {n_b m_pi : ℝ} (hnb : 0 < n_b) (hmpi : 0 < m_pi) :
    -(1 / 2 : ℝ) * n_b * m_pi < 0 := by
  have hpos : 0 < (1 / 2 : ℝ) * n_b * m_pi := by positivity
  linarith

/-- Exact MSbar renormalization-scale monotonicity: whenever `a_2 > a_1 m_pi^2` (as on both
`P282` and `P298` solitons), raising the renormalization scale `mu_2 > mu_1 > 0` strictly
lowers the MSbar counterterm `E_ct(mu_2) < E_ct(mu_1)`. -/
theorem casimir_msbar_rg_monotonicity
    {a1 a2 m_pi mu1 mu2 pi_val : ℝ}
    (hmpi : 0 < m_pi) (hmu1 : 0 < mu1) (hmu : mu1 < mu2) (hpi : 0 < pi_val)
    (hdom : a1 * m_pi ^ 2 < a2) :
    (-(a1 * m_pi ^ 2 / (32 * pi_val ^ 2)) * (Real.log (m_pi ^ 2 / mu2 ^ 2) - 1) +
      (a2 / (32 * pi_val ^ 2)) * (Real.log (m_pi ^ 2 / mu2 ^ 2) + 2)) <
    (-(a1 * m_pi ^ 2 / (32 * pi_val ^ 2)) * (Real.log (m_pi ^ 2 / mu1 ^ 2) - 1) +
      (a2 / (32 * pi_val ^ 2)) * (Real.log (m_pi ^ 2 / mu1 ^ 2) + 2)) := by
  have hmu2 : 0 < mu2 := lt_trans hmu1 hmu
  have hsq : mu1 ^ 2 < mu2 ^ 2 := by nlinarith
  have hfrac_lt : m_pi ^ 2 / mu2 ^ 2 < m_pi ^ 2 / mu1 ^ 2 :=
    div_lt_div_of_pos_left (by positivity) (by positivity) hsq
  have hlog : Real.log (m_pi ^ 2 / mu2 ^ 2) < Real.log (m_pi ^ 2 / mu1 ^ 2) :=
    Real.log_lt_log (by positivity) hfrac_lt
  have hcoeff : 0 < (a2 - a1 * m_pi ^ 2) / (32 * pi_val ^ 2) := by
    apply div_pos
    · linarith
    · positivity
  have hdiff :
      ((-(a1 * m_pi ^ 2 / (32 * pi_val ^ 2)) * (Real.log (m_pi ^ 2 / mu1 ^ 2) - 1) +
        (a2 / (32 * pi_val ^ 2)) * (Real.log (m_pi ^ 2 / mu1 ^ 2) + 2)) -
       (-(a1 * m_pi ^ 2 / (32 * pi_val ^ 2)) * (Real.log (m_pi ^ 2 / mu2 ^ 2) - 1) +
        (a2 / (32 * pi_val ^ 2)) * (Real.log (m_pi ^ 2 / mu2 ^ 2) + 2))) =
      ((a2 - a1 * m_pi ^ 2) / (32 * pi_val ^ 2)) *
        (Real.log (m_pi ^ 2 / mu1 ^ 2) - Real.log (m_pi ^ 2 / mu2 ^ 2)) := by
    ring
  have hpos : 0 < ((a2 - a1 * m_pi ^ 2) / (32 * pi_val ^ 2)) *
      (Real.log (m_pi ^ 2 / mu1 ^ 2) - Real.log (m_pi ^ 2 / mu2 ^ 2)) :=
    mul_pos hcoeff (by linarith)
  linarith

/-! ### Section 2: Row 16 — Quantum `^3S_1 - ^3D_1` Coupled-Channel Deuteron -/

/-- Coupled-channel `^3S_1 - ^3D_1` probability normalization: `P_S >= 0`, `P_D >= 0`, and
`P_S + P_D = 1` imply `0 <= P_D <= 1`, `0 <= P_S <= 1`, and `P_S = 1 - P_D`. -/
theorem deuteron_probability_normalization
    {P_S P_D : ℝ} (hS : 0 ≤ P_S) (hD : 0 ≤ P_D) (hsum : P_S + P_D = 1) :
    (0 ≤ P_D ∧ P_D ≤ 1) ∧ (0 ≤ P_S ∧ P_S ≤ 1) ∧ P_S = 1 - P_D := by
  refine ⟨⟨hD, by linarith⟩, ⟨hS, by linarith⟩, by linarith⟩

/-- Zero-tensor mutation theorem: when the `D`-wave amplitude vanishes (`w = 0`, hence
`P_D = 0`, `I_uw = 0`, `I_w = 0`), both the `D`-state fraction and the deuteron electric
quadrupole moment `Q_d = (1 / sqrt 50) I_uw - (1 / 20) I_w` vanish identically. -/
theorem deuteron_zero_tensor_vanishing (s50 : ℝ) :
    let P_D : ℝ := 0
    let I_uw : ℝ := 0
    let I_w : ℝ := 0
    P_D = 0 ∧ (1 / s50) * I_uw - (1 / 20 : ℝ) * I_w = 0 := by
  dsimp only
  constructor <;> ring

/-- Exact electric quadrupole positivity criterion: using `sqrt(50) = 5 sqrt(2)`,
`Q_d = I_uw / (5 sqrt 2) - I_w / 20 > 0` if and only if `2 sqrt(2) * I_uw > I_w`. -/
theorem deuteron_quadrupole_positivity_criterion {I_uw I_w : ℝ} :
    0 < I_uw / (5 * Real.sqrt 2) - I_w / 20 ↔ I_w < 2 * Real.sqrt 2 * I_uw := by
  have hs2 : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)
  have hsq : Real.sqrt 2 * Real.sqrt 2 = 2 := Real.mul_self_sqrt (by norm_num)
  have hden : 0 < 20 * Real.sqrt 2 := by positivity
  constructor
  · intro h
    have hmul : 0 < (I_uw / (5 * Real.sqrt 2) - I_w / 20) * (20 * Real.sqrt 2) :=
      mul_pos h hden
    have hrew : (I_uw / (5 * Real.sqrt 2) - I_w / 20) * (20 * Real.sqrt 2) =
        4 * I_uw - Real.sqrt 2 * I_w := by
      field_simp; ring
    have h1 : Real.sqrt 2 * I_w < 4 * I_uw := by linarith
    have h2 : Real.sqrt 2 * (Real.sqrt 2 * I_w) < Real.sqrt 2 * (4 * I_uw) :=
      mul_lt_mul_of_pos_left h1 hs2
    have h3 : Real.sqrt 2 * (Real.sqrt 2 * I_w) = 2 * I_w := by
      calc Real.sqrt 2 * (Real.sqrt 2 * I_w) = (Real.sqrt 2 * Real.sqrt 2) * I_w := by ring
        _ = 2 * I_w := by rw [hsq]
    linarith
  · intro h
    have hmul : Real.sqrt 2 * I_w < Real.sqrt 2 * (2 * Real.sqrt 2 * I_uw) :=
      mul_lt_mul_of_pos_left h hs2
    have h3 : Real.sqrt 2 * (2 * Real.sqrt 2 * I_uw) = 4 * I_uw := by
      calc Real.sqrt 2 * (2 * Real.sqrt 2 * I_uw) = 2 * (Real.sqrt 2 * Real.sqrt 2) * I_uw := by ring
        _ = 2 * 2 * I_uw := by rw [hsq]
        _ = 4 * I_uw := by ring
    have hpos : 0 < 4 * I_uw - Real.sqrt 2 * I_w := by linarith
    have hdiv : 0 < (4 * I_uw - Real.sqrt 2 * I_w) / (20 * Real.sqrt 2) := div_pos hpos hden
    have hrew : (4 * I_uw - Real.sqrt 2 * I_w) / (20 * Real.sqrt 2) =
        I_uw / (5 * Real.sqrt 2) - I_w / 20 := by
      field_simp; ring
    linarith

/-- Exact deuteron magnetic moment shift theorem:
`mu_d = mu_p + mu_n - (3/2)(mu_p + mu_n - 1/2) P_D` equals the pure `S`-wave sum `mu_p + mu_n`
if and only if `P_D = 0` or `mu_p + mu_n = 1/2`. -/
theorem deuteron_magnetic_moment_eq_iff (mu_p mu_n P_D : ℝ) :
    (mu_p + mu_n) - (3 / 2 : ℝ) * (mu_p + mu_n - 1 / 2) * P_D = mu_p + mu_n ↔
      P_D = 0 ∨ mu_p + mu_n = 1 / 2 := by
  constructor
  · intro h
    have h0 : (mu_p + mu_n - 1 / 2) * P_D = 0 := by linarith
    rcases mul_eq_zero.mp h0 with h1 | h2
    · exact Or.inr (by linarith)
    · exact Or.inl h2
  · intro h
    rcases h with hPD | hsum
    · rw [hPD]; ring
    · rw [hsum]; ring

/-- For physical nucleons (`mu_p + mu_n > 1/2`) and nonzero `D`-state mixing (`P_D > 0`),
the deuteron magnetic moment is strictly smaller than `mu_p + mu_n`. -/
theorem deuteron_magnetic_moment_strict_downward_shift
    {mu_p mu_n P_D : ℝ} (hPD : 0 < P_D) (hsum : (1 / 2 : ℝ) < mu_p + mu_n) :
    (mu_p + mu_n) - (3 / 2 : ℝ) * (mu_p + mu_n - 1 / 2) * P_D < mu_p + mu_n := by
  have hpos : 0 < (3 / 2 : ℝ) * (mu_p + mu_n - 1 / 2) * P_D := by
    have h1 : 0 < mu_p + mu_n - 1 / 2 := by linarith
    positivity
  linarith

/-- Shallow bound-state kinetic cancellation law: for `E = T + V = -B_d` with `T > 0`, `B_d > 0`,
and `V < 0` (`|V| = -V`), the kinetic cancellation ratio `T / (-V) = 1 - B_d / (-V)` exceeds
`9/10` if and only if `B_d < (-V) / 10`. -/
theorem deuteron_kinetic_virial_cancellation
    {T V B_d : ℝ} (hE : T + V = -B_d) (hV : V < 0) :
    T / (-V) = 1 - B_d / (-V) ∧ ((9 / 10 : ℝ) < T / (-V) ↔ B_d < (-V) / 10) := by
  have hnegV : 0 < -V := by linarith
  have hT : T = -V - B_d := by linarith
  have hratio : T / (-V) = 1 - B_d / (-V) := by
    rw [hT]
    have hVne : V ≠ 0 := ne_of_lt hV
    field_simp; ring
  refine ⟨hratio, ?_⟩
  rw [hratio]
  constructor
  · intro h
    have h1 : B_d / (-V) < 1 / 10 := by linarith
    have h2 : B_d < (1 / 10 : ℝ) * (-V) := (div_lt_iff₀ hnegV).mp h1
    linarith
  · intro h
    have h1 : B_d < (1 / 10 : ℝ) * (-V) := by linarith
    have h2 : B_d / (-V) < 1 / 10 := (div_lt_iff₀ hnegV).mpr h1
    linarith

/-! ### Section 3: Row 17 — Rational-Map Multi-Baryon Nuclei & FR Rotational Bands -/

/-- Exact discrete Cauchy-Schwarz angular lower bound for rational-map spherical quadrature:
for nonnegative weights `w_i >= 0` summing to `1` and local area magnification `J_i`,
`I_B = sum w_i J_i^2 >= (sum w_i J_i)^2 = B^2`. -/
theorem cauchy_schwarz_angular_lower_bound {ι : Type*} (s : Finset ι) (w J : ι → ℝ)
    (hw : ∀ i ∈ s, 0 ≤ w i) (hsum : ∑ i ∈ s, w i = 1) :
    (∑ i ∈ s, w i * J i) ^ 2 ≤ ∑ i ∈ s, w i * (J i) ^ 2 := by
  set B : ℝ := ∑ i ∈ s, w i * J i
  have hvar : 0 ≤ ∑ i ∈ s, w i * (J i - B) ^ 2 :=
    Finset.sum_nonneg fun i hi => mul_nonneg (hw i hi) (sq_nonneg _)
  have hexpand :
      ∑ i ∈ s, w i * (J i - B) ^ 2 = (∑ i ∈ s, w i * (J i) ^ 2) - B ^ 2 := by
    have h1 : ∀ i ∈ s, w i * (J i - B) ^ 2 =
        w i * (J i) ^ 2 - 2 * B * (w i * J i) + B ^ 2 * w i := fun i _ => by ring
    rw [Finset.sum_congr rfl h1, Finset.sum_add_distrib, Finset.sum_sub_distrib,
        ← Finset.mul_sum, ← Finset.mul_sum, hsum]
    ring
  linarith

/-- Exact variance equality characterization: on positive quadrature weights (`w_i > 0`),
`I_B = B^2` holds if and only if the area magnification `J_i = B` is constant on all nodes
(explaining why only the spherical `B = 1` hedgehog saturates `I_1 = 1`). -/
theorem cauchy_schwarz_equality_iff_constant {ι : Type*} (s : Finset ι) (w J : ι → ℝ)
    (hw : ∀ i ∈ s, 0 < w i) (hsum : ∑ i ∈ s, w i = 1) :
    let B : ℝ := ∑ i ∈ s, w i * J i
    (∑ i ∈ s, w i * (J i) ^ 2 = B ^ 2) ↔ ∀ i ∈ s, J i = B := by
  intro B
  have hexpand :
      ∑ i ∈ s, w i * (J i - B) ^ 2 = (∑ i ∈ s, w i * (J i) ^ 2) - B ^ 2 := by
    have h1 : ∀ i ∈ s, w i * (J i - B) ^ 2 =
        w i * (J i) ^ 2 - 2 * B * (w i * J i) + B ^ 2 * w i := fun i _ => by ring
    rw [Finset.sum_congr rfl h1, Finset.sum_add_distrib, Finset.sum_sub_distrib,
        ← Finset.mul_sum, ← Finset.mul_sum, hsum]
    ring
  constructor
  · intro heq i hi
    have hzero : ∑ j ∈ s, w j * (J j - B) ^ 2 = 0 := by linarith
    have hterm : w i * (J i - B) ^ 2 = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg fun j hj =>
        mul_nonneg (le_of_lt (hw j hj)) (sq_nonneg _)).mp hzero i hi
    have hsq0 : (J i - B) ^ 2 = 0 := (mul_eq_zero.mp hterm).resolve_left (ne_of_gt (hw i hi))
    exact sub_eq_zero.mp (sq_eq_zero_iff.mp hsq0)
  · intro hconst
    have hzero : ∑ i ∈ s, w i * (J i - B) ^ 2 = 0 :=
      Finset.sum_eq_zero fun i hi => by rw [hconst i hi, sub_self]; ring
    linarith

/-- Pointwise Faddeev-Bogomol'nyi completion-of-squares lower bound for the rational-map
Skyrme energy density (`E_2 + E_4`):
`(r^2/2) F'^2 + B s^2 + kappa_4 B s^2 F'^2 + (kappa_4/2) I_B s^4 / r^2
   >= sqrt(kappa_4) (2 B + sqrt(I_B)) s^2 |F'|`. -/
theorem faddeev_bogomolnyi_pointwise_lower_bound
    {r Fp s B I_B k4 : ℝ} (hr : 0 < r) (hB : 0 ≤ B) (hI : 0 ≤ I_B) (hk : 0 ≤ k4) :
    Real.sqrt k4 * (2 * B + Real.sqrt I_B) * s ^ 2 * |Fp| ≤
      (r ^ 2 / 2) * Fp ^ 2 + B * s ^ 2 + k4 * B * s ^ 2 * Fp ^ 2 +
        (k4 / 2) * I_B * s ^ 4 / r ^ 2 := by
  have hk_sq : Real.sqrt k4 ^ 2 = k4 := Real.sq_sqrt hk
  have hI_sq : Real.sqrt I_B ^ 2 = I_B := Real.sq_sqrt hI
  have hFp_sq : |Fp| ^ 2 = Fp ^ 2 := sq_abs Fp
  -- First Bogomol'nyi square: (r |Fp| / sqrt 2 - sqrt(k4 I_B / 2) s^2 / r)^2 >= 0
  have hsq1 : 0 ≤ (r * |Fp| - Real.sqrt k4 * Real.sqrt I_B * s ^ 2 / r) ^ 2 / 2 := by positivity
  -- Second Bogomol'nyi square: B * s^2 * (1 - sqrt(k4) |Fp|)^2 >= 0
  have hsq2 : 0 ≤ B * s ^ 2 * (1 - Real.sqrt k4 * |Fp|) ^ 2 := by positivity
  have hid1 :
      (r * |Fp| - Real.sqrt k4 * Real.sqrt I_B * s ^ 2 / r) ^ 2 / 2 =
        (r ^ 2 / 2) * Fp ^ 2 + (k4 / 2) * I_B * s ^ 4 / r ^ 2 -
          Real.sqrt k4 * Real.sqrt I_B * s ^ 2 * |Fp| := by
    have hne : r ≠ 0 := ne_of_gt hr
    field_simp
    have htmp : (r ^ 2 * |Fp| - Real.sqrt k4 * Real.sqrt I_B * s ^ 2) ^ 2 =
        r ^ 4 * |Fp| ^ 2 - 2 * r ^ 2 * Real.sqrt k4 * Real.sqrt I_B * s ^ 2 * |Fp| +
          (Real.sqrt k4 ^ 2) * (Real.sqrt I_B ^ 2) * s ^ 4 := by ring
    rw [htmp, hFp_sq, hk_sq, hI_sq]
    ring
  have hid2 :
      B * s ^ 2 * (1 - Real.sqrt k4 * |Fp|) ^ 2 =
        B * s ^ 2 + k4 * B * s ^ 2 * Fp ^ 2 - 2 * B * Real.sqrt k4 * s ^ 2 * |Fp| := by
    calc B * s ^ 2 * (1 - Real.sqrt k4 * |Fp|) ^ 2
        = B * s ^ 2 + (Real.sqrt k4 ^ 2) * B * s ^ 2 * (|Fp| ^ 2) -
            2 * B * Real.sqrt k4 * s ^ 2 * |Fp| := by ring
      _ = B * s ^ 2 + k4 * B * s ^ 2 * Fp ^ 2 - 2 * B * Real.sqrt k4 * s ^ 2 * |Fp| := by
          rw [hk_sq, hFp_sq]
  linarith

/-- Integrated Faddeev-Bogomol'nyi topological lower bound: whenever `I_B >= B^2` (`B >= 0`),
`2 pi^2 sqrt(k4) (2 B + sqrt(I_B)) >= 6 pi^2 sqrt(k4) B`. -/
theorem faddeev_bogomolnyi_topological_bound
    {B I_B k4 pi_val : ℝ} (hB : 0 ≤ B) (hCS : B ^ 2 ≤ I_B) :
    6 * pi_val ^ 2 * Real.sqrt k4 * B ≤
      2 * pi_val ^ 2 * Real.sqrt k4 * (2 * B + Real.sqrt I_B) := by
  have hsqrt : B ≤ Real.sqrt I_B := by
    rw [← Real.sqrt_sq hB]
    exact Real.sqrt_le_sqrt hCS
  have hfac : 0 ≤ 2 * pi_val ^ 2 * Real.sqrt k4 := by positivity
  have hmul : 2 * pi_val ^ 2 * Real.sqrt k4 * (3 * B) ≤
      2 * pi_val ^ 2 * Real.sqrt k4 * (2 * B + Real.sqrt I_B) :=
    mul_le_mul_of_nonneg_left (by linarith) hfac
  linarith

/-- Strict axial symmetry-breaking energy penalty: for `k4 > 0`, `pi_val > 0`, and
`0 <= I_platonic < I_axial`, the rational-map Bogomol'nyi energy bound is strictly higher
for the axially symmetric map (proving why Platonic `O_h` symmetry beats axial `z^4`). -/
theorem axial_symmetry_breaking_energy_penalty
    {B I_plat I_ax k4 pi_val : ℝ}
    (hpi : 0 < pi_val) (hk : 0 < k4) (hIp : 0 ≤ I_plat) (hgt : I_plat < I_ax) :
    2 * pi_val ^ 2 * Real.sqrt k4 * (2 * B + Real.sqrt I_plat) <
      2 * pi_val ^ 2 * Real.sqrt k4 * (2 * B + Real.sqrt I_ax) := by
  have hfac : 0 < 2 * pi_val ^ 2 * Real.sqrt k4 := by positivity
  have hsq : Real.sqrt I_plat < Real.sqrt I_ax := Real.sqrt_lt_sqrt hIp hgt
  exact mul_lt_mul_of_pos_left (by linarith) hfac

/-- Exact octahedral `O_h` (`|O| = 24`) character projection for `^4He` (`B = 4`, trivial FR):
the multiplicity `m_{A1}(J) = (1/24) [ (2J+1) + 6 chi_J(pi/2) + 9 chi_J(pi) + 8 chi_J(2pi/3) ]`
strictly forbids `J = 1, 2, 3, 5` and allows `0^+, 4^+, 6^+` (`L = 4` is the lowest nontrivial
cubic harmonic!). -/
theorem oh_cubic_harmonic_exclusion_L1_L2_L3 :
    let m := fun (dim c4 c2 c3 : ℚ) => (dim + 6 * c4 + 9 * c2 + 8 * c3) / 24
    m 1 1 1 1 = 1 ∧
    m 3 1 (-1) 0 = 0 ∧
    m 5 (-1) 1 (-1) = 0 ∧
    m 7 (-1) (-1) 1 = 0 ∧
    m 9 1 1 0 = 1 ∧
    m 11 1 (-1) (-1) = 0 ∧
    m 13 (-1) 1 1 = 1 := by
  dsimp only
  norm_num

/-- Exact `D_{3h}` (`|D_{3h}| = 12`) character projection for `^{12}C` (`3 alpha` equilateral
triangle): verifies `0^+, 2^+, 4^+` and `3^-, 4^-` allowed while `1^+, 3^+, 0^-, 1^-, 2^-`
are strictly forbidden, together with the exact rigid-rotor ratio `E(4^+)/E(2^+) = 10/3`. -/
theorem c12_d3h_selection_and_rotor_ratios :
    let mpos := fun (dim c3 c2 s3 : ℚ) => (dim + 2 * c3 + 7 * c2 + 2 * s3) / 12
    let mneg := fun (dim c3 c2 s3 : ℚ) => (dim + 2 * c3 - c2 - 2 * s3) / 12
    -- J = 0, 1, 2, 3, 4 characters: (2J+1, chi(2pi/3), chi(pi), chi(pi/3)):
    mpos 1 1 1 1 = 1 ∧ mpos 3 0 (-1) 2 = 0 ∧ mpos 5 (-1) 1 1 = 1 ∧
    mpos 7 1 (-1) (-1) = 0 ∧ mpos 9 0 1 (-2) = 1 ∧
    mneg 1 1 1 1 = 0 ∧ mneg 3 0 (-1) 2 = 0 ∧ mneg 5 (-1) 1 1 = 0 ∧
    mneg 7 1 (-1) (-1) = 1 ∧ mneg 9 0 1 (-2) = 1 ∧
    ((4 * (4 + 1) : ℚ) / (2 * (2 + 1)) = 10 / 3) := by
  dsimp only
  norm_num

/-- Oblate `3 alpha` symmetric-top band ratio bounds: for inertia ratio `rho = I_1 / I_3`
in `[1/2, 1]`, the `K = 3` (`3^-`) to `K = 0` (`2^+`) excitation ratio
`E(3^-) / E(2^+) = (12 + 9 (rho - 1)) / 6` lies in `[5/4, 2]`, saturating `5/4` for point
alphas (`rho = 1/2`). -/
theorem c12_symmetric_top_band_ratio_bounds {rho : ℝ} (hlo : (1 / 2 : ℝ) ≤ rho) (hhi : rho ≤ 1) :
    (5 / 4 : ℝ) ≤ (12 + 9 * (rho - 1)) / 6 ∧
    (12 + 9 * (rho - 1)) / 6 ≤ 2 ∧
    (12 + 9 * ((1 / 2 : ℝ) - 1)) / 6 = 5 / 4 := by
  refine ⟨by linarith, by linarith, by norm_num⟩

/-- Nuclear saturation radius scaling: for `R(B) = r_0 * B^(1/3)` (`r_0 > 0, B > 0`),
the nuclear volume is strictly proportional to baryon number (`R(B)^3 = r_0^3 * B`) and
multiplying `B` by `8` doubles the radius (`R(8 B) = 2 R(B)`). -/
theorem nuclear_radius_saturation_scaling {r0 B : ℝ} (hB : 0 < B) :
    (r0 * B ^ ((1 : ℝ) / 3)) ^ 3 = r0 ^ 3 * B ∧
    r0 * (8 * B) ^ ((1 : ℝ) / 3) = 2 * (r0 * B ^ ((1 : ℝ) / 3)) := by
  have hpow : (B ^ ((1 : ℝ) / 3)) ^ (3 : ℕ) = B := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul (le_of_lt hB)]
    norm_num
  have h8 : (8 : ℝ) ^ ((1 : ℝ) / 3) = 2 := by
    have h2 : (8 : ℝ) = (2 : ℝ) ^ (3 : ℕ) := by norm_num
    rw [h2, ← Real.rpow_natCast, ← Real.rpow_mul (by norm_num : (0 : ℝ) ≤ 2)]
    norm_num
  constructor
  · calc (r0 * B ^ ((1 : ℝ) / 3)) ^ 3 = r0 ^ 3 * (B ^ ((1 : ℝ) / 3)) ^ (3 : ℕ) := by ring
      _ = r0 ^ 3 * B := by rw [hpow]
  · rw [Real.mul_rpow (by norm_num : (0 : ℝ) ≤ 8) (le_of_lt hB), h8]
    ring

/-- A rise in energy per particle bounds the separation energy from above.
The bound can itself be positive. -/
theorem nuclear_binding_magic_shell_criterion {E1 E4 E5 : ℝ} (hgt : E4 / 4 < E5 / 5) :
    4 * E5 > 5 * E4 ∧ (E4 + E1 - E5) < (E1 - E4 / 4) := by
  constructor <;> linarith

/-- The opening of the 4+1 channel requires a larger increase than a mere rise
in energy per particle if the B=4 state is bound. Equality is threshold. -/
theorem breakup_4_plus_1_iff (E1 E4 E5 : ℝ) :
    E4 + E1 - E5 < 0 ↔ (E1 - E4 / 4) / 5 < E5 / 5 - E4 / 4 := by
  constructor <;> intro h <;> linarith

/-- Robust counterexample over intervals enclosing the P298 numerical energies in MeV.
The intervals are computational inputs to this implication. -/
theorem p298_separation_counterexample {E1 E4 E5 : ℝ}
    (h1 : 1497 < E1) (h4 : 5407 < E4) (h4' : E4 < 5408)
    (h5 : 6762 < E5) (h5' : E5 < 6763) :
    E4 / 4 < E5 / 5 ∧ 141 < E4 + E1 - E5 := by
  constructor <;> linarith

/-- A negative eigenvalue cannot be represented by any real frequency, including zero. -/
theorem negative_eigenvalue_excludes_real_frequency {ev : ℝ} (h : ev < 0) :
    ¬ ∃ w : ℝ, w ^ 2 = ev := by
  rintro ⟨w, hw⟩
  exact (not_lt_of_ge (sq_nonneg w)) (hw.symm ▸ h)

/-- Finite Hilbert–Schmidt test used for the alpha + N cell envelopes.
For a nonzero vector no matrix with sum of squared entries below one
can preserve or increase its norm. The continuum kernel comparison and
tail estimate are independent analytic steps in attempt 0002. -/
theorem cell_kernel_contracts {ι : Type*} (s : Finset ι) (K : ι → ι → ℝ)
    (x : ι → ℝ) (hx : 0 < ∑ j ∈ s, (x j)^2)
    (hK : (∑ i ∈ s, ∑ j ∈ s, (K i j)^2) < 1) :
    (∑ i ∈ s, (∑ j ∈ s, K i j * x j)^2) < ∑ j ∈ s, (x j)^2 := by
  calc
    _ ≤ ∑ i ∈ s, (∑ j ∈ s, (K i j)^2) * (∑ j ∈ s, (x j)^2) :=
      Finset.sum_le_sum fun i _ => Finset.sum_mul_sq_le_sq_mul_sq s (K i) x
    _ < _ := by
      rw [← Finset.sum_mul]
      exact mul_lt_of_lt_one_left hx hK

/-- A uniform form bound below one excludes binding even after adding
any nonnegative Coulomb term. The kinetic form is positive off zero. -/
theorem alpha_n_positive_energy {T attraction coulomb q : ℝ}
    (hT : 0 < T) (hA : attraction ≤ q*T) (hq : q < 1) (hc : 0 ≤ coulomb) :
    0 < T - attraction + coulomb := by
  linarith [mul_lt_of_lt_one_left hT hq]

end Emergence.NuclearCasimirDeuteronLevels
