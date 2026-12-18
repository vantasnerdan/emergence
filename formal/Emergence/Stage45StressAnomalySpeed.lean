module

public import Mathlib.Algebra.BigOperators.Fin
public import Mathlib.Algebra.BigOperators.Ring.Finset
public import Mathlib.Algebra.Module.LinearMap.Basic
public import Mathlib.Algebra.Module.Pi
public import Mathlib.Analysis.Real.Sqrt
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

@[expose] public section

/-! Finite source and coefficient identities for P266 (attempt 0002), P259 (attempt 0002),
P261 and P267. The bounds are conditional on matching data, not estimates of those data. -/

namespace Emergence.Stage45StressAnomalySpeed

section Stress

abbrev Momentum := Fin 3 → ℝ

def kSq (k : Momentum) : ℝ := ∑ i, k i ^ 2

/-- The spherical ansatz before imposing conservation. -/
def stress (k : Momentum) (a b : ℝ) (i j : Fin 3) : ℝ :=
  a * (if i = j then 1 else 0) + b * k i * k j

theorem stressContraction (k : Momentum) (a b : ℝ) (j : Fin 3) :
    ∑ i, k i * stress k a b i j = (a + b * kSq k) * k j := by
  have h (i : Fin 3) : k i * (b * k i * k j) = b * k j * k i ^ 2 := by ring
  simp [stress, mul_add, h, Finset.sum_add_distrib, ← Finset.mul_sum, kSq]
  ring

theorem stressTrace (k : Momentum) (a b : ℝ) :
    ∑ i, stress k a b i i = 3 * a + b * kSq k := by
  simp [stress, kSq, Fin.sum_univ_succ]
  ring

/-- Existence: δᵢⱼ − kᵢkⱼ/k² is transverse and has trace two, not three. -/
theorem transverseProjector {k : Momentum} (hk : kSq k ≠ 0) :
    (∀ j, ∑ i, k i * stress k 1 (-1 / kSq k) i j = 0) ∧
    ∑ i, stress k 1 (-1 / kSq k) i i = 2 := by
  simp [stressContraction, stressTrace, div_mul_cancel₀ _ hk]
  norm_num

/-- For nonzero momentum the Ward identity and pressure trace fix *both* coefficients.
Here `a` is the spatial coefficient retained after dropping longitudinal pieces. -/
theorem conservedSphericalStress {k : Momentum} {a b p : ℝ} (hk : kSq k ≠ 0)
    (hward : ∀ j, ∑ i, k i * stress k a b i j = 0)
    (htrace : ∑ i, stress k a b i i = 3 * p) :
    a = 3 / 2 * p ∧ ∀ i j, stress k a b i j =
      3 / 2 * p * ((if i = j then 1 else 0) - k i * k j / kSq k) := by
  have hab : a + b * kSq k = 0 := by
    by_contra h
    have hz (j) : k j = 0 := by
      exact (mul_eq_zero.mp ((stressContraction k a b j).symm.trans (hward j))).resolve_left h
    exact hk (by simp [kSq, hz])
  rw [stressTrace] at htrace
  have ha : a = 3 / 2 * p := by linarith
  have hb : b = -a / kSq k := (eq_div_iff hk).mpr (by linarith)
  refine ⟨ha, fun i j => ?_⟩
  rw [stress, hb, ha]
  ring

/-- Trace subtraction with signature (-,+,+,+), in units of 4πG; `t` is 1/2 or 1/3. -/
def phiSource (t ρ p : ℝ) : ℝ := 2 * (ρ + t * (-ρ + 3 * p))

def psiSource (t ρ p a : ℝ) : ℝ := 2 * (a - t * (-ρ + 3 * p))

theorem projectedSources {k : Momentum} {a b p : ℝ} (ρ : ℝ) (hk : kSq k ≠ 0)
    (hward : ∀ j, ∑ i, k i * stress k a b i j = 0)
    (htrace : ∑ i, stress k a b i i = 3 * p) :
    phiSource (1/2) ρ p = ρ + 3 * p ∧ psiSource (1/2) ρ p a = ρ ∧
    phiSource (1/3) ρ p = 4/3 * ρ + 2 * p ∧ psiSource (1/3) ρ p a = 2/3 * ρ + p ∧
    psiSource (1/3) ρ p a = phiSource (1/3) ρ p / 2 := by
  rw [(conservedSphericalStress hk hward htrace).1]
  unfold phiSource psiSource
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> ring

/-- A common linear Yukawa weighting (including any finite quadrature). For continuum use
one needs convergence; no tail bound or PDE boundary condition is inferred here. -/
theorem yukawaFormFactors {ι : Type*} (L : (ι → ℝ) →ₗ[ℝ] ℝ) (ρ p : ι → ℝ)
    {χ M : ℝ} (hχ : χ ≠ 0) (hM : M ≠ 0) :
    let QΦ := L (fun r => χ * phiSource (1/3) (ρ r) (p r))
    let QΨ := L (fun r => χ * psiSource (1/3) (ρ r) (p r) (3/2 * p r))
    QΨ = QΦ / 2 ∧ QΨ / (χ * (2/3) * M) = QΦ / (χ * (4/3) * M) ∧
      QΦ / (χ * (4/3) * M) = L (fun r => ρ r + 3/2 * p r) / M := by
  let common := fun r => ρ r + 3/2 * p r
  have hΦ : (fun r => χ * phiSource (1/3) (ρ r) (p r)) = (χ * (4/3)) • common := by
    ext r
    simp only [common, Pi.smul_apply, smul_eq_mul, phiSource]
    ring
  have hΨ : (fun r => χ * psiSource (1/3) (ρ r) (p r) (3/2 * p r)) = (χ * (2/3)) • common := by
    ext r
    simp only [common, Pi.smul_apply, smul_eq_mul, psiSource]
    ring
  dsimp only
  rw [hΦ, hΨ, map_smul, map_smul, smul_eq_mul, smul_eq_mul]
  change _ ∧ _ ∧ _ = L common / M
  refine ⟨by ring, ?_, ?_⟩ <;> field_simp

end Stress

section Anomalies

/-- Allow repeated charges but neither neutral fields nor an opposite-charge pair. -/
def Chiral (q : List ℤ) : Prop := ∀ a ∈ q, ∀ b ∈ q, a + b ≠ 0

def fiveWeyl : List ℤ := [1, 5, -7, -8, 9]

theorem fiveWeylSpectrum :
    fiveWeyl.length = 5 ∧ fiveWeyl.sum = 0 ∧ (fiveWeyl.map (· ^ 3)).sum = 0 ∧
    (fiveWeyl.map (· ^ 2)).sum = 220 ∧ Chiral fiveWeyl := by
  unfold Chiral
  decide

private theorem fourCharges (a b c d : ℤ) (hm : a + (b + (c + d)) = 0)
    (hc : a^3 + (b^3 + (c^3 + d^3)) = 0) :
    a + b = 0 ∨ a + c = 0 ∨ b + c = 0 := by
  have hd : d = -(a + b + c) := by omega
  subst d
  have h : 3 * ((a + b) * (a + c) * (b + c)) = 0 := by linear_combination -hc
  simpa [mul_eq_zero, or_assoc] using h

/-- Minimality is over *all* nonempty chiral integer lists, not a bounded search. -/
theorem minimalWeylCount (q : List ℤ) (hne : q ≠ []) (hch : Chiral q)
    (hm : q.sum = 0) (hc : (q.map (· ^ 3)).sum = 0) : 5 ≤ q.length := by
  rcases q with _ | ⟨a, _ | ⟨b, _ | ⟨c, _ | ⟨d, _ | ⟨e, rest⟩⟩⟩⟩⟩
  · contradiction
  · simp at hm
    exact (hch a (by simp) a (by simp) (by omega)).elim
  · exact (hch a (by simp) b (by simp) (by simpa using hm)).elim
  · have h := fourCharges a b c 0 (by simpa using hm) (by simpa using hc)
    exact (h.elim (hch a (by simp) b (by simp))
      (Or.rec (hch a (by simp) c (by simp)) (hch b (by simp) c (by simp)))).elim
  · have h := fourCharges a b c d (by simpa using hm) (by simpa using hc)
    exact (h.elim (hch a (by simp) b (by simp))
      (Or.rec (hch a (by simp) c (by simp)) (hch b (by simp) c (by simp)))).elim
  · simp

/-- Coefficients in form units: I₆ = (qF/(2π))³/3!, descent multiplies by 2π.
`pi` is kept symbolic. Each side of the wall carries half the descent level, with sign. -/
noncomputable def consistent (q pi : ℝ) : ℝ := 2 * pi * ((q / (2 * pi)) ^ 3 / 6)

noncomputable def csLevel (q pi : ℝ) : ℝ := consistent q pi / 2

def jump (x : ℝ) : ℝ := x - (-x)

/-- Bulk variation of A∧dA∧dA after integration by parts: the three insertions
contribute equally. Boundary terms are not part of this bulk current. -/
def hallCurrent (level : ℝ) : ℝ := level + level + level

/-- For B(X,Y,Z) = ∫ X∧dY∧dZ in the bulk, the two integration-by-parts
identities isolate the same insertion. Expand the full cubic, retaining the
quadratic and cubic remainder so that the linear coefficient is unambiguous. -/
theorem csBulkVariation {V : Type*} [AddCommGroup V] [Module ℝ V]
    (B : V →ₗ[ℝ] V →ₗ[ℝ] V →ₗ[ℝ] ℝ) (A H : V) (t level : ℝ)
    (h₁ : B A H A = B H A A) (h₂ : B A A H = B H A A) :
    let X := A + t • H
    level * B X X X = level * B A A A + t * hallCurrent level * B H A A +
      t^2 * level * (B H H A + B H A H + B A H H + t * B H H H) := by
  dsimp only
  simp only [map_add, map_smul, LinearMap.add_apply, LinearMap.smul_apply, smul_eq_mul,
    h₁, h₂, hallCurrent]
  ring

/-- The localized term is minus the level jump; the end flux for a y-independent
gauge transformation is plus the jump and remains after local cancellation. -/
theorem storaZuminoDescent (q : ℝ) {pi : ℝ} (hpi : pi ≠ 0) :
    consistent q pi = q^3 / (24 * pi^2) ∧ csLevel q pi = q^3 / (48 * pi^2) ∧
    consistent q pi - jump (csLevel q pi) = 0 ∧
    jump (csLevel q pi) = q^3 / (24 * pi^2) ∧
    jump (hallCurrent (csLevel q pi)) = q^3 / (8 * pi^2) := by
  unfold hallCurrent jump csLevel consistent
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> field_simp <;> ring

/-- Nonzero charge is required for the ratio. In εFF units each coefficient is
multiplied by (1/2)² from the two field strengths. -/
theorem storaZuminoRatio {q pi : ℝ} (hq : q ≠ 0) (hpi : pi ≠ 0) :
    jump (hallCurrent (csLevel q pi)) / consistent q pi = 3 ∧
    consistent q pi * (1/2)^2 = q^3 / (96 * pi^2) ∧
    jump (hallCurrent (csLevel q pi)) * (1/2)^2 = q^3 / (32 * pi^2) := by
  obtain ⟨h, _, _, _, hj⟩ := storaZuminoDescent q hpi
  rw [hj, h]
  refine ⟨?_, ?_, ?_⟩ <;> field_simp <;> ring

end Anomalies

section HeatKernel

/-- Six times the signed a₁ trace: real scalars, half a Dirac field per Weyl,
and a Feynman-gauge vector with two scalar ghosts. -/
noncomputable def curvatureCount (s w v ξ : ℝ) : ℝ :=
  6 * (s * (1/6 - ξ) - w * (1/2 * 4 * (1/6 - 1/4)) + v * (4/6 - 1 - 2 * (1/6)))

def supertrace (s w v : ℝ) : ℝ := s - 2 * w + (4 - 2) * v

theorem heatKernelFormula (s w v ξ : ℝ) :
    curvatureCount s w v ξ = s * (1 - 6 * ξ) + w - 4 * v := by
  unfold curvatureCount
  ring

/-- P261 reference walls, then P267 with three pions, one Stueckelberg scalar,
five Weyls and two vectors (photon and massive vector). -/
theorem heatKernelCounts :
    curvatureCount 2 5 1 0 = 3 ∧ curvatureCount 2 15 1 0 = 13 ∧
    curvatureCount 4 45 12 0 = 1 ∧ curvatureCount (3 + 1) 5 2 0 = 1 ∧
    supertrace (3 + 1) 5 2 = -2 := by
  norm_num [heatKernelFormula, supertrace]

end HeatKernel

section Speed

theorem photonMixture (ZA ZF cA vF : ℝ) (h : 0 < ZA + ZF) :
    (ZA * cA^2 + ZF * vF^2) / (ZA + ZF) - vF^2 = ZA / (ZA + ZF) * (cA^2 - vF^2) := by
  field_simp
  ring

/-- Absolute matching errors for the numerator and denominator of ζ = N/D. -/
theorem ratioError {N D n d bN bD : ℝ} (hN : |N - n| ≤ bN) (hD : |D - d| ≤ bD)
    (hsep : bD < d) :
    0 < d - bD ∧ d - bD ≤ D ∧ |N / D - n / d| ≤ (bN + |n / d| * bD) / (d - bD) := by
  have hd : 0 < d := ((abs_nonneg _).trans hD).trans_lt hsep
  have hlo : 0 < d - bD := sub_pos.mpr hsep
  have hle : d - bD ≤ D := by linarith [(abs_le.mp hD).1]
  have hpos := hlo.trans_le hle
  refine ⟨hlo, hle, ?_⟩
  have hid : N / D - n / d = ((N - n) - n / d * (D - d)) / D := by field_simp; ring
  rw [hid, abs_div, abs_of_pos hpos]
  apply (div_le_div_of_nonneg_left (abs_nonneg _) hlo hle).trans
  apply div_le_div_of_nonneg_right _ hlo.le
  apply (abs_sub _ _).trans
  rw [abs_mul]
  exact add_le_add hN (mul_le_mul_of_nonneg_left hD (abs_nonneg _))

theorem rationalizedSpeed {ζ η : ℝ} (hζ : |ζ| ≤ η) (hη : η < 1) :
    |Real.sqrt (1 + ζ) - 1| = |ζ| / (1 + Real.sqrt (1 + ζ)) ∧
    |Real.sqrt (1 + ζ) - 1| ≤ η / (1 + Real.sqrt (1 - η)) := by
  have hlo : 1 - η ≤ 1 + ζ := by linarith [(abs_le.mp hζ).1]
  have hpos : 0 < 1 + ζ := (sub_pos.mpr hη).trans_le hlo
  have hrat : |Real.sqrt (1 + ζ) - 1| = |ζ| / (1 + Real.sqrt (1 + ζ)) := by
    have h : 0 < 1 + Real.sqrt (1 + ζ) := by positivity
    apply (eq_div_iff h.ne').mpr
    rw [← abs_of_pos h, ← abs_mul]
    congr 1
    nlinarith [Real.sq_sqrt hpos.le]
  refine ⟨hrat, ?_⟩
  rw [hrat]
  apply (div_le_div_of_nonneg_left (abs_nonneg ζ) (by positivity : 0 < 1 + Real.sqrt (1 - η))
    (add_le_add_right (Real.sqrt_le_sqrt hlo) 1)).trans
  exact div_le_div_of_nonneg_right hζ (by positivity)

/-- End-to-end bound for c = √(ZB/ZE), without assuming either true kinetic
coefficient positive: the error box itself must separate both from zero. -/
theorem matchedSpeed {ZB ZE n d bN bD η : ℝ}
    (hN : |(ZB - ZE) - n| ≤ bN) (hD : |ZE - d| ≤ bD) (hsep : bD < d)
    (hbudget : |n / d| + (bN + |n / d| * bD) / (d - bD) ≤ η) (hη : η < 1) :
    0 < ZE ∧ 0 < ZB ∧ |Real.sqrt (ZB / ZE) - 1| ≤ η / (1 + Real.sqrt (1 - η)) := by
  obtain ⟨hlo, hle, herr⟩ := ratioError hN hD hsep
  have he := hlo.trans_le hle
  have hz : |(ZB - ZE) / ZE| ≤ η := by
    calc
      _ = |n / d + ((ZB - ZE) / ZE - n / d)| := by ring_nf
      _ ≤ _ := (abs_add_le _ _).trans ((add_le_add le_rfl herr).trans hbudget)
  have hr : ZB / ZE = 1 + (ZB - ZE) / ZE := by field_simp; ring
  have hb : 0 < ZB / ZE := by rw [hr]; linarith [(abs_le.mp hz).1]
  rw [hr]
  exact ⟨he, by simpa using (lt_div_iff₀ he).mp hb, (rationalizedSpeed hz hη).2⟩

theorem sufficientSpeedTarget {ζ ε : ℝ} (hε : ε < 1) (hζ : |ζ| ≤ 2 * ε - ε^2) :
    |Real.sqrt (1 + ζ) - 1| ≤ ε := by
  have h : 2 * ε - ε^2 < 1 := by nlinarith [sq_pos_of_pos (sub_pos.mpr hε)]
  apply (rationalizedSpeed hζ h).2.trans
  rw [show 1 - (2 * ε - ε ^ 2) = (1 - ε)^2 by ring, Real.sqrt_sq (sub_pos.mpr hε).le]
  apply (div_le_iff₀ (by linarith : 0 < 1 + (1 - ε))).mpr
  exact le_of_eq (by ring)

/-- Massive packet delay above threshold, with x = (m/ω)². -/
theorem packetDelay {x : ℝ} (hx : 0 ≤ x) (ht : x < 1) :
    0 ≤ 1 - Real.sqrt (1 - x) ∧ 1 - Real.sqrt (1 - x) = x / (1 + Real.sqrt (1 - x)) := by
  have h : 0 < 1 + Real.sqrt (1 - x) := by positivity
  have heq : 1 - Real.sqrt (1 - x) = x / (1 + Real.sqrt (1 - x)) := by
    apply (eq_div_iff h.ne').mpr
    nlinarith [Real.sq_sqrt (sub_pos.mpr ht).le]
  exact ⟨heq.symm ▸ div_nonneg hx h.le, heq⟩

end Speed

section Radiation

/-- Quality uses the available mechanical energy, not the rest mass. -/
noncomputable def quality (ω E P : ℝ) : ℝ := ω * E / P

theorem leadingQuality {ω E Pγ PGW Pother : ℝ} (hω : 0 ≤ ω) (hE : 0 ≤ E)
    (hγ : 0 < Pγ) (hGW : 0 ≤ PGW) (ho : 0 ≤ Pother) :
    quality ω E (Pγ + PGW + Pother) ≤ quality ω E Pγ :=
  div_le_div_of_nonneg_left (mul_nonneg hω hE) hγ (by linarith)

/-- Actual inclusive extra flux is bounded relative to the *nominal* photon power.
The actual photon channel may differ in either direction. -/
theorem totalQualityBounds {ω E Pnom Pactual Pextra ηγ ηextra : ℝ}
    (hω : 0 ≤ ω) (hE : 0 ≤ E) (hp : 0 < Pnom) (hη : 0 ≤ ηγ) (hlt : ηγ < 1)
    (he : 0 ≤ ηextra) (hγ : |Pactual - Pnom| ≤ ηγ * Pnom)
    (hextra : 0 ≤ Pextra) (hcap : Pextra ≤ ηextra * Pnom) :
    0 < Pactual + Pextra ∧
    ω * E / ((1 + ηγ + ηextra) * Pnom) ≤ quality ω E (Pactual + Pextra) ∧
    quality ω E (Pactual + Pextra) ≤ ω * E / ((1 - ηγ) * Pnom) := by
  have hlo := mul_pos (sub_pos.mpr hlt) hp
  have hle : (1 - ηγ) * Pnom ≤ Pactual + Pextra := by linarith [(abs_le.mp hγ).1]
  have hhi : Pactual + Pextra ≤ (1 + ηγ + ηextra) * Pnom := by linarith [(abs_le.mp hγ).2]
  have hpos := hlo.trans_le hle
  have hmax := mul_pos (add_pos_of_pos_of_nonneg (add_pos_of_pos_of_nonneg zero_lt_one hη) he) hp
  exact ⟨hpos, (div_le_div_iff₀ hmax hpos).mpr (mul_le_mul_of_nonneg_left hhi (mul_nonneg hω hE)),
    div_le_div_of_nonneg_left (mul_nonneg hω hE) hlo hle⟩

end Radiation

end Emergence.Stage45StressAnomalySpeed
