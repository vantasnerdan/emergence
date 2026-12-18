module

public import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
public import Mathlib.LinearAlgebra.Matrix.Rank
public import Mathlib.LinearAlgebra.Matrix.Notation
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

@[expose] public section

/-!
# P265: embedding obstruction and conditional bimetric algebra

The ten columns are the actual forms v_A v_Aᵀ for e_μ and e_μ+e_ν.
The Lorentz theorem uses finite Euclidean (positive-normal-metric) sums, genuine
Lorentz boosts, and the flat-ambient Gauss equation. It does not assume that the
forms already vanish on the null cone. The vacuum/Hessian results are algebra
and calculus of the stated conditional EFT, not a proof of the nonlinear HR
constraint theorem, microscopic induction, or stability on every background.
-/
noncomputable section
namespace Emergence.BimetricEmbedding

open scoped BigOperators

 def coordinatePairs : Fin 6 → Fin 4 × Fin 4 :=
    ![(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]

 abbrev Ten := Fin 4 ⊕ Fin 6

 def covector : Ten → Fin 4 → ℝ
    | Sum.inl i, j => if i = j then 1 else 0
    | Sum.inr p, j => (if (coordinatePairs p).1 = j then 1 else 0) +
        (if (coordinatePairs p).2 = j then 1 else 0)

 def componentPair : Ten → Fin 4 × Fin 4
    | Sum.inl i => (i, i)
    | Sum.inr p => coordinatePairs p

 def tenFormMatrix : Matrix Ten Ten ℝ := fun row col =>
    covector col (componentPair row).1 * covector col (componentPair row).2

 def pairIncidence : Matrix (Fin 4) (Fin 6) ℝ := fun i p =>
    (if (coordinatePairs p).1 = i then 1 else 0) +
    (if (coordinatePairs p).2 = i then 1 else 0)

 theorem ten_forms_block : tenFormMatrix = Matrix.fromBlocks 1 pairIncidence 0 1 := by
  ext i j
  rcases i with i | i <;> rcases j with j | j
  all_goals fin_cases i <;> fin_cases j <;>
    norm_num [tenFormMatrix, covector, componentPair, coordinatePairs, pairIncidence,
      Matrix.fromBlocks, Matrix.one_apply]

 theorem ten_form_determinant : tenFormMatrix.det = 1 := by
  rw [ten_forms_block, Matrix.det_fromBlocks_zero₂₁]
  simp

 theorem ten_form_rank : Matrix.rank tenFormMatrix = 10 := by
  rw [Matrix.rank_of_det_ne_zero (by rw [ten_form_determinant]; norm_num)]
  norm_num [Ten, Fintype.card_sum]

 /-- Symmetric four-dimensional covariant form, in diagonal/off-diagonal order. -/
 @[ext] structure Form where
  d0 : ℝ
  d1 : ℝ
  d2 : ℝ
  d3 : ℝ
  a01 : ℝ
  a02 : ℝ
  a03 : ℝ
  a12 : ℝ
  a13 : ℝ
  a23 : ℝ
  deriving DecidableEq

 @[ext] structure Vector where
  t : ℝ
  x : ℝ
  y : ℝ
  z : ℝ

 def normSq (v : Vector) : ℝ := -v.t ^ 2 + v.x ^ 2 + v.y ^ 2 + v.z ^ 2
 def scale (lam : ℝ) (v : Vector) : Vector := ⟨lam*v.t, lam*v.x, lam*v.y, lam*v.z⟩
 def evaluate (B : Form) (v : Vector) : ℝ :=
    B.d0*v.t^2 + B.d1*v.x^2 + B.d2*v.y^2 + B.d3*v.z^2 +
      2*(B.a01*v.t*v.x + B.a02*v.t*v.y + B.a03*v.t*v.z +
        B.a12*v.x*v.y + B.a13*v.x*v.z + B.a23*v.y*v.z)
 def etaForm (c : ℝ) : Form := ⟨-c, c, c, c, 0, 0, 0, 0, 0, 0⟩

 theorem evaluate_scale (B : Form) (v : Vector) (lam : ℝ) :
    evaluate B (scale lam v) = lam^2 * evaluate B v := by
  unfold evaluate scale
  ring

 /-- Rapidity log 2 boost in a unit spatial direction: cosh=5/4, sinh=3/4. -/
 def boost (nx ny nz : ℝ) (v : Vector) : Vector :=
    let d := nx*v.x + ny*v.y + nz*v.z
    let a := d/4 + 3*v.t/4
    ⟨5*v.t/4 + 3*d/4, v.x+a*nx, v.y+a*ny, v.z+a*nz⟩

 theorem boost_is_lorentz (nx ny nz : ℝ) (hn : nx^2+ny^2+nz^2=1) (v : Vector) :
    normSq (boost nx ny nz v) = normSq v := by
  unfold normSq boost
  dsimp
  linear_combination ((nx*v.x+ny*v.y+nz*v.z)/4+3*v.t/4)^2 * hn

 theorem boost_null_direction (nx ny nz t : ℝ) (hn : nx^2+ny^2+nz^2=1) :
    boost nx ny nz ⟨t,t*nx,t*ny,t*nz⟩ = scale 2 ⟨t,t*nx,t*ny,t*nz⟩ := by
  have hd : nx*(t*nx)+ny*(t*ny)+nz*(t*nz)=t := by
    linear_combination t * hn
  ext <;> simp [boost, scale, hd] <;> ring

 def gram {n : ℕ} (b : Fin n → Form) (v : Vector) : ℝ :=
    ∑ i, (evaluate (b i) v)^2

 theorem gram_scale {n : ℕ} (b : Fin n → Form) (v : Vector) (lam : ℝ) :
    gram b (scale lam v) = lam^4 * gram b v := by
  unfold gram
  simp_rw [evaluate_scale, mul_pow, ← pow_mul, show (2:ℕ)*2=4 by decide]
  rw [Finset.mul_sum]

 /-- Physical Lorentz invariance of the extrinsic Gram tensor, allowing normal
 rotations. Only the explicit boosts used in the proof are required. -/
 def LorentzInvariantGram {n : ℕ} (b : Fin n → Form) : Prop :=
    ∀ nx ny nz : ℝ, nx^2+ny^2+nz^2=1 → ∀ v : Vector,
      gram b (boost nx ny nz v) = gram b v

 theorem gram_vanishes_null {n : ℕ} (b : Fin n → Form)
    (hLorentz : LorentzInvariantGram b) (v : Vector) (hv : normSq v=0) : gram b v=0 := by
  unfold normSq at hv
  by_cases ht : v.t=0
  · have hx : v.x=0 := by
      have hy := sq_nonneg v.y
      have hz := sq_nonneg v.z
      simp [ht] at hv
      nlinarith [sq_nonneg v.x]
    have hy : v.y=0 := by
      simp [ht, hx] at hv
      nlinarith [sq_nonneg v.y, sq_nonneg v.z]
    have hz : v.z=0 := by simpa [normSq, ht, hx, hy, sq_eq_zero_iff] using hv
    simp [gram, evaluate, ht, hx, hy, hz]
  · have hn : (v.x/v.t)^2+(v.y/v.t)^2+(v.z/v.t)^2=1 := by
      field_simp
      nlinarith [hv]
    have he : (⟨v.t,v.t*(v.x/v.t),v.t*(v.y/v.t),v.t*(v.z/v.t)⟩ : Vector)=v := by
      ext <;> dsimp <;> field_simp
    have hs := boost_null_direction (v.x/v.t) (v.y/v.t) (v.z/v.t) v.t hn
    rw [he] at hs
    have h := hLorentz (v.x/v.t) (v.y/v.t) (v.z/v.t) hn v
    rw [hs, gram_scale] at h
    norm_num at h
    linarith

 theorem each_form_vanishes_null {n : ℕ} (b : Fin n → Form)
    (hLorentz : LorentzInvariantGram b) (i : Fin n) (v : Vector) (hv : normSq v=0) :
    evaluate (b i) v=0 := by
  have hz := gram_vanishes_null b hLorentz v hv
  have hle : (evaluate (b i) v)^2 ≤ gram b v :=
    Finset.single_le_sum (fun j _ => sq_nonneg (evaluate (b j) v)) (Finset.mem_univ i)
  nlinarith [sq_nonneg (evaluate (b i) v)]

 /-- The null-cone rigidity is derived from actual null test vectors, not assumed. -/
 theorem null_cone_form_is_metric (B : Form)
    (h : ∀ v : Vector, normSq v=0 → evaluate B v=0) : B=etaForm (-B.d0) := by
  have h1 := h ⟨1,1,0,0⟩ (by norm_num [normSq])
  have h2 := h ⟨1,-1,0,0⟩ (by norm_num [normSq])
  have h3 := h ⟨1,0,1,0⟩ (by norm_num [normSq])
  have h4 := h ⟨1,0,-1,0⟩ (by norm_num [normSq])
  have h5 := h ⟨1,0,0,1⟩ (by norm_num [normSq])
  have h6 := h ⟨1,0,0,-1⟩ (by norm_num [normSq])
  have h7 := h ⟨5,3,4,0⟩ (by norm_num [normSq])
  have h8 := h ⟨5,3,0,4⟩ (by norm_num [normSq])
  have h9 := h ⟨5,0,3,4⟩ (by norm_num [normSq])
  dsimp [evaluate] at h1 h2 h3 h4 h5 h6 h7 h8 h9
  ext <;> dsimp [etaForm] <;> linarith

 theorem lorentz_form_is_metric {n : ℕ} (b : Fin n → Form)
    (hLorentz : LorentzInvariantGram b) (i : Fin n) : b i=etaForm (-(b i).d0) :=
  null_cone_form_is_metric (b i) (each_form_vanishes_null b hLorentz i)

 /-- Flat ambient Gauss (0101 component) and intrinsically flat geometry.
 Positive normal metric is encoded by the plus-sign sum over finite normals. -/
 theorem flat_lorentz_no_go {n : ℕ} (b : Fin n → Form)
    (hLorentz : LorentzInvariantGram b)
    (hGauss : ∑ i, ((b i).d0*(b i).d1-(b i).a01^2)=0) :
    ∀ i, b i=etaForm 0 := by
  have hm := lorentz_form_is_metric b hLorentz
  have hsum : ∑ i, (b i).d0^2=0 := by
    have he : (∑ i, ((b i).d0*(b i).d1-(b i).a01^2)) = -∑ i, (b i).d0^2 := by
      rw [← Finset.sum_neg_distrib]
      apply Finset.sum_congr rfl
      intro i _
      have hd := congrArg Form.d1 (hm i)
      have ha := congrArg Form.a01 (hm i)
      simp only [etaForm] at hd ha
      rw [hd, ha]
      ring
    linarith
  intro i
  have hle : (b i).d0^2 ≤ ∑ j, (b j).d0^2 :=
    Finset.single_le_sum (fun j _ => sq_nonneg (b j).d0) (Finset.mem_univ i)
  have hz : (b i).d0=0 := by nlinarith [sq_nonneg (b i).d0]
  rw [hm i, hz, neg_zero]

 /-- General HR proportional-vacuum equations in g-curvature units. The second
 vacuum coefficient beta4 is retained, and its matter load is c² rho_f. -/
 def hrGTadpole (U Mg2 rg c beta0 beta1 beta2 beta3 : ℝ) : ℝ :=
    (rg+U*(beta0+3*c*beta1+3*c^2*beta2+c^3*beta3))/Mg2
 def hrFTadpole (U Mf2 rf c beta1 beta2 beta3 beta4 : ℝ) : ℝ :=
    (c^2*rf+U*(c^2*beta4+3*c*beta3+3*beta2+beta1/c))/Mf2

 /-- Both normalized beta₂-family tadpoles; q denotes c², M2 denotes M². -/
 def gTadpole (u M2 rg q : ℝ) : ℝ := (rg+3*u*(q-1))/M2
 def fTadpole (u M2 rf q : ℝ) : ℝ := (rf*q+3*u*(1-q))/M2
 def branchRatio (u rg rf : ℝ) : ℝ := (6*u-rg)/(6*u-rf)
 def branchLambda (u M2 rg rf : ℝ) : ℝ :=
    (3*u*(rg+rf)-rg*rf)/(M2*(6*u-rf))
 def fpMassSq (u M2 q : ℝ) : ℝ := 2*u*(1+q)/M2

 /-- Derivation of both reduced tadpoles from beta0=beta4=-3 beta2,
 beta1=beta3=0, with u=U beta2 and equal Planck coefficients. -/
 theorem beta2_tadpole_specialization (U beta2 M2 rg rf c : ℝ) :
    hrGTadpole U M2 rg c (-3*beta2) 0 beta2 0 =
      gTadpole (U*beta2) M2 rg (c^2) ∧
    hrFTadpole U M2 rf c 0 beta2 0 (-3*beta2) =
      fTadpole (U*beta2) M2 rf (c^2) := by
  unfold hrGTadpole hrFTadpole gTadpole fTadpole
  constructor <;> congr 1 <;> ring

 /-- The reduced mass is obtained from UB(1/a+1/b), not fitted independently. -/
 theorem beta2_mass_specialization (U beta2 M2 c : ℝ) (hM : M2≠0) (hc : c≠0) :
    U*(c*0+2*c^2*beta2+c^3*0)*(1/M2+1/(c^2*M2)) =
      fpMassSq (U*beta2) M2 (c^2) := by
  unfold fpMassSq
  field_simp
  ring

 theorem both_vacuum_tadpoles (u M2 rg rf : ℝ) (hM : M2≠0) (hf : 6*u-rf≠0) :
    gTadpole u M2 rg (branchRatio u rg rf)=branchLambda u M2 rg rf ∧
    fTadpole u M2 rf (branchRatio u rg rf)=branchLambda u M2 rg rf := by
  have hq : branchRatio u rg rf * (6*u-rf)=6*u-rg := by
    exact div_mul_cancel₀ (6*u-rg) hf
  unfold gTadpole fTadpole branchLambda
  constructor
  · apply (div_eq_div_iff hM (mul_ne_zero hM hf)).2
    linear_combination 3*u*M2 * hq
  · apply (div_eq_div_iff hM (mul_ne_zero hM hf)).2
    linear_combination (rf-3*u)*M2 * hq

 theorem tadpoles_determine_ratio (u M2 rg rf q : ℝ)
    (hM : M2≠0) (hf : 6*u-rf≠0)
    (h : gTadpole u M2 rg q=fTadpole u M2 rf q) : q=branchRatio u rg rf := by
  unfold gTadpole fTadpole at h
  have he : rg+3*u*(q-1)=rf*q+3*u*(1-q) := (div_left_inj₀ hM).mp h
  unfold branchRatio
  apply (eq_div_iff hf).2
  linarith

 theorem exact_higuchi_gap (u M2 rg rf : ℝ) (hM : M2≠0) (hf : 6*u-rf≠0) :
    fpMassSq u M2 (branchRatio u rg rf)-2*branchLambda u M2 rg rf/3 =
      2*(6*u-rg)/(3*M2) := by
  rw [← (both_vacuum_tadpoles u M2 rg rf hM hf).1]
  unfold fpMassSq gTadpole
  field_simp [hM]
  ring

 theorem healthy_branch_domain (u M2 rg rf : ℝ) (_hu : 0<u) (hM : 0<M2)
    (hg : 0≤rg) (hgb : rg<6*u) (hf : 0≤rf) (hfb : rf<6*u) :
    0<branchRatio u rg rf ∧ 0≤branchLambda u M2 rg rf ∧
      0<fpMassSq u M2 (branchRatio u rg rf)-2*branchLambda u M2 rg rf/3 := by
  have hdn : 0<6*u-rf := by linarith
  have hnum : 0<6*u-rg := by linarith
  have hq : 0<branchRatio u rg rf := div_pos hnum hdn
  have hl : 0≤3*u*(rg+rf)-rg*rf := by
    nlinarith [mul_nonneg hg (le_of_lt hdn), mul_nonneg hf (le_of_lt hnum)]
  refine ⟨hq, div_nonneg hl (le_of_lt (mul_pos hM hdn)), ?_⟩
  rw [exact_higuchi_gap u M2 rg rf (ne_of_gt hM) (ne_of_gt hdn)]
  positivity

 /-- The excluded 0/0 line is handled by the unsimplified tadpoles. -/
 theorem degenerate_line (u M2 q : ℝ) :
    gTadpole u M2 (6*u) q=3*u*(1+q)/M2 ∧
    fTadpole u M2 (6*u) q=3*u*(1+q)/M2 ∧
    fpMassSq u M2 q-2*(3*u*(1+q)/M2)/3=0 := by
  unfold gTadpole fTadpole fpMassSq
  constructor
  · congr 1; ring
  constructor
  · congr 1; ring
  · ring

 def doubleCoupledLagrangian (N L velocity : ℝ) : ℝ :=
    (1/N+1/L)*velocity^2/2
 def doubleCoupledMomentum (N L velocity : ℝ) : ℝ :=
    (1/N+1/L)*velocity

 def doubleCoupledHamiltonian (N p L : ℝ) : ℝ := p^2*N*L/(2*(N+L))
 def doubleCoupledGradient (N p L : ℝ) : ℝ := p^2*N^2/(2*(N+L)^2)
 def cubicLockingPotential (ν c N L : ℝ) : ℝ := ν*N*(L/N-c)^3
 def cubicLockingGradient (ν c N L : ℝ) : ℝ := 3*ν*(L/N-c)^2

 /-- The Hessian below belongs to the Legendre transform of the same scalar
 minimally coupled to both lapse metrics. No Hamiltonian is inserted by fiat. -/
 theorem double_coupled_momentum (N L velocity : ℝ) :
    deriv (doubleCoupledLagrangian N L) velocity =
      doubleCoupledMomentum N L velocity := by
  have hd := (((hasDerivAt_id velocity).pow 2).const_mul (1/N+1/L)).div_const 2
  have hp : HasDerivAt (doubleCoupledLagrangian N L)
      (doubleCoupledMomentum N L velocity) velocity := by
    convert hd using 1
    · rfl
    · dsimp [doubleCoupledMomentum]
      ring
  exact hp.deriv

 theorem double_coupled_legendre (N L p : ℝ) (hN : N≠0) (hL : L≠0) (hs : N+L≠0) :
    doubleCoupledMomentum N L (p*N*L/(N+L))=p ∧
    p*(p*N*L/(N+L))-doubleCoupledLagrangian N L (p*N*L/(N+L)) =
      doubleCoupledHamiltonian N p L := by
  unfold doubleCoupledMomentum doubleCoupledLagrangian doubleCoupledHamiltonian
  constructor <;> field_simp <;> ring

 theorem double_coupled_derivative (N p L : ℝ) (h : N+L≠0) :
    HasDerivAt (doubleCoupledHamiltonian N p) (doubleCoupledGradient N p L) L := by
  have hsum : HasDerivAt (fun x : ℝ => N+x) 1 L := by
    simpa using! (hasDerivAt_id L).const_add N
  convert (((hasDerivAt_id L).const_mul (p^2*N)).div
    (hsum.const_mul 2) (mul_ne_zero (by norm_num) h)) using 1
  · funext x
    simp [doubleCoupledHamiltonian]
  · simp [doubleCoupledGradient]
    field_simp [h]
    ring

 theorem double_coupled_gradient_derivative (N p L : ℝ) (h : N+L≠0) :
    HasDerivAt (doubleCoupledGradient N p) (-p^2*N^2/(N+L)^3) L := by
  have hsum : HasDerivAt (fun x : ℝ => N+x) 1 L := by
    simpa using! (hasDerivAt_id L).const_add N
  convert ((hasDerivAt_const L (p^2*N^2)).div
    ((hsum.pow 2).const_mul 2)
      (mul_ne_zero (by norm_num) (pow_ne_zero 2 h))) using 1
  · funext x
    simp [doubleCoupledGradient]
  · simp
    field_simp [h]

 theorem double_coupled_lapse_hessian (N p L : ℝ) (h : N+L≠0) :
    deriv (deriv (doubleCoupledHamiltonian N p)) L = -p^2*N^2/(N+L)^3 := by
  have he : deriv (doubleCoupledHamiltonian N p) =ᶠ[nhds L] doubleCoupledGradient N p := by
    filter_upwards [((continuous_const.add continuous_id).continuousAt.eventually_ne h)] with x hx
    exact (double_coupled_derivative N p x hx).deriv
  rw [he.deriv_eq]
  exact (double_coupled_gradient_derivative N p L h).deriv

 theorem double_coupled_hessian_negative (N p L : ℝ) (hN : 0<N) (hL : 0<L) (hp : p≠0) :
    deriv (deriv (doubleCoupledHamiltonian N p)) L < 0 := by
  rw [double_coupled_lapse_hessian N p L (ne_of_gt (add_pos hN hL))]
  have hpos : 0<p^2*N^2/(N+L)^3 := by positivity
  simpa only [neg_mul, neg_div] using (neg_neg_of_pos hpos)

 theorem cubic_locking_derivative (ν c N L : ℝ) (hN : N≠0) :
    HasDerivAt (cubicLockingPotential ν c N) (cubicLockingGradient ν c N L) L := by
  have hbase : HasDerivAt (fun x : ℝ => x/N-c) (1/N) L := by
    simpa using! ((hasDerivAt_id L).div_const N).sub_const c
  convert (hbase.pow 3).const_mul (ν*N) using 1
  · rfl
  · simp [cubicLockingGradient]
    field_simp

 theorem cubic_locking_gradient_derivative (ν c N L : ℝ) (hN : N≠0) :
    HasDerivAt (cubicLockingGradient ν c N) (6*ν*(L-c*N)/N^2) L := by
  have hbase : HasDerivAt (fun x : ℝ => x/N-c) (1/N) L := by
    simpa using! ((hasDerivAt_id L).div_const N).sub_const c
  convert (hbase.pow 2).const_mul (3*ν) using 1
  · rfl
  · simp
    field_simp
    ring

 theorem cubic_locking_lapse_hessian (ν c N L : ℝ) (hN : N≠0) :
    deriv (deriv (cubicLockingPotential ν c N)) L=6*ν*(L-c*N)/N^2 := by
  have he : deriv (cubicLockingPotential ν c N)=cubicLockingGradient ν c N := by
    funext x
    exact (cubic_locking_derivative ν c N x hN).deriv
  rw [he]
  exact (cubic_locking_gradient_derivative ν c N L hN).deriv

 /-- The mutant has no background tadpole or quadratic lapse term, while its
 off-background Hessian is nonzero in the next theorem. -/
 theorem cubic_locking_preserves_background_jet (ν c N : ℝ) (hN : N≠0) :
    cubicLockingPotential ν c N (c*N)=0 ∧
    deriv (cubicLockingPotential ν c N) (c*N)=0 ∧
    deriv (deriv (cubicLockingPotential ν c N)) (c*N)=0 := by
  constructor
  · simp [cubicLockingPotential, hN]
  constructor
  · rw [(cubic_locking_derivative ν c N (c*N) hN).deriv]
    simp [cubicLockingGradient, hN]
  · rw [cubic_locking_lapse_hessian ν c N (c*N) hN]
    simp

 theorem cubic_locking_hessian_nonzero (ν c N L : ℝ)
    (hν : ν≠0) (hN : N≠0) (hoff : L≠c*N) :
    deriv (deriv (cubicLockingPotential ν c N)) L≠0 := by
  rw [cubic_locking_lapse_hessian ν c N L hN]
  exact div_ne_zero (mul_ne_zero (mul_ne_zero (by norm_num) hν) (sub_ne_zero.mpr hoff))
    (pow_ne_zero 2 hN)

end Emergence.BimetricEmbedding
