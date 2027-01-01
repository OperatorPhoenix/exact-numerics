import Mathlib
import ExactNumerics.DBM.Binary32MonotoneAbstractDomain

/-!
# Relational IEEE-754 `Binary32` Octagon Galois Closure & Infeasibility Witness

Machine-checked (`0 sorry`, standard axioms `[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) extension of `Binary32MonotoneAbstractDomain` from unary difference-bound
edges to relational two-variable octagonal constraints `±x_i ± x_j ≤ bound`:

1. **Symmetric Total Signed-Rank Grid & Dual Floor/Ceiling Galois Adjunction:**
   - `SymmetricRankGrid`, `ceilRank`, `ceilRank_le_iff`, `le_floorRank_iff`.
   - `b32SymmetricRankGrid`: direct instantiation onto `b32Val`, `b32FloorRank`, and
     `b32_galoisConnection` from `ExactNumerics.DBM.Binary32MonotoneAbstractDomain`.
2. **Relational Octagon Tightening & Finite Replay Soundness:**
   - `OctSign`, `OctagonConstraint`, `RankBox`, `tightenLeft`, `tightenLeft_sound`,
     `replayOctagon`, `replayOctagon_sound`, `infeasible_of_replay_empty`.
   - `b32_octagon_finiteWord_infeasible_of_replay_empty`: lifts rank-box emptiness directly to
     nonexistence of native `VerificationKernel.Kernel.Binary32.FiniteWord` solutions.
3. **Concrete 2-Variable Real-Feasible / Native `Binary32`-Infeasible Octagon Witness:**
   - `witness_real_strictly_feasible`: `[1, 1 + 2⁻²³]²` with `2 + (1/4) ulp ≤ x₀ + x₁ ≤ 2 + (3/4) ulp`
     is strictly feasible over `ℝ`.
   - `binary32_octagon_finiteWord_infeasible_witness`: proves **zero** `Binary32.FiniteWord`
     solutions exist via 3-step Galois replay on `b32SymmetricRankGrid`.
   - `outward_float32_octagon_misses_infeasibility`: outward-rounded `binary32` octagons widen
     `2 + (3/4) ulp` to `2 + 2 ulp` (`ulp(2) = 2 ulp(1)`), falsely admitting `(1, 1 + ulp)`.
-/

set_option autoImplicit false

namespace ExactNumerics.DBM.Binary32OctagonGalois

open VerificationKernel.Kernel
open VerificationKernel.Kernel.Binary32
open ExactNumerics.DBM.Binary32MonotoneAbstractDomain

noncomputable section

/-! ## Section 1: Symmetric Total Signed-Rank Grid & Dual Galois Adjunction -/

/-- Abstract signed-rank floating-point grid with an exact floor-rank Galois adjunction. -/
structure SymmetricRankGrid where
  val : ℤ → ℝ
  floorRank : ℝ → ℤ
  galois_floor : GaloisConnection val floorRank
  val_neg : ∀ r : ℤ, val (-r) = -(val r)
  val_strictMono : StrictMono val

/-- Dual ceiling-rank adjoint: least grid rank `r` with `x ≤ val r`. -/
def SymmetricRankGrid.ceilRank (G : SymmetricRankGrid) (x : ℝ) : ℤ :=
  -(G.floorRank (-x))

/-- Exact dual ceiling Galois adjunction: `ceilRank x ≤ r ↔ x ≤ val r`. -/
theorem SymmetricRankGrid.ceilRank_le_iff (G : SymmetricRankGrid) (x : ℝ) (r : ℤ) :
    G.ceilRank x ≤ r ↔ x ≤ G.val r := by
  unfold SymmetricRankGrid.ceilRank
  constructor
  · intro h
    have h1 : -r ≤ G.floorRank (-x) := neg_le.mp h
    have h2 : G.val (-r) ≤ -x := (G.galois_floor (-r) (-x)).mpr h1
    rw [G.val_neg] at h2
    linarith
  · intro h
    have h1 : G.val (-r) ≤ -x := by
      rw [G.val_neg]
      linarith
    have h2 : -r ≤ G.floorRank (-x) := (G.galois_floor (-r) (-x)).mp h1
    exact neg_le.mp h2

/-- Exact floor Galois adjunction: `r ≤ floorRank x ↔ val r ≤ x`. -/
theorem SymmetricRankGrid.le_floorRank_iff (G : SymmetricRankGrid) (r : ℤ) (x : ℝ) :
    r ≤ G.floorRank x ↔ G.val r ≤ x :=
  (G.galois_floor r x).symm

/-- Canonical IEEE-754 `binary32` instantiation of `SymmetricRankGrid`. -/
def b32SymmetricRankGrid : SymmetricRankGrid where
  val := b32Val
  floorRank := b32FloorRank
  galois_floor := b32_galoisConnection
  val_neg := b32Val_neg
  val_strictMono := b32Val_strictMono

/-! ## Section 2: Relational Octagonal Constraints & Exact Galois Tightening -/

/-- Sign coefficient in `{-1, +1}` for octagonal constraints `s_i * x_i + s_j * x_j ≤ bound`. -/
inductive OctSign
  | pos
  | neg
  deriving DecidableEq, Repr

def OctSign.toReal : OctSign → ℝ
  | .pos => 1
  | .neg => -1

/-- A two-variable octagonal constraint `si * x_i + sj * x_j ≤ bound`. -/
structure OctagonConstraint (n : ℕ) where
  i : Fin n
  j : Fin n
  si : OctSign
  sj : OctSign
  bound : ℝ

/-- Real satisfaction of an octagonal constraint. -/
def OctagonConstraint.Satisfies {n : ℕ} (c : OctagonConstraint n) (x : Fin n → ℝ) : Prop :=
  c.si.toReal * x c.i + c.sj.toReal * x c.j ≤ c.bound

/-- Rank box `[lo k, hi k]` over the signed-rank lattice `ℤ^n`. -/
structure RankBox (n : ℕ) where
  lo : Fin n → ℤ
  hi : Fin n → ℤ

def RankBox.Mem {n : ℕ} (B : RankBox n) (r : Fin n → ℤ) : Prop :=
  ∀ k : Fin n, B.lo k ≤ r k ∧ r k ≤ B.hi k

def RankBox.Empty {n : ℕ} (B : RankBox n) : Prop :=
  ∃ k : Fin n, B.hi k < B.lo k

/-- Exact Galois tightening of variable `i` from `si * val(r_i) + sj * val(r_j) ≤ bound`. -/
def tightenLeft (G : SymmetricRankGrid) {n : ℕ}
    (c : OctagonConstraint n) (B : RankBox n) : RankBox n :=
  match c.si, c.sj with
  | .pos, .pos =>
      let newHi := min (B.hi c.i) (G.floorRank (c.bound - G.val (B.lo c.j)))
      { lo := B.lo, hi := Function.update B.hi c.i newHi }
  | .pos, .neg =>
      let newHi := min (B.hi c.i) (G.floorRank (c.bound + G.val (B.hi c.j)))
      { lo := B.lo, hi := Function.update B.hi c.i newHi }
  | .neg, .pos =>
      let newLo := max (B.lo c.i) (G.ceilRank (G.val (B.lo c.j) - c.bound))
      { lo := Function.update B.lo c.i newLo, hi := B.hi }
  | .neg, .neg =>
      let newLo := max (B.lo c.i) (G.ceilRank (-c.bound - G.val (B.hi c.j)))
      { lo := Function.update B.lo c.i newLo, hi := B.hi }

/-- Soundness of exact Galois octagon tightening. -/
theorem tightenLeft_sound (G : SymmetricRankGrid) {n : ℕ}
    (c : OctagonConstraint n) (B : RankBox n) (r : Fin n → ℤ)
    (hB : B.Mem r) (hc : c.Satisfies (fun k => G.val (r k))) :
    (tightenLeft G c B).Mem r := by
  have hj := hB c.j
  have hj_lo : G.val (B.lo c.j) ≤ G.val (r c.j) := G.val_strictMono.monotone hj.1
  have hj_hi : G.val (r c.j) ≤ G.val (B.hi c.j) := G.val_strictMono.monotone hj.2
  cases hsi : c.si <;> cases hsj : c.sj
  · intro k
    simp only [tightenLeft, hsi, hsj]
    refine ⟨(hB k).1, ?_⟩
    by_cases hk : k = c.i
    · rw [hk, Function.update_self]
      refine le_min (hB c.i).2 ?_
      rw [G.le_floorRank_iff]
      simp only [OctagonConstraint.Satisfies, hsi, hsj, OctSign.toReal, one_mul] at hc
      linarith
    · rw [Function.update_of_ne hk]
      exact (hB k).2
  · intro k
    simp only [tightenLeft, hsi, hsj]
    refine ⟨(hB k).1, ?_⟩
    by_cases hk : k = c.i
    · rw [hk, Function.update_self]
      refine le_min (hB c.i).2 ?_
      rw [G.le_floorRank_iff]
      simp only [OctagonConstraint.Satisfies, hsi, hsj, OctSign.toReal, one_mul, neg_mul] at hc
      linarith
    · rw [Function.update_of_ne hk]
      exact (hB k).2
  · intro k
    simp only [tightenLeft, hsi, hsj]
    refine ⟨?_, (hB k).2⟩
    by_cases hk : k = c.i
    · rw [hk, Function.update_self]
      refine max_le (hB c.i).1 ?_
      rw [G.ceilRank_le_iff]
      simp only [OctagonConstraint.Satisfies, hsi, hsj, OctSign.toReal, one_mul, neg_mul] at hc
      linarith
    · rw [Function.update_of_ne hk]
      exact (hB k).1
  · intro k
    simp only [tightenLeft, hsi, hsj]
    refine ⟨?_, (hB k).2⟩
    by_cases hk : k = c.i
    · rw [hk, Function.update_self]
      refine max_le (hB c.i).1 ?_
      rw [G.ceilRank_le_iff]
      simp only [OctagonConstraint.Satisfies, hsi, hsj, OctSign.toReal, neg_mul, one_mul] at hc
      linarith
    · rw [Function.update_of_ne hk]
      exact (hB k).1

/-- Iterated replay of a finite list of octagonal tightening steps. -/
def replayOctagon (G : SymmetricRankGrid) {n : ℕ}
    (steps : List (OctagonConstraint n)) (B : RankBox n) : RankBox n :=
  steps.foldl (fun acc c => tightenLeft G c acc) B

/-- Soundness of finite octagon replay. -/
theorem replayOctagon_sound (G : SymmetricRankGrid) {n : ℕ}
    (sys : List (OctagonConstraint n)) (B : RankBox n) (r : Fin n → ℤ)
    (hB : B.Mem r) (hsys : ∀ c ∈ sys, c.Satisfies (fun k => G.val (r k))) :
    (replayOctagon G sys B).Mem r := by
  induction sys generalizing B with
  | nil => exact hB
  | cons c cs ih =>
      simp only [replayOctagon, List.foldl_cons]
      apply ih
      · exact tightenLeft_sound G c B r hB (hsys c List.mem_cons_self)
      · intro c' hc'
        exact hsys c' (List.mem_cons_of_mem _ hc')

/-- Infeasibility certificate: an empty replayed box rules out all grid solutions in `B`. -/
theorem infeasible_of_replay_empty (G : SymmetricRankGrid) {n : ℕ}
    (sys : List (OctagonConstraint n)) (B : RankBox n)
    (hempty : (replayOctagon G sys B).Empty) :
    ¬ ∃ r : Fin n → ℤ, B.Mem r ∧ ∀ c ∈ sys, c.Satisfies (fun k => G.val (r k)) := by
  rintro ⟨r, hB, hsys⟩
  have hmem := replayOctagon_sound G sys B r hB hsys
  rcases hempty with ⟨k, hk⟩
  have ⟨hlo, hhi⟩ := hmem k
  omega

/-- Native IEEE-754 `Binary32.FiniteWord` feasibility of an octagonal system inside `[loW, hiW]`. -/
def B32OctagonFiniteWordFeasible {n : ℕ}
    (sys : List (OctagonConstraint n)) (loW hiW : Fin n → FiniteWord)
    (w : Fin n → FiniteWord) : Prop :=
  (∀ k : Fin n, Binary32.realValue (loW k) ≤ Binary32.realValue (w k) ∧
    Binary32.realValue (w k) ≤ Binary32.realValue (hiW k)) ∧
  (∀ c ∈ sys, c.Satisfies (fun k => Binary32.realValue (w k)))

/-- Native `Binary32.FiniteWord` octagon infeasibility certificate from rank-box replay. -/
theorem b32_octagon_finiteWord_infeasible_of_replay_empty {n : ℕ}
    (sys : List (OctagonConstraint n)) (loW hiW : Fin n → FiniteWord)
    (hempty : (replayOctagon b32SymmetricRankGrid sys
      { lo := fun k => signedRank (loW k), hi := fun k => signedRank (hiW k) }).Empty) :
    ¬ ∃ w : Fin n → FiniteWord, B32OctagonFiniteWordFeasible sys loW hiW w := by
  rintro ⟨w, hbox, hsys⟩
  apply infeasible_of_replay_empty b32SymmetricRankGrid sys
    { lo := fun k => signedRank (loW k), hi := fun k => signedRank (hiW k) } hempty
  refine ⟨fun k => signedRank (w k), ?_, ?_⟩
  · intro k
    have hlo : b32Val (signedRank (loW k)) ≤ b32Val (signedRank (w k)) := by
      rw [b32Val_signedRank_eq_realValue, b32Val_signedRank_eq_realValue]
      exact (hbox k).1
    have hhi : b32Val (signedRank (w k)) ≤ b32Val (signedRank (hiW k)) := by
      rw [b32Val_signedRank_eq_realValue, b32Val_signedRank_eq_realValue]
      exact (hbox k).2
    exact ⟨b32Val_strictMono.le_iff_le.mp hlo, b32Val_strictMono.le_iff_le.mp hhi⟩
  · intro c hc
    have heq : (fun k => b32SymmetricRankGrid.val (signedRank (w k))) =
        (fun k => Binary32.realValue (w k)) := by
      funext k
      exact b32Val_signedRank_eq_realValue (w k)
    rw [heq]
    exact hsys c hc

/-! ## Section 3: Concrete Real-Feasible / Native `Binary32`-Infeasible Octagon Witness -/

def ulp23 : ℝ := (2 : ℝ) ^ (-23 : ℤ)

def witnessOctHi : OctagonConstraint 2 :=
  { i := 0, j := 1, si := .pos, sj := .pos, bound := 2 + (3 / 4 : ℝ) * ulp23 }

def witnessOctLo : OctagonConstraint 2 :=
  { i := 0, j := 1, si := .neg, sj := .neg, bound := -(2 + (1 / 4 : ℝ) * ulp23) }

def witnessOctHiSwap : OctagonConstraint 2 :=
  { i := 1, j := 0, si := .pos, sj := .pos, bound := 2 + (3 / 4 : ℝ) * ulp23 }

/-- Strictly feasible over `ℝ` inside `[1, 1 + ulp23]²`. -/
theorem witness_real_strictly_feasible :
    ∃ x : Fin 2 → ℝ,
      (∀ k, 1 ≤ x k ∧ x k ≤ 1 + ulp23) ∧
      witnessOctHi.Satisfies x ∧
      witnessOctLo.Satisfies x := by
  refine ⟨fun _ => 1 + (1 / 4 : ℝ) * ulp23, ?_, ?_, ?_⟩
  · intro k
    have hulp : (0 : ℝ) < ulp23 := by unfold ulp23; positivity
    constructor <;> linarith
  · simp only [witnessOctHi, OctagonConstraint.Satisfies, OctSign.toReal, one_mul]
    have hulp : (0 : ℝ) < ulp23 := by unfold ulp23; positivity
    linarith
  · simp only [witnessOctLo, OctagonConstraint.Satisfies, OctSign.toReal, neg_mul, one_mul]
    have hulp : (0 : ℝ) < ulp23 := by unfold ulp23; positivity
    linarith

/-- Grid infeasibility via 3-step exact Galois octagon replay for any `SymmetricRankGrid`
    with consecutive ticks `r1 ↦ 1` and `r1 + 1 ↦ 1 + ulp23`. -/
theorem witness_grid_infeasible_via_galois
    (G : SymmetricRankGrid) (r1 : ℤ)
    (h1 : G.val r1 = 1)
    (h2 : G.val (r1 + 1) = 1 + ulp23) :
    let B : RankBox 2 := { lo := fun _ => r1, hi := fun _ => r1 + 1 }
    (replayOctagon G [witnessOctHi, witnessOctHiSwap, witnessOctLo] B).Empty := by
  intro B
  have hulp : (0 : ℝ) < ulp23 := by unfold ulp23; positivity
  have hfloor : G.floorRank (1 + (3 / 4 : ℝ) * ulp23) = r1 := by
    apply le_antisymm
    · by_contra hgt
      push Not at hgt
      have hge : r1 + 1 ≤ G.floorRank (1 + (3 / 4 : ℝ) * ulp23) := by omega
      have hv : G.val (r1 + 1) ≤ 1 + (3 / 4 : ℝ) * ulp23 := (G.le_floorRank_iff _ _).mp hge
      rw [h2] at hv
      linarith
    · rw [G.le_floorRank_iff, h1]
      linarith
  have hceil : G.ceilRank (1 + (1 / 4 : ℝ) * ulp23) = r1 + 1 := by
    apply le_antisymm
    · rw [G.ceilRank_le_iff, h2]
      linarith
    · by_contra hlt
      push Not at hlt
      have hle : G.ceilRank (1 + (1 / 4 : ℝ) * ulp23) ≤ r1 := by omega
      have hv : 1 + (1 / 4 : ℝ) * ulp23 ≤ G.val r1 := (G.ceilRank_le_iff _ _).mp hle
      rw [h1] at hv
      linarith
  refine ⟨0, ?_⟩
  simp only [replayOctagon, List.foldl_cons, List.foldl_nil, tightenLeft,
    witnessOctHi, witnessOctHiSwap, witnessOctLo, B, Function.update_self,
    Function.update_of_ne (by decide : (1 : Fin 2) ≠ 0),
    Function.update_of_ne (by decide : (0 : Fin 2) ≠ 1), h1]
  have heq1 : (2 : ℝ) + (3 / 4 : ℝ) * ulp23 - 1 = 1 + (3 / 4 : ℝ) * ulp23 := by ring
  rw [heq1, hfloor, min_eq_right (by omega : r1 ≤ r1 + 1), h1]
  have heq2 : -(-(2 + (1 / 4 : ℝ) * ulp23)) - 1 = 1 + (1 / 4 : ℝ) * ulp23 := by ring
  rw [heq2, hceil, max_eq_right (by omega : r1 ≤ r1 + 1)]
  omega

/-- Concrete native IEEE-754 `Binary32.FiniteWord` witness: zero `FiniteWord` solutions exist
    in `[1.0, 1.0 + 2⁻²³]²` for `2 + (1/4) ulp ≤ x₀ + x₁ ≤ 2 + (3/4) ulp`. -/
theorem binary32_octagon_finiteWord_infeasible_witness :
    ¬ ∃ w : Fin 2 → FiniteWord,
      B32OctagonFiniteWordFeasible [witnessOctHi, witnessOctHiSwap, witnessOctLo]
        (fun _ => oneFiniteWord) (fun _ => oneNextFiniteWord) w := by
  apply b32_octagon_finiteWord_infeasible_of_replay_empty
  have hsr1 : (fun _ : Fin 2 => signedRank oneFiniteWord) = (fun _ => oneRank) := by
    funext _; rfl
  have hsr2 : (fun _ : Fin 2 => signedRank oneNextFiniteWord) = (fun _ => oneRank + 1) := by
    funext _
    rw [← oneNextRank_eq_succ]
    rfl
  rw [hsr1, hsr2]
  have hv2 : b32SymmetricRankGrid.val (oneRank + 1) = 1 + ulp23 := by
    change b32Val (oneRank + 1) = 1 + (2 : ℝ) ^ (-23 : ℤ)
    rw [← oneNextRank_eq_succ]
    exact b32Val_oneNextRank
  exact witness_grid_infeasible_via_galois b32SymmetricRankGrid oneRank b32Val_oneRank hv2

/-- Outward-rounded `binary32` octagons miss infeasibility because `ulp(2) = 2 * ulp(1)`,
    widening `2 + (3/4) ulp23` to `2 + 2 * ulp23`, which admits `(1, 1 + ulp23)`. -/
theorem outward_float32_octagon_misses_infeasibility :
    let outLo : ℝ := 2
    let outHi : ℝ := 2 + 2 * ulp23
    outLo ≤ 1 + (1 + ulp23) ∧ 1 + (1 + ulp23) ≤ outHi := by
  have hulp : (0 : ℝ) < ulp23 := by unfold ulp23; positivity
  constructor <;> linarith

end

end ExactNumerics.DBM.Binary32OctagonGalois
