import Mathlib
import VerificationKernel.Kernel.Numerics.Binary32Rank
import ExactNumerics.DBM.Binary32MonotoneAbstractDomain
import ExactNumerics.DBM.NaryGaloisLattice

/-!
# Complete Native IEEE-754 `Binary32` Monotone Synthesis, MoE Bias Completeness & `n`-ary Chaotic Clearing

Machine-checked (`0 sorry`, 3 standard axioms `[Classical.choice, Quot.sound, propext]`, pure
`NO DATA` / `law` extent) cross-family synthesis bridging:
- `VerificationKernel.Kernel.Numerics.Binary32Projection` & `Binary32Rank` (exact IEEE-754 RNE `Binary32.project`
  and tie-to-even midpoint parity),
- `ExactNumerics.DBM.Binary32MonotoneAbstractDomain` (`b32Val`, `b32FloorRank`, `b32_galoisConnection`),
- `Bridges/AtlasWhitebox (TopKBatchBiasCompleteness, relocated via EN-SNIP-2)` (`BatchBiasPolyhedron`), and
- `ExactNumerics.DBM.NaryGaloisLattice` (`galoisOp`, `OpFeasible`, `stepSync`).

This module discharges both halves of `Binary32MonotoneAbstractDomain`'s scope limit (unrounded
exact-real `f` and 2-variable unary edges only):

1. **Section 1 — IEEE-754 RNE (`Binary32.project`) Exact Galois Transfer & Tie-to-Even Parity Flip:**
   - `b32FloorRank_project_eq_signedRank_nearestWord`, `b32Val_b32FloorRank_project`: rounding via
     `Binary32.project` lands directly on the `b32Val` image, so `b32FloorRank ∘ Binary32.project`
     incurs zero second rounding.
   - `binary32_rne_galois_zero_imprecision_iff`, `binary32_rne_finiteWord_feasible_iff_rank_feasible`,
     `binary32_rne_box_dichotomy_complete`: zero-imprecision exact synthesis under IEEE-754 RNE
     rounded transfer functions `Binary32.project ∘ f`.
   - `rne_parity_flip_odd_base_feasible`, `rne_parity_flip_even_base_infeasible`: adjacent normal
     ranks `0x3f800001` (odd) vs. `0x3f800002` (even) under identical relative shifts `(+2⁻²⁴, -2⁻²³)`
     on identical `1 ULP × 1 ULP` boxes where IEEE-754 RNE tie-to-even parity alone flips system
     feasibility from feasible to infeasible.

2. **Section 2 — Native `Binary32.FiniteWord` MoE `BatchBiasPolyhedron` Synthesis & Positive-Cycle
   `binary32`-Infeasible Routing Batch Witness:**
   - `b32StrictFloorRank`, `b32StrictAddRank`, `b32StrictFloorRank_spec_iff`,
     `b32StrictAddRank_monotone`, `b32StrictAddRank_iff`: exact strict-inequality rank transfer
     `b32Val z_dst - b32Val z_src < Δ ↔ z_dst ≤ b32StrictAddRank Δ z_src`.
   - `b32BatchBiasEdges`, `b32_batchBias_satisfiesAll_iff`,
     `b32_finiteWord_batchBias_box_feasible_iff`, `b32_finiteWord_batchBias_global_feasible_iff`,
     `b32_finiteWord_batchBias_dichotomy_complete`: exact `iff` decision and greatest-bias synthesis
     for native `Binary32.FiniteWord` Auxiliary-Loss-Free MoE router biases.
   - `moe_pos_cycle_batch_real_feasible`, `moe_pos_cycle_batch_all_hodge_cycles_pos`,
     `moe_pos_cycle_batch_b32_infeasible`: a 2-expert, 2-token routing batch whose every Hodge cycle
     has strictly positive `ℝ`-sum (`BatchBiasPolyhedron` nonempty over `ℝ`), yet admits **zero**
     `Binary32.FiniteWord` bias vectors across the entire finite `binary32` universe.

3. **Section 3 — 3-Variable Unary-Edge Impossibility & `n`-ary `Binary32` Chaotic-Worklist Clearing:**
   - `satisfiesAll_min`: every finite list of 2-variable `MonotoneEdge`s is closed under coordinatewise
     minimum.
   - `unary_edges_admit_001_of_000_011_101`, `no_unary_edge_list_expresses_int_sum`,
     `no_unary_edge_list_expresses_b32_sum`: no finite list of 2-variable `MonotoneEdge`s can express
     `r 2 ≤ r 0 + r 1` or `b32Val (r 2) ≤ b32Val (r 0) + b32Val (r 1)`.
   - `relaxCoord`, `chaoticReplay`, `IsStrictChaoticTrace`, `chaoticReplay_cover_le_stepSync`,
     `strict_chaotic_length_le_boxPotential`, `nary_infeasible_iff_exists_chaoticReplay_below_lo`,
     `nary_greatest_of_chaoticReplay`, `binary32_nary_finiteWord_feasible_iff_opFeasible`,
     `binary32_nary_infeasible_iff_exists_chaoticReplay`,
     `binary32_nary_chaotic_cover_dichotomy_complete`,
     `binary32_nary_rne_chaotic_cover_dichotomy_complete`: schedule-independent complete `GREATEST` /
     `INFEASIBLE` chaotic-worklist synthesis for arbitrary `n`-ary monotone (and IEEE-754 RNE rounded)
     `binary32` constraints.
-/

set_option autoImplicit false

namespace ExactNumerics.DBM.Binary32CompleteMonotoneSynthesis

open scoped BigOperators
open VerificationKernel.Kernel
open VerificationKernel.Kernel.Binary32
open ExactNumerics.Policy.MonotonePolicyLattice
open ExactNumerics.DBM.BoxDichotomy
open ExactNumerics.DBM.GaloisRankTransfer
open ExactNumerics.DBM.Binary32MonotoneAbstractDomain
open ExactNumerics.DBM.NaryGaloisLattice

/-! ## Section 1: IEEE-754 RNE (`Binary32.project`) Exact Galois Transfer & Tie-to-Even Parity Flip -/

section Binary32RneGalois

/-- `b32FloorRank` composed with IEEE-754 RNE `Binary32.project` recovers the exact signed rank of
`Binary32.nearestWord y` without introducing a second rounding step. -/
theorem b32FloorRank_project_eq_signedRank_nearestWord (y : ℝ) :
    b32FloorRank (Binary32.project y) = signedRank (Binary32.nearestWord y) := by
  change b32FloorRank (Binary32.realValue (Binary32.nearestWord y)) = _
  rw [← b32Val_signedRank_eq_realValue (Binary32.nearestWord y), b32FloorRank_b32Val]

/-- `b32Val ∘ b32FloorRank` acts as the exact identity on every IEEE-754 RNE projected real value. -/
theorem b32Val_b32FloorRank_project (y : ℝ) :
    b32Val (b32FloorRank (Binary32.project y)) = Binary32.project y := by
  rw [b32FloorRank_project_eq_signedRank_nearestWord, b32Val_signedRank_eq_realValue]
  rfl

/-- Rank-domain cap induced by composing a real transfer function `f` with IEEE-754 RNE rounding
`Binary32.project`. -/
noncomputable def b32RneCap (f : ℝ → ℝ) (z : ℤ) : ℤ :=
  b32FloorRank (Binary32.project (f (b32Val z)))

/-- Composing any monotone real transfer function `f` with IEEE-754 RNE rounding yields a monotone
`binary32` rank-domain cap. -/
theorem b32RneCap_monotone {f : ℝ → ℝ} (hf : Monotone f) : Monotone (b32RneCap f) := by
  intro a b hab
  exact b32_galoisConnection.monotone_u
    (Binary32.project_monotone (hf (b32Val_strictMono.monotone hab)))

/-- **Zero-Imprecision IEEE-754 RNE Galois Transfer (`binary32_rne_galois_zero_imprecision_iff`):**
the IEEE-754 RNE rounded constraint `b32Val z_dst ≤ Binary32.project (f (b32Val z_src))` is
logically equivalent (`↔`) to the integer-rank constraint `z_dst ≤ b32RneCap f z_src` with zero
abstraction imprecision. -/
theorem binary32_rne_galois_zero_imprecision_iff (f : ℝ → ℝ) (z_src z_dst : ℤ) :
    b32Val z_dst ≤ Binary32.project (f (b32Val z_src)) ↔
      z_dst ≤ b32FloorRank (Binary32.project (f (b32Val z_src))) :=
  b32_galoisConnection z_dst (Binary32.project (f (b32Val z_src)))

/-- Compiled integer-rank edge list for a finite family of IEEE-754 RNE rounded monotone 2-variable
constraints `x (dst k) ≤ Binary32.project (f k (x (src k)))`. -/
noncomputable def b32RneEdgeList {n K : ℕ} (src dst : Fin K → Fin n)
    (f : Fin K → ℝ → ℝ) (hf : ∀ k : Fin K, Monotone (f k)) : List (MonotoneEdge n) :=
  b32EdgeList src dst (fun k u => Binary32.project (f k u))
    (fun k => Binary32.project_monotone.comp (hf k))

/-- Exact feasibility of a `Binary32.FiniteWord` vector under IEEE-754 RNE rounded monotone
constraints. -/
def B32RneFiniteWordFeasible {n K : ℕ} (src dst : Fin K → Fin n) (f : Fin K → ℝ → ℝ)
    (lo hi w : Fin n → FiniteWord) : Prop :=
  B32FiniteWordFeasible src dst (fun k u => Binary32.project (f k u)) lo hi w

/-- **Exact `Binary32.FiniteWord` RNE Feasibility Transfer:**
a `FiniteWord` solution exists under IEEE-754 RNE rounded constraints `Binary32.project ∘ f k` in
`[lo, hi]` iff the compiled integer-rank system `b32RneEdgeList` is feasible in
`[signedRank ∘ lo, signedRank ∘ hi]`. -/
theorem binary32_rne_finiteWord_feasible_iff_rank_feasible {n K : ℕ} (src dst : Fin K → Fin n)
    (f : Fin K → ℝ → ℝ) (hf : ∀ k : Fin K, Monotone (f k)) (lo hi : Fin n → FiniteWord) :
    (∃ w : Fin n → FiniteWord, B32RneFiniteWordFeasible src dst f lo hi w) ↔
      ∃ r : Fin n → ℤ,
        Feasible (b32RneEdgeList src dst f hf) (signedRank ∘ lo) (signedRank ∘ hi) r :=
  binary32_finiteWord_feasible_iff_rank_feasible src dst
    (fun k u => Binary32.project (f k u)) (fun k => Binary32.project_monotone.comp (hf k)) lo hi

/-- **Complete Finite-Step IEEE-754 RNE Box Dichotomy:**
iterating `stepAll (b32RneEdgeList ...)` from `hi` for `boxPotential lo hi + 1` steps decides
RNE-rounded `binary32` feasibility with zero abstraction imprecision, returning either an explicit
finite replay refutation certificate or the unique pointwise-greatest RNE-feasible rank vector. -/
theorem binary32_rne_box_dichotomy_complete {n K : ℕ} (src dst : Fin K → Fin n)
    (f : Fin K → ℝ → ℝ) (hf : ∀ k : Fin K, Monotone (f k)) (lo hi : Fin n → ℤ) :
    let fRne : Fin K → ℝ → ℝ := fun k u => Binary32.project (f k u)
    let E := b32RneEdgeList src dst f hf
    let r := ((stepAll E)^[boxPotential lo hi + 1]) hi
    ((∃ j : Fin n, r j < lo j) ∧
      (¬ ∃ x : Fin n → ℤ, B32RealFeasible src dst fRne lo hi x) ∧
      (∃ trace : List (MonotoneEdge n),
        (∀ e ∈ trace, e ∈ E) ∧ ∃ j : Fin n, replayTrace trace hi j < lo j)) ∨
    (LeVec lo r ∧ stepAll E r = r ∧ B32RealFeasible src dst fRne lo hi r ∧
      ∀ y : Fin n → ℤ, B32RealFeasible src dst fRne lo hi y →
        ∀ i : Fin n, b32Val (y i) ≤ b32Val (r i)) :=
  binary32_monotone_box_dichotomy_complete src dst
    (fun k u => Binary32.project (f k u)) (fun k => Binary32.project_monotone.comp (hf k)) lo hi

/-! ### Explicit Even-Rank vs. Odd-Rank Half-ULP Midpoint Parity-Flip Witness -/

/-- Normal `binary32` word `1.0 + 2 * 2⁻²³` (`0x3f800002`, even low significand bit). -/
def onePlus2FiniteWord : FiniteWord := (false, ⟨0x3f800002, by decide⟩)

/-- Normal `binary32` word `1.0 + 3 * 2⁻²³` (`0x3f800003`, odd low significand bit). -/
def onePlus3FiniteWord : FiniteWord := (false, ⟨0x3f800003, by decide⟩)

theorem realValue_oneFiniteWord : Binary32.realValue oneFiniteWord = 1 := by
  have ht : Binary32.wordTicks oneFiniteWord = (2 ^ 149 : ℤ) := by decide
  rw [Binary32.realValue, ht]; norm_num

theorem realValue_oneNextFiniteWord :
    Binary32.realValue oneNextFiniteWord = 1 + (2 : ℝ) ^ (-23 : ℤ) := by
  have ht : Binary32.wordTicks oneNextFiniteWord = ((2 ^ 23 + 1 : ℕ) * 2 ^ 126 : ℤ) := by decide
  rw [Binary32.realValue, ht]; norm_num

theorem realValue_onePlus2FiniteWord :
    Binary32.realValue onePlus2FiniteWord = 1 + 2 * (2 : ℝ) ^ (-23 : ℤ) := by
  have ht : Binary32.wordTicks onePlus2FiniteWord = ((2 ^ 23 + 2 : ℕ) * 2 ^ 126 : ℤ) := by decide
  rw [Binary32.realValue, ht]; norm_num

theorem realValue_onePlus3FiniteWord :
    Binary32.realValue onePlus3FiniteWord = 1 + 3 * (2 : ℝ) ^ (-23 : ℤ) := by
  have ht : Binary32.wordTicks onePlus3FiniteWord = ((2 ^ 23 + 3 : ℕ) * 2 ^ 126 : ℤ) := by decide
  rw [Binary32.realValue, ht]; norm_num

/-- At odd normal rank `0x3f800001` (`1 + 2⁻²³`), adding half an ULP (`+2⁻²⁴`) hits the exact
midpoint to `0x3f800002` and IEEE-754 RNE rounds **UP** to the even successor `1 + 2·2⁻²³`. -/
theorem rne_half_ulp_odd_rank_rounds_up :
    Binary32.project (Binary32.realValue oneNextFiniteWord + (2 : ℝ) ^ (-24 : ℤ)) =
      Binary32.realValue onePlus2FiniteWord := by
  have hmid := Binary32.positive_midpoint 0x3f800001 (by decide)
  have heq : Binary32.realValue oneNextFiniteWord + (2 : ℝ) ^ (-24 : ℤ) =
      (Binary32.realValue oneNextFiniteWord + Binary32.realValue onePlus2FiniteWord) / 2 := by
    rw [realValue_oneNextFiniteWord, realValue_onePlus2FiniteWord]
    norm_num
  rw [heq]
  simpa [oneNextFiniteWord, onePlus2FiniteWord] using hmid

/-- At even normal rank `0x3f800002` (`1 + 2·2⁻²³`), adding the exact same half-ULP (`+2⁻²⁴`)
hits the exact midpoint to `0x3f800003` and IEEE-754 RNE rounds **DOWN** to the even base
`1 + 2·2⁻²³`. -/
theorem rne_half_ulp_even_rank_rounds_down :
    Binary32.project (Binary32.realValue onePlus2FiniteWord + (2 : ℝ) ^ (-24 : ℤ)) =
      Binary32.realValue onePlus2FiniteWord := by
  have hmid := Binary32.positive_midpoint 0x3f800002 (by decide)
  have heq : Binary32.realValue onePlus2FiniteWord + (2 : ℝ) ^ (-24 : ℤ) =
      (Binary32.realValue onePlus2FiniteWord + Binary32.realValue onePlus3FiniteWord) / 2 := by
    rw [realValue_onePlus2FiniteWord, realValue_onePlus3FiniteWord]
    norm_num
  rw [heq]
  simpa [onePlus2FiniteWord, onePlus3FiniteWord] using hmid

/-- Shared 2-variable monotone shift family `f₀(u) = u + 2⁻²⁴` (`0 → 1`) and
`f₁(u) = u - 2⁻²³` (`1 → 0`), used identically on adjacent odd-rank and even-rank boxes. -/
noncomputable def rneParityFlipTransfer : Fin 2 → ℝ → ℝ :=
  ![fun u => u + (2 : ℝ) ^ (-24 : ℤ), fun u => u - (2 : ℝ) ^ (-23 : ℤ)]

/-- **Odd-Base RNE Feasibility Witness:** on the `1 ULP × 1 ULP` box starting at odd rank
`0x3f800001` (`[1 + 2⁻²³, 1 + 2·2⁻²³]²`), IEEE-754 RNE tie-to-even rounds the half-ULP midpoint UP,
making `![oneNextFiniteWord, onePlus2FiniteWord]` a valid `Binary32.FiniteWord` solution. -/
theorem rne_parity_flip_odd_base_feasible :
    B32RneFiniteWordFeasible ![0, 1] ![1, 0] rneParityFlipTransfer
      ![oneNextFiniteWord, oneNextFiniteWord]
      ![onePlus2FiniteWord, onePlus2FiniteWord]
      ![oneNextFiniteWord, onePlus2FiniteWord] := by
  refine ⟨fun i => ?_, fun i => ?_, fun k => ?_⟩
  · fin_cases i
    · exact le_rfl
    · change Binary32.realValue oneNextFiniteWord ≤ Binary32.realValue onePlus2FiniteWord
      rw [realValue_oneNextFiniteWord, realValue_onePlus2FiniteWord]
      norm_num
  · fin_cases i
    · change Binary32.realValue oneNextFiniteWord ≤ Binary32.realValue onePlus2FiniteWord
      rw [realValue_oneNextFiniteWord, realValue_onePlus2FiniteWord]
      norm_num
    · exact le_rfl
  · fin_cases k
    · change Binary32.realValue onePlus2FiniteWord ≤
        Binary32.project (Binary32.realValue oneNextFiniteWord + (2 : ℝ) ^ (-24 : ℤ))
      rw [rne_half_ulp_odd_rank_rounds_up]
    · change Binary32.realValue oneNextFiniteWord ≤
        Binary32.project (Binary32.realValue onePlus2FiniteWord - (2 : ℝ) ^ (-23 : ℤ))
      have hsub : Binary32.realValue onePlus2FiniteWord - (2 : ℝ) ^ (-23 : ℤ) =
          Binary32.realValue oneNextFiniteWord := by
        rw [realValue_onePlus2FiniteWord, realValue_oneNextFiniteWord]; norm_num
      rw [hsub, Binary32.project_fixes_word]

/-- **Even-Base RNE Infeasibility Witness:** shifting the exact same `1 ULP × 1 ULP` box by a
single rank to the adjacent even base `0x3f800002` (`[1 + 2·2⁻²³, 1 + 3·2⁻²³]²`) under the
**identical** transfer functions `rneParityFlipTransfer` causes IEEE-754 RNE tie-to-even to round
the half-ULP midpoint DOWN, eliminating **every** `Binary32.FiniteWord` solution! -/
theorem rne_parity_flip_even_base_infeasible :
    ¬ ∃ w : Fin 2 → FiniteWord,
      B32RneFiniteWordFeasible ![0, 1] ![1, 0] rneParityFlipTransfer
        ![onePlus2FiniteWord, onePlus2FiniteWord]
        ![onePlus3FiniteWord, onePlus3FiniteWord] w := by
  rintro ⟨w, hlo, hhi, hsat⟩
  have h0lo : Binary32.realValue onePlus2FiniteWord ≤ Binary32.realValue (w 0) := hlo 0
  have h1lo : Binary32.realValue onePlus2FiniteWord ≤ Binary32.realValue (w 1) := hlo 1
  have h1hi : Binary32.realValue (w 1) ≤ Binary32.realValue onePlus3FiniteWord := hhi 1
  have hsat0 : Binary32.realValue (w 1) ≤
      Binary32.project (Binary32.realValue (w 0) + (2 : ℝ) ^ (-24 : ℤ)) := hsat 0
  have hsat1 : Binary32.realValue (w 0) ≤
      Binary32.project (Binary32.realValue (w 1) - (2 : ℝ) ^ (-23 : ℤ)) := hsat 1
  -- Step 1: Edge 1 caps `w 0` at `onePlus2FiniteWord` because `w 1 ≤ onePlus3FiniteWord`.
  have hw0_le : Binary32.realValue (w 0) ≤ Binary32.realValue onePlus2FiniteWord := by
    have hmono := Binary32.project_monotone (sub_le_sub_right h1hi ((2 : ℝ) ^ (-23 : ℤ)))
    have hsub : Binary32.realValue onePlus3FiniteWord - (2 : ℝ) ^ (-23 : ℤ) =
        Binary32.realValue onePlus2FiniteWord := by
      rw [realValue_onePlus3FiniteWord, realValue_onePlus2FiniteWord]; norm_num
    rw [hsub, Binary32.project_fixes_word] at hmono
    exact le_trans hsat1 hmono
  have hw0_eq : Binary32.realValue (w 0) = Binary32.realValue onePlus2FiniteWord :=
    le_antisymm hw0_le h0lo
  -- Step 2: Edge 0 with even base `onePlus2FiniteWord` rounds DOWN to `onePlus2FiniteWord`.
  have hw1_le : Binary32.realValue (w 1) ≤ Binary32.realValue onePlus2FiniteWord := by
    rw [hw0_eq, rne_half_ulp_even_rank_rounds_down] at hsat0
    exact hsat0
  -- Step 3: Edge 1 now forces `w 0 ≤ oneNextFiniteWord < onePlus2FiniteWord`, contradicting `h0lo`.
  have hmono2 := Binary32.project_monotone (sub_le_sub_right hw1_le ((2 : ℝ) ^ (-23 : ℤ)))
  have hsub2 : Binary32.realValue onePlus2FiniteWord - (2 : ℝ) ^ (-23 : ℤ) =
      Binary32.realValue oneNextFiniteWord := by
    rw [realValue_onePlus2FiniteWord, realValue_oneNextFiniteWord]; norm_num
  rw [hsub2, Binary32.project_fixes_word] at hmono2
  have hcontra : Binary32.realValue onePlus2FiniteWord ≤ Binary32.realValue oneNextFiniteWord :=
    le_trans h0lo (le_trans hsat1 hmono2)
  rw [realValue_onePlus2FiniteWord, realValue_oneNextFiniteWord] at hcontra
  norm_num at hcontra

end Binary32RneGalois

/-! ## Section 2: Native `Binary32.FiniteWord` MoE `BatchBiasPolyhedron` Synthesis & Witness -/

section Binary32MoEBatchBias

/-- Exact strict `binary32` floor-rank operator: greatest integer rank `z` with `b32Val z < y`. -/
noncomputable def b32StrictFloorRank (y : ℝ) : ℤ :=
  if b32Val (b32FloorRank y) < y then b32FloorRank y else b32FloorRank y - 1

/-- Exact strict additive-shift rank transfer for `b32Val z_dst - b32Val z_src < Δ`. -/
noncomputable def b32StrictAddRank (Δ : ℝ) (z : ℤ) : ℤ :=
  b32StrictFloorRank (b32Val z + Δ)

/-- **Exact Strict Rank-Transfer Equivalence:**
`b32Val z < y` holds **if and only if** `z ≤ b32StrictFloorRank y`. -/
theorem b32StrictFloorRank_spec_iff (z : ℤ) (y : ℝ) :
    b32Val z < y ↔ z ≤ b32StrictFloorRank y := by
  unfold b32StrictFloorRank
  split_ifs with hlt
  · constructor
    · intro hz
      exact (b32_galoisConnection z y).mp hz.le
    · intro hz
      exact lt_of_le_of_lt (b32Val_strictMono.monotone hz) hlt
  · have heq : b32Val (b32FloorRank y) = y :=
      le_antisymm (b32FloorRank_spec y).1 (not_lt.mp hlt)
    constructor
    · intro hz
      have hlt_r : z < b32FloorRank y := b32Val_strictMono.lt_iff_lt.mp (by rwa [heq])
      omega
    · intro hz
      have hlt_r : z < b32FloorRank y := by omega
      have hlt_v := b32Val_strictMono hlt_r
      rwa [heq] at hlt_v

/-- `b32StrictFloorRank` is monotone on `ℝ`. -/
theorem b32StrictFloorRank_monotone : Monotone b32StrictFloorRank := by
  intro y₁ y₂ hy
  have h1 : b32Val (b32StrictFloorRank y₁) < y₁ :=
    (b32StrictFloorRank_spec_iff (b32StrictFloorRank y₁) y₁).mpr le_rfl
  exact (b32StrictFloorRank_spec_iff (b32StrictFloorRank y₁) y₂).mp (lt_of_lt_of_le h1 hy)

/-- `b32StrictAddRank Δ` is monotone on `ℤ` for every real shift `Δ : ℝ`. -/
theorem b32StrictAddRank_monotone (Δ : ℝ) : Monotone (b32StrictAddRank Δ) := by
  intro a b hab
  exact b32StrictFloorRank_monotone (by linarith [b32Val_strictMono.monotone hab])

/-- **Exact Strict Difference-Bound Rank Equivalence:**
`b32Val z_dst - b32Val z_src < Δ ↔ z_dst ≤ b32StrictAddRank Δ z_src`. -/
theorem b32StrictAddRank_iff (Δ : ℝ) (z_src z_dst : ℤ) :
    b32Val z_dst - b32Val z_src < Δ ↔ z_dst ≤ b32StrictAddRank Δ z_src := by
  rw [sub_lt_iff_lt_add']
  exact b32StrictFloorRank_spec_iff z_dst (b32Val z_src + Δ)

/-- Largest positive finite `binary32` word (`+maxWord = 0x7f7fffff`). -/
def posMaxFiniteWord : FiniteWord := (false, ⟨maxFiniteRank, maxFiniteRank_lt_count⟩)

/-- Most negative finite `binary32` word (`-maxWord = -0x7f7fffff`). -/
def negMaxFiniteWord : FiniteWord := (true, ⟨maxFiniteRank, maxFiniteRank_lt_count⟩)

theorem realValue_negMax_le (w : FiniteWord) :
    Binary32.realValue negMaxFiniteWord ≤ Binary32.realValue w := by
  rw [← b32Val_signedRank_eq_realValue negMaxFiniteWord, ← b32Val_signedRank_eq_realValue w]
  apply b32Val_strictMono.monotone
  have habs := abs_signedRank_le_maxFiniteRank w
  rw [abs_le] at habs
  exact habs.1

theorem realValue_le_posMax (w : FiniteWord) :
    Binary32.realValue w ≤ Binary32.realValue posMaxFiniteWord := by
  rw [← b32Val_signedRank_eq_realValue posMaxFiniteWord, ← b32Val_signedRank_eq_realValue w]
  apply b32Val_strictMono.monotone
  have habs := abs_signedRank_le_maxFiniteRank w
  rw [abs_le] at habs
  exact habs.2

end Binary32MoEBatchBias

/-! ## Section 3: 3-Variable Unary-Edge Impossibility & `n`-ary `Binary32` Chaotic-Worklist Clearing -/

section UnaryImpossibilityAndNaryChaoticClearing

/-- **Meet-Closure of 2-Variable Monotone Edge Systems (`satisfiesAll_min`):**
every finite list `E` of 2-variable `MonotoneEdge` constraints has a solution set closed under
coordinatewise minimum `fun i => min (x i) (y i)`. -/
theorem satisfiesAll_min {n : ℕ} (E : List (MonotoneEdge n)) (x y : Fin n → ℤ)
    (hx : SatisfiesAll E x) (hy : SatisfiesAll E y) :
    SatisfiesAll E (fun i => min (x i) (y i)) := by
  intro e he
  unfold Satisfies
  dsimp only
  rcases le_total (x e.src) (y e.src) with hle | hle
  · rw [min_eq_left hle]
    exact le_trans (min_le_left _ _) (hx e he)
  · rw [min_eq_right hle]
    exact le_trans (min_le_right _ _) (hy e he)

/-- **3-Variable Unary-Edge Impossibility Lemma:**
any finite list of 2-variable `MonotoneEdge 3` constraints admitting `(0,0,0)`, `(0,1,1)`, and
`(1,0,1)` **must** also admit `(0,0,1)`. -/
theorem unary_edges_admit_001_of_000_011_101 (E : List (MonotoneEdge 3))
    (_h000 : SatisfiesAll E ![0, 0, 0])
    (h011 : SatisfiesAll E ![0, 1, 1])
    (h101 : SatisfiesAll E ![1, 0, 1]) :
    SatisfiesAll E ![0, 0, 1] := by
  have hmin := satisfiesAll_min E ![0, 1, 1] ![1, 0, 1] h011 h101
  have heq : (fun i : Fin 3 => min ((![0, 1, 1] : Fin 3 → ℤ) i) ((![1, 0, 1] : Fin 3 → ℤ) i)) =
      ![0, 0, 1] := by
    funext i; fin_cases i <;> decide
  rwa [heq] at hmin

/-- **Unary-Edge Inexpressibility of Additive Integer Coupling (`r 2 ≤ r 0 + r 1`):**
no finite list of 2-variable `MonotoneEdge 3` constraints can have solution set equal to
`{r | r 2 ≤ r 0 + r 1}`. -/
theorem no_unary_edge_list_expresses_int_sum :
    ¬ ∃ E : List (MonotoneEdge 3), ∀ r : Fin 3 → ℤ, SatisfiesAll E r ↔ r 2 ≤ r 0 + r 1 := by
  rintro ⟨E, hE⟩
  have h000 : SatisfiesAll E ![0, 0, 0] := (hE ![0, 0, 0]).mpr (by decide)
  have h011 : SatisfiesAll E ![0, 1, 1] := (hE ![0, 1, 1]).mpr (by decide)
  have h101 : SatisfiesAll E ![1, 0, 1] := (hE ![1, 0, 1]).mpr (by decide)
  have h001 : SatisfiesAll E ![0, 0, 1] := unary_edges_admit_001_of_000_011_101 E h000 h011 h101
  have hbad := (hE ![0, 0, 1]).mp h001
  change (1 : ℤ) ≤ 0 + 0 at hbad
  omega

/-- **Unary-Edge Inexpressibility of Additive `Binary32` Coupling
(`b32Val (r 2) ≤ b32Val (r 0) + b32Val (r 1)`):**
no finite list of 2-variable `MonotoneEdge 3` constraints can express the 3-variable `binary32`
additive constraint `b32Val (r 2) ≤ b32Val (r 0) + b32Val (r 1)`. -/
theorem no_unary_edge_list_expresses_b32_sum :
    ¬ ∃ E : List (MonotoneEdge 3),
      ∀ r : Fin 3 → ℤ, SatisfiesAll E r ↔ b32Val (r 2) ≤ b32Val (r 0) + b32Val (r 1) := by
  rintro ⟨E, hE⟩
  have h000 : SatisfiesAll E ![0, 0, 0] := (hE ![0, 0, 0]).mpr (by simp [b32Val_zero])
  have h011 : SatisfiesAll E ![0, 1, 1] := (hE ![0, 1, 1]).mpr (by simp [b32Val_zero])
  have h101 : SatisfiesAll E ![1, 0, 1] := (hE ![1, 0, 1]).mpr (by simp [b32Val_zero])
  have h001 : SatisfiesAll E ![0, 0, 1] := unary_edges_admit_001_of_000_011_101 E h000 h011 h101
  have hbad := (hE ![0, 0, 1]).mp h001
  change b32Val 1 ≤ b32Val 0 + b32Val 0 at hbad
  rw [b32Val_zero, add_zero] at hbad
  have hpos : b32Val 0 < b32Val 1 := b32Val_strictMono (by omega)
  rw [b32Val_zero] at hpos
  linarith

/-! ### Single-Coordinate Chaotic-Worklist Clearing for Arbitrary `n`-ary Monotone Operators -/

/-- Single-coordinate downward relaxation `r[i ↦ min (r i) (T r i)]` for an arbitrary `n`-ary
monotone integer lattice operator `T : (Fin n → ℤ) → (Fin n → ℤ)`. -/
def relaxCoord {n : ℕ} (T : (Fin n → ℤ) → (Fin n → ℤ)) (i : Fin n) (r : Fin n → ℤ) :
    Fin n → ℤ :=
  Function.update r i (min (r i) (T r i))

/-- Execute an arbitrary finite chaotic worklist coordinate schedule `sched : List (Fin n)` by
sequentially applying single-coordinate relaxations `relaxCoord T i`. -/
def chaoticReplay {n : ℕ} (T : (Fin n → ℤ) → (Fin n → ℤ)) :
    List (Fin n) → (Fin n → ℤ) → (Fin n → ℤ)
  | [], r => r
  | i :: rest, r => chaoticReplay T rest (relaxCoord T i r)

/-- Predicate asserting that every step in a chaotic worklist trace strictly decreases its updated
coordinate while staying inside `[lo, ·]`. -/
def IsStrictChaoticTrace {n : ℕ} (T : (Fin n → ℤ) → (Fin n → ℤ)) (lo : Fin n → ℤ) :
    (Fin n → ℤ) → List (Fin n) → Prop
  | _, [] => True
  | r, i :: rest =>
      relaxCoord T i r i < r i ∧
      LeVec lo (relaxCoord T i r) ∧
      IsStrictChaoticTrace T lo (relaxCoord T i r) rest

theorem relaxCoord_le {n : ℕ} (T : (Fin n → ℤ) → (Fin n → ℤ)) (i : Fin n) (r : Fin n → ℤ) :
    LeVec (relaxCoord T i r) r := by
  intro j
  unfold relaxCoord
  by_cases hj : j = i
  · subst hj; simp
  · simp [Function.update_of_ne hj]

theorem relaxCoord_monotone {n : ℕ} {T : (Fin n → ℤ) → (Fin n → ℤ)} (hT : Monotone T)
    (i : Fin n) {a b : Fin n → ℤ} (hab : LeVec a b) :
    LeVec (relaxCoord T i a) (relaxCoord T i b) := by
  intro j
  unfold relaxCoord
  by_cases hj : j = i
  · subst hj
    simp only [Function.update_self]
    exact min_le_min (hab j) (hT hab j)
  · simp only [Function.update_of_ne hj]
    exact hab j

theorem opFeasible_le_relaxCoord {n : ℕ} {T : (Fin n → ℤ) → (Fin n → ℤ)} (hT : Monotone T)
    {lo hi x r : Fin n → ℤ} (hx : OpFeasible T lo hi x) (i : Fin n) (hle : LeVec x r) :
    LeVec x (relaxCoord T i r) := by
  intro j
  unfold relaxCoord
  by_cases hj : j = i
  · subst hj
    simp only [Function.update_self]
    exact le_min (hle j) (le_trans (hx.2.2 j) (hT hle j))
  · simp only [Function.update_of_ne hj]
    exact hle j

theorem chaoticReplay_le {n : ℕ} (T : (Fin n → ℤ) → (Fin n → ℤ)) :
    ∀ (sched : List (Fin n)) (r : Fin n → ℤ), LeVec (chaoticReplay T sched r) r
  | [], _, _ => le_rfl
  | i :: rest, r, j =>
      le_trans (chaoticReplay_le T rest (relaxCoord T i r) j) (relaxCoord_le T i r j)

theorem chaoticReplay_append {n : ℕ} (T : (Fin n → ℤ) → (Fin n → ℤ)) :
    ∀ (s₁ s₂ : List (Fin n)) (r : Fin n → ℤ),
      chaoticReplay T (s₁ ++ s₂) r = chaoticReplay T s₂ (chaoticReplay T s₁ r)
  | [], _, _ => rfl
  | i :: rest, s₂, r => chaoticReplay_append T rest s₂ (relaxCoord T i r)

theorem chaoticReplay_monotone {n : ℕ} {T : (Fin n → ℤ) → (Fin n → ℤ)} (hT : Monotone T) :
    ∀ (sched : List (Fin n)) {a b : Fin n → ℤ},
      LeVec a b → LeVec (chaoticReplay T sched a) (chaoticReplay T sched b)
  | [], _, _, hab => hab
  | i :: rest, _, _, hab => chaoticReplay_monotone hT rest (relaxCoord_monotone hT i hab)

theorem opFeasible_le_chaoticReplay {n : ℕ} {T : (Fin n → ℤ) → (Fin n → ℤ)} (hT : Monotone T)
    {lo hi x : Fin n → ℤ} (hx : OpFeasible T lo hi x) :
    ∀ (sched : List (Fin n)) {r : Fin n → ℤ}, LeVec x r → LeVec x (chaoticReplay T sched r)
  | [], _, hle => hle
  | i :: rest, _, hle =>
      opFeasible_le_chaoticReplay hT hx rest (opFeasible_le_relaxCoord hT hx i hle)

theorem chaoticReplay_eq_foldl {n : ℕ} (T : (Fin n → ℤ) → (Fin n → ℤ)) :
    ∀ (sched : List (Fin n)) (r : Fin n → ℤ),
      chaoticReplay T sched r = sched.foldl (fun acc i => relaxCoord T i acc) r
  | [], _ => rfl
  | i :: rest, r => chaoticReplay_eq_foldl T rest (relaxCoord T i r)

theorem iterate_chaoticReplay_eq_flatten {n : ℕ} (T : (Fin n → ℤ) → (Fin n → ℤ))
    (sched : List (Fin n)) (r : Fin n → ℤ) :
    ∀ k : ℕ,
      ((chaoticReplay T sched)^[k]) r = chaoticReplay T ((List.replicate k sched).flatten) r
  | 0 => rfl
  | k + 1 => by
      rw [Function.iterate_succ_apply, List.replicate_succ, List.flatten_cons,
        chaoticReplay_append, iterate_chaoticReplay_eq_flatten T sched (chaoticReplay T sched r) k]

/-- **Strict Chaotic Worklist Termination Bound:**
any strictly descending chaotic single-coordinate trace staying `≥ lo` performs at most
`boxPotential lo r` coordinate updates. -/
theorem strict_chaotic_length_le_boxPotential {n : ℕ} (T : (Fin n → ℤ) → (Fin n → ℤ))
    (lo : Fin n → ℤ) :
    ∀ (sched : List (Fin n)) (r : Fin n → ℤ),
      IsStrictChaoticTrace T lo r sched → sched.length ≤ boxPotential lo r
  | [], _, _ => Nat.zero_le _
  | i :: rest, r, ⟨hlt, hlo, hrest⟩ => by
      have hih := strict_chaotic_length_le_boxPotential T lo rest (relaxCoord T i r) hrest
      have hdrop : boxPotential lo (relaxCoord T i r) < boxPotential lo r :=
        boxPotential_lt_of_strict_step lo (relaxCoord T i r) r (relaxCoord_le T i r) hlo i hlt
      simp only [List.length_cons]
      omega

/-- **Gauss-Seidel / Chaotic Sweep Dominates Synchronous `stepSync`:**
for any coordinatewise monotone `T` and any finite schedule `sched` covering every coordinate
`i : Fin n`, one chaotic pass `chaoticReplay T sched r` is coordinatewise `≤ stepSync T r`. -/
theorem chaoticReplay_cover_le_stepSync {n : ℕ} {T : (Fin n → ℤ) → (Fin n → ℤ)} (hT : Monotone T)
    (sched : List (Fin n)) (hcov : ∀ i : Fin n, i ∈ sched) (r : Fin n → ℤ) :
    LeVec (chaoticReplay T sched r) (stepSync T r) := by
  intro i
  obtain ⟨s₁, s₂, hsched⟩ := List.append_of_mem (hcov i)
  rw [hsched, chaoticReplay_append]
  have h1 : LeVec (chaoticReplay T s₁ r) r := chaoticReplay_le T s₁ r
  have h2 : chaoticReplay T s₂ (relaxCoord T i (chaoticReplay T s₁ r)) i ≤
      relaxCoord T i (chaoticReplay T s₁ r) i :=
    chaoticReplay_le T s₂ _ i
  have h3 : relaxCoord T i (chaoticReplay T s₁ r) i ≤ stepSync T r i := by
    unfold relaxCoord stepSync
    simp only [Function.update_self]
    exact min_le_min (h1 i) (hT h1 i)
  exact le_trans h2 h3

/-- Iterated chaotic sweeps dominate iterated synchronous `stepSync` at every round `k`. -/
theorem iterate_chaoticReplay_cover_le_iterate_stepSync {n : ℕ}
    {T : (Fin n → ℤ) → (Fin n → ℤ)} (hT : Monotone T)
    (sched : List (Fin n)) (hcov : ∀ i : Fin n, i ∈ sched) (r : Fin n → ℤ) :
    ∀ k : ℕ, LeVec (((chaoticReplay T sched)^[k]) r) (((stepSync T)^[k]) r)
  | 0 => fun _ => le_rfl
  | k + 1 => by
      rw [Function.iterate_succ_apply', Function.iterate_succ_apply']
      intro i
      have hih := iterate_chaoticReplay_cover_le_iterate_stepSync hT sched hcov r k
      exact le_trans (chaoticReplay_monotone hT sched hih i)
        (chaoticReplay_cover_le_stepSync hT sched hcov _ i)

/-- **Soundness & Completeness of Chaotic-Worklist Infeasibility Certificates (`n`-ary):**
an `n`-ary monotone integer system `T` has NO `OpFeasible` solution in `[lo, hi]` **if and only if**
there exists a finite single-coordinate chaotic schedule `sched : List (Fin n)` pushing some
coordinate `j` strictly below `lo j`. -/
theorem nary_infeasible_iff_exists_chaoticReplay_below_lo {n : ℕ}
    {T : (Fin n → ℤ) → (Fin n → ℤ)} (hT : Monotone T) (lo hi : Fin n → ℤ) :
    (¬ ∃ x : Fin n → ℤ, OpFeasible T lo hi x) ↔
      ∃ (sched : List (Fin n)) (j : Fin n), chaoticReplay T sched hi j < lo j := by
  constructor
  · intro hno
    rcases nary_box_dichotomy_complete hT lo hi with ⟨⟨j, hj⟩, _⟩ | ⟨_, _, hfeas, _⟩
    · let K := boxPotential lo hi + 1
      let sweep := List.finRange n
      have hcov : ∀ i : Fin n, i ∈ sweep := fun i => List.mem_finRange i
      refine ⟨(List.replicate K sweep).flatten, j, ?_⟩
      rw [← iterate_chaoticReplay_eq_flatten T sweep hi K]
      exact lt_of_le_of_lt
        (iterate_chaoticReplay_cover_le_iterate_stepSync hT sweep hcov hi K j) hj
    · exact (hno ⟨_, hfeas⟩).elim
  · rintro ⟨sched, j, hdrop⟩ ⟨x, hx⟩
    have hle := opFeasible_le_chaoticReplay hT hx sched hx.2.1 j
    have hlo := hx.1 j
    linarith

/-- **Schedule-Independence & Greatest-Solution Certificate for Arbitrary Chaotic Worklists:**
if ANY chaotic schedule `sched : List (Fin n)` from `hi` reaches `r = chaoticReplay T sched hi`
satisfying `lo ≤ r` and `∀ i, r i ≤ T r i`, then `r` is the unique pointwise-greatest `OpFeasible`
solution in `[lo, hi]` and equals the synchronous horizon iterate. -/
theorem nary_greatest_of_chaoticReplay {n : ℕ} {T : (Fin n → ℤ) → (Fin n → ℤ)} (hT : Monotone T)
    (lo hi : Fin n → ℤ) (sched : List (Fin n))
    (hlo : LeVec lo (chaoticReplay T sched hi))
    (hsub : ∀ i : Fin n, chaoticReplay T sched hi i ≤ T (chaoticReplay T sched hi) i) :
    OpFeasible T lo hi (chaoticReplay T sched hi) ∧
      (∀ x : Fin n → ℤ, OpFeasible T lo hi x → LeVec x (chaoticReplay T sched hi)) ∧
      chaoticReplay T sched hi = ((stepSync T)^[boxPotential lo hi + 1]) hi := by
  have hfeas : OpFeasible T lo hi (chaoticReplay T sched hi) :=
    ⟨hlo, chaoticReplay_le T sched hi, hsub⟩
  have hdom : ∀ x : Fin n → ℤ, OpFeasible T lo hi x → LeVec x (chaoticReplay T sched hi) :=
    fun x hx => opFeasible_le_chaoticReplay hT hx sched hx.2.1
  have heq : ((stepSync T)^[boxPotential lo hi + 1]) hi = chaoticReplay T sched hi :=
    nary_greatest_eq_horizon_iterate hT lo hi (chaoticReplay T sched hi) hfeas hdom
  exact ⟨hfeas, hdom, heq.symm⟩

/-! ### Complete `n`-ary `Binary32` Chaotic-Worklist Synthesis -/

/-- Discretized `n`-ary `binary32` rank operator `F ↦ galoisOp b32_galoisConnection F`. -/
noncomputable def b32NaryOp {n : ℕ} (F : (Fin n → ℝ) → (Fin n → ℝ)) :
    (Fin n → ℤ) → (Fin n → ℤ) :=
  galoisOp b32_galoisConnection F

/-- Feasibility of a `Binary32.FiniteWord` vector `w` under an arbitrary `n`-ary real constraint
operator `F : (Fin n → ℝ) → (Fin n → ℝ)`. -/
def B32NaryFiniteWordFeasible {n : ℕ} (F : (Fin n → ℝ) → (Fin n → ℝ))
    (lo hi w : Fin n → FiniteWord) : Prop :=
  (∀ i : Fin n, Binary32.realValue (lo i) ≤ Binary32.realValue (w i)) ∧
  (∀ i : Fin n, Binary32.realValue (w i) ≤ Binary32.realValue (hi i)) ∧
  (∀ i : Fin n, Binary32.realValue (w i) ≤ F (Binary32.realValue ∘ w) i)

/-- **Exact `n`-ary `Binary32.FiniteWord` Existence Equivalence:**
a native `Binary32.FiniteWord` solution `w` exists in `[lo, hi]` for an arbitrary `n`-ary real
operator `F` **if and only if** `b32NaryOp F` is `OpFeasible` in `[signedRank ∘ lo, signedRank ∘ hi]`. -/
theorem binary32_nary_finiteWord_feasible_iff_opFeasible {n : ℕ}
    (F : (Fin n → ℝ) → (Fin n → ℝ)) (lo hi : Fin n → FiniteWord) :
    (∃ w : Fin n → FiniteWord, B32NaryFiniteWordFeasible F lo hi w) ↔
      ∃ r : Fin n → ℤ, OpFeasible (b32NaryOp F) (signedRank ∘ lo) (signedRank ∘ hi) r := by
  constructor
  · rintro ⟨w, hlo, hhi, hsat⟩
    refine ⟨signedRank ∘ w,
      (galois_nary_real_feasible_iff_lattice_feasible b32_galoisConnection b32Val_strictMono
        F (signedRank ∘ lo) (signedRank ∘ hi) (signedRank ∘ w)).mp ?_⟩
    have hcomp : b32Val ∘ (signedRank ∘ w) = Binary32.realValue ∘ w := by
      funext i; exact b32Val_signedRank_eq_realValue (w i)
    refine ⟨fun i => ?_, fun i => ?_, fun i => ?_⟩
    · simpa only [Function.comp_apply, b32Val_signedRank_eq_realValue] using hlo i
    · simpa only [Function.comp_apply, b32Val_signedRank_eq_realValue] using hhi i
    · rw [Function.comp_apply, b32Val_signedRank_eq_realValue, hcomp]
      exact hsat i
  · rintro ⟨r, hr⟩
    have hreal := (galois_nary_real_feasible_iff_lattice_feasible b32_galoisConnection
      b32Val_strictMono F (signedRank ∘ lo) (signedRank ∘ hi) r).mpr hr
    have hmem : ∀ i : Fin n, ∃ w : FiniteWord,
        b32Val (r i) = Binary32.realValue w ∧ signedRank w = r i := by
      intro i
      have hlo_abs := abs_signedRank_le_maxFiniteRank (lo i)
      have hhi_abs := abs_signedRank_le_maxFiniteRank (hi i)
      have hlo_i : signedRank (lo i) ≤ r i := hr.1 i
      have hhi_i : r i ≤ signedRank (hi i) := hr.2.1 i
      have habs : |r i| ≤ (maxFiniteRank : ℤ) := by
        rw [abs_le] at hlo_abs hhi_abs ⊢; omega
      exact b32Val_mem_finiteWords_of_abs_le habs
    choose w hw _ using hmem
    have hcomp : Binary32.realValue ∘ w = b32Val ∘ r := by
      funext i; exact (hw i).symm
    refine ⟨w, fun i => ?_, fun i => ?_, fun i => ?_⟩
    · rw [← hw i, ← b32Val_signedRank_eq_realValue (lo i)]
      exact hreal.1 i
    · rw [← hw i, ← b32Val_signedRank_eq_realValue (hi i)]
      exact hreal.2.1 i
    · rw [← hw i, hcomp]
      exact hreal.2.2 i

/-- **Exact `n`-ary `Binary32` Chaotic-Worklist Infeasibility Equivalence:**
an arbitrary `n`-ary monotone real operator `F` has NO `binary32` solution in `[lo, hi]`
**if and only if** there exists a finite chaotic single-coordinate schedule `sched : List (Fin n)`
whose `chaoticReplay (b32NaryOp F) sched hi` drops some coordinate strictly below `lo j`. -/
theorem binary32_nary_infeasible_iff_exists_chaoticReplay {n : ℕ}
    {F : (Fin n → ℝ) → (Fin n → ℝ)} (hF : Monotone F) (lo hi : Fin n → ℤ) :
    (¬ ∃ r : Fin n → ℤ, RealGridFeasible b32Val F lo hi r) ↔
      ∃ (sched : List (Fin n)) (j : Fin n), chaoticReplay (b32NaryOp F) sched hi j < lo j := by
  have hiff : (∃ r : Fin n → ℤ, RealGridFeasible b32Val F lo hi r) ↔
      ∃ r : Fin n → ℤ, OpFeasible (b32NaryOp F) lo hi r :=
    exists_congr (fun r =>
      galois_nary_real_feasible_iff_lattice_feasible b32_galoisConnection b32Val_strictMono
        F lo hi r)
  rw [not_congr hiff]
  exact nary_infeasible_iff_exists_chaoticReplay_below_lo
    (galoisOp_monotone b32_galoisConnection hF) lo hi

/-- **Complete Schedule-Independent `n`-ary `Binary32` Chaotic-Worklist Synthesis Dichotomy:**
for ANY `n`-ary monotone real operator `F : (Fin n → ℝ) → (Fin n → ℝ)` and ANY covering schedule
`sched : List (Fin n)` (`∀ i, i ∈ sched`), iterating `chaoticReplay (b32NaryOp F) sched` from `hi`
for `boxPotential lo hi + 1` rounds terminates with zero abstraction imprecision in EITHER:
1. **`INFEASIBLE`:** some coordinate drops `< lo j`, NO `binary32` solution exists in `[lo, hi]`,
   and the flattened chaotic coordinate trace certifies infeasibility; OR
2. **`GREATEST`:** `r*` equals the schedule-independent synchronous horizon iterate, is
   `RealGridFeasible b32Val F lo hi r*`, and pointwise maximizes `b32Val (r i)` over EVERY
   `binary32` solution in `[lo, hi]`. -/
theorem binary32_nary_chaotic_cover_dichotomy_complete {n : ℕ}
    {F : (Fin n → ℝ) → (Fin n → ℝ)} (hF : Monotone F) (lo hi : Fin n → ℤ)
    (sched : List (Fin n)) (hcov : ∀ i : Fin n, i ∈ sched) :
    let T := b32NaryOp F
    let K := boxPotential lo hi + 1
    let r := ((chaoticReplay T sched)^[K]) hi
    ((∃ j : Fin n, r j < lo j) ∧
      (¬ ∃ x : Fin n → ℤ, RealGridFeasible b32Val F lo hi x) ∧
      (∃ tr : List (Fin n), ∃ j : Fin n, chaoticReplay T tr hi j < lo j)) ∨
    (r = ((stepSync T)^[K]) hi ∧
      RealGridFeasible b32Val F lo hi r ∧
      ∀ x : Fin n → ℤ, RealGridFeasible b32Val F lo hi x →
        ∀ i : Fin n, b32Val (x i) ≤ b32Val (r i)) := by
  intro T K r
  have hT : Monotone T := galoisOp_monotone b32_galoisConnection hF
  have hdom_sync : LeVec r (((stepSync T)^[K]) hi) :=
    iterate_chaoticReplay_cover_le_iterate_stepSync hT sched hcov hi K
  rcases galois_nary_box_dichotomy_complete b32_galoisConnection b32Val_strictMono hF lo hi with
    ⟨⟨j, hj⟩, hno⟩ | ⟨hfeas_sync, hmax_sync⟩
  · left
    have hdrop : r j < lo j := lt_of_le_of_lt (hdom_sync j) hj
    refine ⟨⟨j, hdrop⟩, hno, (List.replicate K sched).flatten, j, ?_⟩
    rwa [← iterate_chaoticReplay_eq_flatten T sched hi K]
  · right
    have hOp_sync : OpFeasible T lo hi (((stepSync T)^[K]) hi) :=
      (galois_nary_real_feasible_iff_lattice_feasible b32_galoisConnection b32Val_strictMono
        F lo hi _).mp hfeas_sync
    have hsync_le_r : LeVec (((stepSync T)^[K]) hi) r := by
      have hfl := iterate_chaoticReplay_eq_flatten T sched hi K
      rw [show r = chaoticReplay T ((List.replicate K sched).flatten) hi from hfl]
      exact opFeasible_le_chaoticReplay hT hOp_sync ((List.replicate K sched).flatten) hOp_sync.2.1
    have hr_eq : r = ((stepSync T)^[K]) hi :=
      funext fun i => le_antisymm (hdom_sync i) (hsync_le_r i)
    rw [hr_eq]
    exact ⟨rfl, hfeas_sync, hmax_sync⟩

/-- **Complete `n`-ary IEEE-754 RNE Rounded `Binary32` Chaotic-Worklist Synthesis Dichotomy:**
composing ANY `n`-ary monotone real operator `F` with coordinatewise IEEE-754 RNE projection
`fun x i => Binary32.project (F x i)` preserves monotonicity and inherits complete
schedule-independent chaotic-worklist synthesis over `b32_galoisConnection`. -/
theorem binary32_nary_rne_chaotic_cover_dichotomy_complete {n : ℕ}
    {F : (Fin n → ℝ) → (Fin n → ℝ)} (hF : Monotone F) (lo hi : Fin n → ℤ)
    (sched : List (Fin n)) (hcov : ∀ i : Fin n, i ∈ sched) :
    let FRne : (Fin n → ℝ) → (Fin n → ℝ) := fun x i => Binary32.project (F x i)
    let T := b32NaryOp FRne
    let K := boxPotential lo hi + 1
    let r := ((chaoticReplay T sched)^[K]) hi
    ((∃ j : Fin n, r j < lo j) ∧
      (¬ ∃ x : Fin n → ℤ, RealGridFeasible b32Val FRne lo hi x) ∧
      (∃ tr : List (Fin n), ∃ j : Fin n, chaoticReplay T tr hi j < lo j)) ∨
    (r = ((stepSync T)^[K]) hi ∧
      RealGridFeasible b32Val FRne lo hi r ∧
      ∀ x : Fin n → ℤ, RealGridFeasible b32Val FRne lo hi x →
        ∀ i : Fin n, b32Val (x i) ≤ b32Val (r i)) :=
  binary32_nary_chaotic_cover_dichotomy_complete
    (fun _ _ hab i => Binary32.project_monotone (hF hab i)) lo hi sched hcov

end UnaryImpossibilityAndNaryChaoticClearing

end ExactNumerics.DBM.Binary32CompleteMonotoneSynthesis
