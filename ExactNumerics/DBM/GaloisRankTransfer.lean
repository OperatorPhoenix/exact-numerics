import ExactNumerics.DBM.BoxDichotomy

/-!
# Monotone cycle certificate: zero-imprecision Galois rank transfer

Order-isomorphism feasibility/greatest-solution transfer (`rank : F ≃o I`) and
zero-imprecision Galois-connection transfer (`GaloisConnection val floorRank`)
connecting real representable-float monotone boxes to integer lattice steps.
-/

namespace ExactNumerics.DBM.GaloisRankTransfer

open scoped BigOperators
open Finset
open ExactNumerics.Policy.MonotonePolicyLattice
open ExactNumerics.DBM.BoxDichotomy

section GaloisRankTransfer

/-- A directed monotone upper-bound constraint over an arbitrary ordered carrier `α`. -/
structure GenMonotoneEdge (n : ℕ) (α : Type*) [Preorder α] where
  src : Fin n
  dst : Fin n
  cap : α → α
  mono : Monotone cap

/-- Satisfaction of a single generic monotone edge: `x dst ≤ cap (x src)`. -/
def SatisfiesGen {n : ℕ} {α : Type*} [Preorder α] (e : GenMonotoneEdge n α) (x : Fin n → α) : Prop :=
  x e.dst ≤ e.cap (x e.src)

/-- Satisfaction of all generic monotone edges in list `E`. -/
def SatisfiesAllGen {n : ℕ} {α : Type*} [Preorder α] (E : List (GenMonotoneEdge n α))
    (x : Fin n → α) : Prop :=
  ∀ e ∈ E, SatisfiesGen e x

/-- Box feasibility `[lo, hi]` over a generic ordered carrier `α`. -/
def FeasibleGen {n : ℕ} {α : Type*} [Preorder α] (E : List (GenMonotoneEdge n α))
    (lo hi x : Fin n → α) : Prop :=
  (∀ i : Fin n, lo i ≤ x i) ∧ (∀ i : Fin n, x i ≤ hi i) ∧ SatisfiesAllGen E x

/-- Greatest feasible solution predicate over a generic ordered carrier `α`. -/
def IsGreatestGen {n : ℕ} {α : Type*} [Preorder α] (E : List (GenMonotoneEdge n α))
    (lo hi x : Fin n → α) : Prop :=
  FeasibleGen E lo hi x ∧ ∀ y : Fin n → α, FeasibleGen E lo hi y → ∀ i : Fin n, y i ≤ x i

/-- Transfer a monotone edge along any order isomorphism `rank : F ≃o I`. -/
def transferEdge {n : ℕ} {F I : Type*} [Preorder F] [Preorder I]
    (rank : F ≃o I) (e : GenMonotoneEdge n F) : GenMonotoneEdge n I where
  src := e.src
  dst := e.dst
  cap := fun z => rank (e.cap (rank.symm z))
  mono := fun _ _ h => rank.monotone (e.mono (rank.symm.monotone h))

theorem satisfiesGen_transferEdge_iff {n : ℕ} {F I : Type*} [Preorder F] [Preorder I]
    (rank : F ≃o I) (e : GenMonotoneEdge n F) (x : Fin n → F) :
    SatisfiesGen (transferEdge rank e) (rank ∘ x) ↔ SatisfiesGen e x := by
  simp [SatisfiesGen, transferEdge]

theorem satisfiesAllGen_transfer_iff {n : ℕ} {F I : Type*} [Preorder F] [Preorder I]
    (rank : F ≃o I) (E : List (GenMonotoneEdge n F)) (x : Fin n → F) :
    SatisfiesAllGen (E.map (transferEdge rank)) (rank ∘ x) ↔ SatisfiesAllGen E x := by
  constructor
  · intro h e he
    exact (satisfiesGen_transferEdge_iff rank e x).mp
      (h (transferEdge rank e) (List.mem_map.mpr ⟨e, he, rfl⟩))
  · intro h e' he'
    rcases List.mem_map.mp he' with ⟨e, he, rfl⟩
    exact (satisfiesGen_transferEdge_iff rank e x).mpr (h e he)

/-- **Zero-Loss Order-Isomorphism Feasibility Transfer (`feasibleGen_transfer_iff`):**
For any strictly order-preserving bijection `rank : F ≃o I` (e.g., representable IEEE-754 float grid
to integer/finite bit-ranks), `rank ∘ x` is `I`-feasible iff `x` is `F`-feasible. -/
theorem feasibleGen_transfer_iff {n : ℕ} {F I : Type*} [Preorder F] [Preorder I]
    (rank : F ≃o I) (E : List (GenMonotoneEdge n F)) (lo hi x : Fin n → F) :
    FeasibleGen (E.map (transferEdge rank)) (rank ∘ lo) (rank ∘ hi) (rank ∘ x) ↔
      FeasibleGen E lo hi x := by
  simp only [FeasibleGen, Function.comp_apply, rank.le_iff_le, satisfiesAllGen_transfer_iff]

/-- **Exact Existence Transfer (`exists_feasibleGen_transfer_iff`):**
A monotone system has a feasible solution in `F` iff its rank-transferred system has one in `I`. -/
theorem exists_feasibleGen_transfer_iff {n : ℕ} {F I : Type*} [Preorder F] [Preorder I]
    (rank : F ≃o I) (E : List (GenMonotoneEdge n F)) (lo hi : Fin n → F) :
    (∃ x : Fin n → F, FeasibleGen E lo hi x) ↔
      ∃ r : Fin n → I, FeasibleGen (E.map (transferEdge rank)) (rank ∘ lo) (rank ∘ hi) r := by
  constructor
  · rintro ⟨x, hx⟩
    exact ⟨rank ∘ x, (feasibleGen_transfer_iff rank E lo hi x).mpr hx⟩
  · rintro ⟨r, hr⟩
    refine ⟨rank.symm ∘ r, (feasibleGen_transfer_iff rank E lo hi (rank.symm ∘ r)).mp ?_⟩
    have hcomp : rank ∘ (rank.symm ∘ r) = r := by funext i; simp
    simpa [hcomp] using hr

/-- **Exact Greatest-Solution Transfer (`isGreatestGen_transfer_iff`):**
`x` is the greatest feasible `F`-solution in `[lo, hi]` if and only if `rank ∘ x` is the greatest
feasible `I`-solution in `[rank ∘ lo, rank ∘ hi]`. -/
theorem isGreatestGen_transfer_iff {n : ℕ} {F I : Type*} [Preorder F] [Preorder I]
    (rank : F ≃o I) (E : List (GenMonotoneEdge n F)) (lo hi x : Fin n → F) :
    IsGreatestGen E lo hi x ↔
      IsGreatestGen (E.map (transferEdge rank)) (rank ∘ lo) (rank ∘ hi) (rank ∘ x) := by
  constructor
  · rintro ⟨hx, hmax⟩
    refine ⟨(feasibleGen_transfer_iff rank E lo hi x).mpr hx, fun r hr i => ?_⟩
    have hcomp : rank ∘ (rank.symm ∘ r) = r := by funext j; simp
    have hfeas : FeasibleGen E lo hi (rank.symm ∘ r) :=
      (feasibleGen_transfer_iff rank E lo hi (rank.symm ∘ r)).mp (by simpa [hcomp] using hr)
    have hle := hmax (rank.symm ∘ r) hfeas i
    have hle' := rank.monotone hle
    simpa using hle'
  · rintro ⟨hr, hmax⟩
    refine ⟨(feasibleGen_transfer_iff rank E lo hi x).mp hr, fun y hy i => ?_⟩
    have hle := hmax (rank ∘ y) ((feasibleGen_transfer_iff rank E lo hi y).mpr hy) i
    exact (rank.le_iff_le).mp hle

/-- **Galois Cap Monotonicity:** Under any Galois adjunction `val k ≤ x ↔ k ≤ floorRank x`,
discretizing any real monotone cap `f : ℝ → ℝ` yields a monotone rank cap `k ↦ floorRank (f (val k))`. -/
theorem galois_cap_monotone {I : Type*} [Preorder I] {val : I → ℝ} {floorRank : ℝ → I}
    (hgc : GaloisConnection val floorRank) {f : ℝ → ℝ} (hf : Monotone f) :
    Monotone (fun k : I => floorRank (f (val k))) :=
  fun _ _ h => hgc.monotone_u (hf (hgc.monotone_l h))

/-- **Zero-Imprecision Galois Equivalence (Campion POPL 2026 / `ED10`):**
On every representable grid point `r : Fin n → I`, the discretized rank inequality
`r dst ≤ floorRank (f (val (r src)))` is **exact** (`imprecision = 0`) relative to the real
constraint `val (r dst) ≤ f (val (r src))`. -/
theorem galois_zero_imprecision_iff {n : ℕ} {I : Type*} [Preorder I] {val : I → ℝ}
    {floorRank : ℝ → I} (hgc : GaloisConnection val floorRank) (src dst : Fin n)
    (f : ℝ → ℝ) (r : Fin n → I) :
    val (r dst) ≤ f (val (r src)) ↔ r dst ≤ floorRank (f (val (r src))) :=
  hgc (r dst) (f (val (r src)))

/-- Convert a finite family of real monotone constraints `(src, dst, f)` into exact integer-rank
`MonotonePolicyLattice.MonotoneEdge n` constraints via a Galois adjunction `(val, floorRank)`. -/
def galoisEdgeList {n K : ℕ} {val : ℤ → ℝ} {floorRank : ℝ → ℤ}
    (hgc : GaloisConnection val floorRank) (src dst : Fin K → Fin n)
    (f : Fin K → ℝ → ℝ) (hf : ∀ k : Fin K, Monotone (f k)) : List (MonotoneEdge n) :=
  (List.finRange K).map (fun k =>
    ⟨src k, dst k, fun z => floorRank (f k (val z)), galois_cap_monotone hgc (hf k)⟩)

/-- **Exact Real-to-Lattice Feasibility Transfer:** For strictly monotone float decoding
`val : ℤ → ℝ` with right-adjoint floor `floorRank : ℝ → ℤ`, a rank vector `r : Fin n → ℤ` satisfies
the exact real box and real monotone constraints iff `Feasible (galoisEdgeList ...) lo hi r`. -/
theorem galois_real_feasible_iff_lattice_feasible {n K : ℕ} {val : ℤ → ℝ} {floorRank : ℝ → ℤ}
    (hgc : GaloisConnection val floorRank) (hstrict : StrictMono val)
    (src dst : Fin K → Fin n) (f : Fin K → ℝ → ℝ) (hf : ∀ k : Fin K, Monotone (f k))
    (lo hi r : Fin n → ℤ) :
    ((∀ i : Fin n, val (lo i) ≤ val (r i)) ∧
      (∀ i : Fin n, val (r i) ≤ val (hi i)) ∧
      (∀ k : Fin K, val (r (dst k)) ≤ f k (val (r (src k))))) ↔
    Feasible (galoisEdgeList hgc src dst f hf) lo hi r := by
  have hsat_iff :
      (∀ k : Fin K, val (r (dst k)) ≤ f k (val (r (src k)))) ↔
        SatisfiesAll (galoisEdgeList hgc src dst f hf) r := by
    constructor
    · intro h e he
      rcases List.mem_map.mp he with ⟨k, _, rfl⟩
      exact (galois_zero_imprecision_iff hgc (src k) (dst k) (f k) r).mp (h k)
    · intro h k
      have hmem :
          (⟨src k, dst k, fun z => floorRank (f k (val z)), galois_cap_monotone hgc (hf k)⟩ :
            MonotoneEdge n) ∈ galoisEdgeList hgc src dst f hf :=
        List.mem_map.mpr ⟨k, List.mem_finRange k, rfl⟩
      exact (galois_zero_imprecision_iff hgc (src k) (dst k) (f k) r).mpr (h _ hmem)
  simp only [Feasible, LeVec, hstrict.le_iff_le, hsat_iff]

/-- **Exact Greatest-Solution Galois Transfer:** `r*` maximizes every coordinate in `ℝ` among all
real-feasible representable vectors in `[val ∘ lo, val ∘ hi]` if and only if `r*` is the greatest
`MonotonePolicyLattice` solution in `[lo, hi]`. -/
theorem galois_greatest_real_iff_greatest_lattice {n K : ℕ} {val : ℤ → ℝ} {floorRank : ℝ → ℤ}
    (hgc : GaloisConnection val floorRank) (hstrict : StrictMono val)
    (src dst : Fin K → Fin n) (f : Fin K → ℝ → ℝ) (hf : ∀ k : Fin K, Monotone (f k))
    (lo hi r : Fin n → ℤ) :
    (((∀ i, val (lo i) ≤ val (r i)) ∧ (∀ i, val (r i) ≤ val (hi i)) ∧
        (∀ k, val (r (dst k)) ≤ f k (val (r (src k))))) ∧
      ∀ y : Fin n → ℤ,
        ((∀ i, val (lo i) ≤ val (y i)) ∧ (∀ i, val (y i) ≤ val (hi i)) ∧
          (∀ k, val (y (dst k)) ≤ f k (val (y (src k))))) →
        ∀ i, val (y i) ≤ val (r i)) ↔
    (Feasible (galoisEdgeList hgc src dst f hf) lo hi r ∧
      ∀ y : Fin n → ℤ, Feasible (galoisEdgeList hgc src dst f hf) lo hi y → LeVec y r) := by
  have hiff := galois_real_feasible_iff_lattice_feasible hgc hstrict src dst f hf lo hi
  constructor
  · rintro ⟨hr, hmax⟩
    refine ⟨(hiff r).mp hr, fun y hy i => ?_⟩
    exact hstrict.le_iff_le.mp (hmax y ((hiff y).mpr hy) i)
  · rintro ⟨hr, hmax⟩
    refine ⟨(hiff r).mpr hr, fun y hy i => ?_⟩
    exact hstrict.le_iff_le.mpr (hmax y ((hiff y).mp hy) i)

/-- **End-to-End Zero-Imprecision Finite-Step Decision Theorem (`galois_box_dichotomy_complete`):**
Combining Galois zero-imprecision transfer with `box_dichotomy_complete`, iterating `stepAll` on
`galoisEdgeList` for `boxPotential lo hi + 1` steps decides real representable-float feasibility
EXACTLY (zero abstraction gap) and returns either the exact greatest representable-float solution or
a complete infeasibility certificate. -/
theorem galois_box_dichotomy_complete {n K : ℕ} {val : ℤ → ℝ} {floorRank : ℝ → ℤ}
    (hgc : GaloisConnection val floorRank) (hstrict : StrictMono val)
    (src dst : Fin K → Fin n) (f : Fin K → ℝ → ℝ) (hf : ∀ k : Fin K, Monotone (f k))
    (lo hi : Fin n → ℤ) :
    (∃ r : Fin n → ℤ,
      (∀ i : Fin n, val (lo i) ≤ val (r i)) ∧
      (∀ i : Fin n, val (r i) ≤ val (hi i)) ∧
      (∀ k : Fin K, val (r (dst k)) ≤ f k (val (r (src k))))) ↔
    LeVec lo (((stepAll (galoisEdgeList hgc src dst f hf))^[boxPotential lo hi + 1]) hi) := by
  calc (∃ r : Fin n → ℤ,
        (∀ i : Fin n, val (lo i) ≤ val (r i)) ∧
        (∀ i : Fin n, val (r i) ≤ val (hi i)) ∧
        (∀ k : Fin K, val (r (dst k)) ≤ f k (val (r (src k)))))
      ↔ ∃ r : Fin n → ℤ, Feasible (galoisEdgeList hgc src dst f hf) lo hi r :=
        exists_congr (fun r => galois_real_feasible_iff_lattice_feasible hgc hstrict src dst f hf lo hi r)
    _ ↔ LeVec lo (((stepAll (galoisEdgeList hgc src dst f hf))^[boxPotential lo hi + 1]) hi) :=
        feasible_iff_iterate_ge_lo (galoisEdgeList hgc src dst f hf) lo hi

end GaloisRankTransfer

end ExactNumerics.DBM.GaloisRankTransfer
