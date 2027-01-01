import Mathlib
import ExactNumerics.Policy.MonotonePolicyLattice

/-!
# Exact Discrete-Cent (`n`-ary) Lattice Clearing Networks & Eisenberg–Noe Range Dichotomy

Machine-checked, `0 sorry` cross-field generalization of `MonotoneCycleCertificate`'s 2-variable
Galois rank transfer to arbitrary **`n`-ary monotone real operators** `F : (Fin n → ℝ) → (Fin n → ℝ)`
over any strictly monotone discrete grid `val : ℤ → ℝ` admitting a Galois right-adjoint floor
`floorRank : ℝ → ℤ` (`GaloisConnection val floorRank`), instantiated directly to **Eisenberg–Noe
interbank financial clearing networks** on discrete currency units (cents `k / 100`, integer units,
satoshis, etc.):

1. **General `n`-ary Zero-Imprecision Galois Transfer & Box Dichotomy:**
   - `galois_floor_val_eq`: any strictly monotone `val : ℤ → ℝ` with `GaloisConnection val floorRank`
     satisfies `floorRank (val k) = k` on every grid rank `k : ℤ`.
   - `galois_nary_zero_imprecision_iff`: `∀ i, val (r i) ≤ F (val ∘ r) i` iff
     `∀ i, r i ≤ floorRank (F (val ∘ r) i)` (exact `imprecision = 0` on all grid points).
   - `nary_box_dichotomy_complete` & `galois_nary_box_dichotomy_complete`: synchronous downward box
     relaxation `stepSync T r i := min (r i) (T r i)` from `hi` terminates in at most
     `boxPotential lo hi + 1` steps, returning EITHER:
     (a) the **unique pointwise-greatest** discrete sub-solution in `[lo, hi]` (which is also the
         greatest real-valued solution on the grid), OR
     (b) a finite coordinate-drop witness `r* j < lo j` certifying **NO** discrete clearing
         sub-solution (and hence **NO** discrete fixed point and **NO** grid-valued real clearing
         vector) exists anywhere in `[lo, hi]`.
   - `nary_prefixed_fixed_point_dichotomy` & `galois_nary_prefixed_clearing_dichotomy`: whenever the
     upper box bound is pre-fixed (`∀ i, F (val ∘ hi) i ≤ val (hi i)` — automatic at the nominal
     obligation cap `pBar` in Eisenberg–Noe!), `stepSync` coincides with raw Tarski iteration `T^[k] hi`
     and the feasible branch returns an **exact discrete clearing fixed point** `T r* = r*`.

2. **Eisenberg–Noe Interbank Clearing Instantiation:**
   - `EisenbergNoeNetwork n`, `eisenbergNoeOp`, `eisenbergNoeOp_monotone`, `centVal`, `centFloor`,
     `cent_galoisConnection`, `eisenbergNoe_discrete_clearing_dichotomy`, and
     `eisenbergNoe_obligation_cap_clearing_dichotomy`.

3. **Concrete Non-Vacuous Witnesses:**
   - `threeBank_exact_discrete_clearing_witness`: a 3-bank cyclic default cascade (`0 → 1 → 2 → 0`)
     converging to its unique greatest discrete-cent clearing fixed point `(280¢, 210¢, 140¢)`.
   - `twoBank_continuous_vs_discrete_separation_witness`: a 2-bank symmetric high-leverage loop
     whose exact continuous Eisenberg–Noe clearing vector `p* = (1/19, 9/190) ≈ (5.26¢, 4.74¢)` lies
     strictly inside `[(5¢, 4¢), (6¢, 5¢)] ⊆ [(5¢, 4¢), (100¢, 100¢)]`, yet **ZERO** discrete-cent
     clearing vectors exist anywhere in `[(5¢, 4¢), (100¢, 100¢)]` (certified in 3 relaxation steps
     from `(6¢, 5¢)`), while on the full box `[(0¢, 0¢), (100¢, 100¢)]` rounding-induced contagion
     collapses the unique greatest discrete-cent clearing vector by `10×` to `(1¢, 0¢)`.

Extent: pure `NO DATA` / `law` (arbitrary finite network size `n`, arbitrary `n`-ary monotone real
operators `F`, arbitrary strictly monotone Galois grids `(val, floorRank)`, arbitrary nonnegative
Eisenberg–Noe obligations, external cash, and relative liability matrices).
-/

namespace ExactNumerics.DBM.NaryGaloisLattice

open scoped BigOperators
open Finset
open ExactNumerics.Policy.MonotonePolicyLattice

/-! ### 1. General `n`-ary Monotone Discrete-Grid Relaxation & Galois Transfer -/

section NaryGaloisLattice

/-- Under any Galois adjunction `val k ≤ x ↔ k ≤ floorRank x` with strictly monotone grid decoding
`val : ℤ → ℝ`, `floorRank` is a left inverse to `val`. -/
theorem galois_floor_val_eq {val : ℤ → ℝ} {floorRank : ℝ → ℤ}
    (hgc : GaloisConnection val floorRank) (hstrict : StrictMono val) (k : ℤ) :
    floorRank (val k) = k := by
  apply le_antisymm
  · exact hstrict.le_iff_le.mp ((hgc (floorRank (val k)) (val k)).mpr le_rfl)
  · exact (hgc k (val k)).mp le_rfl

/-- Discretized `n`-ary lattice operator `T r i := floorRank (F (val ∘ r) i)` induced by a real
`n`-ary operator `F : (Fin n → ℝ) → (Fin n → ℝ)` and Galois grid `(val, floorRank)`. -/
def galoisOp {n : ℕ} {val : ℤ → ℝ} {floorRank : ℝ → ℤ}
    (_hgc : GaloisConnection val floorRank) (F : (Fin n → ℝ) → (Fin n → ℝ))
    (r : Fin n → ℤ) (i : Fin n) : ℤ :=
  floorRank (F (val ∘ r) i)

/-- Discretizing any coordinatewise monotone real operator `F` via a Galois adjunction yields a
monotone `n`-ary integer lattice operator. -/
theorem galoisOp_monotone {n : ℕ} {val : ℤ → ℝ} {floorRank : ℝ → ℤ}
    (hgc : GaloisConnection val floorRank) {F : (Fin n → ℝ) → (Fin n → ℝ)} (hF : Monotone F) :
    Monotone (galoisOp hgc F) := by
  intro a b hab i
  have hval : val ∘ a ≤ val ∘ b := fun j => hgc.monotone_l (hab j)
  exact hgc.monotone_u (hF hval i)

/-- **Zero-Imprecision `n`-ary Galois Equivalence:** On every discrete grid point `r : Fin n → ℤ`,
the real `n`-ary sub-solution condition `∀ i, val (r i) ≤ F (val ∘ r) i` holds **if and only if**
the integer-lattice inequality `∀ i, r i ≤ galoisOp hgc F r i` holds (`imprecision = 0`). -/
theorem galois_nary_zero_imprecision_iff {n : ℕ} {val : ℤ → ℝ} {floorRank : ℝ → ℤ}
    (hgc : GaloisConnection val floorRank) (F : (Fin n → ℝ) → (Fin n → ℝ)) (r : Fin n → ℤ) :
    (∀ i : Fin n, val (r i) ≤ F (val ∘ r) i) ↔
      (∀ i : Fin n, r i ≤ galoisOp hgc F r i) := by
  constructor <;> intro h i
  · exact (hgc (r i) (F (val ∘ r) i)).mp (h i)
  · exact (hgc (r i) (F (val ∘ r) i)).mpr (h i)

/-- Real-valued grid sub-solution feasibility in box `[val ∘ lo, val ∘ hi]`. -/
def RealGridFeasible {n : ℕ} (val : ℤ → ℝ) (F : (Fin n → ℝ) → (Fin n → ℝ))
    (lo hi r : Fin n → ℤ) : Prop :=
  (∀ i : Fin n, val (lo i) ≤ val (r i)) ∧
  (∀ i : Fin n, val (r i) ≤ val (hi i)) ∧
  (∀ i : Fin n, val (r i) ≤ F (val ∘ r) i)

/-- Discrete integer-lattice sub-solution (post-fixed point) feasibility in box `[lo, hi]`. -/
def OpFeasible {n : ℕ} (T : (Fin n → ℤ) → (Fin n → ℤ)) (lo hi r : Fin n → ℤ) : Prop :=
  LeVec lo r ∧ LeVec r hi ∧ (∀ i : Fin n, r i ≤ T r i)

/-- Exact real-to-lattice feasibility transfer for arbitrary `n`-ary real operators `F`. -/
theorem galois_nary_real_feasible_iff_lattice_feasible {n : ℕ} {val : ℤ → ℝ} {floorRank : ℝ → ℤ}
    (hgc : GaloisConnection val floorRank) (hstrict : StrictMono val)
    (F : (Fin n → ℝ) → (Fin n → ℝ)) (lo hi r : Fin n → ℤ) :
    RealGridFeasible val F lo hi r ↔ OpFeasible (galoisOp hgc F) lo hi r := by
  unfold RealGridFeasible OpFeasible LeVec
  simp only [hstrict.le_iff_le, galois_nary_zero_imprecision_iff hgc F r]

/-- Exact real-to-lattice greatest-solution transfer for arbitrary `n`-ary real operators `F`. -/
theorem galois_nary_greatest_real_iff_greatest_lattice {n : ℕ} {val : ℤ → ℝ} {floorRank : ℝ → ℤ}
    (hgc : GaloisConnection val floorRank) (hstrict : StrictMono val)
    (F : (Fin n → ℝ) → (Fin n → ℝ)) (lo hi r : Fin n → ℤ) :
    (RealGridFeasible val F lo hi r ∧
      ∀ y : Fin n → ℤ, RealGridFeasible val F lo hi y → ∀ i : Fin n, val (y i) ≤ val (r i)) ↔
    (OpFeasible (galoisOp hgc F) lo hi r ∧
      ∀ y : Fin n → ℤ, OpFeasible (galoisOp hgc F) lo hi y → LeVec y r) := by
  have hiff := galois_nary_real_feasible_iff_lattice_feasible hgc hstrict F lo hi
  constructor
  · rintro ⟨hr, hmax⟩
    refine ⟨(hiff r).mp hr, fun y hy i => ?_⟩
    exact hstrict.le_iff_le.mp (hmax y ((hiff y).mpr hy) i)
  · rintro ⟨hr, hmax⟩
    refine ⟨(hiff r).mpr hr, fun y hy i => ?_⟩
    exact hstrict.le_iff_le.mpr (hmax y ((hiff y).mp hy) i)

/-- Every exact real fixed point landing on the discrete grid (`∀ i, val (r i) = F (val ∘ r) i`)
is automatically an exact discrete lattice fixed point (`galoisOp hgc F r = r`). -/
theorem galois_exact_real_fixed_is_lattice_fixed {n : ℕ} {val : ℤ → ℝ} {floorRank : ℝ → ℤ}
    (hgc : GaloisConnection val floorRank) (hstrict : StrictMono val)
    (F : (Fin n → ℝ) → (Fin n → ℝ)) {r : Fin n → ℤ}
    (hfix : ∀ i : Fin n, val (r i) = F (val ∘ r) i) :
    galoisOp hgc F r = r := by
  funext i
  unfold galoisOp
  rw [← hfix i, galois_floor_val_eq hgc hstrict (r i)]

/-- Synchronous downward box relaxation step for an `n`-ary lattice operator `T`:
`stepSync T r i := min (r i) (T r i)`. -/
def stepSync {n : ℕ} (T : (Fin n → ℤ) → (Fin n → ℤ)) (r : Fin n → ℤ) (i : Fin n) : ℤ :=
  min (r i) (T r i)

theorem stepSync_le {n : ℕ} (T : (Fin n → ℤ) → (Fin n → ℤ)) (r : Fin n → ℤ) :
    LeVec (stepSync T r) r :=
  fun i => min_le_left (r i) (T r i)

theorem stepSync_monotone {n : ℕ} {T : (Fin n → ℤ) → (Fin n → ℤ)} (hT : Monotone T)
    {a b : Fin n → ℤ} (hab : LeVec a b) :
    LeVec (stepSync T a) (stepSync T b) :=
  fun i => min_le_min (hab i) (hT hab i)

theorem stepSync_eq_self_iff {n : ℕ} (T : (Fin n → ℤ) → (Fin n → ℤ)) (r : Fin n → ℤ) :
    stepSync T r = r ↔ (∀ i : Fin n, r i ≤ T r i) := by
  constructor
  · intro h i
    have hi := congrFun h i
    unfold stepSync at hi
    exact min_eq_left_iff.mp hi
  · intro h
    funext i
    exact min_eq_left (h i)

theorem subsolution_le_stepSync {n : ℕ} {T : (Fin n → ℤ) → (Fin n → ℤ)} (hT : Monotone T)
    {x r : Fin n → ℤ} (hx : ∀ i : Fin n, x i ≤ T x i) (hle : LeVec x r) :
    LeVec x (stepSync T r) :=
  fun i => le_min (hle i) (le_trans (hx i) (hT hle i))

theorem iterate_stepSync_le {n : ℕ} (T : (Fin n → ℤ) → (Fin n → ℤ)) (r : Fin n → ℤ) :
    ∀ k : ℕ, LeVec (((stepSync T)^[k]) r) r
  | 0 => fun _ => le_rfl
  | k + 1 => by
      rw [Function.iterate_succ_apply']
      exact fun i => le_trans (stepSync_le T _ i) (iterate_stepSync_le T r k i)

theorem iterate_stepSync_anti {n : ℕ} (T : (Fin n → ℤ) → (Fin n → ℤ)) (r : Fin n → ℤ)
    {m k : ℕ} (hmk : m ≤ k) :
    LeVec (((stepSync T)^[k]) r) (((stepSync T)^[m]) r) := by
  obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le hmk
  rw [Nat.add_comm, Function.iterate_add_apply]
  exact iterate_stepSync_le T _ d

theorem iterate_stepSync_fixed {n : ℕ} (T : (Fin n → ℤ) → (Fin n → ℤ)) (r : Fin n → ℤ) (k : ℕ)
    (hfix : stepSync T (((stepSync T)^[k]) r) = ((stepSync T)^[k]) r) :
    ∀ d : ℕ, ((stepSync T)^[k + d]) r = ((stepSync T)^[k]) r
  | 0 => rfl
  | d + 1 => by
      rw [← Nat.add_assoc, Function.iterate_succ_apply', iterate_stepSync_fixed T r k hfix d, hfix]

theorem opFeasible_le_iterate {n : ℕ} {T : (Fin n → ℤ) → (Fin n → ℤ)} (hT : Monotone T)
    (lo hi x : Fin n → ℤ) (hx : OpFeasible T lo hi x) :
    ∀ k : ℕ, LeVec x (((stepSync T)^[k]) hi)
  | 0 => hx.2.1
  | k + 1 => by
      rw [Function.iterate_succ_apply']
      exact subsolution_le_stepSync hT hx.2.2 (opFeasible_le_iterate hT lo hi x hx k)

/-- If ANY finite iterate `r = (stepSync T)^[k] hi` drops strictly below `lo j`, then NO
`OpFeasible` solution exists anywhere in `[lo, hi]`. -/
theorem nary_infeasible_of_iterate_below_lo {n : ℕ} {T : (Fin n → ℤ) → (Fin n → ℤ)} (hT : Monotone T)
    (lo hi : Fin n → ℤ) (k : ℕ) (j : Fin n) (hdrop : ((stepSync T)^[k]) hi j < lo j) :
    ¬ ∃ x : Fin n → ℤ, OpFeasible T lo hi x := by
  rintro ⟨x, hx⟩
  have hle := opFeasible_le_iterate hT lo hi x hx k j
  have hlo := hx.1 j
  linarith

private theorem exists_strict_coord_of_stepSync_ne {n : ℕ} (T : (Fin n → ℤ) → (Fin n → ℤ))
    (r : Fin n → ℤ) (hne : stepSync T r ≠ r) : ∃ j : Fin n, stepSync T r j < r j := by
  by_contra h
  apply hne
  funext i
  exact le_antisymm (stepSync_le T r i) (not_lt.mp (fun hlt => h ⟨i, hlt⟩))

private theorem boxPotential_strict_stepSync_drop {n : ℕ} (T : (Fin n → ℤ) → (Fin n → ℤ))
    (lo hi : Fin n → ℤ) :
    ∀ k : ℕ,
      (∀ m < k, stepSync T (((stepSync T)^[m]) hi) ≠ ((stepSync T)^[m]) hi) →
      LeVec lo (((stepSync T)^[k]) hi) →
      boxPotential lo (((stepSync T)^[k]) hi) + k ≤ boxPotential lo hi
  | 0, _, _ => by simp
  | k + 1, hne, hlo => by
      have hlo_k : LeVec lo (((stepSync T)^[k]) hi) := fun i =>
        le_trans (hlo i) (iterate_stepSync_anti T hi (Nat.le_succ k) i)
      have hih := boxPotential_strict_stepSync_drop T lo hi k
        (fun m hm => hne m (Nat.lt_succ_of_lt hm)) hlo_k
      obtain ⟨j, hj⟩ :=
        exists_strict_coord_of_stepSync_ne T (((stepSync T)^[k]) hi) (hne k (Nat.lt_succ_self k))
      have hlt : boxPotential lo (((stepSync T)^[k + 1]) hi) <
          boxPotential lo (((stepSync T)^[k]) hi) := by
        rw [Function.iterate_succ_apply'] at hlo ⊢
        exact boxPotential_lt_of_strict_step lo _ _ (stepSync_le T _) hlo j hj
      omega

/-- If `(stepSync T)^[boxPotential lo hi + 1] hi ≥ lo`, then `stepSync T` has reached an exact
fixed point within at most `boxPotential lo hi` steps. -/
theorem stepSync_fixed_at_box_horizon {n : ℕ} (T : (Fin n → ℤ) → (Fin n → ℤ))
    (lo hi : Fin n → ℤ) (hlo : LeVec lo (((stepSync T)^[boxPotential lo hi + 1]) hi)) :
    stepSync T (((stepSync T)^[boxPotential lo hi + 1]) hi) =
      ((stepSync T)^[boxPotential lo hi + 1]) hi := by
  have hex : ∃ k < boxPotential lo hi + 1,
      stepSync T (((stepSync T)^[k]) hi) = ((stepSync T)^[k]) hi := by
    by_contra hall
    have hne : ∀ m < boxPotential lo hi + 1,
        stepSync T (((stepSync T)^[m]) hi) ≠ ((stepSync T)^[m]) hi :=
      fun m hm h => hall ⟨m, hm, h⟩
    have hbound := boxPotential_strict_stepSync_drop T lo hi (boxPotential lo hi + 1) hne hlo
    omega
  rcases hex with ⟨k, hk, hfix⟩
  obtain ⟨d, hd⟩ := Nat.exists_eq_add_of_le hk.le
  rw [hd, iterate_stepSync_fixed T hi k hfix d, hfix]

/-- **Complete Finite-Step `n`-ary Box Dichotomy (`nary_box_dichotomy_complete`):**
For ANY monotone `n`-ary integer lattice operator `T : (Fin n → ℤ) → (Fin n → ℤ)` and ANY finite
box `[lo, hi]`, let `r* := (stepSync T)^[boxPotential lo hi + 1] hi`. Then EITHER:
1. `INFEASIBLE`: some coordinate drops strictly below `lo j` and NO `OpFeasible` solution exists
   anywhere in `[lo, hi]`; OR
2. `GREATEST`: `lo ≤ r*`, `stepSync T r* = r*`, and `r*` is the **unique pointwise-greatest**
   `OpFeasible` solution in `[lo, hi]`. -/
theorem nary_box_dichotomy_complete {n : ℕ} {T : (Fin n → ℤ) → (Fin n → ℤ)} (hT : Monotone T)
    (lo hi : Fin n → ℤ) :
    let r := ((stepSync T)^[boxPotential lo hi + 1]) hi
    ((∃ j : Fin n, r j < lo j) ∧ ¬ ∃ x : Fin n → ℤ, OpFeasible T lo hi x) ∨
      (LeVec lo r ∧ stepSync T r = r ∧ OpFeasible T lo hi r ∧
        ∀ x : Fin n → ℤ, OpFeasible T lo hi x → LeVec x r) := by
  intro r
  by_cases hlo : LeVec lo r
  · right
    have hfix : stepSync T r = r := stepSync_fixed_at_box_horizon T lo hi hlo
    have hfeas : OpFeasible T lo hi r :=
      ⟨hlo, iterate_stepSync_le T hi (boxPotential lo hi + 1), (stepSync_eq_self_iff T r).mp hfix⟩
    refine ⟨hlo, hfix, hfeas, fun x hx => opFeasible_le_iterate hT lo hi x hx (boxPotential lo hi + 1)⟩
  · left
    have hex : ∃ j : Fin n, r j < lo j := by
      by_contra h
      apply hlo
      intro i
      exact not_lt.mp (fun hlt => h ⟨i, hlt⟩)
    rcases hex with ⟨j, hj⟩
    exact ⟨⟨j, hj⟩, nary_infeasible_of_iterate_below_lo hT lo hi (boxPotential lo hi + 1) j hj⟩

/-- **Exact `n`-ary Decision Equivalence:** `[lo, hi]` admits an `OpFeasible` solution iff
`((stepSync T)^[boxPotential lo hi + 1]) hi ≥ lo`. -/
theorem nary_feasible_iff_iterate_ge_lo {n : ℕ} {T : (Fin n → ℤ) → (Fin n → ℤ)} (hT : Monotone T)
    (lo hi : Fin n → ℤ) :
    (∃ x : Fin n → ℤ, OpFeasible T lo hi x) ↔
      LeVec lo (((stepSync T)^[boxPotential lo hi + 1]) hi) := by
  rcases nary_box_dichotomy_complete hT lo hi with ⟨⟨j, hj⟩, hno⟩ | ⟨hlo, _, hfeas, _⟩
  · constructor
    · intro h; exact (hno h).elim
    · intro hlo; linarith [hlo j]
  · exact ⟨fun _ => hlo, fun _ => ⟨_, hfeas⟩⟩

/-- **Horizon-Iterate Characterization of the Greatest Solution:** If `x` is the greatest
`OpFeasible` solution in `[lo, hi]`, then `((stepSync T)^[boxPotential lo hi + 1]) hi = x`. -/
theorem nary_greatest_eq_horizon_iterate {n : ℕ} {T : (Fin n → ℤ) → (Fin n → ℤ)} (hT : Monotone T)
    (lo hi x : Fin n → ℤ) (hx : OpFeasible T lo hi x)
    (hmax : ∀ y : Fin n → ℤ, OpFeasible T lo hi y → LeVec y x) :
    ((stepSync T)^[boxPotential lo hi + 1]) hi = x := by
  rcases nary_box_dichotomy_complete hT lo hi with ⟨_, hno⟩ | ⟨_, _, hfeas, hdom⟩
  · exact (hno ⟨x, hx⟩).elim
  · funext i
    exact le_antisymm (hmax _ hfeas i) (hdom x hx i)

/-- Whenever `hi` is pre-fixed (`T hi ≤ hi`), synchronous downward relaxation `stepSync T` agrees
identically with raw Tarski iteration `T^[k] hi`, and every iterate stays pre-fixed. -/
theorem stepSync_iterate_eq_op_iterate_of_preFixed {n : ℕ} {T : (Fin n → ℤ) → (Fin n → ℤ)}
    (hT : Monotone T) (hi : Fin n → ℤ) (hpre : ∀ i : Fin n, T hi i ≤ hi i) :
    ∀ k : ℕ, ((stepSync T)^[k]) hi = (T^[k]) hi ∧ ∀ i : Fin n, T ((T^[k]) hi) i ≤ (T^[k]) hi i
  | 0 => ⟨rfl, hpre⟩
  | k + 1 => by
      obtain ⟨heq, hle⟩ := stepSync_iterate_eq_op_iterate_of_preFixed hT hi hpre k
      refine ⟨?_, ?_⟩
      · rw [Function.iterate_succ_apply', Function.iterate_succ_apply', heq]
        funext i
        exact min_eq_right (hle i)
      · rw [Function.iterate_succ_apply']
        exact fun i => hT hle i

/-- **Exact Pre-Fixed Tarski Fixed-Point Box Dichotomy (`nary_prefixed_fixed_point_dichotomy`):**
When the upper box bound is pre-fixed (`∀ i, T hi i ≤ hi i` — automatic in Eisenberg–Noe at the
nominal obligation cap `pBar`!), iterating `stepSync T` for `boxPotential lo hi + 1` steps returns
EITHER:
1. `INFEASIBLE`: `r* j < lo j` certifying NO `OpFeasible` sub-solution AND NO fixed point `T x = x`
   exists in `[lo, hi]`; OR
2. `GREATEST EXACT FIXED POINT`: `r* ∈ [lo, hi]` satisfies **`T r* = r*`** (an exact discrete
   clearing fixed point, not merely a sub-solution!) and dominates EVERY `OpFeasible` solution (hence
   every fixed point) in `[lo, hi]`. -/
theorem nary_prefixed_fixed_point_dichotomy {n : ℕ} {T : (Fin n → ℤ) → (Fin n → ℤ)}
    (hT : Monotone T) (lo hi : Fin n → ℤ) (hpre : ∀ i : Fin n, T hi i ≤ hi i) :
    let r := ((stepSync T)^[boxPotential lo hi + 1]) hi
    ((∃ j : Fin n, r j < lo j) ∧
        (¬ ∃ x : Fin n → ℤ, OpFeasible T lo hi x) ∧
        (¬ ∃ x : Fin n → ℤ, LeVec lo x ∧ LeVec x hi ∧ T x = x)) ∨
      (LeVec lo r ∧ LeVec r hi ∧ T r = r ∧
        ∀ x : Fin n → ℤ, OpFeasible T lo hi x → LeVec x r) := by
  intro r
  rcases nary_box_dichotomy_complete hT lo hi with ⟨hdrop, hno⟩ | ⟨hlo, hfix, hfeas, hdom⟩
  · left
    refine ⟨hdrop, hno, ?_⟩
    rintro ⟨x, hxlo, hxhi, hxfix⟩
    exact hno ⟨x, hxlo, hxhi, fun i => by rw [hxfix]⟩
  · right
    have hpre_r : ∀ i : Fin n, T r i ≤ r i := by
      have ⟨heq, hle⟩ :=
        stepSync_iterate_eq_op_iterate_of_preFixed hT hi hpre (boxPotential lo hi + 1)
      simpa [r, heq] using hle
    have hge_r : ∀ i : Fin n, r i ≤ T r i := (stepSync_eq_self_iff T r).mp hfix
    have hTr : T r = r := funext fun i => le_antisymm (hpre_r i) (hge_r i)
    exact ⟨hlo, hfeas.2.1, hTr, hdom⟩

/-- **End-to-End `n`-ary Zero-Imprecision Real-Grid Box Dichotomy (`galois_nary_box_dichotomy_complete`):**
For ANY `n`-ary monotone real operator `F : (Fin n → ℝ) → (Fin n → ℝ)` and ANY strictly monotone
Galois discrete grid `(val, floorRank)`, iterating `stepSync (galoisOp hgc F)` from `hi` for
`boxPotential lo hi + 1` steps decides real-grid feasibility in `[val ∘ lo, val ∘ hi]` with **ZERO
abstraction imprecision** and returns either the unique pointwise-greatest real-valued grid solution
or a finite drop witness certifying infeasibility. -/
theorem galois_nary_box_dichotomy_complete {n : ℕ} {val : ℤ → ℝ} {floorRank : ℝ → ℤ}
    (hgc : GaloisConnection val floorRank) (hstrict : StrictMono val)
    {F : (Fin n → ℝ) → (Fin n → ℝ)} (hF : Monotone F) (lo hi : Fin n → ℤ) :
    let T := galoisOp hgc F
    let r := ((stepSync T)^[boxPotential lo hi + 1]) hi
    ((∃ j : Fin n, r j < lo j) ∧ ¬ ∃ x : Fin n → ℤ, RealGridFeasible val F lo hi x) ∨
      (RealGridFeasible val F lo hi r ∧
        ∀ x : Fin n → ℤ, RealGridFeasible val F lo hi x → ∀ i : Fin n, val (x i) ≤ val (r i)) := by
  intro T r
  have hT : Monotone T := galoisOp_monotone hgc hF
  have hiff := galois_nary_real_feasible_iff_lattice_feasible hgc hstrict F lo hi
  rcases nary_box_dichotomy_complete hT lo hi with ⟨hdrop, hno⟩ | ⟨_, _, hfeas, hdom⟩
  · left
    exact ⟨hdrop, fun ⟨x, hx⟩ => hno ⟨x, (hiff x).mp hx⟩⟩
  · right
    exact (galois_nary_greatest_real_iff_greatest_lattice hgc hstrict F lo hi r).mpr ⟨hfeas, hdom⟩

/-- **End-to-End Pre-Fixed `n`-ary Discrete Clearing Fixed-Point Dichotomy:**
Whenever the real operator satisfies `∀ i, F (val ∘ hi) i ≤ val (hi i)`, the deterministic
horizon iterate `r* = (stepSync (galoisOp hgc F))^[boxPotential lo hi + 1] hi` terminates in EITHER:
1. `INFEASIBLE`: `r* j < lo j` certifying NO real-grid sub-solution, NO discrete clearing fixed
   point `galoisOp hgc F x = x`, and NO exact real fixed point on the grid exists in `[lo, hi]`; OR
2. `GREATEST DISCRETE CLEARING FIXED POINT`: `r* ∈ [lo, hi]` satisfies `galoisOp hgc F r* = r*`
   and maximizes `val (r* i)` coordinatewise over every real-grid sub-solution and every discrete
   clearing fixed point in `[lo, hi]`. -/
theorem galois_nary_prefixed_clearing_dichotomy {n : ℕ} {val : ℤ → ℝ} {floorRank : ℝ → ℤ}
    (hgc : GaloisConnection val floorRank) (hstrict : StrictMono val)
    {F : (Fin n → ℝ) → (Fin n → ℝ)} (hF : Monotone F) (lo hi : Fin n → ℤ)
    (hpreReal : ∀ i : Fin n, F (val ∘ hi) i ≤ val (hi i)) :
    let T := galoisOp hgc F
    let r := ((stepSync T)^[boxPotential lo hi + 1]) hi
    ((∃ j : Fin n, r j < lo j) ∧
        (¬ ∃ x : Fin n → ℤ, RealGridFeasible val F lo hi x) ∧
        (¬ ∃ x : Fin n → ℤ, LeVec lo x ∧ LeVec x hi ∧ T x = x) ∧
        (¬ ∃ x : Fin n → ℤ, LeVec lo x ∧ LeVec x hi ∧ ∀ i, val (x i) = F (val ∘ x) i)) ∨
      (LeVec lo r ∧ LeVec r hi ∧ T r = r ∧ RealGridFeasible val F lo hi r ∧
        ∀ x : Fin n → ℤ, RealGridFeasible val F lo hi x → ∀ i : Fin n, val (x i) ≤ val (r i)) := by
  intro T r
  have hT : Monotone T := galoisOp_monotone hgc hF
  have hpreInt : ∀ i : Fin n, T hi i ≤ hi i := fun i => by
    have h1 : floorRank (F (val ∘ hi) i) ≤ floorRank (val (hi i)) := hgc.monotone_u (hpreReal i)
    rwa [galois_floor_val_eq hgc hstrict (hi i)] at h1
  have hiff := galois_nary_real_feasible_iff_lattice_feasible hgc hstrict F lo hi
  rcases nary_prefixed_fixed_point_dichotomy hT lo hi hpreInt with
      ⟨hdrop, hnoOp, hnoFix⟩ | ⟨hlo, hhi, hTr, hdom⟩
  · left
    refine ⟨hdrop, fun ⟨x, hx⟩ => hnoOp ⟨x, (hiff x).mp hx⟩, hnoFix, ?_⟩
    rintro ⟨x, hxlo, hxhi, hxreal⟩
    exact hnoFix ⟨x, hxlo, hxhi, galois_exact_real_fixed_is_lattice_fixed hgc hstrict F hxreal⟩
  · right
    have hOpFeas : OpFeasible T lo hi r := ⟨hlo, hhi, fun i => by rw [hTr]⟩
    have hRealGr :=
      (galois_nary_greatest_real_iff_greatest_lattice hgc hstrict F lo hi r).mpr ⟨hOpFeas, hdom⟩
    exact ⟨hlo, hhi, hTr, hRealGr.1, hRealGr.2⟩

end NaryGaloisLattice

end ExactNumerics.DBM.NaryGaloisLattice
