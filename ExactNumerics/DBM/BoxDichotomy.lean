import Mathlib
import ExactNumerics.Policy.MonotonePolicyLattice

/-!
# Monotone cycle certificate: complete finite-step box dichotomy

Sharpened iterate/replay dominance, finite termination bound (`boxPotential`),
and exact box dichotomy (`box_dichotomy_complete`, `feasible_iff_iterate_ge_lo`,
`infeasible_iff_exists_replay_below_lo`) for `MonotonePolicyLattice`.
-/

namespace ExactNumerics.DBM.BoxDichotomy

open scoped BigOperators
open Finset
open ExactNumerics.Policy.MonotonePolicyLattice

section BoxDichotomy

/-- Sharpened iterate dominance: only `SatisfiesAll E x` and `LeVec x hi` are needed (no `lo`). -/
theorem satisfies_le_iterate {n : ℕ} (E : List (MonotoneEdge n)) (hi x : Fin n → ℤ)
    (hsat : SatisfiesAll E x) (hhi : LeVec x hi) :
    ∀ k : ℕ, LeVec x (((stepAll E)^[k]) hi)
  | 0 => hhi
  | k + 1 => by
      rw [Function.iterate_succ_apply']
      exact feasible_le_stepAll E hsat (satisfies_le_iterate E hi x hsat hhi k)

/-- Sharpened replay dominance: only `SatisfiesAll E x` and `LeVec x r` are needed (no `lo`/`hi`). -/
theorem satisfies_le_replay {n : ℕ} (E : List (MonotoneEdge n)) (x : Fin n → ℤ)
    (hsat : SatisfiesAll E x) :
    ∀ (trace : List (MonotoneEdge n)), (∀ e ∈ trace, e ∈ E) →
      ∀ r, LeVec x r → LeVec x (replayTrace trace r)
  | [], _, _, hle => hle
  | e :: trace, hsub, r, hle =>
      satisfies_le_replay E x hsat trace
        (fun e' he' => hsub e' (List.mem_cons_of_mem e he'))
        (relaxEdge e r)
        (feasible_le_relaxEdge e (hsat e (hsub e (List.mem_cons_self ..))) hle)

/-- `stepAll E` is identical to `replayTrace E`. -/
theorem stepAll_eq_replayTrace {n : ℕ} :
    ∀ (E : List (MonotoneEdge n)) (r : Fin n → ℤ), stepAll E r = replayTrace E r
  | [], _ => rfl
  | e :: es, r => stepAll_eq_replayTrace es (relaxEdge e r)

theorem replayTrace_append {n : ℕ} :
    ∀ (tr₁ tr₂ : List (MonotoneEdge n)) (r : Fin n → ℤ),
      replayTrace (tr₁ ++ tr₂) r = replayTrace tr₂ (replayTrace tr₁ r)
  | [], _, _ => rfl
  | e :: tl, tr₂, r => replayTrace_append tl tr₂ (relaxEdge e r)

/-- Iterating `stepAll E` `k` times is identical to replaying `k` concatenated copies of `E`. -/
theorem iterate_stepAll_eq_replayTrace {n : ℕ} (E : List (MonotoneEdge n)) (r : Fin n → ℤ) :
    ∀ k : ℕ, ((stepAll E)^[k]) r = replayTrace ((List.replicate k E).flatten) r
  | 0 => rfl
  | k + 1 => by
      rw [Function.iterate_succ_apply, List.replicate_succ, List.flatten_cons, replayTrace_append,
        stepAll_eq_replayTrace, iterate_stepAll_eq_replayTrace E (replayTrace E r) k]

theorem mem_flatten_replicate {α : Type*} (k : ℕ) (E : List α) {e : α}
    (he : e ∈ (List.replicate k E).flatten) : e ∈ E := by
  rw [List.mem_flatten] at he
  rcases he with ⟨L, hL, heL⟩
  rw [List.mem_replicate] at hL
  exact hL.2 ▸ heL

/-- A strictly descending valid relaxation trace staying inside `[lo, ·]`. -/
def IsStrictRelaxTrace {n : ℕ} (lo : Fin n → ℤ) : List (MonotoneEdge n) → (Fin n → ℤ) → Prop
  | [], _ => True
  | e :: tr, r =>
      (∃ j : Fin n, relaxEdge e r j < r j) ∧
      LeVec lo (relaxEdge e r) ∧
      IsStrictRelaxTrace lo tr (relaxEdge e r)

/-- **Finite Termination Bound (`relax_trace_length_le_box_span`):** Any strictly descending valid
relaxation trace staying `≥ lo` has length bounded by `boxPotential lo hi`. -/
theorem relax_trace_length_le_box_span {n : ℕ} (lo : Fin n → ℤ) :
    ∀ (tr : List (MonotoneEdge n)) (hi : Fin n → ℤ),
      IsStrictRelaxTrace lo tr hi → tr.length ≤ boxPotential lo hi
  | [], _, _ => Nat.zero_le _
  | e :: tr, hi, ⟨⟨j, hlt⟩, hlo, htr⟩ => by
      have hdrop : boxPotential lo (relaxEdge e hi) < boxPotential lo hi :=
        boxPotential_lt_of_strict_step lo (relaxEdge e hi) hi (relaxEdge_le e hi) hlo j hlt
      have hih : tr.length ≤ boxPotential lo (relaxEdge e hi) :=
        relax_trace_length_le_box_span lo tr (relaxEdge e hi) htr
      simp only [List.length_cons]
      omega

theorem iterate_stepAll_le {n : ℕ} (E : List (MonotoneEdge n)) (r : Fin n → ℤ) :
    ∀ k : ℕ, LeVec (((stepAll E)^[k]) r) r
  | 0 => fun _ => le_rfl
  | k + 1 => by
      rw [Function.iterate_succ_apply']
      exact fun i => le_trans (stepAll_le E _ i) (iterate_stepAll_le E r k i)

theorem iterate_stepAll_anti {n : ℕ} (E : List (MonotoneEdge n)) (r : Fin n → ℤ)
    {m k : ℕ} (hmk : m ≤ k) :
    LeVec (((stepAll E)^[k]) r) (((stepAll E)^[m]) r) := by
  obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le hmk
  rw [Nat.add_comm, Function.iterate_add_apply]
  exact iterate_stepAll_le E _ d

theorem iterate_stepAll_fixed {n : ℕ} (E : List (MonotoneEdge n)) (r : Fin n → ℤ) (k : ℕ)
    (hfix : stepAll E (((stepAll E)^[k]) r) = ((stepAll E)^[k]) r) :
    ∀ d : ℕ, ((stepAll E)^[k + d]) r = ((stepAll E)^[k]) r
  | 0 => rfl
  | d + 1 => by
      rw [← Nat.add_assoc, Function.iterate_succ_apply', iterate_stepAll_fixed E r k hfix d, hfix]

private theorem exists_strict_coord_of_stepAll_ne {n : ℕ} (E : List (MonotoneEdge n)) (r : Fin n → ℤ)
    (hne : stepAll E r ≠ r) : ∃ j : Fin n, stepAll E r j < r j := by
  by_contra h
  apply hne
  funext i
  have hle : stepAll E r i ≤ r i := stepAll_le E r i
  have hge : r i ≤ stepAll E r i := not_lt.mp (fun hlt => h ⟨i, hlt⟩)
  exact le_antisymm hle hge

private theorem boxPotential_strict_iterate_drop {n : ℕ} (E : List (MonotoneEdge n))
    (lo hi : Fin n → ℤ) :
    ∀ k : ℕ,
      (∀ m < k, stepAll E (((stepAll E)^[m]) hi) ≠ ((stepAll E)^[m]) hi) →
      LeVec lo (((stepAll E)^[k]) hi) →
      boxPotential lo (((stepAll E)^[k]) hi) + k ≤ boxPotential lo hi
  | 0, _, _ => by simp
  | k + 1, hne, hlo => by
      have hlo_k : LeVec lo (((stepAll E)^[k]) hi) := fun i =>
        le_trans (hlo i) (iterate_stepAll_anti E hi (Nat.le_succ k) i)
      have hih := boxPotential_strict_iterate_drop E lo hi k
        (fun m hm => hne m (Nat.lt_succ_of_lt hm)) hlo_k
      obtain ⟨j, hj⟩ := exists_strict_coord_of_stepAll_ne E (((stepAll E)^[k]) hi) (hne k (Nat.lt_succ_self k))
      have hlt : boxPotential lo (((stepAll E)^[k + 1]) hi) < boxPotential lo (((stepAll E)^[k]) hi) := by
        rw [Function.iterate_succ_apply'] at hlo ⊢
        exact boxPotential_lt_of_strict_step lo _ _ (stepAll_le E _) hlo j hj
      omega

/-- If `(stepAll E)^[B + 1] hi` stays `≥ lo` (`B = boxPotential lo hi`), then `stepAll E` MUST
have already reached an exact fixed point within `≤ B` steps, so `(stepAll E)^[B + 1] hi` is itself
a fixed point. -/
theorem stepAll_fixed_at_box_horizon {n : ℕ} (E : List (MonotoneEdge n)) (lo hi : Fin n → ℤ)
    (hlo : LeVec lo (((stepAll E)^[boxPotential lo hi + 1]) hi)) :
    stepAll E (((stepAll E)^[boxPotential lo hi + 1]) hi) =
      ((stepAll E)^[boxPotential lo hi + 1]) hi := by
  have hex : ∃ k < boxPotential lo hi + 1,
      stepAll E (((stepAll E)^[k]) hi) = ((stepAll E)^[k]) hi := by
    by_contra hall
    have hne : ∀ m < boxPotential lo hi + 1,
        stepAll E (((stepAll E)^[m]) hi) ≠ ((stepAll E)^[m]) hi :=
      fun m hm h => hall ⟨m, hm, h⟩
    have hbound := boxPotential_strict_iterate_drop E lo hi (boxPotential lo hi + 1) hne hlo
    omega
  rcases hex with ⟨k, hk, hfix⟩
  obtain ⟨d, hd⟩ := Nat.exists_eq_add_of_le hk.le
  rw [hd, iterate_stepAll_fixed E hi k hfix d, hfix]

/-- **Complete Finite-Step Box Dichotomy (`box_dichotomy_complete`):**
At deterministic horizon `K = boxPotential lo hi + 1`, let `r = (stepAll E)^[K] hi`. Then EITHER:
- `INFEASIBLE`: some coordinate drops strictly below `lo j` and NO feasible solution exists in `[lo, hi]`; OR
- `GREATEST`: `lo ≤ r`, `stepAll E r = r`, and `r` is the unique greatest feasible solution in `[lo, hi]`. -/
theorem box_dichotomy_complete {n : ℕ} (E : List (MonotoneEdge n)) (lo hi : Fin n → ℤ) :
    let r := ((stepAll E)^[boxPotential lo hi + 1]) hi
    ((∃ j : Fin n, r j < lo j) ∧ ¬ ∃ x : Fin n → ℤ, Feasible E lo hi x) ∨
      (LeVec lo r ∧ stepAll E r = r ∧ Feasible E lo hi r ∧
        ∀ x : Fin n → ℤ, Feasible E lo hi x → LeVec x r) := by
  intro r
  by_cases hlo : LeVec lo r
  · right
    have hfix : stepAll E r = r := stepAll_fixed_at_box_horizon E lo hi hlo
    have hgr := greatest_solution_of_fixed_point E lo hi (boxPotential lo hi + 1) hfix hlo
    exact ⟨hlo, hfix, hgr.1, hgr.2⟩
  · left
    have hex : ∃ j : Fin n, r j < lo j := by
      by_contra h
      apply hlo
      intro i
      exact not_lt.mp (fun hlt => h ⟨i, hlt⟩)
    refine ⟨hex, ?_⟩
    rcases hex with ⟨j, hj⟩
    rintro ⟨x, hx⟩
    have hle := feasible_le_iterate E lo hi x hx (boxPotential lo hi + 1) j
    have hxlo := hx.1 j
    linarith

/-- **Exact Decision Equivalence (`feasible_iff_iterate_ge_lo`):** A feasible rank vector exists in
`[lo, hi]` if and only if `(stepAll E)^[boxPotential lo hi + 1] hi ≥ lo`. -/
theorem feasible_iff_iterate_ge_lo {n : ℕ} (E : List (MonotoneEdge n)) (lo hi : Fin n → ℤ) :
    (∃ x : Fin n → ℤ, Feasible E lo hi x) ↔
      LeVec lo (((stepAll E)^[boxPotential lo hi + 1]) hi) := by
  rcases box_dichotomy_complete E lo hi with ⟨⟨j, hj⟩, hno⟩ | ⟨hlo, _, hfeas, _⟩
  · constructor
    · intro h; exact (hno h).elim
    · intro hlo; linarith [hlo j]
  · constructor
    · intro _; exact hlo
    · intro _; exact ⟨_, hfeas⟩

/-- **Completeness of Replay-Trace Infeasibility (`infeasible_iff_exists_replay_below_lo`):**
`[lo, hi]` has NO feasible solution if and only if there exists a valid edge-relaxation trace from
`hi` pushing some coordinate strictly below `lo j`. -/
theorem infeasible_iff_exists_replay_below_lo {n : ℕ} (E : List (MonotoneEdge n))
    (lo hi : Fin n → ℤ) :
    (¬ ∃ x : Fin n → ℤ, Feasible E lo hi x) ↔
      ∃ trace : List (MonotoneEdge n), (∀ e ∈ trace, e ∈ E) ∧
        ∃ j : Fin n, replayTrace trace hi j < lo j := by
  constructor
  · intro hno
    rcases box_dichotomy_complete E lo hi with ⟨⟨j, hj⟩, _⟩ | ⟨_, _, hfeas, _⟩
    · refine ⟨(List.replicate (boxPotential lo hi + 1) E).flatten,
        fun e he => mem_flatten_replicate _ E he, j, ?_⟩
      rw [← iterate_stepAll_eq_replayTrace]
      exact hj
    · exact (hno ⟨_, hfeas⟩).elim
  · rintro ⟨trace, hsub, j, hj⟩
    exact infeasible_of_replay_below_lo E lo hi trace hsub j hj

end BoxDichotomy

end ExactNumerics.DBM.BoxDichotomy
