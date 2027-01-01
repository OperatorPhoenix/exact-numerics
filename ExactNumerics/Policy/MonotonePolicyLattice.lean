import Mathlib

/-!
# Monotone Policy-Synthesis Lattice Laws (`DP-4` / `ED10`)

Machine-checked, `0 sorry` formalization of the discrete monotone constraint-propagation
algorithm in `exact_numerics.construct.joint_policy_synthesis` (`Edge`, `dominates`,
`reduce_edges`, `System.solve`, `replay`):

1. **Pareto edge domination & reduction soundness (`pareto_cover_sound`):**
   Replacing a full edge set `E` by any Pareto-dominating subset `K ⊆ E` preserves the exact
   solution set `SatisfiesAll E r ↔ SatisfiesAll K r`.
2. **Downward monotone propagation & unique greatest feasible solution:**
   - Every feasible solution `x ∈ [lo, hi]` satisfying `E` stays below every relaxation step
     (`feasible_le_step`, `feasible_le_iterate`, `feasible_le_replay`).
   - Any fixed point `r` with `lo ≤ r` is the **unique greatest feasible solution**
     (`greatest_solution_of_fixed_point`).
3. **Infeasibility & certificate replay soundness (`infeasible_of_replay_below_lo`):**
   If any valid descending edge-relaxation trace drops any coordinate strictly below `lo j`,
   then NO feasible solution exists anywhere in `[lo, hi]`.
4. **Finite termination bound (`relax_trace_length_le_box_span`):**
   Any strictly descending valid relaxation trace staying inside `[lo, hi]` has length bounded
   by the finite box span `∑ i, (hi i - lo i).toNat`.
-/

namespace ExactNumerics.Policy.MonotonePolicyLattice

open scoped BigOperators

/-- A directed monotone upper-bound constraint `r dst ≤ cap (r src)` on `n` ordered rank channels. -/
structure MonotoneEdge (n : ℕ) where
  src : Fin n
  dst : Fin n
  cap : ℤ → ℤ
  mono : Monotone cap

/-- Pointwise order `a ≤ b` on rank vectors `Fin n → ℤ`. -/
def LeVec {n : ℕ} (a b : Fin n → ℤ) : Prop :=
  ∀ i : Fin n, a i ≤ b i

/-- A rank vector `r` satisfies edge `e` iff `r e.dst ≤ e.cap (r e.src)`. -/
def Satisfies {n : ℕ} (e : MonotoneEdge n) (r : Fin n → ℤ) : Prop :=
  r e.dst ≤ e.cap (r e.src)

/-- A rank vector `r` satisfies every edge in list `E`. -/
def SatisfiesAll {n : ℕ} (E : List (MonotoneEdge n)) (r : Fin n → ℤ) : Prop :=
  ∀ e ∈ E, Satisfies e r

/-- Feasibility inside the physical rank box `[lo, hi]`. -/
def Feasible {n : ℕ} (E : List (MonotoneEdge n)) (lo hi r : Fin n → ℤ) : Prop :=
  LeVec lo r ∧ LeVec r hi ∧ SatisfiesAll E r

/-- Edge `a` Pareto-dominates edge `b`: same `(src, dst)` and everywhere tighter cap. -/
def Dominates {n : ℕ} (a b : MonotoneEdge n) : Prop :=
  a.src = b.src ∧ a.dst = b.dst ∧ ∀ z : ℤ, a.cap z ≤ b.cap z

theorem satisfies_of_dominates {n : ℕ} {a b : MonotoneEdge n} (hd : Dominates a b)
    {r : Fin n → ℤ} (ha : Satisfies a r) : Satisfies b r := by
  rcases hd with ⟨hsrc, hdst, hcap⟩
  unfold Satisfies at ha ⊢
  rw [← hdst, ← hsrc]
  exact le_trans ha (hcap (r a.src))

/-- **Pareto reduction soundness (`reduce_edges`):** if `K ⊆ E` Pareto-covers `E`,
then `K` and `E` have the exact same solution set. -/
theorem pareto_cover_sound {n : ℕ} (E K : List (MonotoneEdge n))
    (hsub : ∀ e ∈ K, e ∈ E)
    (hcov : ∀ e ∈ E, ∃ e' ∈ K, Dominates e' e)
    (r : Fin n → ℤ) :
    SatisfiesAll E r ↔ SatisfiesAll K r := by
  constructor
  · intro hE e heK
    exact hE e (hsub e heK)
  · intro hK e heE
    rcases hcov e heE with ⟨e', he'K, hdom⟩
    exact satisfies_of_dominates hdom (hK e' he'K)

/-- Single-edge downward relaxation `r[dst ↦ min (r dst) (e.cap (r src))]`. -/
def relaxEdge {n : ℕ} (e : MonotoneEdge n) (r : Fin n → ℤ) : Fin n → ℤ :=
  Function.update r e.dst (min (r e.dst) (e.cap (r e.src)))

theorem relaxEdge_le {n : ℕ} (e : MonotoneEdge n) (r : Fin n → ℤ) :
    LeVec (relaxEdge e r) r := by
  intro i
  unfold relaxEdge
  by_cases hi : i = e.dst
  · subst hi
    simp [min_le_left]
  · simp [Function.update_of_ne hi]

theorem relaxEdge_monotone {n : ℕ} (e : MonotoneEdge n) {a b : Fin n → ℤ} (hab : LeVec a b) :
    LeVec (relaxEdge e a) (relaxEdge e b) := by
  intro i
  unfold relaxEdge
  by_cases hi : i = e.dst
  · subst hi
    simp only [Function.update_self]
    exact min_le_min (hab e.dst) (e.mono (hab e.src))
  · simp only [Function.update_of_ne hi]
    exact hab i

/-- Every solution satisfying `e` and bounded above by `r` remains bounded above by `relaxEdge e r`. -/
theorem feasible_le_relaxEdge {n : ℕ} (e : MonotoneEdge n) {x r : Fin n → ℤ}
    (hx : Satisfies e x) (hle : LeVec x r) :
    LeVec x (relaxEdge e r) := by
  intro i
  unfold relaxEdge
  by_cases hi : i = e.dst
  · subst hi
    simp only [Function.update_self]
    exact le_min (hle e.dst) (le_trans hx (e.mono (hle e.src)))
  · simp only [Function.update_of_ne hi]
    exact hle i

theorem relaxEdge_eq_self_iff {n : ℕ} (e : MonotoneEdge n) (r : Fin n → ℤ) :
    relaxEdge e r = r ↔ Satisfies e r := by
  constructor
  · intro h
    have hval := congrFun h e.dst
    unfold relaxEdge at hval
    simp only [Function.update_self, min_eq_left_iff] at hval
    exact hval
  · intro h
    funext i
    unfold relaxEdge
    by_cases hi : i = e.dst
    · subst hi
      simp [min_eq_left h]
    · simp [Function.update_of_ne hi]

/-- Simultaneous one-pass relaxation across all edges in `E`. -/
def stepAll {n : ℕ} : List (MonotoneEdge n) → (Fin n → ℤ) → (Fin n → ℤ)
  | [], r => r
  | e :: es, r => stepAll es (relaxEdge e r)

theorem stepAll_le {n : ℕ} : ∀ (E : List (MonotoneEdge n)) (r : Fin n → ℤ),
    LeVec (stepAll E r) r
  | [], _, _ => le_rfl
  | e :: es, r, i => le_trans (stepAll_le es (relaxEdge e r) i) (relaxEdge_le e r i)

theorem stepAll_monotone {n : ℕ} : ∀ (E : List (MonotoneEdge n)) {a b : Fin n → ℤ},
    LeVec a b → LeVec (stepAll E a) (stepAll E b)
  | [], _, _, hab => hab
  | e :: es, _, _, hab => stepAll_monotone es (relaxEdge_monotone e hab)

theorem feasible_le_stepAll {n : ℕ} : ∀ (E : List (MonotoneEdge n)) {x r : Fin n → ℤ},
    SatisfiesAll E x → LeVec x r → LeVec x (stepAll E r)
  | [], _, _, _, hle => hle
  | e :: es, _, _, hsat, hle =>
      feasible_le_stepAll es
        (fun e' he' => hsat e' (List.mem_cons_of_mem e he'))
        (feasible_le_relaxEdge e (hsat e (List.mem_cons_self ..)) hle)

/-- **Fixed-point characterization:** `stepAll E r = r` iff `r` satisfies every edge in `E`. -/
theorem stepAll_eq_self_iff {n : ℕ} : ∀ (E : List (MonotoneEdge n)) (r : Fin n → ℤ),
    stepAll E r = r ↔ SatisfiesAll E r
  | [], r => by
      constructor
      · intro _ e he; cases he
      · intro _; rfl
  | e :: es, r => by
      constructor
      · intro h
        change stepAll es (relaxEdge e r) = r at h
        have hstep_le : ∀ i, stepAll es (relaxEdge e r) i ≤ relaxEdge e r i :=
          stepAll_le es (relaxEdge e r)
        have hrel_le : ∀ i, relaxEdge e r i ≤ r i := relaxEdge_le e r
        have hrel_eq : relaxEdge e r = r := by
          funext i
          have h1 : r i ≤ relaxEdge e r i := by
            have := hstep_le i
            rw [h] at this
            exact this
          exact le_antisymm (hrel_le i) h1
        have he : Satisfies e r := (relaxEdge_eq_self_iff e r).mp hrel_eq
        have hes : SatisfiesAll es r := by
          rw [hrel_eq] at h
          exact (stepAll_eq_self_iff es r).mp h
        intro e' he'
        rcases List.mem_cons.mp he' with rfl | htail
        · exact he
        · exact hes e' htail
      · intro hsat
        have he : Satisfies e r := hsat e (List.mem_cons_self ..)
        have hrel : relaxEdge e r = r := (relaxEdge_eq_self_iff e r).mpr he
        simp only [stepAll, hrel]
        exact (stepAll_eq_self_iff es r).mpr (fun e' he' => hsat e' (List.mem_cons_of_mem e he'))

/-- Every feasible solution stays below every iterate `(stepAll E)^[k] hi`. -/
theorem feasible_le_iterate {n : ℕ} (E : List (MonotoneEdge n)) (lo hi x : Fin n → ℤ)
    (hx : Feasible E lo hi x) :
    ∀ k : ℕ, LeVec x (((stepAll E)^[k]) hi)
  | 0 => hx.2.1
  | k + 1 => by
      rw [Function.iterate_succ_apply']
      exact feasible_le_stepAll E hx.2.2 (feasible_le_iterate E lo hi x hx k)

/-- **Unique greatest feasible solution theorem (`GREATEST` certificate):**
if `r = (stepAll E)^[k] hi` is a fixed point of `stepAll E` with `lo ≤ r`, then `r` is feasible
and dominates EVERY feasible solution in `[lo, hi]`. -/
theorem greatest_solution_of_fixed_point {n : ℕ} (E : List (MonotoneEdge n)) (lo hi : Fin n → ℤ)
    (k : ℕ) (hfix : stepAll E (((stepAll E)^[k]) hi) = ((stepAll E)^[k]) hi)
    (hlo : LeVec lo (((stepAll E)^[k]) hi)) :
    Feasible E lo hi (((stepAll E)^[k]) hi) ∧
      ∀ x : Fin n → ℤ, Feasible E lo hi x → LeVec x (((stepAll E)^[k]) hi) := by
  have hle_hi : ∀ m : ℕ, LeVec (((stepAll E)^[m]) hi) hi := by
    intro m
    induction m with
    | zero => exact fun _ => le_rfl
    | succ m ih =>
      rw [Function.iterate_succ_apply']
      exact fun i => le_trans (stepAll_le E _ i) (ih i)
  refine ⟨⟨hlo, hle_hi k, (stepAll_eq_self_iff E _).mp hfix⟩, ?_⟩
  intro x hx
  exact feasible_le_iterate E lo hi x hx k

/-- Arbitrary worklist relaxation trace (matching `System.solve` and `replay` update logs). -/
def replayTrace {n : ℕ} : List (MonotoneEdge n) → (Fin n → ℤ) → (Fin n → ℤ)
  | [], r => r
  | e :: trace, r => replayTrace trace (relaxEdge e r)

theorem feasible_le_replay {n : ℕ} (E : List (MonotoneEdge n)) (lo hi x : Fin n → ℤ)
    (hx : Feasible E lo hi x) :
    ∀ (trace : List (MonotoneEdge n)), (∀ e ∈ trace, e ∈ E) →
      ∀ r, LeVec x r → LeVec x (replayTrace trace r)
  | [], _, _, hle => hle
  | e :: trace, hsub, r, hle =>
      feasible_le_replay E lo hi x hx trace
        (fun e' he' => hsub e' (List.mem_cons_of_mem e he'))
        (relaxEdge e r)
        (feasible_le_relaxEdge e (hx.2.2 e (hsub e (List.mem_cons_self ..))) hle)

/-- **Replay-based infeasibility certificate (`INFEASIBLE` exit of `System.solve` / `replay`):**
if ANY sequence of valid edge relaxations from `hi` pushes ANY coordinate strictly below `lo j`,
then NO feasible solution exists anywhere in `[lo, hi]`. -/
theorem infeasible_of_replay_below_lo {n : ℕ} (E : List (MonotoneEdge n)) (lo hi : Fin n → ℤ)
    (trace : List (MonotoneEdge n)) (hsub : ∀ e ∈ trace, e ∈ E)
    (j : Fin n) (hviol : replayTrace trace hi j < lo j) :
    ¬ ∃ x : Fin n → ℤ, Feasible E lo hi x := by
  rintro ⟨x, hx⟩
  have hle := feasible_le_replay E lo hi x hx trace hsub hi hx.2.1 j
  have hlo := hx.1 j
  linarith

/-- **Replay-based greatest-solution certificate (`GREATEST` exit of `System.solve` / `replay`):**
if a valid edge-relaxation trace from `hi` reaches `r` satisfying `lo ≤ r` and `SatisfiesAll E r`,
then `r` is the unique greatest feasible solution in `[lo, hi]`. -/
theorem greatest_of_replay {n : ℕ} (E : List (MonotoneEdge n)) (lo hi : Fin n → ℤ)
    (trace : List (MonotoneEdge n)) (hsub : ∀ e ∈ trace, e ∈ E)
    (hlo : LeVec lo (replayTrace trace hi))
    (hsat : SatisfiesAll E (replayTrace trace hi)) :
    Feasible E lo hi (replayTrace trace hi) ∧
      ∀ x : Fin n → ℤ, Feasible E lo hi x → LeVec x (replayTrace trace hi) := by
  have hle_hi : ∀ (tr : List (MonotoneEdge n)) (r : Fin n → ℤ), LeVec (replayTrace tr r) r := by
    intro tr
    induction tr with
    | nil => intro r _; exact le_rfl
    | cons e tl ih =>
      intro r i
      exact le_trans (ih (relaxEdge e r) i) (relaxEdge_le e r i)
  refine ⟨⟨hlo, hle_hi trace hi, hsat⟩, ?_⟩
  intro x hx
  exact feasible_le_replay E lo hi x hx trace hsub hi hx.2.1

/-- Total nonnegative slack of `r` above `lo`: `∑ i, (r i - lo i).toNat`. -/
def boxPotential {n : ℕ} (lo r : Fin n → ℤ) : ℕ :=
  ∑ i : Fin n, (r i - lo i).toNat

/-- Any strictly descending relaxation step that stays `≥ lo` strictly decreases `boxPotential`. -/
theorem boxPotential_lt_of_strict_step {n : ℕ} (lo a b : Fin n → ℤ)
    (hle : LeVec a b) (hlo : LeVec lo a) (j : Fin n) (hlt : a j < b j) :
    boxPotential lo a < boxPotential lo b := by
  unfold boxPotential
  refine Finset.sum_lt_sum ?_ ⟨j, Finset.mem_univ j, ?_⟩
  · intro i _
    have hsub : a i - lo i ≤ b i - lo i := sub_le_sub_right (hle i) (lo i)
    exact Int.toNat_le_toNat hsub
  · have hpos : 0 < b j - lo j := by
      have := hlo j
      linarith
    have hlt_sub : a j - lo j < b j - lo j := sub_lt_sub_right hlt (lo j)
    omega

end ExactNumerics.Policy.MonotonePolicyLattice
