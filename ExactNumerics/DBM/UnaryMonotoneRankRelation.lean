import ExactNumerics.DBM.Binary32CompleteMonotoneSynthesis

/-!
# Which finite rank relations admit a monotone cap representation?

For a finite nonempty table of integer vectors, closure under coordinatewise minimum and maximum
characterizes exact representation by a box and directed monotone caps. One cap per ordered pair
of coordinates suffices, including diagonal pairs for gaps in a single projection. The bounds
and cap values are finite extrema of the supplied table. For arbitrary nonempty input the same
compiler produces the least sublattice containing every row.

This is a formulation of classical sublattice representation in the language of the ExactNumerics rank
solver. See *Sublattices of product spaces: Hulls, representations and counting*
(https://www.sciencedirect.com/science/article/pii/S0012365X07002117).
-/

namespace ExactNumerics.DBM.UnaryMonotoneRankRelation

open ExactNumerics.Policy.MonotonePolicyLattice
open ExactNumerics.DBM.Binary32CompleteMonotoneSynthesis

variable {n : ℕ}

/-- An ordered pair asks for one table row with a sufficiently high destination
and a sufficiently low source. The witness may depend on both coordinates. -/
theorem set_mem_iff_ordered_pair_witness (S : Set (Fin n → ℤ)) (hne : S.Nonempty)
    (hcl : ∀ a ∈ S, ∀ b ∈ S, a ⊓ b ∈ S ∧ a ⊔ b ∈ S) (x : Fin n → ℤ) :
    x ∈ S ↔ ∀ i j : Fin n, ∃ y ∈ S, x i ≤ y i ∧ y j ≤ x j := by
  classical
  constructor
  · intro hx i j
    exact ⟨x, hx, le_rfl, le_rfl⟩
  intro h
  by_cases hn : Nonempty (Fin n)
  · letI := hn
    have hu : (Finset.univ : Finset (Fin n)).Nonempty := Finset.univ_nonempty
    choose y hy hhigh hlow using h
    let row (i : Fin n) := Finset.univ.inf' hu (y i)
    have hrow (i : Fin n) : row i ∈ S :=
      Finset.inf'_induction hu (y i) (fun a ha b hb => (hcl a ha b hb).1)
        (fun j _ => hy i j)
    have hbelow (i : Fin n) : row i ≤ x := by
      intro j
      exact ((Finset.inf'_le (y i) (Finset.mem_univ j)) j).trans (hlow i j)
    have habove (i : Fin n) : x i ≤ row i i := by
      simp only [row, Finset.inf'_apply]
      exact Finset.le_inf' _ _ (fun j _ => hhigh i j)
    have heq : Finset.univ.sup' hu row = x := by
      apply le_antisymm (Finset.sup'_le _ _ (fun i _ => hbelow i))
      intro i
      exact (habove i).trans ((Finset.le_sup' row (Finset.mem_univ i)) i)
    rw [← heq]
    exact Finset.sup'_induction hu row (fun a ha b hb => (hcl a ha b hb).2)
      (fun i _ => hrow i)
  · obtain ⟨y, hy⟩ := hne
    exact (show x = y by funext i; exact (hn ⟨i⟩).elim) ▸ hy

/-- The ordered-pair membership test for an input table. -/
theorem mem_iff_ordered_pair_witness (S : Finset (Fin n → ℤ)) (hne : S.Nonempty)
    (hcl : ∀ a ∈ S, ∀ b ∈ S, a ⊓ b ∈ S ∧ a ⊔ b ∈ S) (x : Fin n → ℤ) :
    x ∈ S ↔ ∀ i j : Fin n, ∃ y ∈ S, x i ≤ y i ∧ y j ≤ x j :=
  set_mem_iff_ordered_pair_witness (S : Set (Fin n → ℤ)) ⟨hne.choose, hne.choose_spec⟩ hcl x

/-- Lower and upper corners of the smallest axis-aligned box containing the table. -/
def tableLower (S : Finset (Fin n → ℤ)) (hne : S.Nonempty) : Fin n → ℤ :=
  S.inf' hne id

def tableUpper (S : Finset (Fin n → ℤ)) (hne : S.Nonempty) : Fin n → ℤ :=
  S.sup' hne id

/-- Each eligible row contributes its destination rank. An empty source slice receives a cap
one below the smallest destination rank; this forces rejection throughout the bounding box. -/
def tableCap (S : Finset (Fin n → ℤ)) (hne : S.Nonempty) (dst src : Fin n) (t : ℤ) : ℤ :=
  S.sup' hne (fun y => if y src ≤ t then y dst else tableLower S hne dst - 1)

theorem tableCap_monotone (S : Finset (Fin n → ℤ)) (hne : S.Nonempty) (i j : Fin n) :
    Monotone (tableCap S hne i j) := by
  intro a b hab
  apply Finset.sup'_le
  intro y hy
  apply Finset.le_sup'_of_le _ hy
  have hlow : tableLower S hne i ≤ y i := (Finset.inf'_le id hy) i
  split_ifs <;> omega

/-- Above the destination's lower bound, cap satisfaction is exactly an ordered pair witness. -/
theorem le_tableCap_iff (S : Finset (Fin n → ℤ)) (hne : S.Nonempty) (i j : Fin n) {a b : ℤ}
    (ha : tableLower S hne i ≤ a) :
    a ≤ tableCap S hne i j b ↔ ∃ y ∈ S, a ≤ y i ∧ y j ≤ b := by
  rw [tableCap, Finset.le_sup'_iff]
  constructor
  · rintro ⟨y, hy, h⟩
    by_cases hj : y j ≤ b
    · exact ⟨y, hy, by simpa [hj] using h, hj⟩
    · simp only [if_neg hj] at h
      omega
  · rintro ⟨y, hy, hi, hj⟩
    exact ⟨y, hy, by simpa [hj] using hi⟩

def tableEdge (S : Finset (Fin n → ℤ)) (hne : S.Nonempty) (p : Fin n × Fin n) :
    MonotoneEdge n where
  dst := p.1
  src := p.2
  cap := tableCap S hne p.1 p.2
  mono := tableCap_monotone S hne p.1 p.2

/-- Compile one monotone cap per ordered pair (destination, source). -/
noncomputable def tableEdges (S : Finset (Fin n → ℤ)) (hne : S.Nonempty) :
    List (MonotoneEdge n) :=
  (Finset.univ : Finset (Fin n × Fin n)).toList.map (tableEdge S hne)

@[simp] theorem tableEdges_length (S : Finset (Fin n → ℤ)) (hne : S.Nonempty) :
    (tableEdges S hne).length = n * n := by simp [tableEdges]

/-- The compiled box and edges accept exactly the vectors with ordered pair witnesses. -/
theorem tableEdges_feasible_iff_pairs (S : Finset (Fin n → ℤ)) (hne : S.Nonempty)
    (x : Fin n → ℤ) :
    Feasible (tableEdges S hne) (tableLower S hne) (tableUpper S hne) x ↔
      ∀ i j : Fin n, ∃ y ∈ S, x i ≤ y i ∧ y j ≤ x j := by
  have hh : SatisfiesAll (tableEdges S hne) x ↔
      ∀ i j, x i ≤ tableCap S hne i j (x j) := by
    constructor
    · intro h i j
      exact h (tableEdge S hne (i, j)) (List.mem_map.mpr ⟨(i, j), by simp, rfl⟩)
    · intro h e he
      obtain ⟨p, _, rfl⟩ := List.mem_map.mp he
      exact h p.1 p.2
  constructor
  · rintro ⟨hlo, _, hedges⟩
    exact fun i j => (le_tableCap_iff S hne i j (hlo i)).mp (hh.mp hedges i j)
  · intro h
    have hlo : tableLower S hne ≤ x := by
      intro i
      obtain ⟨y, hy, _, hlow⟩ := h i i
      exact ((Finset.inf'_le id hy) i).trans hlow
    have hhi : x ≤ tableUpper S hne := by
      intro i
      obtain ⟨y, hy, hhigh, _⟩ := h i i
      exact hhigh.trans ((Finset.le_sup' id hy) i)
    exact ⟨hlo, hhi, hh.mpr fun i j => (le_tableCap_iff S hne i j (hlo i)).mpr (h i j)⟩

/-- The compiler exactly recovers a closed table, on all integer input vectors. -/
theorem tableEdges_exact (S : Finset (Fin n → ℤ)) (hne : S.Nonempty)
    (hcl : ∀ a ∈ S, ∀ b ∈ S, a ⊓ b ∈ S ∧ a ⊔ b ∈ S) (x : Fin n → ℤ) :
    x ∈ S ↔ Feasible (tableEdges S hne) (tableLower S hne) (tableUpper S hne) x :=
  (mem_iff_ordered_pair_witness S hne hcl x).trans (tableEdges_feasible_iff_pairs S hne x).symm

/-- The feasible set of every monotone cap system forms a sublattice, at every edge count. -/
theorem feasible_inf_sup {lo hi a b : Fin n → ℤ} {E : List (MonotoneEdge n)}
    (ha : Feasible E lo hi a) (hb : Feasible E lo hi b) :
    Feasible E lo hi (a ⊓ b) ∧ Feasible E lo hi (a ⊔ b) := by
  obtain ⟨hla, hau, hea⟩ := ha
  obtain ⟨hlb, hbu, heb⟩ := hb
  constructor
  · exact ⟨fun i => le_inf (hla i) (hlb i), fun i => inf_le_left.trans (hau i),
      satisfiesAll_min E a b hea heb⟩
  · refine ⟨fun i => (hla i).trans le_sup_left, fun i => sup_le (hau i) (hbu i), ?_⟩
    intro e he
    exact sup_le ((hea e he).trans (e.mono le_sup_left)) ((heb e he).trans (e.mono le_sup_right))

/-- For arbitrary nonempty finite tables, the compiled feasible set is the least sublattice
containing every row. Consequently it is also the smallest superset any cap system can express. -/
theorem tableEdges_least_sublattice (S : Finset (Fin n → ℤ)) (hne : S.Nonempty)
    (x : Fin n → ℤ) :
    Feasible (tableEdges S hne) (tableLower S hne) (tableUpper S hne) x ↔
      ∀ U : Set (Fin n → ℤ), (∀ y ∈ S, y ∈ U) →
        (∀ a ∈ U, ∀ b ∈ U, a ⊓ b ∈ U ∧ a ⊔ b ∈ U) → x ∈ U := by
  constructor
  · intro hx U hU hcl
    apply (set_mem_iff_ordered_pair_witness U ⟨hne.choose, hU _ hne.choose_spec⟩ hcl x).mpr
    intro i j
    obtain ⟨y, hy, bounds⟩ := (tableEdges_feasible_iff_pairs S hne x).mp hx i j
    exact ⟨y, hU y hy, bounds⟩
  · intro hall
    apply hall {y | Feasible (tableEdges S hne) (tableLower S hne) (tableUpper S hne) y}
    · intro y hy
      exact (tableEdges_feasible_iff_pairs S hne y).mpr fun _ _ => ⟨y, hy, le_rfl, le_rfl⟩
    · intro a ha b hb
      exact feasible_inf_sup ha hb

/-- A finite nonempty relation admits any exact box-and-unary-cap encoding precisely when it
is a sublattice. The forward construction needs at most `n²` caps. -/
theorem finite_cap_representation_iff (S : Finset (Fin n → ℤ)) (hne : S.Nonempty) :
    (∀ a ∈ S, ∀ b ∈ S, a ⊓ b ∈ S ∧ a ⊔ b ∈ S) ↔
      ∃ (lo hi : Fin n → ℤ) (E : List (MonotoneEdge n)), E.length ≤ n * n ∧
        ∀ x, x ∈ S ↔ Feasible E lo hi x := by
  constructor
  · intro hcl
    exact ⟨_, _, tableEdges S hne, (tableEdges_length S hne).le, tableEdges_exact S hne hcl⟩
  · rintro ⟨lo, hi, E, _, hrep⟩ a ha b hb
    have hclosed := feasible_inf_sup ((hrep a).mp ha) ((hrep b).mp hb)
    exact ⟨(hrep _).mpr hclosed.1, (hrep _).mpr hclosed.2⟩

end ExactNumerics.DBM.UnaryMonotoneRankRelation
