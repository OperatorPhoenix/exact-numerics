import ExactNumerics.DBM.UnaryMonotoneRankRelation

/-!
# Disjunctive cap covers of Boolean parity and fixed weight

A branch may hide any finite number of integer ranks and project onto arbitrary visible
coordinates. Intersecting two accepted Boolean supports stays within the same branch. An
even-parity branch therefore satisfies the hypotheses of the classical Eventown theorem:
its incidence vectors span a self-orthogonal binary subspace. Exact fixed weight gives
the stronger one-word-per-branch obstruction.
-/

namespace ExactNumerics.DBM.ParityCapCover

open ExactNumerics.Policy.MonotonePolicyLattice
open ExactNumerics.DBM.UnaryMonotoneRankRelation

variable {n : ℕ}

private def incidence (s : Finset (Fin n)) (i : Fin n) : ZMod 2 :=
  if i ∈ s then 1 else 0

private theorem incidence_injective : Function.Injective (incidence (n := n)) := by
  intro a b hab
  ext i
  have h := congrFun hab i
  by_cases ha : i ∈ a <;> by_cases hb : i ∈ b <;> simp_all [incidence]

private theorem incidence_dot (a b : Finset (Fin n)) :
    dotProduct (incidence a) (incidence b) = ((a ∩ b).card : ZMod 2) := by
  classical
  calc
    _ = ∑ i : Fin n, if i ∈ a ∩ b then (1 : ZMod 2) else 0 := by
      apply Finset.sum_congr rfl
      intro i _
      by_cases ha : i ∈ a <;> by_cases hb : i ∈ b <;> simp [incidence, ha, hb]
    _ = _ := by
      rw [Finset.sum_boole]
      congr 2
      ext i
      simp

/-- Eventown. Self-intersections are included in the hypothesis. -/
theorem eventown_card_le (F : Finset (Finset (Fin n)))
    (h : ∀ a ∈ F, ∀ b ∈ F, Even (a ∩ b).card) :
    F.card ≤ 2 ^ (n / 2) := by
  classical
  let B : LinearMap.BilinForm (ZMod 2) (Fin n → ZMod 2) := dotProductBilin (ZMod 2) (ZMod 2)
  let W : Submodule (ZMod 2) (Fin n → ZMod 2) :=
    Submodule.span (ZMod 2) ((incidence (n := n)) '' (F : Set (Finset (Fin n))))
  have hxy (a) (ha : a ∈ F) (b) (hb : b ∈ F) : B (incidence a) (incidence b) = 0 := by
    change dotProduct (incidence a) (incidence b) = 0
    rw [incidence_dot]
    exact ZMod.natCast_eq_zero_iff_even.mpr (h a ha b hb)
  have hself : W ≤ B.orthogonal W := by
    refine Submodule.span_le.mpr ?_
    rintro _ ⟨s, hs, rfl⟩
    have hker : W ≤ (B.flip (incidence s)).ker := by
      refine Submodule.span_le.mpr ?_
      rintro _ ⟨t, ht, rfl⟩
      exact hxy t ht s hs
    exact fun y hy => hker hy
  have hnd : B.Nondegenerate := by
    constructor
    · intro x hx
      exact dotProduct_eq_zero x hx
    · intro y hy
      apply dotProduct_eq_zero y
      intro x
      rw [dotProduct_comm]
      exact hy x
  have hdim := Submodule.finrank_mono hself
  rw [B.finrank_orthogonal hnd, Module.finrank_pi, Fintype.card_fin] at hdim
  let f (a : F) : W := ⟨incidence a, Submodule.subset_span ⟨a, a.property, rfl⟩⟩
  have hfi : Function.Injective f := by
    intro a b heq
    exact Subtype.ext (incidence_injective (congrArg Subtype.val heq))
  letI := Fintype.ofFinite W
  have hcard := Fintype.card_le_of_injective f hfi
  rw [Fintype.card_coe, Module.card_eq_pow_finrank (K := ZMod 2), ZMod.card] at hcard
  exact hcard.trans (Nat.pow_le_pow_right (by decide) (by omega))

/-- Visible Boolean support of one projected branch. Coordinates outside the observation map
and the integer values of all hidden ranks are existentially quantified. -/
def Projected {N : ℕ} (v : Fin n → Fin N) (E : List (MonotoneEdge N))
    (lo hi : Fin N → ℤ) (s : Finset (Fin n)) : Prop :=
  ∃ z, Feasible E lo hi z ∧ ∀ i, z (v i) = if i ∈ s then 1 else 0

theorem projected_inter {N : ℕ} {v : Fin n → Fin N} {E : List (MonotoneEdge N)}
    {lo hi : Fin N → ℤ} {a b : Finset (Fin n)}
    (ha : Projected v E lo hi a) (hb : Projected v E lo hi b) :
    Projected v E lo hi (a ∩ b) := by
  obtain ⟨x, hx, hxa⟩ := ha
  obtain ⟨y, hy, hyb⟩ := hb
  refine ⟨x ⊓ y, (feasible_inf_sup hx hy).1, ?_⟩
  intro i
  change min (x (v i)) (y (v i)) = _
  rw [hxa, hyb]
  by_cases hia : i ∈ a <;> by_cases hib : i ∈ b <;> simp [hia, hib]

private def parityExtension {m : ℕ} (s : Finset (Fin m)) : Finset (Fin (m+1)) :=
  if Even s.card then s.map (Fin.succEmb m) else insert 0 (s.map (Fin.succEmb m))

private theorem parityExtension_succ {m : ℕ} (s : Finset (Fin m)) (i : Fin m) :
    i.succ ∈ parityExtension s ↔ i ∈ s := by
  unfold parityExtension
  split <;> simp

private theorem parityExtension_even {m : ℕ} (s : Finset (Fin m)) :
    Even (parityExtension s).card := by
  unfold parityExtension
  split_ifs with heven
  · simpa using heven
  · have h0 : (0 : Fin (m+1)) ∉ s.map (Fin.succEmb m) := by simp
    rw [Finset.card_insert_of_notMem h0, Finset.card_map, Nat.even_add_one]
    exact heven

private theorem parityExtension_inj {m : ℕ} : Function.Injective (@parityExtension m) := by
  intro a b hab
  ext i
  rw [← parityExtension_succ a i, hab, parityExtension_succ]

/-- On `m+1` visible bits every exact even-parity cover needs at least `2^floor(m/2)`
branches, even with arbitrary branch-specific auxiliary ranks and coordinate selectors. -/
theorem parity_projected_cover_lower_bound {m d : ℕ} (N : Fin d → ℕ)
    (v : ∀ k, Fin (m+1) → Fin (N k)) (E : ∀ k, List (MonotoneEdge (N k)))
    (lo hi : ∀ k, Fin (N k) → ℤ)
    (h : ∀ s, Even s.card ↔ ∃ k : Fin d, Projected (v k) (E k) (lo k) (hi k) s) :
    2 ^ (m / 2) ≤ d := by
  classical
  let F (k : Fin d) := Finset.univ.filter (Projected (v k) (E k) (lo k) (hi k))
  have hF (k : Fin d) : (F k).card ≤ 2 ^ ((m+1)/2) := by
    apply eventown_card_le
    intro a ha b hb
    exact (h _).mpr ⟨k, projected_inter (Finset.mem_filter.mp ha).2 (Finset.mem_filter.mp hb).2⟩
  let basics : Finset (Finset (Fin m)) := Finset.univ
  have hsub : basics.image parityExtension ⊆ Finset.univ.biUnion F := by
    intro x hx
    obtain ⟨s, _, rfl⟩ := Finset.mem_image.mp hx
    obtain ⟨k, hk⟩ := (h _).mp (parityExtension_even s)
    exact Finset.mem_biUnion.mpr ⟨k, Finset.mem_univ _, Finset.mem_filter.mpr ⟨Finset.mem_univ _, hk⟩⟩
  have hsize := (Finset.card_le_card hsub).trans
    (Finset.card_biUnion_le_card_mul Finset.univ F _ (fun k _ => hF k))
  rw [Finset.card_image_of_injective _ parityExtension_inj] at hsize
  simp [basics] at hsize
  have heq : 2 ^ m = (2:ℕ) ^ (m/2) * 2 ^ ((m+1)/2) := by
    rw [← pow_add, show m/2 + (m+1)/2 = m by omega]
  rw [heq] at hsize
  exact Nat.le_of_mul_le_mul_right hsize (by positivity)

/-- The empty support may always be adjoined to a family with even pairwise intersections. -/
theorem nonzero_eventown_capacity (F : Finset (Finset (Fin n))) (hz : ∅ ∉ F)
    (h : ∀ a ∈ F, ∀ b ∈ F, Even (a ∩ b).card) : F.card + 1 ≤ 2 ^ (n / 2) := by
  have hbound := eventown_card_le (insert ∅ F) (by
    intro a ha b hb
    rcases Finset.mem_insert.mp ha with rfl | ha
    · simp
    rcases Finset.mem_insert.mp hb with rfl | hb
    · simp
    exact h a ha b hb)
  rwa [Finset.card_insert_of_notMem hz] at hbound

/-- Counting exclusively nonzero parity words removes the common admissible origin from
each branch's capacity. In three and four dimensions this rules out a two-branch cover. -/
theorem parity_nonzero_cover_bound {m d : ℕ} (N : Fin d → ℕ)
    (v : ∀ k, Fin (m+1) → Fin (N k)) (E : ∀ k, List (MonotoneEdge (N k)))
    (lo hi : ∀ k, Fin (N k) → ℤ)
    (h : ∀ s, Even s.card ↔ ∃ k : Fin d, Projected (v k) (E k) (lo k) (hi k) s) :
    2 ^ m - 1 ≤ d * (2 ^ ((m+1)/2) - 1) := by
  classical
  let F (k : Fin d) := Finset.univ.filter
    (fun s => s ≠ ∅ ∧ Projected (v k) (E k) (lo k) (hi k) s)
  have hF (k : Fin d) : (F k).card ≤ 2 ^ ((m+1)/2) - 1 := by
    have hcap := nonzero_eventown_capacity (F k) (by simp [F]) (by
      intro a ha b hb
      exact (h _).mpr ⟨k,
        projected_inter (Finset.mem_filter.mp ha).2.2 (Finset.mem_filter.mp hb).2.2⟩)
    omega
  let basics := (Finset.univ : Finset (Finset (Fin m))).erase ∅
  have hsub : basics.image parityExtension ⊆ Finset.univ.biUnion F := by
    intro x hx
    obtain ⟨s, hs, rfl⟩ := Finset.mem_image.mp hx
    obtain ⟨i, hi'⟩ := Finset.nonempty_iff_ne_empty.mpr (Finset.mem_erase.mp hs).1
    have hne := Finset.nonempty_iff_ne_empty.mp ⟨i.succ, (parityExtension_succ s i).mpr hi'⟩
    obtain ⟨k, hk⟩ := (h _).mp (parityExtension_even s)
    exact Finset.mem_biUnion.mpr
      ⟨k, Finset.mem_univ _, Finset.mem_filter.mpr ⟨Finset.mem_univ _, hne, hk⟩⟩
  have hsize := (Finset.card_le_card hsub).trans
    (Finset.card_biUnion_le_card_mul Finset.univ F _ (fun k _ => hF k))
  rw [Finset.card_image_of_injective _ parityExtension_inj] at hsize
  simpa [basics, Finset.card_erase_of_mem] using hsize

/-- Each projected fixed-weight branch has at most one visible row. -/
theorem fixedWeight_projected_cover_lower_bound {n d t : ℕ} (N : Fin d → ℕ)
    (v : ∀ k, Fin n → Fin (N k)) (E : ∀ k, List (MonotoneEdge (N k)))
    (lo hi : ∀ k, Fin (N k) → ℤ)
    (h : ∀ s, s.card = t ↔ ∃ k : Fin d, Projected (v k) (E k) (lo k) (hi k) s) :
    n.choose t ≤ d := by
  classical
  let F (k : Fin d) := Finset.univ.filter (Projected (v k) (E k) (lo k) (hi k))
  have hF (k : Fin d) : (F k).card ≤ 1 := by
    apply Finset.card_le_one.mpr
    intro a ha b hb
    have ha' := (Finset.mem_filter.mp ha).2
    have hb' := (Finset.mem_filter.mp hb).2
    have ha_card := (h a).mpr ⟨k, ha'⟩
    have hb_card := (h b).mpr ⟨k, hb'⟩
    have hi_card := (h (a ∩ b)).mpr ⟨k, projected_inter ha' hb'⟩
    have left : a ∩ b = a := Finset.eq_of_subset_of_card_le Finset.inter_subset_left (by omega)
    have right : a ∩ b = b := Finset.eq_of_subset_of_card_le Finset.inter_subset_right (by omega)
    exact left.symm.trans right
  have hsub : (Finset.univ : Finset (Fin n)).powersetCard t ⊆ Finset.univ.biUnion F := by
    intro x hx
    obtain ⟨k, hk⟩ := (h x).mp (Finset.mem_powersetCard.mp hx).2
    exact Finset.mem_biUnion.mpr ⟨k, Finset.mem_univ _, Finset.mem_filter.mpr ⟨Finset.mem_univ _, hk⟩⟩
  simpa using (Finset.card_le_card hsub).trans
    (Finset.card_biUnion_le_card_mul Finset.univ F 1 (fun k _ => hF k))

/-- A single branch can attain the Eventown bound on an even number of visible bits.
The (m) pairs are selected independently, with the two coordinates of each pair equal. -/
theorem paired_even_family_attains (m : ℕ) :
    ∃ F : Finset (Finset (Fin (m+m))), F.card = 2 ^ m ∧
      (∀ a ∈ F, ∀ b ∈ F, a ∩ b ∈ F ∧ a ∪ b ∈ F) ∧ ∀ a ∈ F, Even a.card := by
  classical
  let pair (s : Finset (Fin m)) := (s.disjSum s).map finSumFinEquiv.toEmbedding
  have hinj : Function.Injective pair := by
    intro a b hab
    have he := Finset.map_injective finSumFinEquiv.toEmbedding hab
    exact Finset.disjSum_inj.mp he |>.1
  let allRows : Finset (Finset (Fin m)) := Finset.univ
  refine ⟨allRows.image pair, ?_, ?_, ?_⟩
  · rw [Finset.card_image_of_injective _ hinj]
    simp [allRows]
  · intro a ha b hb
    obtain ⟨s, _, rfl⟩ := Finset.mem_image.mp ha
    obtain ⟨t, _, rfl⟩ := Finset.mem_image.mp hb
    constructor
    · apply Finset.mem_image.mpr
      refine ⟨s ∩ t, Finset.mem_univ _, ?_⟩
      unfold pair
      rw [← Finset.map_inter]
      congr 1
      ext i
      cases i <;> simp
    · apply Finset.mem_image.mpr
      refine ⟨s ∪ t, Finset.mem_univ _, ?_⟩
      unfold pair
      rw [← Finset.map_union]
      congr 1
      ext i
      cases i <;> simp
  · intro a ha
    obtain ⟨s, _, rfl⟩ := Finset.mem_image.mp ha
    exact ⟨s.card, by simp [pair]⟩

/-- The fixed-weight lower bound is attained by one singleton box per allowed support.
No hidden ranks and no caps are required in this construction. -/
theorem fixedWeight_singleton_boxes_attain (n t : ℕ) :
    ∃ b : Fin (n.choose t) → Fin n → ℤ, ∀ s : Finset (Fin n),
      s.card = t ↔ ∃ k : Fin (n.choose t), Projected id [] (b k) (b k) s := by
  classical
  let rows := (Finset.univ : Finset (Fin n)).powersetCard t
  have hcard : rows.card = n.choose t := by simp [rows]
  let enum := rows.equivFinOfCardEq hcard
  let b (k : Fin (n.choose t)) (i : Fin n) : ℤ :=
    if i ∈ (enum.symm k).val then 1 else 0
  refine ⟨b, fun s => ⟨?_, ?_⟩⟩
  · intro hs
    have hmem : s ∈ rows := Finset.mem_powersetCard.mpr ⟨Finset.subset_univ _, hs⟩
    let k := enum ⟨s, hmem⟩
    refine ⟨k, b k, ⟨fun _ => le_rfl, fun _ => le_rfl, by simp [SatisfiesAll]⟩, ?_⟩
    intro i
    simp [b, k]
  · rintro ⟨k, z, hz, hvis⟩
    have hrow : (enum.symm k).val = s := by
      ext i
      have hzi : z i = b k i := le_antisymm (hz.2.1 i) (hz.1 i)
      have he := hvis i
      change z i = _ at he
      rw [hzi] at he
      by_cases ha : i ∈ (enum.symm k).val <;> by_cases hb : i ∈ s <;> simp_all [b]
    exact hrow ▸ (Finset.mem_powersetCard.mp (enum.symm k).property).2

end ExactNumerics.DBM.ParityCapCover
