import Mathlib.Algebra.Polynomial.Roots
import Mathlib.Tactic

/-!
The LogUp lemma, the reason why `verify_logup_gkr`
(`crates/hypercube/src/logup_gkr/verifier.rs`) checks a sum of fractions: if some multiplicity
`m a` is not zero, then `∑ a ∈ s, m a / (α - a)` is zero for fewer than `#s` values of `α`
outside `s`. Multiplicities are field elements, so a sum that is zero shows that the lookups
balance modulo the characteristic.
-/

namespace SP1Wrap.LogUp

open Finset Polynomial

variable {F : Type*} [Field F]

theorem card_sum_div_eq_zero_lt [Fintype F] [DecidableEq F] {s : Finset F} {m : F → F}
    (hm : ∃ a ∈ s, m a ≠ 0) : #{α | α ∉ s ∧ ∑ a ∈ s, m a / (α - a) = 0} < #s := by
  obtain ⟨a₀, ha₀, hm₀⟩ := hm
  let p : F[X] := ∑ a ∈ s, C (m a) * ∏ b ∈ s.erase a, (X - C b)
  have hp (α : F) : p.eval α = ∑ a ∈ s, m a * ∏ b ∈ s.erase a, (α - b) := by
    simp [p, eval_finsetSum, eval_prod]
  have hp₀ : p ≠ 0 := fun h => by
    have h₀ := hp a₀
    rw [h, eval_zero, sum_eq_single_of_mem a₀ ha₀ fun a _ ha =>
      mul_eq_zero_of_right _ (prod_eq_zero (mem_erase.mpr ⟨ha.symm, ha₀⟩) (sub_self a₀))] at h₀
    exact mul_ne_zero hm₀ (prod_ne_zero_iff.mpr fun b hb =>
      sub_ne_zero.mpr (ne_of_mem_erase hb).symm) h₀.symm
  have hdeg : p.natDegree < #s :=
    (natDegree_sum_le_of_forall_le _ _ fun a ha => (natDegree_C_mul_le _ _).trans <| by
      rw [natDegree_prod_of_monic _ _ fun b _ => monic_X_sub_C b]
      simp [card_erase_of_mem ha]).trans_lt (Nat.sub_lt (card_pos.mpr ⟨a₀, ha₀⟩) one_pos)
  refine (card_le_degree_of_subset_roots fun α hα => ?_).trans_lt hdeg
  obtain ⟨hα, h⟩ := (mem_filter.mp hα).2
  rw [mem_roots hp₀, IsRoot, hp, ← mul_zero (∏ b ∈ s, (α - b)), ← h, mul_sum]
  refine sum_congr rfl fun a ha => ?_
  have hne : α - a ≠ 0 := sub_ne_zero.mpr fun h => hα (h ▸ ha)
  rw [← mul_prod_erase s _ ha]
  field_simp

end SP1Wrap.LogUp
