import SP1Wrap.Circuit.Poseidon2Bls
import SP1Wrap.Field.Prime
import Mathlib.Tactic

/-! The chip is the Poseidon2 instance of the reference implementation: same matrices, an
invertible S-box, and the reference output on the reference input. -/

namespace SP1Wrap.Poseidon2Bls

/-- The external matrix is `circ(2, 1, 1)`. -/
theorem matrixPermute_eq (s0 s1 s2 : Fr) :
    matrixPermute (s0, s1, s2) = (2 * s0 + s1 + s2, s0 + 2 * s1 + s2, s0 + s1 + 2 * s2) := by
  simp only [matrixPermute, Prod.mk.injEq]
  refine ⟨?_, ?_, ?_⟩ <;> ring

/-- The internal matrix is the all-ones matrix plus `diag(1, 1, 2)`. -/
theorem diffusionPermute_eq (s0 s1 s2 : Fr) :
    diffusionPermute (s0, s1, s2) =
      (2 * s0 + s1 + s2, s0 + 2 * s1 + s2, s0 + s1 + 3 * s2) := by
  simp only [diffusionPermute, Prod.mk.injEq]
  refine ⟨?_, ?_, ?_⟩ <;> ring

theorem sboxP_eq (x : Fr) : sboxP x = x ^ 5 := by
  simp only [sboxP]
  ring

/-- The inverse of 5 modulo `r - 1`. -/
private def inv5 : ℕ :=
  20974350070050476191779096203274386335076221000211055129041463479975432473805

private theorem pow_five_pow_inv5 {z : Fr} (hz : z ≠ 0) : (z ^ 5) ^ inv5 = z := by
  have h : 5 * inv5 = (Bls12381.r - 1) * 2 + 1 := by norm_num [inv5, Bls12381.r]
  rw [← pow_mul, h, pow_add, pow_mul, ZMod.pow_card_sub_one_eq_one hz, one_pow, one_mul, pow_one]

/-- `x ↦ x^5` permutes the field. -/
theorem sboxP_bijective : Function.Bijective sboxP := by
  have hinj : Function.Injective sboxP := by
    intro x y h
    rw [sboxP_eq, sboxP_eq] at h
    by_cases hx : x = 0
    · subst hx
      rw [zero_pow (by norm_num)] at h
      exact (pow_eq_zero_iff (by norm_num)).mp h.symm |>.symm
    · have hy : y ≠ 0 := by
        rintro rfl
        rw [zero_pow (by norm_num)] at h
        exact hx ((pow_eq_zero_iff (by norm_num)).mp h)
      rw [← pow_five_pow_inv5 hx, ← pow_five_pow_inv5 hy, h]
  exact ⟨hinj, Finite.injective_iff_surjective.mp hinj⟩

set_option maxRecDepth 100000 in
/-- The known answer of the `zkhash` reference implementation, as in the Rust and Go tests. -/
theorem permute_known_answer :
    permute (0, 1, 2) =
      (0x1b152349b1950b6a8ca75ee4407b6e26ca5cca5650534e56ef3fd45761fbf5f0,
       0x4c5793c87d51bdc2c08a32108437dc0000bd0275868f09ebc5f36919af5b3891,
       0x1fc8ed171e67902ca49863159fe5ba6325318843d13976143b8125f08b50dc6b) := by
  decide

end SP1Wrap.Poseidon2Bls
