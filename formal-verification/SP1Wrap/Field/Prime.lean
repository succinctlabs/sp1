import SP1Wrap.Field.Defs
import Mathlib.NumberTheory.LucasPrimality
import Mathlib.Tactic.NormNum.Prime
import Mathlib.Tactic.ReduceModChar

/-! Both moduli are prime, with the size bounds the circuit arithmetic relies on. -/

namespace SP1Wrap

private theorem natCast_ne {n a b : ℕ} (h : a % n ≠ b % n) : (a : ZMod n) ≠ (b : ZMod n) :=
  fun e => h ((ZMod.natCast_eq_natCast_iff' a b n).mp e)

namespace KoalaBear

/-- Lucas certificate with witness 3. -/
theorem p_prime : Nat.Prime p := by
  refine lucas_primality p 3 ?_ fun q hq hdvd => ?_
  · unfold p; reduce_mod_char
  · have hp : p - 1 = 2 ^ 24 * 127 := by norm_num [p]
    rw [hp, hq.dvd_mul] at hdvd
    obtain h | h : q = 2 ∨ q = 127 := hdvd.imp
      (fun h => (Nat.prime_dvd_prime_iff_eq hq (by norm_num)).mp (hq.dvd_of_dvd_pow h))
      (fun h => (Nat.prime_dvd_prime_iff_eq hq (by norm_num)).mp h)
    all_goals
      subst h
      unfold p
      norm_num
      reduce_mod_char
      exact_mod_cast natCast_ne (n := 2130706433) (by norm_num)

instance : Fact (Nat.Prime p) := ⟨p_prime⟩

instance : NeZero p := ⟨p_prime.ne_zero⟩

theorem p_eq : p = 2 ^ 31 - 2 ^ 24 + 1 := by norm_num [p]

theorem p_lt : p < 2 ^ 31 := by norm_num [p]

theorem p_gt : 2 ^ 30 < p := by norm_num [p]

end KoalaBear

namespace Bls12381

theorem r_sub_one : r - 1 =
    2 ^ 32 * 3 * 11 * 19 * 10177 * 125527 * 859267 * 906349 ^ 2 * 2508409 * 2529403 * 52437899
      * 254760293 ^ 2 := by
  norm_num [r]

set_option maxRecDepth 4000 in
/-- Lucas certificate with witness 7, the generator the Rust field uses. -/
theorem r_prime : Nat.Prime r := by
  refine lucas_primality r 7 ?_ fun q hq hdvd => ?_
  · unfold r; reduce_mod_char
  · rw [r_sub_one] at hdvd
    have hpow : ∀ {a k : ℕ}, Nat.Prime a → q ∣ a ^ k → q = a := fun ha h =>
      (Nat.prime_dvd_prime_iff_eq hq ha).mp (hq.dvd_of_dvd_pow h)
    have hmul : ∀ {a : ℕ}, Nat.Prime a → q ∣ a → q = a := fun ha h =>
      (Nat.prime_dvd_prime_iff_eq hq ha).mp h
    simp only [hq.dvd_mul] at hdvd
    obtain h | h | h | h | h | h | h | h | h | h | h | h :
        q = 2 ∨ q = 3 ∨ q = 11 ∨ q = 19 ∨ q = 10177 ∨ q = 125527 ∨ q = 859267 ∨ q = 906349 ∨
          q = 2508409 ∨ q = 2529403 ∨ q = 52437899 ∨ q = 254760293 := by
      rcases hdvd with (((((((((((h | h) | h) | h) | h) | h) | h) | h) | h) | h) | h) | h)
      · exact .inl (hpow (by norm_num) h)
      · exact .inr <| .inl (hmul (by norm_num) h)
      · exact .inr <| .inr <| .inl (hmul (by norm_num) h)
      · exact .inr <| .inr <| .inr <| .inl (hmul (by norm_num) h)
      · exact .inr <| .inr <| .inr <| .inr <| .inl (hmul (by norm_num) h)
      · exact .inr <| .inr <| .inr <| .inr <| .inr <| .inl (hmul (by norm_num) h)
      · exact .inr <| .inr <| .inr <| .inr <| .inr <| .inr <| .inl (hmul (by norm_num) h)
      · exact .inr <| .inr <| .inr <| .inr <| .inr <| .inr <| .inr <| .inl (hpow (by norm_num) h)
      · exact .inr <| .inr <| .inr <| .inr <| .inr <| .inr <| .inr <| .inr <| .inl
          (hmul (by norm_num) h)
      · exact .inr <| .inr <| .inr <| .inr <| .inr <| .inr <| .inr <| .inr <| .inr <| .inl
          (hmul (by norm_num) h)
      · exact .inr <| .inr <| .inr <| .inr <| .inr <| .inr <| .inr <| .inr <| .inr <| .inr <| .inl
          (hmul (by norm_num) h)
      · exact .inr <| .inr <| .inr <| .inr <| .inr <| .inr <| .inr <| .inr <| .inr <| .inr <| .inr
          (hpow (by norm_num) h)
    all_goals
      subst h
      unfold r
      norm_num
      reduce_mod_char
      exact_mod_cast natCast_ne
        (n := 52435875175126190479447740508185965837690552500527637822603658699938581184513)
        (by norm_num)

instance : Fact (Nat.Prime r) := ⟨r_prime⟩

instance : NeZero r := ⟨r_prime.ne_zero⟩

theorem r_gt : 2 ^ 254 < r := by norm_num [r]

theorem r_lt : r < 2 ^ 255 := by norm_num [r]

end Bls12381

end SP1Wrap
