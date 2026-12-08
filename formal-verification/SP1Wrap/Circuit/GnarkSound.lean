import SP1Wrap.Circuit.Gnark
import SP1Wrap.Field.Bits
import Mathlib.Tactic

/-! What each gnark call guarantees about the values on its wires. -/

namespace SP1Wrap

namespace Gnark

open Circ

theorem boolean_iff {a : Fr} : a * (1 - a) = 0 ↔ a = 0 ∨ a = 1 := by
  rw [mul_eq_zero, sub_eq_zero, eq_comm (a := (1 : Fr))]

@[simp] theorem assertIsEqual_sat {a b : Fr} {Q : Unit → Prop} :
    (assertIsEqual a b).Sat Q ↔ a = b ∧ Q () := Iff.rfl

@[simp] theorem assertIsBoolean_sat {a : Fr} {Q : Unit → Prop} :
    (assertIsBoolean a).Sat Q ↔ (a = 0 ∨ a = 1) ∧ Q () := by
  simp only [assertIsBoolean, sat_assert, boolean_iff]

@[simp] theorem assertIsDifferent_sat {a b : Fr} {Q : Unit → Prop} :
    (assertIsDifferent a b).Sat Q ↔ a ≠ b ∧ Q () := by
  simp only [assertIsDifferent, sat_bind, sat_hint, sat_assert]
  constructor
  · rintro ⟨v, hv, hQ⟩
    refine ⟨fun h => ?_, hQ⟩
    rw [h, sub_self, zero_mul] at hv
    exact zero_ne_one hv
  · rintro ⟨hne, hQ⟩
    exact ⟨(a - b)⁻¹, mul_inv_cancel₀ (sub_ne_zero.mpr hne), hQ⟩

@[simp] theorem select_sat {b x y : Fr} {Q : Fr → Prop} :
    (select b x y).Sat Q ↔ (b = 0 ∨ b = 1) ∧ Q (if b = 1 then x else y) := by
  simp only [select, sat_bind, assertIsBoolean_sat, sat_pure]
  refine and_congr_right fun hb => ?_
  rcases hb with rfl | rfl <;> simp

@[simp] theorem isZero_sat {a : Fr} {Q : Fr → Prop} :
    (isZero a).Sat Q ↔ Q (if a = 0 then 1 else 0) := by
  simp only [isZero, sat_bind, sat_hint, sat_assert, sat_pure]
  constructor
  · rintro ⟨x, m, h1, h2, hQ⟩
    by_cases ha : a = 0
    · subst ha
      have hm : m = 1 := by linear_combination -h1
      simpa [hm] using hQ
    · have hm : m = 0 := (mul_eq_zero.mp h2).resolve_left ha
      simpa [ha, hm] using hQ
  · intro hQ
    by_cases ha : a = 0
    · exact ⟨0, 1, by simp [ha], by simp [ha], by simpa [ha] using hQ⟩
    · exact ⟨a⁻¹, 0, by field_simp; ring, by simp, by simpa [ha] using hQ⟩

theorem val_boolean {b : Fr} (h : b = 0 ∨ b = 1) : b.val = 0 ∨ b.val = 1 := by
  rcases h with rfl | rfl
  · exact .inl (ZMod.val_zero)
  · exact .inr (ZMod.val_one _)

theorem assertBits_sat {bs : List Fr} {Q : Unit → Prop} :
    (assertBits bs).Sat Q ↔ (∀ b ∈ bs, b = 0 ∨ b = 1) ∧ Q () := by
  induction bs with
  | nil => simp [assertBits]
  | cons b bs ih => simp [assertBits, ih, and_assoc]

theorem hintBits_sat {v n : ℕ} {Q : List Fr → Prop} :
    (hintBits v n).Sat Q ↔ ∃ bs : List Fr, bs.length = n ∧ Q bs := by
  induction n generalizing v Q with
  | zero => simp [hintBits]
  | succ n ih =>
    simp only [hintBits, sat_bind, sat_hint, sat_pure, ih]
    constructor
    · rintro ⟨b, bs, hlen, hQ⟩
      exact ⟨b :: bs, by simp [hlen], hQ⟩
    · rintro ⟨bs, hlen, hQ⟩
      match bs, hlen with
      | b :: bs, hlen => exact ⟨b, bs, by simpa using hlen, hQ⟩

theorem recompose_eq (bs : List Fr) : recompose bs = (recomposeNat bs : Fr) := by
  induction bs with
  | nil => simp [recompose, recomposeNat]
  | cons b bs ih => simp [recompose, recomposeNat, ih]

/-- Digits that are bits are the binary digits of the number they encode. -/
theorem eq_bits_of_boolean {bs : List Fr} (h : ∀ b ∈ bs, b = 0 ∨ b = 1) :
    bs = bits (recomposeNat bs) bs.length ∧ recomposeNat bs < 2 ^ bs.length := by
  induction bs with
  | nil => simp [bits, recomposeNat]
  | cons b bs ih =>
    obtain ⟨ih1, ih2⟩ := ih fun c hc => h c (List.mem_cons_of_mem _ hc)
    have hb := val_boolean (h b List.mem_cons_self)
    have hmod : (b.val + 2 * recomposeNat bs) % 2 = b.val := by omega
    have hdiv : (b.val + 2 * recomposeNat bs) / 2 = recomposeNat bs := by omega
    refine ⟨?_, ?_⟩
    · simp only [recomposeNat, List.length_cons, bits, hmod, hdiv, ZMod.natCast_zmod_val]
      rw [← ih1]
    · simp only [recomposeNat, List.length_cons, pow_succ]
      omega

/-- The number that the bound digits of `l` encode, most significant first. -/
private def boundValue : List (Fr × Bool) → ℕ
  | [] => 0
  | (_, c) :: rest => (if c then 2 ^ rest.length else 0) + boundValue rest

private def bitsValue : List (Fr × Bool) → ℕ
  | [] => 0
  | (a, _) :: rest => a.val * 2 ^ rest.length + bitsValue rest

private theorem lessOrEqLoop_sat {l : List (Fr × Bool)} {p : Fr} {Q : Unit → Prop}
    (hp : p = 0 ∨ p = 1) (h : (lessOrEqLoop l p).Sat Q) :
    bitsValue l < 2 ^ l.length ∧ (p = 1 → bitsValue l ≤ boundValue l) ∧ Q () := by
  induction l generalizing p with
  | nil => exact ⟨by simp [bitsValue], fun _ => by simp [bitsValue, boundValue], h⟩
  | cons x rest ih =>
    obtain ⟨a, c⟩ := x
    cases c
    · simp only [lessOrEqLoop, sat_bind, sat_assert] at h
      obtain ⟨hc, h⟩ := h
      obtain ⟨hlt, hle, hQ⟩ := ih hp h
      have ha : a = 0 ∨ (a = 1 ∧ p = 0) := by
        rcases mul_eq_zero.mp hc with h1 | h1
        · rcases hp with rfl | rfl
          · exact .inr ⟨by linear_combination -h1, rfl⟩
          · exact .inl (by linear_combination -h1)
        · exact .inl h1
      rcases ha with rfl | ⟨rfl, rfl⟩
      · refine ⟨?_, fun h1 => ?_, hQ⟩
        · simp only [bitsValue, ZMod.val_zero, zero_mul, zero_add, List.length_cons, pow_succ]
          omega
        · simpa [bitsValue, boundValue] using hle h1
      · refine ⟨?_, fun h1 => absurd h1 zero_ne_one, hQ⟩
        simp only [bitsValue, ZMod.val_one, one_mul, List.length_cons, pow_succ]
        omega
    · simp only [lessOrEqLoop, sat_bind, assertIsBoolean_sat] at h
      obtain ⟨ha, h⟩ := h
      have hpa : p * a = 0 ∨ p * a = 1 := by
        rcases hp with rfl | rfl <;> rcases ha with rfl | rfl <;> simp
      obtain ⟨hlt, hle, hQ⟩ := ih hpa h
      rcases ha with rfl | rfl
      · refine ⟨?_, fun _ => ?_, hQ⟩
        · simp only [bitsValue, ZMod.val_zero, zero_mul, zero_add, List.length_cons, pow_succ]
          omega
        · simp only [bitsValue, boundValue, ZMod.val_zero, zero_mul, zero_add, ite_true]
          omega
      · refine ⟨?_, fun h1 => ?_, hQ⟩
        · simp only [bitsValue, ZMod.val_one, one_mul, List.length_cons, pow_succ]
          omega
        · have := hle (by rw [h1, one_mul])
          simp only [bitsValue, boundValue, ZMod.val_one, one_mul, ite_true]
          omega

private theorem bitsValue_reverse_zip {bs : List Fr} {cs : List Bool}
    (h : bs.length = cs.length) : bitsValue (bs.zip cs).reverse = recomposeNat bs := by
  induction bs generalizing cs with
  | nil => simp [bitsValue, recomposeNat]
  | cons b bs ih =>
    cases cs with
    | nil => simp at h
    | cons c cs =>
      have hlen : bs.length = cs.length := by simpa using h
      have happ : ∀ (l : List (Fr × Bool)) (x : Fr × Bool),
          bitsValue (l ++ [x]) = 2 * bitsValue l + x.1.val := by
        intro l x
        induction l with
        | nil => simp [bitsValue]
        | cons y l ihl =>
          obtain ⟨a, c⟩ := y
          simp only [List.cons_append, bitsValue, ihl, List.length_append, List.length_cons,
            List.length_nil, pow_succ]
          ring
      rw [List.zip_cons_cons, List.reverse_cons, happ, ih hlen, recomposeNat]
      ring

private theorem boundValue_reverse_zip {bs : List Fr} (x : ℕ) :
    boundValue (bs.zip (natBits x bs.length)).reverse = x % 2 ^ bs.length := by
  induction bs generalizing x with
  | nil => simp [boundValue, natBits, Nat.mod_one]
  | cons b bs ih =>
    have happ : ∀ (l : List (Fr × Bool)) (y : Fr × Bool),
        boundValue (l ++ [y]) = 2 * boundValue l + if y.2 then 1 else 0 := by
      intro l y
      induction l with
      | nil => simp [boundValue]
      | cons z l ihl =>
        obtain ⟨a, c⟩ := z
        simp only [List.cons_append, boundValue, ihl, List.length_append, List.length_cons,
          List.length_nil, pow_succ]
        split_ifs <;> ring
    rw [List.length_cons, natBits, List.zip_cons_cons, List.reverse_cons, happ, ih, pow_succ]
    have h2 : x % 2 = 0 ∨ x % 2 = 1 := by omega
    have hdm := Nat.div_add_mod x 2
    have hmm := Nat.mod_mul_right_div_self x 2 (2 ^ bs.length)
    have hm := Nat.div_add_mod (x % (2 * 2 ^ bs.length)) 2
    have hmod : x % (2 * 2 ^ bs.length) % 2 = x % 2 := Nat.mod_mul_right_mod x 2 _
    rw [Nat.mul_comm (2 ^ bs.length) 2]
    rcases h2 with h2 | h2 <;> simp [h2] <;> omega

private theorem natBits_length (x n : ℕ) : (natBits x n).length = n := by
  induction n generalizing x with
  | zero => rfl
  | succ n ih => simp [natBits, ih]

theorem mustBeLessOrEqCst_sat {bs : List Fr} {bound : ℕ} {Q : Unit → Prop}
    (hlen : bs.length = 255) (hbound : bound < 2 ^ 255)
    (h : (mustBeLessOrEqCst bs bound).Sat Q) : recomposeNat bs ≤ bound ∧ Q () := by
  unfold mustBeLessOrEqCst at h
  rw [hlen, Nat.sub_self, List.replicate_zero, List.append_nil] at h
  obtain ⟨-, hle, hQ⟩ := lessOrEqLoop_sat (.inr rfl) h
  have hbv := boundValue_reverse_zip (bs := bs) bound
  rw [hlen] at hbv
  rw [bitsValue_reverse_zip (by rw [hlen, natBits_length]), hbv, Nat.mod_eq_of_lt hbound] at hle
  exact ⟨hle rfl, hQ⟩

private theorem digits_eq {bs : List Fr} {v : Fr} (hbool : ∀ b ∈ bs, b = 0 ∨ b = 1)
    (hrec : recompose bs = v) (hlt : recomposeNat bs < Bls12381.r) :
    bs = bits v.val bs.length ∧ v.val < 2 ^ bs.length := by
  have hval : v.val = recomposeNat bs := by
    rw [← hrec, recompose_eq, ZMod.val_natCast_of_lt hlt]
  rw [hval]
  exact eq_bits_of_boolean hbool

/-- `ToBinary` returns the binary digits of the canonical value and bounds that value. -/
theorem toBinary_sat {v : Fr} {n : ℕ} {Q : List Fr → Prop} (h : (toBinary v n).Sat Q) :
    v.val < 2 ^ n ∧ Q (bits v.val n) := by
  have hr := Bls12381.r_gt
  have hpos := Bls12381.r_prime.pos
  unfold toBinary at h
  split_ifs at h with h0 h1 h2
  · exact absurd h (by simp)
  · subst h1
    simp only [sat_bind, assertIsBoolean_sat, sat_pure] at h
    obtain ⟨hb, hQ⟩ := h
    rcases hb with rfl | rfl
    · simpa [bits] using hQ
    · have : (1 : Fr).val = 1 := ZMod.val_one _
      simpa [bits, this] using hQ
  · simp only [sat_bind, hintBits_sat, assertBits_sat, assertIsEqual_sat, sat_pure] at h
    obtain ⟨bs, hlen, hbool, hrec, h⟩ := h
    have h255 : bs.length = 255 := by omega
    obtain ⟨hle, hQ⟩ := mustBeLessOrEqCst_sat h255 (by have := Bls12381.r_lt; omega) h
    obtain ⟨hbits, hlt⟩ := digits_eq hbool hrec (by omega)
    rw [hlen, show min n 255 = 255 by omega] at hbits hlt
    have hpow : (2 : ℕ) ^ 255 ≤ 2 ^ n := Nat.pow_le_pow_right (by norm_num) h2
    refine ⟨by omega, ?_⟩
    rw [hbits, bits_append_zero hlt, show 255 + (n - 255) = n by omega] at hQ
    exact hQ
  · simp only [sat_bind, hintBits_sat, assertBits_sat, assertIsEqual_sat, sat_pure] at h
    obtain ⟨bs, hlen, hbool, hrec, hQ⟩ := h
    have hmin : min n 255 = n := by omega
    rw [hmin] at hlen
    have hpow : (2 : ℕ) ^ n ≤ 2 ^ 254 := Nat.pow_le_pow_right (by norm_num) (by omega)
    have hN := (eq_bits_of_boolean hbool).2
    rw [hlen] at hN
    obtain ⟨hbits, hlt⟩ := digits_eq hbool hrec (by omega)
    rw [hlen] at hbits hlt
    refine ⟨hlt, ?_⟩
    rw [hbits, show n - 255 = 0 by omega] at hQ
    simpa using hQ

@[simp] theorem rangeCheck_sat {v : Fr} {n : ℕ} {Q : Unit → Prop} :
    (rangeCheck v n).Sat Q ↔ v.val < 2 ^ n ∧ Q () := Iff.rfl

end Gnark

end SP1Wrap
