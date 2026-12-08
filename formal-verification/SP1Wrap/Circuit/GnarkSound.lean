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
  split_ifs at h with h1 h2
  · subst h1
    simp only [sat_bind, assertIsBoolean_sat, sat_pure] at h
    obtain ⟨hb, hQ⟩ := h
    rcases hb with rfl | rfl
    · simpa [bits] using hQ
    · have : (1 : Fr).val = 1 := ZMod.val_one _
      simpa [bits, this] using hQ
  · simp only [sat_bind, hintBits_sat, assertBits_sat, assertIsEqual_sat, sat_assert,
      sat_pure] at h
    obtain ⟨bs, hlen, hbool, hrec, hle, hQ⟩ := h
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
