import SP1Wrap.Outer.Packing

/-!
Models how the wrap circuit packs recursion public values into BLS12-381 public inputs, as
`commit_recursion_public_values` in `crates/recursion/circuit/src/lib.rs` uses it. Circuit:
`felts_to_bls12_381_var`, `felt_proof_nonce_to_bls12_381_var` and `felt_bytes_to_bls12_381_var`
in `crates/recursion/circuit/src/utils.rs`. Native: `koalabears_to_bls12_381` in
`crates/hypercube/src/verifier/hashable_key.rs`, and `koalabears_proof_nonce_to_bls12_381` and
`koalabear_bytes_to_bls12_381` in `utils.rs`.

Proves that circuit and native agree, that the packing of at most 8 words is injective, and that
the packing of 32 bytes binds all but the top 3 bits of the first byte. The byte packing needs
every element to be below 256, which the circuit does not check.
-/

namespace SP1Wrap.Outer

/-- Native `koalabears_to_bls12_381` and `koalabears_proof_nonce_to_bls12_381`. -/
def koalabearsToBls12381 (words : List KB) : Fr :=
  words.foldl (fun result word => result * 2 ^ 31 + (word.val : Fr)) 0

/-- Circuit `felts_to_bls12_381_var` and `felt_proof_nonce_to_bls12_381_var`. -/
def feltsToBls12381Var : List KB → Fr
  | [] => 0
  | word :: words =>
    words.foldl (fun result word => result * 2 ^ 31 + (word.val : Fr)) (word.val : Fr)

/-- Native `koalabear_bytes_to_bls12_381`. -/
def koalabearBytesToBls12381 : List KB → Fr
  | [] => 0
  | byte :: bytes =>
    bytes.foldl (fun result byte => result * 256 + (byte.val : Fr)) ((byte.val % 32 : ℕ) : Fr)

/-- `bits2num_v_circuit`. -/
def bits2num (bs : List Fr) : Fr :=
  bs.zipIdx.foldl (fun result (bit, i) => result + bit * 2 ^ i) 0

/-- Circuit `felt_bytes_to_bls12_381_var`. -/
def feltBytesToBls12381Var : List KB → Fr
  | [] => 0
  | byte :: bytes =>
    bytes.foldl (fun result byte => result * 256 + bits2num (bits byte.val 31))
      (bits2num ((((bits byte.val 31).set 7 0).set 6 0).set 5 0))

theorem feltsToBls12381Var_eq (words : List KB) :
    feltsToBls12381Var words = koalabearsToBls12381 words := by
  cases words with
  | nil => rfl
  | cons word words =>
    rw [feltsToBls12381Var, koalabearsToBls12381, List.foldl_cons, zero_mul, zero_add]

/-- The packing is `reduce31` with the first word most significant. -/
theorem koalabearsToBls12381_eq (words : List KB) :
    koalabearsToBls12381 words = reduce31 words.reverse := by
  rw [koalabearsToBls12381, List.foldl_eq_foldr_reverse]
  induction words.reverse with
  | nil => rfl
  | cons a l ih => rw [List.foldr_cons, ih, reduce31]

theorem feltsToBls12381Var_injective {words₁ words₂ : List KB}
    (hlen : words₁.length = words₂.length) (h : words₁.length ≤ 8)
    (heq : feltsToBls12381Var words₁ = feltsToBls12381Var words₂) : words₁ = words₂ := by
  rw [feltsToBls12381Var_eq, feltsToBls12381Var_eq, koalabearsToBls12381_eq,
    koalabearsToBls12381_eq] at heq
  exact List.reverse_injective (reduce31_injective (by simpa using hlen) (by simpa using h) heq)

private theorem foldl_zipIdx (bs : List Fr) (k : ℕ) (result : Fr) :
    (bs.zipIdx k).foldl (fun result (bit, i) => result + bit * 2 ^ i) result =
      result + 2 ^ k * bits2num bs := by
  induction bs generalizing k result with
  | nil => simp [bits2num]
  | cons b bs ih =>
    rw [bits2num, List.zipIdx_cons, List.zipIdx_cons, List.foldl_cons, List.foldl_cons, ih, ih]
    ring

private theorem bits2num_cons (b : Fr) (bs : List Fr) :
    bits2num (b :: bs) = b + 2 * bits2num bs := by
  rw [bits2num, List.zipIdx_cons, List.foldl_cons, foldl_zipIdx]
  ring

private theorem bits2num_bits (x n : ℕ) : bits2num (bits x n) = ((x % 2 ^ n : ℕ) : Fr) := by
  induction n generalizing x with
  | zero => simp [bits, bits2num, Nat.mod_one]
  | succ n ih =>
    rw [bits, bits2num_cons, ih, pow_succ', Nat.mod_mul]
    push_cast
    ring

private theorem bits2num_set (bs : List Fr) {k : ℕ} (h : k < bs.length) :
    bits2num (bs.set k 0) = bits2num bs - bs[k] * 2 ^ k := by
  induction bs generalizing k with
  | nil => simp at h
  | cons b bs ih =>
    cases k with
    | zero => simp [bits2num_cons]
    | succ k =>
      rw [List.set_cons_succ, bits2num_cons, bits2num_cons, ih (by simpa using h),
        List.getElem_cons_succ]
      ring

private theorem bits2num_first {x : ℕ} (h : x < 2 ^ 31) :
    bits2num ((((bits x 31).set 7 0).set 6 0).set 5 0) = ((x % 32 + x / 256 * 256 : ℕ) : Fr) := by
  rw [bits2num_set _ (by simp), bits2num_set _ (by simp), bits2num_set _ (by simp), bits2num_bits]
  simp only [List.getElem_set_ne, ne_eq, Nat.reduceEqDiff, not_false_eq_true]
  rw [bits_getElem x (k := 5) (by norm_num), bits_getElem x (k := 6) (by norm_num),
    bits_getElem x (k := 7) (by norm_num)]
  have : x % 2 ^ 31 = x % 32 + x / 256 * 256 + x / 2 ^ 5 % 2 * 2 ^ 5 + x / 2 ^ 6 % 2 * 2 ^ 6 +
      x / 2 ^ 7 % 2 * 2 ^ 7 := by
    omega
  rw [this]
  push_cast
  ring

/-- The circuit takes every element in full and only drops bits 5 to 7 of the first one. -/
theorem feltBytesToBls12381Var_cons (byte : KB) (bytes : List KB) :
    feltBytesToBls12381Var (byte :: bytes) =
      bytes.foldl (fun result byte => result * 256 + (byte.val : Fr))
        ((byte.val % 32 + byte.val / 256 * 256 : ℕ) : Fr) := by
  have hlt : ∀ b : KB, b.val < 2 ^ 31 := fun b => (ZMod.val_lt b).trans KoalaBear.p_lt
  have hbyte : ∀ b : KB, bits2num (bits b.val 31) = (b.val : Fr) := fun b => by
    rw [bits2num_bits, Nat.mod_eq_of_lt (hlt b)]
  simp only [feltBytesToBls12381Var, hbyte, bits2num_first (hlt byte)]

theorem feltBytesToBls12381Var_eq {byte : KB} (bytes : List KB) (h : byte.val < 256) :
    feltBytesToBls12381Var (byte :: bytes) = koalabearBytesToBls12381 (byte :: bytes) := by
  rw [feltBytesToBls12381Var_cons, koalabearBytesToBls12381, Nat.div_eq_of_lt h, zero_mul,
    add_zero]

private theorem foldl_bytes (digits : List ℕ) (first : ℕ) :
    digits.foldl (fun (result : Fr) (digit : ℕ) => result * 256 + (digit : Fr)) (first : Fr) =
      ((Nat.ofDigits 256 (first :: digits).reverse : ℕ) : Fr) := by
  induction digits generalizing first with
  | nil => simp
  | cons digit digits ih =>
    rw [List.foldl_cons,
      show (first : Fr) * 256 + (digit : Fr) = ((first * 256 + digit : ℕ) : Fr) by push_cast; ring,
      ih]
    simp only [List.reverse_cons, Nat.ofDigits_append, Nat.ofDigits_singleton, List.length_append,
      List.length_reverse, List.length_singleton]
    push_cast
    ring

private theorem ofDigits_bytes_lt {byte : KB} {bytes : List KB} (hlen : bytes.length = 31)
    (h : ∀ b ∈ bytes, b.val < 256) :
    Nat.ofDigits 256 (byte.val % 32 :: bytes.map ZMod.val).reverse < 2 ^ 253 := by
  have hlt : Nat.ofDigits 256 (bytes.map ZMod.val).reverse <
      256 ^ (bytes.map ZMod.val).reverse.length :=
    Nat.ofDigits_lt_base_pow_length (by norm_num) (by simpa using h)
  rw [List.length_reverse, List.length_map, hlen] at hlt
  rw [List.reverse_cons, Nat.ofDigits_append, Nat.ofDigits_singleton, List.length_reverse,
    List.length_map, hlen]
  omega

/-- The value is the big-endian integer of the bytes without the top 3 bits of the first one. -/
theorem feltBytesToBls12381Var_val {byte : KB} {bytes : List KB} (hlen : bytes.length = 31)
    (h : ∀ b ∈ byte :: bytes, b.val < 256) :
    (feltBytesToBls12381Var (byte :: bytes)).val =
      Nat.ofDigits 256 (byte.val % 32 :: bytes.map ZMod.val).reverse := by
  have hcast : koalabearBytesToBls12381 (byte :: bytes) =
      ((Nat.ofDigits 256 (byte.val % 32 :: bytes.map ZMod.val).reverse : ℕ) : Fr) := by
    rw [koalabearBytesToBls12381, ← foldl_bytes, List.foldl_map]
  rw [feltBytesToBls12381Var_eq bytes (h byte List.mem_cons_self), hcast, ZMod.val_cast_of_lt]
  have := ofDigits_bytes_lt (byte := byte) hlen fun b hb => h b (List.mem_cons_of_mem _ hb)
  have := Bls12381.r_gt
  omega

theorem feltBytesToBls12381Var_val_lt {byte : KB} {bytes : List KB} (hlen : bytes.length = 31)
    (h : ∀ b ∈ byte :: bytes, b.val < 256) :
    (feltBytesToBls12381Var (byte :: bytes)).val < 2 ^ 253 :=
  feltBytesToBls12381Var_val hlen h ▸
    ofDigits_bytes_lt hlen fun b hb => h b (List.mem_cons_of_mem _ hb)

/-- The public input binds every byte except the top 3 bits of the first one. -/
theorem feltBytesToBls12381Var_injective {byte₁ byte₂ : KB} {bytes₁ bytes₂ : List KB}
    (hlen₁ : bytes₁.length = 31) (hlen₂ : bytes₂.length = 31)
    (h₁ : ∀ b ∈ byte₁ :: bytes₁, b.val < 256) (h₂ : ∀ b ∈ byte₂ :: bytes₂, b.val < 256)
    (heq : feltBytesToBls12381Var (byte₁ :: bytes₁) = feltBytesToBls12381Var (byte₂ :: bytes₂)) :
    byte₁.val % 32 = byte₂.val % 32 ∧ bytes₁ = bytes₂ := by
  have hval := congrArg ZMod.val heq
  rw [feltBytesToBls12381Var_val hlen₁ h₁, feltBytesToBls12381Var_val hlen₂ h₂] at hval
  have hdigit : ∀ {byte : KB} {bytes : List KB}, (∀ b ∈ byte :: bytes, b.val < 256) →
      ∀ x ∈ (byte.val % 32 :: bytes.map ZMod.val).reverse, x < 256 := by
    intro byte bytes h x hx
    rcases List.mem_cons.mp (List.mem_reverse.mp hx) with rfl | hx
    · omega
    · obtain ⟨b, hb, rfl⟩ := List.mem_map.mp hx
      exact h b (List.mem_cons_of_mem _ hb)
  have hcons := List.reverse_injective (Nat.ofDigits_inj_of_len_eq (by norm_num)
    (by simp [hlen₁, hlen₂]) (hdigit h₁) (hdigit h₂) hval)
  rw [List.cons.injEq] at hcons
  exact ⟨hcons.1, List.map_injective_iff.mpr (ZMod.val_injective _) hcons.2⟩

/-- Without the bound on the bytes, which the circuit does not check, the packing collides. -/
theorem feltBytesToBls12381Var_collision :
    Collision feltBytesToBls12381Var (List.replicate 30 0 ++ [1, 0])
      (List.replicate 30 0 ++ [0, 256]) := by
  have h256 : (256 : KB).val = 256 := by
    have := KoalaBear.p_gt
    exact ZMod.val_cast_of_lt (n := KoalaBear.p) (a := 256) (by omega)
  refine ⟨by simp, ?_⟩
  rw [show List.replicate 30 (0 : KB) ++ [1, 0] = 0 :: (List.replicate 29 0 ++ [1, 0]) from rfl,
    show List.replicate 30 (0 : KB) ++ [0, 256] = 0 :: (List.replicate 29 0 ++ [0, 256]) from rfl,
    feltBytesToBls12381Var_eq _ (by simp), feltBytesToBls12381Var_eq _ (by simp)]
  simp [koalabearBytesToBls12381, List.replicate, h256, ZMod.val_one, -ZMod.natCast_val]

end SP1Wrap.Outer
