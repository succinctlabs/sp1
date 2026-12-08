import SP1Wrap.Outer.Packing

/-!
Models the hash and the compression function of the outer (BLS12-381) configuration: `hash`,
`compress` and `select_chain_digest` of `impl FieldHasherVariable for SP1OuterGlobalContext` in
`crates/recursion/circuit/src/hash.rs`, and the native `MultiField32PaddingFreeSponge` and
`TruncatedPermutation` of Plonky3 `p3-symmetric`. The Poseidon2 permutation is a parameter.

Proves that `hash` agrees with the native hash, that it is an overwrite-mode sponge applied to an
encoding of the input, and that this encoding is injective on inputs of the same length. Inputs
of different lengths can collide.
-/

namespace SP1Wrap.Outer

/-- Rust `chunks(n)`: consecutive pieces of length `n`, the last one possibly shorter. -/
def chunks {α : Type} (n : ℕ) (l : List α) : List (List α) :=
  if n = 0 ∨ l = [] then [] else l.take n :: chunks n (l.drop n)
termination_by l.length
decreasing_by
  rename_i h
  have := List.length_pos_iff.mpr (not_or.mp h).2
  simp only [List.length_drop]
  omega

/-- The Poseidon2 state, of width 3. -/
abbrev State := Fr × Fr × Fr

/-- `state[i] = block[i]` for each `i < block.length`. -/
def overwrite (state : State) (block : List Fr) : State :=
  (block.getD 0 state.1, block.getD 1 state.2.1, block.getD 2 state.2.2)

/-- Circuit `hash`. -/
def hash (perm : State → State) (input : List KB) : Fr :=
  ((chunks 16 input).foldl
    (fun state block => perm (overwrite state ((chunks 8 block).map reduce31Circuit)))
    (0, 0, 0)).1

/-- Native `MultiField32PaddingFreeSponge::hash_iter`. -/
def hashNative (perm : State → State) (input : List KB) : Fr :=
  ((chunks 16 input).foldl
    (fun state block => perm (overwrite state ((chunks 8 block).map reduce31))) (0, 0, 0)).1

/-- Circuit `compress` and native `TruncatedPermutation::compress`, which are the same. -/
def compress (perm : State → State) (input : Fr × Fr) : Fr :=
  (perm (input.1, input.2, 0)).1

/-- Circuit `select_chain_digest`. -/
def selectChainDigest (shouldSwap : Fr) (input : Fr × Fr) : Fr × Fr :=
  (if shouldSwap = 1 then input.2 else input.1, if shouldSwap = 1 then input.1 else input.2)

/-- The overwrite-mode sponge: each block replaces the front of the state before `perm`. -/
def sponge (perm : State → State) (blocks : List (List Fr)) : Fr :=
  (blocks.foldl (fun state block => perm (overwrite state block)) (0, 0, 0)).1

/-- The blocks `hash` absorbs: 16 elements per block, 8 per field element. -/
def encode (input : List KB) : List (List Fr) :=
  (chunks 16 input).map fun block => (chunks 8 block).map reduce31

theorem hash_eq_hashNative (perm : State → State) (input : List KB) :
    hash perm input = hashNative perm input := by
  simp only [hash, hashNative, funext reduce31Circuit_eq]

theorem hash_eq_sponge (perm : State → State) (input : List KB) :
    hash perm input = sponge perm (encode input) := by
  rw [hash_eq_hashNative, hashNative, sponge, encode, List.foldl_map]

private theorem chunks_of_ne_nil {α : Type} {n : ℕ} {l : List α} (hn : n ≠ 0) (hl : l ≠ []) :
    chunks n l = l.take n :: chunks n (l.drop n) := by
  rw [chunks, ite_eq_right (not_or.mpr ⟨hn, hl⟩)]

private theorem map_chunks_injective {α β : Type} {n : ℕ} {f : List α → β} (hn : n ≠ 0)
    (hf : ∀ a b : List α, a.length = b.length → a.length ≤ n → f a = f b → a = b) (k : ℕ) :
    ∀ l₁ l₂ : List α, l₁.length = k → l₂.length = k →
      (chunks n l₁).map f = (chunks n l₂).map f → l₁ = l₂ := by
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    intro l₁ l₂ h₁ h₂ heq
    rcases Nat.eq_zero_or_pos k with rfl | hk
    · rw [List.length_eq_zero_iff.mp h₁, List.length_eq_zero_iff.mp h₂]
    · rw [chunks_of_ne_nil (l := l₁) hn (List.ne_nil_of_length_pos (h₁ ▸ hk)),
        chunks_of_ne_nil (l := l₂) hn (List.ne_nil_of_length_pos (h₂ ▸ hk)), List.map_cons,
        List.map_cons, List.cons.injEq] at heq
      have htake := hf _ _ (by simp [h₁, h₂]) (by simp) heq.1
      have hdrop := ih (k - n) (by omega) _ _ (by simp [h₁]) (by simp [h₂]) heq.2
      rw [← List.take_append_drop n l₁, ← List.take_append_drop n l₂, htake, hdrop]

/-- `encode` is injective on inputs of one length. It is not across lengths: `hash_append_zero`. -/
theorem encode_injective {l₁ l₂ : List KB} (hlen : l₁.length = l₂.length)
    (heq : encode l₁ = encode l₂) : l₁ = l₂ :=
  map_chunks_injective (by norm_num)
    (fun a b hab _ => map_chunks_injective (by norm_num)
      (fun _ _ hcd hc => reduce31_injective hcd hc) _ a b hab rfl)
    _ l₁ l₂ hlen rfl heq

/-- A collision of `hash` on inputs of one length is a collision of the sponge. -/
theorem Collision.encode {perm : State → State} {l₁ l₂ : List KB}
    (h : Collision (hash perm) l₁ l₂) (hlen : l₁.length = l₂.length) :
    Collision (sponge perm) (encode l₁) (encode l₂) :=
  ⟨fun heq => h.1 (encode_injective hlen heq), by rw [← hash_eq_sponge, ← hash_eq_sponge, h.2]⟩

private theorem map_chunks_append {α β : Type} {n : ℕ} {f : List α → β} {z : α} (hn : n ≠ 0)
    (k : ℕ) : ∀ l : List α, l.length = k → k % n ≠ 0 →
      (∀ c : List α, c.length = k % n → f (c ++ [z]) = f c) →
      (chunks n (l ++ [z])).map f = (chunks n l).map f := by
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    intro l hl hk hf
    have hpos : 0 < l.length := by
      rcases Nat.eq_zero_or_pos k with rfl | h
      · simp at hk
      · omega
    rw [chunks_of_ne_nil (l := l ++ [z]) hn (by simp),
      chunks_of_ne_nil (l := l) hn (List.ne_nil_of_length_pos hpos)]
    rcases Nat.lt_or_ge k n with h | h
    · rw [List.take_of_length_le (by simp; omega), List.drop_of_length_le (by simp; omega),
        List.take_of_length_le (by omega), List.drop_of_length_le (by omega),
        List.map_cons, List.map_cons, hf l (by rw [hl, Nat.mod_eq_of_lt h])]
    · rw [List.take_append_of_le_length (by omega), List.drop_append_of_le_length (by omega),
        List.map_cons, List.map_cons,
        ih (k - n) (by omega) (l.drop n) (by simp [hl]) (by rwa [← Nat.mod_eq_sub_mod h])
          (by rwa [← Nat.mod_eq_sub_mod h])]

private theorem reduce31_append_zero (l : List KB) : reduce31 (l ++ [0]) = reduce31 l := by
  induction l with
  | nil => simp [reduce31]
  | cons a l ih => rw [List.cons_append, reduce31, reduce31, ih]

/-- Inputs of different lengths can collide: a zero appended to a partial chunk is lost. -/
theorem hash_append_zero (perm : State → State) {l : List KB} (h : l.length % 8 ≠ 0) :
    hash perm (l ++ [0]) = hash perm l := by
  rw [hash_eq_sponge, hash_eq_sponge]
  exact congrArg (sponge perm) (map_chunks_append (by norm_num) _ l rfl (by omega) fun c hc =>
    map_chunks_append (by norm_num) _ c rfl (by omega) fun c' _ => reduce31_append_zero c')

end SP1Wrap.Outer
