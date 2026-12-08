import SP1Wrap.Outer.Hash

/-!
Models the Merkle opening check of the outer configuration: `verify` in
`crates/recursion/circuit/src/basefold/merkle_tree.rs` and `verify_tensor_openings` in
`crates/recursion/circuit/src/basefold/tcs.rs`.

Proves binding: from two accepted openings at the same index, with paths of the same length, that
open different values, it computes a collision of `compress` or of `hash`. The collision is
explicit, because one exists for every permutation by counting.
-/

namespace SP1Wrap.Outer

variable (perm : State → State)

/-- The digest that `verify` recomputes and asserts to equal `merkle_root`. -/
def pathRoot (path index : List Fr) (value : Fr) : Fr :=
  (path.zip index).foldl
    (fun value (sibling, bit) => compress perm (selectChainDigest bit (value, sibling))) value

/-- The assertions of `verify_tensor_openings` for the commitment and one opened index. -/
def VerifyOpening (commit merkleRoot : Fr) (logHeight width : ℕ) (index path : List Fr)
    (values : List KB) : Prop :=
  compress perm (merkleRoot, hash perm [(logHeight : KB), (width : KB)]) = commit ∧
    pathRoot perm path index (hash perm values) = merkleRoot

/-- The inputs of `compress` at the first level where two openings reach the same digest. -/
def pathCollision : List Fr → List Fr → List Fr → Fr → Fr → (Fr × Fr) × (Fr × Fr)
  | sibling₁ :: path₁, sibling₂ :: path₂, bit :: index, value₁, value₂ =>
    let x := selectChainDigest bit (value₁, sibling₁)
    let y := selectChainDigest bit (value₂, sibling₂)
    if compress perm x = compress perm y then (x, y)
    else pathCollision path₁ path₂ index (compress perm x) (compress perm y)
  | _, _, _, _, _ => ((0, 0), (0, 0))

theorem pathRoot_binding {path₁ path₂ index : List Fr} {value₁ value₂ : Fr}
    (hlen : path₁.length = path₂.length) (hne : value₁ ≠ value₂)
    (hroot : pathRoot perm path₁ index value₁ = pathRoot perm path₂ index value₂) :
    Collision (compress perm) (pathCollision perm path₁ path₂ index value₁ value₂).1
      (pathCollision perm path₁ path₂ index value₁ value₂).2 := by
  induction path₁ generalizing path₂ index value₁ value₂ with
  | nil =>
    obtain rfl := List.length_eq_zero_iff.mp hlen.symm
    exact absurd hroot hne
  | cons sibling₁ path₁ ih =>
    obtain ⟨sibling₂, path₂, rfl⟩ := List.exists_cons_of_length_eq_add_one hlen.symm
    cases index with
    | nil => exact absurd hroot hne
    | cons bit index =>
      simp only [pathCollision]
      split
      · next hc =>
        refine ⟨fun h => hne ?_, hc⟩
        simp only [selectChainDigest, Prod.mk.injEq] at h
        split at h
        · exact h.2
        · exact h.1
      · next hc => exact ih (Nat.succ.inj hlen) hc hroot

/-- Two accepted openings of one commitment that differ in the opened values give a collision. -/
theorem verifyOpening_binding {commit merkleRoot₁ merkleRoot₂ : Fr}
    {logHeight₁ width₁ logHeight₂ width₂ : ℕ} {index path₁ path₂ : List Fr}
    {values₁ values₂ : List KB}
    (h₁ : VerifyOpening perm commit merkleRoot₁ logHeight₁ width₁ index path₁ values₁)
    (h₂ : VerifyOpening perm commit merkleRoot₂ logHeight₂ width₂ index path₂ values₂)
    (hpath : path₁.length = path₂.length) (hne : values₁ ≠ values₂) :
    Collision (compress perm) (merkleRoot₁, hash perm [(logHeight₁ : KB), (width₁ : KB)])
        (merkleRoot₂, hash perm [(logHeight₂ : KB), (width₂ : KB)]) ∨
      Collision (hash perm) values₁ values₂ ∨
      Collision (compress perm)
        (pathCollision perm path₁ path₂ index (hash perm values₁) (hash perm values₂)).1
        (pathCollision perm path₁ path₂ index (hash perm values₁) (hash perm values₂)).2 := by
  by_cases hroot : merkleRoot₁ = merkleRoot₂
  · by_cases hhash : hash perm values₁ = hash perm values₂
    · exact .inr (.inl ⟨hne, hhash⟩)
    · exact .inr (.inr (pathRoot_binding perm hpath hhash (h₁.2.trans (hroot.trans h₂.2.symm))))
  · exact .inl ⟨fun h => hroot (Prod.mk.inj h).1, h₁.1.trans h₂.1.symm⟩

end SP1Wrap.Outer
