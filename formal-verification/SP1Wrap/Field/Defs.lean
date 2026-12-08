import Mathlib.Data.ZMod.Basic

/-! The two prime fields of the wrap circuit. -/

namespace SP1Wrap

/-- The KoalaBear prime `2^31 - 2^24 + 1`. -/
def KoalaBear.p : ℕ := 2130706433

/-- The BLS12-381 scalar field modulus. -/
def Bls12381.r : ℕ :=
  52435875175126190479447740508185965837690552500527637822603658699938581184513

/-- The KoalaBear field, in which the wrap proof lives. -/
abbrev KB := ZMod KoalaBear.p

/-- The BLS12-381 scalar field, in which the Groth16 and PLONK circuits live. -/
abbrev Fr := ZMod Bls12381.r

/-- The degree 4 extension `KB[x] / (x^4 - 3)`, by coefficients of `1, x, x², x³`. -/
@[ext]
structure KBExt where
  c0 : KB
  c1 : KB
  c2 : KB
  c3 : KB
  deriving DecidableEq

namespace KBExt

/-- The embedding of the base field. -/
def ofBase (a : KB) : KBExt := ⟨a, 0, 0, 0⟩

instance : Zero KBExt := ⟨ofBase 0⟩

instance : One KBExt := ⟨ofBase 1⟩

instance : Add KBExt := ⟨fun a b => ⟨a.c0 + b.c0, a.c1 + b.c1, a.c2 + b.c2, a.c3 + b.c3⟩⟩

instance : Neg KBExt := ⟨fun a => ⟨-a.c0, -a.c1, -a.c2, -a.c3⟩⟩

instance : Sub KBExt := ⟨fun a b => ⟨a.c0 - b.c0, a.c1 - b.c1, a.c2 - b.c2, a.c3 - b.c3⟩⟩

instance : Mul KBExt := ⟨fun a b =>
  ⟨a.c0 * b.c0 + 3 * (a.c1 * b.c3 + a.c2 * b.c2 + a.c3 * b.c1),
   a.c0 * b.c1 + a.c1 * b.c0 + 3 * (a.c2 * b.c3 + a.c3 * b.c2),
   a.c0 * b.c2 + a.c1 * b.c1 + a.c2 * b.c0 + 3 * (a.c3 * b.c3),
   a.c0 * b.c3 + a.c1 * b.c2 + a.c2 * b.c1 + a.c3 * b.c0⟩⟩

/-- Inverse through the tower `KB ⊂ KB[y]/(y² - 3) ⊂ KBExt` with `y = x²`. -/
instance : Inv KBExt := ⟨fun a =>
  let n0 := a.c0 * a.c0 + 3 * (a.c2 * a.c2) - 6 * (a.c1 * a.c3)
  let n1 := 2 * (a.c0 * a.c2) - a.c1 * a.c1 - 3 * (a.c3 * a.c3)
  let d := (n0 * n0 - 3 * (n1 * n1))⁻¹
  ⟨d * (a.c0 * n0 - 3 * (a.c2 * n1)), d * (3 * (a.c3 * n1) - a.c1 * n0),
   d * (a.c2 * n0 - a.c0 * n1), d * (a.c1 * n1 - a.c3 * n0)⟩⟩

end KBExt

end SP1Wrap
