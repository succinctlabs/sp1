import SP1Wrap.Circuit.Gnark
import Mathlib.Data.Nat.Bits

/-!
A transcription of `crates/recursion/gnark-ffi/go/sp1/koalabear/koalabear.go`: KoalaBear
arithmetic in the BLS12-381 scalar field, reduced modulo `p` only when the tracked upper bound of
a wire reaches 120 bits. `g` is true when `GROTH16=1`, where range checks decompose into bits.
-/

namespace SP1Wrap.Chip

open Gnark

/-- `koalabear.Variable`. -/
structure Variable where
  value : Fr
  ub : ℕ

/-- `koalabear.ExtensionVariable`. -/
structure ExtVariable where
  c0 : Variable
  c1 : Variable
  c2 : Variable
  c3 : Variable

def zero : Variable := ⟨0, 0⟩

def newFConst (c : ℕ) : Variable := ⟨c, c⟩

def newF (v : Fr) : Variable := ⟨v, KoalaBear.p - 1⟩

def newEConst (c0 c1 c2 c3 : ℕ) : ExtVariable :=
  ⟨newFConst c0, newFConst c1, newFConst c2, newFConst c3⟩

def rangeCheck (g : Bool) (v : Fr) (n : ℕ) : Circ Fr Unit :=
  if g then do
    let _ ← toBinary v n
    pure ()
  else Gnark.rangeCheck v n

def checkBool (a : Variable) : Circ Fr Variable := do
  assertIsEqual (a.value * a.value) a.value
  pure ⟨a.value, 1⟩

/-- `KoalaBearRangeCheck`: `value < p`, through a 24 bit limb and a 7 bit limb. -/
def koalaBearRangeCheck (g : Bool) (value : Fr) : Circ Fr Unit := do
  let lowLimb ← Circ.hint ((value.val % 2 ^ 24 : ℕ) : Fr)
  let highLimb ← Circ.hint ((value.val / 2 ^ 24 : ℕ) : Fr)
  assertIsEqual (highLimb * 16777216 + lowLimb) value
  rangeCheck g highLimb 7
  rangeCheck g lowLimb 24
  let shouldCheck ← isZero (highLimb - 127)
  assertIsEqual (shouldCheck * lowLimb) 0

/-- `reduceWithMaxBits`. The Go code repeats the body of `KoalaBearRangeCheck` on the remainder. -/
def reduceWithMaxBits (g : Bool) (x : Fr) (maxNbBits : ℕ) : Circ Fr Fr :=
  if maxNbBits ≤ 30 then pure x
  else do
    let quotient ← Circ.hint ((x.val / KoalaBear.p : ℕ) : Fr)
    let remainder ← Circ.hint ((x.val % KoalaBear.p : ℕ) : Fr)
    rangeCheck g quotient (maxNbBits - 30)
    koalaBearRangeCheck g remainder
    assertIsEqual x (quotient * (KoalaBear.p : Fr) + remainder)
    pure remainder

def reduceFast (g : Bool) (x : Variable) : Circ Fr Variable :=
  if 120 ≤ x.ub.size then do
    let v ← reduceWithMaxBits g x.value x.ub.size
    pure ⟨v, KoalaBear.p - 1⟩
  else pure x

def reduceSlow (g : Bool) (x : Variable) : Circ Fr Variable :=
  if x.ub < KoalaBear.p then pure x
  else do
    let v ← reduceWithMaxBits g x.value x.ub.size
    pure ⟨v, KoalaBear.p - 1⟩

/-- `AddF(a, b, false)`. -/
def addRaw (a b : Variable) : Variable := ⟨a.value + b.value, a.ub + b.ub⟩

/-- `MulF(a, b, false)`. -/
def mulRaw (a b : Variable) : Variable := ⟨a.value * b.value, a.ub * b.ub⟩

/-- `MulFConst(a, b, false)`. -/
def mulConstRaw (a : Variable) (b : ℕ) : Variable := ⟨a.value * b, a.ub * b⟩

def addF (g : Bool) (a b : Variable) : Circ Fr Variable := reduceFast g (addRaw a b)

def mulF (g : Bool) (a b : Variable) : Circ Fr Variable := reduceFast g (mulRaw a b)

def mulFConst (g : Bool) (a : Variable) (b : ℕ) : Circ Fr Variable :=
  reduceFast g (mulConstRaw a b)

def negF (g : Bool) (a : Variable) : Circ Fr Variable :=
  let liftedModulus := (a.ub / KoalaBear.p + 1) * KoalaBear.p
  reduceFast g ⟨liftedModulus - a.value, liftedModulus⟩

def subF (g : Bool) (a b : Variable) : Circ Fr Variable := do
  let negB ← negF g b
  addF g a negB

def assertIsEqualF (g : Bool) (a b : Variable) : Circ Fr (Variable × Variable) := do
  let a2 ← reduceSlow g a
  let b2 ← reduceSlow g b
  assertIsEqual a2.value b2.value
  pure (a2, b2)

def assertNotEqualF (g : Bool) (a b : Variable) : Circ Fr Unit := do
  let a2 ← reduceSlow g a
  let b2 ← reduceSlow g b
  assertIsDifferent a2.value b2.value

def invF (g : Bool) (x : Variable) : Circ Fr Variable := do
  let result ← Circ.hint (((x.value.val : KB)⁻¹).val : Fr)
  rangeCheck g result 31
  let xinv : Variable := ⟨result, 2147483648⟩
  let product ← mulF g x xinv
  let _ ← assertIsEqualF g product (newFConst 1)
  pure xinv

def divF (g : Bool) (a b : Variable) : Circ Fr Variable := do
  let bInv ← invF g b
  mulF g a bInv

def selectF (cond : Fr) (a b : Variable) : Circ Fr Variable := do
  let v ← select cond a.value b.value
  pure ⟨v, if a.ub < b.ub then b.ub else a.ub⟩

def assertIsEqualE (g : Bool) (a b : ExtVariable) : Circ Fr (ExtVariable × ExtVariable) := do
  let (a0, b0) ← assertIsEqualF g a.c0 b.c0
  let (a1, b1) ← assertIsEqualF g a.c1 b.c1
  let (a2, b2) ← assertIsEqualF g a.c2 b.c2
  let (a3, b3) ← assertIsEqualF g a.c3 b.c3
  pure (⟨a0, a1, a2, a3⟩, ⟨b0, b1, b2, b3⟩)

def selectE (cond : Fr) (a b : ExtVariable) : Circ Fr ExtVariable := do
  let v0 ← selectF cond a.c0 b.c0
  let v1 ← selectF cond a.c1 b.c1
  let v2 ← selectF cond a.c2 b.c2
  let v3 ← selectF cond a.c3 b.c3
  pure ⟨v0, v1, v2, v3⟩

def addEF (g : Bool) (a : ExtVariable) (b : Variable) : Circ Fr ExtVariable := do
  let v1 ← addF g a.c0 b
  pure ⟨v1, a.c1, a.c2, a.c3⟩

def addE (g : Bool) (a b : ExtVariable) : Circ Fr ExtVariable := do
  let v1 ← addF g a.c0 b.c0
  let v2 ← addF g a.c1 b.c1
  let v3 ← addF g a.c2 b.c2
  let v4 ← addF g a.c3 b.c3
  pure ⟨v1, v2, v3, v4⟩

def subE (g : Bool) (a b : ExtVariable) : Circ Fr ExtVariable := do
  let v1 ← subF g a.c0 b.c0
  let v2 ← subF g a.c1 b.c1
  let v3 ← subF g a.c2 b.c2
  let v4 ← subF g a.c3 b.c3
  pure ⟨v1, v2, v3, v4⟩

def subEF (g : Bool) (a : ExtVariable) (b : Variable) : Circ Fr ExtVariable := do
  let v1 ← subF g a.c0 b
  pure ⟨v1, a.c1, a.c2, a.c3⟩

/-- `MulE` with the loop over `(i, j)` unrolled; terms with `i + j ≥ 4` carry the factor 3. -/
def mulE (g : Bool) (a b : ExtVariable) : Circ Fr ExtVariable := do
  let lo (x y : Variable) (acc : Variable) := addRaw acc (mulRaw x y)
  let hi (x y : Variable) (acc : Variable) := addRaw acc (mulConstRaw (mulRaw x y) 3)
  let v0 ← reduceFast g (hi a.c3 b.c1 (hi a.c2 b.c2 (hi a.c1 b.c3 (lo a.c0 b.c0 zero))))
  let v1 ← reduceFast g (hi a.c3 b.c2 (hi a.c2 b.c3 (lo a.c1 b.c0 (lo a.c0 b.c1 zero))))
  let v2 ← reduceFast g (hi a.c3 b.c3 (lo a.c2 b.c0 (lo a.c1 b.c1 (lo a.c0 b.c2 zero))))
  let v3 ← reduceFast g (lo a.c3 b.c0 (lo a.c2 b.c1 (lo a.c1 b.c2 (lo a.c0 b.c3 zero))))
  pure ⟨v0, v1, v2, v3⟩

def mulEF (g : Bool) (a : ExtVariable) (b : Variable) : Circ Fr ExtVariable := do
  let v1 ← mulF g a.c0 b
  let v2 ← mulF g a.c1 b
  let v3 ← mulF g a.c2 b
  let v4 ← mulF g a.c3 b
  pure ⟨v1, v2, v3, v4⟩

def invE (g : Bool) (x : ExtVariable) : Circ Fr ExtVariable := do
  let inv : KBExt := (⟨x.c0.value.val, x.c1.value.val, x.c2.value.val, x.c3.value.val⟩ : KBExt)⁻¹
  let r0 ← Circ.hint (inv.c0.val : Fr)
  let r1 ← Circ.hint (inv.c1.val : Fr)
  let r2 ← Circ.hint (inv.c2.val : Fr)
  let r3 ← Circ.hint (inv.c3.val : Fr)
  rangeCheck g r0 31
  rangeCheck g r1 31
  rangeCheck g r2 31
  rangeCheck g r3 31
  let out : ExtVariable := ⟨⟨r0, 2147483648⟩, ⟨r1, 2147483648⟩, ⟨r2, 2147483648⟩, ⟨r3, 2147483648⟩⟩
  let product ← mulE g x out
  let _ ← assertIsEqualE g product (newEConst 1 0 0 0)
  pure out

def divE (g : Bool) (a b : ExtVariable) : Circ Fr ExtVariable := do
  let bInv ← invE g b
  mulE g a bInv

def divEF (g : Bool) (a : ExtVariable) (b : Variable) : Circ Fr ExtVariable := do
  let bInv ← invF g b
  mulEF g a bInv

def negE (g : Bool) (a : ExtVariable) : Circ Fr ExtVariable := do
  let v1 ← negF g a.c0
  let v2 ← negF g a.c1
  let v3 ← negF g a.c2
  let v4 ← negF g a.c3
  pure ⟨v1, v2, v3, v4⟩

/-- `Chip.ToBinary`: the 31 binary digits of the reduced value. -/
def toBinaryF (g : Bool) (x : Variable) : Circ Fr (List Fr) := do
  let reduced ← reduceSlow g x
  toBinary reduced.value 31

def reduceE (g : Bool) (x : ExtVariable) : Circ Fr ExtVariable := do
  let v0 ← reduceSlow g x.c0
  let v1 ← reduceSlow g x.c1
  let v2 ← reduceSlow g x.c2
  let v3 ← reduceSlow g x.c3
  pure ⟨v0, v1, v2, v3⟩

end SP1Wrap.Chip
