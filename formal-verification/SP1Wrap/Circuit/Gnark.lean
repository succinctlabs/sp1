import SP1Wrap.Field.Defs
import SP1Wrap.Circuit.Circ

/-!
The constraints that each gnark v0.16.5 call of the wrap circuit adds, read from
`frontend/cs/{r1cs,scs}`, `std/math/bits` and `std/rangecheck`. This file is trusted. `Add`, `Sub`
and `Mul` are field operations under an assignment and need no entry.
-/

namespace SP1Wrap.Gnark

/-- `api.AssertIsEqual`. -/
def assertIsEqual (a b : Fr) : Circ Fr Unit := Circ.assert (a = b)

/-- `api.AssertIsBoolean`. -/
def assertIsBoolean (a : Fr) : Circ Fr Unit := Circ.assert (a * (1 - a) = 0)

/-- `api.AssertIsDifferent`, which inverts the difference. -/
def assertIsDifferent (a b : Fr) : Circ Fr Unit := do
  let inv ← Circ.hint (a - b)⁻¹
  Circ.assert ((a - b) * inv = 1)

/-- `api.Select`. Both builders constrain the condition to be boolean. -/
def select (b i1 i2 : Fr) : Circ Fr Fr := do
  assertIsBoolean b
  pure (b * (i1 - i2) + i2)

/-- `api.IsZero`. -/
def isZero (a : Fr) : Circ Fr Fr := do
  let x ← Circ.hint a⁻¹
  let m ← Circ.hint (if a = 0 then 1 else 0)
  Circ.assert (-a * x = m - 1)
  Circ.assert (a * m = 0)
  pure m

/-- `Σ bᵢ 2ⁱ` in the field. -/
def recompose : List Fr → Fr
  | [] => 0
  | b :: bs => b + 2 * recompose bs

/-- `Σ bᵢ 2ⁱ` over the integers. -/
def recomposeNat : List Fr → ℕ
  | [] => 0
  | b :: bs => b.val + 2 * recomposeNat bs

def hintBits (v : ℕ) : ℕ → Circ Fr (List Fr)
  | 0 => pure []
  | n + 1 => do
    let b ← Circ.hint ((v % 2 : ℕ) : Fr)
    let bs ← hintBits (v / 2) n
    pure (b :: bs)

def assertBits : List Fr → Circ Fr Unit
  | [] => pure ()
  | b :: bs => do
    assertIsBoolean b
    assertBits bs

/-- The loop of `MustBeLessOrEqCst`, most significant bit first, with gnark's product `p`. -/
def lessOrEqLoop : List (Fr × Bool) → Fr → Circ Fr Unit
  | [], _ => pure ()
  | (a, true) :: rest, p => do
    assertIsBoolean a
    lessOrEqLoop rest (p * a)
  | (a, false) :: rest, p => do
    Circ.assert ((1 - p - a) * a = 0)
    lessOrEqLoop rest p

/-- The `n` low binary digits of `x`, least significant first. -/
def natBits (x : ℕ) : ℕ → List Bool
  | 0 => []
  | n + 1 => (x % 2 == 1) :: natBits (x / 2) n

/-- `MustBeLessOrEqCst(bits, bound)`, which pads the bits with zeros to the 255 of the field. -/
def mustBeLessOrEqCst (bits : List Fr) (bound : ℕ) : Circ Fr Unit :=
  lessOrEqLoop ((bits ++ List.replicate (255 - bits.length) 0).zip (natBits bound 255)).reverse 1

/-- `api.ToBinary(v, n)`. The field has 255 bits; more digits are constant zeros. -/
def toBinary (v : Fr) (n : ℕ) : Circ Fr (List Fr) :=
  if n = 0 then Circ.fail "ToBinary: nbDigits <= 0"
  else if n = 1 then do
    assertIsBoolean v
    pure [v]
  else do
    let bits ← hintBits v.val (min n 255)
    assertBits bits
    assertIsEqual (recompose bits) v
    if 255 ≤ n then
      mustBeLessOrEqCst bits (Bls12381.r - 1)
    pure (bits ++ List.replicate (n - 255) 0)

/-- `Check(v, n)` of the checker from `rangecheck.New(api)`, taken by contract. -/
def rangeCheck (v : Fr) (n : ℕ) : Circ Fr Unit := Circ.assert (v.val < 2 ^ n)

end SP1Wrap.Gnark
