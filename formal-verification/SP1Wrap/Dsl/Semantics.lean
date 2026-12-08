import SP1Wrap.Dsl.Op
import SP1Wrap.Field.Bits
import SP1Wrap.Field.KoalaBearExt
import SP1Wrap.Circuit.Poseidon2Bls
import SP1Wrap.Circuit.Poseidon2KoalaBearSound

/-!
The reference semantics of the constraint language: every operation is the field operation it is
named after, and a program accepts a witness when no step fails.
-/

namespace SP1Wrap.Dsl

/-- The public inputs and the witness of a constraint program. -/
structure Input where
  publicInput : PublicInput → Fr
  vars : List Fr
  felts : List KB
  exts : List KBExt

structure State where
  vars : String → Option Fr := fun _ => none
  felts : String → Option KB := fun _ => none
  exts : String → Option KBExt := fun _ => none

namespace State

def setV (s : State) (k : String) (v : Fr) : State :=
  { s with vars := fun a => if k = a then some v else s.vars a }

def setF (s : State) (k : String) (v : KB) : State :=
  { s with felts := fun a => if k = a then some v else s.felts a }

def setE (s : State) (k : String) (v : KBExt) : State :=
  { s with exts := fun a => if k = a then some v else s.exts a }

def setVs (s : State) : List String → List Fr → State
  | k :: ks, v :: vs => (s.setV k v).setVs ks vs
  | _, _ => s

def setFs (s : State) : List String → List KB → State
  | k :: ks, v :: vs => (s.setF k v).setFs ks vs
  | _, _ => s

end State

def arithV : ArithV → Fr → Fr → Fr
  | .add, x, y => x + y
  | .sub, x, y => x - y
  | .mul, x, y => x * y

/-- Division fails on a zero divisor. -/
def arith {K : Type} [Field K] [DecidableEq K] : Arith → K → K → Option K
  | .add, x, y => some (x + y)
  | .sub, x, y => some (x - y)
  | .mul, x, y => some (x * y)
  | .div, x, y => if y = 0 then none else some (x / y)

def step (i : Input) (s : State) : Op → Option State
  | .immV dst c => some (s.setV dst c)
  | .immF dst c => some (s.setF dst c)
  | .immE dst c0 c1 c2 c3 => some (s.setE dst ⟨c0, c1, c2, c3⟩)
  | .arithV o dst a b => do
    let x ← s.vars a
    let y ← s.vars b
    pure (s.setV dst (arithV o x y))
  | .arithF o dst a b => do
    let x ← s.felts a
    let y ← s.felts b
    let z ← arith o x y
    pure (s.setF dst z)
  | .arithE o dst a b => do
    let x ← s.exts a
    let y ← s.exts b
    let z ← arith o x y
    pure (s.setE dst z)
  | .arithEF o dst a b => do
    let x ← s.exts a
    let y ← s.felts b
    let z ← arith o x (KBExt.ofBase y)
    pure (s.setE dst z)
  | .negE dst a => do
    let x ← s.exts a
    pure (s.setE dst (-x))
  | .invE dst a => do
    let x ← s.exts a
    if x = 0 then none else pure (s.setE dst x⁻¹)
  | .num2BitsV outs x n => do
    let v ← s.vars x
    if v.val < 2 ^ n ∧ outs.length ≤ n then pure (s.setVs outs (bits v.val n)) else none
  | .num2BitsF outs x => do
    let f ← s.felts x
    if outs.length ≤ 31 then pure (s.setVs outs (bits f.val 31)) else none
  | .permute a b c => do
    let x ← s.vars a
    let y ← s.vars b
    let z ← s.vars c
    let out := Poseidon2Bls.permute (x, y, z)
    pure (((s.setV a out.1).setV b out.2.1).setV c out.2.2)
  | .permuteKoalaBear names => do
    if names.length = 16 then
      let state ← names.mapM s.felts
      pure (s.setFs names (Poseidon2KoalaBear.permute16 state))
    else none
  | .selectV dst cond a b => do
    let c ← s.vars cond
    let x ← s.vars a
    let y ← s.vars b
    if c = 0 ∨ c = 1 then pure (s.setV dst (if c = 1 then x else y)) else none
  | .selectF dst cond a b => do
    let c ← s.vars cond
    let x ← s.felts a
    let y ← s.felts b
    if c = 0 ∨ c = 1 then pure (s.setF dst (if c = 1 then x else y)) else none
  | .selectE dst cond a b => do
    let c ← s.vars cond
    let x ← s.exts a
    let y ← s.exts b
    if c = 0 ∨ c = 1 then pure (s.setE dst (if c = 1 then x else y)) else none
  | .ext2Felt o0 o1 o2 o3 e => do
    let x ← s.exts e
    pure ((((s.setF o0 x.c0).setF o1 x.c1).setF o2 x.c2).setF o3 x.c3)
  | .assertEqV a b => do
    let x ← s.vars a
    let y ← s.vars b
    if x = y then pure s else none
  | .assertEqF a b => do
    let x ← s.felts a
    let y ← s.felts b
    if x = y then pure s else none
  | .assertNeF a b => do
    let x ← s.felts a
    let y ← s.felts b
    if x = y then none else pure s
  | .assertEqE a b => do
    let x ← s.exts a
    let y ← s.exts b
    if x = y then pure s else none
  | .printV _ => some s
  | .printF a => do
    let _ ← s.felts a
    pure s
  | .printE a => do
    let _ ← s.exts a
    pure s
  | .witnessV dst n => do
    let v ← i.vars[n]?
    pure (s.setV dst v)
  | .witnessF dst n => do
    let v ← i.felts[n]?
    pure (s.setF dst v)
  | .witnessE dst n => do
    let v ← i.exts[n]?
    pure (s.setE dst v)
  | .commit input a => do
    let v ← s.vars a
    if i.publicInput input = v then pure s else none
  | .felts2Ext dst a b c d => do
    let x0 ← s.felts a
    let x1 ← s.felts b
    let x2 ← s.felts c
    let x3 ← s.felts d
    pure (s.setE dst ⟨x0, x1, x2, x3⟩)
  | .felt2Var dst a => do
    let x ← s.felts a
    pure (s.setV dst (x.val : Fr))
  | .reduceE a => do
    let _ ← s.exts a
    pure s
  | .eqEval acc bit x => do
    let b ← s.felts bit
    let value ← s.exts x
    let a ← s.exts acc
    if b = 0 ∨ b = 1 then pure (s.setE acc (a * if b = 1 then value else 1 - value)) else none

/-- The program runs to the end on this input. -/
def Accepts (ops : List Op) (i : Input) : Prop := (ops.foldlM (step i) {}).isSome

end SP1Wrap.Dsl
