import SP1Wrap.Dsl.Op

/-!
Which JSON argument is which operand, following the `switch` in `Circuit.Define`
(`crates/recursion/gnark-ffi/go/sp1/sp1.go`). This file is trusted.
-/

namespace SP1Wrap

/-- A decimal numeral without leading zeros, the form that Go and Lean read alike. -/
def parseNat (s : String) : Option Nat :=
  match s.toList with
  | [] => none
  | '0' :: _ :: _ => none
  | cs => if cs.all Char.isDigit then s.toNat? else none

def Op.decode (opcode : String) (args : Array (Array String)) : Except String Op := do
  let name (i : Nat) : Except String String :=
    match args[i]? >>= (·[0]?) with
    | some s => pure s
    | none => throw s!"{opcode}: argument {i} is missing"
  let names (i : Nat) : Except String (List String) :=
    match args[i]? with
    | some a => pure a.toList
    | none => throw s!"{opcode}: argument {i} is missing"
  let nat (s : String) : Except String Nat :=
    match parseNat s with
    | some n => pure n
    | none => throw s!"{opcode}: {s} is not a canonical natural number"
  match opcode with
  | "ImmV" => return .immV (← name 0) (← nat (← name 1))
  | "ImmF" => return .immF (← name 0) (← nat (← name 1))
  | "ImmE" =>
    let coeff (i : Nat) : Except String Nat :=
      match args[1]? >>= (·[i]?) with
      | some s => nat s
      | none => throw "ImmE: 4 coefficients expected"
    return .immE (← name 0) (← coeff 0) (← coeff 1) (← coeff 2) (← coeff 3)
  | "AddV" => return .arithV .add (← name 0) (← name 1) (← name 2)
  | "SubV" => return .arithV .sub (← name 0) (← name 1) (← name 2)
  | "MulV" => return .arithV .mul (← name 0) (← name 1) (← name 2)
  | "AddF" => return .arithF .add (← name 0) (← name 1) (← name 2)
  | "SubF" => return .arithF .sub (← name 0) (← name 1) (← name 2)
  | "MulF" => return .arithF .mul (← name 0) (← name 1) (← name 2)
  | "DivF" => return .arithF .div (← name 0) (← name 1) (← name 2)
  | "AddE" => return .arithE .add (← name 0) (← name 1) (← name 2)
  | "SubE" => return .arithE .sub (← name 0) (← name 1) (← name 2)
  | "MulE" => return .arithE .mul (← name 0) (← name 1) (← name 2)
  | "DivE" => return .arithE .div (← name 0) (← name 1) (← name 2)
  | "AddEF" => return .arithEF .add (← name 0) (← name 1) (← name 2)
  | "SubEF" => return .arithEF .sub (← name 0) (← name 1) (← name 2)
  | "MulEF" => return .arithEF .mul (← name 0) (← name 1) (← name 2)
  | "DivEF" => return .arithEF .div (← name 0) (← name 1) (← name 2)
  | "NegE" => return .negE (← name 0) (← name 1)
  | "InvE" => return .invE (← name 0) (← name 1)
  | "Num2BitsV" => return .num2BitsV (← names 0) (← name 1) (← nat (← name 2))
  | "Num2BitsF" => return .num2BitsF (← names 0) (← name 1)
  | "Permute" => return .permute (← name 0) (← name 1) (← name 2)
  | "PermuteKoalaBear" => return .permuteKoalaBear (← (List.range 16).mapM name)
  | "SelectV" => return .selectV (← name 0) (← name 1) (← name 2) (← name 3)
  | "SelectF" => return .selectF (← name 0) (← name 1) (← name 2) (← name 3)
  | "SelectE" => return .selectE (← name 0) (← name 1) (← name 2) (← name 3)
  | "Ext2Felt" => return .ext2Felt (← name 0) (← name 1) (← name 2) (← name 3) (← name 4)
  | "AssertEqV" => return .assertEqV (← name 0) (← name 1)
  | "AssertEqF" => return .assertEqF (← name 0) (← name 1)
  | "AssertNeF" => return .assertNeF (← name 0) (← name 1)
  | "AssertEqE" => return .assertEqE (← name 0) (← name 1)
  | "PrintV" => return .printV (← name 0)
  | "PrintF" => return .printF (← name 0)
  | "PrintE" => return .printE (← name 0)
  | "WitnessV" => return .witnessV (← name 0) (← nat (← name 1))
  | "WitnessF" => return .witnessF (← name 0) (← nat (← name 1))
  | "WitnessE" => return .witnessE (← name 0) (← nat (← name 1))
  | "CommitVkeyHash" => return .commit .vkeyHash (← name 0)
  | "CommitCommitedValuesDigest" => return .commit .committedValuesDigest (← name 0)
  | "CommitExitCode" => return .commit .exitCode (← name 0)
  | "CommitProofNonce" => return .commit .proofNonce (← name 0)
  | "CommitVkRoot" => return .commit .vkRoot (← name 0)
  | "CircuitFelts2Ext" =>
    return .felts2Ext (← name 0) (← name 1) (← name 2) (← name 3) (← name 4)
  | "CircuitFelt2Var" => return .felt2Var (← name 0) (← name 1)
  | "ReduceE" => return .reduceE (← name 0)
  | "EqEval" => return .eqEval (← name 0) (← name 1) (← name 2)
  | _ => throw s!"unhandled opcode: {opcode}"

end SP1Wrap
