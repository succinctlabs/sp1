# Formal verification of the wrap circuit

Lean 4 proofs about the last stage of an SP1 proof: the Groth16 and PLONK circuits over BLS12-381
that verify the wrap proof, and parts of the verifier that they run.

Every theorem here is checked by the Lean kernel and uses only the axioms `propext`,
`Classical.choice` and `Quot.sound`. There is no `sorry` and no `native_decide`.

## What is proven

### The circuit implements the verifier program

The Go circuit (`crates/recursion/gnark-ffi/go/sp1`) interprets `constraints.json`, the program
that the Rust `ConstraintCompiler` emits for the wrap verifier.

`SP1Wrap.define_sound` in [Dsl/Refinement.lean](SP1Wrap/Dsl/Refinement.lean) says: if the
constraints of `Circuit.Define` are satisfiable for some program, public inputs and witness, then
the program accepts those public inputs on the KoalaBear witness that the circuit witness
encodes. The program's meaning is the reference semantics in
[Dsl/Semantics.lean](SP1Wrap/Dsl/Semantics.lean), where every operation is a field operation.

The theorem covers the Groth16 and the PLONK variant of the circuit, and every constraint program
that has canonical constants and writes each variable before it reads it. Its parts:

| File | Result |
|---|---|
| [Field/Prime.lean](SP1Wrap/Field/Prime.lean) | The KoalaBear modulus and the BLS12-381 scalar modulus are prime. |
| [Field/KoalaBearExt.lean](SP1Wrap/Field/KoalaBearExt.lean) | The degree 4 extension of KoalaBear is a field. |
| [Circuit/GnarkSound.lean](SP1Wrap/Circuit/GnarkSound.lean) | `ToBinary` returns the binary digits of the canonical value, also for 255 and more digits. |
| [Circuit/KoalaBearChipSound.lean](SP1Wrap/Circuit/KoalaBearChipSound.lean) | Each operation of the KoalaBear chip computes the KoalaBear operation. No value reaches the BLS12-381 modulus, because every stored bound is below `2^119`. |
| [Circuit/Poseidon2KoalaBearSound.lean](SP1Wrap/Circuit/Poseidon2KoalaBearSound.lean) | The KoalaBear Poseidon2 chip computes the permutation. |
| [Circuit/Poseidon2BlsSpec.lean](SP1Wrap/Circuit/Poseidon2BlsSpec.lean) | The BLS12-381 Poseidon2 chip uses the standard matrices, its S-box `x^5` is a bijection, and it reproduces the `zkhash` test vector. |

### Parts of the wrap verifier

These files model Rust functions by hand and prove properties of the models.

| File | Rust | Result |
|---|---|---|
| [Outer/Packing.lean](SP1Wrap/Outer/Packing.lean) | `reduce_31`, `split_32` | The circuit and native versions agree. Packing at most 8 KoalaBear elements does not wrap around and is injective. |
| [Outer/Hash.lean](SP1Wrap/Outer/Hash.lean) | `hash`, `compress` of `SP1OuterGlobalContext` | The circuit hash equals the native hash. It is a sponge over an encoding that is injective on inputs of one length. |
| [Outer/Merkle.lean](SP1Wrap/Outer/Merkle.lean) | `verify`, `verify_tensor_openings` | Two accepted openings of different values at one index give an explicit collision of `compress` or `hash`. |
| [Outer/Challenger.lean](SP1Wrap/Outer/Challenger.lean) | `MultiField32ChallengerVariable`, `MultiField32Challenger` | The circuit and the native challenger give the same outputs for every sequence of operations. |
| [Outer/PublicInputs.lean](SP1Wrap/Outer/PublicInputs.lean) | `felts_to_bls12_381_var`, `felt_bytes_to_bls12_381_var` and the native versions | The circuit and native packings agree. The digest and nonce packings are injective. The 32-byte packing is injective on bytes, up to the 3 cleared bits. |
| [Protocol/Jagged.lean](SP1Wrap/Protocol/Jagged.lean) | `BranchingProgram::eval` | The branching program of the jagged PCS is multilinear, and on bits it equals the indicator `index = prefix + row ∧ index < next prefix`. So it is the multilinear extension of that indicator. |
| [Protocol/Sumcheck.lean](SP1Wrap/Protocol/Sumcheck.lean) | `partially_verify_sumcheck_proof` | Soundness with error `n * d / |F|`, completeness, and the zerocheck reduction, for the interactive protocol. |
| [Protocol/LogUp.lean](SP1Wrap/Protocol/LogUp.lean) | the sum of fractions in `verify_logup_gkr` | If some multiplicity is not zero, the sum vanishes at fewer points than it has terms, apart from its poles. |
| [Protocol/Gkr.lean](SP1Wrap/Protocol/Gkr.lean) | one round of the loop in `verify_logup_gkr` | Soundness with error `(3 m + 2) / |F|` and completeness, for the interactive protocol. |

## What is trusted

- **gnark.** [Circuit/Gnark.lean](SP1Wrap/Circuit/Gnark.lean) states what each gnark call
  constrains, read from gnark v0.16.5. The range checker of the PLONK variant, a lookup
  argument, is taken by its contract. The gnark compiler, the Groth16 and PLONK provers and
  verifiers, the exported Solidity contracts and `crates/verifier` are not covered.
- **The transcription.** The files in `Circuit/` without `Sound` or `Spec` in the name, and
  [Dsl/Decode.lean](SP1Wrap/Dsl/Decode.lean), are the Go code rewritten in Lean by hand. Change
  them when the Go code changes. `check-circuit` (below) tests them against real circuits.
  The model fails when a program reads a variable that no earlier operation wrote, and it reads
  only decimal numbers without leading zeros. gnark can build a circuit for some programs outside
  these limits, and the theorem says nothing about those. The Rust compiler does not emit them,
  and `check-circuit` rejects them.
- **The models in `Outer/` and `Protocol/`** are Rust functions rewritten by hand. Nothing links
  them to the constraint program.

## What is not proven

- That the constraint program is a correct verifier. Only the parts listed above are modelled.
  The shard verifier as a whole is not: the AIR constraints in zerocheck, the composition of the
  LogUp-GKR rounds with the trace openings, the jagged sumcheck and Basefold.
- Soundness of the proof system beyond these parts: Fiat-Shamir, proximity gaps, collision
  resistance of Poseidon2.
- Completeness of the circuit. One gap is known: `EqEval` checks its bit operand on the
  unreduced wire, so it rejects a computed operand such as `p + 1`. The wrap verifier only passes
  witness elements there.

## Findings

All are also on `main`, so the BLS12-381 port did not introduce them.

1. **The transcript sees 124 bits of a commitment.** `observe_commitment` splits a commitment
   into four 64-bit digits and keeps each modulo the KoalaBear prime
   (`crates/recursion/circuit/src/challenger.rs`, and the same in Plonky3). Two commitments can
   therefore be observed identically: `split32_collision` and `observeCommitment_collision` give
   `p` and `0`. The circuit and the native verifier agree, so this is a property of the design.
2. **The 32-byte packing does not range check.** `felt_bytes_to_bls12_381_var` recomposes all 31
   bits of each element, so it is injective only if every element is a byte
   (`feltBytesToBls12381Var_collision`). The wrap circuit relies on the inner proofs for that.
   The core machine range checks these bytes in the COMMIT syscall, which this project does not
   cover.
3. **The jagged branching program does not check the length of the prefix sums.**
   `BranchingProgram::eval` (`slop/crates/jagged/src/poly.rs`) reads one bit more than the longer
   of `z_row` and `z_index` and ignores higher bits of the prefix sums. Every caller passes prefix
   sums of that length, so this is not a bug today. `eval_bits` states the condition.

## Build

Install [elan](https://github.com/leanprover/elan), then from this directory:

```bash
lake exe cache get   # downloads Mathlib, about 7 GB
lake build
```

## Check the model against a real circuit

`check-circuit` runs the Lean model of `Circuit.Define` on a `constraints.json` and a gnark
witness, with the hints an honest prover computes. By `SP1Wrap.define_run_sound`, `accepted`
means that the constraint program accepts the witness.

```bash
lake exe check-circuit ~/.sp1/circuits/<id>-plonk-dev/constraints.json \
  ~/.sp1/circuits/<id>-plonk-dev/plonk_witness.json
lake exe check-circuit --groth16 ~/.sp1/circuits/<id>-groth16-dev/constraints.json \
  ~/.sp1/circuits/<id>-groth16-dev/groth16_witness.json
```

The BLS12-381 wrap circuit has 1,643,954 constraints. The model accepts its template witness in
both variants, and rejects it after a change to one witness value or one public input.
