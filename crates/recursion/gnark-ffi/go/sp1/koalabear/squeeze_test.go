package koalabear

import (
	"math/big"
	"testing"

	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark/constraint/solver"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
	"github.com/consensys/gnark/frontend/cs/scs"
)

type squeezeCircuit struct {
	Word   frontend.Variable
	Digits [squeezeLimbs]frontend.Variable
}

func (s *squeezeCircuit) Define(api frontend.API) error {
	for i, d := range NewChip(api).Squeeze(s.Word) {
		api.AssertIsEqual(d.Value, s.Digits[i])
	}
	return nil
}

func TestSqueeze(t *testing.T) {
	field := ecc.BLS12_381.ScalarField()
	base := new(big.Int).Exp(modulus, big.NewInt(squeezeLimbs), nil)
	lastBlock := new(big.Int).Mul(new(big.Int).Div(field, base), base)

	// Compute the expected digits independently of the solver hint.
	assignment := func(word *big.Int) *squeezeCircuit {
		s := &squeezeCircuit{Word: word}
		for i := range s.Digits {
			power := new(big.Int).Exp(modulus, big.NewInt(int64(i)), nil)
			s.Digits[i] = new(big.Int).Mod(new(big.Int).Div(word, power), modulus)
		}
		return s
	}

	for _, name := range []string{"plonk", "groth16"} {
		t.Run(name, func(t *testing.T) {
			var builder frontend.NewBuilder = scs.NewBuilder
			t.Setenv("GROTH16", "0")
			if name == "groth16" {
				builder = r1cs.NewBuilder
				t.Setenv("GROTH16", "1")
			}
			cs, err := frontend.Compile(field, builder, &squeezeCircuit{})
			if err != nil {
				t.Fatal(err)
			}
			// The isolated circuit currently costs 745 PLONK or 573 Groth16
			// constraints, including the range-check setup.
			if n := cs.GetNbConstraints(); n > 1000 {
				t.Fatalf("unexpected squeeze cost: %d constraints", n)
			}
			for _, word := range []*big.Int{
				big.NewInt(0), modulus_sub_1, modulus, new(big.Int).Sub(base, big.NewInt(1)), base,
				new(big.Int).Sub(lastBlock, big.NewInt(1)), lastBlock, new(big.Int).Sub(field, big.NewInt(1)),
			} {
				w, err := frontend.NewWitness(assignment(word), field)
				if err != nil {
					t.Fatal(err)
				}
				if err := cs.IsSolved(w); err != nil {
					t.Fatalf("word %s: %v", word, err)
				}
			}

			// For each position i, represent p^(i+1) by a single digit p at i.
			// The integer recomposes exactly. Supply the low and high limbs too
			// so it is the constraints that must reject the out-of-range digit.
			split := func(_ *big.Int, in, out []*big.Int) error {
				out[1].QuoRem(in[0], big.NewInt(1<<24), out[0])
				return nil
			}
			for i := range squeezeLimbs {
				s := assignment(big.NewInt(0))
				s.Word = new(big.Int).Exp(modulus, big.NewInt(int64(i+1)), nil)
				s.Digits[i] = modulus
				w, err := frontend.NewWitness(s, field)
				if err != nil {
					t.Fatal(err)
				}
				hint := func(_ *big.Int, _ []*big.Int, out []*big.Int) error {
					for _, v := range out {
						v.SetInt64(0)
					}
					out[i].Set(modulus)
					return nil
				}
				if err := cs.IsSolved(w,
					solver.OverrideHint(solver.GetHintID(squeezeHint), hint),
					solver.OverrideHint(solver.GetHintID(SplitLimbsHint), split),
				); err == nil {
					t.Fatalf("accepted digit p at position %d", i)
				}
			}

			// The field modulus and the next block both exceed the canonical range.
			// Even a hint and digits that agree with each other must be rejected.
			for _, word := range []*big.Int{field, new(big.Int).Add(lastBlock, base)} {
				w, err := frontend.NewWitness(assignment(word), field)
				if err != nil {
					t.Fatal(err)
				}
				hint := func(p *big.Int, _ []*big.Int, out []*big.Int) error {
					return squeezeHint(p, []*big.Int{word}, out)
				}
				if err := cs.IsSolved(w, solver.OverrideHint(solver.GetHintID(squeezeHint), hint)); err == nil {
					t.Fatalf("accepted noncanonical word %s", word)
				}
			}
		})
	}
}
