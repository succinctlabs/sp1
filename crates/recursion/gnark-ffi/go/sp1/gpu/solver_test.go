//go:build cuda

package gpu

import (
	"math/big"
	"math/rand"
	"testing"

	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark-crypto/ecc/bls12-381/fr"
	cs "github.com/consensys/gnark/constraint/bls12-381"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
	"github.com/consensys/gnark/frontend/cs/scs"
)

type inverseCircuit struct {
	X [9]frontend.Variable
}

func (c *inverseCircuit) Define(api frontend.API) error {
	sums := make([]frontend.Variable, len(c.X)-1)
	for i := range sums {
		sums[i] = api.Add(c.X[i], api.Mul(c.X[i+1], 3))
	}
	api.(frontend.BatchInverter).BatchInvert(sums)
	return nil
}

func TestBatchInverse(t *testing.T) {
	field := ecc.BLS12_381.ScalarField()
	sparse, err := frontend.Compile(field, scs.NewBuilder, &inverseCircuit{})
	if err != nil {
		t.Fatal(err)
	}
	spr := sparse.(*cs.SparseR1CS)
	n := int(ecc.NextPowerOfTwo(uint64(spr.GetNbConstraints())))
	plonk, err := newSolver(spr, n, func() ([]uint32, [5]selector, error) { return newTrace(spr, n) })
	if err != nil {
		t.Fatal(err)
	}
	dense, err := frontend.Compile(field, r1cs.NewBuilder, &inverseCircuit{})
	if err != nil {
		t.Fatal(err)
	}
	groth16, err := newR1CSSolver(dense.(*cs.R1CS), nil)
	if err != nil {
		t.Fatal(err)
	}
	witness := make(fr.Vector, 9)
	for i := range witness {
		witness[i].SetUint64(uint64(i + 1))
	}
	for _, s := range []*levelSolver{plonk, groth16} {
		if err := s.solve(witness, nil); err != nil {
			t.Fatal(err)
		}
		s.free()
	}
	witness[0].SetInt64(-6)
	for _, s := range []*levelSolver{plonk, groth16} {
		if s.solve(witness, nil) == nil {
			t.Fatal("solved a circuit that inverts zero")
		}
		s.free()
	}
}

// A lazy sum must equal the sum of the same products taken in the field.
func TestLazySum(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	var pow192 fr.Element
	pow192.SetBigInt(new(big.Int).Lsh(big.NewInt(1), 192))
	max := ^uint64(0)
	var top fr.Element
	top.SetOne().Neg(&top)
	for round := 0; round < 2000; round++ {
		var lazy lazySum
		var want fr.Element
		for term := rng.Intn(70); term >= 0; term-- {
			var v, c, product fr.Element
			v.SetRandom()
			lo, hi := rng.Uint64(), rng.Uint64()
			// The largest values and words exercise every carry.
			switch rng.Intn(8) {
			case 0:
				v = top
			case 1:
				lo, hi = max, max
			case 2:
				v, lo, hi = top, max, max
			case 3:
				v = fr.Element{}
			}
			if rng.Intn(2) == 0 {
				hi = 0
			}
			lazy.addMul(&v, lo)
			if hi != 0 {
				lazy.addMulHigh(&v, hi)
			}
			coeff := new(big.Int).Lsh(new(big.Int).SetUint64(hi), 64)
			c.SetBigInt(coeff.Add(coeff, new(big.Int).SetUint64(lo)))
			want.Add(&want, product.Mul(&c, &v))
		}
		if got := lazy.reduce(&pow192); !got.Equal(&want) {
			t.Fatalf("round %d: got %s, want %s", round, got.String(), want.String())
		}
	}
}
