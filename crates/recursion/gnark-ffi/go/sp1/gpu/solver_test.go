//go:build cuda

package gpu

import (
	"math/big"
	"math/rand"
	"testing"

	"github.com/consensys/gnark-crypto/ecc/bls12-381/fr"
)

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
