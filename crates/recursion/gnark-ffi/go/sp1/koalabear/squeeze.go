package koalabear

import (
	"math/big"
	"os"

	"github.com/consensys/gnark/constraint/solver"
	"github.com/consensys/gnark/frontend"
)

// Seven digits are retained because p^8 < |Fr| < p^9 for KoalaBear p and BLS12-381 Fr.
const squeezeLimbs = 7

func init() {
	solver.RegisterHint(squeezeHint)
}

func squeezeHint(_ *big.Int, inputs, outputs []*big.Int) error {
	quotient := outputs[squeezeLimbs]
	quotient.Set(inputs[0])
	for _, digit := range outputs[:squeezeLimbs] {
		quotient.QuoRem(quotient, modulus, digit)
	}
	return nil
}

// Squeeze returns the low base-p digits of the canonical BLS12-381 scalar, least significant first.
func (c *Chip) Squeeze(word frontend.Variable) [squeezeLimbs]Variable {
	parts, err := c.api.Compiler().NewHint(squeezeHint, squeezeLimbs+1, word)
	if err != nil {
		panic(err)
	}

	var digits [squeezeLimbs]Variable
	var remainder frontend.Variable = 0
	for i := squeezeLimbs - 1; i >= 0; i-- {
		c.KoalaBearRangeCheck(parts[i])
		digits[i] = Variable{Value: parts[i], UpperBound: modulus_sub_1}
		remainder = c.api.Add(c.api.Mul(remainder, modulus), parts[i])
	}

	// Constrain q*p^7 + remainder as an integer, including the last, partial
	// block of Fr. Recomposition in Fr alone would also admit word + |Fr|.
	base := new(big.Int).Exp(modulus, big.NewInt(squeezeLimbs), nil)
	maxWord := new(big.Int).Sub(c.api.Compiler().Field(), big.NewInt(1))
	maxQ, maxR := new(big.Int).QuoRem(maxWord, base, new(big.Int))
	q := parts[squeezeLimbs]
	checkBits := c.RangeChecker.Check
	if os.Getenv("GROTH16") == "1" {
		checkBits = func(v frontend.Variable, n int) { c.api.ToBinary(v, n) }
	}
	checkBits(q, maxQ.BitLen())
	diff := c.api.Sub(maxQ, q)
	checkBits(diff, maxQ.BitLen())
	// Both remainders are below p^7. A negative difference wraps to a
	// 255-bit value, so this check enforces remainder <= maxR when q == maxQ.
	checkBits(c.api.Mul(c.api.IsZero(diff), c.api.Sub(maxR, remainder)), base.BitLen())
	c.api.AssertIsEqual(word, c.api.Add(c.api.Mul(q, base), remainder))
	return digits
}
