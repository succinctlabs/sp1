package koalabear

import (
	"math/big"
	"os"

	"github.com/consensys/gnark/constraint/solver"
	"github.com/consensys/gnark/frontend"
)

// Seven digits are retained because `p^8 < |Fr| < p^9` for KoalaBear p and BLS12-381 Fr.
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
	// Range check the low 7 limbs to be a valid KoalaBear.
	// Combine the low 7 limbs to form the remainder modulo `p^7`.
	for i := squeezeLimbs - 1; i >= 0; i-- {
		c.KoalaBearRangeCheck(parts[i])
		digits[i] = Variable{Value: parts[i], UpperBound: modulus_sub_1}
		remainder = c.api.Add(c.api.Mul(remainder, modulus), parts[i])
	}

	// Set `base = p^7`.
	base := new(big.Int).Exp(modulus, big.NewInt(squeezeLimbs), nil)
	// Set `maxWord = n - 1`, where `n = |Fr|`.
	maxWord := new(big.Int).Sub(c.api.Compiler().Field(), big.NewInt(1))
	// Set `maxWord = maxQ * p^7 + maxR`.
	// Here, `maxQ = 263004513296 < 2^38`.
	maxQ, maxR := new(big.Int).QuoRem(maxWord, base, new(big.Int))
	q := parts[squeezeLimbs]
	checkBits := c.RangeChecker.Check
	if os.Getenv("GROTH16") == "1" {
		checkBits = func(v frontend.Variable, n int) { c.api.ToBinary(v, n) }
	}
	// Check `0 <= q < 2^38`.
	checkBits(q, maxQ.BitLen())
	// Check `0 <= maxQ - q < 2^38`, so `0 <= q <= maxQ`.
	diff := c.api.Sub(maxQ, q)
	checkBits(diff, maxQ.BitLen())
	// If `diff != 0`, the check reduces to trivial check.
	// If `diff == 0`, the check reduces to `0 <= maxR - remainder < 2^217`,
	// Combined with `0 <= remainder < p^7` from earlier, this forces `0 <= remainder <= maxR`.
	checkBits(c.api.Mul(c.api.IsZero(diff), c.api.Sub(maxR, remainder)), base.BitLen())
	// Check that `word == q * p^7 + remainder`.
	c.api.AssertIsEqual(word, c.api.Add(c.api.Mul(q, base), remainder))
	return digits
}
