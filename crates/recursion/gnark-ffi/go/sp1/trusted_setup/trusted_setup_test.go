package trusted_setup

import (
	"reflect"
	"testing"

	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/scs"
	"github.com/consensys/gnark/test/unsafekzg"
)

type powerCircuit struct {
	X        frontend.Variable
	Y        frontend.Variable `gnark:",public"`
	exponent int
}

func (c *powerCircuit) Define(api frontend.API) error {
	power := c.X
	for range c.exponent {
		power = api.Mul(power, c.X)
	}
	api.AssertIsEqual(power, c.Y)
	return nil
}

func TestToLagrangeMatchesGnarkWhenTheSystemSizeIsAPowerOfTwo(t *testing.T) {
	for exponent := 1; ; exponent++ {
		ccs, err := frontend.Compile(ecc.BLS12_381.ScalarField(), scs.NewBuilder, &powerCircuit{exponent: exponent})
		if err != nil {
			t.Fatal(err)
		}
		if size := ccs.GetNbPublicVariables() + ccs.GetNbConstraints(); size != 16 {
			continue
		}
		srs, want, err := unsafekzg.NewSRS(ccs)
		if err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(ToLagrange(ccs, srs), want) {
			t.Fatal("the Lagrange SRS differs from gnark's")
		}
		return
	}
}
