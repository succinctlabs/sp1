package sp1

import (
	"bytes"
	"regexp"
	"strings"
	"testing"

	"github.com/consensys/gnark-crypto/ecc"
	groth16 "github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/backend/plonk"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
	"github.com/consensys/gnark/frontend/cs/scs"
	"github.com/consensys/gnark/test/unsafekzg"
)

type commitmentCircuit struct {
	X frontend.Variable
	Y frontend.Variable `gnark:",public"`
}

func (c *commitmentCircuit) Define(api frontend.API) error {
	commitment, err := api.(frontend.Committer).Commit(c.X)
	if err != nil {
		return err
	}
	api.AssertIsDifferent(commitment, c.Y)
	return nil
}

func TestCheckPairingOutputGuardsEveryPairingCall(t *testing.T) {
	var groth16Verifier, plonkVerifier bytes.Buffer

	r1cs, err := frontend.Compile(ecc.BLS12_381.ScalarField(), r1cs.NewBuilder, &commitmentCircuit{})
	if err != nil {
		t.Fatal(err)
	}
	_, groth16Vk, err := groth16.Setup(r1cs)
	if err != nil {
		t.Fatal(err)
	}
	if err := groth16Vk.ExportSolidity(&groth16Verifier); err != nil {
		t.Fatal(err)
	}

	scs, err := frontend.Compile(ecc.BLS12_381.ScalarField(), scs.NewBuilder, &commitmentCircuit{})
	if err != nil {
		t.Fatal(err)
	}
	srs, srsLagrange, err := unsafekzg.NewSRS(scs)
	if err != nil {
		t.Fatal(err)
	}
	_, plonkVk, err := plonk.Setup(scs, srs, srsLagrange)
	if err != nil {
		t.Fatal(err)
	}
	if err := plonkVk.ExportSolidity(&plonkVerifier); err != nil {
		t.Fatal(err)
	}

	guarded := regexp.MustCompile(`BLS12_PAIR, .*\)\n\s*(\w+) := and\((\w+), eq\(returndatasize\(\), 0x20\)\)\n`)
	for name, verifier := range map[string]string{"groth16": groth16Verifier.String(), "plonk": plonkVerifier.String()} {
		calls := strings.Count(verifier, "BLS12_PAIR,")
		if calls == 0 {
			t.Fatalf("%s: no pairing call", name)
		}
		if got := len(guarded.FindAllString(checkPairingOutput(verifier), -1)); got != calls {
			t.Errorf("%s: %d of %d pairing calls check their output", name, got, calls)
		}
	}
}
