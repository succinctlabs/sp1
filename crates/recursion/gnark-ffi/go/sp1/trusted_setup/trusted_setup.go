package trusted_setup

import (
	"github.com/consensys/gnark-crypto/ecc"
	kzg_bls12381 "github.com/consensys/gnark-crypto/ecc/bls12-381/kzg"
	"github.com/consensys/gnark-crypto/kzg"
	"github.com/consensys/gnark/constraint"
)

func ToLagrange(scs constraint.ConstraintSystem, canonicalSRS kzg.SRS) kzg.SRS {
	var lagrangeSRS kzg.SRS

	switch srs := canonicalSRS.(type) {
	case *kzg_bls12381.SRS:
		var err error
		sizeSystem := scs.GetNbPublicVariables() + scs.GetNbConstraints()
		nextPowerTwo := ecc.NextPowerOfTwo(uint64(sizeSystem))
		newSRS := &kzg_bls12381.SRS{Vk: srs.Vk}
		newSRS.Pk.G1, err = kzg_bls12381.ToLagrangeG1(srs.Pk.G1[:nextPowerTwo])
		if err != nil {
			panic(err)
		}
		lagrangeSRS = newSRS
	default:
		panic("unrecognized curve")
	}

	return lagrangeSRS
}
