//go:build cuda

package gpu

import (
	"math/big"
	"slices"
	"testing"

	"github.com/consensys/gnark-crypto/ecc"
	curve "github.com/consensys/gnark-crypto/ecc/bls12-381"
	"github.com/consensys/gnark-crypto/ecc/bls12-381/fr"
)

func TestCurveKernelsMatchGnark(t *testing.T) {
	t.Cleanup(freeAll)
	const n = 1 << 12
	_, _, g1, g2 := curve.Generators()
	scalars := make([]fr.Element, n)
	points, points2 := make([]curve.G1Affine, n), make([]curve.G2Affine, n)
	for i := range n {
		scalars[i].SetRandom()
		k := big.NewInt(int64(i * i))
		points[i].ScalarMultiplication(&g1, k)
		points2[i].ScalarMultiplication(&g2, k)
	}
	scalars[1].SetOne().Neg(&scalars[1])
	scalars[2].SetZero()
	points[4], points2[4], scalars[4] = points[3], points2[3], scalars[3]
	points[6].Neg(&points[5])
	points2[6].Neg(&points2[5])
	scalars[6] = scalars[5]

	var compressed []byte
	for i := range points {
		b := points[i].Bytes()
		compressed = append(compressed, b[:]...)
	}
	decoded := make([]curve.G1Affine, n)
	if err := decompressG1(decoded, compressed); err != nil || !slices.Equal(decoded, points) {
		t.Fatalf("decompressed points differ from gnark's: %v", err)
	}
	compressed[0] = 0xe0
	if decompressG1(decoded, compressed) == nil {
		t.Fatal("accepted an invalid compressed point")
	}

	var want curve.G1Affine
	if _, err := want.MultiExp(points, scalars, ecc.MultiExpConfig{}); err != nil {
		t.Fatal(err)
	}
	if got := msmHost(points, scalars); !got.Equal(&want) {
		t.Fatalf("G1 MSM: got %s, want %s", got.String(), want.String())
	}
	var want2 curve.G2Affine
	if _, err := want2.MultiExp(points2, scalars, ecc.MultiExpConfig{}); err != nil {
		t.Fatal(err)
	}
	if got := msmG2(upload(scalars), upload(points2), n); !got.Equal(&want2) {
		t.Fatalf("G2 MSM: got %s, want %s", got.String(), want2.String())
	}
}
