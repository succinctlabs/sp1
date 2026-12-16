//go:build cuda

package gpu

import (
	"context"
	"math/big"
	"math/rand"
	"os"
	"os/exec"
	"runtime"
	"testing"
	"time"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	"github.com/consensys/gnark/constraint"
	cs "github.com/consensys/gnark/constraint/bn254"
)

func TestSolveWithoutAsyncPreemption(t *testing.T) {
	if os.Getenv("GODEBUG") != "asyncpreemptoff=1" {
		ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
		defer cancel()
		cmd := exec.CommandContext(ctx, os.Args[0], "-test.run=^TestSolveWithoutAsyncPreemption$")
		cmd.Env = append(os.Environ(), "GODEBUG=asyncpreemptoff=1")
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("%v\n%s", err, out)
		}
		return
	}
	s := &levelSolver{
		SparseR1CS: cs.NewR1CS(0), values: []fr.Element{fr.One()}, nbWorkers: 4,
		terms: []byte{4, 5, 6, 0, 0, 0, 0, 0, 0, 0}, termStart: []uint32{0, 3}, termWidth: 1, termMask: 0xff, cBits: 3,
		coeffKind: []uint8{constraint.CoeffIdOne: coeffOne},
	}
	level := make([]uint32, 2048)
	for range 256 {
		s.Levels = append(s.Levels, level)
	}
	s.schedule()
	collected := make(chan struct{})
	go func() {
		for range 100 {
			runtime.GC()
		}
		close(collected)
	}()
	for {
		select {
		case <-collected:
			return
		default:
		}
		if err := s.run(); err != nil {
			t.Fatal(err)
		}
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
