//go:build cuda

package gpu

import (
	"context"
	"math/big"
	"math/rand"
	"os"
	"os/exec"
	"runtime"
	"slices"
	"strconv"
	"testing"
	"time"

	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark-crypto/ecc/bls12-381/fr"
	"github.com/consensys/gnark/constraint"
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
	s := independentChecks(256)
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

func TestSolveOnOneProcessor(t *testing.T) {
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(1))
	s := independentChecks(1024)
	start := time.Now()
	if err := s.run(); err != nil {
		t.Fatal(err)
	}
	if took := time.Since(start); took > 5*time.Second {
		t.Fatalf("the solver waited %v for workers that had no processor", took)
	}
}

func TestSolveReturnsTheErrorOfATask(t *testing.T) {
	s := independentChecks(8)
	s.order[len(s.order)-1] = 1
	for range 100 {
		if err := s.run(); err == nil {
			t.Fatal("solved 1 ⋅ 1 = 0")
		}
	}
}

func independentChecks(nbLevels int) *levelSolver {
	s := &levelSolver{
		SparseR1CS: cs.NewR1CS(0), values: []fr.Element{fr.One()}, nbWires: 1, nbWorkers: 4,
		terms: []byte{4, 5, 6, 4, 5, 2, 0, 0, 0, 0, 0, 0, 0}, termStart: []uint32{0, 3, 6}, termWidth: 1, termMask: 0xff, cBits: 3,
		coeffKind: []uint8{constraint.CoeffIdOne: coeffOne},
	}
	level := make([]uint32, 2048)
	for range nbLevels {
		s.Levels = append(s.Levels, level)
	}
	s.schedule()
	return s
}

func TestR1CSSolverMatchesGnark(t *testing.T) {
	for _, procs := range []int{2, 8, runtime.NumCPU()} {
		t.Run(strconv.Itoa(procs), func(t *testing.T) {
			defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(procs))
			system, witness, solution := compileLanes(t, r1cs.NewBuilder)
			s, err := newR1CSSolver(system, nil)
			if err != nil {
				t.Fatal(err)
			}
			defer s.free()
			if s.nbWorkers >= 4 && len(s.tasks)-1 < 32 {
				t.Fatalf("four rounds of eight chains got %d tasks", len(s.tasks)-1)
			}
			if err := s.solve(witness, nil); err != nil {
				t.Fatal(err)
			}
			for i, want := range solution.(*cs.R1CSSolution).W {
				if !s.values[i].Equal(&want) {
					t.Fatalf("wire %d: got %s, want %s", i, s.values[i].String(), want.String())
				}
			}
		})
	}
}

func TestPlonkSolverMatchesGnark(t *testing.T) {
	for _, procs := range []int{2, 8, runtime.NumCPU()} {
		t.Run(strconv.Itoa(procs), func(t *testing.T) {
			defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(procs))
			system, witness, solution := compileLanes(t, scs.NewBuilder)
			n := int(ecc.NextPowerOfTwo(uint64(system.GetNbConstraints() + len(system.Public))))
			s, err := newSolver(system, n, func() ([]uint32, [5]selector, error) { return newTrace(system, n) })
			if err != nil {
				t.Fatal(err)
			}
			defer s.free()
			if s.nbWorkers >= 4 && len(s.tasks)-1 < 32 {
				t.Fatalf("four rounds of eight chains got %d tasks", len(s.tasks)-1)
			}
			if err := s.solve(witness, nil); err != nil {
				t.Fatal(err)
			}
			lro := solution.(*cs.SparseR1CSSolution)
			for k, column := range []fr.Vector{lro.L, lro.R, lro.O} {
				for j, want := range column {
					if got := s.values[s.wires[k*n+j]]; !got.Equal(&want) {
						t.Fatalf("column %d, row %d: got %s, want %s", k, j, got.String(), want.String())
					}
				}
			}
		})
	}
}

func compileLanes(t *testing.T, builder frontend.NewBuilder) (*cs.SparseR1CS, fr.Vector, any) {
	system, err := frontend.Compile(ecc.BLS12_381.ScalarField(), builder, &lanes{})
	if err != nil {
		t.Fatal(err)
	}
	var assignment lanes
	for k := range assignment.X {
		assignment.X[k] = k + 2
	}
	witness, err := frontend.NewWitness(&assignment, ecc.BLS12_381.ScalarField())
	if err != nil {
		t.Fatal(err)
	}
	solution, err := system.Solve(witness)
	if err != nil {
		t.Fatal(err)
	}
	return system.(*cs.SparseR1CS), witness.Vector().(fr.Vector), solution
}

type lanes struct {
	X [8]frontend.Variable
}

func (c *lanes) Define(api frontend.API) error {
	x := slices.Clone(c.X[:])
	x[0] = api.Add(x[0], api.ToBinary(api.Div(x[0], x[1]))[0])
	for round := range 4 {
		sum := frontend.Variable(0)
		for k := range x {
			for range 1000 * (k + 1) {
				x[k] = api.Add(api.Mul(x[k], x[k]), 1)
			}
			x[k] = api.Div(x[k], api.Add(api.ToBinary(x[k])[0], 1))
			sum = api.Add(sum, x[k])
		}
		for k, v := range slices.Clone(x) {
			if round == 2 {
				x[k] = api.Mul(v, sum)
			} else {
				x[k] = api.Mul(v, x[(k+1)%len(x)])
			}
		}
	}
	return nil
}
