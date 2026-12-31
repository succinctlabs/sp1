//go:build cuda

package gpu

import (
	"context"
	"encoding/binary"
	"math/big"
	"math/rand"
	"os"
	"os/exec"
	"runtime"
	"slices"
	"strconv"
	"sync/atomic"
	"testing"
	"time"

	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark-crypto/ecc/bls12-381/fr"
	"github.com/consensys/gnark/constraint"
	cs "github.com/consensys/gnark/constraint/bls12-381"
	csolver "github.com/consensys/gnark/constraint/solver"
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

func TestSolveTaskGraphs(t *testing.T) {
	defer time.AfterFunc(time.Minute, func() { panic("a solve hangs") }).Stop()
	rng := rand.New(rand.NewSource(1))
	for range 400 {
		before := make([][]uint32, 1+rng.Intn(200))
		for task := range before {
			for range min(task, rng.Intn(4)) {
				if p := uint32(rng.Intn(task)); !slices.Contains(before[task], p) {
					before[task] = append(before[task], p)
				}
			}
		}
		s := taskGraph(before, 1+rng.Intn(8))
		for range 8 {
			broken := rng.Intn(len(before))
			s.order[broken] = uint32(len(before))
			if err := s.run(); err == nil {
				t.Fatal("solved 1 ⋅ 1 = 0")
			}
			s.order[broken] = uint32(broken) | r1cSolves
			clear(s.values[1:])
			if err := s.run(); err != nil {
				t.Fatal(err)
			}
			for task, tasks := range before {
				want := fr.One()
				for _, p := range tasks {
					want.Add(&want, &s.values[p+1])
				}
				if !s.values[task+1].Equal(&want) {
					t.Fatalf("task %d of %d ran before a task that it waits for", task, len(before))
				}
			}
		}
	}
}

func TestSolveTakesTasksByRank(t *testing.T) {
	const n = 64
	s := taskGraph(make([][]uint32, n), 1)
	byRank := rand.New(rand.NewSource(1)).Perm(n)
	for rank, task := range byRank {
		s.rank[task], s.order[task] = uint64(rank), n
	}
	for rank := n - 1; rank >= 0; rank-- {
		clear(s.values[1:])
		if err := s.run(); err == nil {
			t.Fatal("solved 1 ⋅ 1 = 0")
		}
		for _, task := range byRank[rank+1:] {
			if !s.values[task+1].IsOne() {
				t.Fatalf("the task of rank %d ran before task %d of a higher rank", rank, task)
			}
		}
		s.order[byRank[rank]] = uint32(byRank[rank]) | r1cSolves
	}
}

func taskGraph(before [][]uint32, nbWorkers int) *levelSolver {
	n := len(before)
	s := &levelSolver{
		SparseR1CS: cs.NewR1CS(0), values: make([]fr.Element, n+1), nbWires: n + 1, nbWorkers: nbWorkers,
		termWidth: 4, termMask: 0xffffffff, cBits: 3, coeffKind: []uint8{constraint.CoeffIdOne: coeffOne},
		waits: make([]int32, n), from: make([]uint32, n+1), rank: make([]uint64, n), waiting: make([]atomic.Int32, n),
	}
	s.values[0].SetOne()
	s.idle.L = &s.mu
	term := func(side, wire uint32) {
		s.terms = binary.LittleEndian.AppendUint32(s.terms, side|constraint.CoeffIdOne<<2|wire<<5)
	}
	for task := range n + 1 {
		s.termStart = append(s.termStart, uint32(len(s.terms)/4))
		s.tasks = append(s.tasks, uint32(task))
		term(0, 0)
		term(1, 0)
		if task == n {
			break
		}
		for _, p := range before[task] {
			term(0, p+1)
			s.from[p+1]++
		}
		term(2, uint32(task)+1)
		s.order = append(s.order, uint32(task)|r1cSolves)
		s.waits[task], s.rank[task] = int32(len(before[task])), uint64(len(before[task]))
	}
	s.termStart, s.terms = append(s.termStart, uint32(len(s.terms)/4)), append(s.terms, make([]byte, 8)...)
	for task := range n {
		s.from[task+1] += s.from[task]
	}
	s.later = make([]uint32, s.from[n])
	next := slices.Clone(s.from)
	for task, tasks := range before {
		for _, p := range tasks {
			s.later[next[p]] = uint32(task)
			next[p]++
		}
	}
	return s
}

func TestR1CSSolverMatchesGnark(t *testing.T) {
	for _, c := range lanesCases {
		t.Run(strconv.Itoa(c.rounds)+"x"+strconv.Itoa(c.procs), func(t *testing.T) {
			defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(c.procs))
			system, witness, solution := compileLanes(t, r1cs.NewBuilder, c.rounds)
			s, err := newR1CSSolver(system, nil)
			if err != nil {
				t.Fatal(err)
			}
			defer s.free()
			checkLanesPlan(t, s, c.rounds)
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
	for _, c := range lanesCases {
		t.Run(strconv.Itoa(c.rounds)+"x"+strconv.Itoa(c.procs), func(t *testing.T) {
			defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(c.procs))
			system, witness, solution := compileLanes(t, scs.NewBuilder, c.rounds)
			n := int(ecc.NextPowerOfTwo(uint64(system.GetNbConstraints() + len(system.Public))))
			s, err := newSolver(system, n, func() ([]uint32, [5]selector, error) { return newTrace(system, n) })
			if err != nil {
				t.Fatal(err)
			}
			defer s.free()
			checkLanesPlan(t, s, c.rounds)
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

var lanesCases = []struct{ rounds, procs int }{{4, 2}, {4, 8}, {4, runtime.NumCPU()}, {40, 2}, {16, 8}}

func checkLanesPlan(t *testing.T, s *levelSolver, rounds int) {
	if s.nbWorkers >= 4 && len(s.tasks)-1 < 8*rounds {
		t.Fatalf("%d rounds of eight chains got %d tasks", rounds, len(s.tasks)-1)
	}
	for task := range s.waits {
		for _, later := range s.later[s.from[task]:s.from[task+1]] {
			if s.nbWorkers > 1 && s.rank[later] >= s.rank[task] {
				t.Fatalf("task %d does not outrank task %d, which waits for it", task, later)
			}
		}
	}
}

func compileLanes(t *testing.T, builder frontend.NewBuilder, rounds int) (*cs.SparseR1CS, fr.Vector, any) {
	system, err := frontend.Compile(ecc.BLS12_381.ScalarField(), builder, &lanes{rounds: rounds})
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
	X      [8]frontend.Variable
	rounds int
}

func (c *lanes) Define(api frontend.API) error {
	x := slices.Clone(c.X[:])
	x[0] = api.Add(x[0], api.ToBinary(api.Div(x[0], x[1]))[0])
	for round := range c.rounds {
		sum := frontend.Variable(0)
		for k := range x {
			for range 1000 * (k + 1) {
				x[k] = api.Add(api.Mul(x[k], x[k]), 1)
			}
			x[k] = api.Div(x[k], api.Add(api.ToBinary(x[k])[0], 1))
			sum = api.Add(sum, x[k])
		}
		last := slices.Clone(x)
		for k, v := range last {
			if round == 2 {
				x[k] = api.Mul(v, sum)
				continue
			}
			twice, err := api.Compiler().NewHint(double, 1, last[(k+3)%len(x)])
			if err != nil {
				return err
			}
			x[k] = api.Add(api.Mul(v, last[(k+1)%len(x)]), twice[0])
		}
	}
	return nil
}

func double(_ *big.Int, in, out []*big.Int) error {
	out[0].Lsh(in[0], 1)
	return nil
}

func init() {
	csolver.RegisterHint(double)
}
