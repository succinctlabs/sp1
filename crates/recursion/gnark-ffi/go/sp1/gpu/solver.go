//go:build cuda

package gpu

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math/big"
	"math/bits"
	"reflect"
	"runtime"
	"sync"
	"sync/atomic"

	"github.com/consensys/gnark-crypto/ecc/bls12-381/fr"
	"github.com/consensys/gnark/constraint"
	cs "github.com/consensys/gnark/constraint/bls12-381"
	csolver "github.com/consensys/gnark/constraint/solver"
)

// levelSolver mirrors gnark's bls12-381 solver. It differs in what it settles when the circuit is loaded: the
// levels fix which wire every constraint solves and how a level splits between workers, so a proof neither
// tracks solved wires nor shares a work counter. It frees the instructions and calldata, reading PLONK gates
// from the trace and R1CS constraints from packed terms.
type levelSolver struct {
	*cs.SparseR1CS
	// values are mapped for each proof and unmapped by free.
	values   []fr.Element
	mapped   []byte
	hints    map[csolver.HintID]csolver.Hint
	native   map[csolver.HintID]nativeHint
	nbWires  int
	mappings []constraint.HintMapping
	coeffInv []fr.Element

	// A PLONK gate is a row of the trace.
	wires []uint32
	sel   [5]selector
	n     int

	// Each R1CS term packs its expression (L, R or O) in 2 bits, then its coefficient in cBits, then its wire.
	// A constraint's terms come in that order, followed by the term of the wire it solves, if any.
	terms     []byte
	termStart []uint32
	termWidth int
	termMask  uint64
	cBits     uint
	coeffKind []uint8
	coeffInt  [][2]uint64
	pow192    fr.Element

	// The levels that run on several workers, in order, and the bounds of each worker's range in them.
	nbWorkers int
	par       []parLevel
	bounds    []uint32

	cur     atomic.Pointer[parLevel]
	_       [7]uint64
	running atomic.Int64
	_       [7]uint64
	cursors []cursor
	failed  atomic.Bool
	errMu   sync.Mutex
	err     error
}

// parLevel is a level split into nb ranges of similar cost, range r being bounds[off+r : off+r+2]. Worker r
// runs range r in batches, then takes batches from the next ranges while they are behind: one slow core
// would otherwise hold back every level.
type parLevel struct {
	level, off, nb uint32
	// tag tells the cursors of this level from those that earlier levels left behind.
	tag uint32
}

// cursor is the tag of a level and the next instruction to take in one of its ranges.
type cursor struct {
	v atomic.Uint64
	_ [7]uint64
}

const (
	// A level holds a code per instruction: hintCode with the index of a hint mapping, the trace row of a
	// gate with what it solves, or the index of an R1CS constraint with whether it solves a wire.
	hintCode = 1 << 31
	skipCode = ^uint32(0)

	gateKindShift = 29
	gateRowMask   = 1<<gateKindShift - 1
	gateCheck     = 0
	gateSolveA    = 1
	gateSolveB    = 2
	gateSolveO    = 3

	r1cSolves    = 1 << 30
	r1cIndexMask = r1cSolves - 1

	// The ranges after its own that a worker helps. Looking at more costs every worker cache misses
	// on every level, for the benefit of the rare level where more than a few cores are slow.
	helpedRanges = 2

	// Rough costs in nanoseconds, used to cut a level into ranges of similar cost. A level below
	// minParallelCost is faster on the core that has its inputs cached than on several that do not, and
	// a range below minRangeCost costs more to hand to a worker than it saves. Workers take their range
	// in batches.
	gateCost        = 70
	r1cCost         = 90
	termCost        = 9
	hintCost        = 500
	hintOutCost     = 20
	minParallelCost = 12000
	minRangeCost    = 4000
	batchCost       = minRangeCost / 4

	// Gates that divide by a wire wait for this many of them to share one inversion.
	inversionBatch = 256
)

// Coefficients by how a term multiplies its wire by them.
const (
	coeffZero = iota
	coeffOne
	coeffMinusOne
	coeffWord  // below 2^64
	coeffWords // below 2^128
	coeffAny
)

var (
	frModulus = fr.Modulus()
	// stop ends the workers of a proof.
	stop parLevel
)

// newSolver solves spr from the wires and selectors of its n-row trace. The trace comes from the same
// instructions as the solver's codes and is built next to them: trace waits for it.
func newSolver(spr *cs.SparseR1CS, n int, trace func() ([]uint32, [5]selector, error)) (*levelSolver, error) {
	// The gates are cheap and many levels are small: more workers mostly wait for each other.
	s := newLevelSolver(spr, 24)
	s.n = n
	if s.n > gateRowMask+1 {
		return nil, errors.New("gpu: trace rows do not fit in a level code")
	}
	row := uint32(len(spr.Public))
	var c constraint.SparseR1C
	err := s.compile(func(inst constraint.PackedInstruction, b constraint.Blueprint) (uint32, error) {
		switch b := b.(type) {
		case *constraint.BlueprintGenericSparseR1C[constraint.U64]:
			b.DecompressSparseR1C(&c, inst.Unpack(&spr.System))
			row++
			// gnark skips the constraints that enforce the commitment when solving.
			if c.Commitment != constraint.NOT {
				return skipCode, nil
			}
			return row - 1, nil
		case constraint.BlueprintSparseR1C:
			row++
			return row - 1, nil
		}
		return 0, fmt.Errorf("gpu: unsupported blueprint %T", b)
	})
	wires, sel, traceErr := trace()
	s.Instructions, s.CallData = nil, nil
	if err != nil {
		return nil, err
	}
	if traceErr != nil {
		return nil, traceErr
	}
	s.wires, s.sel = wires, sel
	if err := s.plan(s.planGate); err != nil {
		return nil, err
	}
	s.schedule()
	return s, nil
}

// newR1CSSolver solves r1cs from its constraints' terms, packed in as few bytes as its wires and coefficients allow.
// The terms come from the calldata: that of r1cs, or the section of its file when r1cs was read without it.
func newR1CSSolver(r1cs *cs.R1CS, calldata *io.SectionReader) (*levelSolver, error) {
	if r1cs.NbConstraints > r1cIndexMask {
		return nil, errors.New("gpu: R1CS constraints do not fit in a level code")
	}
	s := newLevelSolver(r1cs, 32)
	nbWires, nbCoeffs := s.nbWires, len(r1cs.Coefficients)
	s.cBits = uint(bits.Len(uint(nbCoeffs - 1)))
	s.termWidth = (2 + int(s.cBits) + bits.Len(uint(nbWires-1)) + 7) / 8
	if s.termWidth > 8 {
		return nil, errors.New("gpu: R1CS terms do not fit in 64 bits")
	}
	s.termMask = ^uint64(0) >> (64 - 8*s.termWidth)
	isR1C := make([]bool, len(r1cs.Blueprints))
	for i, b := range r1cs.Blueprints {
		_, isR1C[i] = b.(*constraint.BlueprintGenericR1C)
	}
	// gnark's calldata for an R1C: its size, the lengths of L, R and O, then a coefficient and a wire per term.
	// An instruction's calldata ends where that of the next one starts, which gives the number of terms of
	// every constraint before any calldata is read.
	insts := r1cs.Instructions
	nbWords, err := calldataWords(calldata, r1cs.CallData)
	if err != nil {
		return nil, err
	}
	s.termStart = make([]uint32, 0, r1cs.NbConstraints+1)
	nbTerms := 0
	for i, inst := range insts {
		if !isR1C[inst.BlueprintID] {
			continue
		}
		if int(inst.ConstraintOffset) != len(s.termStart) {
			return nil, errors.New("gpu: R1CS constraints are out of order")
		}
		end := nbWords
		if i+1 < len(insts) {
			end = insts[i+1].StartCallData
		}
		if end < inst.StartCallData+4 || (end-inst.StartCallData)%2 != 0 {
			return nil, errCalldata
		}
		s.termStart = append(s.termStart, uint32(nbTerms))
		nbTerms += int(end-inst.StartCallData-4) / 2
	}
	s.termStart = append(s.termStart, uint32(nbTerms))
	// The padding lets every term be read with an 8-byte load. The terms stay for the life of the solver.
	if s.terms, err = mapBytes(nbTerms*s.termWidth + 8); err != nil {
		return nil, err
	}

	// What is left of the calldata once the terms are packed: that of the hints, which compile reads.
	var rest []uint32
	var bad atomic.Bool
	err = eachCalldataWindow(insts, calldata, r1cs.CallData, func(words []uint32, base uint64, lo, hi int) error {
		parallelRanges(hi-lo, 1, func(from, to int) {
			var buf [8]byte
			for _, inst := range insts[lo+from : lo+to] {
				if !isR1C[inst.BlueprintID] {
					continue
				}
				cd := words[inst.StartCallData-base:]
				first := int(s.termStart[inst.ConstraintOffset])
				nb := int(s.termStart[inst.ConstraintOffset+1]) - first
				if uint64(cd[0]) != uint64(4+2*nb) || uint64(cd[1])+uint64(cd[2])+uint64(cd[3]) != uint64(nb) {
					bad.Store(true)
					return
				}
				nbL, nbLR := int(cd[1]), int(cd[1]+cd[2])
				off := first * s.termWidth
				for j := range nb {
					cID, vID := cd[4+2*j], cd[5+2*j]
					if int(vID) >= nbWires || int(cID) >= nbCoeffs {
						bad.Store(true)
						return
					}
					k := uint64(0)
					if j >= nbL {
						k = 1
					}
					if j >= nbLR {
						k = 2
					}
					binary.LittleEndian.PutUint64(buf[:], k|uint64(cID)<<2|uint64(vID)<<(2+s.cBits))
					off += copy(s.terms[off:], buf[:s.termWidth])
				}
			}
		})
		if bad.Load() {
			return errors.New("gpu: malformed R1CS constraint")
		}
		for i := lo; i < hi; i++ {
			if inst := &insts[i]; !isR1C[inst.BlueprintID] {
				end := nbWords
				if i+1 < len(insts) {
					end = insts[i+1].StartCallData
				}
				cd := words[inst.StartCallData-base : end-base]
				inst.StartCallData = uint64(len(rest))
				rest = append(rest, cd...)
			}
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	r1cs.CallData = rest

	// A sum of products of field elements by integers below 2^128 needs no reduction until its end.
	s.coeffKind, s.coeffInt = make([]uint8, nbCoeffs), make([][2]uint64, nbCoeffs)
	for i := range r1cs.Coefficients {
		c := &r1cs.Coefficients[i]
		v := c.Bits()
		var neg fr.Element
		neg.Neg(c)
		switch {
		case c.IsZero():
			s.coeffKind[i] = coeffZero
		case c.IsOne():
			s.coeffKind[i] = coeffOne
		case neg.IsOne():
			s.coeffKind[i] = coeffMinusOne
		case v[1]|v[2]|v[3] == 0:
			s.coeffKind[i] = coeffWord
		case v[2]|v[3] == 0:
			s.coeffKind[i] = coeffWords
		default:
			s.coeffKind[i] = coeffAny
		}
		s.coeffInt[i] = [2]uint64{v[0], v[1]}
	}
	s.pow192.SetBigInt(new(big.Int).Lsh(big.NewInt(1), 192))

	err = s.compile(func(inst constraint.PackedInstruction, b constraint.Blueprint) (uint32, error) {
		if _, ok := b.(*constraint.BlueprintGenericR1C); !ok {
			return 0, fmt.Errorf("gpu: unsupported blueprint %T", b)
		}
		return inst.ConstraintOffset, nil
	})
	s.Instructions, s.CallData = nil, nil
	if err != nil {
		return nil, err
	}
	if err := s.plan(s.planR1C); err != nil {
		return nil, err
	}
	s.schedule()
	return s, nil
}

// newLevelSolver uses at most maxWorkers goroutines, and at most one per two CPUs: the workers spin,
// and the level waits for a worker whose core is taken by another thread.
func newLevelSolver(system *cs.SparseR1CS, maxWorkers int) *levelSolver {
	return &levelSolver{
		SparseR1CS: system,
		nbWires:    len(system.Public) + len(system.Secret) + system.NbInternalVariables,
		coeffInv:   fr.BatchInvert(system.Coefficients),
		nbWorkers:  max(1, min(runtime.GOMAXPROCS(0)/2, maxWorkers)),
	}
}

// compile rewrites the levels to hold a code per instruction, gate's for those that are not hints. The
// instructions and calldata are of no use to the solver after it.
func (s *levelSolver) compile(gate func(constraint.PackedInstruction, constraint.Blueprint) (uint32, error)) error {
	code := make([]uint32, len(s.Instructions))
	for i, inst := range s.Instructions {
		b := s.Blueprints[inst.BlueprintID]
		if bh, ok := b.(constraint.BlueprintHint); ok {
			var h constraint.HintMapping
			bh.DecompressHint(&h, inst.Unpack(&s.System))
			code[i] = hintCode | uint32(len(s.mappings))
			s.mappings = append(s.mappings, h)
			continue
		}
		if _, ok := b.(*constraint.BlueprintBatchInverse[constraint.U64]); ok {
			if _, taken := s.MHintsDependencies[batchInverseID]; taken {
				return errors.New("gpu: a hint has the id that stands for batch inversions")
			}
			// The calldata after its size: the number of inputs, then for each one its number of terms and those.
			cd := inst.Unpack(&s.System).Calldata[1:]
			h := constraint.HintMapping{HintID: batchInverseID, Inputs: make([]constraint.LinearExpression, cd[0])}
			h.OutputRange.Start, h.OutputRange.End = inst.WireOffset, inst.WireOffset+cd[0]
			terms := make([]constraint.Term, 0, (len(cd)-1-len(h.Inputs))/2)
			cd = cd[1:]
			for k := range h.Inputs {
				nb := int(cd[0])
				for t := range nb {
					terms = append(terms, constraint.Term{CID: cd[1+2*t], VID: cd[2+2*t]})
				}
				h.Inputs[k] = terms[len(terms)-nb:]
				cd = cd[1+2*nb:]
			}
			code[i] = hintCode | uint32(len(s.mappings))
			s.mappings = append(s.mappings, h)
			continue
		}
		var err error
		if code[i], err = gate(inst, b); err != nil {
			return err
		}
	}
	for l, level := range s.Levels {
		kept := level[:0]
		for _, i := range level {
			if code[i] != skipCode {
				kept = append(kept, code[i])
			}
		}
		s.Levels[l] = kept
	}
	return nil
}

// plan records in every constraint's code what it solves. The instructions of a level only depend on
// earlier levels, which leave a constraint at most one unsolved wire, the same one for every witness.
func (s *levelSolver) plan(decide func(code uint32, solved []bool) (uint32, error)) error {
	solved := make([]bool, s.nbWires)
	nbSolved := len(s.Public) + len(s.Secret)
	for i := range nbSolved {
		solved[i] = true
	}
	var mu sync.Mutex
	var planErr error
	for _, level := range s.Levels {
		parallelRanges(len(level), 512, func(lo, hi int) {
			count, err := 0, error(nil)
			for k, code := range level[lo:hi] {
				if code&hintCode != 0 {
					h := &s.mappings[code&^hintCode]
					if int(h.OutputRange.End) > len(solved) || h.OutputRange.Start > h.OutputRange.End {
						err = errors.New("gpu: hint output out of range")
						break
					}
					for w := h.OutputRange.Start; w < h.OutputRange.End; w++ {
						solved[w] = true
					}
					count += int(h.OutputRange.End - h.OutputRange.Start)
					continue
				}
				var planned uint32
				if planned, err = decide(code, solved); err != nil {
					break
				}
				if planned != code {
					count++
				}
				level[lo+k] = planned
			}
			mu.Lock()
			nbSolved += count
			if planErr == nil {
				planErr = err
			}
			mu.Unlock()
		})
		if planErr != nil {
			return planErr
		}
	}
	// As many assignments as wires, none left out: every wire is assigned exactly once.
	if nbSolved != s.nbWires {
		return errors.New("solver didn't assign a value to all wires")
	}
	for _, ok := range solved {
		if !ok {
			return errors.New("solver didn't assign a value to all wires")
		}
	}
	return nil
}

// planGate mirrors the cases of gnark's BlueprintGenericSparseR1C.Solve.
func (s *levelSolver) planGate(code uint32, solved []bool) (uint32, error) {
	j := int(code)
	xa, xb, xc := s.wires[j], s.wires[s.n+j], s.wires[2*s.n+j]
	if int(xa) >= len(solved) || int(xb) >= len(solved) || int(xc) >= len(solved) {
		return 0, fmt.Errorf("gpu: gate #%d wire out of range", j)
	}
	q := s.gate(j)
	// gnark computes a term with a zero coefficient without reading its wire.
	missing := func(cID, vID uint32) bool { return cID != constraint.CoeffIdZero && !solved[vID] }
	switch {
	case !solved[xa], !solved[xb]:
		x, y, qy, kind := xa, xb, q[1], uint32(gateSolveA)
		if solved[xa] {
			x, y, qy, kind = xb, xa, q[0], gateSolveB
		}
		if missing(q[2], y) || missing(qy, y) || missing(q[3], xc) {
			return 0, fmt.Errorf("gpu: gate #%d has more than one unsolved wire", j)
		}
		solved[x] = true
		return code | kind<<gateKindShift, nil
	case !solved[xc]:
		solved[xc] = true
		return code | gateSolveO<<gateKindShift, nil
	}
	return code, nil
}

// planR1C moves the term of the constraint's unsolved wire, if any, behind its other terms.
func (s *levelSolver) planR1C(code uint32, solved []bool) (uint32, error) {
	start, end := int(s.termStart[code]), int(s.termStart[code+1])
	unsolved := -1
	for j := start; j < end; j++ {
		if !solved[s.term(j)>>(2+s.cBits)] {
			if unsolved >= 0 {
				return 0, fmt.Errorf("gpu: constraint #%d has more than one wire to instantiate", code)
			}
			unsolved = j
		}
	}
	if unsolved < 0 {
		return code, nil
	}
	t, w := s.term(unsolved), s.termWidth
	var buf [8]byte
	binary.LittleEndian.PutUint64(buf[:], t)
	copy(s.terms[unsolved*w:(end-1)*w], s.terms[(unsolved+1)*w:end*w])
	copy(s.terms[(end-1)*w:end*w], buf[:w])
	solved[t>>(2+s.cBits)] = true
	return code | r1cSolves, nil
}

// schedule cuts every level that is worth several workers into contiguous ranges of similar cost. A worker
// then runs its range without a shared counter, and writes wires next to another worker's only at its ends.
func (s *levelSolver) schedule() {
	cuts := make([][]uint32, len(s.Levels))
	parallelRanges(len(s.Levels), 64, func(lo, hi int) {
		for l := lo; l < hi; l++ {
			level := s.Levels[l]
			var total uint64
			for _, code := range level {
				total += s.cost(code)
			}
			nb := min(uint64(s.nbWorkers), total/minRangeCost, uint64(len(level)))
			if nb < 2 || total < minParallelCost {
				continue
			}
			// Range k starts at the first instruction that k/nb of the cost precedes.
			cut := make([]uint32, nb+1)
			var before uint64
			k := uint64(1)
			for i, code := range level {
				for ; k < nb && before*nb >= total*k; k++ {
					cut[k] = uint32(i)
				}
				before += s.cost(code)
			}
			for ; k <= nb; k++ {
				cut[k] = uint32(len(level))
			}
			cuts[l] = cut
		}
	})
	for l, cut := range cuts {
		if cut != nil {
			s.par = append(s.par, parLevel{
				level: uint32(l), off: uint32(len(s.bounds)), nb: uint32(len(cut) - 1), tag: uint32(len(s.par) + 1),
			})
			s.bounds = append(s.bounds, cut...)
		}
	}
	s.cursors = make([]cursor, s.nbWorkers)
}

// cost estimates the nanoseconds that an instruction takes.
func (s *levelSolver) cost(code uint32) uint64 {
	switch {
	case code&hintCode != 0:
		h := &s.mappings[code&^hintCode]
		return hintCost + hintOutCost*uint64(h.OutputRange.End-h.OutputRange.Start)
	case s.terms != nil:
		i := code & r1cIndexMask
		return r1cCost + termCost*uint64(s.termStart[i+1]-s.termStart[i])
	}
	return gateCost
}

// A nativeHint computes a hint on field elements. gnark's hints take and return big integers, which is
// most of the time of a hint with hundreds of thousands of inputs.
type nativeHint func(inputs, outputs []fr.Element) error

// errNotNative makes the solver fall back to gnark's hint.
var errNotNative = errors.New("gpu: no native hint for these inputs")

const countHintName = "github.com/consensys/gnark/std/internal/logderivarg.countHint"

// batchInverseID stands for gnark's batch inverse blueprint among the hints, which run it as batchInverse.
const batchInverseID = csolver.HintID(0)

// solve computes the wire values, which the caller frees. A hint with an entry in native is not called.
func (s *levelSolver) solve(witness fr.Vector, native map[csolver.HintID]nativeHint, opts ...csolver.Option) error {
	opt, err := csolver.NewConfig(opts...)
	if err != nil {
		return err
	}
	// An R1CS's first wire is the constant 1, which the witness leaves out.
	offset := 0
	if s.Type == constraint.SystemR1CS {
		offset = 1
	}
	if len(witness) != len(s.Public)-offset+len(s.Secret) {
		return fmt.Errorf("invalid witness size, got %d, expected %d", len(witness), len(s.Public)-offset+len(s.Secret))
	}
	var missing []string
	for hintUUID, hintID := range s.MHintsDependencies {
		if _, ok := opt.HintFunctions[hintUUID]; !ok {
			missing = append(missing, hintID)
		}
	}
	if len(missing) > 0 {
		return fmt.Errorf("solver missing hint(s): %v", missing)
	}
	s.hints, s.native = opt.HintFunctions, map[csolver.HintID]nativeHint{batchInverseID: batchInverse}
	for id, name := range s.MHintsDependencies {
		// Only stands for gnark's own hint, not for one that the caller put in its place.
		if f, registered := opt.HintFunctions[id], csolver.GetRegisteredHint(id); name == countHintName &&
			registered != nil && reflect.ValueOf(f).Pointer() == reflect.ValueOf(registered).Pointer() {
			s.native[id] = countNative
		}
	}
	for id, f := range native {
		s.native[id] = f
	}
	for i := range s.Blueprints {
		if b, ok := s.Blueprints[i].(constraint.BlueprintStateful[constraint.U64]); ok {
			b.Reset()
		}
	}

	s.free()
	if s.values, s.mapped, err = mapElements(s.nbWires); err != nil {
		return err
	}
	if offset == 1 {
		s.values[0].SetOne()
	}
	copy(s.values[offset:], witness)
	return s.run()
}

// free releases the wire values of the last proof.
func (s *levelSolver) free() {
	unmapElements(s.mapped)
	s.values, s.mapped = nil, nil
}

// run publishes each parallel level to the workers, which spin between levels: most levels take
// microseconds, less than it takes to park and wake a thread.
func (s *levelSolver) run() error {
	s.err = nil
	s.failed.Store(false)
	s.cur.Store(nil)
	for i := range s.cursors {
		s.cursors[i].v.Store(0)
	}
	var wg sync.WaitGroup
	for w := 1; w < s.nbWorkers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			s.worker(uint32(w))
		}()
	}
	defer func() {
		s.cur.Store(&stop)
		wg.Wait()
	}()

	var scratch scratch
	next := 0
	for l, level := range s.Levels {
		if next == len(s.par) || s.par[next].level != uint32(l) {
			for _, code := range level {
				if err := s.process(code, &scratch); err != nil {
					return err
				}
			}
			s.invert(&scratch)
			continue
		}
		p := &s.par[next]
		next++
		s.running.Store(int64(p.nb - 1))
		s.cur.Store(p)
		s.runLevel(p, 0, &scratch)
		for s.running.Load() != 0 {
		}
		if s.failed.Load() {
			s.errMu.Lock()
			defer s.errMu.Unlock()
			return s.err
		}
	}
	return nil
}

func (s *levelSolver) worker(w uint32) {
	var scratch scratch
	var seen *parLevel
	for {
		p := s.cur.Load()
		if p == seen {
			continue
		}
		if p == &stop {
			return
		}
		seen = p
		// The main goroutine waits for the workers of a level before it publishes the next one.
		if w < p.nb {
			s.runLevel(p, w, &scratch)
			s.running.Add(-1)
		}
	}
}

// runLevel runs range w of the level, then helps the ranges after it. A range is done once its own
// worker returns, whatever the others took from it.
func (s *levelSolver) runLevel(p *parLevel, w uint32, scratch *scratch) {
	defer func() {
		// A hint that panics on a worker would otherwise take the process down.
		if r := recover(); r != nil {
			s.fail(fmt.Errorf("%v", r))
		}
	}()
	level := s.Levels[p.level]
	for i := uint32(0); i <= helpedRanges && i < p.nb; i++ {
		r := (w + i) % p.nb
		for {
			lo, hi := s.take(p, r, level, i == 0)
			if lo == hi {
				break
			}
			for _, code := range level[lo:hi] {
				if err := s.process(code, scratch); err != nil {
					s.fail(err)
					return
				}
			}
			if s.failed.Load() {
				return
			}
		}
	}
	s.invert(scratch)
}

// take claims the next batch of range r, for the worker that owns it or for one that helps it. The last
// batch of a range is left to its owner, which is about to take it.
func (s *levelSolver) take(p *parLevel, r uint32, level []uint32, own bool) (lo, hi uint32) {
	next, end := &s.cursors[r].v, s.bounds[p.off+r+1]
	for {
		seen := next.Load()
		lo = uint32(seen)
		if uint32(seen>>32) != p.tag {
			lo = s.bounds[p.off+r]
		}
		hi = lo
		for cost := uint64(0); hi < end && cost < batchCost; hi++ {
			cost += s.cost(level[hi])
		}
		if lo >= end || !own && hi == end {
			return end, end
		}
		if next.CompareAndSwap(seen, uint64(p.tag)<<32|uint64(hi)) {
			return lo, hi
		}
	}
}

func (s *levelSolver) fail(err error) {
	s.errMu.Lock()
	if s.err == nil {
		s.err = err
	}
	s.errMu.Unlock()
	s.failed.Store(true)
}

func (s *levelSolver) process(code uint32, scratch *scratch) error {
	if code&hintCode != 0 {
		return s.solveWithHint(&s.mappings[code&^hintCode], scratch)
	}
	if s.terms != nil {
		if err := s.solveR1C(code); err != nil {
			return fmt.Errorf("constraint #%d is not satisfied: %w", code&r1cIndexMask, err)
		}
		return nil
	}
	if err := s.solveGate(code, scratch); err != nil {
		return fmt.Errorf("constraint #%d is not satisfied: %w", int(code&gateRowMask)-len(s.Public), err)
	}
	return nil
}

func (s *levelSolver) term(j int) uint64 {
	return binary.LittleEndian.Uint64(s.terms[j*s.termWidth:]) & s.termMask
}

// lazySum accumulates products of field elements by one- or two-word integers without reducing them.
// Elements are in Montgomery form, which such a sum keeps. A constraint has fewer than 2^32 terms, each
// below 2^383, so the sum fits.
type lazySum [7]uint64

// addMul adds c*v.
func (a *lazySum) addMul(v *fr.Element, c uint64) {
	p := mulWord(v, c)
	var carry uint64
	a[0], carry = bits.Add64(a[0], p[0], 0)
	a[1], carry = bits.Add64(a[1], p[1], carry)
	a[2], carry = bits.Add64(a[2], p[2], carry)
	a[3], carry = bits.Add64(a[3], p[3], carry)
	a[4], carry = bits.Add64(a[4], p[4], carry)
	a[5], carry = bits.Add64(a[5], 0, carry)
	a[6] += carry
}

// addMulHigh adds c*v*2^64.
func (a *lazySum) addMulHigh(v *fr.Element, c uint64) {
	p := mulWord(v, c)
	var carry uint64
	a[1], carry = bits.Add64(a[1], p[0], 0)
	a[2], carry = bits.Add64(a[2], p[1], carry)
	a[3], carry = bits.Add64(a[3], p[2], carry)
	a[4], carry = bits.Add64(a[4], p[3], carry)
	a[5], carry = bits.Add64(a[5], p[4], carry)
	a[6] += carry
}

// mulWord returns the five words of c*v.
func mulWord(v *fr.Element, c uint64) (p [5]uint64) {
	var h0, h1, h2, carry uint64
	h0, p[0] = bits.Mul64(v[0], c)
	h1, p[1] = bits.Mul64(v[1], c)
	h2, p[2] = bits.Mul64(v[2], c)
	p[4], p[3] = bits.Mul64(v[3], c)
	p[1], carry = bits.Add64(p[1], h0, 0)
	p[2], carry = bits.Add64(p[2], h1, carry)
	p[3], carry = bits.Add64(p[3], h2, carry)
	p[4] += carry
	return
}

// reduce returns the sum as a field element. Its low 192 bits are one already. The rest, which the bound
// on the sum keeps below the modulus, is multiplied by 2^192.
func (a *lazySum) reduce(pow192 *fr.Element) fr.Element {
	lo, hi := fr.Element{a[0], a[1], a[2]}, fr.Element{a[3], a[4], a[5], a[6]}
	hi.Mul(&hi, pow192)
	lo.Add(&lo, &hi)
	return lo
}

// solveR1C mirrors gnark's solveR1C for the constraint L⋅R = O, which has at most one unsolved wire.
func (s *levelSolver) solveR1C(code uint32) error {
	i := code & r1cIndexMask
	start, end := int(s.termStart[i]), int(s.termStart[i+1])
	if code&r1cSolves != 0 {
		end--
	}
	shift, cMask := 2+s.cBits, uint64(1)<<s.cBits-1
	var lro [4]fr.Element
	var lazy lazySum
	side, pending := uint64(0), false
	for j := start; j < end; j++ {
		t := s.term(j)
		if t&3 != side {
			if pending {
				sum := lazy.reduce(&s.pow192)
				lro[side].Add(&lro[side], &sum)
				lazy, pending = lazySum{}, false
			}
			side = t & 3
		}
		cID, v := t>>2&cMask, &s.values[t>>shift]
		switch s.coeffKind[cID] {
		case coeffZero:
		case coeffOne:
			lro[side].Add(&lro[side], v)
		case coeffMinusOne:
			lro[side].Sub(&lro[side], v)
		case coeffWord:
			lazy.addMul(v, s.coeffInt[cID][0])
			pending = true
		case coeffWords:
			lazy.addMul(v, s.coeffInt[cID][0])
			lazy.addMulHigh(v, s.coeffInt[cID][1])
			pending = true
		default:
			var product fr.Element
			product.Mul(&s.Coefficients[cID], v)
			lro[side].Add(&lro[side], &product)
		}
	}
	if pending {
		sum := lazy.reduce(&s.pow192)
		lro[side].Add(&lro[side], &sum)
	}

	a, b, c := &lro[0], &lro[1], &lro[2]
	var wire, check fr.Element
	if code&r1cSolves == 0 {
		if !check.Mul(a, b).Equal(c) {
			return fmt.Errorf("%s ⋅ %s != %s", a.String(), b.String(), c.String())
		}
		return nil
	}
	unsolved := s.term(end)
	switch loc := unsolved & 3; {
	case loc == 0 && !b.IsZero():
		wire.Div(c, b).Sub(&wire, a)
	case loc == 1 && !a.IsZero():
		wire.Div(c, a).Sub(&wire, b)
	case loc == 2:
		wire.Mul(a, b).Sub(&wire, c)
	default:
		// A zero factor leaves the wire at 0: the constraint must already hold.
		if !check.Mul(a, b).Equal(c) {
			return fmt.Errorf("%s ⋅ %s != %s", a.String(), b.String(), c.String())
		}
	}
	// The solved term is coefficient times value, the coefficient being 1 or -1 in gnark's frontend.
	switch cID := uint32(unsolved >> 2 & cMask); cID {
	case constraint.CoeffIdOne:
	case constraint.CoeffIdMinusOne:
		wire.Neg(&wire)
	case constraint.CoeffIdZero:
		return errors.New("division by 0")
	default:
		wire.Mul(&wire, &s.coeffInv[cID])
	}
	s.values[unsolved>>shift] = wire
	return nil
}

// gate returns the coefficients qL, qR, qM, qO and qC of row j.
func (s *levelSolver) gate(j int) (q [5]uint32) {
	for k := range q {
		q[k] = s.sel[k].cids[s.sel[k].idx[j]]
	}
	return
}

// solveGate mirrors gnark's BlueprintGenericSparseR1C.Solve for the gate qL⋅xa + qR⋅xb + qO⋅xc + qM⋅xa⋅xb + qC = 0,
// which also covers its specialized blueprints.
func (s *levelSolver) solveGate(code uint32, scratch *scratch) error {
	j := int(code & gateRowMask)
	xa, xb, xc := s.wires[j], s.wires[s.n+j], s.wires[2*s.n+j]
	q := s.gate(j)
	ql, qr, qm, qo, qc := q[0], q[1], q[2], q[3], q[4]
	term := func(cID, vID uint32) fr.Element { return s.computeTerm(constraint.Term{CID: cID, VID: vID}) }
	switch kind := code >> gateKindShift & 3; kind {
	case gateSolveA, gateSolveB:
		// Solving for L: L(qL+qM⋅R) + qR⋅R + qO⋅O + qC = 0, and likewise for R.
		x, y, qx, qy := xa, xb, ql, qr
		if kind == gateSolveB {
			x, y, qx, qy = xb, xa, qr, ql
		}
		var den fr.Element
		if qm == constraint.CoeffIdZero {
			den = s.coeffInv[qx]
		} else {
			den = term(qm, y)
			den.Add(&den, &s.Coefficients[qx])
		}
		if den.IsZero() {
			return errors.New("division by 0")
		}
		num, o := term(qy, y), term(qo, xc)
		num.Add(&num, &o).Add(&num, &s.Coefficients[qc])
		if qm != constraint.CoeffIdZero {
			// No instruction of this level reads the wire, so its division can wait for others.
			scratch.divisions = append(scratch.divisions, division{x, num, den})
			if len(scratch.divisions) == inversionBatch {
				s.invert(scratch)
			}
			return nil
		}
		num.Mul(&num, &den).Neg(&num)
		s.values[x] = num
	case gateSolveO:
		o, l, r := term(qm, xa), term(ql, xa), term(qr, xb)
		o.Mul(&o, &s.values[xb]).Add(&o, &l).Add(&o, &r).Add(&o, &s.Coefficients[qc])
		switch qo {
		case constraint.CoeffIdMinusOne:
		case constraint.CoeffIdOne:
			o.Neg(&o)
		default:
			den := &s.coeffInv[qo]
			if den.IsZero() {
				return errors.New("division by 0")
			}
			o.Mul(&o, den).Neg(&o)
		}
		s.values[xc] = o
	default:
		o, l, r := term(qm, xa), term(ql, xa), term(qr, xb)
		t := term(qo, xc)
		o.Mul(&o, &s.values[xb]).Add(&o, &l).Add(&o, &r).Add(&o, &t).Add(&o, &s.Coefficients[qc])
		if !o.IsZero() {
			return errors.New("qL⋅xa + qR⋅xb + qO⋅xc + qM⋅(xaxb) + qC != 0")
		}
	}
	return nil
}

func (s *levelSolver) computeTerm(t constraint.Term) fr.Element {
	cID, vID := t.CoeffID(), t.WireID()
	if t.IsConstant() {
		return s.Coefficients[cID]
	}
	switch cID {
	case constraint.CoeffIdZero:
		return fr.Element{}
	case constraint.CoeffIdOne:
		return s.values[vID]
	case constraint.CoeffIdTwo:
		var res fr.Element
		res.Double(&s.values[vID])
		return res
	case constraint.CoeffIdMinusOne:
		var res fr.Element
		res.Neg(&s.values[vID])
		return res
	default:
		var res fr.Element
		res.Mul(&s.Coefficients[cID], &s.values[vID])
		return res
	}
}

func (s *levelSolver) accumulateInto(t constraint.Term, r *fr.Element) {
	cID := t.CoeffID()
	if t.IsConstant() {
		r.Add(r, &s.Coefficients[cID])
		return
	}
	switch cID {
	case constraint.CoeffIdZero:
	case constraint.CoeffIdOne:
		r.Add(r, &s.values[t.VID])
	case constraint.CoeffIdMinusOne:
		r.Sub(r, &s.values[t.VID])
	default:
		v := s.computeTerm(t)
		r.Add(r, &v)
	}
}

// division is a gate left to solve: its wire is -num/den.
type division struct {
	wire     uint32
	num, den fr.Element
}

// scratch holds what a worker keeps between instructions: the integers for the inputs and outputs of
// hints, and the gates whose division is pending.
type scratch struct {
	in, out   []*big.Int
	args, res []*big.Int
	modulus   big.Int
	divisions []division
	products  []fr.Element
}

// invert solves the pending divisions with one inversion, Montgomery's trick.
func (s *levelSolver) invert(scratch *scratch) {
	pending := scratch.divisions
	if len(pending) == 0 {
		return
	}
	// products[i] is the product of the denominators before i, none of which is zero.
	products := append(scratch.products[:0], make([]fr.Element, len(pending))...)
	var acc fr.Element
	acc.SetOne()
	for i := range pending {
		products[i] = acc
		acc.Mul(&acc, &pending[i].den)
	}
	acc.Inverse(&acc)
	for i := len(pending) - 1; i >= 0; i-- {
		var quotient fr.Element
		quotient.Mul(&acc, &products[i]).Mul(&quotient, &pending[i].num).Neg(&quotient)
		acc.Mul(&acc, &pending[i].den)
		s.values[pending[i].wire] = quotient
	}
	scratch.divisions, scratch.products = pending[:0], products
}

func (s *levelSolver) solveWithHint(h *constraint.HintMapping, scratch *scratch) error {
	if f := s.native[h.HintID]; f != nil {
		inputs := make([]fr.Element, len(h.Inputs))
		parallelRanges(len(inputs), 4096, func(lo, hi int) {
			for i := lo; i < hi; i++ {
				for _, term := range h.Inputs[i] {
					s.accumulateInto(term, &inputs[i])
				}
			}
		})
		if err := f(inputs, s.values[h.OutputRange.Start:h.OutputRange.End]); err != errNotNative {
			return err
		}
	}
	f, ok := s.hints[h.HintID]
	if !ok {
		return errors.New("missing hint function")
	}
	nbInputs := len(h.Inputs)
	nbOutputs := int(h.OutputRange.End - h.OutputRange.Start)
	for len(scratch.in) < nbInputs {
		scratch.in = append(scratch.in, new(big.Int))
	}
	for len(scratch.out) < nbOutputs {
		scratch.out = append(scratch.out, new(big.Int))
	}
	// A hint may replace the integers it is given, so it gets copies of the slices.
	inputs := append(scratch.args[:0], scratch.in[:nbInputs]...)
	outputs := append(scratch.res[:0], scratch.out[:nbOutputs]...)
	scratch.args, scratch.res = inputs, outputs
	for i := range outputs {
		outputs[i].SetUint64(0)
	}
	for i := range inputs {
		var v fr.Element
		for _, term := range h.Inputs[i] {
			s.accumulateInto(term, &v)
		}
		v.BigInt(inputs[i])
	}
	err := f(scratch.modulus.Set(frModulus), inputs, outputs)
	var v fr.Element
	for i := range outputs {
		v.SetBigInt(outputs[i])
		s.values[int(h.OutputRange.Start)+i] = v
	}
	return err
}

// countNative mirrors gnark's logderivarg.countHint for tables of one column: given the number of table
// entries, the number of columns, the table and the queries, it counts the queries equal to each entry.
func countNative(inputs, outputs []fr.Element) error {
	if len(inputs) <= 2 {
		return errors.New("at least two input required")
	}
	if !inputs[0].IsUint64() || !inputs[1].IsUint64() || inputs[1].Uint64() != 1 {
		return errNotNative
	}
	nbTable := inputs[0].Uint64()
	if nbTable > uint64(len(inputs)-2) {
		return errors.New("input doesn't fit table")
	}
	if uint64(len(outputs)) != nbTable {
		return errors.New("output not table size")
	}
	table, queries := inputs[2:2+nbTable], inputs[2+nbTable:]
	if len(queries) == 0 {
		return errors.New("at least one query required")
	}
	index := make(map[fr.Element]uint32, len(table))
	for i := range table {
		if _, ok := index[table[i]]; ok {
			return errors.New("duplicate key")
		}
		index[table[i]] = uint32(i)
	}
	var mu sync.Mutex
	counts := make([]uint64, len(table))
	missing := false
	parallelRanges(len(queries), 4096, func(lo, hi int) {
		local, ok := make([]uint64, len(table)), true
		for i := lo; i < hi && ok; i++ {
			var entry uint32
			if entry, ok = index[queries[i]]; ok {
				local[entry]++
			}
		}
		mu.Lock()
		for i, n := range local {
			counts[i] += n
		}
		missing = missing || !ok
		mu.Unlock()
	})
	if missing {
		return errors.New("query element not in table")
	}
	for i := range outputs {
		outputs[i].SetUint64(counts[i])
	}
	return nil
}

// batchInverse mirrors gnark's BlueprintBatchInverse.Solve, which leaves the inverse of zero at zero.
func batchInverse(inputs, outputs []fr.Element) error {
	parallelRanges(len(inputs), 4096, func(lo, hi int) {
		copy(outputs[lo:hi], fr.BatchInvert(inputs[lo:hi]))
	})
	return nil
}

// parallelRanges calls f on [0, n) split into contiguous ranges of at least minLen, one per CPU at most.
func parallelRanges(n, minLen int, f func(lo, hi int)) {
	nb := min(runtime.GOMAXPROCS(0), n/minLen)
	if nb <= 1 {
		f(0, n)
		return
	}
	var wg sync.WaitGroup
	for c := range nb {
		wg.Add(1)
		go func() {
			defer wg.Done()
			f(n*c/nb, n*(c+1)/nb)
		}()
	}
	wg.Wait()
}

// newTrace returns gnark's trace for n rows: the wire ids of L for all rows, then R, then O, and the selectors
// ql, qr, qm, qo and qk.
func newTrace(spr *cs.SparseR1CS, n int) ([]uint32, [5]selector, error) {
	w := make([]uint32, 3*n)
	var sel [5]selector
	var slot [5][]uint32
	for k := range sel {
		sel[k] = selector{idx: make([]uint16, n), table: []fr.Element{{}}, cids: []uint32{constraint.CoeffIdZero}}
		slot[k] = make([]uint32, len(spr.Coefficients))
		slot[k][constraint.CoeffIdZero] = 1
	}
	set := func(k, row int, cID uint32) error {
		if slot[k][cID] == 0 {
			if len(sel[k].table) == 1<<16 {
				return fmt.Errorf("gpu: selector has more than 2^16 distinct values")
			}
			sel[k].table = append(sel[k].table, spr.Coefficients[cID])
			sel[k].cids = append(sel[k].cids, cID)
			slot[k][cID] = uint32(len(sel[k].table))
		}
		sel[k].idx[row] = uint16(slot[k][cID] - 1)
		return nil
	}
	for i := range spr.Public {
		w[i] = uint32(i)
		set(0, i, constraint.CoeffIdMinusOne)
	}
	j := len(spr.Public)
	var c constraint.SparseR1C
	for _, inst := range spr.Instructions {
		if bc, ok := spr.Blueprints[inst.BlueprintID].(constraint.BlueprintSparseR1C); ok {
			bc.DecompressSparseR1C(&c, inst.Unpack(&spr.System))
			w[j], w[n+j], w[2*n+j] = c.XA, c.XB, c.XC
			for k, cID := range [5]uint32{c.QL, c.QR, c.QM, c.QO, c.QC} {
				if err := set(k, j, cID); err != nil {
					return nil, sel, err
				}
			}
			j++
		}
	}
	return w, sel, nil
}

// permutation returns gnark's copy constraint permutation, which maps each position of a wire to its previous
// position, and its first position to its last.
func permutation(wires []uint32, nbWires int) []uint32 {
	last := make([]uint32, nbWires)
	for i, w := range wires {
		last[w] = uint32(i)
	}
	sigma := make([]uint32, len(wires))
	for i, w := range wires {
		sigma[i], last[w] = last[w], uint32(i)
	}
	return sigma
}
