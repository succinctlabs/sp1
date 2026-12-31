//go:build cuda

package gpu

import (
	"encoding/binary"
	"fmt"
	"io"
	"math/big"
	"math/bits"
	"slices"
	"unsafe"

	"github.com/consensys/gnark-crypto/ecc"
	curve "github.com/consensys/gnark-crypto/ecc/bls12-381"
	"github.com/consensys/gnark-crypto/ecc/bls12-381/fr"
	"github.com/consensys/gnark-crypto/ecc/bls12-381/fr/fft"
	"github.com/consensys/gnark-crypto/ecc/bls12-381/fr/hash_to_field"
	groth16_bls12381 "github.com/consensys/gnark/backend/groth16/bls12-381"
	"github.com/consensys/gnark/backend/witness"
	"github.com/consensys/gnark/constraint"
	cs "github.com/consensys/gnark/constraint/bls12-381"
	"github.com/consensys/gnark/constraint/solver"
	fcs "github.com/consensys/gnark/frontend/cs"
)

// Groth16Prover caches one circuit and streams large native key tables when available.
type Groth16Prover struct {
	r1cs                         *cs.R1CS
	solver                       *levelSolver
	pk                           *groth16_bls12381.ProvingKey
	files                        groth16KeyFiles
	logN                         int
	tabW, tabWInv, tabC, tabCInv []fr.Element
	// dropK flags the private wires that are committed to, which the K query leaves out.
	dropK []bool
	nbK   int
}

// keyUpload copies the constraints and the proving key's tables to the device while the witness is solved:
// the device is idle then, and the tables take longer to read from the key file than their MSMs take.
type keyUpload struct {
	terms, starts, coeffs dvec
	dropA, dropB, dropK   dvec
	tables                [6]keyTable
	// steps[i] is closed once the upload is past step i, or has failed.
	steps [6]chan struct{}
	err   error
	done  chan struct{}
}

// keyTable is one of the key's tables: its size, how to copy it to the device, and where it is there.
type keyTable struct {
	bytes uint64
	load  func() dvec
	on    dvec
}

const (
	uploadConstraints = iota
	uploadZ
	uploadA
	uploadB
	uploadB2
	uploadK

	// uploadReserve is the device memory that the upload leaves to the prover: the QAP's vectors, a
	// selection of scalars and the workspace of an MSM.
	uploadReserve = 3 << 30
)

func (p *Groth16Prover) startUpload() *keyUpload {
	pk, nbWires := p.pk, len(p.pk.InfinityA)
	sizeH, nbA, nbB := int(pk.Domain.Cardinality-1), nbWires-int(pk.NbInfinityA), nbWires-int(pk.NbInfinityB)
	const g1, g2 = curve.SizeOfG1AffineUncompressed, curve.SizeOfG2AffineUncompressed
	u := &keyUpload{done: make(chan struct{})}
	u.tables = [...]keyTable{
		uploadZ:  {bytes: uint64(sizeH) * g1, load: func() dvec { return uploadKeyPoints(pk.G1.Z, p.files.z, sizeH) }},
		uploadA:  {bytes: uint64(nbA) * g1, load: func() dvec { return uploadKeyPoints(pk.G1.A, p.files.a, nbA) }},
		uploadB:  {bytes: uint64(nbB) * g1, load: func() dvec { return uploadKeyPoints(pk.G1.B, p.files.b, nbB) }},
		uploadB2: {bytes: uint64(nbB) * g2, load: func() dvec { return uploadKeyPoints(pk.G2.B, p.files.b2, nbB) }},
		uploadK:  {bytes: uint64(p.nbK) * g1, load: func() dvec { return uploadKeyPoints(pk.G1.K, p.files.k, p.nbK) }},
	}
	for i := range u.steps {
		u.steps[i] = make(chan struct{})
	}
	go func() {
		defer close(u.done)
		step := uploadConstraints
		defer func() {
			if r := recover(); r != nil {
				u.err = fmt.Errorf("gpu: %v", r)
			}
			for ; step < len(u.steps); step++ {
				close(u.steps[step])
			}
		}()
		s := p.solver
		u.terms, u.starts, u.coeffs = upload(s.terms), upload(s.termStart), upload(s.Coefficients)
		// Go stores a bool as a byte, which the device reads.
		if pk.NbInfinityA != 0 {
			u.dropA = upload(pk.InfinityA)
		}
		if pk.NbInfinityB != 0 {
			u.dropB = upload(pk.InfinityB)
		}
		if p.dropK != nil {
			u.dropK = upload(p.dropK)
		}
		close(u.steps[step])
		for step = uploadZ; step < len(u.steps); step++ {
			t := &u.tables[step]
			// A device that is short of memory gets each table when its MSM is due.
			if freeMemory() < t.bytes+uploadReserve {
				return
			}
			t.on = t.load()
			close(u.steps[step])
		}
	}()
	return u
}

// wait returns once the upload is past the given step.
func (u *keyUpload) wait(step int) {
	<-u.steps[step]
	if u.err != nil {
		panic(u.err)
	}
}

// table returns the table of the given step on the device, copying it there if the upload left it out.
func (u *keyUpload) table(step int) dvec {
	u.wait(step)
	t := &u.tables[step]
	if t.on.p == nil {
		t.on = t.load()
	}
	return t.on
}

// A native gnark dump stores these affine tables uncompressed.
type groth16KeyFiles struct {
	a, b, z, k, b2 *io.SectionReader
}

// ReadDump allocates the final slices before reading their native bytes. Leave
// large tables file-backed and check their destination and length after decoding.
type dumpReader struct {
	source   *io.SectionReader
	pk       *groth16_bls12381.ProvingKey
	pos      int64
	elements uint64
	tables   map[*byte]*io.SectionReader
}

func (r *dumpReader) Read(b []byte) (int, error) {
	size := uint64(len(b))
	if size >= 64<<20 && r.elements != 0 && size%r.elements == 0 &&
		r.pk.InfinityB != nil && r.pk.G2.B == nil && int64(size) <= r.source.Size()-r.pos {
		switch size / r.elements {
		case uint64(unsafe.Sizeof(curve.G1Affine{})), uint64(unsafe.Sizeof(curve.G2Affine{})):
			r.tables[&b[0]] = io.NewSectionReader(r.source, r.pos, int64(size))
			r.pos += int64(size)
			r.elements = 0
			return len(b), nil
		}
	}
	n, err := r.source.ReadAt(b, r.pos)
	r.pos += int64(n)
	r.elements = 0
	if n == 8 && n == len(b) {
		r.elements = binary.LittleEndian.Uint64(b)
	}
	return n, err
}

func takeDumpTable[T any](r *dumpReader, points *[]T) *io.SectionReader {
	if len(*points) == 0 {
		return nil
	}
	first := (*byte)(unsafe.Pointer(&(*points)[0]))
	table := r.tables[first]
	if table == nil || table.Size() != int64(len(*points))*int64(unsafe.Sizeof((*points)[0])) {
		return nil
	}
	delete(r.tables, first)
	*points = nil
	return table
}

// Groth16Key is a proving key, with its large tables in memory or left in its file.
type Groth16Key struct {
	pk    *groth16_bls12381.ProvingKey
	files groth16KeyFiles
}

// ReadGroth16Key reads a native gnark key. A section reader at the start of an
// immutable key must stay available for the prover lifetime and permits streamed MSMs.
func ReadGroth16Key(r io.Reader) (*Groth16Key, error) {
	pk := &groth16_bls12381.ProvingKey{}
	var dump *dumpReader
	if source, ok := r.(*io.SectionReader); ok {
		if pos, err := source.Seek(0, io.SeekCurrent); err == nil && pos == 0 {
			dump = &dumpReader{source: source, pk: pk, tables: make(map[*byte]*io.SectionReader)}
			r = dump
		}
	}
	err := pk.ReadDump(r)
	var files groth16KeyFiles
	if dump != nil {
		if err == nil {
			files.a = takeDumpTable(dump, &pk.G1.A)
			files.b = takeDumpTable(dump, &pk.G1.B)
			files.z = takeDumpTable(dump, &pk.G1.Z)
			files.k = takeDumpTable(dump, &pk.G1.K)
			files.b2 = takeDumpTable(dump, &pk.G2.B)
		}
		if len(dump.tables) != 0 {
			// A different decoder layout needs the ordinary, fully populated key.
			files = groth16KeyFiles{}
			pk = &groth16_bls12381.ProvingKey{}
			err = pk.ReadDump(io.NewSectionReader(dump.source, 0, dump.source.Size()))
		}
	}
	if err != nil {
		return nil, err
	}
	d := &pk.Domain
	// The kernels use their own power tables, so the domain's precomputed ones are dropped.
	*d = fft.Domain{
		Cardinality: d.Cardinality, CardinalityInv: d.CardinalityInv,
		Generator: d.Generator, GeneratorInv: d.GeneratorInv,
		FrMultiplicativeGen: d.FrMultiplicativeGen, FrMultiplicativeGenInv: d.FrMultiplicativeGenInv,
	}
	return &Groth16Key{pk, files}, nil
}

// NewGroth16Prover prepares the solver of r1cs for the given key.
//
// calldata is the section of the constraint system's file that holds its calldata, for an r1cs read without
// it: gigabytes that the prover then reads a window at a time. It is nil for an r1cs that has its calldata.
func NewGroth16Prover(r1cs *cs.R1CS, calldata *io.SectionReader, key *Groth16Key) (*Groth16Prover, error) {
	// Debug info only describes failed constraints in errors.
	r1cs.DebugInfo, r1cs.MDebug = nil, nil
	solver, err := newR1CSSolver(r1cs, calldata)
	if err != nil {
		return nil, err
	}
	pk, files, d := key.pk, key.files, &key.pk.Domain
	var gInv fr.Element
	gInv.Inverse(&d.FrMultiplicativeGen)
	p := &Groth16Prover{
		r1cs: r1cs, solver: solver, pk: pk, files: files, logN: bits.TrailingZeros64(d.Cardinality),
		tabW: powTable(d.Generator), tabWInv: powTable(d.GeneratorInv),
		tabC: powTable(d.FrMultiplicativeGen), tabCInv: powTable(gInv),
	}
	// The K query takes the private wires but those committed to and the commitments themselves.
	commitments := r1cs.CommitmentInfo.(constraint.Groth16Commitments)
	nbPub := r1cs.GetNbPublicVariables()
	p.nbK = len(pk.InfinityA) - nbPub
	if remove := append(slices.Concat(commitments.GetPrivateCommitted()...), commitments.CommitmentIndexes()...); len(remove) != 0 {
		p.dropK = make([]bool, p.nbK)
		for _, wire := range remove {
			if i := wire - nbPub; i >= 0 && i < len(p.dropK) && !p.dropK[i] {
				p.dropK[i] = true
				p.nbK--
			}
		}
	}
	for _, v := range [][]curve.G1Affine{pk.G1.A, pk.G1.B, pk.G1.K, pk.G1.Z} {
		if len(v) > 0 {
			pin(v)
		}
	}
	if len(pk.G2.B) != 0 {
		pin(pk.G2.B)
	}
	for _, k := range pk.CommitmentKeys {
		pin(k.Basis)
		pin(k.BasisExpSigma)
	}
	return p, nil
}

func recoverGroth16Error(err *error) {
	if r := recover(); r != nil {
		*err = fmt.Errorf("gpu: %v", r)
	}
}

// Prove computes a Groth16 proof for the given full witness.
func (p *Groth16Prover) Prove(fullWitness witness.Witness) (_ *groth16_bls12381.Proof, err error) {
	defer recoverGroth16Error(&err)
	values, ok := fullWitness.Vector().(fr.Vector)
	if !ok {
		return nil, fmt.Errorf("gpu: expected a BLS12-381 witness")
	}
	return p.ProveVector(values)
}

// ProveVector accepts the public and secret wires in gnark witness order.
func (p *Groth16Prover) ProveVector(fullWitness fr.Vector) (proof *groth16_bls12381.Proof, err error) {
	defer freeAll()
	defer recoverGroth16Error(&err)
	pk := p.pk
	commitmentInfo := p.r1cs.CommitmentInfo.(constraint.Groth16Commitments)
	proof = &groth16_bls12381.Proof{Commitments: make([]curve.G1Affine, len(commitmentInfo))}

	privateCommittedValues := make([][]fr.Element, len(commitmentInfo))
	htf := hash_to_field.New([]byte(constraint.CommitmentDst))
	hint := solver.OverrideHint(solver.GetHintID(fcs.Bsb22CommitmentComputePlaceholder), func(_ *big.Int, in, out []*big.Int) (err error) {
		// The hint runs on a solver goroutine, out of reach of Prove's recover.
		defer func() {
			if r := recover(); r != nil {
				err = fmt.Errorf("bsb22 commitment: %v", r)
			}
		}()
		i := int(in[0].Int64())
		in = in[1:]
		privateCommittedValues[i] = make([]fr.Element, len(commitmentInfo[i].PrivateCommitted))
		hashed := in[:len(commitmentInfo[i].PublicAndCommitmentCommitted)]
		for j, v := range in[len(hashed):] {
			privateCommittedValues[i][j].SetBigInt(v)
		}
		if len(privateCommittedValues[i]) != len(pk.CommitmentKeys[i].Basis) {
			return fmt.Errorf("must have as many values as basis elements")
		}
		proof.Commitments[i] = msmHost(pk.CommitmentKeys[i].Basis, privateCommittedValues[i])
		htf.Write(constraint.SerializeCommitment(proof.Commitments[i].Marshal(), hashed, (fr.Bits-1)/8+1))
		hashBts := htf.Sum(nil)
		htf.Reset()
		var res fr.Element
		res.SetBytes(hashBts[:min(fr.Bytes, htf.Size())])
		res.BigInt(out[0])
		return nil
	})
	key := p.startUpload()
	// Before the device buffers are freed.
	defer func() { <-key.done }()
	defer p.solver.free()
	if err := p.solver.solve(fullWitness, nil, hint); err != nil {
		return nil, err
	}
	wireValues := p.solver.values

	poks := make([]curve.G1Affine, len(pk.CommitmentKeys))
	for i := range pk.CommitmentKeys {
		poks[i] = msmHost(pk.CommitmentKeys[i].BasisExpSigma, privateCommittedValues[i])
	}
	commitmentsSerialized := make([]byte, fr.Bytes*len(commitmentInfo))
	for i := range commitmentInfo {
		copy(commitmentsSerialized[fr.Bytes*i:], wireValues[commitmentInfo[i].CommitmentIndex].Marshal())
	}
	challenge, err := fr.Hash(commitmentsSerialized, []byte("G16-BSB22"), 1)
	if err != nil {
		return nil, err
	}
	if _, err = proof.CommitmentPok.Fold(poks, challenge[0], ecc.MultiExpConfig{NbTasks: 1}); err != nil {
		return nil, err
	}

	// Every MSM takes its scalars from the wires on the device.
	values := upload(wireValues)
	h := p.computeH(values, key)

	var r, s big.Int
	var _r, _s, _kr fr.Element
	if _, err := _r.SetRandom(); err != nil {
		return nil, err
	}
	if _, err := _s.SetRandom(); err != nil {
		return nil, err
	}
	_kr.Mul(&_r, &_s).Neg(&_kr)
	_r.BigInt(&r)
	_s.BigInt(&s)
	deltas := curve.BatchScalarMultiplicationG1(&pk.G1.Delta, []fr.Element{_r, _s, _kr})

	sizeH := int(pk.Domain.Cardinality - 1) // deg(H) = (n-1) + (n-1) - n = n-2
	points := key.table(uploadZ)
	krs2 := msm(h, points, sizeH)
	points.free()
	h.free()

	// The A and B queries leave out the wires whose point is at infinity.
	nbWires := len(wireValues)
	scalars, nbA := values, nbWires-int(pk.NbInfinityA)
	if pk.NbInfinityA != 0 {
		scalars = selectKept(values, key.dropA, nbWires, nbA)
		key.dropA.free()
	}
	points = key.table(uploadA)
	var ar curve.G1Jac
	a := msm(scalars, points, nbA)
	points.free()
	if pk.NbInfinityA != 0 {
		scalars.free()
	}
	ar.FromAffine(&a)
	ar.AddMixed(&pk.G1.Alpha)
	ar.AddMixed(&deltas[0])
	proof.Ar.FromJacobian(&ar)

	scalars, nbB := values, nbWires-int(pk.NbInfinityB)
	if pk.NbInfinityB != 0 {
		scalars = selectKept(values, key.dropB, nbWires, nbB)
		key.dropB.free()
	}
	points = key.table(uploadB)
	var bs1 curve.G1Jac
	b1 := msm(scalars, points, nbB)
	points.free()
	bs1.FromAffine(&b1)
	bs1.AddMixed(&pk.G1.Beta)
	bs1.AddMixed(&deltas[1])

	points = key.table(uploadB2)
	var bs, deltaS curve.G2Jac
	b2 := msmG2(scalars, points, nbB)
	points.free()
	if pk.NbInfinityB != 0 {
		scalars.free()
	}
	bs.FromAffine(&b2)
	deltaS.FromAffine(&pk.G2.Delta)
	deltaS.ScalarMultiplication(&deltaS, &s)
	bs.AddAssign(&deltaS)
	bs.AddMixed(&pk.G2.Beta)
	proof.Bs.FromJacobian(&bs)

	nbPub := p.r1cs.GetNbPublicVariables()
	scalars = values.fr(nbPub)
	if p.dropK != nil {
		scalars = selectKept(scalars, key.dropK, nbWires-nbPub, p.nbK)
	}
	var krs, p1 curve.G1Jac
	k := msm(scalars, key.table(uploadK), p.nbK)
	krs.FromAffine(&k)
	krs.AddMixed(&deltas[2])
	krs.AddMixed(&krs2)
	p1.ScalarMultiplication(&ar, &s)
	krs.AddAssign(&p1)
	p1.ScalarMultiplication(&bs1, &r)
	krs.AddAssign(&p1)
	proof.Krs.FromJacobian(&krs)
	return proof, nil
}

// computeH returns the coefficients of (a*b - c) / (X^n - 1) in bit-reversed order, as gnark does.
func (p *Groth16Prover) computeH(values dvec, key *keyUpload) dvec {
	d := &p.pk.Domain
	n := int(d.Cardinality)
	tabW, tabWInv, tabC, tabCInv := upload(p.tabW), upload(p.tabWInv), upload(p.tabC), upload(p.tabCInv)
	var den, one fr.Element
	one.SetOne()
	den.Exp(d.FrMultiplicativeGen, big.NewInt(int64(n)))
	den.Sub(&den, &one).Inverse(&den)

	v := [3]dvec{alloc(n), alloc(n), alloc(n)}
	// The checked witness determines both inputs and their product on every R1CS row.
	key.wait(uploadConstraints)
	qapRows(v, values, key.coeffs, key.terms, key.starts, p.solver, n)
	for _, buf := range []dvec{key.coeffs, key.terms, key.starts} {
		buf.free()
	}
	for i := range v {
		ntt(v[i], p.logN, tabWInv, &d.CardinalityInv)
		scalePow(v[i], v[i], n, tabC)
		ntt(v[i], p.logN, tabW, nil)
	}
	vmul(v[0], v[0], v[1], n)
	vsub(v[0], v[2], n)
	vscale(v[0], den, n)
	v[1].free()
	v[2].free()
	ntt(v[0], p.logN, tabWInv, &d.CardinalityInv)
	scalePow(v[0], v[0], n, tabCInv)
	bitrev(v[0], p.logN)
	for _, t := range []dvec{tabW, tabWInv, tabC, tabCInv} {
		t.free()
	}
	return v[0]
}
