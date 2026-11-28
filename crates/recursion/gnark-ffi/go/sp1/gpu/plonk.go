//go:build cuda

// Package gpu implements gnark's BN254 PLONK and Groth16 provers in CUDA. The proofs are those of
// backend/plonk/bn254 and backend/groth16/bn254, for the same keys, transcripts and verifiers. Nothing
// stays on the GPU between proofs.
package gpu

import (
	"bufio"
	"cmp"
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"io"
	"math/big"
	"math/bits"
	"slices"
	"sync"
	"unsafe"

	"github.com/consensys/gnark-crypto/ecc"
	curve "github.com/consensys/gnark-crypto/ecc/bn254"
	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	"github.com/consensys/gnark-crypto/ecc/bn254/fr/fft"
	"github.com/consensys/gnark-crypto/ecc/bn254/fr/hash_to_field"
	"github.com/consensys/gnark-crypto/ecc/bn254/kzg"
	fiatshamir "github.com/consensys/gnark-crypto/fiat-shamir"
	plonk_bn254 "github.com/consensys/gnark/backend/plonk/bn254"
	"github.com/consensys/gnark/constraint"
	cs "github.com/consensys/gnark/constraint/bn254"
	"github.com/consensys/gnark/constraint/solver"
	fcs "github.com/consensys/gnark/frontend/cs"
)

const (
	evalChunk = 256
	tabLo     = 1 << 12
	tabHi     = 1 << 14
	// nbCosets is the number of cosets of the domain on which the quotient's numerator is evaluated.
	nbCosets = 3
	// reserve is the device memory that the quotient leaves free beside its buffers: its scatters
	// copy a few megabytes of values to the device.
	reserve = 64 << 20
)

// selector is a Lagrange-form selector stored as indices into its few distinct values.
type selector struct {
	idx   []uint16
	table []fr.Element
	cids  []uint32
}

// PlonkProver holds one circuit's proving key in host memory, the selectors in compact form.
type PlonkProver struct {
	spr     *cs.SparseR1CS
	vk      *plonk_bn254.VerifyingKey
	n       int
	logN    int
	nbPub   int
	domain0 *fft.Domain
	u, u2   fr.Element
	cosets  [nbCosets]fr.Element
	commit  constraint.PlonkCommitment

	// srs is the SRS in the key file, compressed. Every proof copies it to the device, which decodes it
	// in the time that the solver takes, so that no memory holds it between proofs.
	srs *io.SectionReader
	// blinding holds the points that commit to blinding terms: the SRS from 0 and from n.
	blinding           [2][3]curve.G1Affine
	ql, qr, qm, qo, qk selector
	qkPos              []uint32
	sigma              []uint32
	lroWires           []uint32
	qcpPos, piPos      []uint32
	bsbPoints          []curve.G1Affine
	bsbCompressed      []byte
	tabW, tabWInv      []fr.Element
	tabC, tabCInv      [nbCosets][]fr.Element
	solver             *levelSolver
	hostG              [nbCosets][]fr.Element
	copyStream         unsafe.Pointer
	computeDone        unsafe.Pointer
	copyDone           unsafe.Pointer
}

// PlonkTrace contains the CPU-only circuit data shared by all witnesses.
type plonkTrace struct {
	wires, sigma []uint32
	sel          [5]selector
	solver       *levelSolver
}

// PreparePlonkTrace builds the trace while the STARK prover is using the GPU. The trace and the solver
// each start with a pass over the instructions on one core, and the permutation only needs the trace:
// they run next to each other. What the device copies for every proof is pinned as soon as it is final.
func preparePlonkTrace(spr *cs.SparseR1CS) (*plonkTrace, error) {
	n := int(ecc.NextPowerOfTwo(uint64(spr.GetNbConstraints() + len(spr.Public))))
	nbWires := len(spr.Public) + len(spr.Secret) + spr.NbInternalVariables
	t := &plonkTrace{}
	var traceErr error
	traced, done := make(chan struct{}), make(chan struct{})
	go func() {
		defer close(done)
		func() {
			defer close(traced)
			t.wires, t.sel, traceErr = newTrace(spr, n)
		}()
		if traceErr != nil {
			return
		}
		var pins sync.WaitGroup
		defer pins.Wait()
		pins.Add(1)
		go func() {
			defer pins.Done()
			pin(t.wires)
		}()
		for _, s := range t.sel {
			pins.Add(1)
			go func() {
				defer pins.Done()
				pin(s.idx)
			}()
		}
		t.sigma = permutation(t.wires, nbWires)
		pin(t.sigma)
	}()
	solver, err := newSolver(spr, n, func() ([]uint32, [5]selector, error) {
		<-traced
		return t.wires, t.sel, traceErr
	})
	<-done
	if err != nil {
		return nil, err
	}
	t.solver = solver
	return t, nil
}

// NewPlonkProver prepares the host circuit and reads the proving key but for its SRS, which proofs
// read: key must stay readable, and its file unchanged, for as long as the prover is used. The first
// proof decompresses the other points once it has the GPU.
func NewPlonkProver(spr *cs.SparseR1CS, key *io.SectionReader) (*PlonkProver, error) {
	r := io.NewSectionReader(key, 0, key.Size())
	vk := &plonk_bn254.VerifyingKey{}
	if _, err := vk.ReadFrom(r); err != nil {
		return nil, err
	}
	commitments := spr.CommitmentInfo.(constraint.PlonkCommitments)
	if len(commitments) != 1 {
		return nil, fmt.Errorf("gpu: PLONK supports exactly one bsb22 commitment, got %d", len(commitments))
	}
	// Debug info only describes failed constraints in errors.
	spr.DebugInfo, spr.MDebug = nil, nil
	p := &PlonkProver{spr: spr, vk: vk, commit: commitments[0]}
	sizeSystem := uint64(spr.GetNbConstraints() + len(spr.Public))
	p.domain0 = fft.NewDomain(sizeSystem, fft.WithoutPrecompute())
	domain1 := fft.NewDomain(4*sizeSystem, fft.WithoutPrecompute())
	if domain1.Cardinality != 4*p.domain0.Cardinality {
		return nil, fmt.Errorf("gpu: PLONK expects a quotient domain of 4n")
	}
	if !domain1.FrMultiplicativeGen.Equal(&vk.CosetShift) || !p.domain0.Generator.Equal(&vk.Generator) {
		return nil, fmt.Errorf("gpu: proving key domain mismatch")
	}
	n := int(p.domain0.Cardinality)
	if n < 8 {
		// The quotient takes its highest coefficients from those of its factors, which do not overlap
		// their lowest ones from this size on.
		return nil, fmt.Errorf("gpu: PLONK expects a domain of at least 8, got %d", n)
	}
	p.n, p.logN, p.nbPub = n, bits.TrailingZeros(uint(n)), len(spr.Public)
	p.u = vk.CosetShift
	p.u2.Square(&p.u)
	p.cosets[0] = p.u
	for k := 1; k < len(p.cosets); k++ {
		p.cosets[k].Mul(&p.cosets[k-1], &domain1.Generator)
	}
	p.tabW, p.tabWInv = powTable(p.domain0.Generator), powTable(p.domain0.GeneratorInv)
	for k := range p.cosets {
		var inv fr.Element
		inv.Inverse(&p.cosets[k])
		p.tabC[k], p.tabCInv[k] = powTable(p.cosets[k]), powTable(inv)
	}

	for i := 0; i < p.nbPub; i++ {
		p.qkPos = append(p.qkPos, uint32(i))
	}
	p.qkPos = append(p.qkPos, uint32(p.nbPub+p.commit.CommitmentIndex))
	for _, c := range p.commit.Committed {
		p.qcpPos = append(p.qcpPos, uint32(p.nbPub+c))
	}
	p.piPos = append(append([]uint32{}, p.qcpPos...), uint32(p.nbPub+p.commit.CommitmentIndex))
	if last := spr.GetNbConstraints() - 1; last != p.commit.CommitmentIndex {
		p.piPos = append(p.piPos, uint32(p.nbPub+last))
	}

	// The key's points are read while the trace is built.
	keyRead := make(chan error, 1)
	go func() {
		keyRead <- func() error {
			var nb uint32
			var err error
			if err = binary.Read(r, binary.BigEndian, &nb); err != nil {
				return err
			}
			if int(nb) < n+3 {
				return fmt.Errorf("gpu: proving key has %d SRS points, expected at least %d", nb, n+3)
			}
			start, err := r.Seek(0, io.SeekCurrent)
			if err != nil {
				return err
			}
			p.srs = io.NewSectionReader(key, start, int64(n+3)*curve.SizeOfG1AffineCompressed)
			var buf [curve.SizeOfG1AffineCompressed]byte
			for i := range p.blinding {
				for j := range p.blinding[i] {
					if _, err = p.srs.ReadAt(buf[:], int64(i*n+j)*curve.SizeOfG1AffineCompressed); err != nil {
						return err
					}
					if _, err = p.blinding[i][j].SetBytes(buf[:]); err != nil {
						return err
					}
				}
			}
			// The Lagrange form of the SRS follows.
			lagrange := start + int64(nb)*curve.SizeOfG1AffineCompressed
			r := bufio.NewReaderSize(io.NewSectionReader(key, lagrange, key.Size()-lagrange), 1<<20)
			if err = binary.Read(r, binary.BigEndian, &nb); err != nil {
				return err
			}
			// Decompressing all Lagrange points would take seconds, and only those at piPos are used.
			order := make([]int, len(p.piPos))
			for i := range order {
				order[i] = i
			}
			slices.SortFunc(order, func(a, b int) int { return cmp.Compare(p.piPos[a], p.piPos[b]) })
			comp := make([]byte, len(p.piPos)*curve.SizeOfG1AffineCompressed)
			next := 0
			for _, i := range order {
				pos := int(p.piPos[i])
				if pos >= int(nb) {
					return fmt.Errorf("gpu: proving key has %d Lagrange points, expected more than %d", nb, pos)
				}
				if pos >= next {
					if _, err = io.CopyN(io.Discard, r, int64(pos-next)*curve.SizeOfG1AffineCompressed); err != nil {
						return err
					}
					if _, err = io.ReadFull(r, buf[:]); err != nil {
						return err
					}
					next = pos + 1
				}
				copy(comp[i*curve.SizeOfG1AffineCompressed:], buf[:])
			}
			p.bsbPoints = make([]curve.G1Affine, len(p.piPos))
			p.bsbCompressed = comp
			return nil
		}()
	}()

	trace, err := preparePlonkTrace(spr)
	keyErr := <-keyRead
	if err != nil {
		return nil, err
	}
	if keyErr != nil {
		return nil, keyErr
	}
	p.lroWires, p.sigma, p.solver = trace.wires, trace.sigma, trace.solver
	p.ql, p.qr, p.qm, p.qo, p.qk = trace.sel[0], trace.sel[1], trace.sel[2], trace.sel[3], trace.sel[4]

	p.copyStream, p.computeDone, p.copyDone = newStream(), newEvent(), newEvent()
	return p, nil
}

// decodeKey decodes the Lagrange points of the commitment, which the first proof finds compressed.
func (p *PlonkProver) decodeKey() error {
	if p.bsbCompressed != nil {
		if err := decompressG1(p.bsbPoints, p.bsbCompressed); err != nil {
			return err
		}
		p.bsbCompressed = nil
	}
	return nil
}

// powTable returns c^i for i < 2^12 followed by c^(2^12 * i) for i < 2^14.
func powTable(c fr.Element) []fr.Element {
	tab := make([]fr.Element, tabLo+tabHi)
	tab[0].SetOne()
	for i := 1; i < tabLo; i++ {
		tab[i].Mul(&tab[i-1], &c)
	}
	var step fr.Element
	step.Mul(&tab[tabLo-1], &c)
	tab[tabLo].SetOne()
	for i := 1; i < tabHi; i++ {
		tab[tabLo+i].Mul(&tab[tabLo+i-1], &step)
	}
	return tab
}

// Prove computes a PLONK proof for the given full witness: the public inputs, then the secret ones.
func (p *PlonkProver) Prove(fullWitness fr.Vector) (proof *plonk_bn254.Proof, err error) {
	defer p.solver.free()
	defer freeAll()
	defer func() {
		if r := recover(); r != nil {
			err = fmt.Errorf("gpu: %v", r)
		}
	}()
	if err := p.decodeKey(); err != nil {
		return nil, err
	}
	return p.prove(p.newDevice(), fullWitness)
}

// device holds the per-proof device buffers.
type device struct {
	tabW, tabWInv dvec
	tabC, tabCInv [nbCosets]dvec
	srs           dvec
	srsLoad       *srsLoad
	sel, selTab   [5]dvec
	sigma         dvec
	qcpPos, piPos dvec
	// values and wires hold the solution, from which l, r and o are gathered when needed.
	values, wires dvec
}

func (p *PlonkProver) newDevice() *device {
	d := &device{tabW: upload(p.tabW), tabWInv: upload(p.tabWInv)}
	for k := range p.tabC {
		d.tabC[k], d.tabCInv[k] = upload(p.tabC[k]), upload(p.tabCInv[k])
	}
	for i, s := range []selector{p.ql, p.qr, p.qm, p.qo, p.qk} {
		d.selTab[i] = upload(s.table)
	}
	d.qcpPos, d.piPos = upload(p.qcpPos), upload(p.piPos)
	return d
}

// uploadState copies the solution, the permutation and the selectors to the device.
func (p *PlonkProver) uploadState(d *device) {
	d.values, d.wires, d.sigma = upload(p.solver.values), upload(p.lroWires), upload(p.sigma)
	for i, s := range []selector{p.ql, p.qr, p.qm, p.qo, p.qk} {
		d.sel[i] = upload(s.idx)
	}
}

func (d *device) dropState() {
	for _, v := range append([]dvec{d.values, d.wires, d.sigma}, d.sel[:]...) {
		v.free()
	}
	d.values, d.wires, d.sigma, d.sel = dvec{}, dvec{}, dvec{}, [5]dvec{}
}

// srsLoad is the decoding of the SRS on the device, which a goroutine waits for.
type srsLoad struct {
	done chan struct{}
	err  error
}

// loadSrs starts copying the SRS from the key to the device and decoding it there.
func (p *PlonkProver) loadSrs(d *device) {
	nbPoints := p.n + 3
	d.srs = allocBytes(nbPoints*curve.SizeOfG1AffineUncompressed, nbPoints)
	load := &srsLoad{done: make(chan struct{})}
	d.srsLoad = load
	go func() {
		defer close(load.done)
		defer func() {
			if r := recover(); r != nil {
				load.err = fmt.Errorf("gpu: %v", r)
			}
		}()
		encoded := uploadKeyPoints[[curve.SizeOfG1AffineCompressed]byte](nil, p.srs, nbPoints)
		load.err = decompressG1Device(d.srs, encoded, nbPoints, p.copyStream)
		encoded.free()
	}()
}

// waitSrs returns once the SRS is on the device.
func (p *PlonkProver) waitSrs(d *device) {
	<-d.srsLoad.done
	if d.srsLoad.err != nil {
		panic(d.srsLoad.err)
	}
}

// hostBuffer allocates a pinned coset only when the device cannot hold it.
func (p *PlonkProver) hostBuffer(i int) []fr.Element {
	if p.hostG[i] == nil {
		p.hostG[i] = make([]fr.Element, p.n)
		pin(p.hostG[i])
	}
	return p.hostG[i]
}

func (p *PlonkProver) dropSrs(d *device) {
	p.waitSrs(d)
	d.srs.free()
	d.srs = dvec{}
}

// zCanonical computes the copy constraint accumulator, which is cheaper to recompute than to keep.
func (p *PlonkProver) zCanonical(d *device, z dvec, beta, gamma fr.Element) {
	ratio(z, d.values, d.wires, d.sigma, p.n, d.tabW, beta, gamma, p.u, p.u2)
	scanMul(z, p.n)
	p.canonical(d, z)
}

// canonical turns a Lagrange-form vector into its coefficients in place.
func (p *PlonkProver) canonical(d *device, v dvec) {
	ntt(v, p.logN, d.tabWInv, &p.domain0.CardinalityInv)
}

// cosetEval writes the evaluations of the canonical polynomial src on coset k into dst.
func (p *PlonkProver) cosetEval(d *device, dst, src dvec, k int) {
	scalePow(dst, src, p.n, d.tabC[k])
	ntt(dst, p.logN, d.tabW, nil)
}

// The *Canonical functions write coefficients into dst in bit-reversed order.

// lagrangeCanonical reads a Lagrange-form vector from src, or dst when src is nil.
func (p *PlonkProver) lagrangeCanonical(d *device, dst dvec, src *nttSrc) {
	nttDIF(dst, p.logN, d.tabWInv, &p.domain0.CardinalityInv, src)
}

// selectorCanonical handles selector i; overrides replace its Lagrange values at qkPos.
func (p *PlonkProver) selectorCanonical(d *device, dst dvec, i int, overrides []fr.Element) {
	if overrides == nil {
		p.lagrangeCanonical(d, dst, srcExpand(d.selTab[i], d.sel[i]))
		return
	}
	s := []selector{p.ql, p.qr, p.qm, p.qo, p.qk}[i]
	expand(dst, d.sel[i], s.table, p.n)
	pos := upload(p.qkPos)
	scatter(dst, pos, overrides)
	pos.free()
	p.lagrangeCanonical(d, dst, nil)
}

// lroCanonical handles l, r or o.
func (p *PlonkProver) lroCanonical(d *device, dst dvec, j int) {
	p.lagrangeCanonical(d, dst, srcGather(d.values, d.wires.at(j*p.n, 4)))
}

func (p *PlonkProver) sCanonical(d *device, dst dvec, j int) {
	p.lagrangeCanonical(d, dst, srcSigma(d.sigma.at(j*p.n, 4), d.tabW, p.u, p.u2))
}

// sparseCanonical handles the Lagrange vector with vals at pos.
func (p *PlonkProver) sparseCanonical(d *device, dst, pos dvec, vals []fr.Element) {
	memset0(dst, p.n*fr.Bytes)
	scatter(dst, pos, vals)
	p.lagrangeCanonical(d, dst, nil)
}

func (p *PlonkProver) qcpLagrange(d *device, dst dvec) {
	ones := make([]fr.Element, len(p.qcpPos))
	for i := range ones {
		ones[i].SetOne()
	}
	memset0(dst, p.n*fr.Bytes)
	scatter(dst, d.qcpPos, ones)
}

func (p *PlonkProver) qcpCanonical(d *device, dst dvec) {
	p.qcpLagrange(d, dst)
	p.lagrangeCanonical(d, dst, nil)
}

type blinding struct {
	l, r, o, z []fr.Element
}

func randomPoly(deg int) []fr.Element {
	a := make([]fr.Element, deg+1)
	for i := range a {
		a[i].SetRandom()
	}
	return a
}

func (p *PlonkProver) prove(d *device, wWitness fr.Vector) (*plonk_bn254.Proof, error) {
	n := p.n
	proof := &plonk_bn254.Proof{Bsb22Commitments: make([]kzg.Digest, 1)}
	bp := blinding{l: randomPoly(1), r: randomPoly(1), o: randomPoly(1), z: randomPoly(2)}
	public := wWitness[:p.nbPub]

	// Solve, computing the bsb22 commitment on the GPU.
	var piVals []fr.Element
	var commitmentVal fr.Element
	htf := hash_to_field.New([]byte("BSB22-Plonk"))
	// The committed values, hundreds of thousands of them, come after the index of the commitment.
	commitment := func(ins, outs []fr.Element) error {
		ins = ins[1:]
		if len(ins) >= len(p.piPos) {
			return fmt.Errorf("bsb22 commitment: %d committed values for %d points", len(ins), len(p.piPos))
		}
		piVals = make([]fr.Element, len(p.piPos))
		copy(piVals, ins)
		piVals[len(ins)].SetRandom()
		piVals[len(piVals)-1].SetRandom()
		c := p.commitPi(piVals)
		proof.Bsb22Commitments[0] = c
		htf.Write(c.Marshal())
		hashBts := htf.Sum(nil)
		htf.Reset()
		nbBuf := min(fr.Bytes, htf.Size())
		commitmentVal.SetBytes(hashBts[:nbBuf])
		outs[0] = commitmentVal
		return nil
	}
	p.loadSrs(d)
	// Before the device buffers are freed.
	defer func() { <-d.srsLoad.done }()
	native := map[solver.HintID]nativeHint{solver.GetHintID(fcs.Bsb22CommitmentComputePlaceholder): commitment}
	if err := p.solver.solve(wWitness, native); err != nil {
		return nil, err
	}

	// The commitments to l, r and o.
	p.uploadState(d)
	p.waitSrs(d)
	var top highest
	tmp := alloc(n)
	for i, b := range [][]fr.Element{bp.l, bp.r, bp.o} {
		p.lroCanonical(d, tmp, i)
		bitrev(tmp, p.logN)
		top.lro[i] = p.highest(tmp, 4, false)
		proof.LRO[i] = p.commitBlinded(d, tmp, b)
	}
	tmp.free()

	// Transcript: gamma, beta.
	fs := fiatshamir.NewTranscript(sha256.New(), "gamma", "beta", "alpha", "zeta")
	if err := bindPublicData(fs, "gamma", p.vk, public); err != nil {
		return nil, err
	}
	gamma, err := deriveRandomness(fs, "gamma", &proof.LRO[0], &proof.LRO[1], &proof.LRO[2])
	if err != nil {
		return nil, err
	}
	bbeta, err := fs.ComputeChallenge("beta")
	if err != nil {
		return nil, err
	}
	var beta fr.Element
	beta.SetBytes(bbeta)

	// Z, the copy constraint accumulator.
	z := alloc(n + 3)
	p.zCanonical(d, z, beta, gamma)
	top.z = p.highest(z, 3, false)
	proof.Z = p.commitBlinded(d, z, bp.z)

	alpha, err := deriveRandomness(fs, "alpha", &proof.Bsb22Commitments[0], &proof.Z)
	if err != nil {
		return nil, err
	}

	// Five coset buffers and the three quotient chunks can stay on larger devices, next to the SRS.
	// Leave room for the sparse selector overrides and temporary CUDA allocations. A smaller device
	// decodes the SRS again after the quotient.
	if freeMemory() < uint64(8*n+8)*fr.Bytes+reserve {
		p.dropSrs(d)
	}
	if freeMemory() < uint64(5*n)*fr.Bytes+reserve {
		// The quotient spills all but the last coset into the buffers before this one.
		d2h(unsafe.Pointer(&p.hostBuffer(nbCosets - 1)[0]), z, n*fr.Bytes)
		z.free()
		z = dvec{}
	}
	qk := make([]fr.Element, len(p.qkPos))
	copy(qk, public)
	qk[len(public)] = commitmentVal
	h := p.quotient(d, z, piVals, qk, bp, &top, alpha, beta, gamma)

	if z.p == nil {
		z = alloc(n + 3)
		p.zCanonical(d, z, beta, gamma)
	}
	// The openings need the solution, the permutation and the selectors again. A device with room
	// for them next to the MSMs keeps them.
	if d.srs.p == nil || freeMemory() < uint64(3*n)*fr.Bytes {
		d.dropState()
	}
	if d.srs.p == nil {
		p.loadSrs(d)
	}
	p.waitSrs(d)
	np2 := n + 2
	for i := 0; i < 3; i++ {
		proof.H[i] = msm(h.fr(i*np2), d.srs, np2)
	}

	zeta, err := deriveRandomness(fs, "zeta", &proof.H[0], &proof.H[1], &proof.H[2])
	if err != nil {
		return nil, err
	}
	var zetaN, zhZeta, zn2, one fr.Element
	one.SetOne()
	zetaN.Exp(zeta, big.NewInt(int64(n)))
	zhZeta.Sub(&zetaN, &one)
	zn2.Mul(&zetaN, &zeta).Mul(&zn2, &zeta)

	// h1 + zeta^(n+2) h2 + zeta^(2(n+2)) h3, the part of h the linearized polynomial needs.
	hz := alloc(np2)
	memset0(hz, np2*fr.Bytes)
	coeff := one
	for i := 0; i < 3; i++ {
		axpy(hz, h.fr(i*np2), coeff, np2)
		coeff.Mul(&coeff, &zn2)
	}
	h.free()

	// Open Z (blinded) at zeta * omega.
	var zetaShifted fr.Element
	zetaShifted.Mul(&zeta, &p.vk.Generator)
	p.blindCoefficients(z, n, bp.z)
	var qz dvec
	proof.ZShiftedOpening.ClaimedValue, qz = p.divide(z, n+3, zetaShifted)
	proof.ZShiftedOpening.H = msm(qz, d.srs, n+2)
	qz.free()
	if d.values.p == nil {
		p.uploadState(d)
	}

	// Interpolate all six polynomials at zeta with the same barycentric weights.
	tmp = alloc(n)
	p.qcpLagrange(d, tmp)
	var scale fr.Element
	scale.Mul(&zhZeta, &p.domain0.CardinalityInv)
	openings := lagrangeOpenings(d, tmp, n, p.u, p.u2, zeta, scale)
	for i, b := range [][]fr.Element{bp.l, bp.r, bp.o} {
		blind := evalPoly(b, zeta)
		blind.Mul(&blind, &zhZeta)
		openings[i].Add(&openings[i], &blind)
	}
	lZeta, rZeta, oZeta := openings[0], openings[1], openings[2]
	s1Zeta, s2Zeta, qcpZeta := openings[3], openings[4], openings[5]

	// The linearized polynomial, written over the blinded Z one term at a time.
	c := p.linearizationConstants(lZeta, rZeta, oZeta, s1Zeta, s2Zeta, alpha, beta, gamma, zeta, zetaN,
		proof.ZShiftedOpening.ClaimedValue)
	var zScale fr.Element
	zScale.Add(&c.s2, &c.a2l1)
	vscale(z, zScale, n+3)
	var mzh fr.Element
	mzh.Neg(&zhZeta)
	axpy(z, hz, mzh, np2)
	hz.free()
	acc := alloc(n)
	memset0(acc, n*fr.Bytes)
	axpySource(acc, srcSigma(d.sigma.at(2*n, 4), d.tabW, p.u, p.u2), c.s1, n)
	for i, coeff := range []fr.Element{lZeta, rZeta, c.rl, oZeta, one} {
		axpySource(acc, srcExpand(d.selTab[i], d.sel[i]), coeff, n)
	}
	memset0(tmp, n*fr.Bytes)
	scatter(tmp, d.piPos, piVals)
	axpy(acc, tmp, qcpZeta, n)
	p.lagrangeCanonical(d, acc, nil)
	bitrev(acc, p.logN)
	vadd(z, acc, n)
	acc.free()
	tmp.free()
	// The linearized polynomial combines polynomials whose commitments are in the proof and in the
	// verifying key. The verifier gets its digest from them, and so does the prover, for one MSM less.
	var linDigest curve.G1Affine
	var mzh1, mzh2 fr.Element
	mzh1.Mul(&mzh, &zn2)
	mzh2.Mul(&mzh1, &zn2)
	if _, err := linDigest.MultiExp(
		[]curve.G1Affine{proof.Z, proof.H[0], proof.H[1], proof.H[2], p.vk.S[2], p.vk.Ql, p.vk.Qr, p.vk.Qm, p.vk.Qo,
			p.vk.Qk, proof.Bsb22Commitments[0]},
		[]fr.Element{zScale, mzh, mzh1, mzh2, c.s1, lZeta, rZeta, c.rl, oZeta, one, qcpZeta},
		ecc.MultiExpConfig{}); err != nil {
		return nil, err
	}
	linZeta := p.eval(z, n+3, zeta)

	// Batch opening at zeta.
	claimed := []fr.Element{linZeta, lZeta, rZeta, oZeta, s1Zeta, s2Zeta, qcpZeta}
	digests := []kzg.Digest{linDigest, proof.LRO[0], proof.LRO[1], proof.LRO[2], p.vk.S[0], p.vk.S[1], p.vk.Qcp[0]}
	foldGamma, err := deriveGamma(zeta, digests, claimed, proof.ZShiftedOpening.ClaimedValue.Marshal())
	if err != nil {
		return nil, err
	}
	var g fr.Element
	g.Set(&foldGamma)
	tmp, acc = alloc(n), alloc(n)
	memset0(acc, n*fr.Bytes)
	for i, b := range [][]fr.Element{bp.l, bp.r, bp.o} {
		axpySource(acc, srcGather(d.values, d.wires.at(i*n, 4)), g, n)
		p.addBlindingTerms(z, n, g, b)
		g.Mul(&g, &foldGamma)
	}
	for i := range 2 {
		axpySource(acc, srcSigma(d.sigma.at(i*n, 4), d.tabW, p.u, p.u2), g, n)
		g.Mul(&g, &foldGamma)
	}
	p.qcpLagrange(d, tmp)
	axpy(acc, tmp, g, n)
	p.lagrangeCanonical(d, acc, nil)
	bitrev(acc, p.logN)
	vadd(z, acc, n)
	tmp.free()
	acc.free()
	proof.BatchedProof.ClaimedValues = claimed
	_, q := p.divide(z, n+3, zeta)
	proof.BatchedProof.H = msm(q, d.srs, n+2)
	return proof, nil
}

// commitPi commits to the bsb22 committed values in Lagrange form.
func (p *PlonkProver) commitPi(vals []fr.Element) curve.G1Affine {
	points, scalars := upload(p.bsbPoints), upload(vals)
	defer points.free()
	defer scalars.free()
	return msm(scalars, points, len(vals))
}

// highest holds the highest coefficients of polynomials of n coefficients, the highest first.
type highest struct {
	lro, sigma [3][]fr.Element
	z, qm      []fr.Element
}

// highest reads the count highest coefficients of a polynomial of n coefficients on the device, which
// reversed says to be in bit-reversed order.
func (p *PlonkProver) highest(v dvec, count int, reversed bool) []fr.Element {
	out := make([]fr.Element, count)
	for m := range out {
		at := p.n - 1 - m
		if reversed {
			at = int(bits.Reverse32(uint32(at)) >> (32 - p.logN))
		}
		d2h(unsafe.Pointer(&out[m]), v.fr(at), fr.Bytes)
	}
	deviceSync()
	return out
}

// blindedHighest returns the highest coefficients of v + b*(X^n - 1), given those of v.
func blindedHighest(b, v []fr.Element) []fr.Element {
	out := slices.Clone(b)
	slices.Reverse(out)
	return append(out, v...)
}

// mulHighest returns as many of the highest coefficients of a product as it has of the factor a.
func mulHighest(a, b []fr.Element) []fr.Element {
	out := make([]fr.Element, len(a))
	for i := range a {
		for j := 0; j < len(b) && i+j < len(out); j++ {
			var t fr.Element
			t.Mul(&a[i], &b[j])
			out[i+j].Add(&out[i+j], &t)
		}
	}
	return out
}

// permHighest returns the coefficients of X^(3n+5) down to X^(3n) of the quotient. They are those of
// X^(4n+5) down to X^(4n) of the numerator, which only the copy constraint's
// alpha * (z(wX) * prod_j (f_j + beta*s_j + gamma) - z * prod_j (f_j + beta*k_j*X + gamma)) has.
func (p *PlonkProver) permHighest(top *highest, bp blinding, alpha, beta fr.Element) []fr.Element {
	var id, s []fr.Element
	for j, b := range [][]fr.Element{bp.l, bp.r, bp.o} {
		f := blindedHighest(b, top.lro[j])
		g := slices.Clone(f)
		for m := range top.sigma[j] {
			var t fr.Element
			t.Mul(&beta, &top.sigma[j][m])
			g[len(b)+m].Add(&g[len(b)+m], &t)
		}
		if j == 0 {
			id, s = f, g
		} else {
			id, s = mulHighest(id, f), mulHighest(s, g)
		}
	}
	zb := blindedHighest(bp.z, top.z)
	// z(wX) has the coefficient of X^d times w^d, for d from n+2 down.
	shifted := make([]fr.Element, len(zb))
	var w fr.Element
	w.Square(&p.domain0.Generator)
	for m := range zb {
		shifted[m].Mul(&zb[m], &w)
		w.Mul(&w, &p.domain0.GeneratorInv)
	}
	id, s = mulHighest(id, zb), mulHighest(s, shifted)
	for m := range s {
		s[m].Sub(&s[m], &id[m]).Mul(&s[m], &alpha)
	}
	return s
}

// gateHighest returns the coefficients of X^(2n+1) and X^(2n) of the gate constraint's quotient: those
// of X^(3n+1) and X^(3n) of q_m*l*r, its only term of that degree.
func gateHighest(top *highest, bp blinding) []fr.Element {
	l, r := []fr.Element{bp.l[1], bp.l[0]}, []fr.Element{bp.r[1], bp.r[0]}
	return mulHighest(mulHighest(top.qm, l), r)
}

// mulLinear returns f * (X - a).
func mulLinear(f []fr.Element, a fr.Element) []fr.Element {
	out := make([]fr.Element, len(f)+1)
	for i := range f {
		var t fr.Element
		t.Mul(&f[i], &a)
		out[i].Sub(&out[i], &t)
		out[i+1].Add(&out[i+1], &f[i])
	}
	return out
}

// interpolation is for polynomials g = sum_t X^(tn) g_t with chunks g_t of n coefficients. Modulo
// X^n - e, which is what the values of g on a coset with c^n = e interpolate to, g is sum_t e^t g_t.
// For as many chunks as there are nodes e_k, interpolation returns the weights with which
// g_t = sum_k weights[k][t] * (g mod (X^n - e_k)), and the coefficients of prod_k (X - e_k): a g with one
// chunk more comes out without modulus[t] times that chunk in g_t.
func interpolation(nodes []fr.Element) (weights [][4]fr.Element, modulus []fr.Element) {
	modulus = make([]fr.Element, 1)
	modulus[0].SetOne()
	weights = make([][4]fr.Element, len(nodes))
	for k, e := range nodes {
		modulus = mulLinear(modulus, e)
		basis := make([]fr.Element, 1)
		basis[0].SetOne()
		var den fr.Element
		den.SetOne()
		for m, other := range nodes {
			if m != k {
				var diff fr.Element
				diff.Sub(&e, &other)
				den.Mul(&den, &diff)
				basis = mulLinear(basis, other)
			}
		}
		den.Inverse(&den)
		for t := range basis {
			weights[k][t].Mul(&basis[t], &den)
		}
	}
	return weights, modulus
}

// addHighest completes a quotient that interpolation recovered from len(modulus)-1 cosets with the
// chunk beyond those, whose coefficients high holds from the highest down.
func (p *PlonkProver) addHighest(h dvec, high, modulus []fr.Element) {
	slices.Reverse(high)
	chunk := upload(high)
	for t, m := range modulus {
		axpy(h.fr(t*p.n), chunk, m, len(high))
	}
	chunk.free()
}

// quotient returns the coefficients of h on the device; gnark's h1, h2, h3 are its chunks of n+2.
//
// h has degree 3n+5. Its six highest coefficients are those of the numerator, which follow from the
// highest coefficients of the factors of the copy constraint. The values of the numerator on three
// cosets of the domain then give the rest of h, where gnark evaluates it on four. The gate constraint
// has a quotient of its own of degree 2n+1, and two of the cosets give it once q_m*l*r has given its two
// highest coefficients, so the selectors are evaluated on two cosets when h is accumulated on the
// device. top comes with the coefficients of l, r, o and z.
func (p *PlonkProver) quotient(d *device, z dvec, piVals, qk []fr.Element, bp blinding, top *highest, alpha, beta, gamma fr.Element) dvec {
	n := p.n
	var nInv, one fr.Element
	one.SetOne()
	nInv.SetUint64(uint64(n)).Inverse(&nInv)

	a, x, y, t, sv := alloc(n), alloc(n), alloc(n), alloc(n), alloc(n)

	var h dvec
	var saved [nbCosets - 1]dvec
	if free := freeMemory(); free >= uint64(3*n+8)*fr.Bytes+reserve {
		h = alloc(3*n + 8)
	} else if free > reserve {
		for i := range min(len(saved), int((free-reserve)/(uint64(n)*fr.Bytes))) {
			saved[i] = alloc(n)
		}
	}
	// A device without room for h keeps the numerator of each coset whole.
	split := h.p != nil
	// A canonical polynomial is independent of the coset. Retain as many as fit alongside the quotient
	// workspace, those of the copy constraint first: they are evaluated on every coset.
	available := freeMemory()
	var canonical [13]dvec // L, R, O, three permutations, five selectors, pi, qcp.
	if available > reserve && h.p != nil {
		count := min(len(canonical), int((available-reserve)/(uint64(n)*fr.Bytes)))
		for i := range count {
			canonical[i] = alloc(n)
		}
	}
	var ready [len(canonical)]bool

	// The cosets' values of X^n, and of Z_H = X^n - 1, which the numerator is the quotient times.
	var nodes [nbCosets]fr.Element
	for k, c := range p.cosets {
		nodes[k].Exp(c, big.NewInt(int64(n)))
	}
	nbGate := len(nodes)
	if split {
		nbGate = 2
	}
	weights, modulus := interpolation(nodes[:])
	gateWeights, gateModulus := interpolation(nodes[:nbGate])
	for k := range nodes {
		var zhInv fr.Element
		zhInv.Sub(&nodes[k], &one).Inverse(&zhInv)
		for t := range weights[k] {
			weights[k][t].Mul(&weights[k][t], &zhInv)
			if k < nbGate {
				gateWeights[k][t].Mul(&gateWeights[k][t], &zhInv)
			}
		}
	}

	for k, c := range p.cosets {
		var cn1 fr.Element
		cn1.Sub(&nodes[k], &one)
		blind := func(dst dvec, b []fr.Element) {
			r := make([]fr.Element, len(b))
			for i := range b {
				r[i].Mul(&b[i], &cn1)
			}
			blindCoset(dst, n, d.tabW, c, r)
		}
		evaluate := func(dst dvec, index int, makeCoeffs func(dvec)) {
			if cached := canonical[index]; cached.p != nil {
				if !ready[index] {
					makeCoeffs(cached)
					ready[index] = true
				}
				nttDIT(dst, cached, p.logN, d.tabW, d.tabC[k])
			} else {
				makeCoeffs(dst)
				nttDIT(dst, dvec{}, p.logN, d.tabW, d.tabC[k])
			}
		}
		lro := func(dst dvec, j int, b []fr.Element) {
			evaluate(dst, j, func(v dvec) { p.lroCanonical(d, v, j) })
			blind(dst, b)
		}
		sel := func(dst dvec, i int, overrides []fr.Element) {
			evaluate(dst, 6+i, func(v dvec) {
				p.selectorCanonical(d, v, i, overrides)
				if i == 2 && top.qm == nil {
					top.qm = p.highest(v, 2, true)
				}
			})
		}
		sigma := func(dst dvec, j int) {
			evaluate(dst, 3+j, func(v dvec) {
				p.sCanonical(d, v, j)
				if top.sigma[j] == nil {
					top.sigma[j] = p.highest(v, 4, true)
				}
			})
		}

		// Gate constraint, with x, y, t holding l, r, o. The bsb22 commitment's term comes first, while
		// x and y are free.
		gate := k < nbGate
		if gate {
			evaluate(x, 11, func(v dvec) { p.sparseCanonical(d, v, d.piPos, piVals) })
			evaluate(y, 12, func(v dvec) { p.qcpCanonical(d, v) })
			if h.p == nil && k > 0 {
				after(nil, p.copyStream, p.copyDone)
			}
			vmul(a, x, y, n)
		}
		lro(x, 0, bp.l)
		lro(y, 1, bp.r)
		lro(t, 2, bp.o)
		if gate {
			sel(sv, 0, nil)
			vfma(a, sv, x, n)
			sel(sv, 1, nil)
			vfma(a, sv, y, n)
			sel(sv, 2, nil)
			vfma3(a, sv, x, y, n)
			sel(sv, 3, nil)
			vfma(a, sv, t, n)
			sel(sv, 4, qk)
			vadd(a, sv, n)
		}
		if split && gate {
			// The bit-reversed coefficients of g(c_k X), which hAccum turns into those of g.
			p.lagrangeCanonical(d, a, nil)
			hAccum(h, a, n, d.tabCInv[k], gateWeights[k], k == 0)
		}

		// Copy constraint: x = prod_j (f_j + beta*k_j*x + gamma), ps = prod_j (f_j + beta*s_j + gamma),
		// and zv for z.
		ps, zv := y, sv
		if split {
			// The gate constraint has left a, which takes the permutations while ps builds up over
			// the first of them.
			ps, zv = sv, y
			sigma(sv, 0)
			permS(ps, x, sv, n, beta, gamma, true)
			sigma(a, 1)
			permS(ps, y, a, n, beta, gamma, false)
			sigma(a, 2)
			permS(ps, t, a, n, beta, gamma, false)
		}
		var kbc fr.Element
		kbc.Mul(&beta, &c)
		permID(x, x, n, d.tabW, kbc, gamma, true)
		kbc.Mul(&kbc, &p.u)
		permID(x, y, n, d.tabW, kbc, gamma, false)
		kbc.Mul(&kbc, &p.u)
		permID(x, t, n, d.tabW, kbc, gamma, false)
		if !split {
			// a holds the gate constraint. The first product took l from x, which is evaluated again.
			sigma(sv, 1)
			permS(y, y, sv, n, beta, gamma, true)
			sigma(sv, 2)
			permS(y, t, sv, n, beta, gamma, false)
			lro(t, 0, bp.l)
			sigma(sv, 0)
			permS(y, t, sv, n, beta, gamma, false)
		}

		if z.p != nil {
			p.cosetEval(d, zv, z, k)
		} else {
			h2dElements(zv, p.hostG[len(saved)])
			p.cosetEval(d, zv, zv, k)
		}
		blind(zv, bp.z)
		var a2l1 fr.Element
		a2l1.Square(&alpha).Mul(&a2l1, &cn1).Mul(&a2l1, &nInv)
		zCombine(a, x, ps, zv, n, d.tabW, c, alpha, a2l1, split)

		p.lagrangeCanonical(d, a, nil)
		if split {
			hAccum(h, a, n, d.tabCInv[k], weights[k], false)
		} else if k < len(saved) {
			if saved[k].p != nil {
				a, saved[k] = saved[k], a
			} else {
				after(p.copyStream, nil, p.computeDone)
				d2hAsync(unsafe.Pointer(&p.hostBuffer(k)[0]), a, n*fr.Bytes, p.copyStream)
			}
		}
	}
	for _, v := range canonical {
		if v.p != nil {
			v.free()
		}
	}
	for _, b := range []dvec{x, y, t, sv} {
		b.free()
	}

	if h.p == nil {
		syncStream(p.copyStream)
		h = alloc(3*n + 8)
		last := len(saved)
		hAccum(h, a, n, d.tabCInv[last], weights[last], true)
		for k := range saved {
			src := saved[k]
			if src.p == nil {
				h2d(a, unsafe.Pointer(&p.hostG[k][0]), n*fr.Bytes)
				src = a
			}
			hAccum(h, src, n, d.tabCInv[k], weights[k], false)
			if saved[k].p != nil {
				saved[k].free()
			}
		}
	}
	a.free()

	p.addHighest(h, p.permHighest(top, bp, alpha, beta), modulus)
	if split {
		p.addHighest(h, gateHighest(top, bp), gateModulus)
	}
	return h
}

// commitBlinded commits to p + b*(X^n - 1) where p is in canonical form.
func (p *PlonkProver) commitBlinded(d *device, v dvec, b []fr.Element) curve.G1Affine {
	n := p.n
	c := msm(v, d.srs, n)
	var lo, hi curve.G1Affine
	lo.MultiExp(p.blinding[0][:len(b)], b, ecc.MultiExpConfig{})
	hi.MultiExp(p.blinding[1][:len(b)], b, ecc.MultiExpConfig{})
	hi.Sub(&hi, &lo)
	c.Add(&c, &hi)
	return c
}

// blindCoefficients turns canonical p (n coefficients) into p + b*(X^n - 1) (n + len(b) coefficients).
func (p *PlonkProver) blindCoefficients(v dvec, n int, b []fr.Element) {
	memset0(v.fr(n), len(b)*fr.Bytes)
	p.addBlindingTerms(v, n, fr.One(), b)
}

// addBlindingTerms adds s*b*(X^n - 1) to v.
func (p *PlonkProver) addBlindingTerms(v dvec, n int, s fr.Element, b []fr.Element) {
	pos := make([]uint32, 2*len(b))
	for j := range b {
		pos[j], pos[len(b)+j] = uint32(j), uint32(n+j)
	}
	cur := make([]fr.Element, len(pos))
	for i, at := range pos {
		d2h(unsafe.Pointer(&cur[i]), v.fr(int(at)), fr.Bytes)
	}
	deviceSync()
	for j := range b {
		var t fr.Element
		t.Mul(&b[j], &s)
		cur[j].Sub(&cur[j], &t)
		cur[len(b)+j].Add(&cur[len(b)+j], &t)
	}
	dpos := upload(pos)
	scatter(v, dpos, cur)
	dpos.free()
}

func (p *PlonkProver) eval(v dvec, m int, z fr.Element) fr.Element {
	parts := evalPartials(v, m, z, evalChunk)
	var zc, acc fr.Element
	zc.Exp(z, big.NewInt(evalChunk))
	for i := len(parts) - 1; i >= 0; i-- {
		acc.Mul(&acc, &zc).Add(&acc, &parts[i])
	}
	return acc
}

// divide returns f(a) and the coefficients of (f - f(a)) / (X - a) on the device.
func (p *PlonkProver) divide(f dvec, m int, a fr.Element) (fr.Element, dvec) {
	parts := evalPartials(f, m, a, evalChunk)
	var ac fr.Element
	ac.Exp(a, big.NewInt(evalChunk))
	carries := make([]fr.Element, len(parts)+1)
	for i := len(parts) - 1; i >= 0; i-- {
		carries[i].Mul(&carries[i+1], &ac).Add(&carries[i], &parts[i])
	}
	q := alloc(m - 1)
	divXMinusA(q, f, m, a, carries, evalChunk)
	return carries[0], q
}

type linConsts struct {
	s1, s2, rl, a2l1 fr.Element
}

func (p *PlonkProver) linearizationConstants(lZeta, rZeta, oZeta, s1Zeta, s2Zeta, alpha, beta, gamma, zeta, zetaN, zu fr.Element) linConsts {
	var c linConsts
	var tmp, uzeta, uuzeta fr.Element
	c.rl.Mul(&rZeta, &lZeta)
	c.s1.Mul(&s1Zeta, &beta).Add(&c.s1, &lZeta).Add(&c.s1, &gamma)
	tmp.Mul(&s2Zeta, &beta).Add(&tmp, &rZeta).Add(&tmp, &gamma)
	c.s1.Mul(&c.s1, &tmp).Mul(&c.s1, &zu).Mul(&c.s1, &beta).Mul(&c.s1, &alpha)

	uzeta.Mul(&zeta, &p.vk.CosetShift)
	uuzeta.Mul(&uzeta, &p.vk.CosetShift)
	c.s2.Mul(&beta, &zeta).Add(&c.s2, &lZeta).Add(&c.s2, &gamma)
	tmp.Mul(&beta, &uzeta).Add(&tmp, &rZeta).Add(&tmp, &gamma)
	c.s2.Mul(&c.s2, &tmp)
	tmp.Mul(&beta, &uuzeta).Add(&tmp, &oZeta).Add(&tmp, &gamma)
	c.s2.Mul(&c.s2, &tmp)
	c.s2.Neg(&c.s2).Mul(&c.s2, &alpha)

	var zhZeta, one, den fr.Element
	one.SetOne()
	zhZeta.Sub(&zetaN, &one)
	den.Sub(&zeta, &one).Inverse(&den)
	c.a2l1.Mul(&zhZeta, &den).Mul(&c.a2l1, &alpha).Mul(&c.a2l1, &alpha).Mul(&c.a2l1, &p.domain0.CardinalityInv)
	return c
}

func evalPoly(p []fr.Element, z fr.Element) fr.Element {
	var r fr.Element
	for i := len(p) - 1; i >= 0; i-- {
		r.Mul(&r, &z).Add(&r, &p[i])
	}
	return r
}

func bindPublicData(fs *fiatshamir.Transcript, challenge string, vk *plonk_bn254.VerifyingKey, publicInputs []fr.Element) error {
	for _, d := range []kzg.Digest{vk.S[0], vk.S[1], vk.S[2], vk.Ql, vk.Qr, vk.Qm, vk.Qo, vk.Qk} {
		if err := fs.Bind(challenge, d.Marshal()); err != nil {
			return err
		}
	}
	for i := range vk.Qcp {
		if err := fs.Bind(challenge, vk.Qcp[i].Marshal()); err != nil {
			return err
		}
	}
	for i := range publicInputs {
		if err := fs.Bind(challenge, publicInputs[i].Marshal()); err != nil {
			return err
		}
	}
	return nil
}

func deriveRandomness(fs *fiatshamir.Transcript, challenge string, points ...*curve.G1Affine) (fr.Element, error) {
	var r fr.Element
	for _, p := range points {
		buf := p.RawBytes()
		if err := fs.Bind(challenge, buf[:]); err != nil {
			return r, err
		}
	}
	b, err := fs.ComputeChallenge(challenge)
	if err != nil {
		return r, err
	}
	r.SetBytes(b)
	return r, nil
}

func deriveGamma(point fr.Element, digests []kzg.Digest, claimedValues []fr.Element, dataTranscript ...[]byte) (fr.Element, error) {
	fs := fiatshamir.NewTranscript(sha256.New(), "gamma")
	if err := fs.Bind("gamma", point.Marshal()); err != nil {
		return fr.Element{}, err
	}
	for i := range digests {
		if err := fs.Bind("gamma", digests[i].Marshal()); err != nil {
			return fr.Element{}, err
		}
	}
	for i := range claimedValues {
		if err := fs.Bind("gamma", claimedValues[i].Marshal()); err != nil {
			return fr.Element{}, err
		}
	}
	for _, d := range dataTranscript {
		if err := fs.Bind("gamma", d); err != nil {
			return fr.Element{}, err
		}
	}
	b, err := fs.ComputeChallenge("gamma")
	if err != nil {
		return fr.Element{}, err
	}
	var gamma fr.Element
	gamma.SetBytes(b)
	return gamma, nil
}
