//go:build cuda

package sp1

import (
	"encoding/json"
	"errors"
	"io"
	"os"
	"runtime"
	"runtime/debug"
	"sync"

	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	"github.com/consensys/gnark/backend/groth16"
	cs "github.com/consensys/gnark/constraint/bn254"
	"github.com/succinctlabs/sp1-recursion-gnark/sp1/gpu"
)

var (
	groth16CudaMu      sync.Mutex
	groth16CudaProvers = map[string]*gpu.Groth16Prover{}
)

// PrepareGroth16 loads the host proving key while the STARK proof is running.
func PrepareGroth16(dataDir string) {
	groth16CudaMu.Lock()
	defer groth16CudaMu.Unlock()
	loadGroth16CudaProver(dataDir)
}

// loadGroth16CudaProver caches the circuit and keeps its native key file available for later proofs.
func loadGroth16CudaProver(dataDir string) *gpu.Groth16Prover {
	if p, ok := groth16CudaProvers[dataDir]; ok {
		return p
	}
	pkFile, err := os.Open(dataDir + "/" + groth16PkPath)
	if err != nil {
		panic(err)
	}
	loaded := false
	defer func() {
		if !loaded {
			pkFile.Close()
		}
	}()
	// The dump marker and the FFT domain, whose last byte asks for twiddle tables that the prover does not use.
	var head [8 + 8 + 5*fr.Bytes + 1]byte
	if _, err := io.ReadFull(pkFile, head[:]); err != nil {
		panic(err)
	}
	head[len(head)-1] = 0
	stat, err := pkFile.Stat()
	if err != nil {
		panic(err)
	}
	// The key is read next to the circuit.
	var key *gpu.Groth16Key
	keyRead := make(chan error, 1)
	go func() {
		var err error
		key, err = gpu.ReadGroth16Key(io.NewSectionReader(&groth16KeyFile{pkFile, head[:]}, 0, stat.Size()))
		keyRead <- err
	}()

	circuitFile, err := os.Open(dataDir + "/" + groth16CircuitPath)
	if err != nil {
		panic(err)
	}
	defer circuitFile.Close()
	r1cs := groth16.NewCS(ecc.BN254)
	// The prover reads the calldata, most of the circuit, without ever holding all of it.
	calldata, err := readCircuit(circuitFile, r1cs.(*cs.R1CS), true)
	keyErr := <-keyRead
	if err != nil {
		panic(err)
	}
	if keyErr != nil {
		panic(keyErr)
	}
	// Returns the readers' buffers while the prover is built.
	go debug.FreeOSMemory()
	p, err := gpu.NewGroth16Prover(r1cs.(*cs.R1CS), calldata, key)
	if err != nil {
		panic(err)
	}
	groth16CudaProvers[dataDir] = p
	loaded = true
	// What the solver's plan left behind.
	go debug.FreeOSMemory()
	return p
}

// Read the patched domain header and the native tables through the same random-access view.
type groth16KeyFile struct {
	file   *os.File
	header []byte
}

func (r *groth16KeyFile) ReadAt(p []byte, off int64) (int, error) {
	if off < 0 {
		return 0, errors.New("negative Groth16 key offset")
	}
	n := 0
	if off < int64(len(r.header)) {
		n = copy(p, r.header[off:])
	}
	if n == len(p) {
		return n, nil
	}
	m, err := (&parallelReader{r.file, off + int64(n)}).Read(p[n:])
	if n+m != len(p) && err == nil {
		err = io.ErrUnexpectedEOF
	}
	return n + m, err
}

// parallelReader reads a file from off, splitting large reads into concurrent ones so that the page faults of the
// newly allocated memory they fill are spread over cores.
type parallelReader struct {
	f   *os.File
	off int64
}

func (r *parallelReader) Read(p []byte) (int, error) {
	if len(p) < 1<<26 {
		n, err := r.f.ReadAt(p, r.off)
		r.off += int64(n)
		if err == io.EOF && n > 0 {
			err = nil
		}
		return n, err
	}
	nb := runtime.NumCPU()
	errs := make([]error, nb)
	var wg sync.WaitGroup
	for c := range nb {
		wg.Add(1)
		go func() {
			defer wg.Done()
			lo, hi := len(p)*c/nb, len(p)*(c+1)/nb
			_, errs[c] = r.f.ReadAt(p[lo:hi], r.off+int64(lo))
		}()
	}
	wg.Wait()
	if err := errors.Join(errs...); err != nil {
		return 0, err
	}
	r.off += int64(len(p))
	return len(p), nil
}

func ProveGroth16(dataDir string, witnessPath string) Proof {
	if dataDir == "" {
		panic("dataDirStr is required")
	}
	os.Setenv("CONSTRAINTS_JSON", dataDir+"/"+constraintsJsonFile)
	os.Setenv("GROTH16", "1")

	groth16CudaMu.Lock()
	defer groth16CudaMu.Unlock()
	// A proof leaves gigabytes of garbage, which Go would otherwise keep until its heap doubles.
	defer func() { go debug.FreeOSMemory() }()
	gpu.TrimPool()
	p := loadGroth16CudaProver(dataDir)

	data, err := os.ReadFile(witnessPath)
	if err != nil {
		panic(err)
	}
	var witnessInput WitnessInput
	if err := json.Unmarshal(data, &witnessInput); err != nil {
		panic(err)
	}
	witness, err := WitnessVector(witnessInput)
	if err != nil {
		panic(err)
	}
	bn254Proof, err := p.ProveVector(witness)
	if err != nil {
		panic(err)
	}
	var proof groth16.Proof = bn254Proof
	return NewSP1Groth16Proof(&proof, witnessInput)
}
