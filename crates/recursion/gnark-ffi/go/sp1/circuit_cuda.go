//go:build cuda

package sp1

import (
	"bytes"
	"encoding/binary"
	"errors"
	"io"
	"math"
	"os"
	"sync"

	cs "github.com/consensys/gnark/constraint/bn254"
	"github.com/succinctlabs/sp1-recursion-gnark/sp1/gpu"
)

// readCircuit reads a gnark constraint system without its debug info, which only describes failed constraints in
// errors but takes most of the time to decode. It decodes the calldata in parallel, unless lazy leaves that to
// the caller, who gets the calldata's section of the file and a system without calldata.
func readCircuit(f *os.File, system *cs.R1CS, lazy bool) (*io.SectionReader, error) {
	// The length of the rest, the gnark version, then the lengths of the levels, instructions, calldata and CBOR
	// body that follow, before the coefficients.
	var head [64]byte
	if _, err := io.ReadFull(f, head[:]); err != nil {
		return nil, err
	}
	le := binary.LittleEndian
	calldataStart := int64(len(head)) + int64(le.Uint64(head[32:])+le.Uint64(head[40:]))
	calldataLen := le.Uint64(head[48:])
	var callData []uint32
	var callDataErr error
	var wg sync.WaitGroup
	if !lazy {
		wg.Add(1)
		go func() {
			defer wg.Done()
			calldata := make([]byte, calldataLen)
			if _, callDataErr = io.ReadFull(&parallelReader{f, calldataStart}, calldata); callDataErr == nil {
				callData, callDataErr = decodeCalldata(calldata)
			}
		}()
	}
	defer wg.Wait()
	start := calldataStart + int64(calldataLen)
	body := make([]byte, le.Uint64(head[56:]))
	if _, err := io.ReadFull(&parallelReader{f, start}, body); err != nil {
		return nil, err
	}
	end := start + int64(len(body))

	if len(body) == 0 || body[0]>>5 != 5 || body[0]&31 >= 24 {
		return nil, errors.New("unexpected constraint system encoding")
	}
	kept := []byte{body[0]}
	for i, pairs := 1, body[0]&31; pairs > 0; pairs-- {
		k, err := itemLen(body[i:])
		if err != nil {
			return nil, err
		}
		v, err := itemLen(body[i+k:])
		if err != nil {
			return nil, err
		}
		if key := string(body[i : i+k]); key == "\x69DebugInfo" || key == "\x66MDebug" {
			kept[0]--
		} else {
			kept = append(kept, body[i:i+k+v]...)
		}
		i += k + v
	}

	var noCalldata [8]byte
	le.PutUint64(head[0:], le.Uint64(head[0:])-calldataLen-uint64(len(body))+uint64(len(noCalldata)+len(kept)))
	le.PutUint64(head[48:], uint64(len(noCalldata)))
	le.PutUint64(head[56:], uint64(len(kept)))
	_, err := system.ReadFrom(io.MultiReader(bytes.NewReader(head[:]),
		io.NewSectionReader(f, int64(len(head)), calldataStart-int64(len(head))), bytes.NewReader(noCalldata[:]),
		bytes.NewReader(kept), io.NewSectionReader(f, end, math.MaxInt64-end)))
	wg.Wait()
	if err != nil {
		return nil, err
	}
	if lazy {
		return io.NewSectionReader(f, calldataStart, int64(calldataLen)), nil
	}
	system.CallData = callData
	return nil, callDataErr
}

// decodeCalldata decodes gnark's calldata section: a count, then unsigned varints.
func decodeCalldata(buf []byte) ([]uint32, error) {
	if len(buf) < 8 {
		return nil, io.ErrUnexpectedEOF
	}
	count := binary.LittleEndian.Uint64(buf)
	if count > uint64(len(buf)) {
		return nil, errors.New("invalid calldata")
	}
	out, err := gpu.DecodeVarints(make([]uint32, 0, count), buf[8:])
	if err == nil && uint64(len(out)) != count {
		err = errors.New("invalid calldata")
	}
	return out, err
}

// itemLen returns the length of the definite-length CBOR item at the start of b.
func itemLen(b []byte) (int, error) {
	i := 0
	for pending := uint64(1); pending > 0; pending-- {
		if i >= len(b) {
			return 0, io.ErrUnexpectedEOF
		}
		major, n := b[i]>>5, uint64(b[i]&31)
		i++
		if n >= 24 {
			if n > 27 {
				return 0, errors.New("unsupported CBOR item")
			}
			k := 1 << (n - 24)
			if i+k > len(b) {
				return 0, io.ErrUnexpectedEOF
			}
			n = 0
			for _, c := range b[i : i+k] {
				n = n<<8 | uint64(c)
			}
			i += k
		}
		switch major {
		case 2, 3:
			if n > uint64(len(b)-i) {
				return 0, io.ErrUnexpectedEOF
			}
			i += int(n)
		case 4:
			pending += n
		case 5:
			pending += 2 * n
		case 6:
			pending++
		}
	}
	return i, nil
}
