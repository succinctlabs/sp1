//go:build cuda

package gpu

import (
	"encoding/binary"
	"errors"
	"io"
	"math"
	"runtime"
	"slices"
	"sync"
	"sync/atomic"

	"github.com/consensys/gnark/constraint"
)

// calldataWindow is how many bytes of a calldata section are decoded at a time.
const calldataWindow = 64 << 20

var errCalldata = errors.New("gpu: invalid calldata")

// DecodeVarints appends to dst the unsigned varints that make up src.
func DecodeVarints(dst []uint32, src []byte) ([]uint32, error) {
	nb := min(runtime.GOMAXPROCS(0), len(src)>>16+1)
	// A chunk starts after a byte without the continuation bit, which ends a varint.
	starts := make([]int, nb+1)
	for c := 1; c < nb; c++ {
		i := max(len(src)*c/nb, starts[c-1])
		for i > 0 && i < len(src) && src[i-1]&0x80 != 0 {
			i++
		}
		starts[c] = i
	}
	starts[nb] = len(src)
	offsets := make([]int, nb+1)
	parallelRanges(nb, 1, func(lo, hi int) {
		for c := lo; c < hi; c++ {
			count := 0
			for _, b := range src[starts[c]:starts[c+1]] {
				if b&0x80 == 0 {
					count++
				}
			}
			offsets[c+1] = count
		}
	})
	for c := range nb {
		offsets[c+1] += offsets[c]
	}
	base := len(dst)
	dst = slices.Grow(dst, offsets[nb])[:base+offsets[nb]]
	var bad atomic.Bool
	parallelRanges(nb, 1, func(lo, hi int) {
		for c := lo; c < hi; c++ {
			chunk, out := src[starts[c]:starts[c+1]], dst[base+offsets[c]:base+offsets[c+1]]
			for j := range out {
				v, n := binary.Uvarint(chunk)
				if n <= 0 || v > math.MaxUint32 {
					bad.Store(true)
					return
				}
				out[j], chunk = uint32(v), chunk[n:]
			}
			if len(chunk) != 0 {
				bad.Store(true)
			}
		}
	})
	if bad.Load() {
		return nil, errCalldata
	}
	return dst, nil
}

// readParallel fills p from r at off, large reads over several cores.
func readParallel(r io.ReaderAt, p []byte, off int64) error {
	nb := min(runtime.GOMAXPROCS(0), len(p)>>23+1)
	errs := make([]error, nb)
	var wg sync.WaitGroup
	for c := range nb {
		wg.Add(1)
		go func() {
			defer wg.Done()
			lo, hi := len(p)*c/nb, len(p)*(c+1)/nb
			if n, err := r.ReadAt(p[lo:hi], off+int64(lo)); n != hi-lo {
				errs[c] = errors.Join(err, io.ErrUnexpectedEOF)
			}
		}()
	}
	wg.Wait()
	return errors.Join(errs...)
}

// calldataWords returns the number of words of a calldata section, which starts with it, or of the calldata
// in memory when there is no section.
func calldataWords(section *io.SectionReader, inMemory []uint32) (uint64, error) {
	if section == nil {
		return uint64(len(inMemory)), nil
	}
	var head [8]byte
	if _, err := section.ReadAt(head[:], 0); err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint64(head[:]), nil
}

// eachCalldataWindow calls f with the calldata of consecutive runs of instructions: words starts at the
// word base of the calldata and holds that of the instructions [lo, hi), each of which owns the words from its
// start to the start of the next one. With a section, a count of words followed by the words as varints, the
// calldata is decoded a window at a time, so that gigabytes of it are never in memory at once. Without one it
// is the calldata in memory, in one run.
func eachCalldataWindow(insts []constraint.PackedInstruction, section *io.SectionReader, inMemory []uint32,
	f func(words []uint32, base uint64, lo, hi int) error) error {
	total, err := calldataWords(section, inMemory)
	if err != nil {
		return err
	}
	// The word after the calldata of instruction i.
	end := func(i int) uint64 {
		if i+1 < len(insts) {
			return insts[i+1].StartCallData
		}
		return total
	}
	if section == nil {
		for i := range insts {
			if e := end(i); e < insts[i].StartCallData || e > total {
				return errCalldata
			}
		}
		if len(insts) == 0 {
			return nil
		}
		return f(inMemory, 0, 0, len(insts))
	}
	raw := make([]byte, 0, calldataWindow+binary.MaxVarintLen64)
	var words []uint32
	base, pos, lo := uint64(0), int64(8), 0
	for lo < len(insts) {
		if insts[lo].StartCallData < base {
			return errCalldata
		}
		// The bytes left from the last window are the start of a varint.
		n := int(min(int64(calldataWindow), section.Size()-pos))
		if n == 0 {
			return io.ErrUnexpectedEOF
		}
		kept := len(raw)
		raw = raw[:kept+n]
		if err := readParallel(section, raw[kept:], pos); err != nil {
			return err
		}
		pos += int64(n)
		whole := len(raw)
		for whole > 0 && raw[whole-1]&0x80 != 0 {
			whole--
		}
		if len(raw)-whole >= binary.MaxVarintLen64 {
			return errCalldata
		}
		if words, err = DecodeVarints(words, raw[:whole]); err != nil {
			return err
		}
		raw = raw[:copy(raw, raw[whole:])]

		hi := lo
		for hi < len(insts) && end(hi) <= base+uint64(len(words)) {
			if end(hi) < insts[hi].StartCallData {
				return errCalldata
			}
			hi++
		}
		if hi == lo {
			continue
		}
		if err := f(words, base, lo, hi); err != nil {
			return err
		}
		next := end(hi - 1)
		words = words[:copy(words, words[next-base:])]
		base, lo = next, hi
	}
	return nil
}
