//go:build cuda && linux

package gpu

import (
	"syscall"
	"unsafe"

	"github.com/consensys/gnark-crypto/ecc/bls12-381/fr"
)

// mapBytes returns n zero bytes outside the Go heap, on huge pages where the system has them. The heap
// would clear a slice of a gigabyte on one core, and a solver reads its wires and its terms at random: on
// small pages most reads miss the TLB.
func mapBytes(n int) ([]byte, error) {
	mapped, err := syscall.Mmap(-1, 0, n, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_ANON|syscall.MAP_PRIVATE)
	if err != nil {
		return nil, err
	}
	// Small pages are as correct.
	_ = syscall.Madvise(mapped, syscall.MADV_HUGEPAGE)
	return mapped, nil
}

// mapElements returns n zero elements in mapped bytes, which unmapElements takes back.
func mapElements(n int) ([]fr.Element, []byte, error) {
	mapped, err := mapBytes(n * fr.Bytes)
	if err != nil {
		return nil, nil, err
	}
	return unsafe.Slice((*fr.Element)(unsafe.Pointer(&mapped[0])), n), mapped, nil
}

func unmapElements(mapped []byte) {
	if mapped != nil {
		_ = syscall.Munmap(mapped)
	}
}
